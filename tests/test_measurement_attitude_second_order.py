"""Tests for the second-order moments of a slerp or squad attitude.

The roadmap fixtures (``docs/research/measurement-roadmap/data/fixtures.json``)
contain no entry for this function, so no ``FX-`` identifier is used. The
expansion is derived in the module by truncated Taylor series of the quaternion
exponential and logarithm, so every check uses a route that shares none of that
code: the exact error map is evaluated with the library's own ``slerp``,
``squad`` and ``squad_control_point`` on perturbed samples, and the tests are

- the degree-one part against the first-order Jacobian and covariance of
  ``interpolate_attitude`` and ``squad_attitude`` (both error frames), and a
  record whose errors share one rotation axis, for which the error map is
  linear and the second-order result must equal the first-order one exactly;
- the second derivatives (all entries of the three Hessians) and the third
  derivatives (along random directions) against central finite differences of
  the exact error map with a Richardson step, both error frames, slerp and
  squad, a record with equal neighbouring samples (zero relative rotation)
  included, and the fourth-power decay of the remainder of the polynomial;
- the Gaussian moment routine against a tensor Gauss-Hermite rule applied to
  the parts of degree one, two and three of the polynomial;
- the mean and the covariance against a seeded Monte Carlo of the exact error
  map for the error scales 0.01, 0.1 and 0.3 (plain, with antithetic pairs,
  and with the exact first-order covariance as control variate), against a
  Gauss-Hermite quadrature of the exact error map, and squad against a seeded
  Monte Carlo;
- the range where the expansion is useless: a scale at which the Monte Carlo
  covariance differs from the second-order one by more than 20 percent;
- the equality of the squad expansion of two samples with the slerp expansion,
  and the refusals.

Tolerances: 1e-12 relative for identities of the construction, 1e-8 (second
derivatives) and 1e-6 (third derivatives) absolute for finite differences, 4
for the largest Monte Carlo z-score of the second-order moments.

References:
    [EQ-MEAS-TIME-110], [EQ-MEAS-TIME-111], [EQ-MEAS-TIME-112],
    [EQ-MEAS-TIME-081], [EQ-MEAS-TIME-092].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis.measurement import (
    Quaternion,
    SampledAttitude,
    SecondOrderAttitude,
    interpolate_attitude,
    interpolate_attitude_second_order,
    rotation_vector_of,
    slerp,
    squad,
    squad_attitude,
    squad_attitude_second_order,
    squad_control_point,
)
from uncertis.numerics.linalg import cholesky, matmul, transpose
from uncertis.uq.modeling.inputs import gauss_hermite

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]

SCALES = (0.01, 0.1, 0.3)
KIND_SCALE = {"slerp": 0.1, "squad": 0.2}
SQUAD_TIMES = (0.0, 0.5, 1.5, 2.0)


def scaled_lower(size: int, scale: float) -> Matrix:
    """Return ``scale^2 L L^T`` for a fixed lower-triangular ``L``.

    Args:
        size: Dimension.
        scale: Standard-deviation scale.

    Returns:
        A positive-definite covariance with correlations between all entries.

    References:
        [EQ-MEAS-TIME-111]. No mathematical equation is evaluated.

    """
    lower = tuple(
        tuple(
            (1.0 + 0.1 * (i % 3))
            if i == j
            else (0.3 * math.cos(i + 2.0 * j) / (1.0 + abs(i - j)) if j < i else 0.0)
            for j in range(size)
        )
        for i in range(size)
    )
    prod = matmul(lower, transpose(lower))
    return tuple(tuple(scale * scale * v for v in row) for row in prod)


def slerp_record(frame: str, scale: float) -> SampledAttitude:
    """Return two samples at a relative angle of 1.19 rad with correlated errors.

    Args:
        frame: Error frame, ``"target"`` or ``"source"``.
        scale: Error scale.

    Returns:
        The sampled attitude at times 0 and 1.

    References:
        [EQ-MEAS-TIME-111]. No mathematical equation is evaluated.

    """
    first = Quaternion.from_euler_zyx(0.2, -0.3, 0.1)
    second = Quaternion.from_rotation_vector((0.9, -0.6, 0.5)) * first
    return SampledAttitude(
        "a", "b", (0.0, 1.0), (first, second), scaled_lower(6, scale), frame
    )


def squad_record(frame: str, scale: float) -> SampledAttitude:
    """Return four samples with relative angles near 0.8 rad.

    Args:
        frame: Error frame.
        scale: Error scale.

    Returns:
        The sampled attitude at the times of ``SQUAD_TIMES``.

    References:
        [EQ-MEAS-TIME-112]. No mathematical equation is evaluated.

    """
    quats = tuple(
        Quaternion.from_euler_zyx(
            0.7 * k + 0.2 * math.sin(2.0 * k),
            0.4 * math.cos(k) - 0.1 * k,
            0.5 * k - 0.1 * k * k,
        )
        for k in range(4)
    )
    return SampledAttitude("a", "b", SQUAD_TIMES, quats, scaled_lower(12, scale), frame)


def perturbed(
    quats: Sequence[Quaternion], errors: Sequence[float], frame: str
) -> list[Quaternion]:
    """Return the true samples for stacked small-angle errors.

    Args:
        quats: Nominal samples.
        errors: ``3 n`` stacked errors.
        frame: ``"target"`` (``exp(theta) q``) or ``"source"`` (``q exp(theta)``).

    Returns:
        The perturbed samples.

    References:
        [EQ-MEAS-TIME-110].

    """
    out = []
    for k, q in enumerate(quats):
        d = Quaternion.from_rotation_vector(errors[3 * k : 3 * k + 3])
        out.append(d * q if frame == "target" else q * d)
    return out


@dataclass(frozen=True)
class ExactMap:
    """The exact error map of an interpolated attitude.

    Attributes:
        samples: The nominal samples with their frame.
        kind: ``"slerp"`` or ``"squad"``.
        index: Interval index of the evaluation.
        fraction: Fraction of the interval.
        nominal: The nominal interpolated attitude.

    References:
        [EQ-MEAS-TIME-110]. No mathematical equation is evaluated.

    """

    samples: SampledAttitude
    kind: str
    index: int
    fraction: float
    nominal: Quaternion

    def attitude(self, quats: Sequence[Quaternion]) -> Quaternion:
        """Return the library's interpolated attitude of given samples.

        Args:
            quats: Unit quaternions at the sample times.

        Returns:
            ``slerp`` or ``squad`` with the control points of the samples.

        References:
            [EQ-MEAS-TIME-110], [EQ-MEAS-TIME-090].

        """
        i, s = self.index, self.fraction
        if self.kind == "slerp":
            return slerp(quats[i], quats[i + 1], s)
        last = len(quats) - 1

        def control(k: int) -> Quaternion:
            """Return the control point of sample ``k``.

            Args:
                k: Sample index.

            Returns:
                The sample at an end of the record, else the classical point.

            References:
                [EQ-MEAS-TIME-090].

            """
            if k in (0, last):
                return quats[k]
            return squad_control_point(quats[k - 1], quats[k], quats[k + 1])

        return squad(quats[i], quats[i + 1], control(i), control(i + 1), s)

    def __call__(self, errors: Sequence[float]) -> Vector:
        """Return the exact error of the attitude for stacked sample errors.

        Args:
            errors: ``3 n`` stacked errors of the whole record.

        Returns:
            The rotation vector of ``q_true q_nom^-1`` (target frame) or of
            ``q_nom^-1 q_true`` (source frame).

        References:
            [EQ-MEAS-TIME-110].

        """
        frame = self.samples.error_in
        true = self.attitude(perturbed(self.samples.quaternions, errors, frame))
        if frame == "target":
            return rotation_vector_of(true * self.nominal.inverse())
        return rotation_vector_of(self.nominal.inverse() * true)


def exact_map(samples: SampledAttitude, kind: str, time: float) -> ExactMap:
    """Return the exact error map at a time.

    Args:
        samples: The sampled attitude.
        kind: ``"slerp"`` or ``"squad"``.
        time: Time inside the record.

    Returns:
        The map from stacked errors to the error of the attitude.

    References:
        [EQ-MEAS-TIME-110].

    """
    times = samples.times
    idx = max(k for k in range(len(times) - 1) if times[k] <= time)
    frac = (time - times[idx]) / (times[idx + 1] - times[idx])
    stub = ExactMap(samples, kind, idx, frac, samples.quaternions[0])
    return ExactMap(samples, kind, idx, frac, stub.attitude(samples.quaternions))


def rms_diff(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    """Return the Frobenius norm of the difference of two matrices.

    Args:
        a: First matrix.
        b: Second matrix.

    Returns:
        ``||a - b||_F``.

    References:
        [EQ-MEAS-TIME-111]. No mathematical equation is evaluated.

    """
    return math.sqrt(
        math.fsum(
            (x - y) ** 2
            for ra, rb in zip(a, b, strict=True)
            for x, y in zip(ra, rb, strict=True)
        )
    )


def frob(a: Sequence[Sequence[float]]) -> float:
    """Return the Frobenius norm of a matrix.

    Args:
        a: Matrix.

    Returns:
        ``||a||_F``.

    References:
        [EQ-MEAS-TIME-111]. No mathematical equation is evaluated.

    """
    return math.sqrt(math.fsum(v * v for row in a for v in row))


def parts_values(
    poly: dict[tuple[int, ...], float], z: Sequence[float]
) -> tuple[float, float, float]:
    """Evaluate the parts of degree one, two and three of a polynomial.

    Args:
        poly: Monomials as sorted index tuples.
        z: Values of the variables.

    Returns:
        The sums of the terms of degree one, two and three.

    References:
        [EQ-MEAS-TIME-110].

    """
    out = [0.0, 0.0, 0.0, 0.0]
    for mono, coef in poly.items():
        term = coef
        for i in mono:
            term *= z[i]
        out[len(mono)] += term
    return out[1], out[2], out[3]


def part_value(
    poly: dict[tuple[int, ...], float], degree: int, z: Sequence[float]
) -> float:
    """Evaluate the part of a polynomial of one total degree.

    Args:
        poly: Monomials as sorted index tuples.
        degree: Total degree of the part.
        z: Values of the variables.

    Returns:
        The sum of the terms of that degree.

    References:
        [EQ-MEAS-TIME-110].

    """
    total = 0.0
    for mono, coef in poly.items():
        if len(mono) == degree:
            term = coef
            for i in mono:
                term *= z[i]
            total += term
    return total


@dataclass(frozen=True)
class MonteCarlo:
    """Moments of the exact error map from antithetic pairs of Gaussian draws.

    Attributes:
        mean: Estimated mean of the error.
        mean_se: Standard error of each mean component.
        covariance: Estimated covariance ``E[phi phi^T] - m m^T``.
        covariance_se: Standard errors of the entries of ``E[phi phi^T]``.
        delta: Estimate of ``Cov(phi) - J Sigma J^T`` with the linear part
            as control variate.
        delta_se: Standard errors of ``delta``.

    References:
        [EQ-MEAS-TIME-111]. No mathematical equation is evaluated.

    """

    mean: Vector
    mean_se: Vector
    covariance: Matrix
    covariance_se: Matrix
    delta: Matrix
    delta_se: Matrix


def monte_carlo(
    exact: ExactMap, result: SecondOrderAttitude, pairs: int, seed: int
) -> MonteCarlo:
    """Return Monte Carlo moments of the exact error map.

    Each pair is ``z`` and ``-z`` for ``z ~ N(0, Sigma)``; the pair means are
    independent, so their standard errors are the usual ones. The control
    variate is the linear part ``L = J z``, whose covariance ``J Sigma J^T``
    is known: ``Cov(phi) = J Sigma J^T + E[phi phi^T - L L^T] - m m^T``.

    Args:
        exact: The exact error map.
        result: The expansion, whose Jacobian gives ``L``.
        pairs: Number of antithetic pairs.
        seed: Seed of the generator.

    Returns:
        The estimates and standard errors.

    References:
        [EQ-MEAS-TIME-111].

    """
    sigma = exact.samples.covariance
    assert sigma is not None
    factor = cholesky(sigma)
    size = len(sigma)
    rng = random.Random(seed)
    means: list[Vector] = []
    seconds: list[Vector] = []
    diffs: list[Vector] = []
    for _ in range(pairs):
        g = [rng.gauss(0.0, 1.0) for _ in range(size)]
        z = [math.fsum(factor[i][k] * g[k] for k in range(i + 1)) for i in range(size)]
        a = exact(z)
        b = exact([-v for v in z])
        lin = [
            math.fsum(result.jacobian[r][i] * z[i] for i in range(size))
            for r in range(3)
        ]
        means.append(tuple(0.5 * (a[r] + b[r]) for r in range(3)))
        sec = tuple(
            0.5 * (a[i] * a[j] + b[i] * b[j]) for i in range(3) for j in range(3)
        )
        seconds.append(sec)
        diffs.append(
            tuple(sec[3 * i + j] - lin[i] * lin[j] for i in range(3) for j in range(3))
        )

    def stats(rows: list[Vector]) -> tuple[Vector, Vector]:
        """Return the mean and the standard error of the mean of each column.

        Args:
            rows: Independent observations.

        Returns:
            The column means and their standard errors.

        References:
            [EQ-MEAS-TIME-111]. No mathematical equation is evaluated.

        """
        n = len(rows)
        mu = tuple(math.fsum(r[c] for r in rows) / n for c in range(len(rows[0])))
        se = tuple(
            math.sqrt(math.fsum((r[c] - mu[c]) ** 2 for r in rows) / (n - 1) / n)
            for c in range(len(rows[0]))
        )
        return mu, se

    mean, mean_se = stats(means)
    second, second_se = stats(seconds)
    dmu, dse = stats(diffs)

    def square(v: Vector) -> Matrix:
        """Return a 9-vector as a 3 x 3 matrix.

        Args:
            v: Nine numbers, row by row.

        Returns:
            The matrix.

        References:
            [EQ-MEAS-TIME-111]. No mathematical equation is evaluated.

        """
        return tuple(tuple(v[3 * i : 3 * i + 3]) for i in range(3))

    cov = tuple(
        tuple(second[3 * i + j] - mean[i] * mean[j] for j in range(3)) for i in range(3)
    )
    delta = tuple(
        tuple(dmu[3 * i + j] - mean[i] * mean[j] for j in range(3)) for i in range(3)
    )
    return MonteCarlo(mean, mean_se, cov, square(second_se), delta, square(dse))


def hermite_moments(
    function: Callable[[Sequence[float]], Sequence[float]],
    cov: Matrix,
    nodes: int,
) -> tuple[Vector, Matrix]:
    """Return the mean and covariance of ``f(z)``, ``z ~ N(0, cov)``, by quadrature.

    Args:
        function: Map to three outputs.
        cov: Positive-definite covariance.
        nodes: Gauss-Hermite nodes per dimension.

    Returns:
        The mean and the covariance of the output.

    References:
        [EQ-MOD-GH-001].

    """
    pts, wts = gauss_hermite(nodes)
    factor = cholesky(cov)
    dim = len(cov)
    m1 = [0.0] * 3
    m2 = [[0.0] * 3 for _ in range(3)]
    for idx in itertools.product(range(nodes), repeat=dim):
        weight = 1.0
        for i in idx:
            weight *= wts[i]
        u = [pts[i] for i in idx]
        z = [sum(factor[r][k] * u[k] for k in range(r + 1)) for r in range(dim)]
        out = function(z)
        for a in range(3):
            m1[a] += weight * out[a]
            for b in range(3):
                m2[a][b] += weight * out[a] * out[b]
    return tuple(m1), tuple(
        tuple(m2[a][b] - m1[a] * m1[b] for b in range(3)) for a in range(3)
    )


_CACHE: dict[tuple[str, str, float], SecondOrderAttitude] = {}


def expansion(kind: str, frame: str, scale: float) -> SecondOrderAttitude:
    """Return (and cache) the expansion of a record.

    Args:
        kind: ``"slerp"`` or ``"squad"``.
        frame: Error frame.
        scale: Error scale.

    Returns:
        The second-order attitude at time 0.4 (slerp) or 1.0 (squad).

    References:
        [EQ-MEAS-TIME-111].

    """
    key = (kind, frame, scale)
    if key not in _CACHE:
        if kind == "slerp":
            _CACHE[key] = interpolate_attitude_second_order(
                slerp_record(frame, scale), 0.4
            )
        else:
            _CACHE[key] = squad_attitude_second_order(squad_record(frame, scale), 1.0)
    return _CACHE[key]


def record_of(kind: str, frame: str, scale: float) -> SampledAttitude:
    """Return the record of a kind.

    Args:
        kind: ``"slerp"`` or ``"squad"``.
        frame: Error frame.
        scale: Error scale.

    Returns:
        The sampled attitude.

    References:
        [EQ-MEAS-TIME-111]. No mathematical equation is evaluated.

    """
    return slerp_record(frame, scale) if kind == "slerp" else squad_record(frame, scale)


def time_of(kind: str) -> float:
    """Return the evaluation time of a kind.

    Args:
        kind: ``"slerp"`` or ``"squad"``.

    Returns:
        0.4 for the two-sample record, 1.0 for the four-sample record.

    References:
        [EQ-MEAS-TIME-111]. No mathematical equation is evaluated.

    """
    return 0.4 if kind == "slerp" else 1.0


class AttitudeSecondOrderTests(unittest.TestCase):
    """Second-order moments of a slerp or squad attitude."""

    def test_degree_one_part_equals_the_first_order_covariance(self) -> None:
        """The Jacobian and ``J S J^T`` equal ``interpolate_attitude`` and squad."""
        for frame in ("target", "source"):
            for kind in ("slerp", "squad"):
                with self.subTest(frame=frame, kind=kind):
                    samples = record_of(kind, frame, KIND_SCALE[kind])
                    res = expansion(kind, frame, KIND_SCALE[kind])
                    if kind == "slerp":
                        ref = interpolate_attitude(samples, 0.4)
                    else:
                        ref = squad_attitude(samples, 1.0)
                    self.assertEqual(len(ref.jacobian[0]), res.width)
                    jac_err = max(
                        abs(a - b)
                        for ra, rb in zip(res.jacobian, ref.jacobian, strict=True)
                        for a, b in zip(ra, rb, strict=True)
                    )
                    self.assertLess(jac_err, 1e-12)
                    self.assertLess(
                        rms_diff(res.first_order_covariance, ref.covariance)
                        / frob(ref.covariance),
                        1e-12,
                    )
                    same = 1.0 - abs(
                        res.quaternion.w * ref.quaternion.w
                        + res.quaternion.x * ref.quaternion.x
                        + res.quaternion.y * ref.quaternion.y
                        + res.quaternion.z * ref.quaternion.z
                    )
                    self.assertLess(same, 1e-15)

    def test_errors_about_one_axis_have_no_curvature(self) -> None:
        """Errors about the axis of every rotation: the error map is linear."""
        axis = (0.0, 0.0, 1.0)
        quats = tuple(Quaternion.from_axis_angle(axis, a) for a in (0.2, 1.1, 1.9))
        cov = [[0.0] * 9 for _ in range(9)]
        zs = [3 * k + 2 for k in range(3)]
        for i, a in enumerate(zs):
            for j, b in enumerate(zs):
                cov[a][b] = 0.04 * (1.0 if i == j else 0.3) * (1.0 + 0.1 * (i + j))
        for frame in ("target", "source"):
            samples = SampledAttitude(
                "a",
                "b",
                SQUAD_TIMES[:3],
                quats,
                tuple(tuple(r) for r in cov),
                frame,
            )
            for func, label in (
                (interpolate_attitude_second_order, "slerp"),
                (squad_attitude_second_order, "squad"),
            ):
                if label == "squad" and frame == "source":
                    continue  # the target frame covers the squad code path
                with self.subTest(frame=frame, kind=label):
                    res = func(samples, 0.9 if label == "slerp" else 0.8)
                    self.assertLess(
                        rms_diff(res.covariance, res.first_order_covariance)
                        / frob(res.first_order_covariance),
                        1e-12,
                    )
                    self.assertLess(max(abs(v) for v in res.mean), 1e-14)

    def test_sample_time_has_no_curvature(self) -> None:
        """At a sample time the error is the sample error: second order is exact."""
        samples = slerp_record("target", 0.3)
        res = interpolate_attitude_second_order(samples, 0.0)
        assert samples.covariance is not None
        hessian = max(abs(v) for h in res.hessians() for row in h for v in row)
        self.assertLess(hessian, 1e-12)
        block = tuple(
            tuple(samples.covariance[i][j] for j in range(3)) for i in range(3)
        )
        self.assertLess(rms_diff(res.covariance, block) / frob(block), 1e-12)
        self.assertLess(max(abs(v) for v in res.mean), 1e-14)

    def check_second_derivatives(
        self,
        kind: str,
        frame: str,
        samples: SampledAttitude,
        tol: float,
        every: int = 1,
    ) -> float:
        """Compare all Hessian entries with Richardson central differences.

        Args:
            kind: ``"slerp"`` or ``"squad"``.
            frame: Error frame.
            samples: The record.
            tol: Allowed absolute difference.
            every: Check the entries ``(i, j)`` with ``i + j`` a multiple of this.

        Returns:
            The largest absolute difference.

        References:
            [EQ-MEAS-TIME-110].

        """
        time = time_of(kind)
        res = (
            interpolate_attitude_second_order(samples, time)
            if kind == "slerp"
            else squad_attitude_second_order(samples, time)
        )
        exact = exact_map(samples, kind, time)
        size = res.width
        hess = res.hessians()

        def second(i: int, j: int, h: float) -> Vector:
            """Return the central second difference in directions ``i`` and ``j``.

            Args:
                i: First variable.
                j: Second variable.
                h: Step.

            Returns:
                ``(f(+,+) - f(+,-) - f(-,+) + f(-,-)) / (4 h^2)``.

            References:
                [EQ-MEAS-TIME-110].

            """
            vals = {}
            for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                z = [0.0] * size
                z[i] += a * h
                z[j] += b * h
                vals[(a, b)] = exact(z)
            return tuple(
                (
                    vals[(1, 1)][c]
                    - vals[(1, -1)][c]
                    - vals[(-1, 1)][c]
                    + vals[(-1, -1)][c]
                )
                / (4.0 * h * h)
                for c in range(3)
            )

        worst = 0.0
        for i in range(size):
            for j in range(i, size):
                if (i + j) % every:
                    continue
                coarse, fine = second(i, j, 2e-3), second(i, j, 1e-3)
                for c in range(3):
                    rich = (4.0 * fine[c] - coarse[c]) / 3.0
                    worst = max(worst, abs(rich - hess[c][i][j]))
        self.assertLess(worst, tol)
        return worst

    def test_second_derivatives_equal_central_differences(self) -> None:
        """Hessians against differences: all entries (slerp), a subset (squad)."""
        for kind in ("slerp", "squad"):
            for frame in ("target", "source"):
                with self.subTest(kind=kind, frame=frame):
                    self.check_second_derivatives(
                        kind,
                        frame,
                        record_of(kind, frame, KIND_SCALE[kind]),
                        1e-8,
                        # every entry for slerp, a fixed subset for squad
                        every=(1 if kind == "slerp" else 2 if frame == "target" else 3),
                    )

    def test_second_derivatives_for_equal_neighbouring_samples(self) -> None:
        """Zero relative rotation of the two samples: the logarithm of the identity."""
        base = Quaternion.from_euler_zyx(0.3, 0.2, -0.4)
        for frame in ("target", "source"):
            samples = SampledAttitude(
                "a", "b", (0.0, 1.0), (base, base), scaled_lower(6, 0.1), frame
            )
            with self.subTest(frame=frame):
                self.check_second_derivatives("slerp", frame, samples, 1e-8)

    def test_third_derivatives_equal_central_differences(self) -> None:
        """The cubic part along random directions, slerp and squad."""
        rng = random.Random(20261203)
        for kind, frame in (
            ("slerp", "target"),
            ("slerp", "source"),
            ("squad", "source"),
        ):
            with self.subTest(kind=kind, frame=frame):
                samples = record_of(kind, frame, KIND_SCALE[kind])
                res = expansion(kind, frame, KIND_SCALE[kind])
                exact = exact_map(samples, kind, time_of(kind))
                worst = 0.0
                for _ in range(4):
                    d = [rng.gauss(0.0, 1.0) for _ in range(res.width)]

                    def third(
                        h: float,
                        d: list[float] = d,
                        exact: ExactMap = exact,
                    ) -> Vector:
                        """Return the central third difference along ``d``.

                        Args:
                            h: Step.
                            d: Direction.
                            exact: The exact error map.

                        Returns:
                            ``(g(2h) - 2 g(h) + 2 g(-h) - g(-2h)) / (2 h^3)``.

                        References:
                            [EQ-MEAS-TIME-110].

                        """
                        g = {k: exact([k * h * x for x in d]) for k in (2, 1, -1, -2)}
                        return tuple(
                            (g[2][c] - 2.0 * g[1][c] + 2.0 * g[-1][c] - g[-2][c])
                            / (2.0 * h**3)
                            for c in range(3)
                        )

                    coarse, fine = third(2e-2), third(1e-2)
                    for c in range(3):
                        rich = (4.0 * fine[c] - coarse[c]) / 3.0
                        cubic = 6.0 * part_value(res.taylor[c], 3, d)
                        worst = max(worst, abs(rich - cubic))
                self.assertLess(worst, 1e-6)

    def test_remainder_decays_with_the_fourth_power(self) -> None:
        """Halving the error halves the remainder four times (ratio near 16)."""
        rng = random.Random(7)
        for kind, frame in (("slerp", "target"), ("squad", "target")):
            with self.subTest(kind=kind, frame=frame):
                samples = record_of(kind, frame, KIND_SCALE[kind])
                res = expansion(kind, frame, KIND_SCALE[kind])
                exact = exact_map(samples, kind, time_of(kind))
                d = [rng.gauss(0.0, 1.0) for _ in range(res.width)]

                def remainder(
                    eps: float,
                    d: list[float] = d,
                    exact: ExactMap = exact,
                    res: SecondOrderAttitude = res,
                ) -> float:
                    """Return the error of the polynomial at ``eps d``.

                    Args:
                        eps: Scale of the direction.
                        d: Direction.
                        exact: The exact error map.
                        res: The expansion.

                    Returns:
                        The largest component of ``exact - polynomial``.

                    References:
                        [EQ-MEAS-TIME-110].

                    """
                    z = [eps * x for x in d]
                    ex, ap = exact(z), res.error(z)
                    return max(abs(ex[c] - ap[c]) for c in range(3))

                ratio = remainder(0.04) / remainder(0.02)
                self.assertGreater(ratio, 12.0)
                self.assertLess(ratio, 20.0)

    def test_moment_routine_equals_tensor_gauss_hermite_of_the_parts(self) -> None:
        """Mean and covariance from the parts ``L``, ``Q``, ``C`` by quadrature."""
        res = expansion("slerp", "target", 0.3)
        sigma = slerp_record("target", 0.3).covariance
        assert sigma is not None
        pts, wts = gauss_hermite(4)
        factor = cholesky(sigma)
        e_q = [0.0] * 3
        e_ll = [[0.0] * 3 for _ in range(3)]
        e_qq = [[0.0] * 3 for _ in range(3)]
        e_lc = [[0.0] * 3 for _ in range(3)]
        for idx in itertools.product(range(4), repeat=6):
            weight = 1.0
            for i in idx:
                weight *= wts[i]
            u = [pts[i] for i in idx]
            z = [sum(factor[r][k] * u[k] for k in range(r + 1)) for r in range(6)]
            vals = [parts_values(p, z) for p in res.taylor]
            lin = [v[0] for v in vals]
            quad = [v[1] for v in vals]
            cub = [v[2] for v in vals]
            for a in range(3):
                e_q[a] += weight * quad[a]
                for b in range(3):
                    e_ll[a][b] += weight * lin[a] * lin[b]
                    e_qq[a][b] += weight * quad[a] * quad[b]
                    e_lc[a][b] += weight * (lin[a] * cub[b] + cub[a] * lin[b])
        cov = tuple(
            tuple(
                e_ll[a][b] + e_qq[a][b] - e_q[a] * e_q[b] + e_lc[a][b] for b in range(3)
            )
            for a in range(3)
        )
        self.assertLess(
            max(abs(res.mean[a] - e_q[a]) for a in range(3)) / max(abs(v) for v in e_q),
            1e-11,
        )
        self.assertLess(rms_diff(res.covariance, cov) / frob(cov), 1e-11)
        self.assertLess(rms_diff(res.first_order_covariance, e_ll) / frob(e_ll), 1e-11)

    def test_monte_carlo_of_the_exact_map_for_three_scales(self) -> None:
        """Second order agrees with the simulation within a few standard errors.

        Plain statistics: the mean and the covariance. Control variate: the
        difference ``Cov - J S J^T`` is zero at first order and the second-order
        correction at second order, so it separates the two where the plain
        covariance cannot.
        """
        for seed, scale in enumerate(SCALES, start=20261203):
            samples = slerp_record("target", scale)
            res = expansion("slerp", "target", scale)
            mc = monte_carlo(exact_map(samples, "slerp", 0.4), res, 1000, seed)
            with self.subTest(scale=scale):
                mean_z = max(
                    abs(mc.mean[a] - res.mean[a]) / mc.mean_se[a] for a in range(3)
                )
                cov_z = max(
                    abs(mc.covariance[a][b] - res.covariance[a][b])
                    / mc.covariance_se[a][b]
                    for a in range(3)
                    for b in range(3)
                )
                diff_z2 = max(
                    abs(
                        mc.delta[a][b]
                        - (res.covariance[a][b] - res.first_order_covariance[a][b])
                    )
                    / mc.delta_se[a][b]
                    for a in range(3)
                    for b in range(3)
                )
                self.assertLess(mean_z, 4.0)
                self.assertLess(cov_z, 4.0)
                self.assertLess(diff_z2, 4.0)
                if scale >= 0.1:
                    # the first-order mean (zero) and covariance are rejected
                    mean_z1 = max(abs(mc.mean[a]) / mc.mean_se[a] for a in range(3))
                    diff_z1 = max(
                        abs(mc.delta[a][b]) / mc.delta_se[a][b]
                        for a in range(3)
                        for b in range(3)
                    )
                    self.assertGreater(mean_z1, 3.0)
                    self.assertGreater(diff_z1, 8.0)
                    self.assertGreater(diff_z1, 5.0 * diff_z2)

    def test_monte_carlo_source_frame_and_squad(self) -> None:
        """Source-frame slerp and target-frame squad against the simulation."""
        cases = (("slerp", "source", 0.3, 1200), ("squad", "target", 0.2, 600))
        for kind, frame, scale, pairs in cases:
            samples = record_of(kind, frame, scale)
            res = expansion(kind, frame, scale)
            mc = monte_carlo(exact_map(samples, kind, time_of(kind)), res, pairs, 99)
            with self.subTest(kind=kind, frame=frame):
                mean_z = max(
                    abs(mc.mean[a] - res.mean[a]) / mc.mean_se[a] for a in range(3)
                )
                diff_z2 = max(
                    abs(
                        mc.delta[a][b]
                        - (res.covariance[a][b] - res.first_order_covariance[a][b])
                    )
                    / mc.delta_se[a][b]
                    for a in range(3)
                    for b in range(3)
                )
                mean_z1 = max(abs(mc.mean[a]) / mc.mean_se[a] for a in range(3))
                diff_z1 = max(
                    abs(mc.delta[a][b]) / mc.delta_se[a][b]
                    for a in range(3)
                    for b in range(3)
                )
                self.assertLess(mean_z, 4.0)
                self.assertLess(diff_z2, 4.0)
                self.assertGreater(mean_z1, 3.0)
                self.assertGreater(diff_z1, 8.0)

    def test_gauss_hermite_of_the_exact_map_closer_at_second_order(self) -> None:
        """Quadrature of the exact map (four nodes per dimension) at scale 0.3."""
        samples = slerp_record("target", 0.3)
        res = expansion("slerp", "target", 0.3)
        assert samples.covariance is not None
        exact = exact_map(samples, "slerp", 0.4)
        mean, cov = hermite_moments(exact, samples.covariance, 4)
        first = rms_diff(res.first_order_covariance, cov) / frob(cov)
        second = rms_diff(res.covariance, cov) / frob(cov)
        self.assertGreater(first, 1e-2)
        self.assertLess(second, 3e-3)
        self.assertLess(second, first / 8.0)
        mean_first = math.sqrt(sum(m * m for m in mean))
        mean_second = math.sqrt(
            sum((m - p) ** 2 for m, p in zip(mean, res.mean, strict=True))
        )
        self.assertLess(mean_second, mean_first / 8.0)

    def test_expansion_is_useless_at_a_large_error_scale(self) -> None:
        """The simulated covariance is more than 20 percent off at scale 0.8.

        This is a check of the stated limit (a claim about range), not of the
        formula, which the derivative and quadrature tests check.
        """
        scale = 0.8
        samples = slerp_record("target", scale)
        res = interpolate_attitude_second_order(samples, 0.4)
        mc = monte_carlo(exact_map(samples, "slerp", 0.4), res, 1500, 5)
        gap = rms_diff(res.covariance, mc.covariance) / frob(mc.covariance)
        self.assertGreater(gap, 0.2)

    def test_closeness_to_pi_is_not_detected(self) -> None:
        """Blind spot: at a relative angle of 3.0 rad the ratio stays small.

        With errors of about 0.1 rad the shorter-arc logarithm flips for a
        sizeable share of the draws, so the simulated covariance is many times
        the polynomial one while ``curvature_ratio`` is as small as for a safe
        record. The module does not guard against this; the test documents it.
        """
        first = Quaternion.from_euler_zyx(0.2, -0.3, 0.1)
        second = Quaternion.from_rotation_vector((3.0, 0.0, 0.0)) * first
        samples = SampledAttitude(
            "a", "b", (0.0, 1.0), (first, second), scaled_lower(6, 0.1)
        )
        res = interpolate_attitude_second_order(samples, 0.5)
        mc = monte_carlo(exact_map(samples, "slerp", 0.5), res, 1500, 3)
        trace_mc = sum(mc.covariance[i][i] for i in range(3))
        trace_poly = sum(res.covariance[i][i] for i in range(3))
        self.assertLess(res.curvature_ratio, 0.01)
        self.assertGreater(trace_mc, 10.0 * trace_poly)

    def test_squad_of_two_samples_equals_the_slerp_expansion(self) -> None:
        """With two samples both control points are the samples: squad is slerp."""
        samples = slerp_record("source", 0.2)
        a = interpolate_attitude_second_order(samples, 0.4)
        b = squad_attitude_second_order(samples, 0.4)
        for pa, pb in zip(a.taylor, b.taylor, strict=True):
            monos = set(pa) | set(pb)
            self.assertLess(
                max(abs(pa.get(m, 0.0) - pb.get(m, 0.0)) for m in monos), 1e-12
            )
        self.assertLess(
            rms_diff(a.covariance, b.covariance) / frob(a.covariance), 1e-12
        )

    def test_exact_samples_and_evaluation_of_the_polynomial(self) -> None:
        """Without a covariance the moments are zero and the polynomial remains."""
        base = slerp_record("target", 0.1)
        samples = SampledAttitude("a", "b", base.times, base.quaternions)
        res = interpolate_attitude_second_order(samples, 0.4)
        self.assertEqual(res.mean, (0.0, 0.0, 0.0))
        self.assertEqual(frob(res.covariance), 0.0)
        self.assertEqual(res.curvature_ratio, 0.0)
        self.assertGreater(
            max(abs(v) for h in res.hessians() for r in h for v in r), 1e-3
        )
        with self.assertRaises(ValueError):
            res.error([0.0] * 5)

    def test_refusals(self) -> None:
        """A time outside the record and a relative angle of pi are refused."""
        samples = slerp_record("target", 0.1)
        with self.assertRaises(ValueError):
            interpolate_attitude_second_order(samples, 1.5)
        with self.assertRaises(ValueError):
            squad_attitude_second_order(squad_record("target", 0.2), -0.1)
        flip = SampledAttitude(
            "a",
            "b",
            (0.0, 1.0),
            (
                Quaternion.from_rotation_vector((0.0, 0.0, 0.0)),
                Quaternion.from_rotation_vector((math.pi, 0.0, 0.0)),
            ),
            scaled_lower(6, 0.1),
        )
        with self.assertRaises(ValueError):
            interpolate_attitude_second_order(flip, 0.5)


if __name__ == "__main__":
    unittest.main()
