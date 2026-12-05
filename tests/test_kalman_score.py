"""Tests for the exact score of the Kalman innovation likelihood.

The routine under test is ``StateSpaceObservationModel.log_likelihood`` and
``.score`` (the tangent recursions of the filter, ADR-0278) together with the
dual-number derivative callables of ADR-0356. The independent oracles are
written here and share no code with the filter:

- ``dense_exact``: the readings are one Gaussian vector ``N(mu, Sigma)`` with
  ``mu_t = H F^t m_0`` and ``Sigma_ts = H F^(t-s) V_s H' + R delta`` (``V_s``
  the state covariance at ``s``). Every model number is an exact rational (a
  float is converted without rounding) and a value-and-derivative pair of
  fractions carries the derivative through the Gaussian elimination, so
  ``log det`` and ``r' Sigma^-1 r`` have exact derivatives and the score is
  ``-1/2 (d det / det + d q)``;
- ``hand_scalar``: one reading of a scalar model, ``S = p_0 + q + r``, written
  out by hand;
- ``random_walk``: the scalar random walk plus noise, whose stacked covariance
  is ``p_0 + q min(s, t) + r delta`` in closed form;
- ``central_differences`` with a step study and a Taylor slope near 2;
- ``score_simulation``: mean zero and covariance equal to the information over
  seeded records, with a bound of four Monte Carlo standard errors fixed
  before the run;
- ``design_oracle``: ``design.state_space_fisher_information`` where the
  parameters are the initial state of a model with a flat prior.

References:
    [EQ-FILT-KF-004], [EQ-FILT-KF-006], [EQ-MEAS-DES-090], [EQ-MEAS-DES-091],
    [EQ-MEAS-DES-092].

"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction

from uncertis.inverse.filtering import (
    StateSpaceObservationModel,
    dual_matrix_derivatives,
    dual_vector_derivatives,
)
from uncertis.measurement.design import (
    LinearStateSpaceModel,
    state_space_fisher_information,
)
from uncertis.numerics import AutodiffUnsupportedError, Dual, admath

Rows = list[list[object]]
LOG_TWO_PI = math.log(2.0 * math.pi)


class FDual:
    """An exact rational value with its exact derivatives.

    Attributes:
        v: Value as a fraction.
        d: One derivative per parameter, as fractions.

    References:
        [EQ-FILT-KF-006]. The product rule.

    """

    def __init__(self, value: object, derivatives: Sequence[object]) -> None:
        """Store the value and the derivatives as fractions.

        Args:
            value: Number convertible to a fraction.
            derivatives: One number per parameter.

        References:
            [EQ-FILT-KF-006]. No mathematical equation is evaluated.

        """
        self.v = Fraction(value)  # type: ignore[arg-type]
        self.d = tuple(Fraction(x) for x in derivatives)  # type: ignore[arg-type]

    @staticmethod
    def lift(other: object, size: int) -> FDual:
        """Return a constant pair (derivative zero) for a plain number.

        Args:
            other: Number or pair.
            size: Number of parameters.

        Returns:
            The pair.

        References:
            [EQ-FILT-KF-006]. No mathematical equation is evaluated.

        """
        if isinstance(other, FDual):
            return other
        return FDual(other, (0,) * size)

    def __add__(self, other: object) -> FDual:
        """Return the sum.

        References:
            [EQ-FILT-KF-006]. The sum rule.

        """
        o = FDual.lift(other, len(self.d))
        return FDual(self.v + o.v, [a + b for a, b in zip(self.d, o.d, strict=True)])

    __radd__ = __add__

    def __neg__(self) -> FDual:
        """Return the negative.

        References:
            [EQ-FILT-KF-006]. The sum rule.

        """
        return FDual(-self.v, [-a for a in self.d])

    def __sub__(self, other: object) -> FDual:
        """Return the difference.

        References:
            [EQ-FILT-KF-006]. The sum rule.

        """
        return self + (-FDual.lift(other, len(self.d)))

    def __rsub__(self, other: object) -> FDual:
        """Return ``other - self``.

        References:
            [EQ-FILT-KF-006]. The sum rule.

        """
        return FDual.lift(other, len(self.d)) + (-self)

    def __mul__(self, other: object) -> FDual:
        """Return the product.

        References:
            [EQ-FILT-KF-006]. The product rule.

        """
        o = FDual.lift(other, len(self.d))
        return FDual(
            self.v * o.v,
            [self.v * b + a * o.v for a, b in zip(self.d, o.d, strict=True)],
        )

    __rmul__ = __mul__

    def __truediv__(self, other: object) -> FDual:
        """Return the quotient.

        References:
            [EQ-FILT-KF-006]. The quotient rule.

        """
        o = FDual.lift(other, len(self.d))
        return FDual(
            self.v / o.v,
            [
                (a * o.v - self.v * b) / (o.v * o.v)
                for a, b in zip(self.d, o.d, strict=True)
            ],
        )


def seed(theta: Sequence[float]) -> list[FDual]:
    """Return the parameters as exact pairs with unit derivatives.

    Args:
        theta: Parameter values.

    Returns:
        One pair per parameter.

    References:
        [EQ-FILT-KF-006]. No mathematical equation is evaluated.

    """
    p = len(theta)
    return [
        FDual(t, [1 if j == i else 0 for j in range(p)]) for i, t in enumerate(theta)
    ]


def mm(a: Rows, b: Rows) -> Rows:
    """Return the product of two matrices of numbers or pairs.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        ``A B``.

    References:
        [EQ-FILT-KF-004]. The matrix product.

    """
    out: Rows = []
    for row in a:
        new: list[object] = []
        for j in range(len(b[0])):
            total: object = 0
            for k, x in enumerate(row):
                total = total + x * b[k][j]  # type: ignore[operator]
            new.append(total)
        out.append(new)
    return out


def tr(a: Rows) -> Rows:
    """Return the transpose.

    Args:
        a: Matrix.

    Returns:
        The transpose.

    References:
        [EQ-FILT-KF-004]. No mathematical equation is evaluated.

    """
    return [list(c) for c in zip(*a, strict=True)]


def madd(a: Rows, b: Rows) -> Rows:
    """Return the sum of two matrices.

    Args:
        a: Matrix.
        b: Matrix of the same shape.

    Returns:
        ``A + B``.

    References:
        [EQ-FILT-KF-004]. The matrix sum.

    """
    return [
        [x + y for x, y in zip(r, s, strict=True)] for r, s in zip(a, b, strict=True)
    ]  # type: ignore[operator]


def gauss(sigma: Rows, rhs: list[object]) -> tuple[list[object], object]:
    """Solve ``Sigma z = rhs`` and return ``z`` and ``det Sigma`` exactly.

    Plain elimination without pivoting (the matrix is positive definite).

    Args:
        sigma: Square matrix of pairs.
        rhs: Right-hand side of pairs.

    Returns:
        The solution and the determinant.

    References:
        [EQ-FILT-KF-004]. Gaussian elimination.

    """
    n = len(sigma)
    a = [list(r) + [rhs[i]] for i, r in enumerate(sigma)]
    det: object = 1
    for c in range(n):
        pivot = a[c][c]
        det = det * pivot  # type: ignore[operator]
        for r in range(c + 1, n):
            factor = a[r][c] / pivot  # type: ignore[operator]
            for k in range(c, n + 1):
                a[r][k] = a[r][k] - factor * a[c][k]  # type: ignore[operator]
    z: list[object] = [0] * n
    for r in range(n - 1, -1, -1):
        total = a[r][n]
        for k in range(r + 1, n):
            total = total - a[r][k] * z[k]  # type: ignore[operator]
        z[r] = total / a[r][r]  # type: ignore[operator]
    return z, det


Build = Callable[[Sequence[object]], tuple[Rows, Rows, Rows, Rows, list[object], Rows]]


def dense_parts(
    build: Build,
    theta: Sequence[float],
    data: Sequence[Sequence[float] | None],
) -> tuple[Rows, list[object], list[object]]:
    """Return the stacked covariance, mean and residual with exact derivatives.

    Args:
        build: Parameters to ``(F, Q, H, R, m_0, P_0)``.
        theta: Parameter values (floats, taken as exact rationals).
        data: One observation or ``None`` per step.

    Returns:
        ``Sigma``, ``mu`` and ``y - mu`` of the observed steps, as pairs.

    References:
        [EQ-FILT-KF-004], [EQ-FILT-KF-006]. The mean ``H F^t m_0`` and the
        covariance ``H F^(t-s) V_s H' + R delta`` of the stacked readings.

    """
    f, q, h, r, m0, p0 = build(seed(theta))
    steps = len(data)
    n = len(f)
    powers: list[Rows] = [[[1 if i == j else 0 for j in range(n)] for i in range(n)]]
    for _ in range(steps):
        powers.append(mm(f, powers[-1]))
    v = [p0]
    for _ in range(steps):
        v.append(madd(mm(mm(f, v[-1]), tr(f)), q))
    observed = [t for t in range(1, steps + 1) if data[t - 1] is not None]
    blocks: dict[tuple[int, int], Rows] = {}
    for t in observed:
        for s in observed:
            if s > t:
                continue
            block = mm(mm(mm(h, powers[t - s]), v[s]), tr(h))
            if s == t:
                block = madd(block, r)
            blocks[(t, s)] = block
    m = len(h)
    size = m * len(observed)
    sigma: Rows = [[0] * size for _ in range(size)]
    for a, t in enumerate(observed):
        for b, s in enumerate(observed):
            src = blocks[(t, s)] if s <= t else tr(blocks[(s, t)])
            for i in range(m):
                for j in range(m):
                    sigma[a * m + i][b * m + j] = src[i][j]
    resid: list[object] = []
    mu: list[object] = []
    for t in observed:
        mean = mm(mm(h, powers[t]), [[x] for x in m0])
        row = data[t - 1]
        assert row is not None
        mu.extend(FDual.lift(mean[i][0], len(theta)) for i in range(m))
        resid.extend(Fraction(y) - mean[i][0] for i, y in enumerate(row))  # type: ignore[operator]
    return sigma, mu, resid


def dense_exact(
    build: Build,
    theta: Sequence[float],
    data: Sequence[Sequence[float] | None],
) -> tuple[float, list[float]]:
    """Return the log-likelihood and the exact score of the stacked Gaussian.

    Args:
        build: Parameters to ``(F, Q, H, R, m_0, P_0)``.
        theta: Parameter values (floats, taken as exact rationals).
        data: One observation or ``None`` per step.

    Returns:
        ``log N(y; mu, Sigma)`` and its gradient.

    References:
        [EQ-FILT-KF-004], [EQ-FILT-KF-006]. The Gaussian density of the stacked
        readings and the product rule through ``log det`` and the quadratic
        form.

    """
    sigma, _, resid = dense_parts(build, theta, data)
    size = len(sigma)
    z, det = gauss(sigma, resid)
    quad: object = 0
    for a, b in zip(resid, z, strict=True):
        quad = quad + a * b  # type: ignore[operator]
    assert isinstance(det, FDual) and isinstance(quad, FDual)
    value = -0.5 * (size * LOG_TWO_PI + math.log(float(det.v)) + float(quad.v))
    score = [
        -0.5 * (float(dd / det.v) + float(dq))
        for dd, dq in zip(det.d, quad.d, strict=True)
    ]
    return value, score


def dense_information(
    build: Build,
    theta: Sequence[float],
    data: Sequence[Sequence[float] | None],
) -> list[list[float]]:
    """Return the Fisher information of the stacked Gaussian.

    ``I_ij = mu_i' Sigma^-1 mu_j + 1/2 tr(Sigma^-1 Sigma_i Sigma^-1 Sigma_j)``
    with the derivatives of ``mu`` and ``Sigma`` exact fractions.

    Args:
        build: Parameters to ``(F, Q, H, R, m_0, P_0)``.
        theta: Parameter values.
        data: One observation or ``None`` per step (the values are unused).

    Returns:
        The ``p`` by ``p`` information.

    References:
        [EQ-MEAS-DES-091]. The information of a Gaussian vector with
        parameter-dependent mean and covariance.

    """
    sigma, mu, _ = dense_parts(build, theta, data)
    size = len(sigma)
    p = len(theta)
    values = [[FDual.lift(x, p).v for x in row] for row in sigma]
    columns = [
        gauss(values, [Fraction(1 if i == j else 0) for i in range(size)])[0]
        for j in range(size)
    ]
    inverse = [[columns[j][i] for j in range(size)] for i in range(size)]
    d_sigma = [
        [[FDual.lift(sigma[r][c], p).d[i] for c in range(size)] for r in range(size)]
        for i in range(p)
    ]
    d_mu = [[FDual.lift(x, p).d[i] for x in mu] for i in range(p)]
    zero = Fraction(0)
    left = [mm(inverse, d_sigma[i]) for i in range(p)]  # type: ignore[arg-type]
    out = []
    for i in range(p):
        row = []
        for j in range(p):
            quad = sum(
                (
                    d_mu[i][r] * inverse[r][c] * d_mu[j][c]
                    for r in range(size)
                    for c in range(size)
                ),
                zero,
            )
            trace = sum(
                (
                    left[i][r][c] * left[j][c][r]
                    for r in range(size)
                    for c in range(size)
                ),
                zero,
            )
            row.append(float(quad + trace / 2))
        out.append(row)
    return out


def build_a(t: Sequence[object]) -> tuple[Rows, Rows, Rows, Rows, list[object], Rows]:
    """Return the scalar model with six parameters ``(a, q, r, h, m0, p0)``.

    Args:
        t: Parameters.

    Returns:
        ``(F, Q, H, R, m_0, P_0)``.

    References:
        [EQ-FILT-SSM-001]. No mathematical equation is evaluated.

    """
    return [[t[0]]], [[t[1]]], [[t[3]]], [[t[2]]], [t[4]], [[t[5]]]


def build_b(t: Sequence[object]) -> tuple[Rows, Rows, Rows, Rows, list[object], Rows]:
    """Return a two-state model with parameters ``(a, b, q, r, h2, m01, p02)``.

    Args:
        t: Parameters.

    Returns:
        ``(F, Q, H, R, m_0, P_0)``.

    References:
        [EQ-FILT-SSM-001]. No mathematical equation is evaluated.

    """
    return (
        [[t[0], 0.5], [0.0, t[1]]],
        [[t[2], 0.0], [0.0, 0.1]],
        [[1.0, t[4]]],
        [[t[3]]],
        [t[5], 0.0],
        [[1.0, 0.0], [0.0, t[6]]],
    )


def build_c(t: Sequence[object]) -> tuple[Rows, Rows, Rows, Rows, list[object], Rows]:
    """Return a three-state, two-reading model, parameters ``(a, q, r, g, m0)``.

    Args:
        t: Parameters.

    Returns:
        ``(F, Q, H, R, m_0, P_0)``.

    References:
        [EQ-FILT-SSM-001]. No mathematical equation is evaluated.

    """
    return (
        [[t[0], 0.3, 0.0], [0.0, 0.6, t[3]], [0.1, 0.0, 0.5]],
        [[t[1], 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.02]],
        [[1.0, 0.0, 0.2], [0.0, 1.0, 0.0]],
        [[t[2], 0.0], [0.0, 0.2]],
        [t[4], 0.0, 0.1],
        [[1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.25]],
    )


CASES = {
    "A": (
        build_a,
        (0.8, 0.3, 0.5, 1.2, 0.25, 0.7),
        [[0.4], [0.9], [-0.3], [0.6]],
    ),
    "B": (
        build_b,
        (0.9, 0.7, 0.4, 0.6, 0.8, 0.3, 0.5),
        [[0.5], None, [1.1], None, [0.2]],
    ),
    "D": (
        build_b,
        (0.9, 0.7, 0.4, 0.6, 0.8, 0.3, 0.5),
        [None, [0.5], [1.1], [0.7], None],
    ),
    "C": (
        build_c,
        (0.7, 0.3, 0.4, 0.5, 0.2),
        [[0.3, -0.2], [0.8, 0.1], None, [0.5, 0.4], [-0.1, 0.2], [0.6, -0.3]],
    ),
}


def model_of(
    build: Build, count: int, *, dual: bool, step: float = 1e-6
) -> StateSpaceObservationModel:
    """Return the library model of a builder, with dual or central derivatives.

    Args:
        build: Parameters to the six objects.
        count: Number of parameters.
        dual: Use ``dual_matrix_derivatives`` and ``dual_vector_derivatives``.
        step: Relative step of the central differences.

    Returns:
        The model.

    References:
        [EQ-MEAS-DES-090], [EQ-FILT-KF-006]. No mathematical equation is
        evaluated.

    """

    def part(k: int) -> Callable[[Sequence[float]], object]:
        """Return the ``k``-th object as a function of the parameters.

        Args:
            k: Index into ``(F, Q, H, R, m_0, P_0)``.

        Returns:
            The function.

        References:
            [EQ-MEAS-DES-090]. No mathematical equation is evaluated.

        """
        return lambda t: build(t)[k]

    def exact(k: int) -> Callable[[Sequence[float]], object] | None:
        """Return the dual derivative function of object ``k``, or ``None``.

        Args:
            k: Index into ``(F, Q, H, R, m_0, P_0)``.

        Returns:
            The function.

        References:
            [EQ-FILT-KF-006]. No mathematical equation is evaluated.

        """
        if not dual:
            return None
        if k == 4:
            return dual_vector_derivatives(part(k), count)  # type: ignore[arg-type]
        return dual_matrix_derivatives(part(k), count)  # type: ignore[arg-type]

    return StateSpaceObservationModel(
        part(0),  # type: ignore[arg-type]
        part(1),  # type: ignore[arg-type]
        part(3),  # type: ignore[arg-type]
        part(2),  # type: ignore[arg-type]
        part(4),  # type: ignore[arg-type]
        part(5),  # type: ignore[arg-type]
        count,
        transition_derivatives=exact(0),  # type: ignore[arg-type]
        process_covariance_derivatives=exact(1),  # type: ignore[arg-type]
        observation_covariance_derivatives=exact(3),  # type: ignore[arg-type]
        observation_matrix_derivatives=exact(2),  # type: ignore[arg-type]
        initial_mean_derivatives=exact(4),  # type: ignore[arg-type]
        initial_covariance_derivatives=exact(5),  # type: ignore[arg-type]
        step=step,
    )


class DenseOracleTests(unittest.TestCase):
    """The filter route against the stacked Gaussian with exact derivatives."""

    def test_dual_route_matches_dense_to_1e12(self) -> None:
        """Log-likelihood and score from dual derivatives equal the dense route.

        References:
            [EQ-MEAS-DES-092].

        """
        for name, (build, theta, data) in CASES.items():
            with self.subTest(case=name):
                value, score = dense_exact(build, theta, data)
                model = model_of(build, len(theta), dual=True)
                self.assertAlmostEqual(
                    model.log_likelihood(theta, data),
                    value,
                    delta=1e-12 * (1 + abs(value)),
                )
                got = model.score(theta, data)
                for a, b in zip(got, score, strict=True):
                    self.assertAlmostEqual(a, b, delta=1e-12 * (1 + abs(b)))

    def test_central_route_matches_dense_to_1e6(self) -> None:
        """Central differences of the model objects give a score within 1e-6.

        References:
            [EQ-MEAS-DES-092], [EQ-MEAS-DES-090].

        """
        for name, (build, theta, data) in CASES.items():
            with self.subTest(case=name):
                _, score = dense_exact(build, theta, data)
                got = model_of(build, len(theta), dual=False).score(theta, data)
                for a, b in zip(got, score, strict=True):
                    self.assertAlmostEqual(a, b, delta=1e-6 * (1 + abs(b)))

    def test_dual_and_central_derivatives_agree(self) -> None:
        """The dual derivative matrices equal central differences to 1e-8.

        References:
            [EQ-FILT-KF-006].

        """
        for name, (build, theta, _) in CASES.items():
            with self.subTest(case=name):
                a = model_of(build, len(theta), dual=True).derivatives(theta)
                b = model_of(build, len(theta), dual=False).derivatives(theta)
                for obj in (
                    "transition",
                    "process_covariance",
                    "observation_covariance",
                    "observation_matrix",
                    "initial_covariance",
                ):
                    for ma, mb in zip(getattr(a, obj), getattr(b, obj), strict=True):
                        for ra, rb in zip(ma, mb, strict=True):
                            for x, y in zip(ra, rb, strict=True):
                                self.assertAlmostEqual(x, y, delta=1e-8)
                for va, vb in zip(a.initial_mean, b.initial_mean, strict=True):
                    for x, y in zip(va, vb, strict=True):
                        self.assertAlmostEqual(x, y, delta=1e-8)


class DenseInformationTests(unittest.TestCase):
    """The expected information against the stacked Gaussian with exact derivatives."""

    def test_information_matches_dense_to_1e10(self) -> None:
        """Parameters in ``H`` and ``P_0`` (case B) and gaps at steps 1 and 5 (D).

        References:
            [EQ-MEAS-DES-091].

        """
        for name, (build, theta, data) in CASES.items():
            with self.subTest(case=name):
                observed = tuple(t + 1 for t, row in enumerate(data) if row is not None)
                ref = dense_information(build, theta, data)
                got = model_of(build, len(theta), dual=True).information(
                    theta, len(data), observed
                )
                for ra, rb in zip(got, ref, strict=True):
                    for x, y in zip(ra, rb, strict=True):
                        self.assertAlmostEqual(x, y, delta=1e-10 * (1 + abs(y)))


class ExactScalarTests(unittest.TestCase):
    """Scalar models against closed forms in exact fractions."""

    def test_one_reading_closed_form(self) -> None:
        """One reading: ``S = p0 + q + r`` and the three partial derivatives.

        With ``F = H = 1`` and ``e = y - m0`` the score is
        ``d ell / d q = d ell / d r = -1/(2S) + e^2/(2 S^2)``,
        ``d ell / d p0`` the same, and ``d ell / d m0 = e / S``.

        References:
            [EQ-MEAS-DES-092].

        """
        q, r, p0, m0, y = (
            Fraction(3, 10),
            Fraction(1, 2),
            Fraction(7, 10),
            Fraction(1, 4),
            Fraction(9, 10),
        )
        s = p0 + q + r
        e = y - m0
        common = -1 / (2 * s) + e * e / (2 * s * s)
        expected = (common, common, common, e / s)
        model = StateSpaceObservationModel(
            [[1.0]],
            lambda t: [[t[0]]],
            lambda t: [[t[1]]],
            [[1.0]],
            lambda t: [t[3]],
            lambda t: [[t[2]]],
            4,
            process_covariance_derivatives=dual_matrix_derivatives(
                lambda t: [[t[0]]], 4
            ),
            observation_covariance_derivatives=dual_matrix_derivatives(
                lambda t: [[t[1]]], 4
            ),
            initial_mean_derivatives=dual_vector_derivatives(lambda t: [t[3]], 4),
            initial_covariance_derivatives=dual_matrix_derivatives(
                lambda t: [[t[2]]], 4
            ),
        )
        theta = (float(q), float(r), float(p0), float(m0))
        got = model.score(theta, [[float(y)]])
        # the float inputs are the binary values, so compare to the exact value
        # of the fractions built from those floats
        qx, rx, px, mx, yx = (Fraction(v) for v in (*theta, float(y)))
        sx = px + qx + rx
        ex = yx - mx
        cx = -1 / (2 * sx) + ex * ex / (2 * sx * sx)
        for a, b in zip(got, (cx, cx, cx, ex / sx), strict=True):
            self.assertAlmostEqual(a, float(b), delta=1e-14)
        for a, b in zip(got, expected, strict=True):
            self.assertAlmostEqual(a, float(b), delta=1e-14)

    def test_random_walk_exact_fractions(self) -> None:
        """Random walk plus noise, three readings, exact ``det`` and quadratic form.

        The stacked covariance is ``p0 + q min(s, t) + r delta`` and the mean
        is ``m0``; ``det`` and ``r' Sigma^-1 r`` come from fraction arithmetic
        with exact derivatives in ``q``, ``r``, ``p0`` and ``m0``.

        References:
            [EQ-FILT-KF-004], [EQ-MEAS-DES-092].

        """
        theta = (0.25, 0.5, 0.75, 0.125)
        ys = (0.5, 1.25, 0.25)
        qd, rd, pd, md = seed(theta)
        sigma: Rows = [
            [pd + qd * min(s, t) + (rd if s == t else 0) for s in (1, 2, 3)]
            for t in (1, 2, 3)
        ]
        resid: list[object] = [Fraction(y) - md for y in ys]
        z, det = gauss(sigma, resid)
        quad: object = 0
        for a, b in zip(resid, z, strict=True):
            quad = quad + a * b  # type: ignore[operator]
        assert isinstance(det, FDual) and isinstance(quad, FDual)
        value = -0.5 * (3 * LOG_TWO_PI + math.log(float(det.v)) + float(quad.v))
        score = [
            -0.5 * float(dd / det.v + dq) for dd, dq in zip(det.d, quad.d, strict=True)
        ]
        model = StateSpaceObservationModel(
            [[1.0]],
            lambda t: [[t[0]]],
            lambda t: [[t[1]]],
            [[1.0]],
            lambda t: [t[3]],
            lambda t: [[t[2]]],
            4,
            process_covariance_derivatives=dual_matrix_derivatives(
                lambda t: [[t[0]]], 4
            ),
            observation_covariance_derivatives=dual_matrix_derivatives(
                lambda t: [[t[1]]], 4
            ),
            initial_mean_derivatives=dual_vector_derivatives(lambda t: [t[3]], 4),
            initial_covariance_derivatives=dual_matrix_derivatives(
                lambda t: [[t[2]]], 4
            ),
        )
        data = [[y] for y in ys]
        self.assertAlmostEqual(model.log_likelihood(theta, data), value, delta=1e-13)
        for a, b in zip(model.score(theta, data), score, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-13 * (1 + abs(b)))


class FiniteDifferenceTests(unittest.TestCase):
    """Central differences of the log-likelihood with a step study."""

    def test_taylor_slope_is_two(self) -> None:
        """The central-difference error shrinks like ``h^2`` (slope 1.8 to 2.2).

        References:
            [EQ-MEAS-DES-092].

        """
        build, theta, data = CASES["A"]
        model = model_of(build, len(theta), dual=True)
        score = model.score(theta, data)
        steps = (0.2, 0.1, 0.05, 0.025)
        for i in range(len(theta)):
            errors = []
            for h in steps:
                up = list(theta)
                down = list(theta)
                up[i] += h
                down[i] -= h
                fd = (
                    model.log_likelihood(up, data) - model.log_likelihood(down, data)
                ) / (2 * h)
                errors.append(abs(fd - score[i]))
            if i == 4:
                # the log-likelihood is quadratic in the prior mean, so the
                # central difference is exact up to rounding
                self.assertLess(max(errors), 1e-12)
                continue
            self.assertTrue(all(e > 1e-8 for e in errors))
            slopes = [
                math.log(errors[k] / errors[k + 1]) / math.log(steps[k] / steps[k + 1])
                for k in range(len(steps) - 1)
            ]
            self.assertGreater(sum(slopes) / len(slopes), 1.8)
            self.assertLess(sum(slopes) / len(slopes), 2.2)


class ScoreMomentTests(unittest.TestCase):
    """Mean zero and covariance equal to the information over seeded records."""

    def test_mean_zero_and_information_with_missing_readings(self) -> None:
        """Preregistered bound: every moment within four Monte Carlo errors.

        References:
            [EQ-MEAS-DES-091], [EQ-MEAS-DES-092].

        """

        def build(
            t: Sequence[object],
        ) -> tuple[Rows, Rows, Rows, Rows, list[object], Rows]:
            """Return the scalar model with parameters ``(a, q, r)``.

            Args:
                t: Parameters.

            Returns:
                ``(F, Q, H, R, m_0, P_0)``.

            References:
                [EQ-FILT-SSM-001]. No mathematical equation is evaluated.

            """
            return [[t[0]]], [[t[1]]], [[1.0]], [[t[2]]], [0.0], [[1.0]]

        theta = (0.8, 0.3, 0.5)
        schedule = (1, 2, 4, 5)
        model = model_of(build, 3, dual=True)
        info = model.information(theta, 5, schedule)
        count = 800
        draws = [
            model.score(theta, model.simulate(theta, 5, schedule, seed=9100 + k))
            for k in range(count)
        ]
        for i in range(3):
            values = [d[i] for d in draws]
            mean = math.fsum(values) / count
            se = math.sqrt(
                math.fsum((v - mean) ** 2 for v in values) / (count - 1) / count
            )
            self.assertLess(abs(mean), 4.0 * se)
            for j in range(i, 3):
                prod = [d[i] * d[j] for d in draws]
                est = math.fsum(prod) / count
                se_ij = math.sqrt(
                    math.fsum((v - est) ** 2 for v in prod) / (count - 1) / count
                )
                self.assertLess(abs(est - info[i][j]), 4.0 * se_ij)


class MissingReadingTests(unittest.TestCase):
    """A step without a reading skips the update."""

    def test_all_missing_gives_zero_score(self) -> None:
        """No reading: log-likelihood 0 and a zero score.

        References:
            [EQ-MEAS-DES-092].

        """
        build, theta, _ = CASES["B"]
        model = model_of(build, len(theta), dual=True)
        record = [None, None, None]
        self.assertEqual(model.log_likelihood(theta, record), 0.0)
        self.assertEqual(model.score(theta, record), (0.0,) * len(theta))

    def test_gaps_change_the_score_as_the_dense_route_says(self) -> None:
        """The same data with and without a gap give different, dense-exact scores.

        References:
            [EQ-MEAS-DES-092].

        """
        build, theta, _ = CASES["B"]
        model = model_of(build, len(theta), dual=True)
        full = [[0.5], [0.3], [1.1], [0.7], [0.2]]
        gap = [[0.5], [0.3], None, [0.7], [0.2]]
        s_full = model.score(theta, full)
        s_gap = model.score(theta, gap)
        self.assertGreater(
            max(abs(a - b) for a, b in zip(s_full, s_gap, strict=True)), 1e-3
        )
        _, dense = dense_exact(build, theta, gap)
        for a, b in zip(s_gap, dense, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-12 * (1 + abs(b)))


class DesignOracleTests(unittest.TestCase):
    """The expected information against ``design.state_space_fisher_information``."""

    def test_initial_state_information_equals_design(self) -> None:
        """Parameters ``theta = x_0`` with a flat prior: both give ``J' C^-1 J``.

        The design routine builds the stacked readings ``J x_0 + noise`` with
        no Kalman step; the filter route differentiates the recursions. Sample
        ``t`` of the design is the reading at step ``t`` here.

        References:
            [EQ-MEAS-DES-091], [EQ-MEAS-DES-021].

        """
        a = [[0.9, 0.2], [-0.1, 0.8]]
        h = [1.0, 0.5]
        q = [[0.04, 0.01], [0.01, 0.09]]
        sigma2 = 0.25
        design = LinearStateSpaceModel(a, h, sigma2, q, 2)
        model = StateSpaceObservationModel(
            a,
            q,
            [[sigma2]],
            [h],
            lambda t: [t[0], t[1]],
            [[0.0, 0.0], [0.0, 0.0]],
            2,
            initial_mean_derivatives=dual_vector_derivatives(lambda t: [t[0], t[1]], 2),
        )
        theta = (0.4, -0.3)
        for steps, observed in ((4, None), (5, (1, 3, 4)), (4, (2, 4))):
            with self.subTest(observed=observed):
                got = model.information(theta, steps, observed)
                times = tuple(range(1, steps + 1)) if observed is None else observed
                ref = state_space_fisher_information(
                    design, steps + 1, times=times, offset_variance=0.0
                ).information
                for ra, rb in zip(got, ref, strict=True):
                    for x, y in zip(ra, rb, strict=True):
                        self.assertAlmostEqual(x, y, delta=1e-10 * (1 + abs(y)))


class RefusalTests(unittest.TestCase):
    """Wrong shapes, non-finite values and a refused innovation matrix."""

    def scalar(self, **kw: object) -> StateSpaceObservationModel:
        """Return a scalar model with parameters ``(a, q, r)``.

        Args:
            **kw: Overrides of the constructor arguments.

        Returns:
            The model.

        References:
            [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

        """
        args: dict[str, object] = {
            "transition": lambda t: [[t[0]]],
            "process_covariance": lambda t: [[t[1]]],
            "observation_covariance": lambda t: [[t[2]]],
            "observation_matrix": [[1.0]],
            "initial_mean": [0.0],
            "initial_covariance": [[1.0]],
            "n_parameters": 3,
        }
        args.update(kw)
        return StateSpaceObservationModel(**args)  # type: ignore[arg-type]

    def test_record_refusals(self) -> None:
        """Wrong length, non-finite entry, empty record, wrong ``theta``.

        References:
            [EQ-MEAS-DES-092].

        """
        model = self.scalar()
        theta = (0.8, 0.3, 0.5)
        with self.assertRaises(ValueError):
            model.score(theta, [[0.1, 0.2]])
        with self.assertRaises(ValueError):
            model.score(theta, [[math.nan]])
        with self.assertRaises(ValueError):
            model.score(theta, [])
        with self.assertRaises(ValueError):
            model.score((0.8, 0.3), [[0.1]])
        with self.assertRaises(ValueError):
            model.score((0.8, math.inf, 0.5), [[0.1]])
        with self.assertRaises(ValueError):
            model.score((0.8, 0.3, -0.5), [[0.1]])

    def test_derivative_shapes_are_named(self) -> None:
        """A derivative of the wrong shape or count is refused with its name.

        Before ADR-0356 these raised an internal ``zip`` message.

        References:
            [EQ-MEAS-DES-090].

        """
        theta = (0.8, 0.3, 0.5)
        one = [[0.1]]
        zero = [[0.0]]
        for bad in ([[1.0, 2.0]], [[1.0], [0.0]], [[1.0, 0.0], [0.0, 0.0]]):
            model = self.scalar(transition_derivatives=lambda t, b=bad: [b, zero, zero])
            with self.assertRaisesRegex(
                ValueError, "transition derivative 0 must have shape 1 by 1"
            ):
                model.score(theta, [[0.1]])
        model = self.scalar(
            process_covariance_derivatives=lambda t: [zero, [[1.0, 0.0]], zero]
        )
        with self.assertRaisesRegex(
            ValueError, "process_covariance derivative 1 must have shape"
        ):
            model.information(theta, 3)
        model = self.scalar(
            initial_mean=lambda t: [t[0]],
            initial_mean_derivatives=lambda t: [[1.0, 2.0], [0.0], [0.0]],
        )
        with self.assertRaisesRegex(
            ValueError, "initial_mean derivative must have length 1"
        ):
            model.score(theta, [[0.1]])
        model = self.scalar(transition_derivatives=lambda t: [one, one])
        with self.assertRaisesRegex(ValueError, "one derivative matrix per parameter"):
            model.score(theta, [[0.1]])
        model = self.scalar(transition_derivatives=lambda t: [[[math.nan]], zero, zero])
        with self.assertRaisesRegex(ValueError, "finite"):
            model.score(theta, [[0.1]])

    def test_refused_innovation_covariance_names_the_step(self) -> None:
        """A predicted covariance that overflows at step 3 is refused there.

        ``F = 1e100`` squares to ``1e200`` and then to infinity; the readings
        at steps 1 and 2 are missing, so the first innovation matrix is the
        one of step 3.

        References:
            [EQ-FILT-KF-004].

        """
        model = StateSpaceObservationModel(
            [[1e100]],
            [[0.0]],
            lambda t: [[t[0]]],
            [[1.0]],
            [0.0],
            [[1.0]],
            1,
        )
        record = [None, None, [0.2]]
        with self.assertRaisesRegex(ValueError, "not positive definite at step 3"):
            model.score((1.0,), record)
        with self.assertRaisesRegex(ValueError, "not positive definite at step 3"):
            model.log_likelihood((1.0,), record)
        with self.assertRaisesRegex(ValueError, "not positive definite at step 3"):
            model.information((1.0,), 3, (3,))


class OverflowAndCallCountTests(unittest.TestCase):
    """Overflow with a step number, and the model-function call counts."""

    def test_infinite_minus_infinite_names_the_step(self) -> None:
        """An overflow that gives ``inf - inf`` in the log-density names the step.

        References:
            [EQ-FILT-KF-004].

        """
        model = StateSpaceObservationModel(
            [[1e200, -1e200], [1e200, 1e200]],
            [[0.0, 0.0], [0.0, 0.0]],
            lambda t: [[t[0]]],
            [[1.0, -1.0]],
            [0.0, 0.0],
            [[1.0, 0.0], [0.0, 1.0]],
            1,
        )
        with self.assertRaisesRegex(ValueError, "at step 1"):
            model.score((1.0,), [[0.2]])

    def test_call_counts_equal_the_base(self) -> None:
        """Central differences call each model function 10 times per ``score``.

        The counts (10, 10, 10 for ``score`` and ``information``; 1 for
        ``log_likelihood``) were measured on commit dea6915b, before the shape
        checks existed.

        References:
            [EQ-MEAS-DES-090].

        """
        calls = {"f": 0, "m": 0, "h": 0}

        def transition(t: Sequence[float]) -> list[list[float]]:
            """Return ``F`` and count the call.

            Args:
                t: Parameters.

            Returns:
                The matrix.

            References:
                [EQ-MEAS-DES-090]. No mathematical equation is evaluated.

            """
            calls["f"] += 1
            return [[t[0]]]

        def mean(t: Sequence[float]) -> list[float]:
            """Return ``m_0`` and count the call.

            Args:
                t: Parameters.

            Returns:
                The vector.

            References:
                [EQ-MEAS-DES-090]. No mathematical equation is evaluated.

            """
            calls["m"] += 1
            return [t[1]]

        def observation(t: Sequence[float]) -> list[list[float]]:
            """Return ``H`` and count the call.

            Args:
                t: Parameters.

            Returns:
                The matrix.

            References:
                [EQ-MEAS-DES-090]. No mathematical equation is evaluated.

            """
            calls["h"] += 1
            return [[1.0 + t[1]]]

        model = StateSpaceObservationModel(
            transition, [[0.3]], [[0.5]], observation, mean, [[1.0]], 2
        )
        model.score((0.8, 0.2), [[0.1], None, [0.3]])
        self.assertEqual(calls, {"f": 10, "m": 10, "h": 10})
        for key in calls:
            calls[key] = 0
        model.information((0.8, 0.2), 3)
        self.assertEqual(calls, {"f": 10, "m": 10, "h": 10})
        for key in calls:
            calls[key] = 0
        model.log_likelihood((0.8, 0.2), [[0.1]])
        self.assertEqual(calls, {"f": 1, "m": 1, "h": 1})


class DualCallableTests(unittest.TestCase):
    """The dual-number derivative callables."""

    def test_values_and_constants(self) -> None:
        """Product rule, a constant entry and a vector function.

        References:
            [EQ-FILT-KF-006].

        """
        mat = dual_matrix_derivatives(
            lambda t: [[t[0] * t[1], 2.0], [t[1] * t[1], 1.0]], 2
        )
        got = mat((3.0, 5.0))
        self.assertEqual(got[0], ((5.0, 0.0), (0.0, 0.0)))
        self.assertEqual(got[1], ((3.0, 0.0), (10.0, 0.0)))
        vec = dual_vector_derivatives(lambda t: [t[0] + t[1], 4.0], 2)
        self.assertEqual(vec((1.0, 2.0)), ((1.0, 0.0), (1.0, 0.0)))

    def test_transcendental_functions_match_central_differences(self) -> None:
        """``exp``, ``log`` and ``tanh`` through the adapter, to 1e-8.

        References:
            [EQ-FILT-KF-006].

        """

        def fun(t: Sequence[float]) -> list[list[float]]:
            """Return a matrix of transcendental functions of two parameters.

            Args:
                t: Parameters.

            Returns:
                A 1 by 3 matrix.

            References:
                [EQ-FILT-KF-006]. No mathematical equation is evaluated.

            """
            return [[admath.exp(t[0] * t[1]), admath.log(t[1]), admath.tanh(t[0])]]

        theta = (0.4, 1.3)
        got = dual_matrix_derivatives(fun, 2)(theta)
        for i in range(2):
            h = 1e-6
            up = list(theta)
            down = list(theta)
            up[i] += h
            down[i] -= h
            for c, (a, b) in enumerate(zip(fun(up)[0], fun(down)[0], strict=True)):
                self.assertAlmostEqual(got[i][0][c], (a - b) / (2 * h), delta=1e-8)

    def test_refusals(self) -> None:
        """Nested duals, ``math`` calls, ragged rows, non-finite values, sizes.

        References:
            [EQ-FILT-KF-006].

        """
        with self.assertRaises(ValueError):
            dual_matrix_derivatives(lambda t: [[t[0]]], 0)
        with self.assertRaises(ValueError):
            dual_vector_derivatives(lambda t: [t[0]], True)  # type: ignore[arg-type]
        nested = dual_matrix_derivatives(lambda t: [[Dual(t[0], (t[0],))]], 1)
        with self.assertRaisesRegex(ValueError, "nested"):
            nested((1.0,))
        used_math = dual_matrix_derivatives(lambda t: [[math.exp(t[0])]], 1)
        with self.assertRaises(AutodiffUnsupportedError):
            used_math((1.0,))
        ragged = dual_matrix_derivatives(lambda t: [[t[0]], [t[0], t[0]]], 1)
        with self.assertRaisesRegex(ValueError, "rectangle"):
            ragged((1.0,))
        infinite = dual_matrix_derivatives(lambda t: [[t[0] * math.inf]], 1)
        with self.assertRaisesRegex(ValueError, "finite"):
            infinite((1.0,))
        with self.assertRaisesRegex(ValueError, "length 1"):
            dual_matrix_derivatives(lambda t: [[t[0]]], 1)((1.0, 2.0))
        with self.assertRaises(ValueError):
            dual_vector_derivatives(lambda t: [], 1)((1.0,))
        text = dual_vector_derivatives(lambda t: ["a"], 1)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            text((1.0,))


if __name__ == "__main__":
    unittest.main()
