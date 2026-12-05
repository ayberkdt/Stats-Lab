"""Tests of the degree-seven cubature filter and of the estimated bias reversion.

No roadmap fixture covers this package, so no ``FX-`` identifier is used.
Every expected number is a closed form recomputed here or comes from an
independent route:

* ``Kalman``: the linear Kalman filter and the Rauch-Tung-Striebel smoother of
  ``measurement.consistency`` and ``measurement.fusion_ext`` on linear models,
  and the third-degree and fifth-degree filters of the same recursion;
* ``dense quadrature``: the Gaussian-filter recursion written here for a
  scalar state, with every moment integral evaluated on a fine trapezoidal
  grid of the normal density (spectrally accurate for smooth integrands);
* ``dense likelihood``: the Gaussian density of the record with the covariance
  ``sigma^2 exp(-|t_i - t_j| / tau) + R delta_ij`` factored by Cholesky;
* ``finite differences``: central differences of the plain log-likelihood
  against the exact score and the observed information;
* ``fixed reversion``: ``MeanRevertingBiasModel`` of
  ``measurement.bias_dynamics`` at the estimated values;
* ``Nelder-Mead``: a derivative-free maximization of the dense and of the
  fixed-reversion likelihoods;
* seeded simulation, only as a check within a few Monte Carlo standard errors.

References:
    [EQ-MEAS-FUS-100], [EQ-MEAS-FUS-101], [EQ-MEAS-FUS-102],
    [EQ-MEAS-FUS-103], [EQ-MEAS-FUS-104], [REF-SARKKA-2012-BOOKLET].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from statistics import NormalDist

from uncertis.measurement import (
    MeanRevertingBiasModel,
    bias_reversion_study,
    cubature5_kalman_filter,
    cubature7_kalman_filter,
    cubature7_rts_smoother,
    cubature7_transform,
    cubature_kalman_filter,
    cubature_rts_smoother,
    fit_bias_reversion,
    linear_kalman_filter,
    reversion_log_likelihood,
    reversion_model,
    reversion_score,
    rts_smoother,
    simulate_bias_readings,
)
from uncertis.numerics.linalg import inverse_spd, log_det_spd, solve_spd
from uncertis.numerics.optimize import minimize_nelder_mead

Vec = tuple[float, ...]


def close(actual: float, expected: float, rel: float = 1e-12, tiny: float = 1e-15):
    """Return whether two numbers agree to a relative tolerance.

    Args:
        actual: Computed value.
        expected: Reference value.
        rel: Relative tolerance.
        tiny: Absolute floor for references near zero.

    Returns:
        ``True`` if ``|actual - expected| <= rel |expected| + tiny``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return abs(actual - expected) <= rel * abs(expected) + tiny


# ------------------------------------------------------- linear state-space

F3 = ((0.9, 0.1, 0.0), (0.0, 0.8, 0.2), (0.1, 0.0, 0.7))
H3 = ((1.0, 0.0, 0.5), (0.0, 1.0, -0.3))
Q3 = ((0.02, 0.005, 0.0), (0.005, 0.03, 0.002), (0.0, 0.002, 0.04))
R3 = ((0.1, 0.02), (0.02, 0.15))
M3 = (0.5, -0.2, 0.1)
P3 = ((0.4, 0.05, 0.0), (0.05, 0.3, 0.02), (0.0, 0.02, 0.5))


def apply(matrix: Sequence[Sequence[float]]) -> Callable[[Vec], Vec]:
    """Return the linear map ``x -> matrix x``.

    Args:
        matrix: The matrix.

    Returns:
        The map.

    References:
        [EQ-MEAS-FUS-100]. A linear test map.

    """

    def run(x: Vec) -> Vec:
        """Return ``matrix x``.

        References:
            [EQ-MEAS-FUS-100]. A linear test map.

        """
        return tuple(
            math.fsum(a * b for a, b in zip(row, x, strict=True)) for row in matrix
        )

    return run


def linear_data(steps: int, seed: int) -> list[Vec]:
    """Return two-component readings of a drifting signal.

    Args:
        steps: Number of readings.
        seed: Seed.

    Returns:
        The readings.

    References:
        [EQ-MEAS-FUS-100]. Test data.

    """
    gen = random.Random(seed)
    return [
        (0.1 * k + gen.gauss(0.0, 0.3), -0.05 * k + gen.gauss(0.0, 0.4))
        for k in range(1, steps + 1)
    ]


# ----------------------------------------------- scalar dense-quadrature filter

STEP = 0.005
NODES = [-10.0 + STEP * j for j in range(4001)]
DENSITY = [STEP * math.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi) for u in NODES]


def dense_moments(
    g: Callable[[float], float], mean: float, var: float
) -> tuple[float, float, float]:
    """Return ``E g``, ``Var g`` and ``Cov(x, g)`` for ``x ~ N(mean, var)``.

    Args:
        g: Scalar map.
        mean: Mean of the argument.
        var: Variance of the argument.

    Returns:
        The three moments by the trapezoidal rule on ``[-10, 10]`` standard
        deviations.

    References:
        [EQ-MEAS-FUS-091]. The integrals are evaluated on a dense grid.

    """
    s = math.sqrt(var)
    xs = [mean + s * u for u in NODES]
    gv = [g(x) for x in xs]
    mu = math.fsum(w * v for w, v in zip(DENSITY, gv, strict=True))
    spread = math.fsum(w * (v - mu) ** 2 for w, v in zip(DENSITY, gv, strict=True))
    cross = math.fsum(
        w * (x - mean) * (v - mu) for w, x, v in zip(DENSITY, xs, gv, strict=True)
    )
    return mu, spread, cross


def dense_smoother(
    f: Callable[[float], float],
    h: Callable[[float], float],
    q: float,
    r: float,
    m0: float,
    p0: float,
    ys: Sequence[float],
) -> tuple[list[float], list[float], list[float], list[float], float]:
    """Run the scalar Gaussian filter and smoother with dense quadrature.

    Args:
        f: Transition map.
        h: Observation map.
        q: Process variance.
        r: Observation variance.
        m0: Initial mean.
        p0: Initial variance.
        ys: Observations.

    Returns:
        Filtered means, filtered variances, smoothed means, smoothed variances
        (each for ``x_0 .. x_T``) and the log-likelihood.

    References:
        [EQ-MEAS-FUS-100], [EQ-MEAS-FUS-101]. The recursion is written here
        with dense integrals in place of a rule.

    """
    fm, fp = [m0], [p0]
    pm_list: list[float] = []
    pp_list: list[float] = []
    total = 0.0
    for y in ys:
        mu, spread, _ = dense_moments(f, fm[-1], fp[-1])
        pm, pp = mu, spread + q
        pm_list.append(pm)
        pp_list.append(pp)
        hm, hs, hc = dense_moments(h, pm, pp)
        s = hs + r
        gain = hc / s
        fm.append(pm + gain * (y - hm))
        fp.append(pp - gain * s * gain)
        total += -0.5 * (math.log(2.0 * math.pi * s) + (y - hm) ** 2 / s)
    sm, sp = [fm[-1]], [fp[-1]]
    for k in range(len(ys) - 1, -1, -1):
        mu, spread, cross = dense_moments(f, fm[k], fp[k])
        pp = spread + q
        gain = cross / pp
        sm.insert(0, fm[k] + gain * (sm[0] - mu))
        sp.insert(0, fp[k] + gain * (sp[0] - pp) * gain)
    return fm, fp, sm, sp, total


def simulate_scalar(
    f: Callable[[float], float],
    h: Callable[[float], float],
    q: float,
    r: float,
    m0: float,
    p0: float,
    steps: int,
    seed: int,
) -> list[float]:
    """Simulate the observations of a scalar nonlinear model.

    Args:
        f: Transition map.
        h: Observation map.
        q: Process variance.
        r: Observation variance.
        m0: Initial mean.
        p0: Initial variance.
        steps: Number of observations.
        seed: Seed.

    Returns:
        The observations.

    References:
        [EQ-MEAS-FUS-100]. Simulation of a test model.

    """
    gen = random.Random(seed)
    x = gen.gauss(m0, math.sqrt(p0))
    out = []
    for _ in range(steps):
        x = f(x) + gen.gauss(0.0, math.sqrt(q))
        out.append(h(x) + gen.gauss(0.0, math.sqrt(r)))
    return out


def poly_f(x: float) -> float:
    """Return the cubic transition ``0.7 x + 0.15 x^3``.

    References:
        [EQ-MEAS-FUS-100]. A test map.

    """
    return 0.7 * x + 0.15 * x**3


def poly_h(x: float) -> float:
    """Return the cubic observation ``x + 0.2 x^3``.

    References:
        [EQ-MEAS-FUS-100]. A test map.

    """
    return x + 0.2 * x**3


def smooth_f(x: float) -> float:
    """Return the non-polynomial transition ``x + 0.6 sin x``.

    References:
        [EQ-MEAS-FUS-100]. A test map.

    """
    return x + 0.6 * math.sin(x)


def smooth_h(x: float) -> float:
    """Return the non-polynomial observation ``exp(0.4 x)``.

    References:
        [EQ-MEAS-FUS-100]. A test map.

    """
    return math.exp(0.4 * x)


def lift(g: Callable[[float], float]) -> Callable[[Vec], Vec]:
    """Return the vector form ``(x,) -> (g(x),)`` of a scalar map.

    Args:
        g: Scalar map.

    Returns:
        The map on one-component vectors.

    References:
        [EQ-MEAS-FUS-100]. A test adapter.

    """

    def run(x: Vec) -> Vec:
        """Return ``(g(x_0),)``.

        References:
            [EQ-MEAS-FUS-100]. A test adapter.

        """
        return (g(x[0]),)

    return run


# ------------------------------------------------------------------ the filter


class SeventhDegreeFilterTests(unittest.TestCase):
    """The filter and smoother on the degree-seven rule."""

    def test_linear_model_equals_kalman_and_lower_rules(self) -> None:
        """A 3-state linear model: equal to Kalman, RTS and the 3rd and 5th rules."""
        ys = linear_data(30, 4)
        f, h = apply(F3), apply(H3)
        run = linear_kalman_filter(F3, H3, Q3, R3, M3, P3, ys)
        ref = rts_smoother(F3, run, M3, P3)
        sev = cubature7_rts_smoother(f, h, Q3, R3, M3, P3, ys)
        thr = cubature_rts_smoother(f, h, Q3, R3, M3, P3, ys)
        fil5 = cubature5_kalman_filter(f, h, Q3, R3, M3, P3, ys)
        worst = 0.0
        for k, step in enumerate(run.filtered_means):
            for i in range(3):
                worst = max(worst, abs(sev.filtered_means[k + 1][i] - step[i]))
                for j in range(3):
                    worst = max(
                        worst,
                        abs(
                            sev.filtered_covariances[k + 1][i][j]
                            - run.filtered_covariances[k][i][j]
                        ),
                    )
        self.assertLess(worst, 1e-12)
        worst_s = worst_lower = 0.0
        for k in range(len(ref.means)):
            for i in range(3):
                worst_s = max(worst_s, abs(sev.smoothed_means[k][i] - ref.means[k][i]))
                worst_lower = max(
                    worst_lower,
                    abs(sev.smoothed_means[k][i] - thr.smoothed_means[k][i]),
                    abs(sev.filtered_means[k][i] - fil5.filtered_means[k][i]),
                )
                for j in range(3):
                    worst_s = max(
                        worst_s,
                        abs(
                            sev.smoothed_covariances[k][i][j] - ref.covariances[k][i][j]
                        ),
                    )
                    worst_lower = max(
                        worst_lower,
                        abs(
                            sev.smoothed_covariances[k][i][j]
                            - thr.smoothed_covariances[k][i][j]
                        ),
                    )
        for k in range(len(ref.gains)):
            for i in range(3):
                for j in range(3):
                    worst_s = max(worst_s, abs(sev.gains[k][i][j] - ref.gains[k][i][j]))
        self.assertLess(worst_s, 1e-12)
        self.assertLess(worst_lower, 1e-12)
        # log density of the readings from the innovations of the Kalman run
        expected = math.fsum(
            -0.5
            * (
                2.0 * math.log(2.0 * math.pi)
                + log_det_spd(s)
                + math.fsum(a * b for a, b in zip(v, solve_spd(s, v), strict=True))
            )
            for v, s in zip(run.innovations, run.innovation_covariances, strict=True)
        )
        self.assertTrue(close(sev.log_likelihood, expected, 1e-12))
        self.assertTrue(close(sev.log_likelihood, thr.log_likelihood, 1e-12))
        print(
            f"wp11m linear n=3: filter {worst:.2e}, smoother {worst_s:.2e}, "
            f"against 3rd/5th degree {worst_lower:.2e}"
        )

    def test_linear_model_in_six_states_with_negative_weights(self) -> None:
        """The rule has a negative pair weight in six dimensions, yet is exact."""
        n = 6
        fmat = tuple(
            tuple(
                0.85 if i == j else (0.07 if j == (i + 1) % n else 0.0)
                for j in range(n)
            )
            for i in range(n)
        )
        hmat = ((1.0, 0.0, 0.0, 0.5, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0, -0.4, 0.3))
        qmat = tuple(tuple(0.03 if i == j else 0.0 for j in range(n)) for i in range(n))
        rmat = ((0.2, 0.0), (0.0, 0.25))
        mean = (0.1, 0.2, -0.1, 0.0, 0.3, 0.1)
        cov = tuple(
            tuple((0.5 if i == j else 0.05 / (1 + abs(i - j))) for j in range(n))
            for i in range(n)
        )
        ys = linear_data(8, 9)
        run = linear_kalman_filter(fmat, hmat, qmat, rmat, mean, cov, ys)
        sev = cubature7_kalman_filter(
            apply(fmat), apply(hmat), qmat, rmat, mean, cov, ys
        )
        worst = max(
            abs(sev.filtered_means[k + 1][i] - run.filtered_means[k][i])
            for k in range(8)
            for i in range(n)
        )
        worst_cov = max(
            abs(
                sev.filtered_covariances[k + 1][i][j]
                - run.filtered_covariances[k][i][j]
            )
            for k in range(8)
            for i in range(n)
            for j in range(n)
        )
        self.assertLess(worst, 1e-11)
        self.assertLess(worst_cov, 1e-11)
        print(f"wp11m linear n=6: means {worst:.2e}, covariances {worst_cov:.2e}")

    def test_cubic_scalar_model_equals_dense_quadrature(self) -> None:
        """Cubic maps in one state: filter and smoother equal dense quadrature."""
        q, r, m0, p0 = 0.05, 0.1, 0.4, 0.3
        ys = simulate_scalar(poly_f, poly_h, q, r, m0, p0, 8, 5)
        fm, fp, sm, sp, total = dense_smoother(poly_f, poly_h, q, r, m0, p0, ys)
        obs = [(y,) for y in ys]
        res = cubature7_rts_smoother(
            lift(poly_f), lift(poly_h), ((q,),), ((r,),), (m0,), ((p0,),), obs
        )
        thr = cubature_rts_smoother(
            lift(poly_f), lift(poly_h), ((q,),), ((r,),), (m0,), ((p0,),), obs
        )
        worst = 0.0
        worst3 = 0.0
        for k in range(len(fm)):
            for got, want in (
                (res.filtered_means[k][0], fm[k]),
                (res.filtered_covariances[k][0][0], fp[k]),
                (res.smoothed_means[k][0], sm[k]),
                (res.smoothed_covariances[k][0][0], sp[k]),
            ):
                worst = max(worst, abs(got - want) / (1.0 + abs(want)))
            worst3 = max(
                worst3,
                abs(thr.smoothed_means[k][0] - sm[k]),
                abs(thr.smoothed_covariances[k][0][0] - sp[k]),
            )
        self.assertLess(worst, 1e-11)
        self.assertTrue(close(res.log_likelihood, total, 1e-11))
        self.assertGreater(worst3, 1e-3)
        print(
            f"wp11m cubic scalar: 7th-degree vs dense {worst:.2e}, "
            f"3rd-degree vs dense {worst3:.3f}"
        )

    def test_smooth_scalar_model_error_against_dense_quadrature(self) -> None:
        """Non-polynomial maps: the degree-seven error is the smaller one."""
        q, r, m0, p0 = 0.05, 0.1, 0.4, 0.3
        ys = simulate_scalar(smooth_f, smooth_h, q, r, m0, p0, 8, 6)
        fm, fp, sm, sp, total = dense_smoother(smooth_f, smooth_h, q, r, m0, p0, ys)
        obs = [(y,) for y in ys]
        args = (((q,),), ((r,),), (m0,), ((p0,),), obs)
        sev = cubature7_rts_smoother(lift(smooth_f), lift(smooth_h), *args)
        thr = cubature_rts_smoother(lift(smooth_f), lift(smooth_h), *args)
        err7 = max(abs(a[0] - b) for a, b in zip(sev.smoothed_means, sm, strict=True))
        err3 = max(abs(a[0] - b) for a, b in zip(thr.smoothed_means, sm, strict=True))
        var7 = max(
            abs(a[0][0] - b) for a, b in zip(sev.smoothed_covariances, sp, strict=True)
        )
        var3 = max(
            abs(a[0][0] - b) for a, b in zip(thr.smoothed_covariances, sp, strict=True)
        )
        fil_mean = max(
            abs(a[0] - b) for a, b in zip(sev.filtered_means, fm, strict=True)
        )
        fil_var = max(
            abs(a[0][0] - b) for a, b in zip(sev.filtered_covariances, fp, strict=True)
        )
        self.assertLess(err7, err3)
        self.assertLess(var7, var3)
        self.assertLess(err7, 2e-3)
        self.assertLess(
            abs(sev.log_likelihood - total), abs(thr.log_likelihood - total)
        )
        print(
            f"wp11m smooth scalar: smoothed mean error 7th {err7:.2e}, 3rd {err3:.2e}; "
            f"variance error 7th {var7:.2e}, 3rd {var3:.2e}; "
            f"log-likelihood error 7th {abs(sev.log_likelihood - total):.2e}, "
            f"3rd {abs(thr.log_likelihood - total):.2e}; "
            f"filtered {fil_mean:.2e}, {fil_var:.2e}"
        )

    def test_moments_agree_with_transform(self) -> None:
        """One prediction equals ``cubature7_transform`` plus ``Q``."""
        f = apply(F3)
        mean, cov = M3, P3
        res = cubature7_kalman_filter(f, apply(H3), Q3, R3, mean, cov, [None])
        moments = cubature7_transform(f, mean, cov)
        for i in range(3):
            self.assertTrue(close(res.predicted_means[0][i], moments.mean[i]))
            for j in range(3):
                self.assertTrue(
                    close(
                        res.predicted_covariances[0][i][j],
                        moments.covariance[i][j] + Q3[i][j],
                        1e-12,
                        1e-14,
                    )
                )

    def test_pendulum_seeded_error(self) -> None:
        """Seeded runs of a pendulum: errors and coverage of the 3rd and 7th rule."""
        dt = 0.1

        def pendulum(x: Vec) -> Vec:
            """Return one Euler step of a pendulum.

            References:
                [EQ-MEAS-FUS-100]. A test map.

            """
            return (x[0] + dt * x[1], x[1] - dt * 9.81 * math.sin(x[0]))

        def observe(x: Vec) -> Vec:
            """Return ``sin`` of the angle.

            References:
                [EQ-MEAS-FUS-100]. A test map.

            """
            return (math.sin(x[0]),)

        q = ((1e-5, 0.0), (0.0, 4e-4))
        r = ((0.01,),)
        m0 = (1.0, 0.0)
        p0 = ((0.01, 0.0), (0.0, 0.01))
        sq3 = sq7 = sqd = 0.0
        hit3 = hit7 = count = 0
        for seed in range(40):
            gen = random.Random(seed)
            x = (gen.gauss(1.0, 0.1), gen.gauss(0.0, 0.1))
            states = [x]
            ys = []
            for _ in range(30):
                nxt = pendulum(x)
                x = (
                    nxt[0] + gen.gauss(0.0, math.sqrt(q[0][0])),
                    nxt[1] + gen.gauss(0.0, math.sqrt(q[1][1])),
                )
                states.append(x)
                ys.append((math.sin(x[0]) + gen.gauss(0.0, 0.1),))
            s7 = cubature7_rts_smoother(pendulum, observe, q, r, m0, p0, ys)
            s3 = cubature_rts_smoother(pendulum, observe, q, r, m0, p0, ys)
            for k in range(1, 31):
                for i in range(2):
                    e7 = states[k][i] - s7.smoothed_means[k][i]
                    e3 = states[k][i] - s3.smoothed_means[k][i]
                    sq7 += e7 * e7
                    sq3 += e3 * e3
                    sqd += (s7.smoothed_means[k][i] - s3.smoothed_means[k][i]) ** 2
                    count += 1
                    hit7 += abs(e7) <= 1.96 * math.sqrt(
                        s7.smoothed_covariances[k][i][i]
                    )
                    hit3 += abs(e3) <= 1.96 * math.sqrt(
                        s3.smoothed_covariances[k][i][i]
                    )
        rmse7, rmse3 = math.sqrt(sq7 / count), math.sqrt(sq3 / count)
        gap = math.sqrt(sqd / count)
        self.assertEqual(count, 2400)
        self.assertLess(rmse7, 0.1)
        self.assertLess(abs(rmse7 - rmse3), 0.02 * rmse3)
        self.assertGreater(hit7 / count, 0.90)
        self.assertLess(hit7 / count, 0.99)
        self.assertGreater(hit3 / count, 0.90)
        print(
            f"wp11m pendulum: rmse 7th {rmse7:.5f}, 3rd {rmse3:.5f}, "
            f"rms gap between the two smoothers {gap:.2e}, coverage "
            f"{hit7 / count:.4f}, {hit3 / count:.4f}"
        )

    def test_refusals(self) -> None:
        """Bad shapes, no observations and a missing observation are handled."""
        f, h = apply(F3), apply(H3)
        with self.assertRaises(ValueError):
            cubature7_kalman_filter(f, h, Q3, R3, M3, P3, [])
        with self.assertRaises(ValueError):
            cubature7_kalman_filter(f, h, Q3, R3, M3[:2], P3, [(0.0, 0.0)])
        with self.assertRaises(ValueError):
            cubature7_kalman_filter(
                f, apply(((1.0, 0.0, 0.0),)), Q3, R3, M3, P3, [(0.0, 0.0)]
            )
        res = cubature7_kalman_filter(f, h, Q3, R3, M3, P3, [None, (0.1, 0.2), None])
        self.assertEqual(len(res.filtered_means), 4)
        self.assertEqual(res.filtered_means[1], res.predicted_means[0])


# ------------------------------------------------------------- the bias fit

TIMES_IRREGULAR = (0.0, 0.7, 1.9, 2.4, 4.0, 4.3, 6.1, 7.7, 8.0, 9.5, 11.0, 12.2)
REFERENCE_IRREGULAR = tuple(math.sin(0.4 * t) for t in TIMES_IRREGULAR)
NOISE = 0.25
LEVEL, TAU, SD = 0.4, 3.5, 1.2


def dense_loglik(
    times: Sequence[float],
    readings: Sequence[float],
    reference: Sequence[float],
    noise: float,
    level: float,
    tau: float,
    sd: float,
) -> float:
    """Return the Gaussian log density with the dense covariance.

    Args:
        times: Reading times.
        readings: Readings.
        reference: Known reference.
        noise: Error variance.
        level: ``mu``.
        tau: ``tau``.
        sd: ``sigma``.

    Returns:
        ``-0.5 (n log 2 pi + log |S| + z' S^-1 z)``.

    References:
        [EQ-MEAS-FUS-102]. The covariance is written from the process law.

    """
    n = len(times)
    cov = tuple(
        tuple(
            sd * sd * math.exp(-abs(times[i] - times[j]) / tau)
            + (noise if i == j else 0.0)
            for j in range(n)
        )
        for i in range(n)
    )
    z = tuple(y - r - level for y, r in zip(readings, reference, strict=True))
    quad = math.fsum(a * b for a, b in zip(z, solve_spd(cov, z), strict=True))
    return -0.5 * (n * math.log(2.0 * math.pi) + log_det_spd(cov) + quad)


class BiasReversionTests(unittest.TestCase):
    """The estimated reversion time of a mean-reverting bias."""

    def setUp(self) -> None:
        """Simulate one irregular record with a known reference."""
        self.y, self.bias = simulate_bias_readings(
            TIMES_IRREGULAR,
            NOISE,
            LEVEL,
            TAU,
            SD,
            11,
            reference=REFERENCE_IRREGULAR,
        )

    def test_likelihood_equals_dense_gaussian(self) -> None:
        """The Kalman log density equals the dense Gaussian one at 1e-12."""
        worst = 0.0
        for level, tau, sd in ((0.4, 3.5, 1.2), (-1.0, 0.3, 0.5), (2.0, 40.0, 3.0)):
            kal = reversion_log_likelihood(
                TIMES_IRREGULAR,
                self.y,
                NOISE,
                level,
                tau,
                sd,
                reference=REFERENCE_IRREGULAR,
            )
            dense = dense_loglik(
                TIMES_IRREGULAR, self.y, REFERENCE_IRREGULAR, NOISE, level, tau, sd
            )
            worst = max(worst, abs(kal - dense) / abs(dense))
            self.assertTrue(close(kal, dense, 1e-12))
        print(f"wp11m likelihood vs dense Gaussian: relative {worst:.2e}")

    def test_score_equals_finite_differences(self) -> None:
        """The exact score equals central differences of the log-likelihood."""
        point = (0.1, 2.5, 0.9)
        value, score = reversion_score(
            TIMES_IRREGULAR, self.y, NOISE, *point, reference=REFERENCE_IRREGULAR
        )
        self.assertTrue(
            close(
                value,
                reversion_log_likelihood(
                    TIMES_IRREGULAR,
                    self.y,
                    NOISE,
                    *point,
                    reference=REFERENCE_IRREGULAR,
                ),
                1e-14,
            )
        )
        theta = (point[0], math.log(point[1]), math.log(point[2]))
        step = 1e-5
        worst = 0.0
        for slot in range(3):
            up = list(theta)
            down = list(theta)
            up[slot] += step
            down[slot] -= step
            values = []
            for t in (up, down):
                values.append(
                    reversion_log_likelihood(
                        TIMES_IRREGULAR,
                        self.y,
                        NOISE,
                        t[0],
                        math.exp(t[1]),
                        math.exp(t[2]),
                        reference=REFERENCE_IRREGULAR,
                    )
                )
            fd = (values[0] - values[1]) / (2.0 * step)
            worst = max(worst, abs(fd - score[slot]) / (1.0 + abs(score[slot])))
        self.assertLess(worst, 1e-7)
        print(f"wp11m score vs central differences: worst relative {worst:.2e}")

    def test_equals_fixed_reversion_model_at_its_value(self) -> None:
        """At a held reversion time the fit is the existing fixed-reversion fit."""
        model = reversion_model(TIMES_IRREGULAR[0], NOISE, LEVEL, TAU, SD)
        shifted = tuple(a - b for a, b in zip(self.y, REFERENCE_IRREGULAR, strict=True))
        fused = model.fuse(TIMES_IRREGULAR, shifted, [], [])
        ours = reversion_log_likelihood(
            TIMES_IRREGULAR,
            self.y,
            NOISE,
            LEVEL,
            TAU,
            SD,
            reference=REFERENCE_IRREGULAR,
        )
        self.assertTrue(close(fused.log_likelihood, ours, 1e-10))
        fit = fit_bias_reversion(
            TIMES_IRREGULAR,
            self.y,
            NOISE,
            reference=REFERENCE_IRREGULAR,
            reversion_time=TAU,
        )
        self.assertEqual(fit.free, ("level", "log_stationary_sd"))
        self.assertEqual(fit.reversion_time, TAU)
        self.assertEqual(fit.reversion_time_interval, (TAU, TAU))

        def negative(x: Sequence[float]) -> float:
            """Return the negative log-likelihood of the existing model.

            References:
                [EQ-MEAS-FUS-082]. The existing model is the reference.

            """
            other = reversion_model(
                TIMES_IRREGULAR[0], NOISE, x[0], TAU, math.exp(x[1])
            )
            return -other.fuse(TIMES_IRREGULAR, shifted, [], []).log_likelihood

        nm = minimize_nelder_mead(
            negative, (0.0, 0.0), initial_step=0.3, tolerance=1e-14
        )
        self.assertLess(abs(nm.x[0] - fit.level), 2e-5)
        self.assertLess(abs(math.exp(nm.x[1]) - fit.stationary_sd), 2e-5)
        self.assertTrue(close(-nm.value, fit.log_likelihood, 1e-10))
        at_fit = reversion_model(
            TIMES_IRREGULAR[0], NOISE, fit.level, TAU, fit.stationary_sd
        ).fuse(TIMES_IRREGULAR, shifted, [], [])
        self.assertTrue(close(at_fit.log_likelihood, fit.log_likelihood, 1e-10))
        print(
            f"wp11m held tau={TAU}: level {fit.level:.6f} (Nelder-Mead {nm.x[0]:.6f}), "
            f"sd {fit.stationary_sd:.6f} ({math.exp(nm.x[1]):.6f}), "
            f"log-likelihood {fit.log_likelihood:.8f} vs {-nm.value:.8f}, "
            f"existing model {at_fit.log_likelihood:.8f}"
        )

    def test_fit_equals_dense_maximum(self) -> None:
        """The estimate equals a Nelder-Mead maximum of the dense likelihood."""
        y, _ = simulate_bias_readings(
            tuple(float(k) for k in range(1, 61)), NOISE, LEVEL, 5.0, SD, 2
        )
        times = tuple(float(k) for k in range(1, 61))
        fit = fit_bias_reversion(times, y, NOISE)
        zero = (0.0,) * 60

        def negative(x: Sequence[float]) -> float:
            """Return the negative dense log density.

            References:
                [EQ-MEAS-FUS-102]. The dense density is the reference.

            """
            return -dense_loglik(
                times, y, zero, NOISE, x[0], math.exp(x[1]), math.exp(x[2])
            )

        nm = minimize_nelder_mead(
            negative,
            (
                fit.level + 0.1,
                math.log(fit.reversion_time) + 0.2,
                math.log(fit.stationary_sd),
            ),
            initial_step=0.1,
            tolerance=1e-14,
            max_evaluations=4000,
        )
        self.assertTrue(fit.converged)
        self.assertTrue(close(fit.log_likelihood, -nm.value, 1e-10))
        self.assertLess(abs(fit.level - nm.x[0]), 1e-4)
        self.assertLess(abs(math.log(fit.reversion_time) - nm.x[1]), 1e-4)
        self.assertLess(abs(math.log(fit.stationary_sd) - nm.x[2]), 1e-4)
        self.assertLess(max(abs(g) for g in fit.score), 1e-6)
        print(
            f"wp11m fit n=60: level {fit.level:.5f}, tau {fit.reversion_time:.5f}, "
            f"sd {fit.stationary_sd:.5f}, loglik {fit.log_likelihood:.8f}; "
            f"Nelder-Mead {nm.x[0]:.5f}, {math.exp(nm.x[1]):.5f}, "
            f"{math.exp(nm.x[2]):.5f}, {-nm.value:.8f}; max |score| "
            f"{max(abs(g) for g in fit.score):.2e}"
        )

    def test_information_and_wald_intervals(self) -> None:
        """Information equals finite differences; intervals follow from it."""
        times = tuple(float(k) for k in range(1, 81))
        y, _ = simulate_bias_readings(times, NOISE, LEVEL, 4.0, SD, 21)
        fit = fit_bias_reversion(times, y, NOISE, confidence=0.9)
        theta = (fit.level, math.log(fit.reversion_time), math.log(fit.stationary_sd))

        def loglik(t: Sequence[float]) -> float:
            """Return the log-likelihood in the fit coordinates.

            References:
                [EQ-MEAS-FUS-102].

            """
            return reversion_log_likelihood(
                times, y, NOISE, t[0], math.exp(t[1]), math.exp(t[2])
            )

        h = 1e-3
        worst = 0.0
        for i in range(3):
            for j in range(3):

                def at(di: float, dj: float, i: int = i, j: int = j) -> float:
                    """Return the log-likelihood at a shifted point.

                    References:
                        [EQ-MEAS-FUS-102].

                    """
                    t = list(theta)
                    t[i] += di
                    t[j] += dj
                    return loglik(t)

                if i == j:
                    hess = (at(h, 0.0) - 2.0 * at(0.0, 0.0) + at(-h, 0.0)) / (h * h)
                else:
                    hess = (at(h, h) - at(h, -h) - at(-h, h) + at(-h, -h)) / (
                        4.0 * h * h
                    )
                worst = max(
                    worst,
                    abs(-hess - fit.information[i][j]) / (1.0 + abs(hess)),
                )
        self.assertLess(worst, 2e-5)
        cov = inverse_spd(fit.information)
        z = NormalDist().inv_cdf(0.95)
        self.assertTrue(fit.identified)
        self.assertEqual(fit.confidence, 0.9)
        lo, hi = fit.level_interval
        self.assertTrue(close(lo, fit.level - z * math.sqrt(cov[0][0]), 1e-10))
        self.assertTrue(close(hi, fit.level + z * math.sqrt(cov[0][0]), 1e-10))
        for (lo, hi), est, idx in (
            (fit.reversion_time_interval, fit.reversion_time, 1),
            (fit.stationary_sd_interval, fit.stationary_sd, 2),
        ):
            half = z * math.sqrt(cov[idx][idx])
            self.assertTrue(close(lo, est * math.exp(-half), 1e-10))
            self.assertTrue(close(hi, est * math.exp(half), 1e-10))
        var_q = cov[1][1] + 4.0 * cov[2][2] - 4.0 * cov[1][2]
        qlo, qhi = fit.diffusion_rate_interval
        self.assertTrue(
            close(fit.diffusion_rate, 2.0 * fit.stationary_sd**2 / fit.reversion_time)
        )
        self.assertTrue(
            close(math.sqrt(qlo * qhi), fit.diffusion_rate, 1e-10)
            and close(math.log(qhi / qlo), 2.0 * z * math.sqrt(var_q), 1e-10)
        )
        print(
            f"wp11m information vs finite-difference Hessian: worst {worst:.2e}; "
            f"tau {fit.reversion_time:.4f} in [{fit.reversion_time_interval[0]:.4f}, "
            f"{fit.reversion_time_interval[1]:.4f}], sd {fit.stationary_sd:.4f} in "
            f"[{fit.stationary_sd_interval[0]:.4f}, "
            f"{fit.stationary_sd_interval[1]:.4f}]"
        )

    def test_seeded_bias_and_coverage(self) -> None:
        """Seeded records: the log reversion time and the Wald coverage."""
        times = tuple(float(k) for k in range(1, 151))
        study = bias_reversion_study(times, NOISE, LEVEL, 6.0, SD, 80, 1000)
        print(
            f"wp11m study: fitted {study.fitted} of {study.repetitions}, "
            f"mean error level {study.level_error:.4f}, log tau "
            f"{study.log_reversion_error:.4f} (se {study.log_reversion_error_se:.4f}), "
            f"log sd {study.log_sd_error:.4f}; coverage level "
            f"{study.level_coverage:.3f}, tau {study.reversion_time_coverage:.3f}, "
            f"sd {study.stationary_sd_coverage:.3f}"
        )
        self.assertGreaterEqual(study.fitted, 76)
        self.assertLess(
            abs(study.log_reversion_error), 4.0 * study.log_reversion_error_se
        )
        for cover in (
            study.level_coverage,
            study.reversion_time_coverage,
            study.stationary_sd_coverage,
        ):
            self.assertGreater(cover, 0.85)
            self.assertLess(cover, 1.0)

    def test_short_record_is_not_identified(self) -> None:
        """A record far shorter than the reversion time flags a flat likelihood."""
        times = tuple(0.5 * k for k in range(1, 9))
        y, _ = simulate_bias_readings(times, NOISE, 0.0, 200.0, 1.0, 3)
        fit = fit_bias_reversion(times, y, NOISE)
        print(
            f"wp11m short record: identified {fit.identified}, "
            f"tau {fit.reversion_time:.3g}, "
            f"interval {fit.reversion_time_interval}"
        )
        lo, hi = fit.reversion_time_interval
        self.assertTrue(lo < 0.1 * fit.reversion_time)
        self.assertTrue(hi > 10.0 * fit.reversion_time)
        self.assertTrue(lo < 200.0 < hi)

    def test_refusals(self) -> None:
        """Invalid records and parameters are refused."""
        t = (1.0, 2.0, 3.0, 4.0, 5.0)
        y = (0.1, 0.0, -0.1, 0.2, 0.0)
        for bad in (
            lambda: fit_bias_reversion(t, y[:4], NOISE),
            lambda: fit_bias_reversion((1.0, 1.0, 2.0, 3.0, 4.0), y, NOISE),
            lambda: fit_bias_reversion(t, y, 0.0),
            lambda: fit_bias_reversion(t, y, NOISE, confidence=1.0),
            lambda: fit_bias_reversion(t, y, NOISE, reversion_time=-1.0),
            lambda: fit_bias_reversion(t[:2], y[:2], NOISE),
            lambda: fit_bias_reversion(t, y, NOISE, reference=(0.0,)),
            lambda: reversion_log_likelihood(t, y, NOISE, 0.0, 0.0, 1.0),
            lambda: reversion_log_likelihood(t, y, NOISE, 0.0, 1.0, -1.0),
            lambda: bias_reversion_study(t, NOISE, 0.0, 1.0, 1.0, 1, 0),
        ):
            with self.assertRaises(ValueError):
                bad()
        self.assertIsInstance(
            reversion_model(1.0, NOISE, 0.0, 2.0, 1.0), MeanRevertingBiasModel
        )


class ExistingFilterConsistencyTests(unittest.TestCase):
    """The third-degree filter is unchanged by the new module."""

    def test_third_degree_filter_matches_degree_seven_on_linear_model(self) -> None:
        """Filtered log-likelihoods of the 3rd, 5th and 7th degree rules agree."""
        ys = linear_data(12, 3)
        f, h = apply(F3), apply(H3)
        a = cubature_kalman_filter(f, h, Q3, R3, M3, P3, ys).log_likelihood
        b = cubature7_kalman_filter(f, h, Q3, R3, M3, P3, ys).log_likelihood
        self.assertTrue(close(a, b, 1e-12))


if __name__ == "__main__":
    unittest.main()
