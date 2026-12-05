"""Tests of the reverting-trend sensor bias and of the Gibbs-Matern correlation.

Work package wp11n of the measurement roadmap has no stored fixture, so no test
name carries an ``FX-`` identifier. Every expected number is a closed form
recomputed in the test or an independent route:

* ``dense``: the readings stacked and conditioned by dense linear algebra, with
  the prior covariance of ``(x, d, c)`` written from the continuous-time laws
  (a random walk, the Ornstein-Uhlenbeck covariance and a constant rate), not
  from the discretization the filter uses;
* ``mean-reverting`` and ``trending``: the existing models of
  ``measurement.bias_dynamics`` for the two limits;
* seeded simulation, only as a check within a few Monte Carlo standard errors;
* the stationary Matern matrices of :class:`uncertis.stats.processes.CovarianceKernel`,
  hand-evaluated entries, the local expansion of the Matern profiles and the
  smallest eigenvalue of dense matrices on random inputs for the Gibbs-Matern
  correlation.

References:
    [EQ-MEAS-FUS-110], [EQ-MEAS-FUS-111], [EQ-MEAS-FUS-112].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence

from uncertis.measurement import (
    MeanRevertingBiasModel,
    RevertingTrendBiasModel,
    exponential_correlation,
    gibbs_matern_correlation,
    gibbs_matern_covariance,
)
from uncertis.numerics.linalg import (
    inverse_spd,
    log_det_spd,
    matvec,
    solve_spd,
    symmetric_eigen,
)
from uncertis.stats.processes import CovarianceKernel, covariance_matrix

INF = float("inf")
FAST_T = [0.7, 1.1, 1.6, 2.4, 3.0, 3.1, 4.2, 5.0, 5.9, 7.3, 8.0, 9.4]
FAST_V = [0.9, 1.3, 0.8, 1.9, 2.2, 1.7, 2.9, 3.1, 3.0, 4.2, 4.6, 5.3]
REF_T = [1.6, 3.1, 5.0, 8.0]
REF_V = [0.5, 0.6, 0.4, 0.9]


def model(tau: float, **overrides: float) -> RevertingTrendBiasModel:
    """Return a model with fixed parameters, some of them overridden.

    Args:
        tau: The reversion time.
        **overrides: Other fields to change.

    Returns:
        The model.

    References:
        [EQ-MEAS-FUS-110]. No mathematical equation is evaluated.

    """
    base: dict[str, float] = {
        "quantity_rate": 0.08,
        "drift_rate": 0.35,
        "fast_variance": 0.05,
        "reference_variance": 0.02,
        "quantity_prior_mean": 0.3,
        "quantity_prior_variance": 0.4,
        "bias_level": 0.25,
        "bias_prior_mean": 0.6,
        "bias_prior_variance": 0.5,
        "rate_prior_mean": 0.12,
        "rate_prior_variance": 0.09,
        "initial_time": 0.0,
    }
    base.update(overrides)
    return RevertingTrendBiasModel(reversion_time=tau, **base)  # type: ignore[arg-type]


def dense_posterior(
    m: RevertingTrendBiasModel,
    ft: Sequence[float],
    fv: Sequence[float],
    rt: Sequence[float],
    rv: Sequence[float],
) -> tuple[float, list[float], dict[str, list[float]]]:
    """Condition the states on the readings by dense linear algebra.

    Args:
        m: The model.
        ft: Fast times.
        fv: Fast readings.
        rt: Reference times.
        rv: Reference readings.

    Returns:
        The log density of the readings, the distinct times since the prior
        (starting at zero) and the posterior means and variances of ``x``,
        ``d`` and ``c`` at each of them, keyed ``x_mean``, ``x_var``,
        ``d_mean``, ``d_var``, ``c_mean`` and ``c_var``.

    References:
        [EQ-MEAS-FUS-110], [EQ-MEAS-FUS-111].

    """
    t0, tau, qb = m.initial_time, m.reversion_time, m.drift_rate
    vd0, vx0, pc = (
        m.bias_prior_variance,
        m.quantity_prior_variance,
        m.rate_prior_variance,
    )
    dm0 = m.bias_prior_mean - m.bias_level

    def cx(s: float, t: float) -> float:
        return vx0 + m.quantity_rate * min(s, t)

    def cd(s: float, t: float) -> float:
        lo, hi = min(s, t), max(s, t)
        if math.isinf(tau):
            return vd0 + qb * lo
        e2 = math.exp(-2.0 * lo / tau)
        return math.exp(-(hi - lo) / tau) * (vd0 * e2 + qb * tau / 2.0 * (1.0 - e2))

    def md(s: float) -> float:
        return dm0 if math.isinf(tau) else dm0 * math.exp(-s / tau)

    # Readings: ("f" or "r", time since the prior).
    reads = [("f", t - t0) for t in ft] + [("r", t - t0) for t in rt]
    data = list(fv) + list(rv)
    n = len(reads)
    mean = [
        (
            m.quantity_prior_mean + m.bias_level + m.rate_prior_mean * s + md(s)
            if kind == "f"
            else m.quantity_prior_mean
        )
        for kind, s in reads
    ]
    cov = [[0.0] * n for _ in range(n)]
    for i, (ki, si) in enumerate(reads):
        for j, (kj, sj) in enumerate(reads):
            v = cx(si, sj)
            if ki == "f" and kj == "f":
                v += cd(si, sj) + si * sj * pc
            if i == j:
                v += m.fast_variance if ki == "f" else m.reference_variance
            cov[i][j] = v
    s_mat = tuple(tuple(r) for r in cov)
    resid = tuple(d - mu for d, mu in zip(data, mean, strict=True))
    weighted = solve_spd(s_mat, resid)
    s_inv = inverse_spd(s_mat)
    loglik = -0.5 * (
        n * math.log(2.0 * math.pi)
        + log_det_spd(s_mat)
        + sum(a * b for a, b in zip(resid, weighted, strict=True))
    )
    times = [0.0, *sorted({s for _, s in reads})]
    out: dict[str, list[float]] = {
        k: [] for k in ("x_mean", "x_var", "d_mean", "d_var", "c_mean", "c_var")
    }
    for s in times:
        specs = {
            "x": (
                m.quantity_prior_mean,
                cx(s, s),
                [cx(s, sj) for _, sj in reads],
            ),
            "d": (
                md(s),
                cd(s, s),
                [cd(s, sj) if kj == "f" else 0.0 for kj, sj in reads],
            ),
            "c": (
                m.rate_prior_mean,
                pc,
                [sj * pc if kj == "f" else 0.0 for kj, sj in reads],
            ),
        }
        for key, (prior_mean, prior_var, cross) in specs.items():
            k_vec = tuple(cross)
            mean_post = prior_mean + sum(
                a * b for a, b in zip(k_vec, weighted, strict=True)
            )
            tmp = matvec(s_inv, k_vec)
            var_post = prior_var - sum(a * b for a, b in zip(k_vec, tmp, strict=True))
            out[f"{key}_mean"].append(mean_post)
            out[f"{key}_var"].append(var_post)
    return loglik, times, out


class RevertingTrendBiasTests(unittest.TestCase):
    """Filter, smoother and likelihood of the reverting-trend bias."""

    def check_dense(self, m: RevertingTrendBiasModel) -> None:
        """Compare the fusion with the dense conditioning at every time.

        Args:
            m: The model.

        References:
            [EQ-MEAS-FUS-111].

        """
        fused = m.fuse(FAST_T, FAST_V, REF_T, REF_V)
        loglik, times, dense = dense_posterior(m, FAST_T, FAST_V, REF_T, REF_V)
        self.assertEqual(len(fused.times), len(times))
        self.assertAlmostEqual(fused.log_likelihood, loglik, delta=1e-11 * abs(loglik))
        pairs = {
            "x_mean": fused.quantity_mean,
            "x_var": fused.quantity_variance,
            "d_mean": fused.deviation_mean,
            "d_var": fused.deviation_variance,
            "c_mean": fused.rate_mean,
            "c_var": fused.rate_variance,
        }
        for key, got in pairs.items():
            for g, e in zip(got, dense[key], strict=True):
                self.assertAlmostEqual(g, e, delta=1e-10 * max(1.0, abs(e)), msg=key)
        # The bias is level + c s + d: its mean is the sum of the means.
        for t, bm in zip(fused.times, fused.bias_mean, strict=True):
            s = t - m.initial_time
            idx = fused.times.index(t)
            expected = m.bias_level + dense["d_mean"][idx] + s * dense["c_mean"][idx]
            self.assertAlmostEqual(bm, expected, delta=1e-10)

    def test_dense_gaussian_likelihood_and_posterior_finite_tau(self) -> None:
        """Equal to dense Gaussian conditioning for two reversion times."""
        for tau in (1.7, 6.0):
            self.check_dense(model(tau))

    def test_dense_gaussian_likelihood_and_posterior_no_reversion(self) -> None:
        """Equal to dense Gaussian conditioning for ``tau = inf``."""
        self.check_dense(model(INF))

    def test_dense_with_shifted_initial_time(self) -> None:
        """The prior time enters through ``t - t0`` only."""
        shifted = model(3.0, initial_time=-1.25)
        self.check_dense(shifted)
        base = model(3.0)
        a = base.fuse(FAST_T, FAST_V, REF_T, REF_V)
        b = shifted.fuse(
            [t - 1.25 for t in FAST_T],
            FAST_V,
            [t - 1.25 for t in REF_T],
            REF_V,
        )
        self.assertAlmostEqual(a.log_likelihood, b.log_likelihood, delta=1e-11)

    def test_held_rate_at_zero_is_mean_reverting(self) -> None:
        """Rate fixed at zero equals ``MeanRevertingBiasModel`` exactly."""
        for tau in (1.7, 6.0, INF):
            m = model(tau, rate_prior_mean=0.0, rate_prior_variance=0.0)
            inner: MeanRevertingBiasModel = m.to_mean_reverting()
            a = m.fuse(FAST_T, FAST_V, REF_T, REF_V)
            b = inner.fuse(FAST_T, FAST_V, REF_T, REF_V)
            self.assertAlmostEqual(a.log_likelihood, b.log_likelihood, delta=1e-11)
            for g, e in zip(a.quantity_mean, b.quantity_mean, strict=True):
                self.assertAlmostEqual(g, e, delta=1e-11)
            for g, e in zip(a.quantity_variance, b.quantity_variance, strict=True):
                self.assertAlmostEqual(g, e, delta=1e-11)
            for g, e in zip(a.bias_mean, b.bias_mean, strict=True):
                self.assertAlmostEqual(g, e, delta=1e-11)
            for g, e in zip(a.bias_variance, b.bias_variance, strict=True):
                self.assertAlmostEqual(g, e, delta=1e-11)

    def test_held_nonzero_rate_is_mean_reverting_on_corrected_readings(self) -> None:
        """A known rate subtracts the line and leaves the mean-reverting model."""
        c0 = 0.31
        m = model(4.0, rate_prior_mean=c0, rate_prior_variance=0.0)
        a = m.fuse(FAST_T, FAST_V, REF_T, REF_V)
        corrected = [v - c0 * t for t, v in zip(FAST_T, FAST_V, strict=True)]
        b = m.to_mean_reverting().fuse(FAST_T, corrected, REF_T, REF_V)
        self.assertAlmostEqual(a.log_likelihood, b.log_likelihood, delta=1e-11)
        for g, e in zip(a.quantity_mean, b.quantity_mean, strict=True):
            self.assertAlmostEqual(g, e, delta=1e-11)
        for g, e in zip(a.quantity_variance, b.quantity_variance, strict=True):
            self.assertAlmostEqual(g, e, delta=1e-11)

    def test_held_rate_is_the_limit_of_a_vanishing_rate_variance(self) -> None:
        """A rate variance of 1e-12 and one of zero give the same fusion."""
        held = model(4.0, rate_prior_mean=0.2, rate_prior_variance=0.0)
        near = model(4.0, rate_prior_mean=0.2, rate_prior_variance=1e-12)
        self.check_dense(held)
        a = held.fuse(FAST_T, FAST_V, REF_T, REF_V)
        b = near.fuse(FAST_T, FAST_V, REF_T, REF_V)
        self.assertAlmostEqual(a.log_likelihood, b.log_likelihood, delta=1e-8)
        for g, e in zip(a.bias_mean, b.bias_mean, strict=True):
            self.assertAlmostEqual(g, e, delta=1e-8)
        for g, e in zip(a.quantity_variance, b.quantity_variance, strict=True):
            self.assertAlmostEqual(g, e, delta=1e-8)
        self.assertEqual(set(a.rate_variance), {0.0})
        self.assertEqual(set(a.rate_mean), {0.2})

    def test_no_reversion_is_the_trending_model(self) -> None:
        """``tau = inf`` equals ``TrendingBiasModel`` with a constant slope."""
        m = model(INF)
        trend = m.to_trending()
        a = m.fuse(FAST_T, FAST_V, REF_T, REF_V)
        b = trend.fuse(FAST_T, FAST_V, REF_T, REF_V)
        slope_mean, slope_var = trend.slope_estimate(b)
        self.assertAlmostEqual(a.log_likelihood, b.log_likelihood, delta=1e-10)
        pairs = (
            (a.quantity_mean, b.quantity_mean),
            (a.quantity_variance, b.quantity_variance),
            (a.bias_mean, b.bias_mean),
            (a.bias_variance, b.bias_variance),
            (a.rate_mean, slope_mean),
            (a.rate_variance, slope_var),
        )
        for got, expected in pairs:
            for g, e in zip(got, expected, strict=True):
                self.assertAlmostEqual(g, e, delta=1e-10 * max(1.0, abs(e)))

    def test_large_reversion_time_approaches_the_trending_limit(self) -> None:
        """The log-likelihood error falls in proportion to ``1 / tau``."""
        limit = model(INF).fuse(FAST_T, FAST_V, REF_T, REF_V).log_likelihood
        errors = [
            abs(model(tau).fuse(FAST_T, FAST_V, REF_T, REF_V).log_likelihood - limit)
            for tau in (1e4, 1e5)
        ]
        self.assertGreater(errors[0], 0.0)
        self.assertAlmostEqual(errors[0] / errors[1], 10.0, delta=0.05)

    def test_the_rate_is_learned_from_a_long_record(self) -> None:
        """A long record gives a rate close to the simulated one."""
        m = model(6.0, rate_prior_variance=1.0, drift_rate=0.2, quantity_rate=0.0)
        rec = m.simulate(400, 0.5, 4, 5)
        fused = m.fuse(
            rec.fast_times, rec.fast_values, rec.reference_times, rec.reference_values
        )
        sd = math.sqrt(fused.rate_variance[-1])
        self.assertLess(sd, 0.02)
        self.assertLess(abs(fused.rate_mean[-1] - rec.true_rate), 4.0 * sd)

    def test_validation(self) -> None:
        """Bad parameters and bad records are refused."""
        with self.assertRaises(ValueError):
            model(0.0)
        with self.assertRaises(ValueError):
            model(2.0, rate_prior_variance=-0.1)
        with self.assertRaises(ValueError):
            model(2.0, rate_prior_mean=INF)
        with self.assertRaises(ValueError):
            model(2.0).to_trending()
        with self.assertRaises(ValueError):
            model(INF, rate_prior_variance=0.0).to_trending()
        with self.assertRaises(ValueError):
            model(2.0).fuse([1.0, 2.0], [1.0], [], [])
        with self.assertRaises(ValueError):
            model(2.0).fuse([], [], [], [])
        with self.assertRaises(ValueError):
            model(2.0).simulate(0, 1.0, 2, 1)
        self.assertAlmostEqual(model(4.0).stationary_variance, 0.35 * 4.0 / 2.0)
        self.assertEqual(model(4.0).with_reversion_time(9.0).reversion_time, 9.0)

    def test_seeded_coverage_and_cost_of_ignoring_the_trend(self) -> None:
        """Nominal coverage with the right model, poor without the rate."""
        m = model(8.0, drift_rate=0.3, quantity_rate=0.05, rate_prior_variance=0.25)
        ignorant = m.to_mean_reverting()
        count = 150
        z = 1.959963984540054
        hit_rate = hit_bias = hit_ignored = 0
        for seed in range(count):
            rec = m.simulate(48, 0.5, 4, 1000 + seed)
            args = (
                rec.fast_times,
                rec.fast_values,
                rec.reference_times,
                rec.reference_values,
            )
            fused = m.fuse(*args)
            sd = math.sqrt(fused.rate_variance[-1])
            hit_rate += abs(fused.rate_mean[-1] - rec.true_rate) <= z * sd
            sdb = math.sqrt(fused.bias_variance[-1])
            hit_bias += abs(fused.bias_mean[-1] - rec.true_bias[-1]) <= z * sdb
            other = ignorant.fuse(*args)
            sdi = math.sqrt(other.bias_variance[-1])
            hit_ignored += abs(other.bias_mean[-1] - rec.true_bias[-1]) <= z * sdi
        se = math.sqrt(0.95 * 0.05 / count)
        self.assertLess(abs(hit_rate / count - 0.95), 3.0 * se)
        self.assertLess(abs(hit_bias / count - 0.95), 3.0 * se)
        self.assertLess(hit_ignored / count, 0.80)


def length_function(seed: int, dim: int, per_coordinate: bool):  # type: ignore[no-untyped-def]
    """Return a smooth positive length function with random coefficients.

    Args:
        seed: Seed of the coefficients.
        dim: Dimension of the positions.
        per_coordinate: Return one length per coordinate if true.

    Returns:
        A map from a position tuple to a length or a tuple of lengths.

    References:
        [EQ-MEAS-FUS-112]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    coef = [[rng.uniform(-1.5, 1.5) for _ in range(dim)] for _ in range(dim)]
    phase = [rng.uniform(0.0, 6.0) for _ in range(dim)]

    def one(x: tuple[float, ...], d: int) -> float:
        return 0.15 + 0.6 * math.exp(
            0.8
            * math.sin(sum(c * v for c, v in zip(coef[d], x, strict=True)) + phase[d])
        )

    if per_coordinate:
        return lambda x: tuple(one(x, d) for d in range(dim))
    return lambda x: one(x, 0)


class GibbsMaternTests(unittest.TestCase):
    """The Matern correlation with an input-dependent length scale."""

    FAMILY = {0.5: "exponential", 1.5: "matern32", 2.5: "matern52"}

    def test_constant_length_equals_the_stationary_matern(self) -> None:
        """Equal to ``CovarianceKernel`` at 1e-12 in one to three dimensions."""
        rng = random.Random(11)
        worst = 0.0
        for dim in (1, 2, 3):
            for ell in (0.4, 1.0, 2.3):
                pts = [tuple(rng.uniform(-2, 2) for _ in range(dim)) for _ in range(9)]
                for nu, family in self.FAMILY.items():
                    got = gibbs_matern_correlation(pts, lambda x, v=ell: v, nu)
                    ref = covariance_matrix(CovarianceKernel(family, 1.0, ell), pts)
                    for gr, rr in zip(got, ref, strict=True):
                        for g, r in zip(gr, rr, strict=True):
                            worst = max(worst, abs(g - r))
                    # One constant length per coordinate gives the same matrix.
                    each = gibbs_matern_correlation(
                        pts, lambda x, v=ell, d=dim: (v,) * d, nu
                    )
                    self.assertEqual(each, got)
        self.assertLess(worst, 1e-12)

    def test_smoothness_one_half_equals_the_exponential_builder(self) -> None:
        """Equal to ``exponential_correlation`` for ``nu = 1/2``."""
        pts = [0.0, 0.3, 1.1, 1.9, 4.0]
        got = gibbs_matern_correlation(pts, lambda x: 0.8, 0.5)
        ref = exponential_correlation(pts, 0.8)
        for gr, rr in zip(got, ref, strict=True):
            for g, r in zip(gr, rr, strict=True):
                self.assertAlmostEqual(g, r, delta=1e-12)

    def test_hand_evaluated_entries(self) -> None:
        """A pair with two different lengths against the written formula."""
        x1, x2, l1, l2 = 0.4, 1.3, 0.35, 0.8

        def length(x: tuple[float, ...]) -> float:
            return l1 if x[0] == x1 else l2

        pre = math.sqrt(2.0 * l1 * l2 / (l1 * l1 + l2 * l2))
        r = abs(x2 - x1) * math.sqrt(2.0 / (l1 * l1 + l2 * l2))
        expected = {
            0.5: pre * math.exp(-r),
            1.5: pre * (1.0 + math.sqrt(3.0) * r) * math.exp(-math.sqrt(3.0) * r),
            2.5: pre
            * (1.0 + math.sqrt(5.0) * r + 5.0 * r * r / 3.0)
            * math.exp(-math.sqrt(5.0) * r),
        }
        for nu, value in expected.items():
            mat = gibbs_matern_correlation([x1, x2], length, nu)
            self.assertAlmostEqual(mat[0][1], value, delta=1e-14)
            self.assertEqual(mat[0][1], mat[1][0])
            self.assertEqual(mat[0][0], 1.0)
        # Two dimensions: the prefactor is a product over the coordinates.
        p, q = (0.2, -0.5), (1.0, 0.4)

        def lengths(x: tuple[float, ...]) -> tuple[float, float]:
            return (0.5, 0.9) if x == p else (1.2, 0.3)

        pre2 = math.sqrt(2.0 * 0.5 * 1.2 / (0.5**2 + 1.2**2)) * math.sqrt(
            2.0 * 0.9 * 0.3 / (0.9**2 + 0.3**2)
        )
        r2 = math.sqrt(
            2.0 * 0.8**2 / (0.5**2 + 1.2**2) + 2.0 * 0.9**2 / (0.9**2 + 0.3**2)
        )
        mat2 = gibbs_matern_correlation([p, q], lengths, 1.5)
        e2 = pre2 * (1.0 + math.sqrt(3.0) * r2) * math.exp(-math.sqrt(3.0) * r2)
        self.assertAlmostEqual(mat2[0][1], e2, delta=1e-14)

    def test_local_expansion_of_the_profiles(self) -> None:
        """``1 - C`` is linear, then quadratic, in the distance."""
        ell = 0.9
        for dist in (1e-4, 1e-5):
            m12 = gibbs_matern_correlation([0.0, dist], lambda x: ell, 0.5)
            m32 = gibbs_matern_correlation([0.0, dist], lambda x: ell, 1.5)
            m52 = gibbs_matern_correlation([0.0, dist], lambda x: ell, 2.5)
            self.assertAlmostEqual((1 - m12[0][1]) / (dist / ell), 1.0, delta=1e-3)
            self.assertAlmostEqual(
                (1 - m32[0][1]) / (1.5 * (dist / ell) ** 2), 1.0, delta=1e-3
            )
            self.assertAlmostEqual(
                (1 - m52[0][1]) / (5.0 / 6.0 * (dist / ell) ** 2), 1.0, delta=1e-3
            )

    def test_positive_semidefinite_on_random_inputs(self) -> None:
        """The smallest eigenvalue of dense matrices is not below -1e-12."""
        smallest = INF
        layouts = 0
        for dim in (1, 2, 3):
            for per_coordinate in (False, True):
                for rep in range(3):
                    seed = 100 * dim + 10 * rep + per_coordinate
                    rng = random.Random(seed)
                    count = 22 if dim == 1 else 16
                    pts = [
                        tuple(rng.uniform(-2.5, 2.5) for _ in range(dim))
                        for _ in range(count)
                    ]
                    fun = length_function(seed, dim, per_coordinate)
                    for nu in (0.5, 1.5, 2.5):
                        mat = gibbs_matern_correlation(pts, fun, nu)
                        values, _ = symmetric_eigen(mat)
                        smallest = min(smallest, min(values))
                        layouts += 1
        self.assertEqual(layouts, 54)
        self.assertGreater(smallest, -1e-12)

    def test_non_stationary_and_bounded(self) -> None:
        """A varying length changes the matrix; entries stay in ``(0, 1]``."""
        pts = [0.0, 0.5, 1.0, 1.5, 2.0]
        fun = length_function(3, 1, False)
        for nu in (0.5, 1.5, 2.5):
            mat = gibbs_matern_correlation(pts, fun, nu)
            for i, row in enumerate(mat):
                self.assertEqual(row[i], 1.0)
                for k, v in enumerate(row):
                    self.assertGreater(v, 0.0)
                    self.assertLessEqual(v, 1.0)
                    self.assertEqual(v, mat[k][i])
            stationary = gibbs_matern_correlation(pts, lambda x: 0.5, nu)
            self.assertGreater(
                max(
                    abs(a - b)
                    for ra, rb in zip(mat, stationary, strict=True)
                    for a, b in zip(ra, rb, strict=True)
                ),
                1e-3,
            )

    def test_covariance_scaling_and_checks(self) -> None:
        """``sigma_i sigma_k C_ik`` plus the independent variances."""
        pts = [0.0, 0.7, 1.9]
        fun = length_function(5, 1, False)
        corr = gibbs_matern_correlation(pts, fun, 2.5)
        sig = (0.5, 1.5, 2.0)
        nug = (0.1, 0.0, 0.3)
        cov = gibbs_matern_covariance(sig, pts, fun, 2.5, independent_variances=nug)
        for i in range(3):
            for k in range(3):
                expected = sig[i] * sig[k] * corr[i][k] + (nug[i] if i == k else 0.0)
                self.assertAlmostEqual(cov[i][k], expected, delta=1e-14)
        with self.assertRaises(ValueError):
            gibbs_matern_covariance((1.0, 1.0), [0.3, 0.3], fun, 1.5)
        gibbs_matern_covariance(
            (1.0, 1.0), [0.3, 0.3], fun, 1.5, independent_variances=(1e-6, 1e-6)
        )

    def test_validation(self) -> None:
        """Unsupported smoothness and bad lengths are refused."""
        for bad in (2.0, 0.0, 3.5, True):
            with self.assertRaises(ValueError):
                gibbs_matern_correlation([0.0, 1.0], lambda x: 1.0, bad)
        with self.assertRaises(ValueError):
            gibbs_matern_correlation([0.0, 1.0], lambda x: -1.0, 1.5)
        with self.assertRaises(ValueError):
            gibbs_matern_correlation([], lambda x: 1.0, 1.5)
        with self.assertRaises(ValueError):
            gibbs_matern_correlation([(0.0,), (1.0, 2.0)], lambda x: 1.0, 1.5)


if __name__ == "__main__":
    unittest.main()
