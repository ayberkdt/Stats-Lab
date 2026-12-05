"""Tests for the profile-likelihood adapter, robust fusion and SBC.

Expected numbers come from fixtures of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with the
fixture ID in the test name where one exists (FX-11-OFFSET-CONFOUNDING);
analytic values are compared at relative 1e-12 with the formula recomputed
here, stored values within half a unit of their last digit. The robust-fusion
and simulation-based-calibration checks have no stored fixture: their
expectations are derived identities (a fixed-point equation, an inequality
between two weighted means, exact rank moments) stated in each docstring.
Seeded runs are independent checks, never expected values.

References:
    [REF-RAUE-ETAL-2009], [REF-TALTS-ETAL-2018],
    [REF-LANGE-LITTLE-TAYLOR-1989].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.measurement import (
    conjugate_normal_sbc,
    identifiability_report,
    numerical_hessian,
    offset_intercept_jacobian,
    profile_adapter,
    robust_fusion,
    simulation_based_calibration,
)
from uncertis.stats.distributions import ChiSquare


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place, scaled for an exponent if present.

    References:
        [REF-RAUE-ETAL-2009]. No mathematical equation is evaluated.

    """
    mantissa, _, exponent = text.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


class Checks(unittest.TestCase):
    """Shared assertions."""

    def assertStored(self, value: float, text: str) -> None:
        """Assert a value equals a stored decimal within half a last unit."""
        self.assertLessEqual(abs(value - float(text)), half_unit(text))

    def assertRel(self, value: float, expected: float, tol: float = 1e-12) -> None:
        """Assert relative agreement with a recomputed analytic value."""
        self.assertLessEqual(abs(value - expected), tol * max(1.0, abs(expected)))


XS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
YS = (1.1, 2.9, 5.2, 7.1, 8.8, 11.2, 13.1, 14.9)
SIGMA = 0.5


def line_nll(theta: tuple[float, ...]) -> float:
    """Return the negative log-likelihood of a line with known noise."""
    return math.fsum(
        (y - theta[0] - theta[1] * x) ** 2 for x, y in zip(XS, YS, strict=True)
    ) / (2.0 * SIGMA**2)


class ProfileLinearGaussian(Checks):
    """Profile interval and Wald interval coincide for a linear-Gaussian model."""

    def fit(self) -> tuple[float, float, float]:
        """Return intercept, slope and the exact slope standard error."""
        n = len(XS)
        sx, sy = math.fsum(XS), math.fsum(YS)
        sxx = math.fsum(x * x for x in XS)
        sxy = math.fsum(x * y for x, y in zip(XS, YS, strict=True))
        b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        a = (sy - b * sx) / n
        return a, b, SIGMA / math.sqrt(sxx - sx * sx / n)

    def test_profile_equals_quadratic_and_interval_equals_wald(self) -> None:
        """Slope profile: LR(t) = ((t - b) / se)^2 and the interval is b +- z se.

        The linear interpolation of the library's interval error is at most
        h^2 / (8 d) for a quadratic ratio, with h the grid step and d the
        distance of the endpoint from the estimate; that bound plus the
        optimizer tolerance is the tolerance used.
        """
        a, b, se = self.fit()
        step = 0.125 * se
        grid = [b + step * (k - 40) for k in range(81)]
        r = profile_adapter(line_nll, (a, b), 1, grid)
        self.assertTrue(r.all_converged)
        self.assertFalse(r.improved_estimate_found)
        for t, ratio in zip(r.grid, r.likelihood_ratio, strict=True):
            self.assertLessEqual(abs(ratio - ((t - b) / se) ** 2), 1e-6)
        z = NormalDist().inv_cdf(0.975)
        d = z * se
        tol = (step * step) / (8.0 * d) + 1e-9
        assert r.lower is not None and r.upper is not None
        assert r.wald_lower is not None and r.wald_upper is not None
        assert r.wald_standard_error is not None
        self.assertLessEqual(abs(r.wald_standard_error - se), 1e-7 * se)
        self.assertLessEqual(abs(r.wald_lower - (b - d)), 1e-6 * se)
        self.assertLessEqual(abs(r.lower - r.wald_lower), tol)
        self.assertLessEqual(abs(r.upper - r.wald_upper), tol)
        self.assertEqual(r.classification, "identified")
        self.assertTrue(r.connected)
        self.assertAlmostEqual(r.threshold, ChiSquare(1.0).quantile(0.95), places=12)

    def test_intercept_profile_uses_conditional_optimum(self) -> None:
        """The profile of the intercept needs the slope re-optimized."""
        a, b, _ = self.fit()
        n = len(XS)
        sxx = math.fsum(x * x for x in XS)
        sx = math.fsum(XS)
        se_a = SIGMA * math.sqrt(sxx / (n * sxx - sx * sx))
        grid = [a + se_a * (k - 20) * 0.2 for k in range(41)]
        r = profile_adapter(line_nll, (a, b), 0, grid)
        for t, ratio in zip(r.grid, r.likelihood_ratio, strict=True):
            self.assertLessEqual(abs(ratio - ((t - a) / se_a) ** 2), 1e-6)

    def test_numerical_hessian_is_exact_for_a_quadratic(self) -> None:
        """J'J / sigma^2 for the straight line."""
        h = numerical_hessian(line_nll, (1.0, 2.0))
        n = len(XS)
        sx = math.fsum(XS)
        sxx = math.fsum(x * x for x in XS)
        expected = ((n, sx), (sx, sxx))
        for i in range(2):
            for j in range(2):
                self.assertLessEqual(
                    abs(h[i][j] - expected[i][j] / SIGMA**2),
                    1e-5 * expected[i][j] / SIGMA**2,
                )

    def test_practical_nonidentifiability_is_not_flat(self) -> None:
        """A weakly informative datum: the profile rises but never crosses.

        One parameter, sigma = 3: the largest ratio on [-3, 5] is
        (4 / 3)^2 = 1.78, below the 3.84 threshold and above the flat limit.
        """

        def nll(theta: tuple[float, ...]) -> float:
            """Return ``(theta - 1)^2 / (2 * 9)``."""
            return (theta[0] - 1.0) ** 2 / 18.0

        grid = [-3.0 + 0.25 * k for k in range(33)]
        r = profile_adapter(nll, (1.0,), 0, grid)
        self.assertEqual(r.classification, "practically_nonidentifiable")
        self.assertEqual(r.lower_status, "unbounded_within_grid")
        self.assertEqual(r.upper_status, "unbounded_within_grid")
        self.assertIsNone(r.lower)
        self.assertLessEqual(abs(r.flatness - (4.0 / 3.0) ** 2), 1e-9)

    def test_option_validation(self) -> None:
        """A flat tolerance outside (0, 1) is refused."""
        with self.assertRaises(ValueError):
            profile_adapter(
                line_nll, (1.0, 2.0), 0, (0.0, 1.0, 2.0), flat_tolerance=1.5
            )


class ProfileOffsetConfounding(Checks):
    """FX-11-OFFSET-CONFOUNDING: a flat profile without the anchor."""

    Z = (1.0, 1.2, 0.9, 1.1, 0.8)
    ZCAL = 0.3

    def nll(self, anchor: bool):  # type: ignore[no-untyped-def]
        """Return the unit-variance negative log-likelihood of ``(c, b)``."""

        def value(theta: tuple[float, ...]) -> float:
            """Return ``0.5 sum r^2`` for readings ``c + b`` and the anchor ``b``."""
            total = math.fsum((z - theta[0] - theta[1]) ** 2 for z in self.Z)
            if anchor:
                total += (self.ZCAL - theta[1]) ** 2
            return 0.5 * total

        return value

    def test_fx_11_offset_confounding_rank_matches_flat_profile(self) -> None:
        """FX-11-OFFSET-CONFOUNDING: rank 1 (3.16228, 0) and a flat profile."""
        rep = identifiability_report(offset_intercept_jacobian(5))
        self.assertStored(rep.singular_values[0], "3.16228")
        self.assertLessEqual(rep.singular_values[1], 1e-15)
        mean = math.fsum(self.Z) / 5.0
        grid = [mean / 2.0 + 0.5 * k for k in range(-6, 7)]
        r = profile_adapter(self.nll(False), (mean / 2.0, mean / 2.0), 0, grid)
        self.assertEqual(r.classification, "flat_profile")
        self.assertLessEqual(r.flatness, 1e-9)
        self.assertIsNone(r.lower)
        self.assertIsNone(r.upper)
        self.assertIsNone(r.wald_standard_error)

    def test_fx_11_offset_confounding_anchor_identifies_the_offset(self) -> None:
        """FX-11-OFFSET-CONFOUNDING: (3.24422, 0.689248) and Var(c) = 6 / 5.

        With the anchor J'J = [[5, 5], [5, 6]] so the covariance of
        ``(c, b)`` is ``[[6, -5], [-5, 5]] / 5``; the profile interval of the
        offset is the Wald interval ``c +- 1.96 sqrt(6 / 5)``.
        """
        rep = identifiability_report(offset_intercept_jacobian(5, anchor=True))
        self.assertStored(rep.singular_values[0], "3.24422")
        self.assertStored(rep.singular_values[1], "0.689248")
        b = self.ZCAL
        c = math.fsum(self.Z) / 5.0 - 0.0
        # Normal equations: the anchor fixes b through (5 + 1) b + 5 c = sum z + zcal.
        # Solve [[5, 5], [5, 6]] [c, b] = [sum z, sum z + zcal].
        sz = math.fsum(self.Z)
        det = 5.0 * 6.0 - 25.0
        c = (6.0 * sz - 5.0 * (sz + self.ZCAL)) / det
        b = (-5.0 * sz + 5.0 * (sz + self.ZCAL)) / det
        se = math.sqrt(6.0 / 5.0)
        step = 0.1 * se
        grid = [c + step * (k - 50) for k in range(101)]
        r = profile_adapter(self.nll(True), (c, b), 0, grid)
        self.assertEqual(r.classification, "identified")
        d = NormalDist().inv_cdf(0.975) * se
        tol = step * step / (8.0 * d) + 1e-9
        assert r.lower is not None and r.upper is not None
        self.assertLessEqual(abs(r.lower - (c - d)), tol)
        self.assertLessEqual(abs(r.upper - (c + d)), tol)
        assert r.wald_standard_error is not None
        self.assertLessEqual(abs(r.wald_standard_error - se), 1e-7)


Y_CLEAN = (10.02, 9.98, 10.05, 10.01, 9.96, 10.03)
S_DECL = (0.03, 0.04, 0.05, 0.03, 0.04, 0.05)


def gls(y: tuple[float, ...], s: tuple[float, ...]) -> float:
    """Return the inverse-variance weighted mean."""
    w = [1.0 / v**2 for v in s]
    return math.fsum(a * b for a, b in zip(w, y, strict=True)) / math.fsum(w)


class RobustFusionChecks(Checks):
    """Student t and mixture fusion against generalized least squares."""

    def test_gls_limit_is_exact(self) -> None:
        """Weights (nu + 1) / (nu + z^2) tend to one: nu = 1e12 gives GLS.

        The weight differs from one by at most z^2 / nu, so the estimate
        differs from GLS by a relative amount of the order 1e-12.
        """
        r = robust_fusion(Y_CLEAN, S_DECL, dof=1e12)
        self.assertRel(r.estimate, gls(Y_CLEAN, S_DECL), 1e-9)
        self.assertRel(r.gls_estimate, gls(Y_CLEAN, S_DECL))
        self.assertRel(
            r.gls_standard_uncertainty,
            1.0 / math.sqrt(math.fsum(1.0 / v**2 for v in S_DECL)),
        )
        assert r.standard_uncertainty is not None
        self.assertRel(r.standard_uncertainty, r.gls_standard_uncertainty, 1e-5)

    def check_bound(self, y: tuple[float, ...], model: str) -> None:
        """Assert the derived bound between the robust and the GLS estimate.

        Both are positive-weight means of the same values, with weights
        ``g_i`` (GLS) and ``a_i = g_i r_i / sum g r``. Hence
        ``|a_i - g_i| <= g_i (r_max / r_min - 1)`` and
        ``|mu_rob - mu_gls| <= (r_max / r_min - 1) sum g_i |y_i - mu_gls|``.
        """
        r = robust_fusion(y, S_DECL, model=model)
        g = [1.0 / v**2 for v in S_DECL]
        total = math.fsum(g)
        mu = gls(y, S_DECL)
        spread = math.fsum(
            gi / total * abs(yi - mu) for gi, yi in zip(g, y, strict=True)
        )
        ratio = max(r.weights) / min(r.weights)
        self.assertLessEqual(abs(r.estimate - mu), (ratio - 1.0) * spread + 1e-12)
        self.assertTrue(r.converged)

    def test_no_outlier_stays_within_the_derived_bound_of_gls(self) -> None:
        """Without an outlier both models are within the weight-ratio bound."""
        self.check_bound(Y_CLEAN, "student_t")
        self.check_bound(Y_CLEAN, "mixture")

    def test_student_t_fixed_point_and_curvature(self) -> None:
        """The estimate solves the t score equation; u is the curvature.

        Score: ``sum psi(z_i) / s_i = 0`` with ``psi(z) = (nu + 1) z / (nu +
        z^2)``. Observed information: ``sum (nu + 1) (nu - z^2) / (nu +
        z^2)^2 / s_i^2``; ``u = 1 / sqrt(information)``.
        """
        nu = 4.0
        r = robust_fusion(Y_CLEAN, S_DECL, dof=nu)
        z = [(y - r.estimate) / s for y, s in zip(Y_CLEAN, S_DECL, strict=True)]
        score = math.fsum(
            (nu + 1.0) * zi / (nu + zi * zi) / s
            for zi, s in zip(z, S_DECL, strict=True)
        )
        self.assertLessEqual(abs(score), 1e-9)
        info = math.fsum(
            (nu + 1.0) * (nu - zi * zi) / (nu + zi * zi) ** 2 / s**2
            for zi, s in zip(z, S_DECL, strict=True)
        )
        assert r.standard_uncertainty is not None
        self.assertRel(r.standard_uncertainty, 1.0 / math.sqrt(info), 1e-5)
        for w, zi in zip(r.weights, z, strict=True):
            self.assertRel(w, (nu + 1.0) / (nu + zi * zi))

    def test_outlying_laboratory_is_downweighted(self) -> None:
        """One laboratory 14 declared sigmas away: weight ~0.02, small shift.

        The robust estimate is within a quarter of the contaminated-GLS error
        of the GLS of the five clean laboratories (observed ratios are
        0.07 and 0.09; the quarter is a stated screening level).
        """
        y = list(Y_CLEAN)
        y[4] = 10.6
        yt = tuple(y)
        clean_y = tuple(v for i, v in enumerate(yt) if i != 4)
        clean_s = tuple(v for i, v in enumerate(S_DECL) if i != 4)
        truth = gls(clean_y, clean_s)
        bad = abs(gls(yt, S_DECL) - truth)
        for model in ("student_t", "mixture"):
            r = robust_fusion(yt, S_DECL, model=model)
            self.assertLess(r.weights[4], 0.05)
            self.assertLess(abs(r.estimate - truth), 0.25 * bad)
            self.assertEqual(r.gls_estimate, gls(yt, S_DECL))
            self.assertTrue(r.converged)
        mix = robust_fusion(yt, S_DECL, model="mixture")
        assert mix.outlier_probabilities is not None
        self.assertGreater(mix.outlier_probabilities[4], 0.99)
        self.assertTrue(
            all(p < 0.1 for i, p in enumerate(mix.outlier_probabilities) if i != 4)
        )
        self.assertGreater(mix.contamination or 0.0, 0.05)

    def test_mixture_fixed_point_with_declared_contamination(self) -> None:
        """With pi and kappa fixed the estimate maximizes the marginal likelihood.

        The marginal log-likelihood of the common mean is recomputed here
        from the mixture density; its central-difference derivative at the
        estimate is zero (EM fixed point) and its curvature gives ``u``.
        """
        y = list(Y_CLEAN)
        y[4] = 10.6
        pi, kappa = 0.1, 25.0
        r = robust_fusion(
            tuple(y), S_DECL, model="mixture", contamination=pi, inflation=kappa
        )

        def loglik(mu: float) -> float:
            """Return the marginal log-likelihood of the mixture model."""
            total = 0.0
            for yi, si in zip(y, S_DECL, strict=True):
                z = (yi - mu) / si
                narrow = math.exp(-0.5 * z * z) / (si * math.sqrt(2.0 * math.pi))
                wide_s = si * math.sqrt(kappa)
                wide = math.exp(-0.5 * (z * si / wide_s) ** 2) / (
                    wide_s * math.sqrt(2.0 * math.pi)
                )
                total += math.log((1.0 - pi) * narrow + pi * wide)
            return total

        h = 2e-4
        score = (loglik(r.estimate + h) - loglik(r.estimate - h)) / (2.0 * h)
        h2 = 2e-3 * min(S_DECL)
        curvature = (
            loglik(r.estimate + h2) - 2.0 * loglik(r.estimate) + loglik(r.estimate - h2)
        ) / h2**2
        assert r.standard_uncertainty is not None
        self.assertRel(r.standard_uncertainty, 1.0 / math.sqrt(-curvature), 1e-4)
        # score / curvature is the distance to the true maximum: below 1e-6 u.
        self.assertLessEqual(abs(score / curvature), 1e-6 * r.standard_uncertainty)
        self.assertEqual(r.contamination, pi)

    def test_input_validation(self) -> None:
        """Too few laboratories, bad variances and unknown models are refused."""
        with self.assertRaises(ValueError):
            robust_fusion((1.0, 2.0), (1.0, 1.0))
        with self.assertRaises(ValueError):
            robust_fusion((1.0, 2.0, 3.0), (1.0, 0.0, 1.0))
        with self.assertRaises(ValueError):
            robust_fusion((1.0, 2.0, 3.0), (1.0, 1.0, 1.0), model="huber")
        with self.assertRaises(ValueError):
            robust_fusion(
                (1.0, 2.0, 3.0), (1.0, 1.0, 1.0), model="mixture", inflation=1.0
            )


class SimulationBasedCalibration(Checks):
    """Rank statistics for the conjugate normal model."""

    KW = {
        "prior_mean": 0.0,
        "prior_sd": 2.0,
        "noise_sd": 1.0,
        "observations": 5,
        "replications": 2000,
        "draws": 63,
        "bins": 16,
    }

    def test_correct_posterior_is_not_flagged(self) -> None:
        """Exact posterior: ranks uniform on 0..63, expected 125 per bin.

        The chi-square statistic has 15 degrees of freedom; at level 0.01 a
        correct sampler is flagged with probability 0.01, and the fixed seed
        gives a reproducible run.
        """
        r = conjugate_normal_sbc(seed=20261202, **self.KW)
        self.assertEqual(sum(r.counts), 2000)
        self.assertEqual(r.expected, 125.0)
        self.assertEqual(r.dof, 15)
        self.assertEqual(min(r.ranks) >= 0 and max(r.ranks) <= 63, True)
        chi = math.fsum((c - 125.0) ** 2 / 125.0 for c in r.counts)
        self.assertRel(r.chi_square, chi)
        self.assertRel(r.p_value, ChiSquare(15.0).sf(chi))
        self.assertFalse(r.flagged)
        self.assertEqual(r.patterns, ())
        self.assertTrue(r.expected_count_ok)

    def test_wrong_posteriors_are_flagged_with_the_right_shape(self) -> None:
        """Too narrow, too wide and shifted posteriors fail the rank test."""
        narrow = conjugate_normal_sbc(seed=20261202, posterior_sd_factor=0.7, **self.KW)
        wide = conjugate_normal_sbc(seed=20261202, posterior_sd_factor=1.4, **self.KW)
        shifted = conjugate_normal_sbc(seed=20261202, posterior_shift=0.3, **self.KW)
        for r in (narrow, wide, shifted):
            self.assertTrue(r.flagged)
            self.assertLess(r.p_value, 1e-10)
        self.assertEqual(narrow.patterns, ("overconfident",))
        self.assertEqual(wide.patterns, ("underconfident",))
        self.assertEqual(shifted.patterns, ("posterior_too_high",))
        # A U shape puts more ranks in the outer bins than in the middle ones.
        self.assertGreater(narrow.counts[0] + narrow.counts[-1], 2 * 125.0)
        self.assertLess(wide.counts[0] + wide.counts[-1], 2 * 125.0)

    def test_same_seed_same_ranks(self) -> None:
        """The run is reproducible for a fixed seed."""
        a = conjugate_normal_sbc(seed=7, **{**self.KW, "replications": 200})
        b = conjugate_normal_sbc(seed=7, **{**self.KW, "replications": 200})
        c = conjugate_normal_sbc(seed=8, **{**self.KW, "replications": 200})
        self.assertEqual(a.ranks, b.ranks)
        self.assertNotEqual(a.ranks, c.ranks)

    def test_discrete_parameter_ties_are_randomized(self) -> None:
        """A parameter on {0..4} with an exact posterior stays uniform.

        Prior uniform, ``y | theta ~ Binomial(4, (theta + 1) / 6)``; the
        posterior is the normalized pmf. Many posterior draws equal the
        prior draw, and breaking those ties uniformly at random keeps the
        ranks uniform; counting ties as below would not.
        """

        def pmf(y: int, theta: int) -> float:
            """Return the binomial probability of ``y`` given ``theta``."""
            p = (theta + 1) / 6.0
            return math.comb(4, y) * p**y * (1.0 - p) ** (4 - y)

        def prior(rng: random.Random) -> float:
            """Draw ``theta`` uniformly from 0..4."""
            return float(rng.randrange(5))

        def simulate(theta: float, rng: random.Random) -> int:
            """Draw the number of successes."""
            p = (theta + 1.0) / 6.0
            return sum(1 for _ in range(4) if rng.random() < p)

        def posterior(y: int, rng: random.Random, count: int) -> list[float]:
            """Draw from the exact discrete posterior."""
            weights = [pmf(y, t) for t in range(5)]
            return [float(v) for v in rng.choices(range(5), weights=weights, k=count)]

        r = simulation_based_calibration(
            prior, simulate, posterior, replications=2000, draws=31, bins=8, seed=11
        )
        self.assertGreater(r.ties, 1000)
        self.assertFalse(r.flagged)
        self.assertTrue(r.expected_count_ok)

    def test_validation(self) -> None:
        """Bins must divide draws + 1; the sampler must return `draws` values."""
        kw = {**self.KW, "bins": 10}
        with self.assertRaises(ValueError):
            conjugate_normal_sbc(seed=1, **kw)
        with self.assertRaises(ValueError):
            simulation_based_calibration(
                lambda rng: 0.0,
                lambda t, rng: 0,
                lambda d, rng, n: [0.0],
                replications=4,
                draws=3,
                bins=2,
                seed=1,
            )


if __name__ == "__main__":
    unittest.main()
