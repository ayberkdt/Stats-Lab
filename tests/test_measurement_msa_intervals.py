"""Tests for gauge and consensus intervals, the nested layout and Phase II charts.

Expected numbers come from fixtures of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with the fixture
ID in the test name, or from closed forms recomputed here by a different
route (projection matrices for the nested layout, a two-dimensional grid for
the hierarchical Bayes consensus, the suffix-sum form of the CUSUM). Simulated
coverage is an independent check with a binomial standard error and a fixed
seed, never an expected value.

References:
    [EQ-MEAS-MSA-011], [EQ-MEAS-MSA-012], [EQ-MEAS-MSA-013],
    [EQ-MEAS-MSA-014], [EQ-MEAS-ILC-007], [EQ-MEAS-ILC-008].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    check_standard_monitor,
    crossed_gauge_study,
    crossed_mls_intervals,
    crossed_parametric_bootstrap,
    hierarchical_consensus,
    mls_interval,
    nested_gauge_study,
    phase_one_check_standard,
    phase_two_shewhart,
    tau2_q_profile_interval,
)
from uncertis.stats.distributions import ChiSquare

GRR = [
    [[10.1, 10.3], [10.4, 10.2], [10.0, 10.1]],
    [[12.2, 12.0], [12.5, 12.6], [12.1, 12.2]],
    [[9.4, 9.6], [9.9, 9.8], [9.5, 9.3]],
    [[11.0, 11.2], [11.4, 11.3], [10.9, 11.1]],
    [[13.1, 12.9], [13.4, 13.3], [13.0, 13.2]],
]  # FX-06-GRR-BALANCED

PT_X = [10.12, 10.31, 9.95, 10.48, 10.05, 10.62]  # FX-06-PT-CONSENSUS
PT_U = [0.05, 0.08, 0.06, 0.10, 0.05, 0.09]

SQRT_PI = math.sqrt(math.pi)


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored decimal.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(abs(actual - float(text)), half_unit(text) * 1.0000001)


def q_direct(x: list[float], u: list[float], tau2: float) -> float:
    """Return ``Q(tau^2)`` as ``sum w x^2 - (sum w x)^2 / sum w``.

    Args:
        x: Reported values.
        u: Stated standard uncertainties.
        tau2: Between-laboratory variance.

    Returns:
        The generalized Cochran statistic by the expanded form.

    References:
        [EQ-MEAS-ILC-007].

    """
    w = [1.0 / (a * a + tau2) for a in u]
    sw = math.fsum(w)
    swx = math.fsum(a * b for a, b in zip(w, x, strict=True))
    swxx = math.fsum(a * b * b for a, b in zip(w, x, strict=True))
    return swxx - swx * swx / sw


def simulate_crossed(
    rng: random.Random, p: int, o: int, r: int, comp: dict[str, float]
) -> list[list[list[float]]]:
    """Draw one balanced crossed gauge study from random effects.

    Args:
        rng: Random generator.
        p: Parts.
        o: Operators.
        r: Replicates.
        comp: Variances ``part``, ``operator``, ``interaction``, ``repeatability``.

    Returns:
        ``y[i][j][k]``.

    References:
        [EQ-MEAS-MSA-001].

    """
    part = [rng.gauss(0.0, math.sqrt(comp["part"])) for _ in range(p)]
    oper = [rng.gauss(0.0, math.sqrt(comp["operator"])) for _ in range(o)]
    return [
        [
            [
                10.0
                + part[i]
                + oper[j]
                + inter
                + rng.gauss(0.0, math.sqrt(comp["repeatability"]))
                for _ in range(r)
            ]
            for j in range(o)
            for inter in [rng.gauss(0.0, math.sqrt(comp["interaction"]))]
        ]
        for i in range(p)
    ]


class TestQProfile(StoredValueMixin):
    """Q-profile interval for tau^2 (FX-06-PT-CONSENSUS)."""

    def test_fx_06_pt_consensus_q_at_zero(self) -> None:
        """FX-06-PT-CONSENSUS: Q(0) = 57.58350369."""
        r = tau2_q_profile_interval(PT_X, PT_U)
        self.assertStored(r.q_at_zero, "57.58350369")
        self.assertAlmostEqual(r.q_at_zero, q_direct(PT_X, PT_U, 0.0), delta=1e-9)

    def test_fx_06_pt_consensus_ends_solve_the_q_equation(self) -> None:
        """FX-06-PT-CONSENSUS: Q at each end equals the chi-square quantile."""
        r = tau2_q_profile_interval(PT_X, PT_U, level=0.95)
        dist = ChiSquare(5)
        self.assertEqual(r.method, "Q-profile")
        self.assertAlmostEqual(
            q_direct(PT_X, PT_U, r.tau2_lower), dist.quantile(0.975), delta=1e-8
        )
        self.assertAlmostEqual(
            q_direct(PT_X, PT_U, r.tau2_upper), dist.quantile(0.025), delta=1e-8
        )
        self.assertAlmostEqual(r.tau_lower**2, r.tau2_lower, places=14)
        self.assertEqual(r.notes, ())

    def test_fx_06_pt_consensus_interval_contains_the_estimates(self) -> None:
        """FX-06-PT-CONSENSUS: DL, PM and REML estimates lie inside."""
        r = tau2_q_profile_interval(PT_X, PT_U)
        for estimate in (0.04568831717, 0.06190607542, 0.0612155):
            self.assertLess(r.tau2_lower, estimate)
            self.assertLess(estimate, r.tau2_upper)

    def test_fx_06_pt_consensus_paule_mandel_has_q_equal_dof(self) -> None:
        """FX-06-PT-CONSENSUS: Q(tau2_PM) = n - 1, between the interval ends."""
        pm = 0.06190607542
        self.assertAlmostEqual(q_direct(PT_X, PT_U, pm), 5.0, delta=1e-6)

    def test_levels_are_nested(self) -> None:
        """A higher level gives a wider interval."""
        a = tau2_q_profile_interval(PT_X, PT_U, level=0.80)
        b = tau2_q_profile_interval(PT_X, PT_U, level=0.95)
        self.assertLess(b.tau2_lower, a.tau2_lower)
        self.assertGreater(b.tau2_upper, a.tau2_upper)

    def test_homogeneous_results_have_lower_end_zero(self) -> None:
        """Mild homogeneity: Q(0) below the upper quantile, lower end at zero."""
        x = [10.0, 10.06, 9.95, 10.08, 9.97, 10.02]
        r = tau2_q_profile_interval(x, [0.05] * 6)
        self.assertEqual(r.tau2_lower, 0.0)
        self.assertTrue(any("lower end at zero" in n for n in r.notes))
        self.assertGreater(r.tau2_upper, 0.0)
        self.assertAlmostEqual(
            q_direct(x, [0.05] * 6, r.tau2_upper),
            ChiSquare(5).quantile(0.025),
            delta=1e-8,
        )

    def test_very_homogeneous_results_give_a_degenerate_interval(self) -> None:
        """Q(0) below the lower quantile: both ends at zero, both noted."""
        x = [10.00, 10.01, 9.99, 10.02, 9.98, 10.00]
        r = tau2_q_profile_interval(x, [0.05] * 6)
        self.assertEqual((r.tau2_lower, r.tau2_upper), (0.0, 0.0))
        self.assertEqual(len(r.notes), 2)

    def test_two_results_are_flagged(self) -> None:
        """Two results are flagged as unidentified."""
        r = tau2_q_profile_interval([1.0, 1.5], [0.1, 0.1])
        self.assertTrue(any("two results" in n for n in r.notes))

    def test_invalid_inputs_raise(self) -> None:
        """Unsupported inputs raise ValueError."""
        with self.assertRaises(ValueError):
            tau2_q_profile_interval([1.0], [0.1])
        with self.assertRaises(ValueError):
            tau2_q_profile_interval([1.0, 2.0], [0.1])
        with self.assertRaises(ValueError):
            tau2_q_profile_interval([1.0, 2.0], [0.1, 0.0])
        with self.assertRaises(ValueError):
            tau2_q_profile_interval(PT_X, PT_U, level=1.0)

    def test_simulated_coverage_of_the_q_profile_interval(self) -> None:
        """Coverage of the 95 % interval in 400 seeded runs (model is exact)."""
        rng = random.Random(20261202)
        tau = 0.2
        reps = 400
        hits = 0
        for _ in range(reps):
            x = [10.0 + rng.gauss(0.0, tau) + rng.gauss(0.0, a) for a in PT_U]
            r = tau2_q_profile_interval(x, PT_U)
            hits += r.tau2_lower <= tau * tau <= r.tau2_upper
        cov = hits / reps
        mcse = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(cov - 0.95), 3.5 * mcse, msg=f"coverage {cov}")


class TestHierarchicalConsensus(StoredValueMixin):
    """Hierarchical Bayes consensus with a declared prior on tau."""

    def brute_force(self, scale: float, top: float) -> tuple[float, float]:
        """Return posterior means of ``mu`` and ``tau`` from a joint grid.

        Args:
            scale: Half-Cauchy scale.
            top: Upper end of the ``tau`` grid.

        Returns:
            ``(E mu, E tau)`` by summation over a ``(mu, tau)`` grid.

        References:
            [EQ-MEAS-ILC-008].

        """
        nt, nm = 400, 900
        mus = [9.5 + 2.0 * (i + 0.5) / nm for i in range(nm)]
        total = sm = st = 0.0
        for jt in range(nt):
            tau = top * (jt + 0.5) / nt
            prior = 1.0 / (1.0 + (tau / scale) ** 2)
            s = [a * a + tau * tau for a in PT_U]
            norm = prior * math.prod(1.0 / math.sqrt(v) for v in s)
            for mu in mus:
                q = sum((a - mu) ** 2 / v for a, v in zip(PT_X, s, strict=True))
                wgt = norm * math.exp(-0.5 * q)
                total += wgt
                sm += wgt * mu
                st += wgt * tau
        return sm / total, st / total

    def test_fx_06_pt_consensus_matches_a_two_dimensional_grid(self) -> None:
        """FX-06-PT-CONSENSUS: same posterior means as a joint (mu, tau) grid."""
        fit = hierarchical_consensus(
            PT_X, PT_U, prior="half-cauchy", prior_scale=0.1, tau_max=3.0
        )
        mu_ref, tau_ref = self.brute_force(0.1, 3.0)
        self.assertAlmostEqual(fit.mu_mean, mu_ref, delta=2e-4)
        self.assertAlmostEqual(fit.tau_mean, tau_ref, delta=2e-3)

    def test_fx_06_pt_consensus_posterior_near_the_estimators(self) -> None:
        """FX-06-PT-CONSENSUS: the posterior mean of mu is near mu_PM and mu_DL."""
        fit = hierarchical_consensus(PT_X, PT_U, prior="half-normal", prior_scale=0.2)
        self.assertLess(abs(fit.mu_mean - 10.24617279), 0.01)
        self.assertLess(abs(fit.mu_mean - 10.24341556), 0.01)
        self.assertLess(fit.mu_lower, fit.mu_median)
        self.assertLess(fit.mu_median, fit.mu_upper)
        # the weighted mean 10.15581079 ignores tau and sits well below
        self.assertGreater(fit.mu_mean - 10.15581079, 0.05)
        self.assertGreater(fit.mu_sd, 1.0 / math.sqrt(sum(1 / a**2 for a in PT_U)))

    def test_grid_convergence(self) -> None:
        """Doubling the grid changes the summaries by under 1e-5 relatively."""
        kw = {"prior": "half-cauchy", "prior_scale": 0.1, "tau_max": 3.0}
        a = hierarchical_consensus(PT_X, PT_U, grid=2000, **kw)  # type: ignore[arg-type]
        b = hierarchical_consensus(PT_X, PT_U, grid=4000, **kw)  # type: ignore[arg-type]
        for name in ("mu_mean", "mu_sd", "tau_mean", "tau_median", "mu_lower"):
            va, vb = getattr(a, name), getattr(b, name)
            self.assertLess(abs(va - vb), 1e-5 * abs(vb), msg=name)

    def test_identical_results_give_that_value(self) -> None:
        """Equal results: the posterior mean of mu is that value exactly."""
        fit = hierarchical_consensus(
            [5.0, 5.0, 5.0, 5.0], [0.1] * 4, prior="half-normal", prior_scale=0.1
        )
        self.assertAlmostEqual(fit.mu_mean, 5.0, places=12)
        self.assertAlmostEqual(fit.mu_median, 5.0, places=9)
        self.assertLess(fit.tau_median, 0.1)

    def test_prior_changes_the_answer_for_few_results(self) -> None:
        """Two results: tau is unidentified, so the prior sets the width."""
        x, u = [10.0, 10.2], [0.05, 0.05]
        narrow = hierarchical_consensus(
            x, u, prior="half-normal", prior_scale=0.05, tau_max=2.0
        )
        wide = hierarchical_consensus(
            x, u, prior="half-normal", prior_scale=1.0, tau_max=20.0
        )
        self.assertGreater(wide.tau_median, 2.0 * narrow.tau_median)
        self.assertTrue(any("two results" in n for n in wide.notes))

    def test_uniform_prior_is_labelled(self) -> None:
        """The uniform prior is a stated cut at tau_max."""
        fit = hierarchical_consensus(PT_X, PT_U, prior="uniform", tau_max=2.0)
        self.assertEqual(fit.prior, "uniform")
        self.assertIsNone(fit.prior_scale)
        self.assertTrue(any("cut at tau_max" in n for n in fit.notes))

    def test_invalid_inputs_raise(self) -> None:
        """Unsupported priors and arguments raise ValueError."""
        with self.assertRaises(ValueError):
            hierarchical_consensus(PT_X, PT_U, prior="half-cauchy")
        with self.assertRaises(ValueError):
            hierarchical_consensus(PT_X, PT_U, prior="uniform")
        with self.assertRaises(ValueError):
            hierarchical_consensus(
                PT_X, PT_U, prior="uniform", prior_scale=1.0, tau_max=2.0
            )
        with self.assertRaises(ValueError):
            hierarchical_consensus(
                PT_X,
                PT_U,
                prior="jeffreys",
                prior_scale=1.0,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            hierarchical_consensus(PT_X, PT_U, prior="half-normal", prior_scale=-1.0)
        with self.assertRaises(ValueError):
            hierarchical_consensus(
                PT_X, PT_U, prior="half-normal", prior_scale=0.2, grid=10
            )
        with self.assertRaises(ValueError):
            # a posterior with mass at the edge of a too short grid
            hierarchical_consensus(
                PT_X, PT_U, prior="half-cauchy", prior_scale=0.1, tau_max=0.25
            )


class TestMls(StoredValueMixin):
    """Modified large-sample intervals and the crossed gauge study."""

    def test_single_term_is_the_exact_chi_square_interval(self) -> None:
        """One mean square: interval is nu MS / chi-square quantiles."""
        ms, nu = 0.014, 15
        r = mls_interval([ms], [nu], [1.0])
        dist = ChiSquare(nu)
        self.assertAlmostEqual(r.lower, nu * ms / dist.quantile(0.975), delta=1e-14)
        self.assertAlmostEqual(r.upper, nu * ms / dist.quantile(0.025), delta=1e-14)
        self.assertEqual(r.method, "MLS (Graybill-Wang)")

    def test_fx_06_grr_balanced_repeatability_interval(self) -> None:
        """FX-06-GRR-BALANCED: repeatability 0.014 on 15 degrees of freedom."""
        res = crossed_mls_intervals(GRR)
        self.assertStored(res.repeatability.estimate, "0.014")
        dist = ChiSquare(15)
        self.assertAlmostEqual(
            res.repeatability.lower, 15 * 0.014 / dist.quantile(0.975), delta=1e-13
        )

    def test_fx_06_grr_balanced_grr_combination(self) -> None:
        """FX-06-GRR-BALANCED: GRR = e + O + PO with the raw interaction."""
        res = crossed_mls_intervals(GRR)
        # components_unconstrained of the fixture: 0.014 - 0.0007916667 + 0.03329166667
        raw = 0.014 + (-0.0007916666667) + 0.03329166667
        self.assertAlmostEqual(res.grr_variance.estimate, raw, delta=1e-10)
        # formula recomputed with the mean squares of the fixture
        ms = {"P": 12.85166667, "O": 0.3453333333, "PO": 0.01241666667, "E": 0.014}
        df = {"O": 2, "PO": 8, "E": 15}
        coef = {"E": 0.5, "PO": 4 / 10, "O": 1 / 10}
        lo = hi = 0.0
        for k, c in coef.items():
            d = ChiSquare(df[k])
            g = 1.0 - df[k] / d.quantile(0.975)
            h = df[k] / d.quantile(0.025) - 1.0
            lo += (c * g * ms[k]) ** 2
            hi += (c * h * ms[k]) ** 2
        est = sum(c * ms[k] for k, c in coef.items())
        self.assertAlmostEqual(res.grr_variance.lower, est - math.sqrt(lo), delta=1e-9)
        self.assertAlmostEqual(res.grr_variance.upper, est + math.sqrt(hi), delta=1e-9)
        self.assertLess(res.grr_variance.lower, res.study.grr_variance)
        self.assertLess(res.study.grr_variance, res.grr_variance.upper)
        self.assertTrue(res.notes)

    def test_fx_06_grr_balanced_total_variance_estimate(self) -> None:
        """FX-06-GRR-BALANCED: total variance is the sum of the four components."""
        res = crossed_mls_intervals(GRR)
        c = {
            "repeatability": 0.014,
            "interaction": -0.0007916666667,
            "operator": 0.03329166667,
            "part": 2.139875,
        }
        self.assertAlmostEqual(res.total_variance.estimate, sum(c.values()), delta=1e-9)

    def test_negative_coefficient_is_refused(self) -> None:
        """A difference of mean squares has no MLS interval here."""
        with self.assertRaises(ValueError):
            mls_interval([1.0, 2.0], [3, 4], [1.0, -0.5])
        with self.assertRaises(ValueError):
            mls_interval([1.0, 2.0], [3, 4], [0.0, 0.0])
        with self.assertRaises(ValueError):
            mls_interval([1.0, 2.0], [3], [1.0, 1.0])
        with self.assertRaises(ValueError):
            mls_interval([1.0], [0], [1.0])
        with self.assertRaises(ValueError):
            mls_interval([-1.0], [3], [1.0])
        with self.assertRaises(ValueError):
            mls_interval([1.0], [3], [1.0], level=0.0)

    def test_simulated_coverage_mls_and_bootstrap(self) -> None:
        """Coverage with MCSE in 300 seeded 5 x 3 x 2 studies (FX-06 layout)."""
        comp = {
            "part": 2.0,
            "operator": 0.03,
            "interaction": 0.01,
            "repeatability": 0.014,
        }
        true = {
            "repeatability": comp["repeatability"],
            "grr_variance": comp["repeatability"]
            + comp["operator"]
            + comp["interaction"],
            "part": comp["part"],
        }
        rng = random.Random(20261203)
        reps = 300
        hits = {"mls_rep": 0, "mls_grr": 0, "mls_total": 0}
        boot = {"repeatability": 0, "grr_variance": 0, "part": 0}
        total_true = sum(comp.values())
        for i in range(reps):
            y = simulate_crossed(rng, 5, 3, 2, comp)
            m = crossed_mls_intervals(y)
            hits["mls_rep"] += (
                m.repeatability.lower <= true["repeatability"] <= m.repeatability.upper
            )
            hits["mls_grr"] += (
                m.grr_variance.lower <= true["grr_variance"] <= m.grr_variance.upper
            )
            hits["mls_total"] += (
                m.total_variance.lower <= total_true <= m.total_variance.upper
            )
            b = crossed_parametric_bootstrap(y, replicates=299, seed=i)
            for k in boot:
                iv = b.intervals[k]
                boot[k] += iv.lower <= true[k] <= iv.upper
        cov = {k: v / reps for k, v in hits.items()}
        bcov = {k: v / reps for k, v in boot.items()}
        mcse = {
            k: math.sqrt(max(c * (1.0 - c), 1.0 / reps) / reps)
            for k, c in {**cov, **bcov}.items()
        }
        # the exact chi-square interval attains the nominal level
        self.assertLess(abs(cov["mls_rep"] - 0.95), 3.5 * mcse["mls_rep"])
        # MLS for non-negative combinations is not below nominal beyond noise
        self.assertGreater(cov["mls_grr"], 0.95 - 3.5 * mcse["mls_grr"])
        self.assertGreater(cov["mls_total"], 0.95 - 3.5 * mcse["mls_total"])
        # percentile bootstrap: no nominal guarantee; recorded band
        for k in boot:
            self.assertGreater(bcov[k], 0.70, msg=f"{k} {bcov[k]} +- {mcse[k]}")
            self.assertLess(bcov[k], 1.0)
        # the percentile interval of a chi-square scale has a known coverage:
        # P(nu^2 / chi2_(0.975) <= W <= nu^2 / chi2_(0.025)), W ~ chi2_nu
        d15 = ChiSquare(15)
        exact = d15.cdf(225.0 / d15.quantile(0.025)) - d15.cdf(
            225.0 / d15.quantile(0.975)
        )
        self.assertLess(abs(bcov["repeatability"] - exact), 3.5 * mcse["repeatability"])
        self.assertLess(exact, 0.95)


class TestBootstrap(StoredValueMixin):
    """Parametric bootstrap of the crossed gauge study."""

    def test_fx_06_grr_balanced_point_estimates(self) -> None:
        """FX-06-GRR-BALANCED: point estimates carried in the result."""
        b = crossed_parametric_bootstrap(GRR, replicates=200)
        iv = b.intervals
        self.assertStored(iv["repeatability"].estimate, "0.014")
        self.assertStored(iv["interaction"].estimate, "-0.0007916667")
        self.assertStored(iv["operator"].estimate, "0.03329166667")
        self.assertStored(iv["part"].estimate, "2.139875")
        self.assertStored(iv["grr_variance"].estimate, "0.04729166667")
        self.assertStored(iv["percent_contribution"].estimate, "2.162234245")
        self.assertStored(iv["percent_study_variation"].estimate, "14.70453755")
        self.assertStored(iv["ndc"].estimate, "9.484643359")
        self.assertTrue(any("interaction" in n for n in b.notes))

    def test_intervals_are_ordered_and_labelled(self) -> None:
        """Every interval is ordered and names its method."""
        b = crossed_parametric_bootstrap(GRR, replicates=300, seed=7)
        self.assertEqual(set(b.intervals), {
            "repeatability", "interaction", "operator", "part", "grr_variance",
            "percent_contribution", "percent_study_variation", "ndc",
        })  # fmt: skip
        for iv in b.intervals.values():
            self.assertLess(iv.lower, iv.upper)
            self.assertEqual(iv.method, "parametric bootstrap (percentile)")

    def test_seed_reproduces(self) -> None:
        """The same seed gives the same intervals, another seed does not."""
        a = crossed_parametric_bootstrap(GRR, replicates=200, seed=3)
        b = crossed_parametric_bootstrap(GRR, replicates=200, seed=3)
        c = crossed_parametric_bootstrap(GRR, replicates=200, seed=4)
        self.assertEqual(a.intervals["part"], b.intervals["part"])
        self.assertNotEqual(a.intervals["part"].lower, c.intervals["part"].lower)

    def test_mean_squares_have_the_expected_means(self) -> None:
        """Full simulated data: E(MS) matches the EMS the bootstrap draws from."""
        comp = {
            "part": 1.5,
            "operator": 0.4,
            "interaction": 0.2,
            "repeatability": 0.1,
        }
        p, o, r = 4, 3, 2
        ems = {
            "E": comp["repeatability"],
            "PO": comp["repeatability"] + r * comp["interaction"],
            "O": comp["repeatability"]
            + r * comp["interaction"]
            + p * r * comp["operator"],
            "P": comp["repeatability"] + r * comp["interaction"] + o * r * comp["part"],
        }
        rng = random.Random(11)
        reps = 600
        acc = {k: [] for k in ems}  # type: dict[str, list[float]]
        for _ in range(reps):
            st = crossed_gauge_study(simulate_crossed(rng, p, o, r, comp))
            for k in ems:
                acc[k].append(st.mean_squares[k])
        for k, e in ems.items():
            mean = sum(acc[k]) / reps
            var = sum((v - mean) ** 2 for v in acc[k]) / (reps - 1)
            df = crossed_gauge_study(simulate_crossed(rng, p, o, r, comp))
            nu = df.degrees_of_freedom[k]
            # the chi-square law: Var(MS) = 2 EMS^2 / nu
            self.assertLess(abs(mean - e), 4.0 * math.sqrt(var / reps), msg=k)
            self.assertLess(abs(var / (2.0 * e * e / nu) - 1.0), 0.35, msg=k)

    def test_invalid_inputs_raise(self) -> None:
        """Unsupported options raise ValueError."""
        with self.assertRaises(ValueError):
            crossed_parametric_bootstrap(GRR, replicates=10)
        with self.assertRaises(ValueError):
            crossed_parametric_bootstrap(GRR, level=1.5)
        with self.assertRaises(ValueError):
            crossed_parametric_bootstrap(GRR, ndc_multiplier=0.0)
        with self.assertRaises(ValueError):
            crossed_parametric_bootstrap(GRR[:1])


def projections(
    o: int, b: int, r: int
) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    """Return the nested ANOVA projection matrices ``A_O``, ``A_P(O)``, ``A_E``.

    Args:
        o: Operators.
        b: Parts per operator.
        r: Replicates.

    Returns:
        Three ``N x N`` matrices ordered operator, part, replicate.

    References:
        [EQ-MEAS-MSA-013].

    """
    n = o * b * r
    idx = [(i, j, k) for i in range(o) for j in range(b) for k in range(r)]

    def mean_projection(key: object) -> list[list[float]]:
        """Return the projection on group means.

        Args:
            key: Function mapping an index triple to a group label.

        Returns:
            Matrix with ``1 / size`` for equal labels.

        References:
            [EQ-MEAS-MSA-013].

        """
        lab = [key(t) for t in idx]  # type: ignore[operator]
        size = {g: lab.count(g) for g in set(lab)}
        return [
            [1.0 / size[lab[a]] if lab[a] == lab[c] else 0.0 for c in range(n)]
            for a in range(n)
        ]

    j_n = [[1.0 / n] * n for _ in range(n)]
    p_o = mean_projection(lambda t: t[0])  # type: ignore[arg-type]
    p_p = mean_projection(lambda t: (t[0], t[1]))  # type: ignore[arg-type]
    eye = [[1.0 if a == c else 0.0 for c in range(n)] for a in range(n)]
    sub = lambda m1, m2: [  # noqa: E731
        [m1[a][c] - m2[a][c] for c in range(n)] for a in range(n)
    ]
    return sub(p_o, j_n), sub(p_p, p_o), sub(eye, p_p)


class TestNested(StoredValueMixin):
    """Parts nested in operators, ANOVA components."""

    ops, nparts, reps = 3, 4, 2

    def data(self, seed: int = 5) -> list[list[list[float]]]:
        """Return a seeded nested data set.

        Args:
            seed: Seed.

        Returns:
            ``y[operator][part][replicate]``.

        References:
            [EQ-MEAS-MSA-013].

        """
        rng = random.Random(seed)
        out = []
        for _ in range(self.ops):
            shift = rng.gauss(0.0, 0.7)
            row = []
            for _ in range(self.nparts):
                part = rng.gauss(0.0, 1.3)
                row.append(
                    [
                        20.0 + shift + part + rng.gauss(0.0, 0.2)
                        for _ in range(self.reps)
                    ]
                )
            out.append(row)
        return out

    def test_sums_of_squares_equal_quadratic_forms(self) -> None:
        """SS equals y' A y for the projection matrices of the design."""
        y = self.data()
        flat = [v for op in y for cell in op for v in cell]
        a_o, a_p, a_e = projections(self.ops, self.nparts, self.reps)
        st = nested_gauge_study(y)
        n = len(flat)
        for key, mat in (("O", a_o), ("P(O)", a_p), ("E", a_e)):
            qf = sum(flat[i] * mat[i][j] * flat[j] for i in range(n) for j in range(n))
            self.assertAlmostEqual(st.sums_of_squares[key], qf, delta=1e-10)
            trace = sum(mat[i][i] for i in range(n))
            self.assertAlmostEqual(st.degrees_of_freedom[key], trace, places=12)

    def test_expected_mean_squares_equal_traces(self) -> None:
        """E(MS_k) = tr(A_k Sigma) / df for the covariance of the model."""
        s_e, s_p, s_o = 0.3, 1.1, 0.7
        o, b, r = self.ops, self.nparts, self.reps
        idx = [(i, j, k) for i in range(o) for j in range(b) for k in range(r)]
        n = len(idx)
        sigma = [
            [
                s_e * (a == c)
                + s_p * (idx[a][:2] == idx[c][:2])
                + s_o * (idx[a][0] == idx[c][0])
                for c in range(n)
            ]
            for a in range(n)
        ]
        a_o, a_p, a_e = projections(o, b, r)
        st = nested_gauge_study(self.data())
        ems = st.expected_mean_squares(s_e, s_p, s_o)
        for key, mat in (("O", a_o), ("P(O)", a_p), ("E", a_e)):
            tr = sum(mat[i][j] * sigma[j][i] for i in range(n) for j in range(n))
            self.assertAlmostEqual(
                ems[key], tr / st.degrees_of_freedom[key], delta=1e-12
            )

    def test_estimators_invert_the_expected_mean_squares(self) -> None:
        """Feeding the EMS into the moment estimators returns the components."""
        st = nested_gauge_study(self.data())
        s_e, s_p, s_o = 0.3, 1.1, 0.7
        ems = st.expected_mean_squares(s_e, s_p, s_o)
        r, b = st.replicates, st.parts_per_operator
        self.assertAlmostEqual(ems["E"], s_e, places=14)
        self.assertAlmostEqual((ems["P(O)"] - ems["E"]) / r, s_p, places=13)
        self.assertAlmostEqual((ems["O"] - ems["P(O)"]) / (b * r), s_o, places=13)

    def test_components_follow_the_mean_squares(self) -> None:
        """Components are the moment estimators of the mean squares."""
        st = nested_gauge_study(self.data())
        ms, r, b = st.mean_squares, st.replicates, st.parts_per_operator
        c = st.components
        self.assertAlmostEqual(c["repeatability"], ms["E"], places=14)
        self.assertAlmostEqual(c["part"], (ms["P(O)"] - ms["E"]) / r, places=14)
        self.assertAlmostEqual(
            c["operator"], (ms["O"] - ms["P(O)"]) / (b * r), places=14
        )
        flat = [v for op in self.data() for cell in op for v in cell]
        grand = sum(flat) / len(flat)
        ss_total = sum((v - grand) ** 2 for v in flat)
        self.assertAlmostEqual(sum(st.sums_of_squares.values()), ss_total, delta=1e-10)

    def test_invariances(self) -> None:
        """Order of operators and parts, and a common shift, change nothing."""
        y = self.data()
        base = nested_gauge_study(y)
        perm = [list(reversed(op)) for op in reversed(y)]
        shifted = [[[v + 100.0 for v in cell] for cell in op] for op in y]
        for other in (nested_gauge_study(perm), nested_gauge_study(shifted)):
            for k in base.sums_of_squares:
                self.assertAlmostEqual(
                    other.sums_of_squares[k], base.sums_of_squares[k], delta=1e-8
                )

    def test_negative_component_is_reported_raw(self) -> None:
        """Identical operator means give a negative operator component."""
        y = [
            [[1.0, 1.2], [2.0, 2.2], [3.0, 3.2]],
            [[1.0, 1.2], [2.0, 2.2], [3.0, 3.2]],
        ]
        st = nested_gauge_study(y)
        self.assertLess(st.components["operator"], 0.0)
        self.assertIn("operator", st.negative_components)
        raw = st.components
        self.assertAlmostEqual(
            st.total_variance, raw["repeatability"] + raw["part"], places=14
        )

    def test_invalid_layouts_raise(self) -> None:
        """Unbalanced or too small layouts raise ValueError."""
        good = [[[1.0, 2.0], [2.0, 3.0]], [[1.5, 2.0], [2.5, 3.0]]]
        nested_gauge_study(good)
        with self.assertRaises(ValueError):
            nested_gauge_study(good[:1])
        with self.assertRaises(ValueError):
            nested_gauge_study([[[1.0, 2.0]], [[1.0, 2.0]]])
        with self.assertRaises(ValueError):
            nested_gauge_study([[[1.0], [2.0]], [[1.0], [2.0]]])
        with self.assertRaises(ValueError):
            nested_gauge_study([good[0], [[1.0, 2.0], [2.0]]])
        with self.assertRaises(ValueError):
            nested_gauge_study([good[0], [[1.0, math.nan], [2.0, 3.0]]])


PHASE1 = [
    10.02, 9.97, 10.05, 9.99, 10.01, 9.96, 10.04, 10.00, 9.98, 10.03,
    10.00, 9.97, 10.02, 10.01, 9.99, 10.04, 9.98, 10.02, 9.97, 10.03,
]  # fmt: skip


class TestCheckStandardCharts(StoredValueMixin):
    """Phase I limits fixed for Phase II, and EWMA and CUSUM on check standards."""

    def limits(self):  # type: ignore[no-untyped-def]
        """Return the Phase I limits of the fixed data.

        Returns:
            :class:`CheckStandardLimits`.

        References:
            [EQ-MEAS-MSA-014].

        """
        return phase_one_check_standard(PHASE1)

    def test_phase_one_matches_closed_forms(self) -> None:
        """Limits are mean +- 3 MRbar / d2 with d2(2) = 2 / sqrt(pi)."""
        lim = self.limits()
        mr = [abs(PHASE1[i + 1] - PHASE1[i]) for i in range(len(PHASE1) - 1)]
        sigma = (sum(mr) / len(mr)) / (2.0 / SQRT_PI)
        center = sum(PHASE1) / len(PHASE1)
        self.assertAlmostEqual(lim.center, center, delta=1e-12)
        self.assertAlmostEqual(lim.sigma_hat, sigma, delta=1e-12 * sigma)
        self.assertAlmostEqual(lim.ucl, center + 3.0 * sigma, delta=1e-12)
        self.assertAlmostEqual(lim.lcl, center - 3.0 * sigma, delta=1e-12)
        self.assertAlmostEqual(lim.mr_center, sum(mr) / len(mr), delta=1e-12)
        # d3(2): standard deviation of the range of two standard normals
        d3_exact = math.sqrt(2.0 - 4.0 / math.pi)
        self.assertAlmostEqual(
            lim.mr_ucl, lim.mr_center + 3.0 * d3_exact * sigma, delta=1e-12
        )
        self.assertEqual(lim.n_phase1, len(PHASE1))

    def test_phase_one_with_signals_is_refused(self) -> None:
        """A Phase I point beyond the limits must be dealt with first."""
        bad = [*PHASE1[:10], 11.0, *PHASE1[10:]]
        with self.assertRaises(ValueError):
            phase_one_check_standard(bad)
        lim = phase_one_check_standard(bad, allow_signals=True)
        self.assertTrue(lim.phase1_chart.location.signals)

    def test_phase_two_uses_the_fixed_limits(self) -> None:
        """Signals are judged against the Phase I limits, not re-estimated."""
        lim = self.limits()
        new = [10.0, 9.99, lim.ucl + 0.001, 10.0, lim.lcl - 0.001, 10.01]
        res = phase_two_shewhart(lim, new)
        self.assertEqual(res.beyond_limits, (2, 4))
        self.assertEqual(res.first_signal, 2)
        self.assertIs(res.limits, lim)
        # re-estimating from the new values would give other limits
        refit = phase_one_check_standard(new, allow_signals=True)
        self.assertNotAlmostEqual(refit.ucl, lim.ucl, places=3)
        # a point exactly on a limit is not a signal
        on = phase_two_shewhart(lim, [lim.ucl, lim.lcl])
        self.assertEqual(on.beyond_limits, ())
        self.assertIsNone(on.first_signal)

    def test_phase_two_moving_range_and_run_rule(self) -> None:
        """A jump beyond the moving-range limit and an eight-point run signal."""
        lim = self.limits()
        res = phase_two_shewhart(lim, [lim.center, lim.center + lim.mr_ucl * 1.01])
        self.assertEqual(res.moving_range_signals, (0,))
        run = [lim.center + 0.1 * lim.sigma_hat] * 8
        res2 = phase_two_shewhart(lim, run, run_rules=True)
        self.assertEqual([s.rule for s in res2.rule_signals], [4])
        self.assertEqual(res2.first_signal, 7)
        self.assertIsNone(phase_two_shewhart(lim, run).first_signal)

    def shifted_stream(self, lim, shift: float):  # type: ignore[no-untyped-def]
        """Return 40 readings at ``center + shift sigma`` with alternating noise.

        Args:
            lim: Phase I limits.
            shift: Shift in standard deviations.

        Returns:
            The readings.

        References:
            [EQ-MEAS-MSA-014].

        """
        return [
            lim.center + (shift + (0.5 if i % 2 else -0.5)) * lim.sigma_hat
            for i in range(40)
        ]

    def test_ewma_equals_the_exponentially_weighted_sum(self) -> None:
        """y_t = lambda sum (1 - lambda)^(t - s) z_s from the Phase I baseline."""
        lim = self.limits()
        x = self.shifted_stream(lim, 1.0)
        lam, big_l = 0.2, 3.0
        tr = check_standard_monitor(lim, x, chart="ewma", smoothing=lam, width=big_l)
        z = [(v - lim.center) / lim.sigma_hat for v in x]
        for t in range(len(z)):
            expect = lam * sum((1 - lam) ** (t - s) * z[s] for s in range(t + 1))
            self.assertAlmostEqual(tr.statistic[t], expect, delta=1e-12)
        self.assertAlmostEqual(tr.limit, big_l * math.sqrt(lam / (2 - lam)), places=14)
        self.assertEqual(tr.lower_statistic, ())
        self.assertIsNotNone(tr.first_signal)
        self.assertEqual(tr.first_signal, tr.signals[0])

    def test_cusum_equals_the_suffix_sum_form(self) -> None:
        """C+_t = max(0, max_s sum_(i=s..t) (z_i - k)) and the lower mirror."""
        lim = self.limits()
        x = self.shifted_stream(lim, 1.0)
        k, h = 0.5, 5.0
        tr = check_standard_monitor(lim, x, chart="cusum", k=k, h=h)
        z = [(v - lim.center) / lim.sigma_hat for v in x]
        for t in range(len(z)):
            up = max(
                0.0, max(sum(z[i] - k for i in range(s, t + 1)) for s in range(t + 1))
            )
            lo = max(
                0.0, max(sum(-z[i] - k for i in range(s, t + 1)) for s in range(t + 1))
            )
            self.assertAlmostEqual(tr.statistic[t], up, delta=1e-10)
            self.assertAlmostEqual(tr.lower_statistic[t], lo, delta=1e-10)
        first = next(i for i in range(len(z)) if tr.statistic[i] >= h)
        self.assertEqual(tr.first_signal, first)

    def test_a_small_shift_escapes_shewhart_but_not_ewma_or_cusum(self) -> None:
        """A one-sigma shift: no point beyond 3 sigma, both monitors signal."""
        lim = self.limits()
        x = self.shifted_stream(lim, 1.0)
        shew = phase_two_shewhart(lim, x)
        self.assertEqual(shew.beyond_limits, ())
        ew = check_standard_monitor(lim, x, chart="ewma", smoothing=0.2, width=3.0)
        cu = check_standard_monitor(lim, x, chart="cusum", k=0.5, h=5.0)
        self.assertIsNotNone(ew.first_signal)
        self.assertIsNotNone(cu.first_signal)

    def test_in_control_stream_stays_silent(self) -> None:
        """The Phase I readings themselves do not signal either monitor."""
        lim = self.limits()
        ew = check_standard_monitor(lim, PHASE1, chart="ewma", smoothing=0.2, width=3.0)
        cu = check_standard_monitor(lim, PHASE1, chart="cusum", k=0.5, h=5.0)
        self.assertEqual(ew.signals, ())
        self.assertEqual(cu.signals, ())
        self.assertIsNone(ew.first_signal)

    def test_parameters_must_match_the_chart(self) -> None:
        """Missing, foreign or invalid parameters raise ValueError."""
        lim = self.limits()
        with self.assertRaises(ValueError):
            check_standard_monitor(lim, PHASE1, chart="ewma", smoothing=0.2)
        with self.assertRaises(ValueError):
            check_standard_monitor(
                lim, PHASE1, chart="ewma", smoothing=0.2, width=3.0, h=5.0
            )
        with self.assertRaises(ValueError):
            check_standard_monitor(lim, PHASE1, chart="cusum", k=0.5)
        with self.assertRaises(ValueError):
            check_standard_monitor(
                lim, PHASE1, chart="cusum", k=0.5, h=5.0, smoothing=0.2
            )
        with self.assertRaises(ValueError):
            check_standard_monitor(lim, PHASE1, chart="shewhart", k=0.5, h=5.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            check_standard_monitor(lim, [], chart="cusum", k=0.5, h=5.0)
        with self.assertRaises(ValueError):
            check_standard_monitor(lim, PHASE1, chart="ewma", smoothing=1.5, width=3.0)
        with self.assertRaises(ValueError):
            phase_two_shewhart(lim, [])
        with self.assertRaises(ValueError):
            phase_one_check_standard([1.0, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
