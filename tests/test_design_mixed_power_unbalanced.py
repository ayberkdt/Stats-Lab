"""Tests for the power of unbalanced random-intercept designs with dropout.

No fixture of the roadmap covers this simulation, so every expected number
comes from a formula recomputed in the tests: the GLS variance of the arm
contrast against the dense inverse of the full covariance matrix, the exact
z-test power for complete unbalanced designs, the exact power of the
cluster-mean t test for balanced designs
(:func:`uncertis.measurement.design.cluster_treatment_power`), and the exact mean and
variance of the retained sample size under a dropout independent of the
data. Monte Carlo is used only as an independent check within a few Monte
Carlo standard errors with fixed seeds: a rerun with a second seed stream
and a generator and analysis written separately in this file.
"""

from __future__ import annotations

import math
import random
import unittest
import warnings
from statistics import NormalDist

from uncertis.measurement.design import (
    MarDropout,
    cluster_treatment_power,
    simulate_unbalanced_mixed_power,
    unbalanced_contrast_variance,
    unbalanced_known_variance_power,
)
from uncertis.numerics.linalg import inverse_spd
from uncertis.stats.inference import fit_linear_mixed_model, random_effect

REL = 1e-12
CONTROL = (2, 3, 5, 4, 3, 2, 5)
TREATED = (4, 2, 5, 3, 5, 3, 4)
NORMAL = NormalDist()


def _dense_variance(
    control: tuple[int, ...], treated: tuple[int, ...], sb: float, sw: float
) -> float:
    """Return ``[(X' V^-1 X)^-1]_{arm,arm}`` from the full dense ``V``."""
    rows = []
    sizes = []
    for arm, group in ((0, control), (1, treated)):
        for n in group:
            sizes.append(n)
            rows.extend((1.0, float(arm), float(j)) for j in range(n))
    n_obs = len(rows)
    cov = [[0.0] * n_obs for _ in range(n_obs)]
    start = 0
    for n in sizes:
        for i in range(n):
            for j in range(n):
                cov[start + i][start + j] = sb * sb + (sw * sw if i == j else 0.0)
        start += n
    vinv = inverse_spd(cov)
    p = 3
    info = [[0.0] * p for _ in range(p)]
    for a in range(p):
        va = [sum(vinv[i][k] * rows[k][a] for k in range(n_obs)) for i in range(n_obs)]
        for b in range(p):
            info[a][b] = sum(rows[i][b] * va[i] for i in range(n_obs))
    return float(inverse_spd(info)[1][1])


def _z_power(delta: float, se: float, alpha: float) -> float:
    """Return the two-sided z-test power, recomputed here."""
    z = NORMAL.inv_cdf(1 - alpha / 2)
    return 1 - NORMAL.cdf(z - delta / se) + NORMAL.cdf(-z - delta / se)


class ExactReferenceTests(unittest.TestCase):
    """The closed-form variance and power of the complete design."""

    def test_variance_matches_the_dense_gls_inverse(self) -> None:
        """Sherman-Morrison blocks equal the inverse of the full ``V`` (1e-10)."""
        for sb, sw in ((1.0, 1.0), (0.4, 1.3), (2.0, 0.5), (0.0, 1.0)):
            got = unbalanced_contrast_variance(CONTROL, TREATED, sb, sw)
            want = _dense_variance(CONTROL, TREATED, sb, sw)
            self.assertLess(abs(got - want), 1e-10 * want, msg=f"{sb} {sw}")

    def test_balanced_variance_is_the_cluster_mean_difference(self) -> None:
        """Balanced: ``2 (sb^2 + sw^2/m) / a`` for the visit-adjusted contrast."""
        for a, m in ((4, 3), (6, 5), (3, 2)):
            sb, sw = 0.8, 1.1
            got = unbalanced_contrast_variance([m] * a, [m] * a, sb, sw)
            want = 2.0 * (sb**2 + sw**2 / m) / a
            self.assertLess(abs(got - want), REL * want)

    def test_unbalanced_variance_differs_from_the_mean_cluster_size_formula(
        self,
    ) -> None:
        """Unequal sizes are not the balanced formula at the mean size."""
        sb = sw = 1.0
        got = unbalanced_contrast_variance(CONTROL, TREATED, sb, sw)
        m_bar = (sum(CONTROL) + sum(TREATED)) / (len(CONTROL) + len(TREATED))
        naive = 2.0 * (sb**2 + sw**2 / m_bar) / len(CONTROL)
        self.assertGreater(abs(got - naive) / naive, 1e-3)

    def test_known_variance_power_is_the_z_formula(self) -> None:
        """Power from the standard error, to 1e-12; size and monotonicity."""
        se = math.sqrt(_dense_variance(CONTROL, TREATED, 1.0, 1.0))
        for delta in (0.5, 1.0, 1.5):
            got = unbalanced_known_variance_power(CONTROL, TREATED, 1.0, 1.0, delta)
            self.assertLess(abs(got - _z_power(delta, se, 0.05)), 1e-10)
        size = unbalanced_known_variance_power(CONTROL, TREATED, 1.0, 1.0, 0.0)
        self.assertAlmostEqual(size, 0.05, delta=1e-12)
        more = unbalanced_known_variance_power(
            CONTROL + (3,), TREATED + (3,), 1.0, 1.0, 1.0
        )
        less = unbalanced_known_variance_power(CONTROL, TREATED, 1.0, 1.0, 1.0)
        self.assertGreater(more, less)

    def test_validation(self) -> None:
        """Bad designs and arguments raise ``ValueError``."""
        with self.assertRaises(ValueError):
            unbalanced_contrast_variance((3,), TREATED, 1.0, 1.0)
        with self.assertRaises(ValueError):
            unbalanced_contrast_variance((1, 1), (1, 1), 1.0, 1.0)
        with self.assertRaises(ValueError):
            unbalanced_contrast_variance((0, 3), TREATED, 1.0, 1.0)
        with self.assertRaises(ValueError):
            unbalanced_contrast_variance(CONTROL, TREATED, -1.0, 1.0)
        with self.assertRaises(ValueError):
            unbalanced_contrast_variance(CONTROL, TREATED, 1.0, 0.0)
        with self.assertRaises(ValueError):
            simulate_unbalanced_mixed_power(
                CONTROL, TREATED, 1.0, 1.0, 1.0, analysis="wald"
            )
        with self.assertRaises(ValueError):
            simulate_unbalanced_mixed_power(
                CONTROL, TREATED, 1.0, 1.0, 1.0, denominator_df="kr"
            )
        with self.assertRaises(ValueError):
            simulate_unbalanced_mixed_power(
                CONTROL, TREATED, 1.0, 1.0, 1.0, replications=5
            )
        with self.assertRaises(ValueError):
            simulate_unbalanced_mixed_power(
                CONTROL,
                TREATED,
                1.0,
                1.0,
                1.0,
                dropout=0.3,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            MarDropout(math.nan)
        with self.assertRaises(ValueError):
            unbalanced_known_variance_power(CONTROL, TREATED, 1.0, 1.0, 1.0, alpha=1.5)


class SimulationAgainstExactTests(unittest.TestCase):
    """The simulation reproduces the exact power where one exists."""

    def test_known_variance_simulation_matches_the_exact_power(self) -> None:
        """Complete unbalanced data: within 4 MCSE of the z power (2000 sets)."""
        exact = unbalanced_known_variance_power(CONTROL, TREATED, 1.0, 1.0, 1.5)
        run = simulate_unbalanced_mixed_power(
            CONTROL, TREATED, 1.0, 1.0, 1.5, trend=0.2, analysis="known",
            replications=2000, seed=1,
        )  # fmt: skip
        self.assertEqual(run.power.failures, 0)
        self.assertLessEqual(abs(run.power.power - exact), 4 * run.power.mcse)
        self.assertEqual(run.mean_observations, run.planned_observations)
        self.assertLessEqual(abs(run.mean_estimate - 1.5), 4 * run.estimate_mcse)

    def test_false_positive_rate_is_alpha(self) -> None:
        """Effect zero: the rejection rate is alpha within 4 MCSE."""
        run = simulate_unbalanced_mixed_power(
            CONTROL, TREATED, 1.0, 1.0, 0.0, analysis="known",
            replications=2000, seed=2,
        )  # fmt: skip
        self.assertLessEqual(abs(run.power.power - 0.05), 4 * run.power.mcse)

    def test_balanced_reml_matches_the_cluster_mean_t_test(self) -> None:
        """Balanced, no dropout: REML with Satterthwaite t versus the exact t power."""
        sizes = (3,) * 8
        exact = cluster_treatment_power(8, 3, 1.0, 1.0, 1.2)
        run = simulate_unbalanced_mixed_power(
            sizes, sizes, 1.0, 1.0, 1.2, denominator_df="satterthwaite",
            replications=200, seed=5,
        )  # fmt: skip
        self.assertEqual(run.power.failures, 0)
        self.assertLessEqual(abs(run.power.power - exact), 4 * run.power.mcse)

    def test_balanced_known_variance_equals_the_closed_form(self) -> None:
        """Balanced complete design: exact z power from the cluster-mean variance."""
        sizes = (4,) * 6
        se = math.sqrt(2.0 * (1.0 + 1.0 / 4) / 6)
        got = unbalanced_known_variance_power(sizes, sizes, 1.0, 1.0, 1.0)
        self.assertLess(abs(got - _z_power(1.0, se, 0.05)), REL)


class DropoutTests(unittest.TestCase):
    """MAR dropout: sample size, unbiasedness and the effect on power."""

    def test_probability_is_the_logistic_function(self) -> None:
        """``MarDropout.probability`` equals ``1/(1 + exp(-z))``."""
        rule = MarDropout(-1.0, 0.5, 0.25)
        for y in (-3.0, 0.0, 1.7):
            for arm in (0, 1):
                z = -1.0 + 0.5 * y + 0.25 * arm
                self.assertLess(
                    abs(rule.probability(y, arm) - 1 / (1 + math.exp(-z))), 1e-15
                )
        self.assertEqual(MarDropout(-800.0).probability(0.0, 0), 0.0)
        self.assertEqual(MarDropout(800.0).probability(0.0, 0), 1.0)

    def test_data_independent_dropout_has_the_exact_retained_size(self) -> None:
        """Slope zero: retained size matches the exact mean (4 MCSE)."""
        rule = MarDropout(-0.8, 0.0, 0.5)
        mean = var = 0.0
        for arm, sizes in ((0, CONTROL), (1, TREATED)):
            p = rule.probability(0.0, arm)
            for n in sizes:
                pk = [(1 - p) ** (k - 1) * p for k in range(1, n)]
                pk.append((1 - p) ** (n - 1))
                self.assertAlmostEqual(sum(pk), 1.0, delta=1e-14)
                mu = sum(k * q for k, q in enumerate(pk, start=1))
                mean += mu
                var += sum(q * (k - mu) ** 2 for k, q in enumerate(pk, start=1))
        reps = 2000
        run = simulate_unbalanced_mixed_power(
            CONTROL, TREATED, 1.0, 1.0, 1.0, dropout=rule, analysis="known",
            replications=reps, seed=3,
        )  # fmt: skip
        self.assertLessEqual(
            abs(run.mean_observations - mean), 4 * math.sqrt(var / reps)
        )
        self.assertLess(mean, run.planned_observations)

    def test_no_dropout_at_large_negative_logit(self) -> None:
        """A dropout logit of ``-800`` loses nothing."""
        run = simulate_unbalanced_mixed_power(
            CONTROL, TREATED, 1.0, 1.0, 1.0, dropout=MarDropout(-800.0),
            analysis="known", replications=50, seed=4,
        )  # fmt: skip
        self.assertEqual(run.mean_observations, run.planned_observations)

    def test_likelihood_analysis_is_unbiased_under_mar(self) -> None:
        """Dropout driven by the observed response leaves the estimate unbiased."""
        rule = MarDropout(-1.2, 0.6, 0.3)
        run = simulate_unbalanced_mixed_power(
            CONTROL, TREATED, 1.0, 1.0, 1.5, trend=0.2, dropout=rule,
            analysis="known", replications=3000, seed=1,
        )  # fmt: skip
        self.assertLess(run.mean_observations, 0.7 * run.planned_observations)
        self.assertLessEqual(abs(run.mean_estimate - 1.5), 4 * run.estimate_mcse)
        exact = unbalanced_known_variance_power(CONTROL, TREATED, 1.0, 1.0, 1.5)
        self.assertLess(run.power.power, exact - 0.03)


def _brute_force_power(
    seed: int, reps: int, rule: MarDropout, effect: float, trend: float, mode: str
) -> tuple[float, float, int]:
    """Return ``(power, mcse, failures)`` from a separate generator and analysis."""
    rng = random.Random(seed)
    rejections = failures = 0
    zc = NORMAL.inv_cdf(0.975)
    for _ in range(reps):
        rows: list[tuple[float, float, float]] = []
        y: list[float] = []
        group: list[int] = []
        blocks: list[tuple[list[tuple[float, float, float]], list[float]]] = []
        cid = 0
        for arm, plan in ((0, CONTROL), (1, TREATED)):
            for planned in plan:
                u = rng.gauss(0.0, 1.0)
                shocks = [rng.gauss(0.0, 1.0) for _ in range(planned)]
                coins = [rng.random() for _ in range(planned)]
                bx: list[tuple[float, float, float]] = []
                by: list[float] = []
                for j in range(planned):
                    val = u + shocks[j] + effect * arm + trend * j
                    bx.append((1.0, float(arm), float(j)))
                    by.append(val)
                    if j < planned - 1 and coins[j] < rule.probability(val, arm):
                        break
                blocks.append((bx, by))
                rows.extend(bx)
                y.extend(by)
                group.extend([cid] * len(by))
                cid += 1
        if mode == "known":
            info = [[0.0] * 3 for _ in range(3)]
            rhs = [0.0] * 3
            for bx, by in blocks:
                n = len(by)
                v = [
                    [1.0 + (1.0 if i == j else 0.0) for j in range(n)] for i in range(n)
                ]
                vinv = inverse_spd(v)
                for a in range(3):
                    for i in range(n):
                        for k in range(n):
                            rhs[a] += bx[i][a] * vinv[i][k] * by[k]
                        for b in range(3):
                            for k in range(n):
                                info[a][b] += bx[i][a] * vinv[i][k] * bx[k][b]
            cov = inverse_spd(info)
            est = sum(cov[1][k] * rhs[k] for k in range(3))
            if abs(est) / math.sqrt(cov[1][1]) > zc:
                rejections += 1
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    fit = fit_linear_mixed_model(
                        rows, y, random_effect(group), denominator_df="asymptotic"
                    )
            except (ValueError, ArithmeticError, Warning):
                failures += 1
                continue
            if fit.p_values[1] < 0.05:
                rejections += 1
    p = rejections / reps
    return p, math.sqrt(p * (1 - p) / reps), failures


class SecondStreamTests(unittest.TestCase):
    """A seeded brute-force rerun with a second seed stream."""

    rule = MarDropout(-1.2, 0.6, 0.3)

    def test_known_variance_rerun_with_a_second_stream(self) -> None:
        """Dense per-cluster GLS, generator of this file, seed 77 versus seed 1."""
        run = simulate_unbalanced_mixed_power(
            CONTROL, TREATED, 1.0, 1.0, 1.5, trend=0.2, dropout=self.rule,
            analysis="known", replications=1500, seed=1,
        )  # fmt: skip
        p, mcse, failures = _brute_force_power(77, 1200, self.rule, 1.5, 0.2, "known")
        self.assertEqual(failures, 0)
        spread = math.hypot(run.power.mcse, mcse)
        self.assertLessEqual(abs(run.power.power - p), 4 * spread)

    def test_reml_rerun_with_a_second_stream(self) -> None:
        """REML power under MAR dropout: seed 1 versus a rerun on seed 78."""
        run = simulate_unbalanced_mixed_power(
            CONTROL, TREATED, 1.0, 1.0, 1.5, trend=0.2, dropout=self.rule,
            replications=150, seed=1,
        )  # fmt: skip
        p, mcse, failures = _brute_force_power(78, 150, self.rule, 1.5, 0.2, "reml")
        spread = math.hypot(run.power.mcse, mcse)
        self.assertLessEqual(abs(run.power.power - p), 4 * spread)
        self.assertLessEqual(run.power.failures + failures, 5)
        self.assertLess(run.power.power, 0.9)
        self.assertGreater(run.power.power, 0.3)

    def test_same_seed_repeats_exactly(self) -> None:
        """Equal seeds give equal results; different seeds differ."""
        a = simulate_unbalanced_mixed_power(
            CONTROL, TREATED, 1.0, 1.0, 1.0, dropout=self.rule, analysis="known",
            replications=60, seed=9,
        )  # fmt: skip
        b = simulate_unbalanced_mixed_power(
            CONTROL, TREATED, 1.0, 1.0, 1.0, dropout=self.rule, analysis="known",
            replications=60, seed=9,
        )  # fmt: skip
        c = simulate_unbalanced_mixed_power(
            CONTROL, TREATED, 1.0, 1.0, 1.0, dropout=self.rule, analysis="known",
            replications=60, seed=10,
        )  # fmt: skip
        self.assertEqual(a, b)
        self.assertNotEqual(a.mean_estimate, c.mean_estimate)


if __name__ == "__main__":
    unittest.main()
