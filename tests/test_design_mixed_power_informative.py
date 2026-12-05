"""Tests for informative dropout in the unbalanced mixed-model power study.

No fixture of the roadmap covers this simulation, so every expected number
comes from a formula or a route recomputed in this file:

- the logistic loss probability against the formula;
- the exact probabilities that a visit is observed: a constant rule against
  ``(1 - p)^v`` at 1e-12, one step against a one-dimensional Gauss-Hermite
  integral of the logistic function of a normal variable (a different
  reduction from the transfer recursion), three steps against a tensor
  Gauss-Hermite sum and a seeded simulation written here, and convergence in
  the quadrature order;
- the exact mean and variance of the retained size against the probability
  mass function of the retained count built from those probabilities;
- the equality with the missing-at-random simulation of
  :func:`uncertis.measurement.design.simulate_unbalanced_mixed_power` for the same seed
  when the dependence on the current outcome is zero (exact equality);
- a rerun with a second seed stream and a generator and analysis written
  separately in this file, for the power and the bias of the arm contrast.

Monte Carlo is used only as an independent check within a few Monte Carlo
standard errors with fixed seeds, never as an expected value.
"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.measurement.design import (
    InformativeDropout,
    InformativeDropoutRun,
    MarDropout,
    expected_retained_size,
    observation_probabilities,
    simulate_informative_dropout_power,
    simulate_unbalanced_mixed_power,
)
from uncertis.numerics.linalg import inverse_spd
from uncertis.uq.modeling import gauss_hermite

REL = 1e-12
CONTROL = (2, 3, 5, 4, 3, 2, 5)
TREATED = (4, 2, 5, 3, 5, 3, 4)
NORMAL = NormalDist()


def _logistic(z: float) -> float:
    """Return ``1 / (1 + exp(-z))`` written here."""
    return 1.0 / (1.0 + math.exp(-z))


class SelectionModelTests(unittest.TestCase):
    """The loss probability and its validation."""

    def test_probability_is_the_logistic_function(self) -> None:
        """``expit(a + b y_last + g y_now + c arm)`` to 1e-15."""
        rule = InformativeDropout(-1.0, 0.5, 0.25, 0.8)
        for last in (-2.0, 0.3, 1.7):
            for now in (-1.1, 0.0, 2.2):
                for arm in (0, 1):
                    z = -1.0 + 0.5 * last + 0.8 * now + 0.25 * arm
                    got = rule.probability(last, now, arm)
                    self.assertLess(abs(got - _logistic(z)), 1e-15)
        self.assertEqual(InformativeDropout(-800.0).probability(0.0, 0.0, 0), 0.0)
        self.assertEqual(InformativeDropout(800.0).probability(0.0, 0.0, 0), 1.0)

    def test_zero_current_slope_is_the_mar_rule(self) -> None:
        """Without dependence on ``y_now`` the probability is that of ``MarDropout``."""
        rule = InformativeDropout(-1.2, 0.6, 0.3)
        mar = rule.as_mar()
        self.assertEqual(mar, MarDropout(-1.2, 0.6, 0.3))
        self.assertFalse(rule.informative)
        for last in (-1.0, 0.0, 2.5):
            for arm in (0, 1):
                self.assertEqual(
                    rule.probability(last, 123.0, arm), mar.probability(last, arm)
                )
        with self.assertRaises(ValueError):
            InformativeDropout(-1.0, current_slope=0.5).as_mar()

    def test_validation(self) -> None:
        """Bad rules, designs and arguments raise ``ValueError``."""
        with self.assertRaises(ValueError):
            InformativeDropout(math.nan)
        with self.assertRaises(ValueError):
            InformativeDropout(0.0, current_slope=math.inf)
        rule = InformativeDropout(-1.0, 0.0, 0.0, 0.5)
        with self.assertRaises(ValueError):
            observation_probabilities(0, 0, rule, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            observation_probabilities(3, 2, rule, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            observation_probabilities(3, 0, rule, 1.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            observation_probabilities(3, 0, rule, 1.0, 1.0, 1.0, order=81)
        with self.assertRaises(ValueError):
            observation_probabilities(3, 0, MarDropout(0.0), 1.0, 1.0, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            simulate_informative_dropout_power(
                CONTROL,
                TREATED,
                1.0,
                1.0,
                1.0,
                dropout=MarDropout(0.0),  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            simulate_informative_dropout_power(
                CONTROL, TREATED, 1.0, 1.0, 1.0, analysis="wald"
            )
        with self.assertRaises(ValueError):
            simulate_informative_dropout_power(
                CONTROL, TREATED, 1.0, 1.0, 1.0, replications=5
            )


class ExactObservationTests(unittest.TestCase):
    """The exact probabilities that visits are observed."""

    def test_constant_rule_gives_geometric_retention(self) -> None:
        """Slopes zero: ``P(visit v) = (1 - p)^v`` at 1e-12, both arms."""
        rule = InformativeDropout(-0.8, 0.0, 0.5, 0.0)
        for arm in (0, 1):
            p = _logistic(-0.8 + 0.5 * arm)
            for sb in (0.0, 1.3):
                got = observation_probabilities(
                    6, arm, rule, sb, 0.9, 2.0, trend=0.3, order=16
                )
                for v, value in enumerate(got):
                    want = (1.0 - p) ** v
                    self.assertLess(abs(value - want), REL * max(want, 1e-3))

    def test_one_step_equals_the_logistic_of_a_normal_variable(self) -> None:
        """``P(visit 1) = 1 - E[expit(N(m, s^2))]`` with ``s^2`` of the combination."""
        rule = InformativeDropout(-0.9, 0.7, 0.2, 0.6)
        sb, sw, effect, trend, arm = 0.8, 1.2, 1.5, 0.4, 1
        # a + b y0 + g y1 + c arm is normal with this mean and variance.
        mean = (
            rule.intercept
            + rule.arm_shift * arm
            + rule.slope * (effect * arm)
            + rule.current_slope * (effect * arm + trend)
        )
        var = (rule.slope**2 + rule.current_slope**2) * (sb**2 + sw**2) + (
            2.0 * rule.slope * rule.current_slope * sb**2
        )
        z, w = gauss_hermite(60)
        lost = math.fsum(
            wk * _logistic(mean + math.sqrt(var) * zk)
            for zk, wk in zip(z, w, strict=True)
        )
        got = observation_probabilities(
            2, arm, rule, sb, sw, effect, trend=trend, order=40
        )
        self.assertEqual(got[0], 1.0)
        self.assertLess(abs(got[1] - (1.0 - lost)), 1e-10)

    def test_three_visits_against_a_tensor_sum_and_a_simulation(self) -> None:
        """Four-fold Gauss-Hermite sum at 1e-9, then a seeded simulation (4 MCSE)."""
        rule = InformativeDropout(-1.0, 0.4, 0.3, 0.7)
        sb, sw, effect, trend, arm = 0.9, 1.1, 1.5, 0.2, 1
        z, w = gauss_hermite(20)
        want = [0.0, 0.0, 0.0]
        for iu, wu in zip(z, w, strict=True):
            u = sb * iu
            for a, wa in zip(z, w, strict=True):
                y0 = effect * arm + u + sw * a
                for b, wb in zip(z, w, strict=True):
                    y1 = effect * arm + trend + u + sw * b
                    q1 = 1.0 - rule.probability(y0, y1, arm)
                    for c, wc in zip(z, w, strict=True):
                        y2 = effect * arm + 2.0 * trend + u + sw * c
                        q2 = 1.0 - rule.probability(y1, y2, arm)
                        wt = wu * wa * wb * wc
                        want[0] += wt
                        want[1] += wt * q1
                        want[2] += wt * q1 * q2
        got = observation_probabilities(
            3, arm, rule, sb, sw, effect, trend=trend, order=20
        )
        for g, e in zip(got, want, strict=True):
            self.assertLess(abs(g - e), 1e-9)
        rng = random.Random(12)
        reps = 20000
        hits = [0, 0, 0]
        for _ in range(reps):
            u = rng.gauss(0.0, sb)
            ys = [effect * arm + trend * j + u + rng.gauss(0.0, sw) for j in range(3)]
            hits[0] += 1
            if rng.random() >= rule.probability(ys[0], ys[1], arm):
                hits[1] += 1
                if rng.random() >= rule.probability(ys[1], ys[2], arm):
                    hits[2] += 1
        for k in (1, 2):
            p = got[k]
            mcse = math.sqrt(p * (1.0 - p) / reps)
            self.assertLessEqual(abs(hits[k] / reps - p), 4.0 * mcse)

    def test_quadrature_order_converges(self) -> None:
        """Orders 16 and 48 agree to 1e-9; probabilities fall with the visit."""
        rule = InformativeDropout(-1.0, 0.4, 0.3, 0.7)
        low = observation_probabilities(5, 1, rule, 0.9, 1.1, 1.5, trend=0.2, order=16)
        high = observation_probabilities(5, 1, rule, 0.9, 1.1, 1.5, trend=0.2, order=48)
        for a, b in zip(low, high, strict=True):
            self.assertLess(abs(a - b), 1e-9)
        self.assertTrue(all(x > y for x, y in zip(high, high[1:], strict=False)))
        self.assertEqual(high[0], 1.0)

    def test_informative_rule_loses_more_when_it_depends_on_high_values(self) -> None:
        """A positive current slope loses more of the treated arm."""
        flat = InformativeDropout(-1.0, 0.0, 0.0, 0.0)
        steep = InformativeDropout(-1.0, 0.0, 0.0, 0.8)
        a = observation_probabilities(4, 1, flat, 1.0, 1.0, 1.5)
        b = observation_probabilities(4, 1, steep, 1.0, 1.0, 1.5)
        self.assertLess(b[3], a[3])


class RetainedSizeTests(unittest.TestCase):
    """The exact mean and variance of the retained sample size."""

    rule = InformativeDropout(-1.2, 0.0, 0.3, 0.8)

    def test_mean_and_variance_match_the_probability_mass_function(self) -> None:
        """Mean and variance from ``P(K = k) = P_{k-1} - P_k`` at 1e-10."""
        mean = var = 0.0
        for arm, sizes in ((0, CONTROL), (1, TREATED)):
            for n in sizes:
                p = observation_probabilities(
                    n, arm, self.rule, 1.0, 1.0, 1.5, trend=0.2, order=20
                )
                pmf = [p[k - 1] - (p[k] if k < n else 0.0) for k in range(1, n + 1)]
                self.assertAlmostEqual(sum(pmf), 1.0, delta=1e-12)
                mu = sum(k * q for k, q in enumerate(pmf, start=1))
                mean += mu
                var += sum(q * (k - mu) ** 2 for k, q in enumerate(pmf, start=1))
        got = expected_retained_size(
            CONTROL, TREATED, self.rule, 1.0, 1.0, 1.5, trend=0.2, order=20
        )
        self.assertLess(abs(got.mean - mean), 1e-10)
        self.assertLess(abs(got.variance - var), 1e-10)
        self.assertEqual(got.planned, sum(CONTROL) + sum(TREATED))

    def test_seeded_retained_size_matches_the_exact_mean(self) -> None:
        """The simulated retained size is within 4 exact standard errors."""
        exact = expected_retained_size(
            CONTROL, TREATED, self.rule, 1.0, 1.0, 1.5, trend=0.2, order=20
        )
        reps = 3000
        run = simulate_informative_dropout_power(
            CONTROL, TREATED, 1.0, 1.0, 1.5, trend=0.2, dropout=self.rule,
            analysis="known", replications=reps, seed=1,
        )  # fmt: skip
        se = math.sqrt(exact.variance / reps)
        self.assertLessEqual(abs(run.run.mean_observations - exact.mean), 4.0 * se)
        self.assertLess(abs(run.retained_mcse - se), 0.1 * se)
        self.assertAlmostEqual(
            run.retained_fraction, run.run.mean_observations / exact.planned, places=14
        )

    def test_no_dependence_has_the_geometric_mean(self) -> None:
        """Constant rule: exact mean is the sum of the geometric means."""
        rule = InformativeDropout(-0.8, 0.0, 0.5, 0.0)
        got = expected_retained_size(CONTROL, TREATED, rule, 0.7, 1.0, 1.0, order=16)
        want = 0.0
        for arm, sizes in ((0, CONTROL), (1, TREATED)):
            p = _logistic(-0.8 + 0.5 * arm)
            for n in sizes:
                want += sum((1.0 - p) ** v for v in range(n))
        self.assertLess(abs(got.mean - want), REL * want)


class EqualityWithMarTests(unittest.TestCase):
    """With no dependence on the current outcome the MAR simulation is recovered."""

    rule = InformativeDropout(-1.2, 0.6, 0.3, 0.0)

    def _same(self, analysis: str, reps: int, seed: int, df: str) -> None:
        """Assert exact equality of the two simulations."""
        new = simulate_informative_dropout_power(
            CONTROL, TREATED, 1.0, 1.0, 1.5, trend=0.2, dropout=self.rule,
            analysis=analysis, denominator_df=df, replications=reps, seed=seed,
        )  # fmt: skip
        old = simulate_unbalanced_mixed_power(
            CONTROL, TREATED, 1.0, 1.0, 1.5, trend=0.2, dropout=self.rule.as_mar(),
            analysis=analysis, denominator_df=df, replications=reps, seed=seed,
        )  # fmt: skip
        a, b = new.run, old
        self.assertEqual(a.power.power, b.power.power)
        self.assertEqual(a.power.rejections, b.power.rejections)
        self.assertEqual(a.power.failures, b.power.failures)
        self.assertEqual(a.power.mcse, b.power.mcse)
        self.assertEqual(a.power.interval, b.power.interval)
        self.assertEqual(a.mean_estimate, b.mean_estimate)
        self.assertEqual(a.estimate_mcse, b.estimate_mcse)
        self.assertEqual(a.mean_observations, b.mean_observations)
        self.assertEqual(a.planned_observations, b.planned_observations)
        self.assertEqual(new.bias, b.mean_estimate - 1.5)
        self.assertLess(a.mean_observations, a.planned_observations)

    def test_known_analysis_is_identical(self) -> None:
        """Same seed, ``analysis="known"``, 400 data sets: every field equal."""
        self._same("known", 400, 7, "asymptotic")

    def test_reml_analysis_is_identical(self) -> None:
        """Same seed, REML with Satterthwaite t, 40 data sets: every field equal."""
        self._same("reml", 40, 3, "satterthwaite")

    def test_complete_data_is_identical(self) -> None:
        """No dropout: the two simulations draw the same data."""
        new = simulate_informative_dropout_power(
            CONTROL, TREATED, 1.0, 1.0, 1.5, analysis="known",
            replications=100, seed=5,
        )  # fmt: skip
        old = simulate_unbalanced_mixed_power(
            CONTROL, TREATED, 1.0, 1.0, 1.5, analysis="known",
            replications=100, seed=5,
        )  # fmt: skip
        self.assertEqual(new.run.mean_estimate, old.mean_estimate)
        self.assertEqual(new.run.power.rejections, old.power.rejections)
        self.assertEqual(new.run.mean_observations, new.run.planned_observations)
        self.assertIsNone(new.rule)

    def test_informative_rule_changes_the_draws(self) -> None:
        """A nonzero current slope is not the MAR stream."""
        other = InformativeDropout(-1.2, 0.6, 0.3, 0.5)
        a = simulate_informative_dropout_power(
            CONTROL, TREATED, 1.0, 1.0, 1.5, dropout=other, analysis="known",
            replications=100, seed=7,
        )  # fmt: skip
        b = simulate_informative_dropout_power(
            CONTROL, TREATED, 1.0, 1.0, 1.5, dropout=self.rule, analysis="known",
            replications=100, seed=7,
        )  # fmt: skip
        self.assertNotEqual(a.run.mean_estimate, b.run.mean_estimate)
        self.assertEqual(a.rule, other)


def _reference_study(
    seed: int, reps: int, rule: InformativeDropout, effect: float, trend: float
) -> tuple[float, float, float, float, float]:
    """Return power, its MCSE, mean estimate, its MCSE and mean retained size.

    The generator draws a whole cluster (effect, errors and coins) before the
    rule is applied and the GLS estimate is built from a dense per-cluster
    inverse, so it shares neither the random stream nor the code of the
    module.
    """
    rng = random.Random(seed)
    zc = NORMAL.inv_cdf(0.975)
    rejections = 0
    estimates: list[float] = []
    kept: list[float] = []
    for _ in range(reps):
        info = [[0.0] * 3 for _ in range(3)]
        rhs = [0.0] * 3
        size = 0
        for arm, plan in ((0, CONTROL), (1, TREATED)):
            for planned in plan:
                u = rng.gauss(0.0, 1.0)
                shocks = [rng.gauss(0.0, 1.0) for _ in range(planned)]
                coins = [rng.random() for _ in range(planned)]
                full = [
                    u + shocks[j] + effect * arm + trend * j for j in range(planned)
                ]
                n = 1
                while n < planned:
                    if coins[n] < rule.probability(full[n - 1], full[n], arm):
                        break
                    n += 1
                size += n
                bx = [(1.0, float(arm), float(j)) for j in range(n)]
                by = full[:n]
                v = [
                    [1.0 + (1.0 if i == j else 0.0) for j in range(n)] for i in range(n)
                ]
                vinv = inverse_spd(v)
                for a in range(3):
                    for i in range(n):
                        for k in range(n):
                            rhs[a] += bx[i][a] * vinv[i][k] * by[k]
                            for b in range(3):
                                info[a][b] += bx[i][a] * vinv[i][k] * bx[k][b]
        cov = inverse_spd(info)
        est = sum(cov[1][k] * rhs[k] for k in range(3))
        estimates.append(est)
        kept.append(float(size))
        if abs(est) / math.sqrt(cov[1][1]) > zc:
            rejections += 1
    p = rejections / reps
    mean = sum(estimates) / reps
    se = math.sqrt(sum((e - mean) ** 2 for e in estimates) / (reps - 1) / reps)
    return p, math.sqrt(p * (1 - p) / reps), mean, se, sum(kept) / reps


class InformativePowerTests(unittest.TestCase):
    """Power and bias of the MAR analysis when the loss is informative."""

    rule = InformativeDropout(-1.2, 0.0, 0.3, 1.0)
    informative: InformativeDropoutRun

    @classmethod
    def setUpClass(cls) -> None:
        """Run the informative study once (3000 data sets, seed 1)."""
        cls.informative = simulate_informative_dropout_power(
            CONTROL, TREATED, 1.0, 1.0, 1.5, trend=0.2, dropout=cls.rule,
            analysis="known", replications=3000, seed=1,
        )  # fmt: skip

    def test_informative_bias_and_power_against_a_second_stream(self) -> None:
        """Seed 1 against the separate generator on seed 77, within 4 spreads."""
        run = self.informative
        p, pm, mean, se, kept = _reference_study(77, 1500, self.rule, 1.5, 0.2)
        self.assertEqual(run.run.power.failures, 0)
        self.assertLessEqual(
            abs(run.run.power.power - p), 4.0 * math.hypot(run.run.power.mcse, pm)
        )
        self.assertLessEqual(
            abs(run.run.mean_estimate - mean), 4.0 * math.hypot(run.bias_mcse, se)
        )
        exact = expected_retained_size(
            CONTROL, TREATED, self.rule, 1.0, 1.0, 1.5, trend=0.2, order=20
        )
        self.assertLessEqual(
            abs(kept - exact.mean), 4.0 * math.sqrt(exact.variance / 1500)
        )

    def test_the_mar_analysis_is_biased_when_the_loss_is_informative(self) -> None:
        """Bias differs from zero by more than 4 MCSE; it vanishes at slope zero."""
        informative = self.informative
        ignorable = simulate_informative_dropout_power(
            CONTROL, TREATED, 1.0, 1.0, 1.5, trend=0.2,
            dropout=InformativeDropout(-1.2, 0.0, 0.3, 0.0),
            analysis="known", replications=3000, seed=1,
        )  # fmt: skip
        self.assertGreater(abs(informative.bias), 4.0 * informative.bias_mcse)
        self.assertLessEqual(abs(ignorable.bias), 4.0 * ignorable.bias_mcse)

    def test_reml_and_known_analyses_agree_on_the_bias(self) -> None:
        """Same data: the REML bias is within 3 known-analysis MCSE of the GLS bias."""
        kwargs = dict(trend=0.2, dropout=self.rule, replications=150, seed=2)
        reml = simulate_informative_dropout_power(
            CONTROL,
            TREATED,
            1.0,
            1.0,
            1.5,
            analysis="reml",
            **kwargs,  # type: ignore[arg-type]
        )
        known = simulate_informative_dropout_power(
            CONTROL,
            TREATED,
            1.0,
            1.0,
            1.5,
            analysis="known",
            **kwargs,  # type: ignore[arg-type]
        )
        self.assertLessEqual(reml.run.power.failures, 5)
        self.assertEqual(reml.run.mean_observations, known.run.mean_observations)
        self.assertLessEqual(abs(reml.bias - known.bias), 3.0 * known.bias_mcse)

    def test_same_seed_repeats_exactly(self) -> None:
        """Equal seeds give equal results; different seeds differ."""
        a = simulate_informative_dropout_power(
            CONTROL, TREATED, 1.0, 1.0, 1.0, dropout=self.rule, analysis="known",
            replications=60, seed=9,
        )  # fmt: skip
        b = simulate_informative_dropout_power(
            CONTROL, TREATED, 1.0, 1.0, 1.0, dropout=self.rule, analysis="known",
            replications=60, seed=9,
        )  # fmt: skip
        c = simulate_informative_dropout_power(
            CONTROL, TREATED, 1.0, 1.0, 1.0, dropout=self.rule, analysis="known",
            replications=60, seed=10,
        )  # fmt: skip
        self.assertEqual(a, b)
        self.assertNotEqual(a.bias, c.bias)


if __name__ == "__main__":
    unittest.main()
