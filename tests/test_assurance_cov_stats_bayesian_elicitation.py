"""Guard branches of expert elicitation: fits, opinion pools and Cooke's model.

Expected values come from closed forms:

* two exponential experts with rates ``a`` and ``b`` and equal weights have the
  logarithmic pool ``f^(1/2) g^(1/2) ~ exp(-(a + b) x / 2)``, the exponential
  law of rate ``(a + b) / 2``; with a tail level near one half only the hull
  ``[lo, hi]`` of the experts' quantile ranges is integrated, so the pool is
  that exponential law truncated to the hull;
* the quantile average of ``Uniform(0, 2)`` and ``Uniform(1, 3)`` has the
  quantile function ``Q(p) = 2 p + 1/2``, the uniform law on ``[1/2, 5/2]``
  with variance ``4 / 12``;
* Cooke weights are ``C_e I_e`` over their sum, and a decision-maker density is
  the weighted sum of each expert's bin probability divided by the background
  measure of its bin, written out in the docstrings.

Refusals are checked by exception type and a fragment naming the reason.

References:
    [REF-GENEST-ZIDEK-1986], [REF-CLEMEN-WINKLER-1999], [REF-COOKE-1991],
    [REF-HANEA-NANE-2021].

"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.distributions import Exponential, Normal, StudentT, Uniform
from uncertis.stats.inference.bayesian.elicitation import (
    _log_density,
    cooke_classical_model,
    cooke_decision_maker_law,
    cooke_information,
    cooke_intrinsic_ranges,
    fit_from_quantiles,
    logarithmic_opinion_pool,
    quantile_average,
)


class PdfOnlyLaw:
    """Expert law that exposes ``pdf`` but no ``log_pdf``."""

    def __init__(self, law):
        """Wrap ``law``."""
        self._law = law

    def pdf(self, x: float) -> float:
        """Return the density of the wrapped law."""
        return self._law.pdf(x)

    def cdf(self, x: float) -> float:
        """Return the distribution function of the wrapped law."""
        return self._law.cdf(x)

    def quantile(self, probability: float) -> float:
        """Return the quantile function of the wrapped law."""
        return self._law.quantile(probability)

    @property
    def mean(self) -> float:
        """Return the mean of the wrapped law."""
        return self._law.mean

    @property
    def variance(self) -> float:
        """Return the variance of the wrapped law."""
        return self._law.variance


class RaisingDensityLaw:
    """Law whose density raises ``ValueError`` outside ``[0, 1]``."""

    def pdf(self, x: float) -> float:
        """Return 1 on [0, 1] and raise elsewhere."""
        if not 0.0 <= x <= 1.0:
            raise ValueError("outside the support")
        return 1.0


class FitInputTests(unittest.TestCase):
    """Argument checks of ``fit_from_quantiles`` and the fit record."""

    def test_bounds_must_be_an_increasing_pair(self) -> None:
        """A triple or a reversed interval is refused."""
        for bounds in ((0.0, 1.0, 2.0), (2.0, 0.0)):
            with self.subTest(bounds=bounds):
                with self.assertRaisesRegex(ValueError, "must be a pair"):
                    fit_from_quantiles("pert", [0.1, 0.9], [1.0, 2.0], bounds=bounds)

    def test_parameter_lookup(self) -> None:
        """A normal fit through two quantiles has mu = 1.5 and sigma by hand.

        The 10 % and 90 % quantiles 1 and 2 give mu = 1.5 and sigma =
        0.5 / z_0.9 with z_0.9 the 90 % standard normal quantile.
        """
        fit = fit_from_quantiles("normal", [0.1, 0.9], [1.0, 2.0])
        self.assertAlmostEqual(fit.parameter("mu"), 1.5, delta=1e-12)
        self.assertAlmostEqual(
            fit.parameter("sigma"), 0.5 / Normal(0.0, 1.0).quantile(0.9), delta=1e-12
        )
        with self.assertRaises(KeyError):
            fit.parameter("shape")


class LogDensityHelperTests(unittest.TestCase):
    """``_log_density`` returns -inf where the density is zero or undefined."""

    def test_log_density_dispatch(self) -> None:
        """A law with ``log_pdf``, a pdf-only law, a zero density and a failure."""
        law = Exponential(2.0)
        self.assertAlmostEqual(
            _log_density(PdfOnlyLaw(law), 0.5), math.log(2.0) - 1.0, delta=1e-14
        )
        self.assertAlmostEqual(_log_density(law, 0.5), math.log(2.0) - 1.0, delta=1e-14)
        self.assertEqual(_log_density(PdfOnlyLaw(law), -1.0), -math.inf)
        self.assertEqual(_log_density(RaisingDensityLaw(), 2.0), -math.inf)
        self.assertEqual(_log_density(RaisingDensityLaw(), 0.5), 0.0)


class LogarithmicPoolTests(unittest.TestCase):
    """The logarithmic pool of exponential experts."""

    @classmethod
    def setUpClass(cls) -> None:
        """Pool Exponential(1) and Exponential(3), which have no ``log_pdf`` here."""
        cls.pool = logarithmic_opinion_pool(
            [PdfOnlyLaw(Exponential(1.0)), PdfOnlyLaw(Exponential(3.0))]
        )

    def test_pool_is_the_exponential_law_of_the_mean_rate(self) -> None:
        """The pool is Exponential(2): mean 1/2, variance 1/4, F(1/2) = 1 - e^-1.

        The neglected tail mass is below 1e-12 and the panel quadrature is exact
        to about 1e-13, so 1e-9 is a safe absolute tolerance.
        """
        self.assertAlmostEqual(self.pool.mean, 0.5, delta=1e-9)
        self.assertAlmostEqual(self.pool.variance, 0.25, delta=1e-9)
        self.assertAlmostEqual(self.pool.cdf(0.5), 1.0 - math.exp(-1.0), delta=1e-9)
        self.assertAlmostEqual(self.pool.sf(0.5), math.exp(-1.0), delta=1e-9)
        self.assertAlmostEqual(self.pool.quantile(0.5), math.log(2.0) / 2.0, delta=1e-9)

    def test_cdf_outside_the_integration_interval(self) -> None:
        """No mass lies below the lower end or above the upper end."""
        self.assertEqual(self.pool.cdf(0.0), 0.0)
        self.assertEqual(self.pool.cdf(1e3), 1.0)

    def test_quantile_probability_must_be_in_the_unit_interval(self) -> None:
        """A probability above one is refused."""
        with self.assertRaisesRegex(ValueError, r"must lie in \[0, 1\]"):
            self.pool.quantile(1.5)

    def test_large_tail_integrates_only_the_hull(self) -> None:
        """With tail 0.45 the pool is Exponential(2) truncated to the hull.

        The hull is ``[Q_3(0.45), Q_1(0.55)]`` of the two experts, where
        ``Q_a(p) = -ln(1 - p) / a``; then ``F(x) = (e^{-r lo} - e^{-r x}) /
        (e^{-r lo} - e^{-r hi})`` with ``r = 2``. Grid quantiles of the experts
        below the hull are skipped when the panel edges are collected.
        """
        pool = logarithmic_opinion_pool([Exponential(1.0), Exponential(3.0)], tail=0.45)
        r = 2.0
        lower = -math.log(0.55) / 3.0
        upper = -math.log(0.45) / 1.0
        x = 0.4
        expected = (math.exp(-r * lower) - math.exp(-r * x)) / (
            math.exp(-r * lower) - math.exp(-r * upper)
        )
        self.assertAlmostEqual(pool.lower, lower, delta=1e-12)
        self.assertAlmostEqual(pool.upper, upper, delta=1e-12)
        self.assertAlmostEqual(pool.cdf(x), expected, delta=1e-9)


class VincentizedLawTests(unittest.TestCase):
    """Quantile averaging of two uniform experts."""

    @classmethod
    def setUpClass(cls) -> None:
        """Average Uniform(0, 2) and Uniform(1, 3) with equal weights."""
        cls.law = quantile_average([Uniform(0.0, 2.0), Uniform(1.0, 3.0)])

    def test_distribution_function_beyond_the_largest_quantile(self) -> None:
        """The law is uniform on [1/2, 5/2], so F = 1 above 5/2 and 0 below 1/2."""
        self.assertEqual(self.law.cdf(3.0), 1.0)
        self.assertEqual(self.law.cdf(0.0), 0.0)
        self.assertAlmostEqual(self.law.cdf(1.5), 0.5, delta=1e-12)

    def test_variance_is_that_of_the_uniform_law(self) -> None:
        """Var = (5/2 - 1/2)^2 / 12 = 1/3."""
        self.assertAlmostEqual(self.law.variance, 1.0 / 3.0, delta=1e-9)

    def test_variance_with_an_infinite_variance_expert_does_not_converge(self) -> None:
        """A Student-t expert with 1.5 degrees of freedom has no variance."""
        law = quantile_average([StudentT(1.5), Normal(0.0, 1.0)])
        with self.assertRaisesRegex(ArithmeticError, "did not converge"):
            _ = law.variance


class CookeIntrinsicRangeTests(unittest.TestCase):
    """Shape and degeneracy checks of the intrinsic ranges."""

    def test_empty_inputs(self) -> None:
        """No expert, or an expert without items, is refused."""
        with self.assertRaisesRegex(ValueError, "at least one expert and one item"):
            cooke_intrinsic_ranges([])
        with self.assertRaisesRegex(ValueError, "at least one expert and one item"):
            cooke_intrinsic_ranges([[]])

    def test_one_realization_per_item(self) -> None:
        """Two items but one realization is refused."""
        rows = [[(1.0, 2.0, 3.0), (2.0, 3.0, 4.0)]]
        with self.assertRaisesRegex(ValueError, "one realization per item"):
            cooke_intrinsic_ranges(rows, [2.0])

    def test_range_of_zero_width(self) -> None:
        """Equal quantiles and no overshoot leave no interval."""
        with self.assertRaisesRegex(ValueError, "degenerate intrinsic range"):
            cooke_intrinsic_ranges([[(2.0, 2.0, 2.0)]], overshoot=0.0)

    def test_information_refuses_a_bin_of_zero_width(self) -> None:
        """A first quantile on the lower end of the range makes bin 1 empty."""
        with self.assertRaisesRegex(ValueError, "zero width"):
            cooke_information([(1.0, 2.0, 3.0)], [(1.0, 4.0)])


class CookeClassicalModelTests(unittest.TestCase):
    """The cut-off optimisation and its refusal."""

    def test_no_expert_with_positive_calibration(self) -> None:
        """300 realizations beyond every quantile give calibration exactly 0.

        All mass sits in the last bin: statistic 2 * 300 * ln(1 / 0.05) = 1797,
        whose chi-square tail with 3 degrees of freedom underflows to 0, so the
        cut-off scan has no candidate.
        """
        rows = [[(0.0, 1.0, 2.0)] * 300]
        with self.assertRaisesRegex(ValueError, "no expert has a positive"):
            cooke_classical_model(rows, [10.0] * 300)

    def test_scan_keeps_the_first_candidate_when_a_larger_cutoff_is_worse(self) -> None:
        """Two experts, six seed items: the two candidate cut-offs are the two scores.

        The decision-maker score is 0.0629 at the smaller cut-off (both experts
        weighted) and 0.0203 at the larger one (the better calibrated expert
        alone), so the optimiser keeps the smaller cut-off. The weights at that
        cut-off are ``C_e I_e / sum C I`` by the definition.
        """
        experts = [
            [
                (8.9, 11.2, 13.4),
                (10.4, 13.3, 16.2),
                (2.8, 4.2, 5.6),
                (7.7, 8.6, 9.5),
                (4.6, 5.8, 7.1),
                (5.4, 7.4, 9.4),
            ],
            [
                (14.5, 15.8, 17.2),
                (7.6, 8.9, 10.1),
                (3.5, 4.8, 6.1),
                (3.8, 5.5, 7.2),
                (2.1, 5.0, 7.9),
                (4.9, 5.5, 6.0),
            ],
        ]
        truth = [9.8, 8.7, 2.9, 9.6, 5.4, 6.8]
        result = cooke_classical_model(experts, truth)
        scan = result.cutoff_scan
        self.assertEqual(len(scan), 2)
        self.assertGreater(scan[0].score.score, scan[1].score.score)
        calibrations = [e.calibration.score for e in result.experts]
        self.assertEqual(result.cutoff, min(calibrations))
        raw = [
            c * e.information for c, e in zip(calibrations, result.experts, strict=True)
        ]
        for got, want in zip(result.weights, [r / sum(raw) for r in raw], strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)


class CookeDecisionMakerLawTests(unittest.TestCase):
    """The pooled bin mixture of one item."""

    def test_weight_count_must_match_the_experts(self) -> None:
        """Three weights for two experts are refused."""
        with self.assertRaisesRegex(ValueError, "one weight per expert"):
            cooke_decision_maker_law(
                [1.0, 1.0, 1.0],
                [(2.0, 4.0, 8.0), (3.0, 5.0, 9.0)],
                (1.0, 16.0),
            )

    def test_zero_weight_expert_is_dropped_before_its_rows_are_checked(self) -> None:
        """Expert 1 has weight 0 and a quantile outside the range: it is ignored.

        Expert 2 has bins [1,3], [3,5], [5,9], [9,16] with probabilities
        (0.05, 0.45, 0.45, 0.05), so the density at 5.5 is 0.45 / 4.
        """
        law = cooke_decision_maker_law(
            [0.0, 1.0],
            [(0.5, 4.0, 8.0), (3.0, 5.0, 9.0)],
            (1.0, 16.0),
        )
        self.assertAlmostEqual(law.pdf(5.5), 0.45 / 4.0, delta=1e-12)

    def test_bin_of_zero_width_is_refused(self) -> None:
        """A first quantile equal to the lower end makes the first bin empty."""
        with self.assertRaisesRegex(ValueError, "zero width"):
            cooke_decision_maker_law([1.0], [(1.0, 2.0, 3.0)], (1.0, 4.0))

    def test_log_uniform_background_density(self) -> None:
        """At x = 3.5 the density is a sum of two bin densities ``p w / (x ln r)``.

        Weights (1, 3) normalise to (1/4, 3/4). Expert 1 has the bin [2, 4] and
        expert 2 the bin [3, 5] there, both with probability 0.45, so
        ``f(3.5) = 0.25 * 0.45 / (3.5 ln 2) + 0.75 * 0.45 / (3.5 ln(5/3))``.
        """
        law = cooke_decision_maker_law(
            [1.0, 3.0],
            [(2.0, 4.0, 8.0), (3.0, 5.0, 9.0)],
            (1.0, 16.0),
            background="log-uniform",
        )
        expected = 0.25 * 0.45 / (3.5 * math.log(2.0)) + 0.75 * 0.45 / (
            3.5 * math.log(5.0 / 3.0)
        )
        self.assertAlmostEqual(law.pdf(3.5), expected, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
