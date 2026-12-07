"""Scale invariance and covariance validity of the GUM propagation routines.

The references are exact: the Welch-Satterthwaite degrees of freedom are
evaluated with ``fractions.Fraction`` on the integer contributions, and the
Monte Carlo summary of ``Normal(0, 2**k)`` is compared with the one of
``Normal(0, 1)`` at the same seed, which differ by an exact power of two.
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.stats.distributions import Normal
from uncertis.uq.gum.budget import BudgetEntry, UncertaintyBudget, monte_carlo_budget
from uncertis.uq.gum.propagation import propagate_gum, welch_satterthwaite

_SCALES = (1e-150, 1e-100, 1e-80, 1e-40, 1.0, 1e40, 1e100, 1e150)
_POWERS = (-500, -300, -60, 0, 60, 300, 500)


def _exact_nu(weights: tuple[int, ...], dofs: tuple[int, ...]) -> float:
    """Return ``(sum w^2)^2 / sum(w^4 / nu)`` evaluated exactly."""
    numerator = sum(Fraction(w) ** 2 for w in weights) ** 2
    denominator = sum(Fraction(w) ** 4 / n for w, n in zip(weights, dofs, strict=True))
    return float(numerator / denominator)


class WelchSatterthwaiteScale(unittest.TestCase):
    """The effective degrees of freedom do not depend on the unit."""

    def test_function_is_scale_free(self) -> None:
        """Contributions ``s, 2s, 3s`` give the same ``nu_eff`` for every ``s``."""
        expected = _exact_nu((1, 2, 3), (4, 5, 6))
        for scale in _SCALES:
            with self.subTest(scale=scale):
                result = welch_satterthwaite([scale, 2 * scale, 3 * scale], [4, 5, 6])
                self.assertAlmostEqual(
                    result.effective_dof / expected, 1.0, delta=1e-14
                )
                self.assertAlmostEqual(
                    result.combined / (scale * math.sqrt(14.0)), 1.0, delta=1e-14
                )
                self.assertTrue(math.isfinite(result.coverage_factor))
                self.assertGreater(result.coverage_factor, 2.0)

    def test_budget_is_scale_free(self) -> None:
        """The budget method agrees with the exact value at every scale."""
        expected = _exact_nu((1, 2), (4, 5))
        for scale in _SCALES:
            entries = [
                BudgetEntry("a", scale, c=1.0, dof=4),
                BudgetEntry("b", 2 * scale, c=1.0, dof=5),
            ]
            budget = UncertaintyBudget(entries)
            with self.subTest(scale=scale):
                nu = budget.effective_degrees_of_freedom()
                self.assertAlmostEqual(nu / expected, 1.0, delta=1e-14)
                expanded = budget.expanded_uncertainty()
                self.assertAlmostEqual(
                    expanded.effective_dof / expected, 1.0, delta=1e-14
                )
                self.assertGreater(expanded.coverage_factor, 2.0)
                self.assertAlmostEqual(
                    expanded.standard_uncertainty / (scale * math.sqrt(5.0)),
                    1.0,
                    delta=1e-14,
                )

    def test_correlated_budget_is_scale_free(self) -> None:
        """A correlated budget gives the same ``nu_eff`` at every scale."""
        reference = None
        for scale in (1e-150, 1.0, 1e150):
            entries = [
                BudgetEntry("a", scale, c=1.0, dof=4),
                BudgetEntry("b", 2 * scale, c=1.0, dof=5),
            ]
            budget = UncertaintyBudget(entries, [[1.0, 0.5], [0.5, 1.0]])
            nu = budget.effective_degrees_of_freedom()
            if reference is None:
                reference = nu
            self.assertAlmostEqual(nu / reference, 1.0, delta=1e-13)

    def test_ordinary_scale_unchanged(self) -> None:
        """The value at ordinary scale is the classical one."""
        self.assertAlmostEqual(
            welch_satterthwaite([1.0, 2.0, 3.0], [4, 5, 6]).effective_dof,
            11.563421828908554,
            delta=1e-13,
        )

    def test_unrepresentable_combined_is_refused(self) -> None:
        """A combined uncertainty beyond the double range is a ValueError."""
        with self.assertRaises(ValueError):
            welch_satterthwaite([1.7e308, 1.7e308], [4, 5])


class CovarianceValidity(unittest.TestCase):
    """``propagate_gum`` refuses covariances that are not covariances."""

    @staticmethod
    def _diff(cov: list[list[float]]) -> object:
        """Propagate ``x0 - x1`` at ``(5, 5)``."""
        return propagate_gum(lambda x: x[0] - x[1], [5.0, 5.0], cov)

    def test_not_positive_semidefinite(self) -> None:
        """Correlation above one in magnitude is refused."""
        with self.assertRaisesRegex(ValueError, "positive semidefinite"):
            self._diff([[1.0, 2.0], [2.0, 1.0]])

    def test_not_symmetric(self) -> None:
        """An asymmetric covariance is refused."""
        with self.assertRaisesRegex(ValueError, "symmetric"):
            self._diff([[1.0, 2.0], [0.0, 1.0]])

    def test_zero_variance_with_covariance(self) -> None:
        """A zero variance with a non-zero covariance is refused."""
        with self.assertRaisesRegex(ValueError, "positive semidefinite"):
            self._diff([[0.0, 1.0], [1.0, 1.0]])

    def test_negative_second_order_variance_is_refused(self) -> None:
        """A negative output variance beyond rounding is refused, not clipped.

        For ``y = x - x^3`` at zero with ``u = 1`` the first-order variance is 1
        and the second-order terms are ``-6``, so the closed-form sum ``-5`` is
        negative; the former code reported a standard uncertainty of zero.
        """
        with self.assertRaisesRegex(ValueError, "variance of output 0 is negative"):
            propagate_gum(lambda x: x[0] - x[0] ** 3, [0.0], [[1.0]], order=2)

    def test_perfect_correlation_accepted(self) -> None:
        """A singular covariance from perfectly correlated inputs is accepted."""
        cov = [[1.0, 1.0], [1.0, 1.0]]
        self.assertEqual(self._diff(cov).standard_uncertainties, (0.0,))  # type: ignore[attr-defined]
        total = propagate_gum(lambda x: x[0] + x[1], [5.0, 5.0], cov)
        self.assertEqual(total.standard_uncertainties, (2.0,))

    def test_rounding_level_asymmetry_accepted(self) -> None:
        """A covariance symmetric up to rounding is accepted."""
        cov = [[1.0, 0.3], [0.3 * (1.0 + 2e-16), 1.0]]
        self.assertGreater(self._diff(cov).standard_uncertainties[0], 0.0)  # type: ignore[attr-defined]

    def test_scale_free_validation(self) -> None:
        """The validity check does not depend on the unit of the covariance."""
        for scale in (1e-200, 1.0, 1e200):
            with self.subTest(scale=scale):
                with self.assertRaises(ValueError):
                    self._diff([[scale, 2 * scale], [2 * scale, scale]])
                good = propagate_gum(
                    lambda x: x[0] + x[1],
                    [5.0, 5.0],
                    [[scale, 0.0], [0.0, scale]],
                )
                self.assertAlmostEqual(
                    good.standard_uncertainties[0] / math.sqrt(2.0 * scale),
                    1.0,
                    delta=1e-14,
                )


class MonteCarloSummaryScale(unittest.TestCase):
    """Shape statistics of the Monte Carlo summary are scale free."""

    @staticmethod
    def _run(power: int) -> tuple[float, float, float, float]:
        """Return ``u/s``, skewness, kurtosis and ``se(u)/s`` at scale ``2**power``."""
        scale = math.ldexp(1.0, power)
        result = monte_carlo_budget(
            lambda x: x[0], [Normal(0.0, scale)], size=1000, seed=2
        )
        return (
            result.standard_uncertainty / scale,
            result.skewness,
            result.kurtosis,
            result.uncertainty_standard_error / scale,
        )

    def test_exact_power_of_two_scales(self) -> None:
        """Scaling the output by ``2**k`` changes nothing but the unit."""
        reference = self._run(0)
        self.assertGreater(reference[0], 0.9)
        self.assertGreater(reference[2], 2.0)
        for power in _POWERS:
            with self.subTest(power=power):
                self.assertEqual(self._run(power), reference)

    def test_decimal_scales(self) -> None:
        """Decimal output scales from 1e-150 to 1e150 agree to rounding."""
        reference = self._run(0)
        for scale in (1e-150, 1e-100, 1e-80, 1e77, 1e100, 1e150):
            result = monte_carlo_budget(
                lambda x: x[0], [Normal(0.0, scale)], size=1000, seed=2
            )
            with self.subTest(scale=scale):
                self.assertAlmostEqual(
                    result.standard_uncertainty / scale / reference[0], 1.0, delta=1e-12
                )
                self.assertAlmostEqual(result.skewness, reference[1], delta=1e-10)
                self.assertAlmostEqual(result.kurtosis, reference[2], delta=1e-10)


if __name__ == "__main__":
    unittest.main()
