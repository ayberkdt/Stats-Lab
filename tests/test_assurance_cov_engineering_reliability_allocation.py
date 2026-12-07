"""Refusals and edge exits of the reliability allocation routines.

The weighting methods are series systems of constant failure rates, so the
expected values follow from ``R_i = exp(-lambda_i t)`` and ``R_sys = prod
R_i``. For the cost-optimal allocation the unit costs ``c_i(R) = a_i R^2``
have the Lagrange solution ``R_i = sqrt(mu / (2 a_i))`` with ``prod R_i =
R*``, so with two units ``R_1 / R_2 = sqrt(a_2 / a_1)`` and ``R_1 R_2 = R*``;
when ``R_1`` would exceed its upper bound it sits at the bound and
``R_2 = R* / R_1``. The cases are refusals of bad input, a cost without an
analytic derivative, bounds at zero, a unit stopped at its bound, and the
augmented-Lagrangian driver stopped by its outer cap.
"""

from __future__ import annotations

import math
import unittest

from uncertis.engineering.reliability.allocation import (
    MettasCost,
    agree_allocation,
    arinc_allocation,
    cost_optimal_allocation,
    cost_optimal_series_allocation,
    equal_apportionment,
    feasibility_of_objectives,
)


def _quadratic(a: float):  # noqa: ANN202
    """Return the cost ``c(R) = a R^2`` (convex, increasing on ``R > 0``)."""
    return lambda r: a * r * r


class WeightingRefusalTests(unittest.TestCase):
    """Bad targets, counts, times and names are refused with the reason."""

    def test_target_must_be_strictly_inside_the_unit_interval(self) -> None:
        """Both 0 and 1 are valid probabilities but not valid targets."""
        for target in (0.0, 1.0):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "strictly between"):
                    equal_apportionment(target, 3)

    def test_equal_apportionment_refusals(self) -> None:
        """Unit count and mission time are validated; without time no rates."""
        for units in (0, -2, True, 2.0):
            with self.subTest(units=units):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    equal_apportionment(0.9, units)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "mission_time must be positive"):
            equal_apportionment(0.9, 2, mission_time=0.0)
        result = equal_apportionment(0.81, 2)
        self.assertIsNone(result.failure_rates)
        self.assertAlmostEqual(result.reliabilities[0], 0.9, delta=1e-15)

    def test_equal_apportionment_rates_from_mission_time(self) -> None:
        """``lambda_i = -ln(R*^(1/n)) / t``, so ``R* = 0.81, n = 2, t = 10``."""
        result = equal_apportionment(0.81, 2, mission_time=10.0)
        assert result.failure_rates is not None
        for rate in result.failure_rates:
            self.assertAlmostEqual(rate, -math.log(0.9) / 10.0, delta=1e-15)

    def test_names_are_used_and_checked(self) -> None:
        """Given names label the units; a wrong count or a repeat is refused."""
        result = equal_apportionment(0.9, 2, names=["pump", "valve"])
        self.assertEqual(result.names, ("pump", "valve"))
        with self.assertRaisesRegex(ValueError, "distinct with one per unit"):
            equal_apportionment(0.9, 2, names=["pump"])
        with self.assertRaisesRegex(ValueError, "distinct with one per unit"):
            equal_apportionment(0.9, 2, names=["pump", "pump"])

    def test_non_positive_mission_time_in_budget(self) -> None:
        """The failure-rate budget ``-ln R* / t`` needs ``t > 0``."""
        with self.assertRaisesRegex(ValueError, "mission_time must be positive"):
            arinc_allocation(0.9, [1e-3, 2e-3], -1.0)

    def test_arinc_rates_must_be_positive_and_present(self) -> None:
        """An empty list or a zero rate leaves the weights undefined."""
        with self.assertRaisesRegex(ValueError, "non-empty and positive"):
            arinc_allocation(0.9, [], 10.0)
        with self.assertRaisesRegex(ValueError, "non-empty and positive"):
            arinc_allocation(0.9, [1e-3, 0.0], 10.0)

    def test_arinc_weights_sum_to_the_budget(self) -> None:
        """Rates 1:3 share ``-ln(0.9)/10`` as one quarter and three quarters."""
        result = arinc_allocation(0.9, [1e-3, 3e-3], 10.0)
        budget = -math.log(0.9) / 10.0
        assert result.failure_rates is not None
        self.assertAlmostEqual(result.failure_rates[0], 0.25 * budget, delta=1e-15)
        self.assertAlmostEqual(result.failure_rates[1], 0.75 * budget, delta=1e-15)
        self.assertAlmostEqual(result.system_reliability, 0.9, delta=1e-14)


class AgreeRefusalTests(unittest.TestCase):
    """Every argument check of the AGREE allocation."""

    def test_module_counts(self) -> None:
        """Counts must be positive integers (a bool or float is not one)."""
        for modules in ([0, 1], [True, 1], [1.5, 1]):
            with self.subTest(modules=modules):
                with self.assertRaisesRegex(ValueError, "positive integers"):
                    agree_allocation(0.9, modules, [0.9, 0.9], [10.0, 10.0])

    def test_lengths_must_align(self) -> None:
        """Empty input and unequal lengths are refused."""
        with self.assertRaisesRegex(ValueError, "must align"):
            agree_allocation(0.9, [], [], [])
        with self.assertRaisesRegex(ValueError, "must align"):
            agree_allocation(0.9, [1, 2], [0.9], [10.0, 10.0])
        with self.assertRaisesRegex(ValueError, "must align"):
            agree_allocation(0.9, [1, 2], [0.9, 0.9], [10.0])

    def test_importance_and_times_positive(self) -> None:
        """A zero importance or a non-positive operating time is refused."""
        with self.assertRaisesRegex(ValueError, "must be positive"):
            agree_allocation(0.9, [1, 2], [0.0, 0.9], [10.0, 10.0])
        with self.assertRaisesRegex(ValueError, "must be positive"):
            agree_allocation(0.9, [1, 2], [0.9, 0.9], [10.0, -1.0])

    def test_unknown_form(self) -> None:
        """Only ``exact`` and ``approximate`` are forms."""
        with self.assertRaisesRegex(ValueError, "'exact' or 'approximate'"):
            agree_allocation(0.9, [1], [0.9], [10.0], form="rough")

    def test_exact_form_infeasible_importance(self) -> None:
        """``E <= 1 - R*^(n/N)`` leaves no reliability for the unit.

        One unit of one module: ``1 - R* = 0.1`` and ``E = 0.05 < 0.1`` gives
        ``R = 1 - 0.1 / 0.05 = -1 < 0``.
        """
        with self.assertRaisesRegex(ValueError, "infeasible"):
            agree_allocation(0.9, [1], [0.05], [10.0])

    def test_approximate_form_rates(self) -> None:
        """``lambda_i = n_i (-ln R*) / (N E_i t_i)`` for two units.

        With ``R* = 0.9``, modules 1 and 3, ``E = 0.5, 1``, ``t = 10, 20``:
        ``lambda_1 = -ln(0.9) / (4 * 0.5 * 10)``,
        ``lambda_2 = 3 (-ln 0.9) / (4 * 20)``.
        """
        result = agree_allocation(
            0.9, [1, 3], [0.5, 1.0], [10.0, 20.0], form="approximate"
        )
        neg = -math.log(0.9)
        self.assertAlmostEqual(
            -math.log(result.reliabilities[0]) / 10.0, neg / 20.0, delta=1e-15
        )
        self.assertAlmostEqual(
            -math.log(result.reliabilities[1]) / 20.0, 3.0 * neg / 80.0, delta=1e-15
        )


class FeasibilityRefusalTests(unittest.TestCase):
    """Ratings must form a rectangular table inside ``[1, 10]``."""

    def test_ragged_or_empty_ratings(self) -> None:
        """Different row lengths, an empty row and no rows are refused."""
        for rows in ([], [[1.0, 2.0], [3.0]], [[1.0], []]):
            with self.subTest(rows=rows):
                with self.assertRaisesRegex(ValueError, "same non-empty set"):
                    feasibility_of_objectives(0.9, rows, 10.0)

    def test_rating_range(self) -> None:
        """A rating of 0.5 or 11 is outside the 1-10 scale."""
        for bad in (0.5, 11.0):
            with self.subTest(rating=bad):
                with self.assertRaisesRegex(ValueError, "lie in"):
                    feasibility_of_objectives(0.9, [[bad, 2.0], [3.0, 4.0]], 10.0)

    def test_weights_are_products_of_ratings(self) -> None:
        """Products 2 and 12 share the budget as 1/7 and 6/7."""
        result = feasibility_of_objectives(0.9, [[1.0, 2.0], [3.0, 4.0]], 10.0)
        budget = -math.log(0.9) / 10.0
        assert result.failure_rates is not None
        self.assertAlmostEqual(result.failure_rates[0], budget / 7.0, delta=1e-15)
        self.assertAlmostEqual(result.failure_rates[1], 6.0 * budget / 7.0, delta=1e-15)


class MettasCostTests(unittest.TestCase):
    """Parameter checks and the cost outside its interval."""

    def test_parameter_checks(self) -> None:
        """``f`` must be below 1, ``R_min < R_max`` and the scale positive."""
        for args in ((1.0, 0.5, 0.9), (0.5, 0.9, 0.9), (0.5, 0.9, 0.5)):
            with self.subTest(args=args):
                with self.assertRaisesRegex(ValueError, "need 0 <= f < 1"):
                    MettasCost(*args)
        with self.assertRaisesRegex(ValueError, "scale > 0"):
            MettasCost(0.5, 0.5, 0.9, scale=0.0)

    def test_outside_the_interval_is_infinite(self) -> None:
        """Below ``R_min`` and at ``R_max`` the cost, slope and log slope are inf."""
        cost = MettasCost(0.5, 0.5, 0.9)
        for r in (0.4, 0.9, 0.95):
            with self.subTest(r=r):
                self.assertEqual(cost(r), math.inf)
                self.assertEqual(cost.derivative(r), math.inf)
                self.assertEqual(cost.log_derivative(r), math.inf)

    def test_cost_is_one_at_r_min(self) -> None:
        """``c(R_min) = exp(0) = 1`` times the scale."""
        self.assertEqual(MettasCost(0.5, 0.5, 0.9, scale=3.0)(0.5), 3.0)


class SeriesCostOptimalTests(unittest.TestCase):
    """Lagrange solution for costs ``a R^2`` against the closed form."""

    def test_no_costs(self) -> None:
        """An empty list of costs is refused."""
        with self.assertRaisesRegex(ValueError, "at least one cost"):
            cost_optimal_series_allocation(0.5, [])
        with self.assertRaisesRegex(ValueError, "at least one cost"):
            cost_optimal_allocation(0.5, [], lambda r: 1.0)

    def test_bounds_needed_for_other_costs(self) -> None:
        """A cost that is not a Mettas cost has no default bounds."""
        with self.assertRaisesRegex(ValueError, "bounds are required"):
            cost_optimal_series_allocation(0.5, [_quadratic(1.0)])

    def test_bound_checks(self) -> None:
        """One bound per unit, and every lower below its upper."""
        with self.assertRaisesRegex(ValueError, "one entry per unit"):
            cost_optimal_series_allocation(
                0.3, [_quadratic(1.0), _quadratic(4.0)], lower=[0.1], upper=[0.9, 0.9]
            )
        with self.assertRaisesRegex(ValueError, "below its upper bound"):
            cost_optimal_series_allocation(
                0.3,
                [_quadratic(1.0), _quadratic(4.0)],
                lower=[0.1, 0.95],
                upper=[0.9, 0.9],
            )

    def test_finite_difference_slope_matches_the_closed_form(self) -> None:
        """Costs without ``derivative`` use a central difference.

        For ``a = (1, 4)`` and ``R* = 0.3``: ``R_2 = sqrt(R*/2)`` and
        ``R_1 = 2 R_2``. The central difference with step 1e-7 has a rounding
        error near 1e-9 of the slope, so the allocation agrees to 1e-6.
        """
        target = 0.3
        result = cost_optimal_series_allocation(
            target,
            [_quadratic(1.0), _quadratic(4.0)],
            lower=[0.01, 0.01],
            upper=[1.0, 1.0],
        )
        r2 = math.sqrt(target / 2.0)
        self.assertAlmostEqual(result.reliabilities[1], r2, delta=1e-6)
        self.assertAlmostEqual(result.reliabilities[0], 2.0 * r2, delta=1e-6)
        self.assertTrue(result.constraint_satisfied)
        expected_cost = (2.0 * r2) ** 2 + 4.0 * r2**2
        self.assertAlmostEqual(result.cost, expected_cost, delta=1e-5)

    def test_zero_lower_bound(self) -> None:
        """A lower bound of 0 has marginal cost ``-inf`` and the same optimum."""
        target = 0.3
        result = cost_optimal_series_allocation(
            target,
            [_quadratic(1.0), _quadratic(4.0)],
            lower=[0.0, 0.0],
            upper=[1.0, 1.0],
        )
        r2 = math.sqrt(target / 2.0)
        self.assertAlmostEqual(result.reliabilities[1], r2, delta=1e-6)
        self.assertAlmostEqual(result.reliabilities[0], 2.0 * r2, delta=1e-6)

    def test_unit_stopped_at_its_upper_bound(self) -> None:
        """For ``R* = 0.8`` the free optimum has ``R_1 = 1.26 > 1``.

        Unit 1 then sits at its upper bound (less 1e-12) and
        ``R_2 = R* / R_1``.
        """
        result = cost_optimal_series_allocation(
            0.8,
            [_quadratic(1.0), _quadratic(4.0)],
            lower=[0.01, 0.01],
            upper=[1.0, 1.0],
        )
        self.assertAlmostEqual(result.reliabilities[0], 1.0, delta=1e-9)
        self.assertAlmostEqual(
            result.reliabilities[1], 0.8 / result.reliabilities[0], delta=1e-9
        )
        self.assertLess(result.reliabilities[0], 1.0)

    def test_scale_does_not_move_the_optimum(self) -> None:
        """Multiplying every cost by 1e-30 leaves the minimiser unchanged.

        The multiplier is then far below the first bracket end ``e^-40``; the
        search has to widen the bracket downwards and still lands on the
        closed form.
        """
        target = 0.3
        result = cost_optimal_series_allocation(
            target,
            [_quadratic(1e-30), _quadratic(4e-30)],
            lower=[0.01, 0.01],
            upper=[1.0, 1.0],
        )
        r2 = math.sqrt(target / 2.0)
        self.assertAlmostEqual(result.reliabilities[1], r2, delta=1e-6)
        self.assertAlmostEqual(result.reliabilities[0], 2.0 * r2, delta=1e-6)

    def test_lower_bounds_already_meet_the_target(self) -> None:
        """If ``prod l_i >= R*`` the lower bounds are the allocation."""
        result = cost_optimal_series_allocation(
            0.5,
            [_quadratic(1.0), _quadratic(4.0)],
            lower=[0.9, 0.9],
            upper=[1.0, 1.0],
        )
        self.assertEqual(result.reliabilities, (0.9, 0.9))
        self.assertAlmostEqual(result.system_reliability, 0.81, delta=1e-15)
        self.assertTrue(result.constraint_satisfied)

    def test_target_inside_the_unreachable_margin(self) -> None:
        """A target within the 1e-12 gap below the upper bounds is refused.

        ``u = (0.5, 0.5)`` gives ``prod u = 0.25`` so the target passes the
        reachability test, but the reliabilities are held below ``u`` by
        1e-12 and the product cannot reach ``0.25 (1 - 1e-13)``.
        """
        with self.assertRaisesRegex(ValueError, "could not bracket"):
            cost_optimal_series_allocation(
                0.25 * (1.0 - 1e-13),
                [_quadratic(1.0), _quadratic(1.0)],
                lower=[0.1, 0.1],
                upper=[0.5, 0.5],
            )

    def test_unreachable_target(self) -> None:
        """``prod u_i <= R*`` is refused by name."""
        with self.assertRaisesRegex(ValueError, "not reachable"):
            cost_optimal_series_allocation(
                0.6, [_quadratic(1.0)], lower=[0.1], upper=[0.5]
            )


class AugmentedLagrangianTests(unittest.TestCase):
    """The general driver on a series structure, whose optimum is known."""

    COSTS = (_quadratic(1.0), _quadratic(4.0))
    BOUNDS = {"lower": [0.01, 0.01], "upper": [1.0, 1.0]}

    @staticmethod
    def _series(r: object) -> float:
        """Return ``R_1 R_2``."""
        return r[0] * r[1]  # type: ignore[index]

    def test_unreachable_target(self) -> None:
        """A system that cannot reach ``R*`` even at the ceiling is refused."""
        with self.assertRaisesRegex(ValueError, "not reachable"):
            cost_optimal_allocation(
                0.9, self.COSTS, lambda r: 0.5 * r[0] * r[1], **self.BOUNDS
            )

    def test_start_must_match_the_units(self) -> None:
        """One starting reliability per unit."""
        with self.assertRaisesRegex(ValueError, "one entry per unit"):
            cost_optimal_allocation(
                0.3, self.COSTS, self._series, start=[0.5], **self.BOUNDS
            )

    def test_start_point_reaches_the_series_optimum(self) -> None:
        """From a given interior start the optimum is the closed form.

        As in the series case ``R_2 = sqrt(R*/2)``, ``R_1 = 2 R_2``. The
        result is feasible by construction (repair), and the cost agrees to
        the constraint tolerance 1e-8 times the scale, so 1e-4 is generous
        for the reliabilities.
        """
        target = 0.3
        result = cost_optimal_allocation(
            target, self.COSTS, self._series, start=[0.5, 0.5], **self.BOUNDS
        )
        r2 = math.sqrt(target / 2.0)
        self.assertAlmostEqual(result.reliabilities[1], r2, delta=1e-4)
        self.assertAlmostEqual(result.reliabilities[0], 2.0 * r2, delta=1e-4)
        self.assertTrue(result.constraint_satisfied)

    def test_converged_run_needs_no_repair(self) -> None:
        """A converged run that already meets ``R*`` is returned unrepaired.

        The constraint tolerance is 1e-8 on ``h = (R_sys - R*) / (1 - R*)``,
        so the achieved reliability exceeds the target by at most 1e-8.
        """
        target = 0.3
        result = cost_optimal_allocation(
            target, self.COSTS, self._series, **self.BOUNDS
        )
        self.assertEqual(result.message, "Augmented Lagrangian converged.")
        self.assertGreaterEqual(result.system_reliability, target)
        self.assertLessEqual(result.system_reliability - target, 1e-8)
        r2 = math.sqrt(target / 2.0)
        self.assertAlmostEqual(result.reliabilities[1], r2, delta=1e-4)

    def test_slack_constraint_stays_at_the_lower_bounds(self) -> None:
        """With ``R* = 0.01`` and ``l = (0.5, 0.5)`` the costs rise with ``R``.

        The constraint ``R_1 R_2 >= 0.01`` already holds at ``0.25``, so the
        cheapest point is the lower bounds; the sigmoid map reaches them
        only asymptotically, hence the 1e-6 tolerance.
        """
        result = cost_optimal_allocation(
            0.01,
            self.COSTS,
            self._series,
            lower=[0.5, 0.5],
            upper=[1.0, 1.0],
        )
        for value in result.reliabilities:
            self.assertAlmostEqual(value, 0.5, delta=1e-6)
        self.assertTrue(result.constraint_satisfied)

    def test_outer_cap_is_reported(self) -> None:
        """With one outer iteration the driver says it stopped, not converged.

        The returned point is still checked against the target: if the single
        iteration left it infeasible, the repair moved it to feasibility and
        the message says so; either way ``constraint_satisfied`` equals
        ``R_sys >= R*`` to the stated rounding.
        """
        target = 0.3
        result = cost_optimal_allocation(
            target, self.COSTS, self._series, max_outer=1, **self.BOUNDS
        )
        self.assertTrue(result.message.startswith("Augmented Lagrangian stopped"))
        achieved = result.reliabilities[0] * result.reliabilities[1]
        self.assertAlmostEqual(result.system_reliability, achieved, delta=1e-15)
        self.assertEqual(
            result.constraint_satisfied, achieved >= target * (1.0 - 1e-12)
        )


if __name__ == "__main__":
    unittest.main()
