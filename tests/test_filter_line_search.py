"""Tests of the filter line search, the restoration phase and the failure labels.

ADR-0445. Row MR-06-03 of the mathematical-infrastructure ledger. Expected
values come from independent routes: hand-computed corners and step bounds in
exact ``Fraction`` arithmetic, closed forms (the exact KKT point of the
three-variable problem below, derived in the docstring and checked in
``Fraction``), a grid in ``Fraction`` for the feasible set, and the KKT
residual recomputed in this file. Nothing is taken from the module under test
except where a test says that it checks the module's own record.
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

import math_infra_oracles as oracles
import test_interior_point as base

from uncertis.core import solver_status
from uncertis.numerics.optimize import (
    ConstraintBlock,
    NLPResult,
    NonlinearProblem,
    minimize_interior_point,
    minimize_sqp,
)
from uncertis.numerics.optimize.constrained.filter_line_search import (
    FeasibilityFilter,
    FilterNLPResult,
    FilterOptions,
    restore_feasibility,
)
from uncertis.numerics.optimize.constrained.interior_point import (
    _least_squares_multipliers,
    _restore_from,
    _State,
    _violation_stationary_point,
)
from uncertis.numerics.optimize.constrained.nlp import CountedProblem

F = Fraction
INF = math.inf


def three_variable_problem() -> NonlinearProblem:
    """Three variables: min x1 s.t. x1^2 - x2 - 1 = 0, x1 - x3 - 1/2 = 0, x2, x3 >= 0.

    The statement is recalled as that of an example of Waechter and Biegler
    (2000) for a failing line-search interior-point method; the paper was not
    read for this work, so it is NOT verified against it, and no claim here
    depends on its being that example. Everything the tests rely on is derived:
    the feasible set is ``x1 >= 1`` (``x2 = x1^2 - 1 >= 0`` needs ``|x1| >= 1``,
    ``x3 = x1 - 1/2 >= 0`` needs ``x1 >= 1/2``), so the minimizer is
    ``(1, 0, 1/2)``.
    """
    return NonlinearProblem(
        3,
        lambda x: x[0],
        lambda x: (1.0, 0.0, 0.0),
        hessian=lambda x: ((0.0,) * 3,) * 3,
        equality=ConstraintBlock(
            "equality",
            2,
            lambda x: (x[0] ** 2 - x[1] - 1.0, x[0] - x[2] - 0.5),
            jacobian=lambda x: ((2.0 * x[0], -1.0, 0.0), (1.0, 0.0, -1.0)),
            hessian=lambda x, w: (
                (2.0 * w[0], 0.0, 0.0),
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
            ),
        ),
        lower=(-INF, 0.0, 0.0),
    )


THREE_VAR_STARTS = (
    (-2.0, 3.0, 1.0),
    (-2.0, 3.0, 0.5),
    (-2.0, 3.0, 3.0),
    (-3.0, 2.0, 2.0),
)


def feasible_circle() -> NonlinearProblem:
    """Min x^2 subject to 1 - x^2 = 0: feasible (x = +-1), Jacobian 0 at x = 0."""
    return NonlinearProblem(
        1,
        lambda x: x[0] ** 2,
        lambda x: (2.0 * x[0],),
        hessian=lambda x: ((2.0,),),
        equality=ConstraintBlock(
            "equality",
            1,
            lambda x: (1.0 - x[0] ** 2,),
            jacobian=lambda x: ((-2.0 * x[0],),),
            hessian=lambda x, w: ((-2.0 * w[0],),),
        ),
    )


def infeasible_equality() -> NonlinearProblem:
    """Min x^2 subject to x^2 + 1 = 0: no real solution, violation minimal at 0."""
    return NonlinearProblem(
        1,
        lambda x: x[0] ** 2,
        lambda x: (2.0 * x[0],),
        hessian=lambda x: ((2.0,),),
        equality=ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] ** 2 + 1.0,),
            jacobian=lambda x: ((2.0 * x[0],),),
            hessian=lambda x, w: ((2.0 * w[0],),),
        ),
    )


# Rational margins that make every hand computation exact in Fraction.
OPT = FilterOptions(
    gamma_theta=0.25,
    gamma_phi=0.125,
    eta=0.25,
    delta=1.0,
    s_theta=2.0,
    s_phi=2.0,
    gamma_alpha=0.5,
    theta_max_factor=16.0,
    theta_min_factor=0.5,
)


class FilterOptionsTests(unittest.TestCase):
    """The margins are validated; the defaults are legal."""

    def test_defaults_are_legal_and_bad_values_are_refused(self) -> None:
        """Every range check of ``FilterOptions`` fires on a value just outside."""
        FilterOptions()
        bad = (
            {"gamma_theta": 0.0},
            {"gamma_theta": 1.0},
            {"gamma_phi": -1e-3},
            {"eta": 0.5},
            {"delta": 0.0},
            {"s_theta": 1.0},
            {"s_phi": 0.5},
            {"gamma_alpha": 1.5},
            {"theta_max_factor": 1.0},
            {"theta_min_factor": 0.0},
            {"kappa_resto": 1.0},
            {"max_restoration_steps": 0},
            {"gamma_theta": math.nan},
            {"eta": True},
        )
        for kwargs in bad:
            with self.assertRaises(ValueError, msg=str(kwargs)):
                FilterOptions(**kwargs)


class FilterRuleTests(unittest.TestCase):
    """Corners, acceptance, f and h classification, minimal step: by hand."""

    def test_corner_of_an_augmentation_is_the_margin_form(self) -> None:
        """Hand: (theta_k, phi_k) = (2, 5), gamma_theta = 1/4, gamma_phi = 1/8.

        The corner is ((1 - 1/4) 2, 5 - 2/8) = (3/2, 19/4).
        """
        filt = FeasibilityFilter(OPT, 2.0)
        filt.augment(2.0, 5.0)
        (corner,) = filt.entries
        self.assertEqual(F(corner[0]), F(3, 2))
        self.assertEqual(F(corner[1]), F(19, 4))
        self.assertEqual(filt.augmentations, 1)

    def test_acceptance_is_non_domination_and_theta_max(self) -> None:
        """A pair is refused when theta >= t AND phi >= p for some corner.

        theta_start = 2 gives theta_max = 16 * max(1, 2) = 32.
        """
        filt = FeasibilityFilter(OPT, 2.0)
        self.assertEqual(filt.theta_max, 32.0)
        self.assertEqual(filt.theta_min, 1.0)
        filt.augment(2.0, 5.0)  # corner (3/2, 19/4)
        self.assertTrue(filt.acceptable(1.4, 100.0))  # smaller theta
        self.assertTrue(filt.acceptable(100 / 10, 4.7))  # smaller phi
        self.assertFalse(filt.acceptable(1.5, 4.75))  # on the corner: dominated
        self.assertFalse(filt.acceptable(2.0, 6.0))  # dominated
        self.assertFalse(filt.acceptable(32.5, 0.0))  # beyond theta_max
        self.assertTrue(filt.acceptable(32.0, 0.0))

    def test_dominated_corners_are_pruned_and_reset_empties(self) -> None:
        """A new corner that dominates an old one removes it; reset clears all."""
        filt = FeasibilityFilter(OPT, 2.0)
        filt.augment(4.0, 8.0)  # (3, 7)
        filt.augment(2.0, 5.0)  # (3/2, 19/4): forbids (3, 7)'s region? no: smaller
        # (3/2, 19/4) is dominated by neither; (3, 7) forbids theta >= 3 and
        # phi >= 7, the new corner forbids theta >= 3/2 and phi >= 19/4, which
        # contains the first region, so only the new corner remains.
        self.assertEqual(len(filt.entries), 1)
        filt.augment(1.0, 9.0)  # (3/4, 71/8): an independent corner
        self.assertEqual(len(filt.entries), 2)
        self.assertEqual(filt.max_size, 2)
        filt.reset()
        self.assertEqual(filt.entries, ())
        self.assertEqual(filt.resets, 1)

    def test_switching_condition_boundary(self) -> None:
        """Switching: alpha (-m)^2 > theta^2 with delta = 1, s = 2 (hand values).

        m = -2, theta = 1: alpha 4 > 1 needs alpha > 1/4.
        """
        filt = FeasibilityFilter(OPT, 1.0)
        self.assertFalse(filt.switching(0.25, -2.0, 1.0))
        self.assertTrue(filt.switching(0.26, -2.0, 1.0))
        self.assertFalse(filt.switching(1.0, 0.0, 0.0))  # slope must be negative
        self.assertTrue(filt.switching(1e-3, -1.0, 0.0))  # feasible iterate

    def test_f_step_needs_armijo_and_h_step_needs_sufficient_decrease(self) -> None:
        """Hand: theta_k = 1/2 <= theta_min = 1, phi_k = 10, m = -4, alpha = 1/2.

        Switching: (1/2) 16 = 8 > 1/4 holds, so the step is an f step and needs
        phi <= 10 + (1/4)(1/2)(-4) = 9.5. A trial with phi = 9.6 is refused even
        though it lowers phi (that is an h-type decrease, but the switching
        condition forces Armijo); phi = 9.5 is an f step.
        """
        filt = FeasibilityFilter(OPT, 1.0)
        kw = {"theta_k": 0.5, "phi_k": 10.0, "slope": -4.0, "alpha": 0.5}
        self.assertEqual(filt.classify(theta=0.4, phi=9.5, **kw), "f")
        self.assertIsNone(filt.classify(theta=0.4, phi=9.6, **kw))
        # Above theta_min the switching condition is not used: h-type test.
        filt2 = FeasibilityFilter(OPT, 1.0)
        kw2 = {"theta_k": 3.0, "phi_k": 10.0, "slope": -4.0, "alpha": 0.5}
        # theta <= (3/4) 3 = 9/4 passes the h test
        self.assertEqual(filt2.classify(theta=2.25, phi=50.0, **kw2), "h")
        # phi <= 10 - 3/8 = 9.625 passes the h test
        self.assertEqual(filt2.classify(theta=3.5, phi=9.625, **kw2), "h")
        # neither: theta 2.3 > 2.25, phi 9.7 > 9.625
        self.assertIsNone(filt2.classify(theta=2.3, phi=9.7, **kw2))

    def test_filter_blocks_an_otherwise_good_step(self) -> None:
        """A trial that passes the h test is still refused if a corner dominates it."""
        filt = FeasibilityFilter(OPT, 1.0)
        filt.augment(2.0, 5.0)  # corner (3/2, 19/4)
        kw = {"theta_k": 3.0, "phi_k": 10.0, "slope": -4.0, "alpha": 0.5}
        # theta = 2 <= 9/4 would be an h step, but (2, 5) is dominated by the corner.
        self.assertIsNone(filt.classify(theta=2.0, phi=5.0, **kw))
        self.assertEqual(filt.classify(theta=2.0, phi=4.5, **kw), "h")

    def test_minimal_step_from_the_linear_model(self) -> None:
        """Hand: gamma_alpha = 1/2, gamma_theta = 1/4, gamma_phi = 1/8.

        theta_k = 1/2, m = -2 (theta_k <= theta_min = 1): the bounds are
        gamma_theta = 1/4, gamma_phi theta_k / 2 = 1/32 and
        theta_k^2 / 4 = 1/16; the smallest, 1/32, times 1/2 gives 1/64.
        """
        filt = FeasibilityFilter(OPT, 1.0)
        self.assertEqual(F(filt.minimal_step(0.5, -2.0, 0.0)), F(1, 64))
        # theta_k = 3 > theta_min: no switching bound: min(1/4, (1/8) 3 / 2) = 3/16.
        self.assertEqual(F(filt.minimal_step(3.0, -2.0, 0.0)), F(3, 32))
        # slope >= 0: only gamma_theta applies: 1/8.
        self.assertEqual(F(filt.minimal_step(3.0, 1.0, 0.0)), F(1, 8))
        # the floor wins when the rule is smaller
        self.assertEqual(filt.minimal_step(0.5, -2.0, 0.5), 0.5)

    def test_linear_model_agrees_with_the_conditions(self) -> None:
        """Below minimal_step no step of the linear model passes the h test.

        With theta(a) = (1 - a) theta_k and phi(a) = phi_k + a m, scan a on a
        grid of Fractions and confirm that the h test fails for every a below
        gamma_theta and below gamma_phi theta_k / (-m), and holds just above
        the smaller bound.
        """
        filt = FeasibilityFilter(OPT, 1.0)
        theta_k, phi_k, m = F(3), F(10), F(-4)
        gt, gp = F(1, 4), F(1, 8)
        edge = min(gt, gp * theta_k / (-m))  # 3/32
        for k in range(1, 200):
            a = F(k, 2000)
            theta = (1 - a) * theta_k
            phi = phi_k + a * m
            kind = filt.classify(
                theta_k=float(theta_k),
                phi_k=float(phi_k),
                slope=float(m),
                alpha=float(a),
                theta=float(theta),
                phi=float(phi),
            )
            if a < edge:
                self.assertIsNone(kind, a)
            if a > edge * F(101, 100):
                self.assertEqual(kind, "h", a)


class RestorationTests(unittest.TestCase):
    """``restore_feasibility`` on linear and nonlinear residuals."""

    def test_affine_row_is_reached_and_the_exit_test_is_obeyed(self) -> None:
        """For c(x) = x1 + x2 - 1 the exit happens as soon as |c| <= 1e-6.

        Independent: the residual is recomputed here from the returned point.
        """

        def measure(x):
            c = x[0] + x[1] - 1.0
            return [c], [(1.0, 1.0)]

        calls = []

        def exit_test(x):
            calls.append(tuple(x))
            return abs(x[0] + x[1] - 1.0) <= 1e-6

        out = restore_feasibility(measure, (3.0, 3.0), exit_test)
        self.assertTrue(out.success)
        self.assertFalse(out.stationary)
        self.assertLessEqual(abs(out.x[0] + out.x[1] - 1.0), 1e-6)
        self.assertEqual(calls[0], (3.0, 3.0))  # tested at the entry
        self.assertEqual(len(calls), out.steps + 1)
        self.assertAlmostEqual(out.violation_start, 0.5 * 25.0, places=12)
        self.assertLess(out.violation_end, out.violation_start)

    def test_entry_point_that_already_passes_makes_no_step(self) -> None:
        """The exit test is applied before any step."""
        out = restore_feasibility(
            lambda x: ([x[0] - 1.0], [(1.0,)]), (4.0,), lambda x: True
        )
        self.assertTrue(out.success)
        self.assertEqual((out.steps, out.rejected), (0, 0))
        self.assertEqual(out.x, (4.0,))

    def test_stationary_violation_is_reported_not_succeeded(self) -> None:
        """With c = x^2 + 1 the violation 1/2 (x^2 + 1)^2 has its minimum 1/2 at 0."""

        def measure(x):
            return [x[0] ** 2 + 1.0], [(2.0 * x[0],)]

        out = restore_feasibility(measure, (2.0,), lambda x: False, max_steps=500)
        self.assertFalse(out.success)
        self.assertTrue(out.stationary)
        self.assertAlmostEqual(out.x[0], 0.0, delta=1e-3)
        self.assertAlmostEqual(out.violation_end, 0.5, delta=1e-5)

    def test_step_budget_is_a_failure(self) -> None:
        """max_steps = 1 on a problem that needs more: no success, no stationary."""
        out = restore_feasibility(
            lambda x: ([x[0] ** 3 - 8.0], [(3.0 * x[0] ** 2,)]),
            (10.0,),
            lambda x: abs(x[0] - 2.0) < 1e-9,
            max_steps=1,
        )
        self.assertFalse(out.success)
        self.assertFalse(out.stationary)
        self.assertEqual(out.steps, 1)


class RestorationExitTests(unittest.TestCase):
    """The exit of a restoration phase honours the filter and the reduction factor."""

    def affine_problem(self) -> NonlinearProblem:
        """Return min 0 subject to x1 + x2 - 1 = 0 (no inequality, no bound)."""
        return NonlinearProblem(
            2,
            lambda x: 0.0,
            lambda x: (0.0, 0.0),
            hessian=lambda x: ((0.0, 0.0), (0.0, 0.0)),
            equality=ConstraintBlock(
                "equality",
                1,
                lambda x: (x[0] + x[1] - 1.0,),
                jacobian=lambda x: ((1.0, 1.0),),
                hessian=lambda x, w: ((0.0, 0.0), (0.0, 0.0)),
                linear=True,
            ),
        )

    def run_phase(self, filt: FeasibilityFilter):
        """Restore from (3, 2) (theta = 4) with the given filter."""
        counted = CountedProblem(self.affine_problem())
        return _restore_from(
            counted, (3.0, 2.0), (1.0,), (), 1.0, 0.1, 0.1, 4.0, filt, 1.0
        )

    def test_hand_computed_steps_without_a_filter_entry(self) -> None:
        """One damped step: c_new = c d / (|J|^2 + d) with c = 4, d = 1e-3, |J|^2 = 2.

        The first accepted point already has theta <= 0.9 * 4, so the phase
        exits after exactly one step; the value is recomputed in Fraction.
        """
        outcome, slack = self.run_phase(FeasibilityFilter(FilterOptions(), 4.0))
        self.assertTrue(outcome.success)
        self.assertEqual(outcome.steps, 1)
        self.assertEqual(slack, ())
        expected = F(4) * F(1, 1000) / (F(2) + F(1, 1000))
        self.assertAlmostEqual(
            outcome.x[0] + outcome.x[1] - 1.0, float(expected), delta=1e-12
        )

    def test_a_dominating_corner_forces_a_further_step(self) -> None:
        """A corner (theta ~ 1e-3, phi = -1e9) forbids every point with theta >= 1e-3.

        The first step leaves theta = 4 * 1e-3 / 2.001 = 1.9990e-3, which the
        corner dominates (phi = 0 >= -1e9); the second step (damping 1e-3 / 3)
        gives theta of about 1.3e-6, which passes.
        """
        filt = FeasibilityFilter(FilterOptions(), 4.0)
        filt.augment(1e-3, -1e9)
        outcome, _ = self.run_phase(filt)
        self.assertTrue(outcome.success)
        self.assertEqual(outcome.steps, 2)
        theta = abs(outcome.x[0] + outcome.x[1] - 1.0)
        self.assertLess(theta, 0.99999e-3)
        d2 = F(1, 3000)
        first = F(4) * F(1, 1000) / (F(2) + F(1, 1000))
        second = first * d2 / (F(2) + d2)
        self.assertAlmostEqual(theta, float(second), delta=1e-12)

    def test_reduction_factor_is_required(self) -> None:
        """With kappa_resto = 1e-4 one step (theta 2e-3) is not enough: two steps."""
        options = FilterOptions(kappa_resto=1e-4)
        outcome, _ = self.run_phase(FeasibilityFilter(options, 4.0))
        self.assertTrue(outcome.success)
        self.assertEqual(outcome.steps, 2)


def kkt_of_three_variable(result) -> tuple[Fraction, ...]:
    """Recompute the five KKT maxima of the three-variable problem exactly.

    The rows of the inequality block are the two lower bounds
    ``-x2 <= 0`` and ``-x3 <= 0`` (multipliers ``lower_multipliers[1:]``).
    """
    x = [F(v) for v in result.x]
    lam = [F(v) for v in result.equality_multipliers]
    lo = [F(v) for v in result.lower_multipliers]
    grad = [F(1), F(0), F(0)]
    jac_eq = [[2 * x[0], F(-1), F(0)], [F(1), F(0), F(-1)]]
    c = [x[0] ** 2 - x[1] - 1, x[0] - x[2] - F(1, 2)]
    jac_in = [[F(0), F(-1), F(0)], [F(0), F(0), F(-1)]]
    g = [-x[1], -x[2]]
    return base.exact_residual(grad, jac_eq, lam, c, jac_in, lo[1:], g)


class ThreeVariableProblemTests(unittest.TestCase):
    """The three-variable problem from infeasible starts."""

    def test_problem_data_and_exact_solution(self) -> None:
        """Derivation in ``Fraction``: the start is infeasible, (1, 0, 1/2) is KKT.

        Start (-2, 3, 1): c1 = 4 - 3 - 1 = 0, c2 = -2 - 1 - 1/2 = -7/2. At
        (1, 0, 1/2): c = 0; stationarity e1 + lambda1 (2, -1, 0) + lambda2
        (1, 0, -1) - nu2 e2 - nu3 e3 with nu3 = 0 (x3 inactive) gives
        lambda2 = 0, lambda1 = -1/2, nu2 = 1/2 >= 0. The feasible set is
        scanned on a grid of x1: feasible iff x1 >= 1.
        """
        self.assertEqual((F(-2) ** 2 - 3 - 1, F(-2) - 1 - F(1, 2)), (F(0), F(-7, 2)))
        x1, x2, x3 = F(1), F(0), F(1, 2)
        self.assertEqual((x1**2 - x2 - 1, x1 - x3 - F(1, 2)), (0, 0))
        lam1, lam2, nu2, nu3 = F(-1, 2), F(0), F(1, 2), F(0)
        stat = (
            1 + lam1 * 2 * x1 + lam2,
            -lam1 - nu2,
            -lam2 - nu3,
        )
        self.assertEqual(stat, (0, 0, 0))
        for k in range(-400, 400):
            t = F(k, 100)
            feasible = t * t - 1 >= 0 and t - F(1, 2) >= 0
            self.assertEqual(feasible, t >= 1, t)

    def test_default_route_outcome_is_recorded_as_it_is(self) -> None:
        """The merit route does not reach the solution from these starts.

        The recorded outcome (see the ADR): status stagnation at
        about x = (-1.03, 5e-10, 2.5e-10) with scaled infeasibility about 1.53.
        The assertion keeps a wide margin: not converged, infeasibility above
        1/2, the first coordinate still negative.
        """
        for start in THREE_VAR_STARTS[:3]:
            r = minimize_interior_point(
                three_variable_problem(), start, max_iterations=300
            )
            self.assertFalse(r.converged, start)
            self.assertGreater(r.infeasibility, 0.5, start)
            self.assertLess(r.x[0], 0.0, start)
            self.assertIn(r.status, ("stagnation", "max_iterations"), start)
            self.assertNotIsInstance(r, FilterNLPResult)

    def test_filter_route_converges_with_restoration(self) -> None:
        """All starts: the exact KKT point, restoration entered and left."""
        for start in THREE_VAR_STARTS:
            r = minimize_interior_point(
                three_variable_problem(),
                start,
                max_iterations=300,
                globalization="filter",
            )
            self.assertEqual(r.status, "converged", start)
            self.assertIsInstance(r, FilterNLPResult)
            self.assertEqual(r.globalization, "filter")
            for got, want in zip(r.x, (1.0, 0.0, 0.5), strict=True):
                self.assertAlmostEqual(got, want, delta=1e-6)
            self.assertAlmostEqual(r.equality_multipliers[0], -0.5, delta=1e-6)
            self.assertAlmostEqual(r.equality_multipliers[1], 0.0, delta=1e-6)
            self.assertAlmostEqual(r.lower_multipliers[1], 0.5, delta=1e-6)
            self.assertAlmostEqual(r.lower_multipliers[2], 0.0, delta=1e-6)
            self.assertAlmostEqual(r.value, 1.0, delta=1e-6)
            for value in kkt_of_three_variable(r):
                self.assertLessEqual(value, F(5, 10**8), start)
            st = r.filter_stats
            self.assertGreaterEqual(st.restoration_entries, 1, start)
            self.assertGreaterEqual(st.restoration_exits, 1, start)
            self.assertEqual(
                st.restoration_entries, st.restoration_exits + st.restoration_failures
            )
            self.assertEqual(st.restoration_failures, 0)
            self.assertGreaterEqual(st.restoration_steps, 1)
            self.assertEqual(st.f_steps + st.h_steps, r.accepted_steps)
            self.assertEqual(st.filter_augmentations, st.h_steps)
            self.assertGreaterEqual(st.filter_resets, 1)  # mu decreased
            self.assertGreaterEqual(st.max_filter_size, 1)
            # one history record per restoration entry, flagged not accepted
            skipped = [h for h in r.history if not h.accepted]
            self.assertGreaterEqual(len(skipped), st.restoration_entries)

    def test_filter_run_is_deterministic(self) -> None:
        """Two runs give the same record."""
        a = minimize_interior_point(
            three_variable_problem(), THREE_VAR_STARTS[0], globalization="filter"
        )
        b = minimize_interior_point(
            three_variable_problem(), THREE_VAR_STARTS[0], globalization="filter"
        )
        self.assertEqual(repr(a), repr(b))

    def test_budget_exhaustion_keeps_a_valid_state(self) -> None:
        """A small evaluation budget ends in budget_exhausted with a finite iterate."""
        limited = NonlinearProblem(
            3,
            three_variable_problem().objective,
            three_variable_problem().gradient,
            hessian=three_variable_problem().hessian,
            equality=three_variable_problem().equality,
            lower=(-INF, 0.0, 0.0),
            max_evaluations=40,
        )
        r = minimize_interior_point(
            limited, THREE_VAR_STARTS[0], globalization="filter"
        )
        self.assertEqual(r.status, "budget_exhausted")
        self.assertFalse(r.converged)
        self.assertTrue(all(math.isfinite(v) for v in r.x))
        self.assertIsInstance(r, FilterNLPResult)


class SameFixturesTests(unittest.TestCase):
    """MI-23 to MI-30 with the filter: the closed-form answers of the base tests."""

    def check(self, problem, start, **kwargs):
        """Run both routes and compare status and point."""
        merit = minimize_interior_point(problem, start, **kwargs)
        filt = minimize_interior_point(problem, start, globalization="filter", **kwargs)
        self.assertEqual(filt.status, merit.status)
        self.assertEqual(filt.converged, merit.converged)
        for a, b in zip(filt.x, merit.x, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-5)
        return merit, filt

    def test_mi23_to_mi26(self) -> None:
        """MI-23 (x = 1, nu = 2), MI-24, MI-25 (nu = 1), MI-26 (+-1)."""
        o23, o24, o25 = oracles.mi_23(), oracles.mi_24(), oracles.mi_25()
        for x0 in (0.0, 5.0, -3.0):
            _, f = self.check(base.mi23(), (x0,))
            self.assertEqual(f.status, "converged")
            self.assertAlmostEqual(f.x[0], float(o23["x"]), delta=1e-6)
            self.assertAlmostEqual(
                f.inequality_multipliers[0], float(o23["multiplier"]), delta=1e-6
            )
        _, f = self.check(base.mi24(), (3.0, -2.0))
        self.assertAlmostEqual(f.x[0], 0.5, delta=1e-6)
        self.assertAlmostEqual(f.x[1], 0.5, delta=1e-6)
        self.assertAlmostEqual(f.equality_multipliers[0], float(o24["multiplier"]), 6)
        for start in ((0.0, 0.5), (3.0, 3.0)):
            _, f = self.check(base.mi25(), start)
            self.assertAlmostEqual(f.x[0], 1.0, delta=1e-6)
            self.assertAlmostEqual(f.x[1], 0.0, delta=1e-6)
            self.assertAlmostEqual(
                f.inequality_multipliers[0], float(o25["multiplier"]), delta=1e-6
            )
        for start, root in ((2.0, 1.0), (-0.3, -1.0)):
            _, f = self.check(base.mi26(), (start,))
            self.assertAlmostEqual(f.x[0], root, delta=1e-6)

    def test_mi27_certificate_and_mi28_to_mi30(self) -> None:
        """MI-27 stays certified infeasible; MI-28 LICQ fails; MI-29; MI-30."""
        _, f = self.check(base.mi27(), (0.5,))
        self.assertEqual(f.status, "infeasible_certified")
        self.assertEqual(f.certificate.verification, "exact")
        _, f = self.check(base.mi28(), (1.0,))
        self.assertEqual(f.diagnostics.licq, "fails")
        self.assertIn("LICQ fails", f.message)
        _, f = self.check(
            base.mi29(), (1.99,), inequality_multipliers0=(1e-6,), mu0=10.0
        )
        self.assertAlmostEqual(f.x[0], 2.0, delta=1e-6)
        self.assertAlmostEqual(f.inequality_multipliers[0], 0.5, delta=1e-6)
        for scale, mode in ((1.0, "none"), (1e-6, "row_norm")):
            _, f = self.check(base.mi30(scale), (2.0, 3.0), constraint_scaling=mode)
            self.assertAlmostEqual(f.x[0], 0.0, delta=1e-3)
            self.assertAlmostEqual(f.x[1], 1.0, delta=1e-3)
            self.assertEqual(f.diagnostics.weakly_active, ("lower[0]",))

    def test_bound_only_problem(self) -> None:
        """A bound-only problem (min (x - 2)^2, x <= 1 as a bound) gives x = 1."""
        problem = NonlinearProblem(
            1,
            lambda x: (x[0] - 2.0) ** 2,
            lambda x: (2.0 * (x[0] - 2.0),),
            hessian=lambda x: ((2.0,),),
            upper=(1.0,),
        )
        f = minimize_interior_point(problem, (0.0,), globalization="filter")
        self.assertEqual(f.status, "converged")
        self.assertAlmostEqual(f.x[0], 1.0, delta=1e-6)
        self.assertAlmostEqual(f.upper_multipliers[0], 2.0, delta=1e-6)


class FailureLabelTests(unittest.TestCase):
    """Breakdown and stagnation keep their own status without evidence."""

    def test_feasible_problem_is_not_called_infeasible(self) -> None:
        """Solving min x^2 s.t. 1 - x^2 = 0 from x = 0 (Jc = 0, c = 1).

        The violation 1/2 (1 - x^2)^2 has a stationary point at x = 0 with the
        positive value 1/2, but it is a LOCAL MAXIMUM along x (its value at
        x = 1e-3 is smaller): probes decrease it. The problem is feasible
        (x = +-1). Before the fix the run was labelled suspected_infeasible.
        """

        def value(t: float) -> float:
            return 0.5 * (1.0 - t * t) ** 2

        self.assertLess(value(1e-3), value(0.0))  # the stationary point is a max
        for mode in ("merit", "filter"):
            r = minimize_interior_point(feasible_circle(), (0.0,), globalization=mode)
            self.assertNotEqual(r.status, "suspected_infeasible", mode)
            self.assertFalse(r.converged)
            self.assertIn("infeasibility is not suspected", r.message)
            self.assertTrue(solver_status.is_status(r.status), r.status)
        merit = minimize_interior_point(feasible_circle(), (0.0,))
        self.assertEqual(merit.status, "max_iterations")
        filt = minimize_interior_point(
            feasible_circle(), (0.0,), globalization="filter"
        )
        self.assertEqual(filt.status, "stagnation")
        self.assertEqual(filt.stop_reason, "stagnation")
        self.assertEqual(filt.filter_stats.restoration_failures, 1)
        # a start a hair away converges: the problem is feasible and solvable
        ok = minimize_interior_point(feasible_circle(), (1e-9,))
        self.assertEqual(ok.status, "converged")
        self.assertAlmostEqual(abs(ok.x[0]), 1.0, delta=1e-6)

    def test_real_infeasibility_with_evidence_is_still_suspected(self) -> None:
        """x^2 + 1 = 0: stationary at a positive value and no probe decreases it."""
        for mode in ("merit", "filter"):
            r = minimize_interior_point(
                infeasible_equality(), (2.0,), globalization=mode, max_iterations=100
            )
            self.assertEqual(r.status, "suspected_infeasible", mode)
            self.assertIn("no probed direction decreases it", r.message)
            self.assertFalse(r.converged)
            self.assertAlmostEqual(r.x[0], 0.0, delta=1e-2)
            self.assertIsNone(r.certificate)

    def test_certified_infeasibility_is_unchanged(self) -> None:
        """An exact Farkas vector still gives infeasible_certified (MI-27)."""
        r = minimize_interior_point(base.mi27(), (0.5,))
        self.assertEqual(r.status, "infeasible_certified")

    def test_all_statuses_are_in_the_vocabulary(self) -> None:
        """Every status that these problems produce is one of the fourteen."""
        problems = (
            (feasible_circle(), (0.0,)),
            (infeasible_equality(), (2.0,)),
            (three_variable_problem(), THREE_VAR_STARTS[0]),
            (base.mi27(), (0.5,)),
        )
        for problem, start in problems:
            for mode in ("merit", "filter"):
                r = minimize_interior_point(problem, start, globalization=mode)
                self.assertTrue(solver_status.is_status(r.status), (r.status, mode))
                self.assertEqual(r.converged, solver_status.is_success(r.status))


class ArgumentTests(unittest.TestCase):
    """The new arguments and the unchanged default."""

    def test_arguments_are_validated(self) -> None:
        """A bad mode, options without the filter, a wrong options type."""
        with self.assertRaises(ValueError):
            minimize_interior_point(base.mi23(), (0.0,), globalization="trust")
        with self.assertRaises(ValueError):
            minimize_interior_point(base.mi23(), (0.0,), filter_options=FilterOptions())
        with self.assertRaises(TypeError):
            minimize_interior_point(
                base.mi23(), (0.0,), globalization="filter", filter_options=object()
            )

    def test_default_is_the_merit_route_and_a_plain_result(self) -> None:
        """The explicit default equals the implicit one; no filter record."""
        a = minimize_interior_point(base.mi25(), (0.0, 0.5))
        b = minimize_interior_point(base.mi25(), (0.0, 0.5), globalization="merit")
        self.assertEqual(repr(a), repr(b))
        self.assertIs(type(a), NLPResult)

    def test_filter_result_extends_the_plain_result(self) -> None:
        """Every NLPResult field of the filter run is present and consistent."""
        r = minimize_interior_point(
            base.mi25(), (0.0, 0.5), globalization="filter", filter_options=OPT
        )
        self.assertIsInstance(r, NLPResult)
        self.assertEqual(r.method, "primal_dual_interior_point")
        self.assertEqual(r.status, "converged")
        self.assertEqual(
            r.filter_stats.f_steps + r.filter_stats.h_steps, r.accepted_steps
        )

    def test_empty_results_carry_a_filter_record_too(self) -> None:
        """A start outside the domain: nonfinite, with zero counts."""
        problem = NonlinearProblem(
            1,
            lambda x: -math.log(x[0]),
            lambda x: (-1.0 / x[0],),
            hessian=lambda x: ((1.0 / x[0] ** 2,),),
            upper=(2.0,),
        )
        r = minimize_interior_point(problem, (-1.0,), globalization="filter")
        self.assertEqual(r.status, "nonfinite")
        self.assertEqual(r.filter_stats.restoration_entries, 0)
        self.assertEqual(r.globalization, "filter")


def stationary_violation_problem() -> NonlinearProblem:
    """Min x^2 s.t. x + 1 <= 0 (not declared linear) and the bound x >= 0.

    Infeasible. The violation 1/2 [(x + 1)_+^2 + (-x)_+^2] equals
    1/2 [(x + 1)^2 + x^2] on (-1, 0), a convex parabola with its minimum 1/4 at
    x = -1/2 (derivative 2 x + 1 = 0); that is its only stationary point. From a
    start at 0.5 or 2 the last iterate of the barrier method sits near 0 while
    the Levenberg-Marquardt steps of the label test move to -1/2.
    """
    return NonlinearProblem(
        1,
        lambda x: x[0] ** 2,
        lambda x: (2.0 * x[0],),
        hessian=lambda x: ((2.0,),),
        inequality=ConstraintBlock(
            "inequality",
            1,
            lambda x: (x[0] + 1.0,),
            jacobian=lambda x: ((1.0,),),
            hessian=lambda x, w: ((0.0,),),
        ),
        lower=(0.0,),
    )


class EvidencePointTests(unittest.TestCase):
    """The probe runs at the stationary point of the violation, not at the iterate."""

    def test_stationary_point_is_the_end_of_the_steps(self) -> None:
        """Hand: from 0.5 the helper returns -1/2, where the violation is 1/4."""
        counted = CountedProblem(stationary_violation_problem())
        for start in (0.5, 2.0):
            point = _violation_stationary_point(counted, (start,), (), (1.0, 1.0), 1.0)
            self.assertIsNotNone(point)
            self.assertAlmostEqual(point[0], -0.5, delta=1e-5)
            psi = 0.5 * ((point[0] + 1.0) ** 2 + point[0] ** 2)
            self.assertAlmostEqual(psi, 0.25, delta=1e-9)

    def test_genuine_infeasibility_is_suspected_on_every_route(self) -> None:
        """Default, filter and SQP routes all give suspected_infeasible."""
        for start in (0.5, 2.0):
            for mode in ("merit", "filter"):
                r = minimize_interior_point(
                    stationary_violation_problem(), (start,), globalization=mode
                )
                self.assertEqual(r.status, "suspected_infeasible", (start, mode))
                self.assertIn("no probed direction decreases it there", r.message)
                self.assertIn("x = (-0.5000", r.message)  # the point is named
            q = minimize_sqp(stationary_violation_problem(), (start,))
            self.assertEqual(q.status, "suspected_infeasible", start)
            self.assertIn("no probed direction decreases it there", q.message)

    def test_feasible_circle_is_still_not_infeasible(self) -> None:
        """At x = 0 the violation gradient is exactly 0: the point does not move."""
        point = _violation_stationary_point(
            CountedProblem(feasible_circle()), (0.0,), (1.0,), (), 1.0
        )
        self.assertEqual(point, (0.0,))
        q = minimize_sqp(feasible_circle(), (0.0,))
        self.assertNotEqual(q.status, "suspected_infeasible")


class MultiplierEstimateTests(unittest.TestCase):
    """The least-squares multiplier re-estimate after a restoration."""

    def test_hand_computed_estimate(self) -> None:
        """With grad = (1, 2), Jc = I, one inequality row (1, 1) with nu = 1/2.

        min_lambda ||grad + Jc' lambda + Jg' nu||: Jc Jc' = I, so lambda =
        -(grad + Jg' nu) = -(3/2, 5/2) up to the 1e-10 regularisation.
        """
        state = _State(
            (0.0, 0.0),
            0.0,
            (1.0, 2.0),
            (0.0, 0.0),
            ((1.0, 0.0), (0.0, 1.0)),
            (-1.0,),
            ((1.0, 1.0),),
        )
        lam = _least_squares_multipliers(
            state, (1.0, 1.0), (1.0,), 1.0, (0.5,), (9.0, 9.0)
        )
        self.assertAlmostEqual(lam[0], -1.5, delta=1e-8)
        self.assertAlmostEqual(lam[1], -2.5, delta=1e-8)
        # objective scale 2 doubles the gradient part: lambda = -(2 grad + Jg' nu)
        lam2 = _least_squares_multipliers(
            state, (1.0, 1.0), (1.0,), 2.0, (0.5,), (9.0, 9.0)
        )
        self.assertAlmostEqual(lam2[0], -2.5, delta=1e-8)
        self.assertAlmostEqual(lam2[1], -4.5, delta=1e-8)

    def test_estimate_is_the_old_value_without_equality_rows(self) -> None:
        """No equality row: the given lambda comes back unchanged."""
        state = _State((0.0,), 0.0, (1.0,), (), (), (-1.0,), ((1.0,),))
        self.assertEqual(
            _least_squares_multipliers(state, (), (1.0,), 1.0, (1.0,), ()), ()
        )


class DefaultRoutePinTests(unittest.TestCase):
    """The default route is pinned on fixtures: counts exactly, values to 1e-12.

    The numbers are those of the route before ADR-0445 (checked on the base
    tree). Floats are compared with a tolerance because the barrier update
    uses a power function whose last bit can differ between C libraries.
    """

    def check(self, problem, start, status, counts, x_hex, value_hex, **kwargs):
        """Compare status, counts and values with the pinned ones."""
        r = minimize_interior_point(problem, start, **kwargs)
        self.assertEqual(r.status, status)
        self.assertEqual(
            (
                r.iterations,
                r.accepted_steps,
                r.rejected_steps,
                r.dual_resets,
                r.evaluations,
            ),
            counts,
        )
        for got, want in zip(r.x, x_hex, strict=True):
            self.assertAlmostEqual(got, float.fromhex(want), delta=1e-12)
        self.assertAlmostEqual(r.value, float.fromhex(value_hex), delta=1e-12)
        self.assertIs(type(r), NLPResult)

    def test_pinned_fixtures(self) -> None:
        """MI-23, MI-24, MI-25, MI-29 and the three-variable problem."""
        self.check(
            base.mi23(),
            (0.0,),
            "converged",
            (5, 5, 0, 0, 34),
            ("0x1.fffffff53abf6p-1",),
            "0x1.0000000ac540ap+0",
        )
        self.check(
            base.mi24(),
            (3.0, -2.0),
            "converged",
            (1, 1, 0, 0, 10),
            ("0x1.0000000000000p-1", "0x1.0000000000000p-1"),
            "0x1.0000000000000p-1",
        )
        self.check(
            base.mi25(),
            (0.0, 0.5),
            "converged",
            (7, 7, 1, 0, 48),
            ("0x1.fffffff539e3cp-1", "-0x1.5fe6dde400000p-57"),
            "0x1.0000000ac61c4p+0",
        )
        self.check(
            base.mi29(),
            (1.99,),
            "converged",
            (5, 5, 7, 0, 46),
            ("0x1.fffffff7679f2p+0",),
            "-0x1.62e42fe70b3e1p-1",
            inequality_multipliers0=(1e-6,),
            mu0=10.0,
        )
        # The stagnating 300-iteration run depends on a power function in the
        # barrier update, so only wide bounds are pinned (recorded: x1 about
        # -1.0355, scaled infeasibility about 1.5355, 78 accepted steps).
        r = minimize_interior_point(
            three_variable_problem(), THREE_VAR_STARTS[0], max_iterations=300
        )
        self.assertEqual(r.status, "stagnation")
        self.assertTrue(-1.2 < r.x[0] < -0.9, r.x)
        self.assertLess(max(abs(r.x[1]), abs(r.x[2])), 1e-6)
        self.assertGreater(r.infeasibility, 1.0)
        self.assertTrue(20 < r.accepted_steps < 300, r.accepted_steps)
        self.assertIs(type(r), NLPResult)


if __name__ == "__main__":
    unittest.main()
