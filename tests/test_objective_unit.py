"""The answer of an optimizer does not depend on the unit of its objective.

Every solver of :mod:`uncertis.numerics.optimize` with a gradient test runs on
``c f`` for factors from ``1e-300`` to one. Before ADR-0615 each of them
returned the start as converged for small ``c``.

References:
    [REF-DENNIS-SCHNABEL-1996, Section 7.2].

"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from uncertis.numerics.linalg.sparse import CSRMatrix
from uncertis.numerics.optimize import (
    ConstraintBlock,
    EuclideanSpace,
    NonlinearProblem,
    Sphere,
    fista,
    ista,
    minimize_bfgs,
    minimize_box_projected,
    minimize_interior_point,
    minimize_interior_point_sparse,
    minimize_lbfgs,
    minimize_sqp,
    nlp_kkt_residual,
    riemannian_conjugate_gradient,
    riemannian_lbfgs,
    riemannian_steepest_descent,
    riemannian_trust_region,
    soft_threshold,
    trust_region_newton_cg,
)
from uncertis.numerics.optimize._objective_unit import (
    UNIT_ONE,
    ObjectiveUnit,
    objective_size,
)
from uncertis.numerics.optimize.constrained.interior_point_sparse import (
    SparseConstraintBlock,
    SparseNonlinearProblem,
)

Point = Sequence[float]
Callbacks = tuple[
    Callable[[Point], float],
    Callable[[Point], tuple[float, ...]],
    Callable[[Point], tuple[tuple[float, ...], ...]],
]
SMALL = (1e-300, 1e-100, 1e-12, 1e-8, 1e-4)
PLANE = EuclideanSpace(2)


def rosenbrock(c: float) -> Callbacks:
    """Return ``c`` times Rosenbrock's function with two derivatives."""
    return (
        lambda x: c * (100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2),
        lambda x: (
            c * (-400.0 * x[0] * (x[1] - x[0] ** 2) - 2.0 * (1.0 - x[0])),
            c * 200.0 * (x[1] - x[0] ** 2),
        ),
        lambda x: (
            (c * (1200.0 * x[0] ** 2 - 400.0 * x[1] + 2.0), -400.0 * c * x[0]),
            (-400.0 * c * x[0], 200.0 * c),
        ),
    )


def bowl(c: float) -> Callbacks:
    """Return ``c ((x - 3)^2 + 2 (y + 1)^2)``, minimal at ``(3, -1)``."""
    return (
        lambda x: c * ((x[0] - 3.0) ** 2 + 2.0 * (x[1] + 1.0) ** 2),
        lambda x: (2.0 * c * (x[0] - 3.0), 4.0 * c * (x[1] + 1.0)),
        lambda x: ((2.0 * c, 0.0), (0.0, 4.0 * c)),
    )


def action(h: Any) -> Callable[[Point, Point], tuple[float, ...]]:
    """Return the product with the matrix-valued callback ``h``."""
    return lambda x, v: tuple(
        math.fsum(a * b for a, b in zip(row, v, strict=True)) for row in h(x)
    )


def sparse(rows: Sequence[Sequence[float]]) -> CSRMatrix:
    """Return a dense matrix in compressed row form."""
    width = len(rows[0])
    return CSRMatrix(
        (len(rows), width),
        tuple(width * i for i in range(len(rows) + 1)),
        tuple(range(width)) * len(rows),
        tuple(v for row in rows for v in row),
    )


SOLVERS: dict[str, Callable[..., Any]] = {
    "bfgs": lambda f, g, h, x: minimize_bfgs(f, x, gradient=g),
    "bfgs_differences": lambda f, g, h, x: minimize_bfgs(f, x),
    "lbfgs": lambda f, g, h, x: minimize_lbfgs(f, g, x),
    "box_projected": lambda f, g, h, x: minimize_box_projected(f, g, x, None, None),
    "trust_region": lambda f, g, h, x: trust_region_newton_cg(f, g, action(h), x),
    "sqp": lambda f, g, h, x: minimize_sqp(NonlinearProblem(2, f, g, h), x),
    "sqp_exact": lambda f, g, h, x: minimize_sqp(
        NonlinearProblem(2, f, g, h), x, hessian="exact"
    ),
    "interior_point": lambda f, g, h, x: minimize_interior_point(
        NonlinearProblem(2, f, g, h), x
    ),
    "interior_point_filter": lambda f, g, h, x: minimize_interior_point(
        NonlinearProblem(2, f, g, h), x, globalization="filter"
    ),
    "interior_point_sparse": lambda f, g, h, x: minimize_interior_point_sparse(
        SparseNonlinearProblem(2, f, g, lambda p: sparse(h(p))), x
    ),
    "riemannian_steepest": lambda f, g, h, x: riemannian_steepest_descent(
        PLANE, f, g, x
    ),
    "riemannian_conjugate": lambda f, g, h, x: riemannian_conjugate_gradient(
        PLANE, f, g, x
    ),
    "riemannian_lbfgs": lambda f, g, h, x: riemannian_lbfgs(PLANE, f, g, x),
    "riemannian_trust_region": lambda f, g, h, x: riemannian_trust_region(
        PLANE, f, g, action(h), x
    ),
    "ista": lambda f, g, h, x: ista(f, g, lambda p: 0.0, lambda v, t: v, x),
    "fista": lambda f, g, h, x: fista(f, g, lambda p: 0.0, lambda v, t: v, x),
}
# First-order methods need thousands of steps along the curved valley.
SECOND_ORDER = tuple(
    name
    for name in SOLVERS
    if name not in ("riemannian_steepest", "riemannian_conjugate", "ista", "fista")
)


def solution(result: Any) -> tuple[float, ...]:
    """Return the final point of any result type."""
    return tuple(getattr(result, "x", None) or result.solution)


class UnitTests(unittest.TestCase):
    """The size of an objective and the power of two chosen from it."""

    def test_size_by_hand(self) -> None:
        """``max(|f|, |g_i| |x_i|)`` with one in place of a zero coordinate."""
        self.assertEqual(objective_size(-0.25, (0.5, 0.125), (0.25, 0.0)), 0.25)
        self.assertEqual(objective_size(0.0, (0.5, 3.0), (4.0, 0.0)), 3.0)
        self.assertEqual(objective_size(0.0, (0.0,), (1.0,)), 0.0)

    def test_scaled_size_lies_in_one_two(self) -> None:
        """Every size below one is brought into ``[1, 2)``, others are kept."""
        for size in (1.0 - 2.0**-53, 0.5, 0.3, 1e-8, 1e-300, 2.0**-1022):
            with self.subTest(size=size):
                self.assertTrue(1.0 <= ObjectiveUnit.of(size).scaled(size) < 2.0)
        for size in (0.0, 1.0, 1e300, math.inf, math.nan):
            with self.subTest(size=size):
                self.assertIs(ObjectiveUnit.of(size), UNIT_ONE)

    def test_the_factor_stays_a_double_for_subnormal_sizes(self) -> None:
        """The smallest positive double gets the largest factor ``2^1022``."""
        unit = ObjectiveUnit.of(5e-324)
        self.assertEqual(unit.factor, 2.0**1022)
        self.assertEqual(unit.scaled(5e-324), 2.0**-52)

    def test_round_trip_is_exact_and_overflow_is_infinite(self) -> None:
        """A power of two loses nothing; a value out of range becomes ``inf``."""
        unit = ObjectiveUnit(700)
        for value in (0.1, -3.7e-200, 0.0):
            self.assertEqual(unit.physical(unit.scaled(value)), value)
        self.assertEqual(unit.scaled(1e200), math.inf)
        self.assertEqual(unit.scaled(-1e200), -math.inf)

    def test_stall_tolerance_needs_both_tolerances(self) -> None:
        """The bound is the caller's tolerance, capped by ``eps^(1/3)``."""
        self.assertEqual(UNIT_ONE.stall_tolerance(1e-8), 1e-8)
        self.assertEqual(ObjectiveUnit(3).stall_tolerance(1e-8), 8e-8)
        self.assertAlmostEqual(
            ObjectiveUnit(60).stall_tolerance(1e-8), 6.055454452393343e-06, delta=1e-20
        )


class EverySolverTests(unittest.TestCase):
    """``c f`` has the minimiser of ``f`` for every solver and every small ``c``."""

    def test_small_bowl_reaches_the_minimiser(self) -> None:
        """All sixteen entry points end at ``(3, -1)``."""
        for name, solve in SOLVERS.items():
            for c in (*SMALL, 1.0):
                with self.subTest(solver=name, c=c):
                    result = solve(*bowl(c), (2.5, 0.0))
                    self.assertTrue(result.converged)
                    self.assertGreater(result.iterations, 0)
                    self.assertLess(math.dist(solution(result), (3.0, -1.0)), 1e-6)

    def test_small_rosenbrock_reaches_the_minimiser(self) -> None:
        """The solvers with curvature end at ``(1, 1)`` of a curved valley."""
        for name in SECOND_ORDER:
            for c in (*SMALL, 1.0):
                with self.subTest(solver=name, c=c):
                    result = SOLVERS[name](*rosenbrock(c), (-1.2, 1.0))
                    self.assertTrue(result.converged)
                    self.assertLess(math.dist(solution(result), (1.0, 1.0)), 5e-6)

    def test_powers_of_two_give_identical_iterates(self) -> None:
        """``2^-10 f`` and ``2^-500 f`` round alike, so the results are equal."""
        for name, solve in SOLVERS.items():
            with self.subTest(solver=name):
                near = solve(*bowl(2.0**-10), (2.5, 0.0))
                far = solve(*bowl(2.0**-500), (2.5, 0.0))
                self.assertEqual(solution(near), solution(far))
                self.assertEqual(near.iterations, far.iterations)

    def test_values_are_returned_in_the_callers_unit(self) -> None:
        """The value and the gradient norm are those of the callback."""
        for name in SECOND_ORDER:
            with self.subTest(solver=name):
                f, g, h = rosenbrock(2.0**-40)
                result = SOLVERS[name](f, g, h, (-1.2, 1.0))
                x = solution(result)
                self.assertAlmostEqual(result.value, f(x), delta=1e-15 * 2.0**-40)
                self.assertLess(result.gradient_norm, 1e-5 * 2.0**-40)


class RestrictionTests(unittest.TestCase):
    """What the unit leaves alone."""

    def test_an_objective_of_size_one_or_more_is_not_rescaled(self) -> None:
        """The absolute tolerance of a large objective is the documented one."""
        f, g, _ = bowl(1.0)
        result = minimize_lbfgs(f, g, (0.0, 0.0), gradient_tolerance=1.0)
        self.assertLessEqual(result.gradient_norm, 1.0)
        self.assertNotIn("units", result.message)

    def test_a_vanishing_start_is_stationary(self) -> None:
        """At a minimum with value zero there is nothing to measure."""
        f, g, _ = bowl(1e-12)
        result = minimize_bfgs(f, (3.0, -1.0), gradient=g)
        self.assertTrue(result.converged)
        self.assertEqual(result.iterations, 0)

    def test_a_start_next_to_the_minimiser_is_accepted(self) -> None:
        """Rounding of ``x`` keeps the relative gradient up; the stall is accepted."""
        target = 1.0 / 3.0

        def f(x: Point) -> float:
            return (x[0] - target) ** 2 + (x[1] - 7.0 * target) ** 2

        def g(x: Point) -> tuple[float, ...]:
            return 2.0 * (x[0] - target), 2.0 * (x[1] - 7.0 * target)

        def h(x: Point) -> tuple[tuple[float, ...], ...]:
            return (2.0, 0.0), (0.0, 2.0)

        for name, solve in SOLVERS.items():
            with self.subTest(solver=name):
                result = solve(f, g, h, (target * (1.0 + 1e-9), 7.0 * target))
                self.assertTrue(result.converged)
                self.assertLess(abs(solution(result)[0] - target), 1e-12)

    def test_a_stated_objective_scale_is_kept(self) -> None:
        """``objective_scale`` other than one is the caller's decision."""
        f, g, h = bowl(1e-12)
        for solve in (minimize_sqp, minimize_interior_point):
            with self.subTest(solve=solve.__name__):
                problem = NonlinearProblem(2, f, g, h, objective_scale=0.5)
                self.assertEqual(solve(problem, (2.5, 0.0)).objective_scale, 0.5)


class ConstrainedTests(unittest.TestCase):
    """Small objectives with constraints: point, multipliers and residuals.

    ``min c ((x - 1)^2 + 4 (y - 2)^2)`` with ``x + y = 1``. The multiplier rule
    ``2 c (x - 1) = 8 c (y - 2) = -lambda`` gives ``x = -3/5``, ``y = 8/5`` and
    ``lambda = 16 c / 5``. With ``x + y <= 1`` the row is active and
    ``nu = 16 c / 5``.
    """

    TARGET = (-0.6, 1.6)

    def problem(self, c: float, kind: Any) -> NonlinearProblem:
        """Return the problem with one linear row of the given kind."""
        block = ConstraintBlock(
            kind,
            1,
            value=lambda x: (x[0] + x[1] - 1.0,),
            jacobian=lambda x: ((1.0, 1.0),),
            hessian=lambda x, w: ((0.0, 0.0), (0.0, 0.0)),
        )
        return NonlinearProblem(
            2,
            lambda x: c * ((x[0] - 1.0) ** 2 + 4.0 * (x[1] - 2.0) ** 2),
            lambda x: (2.0 * c * (x[0] - 1.0), 8.0 * c * (x[1] - 2.0)),
            lambda x: ((2.0 * c, 0.0), (0.0, 8.0 * c)),
            **{kind: block},
        )

    def check(self, result: Any, c: float, kind: str) -> None:
        """Compare point and multiplier with the hand solution."""
        self.assertEqual(result.status, "converged", result.message)
        self.assertLess(math.dist(result.x, self.TARGET), 1e-6)
        multiplier = getattr(result, f"{kind}_multipliers")[0]
        self.assertAlmostEqual(multiplier / c, 3.2, delta=1e-5)

    def test_point_and_multiplier_from_two_starts(self) -> None:
        """The start ``(1, 2)`` minimises ``f``: its value and gradient vanish."""
        for kind in ("equality", "inequality"):
            for start in ((0.0, 0.0), (1.0, 2.0)):
                for c in (1e-12, 1e-6, 1.0):
                    problem = self.problem(c, kind)
                    with self.subTest(kind=kind, start=start, c=c):
                        for result in (
                            minimize_sqp(problem, start),
                            minimize_sqp(problem, start, hessian="exact"),
                            minimize_interior_point(problem, start),
                        ):
                            self.check(result, c, kind)

    def test_sparse_interior_point(self) -> None:
        """The sparse solver gives the same point and multiplier."""
        for start in ((0.0, 0.0), (1.0, 2.0)):
            for c in (1e-12, 1.0):
                dense = self.problem(c, "equality")
                assert dense.hessian is not None
                hessian = dense.hessian
                problem = SparseNonlinearProblem(
                    2,
                    dense.objective,
                    dense.gradient,
                    lambda x, h=hessian: sparse(h(x)),
                    equality=SparseConstraintBlock(
                        "equality",
                        1,
                        lambda x: (x[0] + x[1] - 1.0,),
                        lambda x: sparse(((1.0, 1.0),)),
                        linear=True,
                    ),
                )
                with self.subTest(start=start, c=c):
                    result = minimize_interior_point_sparse(problem, start)
                    self.check(result, c, "equality")

    def test_reported_residuals_are_those_of_the_original_problem(self) -> None:
        """``nlp_kkt_residual`` with the reported scale reproduces ``kkt``."""
        problem = self.problem(1e-12, "inequality")
        for solve in (minimize_sqp, minimize_interior_point):
            with self.subTest(solve=solve.__name__):
                result = solve(problem, (0.0, 0.0))
                assert result.kkt is not None
                again = nlp_kkt_residual(
                    replace(problem, objective_scale=result.objective_scale),
                    result.x,
                    result.equality_multipliers,
                    result.inequality_multipliers,
                    result.lower_multipliers,
                    result.upper_multipliers,
                    result.equality_scales,
                    result.inequality_scales,
                )
                self.assertLess(again.max_scaled, 1.1e-8)
                self.assertAlmostEqual(
                    again.stationarity, result.kkt.stationarity, delta=1e-26
                )
                self.assertLess(result.kkt.stationarity, 1e-19)

    def test_initial_multipliers_are_read_in_the_callers_unit(self) -> None:
        """A start at the solution with its multiplier needs no step."""
        c = 1e-12
        result = minimize_sqp(
            self.problem(c, "equality"), self.TARGET, equality_multipliers0=(3.2 * c,)
        )
        self.assertEqual(result.status, "converged")
        self.assertEqual(result.iterations, 0)


class CompositeAndManifoldTests(unittest.TestCase):
    """A nonsmooth term and a curved manifold in a small unit."""

    def test_lasso_of_two_variables(self) -> None:
        """``c (|x - b|^2 / 2 + |x|_1)``: the solution is ``b`` shrunk by one."""
        b = (3.0, -0.4)
        for c in (1e-10, 1.0):
            for solve in (ista, fista):
                with self.subTest(c=c, solve=solve.__name__):
                    result = solve(
                        lambda x, c=c: (
                            0.5
                            * c
                            * sum((u - v) ** 2 for u, v in zip(x, b, strict=True))
                        ),
                        lambda x, c=c: tuple(
                            c * (u - v) for u, v in zip(x, b, strict=True)
                        ),
                        lambda x, c=c: c * sum(map(abs, x)),
                        lambda v, t, c=c: soft_threshold(v, t * c),
                        (0.0, 0.0),
                    )
                    self.assertTrue(result.converged)
                    self.assertLess(math.dist(result.solution, (2.0, 0.0)), 1e-7)
                    # f = c (1 + 0.16) / 2 and |x|_1 = 2.
                    self.assertAlmostEqual(result.objective / c, 2.58, delta=1e-7)

    def test_a_start_at_the_solution_takes_no_iteration(self) -> None:
        """ISTA counts the accepted steps, and none is needed at the minimum."""
        run = ista(
            lambda x: (x[0] - 1.0) ** 2,
            lambda x: (2.0 * (x[0] - 1.0),),
            lambda x: 0.0,
            lambda v, t: v,
            (1.0,),
        )
        self.assertTrue(run.converged)
        self.assertEqual(run.iterations, 0)

    def test_a_given_first_step_is_never_exceeded(self) -> None:
        """The proximal map of a nonconvex penalty exists only below a limit."""
        for solver in (ista, fista):
            for c in (1.0, 0.1, 1e-3):
                steps: list[float] = []

                def prox(v: Point, t: float, used: list[float] = steps) -> Point:
                    used.append(t)
                    return v

                with self.subTest(solver=solver.__name__, c=c):
                    run = solver(
                        lambda x, c=c: c * (x[0] - 1.0) ** 2,
                        lambda x, c=c: (2.0 * c * (x[0] - 1.0),),
                        lambda x: 0.0,
                        prox,
                        (0.0,),
                        initial_step=0.4,
                        max_iterations=100_000,
                    )
                    self.assertTrue(run.converged)
                    self.assertAlmostEqual(run.solution[0], 1.0, delta=1e-5)
                    self.assertLessEqual(max(steps), 0.4)

    def test_a_fixed_lipschitz_constant_keeps_its_meaning(self) -> None:
        """``L = c`` of the caller's function is the step ``1 / c``."""
        c = 2.0**-30
        result = ista(
            lambda x: 0.5 * c * (x[0] - 3.0) ** 2,
            lambda x: (c * (x[0] - 3.0),),
            lambda x: 0.0,
            lambda v, t: v,
            (0.0,),
            lipschitz=c,
        )
        self.assertTrue(result.converged)
        self.assertEqual(result.solution, (3.0,))
        self.assertEqual(result.step_size, 2.0**30)

    def test_smallest_eigenvector_on_the_sphere(self) -> None:
        """``c x'Dx`` on the sphere: the minimiser is the first axis, value ``c``."""
        d = (1.0, 2.0, 5.0)
        for c in (1e-12, 1.0):
            with self.subTest(c=c):

                def f(x: Point, c: float = c) -> float:
                    return c * sum(a * v * v for a, v in zip(d, x, strict=True))

                def g(x: Point, c: float = c) -> tuple[float, ...]:
                    return tuple(2.0 * c * a * v for a, v in zip(d, x, strict=True))

                def h(x: Point, v: Point, c: float = c) -> tuple[float, ...]:
                    return tuple(2.0 * c * a * w for a, w in zip(d, v, strict=True))

                start = (0.6, 0.64, 0.48)
                for result in (
                    riemannian_lbfgs(Sphere(3), f, g, start),
                    riemannian_trust_region(Sphere(3), f, g, h, start),
                ):
                    self.assertTrue(result.converged)
                    self.assertAlmostEqual(abs(result.x[0]), 1.0, delta=1e-12)
                    self.assertAlmostEqual(result.value / c, 1.0, delta=1e-12)


class DifferenceStepTests(unittest.TestCase):
    """A difference step below the resolution of ``f`` proves nothing."""

    def test_a_start_with_a_slope_is_not_a_minimum(self) -> None:
        """``c (x - 1)^2`` from zero with steps far below one (ADR-0497, item 11)."""
        for c in (1e-20, 1.0, 1e20):
            for scale in (1e-12, 1e-30, 1e-200):
                with self.subTest(c=c, scale=scale):
                    result = minimize_bfgs(
                        lambda x, c=c: c * (x[0] - 1.0) ** 2,
                        (0.0,),
                        typical_scale=scale,
                    )
                    self.assertFalse(result.converged)
                    self.assertIn("typical_scale", result.message)

    def test_larger_steps_still_reach_the_minimum(self) -> None:
        """From ``typical_scale = 1e-10`` on the difference sees the slope."""
        for c in (1e-20, 1.0, 1e20):
            for scale in (1e-10, 1e-6, 1.0):
                with self.subTest(c=c, scale=scale):
                    result = minimize_bfgs(
                        lambda x, c=c: c * (x[0] - 1.0) ** 2,
                        (0.0,),
                        typical_scale=scale,
                    )
                    self.assertTrue(result.converged)
                    self.assertAlmostEqual(result.x[0], 1.0, delta=1e-7)

    def test_a_large_constant_is_still_accepted(self) -> None:
        """The error of a difference gradient grows with ``|f|``; that is normal."""
        for constant in (1e3, 1e6, 1e8):
            for start in ((0.0, 0.0), (1.0, -2.0)):
                with self.subTest(constant=constant, start=start):
                    result = minimize_bfgs(
                        lambda x, k=constant: (
                            k + (x[0] - 1.0) ** 2 + 3.0 * (x[1] + 2.0) ** 2
                        ),
                        start,
                    )
                    self.assertTrue(result.converged, result.message)
                    # An excess of a few ulp of the constant is not visible.
                    excess = (result.x[0] - 1.0) ** 2 + 3.0 * (result.x[1] + 2.0) ** 2
                    self.assertLess(excess, 1e4 * 2.0**-52 * constant)

    def test_a_kink_or_an_invalid_side_is_not_a_descent(self) -> None:
        """At the minimum of ``1000 + |x|`` and at a domain edge the point stays."""

        def edge(x: Point) -> float:
            if x[0] < 1.0:
                raise ValueError("outside")
            return 1e3 + x[0]

        for function, start in ((lambda x: 1e3 + abs(x[0]), 0.0), (edge, 1.0)):
            with self.subTest(start=start):
                self.assertEqual(minimize_bfgs(function, (start,)).x, (start,))


if __name__ == "__main__":
    unittest.main()
