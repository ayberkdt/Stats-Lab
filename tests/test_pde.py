"""Finite elements with goal-oriented adaptivity against known solutions."""

from __future__ import annotations

import math
import random
import unittest

from uncertis.numerics import admath
from uncertis.numerics.pde import (
    Goal,
    SimplexMesh,
    WeakForm,
    evaluate_goal,
    interval_mesh,
    rectangle_mesh,
    solve_for_goal,
    solve_weak_form,
)
from uncertis.numerics.pde.mesh import facets_of

SIDES = ("left", "right", "bottom", "top")


def area(mesh: SimplexMesh) -> float:
    """Return the total size of a mesh."""
    return math.fsum(mesh.measure(i) for i in range(len(mesh.cells)))


def quality(mesh: SimplexMesh) -> float:
    """Return the worst ratio of area and squared sides, one for equal sides."""
    worst = 1.0
    for index, (a, b, c) in enumerate(mesh.cells):
        sides = math.fsum(
            math.dist(mesh.points[i], mesh.points[j]) ** 2
            for i, j in ((a, b), (b, c), (a, c))
        )
        worst = min(worst, 4.0 * math.sqrt(3.0) * mesh.measure(index) / sides)
    return worst


def step_domain(cells: int = 4) -> SimplexMesh:
    """Return a square without its lower right quarter."""
    square = rectangle_mesh((-1.0, -1.0), (1.0, 1.0), (cells, cells))
    return square.without(lambda x: x[0] > 0.0 and x[1] < 0.0)


class MeshTests(unittest.TestCase):
    """Regular meshes, cut parts and refinement."""

    def test_refinement_keeps_the_mesh_sound(self) -> None:
        """Area, angles and the absence of hanging points survive refinement."""
        draw = random.Random(1)
        mesh = step_domain()
        self.assertAlmostEqual(area(mesh), 3.0, places=12)
        self.assertEqual(set(mesh.labels.values()), {*SIDES, "cut"})
        for _ in range(9):
            marked = [
                i
                for i in range(len(mesh.cells))
                if math.hypot(*mesh.center(i)) < 0.5 and draw.random() < 0.7
            ]
            mesh = mesh.refined(marked)
        self.assertGreater(len(mesh.cells), 1000)
        self.assertAlmostEqual(area(mesh), 3.0, places=12)
        self.assertGreater(quality(mesh), 0.85)
        edges = {f for cell in mesh.cells for f in facets_of(cell)}
        # A hanging point would break the formula of Euler for a simple domain.
        self.assertEqual(len(mesh.points) - len(edges) + len(mesh.cells), 1)
        self.assertEqual(set(mesh.labels.values()), {*SIDES, "cut"})

    def test_new_points_know_their_edge(self) -> None:
        """Every new point is the middle of the edge that it has cut."""
        mesh = step_domain().refined([0, 3, 7])
        first = len(mesh.points) - len(mesh.parents)
        for x, (a, b) in zip(mesh.points[first:], mesh.parents, strict=True):
            for k in range(2):
                middle = 0.5 * (mesh.points[a][k] + mesh.points[b][k])
                self.assertAlmostEqual(x[k], middle, places=14)

    def test_curved_boundary(self) -> None:
        """Points of later refinements lie on the circle."""

        def circle(radius: float):
            """Return the projection on a circle."""
            return lambda x: [radius * v / math.hypot(*x) for v in x]

        ring = rectangle_mesh((1.0, 0.0), (2.0, math.pi / 2.0), (2, 3)).mapped(
            lambda x: (x[0] * math.cos(x[1]), x[0] * math.sin(x[1])),
            curves={"left": circle(1.0), "right": circle(2.0)},
        )
        errors = []
        for _ in range(3):
            errors.append(0.75 * math.pi - area(ring))
            ring = ring.refined()
        self.assertGreater(errors[0] / errors[1], 3.8)
        self.assertGreater(errors[1] / errors[2], 3.8)
        for facet, name in ring.labels.items():
            if name == "right":
                for k in facet:
                    self.assertAlmostEqual(math.hypot(*ring.points[k]), 2.0, places=12)

    def test_intervals(self) -> None:
        """Intervals are halved and keep their ends."""
        mesh = interval_mesh(0.0, 2.0, 4).refined([0]).refined()
        self.assertEqual(len(mesh.cells), 10)
        self.assertAlmostEqual(area(mesh), 2.0, places=14)
        self.assertEqual(set(mesh.labels.values()), {"left", "right"})

    def test_errors(self) -> None:
        """Flat cells, wrong shapes and empty domains are refused."""
        with self.assertRaisesRegex(ValueError, "flat"):
            SimplexMesh([(0, 0), (1, 1), (2, 2)], [(0, 1, 2)])
        with self.assertRaisesRegex(ValueError, "triangles"):
            SimplexMesh([(0, 0), (1, 1)], [(0, 1)])
        with self.assertRaisesRegex(ValueError, "more than two"):
            SimplexMesh(
                [(0, 0), (1, 0), (0, 1), (0, -1), (1, 1)],
                [(0, 1, 2), (0, 1, 3), (0, 1, 4)],
            )
        with self.assertRaisesRegex(ValueError, "empty"):
            rectangle_mesh((0.0, 0.0), (0.0, 1.0), (1, 1))
        with self.assertRaisesRegex(ValueError, "points and cells"):
            interval_mesh(0.0, 1.0, 2).without(lambda x: True)


class SolutionTests(unittest.TestCase):
    """Solutions on given meshes."""

    def test_orders_of_convergence(self) -> None:
        """Linear elements have the order two and quadratic ones at least three."""
        size = math.pi
        form = WeakForm(
            lambda x, u, g: g,
            lambda x, u, g: (
                2.0 * size**2 * admath.sin(size * x[0]) * admath.sin(size * x[1])
            ),
            fixed=dict.fromkeys(SIDES, 0.0),
        )
        for degree, order in ((1, 1.9), (2, 2.9)):
            errors = []
            for n in (6, 12):
                mesh = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (n, n))
                found = solve_weak_form(form, mesh, degree=degree)
                self.assertEqual(found.iterations, 1)
                errors.append(
                    max(
                        abs(v - math.sin(size * x[0]) * math.sin(size * x[1]))
                        for v, x in zip(found.values, found.nodes, strict=True)
                    )
                )
            self.assertGreater(math.log2(errors[0] / errors[1]), order)

    def test_quadratic_solution_is_exact(self) -> None:
        """Quadratic elements reproduce a quadratic function with convection."""
        # u = x^2 - x y + 2 y with F = (1 + y) grad u and a velocity (1, -2).
        exact = lambda x: x[0] ** 2 - x[0] * x[1] + 2.0 * x[1]  # noqa: E731
        form = WeakForm(
            lambda x, u, g: [(1.0 + x[1]) * g[0], (1.0 + x[1]) * g[1]],
            lambda x, u, g: (
                -2.0 * (1.0 + x[1])
                - (2.0 - x[0])
                - (g[0] - 2.0 * g[1])
                + (2.0 * x[0] - x[1])
                - 2.0 * (2.0 - x[0])
            ),
            fixed={"left": exact, "bottom": exact},
            boundary={
                "right": lambda x, u: (
                    (1.0 + x[1]) * (2.0 - x[1]) + 5.0 * (exact(x) - u)
                ),
                "top": lambda x, u: 2.0 * (2.0 - x[0]),
            },
        )
        mesh = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (3, 2))
        found = solve_weak_form(form, mesh, degree=2)
        for v, x in zip(found.values, found.nodes, strict=True):
            self.assertAlmostEqual(v, exact(x), delta=1e-12)
        self.assertAlmostEqual(found((0.31, 0.77))[0], exact((0.31, 0.77)), delta=1e-12)
        with self.assertRaisesRegex(ValueError, "outside"):
            found((1.5, 0.5))

    def test_nonlinear_equation_in_one_dimension(self) -> None:
        """The problem of Bratu has its known value in the middle."""
        form = WeakForm(
            lambda x, u, g: g,
            lambda x, u, g: admath.exp(u),
            fixed={"left": 0.0, "right": 0.0},
        )
        found = solve_weak_form(form, interval_mesh(0.0, 1.0, 16), degree=2)
        self.assertAlmostEqual(found((0.5,))[0], 0.140539214400472, delta=1e-8)
        self.assertGreater(found.iterations, 1)

    def test_thick_ring_under_pressure(self) -> None:
        """Plane elasticity with two unknown functions agrees with Lame."""
        young, ratio = 1.0, 0.3
        lame = young * ratio / ((1.0 + ratio) * (1.0 - 2.0 * ratio))
        shear = young / (2.0 * (1.0 + ratio))

        def stress(x, u, g):
            """Return the stresses for plane strain."""
            volume = lame * (g[0][0] + g[1][1])
            slip = shear * (g[0][1] + g[1][0])
            return [
                [volume + 2.0 * shear * g[0][0], slip],
                [slip, volume + 2.0 * shear * g[1][1]],
            ]

        def pressure(x, u):
            """Return a unit pressure on the inner circle."""
            size = admath.sqrt(x[0] ** 2 + x[1] ** 2)
            return [x[0] / size, x[1] / size]

        ring = rectangle_mesh((1.0, 0.0), (2.0, math.pi / 2.0), (3, 4)).mapped(
            lambda x: (x[0] * math.cos(x[1]), x[0] * math.sin(x[1])),
            curves={
                "left": lambda x: [v / math.hypot(*x) for v in x],
                "right": lambda x: [2.0 * v / math.hypot(*x) for v in x],
            },
        )
        form = WeakForm(
            stress,
            states=2,
            fixed={"bottom": [None, 0.0], "top": [0.0, None]},
            boundary={"left": pressure},
        )
        exact = (1.0 + ratio) / young / 3.0 * ((1.0 - 2.0 * ratio) * 1.5 + 4.0 / 1.5)
        errors = []
        for _ in range(2):
            found = solve_weak_form(form, ring, degree=2)
            errors.append(abs(found((1.5, 0.0))[0] - exact) / exact)
            self.assertAlmostEqual(found((0.0, 1.5))[0], 0.0, places=12)
            ring = ring.refined()
        self.assertLess(errors[1], 0.005)
        self.assertGreater(errors[0] / errors[1], 3.5)

    def test_errors(self) -> None:
        """Wrong names, counts and singular problems are refused."""
        mesh = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (2, 2))
        with self.assertRaisesRegex(ValueError, "'wall'"):
            solve_weak_form(WeakForm(lambda x, u, g: g, fixed={"wall": 0.0}), mesh)
        with self.assertRaisesRegex(ArithmeticError, "singular"):
            solve_weak_form(WeakForm(lambda x, u, g: g, lambda x, u, g: 1.0), mesh)
        with self.assertRaisesRegex(ValueError, "2 values"):
            solve_weak_form(WeakForm(lambda x, u, g: [g[0]], fixed={"left": 0.0}), mesh)
        with self.assertRaisesRegex(ValueError, "1 parameters"):
            solve_weak_form(
                WeakForm(lambda x, u, g, p: g, fixed={"left": 0.0}, parameters=1), mesh
            )
        with self.assertRaisesRegex(ValueError, "degree"):
            solve_weak_form(
                WeakForm(lambda x, u, g: g, fixed={"left": 0.0}), mesh, degree=3
            )


class GoalTests(unittest.TestCase):
    """One number with its error and its derivatives."""

    def test_domain_with_a_reentrant_corner(self) -> None:
        """The estimate is right within a few per cent where the solution is rough."""
        form = WeakForm(
            lambda x, u, g: g,
            lambda x, u, g: 1.0,
            fixed=dict.fromkeys((*SIDES, "cut"), 0.0),
        )
        found = solve_for_goal(
            form, step_domain(), Goal(volume=lambda x, u, g: u), 1.5e-3
        )
        exact = 0.2140758026
        self.assertTrue(found.converged)
        last = found.history[-1]
        self.assertAlmostEqual(last.estimate / (exact - last.value), 1.0, delta=0.03)
        self.assertLess(abs(found.value - exact), 0.05 * found.error)
        # The corner gets smaller cells than the smooth part.
        mesh = found.solution.mesh
        near = min(
            mesh.measure(i)
            for i in range(len(mesh.cells))
            if math.hypot(*mesh.center(i)) < 0.2
        )
        far = max(mesh.measure(i) for i in range(len(mesh.cells)))
        self.assertGreater(far / near, 8.0)

    def test_fixed_values_that_the_mesh_cannot_hold(self) -> None:
        """The error of curved fixed values is part of the estimate."""
        # u = exp(x) cos(y) is harmonic.
        exact = lambda x: admath.exp(x[0]) * admath.cos(x[1])  # noqa: E731
        form = WeakForm(lambda x, u, g: g, fixed=dict.fromkeys(SIDES, exact))
        mesh = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (4, 4))
        found = solve_for_goal(form, mesh, Goal(volume=lambda x, u, g: u), 1e9)
        true = (math.e - 1.0) * math.sin(1.0)
        step = found.history[0]
        self.assertAlmostEqual(step.estimate / (true - step.value), 1.0, delta=0.05)

    def test_flow_through_the_boundary(self) -> None:
        """The heat flow through a wall of variable conductivity is a logarithm."""
        form = WeakForm(
            lambda x, u, g: [(1.0 + x[0]) * g[0], (1.0 + x[0]) * g[1]],
            fixed={"left": 1.0, "right": 0.0},
        )
        mesh = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (4, 4))
        flow = 1.0 / math.log(2.0)
        found = solve_for_goal(form, mesh, Goal(through={"left": 1.0}), 1e-3)
        self.assertAlmostEqual(found.value, flow, delta=2e-6)
        other = evaluate_goal(found.solution, form, Goal(through={"right": 1.0}))
        same = evaluate_goal(found.solution, form, Goal(through={"left": 1.0}))
        # What enters on one side leaves on the other, exactly.
        self.assertAlmostEqual(same + other, 0.0, delta=1e-12)

    def test_flow_through_a_side_that_meets_other_fixed_sides(self) -> None:
        """At a corner the flow through the neighbour does not count.

        ``u = p sin(y) exp(x) + x`` with the conductivity ``1 + q x``. The second
        function is ``u`` with other conditions: it is free at the top.
        """

        def exact(x, p):
            return p[0] * admath.exp(x[0]) * admath.sin(x[1]) + x[0]

        def both(x, p):
            return [exact(x, p), exact(x, p)]

        form = WeakForm(
            lambda x, u, g, p: [[(1.0 + p[1] * x[0]) * v for v in line] for line in g],
            lambda x, u, g, p: [
                -p[1] * (p[0] * admath.exp(x[0]) * admath.sin(x[1]) + 1.0)
            ]
            * 2,
            fixed={
                "left": both,
                "right": both,
                "bottom": both,
                "top": lambda x, p: [exact(x, p), None],
            },
            boundary={
                "top": lambda x, u, p: [
                    0.0,
                    (1.0 + p[1] * x[0]) * p[0] * admath.exp(x[0]) * admath.cos(x[1]),
                ]
            },
            states=2,
            parameters=2,
        )
        mesh = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (4, 4))
        point = [2.0, 0.5]
        left = -(point[0] * (1.0 - math.cos(1.0)) + 1.0)
        bottom = -point[0] * (math.e - 1.0 + point[1])
        for factors, value in (
            ({"left": [1.0, 0.0]}, left),
            ({"left": [0.0, 1.0]}, left),
            ({"left": [1.0, 0.5], "bottom": [-2.0, 0.0]}, 1.5 * left - 2.0 * bottom),
        ):
            goal = Goal(through=factors)
            found = solve_for_goal(
                form, mesh, goal, 1e-9, parameters=point, max_unknowns=500
            )
            step = found.history[-1]
            with self.subTest(factors=factors):
                self.assertAlmostEqual(
                    step.estimate / (value - step.value), 1.0, delta=0.03
                )
                self.assertAlmostEqual(found.value, value, delta=2e-5)
                rough = solve_for_goal(form, mesh, goal, 1e9, parameters=point)
                for k, slope in enumerate(rough.gradient):
                    ends = []
                    for move in (1e-5, -1e-5):
                        other = list(point)
                        other[k] += move
                        result = solve_for_goal(form, mesh, goal, 1e9, parameters=other)
                        ends.append(result.history[0].value)
                    change = (ends[0] - ends[1]) / 2e-5
                    self.assertAlmostEqual(slope, change, delta=1e-8)
        with self.assertRaisesRegex(ValueError, "prescribes"):
            solve_for_goal(
                form, mesh, Goal(through={"top": [1.0, 1.0]}), 1.0, parameters=point
            )

    def test_derivatives_by_all_parameters(self) -> None:
        """One adjoint solution gives the same as differences of whole solutions."""
        form = WeakForm(
            lambda x, u, g, p: [(p[0] + p[1] * u * u) * v for v in g],
            lambda x, u, g, p: p[2] * x[1] - 0.3 * g[0] * p[1],
            fixed={"left": lambda x, p: p[3] * (1.0 + x[1])},
            boundary={"right": lambda x, u, p: p[4] * (p[5] - u)},
            parameters=6,
        )
        mesh = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (3, 3))
        point = [1.0, 0.5, 2.0, 1.0, 3.0, 0.2]
        for goal in (
            Goal(volume=lambda x, u, g, p: u * p[0] + g[1] ** 2),
            Goal(boundary={"right": lambda x, u, p: p[4] * (u - p[5])}),
            Goal(through={"left": 2.0}),
        ):
            found = solve_for_goal(form, mesh, goal, 1e9, parameters=point)
            for k, slope in enumerate(found.gradient):
                ends = []
                for move in (1e-5, -1e-5):
                    other = list(point)
                    other[k] += move
                    result = solve_for_goal(form, mesh, goal, 1e9, parameters=other)
                    ends.append(result.history[0].value)
                self.assertAlmostEqual(slope, (ends[0] - ends[1]) / 2e-5, delta=1e-8)

    def test_nonlinear_goal_of_a_nonlinear_equation(self) -> None:
        """The estimate also holds after linearization."""
        # u solves (1 + u) u' = c with u(0) = 0, u(1) = 1: u + u^2/2 = 1.5 x.
        form = WeakForm(
            lambda x, u, g: [(1.0 + u) * g[0]], fixed={"left": 0.0, "right": 1.0}
        )
        goal = Goal(volume=lambda x, u, g: u * u)
        found = solve_for_goal(form, interval_mesh(0.0, 1.0, 4), goal, 1e-4)
        n = 20000
        exact = math.fsum(
            (math.sqrt(1.0 + 3.0 * (k + 0.5) / n) - 1.0) ** 2 for k in range(n)
        )
        self.assertTrue(found.converged)
        self.assertAlmostEqual(found.value, exact / n, delta=1e-6)

    def test_errors(self) -> None:
        """Empty goals and unknown names are refused."""
        form = WeakForm(lambda x, u, g: g, fixed={"left": 0.0})
        mesh = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (2, 2))
        with self.assertRaisesRegex(ValueError, "empty"):
            solve_for_goal(form, mesh, Goal(), 1e-3)
        with self.assertRaisesRegex(ValueError, "'roof'"):
            solve_for_goal(form, mesh, Goal(through={"roof": 1.0}), 1e-3)
        with self.assertRaisesRegex(ValueError, "fraction"):
            solve_for_goal(form, mesh, Goal(through={"left": 1.0}), 1e-3, fraction=0.0)
        with self.assertRaisesRegex(ValueError, "one factor"):
            solve_for_goal(form, mesh, Goal(through={"left": [1.0, 2.0]}), 1e-3)


if __name__ == "__main__":
    unittest.main()
