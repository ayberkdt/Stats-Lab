"""The same problem in other units has the same solution.

An engineer gives metres, seconds, pascals or molar concentrations, not numbers near
one. Every test states a problem twice, once in convenient units and once with each
state, the time and the cost multiplied by powers of two between ``2^-40`` and
``2^40``. The change is exact in floating point, so that only the tolerances and
decisions inside a method can make the results differ.
"""

from __future__ import annotations

import math
import unittest

from uncertis.dynamics import (
    continue_equilibria,
    find_equilibrium,
    find_lyapunov_function,
    find_periodic_orbit,
    find_symmetric_orbit,
    fold_coefficient,
    hopf_coefficient,
    lyapunov_spectrum,
    orbit_from_hopf,
    parameterize_manifold,
    region_of_attraction,
)
from uncertis.dynamics.control import (
    ChanceConstraint,
    LinearStochasticSystem,
    OptimalControlProblem,
    optimize_trajectory,
    runge_kutta_step,
    solve_by_collocation,
    solve_continuous_riccati,
    solve_extremal,
    solve_hjb,
    steer_distribution,
)
from uncertis.dynamics.geometric import (
    HamiltonianSystem,
    VariationalIntegrator,
    birkhoff_normal_form,
    integrate_gauss,
)
from uncertis.dynamics.stochastic import (
    DiffusionGrid,
    DiffusionProcess,
    descend_free_energy,
)
from uncertis.numerics import admath
from uncertis.numerics.approximation import solve_boundary_value_problem
from uncertis.numerics.linalg import balance, eigen_nonsymmetric
from uncertis.numerics.ode.taylor_series import TaylorFlow
from uncertis.numerics.optimize.polynomial import (
    bound_probability,
    certify_nonnegative,
    minimize_polynomial,
)
from uncertis.numerics.verified import certify_minimum, find_all_zeros
from uncertis.stats.distributions import Normal, Uniform
from uncertis.uq.propagation import certify_probability

# Factors of three states, of the time and of the cost.
SYSTEMS = {
    "small": ((2.0**-40,) * 3, 1.0, 1.0),
    "large": ((2.0**40,) * 3, 1.0, 1.0),
    "slow": ((1.0,) * 3, 2.0**30, 1.0),
    "fast": ((1.0,) * 3, 2.0**-30, 1.0),
    "cheap": ((1.0,) * 3, 1.0, 2.0**-40),
    "dear": ((1.0,) * 3, 1.0, 2.0**40),
    "mixed": ((2.0**27, 2.0**10, 2.0**-20), 2.0**20, 2.0**-9),
}


def in_units(field, sizes, clock):
    """Return ``x' = f(x, p)`` for states and a time in other units."""

    def rates(x, *p):
        found = field([v / s for v, s in zip(x, sizes, strict=False)], *p)
        return [v * s / clock for v, s in zip(found, sizes, strict=False)]

    return rates


def lorenz(x, p):
    """Return the equations of Lorenz with a variable Rayleigh number."""
    return [
        10 * (x[1] - x[0]),
        x[0] * (p - x[2]) - x[1],
        x[0] * x[1] - 8 / 3 * x[2],
    ]


def slaved(x, p):
    """Return the oscillator of van der Pol with a third state that follows."""
    return [x[1], p[0] * (1 - x[0] * x[0]) * x[1] - x[0], -0.5 * x[2] + x[0] * x[1]]


def three_bodies(x):
    """Return the restricted problem of Earth, Moon and a small body."""
    m = 0.01215058560962404
    first = ((x[0] + m) ** 2 + x[1] ** 2 + x[2] ** 2) ** 1.5
    second = ((x[0] - 1 + m) ** 2 + x[1] ** 2 + x[2] ** 2) ** 1.5
    near, far = m / second, (1 - m) / first
    return [
        x[3],
        x[4],
        x[5],
        2 * x[4] + x[0] - far * (x[0] + m) - near * (x[0] - 1 + m),
        -2 * x[3] + x[1] - (far + near) * x[1],
        -(far + near) * x[2],
    ]


class UnitsTestCase(unittest.TestCase):
    """Compare numbers relative to their size."""

    def close(self, found, exact, tolerance: float = 1e-10) -> None:
        """Check numbers one by one, relative to the largest of them."""
        found, exact = list(found), list(exact)
        size = max(map(abs, exact))
        self.assertEqual(len(found), len(exact))
        for a, b in zip(found, exact, strict=True):
            self.assertLessEqual(abs(a - b), tolerance * size, (found, exact))

    def in_all_systems(self, solve, tolerance: float = 1e-10, names=None) -> None:
        """Compare ``solve(sizes, clock, cost)`` in all systems of units."""
        exact = solve((1.0,) * 3, 1.0, 1.0)
        for name in names or SYSTEMS:
            with self.subTest(units=name):
                self.close(solve(*SYSTEMS[name]), exact, tolerance)


class LinearAlgebraTests(UnitsTestCase):
    """Eigenvalues of matrices whose states have units."""

    def test_eigenvalues_and_vectors(self) -> None:
        """``D^-1 A D`` has the eigenvalues of ``A``."""
        a = [[1.0, 2.0, 0.5], [-3.0, 0.5, 1.0], [0.25, -1.0, -2.0]]
        sizes = (2.0**40, 2.0**-13, 2.0**-35)
        b = [
            [v * d / s for v, d in zip(row, sizes, strict=True)]
            for row, s in zip(a, sizes, strict=True)
        ]
        values, _ = eigen_nonsymmetric(a)
        found, vectors = eigen_nonsymmetric(b)
        self.close(found, values, 1e-14)
        for value, vector in zip(found, vectors, strict=True):
            # In the units of ``a`` the vector satisfies the equation again.
            w = [x * d for x, d in zip(vector, sizes, strict=True)]
            top = max(map(abs, w))
            for row, x in zip(a, w, strict=True):
                gap = sum(p * q for p, q in zip(row, w, strict=True)) - value * x
                self.assertLess(abs(gap), 1e-13 * top)

    def test_balancing_is_exact(self) -> None:
        """The product with powers of two can be undone without an error."""
        a = [[1.0, 3e9, 0.0], [7e-8, 0.1, 5e-3], [0.0, 2e4, -4.0]]
        balanced, sizes = balance(a)
        for i, row in enumerate(balanced):
            for j, v in enumerate(row):
                self.assertEqual(v * sizes[i] / sizes[j], a[i][j])
        for i in range(3):
            across = math.hypot(*balanced[i])
            down = math.hypot(*(row[i] for row in balanced))
            self.assertLess(max(across / down, down / across), 2.5)

    def test_values_without_a_common_range(self) -> None:
        """Entries whose product is one although each is near the end of floats."""
        values, _ = eigen_nonsymmetric([[0.0, 1e300], [1e-300, 0.0]])
        self.close(sorted(v.real for v in values), [-1.0, 1.0], 1e-14)

    def test_real_eigenvalues_are_real_numbers(self) -> None:
        """The complex iteration leaves no imaginary rounding errors."""
        a = [[2.0, 1.0, 0.3], [0.1, -1.0, 0.7], [0.4, 0.2, 0.5]]
        values, vectors = eigen_nonsymmetric(a)
        self.assertEqual([v.imag for v in values], [0.0] * 3)
        self.assertTrue(all(x.imag == 0.0 for v in vectors for x in v))
        (first, second), _ = eigen_nonsymmetric([[0.3, -2.0], [1.7, 0.1]])
        self.assertEqual(first, second.conjugate())
        self.assertLess(first.imag, 0.0)


class FlowTests(UnitsTestCase):
    """Differential equations and their orbits."""

    def test_small_fast_state_beside_a_large_slow_one(self) -> None:
        """The step follows every state, not only the largest one."""
        flow = TaylorFlow(
            lambda t, x: [x[1], -x[0], 60.0 * x[3], -60.0 * x[2]],
            4,
        )
        for derivative in (False, True):
            run = flow.integrate([1e8, 0.0, 1e-6, 0.0], 1.0, derivative=derivative)
            self.assertAlmostEqual(run.final[0] / 1e8, math.cos(1.0), delta=1e-14)
            self.assertAlmostEqual(run.final[2] / 1e-6, math.cos(60.0), delta=1e-13)

    def test_state_that_begins_at_zero(self) -> None:
        """A small state driven by the time is resolved from the first step."""
        flow = TaylorFlow(lambda t, x: [x[1], -x[0], 1e-9 * admath.cos(80.0 * t)], 3)
        run = flow.integrate([1e6, 0.0, 0.0], 1.0)
        exact = 1e-9 * math.sin(80.0) / 80.0
        self.assertAlmostEqual(run.final[2] / exact, 1.0, delta=1e-13)

    def test_ensembles_use_the_same_rule(self) -> None:
        """The steps on arrays agree with those of single solutions."""
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy is not installed")
        from uncertis.numerics import integrate_ensemble

        flow = TaylorFlow(lambda t, x: [x[1], -x[0], 60 * x[3], -60 * x[2]], 4)
        starts = [[1e8, 0.0, 1e-6, 0.0], [1.0, 0.0, 1.0, 0.0]]
        found = integrate_ensemble(flow, starts, 1.0)
        for start, final, steps in zip(starts, found.final, found.steps, strict=True):
            run = flow.integrate(start, 1.0)
            self.assertEqual(int(steps), run.step_count)
            self.assertAlmostEqual(final[2] / start[2], math.cos(60.0), delta=1e-13)

    def test_equilibrium(self) -> None:
        """The Newton iteration does not end early for tiny states."""

        def solve(sizes, clock, _):
            field = in_units(lorenz, sizes, clock)
            guess = [v * s for v, s in zip((9.0, 8.0, 26.0), sizes, strict=True)]
            found = find_equilibrium(field, guess, 28.0)
            return [v / s for v, s in zip(found.state, sizes, strict=True)]

        self.close(solve((1.0,) * 3, 1.0, 1.0), [math.sqrt(72), math.sqrt(72), 27])
        self.in_all_systems(solve, 1e-14)

    def test_bifurcations(self) -> None:
        """Place, kind, frequency and coefficient of a Hopf point."""

        def solve(sizes, clock, _):
            field = in_units(lorenz, sizes, clock)
            scale = [v * s for v, s in zip((8.0, 8.0, 20.0), sizes, strict=True)]
            branch = continue_equilibria(
                field, scale, 20.0, parameter_range=(15.0, 30.0), scale=[*scale, 20.0]
            )
            (hopf,) = branch.bifurcations
            self.assertEqual(hopf.kind, "hopf")
            return hopf.equilibrium.parameter, hopf.frequency * clock

        self.in_all_systems(solve, 1e-12)
        # The coefficient belongs to a vector of unit length in the given units.
        x = math.sqrt(8 / 3 * (470 / 19 - 1))
        exact = hopf_coefficient(lorenz, [x, x, 470 / 19 - 1], 470 / 19)[0]
        for name in ("small", "large", "slow", "fast"):
            sizes, clock, _ = SYSTEMS[name]
            state = [v * s for v, s in zip((x, x, 470 / 19 - 1), sizes, strict=True)]
            found = hopf_coefficient(in_units(lorenz, sizes, clock), state, 470 / 19)[0]
            self.close([found * sizes[0] ** 2], [exact], 1e-12)

    def test_fold(self) -> None:
        """``x' = p + x^2`` beside a fast stable state."""

        def field(x, p):
            return [p + x[0] * x[0] + x[0] * x[1], -5 * x[1] + x[0] * x[0]]

        exact = fold_coefficient(field, [0.0, 0.0], 0.0)
        self.assertAlmostEqual(abs(exact), 1.0, delta=1e-12)
        for name in ("small", "large"):
            sizes, clock, _ = SYSTEMS[name]
            scaled = in_units(field, sizes, clock)
            found = fold_coefficient(
                lambda x, p, scaled=scaled: scaled(x, p), [0.0, 0.0], 0.0
            )
            self.close([abs(found) * sizes[0]], [abs(exact)], 1e-12)

    def test_manifold(self) -> None:
        """The chart ends at the same point of the unstable manifold."""

        def solve(sizes, clock, _):
            field = in_units(lorenz, sizes, clock)
            chart = parameterize_manifold(
                lambda x: field(x, 28.0), [0.0] * 3, stable=False
            )
            return [v / s for v, s in zip(chart.point([1.0]), sizes, strict=True)]

        self.assertGreater(solve((1.0,) * 3, 1.0, 1.0)[0], 1.0)
        self.in_all_systems(solve, 1e-10)

    def test_manifold_of_an_odd_field(self) -> None:
        """Every second term of the series is zero, also the last one."""
        chart = parameterize_manifold(
            lambda x: [x[1], x[0] - x[0] ** 3], [0.0, 0.0], stable=False
        )
        self.assertLess(chart.defect([1.0]), 1e-11)
        # H = v^2/2 - x^2/2 + x^4/4 vanishes on the manifold.
        x, v = chart.point([1.0])
        self.assertGreater(x, 0.1)
        self.assertAlmostEqual(v * v / 2 - x * x / 2 + x**4 / 4, 0.0, delta=1e-13)

    def test_periodic_orbit(self) -> None:
        """Period and multipliers of a limit cycle."""

        def solve(sizes, clock, _):
            field = in_units(slaved, sizes, clock)
            flow = TaylorFlow(lambda t, x, p: field(x, p), 3, parameters=1)
            start = [2.0 * sizes[0], 0.0, 0.1 * sizes[2]]
            orbit = find_periodic_orbit(flow, start, 6.6 * clock, parameters=[1.0])
            return orbit.period / clock, *(v.real for v in orbit.multipliers)

        exact = solve((1.0,) * 3, 1.0, 1.0)
        self.assertAlmostEqual(exact[0], 6.6632868593231301, delta=1e-13)
        self.in_all_systems(solve, 1e-12)

    def test_orbit_from_a_hopf_point(self) -> None:
        """The first orbit after a bifurcation with a prescribed size."""

        def field(x, p):
            size = x[0] * x[0] + x[1] * x[1]
            return [p[0] * x[0] - x[1] - x[0] * size, x[0] + p[0] * x[1] - x[1] * size]

        for name in ("small", "large", "slow", "fast"):
            sizes, clock, _ = SYSTEMS[name]
            scaled = in_units(field, sizes, clock)
            branch = continue_equilibria(
                lambda x, p, scaled=scaled: scaled(x, [p]),
                [0.0, 0.0],
                -0.5,
                parameter_range=(-0.6, 0.6),
                scale=[*sizes[:2], 1.0],
            )
            flow = TaylorFlow(lambda t, x, p, f=scaled: f(x, p), 2, parameters=1)
            orbit = orbit_from_hopf(flow, branch.bifurcations[0], 0.1 * sizes[0])
            self.assertAlmostEqual(orbit.parameters[0], 0.01, delta=1e-12)
            self.close([orbit.period / clock], [2 * math.pi], 1e-12)

    def test_halo_orbit_in_metres_and_seconds(self) -> None:
        """A symmetric orbit of the three-body problem in SI units."""
        length, clock = 3.844e8, 375190.0
        sizes = [length] * 3 + [length / clock] * 3
        guess = [0.823385182067467, 0.0, -0.022277556273235, 0.0, 0.134184170262437, 0]
        signs = [1, -1, 1, -1, 1, -1]
        plain = TaylorFlow(lambda t, x: three_bodies(x), 6)
        exact = find_symmetric_orbit(plain, guess, 1.3728, signs, fixed=2)
        field = in_units(three_bodies, sizes, clock)
        flow = TaylorFlow(lambda t, x: field(x), 6)
        start = [v * s for v, s in zip(guess, sizes, strict=True)]
        found = find_symmetric_orbit(flow, start, 1.3728 * clock, signs, fixed=2)
        self.close([found.period / clock], [exact.period], 1e-12)
        self.close(found.stability_indices, exact.stability_indices, 1e-9)
        # The multipliers beside the largest one need a balanced matrix.
        largest = [max(map(abs, o.multipliers)) for o in (found, exact)]
        self.close(largest[:1], largest[1:], 1e-9)
        for v in found.multipliers[1:-1]:
            self.assertLess(abs(v), 1.0 + 1e-4)

    def test_exponents(self) -> None:
        """Estimates from a finite time do not depend on the units either."""

        def solve(sizes, clock, _):
            field = in_units(slaved, sizes, clock)
            flow = TaylorFlow(lambda t, x, p: field(x, p), 3, parameters=1)
            found = lyapunov_spectrum(
                flow,
                [2.0 * sizes[0], 0.0, 0.1 * sizes[2]],
                40.0 * clock,
                transient=40.0 * clock,
                parameters=[1.0],
            )
            return [v * clock for v in found.exponents]

        self.in_all_systems(solve, 5e-3)


class GeometricTests(UnitsTestCase):
    """Hamiltonian systems."""

    def test_normal_form(self) -> None:
        """Frequencies and the coefficients of the squares of the actions."""

        def solve(sizes, clock, _):
            size, energy = sizes[0], sizes[0] ** 2 / clock

            def hamiltonian(q, p):
                (a, b), (c, d) = ([v / size for v in w] for w in (q, p))
                return energy * (
                    0.5 * (c * c + a * a)
                    + 0.1 * a**3
                    + 0.07 * a**4
                    + 0.35 * d * d
                    + 0.8 * b * b
                    + 0.1 * a * a * b
                )

            form = birkhoff_normal_form(
                HamiltonianSystem(hamiltonian, 2), [0.0] * 4, degree=4
            )
            return [
                *(w * clock for w in form.frequencies),
                *(
                    form.coefficients[k] * clock * size**2
                    for k in ((2, 0), (1, 1), (0, 2))
                ),
            ]

        self.in_all_systems(solve, 1e-12, ("small", "large", "slow", "fast"))

    def test_a_point_without_equilibrium_is_refused(self) -> None:
        """Also if the slope is far below one, as for a molecule in SI units."""
        size = 1e-20
        system = HamiltonianSystem(
            lambda q, p: size * (0.5 * p[0] ** 2 + 0.5 * (q[0] - 1.0) ** 2), 1
        )
        with self.assertRaisesRegex(ValueError, "equilibrium"):
            birkhoff_normal_form(system, [0.5, 0.0])
        form = birkhoff_normal_form(system, [1.0, 0.0])
        self.close(form.frequencies, [size], 1e-14)

    def test_implicit_methods(self) -> None:
        """A pendulum by the method of Gauss and by a discrete action."""

        def gauss(sizes, clock, _):
            a, b = sizes[:2]
            _, states = integrate_gauss(
                lambda t, y: [y[1] / b * a / clock, -math.sin(y[0] / a) * b / clock],
                [a, 0.0],
                step=0.1 * clock,
                count=40,
            )
            return states[-1][0] / a, states[-1][1] / b

        def action(sizes, clock, _):
            size = sizes[0]
            method = VariationalIntegrator(
                lambda q, w: 0.5 * (w[0] * clock / size) ** 2 + admath.cos(q[0] / size),
                1,
                0.1 * clock,
            )
            return [method.integrate([size], [0.0], 40).positions[-1][0] / size]

        self.in_all_systems(gauss, 1e-13)
        self.in_all_systems(action, 1e-13)


class ControlTests(UnitsTestCase):
    """Optimal control of a pendulum."""

    @staticmethod
    def pendulum(sizes, clock, cost):
        """Return rate, running cost and size of the control."""
        push = sizes[2]
        rate = in_units(
            lambda x, u: [x[1], -admath.sin(x[0]) - 0.1 * x[1] + u], sizes[:2], clock
        )

        def running(t, x, u):
            return (0.1 * (x[0] / sizes[0]) ** 2 + (u[0] / push) ** 2) * cost / clock

        return lambda t, x, u: rate(x, u[0] / push), running, push

    def test_dynamic_programming(self) -> None:
        """The first guess is not taken for the solution of a cheap problem."""

        def solve(sizes, clock, cost):
            rate, running, push = self.pendulum(sizes, clock, cost)
            found = optimize_trajectory(
                runge_kutta_step(rate, 0.05 * clock),
                lambda k, x, u: 0.05 * clock * running(0.0, x, u),
                lambda x: 10 * cost * ((x[0] / sizes[0]) ** 2 + (x[1] / sizes[1]) ** 2),
                [sizes[0], 0.0],
                [[0.0]] * 60,
                control_limits=[(-0.8 * push, 0.8 * push)],
            )
            self.assertTrue(found.converged)
            self.assertGreater(found.iterations, 2)
            return [found.cost / cost, found.controls[0][0] / push]

        self.in_all_systems(solve, 1e-11)

    def test_collocation_and_extremal(self) -> None:
        """The direct method gives the same digits, the indirect one too."""

        def solve(sizes, clock, cost):
            rate, running, push = self.pendulum(sizes, clock, cost)
            problem = OptimalControlProblem(
                dynamics=rate,
                initial=[sizes[0], 0.0],
                controls=1,
                duration=3.0 * clock,
                running_cost=running,
                terminal_constraint=lambda t, x: [x[0], x[1]],
                control_bounds=[(-0.8 * push, 0.8 * push)],
            )
            direct = solve_by_collocation(
                problem, lambda q: ([sizes[0] * (1 - q), 0.0], [0.0]), intervals=10
            )
            self.assertTrue(direct.converged)
            exact = solve_extremal(problem, direct)
            self.assertLess(abs(direct.cost / exact.cost - 1.0), 1e-5)
            return [
                direct.cost / cost,
                exact.cost / cost,
                direct.state(1.3 * clock)[1] / sizes[1],
                direct.control(0.7 * clock)[0] / push,
                direct.costates[3][0] * sizes[0] / cost,
                exact.initial_costate[1] * sizes[1] / cost,
                exact.control(2.1 * clock)[0] / push,
            ]

        exact = solve((1.0,) * 3, 1.0, 1.0)
        for name, units in SYSTEMS.items():
            with self.subTest(units=name):
                # The problem is reduced to the same one, digit by digit.
                self.assertEqual(solve(*units), exact)

    def test_steering(self) -> None:
        """A plan for a noisy system, and the refusal of one that cannot be met."""

        def solve(sizes, clock, cost, limit=0.75):
            a, b, push = sizes
            stages, h = 8, 0.2
            system = LinearStochasticSystem(
                transitions=[[[1.0, h * a / b], [0.0, 1.0]]] * stages,
                controls=[[[0.0], [h * b / push]]] * stages,
                noises=[[[0.01 * a, 0.0], [0.0, 0.02 * b]]] * stages,
                mean=[a, 0.0],
                covariance=[[0.01 * a * a, 0.0], [0.0, 0.01 * b * b]],
            )
            plan = steer_distribution(
                system,
                [[cost / a**2, 0.0], [0.0, 0.1 * cost / b**2]],
                [[cost / push**2]],
                constraints=[
                    ChanceConstraint(k, [0.0, -1.0], limit * b)
                    for k in range(1, stages + 1)
                ],
                terminal_mean=[0.3 * a, 0.0],
                terminal_spread=[([1.0, 0.0], 0.05 * a)],
            )
            self.assertLessEqual(plan.joint_risk, 0.05 * (1 + 1e-5))
            return [
                plan.cost / cost,
                plan.controls[0][0] / push,
                plan.covariances[-1][0][0] / a**2,
                plan.feedback[2][0][1] * b / push,
            ]

        self.in_all_systems(solve, 1e-9)
        for name, units in {"unit": ((1.0,) * 3, 1.0, 1.0), **SYSTEMS}.items():
            with self.subTest(units=name), self.assertRaisesRegex(ValueError, "policy"):
                solve(*units, limit=0.5)

    def test_regulator_and_feedback(self) -> None:
        """The equation of Riccati and dynamic programming on a grid."""

        def riccati(sizes, clock, cost):
            a, b, push = sizes
            found = solve_continuous_riccati(
                [[0.0, a / b / clock], [-b / a / clock, -0.1 / clock]],
                [[0.0], [b / push / clock]],
                [[cost / clock / a**2, 0.0], [0.0, 0.1 * cost / clock / b**2]],
                [[cost / clock / push**2]],
            )
            p = found.cost
            return (
                p[0][0] * a * a / cost,
                p[0][1] * a * b / cost,
                p[1][1] * b * b / cost,
            )

        def grid(sizes, clock, cost):
            rate, running, push = self.pendulum(sizes, clock, cost)
            law = solve_hjb(
                lambda x, u: rate(0.0, x, u),
                lambda x, u: running(0.0, x, u),
                [[0.25 * k * push] for k in range(-4, 5)],
                [(-2 * s, 2 * s, 11) for s in sizes[:2]],
                noise=lambda x: [0.0, 0.3 * sizes[1] / math.sqrt(clock)],
                discount=0.1 / clock,
            )
            return [law.value([sizes[0], 0.0]) / cost]

        self.in_all_systems(riccati, 1e-13)
        self.in_all_systems(grid, 1e-12)


class ProbabilityTests(UnitsTestCase):
    """Diffusions and distributions."""

    def test_diffusion_on_a_grid(self) -> None:
        """Equilibrium, slowest rate and mean time of an escape."""

        def solve(sizes, clock, _):
            size = sizes[0]
            process = DiffusionProcess(
                lambda t, x: [size / clock * (x[0] / size - (x[0] / size) ** 3)],
                lambda t, x: [[0.5 * size / math.sqrt(clock)]],
                1,
            )
            grid = DiffusionGrid(process, [(-2 * size, 2 * size, 60)])
            times = grid.mean_exit_time(lambda x: x[0] > size)
            return (
                grid.stationary()[14] * size,
                grid.relaxation_rate() * clock,
                times[9] / clock,
            )

        self.in_all_systems(solve, 1e-10, ("small", "large", "slow", "fast"))

    def test_descent_of_the_free_energy(self) -> None:
        """Quantiles of a density in a potential well."""

        def solve(sizes, clock, _):
            size = sizes[0]
            flow = descend_free_energy(
                [size * (0.1 * k - 1.0) for k in range(21)],
                0.5 * clock,
                steps=5,
                potential=lambda x: 0.5 * x**2 / clock,
                diffusion=0.3 * size**2 / clock,
            )
            return [v / size for v in flow.positions[-1]]

        self.in_all_systems(solve, 1e-10, ("small", "large", "slow", "fast"))

    def test_certified_probability(self) -> None:
        """The boxes are the same in all units."""

        def solve(sizes, clock, _):
            a, b = sizes[:2]
            found = certify_probability(
                lambda x: clock * x[0] / a * admath.exp(0.3 * x[1] / b),
                [Normal(a, 0.2 * a), Uniform(0.5 * b, 1.5 * b)],
                1.5 * clock,
            )
            return found.lower, found.upper, found.boxes

        self.in_all_systems(solve, 1e-14)


class OptimizationTests(UnitsTestCase):
    """Polynomials, Lyapunov functions, zeros and minima."""

    def test_global_minimum(self) -> None:
        """The sizes of the variables are read from the coefficients."""

        def solve(sizes, _, cost):
            def quartic(x):
                a, b = (v / s for v, s in zip(x, sizes, strict=False))
                return cost * (a**4 + b**4 - 3 * a**2 - 2 * a * b + 0.3 * a)

            found = minimize_polynomial(quartic, 2)
            self.assertTrue(found.certificate.verify())
            self.assertLessEqual(found.lower_bound, found.upper_bound)
            self.assertLess(found.gap, 1e-5 * cost)
            (point,) = found.minimizers
            return [
                found.upper_bound / cost,
                *(v / s for v, s in zip(point, sizes, strict=False)),
            ]

        self.in_all_systems(solve, 1e-7)

    def test_minimum_on_a_set(self) -> None:
        """A disc and a half plane."""

        def solve(sizes, _, cost):
            a, b = sizes[:2]
            found = minimize_polynomial(
                lambda x: cost * (x[0] / a * (x[1] / b) + 0.2 * x[0] / a),
                2,
                inequalities=[
                    lambda x: 1 - (x[0] / a) ** 2 - (x[1] / b) ** 2,
                    lambda x: x[0] + 0.5 * a,
                ],
            )
            self.assertTrue(found.certificate.verify())
            return found.lower_bound / cost, found.upper_bound / cost

        self.in_all_systems(solve, 1e-6)

    def test_tiny_coefficients_do_not_matter(self) -> None:
        """A rounding error in a coefficient does not change the scaling."""
        found = minimize_polynomial(
            lambda x: x[0] ** 4 - 3 * x[0] ** 2 + 1e-17 * x[0] + 1e-19 * x[0] ** 3, 1
        )
        self.assertAlmostEqual(found.lower_bound, -2.25, delta=1e-6)
        self.assertAlmostEqual(found.upper_bound, -2.25, delta=1e-6)

    def test_bounds_from_moments(self) -> None:
        """Two standard deviations with the moments of a normal law."""

        def solve(sizes, _, __):
            s = sizes[0]
            moments = {(1,): 0.0, (2,): s**2, (3,): 0.0, (4,): 3 * s**4}
            return [bound_probability(moments, [lambda x: x[0] - 2 * s]).value]

        self.in_all_systems(solve, 1e-9, ("small", "large"))

    def test_certificate_in_extreme_units(self) -> None:
        """The proof is exact for the polynomial of the user."""
        for s in (2.0**-60, 1.0, 2.0**60):
            proof = certify_nonnegative(
                lambda x, s=s: (x[0] / s) ** 4 - 2 * x[0] / s * x[1] + x[1] ** 2 + 0.3,
                2,
                bound=0.04,
            )
            self.assertTrue(proof.verify())

    def test_stability(self) -> None:
        """Region of attraction and a global Lyapunov function."""

        def backwards(x):
            return [-x[1], x[0] - x[1] + x[0] ** 2 * x[1]]

        def damped(x):
            return [-x[0] + x[1], -x[0] - x[1] - x[1] ** 3]

        def solve(sizes, clock, _):
            region = region_of_attraction(in_units(backwards, sizes, clock), 2)
            self.assertTrue(region.verify())
            edge = 0.0
            for k in range(40):
                # Distance to the boundary of the region along the first state.
                step = 2.0 ** (1 - k)
                if region.contains([(edge + step) * sizes[0], 0.0]):
                    edge += step
            proof = find_lyapunov_function(in_units(damped, sizes, clock), 2)
            self.assertTrue(proof.verify() and proof.is_global)
            return [edge]

        self.in_all_systems(solve, 1e-9, ("small", "large", "slow", "fast"))
        # With units that differ from state to state the balanced form is used.
        self.in_all_systems(solve, 0.3, ("mixed",))

    def test_verified_searches(self) -> None:
        """All zeros of a system, and a global minimum."""

        def solve(sizes, clock, _):
            a, b = sizes[:2]
            box = [(-3 * a, 3 * a), (-3 * b, 3 * b)]
            zeros = find_all_zeros(
                lambda x: (
                    clock * ((x[0] / a) ** 2 + (x[1] / b) ** 2 - 2),
                    x[0] / a - (x[1] / b) ** 3,
                ),
                box,
            )
            self.assertTrue(zeros.complete)
            least = certify_minimum(
                lambda x: (
                    (x[0] / a) ** 2 + (x[1] / b - 1) ** 2 + admath.sin(3 * x[0] / a)
                ),
                box,
            )
            return [z.midpoint[0] / a for z in zeros.zeros] + [least.lower, least.upper]

        self.in_all_systems(solve, 1e-7)


class BoundaryValueTests(UnitsTestCase):
    """Boundary value problems."""

    def test_nonlinear_problem(self) -> None:
        """A small solution is not taken for zero."""

        def solve(sizes, clock, _):
            a, b = sizes[:2]
            field = in_units(
                lambda y: [y[1], admath.sin(y[0]) + 0.3 * y[1]], (a, b), clock
            )
            found = solve_boundary_value_problem(
                lambda x, y: field(y),
                lambda u, v: [u[0] - a, v[0] + 0.5 * a],
                0.0,
                2.0 * clock,
                [0.0, 0.0],
            )
            self.assertLess(found.residual, 1e-12)
            y = found(0.9 * clock)
            return y[0] / a, y[1] / b

        self.in_all_systems(solve, 1e-12)

    def test_state_that_stays_zero(self) -> None:
        """A state with the solution zero, from a guess that is not zero."""
        found = solve_boundary_value_problem(
            lambda x, y: [y[1], -y[0], -y[2] + 0.1 * y[2] * y[0]],
            lambda u, v: [u[0] - 1.0, v[0], u[2]],
            0.0,
            1.0,
            [1.0, 1.0, 1.0],
        )
        self.assertLess(abs(found(0.5)[2]), 1e-14)
        exact = math.sin(0.5) / math.sin(1.0)
        self.assertAlmostEqual(found(0.5)[0], exact, delta=1e-13)


if __name__ == "__main__":
    unittest.main()
