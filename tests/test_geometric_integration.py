"""Structure-preserving integrators against exact laws and known expansions."""

from __future__ import annotations

import math
import unittest

from uncertis.dynamics.geometric import (
    SYMPLECTIC_METHODS,
    HamiltonianSystem,
    RigidBody,
    VariationalIntegrator,
    birkhoff_normal_form,
    integrate_gauss,
    integrate_on_group,
    integrate_symplectic,
    magnus_propagator,
    modified_hamiltonian,
    rotation_exponential,
    rotation_logarithm,
    symplectic_defect,
    symplectic_map,
)
from uncertis.numerics import (
    TaylorFlow,
    TaylorMap,
    admath,
    flow_expansion,
    gaussian_moments_of_map,
    taylor_expand,
)

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
ECCENTRICITY = 0.3
Q0 = (1.0 - ECCENTRICITY, 0.0)
P0 = (0.0, math.sqrt((1.0 + ECCENTRICITY) / (1.0 - ECCENTRICITY)))


def kepler() -> HamiltonianSystem:
    """Return the planar two-body problem with a unit constant."""
    return HamiltonianSystem(
        lambda q, p: (p[0] ** 2 + p[1] ** 2) / 2 - 1 / admath.hypot(q[0], q[1]), 2
    )


def product(a, b):
    """Return a matrix product."""
    columns = list(zip(*b, strict=True))
    return [
        [math.fsum(x * y for x, y in zip(row, c, strict=True)) for c in columns]
        for row in a
    ]


def gap(a, b) -> float:
    """Return the largest difference of two matrices."""
    return max(
        abs(x - y)
        for row, other in zip(a, b, strict=True)
        for x, y in zip(row, other, strict=True)
    )


def order_of(error, coarse: int) -> float:
    """Return the observed order from two step counts."""
    return math.log2(error(coarse) / error(2 * coarse))


class SymplecticTests(unittest.TestCase):
    """Explicit compositions and Gauss methods."""

    def test_weights_satisfy_the_order_conditions(self) -> None:
        """The sums of odd powers of the weights vanish up to the order."""
        for name, (order, weights) in SYMPLECTIC_METHODS.items():
            with self.subTest(method=name):
                self.assertAlmostEqual(math.fsum(weights), 1.0, delta=1e-15)
                self.assertEqual(weights, weights[::-1])
                for power in range(3, order, 2):
                    total = math.fsum(w**power for w in weights)
                    self.assertLess(abs(total), 3e-15)

    def test_a_kepler_orbit_closes_with_the_stated_order(self) -> None:
        """After one period of the ellipse the exact state is the first one."""
        system = kepler()
        steps = {
            "verlet": 400,
            "yoshida4": 400,
            "suzuki4": 200,
            "yoshida6": 200,
            "yoshida8": 100,
        }
        for name, (order, _) in SYMPLECTIC_METHODS.items():

            def error(count: int, name: str = name) -> float:
                run = integrate_symplectic(
                    system,
                    Q0,
                    P0,
                    step=2 * math.pi / count,
                    count=count,
                    method=name,
                    every=count,
                )
                return math.dist(
                    (*run.coordinates[-1], *run.momenta[-1]), (*Q0, *P0)
                )

            with self.subTest(method=name):
                self.assertAlmostEqual(order_of(error, steps[name]), order, delta=0.35)

    def test_the_energy_error_does_not_grow(self) -> None:
        """Over 300 revolutions the error of the energy stays that of the first."""
        system = kepler()
        period = 2 * math.pi
        first = integrate_symplectic(
            system, Q0, P0, step=period / 100, count=100, method="verlet"
        )
        long = integrate_symplectic(
            system, Q0, P0, step=period / 100, count=30_000, method="verlet", every=7
        )
        self.assertLess(long.energy_error, 1.02 * first.energy_error)
        self.assertLess(
            abs(long.energy_drift) * long.times[-1], 1e-3 * long.energy_error
        )

    def test_backward_steps_return_to_the_start(self) -> None:
        """A symmetric method is undone by the negative step."""
        system = kepler()
        there = integrate_symplectic(system, Q0, P0, step=0.05, count=200)
        back = integrate_symplectic(
            system, there.coordinates[-1], there.momenta[-1], step=-0.05, count=200
        )
        self.assertLess(math.dist(back.coordinates[-1], Q0), 1e-12)

    def test_the_step_map_is_symplectic(self) -> None:
        """``M'JM = J`` for the derivative of 20 steps, by central differences."""
        h = 0.1
        system = HamiltonianSystem(
            lambda q, p: (p[0] ** 2 + p[1] ** 2 + q[0] ** 2 + q[1] ** 2) / 2
            + q[0] ** 2 * q[1],
            2,
        )
        start = [0.2, -0.1, 0.15, 0.3]
        size = 1e-5
        columns = []
        for k in range(4):
            ends = []
            for sign in (1.0, -1.0):
                z = [v + sign * size * (i == k) for i, v in enumerate(start)]
                run = integrate_symplectic(system, z[:2], z[2:], step=h, count=20)
                ends.append((*run.coordinates[-1], *run.momenta[-1]))
            columns.append(
                [(a - b) / (2 * size) for a, b in zip(*ends, strict=True)]
            )
        for i in range(4):
            for j in range(4):
                form = sum(
                    columns[i][k] * columns[j][k + 2]
                    - columns[i][k + 2] * columns[j][k]
                    for k in range(2)
                )
                expected = 1.0 if j - i == 2 else -1.0 if i - j == 2 else 0.0
                self.assertAlmostEqual(form, expected, delta=2e-8)

    def test_gauss_methods_keep_quadratic_invariants(self) -> None:
        """The angular momentum is exact, the order is twice the stage count."""
        system = kepler()
        period = 2 * math.pi
        for stages, count in ((1, 400), (2, 100), (3, 60)):

            def error(steps: int, stages: int = stages) -> float:
                _, states = integrate_gauss(
                    lambda t, z: system.field(z),
                    [*Q0, *P0],
                    step=period / steps,
                    count=steps,
                    stages=stages,
                )
                turns = [z[0] * z[3] - z[1] * z[2] for z in states]
                self.assertLess(max(turns) - min(turns), 2e-14)
                return math.dist(states[-1], (*Q0, *P0))

            with self.subTest(stages=stages):
                self.assertAlmostEqual(order_of(error, count), 2 * stages, delta=0.3)

    def test_only_separable_systems_take_explicit_steps(self) -> None:
        """A coupling of coordinates and momenta is found in the recording."""
        rotating = HamiltonianSystem(
            lambda q, p: (p[0] ** 2 + p[1] ** 2) / 2 + q[1] * p[0] - q[0] * p[1], 2
        )
        self.assertFalse(rotating.separable)
        self.assertTrue(kepler().separable)
        with self.assertRaisesRegex(ValueError, "integrate_gauss"):
            integrate_symplectic(rotating, [1, 0], [0, 1], step=0.1, count=1)

    def test_a_step_beyond_the_limit_is_reported(self) -> None:
        """An oscillator diverges for steps above two over the frequency."""
        system = HamiltonianSystem(lambda q, p: p[0] ** 2 / 2 + 50 * q[0] ** 2, 1)
        with self.assertRaises(ArithmeticError):
            integrate_symplectic(
                system, [1.0], [0.0], step=0.3, count=3000, method="verlet"
            )
        with self.assertRaises(ArithmeticError):
            integrate_gauss(lambda t, y: [-900.0 * y[0]], [1.0], step=0.1, count=1)


class VariationalTests(unittest.TestCase):
    """Discrete Lagrangians, constraints and forces."""

    def test_the_trapezoid_rule_is_the_verlet_method(self) -> None:
        """Both formulations give the same positions and momenta."""
        step = 0.02
        motion = VariationalIntegrator(
            lambda q, v: (v[0] ** 2 + v[1] ** 2) / 2 + 1 / admath.hypot(q[0], q[1]),
            2,
            step,
            rule="trapezoid",
        ).integrate(Q0, P0, 200)
        run = integrate_symplectic(
            kepler(), Q0, P0, step=step, count=200, method="verlet"
        )
        self.assertLess(gap(motion.positions, run.coordinates), 1e-12)
        self.assertLess(gap(motion.momenta, run.momenta), 1e-12)

    def test_a_symmetry_gives_an_exact_momentum(self) -> None:
        """The discrete angular momentum is constant for both rules."""
        for rule in ("midpoint", "trapezoid"):
            integrator = VariationalIntegrator(
                lambda q, v: (v[0] ** 2 + v[1] ** 2) / 2
                + 1 / admath.hypot(q[0], q[1]),
                2,
                0.05,
                rule=rule,
            )
            motion = integrator.integrate(Q0, P0, 500)
            turns = [
                q[0] * p[1] - q[1] * p[0]
                for q, p in zip(motion.positions, motion.momenta, strict=True)
            ]
            with self.subTest(rule=rule):
                self.assertLess(max(turns) - min(turns), 3e-13)
                self.assertLess(
                    max(max(map(abs, r)) for r in integrator.action(motion.positions)),
                    1e-13,
                )

    def test_a_double_pendulum_keeps_its_energy(self) -> None:
        """A mass matrix that depends on the angles needs no special treatment."""
        g = 9.81
        integrator = VariationalIntegrator(
            lambda q, v: v[0] ** 2
            + v[1] ** 2 / 2
            + v[0] * v[1] * admath.cos(q[0] - q[1])
            + 2 * g * admath.cos(q[0])
            + g * admath.cos(q[1]),
            2,
            0.01,
        )
        motion = integrator.integrate([1.0, 0.5], [0.0, 0.0], 2000, every=5)

        def energy(q, p) -> float:
            c = math.cos(q[0] - q[1])
            v = [(p[0] - c * p[1]) / (2 - c * c), (2 * p[1] - c * p[0]) / (2 - c * c)]
            return (
                v[0] ** 2
                + v[1] ** 2 / 2
                + v[0] * v[1] * c
                - 2 * g * math.cos(q[0])
                - g * math.cos(q[1])
            )

        values = [
            energy(q, p) for q, p in zip(motion.positions, motion.momenta, strict=True)
        ]
        half = len(values) // 2
        early = max(abs(v - values[0]) for v in values[:half])
        late = max(abs(v - values[0]) for v in values[half:])
        self.assertLess(early, 2e-3)
        self.assertLess(late, 1.5 * early)

    def test_a_constraint_holds_and_the_force_balances_gravity(self) -> None:
        """A pendulum in Cartesian coordinates against the angle equation."""
        g = 9.81
        angle = (
            TaylorFlow(lambda t, z: [z[1], -g * admath.sin(z[0])], 2)
            .integrate([1.0, 0.0], 3.0)
            .final[0]
        )

        def run(count: int):
            return VariationalIntegrator(
                lambda q, v: (v[0] ** 2 + v[1] ** 2) / 2 - g * q[1],
                2,
                3.0 / count,
                constraints=lambda q: [(q[0] ** 2 + q[1] ** 2 - 1) / 2],
            ).integrate([math.sin(1.0), -math.cos(1.0)], [0.0, 0.0], count)

        def error(count: int) -> float:
            x, y = run(count).positions[-1]
            return math.hypot(x - math.sin(angle), y + math.cos(angle))

        self.assertAlmostEqual(order_of(error, 150), 2.0, delta=0.02)
        motion = run(300)
        self.assertLess(
            max(abs(math.hypot(*q) - 1.0) for q in motion.positions), 1e-14
        )
        # The impulse of the first half step is h/2 (T/L) with T = m g cos(a).
        rest = VariationalIntegrator(
            lambda q, v: (v[0] ** 2 + v[1] ** 2) / 2 - g * q[1],
            2,
            0.01,
            constraints=lambda q: [(q[0] ** 2 + q[1] ** 2 - 1) / 2],
        ).integrate([0.0, -1.0], [0.0, 0.0], 3)
        self.assertAlmostEqual(rest.multipliers[1][0], 0.01 * g, delta=1e-12)

    def test_friction_enters_as_a_force(self) -> None:
        """A damped oscillator with its closed solution."""

        def error(count: int) -> float:
            motion = VariationalIntegrator(
                lambda q, v: v[0] ** 2 / 2 - q[0] ** 2 / 2,
                1,
                4.0 / count,
                force=lambda q, v: [-0.2 * v[0]],
            ).integrate([1.0], [0.0], count)
            w = math.sqrt(0.99)
            exact = math.exp(-0.4) * (math.cos(4 * w) + 0.1 / w * math.sin(4 * w))
            return abs(motion.positions[-1][0] - exact)

        self.assertAlmostEqual(order_of(error, 50), 2.0, delta=0.02)

    def test_wrong_input_is_refused(self) -> None:
        """Rules and shapes are checked."""
        with self.assertRaisesRegex(ValueError, "midpoint"):
            VariationalIntegrator(lambda q, v: v[0] ** 2, 1, 0.1, rule="simpson")
        with self.assertRaises(ValueError):
            VariationalIntegrator(lambda q, v: v[0] ** 2, 1, 0.1).integrate(
                [0.0, 1.0], [0.0], 1
            )


class GroupTests(unittest.TestCase):
    """Rotations, matrix groups, linear equations and the rigid body."""

    def test_exponential_and_logarithm_are_inverse(self) -> None:
        """Small angles and angles next to half a turn keep full accuracy."""
        axis = (2.0 / 7.0, -3.0 / 7.0, 6.0 / 7.0)
        for angle in (0.0, 1e-12, 1e-5, 0.0099, 0.0101, 1.0, 3.0, math.pi - 1e-9):
            vector = [angle * a for a in axis]
            rotation = rotation_exponential(vector)
            with self.subTest(angle=angle):
                self.assertLess(
                    gap(product(zip(*rotation, strict=True), rotation), IDENTITY), 1e-14
                )
                self.assertLess(
                    math.dist(rotation_logarithm(rotation), vector), 1e-14
                )
        turn = rotation_exponential((0.0, 0.0, math.pi / 2))
        self.assertLess(
            gap(turn, ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))), 1e-14
        )

    def test_group_steps_stay_on_the_group(self) -> None:
        """A rotation that drives its own rate, against a Taylor solution."""

        def rate(t, y):
            a, b, c = math.cos(t), math.sin(2 * t) + 0.3 * y[0][1], t
            return ((0.0, -a, b), (a, 0.0, -c), (-b, c, 0.0))

        def field(t, y):
            a, b, c = admath.cos(t), admath.sin(2 * t) + 0.3 * y[1], t
            rows = ((0.0, -a, b), (a, 0.0, -c), (-b, c, 0.0))
            return [
                sum(rows[i][k] * y[3 * k + j] for k in range(3))
                for i in range(3)
                for j in range(3)
            ]

        flat = TaylorFlow(field, 9).integrate([1, 0, 0, 0, 1, 0, 0, 0, 1], 2.0).final
        exact = [flat[0:3], flat[3:6], flat[6:9]]

        def error(count: int) -> float:
            _, values = integrate_on_group(
                rate, IDENTITY, step=2.0 / count, count=count
            )
            last = values[-1]
            self.assertLess(
                gap(product(zip(*last, strict=True), last), IDENTITY), 1e-13
            )
            return gap(last, exact)

        self.assertAlmostEqual(order_of(error, 20), 4.0, delta=0.1)

    def test_magnus_steps_of_a_parametric_oscillator(self) -> None:
        """The monodromy matrix of a Mathieu equation keeps its determinant."""

        def matrix(t: float):
            return ((0.0, 1.0), (-(3.0 + math.cos(2 * t)), 0.0))

        flow = TaylorFlow(lambda t, y: [y[1], -(3 + admath.cos(2 * t)) * y[0]], 2)
        columns = [flow.integrate(v, math.pi).final for v in ([1, 0], [0, 1])]
        exact = list(zip(*columns, strict=True))
        for order in (4, 6):

            def error(steps: int, order: int = order) -> float:
                m = magnus_propagator(matrix, 0.0, math.pi, steps=steps, order=order)
                determinant = m[0][0] * m[1][1] - m[0][1] * m[1][0]
                self.assertAlmostEqual(determinant, 1.0, delta=1e-13)
                return gap(m, exact)

            with self.subTest(order=order):
                self.assertAlmostEqual(order_of(error, 16), order, delta=0.1)

    def test_a_free_body_keeps_its_momentum_in_space(self) -> None:
        """A flip about the middle axis, with both invariants."""
        body = RigidBody((1.0, 2.0, 2.5))
        start = [0.01, 1.0, 0.0]
        run = body.integrate(IDENTITY, start, step=0.05, count=4000, every=10)
        space = [
            [row[0] for row in product(r, [[v] for v in m])]
            for r, m in zip(run.attitudes, run.momenta, strict=True)
        ]
        self.assertLess(max(math.dist(v, space[0]) for v in space), 1e-12)
        self.assertLess(max(run.energies) - min(run.energies), 1e-8)
        # The intermediate axis is unstable: the body turns over.
        self.assertLess(min(m[1] for m in run.momenta), -0.999)
        exact = (
            TaylorFlow(
                lambda t, z: [
                    z[1] * z[2] * (1 / 2.5 - 1 / 2),
                    z[2] * z[0] * (1 - 1 / 2.5),
                    z[0] * z[1] * (1 / 2 - 1),
                ],
                3,
            )
            .integrate([0.3, 1.0, 0.2], 10.0)
            .final
        )

        def error(count: int) -> float:
            run = body.integrate(
                IDENTITY, [0.3, 1.0, 0.2], step=10.0 / count, count=count
            )
            return math.dist(run.momenta[-1], exact)

        self.assertAlmostEqual(order_of(error, 100), 4.0, delta=0.1)

    def test_a_torque_changes_the_momentum(self) -> None:
        """A constant torque about a principal axis gives a parabola."""
        body = RigidBody((2.0, 3.0, 4.0))
        run = body.integrate(
            IDENTITY,
            [0.0, 0.0, 0.0],
            step=0.1,
            count=20,
            torque=lambda t, r: (0.0, 0.0, 0.8),
        )
        self.assertAlmostEqual(run.momenta[-1][2], 1.6, delta=1e-14)
        turned = rotation_logarithm(run.attitudes[-1])
        self.assertAlmostEqual(turned[2], 0.5 * 0.2 * 2.0**2, delta=1e-13)

    def test_impossible_bodies_are_refused(self) -> None:
        """A moment of inertia cannot exceed the sum of the others."""
        with self.assertRaisesRegex(ValueError, "exceeds"):
            RigidBody((1.0, 1.0, 2.5))


class BackwardErrorTests(unittest.TestCase):
    """The modified Hamiltonian of a method."""

    def test_oscillator_has_a_closed_form(self) -> None:
        """For a linear system the whole series is known."""
        w, h = 1.3, 0.2
        system = HamiltonianSystem(
            lambda q, p: p[0] ** 2 / 2 + w * w * q[0] ** 2 / 2, 1
        )
        q, p = 0.7, 0.4
        angle = 2 * math.asin(h * w / 2)
        shrink = 1 - (h * w) ** 2 / 4
        exact = (
            angle
            / (h * w * math.sqrt(shrink))
            * (p * p / 2 + w * w * q * q / 2 * shrink)
        )
        errors = [
            abs(modified_hamiltonian(system, step=h, order=k).energy([q], [p]) - exact)
            for k in (2, 4, 6)
        ]
        self.assertLess(errors[0], 4e-6)
        self.assertLess(errors[1], 3e-8)
        self.assertLess(errors[2], 1e-9)

    def test_the_method_keeps_the_modified_energy(self) -> None:
        """The error has the power of the first neglected term."""
        system = kepler()
        for method, order, expected in (
            ("verlet", 2, 4),
            ("verlet", 4, 6),
            ("suzuki4", 4, 6),
            ("yoshida6", 4, 6),
        ):

            def error(
                count: int, method: str = method, order: int = order
            ) -> float:
                h = 6.0 / count
                changed = modified_hamiltonian(
                    system, step=h, method=method, order=order
                )
                run = integrate_symplectic(
                    system, Q0, P0, step=h, count=count, method=method
                )
                values = [
                    changed.energy(q, p)
                    for q, p in zip(run.coordinates, run.momenta, strict=True)
                ]
                return max(abs(v - values[0]) for v in values)

            with self.subTest(method=method, order=order):
                self.assertAlmostEqual(order_of(error, 100), expected, delta=0.1)

    def test_the_method_follows_the_modified_flow(self) -> None:
        """The positions agree with the exact flow of the modified system."""
        system = HamiltonianSystem(
            lambda q, p: p[0] ** 2 / 2 - admath.cos(q[0]), 1
        )
        h = 0.1
        run = integrate_symplectic(
            system, [1.0], [0.5], step=h, count=40, method="verlet"
        )
        changed = modified_hamiltonian(system, step=h, order=4)
        exact = TaylorFlow(lambda t, z: changed.field(z), 2).integrate(
            [1.0, 0.5], 4.0
        )
        own = TaylorFlow(lambda t, z: system.field(z), 2).integrate(
            [1.0, 0.5], 4.0
        )
        self.assertLess(abs(run.coordinates[-1][0] - exact.final[0]), 2e-9)
        self.assertGreater(abs(run.coordinates[-1][0] - own.final[0]), 1e-4)


class TaylorMapTests(unittest.TestCase):
    """Polynomials of the motion that keep the symplectic form."""

    def test_the_structure_holds_to_rounding(self) -> None:
        """Three revolutions; a Runge-Kutta map of the same step loses it."""
        system = kepler()
        step = 2 * math.pi / 100
        for method in ("verlet", "suzuki4", "yoshida6"):
            kept = symplectic_map(
                system, Q0, P0, step=step, count=300, order=3, method=method
            )
            self.assertLess(symplectic_defect(kept), 1e-12, method)
        usual = flow_expansion(
            lambda t, z: system.field(z), [*Q0, *P0], order=3, step=step, steps=300
        )
        self.assertGreater(symplectic_defect(usual.map), 1e-7)

    def test_the_map_moves_displaced_states(self) -> None:
        """The error falls with the power ``order + 1`` of the displacement."""
        system = kepler()
        step, count = 2 * math.pi / 60, 50
        direction = (0.6, -0.4, 0.3, 0.6)
        for order in (1, 2, 3):
            found = symplectic_map(system, Q0, P0, step=step, count=count, order=order)

            def error(cuts: int, found: TaylorMap = found) -> float:
                state = [
                    a + d / cuts for a, d in zip((*Q0, *P0), direction, strict=True)
                ]
                run = integrate_symplectic(
                    system, state[:2], state[2:], step=step, count=count, every=count
                )
                exact = (*run.coordinates[-1], *run.momenta[-1])
                return math.dist(found.evaluate(state), exact)

            self.assertAlmostEqual(order_of(error, 400), order + 1, delta=0.1)

    def test_a_cloud_keeps_its_volume(self) -> None:
        """The covariance of a linear oscillator turns and does not shrink."""
        system = HamiltonianSystem(lambda q, p: p[0] ** 2 / 2 + 2 * q[0] ** 2, 1)
        moved = symplectic_map(system, [1.0], [0.0], step=0.1, count=4_000, order=2)
        self.assertLess(symplectic_defect(moved), 1e-11)
        cloud = [[4e-4, 1e-4], [1e-4, 9e-4]]
        spread = gaussian_moments_of_map(moved, cloud).covariance
        area = spread[0][0] * spread[1][1] - spread[0][1] * spread[1][0]
        self.assertAlmostEqual(area / (36e-8 - 1e-8), 1.0, delta=1e-10)

    def test_the_defect_of_a_map_with_a_known_error(self) -> None:
        """A scaling by two changes the form by three parts of five."""
        scaled = taylor_expand(lambda z: (2 * z[0], 2 * z[1]), [0.0, 0.0], order=2)
        # The bracket is 4, the term that is subtracted 1.
        self.assertAlmostEqual(symplectic_defect(scaled), 3 / 5, delta=1e-15)
        bent = taylor_expand(lambda z: (z[0], z[1] + z[0] ** 2), [0.5, 1.0], order=3)
        self.assertLess(symplectic_defect(bent), 1e-15)

    def test_wrong_input_is_refused(self) -> None:
        """Hamiltonians that do not separate, and maps of another shape."""
        coupled = HamiltonianSystem(lambda q, p: p[0] ** 2 * (1 + q[0] ** 2), 1)
        with self.assertRaises(ValueError):
            symplectic_map(coupled, [1.0], [0.0], step=0.1, count=2)
        with self.assertRaises(ValueError):
            symplectic_map(kepler(), Q0, P0[:1], step=0.1, count=2)
        odd = taylor_expand(lambda z: (z[0], z[1], z[2]), [0.0, 0.0, 0.0], order=1)
        with self.assertRaises(ValueError):
            symplectic_defect(odd)


class NormalFormTests(unittest.TestCase):
    """The Birkhoff normal form at elliptic equilibria."""

    @staticmethod
    def triangular_point(mass_ratio: float):
        """Return the normal form at the triangular point of the three-body problem."""

        def energy(q, p):
            first = admath.sqrt((q[0] + mass_ratio) ** 2 + q[1] ** 2)
            second = admath.sqrt((q[0] - 1 + mass_ratio) ** 2 + q[1] ** 2)
            return (
                (p[0] ** 2 + p[1] ** 2) / 2
                + q[1] * p[0]
                - q[0] * p[1]
                - (1 - mass_ratio) / first
                - mass_ratio / second
            )

        x, y = 0.5 - mass_ratio, math.sqrt(3) / 2
        return birkhoff_normal_form(HamiltonianSystem(energy, 2), [x, y, -y, x])

    def test_pendulum_frequency_against_the_elliptic_integral(self) -> None:
        """The period of a pendulum follows from the arithmetic-geometric mean."""
        pendulum = HamiltonianSystem(
            lambda q, p: p[0] ** 2 / 2 - admath.cos(q[0]), 1
        )
        form = birkhoff_normal_form(pendulum, [0.0, 0.0], degree=10)
        # Series of the energy in the action, by inversion of the integral.
        for power, value in enumerate((-1.0, 1.0, -1 / 16, -1 / 256, -5 / 8192)):
            self.assertAlmostEqual(form.coefficients[(power,)], value, delta=1e-14)
        amplitude = 0.4
        a, b = 1.0, math.cos(amplitude / 2)
        while abs(a - b) > 1e-15:
            a, b = (a + b) / 2, math.sqrt(a * b)
        action = form.actions([amplitude, 0.0])
        self.assertAlmostEqual(form.frequency(action)[0], a, delta=1e-9)
        self.assertAlmostEqual(form.energy(action), -math.cos(amplitude), delta=1e-11)

    def test_triangular_points_against_the_published_coefficients(self) -> None:
        """The quartic terms have closed forms in the two frequencies."""
        form = self.triangular_point(0.01)
        first, second = (abs(w) for w in form.frequencies)
        self.assertGreater(form.frequencies[0], 0.0)
        self.assertLess(form.frequencies[1], 0.0)
        self.assertAlmostEqual(first**2 + second**2, 1.0, delta=1e-13)
        self.assertAlmostEqual(
            (first * second) ** 2, 27 / 4 * 0.01 * 0.99, delta=1e-13
        )

        def own(a: float, b: float) -> float:
            above = b * b * (81 - 696 * a * a + 124 * a**4)
            return above / (144 * (1 - 2 * a * a) ** 2 * (1 - 5 * a * a))

        s = (first * second) ** 2
        mixed = -math.sqrt(s) * (43 + 64 * s) / (6 * (4 * s - 1) * (25 * s - 4))
        self.assertAlmostEqual(form.coefficients[2, 0], own(first, second), delta=1e-12)
        self.assertAlmostEqual(form.coefficients[0, 2], own(second, first), delta=1e-11)
        self.assertAlmostEqual(form.coefficients[1, 1], mixed, delta=1e-11)

    def test_the_degenerate_mass_ratio(self) -> None:
        """Arnold's determinant vanishes at the known mass ratio 0.0109136677."""

        def determinant(mass_ratio: float) -> float:
            form = self.triangular_point(mass_ratio)
            a, b = form.frequencies
            c = form.coefficients
            return c[2, 0] * b * b - c[1, 1] * a * b + c[0, 2] * a * a

        low, high = 0.0109, 0.01093
        before = determinant(low)
        self.assertLess(before * determinant(high), 0.0)
        for _ in range(26):
            middle = (low + high) / 2
            value = determinant(middle)
            if before * value > 0.0:
                low, before = middle, value
            else:
                high = middle
        self.assertAlmostEqual(low, 0.0109136677, delta=1e-10)

    def test_actions_are_almost_constant_along_a_motion(self) -> None:
        """The variation has the power of the first neglected degree."""
        w = math.sqrt(2.0)
        system = HamiltonianSystem(
            lambda q, p: (p[0] ** 2 + q[0] ** 2 + p[1] ** 2 + w * w * q[1] ** 2) / 2
            + q[0] ** 2 * q[1]
            - q[1] ** 3 / 3,
            2,
        )
        flow = TaylorFlow(lambda t, z: system.field(z), 4)
        for degree in (4, 6):
            form = birkhoff_normal_form(system, [0.0] * 4, degree=degree)
            spreads = []
            for r in (0.1, 0.05):
                motion = flow.integrate([r, 0.7 * r, 0.0, 0.3 * r], 40.0, dense=True)
                values = [form.actions(motion(0.5 * k))[0] for k in range(81)]
                spreads.append(max(values) - min(values))
            with self.subTest(degree=degree):
                self.assertAlmostEqual(
                    math.log2(spreads[0] / spreads[1]), degree + 1, delta=0.6
                )

    def test_resonances_and_hyperbolic_points_are_named(self) -> None:
        """The error says why there is no normal form."""
        resonant = HamiltonianSystem(
            lambda q, p: (p[0] ** 2 + 4 * q[0] ** 2 + p[1] ** 2 + q[1] ** 2) / 2
            + q[0] * q[1] ** 2,
            2,
        )
        with self.assertRaisesRegex(ArithmeticError, "resonance"):
            birkhoff_normal_form(resonant, [0.0] * 4)
        upright = HamiltonianSystem(lambda q, p: p[0] ** 2 / 2 + admath.cos(q[0]), 1)
        with self.assertRaisesRegex(ArithmeticError, "elliptic"):
            birkhoff_normal_form(upright, [0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "equilibrium"):
            birkhoff_normal_form(upright, [1.0, 0.0])
        twin = HamiltonianSystem(
            lambda q, p: (p[0] ** 2 + q[0] ** 2 + p[1] ** 2 + q[1] ** 2) / 2, 2
        )
        with self.assertRaisesRegex(ArithmeticError, "repeated"):
            birkhoff_normal_form(twin, [0.0] * 4)


if __name__ == "__main__":
    unittest.main()
