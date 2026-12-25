"""Conserved quantities, symmetries and exact models of polynomial systems."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction as F

from uncertis.dynamics.symmetry import (
    canonical_bracket,
    closed_observables,
    conserved_algebra,
    conserved_quantities,
    independent_start,
    lie_poisson_bracket,
    normal_start,
    poisson_bracket,
    polynomial_system,
    sign_symmetries,
    symmetries,
)
from uncertis.dynamics.symmetry._exponential import exact_action
from uncertis.numerics import TaylorFlow, admath
from uncertis.numerics.lie import classify, familiar_name, named_algebra
from uncertis.numerics.linalg import matrix_exponential
from uncertis.numerics.optimize.polynomial import Polynomial


def kepler(state):
    """Return the motion around one center."""
    x, y, z, u, v, w = state
    r = admath.sqrt(x * x + y * y + z * z)
    return [u, v, w, -x / r**3, -y / r**3, -z / r**3]


def kepler_energy(state):
    """Return the energy of the motion around one center."""
    x, y, z, u, v, w = state
    return (u * u + v * v + w * w) / 2 - 1 / admath.sqrt(x * x + y * y + z * z)


def lorenz(sigma, rho, beta):
    """Return the system of Lorenz."""
    return lambda s: [
        sigma * (s[1] - s[0]),
        s[0] * (rho - s[2]) - s[1],
        s[0] * s[1] - beta * s[2],
    ]


def heavy_top(inertia, arm):
    """Angular velocity and direction of the weight in the frame of the body."""

    def cross(a, b):
        return [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]

    def rhs(state):
        turn, weight = state[:3], state[3:]
        momentum = [i * w for i, w in zip(inertia, turn, strict=True)]
        torque = [
            a + b
            for a, b in zip(cross(momentum, turn), cross(weight, arm), strict=True)
        ]
        return [t / i for t, i in zip(torque, inertia, strict=True)] + cross(
            weight, turn
        )

    return rhs


def henon_heiles(e):
    """Return a particle in the plane; e = 1 and e = 6 are special."""
    return lambda s: [
        s[2],
        s[3],
        -s[0] - 2 * s[0] * s[1],
        -s[1] - s[0] ** 2 - e * s[1] ** 2,
    ]


def three_bodies(mu):
    """Return the restricted problem of three bodies."""

    def rhs(state):
        x, y, z, u, v, w = state
        a = admath.sqrt((x + mu) ** 2 + y * y + z * z) ** -3
        b = admath.sqrt((x - 1 + mu) ** 2 + y * y + z * z) ** -3
        return [
            u,
            v,
            w,
            2 * v + x - (1 - mu) * (x + mu) * a - mu * (x - 1 + mu) * b,
            -2 * u + y - (1 - mu) * y * a - mu * y * b,
            -(1 - mu) * z * a - mu * z * b,
        ]

    return rhs


def toda(state):
    """Return the periodic lattice of Toda with three particles."""
    a, b = state[:3], state[3:]
    return [a[i] * (b[(i + 1) % 3] - b[i]) for i in range(3)] + [
        2 * (a[i] ** 2 - a[i - 1] ** 2) for i in range(3)
    ]


def vortices(strengths):
    """Return the motion of point vortices."""
    n = len(strengths)

    def rhs(state):
        x, y = state[:n], state[n:]
        across, along = [0] * n, [0] * n
        for i, j in itertools.permutations(range(n), 2):
            square = (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2
            across[i] = across[i] - strengths[j] * (y[i] - y[j]) / square
            along[i] = along[i] + strengths[j] * (x[i] - x[j]) / square
        return across + along

    return rhs


def moved(rhs, start, time):
    """Return the state after a time from the Taylor series of the solution."""
    return TaylorFlow(lambda t, y: rhs(y), len(start)).integrate(start, time).final


def rational_sine(angle):
    """Return the sine of a fraction with an error far below one of a float."""
    term = total = F(angle)
    for k in range(1, 30):
        term = -term * angle * angle / (2 * k * (2 * k + 1))
        total += term
    return total


def slope(function, point, place, step=1e-5):
    """Return a central difference."""
    up, down = list(point), list(point)
    up[place] += step
    down[place] -= step
    return (function(up) - function(down)) / (2 * step)


class PolynomialFormTests(unittest.TestCase):
    """Exact polynomial forms of programs."""

    def test_kepler(self) -> None:
        """The motion around a center has the expected form and quantities."""
        system = polynomial_system(kepler, "x y z u v w".split())
        self.assertEqual(system.names[-1], "w1")
        self.assertEqual(
            [d.text for d in system.definitions], ["w1 = (x^2 + y^2 + z^2)^(-1/2)"]
        )
        self.assertEqual(system.written(system.rates[3]), "-x*w1^3")
        self.assertEqual(
            system.written(system.rates[6]), "-x*u*w1^3 - y*v*w1^3 - z*w*w1^3"
        )
        self.assertEqual(system.relations, ("x^2*w1^2 = -y^2*w1^2 - z^2*w1^2 + 1",))

    def test_rates_of_all_functions(self) -> None:
        """Rates of the additional variables agree with differences."""

        def first(s):
            a, b = s
            return [
                b * admath.exp(-a / 2) + admath.tanh(a * b) - 1 / (2 + a),
                -admath.sin(2 * a - b)
                + admath.log(1 + a * a)
                + admath.atan2(b, 1 + a * a)
                + admath.cosh(b)
                + admath.asin(a / 4),
            ]

        def second(s):
            a, b = s
            return [
                admath.atan(b) - admath.acos(a * b / 9),
                (1 + a * a) ** (2 / 3) + admath.tan(a / 3) + admath.hypot(a, 1 + b),
            ]

        for rhs in (first, second):
            self.check_rates(rhs)

    def check_rates(self, rhs) -> None:
        """Compare all rates of a system at one point."""
        system = polynomial_system(rhs, ["a", "b"])
        point = (0.31, 0.72)
        values = system.extended(point)
        rates = rhs(point)
        for k in range(2):
            self.assertAlmostEqual(system.rates[k](values), rates[k], places=12)
        for k, component in enumerate(system.rates):
            along = sum(
                slope(lambda q, k=k: system.extended(q)[k], point, i) * rates[i]
                for i in range(2)
            )
            self.assertAlmostEqual(component(values), along, delta=1e-7)
        for lead, rest in system.ideal.basis:
            table = {lead: 1, **{i: -v for i, v in rest.items()}}
            relation = Polynomial(system.dimension, table)
            self.assertAlmostEqual(relation(values), 0.0, places=12)
            self.assertFalse(system.generator(relation).coefficients)

    def test_functions_share_variables(self) -> None:
        """Powers of one root and multiples of one angle share variables."""

        def rhs(s):
            r2 = s[0] ** 2 + s[1] ** 2
            return [
                admath.sqrt(r2) * r2 + 1 / r2**2 + r2 ** (-1.5),
                admath.sin(s[0] - s[1]) * admath.cos(3 * s[0]) + admath.sin(s[1]),
            ]

        system = polynomial_system(rhs, ["x", "y"])
        kinds = [d.kind for d in system.definitions]
        self.assertEqual(sorted(kinds), ["cos", "cos", "root", "sin", "sin"])
        values = system.extended((0.4, 0.9))
        for k, rate in enumerate(rhs((0.4, 0.9))):
            self.assertAlmostEqual(system.rates[k](values), rate, places=13)

    def test_root_of_a_square_is_not_the_variable(self) -> None:
        """The root of a square is not negative."""
        system = polynomial_system(lambda s: [admath.sqrt(s[0] ** 2)], ["x"])
        for x in (-2.0, 3.0):
            self.assertAlmostEqual(system.rates[0](system.extended([x])), abs(x))
        system = polynomial_system(lambda s: [admath.sqrt((s[0] - 1) ** 2)], ["x"])
        for x in (-2.0, 3.0):
            self.assertAlmostEqual(system.rates[0](system.extended([x])), abs(x - 1))

    def test_floats_are_decimal_numbers(self) -> None:
        """One tenth is one tenth."""
        system = polynomial_system(lambda s: [0.1 * s[0] + F(1, 3)], ["x"])
        self.assertEqual(system.written(system.rates[0]), "1/10*x + 1/3")

    def test_functions_without_exact_form(self) -> None:
        """Functions without a polynomial form are refused."""
        for function in (
            lambda s: [abs(s[0])],
            lambda s: [admath.erf(s[0])],
            lambda s: [s[0] ** 0.123456],
            lambda s: [admath.lgamma(s[0])],
            lambda s: [admath.log10(s[0])],
        ):
            with self.assertRaises(TypeError):
                polynomial_system(function, 1)
        with self.assertRaises(ValueError):
            polynomial_system(lambda s: [admath.sin(s[0]) + admath.sin(13 * s[0])], 1)
        with self.assertRaises(ValueError):
            polynomial_system(lambda s: [s[0]], 2)
        with self.assertRaises(ValueError):
            polynomial_system(lambda s: list(s), ["x", "x"])

    def test_noise_and_additional_variables(self) -> None:
        """The second derivative enters for functions of the state."""
        # L p = f p' + (1/2) s^2 p'' for p = x sin(x), dx = -x^3 dt + (1 + x^2) dW.
        system = polynomial_system(
            lambda s: [-(s[0] ** 3)],
            ["x"],
            noise=lambda s: [[1 + s[0] ** 2]],
            extra=[lambda s: admath.sin(s[0])],
        )
        value = system.generator(system.polynomial(lambda s: s[0] * admath.sin(s[0])))
        x = 0.83
        first = math.sin(x) + x * math.cos(x)
        second = 2 * math.cos(x) - x * math.sin(x)
        wanted = -(x**3) * first + 0.5 * (1 + x * x) ** 2 * second
        self.assertAlmostEqual(value(system.extended([x])), wanted, places=12)

    def test_unknown_functions_are_named(self) -> None:
        """A function with other variables is refused with a hint."""
        system = polynomial_system(lambda s: [s[1], -s[0]], ["x", "v"])
        with self.assertRaisesRegex(ValueError, "extra"):
            system.polynomial(lambda s: admath.exp(s[0]))
        with self.assertRaises(ValueError):
            system.extended([1.0])

    def test_shapes_of_the_noise(self) -> None:
        """Matrices that do not fit are refused."""
        for wrong in (lambda s: [[1], [0], [2]], lambda s: [1, 2, 3]):
            with self.assertRaises(ValueError):
                polynomial_system(lambda s: list(s), 2, noise=wrong)
        with self.assertRaises(ValueError):
            polynomial_system(
                lambda s: list(s), 2, covariance_rate=lambda s: [[1, 2], [3, 1]]
            )


class ExponentialTests(unittest.TestCase):
    """The exponential in fixed point numbers."""

    def test_against_the_dense_exponential(self) -> None:
        """Both ways agree with the exponential in floats."""
        random_ = random.Random(4)
        for size, scale in ((3, 1), (5, 20), (4, 900)):
            rows = [
                [F(random_.randint(-9, 9), 9) * F(scale, size) for _ in range(size)]
                for _ in range(size)
            ]
            for i in range(size):
                rows[i][i] -= F(3 * scale, 2)
            vector = [F(random_.randint(-5, 5), 3) for _ in range(size)]
            found, error = exact_action([dict(enumerate(r)) for r in rows], [vector])
            dense = matrix_exponential([[float(v) for v in row] for row in rows])
            for row, value in zip(dense, found[0], strict=True):
                wanted = sum(a * float(b) for a, b in zip(row, vector, strict=True))
                self.assertAlmostEqual(float(value), wanted, delta=1e-12)
            self.assertLess(error, F(1, 2**70))

    def test_nilpotent_matrix(self) -> None:
        """A matrix with a known exponential, with large entries."""
        # exp(t N) (0, 0, 1) = (t^2/2, t, 1).
        t = F(700)
        found, error = exact_action([{1: t}, {2: t}, {}], [[F(0), F(0), F(1)]])
        wanted = [t * t / 2, t, F(1)]
        for value, exact in zip(found[0], wanted, strict=True):
            self.assertLessEqual(abs(value - exact), error)

    def test_many_turns(self) -> None:
        """A rotation by 1,000 radians needs repeated squares."""
        t = F(1000)
        found, error = exact_action([{1: -t}, {0: t}], [[F(1), F(0)]])
        self.assertAlmostEqual(float(found[0][0]), math.cos(1000.0), places=13)
        self.assertAlmostEqual(float(found[0][1]), math.sin(1000.0), places=13)
        self.assertLess(error, F(1, 2**70))

    def test_bound_is_not_empty(self) -> None:
        """The bound contains the number e."""
        found, error = exact_action([{0: F(1)}], [[F(1)]])
        self.assertGreater(error, 0)
        self.assertLessEqual(abs(found[0][0] - F(math.e)), error + F(1, 2**51))


class ClosedObservablesTests(unittest.TestCase):
    """Exact finite models."""

    def test_slow_manifold(self) -> None:
        """The standard example with its closed form."""
        system = polynomial_system(
            lambda s: [-s[0] / 2, 2 * (s[1] - s[0] ** 2)], ["x", "y"]
        )
        closed = closed_observables(system, 2)
        self.assertEqual(closed.written(), ("x^2", "x", "y", "1"))
        self.assertTrue(closed.linearizes)
        # x = x0 exp(-t/2), y = (y0 - 2 x0^2/3) exp(2t) + 2 x0^2 exp(-t)/3.
        (value,) = closed.solution([lambda s: s[1]], (1.0, 0.5), 1.0)
        exact = (0.5 - 2 / 3) * math.e**2 + 2 / 3 / math.e
        self.assertAlmostEqual(value.value, exact, delta=1e-15 + value.error)
        self.assertLess(value.error, 1e-15)
        functions = {
            system.written(e.polynomial): e.rate
            for e in closed.eigenfunctions()
            if e.exact
        }
        self.assertEqual(functions["x^2 - 3/2*y"], 2)

    def test_one_eigenfunction_of_lorenz(self) -> None:
        """One function decays exactly for special numbers only."""
        special = closed_observables(
            polynomial_system(lorenz(10, 28, 20), "x y z".split()), 4
        )
        self.assertIn("x^2 - 20*z", special.written())
        self.assertFalse(special.linearizes)
        self.assertEqual({e.rate for e in special.eigenfunctions()}, {-40, -20, 0})
        general = closed_observables(
            polynomial_system(lorenz(10, 28, F(8, 3)), "x y z".split()), 6
        )
        self.assertEqual(general.written(), ("1",))

    def test_systems_with_a_hidden_linear_form(self) -> None:
        """Changed coordinates of linear systems are found."""
        # y = (x1, x2 + a x1^2) obeys y' = M y.
        random_ = random.Random(8)
        for _ in range(12):
            m = [[F(random_.randint(-4, 4), 4) for _ in "ab"] for _ in "ab"]
            a = F(random_.choice((-3, -1, 2, 5)), 4)

            def rhs(s, m=m, a=a):
                second = s[1] + a * s[0] ** 2
                first = m[0][0] * s[0] + m[0][1] * second
                return [
                    first,
                    m[1][0] * s[0] + m[1][1] * second - 2 * a * s[0] * first,
                ]

            closed = closed_observables(polynomial_system(rhs, 2), 4)
            self.assertTrue(closed.linearizes)
            start = (random_.uniform(-1, 1), random_.uniform(-1, 1))
            grown = matrix_exponential([[0.75 * float(v) for v in row] for row in m])
            image = (start[0], start[1] + float(a) * start[0] ** 2)
            y = [sum(p * q for p, q in zip(r, image, strict=True)) for r in grown]
            wanted = (y[0], y[1] - float(a) * y[0] ** 2)
            found = closed.solution([lambda s: s[0], lambda s: s[1]], start, 0.75)
            for value, exact in zip(found, wanted, strict=True):
                self.assertAlmostEqual(value.value, exact, delta=1e-13)
                self.assertLess(value.error, 1e-15 * (1 + abs(value.value)))

    def test_backwards_in_time(self) -> None:
        """Forth and back returns to the start."""
        system = polynomial_system(
            lambda s: [-s[0] / 2, 2 * (s[1] - s[0] ** 2)], ["x", "y"]
        )
        closed = closed_observables(system, 2)
        states = [lambda s: s[0], lambda s: s[1]]
        there = [v.value for v in closed.solution(states, (0.7, -0.2), 1.5)]
        back = [v.value for v in closed.solution(states, there, -1.5)]
        self.assertAlmostEqual(back[0], 0.7, places=13)
        self.assertAlmostEqual(back[1], -0.2, places=12)

    def test_square_root_diffusion(self) -> None:
        """Mean, variance and stationary law of a known process."""
        # dr = k (m - r) dt + s r^(1/2) dW: mean and variance are known.
        k, m, s2 = F(3, 2), F(1, 25), F(9, 100)
        system = polynomial_system(
            lambda s: [k * (m - s[0])], ["r"], covariance_rate=lambda s: [[s2 * s[0]]]
        )
        closed = closed_observables(system, 2)
        self.assertTrue(closed.moments_exist)
        rate = [lambda s: s[0]]
        start, time = 0.09, 0.7
        a, b = math.exp(-1.5 * time), math.exp(-3.0 * time)
        ((variance,),) = closed.covariance(rate, (start,), time)
        exact = start * 0.06 * (a - b) + 0.04 * 0.03 * (1 - a) ** 2
        self.assertAlmostEqual(variance.value, exact, delta=1e-17)
        self.assertLess(variance.error, 1e-18)
        square = closed.stationary_mean(lambda s: s[0] ** 2)
        self.assertEqual(square - m**2, m * s2 / (2 * k))
        with self.assertRaises(ValueError):
            closed.solution(rate, (start,), -1.0)

    def test_random_start(self) -> None:
        """Mean and covariance from a normal start."""
        # x' = -x, y' = -y + x^2 with a normal start: E y(t) = e^-t E y + ...
        system = polynomial_system(lambda s: [-s[0], -s[1] + s[0] ** 2], ["x", "y"])
        closed = closed_observables(system, 4)
        states = [lambda s: s[0], lambda s: s[1]]
        start = normal_start((0.3, -0.4), ((0.2, 0.05), (0.05, 0.1)))
        e = math.exp(-0.8)
        first = [v.value for v in closed.solution(states, start, 0.8)]
        self.assertAlmostEqual(first[0], 0.3 * e, places=14)
        self.assertAlmostEqual(
            first[1], -0.4 * e + (0.2 + 0.09) * (e - e * e), places=14
        )
        table = closed.covariance(states, start, 0.8)
        # cov(x, y) = e cov(x, e y + (e - e^2) x^2) with cov(x, x^2) = 2 m var.
        wanted = e * (e * 0.05 + (e - e * e) * 2 * 0.3 * 0.2)
        self.assertAlmostEqual(table[0][1].value, wanted, places=14)
        self.assertEqual(table[0][1], table[1][0])
        with self.assertRaises(ValueError):
            normal_start((0.0, 0.0), ((1.0, 0.1), (0.2, 1.0)))

    def test_moments_of_a_normal_law(self) -> None:
        """Moments by hand for two correlated states."""
        moment = normal_start((F(1, 2), 0), ((F(1, 3), F(1, 6)), (F(1, 6), 2)))
        self.assertEqual(moment((2, 0)), F(1, 3) + F(1, 4))
        self.assertEqual(moment((4, 0)), 3 * F(1, 9) + 6 * F(1, 3) / 4 + F(1, 16))
        # E x^2 y^2 = P11 P22 + 2 P12^2 + m^2 P22.
        self.assertEqual(moment((2, 2)), F(2, 3) + F(2, 36) + F(1, 2))
        with self.assertRaisesRegex(ValueError, "additional variables"):
            moment((1, 0, 0))

    def test_independent_states(self) -> None:
        """Moments of a product law and their use."""
        # x uniform on (0, 1), y exponential: E x^2 y^3 = 6/3.
        start = independent_start([lambda k: F(1, k + 1), math.factorial])
        self.assertEqual(start((2, 3)), 2)
        self.assertEqual(start((0, 0)), 1)
        system = polynomial_system(lambda s: [-s[0], -s[1] + s[0] ** 2], ["x", "y"])
        closed = closed_observables(system, 2)
        (value,) = closed.solution([lambda s: s[1]], start, 0.5)
        e = math.exp(-0.5)
        self.assertAlmostEqual(value.value, e + (e - e * e) / 3, places=15)

    def test_observables_outside_of_the_set(self) -> None:
        """Membership is decided and others are refused."""
        closed = closed_observables(
            polynomial_system(lorenz(10, 28, 20), "x y z".split()), 2
        )
        self.assertIn(lambda s: 3 * s[0] ** 2 - 60 * s[2] + 5, closed)
        self.assertNotIn(lambda s: s[0], closed)
        with self.assertRaisesRegex(ValueError, "not in the closed set"):
            closed.solution([lambda s: s[0]], (1.0, 1.0, 1.0), 1.0)

    def test_growth_that_does_not_prove_finite_moments(self) -> None:
        """A cubic term is reported."""
        system = polynomial_system(
            lambda s: [-s[0], -s[1] - s[1] ** 3], 2, noise=lambda s: [[1], [0]]
        )
        self.assertFalse(closed_observables(system, 2).moments_exist)

    def test_start_with_an_enclosure(self) -> None:
        """Additional variables enter with interval arithmetic."""
        # Sine and cosine of an angle that grows with constant speed.
        system = polynomial_system(
            lambda s: [0 * s[0] + 2], ["a"], extra=[lambda s: admath.sin(s[0])]
        )
        closed = closed_observables(system, 1)
        for k in range(20):
            start = 0.05 + 0.07 * k
            (value,) = closed.solution([lambda s: admath.sin(s[0])], (start,), 1.1)
            exact = rational_sine(F(start) + 2 * F(1.1))
            self.assertLessEqual(abs(F(value.value) - exact), F(value.error))
            self.assertLess(value.error, 1e-14)


class ConservedQuantityTests(unittest.TestCase):
    """Conserved quantities of known systems."""

    def check(self, rhs, names, degree, count, start=None, **options):
        """Count the quantities and follow them along a solution."""
        system = polynomial_system(rhs, names)
        found = conserved_quantities(system, degree, **options)
        self.assertEqual(found.independent, count)
        if start is not None:
            end = moved(rhs, start, 1.3)
            for item in found.quantities:
                first = item(start)
                self.assertAlmostEqual(
                    item(end), first, delta=1e-10 * (1 + abs(first)), msg=item.text
                )
        return found

    def test_kepler(self) -> None:
        """The motion around a center has the expected form and quantities."""
        found = self.check(
            kepler, "x y z u v w".split(), 3, 5, (1.0, 0.2, -0.1, 0.1, 0.9, 0.3)
        )
        self.assertEqual(len(found), 7)
        self.assertIn("u^2 + v^2 + w^2 - 2*w1", found.written())
        self.assertIn("x*v - y*u", found.written())
        self.assertIn("x*v^2 + x*w^2 - y*u*v - z*u*w - x*w1", found.written())

    def test_tops(self) -> None:
        """Three heavy tops with three, four and four quantities."""
        names = "a b c p q r".split()
        start = (0.4, -0.3, 0.8, 0.6, 0.0, 0.8)
        self.check(heavy_top([F(3), F(2), F(1)], [F(1), 0, 0]), names, 4, 3, start)
        self.check(heavy_top([F(2), F(2), F(1)], [0, 0, F(1)]), names, 2, 4, start)
        special = self.check(
            heavy_top([F(2), F(2), F(1)], [F(1), 0, 0]), names, 4, 4, start
        )
        self.assertEqual(max(q.polynomial.degree for q in special.quantities), 4)

    def test_quantity_on_one_level_only(self) -> None:
        """A quantity that exists on a level is found there."""
        # The top of Goryachev and Chaplygin has a cubic quantity on the level zero.
        system = polynomial_system(
            heavy_top([F(4), F(4), F(1)], [F(1), 0, 0]), "a b c p q r".split()
        )
        self.assertEqual(conserved_quantities(system, 3).independent, 3)
        area = system.polynomial(
            lambda s: 4 * s[0] * s[3] + 4 * s[1] * s[4] + s[2] * s[5]
        )
        level = conserved_quantities(system.restricted({area: 0}), 3)
        self.assertIn("a^2*c + b^2*c - a*r", level.written())
        with self.assertRaises(ValueError):
            system.restricted({system.polynomial(lambda s: s[0]): 0})

    def test_other_systems(self) -> None:
        """A lattice, particles in the plane, three bodies and a pendulum."""
        self.check(toda, "a b c d e f".split(), 3, 4, (0.3, 0.5, 0.7, 0.1, -0.2, 0.4))
        for e, count in ((F(-1), 1), (F(1), 2), (F(6), 2)):
            self.check(
                henon_heiles(e), "x y u v".split(), 4, count, (0.1, 0.2, 0.1, -0.1)
            )
        self.check(
            three_bodies(F(1, 82)),
            "x y z u v w".split(),
            3,
            1,
            (0.8, 0.1, 0.05, 0.0, 0.3, 0.1),
        )
        self.check(lambda s: [s[1], -admath.sin(s[0])], ["q", "p"], 3, 1, (0.5, 0.2))

    def test_vortices(self) -> None:
        """Impulses of point vortices."""
        # Two components of the impulse and the angular impulse; the energy has
        # logarithms of the distances.
        rhs = vortices([F(1), F(2), F(-1)])
        names = "x1 x2 x3 y1 y2 y3".split()
        start = (0.0, 1.0, 0.3, 0.0, 0.2, 1.1)
        self.check(rhs, names, 2, 3, start)

    def test_logarithms(self) -> None:
        """Populations and an epidemic."""
        populations = self.check(
            lambda s: [s[0] * (F(2, 3) - F(4, 3) * s[1]), s[1] * (s[0] - 1)],
            ["x", "y"],
            2,
            1,
            (1.5, 0.7),
        )
        self.assertEqual(populations.written(), ("log|x| + 2/3*log|y| - x - 4/3*y",))
        epidemic = self.check(
            lambda s: [
                -F(3, 10) * s[0] * s[1],
                F(3, 10) * s[0] * s[1] - F(1, 10) * s[1],
                F(1, 10) * s[1],
            ],
            ["S", "I", "R"],
            2,
            2,
            (0.99, 0.01, 0.0),
        )
        self.assertEqual(epidemic.written(), ("S + I + R", "log|S| + 3*R"))

    def test_given_factors(self) -> None:
        """A factor is used if it divides its rate of change."""

        # x^2 + y^2 - 1 divides its rate of change on the plane with a limit cycle.
        def rhs(s):
            r2 = s[0] ** 2 + s[1] ** 2
            return [-s[1] + s[0] * (r2 - 1), s[0] + s[1] * (r2 - 1), -2 * r2 + 0 * s[2]]

        system = polynomial_system(rhs, "x y z".split())
        self.assertEqual(conserved_quantities(system, 2).independent, 0)
        found = conserved_quantities(
            system, 2, factors=[lambda s: s[0] ** 2 + s[1] ** 2 - 1]
        )
        self.assertEqual(found.written(), ("log|x^2 + y^2 - 1| + z",))
        with self.assertRaisesRegex(ValueError, "does not divide"):
            conserved_quantities(system, 2, factors=[lambda s: s[0]])

    def test_products_are_not_listed_again(self) -> None:
        """Higher degrees give no new quantities."""
        found = conserved_quantities(polynomial_system(kepler, 6), 5)
        self.assertEqual(len(found), 7)
        self.assertEqual(found.dimension, 29)

    def test_powers_of_the_energy_are_not_new(self) -> None:
        """A spring that becomes stiffer keeps its energy, and nothing else."""
        spring = polynomial_system(lambda s: [s[1], -s[0] - s[0] ** 3], ["q", "p"])
        found = conserved_quantities(spring, 8)
        # The constant, the energy and its square are kept.
        self.assertEqual(found.dimension, 3)
        self.assertEqual(len(found), 1)

    def test_noise_is_refused(self) -> None:
        """All searches refuse noise."""
        system = polynomial_system(lambda s: [-s[0]], 1, noise=lambda s: [[1]])
        for function in (conserved_quantities, symmetries):
            with self.assertRaises(ValueError):
                function(system, 1)
        with self.assertRaises(ValueError):
            sign_symmetries(system)


class SymmetryTests(unittest.TestCase):
    """Transformations of solutions."""

    def test_third_law_of_kepler(self) -> None:
        """Lengths, speeds and times scale as they must."""
        system = polynomial_system(kepler, "x y z u v w".split())
        found = symmetries(system)
        self.assertEqual(len(found), 4)
        self.assertEqual(sorted(found.time_scales), [0, 0, 0, F(3, 2)])
        self.assertEqual(
            found.written()[0],
            "x*d/dx + y*d/dy + z*d/dz - 1/2*u*d/du - 1/2*v*d/dv - 1/2*w*d/dw",
        )
        self.assertEqual(familiar_name(found.algebra), "so(3) + R")
        # Lengths times 4, times times 8, speeds divided by 2.
        start = (1.0, 0.2, -0.1, 0.1, 0.9, 0.3)
        larger = [4 * v for v in start[:3]] + [v / 2 for v in start[3:]]
        end, other = moved(kepler, start, 0.7), moved(kepler, larger, 5.6)
        for k in range(6):
            scale = 4 if k < 3 else 0.5
            self.assertAlmostEqual(other[k], scale * end[k], places=11)
        self.assertEqual(len(symmetries(system, time_scaling=False)), 3)

    def test_linear_systems(self) -> None:
        """Matrices that commute with a given one."""
        # The matrices that commute with A: for different eigenvalues n of them, for
        # n oscillators of one frequency the complex matrices.
        plain = polynomial_system(lambda s: [s[0], 2 * s[1], 5 * s[2]], 3)
        self.assertEqual(len(symmetries(plain, time_scaling=False)), 3)
        three = polynomial_system(lambda s: [*s[3:], *(-v for v in s[:3])], 6)
        found = symmetries(three, time_scaling=False)
        self.assertEqual(len(found), 18)
        parts = classify(found.algebra)
        self.assertEqual((parts.type, parts.radical), (("A2", "A2"), 2))

    def test_fields_of_degree_two(self) -> None:
        """Quadratic fields need not form a finite algebra."""
        found = symmetries(polynomial_system(lambda s: [s[1], 0 * s[0]], 2), 2)
        self.assertEqual(len(found), 6)
        self.assertIsNone(found.algebra)

    def test_no_continuous_symmetry(self) -> None:
        """Two systems without any."""
        for rhs, size in ((lorenz(10, 28, F(8, 3)), 3), (three_bodies(F(1, 82)), 6)):
            self.assertEqual(len(symmetries(polynomial_system(rhs, size))), 0)

    def test_signs_against_all_patterns(self) -> None:
        """All patterns of signs are tried."""
        cases = [
            (lorenz(10, 28, F(8, 3)), 3),
            (three_bodies(F(1, 82)), 6),
            (kepler, 6),
            (lambda s: [s[1], -admath.sin(s[0]) - s[0] ** 3], 2),
            (lambda s: [s[1], admath.exp(-s[0]) - 1], 2),
            (lambda s: [s[1] * admath.cos(s[0]), admath.sin(s[0])], 2),
            (lambda s: [s[1] * admath.tanh(s[0]), admath.log(1 + s[1] ** 2)], 2),
            (lambda s: [s[1] / s[0], s[0] * admath.atan2(s[1], 1 + s[0] ** 2)], 2),
        ]
        random_ = random.Random(2)
        for rhs, size in cases:
            point = [random_.uniform(0.2, 0.9) for _ in range(size)]
            rates = rhs(point)
            wanted = set()
            for signs in itertools.product((1, -1), repeat=size):
                other = rhs([d * v for d, v in zip(signs, point, strict=True)])
                for direction in (1, -1):
                    if all(
                        abs(b - direction * d * a) < 1e-12
                        for a, b, d in zip(rates, other, signs, strict=True)
                    ):
                        wanted.add((signs, direction == -1))
            span = {((1,) * size, False)}
            for item in sign_symmetries(polynomial_system(rhs, size)):
                span |= {
                    (
                        tuple(a * b for a, b in zip(s, item.signs, strict=True)),
                        r != item.reverses_time,
                    )
                    for s, r in span
                }
            self.assertEqual(span, wanted)


class PoissonTests(unittest.TestCase):
    """Brackets and hidden symmetries."""

    def test_hidden_symmetry_of_kepler(self) -> None:
        """Three algebras for three signs of the energy."""
        bracket = canonical_bracket("xyz", "uvw")
        system = bracket.system(kepler_energy)
        plain = polynomial_system(kepler, "x y z u v w".split())
        self.assertEqual(
            [system.written(p) for p in system.rates],
            [plain.written(p) for p in plain.rates],
        )
        found = conserved_quantities(system, 3)
        with self.assertRaisesRegex(ValueError, "fix the values"):
            conserved_algebra(bracket, found)
        for energy, name in ((F(-1, 2), "so(4)"), (0, "se(3)"), (2, "so(3,1)")):
            algebra = conserved_algebra(bracket, found, {kepler_energy: energy})
            self.assertEqual(familiar_name(algebra), name)

    def test_oscillator(self) -> None:
        """Nine quadratic quantities in space."""
        bracket = canonical_bracket("xyz", "uvw")
        system = bracket.system(lambda s: sum(v * v for v in s) / 2)
        algebra = conserved_algebra(bracket, conserved_quantities(system, 2))
        self.assertEqual(algebra.dimension, 9)
        self.assertEqual(familiar_name(algebra), "su(3) + R")

    def test_constants_become_a_basis_vector(self) -> None:
        """Position and momentum give the algebra of Heisenberg."""
        # Without an energy position and momentum are conserved, and {x, p} = 1.
        bracket = canonical_bracket(["x"], ["p"])
        system = bracket.system(lambda s: 0 * s[0])
        algebra = conserved_algebra(bracket, conserved_quantities(system, 1))
        self.assertEqual(algebra.names, ("q1", "q2", "one"))
        self.assertEqual(familiar_name(algebra), "heis(1)")

    def test_rigid_body(self) -> None:
        """The equations of Euler from a bracket."""
        bracket = lie_poisson_bracket(named_algebra("so(3)"), "abc", sign=-1)
        system = bracket.system(lambda s: s[0] ** 2 / 2 + s[1] ** 2 / 4 + s[2] ** 2 / 6)
        self.assertEqual(
            [system.written(p) for p in system.rates],
            ["-1/6*b*c", "2/3*a*c", "-1/2*a*b"],
        )
        found = conserved_quantities(system, 3)
        self.assertEqual(found.independent, 2)
        self.assertTrue(conserved_algebra(bracket, found).is_abelian)

    def test_wrong_brackets(self) -> None:
        """Both rules of a bracket are checked."""
        with self.assertRaisesRegex(ValueError, "Jacobi"):
            poisson_bracket(
                lambda s: [
                    [0, s[2], -s[1]],
                    [-s[2], 0, s[0] + s[1] * s[2]],
                    [s[1], -s[0] - s[1] * s[2], 0],
                ],
                "abc",
            )
        with self.assertRaisesRegex(ValueError, "antisymmetric"):
            poisson_bracket(lambda s: [[0, s[0]], [s[0], 0]], "ab")
        with self.assertRaises(ValueError):
            canonical_bracket("xy", "u")
        with self.assertRaises(ValueError):
            lie_poisson_bracket(named_algebra("so(3)"), "ab")


if __name__ == "__main__":
    unittest.main()
