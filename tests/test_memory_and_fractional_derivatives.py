"""Derivatives of any order, equations with memory, and memory as states."""

import cmath
import math
import random
import unittest

from uncertis.dynamics.reduction import (
    LinearSystem,
    balanced_truncation,
    memory_states,
    with_memory,
)
from uncertis.numerics.fractional import (
    fractional_derivative,
    fractional_integral,
    mittag_leffler,
    sampled_derivative,
    solve_fractional,
)

G = math.gamma


def _series(z, a, b=1.0):
    """Return the power series, for arguments without cancellation."""
    terms, k = [], 0
    while True:
        x = a * k + b
        terms.append(complex(z) ** k * math.exp(-math.lgamma(x)))
        if k > 5 and abs(terms[-1]) < 1e-18 * abs(sum(terms)):
            return complex(
                math.fsum(t.real for t in terms), math.fsum(t.imag for t in terms)
            )
        k += 1


class MittagLefflerTests(unittest.TestCase):
    """The function that takes the place of the exponential."""

    def test_known_functions(self):
        """Exponential, cosine, error function and their relatives."""
        for x in (0.0, 1e-8, 0.3, 2.0, 7.0, 25.0):
            self.assertEqual(mittag_leffler(-x, 1.0), math.exp(-x))
            for known, found in (
                (math.cos(math.sqrt(x)), mittag_leffler(-x, 2.0)),
                (math.cosh(math.sqrt(x)), mittag_leffler(x, 2.0)),
                (
                    math.sin(math.sqrt(x)) / math.sqrt(x) if x else 1.0,
                    mittag_leffler(-x, 2.0, 2.0),
                ),
                (math.expm1(x) / x if x else 1.0, mittag_leffler(x, 1.0, 2.0)),
            ):
                self.assertAlmostEqual(found, known, delta=4e-15 * max(1.0, abs(known)))
        for x in (0.1, 1.0, 4.0):
            known = math.exp(x * x) * math.erfc(x)
            self.assertAlmostEqual(mittag_leffler(-x, 0.5) / known, 1.0, places=13)

    def test_series(self):
        """The contour agrees with the power series where that has no cancellation."""
        rng = random.Random(1)
        for _ in range(200):
            a, b = rng.uniform(0.2, 2.0), rng.uniform(0.1, 9.0)
            z = rng.uniform(0.0, 1.5) ** a
            known = _series(z, a, b).real
            self.assertAlmostEqual(mittag_leffler(z, a, b) / known, 1.0, places=12)
            z *= cmath.exp(1j * rng.uniform(-math.pi, math.pi)) / 3.0
            known = _series(z, a, b)
            found = mittag_leffler(z, a, b)
            self.assertIsInstance(found, complex)
            self.assertLess(abs(found - known), 1e-13 * max(1.0, abs(known)))

    def test_long_times(self):
        """For large negative arguments the function falls like a power."""
        for a in (0.1, 0.5, 0.9, 1.3):
            for x in (1e8, 1e12):
                first = 1.0 / (x * G(1.0 - a))
                second = -1.0 / (x * x * G(1.0 - 2.0 * a)) if a != 0.5 else 0.0
                self.assertAlmostEqual(
                    mittag_leffler(-x, a) / (first + second), 1.0, places=12
                )
                # With equal parameters the first term is zero.
                self.assertAlmostEqual(
                    mittag_leffler(-x, a, a) * x * x * -G(-a), 1.0, delta=1e-6
                )

    def test_recurrence(self):
        """``E_b(z) = 1/Gamma(b) + z E_(a + b)(z)`` for all sizes and directions."""
        rng = random.Random(2)
        for _ in range(200):
            a, b = rng.uniform(0.05, 2.0), rng.uniform(0.1, 4.0)
            z = 10.0 ** rng.uniform(-3.0, 1.5) * cmath.exp(1j * rng.uniform(-3.1, 3.1))
            if abs(z) ** (1.0 / a) > 100.0 and abs(cmath.phase(z)) < 1.7 * a:
                continue
            left = mittag_leffler(z, a, b)
            right = 1.0 / G(b) + z * mittag_leffler(z, a, a + b)
            size = max(abs(left), 1.0 / G(b), abs(right - 1.0 / G(b)))
            self.assertLess(abs(left - right), 1e-12 * size)

    def test_refusals(self):
        """Parameters out of range and results that are too large."""
        for arguments in (
            (1.0, 0.0),
            (1.0, 2.5),
            (1.0, 1.0, 0.0),
            (math.inf, 0.5),
            (1.0, math.nan),
        ):
            with self.assertRaises(ValueError):
                mittag_leffler(*arguments)
        for arguments in ((10.0, 0.1), (1000.0, 1.0), (1e6, 2.0)):
            with self.assertRaises(OverflowError):
                mittag_leffler(*arguments)
        self.assertEqual(mittag_leffler(0.0, 0.7, 3.0), 0.5)


class DerivativeTests(unittest.TestCase):
    """Integrals and derivatives of functions and of samples."""

    def test_powers(self):
        """Closed forms for powers of the time."""
        for order in (0.1, 0.5, 0.9):
            for power in (1, 2, 5):

                def function(t, power=power):
                    return (t - 1.0) ** power

                t = 3.0
                known = G(power + 1.0) / G(power + 1.0 - order) * 2.0 ** (power - order)
                for kind in ("caputo", "riemann-liouville"):
                    found = fractional_derivative(
                        function, order, t, start=1.0, kind=kind
                    )
                    self.assertAlmostEqual(found / known, 1.0, places=12)
                known = G(power + 1.0) / G(power + 1.0 + order) * 2.0 ** (power + order)
                found = fractional_integral(function, order, t, start=1.0)
                self.assertAlmostEqual(found / known, 1.0, places=12)

    def test_constant(self):
        """Only one of the derivatives of a constant is zero."""
        self.assertEqual(fractional_derivative(lambda t: 5.0, 0.4, 2.0), 0.0)
        found = fractional_derivative(lambda t: 5.0, 0.4, 2.0, kind="riemann-liouville")
        self.assertAlmostEqual(found, 5.0 * 2.0**-0.4 / G(0.6), places=13)

    def test_there_and_back(self):
        """The derivative undoes the integral of the same order."""

        def once(t):
            return fractional_integral(math.cos, 0.3, t)

        # The integral behaves like a power at zero, so the rule needs more nodes.
        found = fractional_derivative(once, 0.3, 2.0, nodes=200)
        self.assertAlmostEqual(found, math.cos(2.0), places=4)
        twice = fractional_integral(math.exp, 1.7, 1.5)
        self.assertAlmostEqual(
            twice, 1.5**1.7 * mittag_leffler(1.5, 1.0, 2.7), places=12
        )

    def test_samples(self):
        """The sum of Grunwald converges like the step."""
        order, end = 0.3, 2.0
        known = {
            "caputo": 2.0**0.7 * mittag_leffler(2.0, 1.0, 1.7),
            "riemann-liouville": 2.0**-0.3 * mittag_leffler(2.0, 1.0, 0.7),
        }
        for kind, value in known.items():
            errors = []
            for count in (200, 400):
                h = end / count
                found = sampled_derivative(
                    [math.exp(k * h) for k in range(count + 1)], h, order, kind=kind
                )
                errors.append(abs(found.values[-1] - value))
            self.assertLess(errors[1], 0.01)
            self.assertAlmostEqual(errors[0] / errors[1], 2.0, delta=0.05)

    def test_noise(self):
        """The gains are the deviations of the derivative of pure noise."""
        rng = random.Random(3)
        count, runs = 12, 20000
        for kind in ("caputo", "riemann-liouville"):
            gains = sampled_derivative([1.0] * count, 0.1, 0.6, kind=kind).gains
            squares = [0.0] * count
            for _ in range(runs):
                noise = [rng.gauss(0.0, 1.0) for _ in range(count)]
                values = sampled_derivative(noise, 0.1, 0.6, kind=kind).values
                squares = [s + v * v for s, v in zip(squares, values, strict=True)]
            for total, gain in zip(squares, gains, strict=True):
                self.assertAlmostEqual(math.sqrt(total / runs), gain, delta=0.03 * 5.6)
        # Samples that start at zero still have a noisy start.
        zero = sampled_derivative([0.0, 1.0, 2.0], 0.1, 0.6).gains
        one = sampled_derivative([1.0, 2.0, 3.0], 0.1, 0.6).gains
        self.assertEqual(zero, one)

    def test_refusals(self):
        """Orders, times and kinds out of range."""
        for order in (0.0, 1.0, 1.5, -0.2):
            with self.assertRaises(ValueError):
                fractional_derivative(math.exp, order, 1.0)
        with self.assertRaises(ValueError):
            fractional_derivative(math.exp, 0.5, 0.0)
        with self.assertRaises(ValueError):
            fractional_derivative(math.exp, 0.5, 1.0, kind="weyl")
        with self.assertRaises(ValueError):
            fractional_integral(math.exp, 0.5, 1.0, start=2.0)
        with self.assertRaises(ValueError):
            sampled_derivative([], 0.1, 0.5)
        with self.assertRaises(ValueError):
            sampled_derivative([1.0], 0.1, 1.5)


class EquationTests(unittest.TestCase):
    """Equations in which every component has its own order."""

    def test_relaxation(self):
        """The function of Mittag-Leffler solves the linear equation."""
        for order in (0.1, 0.45, 0.8, 1.0):
            for rate in (-1.0, -20.0):
                found = solve_fractional(
                    lambda t, x, rate=rate: [rate * x[0]], order, [2.0], 2.0
                )
                self.assertLess(found.error, 1e-9 * 2.0)
                for t in (0.0, 1e-6, 0.01, 0.4, 1.3, 2.0):
                    known = 2.0 * mittag_leffler(rate * t**order, order)
                    self.assertAlmostEqual(found(t)[0], known, delta=1e-9)

    def test_nonlinear_equation(self):
        """The usual example with a known solution."""
        for a in (0.25, 0.5, 0.8):

            def right(t, x, a=a):
                return [
                    G(9.0) / G(9.0 - a) * t ** (8.0 - a)
                    - 3.0 * G(5.0 + a / 2.0) / G(5.0 - a / 2.0) * t ** (4.0 - a / 2.0)
                    + 2.25 * G(a + 1.0)
                    + (1.5 * t ** (a / 2.0) - t**4) ** 3
                    - abs(x[0]) ** 1.5
                ]

            found = solve_fractional(right, a, [0.0], 1.0)
            for k in range(21):
                t = k / 20
                known = t**8 - 3.0 * t ** (4.0 + a / 2.0) + 2.25 * t**a
                self.assertAlmostEqual(found(t)[0], known, delta=1e-9)

    def test_spring_with_memory(self):
        """A mass on a spring with a term of order one half, by partial fractions."""
        c, k = 0.6, 4.0
        roots = _roots(lambda w: w**4 + c * w + k, lambda w: 4.0 * w**3 + c, 4)

        def exact(t):
            # The transform is ``(w^3 + c)/(w (w^4 + c w + k))`` for ``w^2 = s``.
            total = c / k / G(0.5)
            for w in roots:
                share = (w**3 + c) / (w * (4.0 * w**3 + c))
                total += share * mittag_leffler(w * t**0.5, 0.5, 0.5)
            return total.real / t**0.5

        found = solve_fractional(
            lambda t, x: [x[1], -c * x[2] - k * x[0], x[1]],
            [1.0, 1.0, 0.5],
            [1.0, 0.0, 0.0],
            10.0,
        )
        for t in (0.1, 1.0, 3.7, 10.0):
            self.assertAlmostEqual(found(t)[0], exact(t), delta=1e-9)

    def test_switched_load(self):
        """A load that is applied and taken away, at times that are named or not."""

        def exact(t, a):
            total = mittag_leffler(-(t**a), a)
            for since, sign in ((t - 0.7, 1.0), (t - 1.4, -1.0)):
                if since > 0.0:
                    late = since**a
                    total += sign * late * mittag_leffler(-late, a, 1.0 + a)
            return total

        def right(t, x):
            return [float(0.7 <= t < 1.4) - x[0]]

        for a in (0.3, 0.8):
            found = solve_fractional(right, a, [1.0], 2.0, switches=[0.7, 1.4])
            for t in (0.0, 0.3, 0.7, 0.7 + 1e-9, 0.71, 1.0, 1.4, 1.4 + 1e-6, 1.7, 2.0):
                self.assertAlmostEqual(found(t)[0], exact(t, a), delta=1e-9)
        with self.assertRaises(ArithmeticError):
            solve_fractional(right, 0.8, [1.0], 2.0, largest=16)
        for switches in ([0.0], [1.4, 0.7], [2.0]):
            with self.assertRaises(ValueError):
                solve_fractional(right, 0.8, [1.0], 2.0, switches=switches)

    def test_refusals(self):
        """Solutions without limit are reported, not returned."""
        with self.assertRaises(ArithmeticError):
            solve_fractional(lambda t, x: [x[0] ** 2], 0.7, [1.0], 2.0, largest=16)
        with self.assertRaises(ArithmeticError):
            solve_fractional(lambda t, x: [-1e6 * x[0]], 0.7, [1.0], 2.0, largest=4)
        for orders, start in (
            (1.2, [1.0]),
            (0.0, [1.0]),
            ([0.5, 0.5], [1.0]),
            (0.5, []),
        ):
            with self.assertRaises(ValueError):
                solve_fractional(lambda t, x: list(x), orders, start, 1.0)
        found = solve_fractional(lambda t, x: [-x[0]], 0.5, [1.0], 1.0)
        with self.assertRaises(ValueError):
            found(1.5)


class MemoryStatesTests(unittest.TestCase):
    """Ordinary states that remember like a power."""

    def test_bound(self):
        """The error in the band is below the bound, and not far below."""
        rng = random.Random(4)
        for _ in range(40):
            order, goal = rng.uniform(0.02, 0.98), 10.0 ** rng.uniform(-9.5, -1.2)
            low = 10.0 ** rng.uniform(-6.0, 3.0)
            high = low * 10.0 ** rng.uniform(0.3, 8.0)
            memory = memory_states(order, (low, high), goal)
            worst = max(
                abs(memory.transfer(1j * w) * (1j * w) ** order - 1.0)
                for w in (low * (high / low) ** (k / 200) for k in range(201))
            )
            self.assertLessEqual(worst, memory.error)
            self.assertLessEqual(memory.error, goal)
            self.assertGreater(worst, 0.5 * memory.error)
            self.assertGreater(min(memory.weights), 0.0)
            self.assertGreaterEqual(memory.direct, 0.0)

    def test_number_of_states(self):
        """Six decades with four digits need two dozen states."""
        self.assertEqual(len(memory_states(0.5, (1e-2, 1e4), 1e-4).rates), 23)

    def test_system_with_memory(self):
        """Response, small model and noise of a mass on rubber."""
        c, k, order = 0.6, 4.0, 0.5
        base = LinearSystem([[0.0, 1.0], [-k, 0.0]], [[0.0], [1.0]], [[1.0, 0.0]])
        memory = memory_states(1.0 - order, (1e-3, 1e4), 1e-5)
        full = with_memory(base, memory, [[0.0], [-c]], [[0.0, 1.0]])
        self.assertEqual(full.size, 2 + len(memory.rates))

        def exact(w):
            s = 1j * w
            return 1.0 / (s * s + c * s**order + k)

        places = [10.0 ** (0.05 * j) for j in range(-60, 81)]
        for w in places:
            loop = abs(c * (1j * w) ** order * exact(w))
            allowed = abs(exact(w)) * memory.error * loop / (1.0 - memory.error * loop)
            found = full.transfer(1j * w)[0][0]
            self.assertLessEqual(abs(found - exact(w)), allowed + 1e-14)
        small = balanced_truncation(full, tolerance=1e-3)
        self.assertLessEqual(small.order, 8)
        for w in places:
            self.assertLess(abs(small.model.transfer(1j * w)[0][0] - exact(w)), 1.05e-3)
        # The variance is the integral of the squared response over all frequencies.
        step = 1e-3
        grid = [abs(exact((j + 0.5) * step)) ** 2 for j in range(40000)]
        rest = 1.0 / (3.0 * 40.0**3)
        variance = (math.fsum(grid) * step + rest) / math.pi
        low, high = full.noise_deviation()[0]
        self.assertLess(high - low, 1e-6)
        self.assertAlmostEqual(low, math.sqrt(variance), delta=1e-5)

    def test_two_signals(self):
        """Two memories, a mass matrix, and one memory for each of them."""
        base = LinearSystem(
            [[-1.0, 0.2], [0.0, -2.0]],
            [[1.0], [1.0]],
            [[1.0, 1.0]],
            mass=[[2.0, 0.0], [0.0, 1.0]],
        )
        memory = memory_states(0.3, (1e-3, 1e3), 1e-6)
        into, seen = [[-0.5, 0.0], [0.0, -0.7]], [[1.0, 0.0], [1.0, 1.0]]
        full = with_memory(base, memory, into, seen)
        s = 0.8j
        p = s**-0.3
        # ``(s M - A - p E F) x = B`` for two unknowns.
        a = [
            [2.0 * s + 1.0 + 0.5 * p, -0.2],
            [0.7 * p, s + 2.0 + 0.7 * p],
        ]
        det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
        known = (a[1][1] - a[0][1] + a[0][0] - a[1][0]) / det
        self.assertLess(abs(full.transfer(s)[0][0] - known), 1e-6)

    def test_refusals(self):
        """Orders, bands and shapes out of range."""
        for arguments in (
            (0.0, (1.0, 2.0)),
            (1.0, (1.0, 2.0)),
            (0.5, (2.0, 1.0)),
            (0.5, (0.0, 1.0)),
            (0.5, (1.0, 2.0), 1e-14),
        ):
            with self.assertRaises(ValueError):
                memory_states(*arguments)
        base = LinearSystem([[-1.0]], [[1.0]], [[1.0]])
        memory = memory_states(0.5, (1.0, 2.0), 0.01)
        for into, seen in (([[1.0, 1.0]], [[1.0]]), ([[1.0]], [[1.0, 2.0]]), ([], [])):
            with self.assertRaises(ValueError):
                with_memory(base, memory, into, seen)


def _roots(function, slope, count):
    """Return all roots of a polynomial by deflated steps of Newton."""
    found = []
    for j in range(count):
        w = 1.3 * cmath.exp(1j * (0.4 + 1.7 * j))
        for _ in range(200):
            value = function(w)
            step = value / (slope(w) - value * sum(1.0 / (w - r) for r in found))
            w -= step
            if abs(step) < 1e-15:
                break
        found.append(w)
    return found


if __name__ == "__main__":
    unittest.main()
