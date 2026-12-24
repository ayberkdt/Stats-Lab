"""Tests of operators on chosen functions: residuals, forecasts, densities and rates."""

from __future__ import annotations

import cmath
import math
import random
import unittest
from collections.abc import Callable, Sequence

from uncertis.dynamics.operators import (
    CompressedOperator,
    check_mode,
    delay_vectors,
    generator_operator,
    koopman_operator,
    rate_bounds,
)
from uncertis.dynamics.stochastic import DiffusionProcess
from uncertis.numerics import admath
from uncertis.numerics.quadrature.gauss import normal_gauss_rule, uniform_gauss_rule

State = Sequence[float]
Functions = Callable[[State], list[float]]


def harmonics(count: int) -> Functions:
    """Return one, and cosine and sine of the multiples of an angle."""
    return lambda x: (
        [1.0] + [f(k * x[0]) for k in range(1, count + 1) for f in (math.cos, math.sin)]
    )


def circle(points: int) -> list[tuple[float]]:
    """Return equally spaced angles, a rule that is exact for low harmonics."""
    return [(math.tau * k / points,) for k in range(points)]


def doubled(x: State) -> tuple[float]:
    """Return the image under the doubling of angles."""
    return ((2.0 * x[0]) % math.tau,)


def cat(x: State) -> tuple[float, float]:
    """Return the image under the cat map of the torus."""
    return ((2.0 * x[0] + x[1]) % 1.0, (x[0] + x[1]) % 1.0)


def mean_square(
    points: Sequence[State], weights: Sequence[float], gap: Callable[[State], float]
) -> float:
    """Return the root of the weighted mean of a square."""
    total = math.fsum(w * gap(x) ** 2 for x, w in zip(points, weights, strict=True))
    return math.sqrt(total / math.fsum(weights))


class ResidualTests(unittest.TestCase):
    """Eigenvalues are believed only with a small residual."""

    def test_rotation_with_a_foreign_function(self) -> None:
        """The spectrum is known: the seventh roots of one."""
        turn = math.tau / 7

        def functions(x: State) -> list[float]:
            """Return harmonics and a function outside of their span."""
            return [*harmonics(5)(x), math.exp(math.cos(x[0]))]

        found = koopman_operator(functions, circle(64), lambda x: (x[0] + turn,))
        roots = [cmath.exp(1j * turn * k) for k in range(7)]
        distances = [min(abs(m.value - r) for r in roots) for m in found.modes()]
        residuals = [m.residual for m in found.modes()]
        self.assertEqual(len(residuals), 12)
        self.assertLess(max(residuals[:11]), 1e-10)
        self.assertLess(max(distances[:11]), 1e-10)
        self.assertGreater(residuals[-1], 0.5)
        self.assertGreater(distances[-1], 0.3)
        self.assertLess(found.conservation_defect, 1e-10)

    def test_linear_map(self) -> None:
        """Products of the eigenvalues; a further function spoils only itself."""
        rng = random.Random(1)
        points = [(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)) for _ in range(200)]

        def functions(x: State) -> list[float]:
            """Return polynomials of degree two and one other function."""
            a, b = x
            return [1.0, a, b, a * a, a * b, b * b, math.sin(3.0 * a)]

        found = koopman_operator(
            functions, points, lambda x: (0.9 * x[0] + 0.2 * x[1], 0.5 * x[1])
        )
        exact = {1.0, 0.9, 0.5, 0.81, 0.45, 0.25}
        good = [m.value for m in found.modes() if m.residual < 1e-10]
        self.assertEqual(len(good), 6)
        for value in good:
            self.assertLess(min(abs(value - e) for e in exact), 1e-9)
        self.assertGreater(found.modes()[-1].residual, 1e-3)

    def test_maps_without_eigenfunctions(self) -> None:
        """Only the constant passes for the cat map and for the doubling map."""
        pairs = [(a, b) for a in range(-2, 3) for b in range(-2, 3) if (a, b) > (0, 0)]

        def plane(x: State) -> list[float]:
            """Return harmonics of the torus."""
            angles = [math.tau * (a * x[0] + b * x[1]) for a, b in pairs]
            return [1.0] + [f(v) for v in angles for f in (math.cos, math.sin)]

        grid = [((i + 0.5) / 17, (j + 0.5) / 17) for i in range(17) for j in range(17)]
        for found in (
            koopman_operator(plane, grid, cat),
            koopman_operator(harmonics(9), circle(64), doubled),
        ):
            for conserving in (False, True):
                passed = [
                    m.value
                    for m in found.modes(conserving=conserving)
                    if m.residual < 0.1
                ]
                self.assertEqual(len(passed), 1)
                self.assertAlmostEqual(abs(passed[0] - 1.0), 0.0, delta=1e-12)
            lower, upper = found.without_constants().least_residual(tolerance=0.05)
            self.assertGreater(lower, 0.4)
            self.assertLessEqual(lower, upper)

    def test_smallest_residual_of_a_chain(self) -> None:
        """For ``n`` functions that are moved along it is ``2 sin(pi/(2 n + 2))``."""
        for n in (1, 3, 5):
            found = koopman_operator(
                lambda x, n=n: [math.cos(2**k * x[0]) for k in range(n)],
                circle(2 ** (n + 2)),
                doubled,
            )
            exact = 2.0 * math.sin(math.pi / (2 * n + 2))
            lower, upper = found.least_residual(tolerance=0.01)
            self.assertLessEqual(lower, exact + 1e-12)
            self.assertGreaterEqual(upper, exact - 1e-12)
            self.assertLess(upper - lower, 0.05 * exact + 0.02)
            mode = found.best_mode(cmath.exp(0.7j))
            floor = found.residual_floor(cmath.exp(0.7j))
            self.assertLessEqual(floor, mode.residual)
            self.assertGreater(floor, 0.9 * mode.residual)
            self.assertAlmostEqual(
                found.residual(mode.value, mode.coefficients),
                mode.residual,
                delta=1e-10,
            )

    def test_new_data(self) -> None:
        """The residual of the fit is too small, that on new data is not."""
        rng = random.Random(4)

        def step(x: State) -> tuple[float]:
            """Return the image under a chaotic map."""
            return (1.0 - 2.0 * x[0] * x[0],)

        def functions(x: State) -> list[float]:
            """Return powers up to eleven."""
            return [x[0] ** k for k in range(12)]

        def points(count: int) -> list[tuple[float]]:
            """Return points with the law that the map conserves."""
            return [(math.cos(math.pi * rng.random()),) for _ in range(count)]

        few = points(16)
        found = koopman_operator(functions, few, step)
        new = points(4000)
        image = [step(x) for x in new]
        worse = 0
        for mode in found.modes()[1:]:
            check = check_mode(found, mode, new, image)
            self.assertGreaterEqual(check.upper(0.99), check.residual)
            worse += check.residual > mode.residual
        self.assertGreaterEqual(worse, 9)
        exact = check_mode(found, found.modes()[0], new, image)
        self.assertLess(exact.upper(), 1e-9)

    def test_standard_error(self) -> None:
        """The upper bound holds in nearly all repetitions."""
        rng = random.Random(8)
        found = koopman_operator(harmonics(2), circle(16), doubled)
        mode = found.best_mode(cmath.exp(1j))
        exact, misses = mode.residual, 0
        for _ in range(100):
            new = [(math.tau * rng.random(),) for _ in range(200)]
            check = check_mode(found, mode, new, [doubled(x) for x in new])
            misses += check.upper(0.95) < exact
        self.assertLessEqual(misses, 14)

    def test_dependent_functions(self) -> None:
        """A function that depends on the others is dropped and reported."""
        points = [(0.1 * k,) for k in range(20)]
        found = koopman_operator(
            lambda x: [1.0, x[0], 2.0 + 3.0 * x[0], x[0] ** 2], points, lambda x: x
        )
        self.assertEqual(found.dropped, (2,))
        self.assertEqual(found.size, 3)
        given = [0.5, -1.0, 0.0, 2.0]
        back = found.combination(found.coordinates(given))
        for a, b in zip(back, given, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-10)
        self.assertGreater(found.dependence, 1.0)
        with self.assertRaises(ValueError):
            found.coordinates([0.0, 0.0, 1.0, 0.0])
        with self.assertRaises(ValueError):
            found.coordinates([1.0])

    def test_refusals(self) -> None:
        """Shapes, weights and values are checked."""
        points = [(0.0,), (1.0,), (2.0,)]
        with self.assertRaises(ValueError):
            koopman_operator(harmonics(1), points, points[:2])
        with self.assertRaises(ValueError):
            koopman_operator(harmonics(1), points, points, weights=[1.0, -1.0, 1.0])
        with self.assertRaises(ValueError):
            koopman_operator(harmonics(1), points, points, weights=[0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            koopman_operator(lambda x: [math.inf], points, points)
        with self.assertRaises(ValueError):
            koopman_operator(lambda x: [0.0], points, points)
        with self.assertRaises(ValueError):
            koopman_operator(harmonics(1), [], [])
        found = koopman_operator(lambda x: [1.0, x[0]], points, points)
        with self.assertRaises(ValueError):
            found.residual(1.0, [0.0, 0.0])
        with self.assertRaises(ValueError):
            found.forecast([1.0, 0.0], -1)
        with self.assertRaises(ValueError):
            check_mode(found, found.modes()[0], points, points, batches=5)
        with self.assertRaises(ValueError):
            check_mode(found, found.modes()[0], points, points, batches=2).upper(1.0)

    def test_delays(self) -> None:
        """States from one series; two delays describe an oscillation."""
        before, after = delay_vectors([1, 2, 3, 4, 5, 6], 3)
        self.assertEqual(before, [(3.0, 2.0, 1.0), (4.0, 3.0, 2.0), (5.0, 4.0, 3.0)])
        self.assertEqual(after[-1], (6.0, 5.0, 4.0))
        before, _ = delay_vectors([1, 2, 3, 4, 5, 6], 2, spacing=3)
        self.assertEqual(before, [(4.0, 1.0), (5.0, 2.0)])
        with self.assertRaises(ValueError):
            delay_vectors([1.0, 2.0], 2)
        wave = [math.sin(0.3 * k) for k in range(60)]
        found = koopman_operator(lambda x: list(x), *delay_vectors(wave, 2))
        for mode in found.modes():
            self.assertAlmostEqual(abs(cmath.phase(mode.value)), 0.3, delta=1e-9)
            self.assertLess(mode.residual, 1e-9)


class ForecastTests(unittest.TestCase):
    """The mean square error is below its bound."""

    def test_doubling_map(self) -> None:
        """Harmonics that leave the span are the error."""
        rng = random.Random(3)
        points = circle(128)
        found = koopman_operator(harmonics(12), points, doubled)
        for _ in range(10):
            g = [rng.gauss(0.0, 1.0) / (1 + k) for k in range(25)]
            for steps in (0, 1, 2, 5):
                forecast = found.forecast(g, steps)

                def gap(
                    x: State,
                    f: object = forecast,
                    n: int = steps,
                    c: list[float] = g,
                ) -> float:
                    """Return the error of the forecast at a state."""
                    later = x
                    for _ in range(n):
                        later = doubled(later)
                    exact = found.evaluate(c, later)
                    return float(exact - found.evaluate(f.coefficients, x))  # type: ignore[attr-defined]

                error = mean_square(points, [1.0] * 128, gap)
                self.assertLessEqual(error, forecast.error + 1e-12)
                if steps == 0:
                    self.assertEqual(forecast.error, 0.0)
                if steps == 1:
                    self.assertAlmostEqual(error, forecast.error, delta=1e-12)

    def test_diffusion(self) -> None:
        """Conditional means of a process of Ornstein and Uhlenbeck."""
        rate, noise = 1.5, 0.8
        variance = noise * noise / (2.0 * rate)
        nodes, weights = normal_gauss_rule(30)
        points = [(math.sqrt(variance) * x,) for x in nodes]
        process = DiffusionProcess(
            lambda t, x: [-rate * x[0]], lambda t, x: [[noise]], 1
        )

        def functions(x: Sequence[object]) -> list[object]:
            """Return powers and a sine."""
            return [1.0, *(x[0] ** k for k in range(1, 6)), admath.sin(x[0])]  # type: ignore[operator]

        found = generator_operator(functions, process, points, weights=weights)
        for time in (0.0, 0.1, 0.5, 3.0):
            forecast = found.forecast([0.0] * 6 + [1.0], time)
            shrink = math.exp(-rate * time)
            damping = math.exp(-0.5 * variance * (1.0 - shrink * shrink))

            def gap(
                x: State, a: float = shrink, b: float = damping, f: object = forecast
            ) -> float:
                """Return the error of the conditional mean at a state."""
                return float(found.evaluate(f.coefficients, x)) - b * math.sin(a * x[0])  # type: ignore[attr-defined]

            error = mean_square(points, weights, gap)
            self.assertLessEqual(error, forecast.error + 1e-12)
            self.assertLess(forecast.error, 2e-2)
        values = sorted(m.value.real for m in found.modes() if m.residual < 1e-9)
        for value, exact in zip(
            values, (-7.5, -6.0, -4.5, -3.0, -1.5, 0.0), strict=True
        ):
            self.assertAlmostEqual(value, exact, delta=1e-9)

    def test_oscillator(self) -> None:
        """A flow that conserves the measure has imaginary eigenvalues."""
        points = [
            (r * math.cos(t[0]), r * math.sin(t[0]))
            for r in (0.5, 1.0, 1.7)
            for t in circle(24)
        ]

        def functions(x: Sequence[float]) -> list[float]:
            """Return monomials up to degree two."""
            return [1.0, x[0], x[1], x[0] * x[1], x[0] ** 2, x[1] ** 2]

        found = generator_operator(
            functions, lambda x: [2.0 * x[1], -2.0 * x[0]], points
        )
        self.assertLess(found.conservation_defect, 1e-13)
        for conserving in (False, True):
            values = sorted(m.value.imag for m in found.modes(conserving=conserving))
            for value, exact in zip(values, (-4, -2, 0, 0, 2, 4), strict=True):
                self.assertAlmostEqual(value, exact, delta=1e-12)
        lower, upper = found.without_constants().least_residual(tolerance=0.05)
        self.assertLess(upper, 0.05)
        self.assertEqual(lower, 0.0)
        turned = found.forecast([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 0.4).coefficients
        self.assertAlmostEqual(turned[1], math.cos(0.8), delta=1e-12)
        self.assertAlmostEqual(turned[2], math.sin(0.8), delta=1e-12)
        with self.assertRaises(ValueError):
            found.forecast([1.0] * 6, -0.1)
        with self.assertRaises(ValueError):
            found.spectral_density([1.0] * 6, [0.0])
        with self.assertRaises(ValueError):
            check_mode(found, found.modes()[0], points, points)


class DensityTests(unittest.TestCase):
    """Smoothed densities against exact correlations."""

    def compare(
        self,
        found: CompressedOperator,
        g: list[float],
        correlations: list[float],
        *,
        invertible: bool,
    ) -> list[float]:
        """Check the bound for several kernels and return the largest bounds."""
        angles = [0.4 * k for k in range(9)]
        bounds = []
        # With a wide kernel the bound is close to the error.
        for width, order in ((0.5, 1), (0.3, 2), (0.3, 4), (2.5, 1)):
            density = found.spectral_density(
                g, angles, smoothing=width, order=order, invertible=invertible
            )
            for angle, value, error in zip(
                density.angles, density.values, density.errors, strict=True
            ):
                exact = 0.0
                for k in range(1, order + 1):
                    z = cmath.exp(complex(-k * width, -angle))
                    total = sum(z**n * c for n, c in enumerate(correlations))
                    share = (-1.0) ** (k - 1) * math.comb(order, k)
                    exact += share * (2.0 * total.real - correlations[0]) / math.tau
                self.assertLessEqual(abs(value - exact), error + 1e-13)
            bounds.append(max(density.errors))
        return bounds

    def test_doubling_map(self) -> None:
        """Correlations of a sum of harmonics that follow each other."""
        n = 6
        found = koopman_operator(
            lambda x: [math.cos(2**k * x[0]) for k in range(n)],
            circle(2 ** (n + 2)),
            doubled,
        )
        g = [2.0**-k for k in range(n)]
        correlations = [
            0.5 * math.fsum(g[i] * g[i + k] for i in range(n - k)) for k in range(n)
        ]
        self.compare(found, g, correlations, invertible=False)

    def test_cat_map(self) -> None:
        """For a map that can be inverted the bound is smaller."""
        chain = [(5, -8), (2, -3), (1, -1), (1, 0), (2, 1), (5, 3), (13, 8)]

        def functions(x: State) -> list[float]:
            """Return the harmonics of one orbit of frequencies."""
            return [math.cos(math.tau * (a * x[0] + b * x[1])) for a, b in chain]

        size = 47
        grid = [(i / size, j / size) for i in range(size) for j in range(size)]
        found = koopman_operator(functions, grid, cat)
        g = [0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0]
        simple = self.compare(found, g, [0.625, 0.25], invertible=False)
        double = self.compare(found, g, [0.625, 0.25], invertible=True)
        for a, b in zip(simple, double, strict=True):
            self.assertLess(b, 0.4 * a)

    def test_rotation_of_all_harmonics(self) -> None:
        """Four functions of an infinite chain; the second equation improves the bound.

        ``exp(cos x)`` contains every harmonic with a Bessel function as its size.
        """
        turn, n = math.sqrt(2.0), 64
        sizes = [
            sum(
                math.exp(math.cos(math.tau * j / n)) * math.cos(math.tau * j * k / n)
                for j in range(n)
            )
            / n
            for k in range(16)
        ]
        correlations = [
            2.0 * math.fsum(s * s * math.cos(k * m * turn) for k, s in enumerate(sizes))
            - sizes[0] ** 2
            for m in range(160)
        ]
        found = koopman_operator(
            lambda x: [math.exp(math.cos(x[0] + j * turn)) for j in range(-3, 1)],
            circle(n),
            lambda x: (x[0] + turn,),
        )
        g = [0.0, 0.0, 0.0, 1.0]
        simple = self.compare(found, g, correlations, invertible=False)
        double = self.compare(found, g, correlations, invertible=True)
        for a, b in zip(simple, double, strict=True):
            self.assertLess(b, 0.7 * a)

    def test_settings(self) -> None:
        """The order and the width have limits."""
        found = koopman_operator(harmonics(1), circle(8), lambda x: x)
        with self.assertRaises(ValueError):
            found.spectral_density([1.0, 0.0, 0.0], [0.0], order=9)
        with self.assertRaises(ValueError):
            found.spectral_density([1.0, 0.0, 0.0], [0.0], smoothing=0.0)


class RateTests(unittest.TestCase):
    """Bounds of rates contain the exact ones."""

    def check(
        self,
        found: CompressedOperator,
        exact: Sequence[float],
        beyond: tuple[int, float],
    ) -> None:
        """Compare all bounds with the exact rates."""
        bounds = rate_bounds(found, beyond=beyond)
        for k, rate in enumerate(exact[: len(bounds)]):
            self.assertGreaterEqual(bounds[k].upper, rate - 1e-9)
            if k < beyond[0]:
                lower = bounds[k].lower
                assert lower is not None
                self.assertLessEqual(lower, rate + 1e-9)
            else:
                self.assertIsNone(bounds[k].lower)
        for bound in bounds:
            self.assertLessEqual(
                min(abs(bound.upper - r) for r in exact), bound.residual + 1e-9
            )

    def test_normal_law(self) -> None:
        """Trigonometric functions for a process with the rates ``k n``."""
        rate, noise = 1.5, 0.8
        nodes, weights = normal_gauss_rule(60)
        scale = noise / math.sqrt(2.0 * rate)
        process = DiffusionProcess(
            lambda t, x: [-rate * x[0]], lambda t, x: [[noise]], 1
        )

        def functions(x: Sequence[object]) -> list[object]:
            """Return functions that are no eigenfunctions."""
            return [
                1.0,
                *(admath.sin(k * x[0]) for k in (1, 2, 3)),  # type: ignore[operator]
                *(admath.cos(k * x[0]) for k in (1, 2)),  # type: ignore[operator]
            ]

        found = generator_operator(
            functions, process, [(scale * x,) for x in nodes], weights=weights
        )
        exact = [rate * n for n in range(12)]
        self.check(found, exact, (3, 3 * rate))
        bounds = rate_bounds(found, beyond=(3, 3 * rate))
        assert bounds[1].lower is not None
        self.assertLess(bounds[1].upper - bounds[1].lower, 2e-3)

    def test_two_dimensions(self) -> None:
        """A coupled process whose rates are sums of two numbers."""
        # drift -K x with symmetric K and unit diffusivity: stationary law N(0, K^-1).
        nodes, weights = normal_gauss_rule(12)
        first, second, turn = 1.0, 2.5, 0.6
        c, s = math.cos(turn), math.sin(turn)
        k = [
            [first * c * c + second * s * s, (first - second) * c * s],
            [(first - second) * c * s, first * s * s + second * c * c],
        ]
        points, shares = [], []
        for u, p in zip(nodes, weights, strict=True):
            for v, q in zip(nodes, weights, strict=True):
                a, b = u / math.sqrt(first), v / math.sqrt(second)
                points.append((c * a - s * b, s * a + c * b))
                shares.append(p * q)
        process = DiffusionProcess(
            lambda t, x: [
                -k[0][0] * x[0] - k[0][1] * x[1],
                -k[1][0] * x[0] - k[1][1] * x[1],
            ],
            lambda t, x: [[math.sqrt(2.0), 0.0], [0.0, math.sqrt(2.0)]],
            2,
        )
        found = generator_operator(
            lambda x: [1.0, x[0], x[1], x[0] * x[0], x[0] * x[1], x[1] * x[1] * x[1]],
            process,
            points,
            weights=shares,
        )
        exact = sorted(first * i + second * j for i in range(12) for j in range(12))
        self.check(found, exact, (2, 2.0))

    def test_bounded_interval(self) -> None:
        """Polynomials of Legendre with the rates ``n (n + 1)``."""
        nodes, weights = uniform_gauss_rule(20)
        process = DiffusionProcess(
            lambda t, x: [-2.0 * x[0]],
            lambda t, x: [[admath.sqrt(2.0 * (1.0 - x[0] ** 2))]],
            1,
        )
        found = generator_operator(
            lambda x: [1.0, x[0], x[0] ** 2, admath.exp(x[0])],
            process,
            [(x,) for x in nodes],
            weights=weights,
        )
        self.check(found, [n * (n + 1.0) for n in range(8)], (3, 11.9))

    def test_refusals(self) -> None:
        """Bounds need a reversible process and a number between the rates."""
        points = [(math.cos(t[0]), math.sin(t[0])) for t in circle(12)]
        swirl = generator_operator(
            lambda x: [x[0], x[1]], lambda x: [x[1], -x[0]], points
        )
        with self.assertRaises(ValueError):
            rate_bounds(swirl)
        with self.assertRaises(ValueError):
            rate_bounds(koopman_operator(harmonics(1), circle(8), doubled))
        nodes, weights = normal_gauss_rule(12)
        process = DiffusionProcess(
            lambda t, x: [-x[0]], lambda t, x: [[math.sqrt(2.0)]], 1
        )
        found = generator_operator(
            lambda x: [1.0, x[0], x[0] ** 2],
            process,
            [(x,) for x in nodes],
            weights=weights,
        )
        with self.assertRaises(ValueError):
            rate_bounds(found, beyond=(2, 2.0))
        with self.assertRaises(ValueError):
            rate_bounds(found, beyond=(2, math.inf))


if __name__ == "__main__":
    unittest.main()
