"""Tests of integral equations, Gauss rules with a power and the Airy function."""

from __future__ import annotations

import math
import random
import unittest
from unittest import mock

from uncertis.numerics import admath
from uncertis.numerics.integral_equations import (
    MemoryKernel,
    SampledKernel,
    SmoothKernel,
    solve_volterra,
)
from uncertis.numerics.quadrature.gauss import power_gauss_rule
from uncertis.numerics.special.airy import airy
from uncertis.uq.sparse_grid.beta_lognormal import beta_gauss_rule

# Eigenvalues of ``exp(x t)``, computed with 40 digits and a Gauss rule with 48 nodes.
EIGENVALUES = (
    1.3530301647457348533,
    0.1059832240908960699,
    0.0035607491210097575442,
    0.000076379714029528215196,
    1.2127587284773545409e-6,
    1.5314675133211148964e-8,
)
DETERMINANTS = {
    0.5: 0.30578565905738137008,
    1.0: -0.31446665726648363381,
    -3.0: 6.7404208672968449123,
}


class GaussRuleTests(unittest.TestCase):
    """The rule for the weight ``(1 - x)^p``."""

    def test_agrees_with_the_rule_of_a_beta_law(self) -> None:
        """Another algorithm gives the same nodes and weights."""
        for power in (0.0, -0.5, 0.5, -0.9, 3.0):
            for count in (1, 2, 7, 30):
                nodes, weights = power_gauss_rule(count, power)
                others, shares = beta_gauss_rule(count, 1.0, power + 1.0)
                for x, y, v, w in zip(nodes, others, weights, shares, strict=True):
                    self.assertAlmostEqual(x, y, delta=1e-15)
                    self.assertAlmostEqual(v, w, delta=1e-13)

    def test_long_rules_are_exact_for_powers(self) -> None:
        """A rule with 200 nodes integrates ``x^399``."""
        nodes, weights = power_gauss_rule(200, -0.5)
        for degree in (1, 50, 399):
            exact = 1.0
            for k in range(1, degree + 1):
                exact *= k / (k + 0.5)
            found = math.fsum(
                w * x**degree for x, w in zip(nodes, weights, strict=True)
            )
            self.assertAlmostEqual(found / exact, 1.0, delta=1e-12)

    def test_refuses_wrong_settings(self) -> None:
        """The weight must have a finite integral."""
        for count, power in ((0, 0.0), (401, 0.0), (5, -1.0), (5, math.nan)):
            with self.assertRaises(ValueError):
                power_gauss_rule(count, power)


class AiryTests(unittest.TestCase):
    """The Airy function on both sides of zero."""

    def test_reference_values(self) -> None:
        """Compare with 18 digits from arbitrary precision."""
        cases = (
            (-30.0, -0.0879681884568421628, 1.22862060263748513),
            (-5.5, 0.0177815412765749756, 0.864197217771398391),
            (0.0, 0.355028053887817239, -0.258819403792806798),
            (2.0, 0.0349241304232743791, -0.0530903844336536317),
            (40.0, 6.36574265855291491e-75, -4.03001797760067804e-74),
        )
        for x, value, slope in cases:
            found = airy(x)
            size = 1.0 if x < 0.0 else value
            self.assertAlmostEqual((found[0] - value) / size, 0.0, delta=1e-13)
            self.assertAlmostEqual((found[1] - slope) / slope, 0.0, delta=1e-13)

    def test_first_zero_and_integral(self) -> None:
        """``Ai`` vanishes at a known place, and its integral over ``x > 0`` is 1/3."""
        value, slope = airy(-2.3381074104597670385)
        self.assertAlmostEqual(value, 0.0, delta=1e-15)
        self.assertAlmostEqual(slope, 0.70121082272069136249, delta=1e-14)
        nodes, weights = power_gauss_rule(40)
        total = math.fsum(
            16.0 * w * airy(16.0 * x)[0] for x, w in zip(nodes, weights, strict=True)
        )
        self.assertAlmostEqual(total, 1.0 / 3.0, delta=1e-13)
        self.assertEqual(airy(200.0)[0], 0.0)
        with self.assertRaises(ValueError):
            airy(-2000.0)


class SmoothKernelTests(unittest.TestCase):
    """Solutions, determinants and eigenvalues with proved errors."""

    def test_solution_is_inside_the_enclosure(self) -> None:
        """``u = 1 + x`` solves an equation with a known right-hand side."""

        def right(c: float):  # type: ignore[no-untyped-def]
            """Return ``f`` for ``K = exp(x t)`` on the interval from one to two."""

            def f(x):  # type: ignore[no-untyped-def]
                """Return ``1 + x - c`` times the integral of ``exp(x t) (1 + t)``."""
                upper = admath.exp(2.0 * x) * (3.0 / x - 1.0 / (x * x))
                lower = admath.exp(x) * (2.0 / x - 1.0 / (x * x))
                return 1.0 + x - c * (upper - lower)

            return f

        kernel = SmoothKernel(lambda x, t: admath.exp(x * t), (1.0, 2.0))
        for c in (0.3, -1.0, 4.0):
            solution = kernel.solve(right(c), factor=c)
            self.assertLess(solution.error, 1e-7)
            for x in (1.0, 1.3, 1.77, 2.0):
                self.assertIn(1.0 + x, solution(x))
            self.assertIn(2.5, solution.integral())

    def test_reference_solution(self) -> None:
        """A solution without a closed form, computed before with 40 digits."""
        kernel = SmoothKernel(lambda x, t: admath.exp(x * t), (0.0, 1.0))
        solution = kernel.solve(lambda x: 1.0 / (1.0 + x), factor=0.5)
        self.assertLess(solution.error, 1e-10)
        self.assertIn(1.972154656597465561, solution(0.25))
        self.assertIn(2.0576148619653335709, solution.integral())
        with self.assertRaises(ValueError):
            solution(1.5)

    def test_error_covers_a_coarse_expansion(self) -> None:
        """With a rough kernel the bound grows and still holds."""
        kernel = SmoothKernel(
            lambda x, t: admath.exp(x * t), (0.0, 1.0), tolerance=1e-5
        )
        solution = kernel.solve(lambda x: 1.0 / (1.0 + x), factor=0.5)
        self.assertGreater(solution.error, 1e-7)
        self.assertIn(1.972154656597465561, solution(0.25))
        middle = solution(0.25)
        self.assertGreater(abs(middle.midpoint - 1.972154656597465561), 1e-12)
        # With the right-hand side one, only the kernel has an error.
        simple = kernel.solve(lambda x: 1.0 + 0.0 * x, factor=0.5)
        self.assertIn(3.6894216059485206317, simple(1.0))
        self.assertGreater(abs(simple(1.0).midpoint - 3.6894216059485206317), 1e-8)
        for c, value in DETERMINANTS.items():
            self.assertIn(value, kernel.determinant(c))
        for value, found in zip(EIGENVALUES, kernel.eigenvalues(3), strict=False):
            self.assertIn(value, found)
            self.assertGreater(abs(found.midpoint - value), 1e-13)

    def test_determinants_and_eigenvalues(self) -> None:
        """Intervals contain values with 20 digits."""
        kernel = SmoothKernel(lambda x, t: admath.exp(x * t), (0.0, 1.0))
        for c, value in DETERMINANTS.items():
            found = kernel.determinant(c)
            self.assertIn(value, found)
            self.assertLess(found.width, 1e-9)
        for value, found in zip(EIGENVALUES, kernel.eigenvalues(6), strict=True):
            self.assertIn(value, found)
            self.assertLess(found.width, 1e-11)

    def test_determinant_of_a_short_sum(self) -> None:
        """``K = x t + x^2 t^2`` has a determinant of a matrix with two rows."""
        kernel = SmoothKernel(lambda x, t: x * t + x * x * t * t, (0.0, 1.0))
        self.assertEqual(kernel.rank, 2)
        for c in (0.7, 2.0, -5.0):
            exact = (1.0 - c / 3.0) * (1.0 - c / 5.0) - c * c / 16.0
            self.assertIn(exact, kernel.determinant(c))

    def test_refuses_a_factor_at_an_eigenvalue(self) -> None:
        """There is no solution, and nothing is returned."""
        kernel = SmoothKernel(lambda x, t: admath.exp(x * t), (0.0, 1.0))
        factor = 1.0 / EIGENVALUES[0]
        for job in (
            lambda: kernel.solve(lambda x: 1.0 + x, factor=factor),
            lambda: kernel.determinant(factor),
        ):
            with self.assertRaises(ArithmeticError):
                job()

    def test_refuses_an_unsymmetric_kernel(self) -> None:
        """Eigenvalues are only given for symmetric kernels."""
        kernel = SmoothKernel(lambda x, t: admath.exp(x * t * t), (0.0, 1.0))
        with self.assertRaises(ValueError):
            kernel.eigenvalues()
        with self.assertRaises(ValueError):
            SmoothKernel(lambda x, t: x * t, (1.0, 1.0))


class MemoryKernelTests(unittest.TestCase):
    """Equations with a memory and proved errors."""

    def test_solution_is_inside_the_enclosure(self) -> None:
        """``u = 1 + integral (x - t) u`` has the solution ``cosh(x)``."""
        solution = MemoryKernel(lambda x, t: x - t, (0.0, 3.0)).solve(
            lambda x: 1.0 + 0.0 * x
        )
        self.assertLess(solution.error, 1e-10)
        for x in (0.0, 0.4, 1.9, 3.0):
            self.assertIn(math.cosh(x), solution(x))
        self.assertIn(math.sinh(3.0), solution.integral())

    def test_memory_that_fades(self) -> None:
        """``exp(-9 (x - t))`` is ``5e11`` on the unused side of the square."""
        kernel = MemoryKernel(lambda x, t: 2.0 * admath.exp(-9.0 * (x - t)), (1.0, 4.0))
        solution = kernel.solve(lambda x: 1.0 + 0.0 * x)
        self.assertLess(solution.error, 1e-9)
        for x in (1.0, 1.3, 4.0):
            exact = 1.0 + 2.0 / 7.0 * (1.0 - math.exp(-7.0 * (x - 1.0)))
            self.assertIn(exact, solution(x))

    def test_other_factors_and_right_hand_sides(self) -> None:
        """A second equation is solved with the same kernel."""
        kernel = MemoryKernel(lambda x, t: 1.0 + 0.0 * x * t, (0.0, 2.0))
        for c in (-3.0, 0.5):
            solution = kernel.solve(lambda x: admath.exp(x), factor=c)
            for x in (0.0, 0.8, 2.0):
                exact = (math.exp(x) - c * math.exp(c * x)) / (1.0 - c)
                self.assertIn(exact, solution(x))

    def test_bound_does_not_trust_the_solver(self) -> None:
        """A wrong polynomial gives a wide enclosure, not a wrong one."""
        kernel = MemoryKernel(lambda x, t: x - t, (0.0, 2.0))
        right = MemoryKernel._polynomial

        def blurred(self, f, c):  # type: ignore[no-untyped-def]
            """Return the polynomial with changed coefficients."""
            series = right(self, f, c)
            return [v + 0.01 * (-1.0) ** k for k, v in enumerate(series[:6])]

        with mock.patch.object(MemoryKernel, "_polynomial", blurred):
            solution = kernel.solve(lambda x: 1.0 + 0.0 * x)
        self.assertGreater(solution.error, 0.01)
        for x in (0.0, 0.7, 2.0):
            self.assertIn(math.cosh(x), solution(x))

    def test_error_covers_a_coarse_expansion(self) -> None:
        """With a rough kernel the bound grows and still holds."""
        kernel = MemoryKernel(
            lambda x, t: admath.exp(-(x - t)), (0.0, 2.0), tolerance=1e-4
        )
        # The solution is ``1 + x``.
        solution = kernel.solve(lambda x: 1.0 + 0.0 * x)
        self.assertGreater(solution.error, 1e-7)
        for x in (0.0, 0.9, 2.0):
            self.assertIn(1.0 + x, solution(x))

    def test_error_covers_the_part_outside_of_the_sum(self) -> None:
        """The solution for a short sum is not taken for that of the kernel.

        The sum is 1.001 and the kernel one, so the solutions are ``exp(1.001 x)`` and
        ``exp(x)``. The polynomial solves the first equation without any residual.
        """
        kernel = MemoryKernel(lambda x, t: 1.0 + 0.0 * x * t, (0.0, 1.0))
        near = MemoryKernel(lambda x, t: 1.001 + 0.0 * x * t, (0.0, 1.0))
        kernel._left, kernel._right = near._left, near._right
        kernel.error = 1.001e-3
        series = near._polynomial(lambda x: 1.0, 1.0)
        with mock.patch.object(kernel, "_polynomial", lambda f, c: series):
            solution = kernel.solve(lambda x: 1.0 + 0.0 * x)
        self.assertLess(solution.error, 0.02)
        for x in (0.3, 1.0):
            self.assertIn(math.exp(x), solution(x))

    def test_growth_of_a_changing_kernel(self) -> None:
        """The error grows as the equation says, not with the largest kernel value.

        For ``K = 40 (1 - x)^4`` the bound ``exp(L max K)`` would be ``exp(40)``.
        """
        kernel = MemoryKernel(lambda x, t: 40.0 * (1.0 - x) ** 4, (0.0, 1.0))
        solution = kernel.solve(lambda x: 1.0 + 0.0 * x, factor=-1.0)
        self.assertLess(solution.error, 1e-8)
        # The integral ``U`` of ``u`` obeys ``U' = 1 - 40 (1 - x)^4 U``; the reference
        # uses the classical method of Runge and Kutta.
        count = 4000
        h, total = 0.5 / count, 0.0

        def slope(x: float, value: float) -> float:
            """Return ``U' = 1 - 40 (1 - x)^4 U``."""
            return 1.0 - 40.0 * (1.0 - x) ** 4 * value

        for k in range(count):
            x = k * h
            a = slope(x, total)
            b = slope(x + 0.5 * h, total + 0.5 * h * a)
            c = slope(x + 0.5 * h, total + 0.5 * h * b)
            d = slope(x + h, total + h * c)
            total += h * (a + 2.0 * b + 2.0 * c + d) / 6.0
        found = solution(0.5)
        self.assertAlmostEqual(found.midpoint, slope(0.5, total), delta=1e-10)

    def test_refusals(self) -> None:
        """Too large kernels and empty intervals are refused."""
        with self.assertRaises(ValueError):
            MemoryKernel(lambda x, t: x - t, (1.0, 1.0))
        kernel = MemoryKernel(lambda x, t: 1.0 + 0.0 * x * t, (0.0, 1.0))
        with self.assertRaises(ArithmeticError):
            kernel.solve(lambda x: 1.0 + 0.0 * x, factor=1e4)


class SampledKernelTests(unittest.TestCase):
    """Kernels known at points, also with a kink."""

    def test_brownian_motion(self) -> None:
        """``min(x, t)`` has eigenvalues ``((k - 1/2) pi)^(-2)``."""
        kernel = SampledKernel(min, (0.0, 1.0), nodes=36, split=True)
        for k, (value, error) in enumerate(kernel.eigenvalues(8), start=1):
            exact = ((k - 0.5) * math.pi) ** -2
            self.assertAlmostEqual(value, exact, delta=1e-13)
            self.assertLess(error, 1e-9)
        for c in (1.0, -5.0, 4j):
            value, error = kernel.determinant(c)
            root = complex(c) ** 0.5
            exact = (math.e ** (1j * root) + math.e ** (-1j * root)) / 2.0
            self.assertLess(abs(value - exact), max(10.0 * error, 1e-13))
            self.assertLess(error, 1e-6)
        first, second = kernel.traces()
        self.assertAlmostEqual(first, 0.5, delta=1e-14)
        self.assertAlmostEqual(second, 1.0 / 6.0, delta=1e-14)

    def test_solution_with_a_kink(self) -> None:
        """``u = 1 + c integral min(x, t) u`` is a cosine."""
        kernel = SampledKernel(min, (0.0, 1.0), nodes=24, split=True)
        solution = kernel.solve(lambda x: 1.0, factor=1.5)
        root = math.sqrt(1.5)
        for x in (0.0, 0.35, 1.0):
            exact = math.cos(root * (1.0 - x)) / math.cos(root)
            self.assertAlmostEqual(solution(x), exact, delta=1e-13)
        self.assertLess(solution.error, 1e-12)

    def test_forgotten_kink_shows_in_the_error(self) -> None:
        """Without the split the values are poor, and the estimate says so."""
        kernel = SampledKernel(min, (0.0, 1.0), nodes=24)
        solution = kernel.solve(lambda x: 1.0, factor=1.5)
        root = math.sqrt(1.5)
        miss = max(
            abs(solution(x) - math.cos(root * (1.0 - x)) / math.cos(root))
            for x in (0.1, 0.35, 0.8)
        )
        self.assertGreater(miss, 1e-5)
        self.assertGreater(solution.error, 0.2 * miss)

    def test_smooth_kernel_agrees_with_the_proof(self) -> None:
        """Both classes describe the same equation."""
        kernel = SampledKernel(lambda x, t: math.exp(x * t), (0.0, 1.0), nodes=16)
        solution = kernel.solve(lambda x: 1.0 / (1.0 + x), factor=0.5)
        self.assertAlmostEqual(solution(0.25), 1.972154656597465561, delta=1e-13)
        for c, value in DETERMINANTS.items():
            self.assertAlmostEqual(kernel.determinant(c)[0].real, value, delta=1e-13)
        for value, (found, _) in zip(EIGENVALUES, kernel.eigenvalues(6), strict=True):
            self.assertAlmostEqual(found, value, delta=1e-14)

    def test_refusals(self) -> None:
        """Wrong input gives an error, not a number."""
        with self.assertRaises(ValueError):
            SampledKernel(lambda x, t: x - 2.0 * t, (0.0, 1.0)).eigenvalues()
        with self.assertRaises(ValueError):
            SampledKernel(lambda x, t: math.inf, (0.0, 1.0))
        with self.assertRaises(ValueError):
            SampledKernel(min, (0.0, 1.0), nodes=5)
        with self.assertRaises(ValueError):
            SampledKernel(min, (0.0, 1.0), nodes=12).eigenvalues(9)
        rank = SampledKernel(lambda x, t: 3.0 * x * t, (0.0, 1.0), nodes=12)
        with self.assertRaises(ArithmeticError):
            rank.solve(lambda x: x, factor=1.0)


def relaxation(alpha: float, x: float) -> float:
    """Return ``sum (-x^a)^k / Gamma(a k + 1)``, the function of Mittag-Leffler."""
    return math.fsum(
        (-1.0) ** k * math.exp(alpha * k * math.log(x) - math.lgamma(alpha * k + 1.0))
        for k in range(400)
    )


class VolterraTests(unittest.TestCase):
    """Equations with a memory whose kernel may be infinite at the end."""

    def test_equation_of_abel(self) -> None:
        """``u = 1 - pi^(-1/2) integral (x - t)^(-1/2) u`` has a closed form."""
        solution = solve_volterra(
            lambda x, t: -1.0 / math.sqrt(math.pi),
            lambda x: 1.0,
            (0.0, 2.0),
            power=-0.5,
            grading=2,
        )
        for x in (0.0, 0.01, 0.6, 2.0):
            exact = math.exp(x) * math.erfc(math.sqrt(x))
            self.assertAlmostEqual(solution(x), exact, delta=1e-13)
        self.assertLess(solution.error, 1e-8)

    def test_memory_of_any_order(self) -> None:
        """Relaxation with a fractional derivative of order 1/3 and 2/3."""
        for order in (1.0 / 3.0, 2.0 / 3.0):
            size = -1.0 / math.gamma(order)
            solution = solve_volterra(
                lambda x, t, size=size: size,
                lambda x: 1.0,
                (0.0, 1.0),
                power=order - 1.0,
                grading=3,
                nodes=40,
            )
            for x in (0.02, 0.5, 1.0):
                self.assertAlmostEqual(solution(x), relaxation(order, x), delta=1e-11)

    def test_wrong_grading_shows_in_the_error(self) -> None:
        """A polynomial in ``x`` cannot follow the root at the start."""
        solution = solve_volterra(
            lambda x, t: -1.0 / math.sqrt(math.pi),
            lambda x: 1.0,
            (0.0, 2.0),
            power=-0.5,
        )
        miss = abs(solution(0.01) - math.exp(0.01) * math.erfc(0.1))
        self.assertGreater(miss, 1e-5)
        self.assertGreater(solution.error, 0.5 * miss)

    def test_agrees_with_the_proved_solution(self) -> None:
        """A smooth kernel, once with a proof and once without."""
        rng = random.Random(4)
        for _ in range(4):
            p, q = rng.uniform(-2.0, 2.0), rng.uniform(0.2, 2.0)
            smooth = MemoryKernel(
                lambda x, t, p=p, q=q: p * admath.exp(-q * (x - t)), (0.0, 2.0)
            )
            proved = smooth.solve(lambda x: 1.0 + x)
            other = solve_volterra(
                lambda x, t, p=p, q=q: p * math.exp(-q * (x - t)),
                lambda x: 1.0 + x,
                (0.0, 2.0),
            )
            for x in (0.0, 0.9, 2.0):
                self.assertLess(
                    abs(proved(x).midpoint - other(x)), proved.error + 1e-11
                )

    def test_refusals(self) -> None:
        """The settings are checked."""
        for keywords in ({"power": -1.0}, {"grading": 0}, {"nodes": 4}):
            with self.assertRaises(ValueError):
                solve_volterra(lambda x, t: 1.0, lambda x: 1.0, (0.0, 1.0), **keywords)
        with self.assertRaises(ValueError):
            solve_volterra(lambda x, t: 1.0, lambda x: 1.0, (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
