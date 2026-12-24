"""Tests of equations for matrices, full and of low rank."""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from fractions import Fraction
from operator import mul

from uncertis.dynamics.control import solve_continuous_riccati
from uncertis.numerics.linalg import (
    COOBuilder,
    CSRMatrix,
    from_dense,
    solve_continuous_lyapunov,
    sparse_poisson_1d,
    sparse_poisson_2d,
    symmetric_eigen,
)
from uncertis.numerics.matrix_equations import (
    LowRankSolution,
    ShiftedSystem,
    StableForm,
    decay_rate,
    low_rank_lyapunov,
    low_rank_riccati,
    lyapunov_factor,
    solve_stein,
    solve_sylvester,
)
from uncertis.numerics.matrix_equations._static import (
    ExchangedFactor,
    Pattern,
    StaticFactor,
)
from uncertis.numerics.matrix_equations.shifted import shift_cycle

Rows = list[list[float]]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the sum of products."""
    return math.fsum(map(mul, a, b))


def product(a: Rows, b: Rows) -> Rows:
    """Return the product of two matrices."""
    columns = list(zip(*b, strict=True))
    return [[dot(row, c) for c in columns] for row in a]


def turned(a: Rows) -> Rows:
    """Return the transposed matrix."""
    return [list(row) for row in zip(*a, strict=True)]


def normal(rng: random.Random, rows: int, columns: int) -> Rows:
    """Return a matrix of normal numbers."""
    return [[rng.gauss(0.0, 1.0) for _ in range(columns)] for _ in range(rows)]


def falling(rng: random.Random, n: int, skew: float) -> Rows:
    """Return a matrix whose energy falls, with a part that only turns."""
    g, k = normal(rng, n, n), normal(rng, n, n)
    square = product(g, turned(g))
    return [
        [
            -square[i][j] / n - (0.1 if i == j else 0.0) + skew * (k[i][j] - k[j][i])
            for j in range(n)
        ]
        for i in range(n)
    ]


def transport(m: int, wind: float) -> CSRMatrix:
    """Return diffusion and transport on a grid of a square."""
    n, h = m * m, 1.0 / (m + 1)
    builder = COOBuilder((n, n))
    for i in range(m):
        for j in range(m):
            k = i * m + j
            builder.add(k, k, -4.0 / h**2)
            for di, dj, v in ((1, 0, -wind), (-1, 0, wind), (0, 1, 0.0), (0, -1, 0.0)):
                if 0 <= i + di < m and 0 <= j + dj < m:
                    builder.add(k, (i + di) * m + j + dj, 1.0 / h**2 + 0.5 * v / h)
    return builder.to_csr()


class FullEquationTests(unittest.TestCase):
    """Equations of Sylvester and Stein."""

    def test_exact_solutions(self) -> None:
        """Right-hand sides made from integers give the integers back."""
        rng = random.Random(1)
        for _ in range(30):
            n, m = rng.randint(1, 7), rng.randint(1, 7)
            a, b = normal(rng, n, n), normal(rng, m, m)
            x = [[float(rng.randint(-5, 5)) for _ in range(m)] for _ in range(n)]
            first, second = product(a, x), product(x, b)
            goal = [
                [p + q for p, q in zip(r, s, strict=True)]
                for r, s in zip(first, second, strict=True)
            ]
            found = solve_sylvester(a, b, goal)
            self.compare(found.solution, x, 1e-13 / min(found.separation, 1.0))
            self.assertLess(found.residual, 1e-15)
            moved = product(product(a, x), b)
            goal = [
                [p - q for p, q in zip(r, s, strict=True)]
                for r, s in zip(x, moved, strict=True)
            ]
            found = solve_stein(a, b, goal)
            self.compare(found.solution, x, 1e-12 / min(found.separation, 1.0))
            self.assertLess(found.residual, 1e-15)

    def compare(self, found: object, exact: Rows, limit: float) -> None:
        """Compare matrices entry by entry."""
        assert isinstance(found, tuple)
        for row, other in zip(found, exact, strict=True):
            for x, y in zip(row, other, strict=True):
                self.assertLess(abs(x - y), limit)

    def test_complex_matrices(self) -> None:
        """A single number of each matrix, complex and real."""
        found = solve_sylvester([[2.0 + 1.0j]], [[1.0j]], [[3.0]])
        self.assertAlmostEqual(found.solution[0][0], 3.0 / (2.0 + 2.0j), places=14)
        self.assertAlmostEqual(found.separation, abs(2.0 + 2.0j), places=12)
        found = solve_stein([[0.5]], [[0.5j]], [[1.0]])
        self.assertAlmostEqual(found.solution[0][0], 1.0 / (1.0 - 0.25j), places=14)

    def test_separation(self) -> None:
        """For symmetric matrices the separation is the smallest sum of eigenvalues."""
        a, b = [[2.0, 1.0], [1.0, 3.0]], [[1.0, 0.5], [0.5, -0.4]]
        least = min(
            x + y
            for x in symmetric_eigen(tuple(map(tuple, a)))[0]
            for y in symmetric_eigen(tuple(map(tuple, b)))[0]
        )
        found = solve_sylvester(a, b, [[1.0, 0.0], [0.0, 1.0]])
        self.assertAlmostEqual(found.separation, least, delta=2e-3 * least)

    def test_refusals(self) -> None:
        """Common eigenvalues and shapes that do not fit."""
        with self.assertRaises(ValueError):
            solve_sylvester([[1.0, 5.0], [0.0, 2.0]], [[-2.0]], [[1.0], [1.0]])
        with self.assertRaises(ValueError):
            solve_stein([[0.5]], [[2.0]], [[1.0]])
        with self.assertRaises(ValueError):
            solve_sylvester([[1.0, 2.0]], [[1.0]], [[1.0]])
        with self.assertRaises(ValueError):
            solve_sylvester([[1.0]], [[1.0]], [[1.0, 2.0]])
        with self.assertRaises(ValueError):
            solve_sylvester([[math.inf]], [[1.0]], [[1.0]])


class FactorTests(unittest.TestCase):
    """Triangular factors of full solutions."""

    def test_against_exact_solutions(self) -> None:
        """The product of the factor equals the solution in fractions."""
        rng = random.Random(2)
        for n in (1, 2, 3, 4, 5):
            a = [[rng.randint(-3, 3) for _ in range(n)] for _ in range(n)]
            for i in range(n):
                a[i][i] -= 4 * n
            b = [[rng.randint(-2, 2) for _ in range(2)] for _ in range(n)]
            b[0][0] = 1
            square = [
                [Fraction(sum(x * y for x, y in zip(r, s, strict=True))) for s in b]
                for r in b
            ]
            exact = solve_continuous_lyapunov(
                [[Fraction(v) for v in row] for row in a], square, exact=True
            )
            root = lyapunov_factor(a, b)
            for i in range(n):
                self.assertGreaterEqual(root[i][i], 0.0)
                self.assertTrue(all(v == 0.0 for v in root[i][i + 1 :]))
                for j in range(n):
                    value = dot(root[i], root[j])
                    self.assertAlmostEqual(value, float(exact[i][j]), delta=1e-15)

    def test_tiny_values_are_accurate(self) -> None:
        """The determinant of a matrix of Cauchy, far below the rounding of its entries.

        For ``A = -diag(a)`` and inputs of one the solution is ``1/(a_i + a_j)``. Its
        determinant is a product, and the diagonal of the factor gives it.
        """
        a = [1.0 + 0.5 * k for k in range(9)]
        state = [[-a[i] if i == j else 0.0 for j in range(9)] for i in range(9)]
        root = lyapunov_factor(state, [[1.0]] * 9)
        exact = Fraction(1)
        for i in range(9):
            for j in range(9):
                exact /= Fraction(a[i]) + Fraction(a[j])
                if i < j:
                    exact *= (Fraction(a[i]) - Fraction(a[j])) ** 2
        found = math.fsum(2.0 * math.log(root[k][k]) for k in range(9))
        self.assertLess(float(exact), 1e-30)
        self.assertAlmostEqual(found, math.log(float(exact)), delta=1e-7)

    def test_mass_and_transposed_equation(self) -> None:
        """Both equations of one system with a mass matrix."""
        rng = random.Random(3)
        n = 6
        mass = [
            [(3.0 if i == j else 0.0) + rng.random() for j in range(n)]
            for i in range(n)
        ]
        state = product(mass, falling(rng, n, 1.0))
        form = StableForm(state, mass)
        b, c = normal(rng, n, 2), normal(rng, 2, n)
        for root, first, second, block in (
            (form.reached(b), state, mass, b),
            (form.seen(c), turned(state), turned(mass), turned(c)),
        ):
            rows = [list(r) for r in root]
            x = product(rows, turned(rows))
            half = product(product(first, x), turned(second))
            square = product(block, turned(block))
            for i in range(n):
                for j in range(n):
                    self.assertAlmostEqual(
                        half[i][j] + half[j][i] + square[i][j], 0.0, delta=1e-12
                    )

    def test_refusals(self) -> None:
        """Systems that are not stable, and shapes."""
        with self.assertRaises(ValueError):
            lyapunov_factor([[0.0, 1.0], [-1.0, 0.0]], [[1.0], [0.0]])
        with self.assertRaises(ValueError):
            lyapunov_factor([[-1.0]], [[1.0], [0.0]])
        with self.assertRaises(ValueError):
            lyapunov_factor([[-1.0]], [[1.0]], mass=[[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            lyapunov_factor([[-1.0]], [[math.nan]])


class DecayTests(unittest.TestCase):
    """Rates of decay with proof."""

    def test_rod(self) -> None:
        """Differences and finite elements on an interval have known rates."""
        n = 40
        h = 1.0 / (n + 1)
        exact = 4.0 / h**2 * math.sin(0.5 * math.pi * h) ** 2
        found = decay_rate(sparse_poisson_1d(n, scale=-1.0 / h**2))
        self.assertLessEqual(found, exact)
        self.assertGreater(found, exact * (1.0 - 1e-5))
        builder = COOBuilder((n, n))
        for i in range(n):
            builder.add(i, i, 4.0 * h / 6.0)
            for j in (i - 1, i + 1):
                if 0 <= j < n:
                    builder.add(i, j, h / 6.0)
        angle = math.cos(math.pi * h)
        exact = 6.0 / h**2 * (1.0 - angle) / (2.0 + angle)
        found = decay_rate(sparse_poisson_1d(n, scale=-1.0 / h), builder.to_csr())
        self.assertLessEqual(found, exact)
        self.assertGreater(found, exact * (1.0 - 1e-5))

    def test_turning_does_not_count(self) -> None:
        """Only the even part matters; a stable matrix may still let the energy grow."""
        found = decay_rate([[-0.3, 50.0], [-50.0, -0.7]])
        self.assertLessEqual(found, 0.3)
        self.assertGreater(found, 0.3 * (1.0 - 1e-6))
        with self.assertRaises(ValueError):
            decay_rate([[-1.0, 10.0], [0.0, -1.0]])
        with self.assertRaises(ValueError):
            decay_rate([[-1.0]], [[1.0, 0.0], [0.0, 1.0]])


class LowRankTests(unittest.TestCase):
    """Solutions of low rank against full ones."""

    def check(self, found: LowRankSolution, exact: Rows, scale: float) -> None:
        """Compare bounds of quadratic forms with a full solution."""
        rng = random.Random(9)
        for _ in range(5):
            c = [rng.gauss(0.0, 1.0) for _ in exact]
            value = dot(c, [dot(row, c) for row in exact])
            lower, upper = found.quadratic(c)
            self.assertLessEqual(lower, value + 1e-12 * scale)
            self.assertGreaterEqual(upper, value - 1e-12 * scale)
            self.assertLess(upper - lower, 1e-4 * scale)

    def test_random_systems(self) -> None:
        """Symmetric and turning systems with one to three inputs."""
        rng = random.Random(4)
        for trial in range(12):
            n, p = rng.randint(3, 12), rng.randint(1, 3)
            a, b = falling(rng, n, float(trial % 3)), normal(rng, n, p)
            mass = None
            if trial % 4 == 1:
                g = normal(rng, n, n)
                mass = [
                    [dot(g[i], g[j]) / n + (0.3 if i == j else 0.0) for j in range(n)]
                    for i in range(n)
                ]
            for other in (False, True):
                found = low_rank_lyapunov(a, b, mass=mass, turned=other)
                self.assertTrue(found.converged)
                self.assertLessEqual(found.rank, n)
                root = lyapunov_factor(turned(a) if other else a, b, mass=mass)
                rows = [list(r) for r in root]
                x = product(rows, turned(rows))
                self.check(found, x, max(x[i][i] for i in range(n)))
                diagonal = found.diagonal()
                for i in range(n):
                    self.assertAlmostEqual(
                        diagonal[i], x[i][i], delta=1e-6 * max(x[i][i], 1.0)
                    )
                image = found.image([1.0] * n)
                for i in range(n):
                    self.assertAlmostEqual(image[i], math.fsum(x[i]), delta=1e-5 * n)

    def test_residual_is_a_bound(self) -> None:
        """The residual of the factor, computed directly, is below the reported one."""
        a = transport(9, 40.0)
        b = [[1.0 if i % 9 < 2 else 0.0] for i in range(81)]
        for tolerance in (1e-3, 1e-7, 1e-10):
            found = low_rank_lyapunov(a, b, tolerance=tolerance)
            z = [list(c) for c in found.factor]
            moved = [list(a.matvec(c)) for c in z]
            worst = 0.0
            for i in range(81):
                for j in range(81):
                    entry = math.fsum(
                        p[i] * q[j] + q[i] * p[j] for p, q in zip(moved, z, strict=True)
                    )
                    worst = max(worst, abs(entry + b[i][0] * b[j][0]))
            scale = math.fsum(row[0] ** 2 for row in b)
            # One entry is never larger than the norm.
            self.assertLessEqual(worst, found.residual * scale * (1.0 + 1e-9) + 1e-11)
            self.assertLessEqual(found.residual, tolerance)

    def test_inexact_solutions_are_counted(self) -> None:
        """If the linear systems are solved badly, the reported residual grows."""

        class Blurred(ShiftedSystem):
            """Linear systems with an error in the fifth digit."""

            def solve(
                self,
                shift: complex,
                columns: Sequence[list[float]],
                turned: bool = False,
            ) -> tuple[Rows, Rows]:
                """Return solutions that are a little wrong."""
                real, imaginary = super().solve(shift, columns, turned)
                rng = random.Random(1)
                return [
                    [x * (1.0 + 1e-5 * rng.gauss(0.0, 1.0)) for x in c] for c in real
                ], imaginary

        n = 20
        a = sparse_poisson_1d(n, scale=-100.0)
        b = [[float(i < 4)] for i in range(n)]
        found = low_rank_lyapunov(Blurred(a), b)
        self.assertFalse(found.converged)
        moved = [list(a.matvec(z)) for z in found.factor]
        rest = [
            [
                math.fsum(
                    p[i] * q[j] + q[i] * p[j]
                    for p, q in zip(moved, found.factor, strict=True)
                )
                + b[i][0] * b[j][0]
                for j in range(n)
            ]
            for i in range(n)
        ]
        true = max(map(abs, symmetric_eigen(tuple(map(tuple, rest)))[0])) / 4.0
        self.assertGreater(true, 1e-8)
        self.assertGreaterEqual(found.residual, true)

    def test_bound_is_attained(self) -> None:
        """For equal rates and one step the error equals its bound.

        With ``A = -a`` and the shift ``-p`` the rest of ``b b'/(2 a)`` is
        ``((a - p)/(a + p))^2 b b'/(2 a)``.
        """
        a, p = 0.7, 3.0
        state = [[-a if i == j else 0.0 for j in range(3)] for i in range(3)]
        found = low_rank_lyapunov(
            state, [[1.0], [2.0], [2.0]], shifts=[-p], max_steps=1
        )
        exact = 9.0 / (2.0 * a) * ((a - p) / (a + p)) ** 2
        assert found.error is not None
        self.assertGreaterEqual(found.error, exact * (1.0 - 1e-14))
        self.assertLess(found.error, exact * (1.0 + 1e-6))
        lower, upper = found.quadratic([1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0])
        self.assertLessEqual(lower, 9.0 / (2.0 * a) - exact)
        self.assertGreaterEqual(upper, 9.0 / (2.0 * a) * (1.0 - 1e-14))

    def test_known_covariance(self) -> None:
        """Noise in two waves of a rod gives a covariance in closed form."""
        n = 30
        h = 1.0 / (n + 1)
        a = sparse_poisson_1d(n, scale=-1.0 / h**2)
        waves = [
            [math.sin(k * math.pi * (i + 1) * h) for i in range(n)] for k in (1, 3)
        ]
        rates = [4.0 / h**2 * math.sin(0.5 * k * math.pi * h) ** 2 for k in (1, 3)]
        found = low_rank_lyapunov(a, turned(waves))
        c = [float(i == 11) for i in range(n)]
        exact = math.fsum(
            w[11] ** 2 / (2.0 * r) for w, r in zip(waves, rates, strict=True)
        )
        lower, upper = found.quadratic(c)
        self.assertLessEqual(lower, exact * (1.0 + 1e-13))
        self.assertGreaterEqual(upper, exact * (1.0 - 1e-13))
        self.assertLess(upper - lower, 1e-8 * exact)

    def test_without_falling_energy(self) -> None:
        """A stable matrix that lets the energy grow has a solution but no bound."""
        a = [[-1.0, 10.0], [0.0, -2.0]]
        found = low_rank_lyapunov(a, [[0.0], [1.0]])
        self.assertIsNone(found.error)
        with self.assertRaises(ValueError):
            found.quadratic([1.0, 0.0])
        root = lyapunov_factor(a, [[0.0], [1.0]])
        self.assertAlmostEqual(found.diagonal()[0], dot(root[0], root[0]), delta=1e-9)

    def test_factorizations_are_kept(self) -> None:
        """The second equation of a symmetric system uses the same factorizations."""
        system = ShiftedSystem(sparse_poisson_2d(8).scale(-1.0))
        first = low_rank_lyapunov(system, [[float(i == 5)] for i in range(64)])
        count = len(system.factors)
        self.assertLessEqual(count, 9)
        second = low_rank_lyapunov(
            system, [[float(i == 5)] for i in range(64)], turned=True
        )
        self.assertEqual(len(system.factors), count)
        self.assertEqual(first.factor, second.factor)

    def test_given_shifts(self) -> None:
        """Eigenvalues as shifts end the iteration after one round."""
        a = [[-1.0, 0.0, 0.0], [0.0, -2.0, 3.0], [0.0, -3.0, -2.0]]
        found = low_rank_lyapunov(
            a, [[1.0], [1.0], [0.5]], shifts=[-1.0, -2.0 + 3.0j], tolerance=1e-12
        )
        self.assertEqual(len(found.shifts), 2)
        self.assertLess(found.residual, 1e-12)
        root = lyapunov_factor(a, [[1.0], [1.0], [0.5]])
        for i in range(3):
            self.assertAlmostEqual(
                found.diagonal()[i], dot(root[i], root[i]), delta=1e-14
            )

    def test_refusals(self) -> None:
        """Unstable systems, empty sides and wrong shapes."""
        with self.assertRaises(ValueError):
            low_rank_lyapunov([[1.0]], [[1.0]])
        with self.assertRaises(ValueError):
            low_rank_lyapunov([[-1.0]], [[0.0]])
        with self.assertRaises(ValueError):
            low_rank_lyapunov([[-1.0]], [[1.0], [1.0]])
        with self.assertRaises(ValueError):
            low_rank_lyapunov([[-1.0]], [[1.0]], shifts=[0.5])
        with self.assertRaises(ValueError):
            low_rank_lyapunov([[-1.0]], [[math.inf]])
        with self.assertRaises(ValueError):
            low_rank_lyapunov([[-1.0, 0.0], [0.0, -1.0]], [[1.0]] * 2, mass=[[1.0]])
        with self.assertRaises(ValueError):
            low_rank_lyapunov(
                [[-1.0, 0.0], [0.0, -1.0]], [[1.0]] * 2, mass=[[1.0, 0.5], [0.0, 1.0]]
            )
        with self.assertRaises(ValueError):
            low_rank_lyapunov(ShiftedSystem([[-1.0]]), [[1.0]], mass=[[1.0]])
        with self.assertRaises(ValueError):
            low_rank_lyapunov([[-1.0]], [[1.0]]).image([1.0, 2.0])
        with self.assertRaises(ValueError):
            low_rank_lyapunov([[-1.0]], [[1.0]]).quadratic([1.0, 2.0])


class RiccatiTests(unittest.TestCase):
    """Feedback for large systems."""

    def test_one_state(self) -> None:
        """``x = (-a + sqrt(a^2 + b^2 c^2))/b^2`` for one state with the rate ``a``."""
        found = low_rank_riccati([[-0.5]], [[2.0]], [[3.0]], tolerance=1e-13)
        exact = (-0.5 + math.sqrt(0.25 + 36.0)) / 4.0
        lower, upper = found.quadratic([1.0])
        self.assertLessEqual(lower, exact * (1.0 + 1e-13))
        self.assertGreaterEqual(upper, exact * (1.0 - 1e-13))
        self.assertAlmostEqual(found.gain[0][0], 2.0 * exact, delta=1e-10)

    def test_against_full_solver(self) -> None:
        """Random systems with several inputs and outputs."""
        rng = random.Random(6)
        for trial in range(9):
            n, m, p = rng.randint(3, 10), rng.randint(1, 3), rng.randint(1, 2)
            a = falling(rng, n, float(trial % 3))
            b, c = normal(rng, n, m), normal(rng, p, n)
            found = low_rank_riccati(a, b, c)
            unit = [[float(i == j) for j in range(m)] for i in range(m)]
            exact = solve_continuous_riccati(a, b, product(turned(c), c), unit)
            self.assertTrue(found.converged)
            for j in range(m):
                for i in range(n):
                    self.assertAlmostEqual(
                        found.gain[j][i], exact.gain[j][i], delta=1e-7
                    )
            start = [rng.gauss(0.0, 1.0) for _ in range(n)]
            value = dot(start, [dot(row, start) for row in exact.cost])
            lower, upper = found.quadratic(start)
            self.assertLessEqual(lower, value * (1.0 + 1e-11))
            self.assertGreaterEqual(upper, value * (1.0 - 1e-11))

    def test_without_control(self) -> None:
        """An input that is nearly zero leaves the equation of Lyapunov."""
        a = [[-1.0, 2.0], [-2.0, -0.5]]
        c = [[1.0, 0.0]]
        weak = low_rank_riccati(a, [[1e-9], [0.0]], c)
        free = low_rank_lyapunov(a, turned(c), turned=True)
        for x, y in zip(weak.diagonal(), free.diagonal(), strict=True):
            self.assertAlmostEqual(x, y, delta=1e-9)

    def test_refusals(self) -> None:
        """Outputs and inputs of the wrong size."""
        with self.assertRaises(ValueError):
            low_rank_riccati([[-1.0]], [[1.0]], [[1.0, 2.0]])
        with self.assertRaises(ValueError):
            low_rank_riccati([[-1.0]], [[1.0], [1.0]], [[1.0]])


class ShiftTests(unittest.TestCase):
    """The choice of the shifts and the linear systems behind them."""

    def test_best_numbers_for_an_interval(self) -> None:
        """The product of the factors has the same height at all of its peaks."""
        low, high = 0.3, 700.0
        shifts = shift_cycle([complex(-low), complex(-high)], 8, 1e-5)
        self.assertEqual(len(shifts), 8)

        def factor(x: float) -> float:
            """Return the damping of the eigenvalue ``-x``."""
            return math.prod(abs((x + p.real) / (x - p.real)) for p in shifts)

        points = [low * (high / low) ** (k / 20000) for k in range(20001)]
        values = [factor(x) for x in points]
        peaks = [values[0], values[-1]] + [
            b
            for a, b, c in zip(values, values[1:], values[2:], strict=False)
            if a < b > c
        ]
        self.assertEqual(len(peaks), 9)
        self.assertLess(max(peaks) / min(peaks), 1.0 + 1e-4)

    def test_solutions_for_complex_shifts(self) -> None:
        """Both orientations and all kinds of shifts, checked by their products."""
        a = transport(7, 60.0)
        system = ShiftedSystem(
            a,
            from_dense(
                [[float(i == j) * (1.0 + i % 3) for j in range(49)] for i in range(49)]
            ),
        )
        w = [math.cos(3.0 * i) for i in range(49)]
        for shift in (0j, complex(-50.0), -30.0 + 90.0j, 400.0j):
            for other in (False, True):
                real, imaginary = system.solve(shift, [w], other)
                x = real[0]
                y = imaginary[0] if imaginary else [0.0] * 49
                self.assertEqual(bool(imaginary), bool(shift.imag))
                product_ = a.rmatvec if other else a.matvec
                first, second = product_(x), product_(y)
                for i in range(49):
                    weight = 1.0 + i % 3
                    value = complex(first[i], second[i])
                    value += shift * weight * complex(x[i], y[i])
                    self.assertAlmostEqual(abs(value - w[i]), 0.0, delta=1e-11)

    def test_factors_without_exchanges(self) -> None:
        """One factorization serves the matrix and the transposed one."""
        a = transport(6, 50.0)
        mass = from_dense([[float(i == j) for j in range(36)] for i in range(36)])
        pattern = Pattern(a, mass.to_csr())
        w = [math.sin(1.0 + 2.0 * i) for i in range(36)]
        for shift in (complex(-20.0), -30.0 + 70.0j):
            factor = StaticFactor(pattern, pattern.rows(), shift)
            for other in (False, True):
                v = [complex(x) for x in factor.solve(w, other)]
                product_ = a.rmatvec if other else a.matvec
                first = product_([x.real for x in v])
                second = product_([x.imag for x in v])
                for i in range(36):
                    value = complex(first[i], second[i]) + shift * v[i]
                    self.assertAlmostEqual(abs(value - w[i]), 0.0, delta=1e-11)

    def test_exchanges_take_over(self) -> None:
        """An oscillator has a zero on the diagonal and needs exchanges at rest."""
        system = ShiftedSystem([[0.0, 1.0], [-4.0, -0.5]])
        for other in (False, True):
            real, imaginary = system.solve(0j, [[1.0, 2.0]], other)
            self.assertEqual(imaginary, [])
            matrix = [[0.0, -4.0], [1.0, -0.5]] if other else [[0.0, 1.0], [-4.0, -0.5]]
            for row, goal in zip(matrix, (1.0, 2.0), strict=True):
                self.assertAlmostEqual(dot(row, real[0]), goal, places=14)
        self.assertIsInstance(system.factors[0j], ExchangedFactor)
        factor = ExchangedFactor(system.state, system.mass, 0.5 + 2.0j)
        for other in (False, True):
            v = factor.solve([1.0, 2.0j], other)
            matrix = [[0.0, -4.0], [1.0, -0.5]] if other else [[0.0, 1.0], [-4.0, -0.5]]
            for i, goal in enumerate((1.0, 2.0j)):
                value = sum(m * x for m, x in zip(matrix[i], v, strict=True))
                value += (0.5 + 2.0j) * v[i]
                self.assertAlmostEqual(abs(value - goal), 0.0, delta=1e-14)

    def test_no_stable_eigenvalue(self) -> None:
        """There is no shift for a system that grows."""
        with self.assertRaises(ValueError):
            shift_cycle([1.0 + 1.0j, 1.0 - 1.0j], 4, 1e-5)
        with self.assertRaises(ArithmeticError):
            ShiftedSystem([[1.0, 1.0], [1.0, 1.0]]).solve(0j, [[1.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
