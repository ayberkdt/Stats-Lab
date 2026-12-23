"""Tests of verified linear algebra, zeros, minima and integrals (ADR-0619).

Linear systems are compared with their exact solution in ``Fraction``
arithmetic, eigenvalues and zeros with ``mpmath``, minima and integrals with
closed forms. Each routine is also given a problem without a proof (a singular
matrix, a double zero, a divergent integral) and has to refuse it.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

import mpmath

from uncertis.numerics import admath
from uncertis.numerics.verified import (
    Interval,
    VerificationError,
    certify_minimum,
    find_all_zeros,
    smallest_eigenvalue_bound,
    verified_eigenpair,
    verified_integral,
    verified_inverse,
    verified_solve,
    verify_zero,
)
from uncertis.numerics.verified.matrix import contract
from uncertis.numerics.verified.roots import prove_zero

MU = 0.012150585609624


def _exact_solve(rows, rhs):
    """Solve a system in rational arithmetic."""
    n = len(rhs)
    a = [[Fraction(v) for v in (*rows[i], rhs[i])] for i in range(n)]
    for k in range(n):
        pivot = next(i for i in range(k, n) if a[i][k] != 0)
        a[k], a[pivot] = a[pivot], a[k]
        for i in range(n):
            if i != k and a[i][k] != 0:
                f = a[i][k] / a[k][k]
                a[i] = [u - f * v for u, v in zip(a[i], a[k], strict=True)]
    return [a[i][n] / a[i][i] for i in range(n)]


def _hilbert(n: int):
    return [[1.0 / (i + j + 1) for j in range(n)] for i in range(n)]


class LinearSystems(unittest.TestCase):
    """Enclosures of solutions and inverses."""

    def test_random_systems_against_exact_solutions(self) -> None:
        """The box contains the rational solution and is narrow."""
        rng = random.Random(11)
        for _ in range(40):
            n = rng.randint(1, 7)
            rows = [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(n)]
            rhs = [rng.uniform(-1, 1) for _ in range(n)]
            box = verified_solve(rows, rhs)
            for x, exact in zip(box, _exact_solve(rows, rhs), strict=True):
                self.assertTrue(Fraction(x.lo) <= exact <= Fraction(x.hi))
                self.assertLess(x.width, 1e-10 * max(1.0, abs(float(exact))))

    def test_badly_conditioned_system(self) -> None:
        """The Hilbert matrix of size 8 has the condition number 1.5e10."""
        rows = _hilbert(8)
        rhs = [1.0] * 8
        for x, exact in zip(
            verified_solve(rows, rhs), _exact_solve(rows, rhs), strict=True
        ):
            self.assertTrue(Fraction(x.lo) <= exact <= Fraction(x.hi))
            self.assertLess(x.width, 1e-3 * abs(float(exact)))

    def test_interval_data_cover_every_system(self) -> None:
        """The box contains the solutions for matrices inside the intervals."""
        rng = random.Random(12)
        rows = [[(4.0, 4.1), (1.0, 1.05)], [(-1.0, -0.9), (3.0, 3.2)]]
        rhs = [(1.0, 1.1), (2.0, 2.1)]
        box = verified_solve(
            [[Interval(*v) for v in row] for row in rows], [Interval(*v) for v in rhs]
        )
        for _ in range(200):
            a = [[rng.choice(v) for v in row] for row in rows]
            b = [rng.choice(v) for v in rhs]
            for x, exact in zip(box, _exact_solve(a, b), strict=True):
                self.assertTrue(Fraction(x.lo) <= exact <= Fraction(x.hi))

    def test_inverse(self) -> None:
        """The product with the inverse contains the identity."""
        rows = [[2.0, -1.0, 0.3], [0.1, 3.0, 1.0], [-0.7, 0.2, 1.5]]
        inverse = verified_inverse(rows)
        for j in range(3):
            unit = [float(i == j) for i in range(3)]
            for i, exact in enumerate(_exact_solve(rows, unit)):
                x = inverse[i][j]
                self.assertTrue(Fraction(x.lo) <= exact <= Fraction(x.hi))

    def test_singular_matrix_is_refused(self) -> None:
        """No box is returned for a singular or possibly singular matrix."""
        with self.assertRaises(VerificationError):
            verified_solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])
        wide = [[Interval(0.9, 1.1), 1.0], [1.0, Interval(0.9, 1.1)]]
        with self.assertRaises(VerificationError):
            verified_solve(wide, [1.0, 0.0])

    def test_an_unbounded_box_proves_nothing(self) -> None:
        """An expanding iteration ends with an error, not with infinite bounds."""
        with self.assertRaises(VerificationError):
            contract([Interval(1.0)], [[Interval(1e30)]])
        with self.assertRaises(VerificationError):
            prove_zero(lambda x: [x[0] ** 2 + 1], lambda x: [[2 * x[0]]], [0.5])


class Eigenvalues(unittest.TestCase):
    """Bounds for symmetric matrices and enclosures of eigenpairs."""

    def test_smallest_eigenvalue_bound(self) -> None:
        """The bound is below the eigenvalue and close to it."""
        rng = random.Random(13)
        with mpmath.workdps(40):
            for _ in range(15):
                n = rng.randint(2, 6)
                b = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)]
                a = [[b[i][j] + b[j][i] for j in range(n)] for i in range(n)]
                exact = min(mpmath.eigsy(mpmath.matrix(a), eigvals_only=True))
                bound = smallest_eigenvalue_bound(a)
                self.assertLessEqual(bound, exact)
                self.assertLess(exact - bound, 1e-12)

    def test_smallest_eigenvalue_of_all_matrices_in_intervals(self) -> None:
        """The bound holds for the worst symmetric matrix inside the entries."""
        coupled = [[1.0, Interval(-0.5, 0.5)], [Interval(-0.5, 0.5), 1.0]]
        bound = smallest_eigenvalue_bound(coupled)
        self.assertLessEqual(bound, 0.5)
        self.assertGreater(bound, 0.5 - 1e-12)
        loose = [[Interval(1.9, 2.1), 0.0], [0.0, Interval(2.8, 3.2)]]
        self.assertLessEqual(smallest_eigenvalue_bound(loose), 1.9)

    def test_real_and_complex_eigenvalues(self) -> None:
        """Both kinds are enclosed for a random matrix."""
        rng = random.Random(14)
        with mpmath.workdps(40):
            found = set()
            for _ in range(20):
                n = rng.randint(2, 5)
                a = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)]
                values, vectors = mpmath.eig(mpmath.matrix(a))
                for k, value in enumerate(values):
                    if value.imag < -1e-30:
                        continue
                    if abs(value.imag) < 1e-30:
                        value = mpmath.mpc(value.real, 0)
                    start = [complex(vectors[i, k]) for i in range(n)]
                    pair = verified_eigenpair(a, complex(value), start)
                    self.assertTrue(pair.real.lo <= value.real <= pair.real.hi)
                    self.assertTrue(
                        pair.imaginary.lo <= value.imag <= pair.imaginary.hi
                    )
                    self.assertTrue(pair.modulus.lo <= abs(value) <= pair.modulus.hi)
                    self.assertLess(pair.real.width, 1e-10)
                    found.add(value.imag > 0)
            self.assertEqual(found, {True, False})

    def test_double_eigenvalue_is_refused(self) -> None:
        """A defective matrix has no enclosure of a simple eigenvalue."""
        with self.assertRaises(VerificationError):
            verified_eigenpair([[1.0, 1.0], [0.0, 1.0]], 1.0, [1.0, 0.0])


def _lagrange(x):
    """Gradient of the potential of the restricted three-body problem."""
    a, b = x
    r1 = admath.hypot(a + MU, b) ** 3
    r2 = admath.hypot(a - 1 + MU, b) ** 3
    return (
        a - (1 - MU) * (a + MU) / r1 - MU * (a - 1 + MU) / r2,
        b - (1 - MU) * b / r1 - MU * b / r2,
    )


class Zeros(unittest.TestCase):
    """Existence, uniqueness and completeness."""

    def test_certificate_of_one_zero(self) -> None:
        """The zero of ``x = cos x`` with thirty digits lies in the box."""
        proof = verify_zero(lambda x: x[0] - admath.cos(x[0]), [0.7])
        with mpmath.workdps(40):
            exact = mpmath.findroot(lambda x: x - mpmath.cos(x), 0.74)
            self.assertTrue(proof.box[0].lo < exact < proof.box[0].hi)
        self.assertLess(proof.width, 1e-14)
        self.assertTrue(proof.unique_in[0].contains(proof.box[0]))

    def test_double_zero_is_refused(self) -> None:
        """Uniqueness cannot be proved at a double zero."""
        with self.assertRaises(VerificationError):
            verify_zero(lambda x: (x[0] - 1) ** 2, [1.0])

    def test_interval_parameters(self) -> None:
        """The certificate holds for every parameter inside the interval."""
        a = Interval(1.9, 2.1)
        proof = verify_zero(lambda x: x[0] ** 2 - a, [1.4])
        self.assertTrue(proof.box[0].lo <= math.sqrt(1.9))
        self.assertTrue(proof.box[0].hi >= math.sqrt(2.1))

    def test_all_zeros_of_a_wave(self) -> None:
        """All six zeros of the sine in ``[1, 20]`` are found, and no other."""
        search = find_all_zeros(lambda x: admath.sin(x[0]), [(1, 20)])
        self.assertTrue(search.complete)
        self.assertEqual(len(search.zeros), 6)
        for k, zero in enumerate(search.zeros, start=1):
            self.assertTrue(zero.box[0].contains(k * math.pi))

    def test_all_critical_points(self) -> None:
        """The function of Himmelblau has nine critical points."""
        def gradient(x):
            a, b = x
            u, v = a * a + b - 11, a + b * b - 7
            return 4 * a * u + 2 * v, 2 * u + 4 * b * v

        search = find_all_zeros(gradient, [(-6, 6), (-6, 6)])
        self.assertTrue(search.complete)
        self.assertEqual(len(search.zeros), 9)
        self.assertTrue(
            any(
                z.box[0].contains(3.0) and z.box[1].contains(2.0) for z in search.zeros
            )
        )

    def test_lagrange_points(self) -> None:
        """The Earth-Moon problem has five equilibria, two of them triangular."""
        search = find_all_zeros(_lagrange, [(-1.5, 1.5), (-1.2, 1.2)], tolerance=1e-6)
        self.assertEqual(len(search.zeros), 5)
        triangular = [z for z in search.zeros if abs(z.midpoint[1]) > 0.5]
        self.assertEqual(len(triangular), 2)
        for zero in triangular:
            self.assertTrue(zero.box[0].contains(0.5 - MU))
            self.assertTrue(abs(zero.box[1]).contains(math.sqrt(3) / 2))
        # Undecided boxes remain only at the two singular points.
        for box in search.undecided:
            x = box[0].midpoint
            self.assertLess(min(abs(x + MU), abs(x - 1 + MU)), 1e-3)

    def test_double_zero_stays_undecided(self) -> None:
        """A double zero is reported as undecided and the search as incomplete."""
        search = find_all_zeros(lambda x: x[0] ** 2, [(-1, 1)])
        self.assertFalse(search.complete)
        self.assertEqual(search.zeros, ())


class Minima(unittest.TestCase):
    """Proved bounds of global minima."""

    def test_known_minima(self) -> None:
        """The bounds enclose the published values."""
        def camel(x):
            a, b = x
            first = (4 - 2.1 * a * a + a**4 / 3) * a * a
            return first + a * b + 4 * (b * b - 1) * b * b

        def branin(x):
            a, b = x
            c = 5.1 / (4 * math.pi**2)
            d = b - c * a * a + 5 / math.pi * a - 6
            return d * d + 10 * (1 - 1 / (8 * math.pi)) * admath.cos(a) + 10

        for function, box, value in (
            (camel, [(-3, 3), (-2, 2)], -1.031628453489877),
            (branin, [(-5, 10), (0, 15)], 0.39788735772973816),
            (
                lambda x: 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2,
                [(-2, 2), (-2, 2)],
                0.0,
            ),
        ):
            result = certify_minimum(function, box)
            self.assertTrue(result.converged)
            self.assertLessEqual(result.lower, value + 1e-15)
            self.assertGreaterEqual(result.upper, value - 1e-15)
            self.assertLess(result.upper - result.lower, 1.1e-8)

    def test_constraints(self) -> None:
        """The minimum of ``x + y`` on the unit disc is ``-sqrt 2``."""
        result = certify_minimum(
            lambda x: x[0] + x[1],
            [(-2, 2), (-2, 2)],
            constraints=[lambda x: x[0] ** 2 + x[1] ** 2 - 1],
            tolerance=1e-6,
        )
        self.assertTrue(result.lower <= -math.sqrt(2) <= result.upper)
        self.assertLess(result.upper - result.lower, 1.1e-6)

    def test_infeasible_problem(self) -> None:
        """An empty feasible set is proved to be empty."""
        with self.assertRaises(VerificationError):
            certify_minimum(
                lambda x: x[0], [(0, 1)], constraints=[lambda x: x[0] ** 2 + 1]
            )


class Integrals(unittest.TestCase):
    """Proved bounds of integrals."""

    def test_known_integrals(self) -> None:
        """The interval contains the closed form."""
        with mpmath.workdps(40):
            for function, a, b, exact in (
                (admath.sin, 0.0, 1.0, 1 - mpmath.cos(1)),
                (lambda x: admath.exp(-x * x), -2.0, 3.0, None),
                (lambda x: 1 / (1 + 25 * x * x), -1.0, 1.0, 2 * mpmath.atan(5) / 5),
                (lambda x: admath.sqrt(1 + x), 0.0, 3.0, mpmath.mpf(14) / 3),
            ):
                if exact is None:
                    exact = (
                        mpmath.sqrt(mpmath.pi) / 2 * (mpmath.erf(3) + mpmath.erf(2))
                    )
                result = verified_integral(function, a, b)
                self.assertTrue(result.converged)
                self.assertTrue(result.value.lo <= exact <= result.value.hi)
                self.assertLess(result.value.width, 1e-10)

    def test_reversed_limits(self) -> None:
        """Exchanged limits change the sign."""
        forward = verified_integral(admath.exp, 0.0, 1.0).value
        backward = verified_integral(admath.exp, 1.0, 0.0).value
        self.assertTrue((forward + backward).contains(0.0))

    def test_divergent_integral_is_refused(self) -> None:
        """No finite interval is returned for ``1/x`` on ``[0, 1]``."""
        try:
            result = verified_integral(lambda x: 1 / x, 0.0, 1.0, max_pieces=200)
        except (VerificationError, ZeroDivisionError, ValueError):
            return
        self.assertFalse(result.converged)


if __name__ == "__main__":
    unittest.main()
