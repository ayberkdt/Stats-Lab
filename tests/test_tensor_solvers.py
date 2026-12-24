"""Linear systems in train form against elimination, closed forms and fractions."""

from __future__ import annotations

import importlib.util
import math
import random
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

from test_tensor_operators import (
    dense,
    distance,
    entries,
    random_matrix,
    random_train,
    times,
)

from uncertis.numerics.linalg import use_backend
from uncertis.numerics.tensor import (
    IndefiniteError,
    TensorMatrix,
    TensorTrain,
    certify_distance,
    certify_kronecker_solution,
    certify_residual,
    certify_solution,
    exponential_sum,
    invert_kronecker_sum,
    solve_tensor_system,
    tensor_conjugate_gradient,
    tensor_gmres,
    tensor_residual,
)

BACKENDS = ("python", "numpy") if importlib.util.find_spec("numpy") else ("python",)


def laplace(n, shift=0.0) -> list[list[float]]:
    """Return the matrix of ``-u'' + shift u`` on (0, 1) with zero at the ends."""
    h = 1.0 / (n + 1)
    return [
        [
            2.0 / h**2 + shift if i == j else -1.0 / h**2 if abs(i - j) == 1 else 0.0
            for j in range(n)
        ]
        for i in range(n)
    ]


def eliminated(a, b) -> list[float]:
    """Return the solution of a complete system with row exchanges."""
    rows = [[*row, v] for row, v in zip(a, b, strict=True)]
    n = len(rows)
    for k in range(n):
        best = max(range(k, n), key=lambda r: abs(rows[r][k]))
        rows[k], rows[best] = rows[best], rows[k]
        for r in range(k + 1, n):
            f = rows[r][k] / rows[k][k]
            rows[r] = [v - f * w for v, w in zip(rows[r], rows[k], strict=True)]
    x = [0.0] * n
    for k in reversed(range(n)):
        known = math.fsum(rows[k][j] * x[j] for j in range(k + 1, n))
        x[k] = (rows[k][n] - known) / rows[k][k]
    return x


def positive(rng, n, spread) -> list[list[float]]:
    """Return a symmetric matrix with eigenvalues between ``10^-spread`` and one."""
    a = [
        [float(i == j) * 10 ** (-spread * rng.random()) for j in range(n)]
        for i in range(n)
    ]
    for i in range(n):
        for j in range(i):
            angle = rng.uniform(0, math.pi)
            c, s = math.cos(angle), math.sin(angle)
            for row in a:
                row[i], row[j] = c * row[i] - s * row[j], s * row[i] + c * row[j]
            a[i], a[j] = (
                [c * u - s * v for u, v in zip(a[i], a[j], strict=True)],
                [s * u + c * v for u, v in zip(a[i], a[j], strict=True)],
            )
    return [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]


def residual(matrix, x, b) -> float:
    """Return the relative residual of the complete system."""
    image = [row[0] for row in times(matrix, [[v] for v in x])]
    return distance(image, b)


class AlternatingTests(unittest.TestCase):
    """ALS, MALS and AMEn."""

    def test_random_systems_agree_with_elimination(self) -> None:
        """Definite, coercive and general matrices of several scales.

        The solution is compared with an elimination of the complete matrix, and the
        reported residual with the residual of the complete system.
        """
        rng = random.Random(21)
        for backend in BACKENDS:
            with use_backend(backend):
                for trial in range(12):
                    n = [rng.randint(2, 3) for _ in range(rng.randint(2, 3))]
                    kind = ("definite", "coercive", "general")[trial % 3]
                    parts = [positive(rng, m, 1.0) for m in n]
                    if kind == "coercive":
                        parts = [
                            [
                                [
                                    v + 0.5 * ((i < j) - (i > j))
                                    for j, v in enumerate(row)
                                ]
                                for i, row in enumerate(a)
                            ]
                            for a in parts
                        ]
                    matrix = TensorMatrix.kronecker_sum(parts)
                    if kind == "general":
                        matrix = random_matrix(rng, n, n, 1) - matrix
                    scale = 10.0 ** rng.choice((0, -90, 90))
                    matrix = matrix.scaled(scale)
                    b = random_train(rng, n, 2, 10.0 ** rng.choice((0, 60)))
                    full, right = dense(matrix), entries(b)
                    exact = eliminated(full, right)
                    for method in ("amen", "mals"):
                        found = solve_tensor_system(
                            matrix, b, tolerance=1e-9, structure=kind, method=method
                        )
                        x = entries(found.solution)
                        true = residual(full, x, right)
                        self.assertTrue(found.converged, (backend, trial, method))
                        self.assertAlmostEqual(found.residual, true, delta=1e-12)
                        self.assertLessEqual(true, 1.01e-9)
                        self.assertLess(distance(x, exact), 1e-5)

    def test_convergence_is_never_claimed_with_too_small_ranks(self) -> None:
        """A rank limit below the rank of the solution ends without convergence."""
        rng = random.Random(22)
        seen = 0
        for trial in range(15):
            n = (3, 4, 3)
            matrix = TensorMatrix.kronecker_sum([positive(rng, m, 2.0) for m in n])
            b = random_train(rng, n, 3)
            limit = 1 + trial % 2
            found = solve_tensor_system(matrix, b, tolerance=1e-8, max_rank=limit)
            true = residual(dense(matrix), entries(found.solution), entries(b))
            self.assertLessEqual(max(found.solution.ranks), limit)
            self.assertAlmostEqual(found.residual, true, delta=1e-10)
            self.assertEqual(found.converged, true <= 1e-8)
            if not found.converged:
                seen += 1
                self.assertTrue(found.limited)
                self.assertGreater(true, 1e-8)
                self.assertIn("rank limit", found.reason)
        self.assertGreater(seen, 10)

    def test_a_poisson_problem_with_a_known_solution(self) -> None:
        """An eigenvector as right side: ``16^12`` unknowns, one division."""
        d, n = 12, 16
        wave = [math.sin(math.pi * (i + 1) / (n + 1)) for i in range(n)]
        value = d * 4.0 * (n + 1) ** 2 * math.sin(0.5 * math.pi / (n + 1)) ** 2
        b = TensorTrain.from_vectors([wave] * d)
        matrix = TensorMatrix.kronecker_sum([laplace(n)] * d)
        found = solve_tensor_system(matrix, b, tolerance=1e-10)
        self.assertTrue(found.converged)
        self.assertEqual(max(found.solution.ranks), 1)
        exact = b.scaled(1.0 / value)
        gap = (found.solution - exact).norm
        self.assertLess(gap / exact.norm, 1e-9)
        # The bound of the error holds, and it is not far away.
        self.assertLessEqual(gap, found.error_bound(value) * (1 + 1e-6) + 1e-13 * gap)

    def test_the_residual_is_not_the_error(self) -> None:
        """For a bad condition the error exceeds the residual, not its bound."""
        rng = random.Random(23)
        parts = [positive(rng, 4, 5.0) for _ in range(3)]
        matrix = TensorMatrix.kronecker_sum(parts)
        b = random_train(rng, (4, 4, 4), 2)
        found = solve_tensor_system(matrix, b, tolerance=1e-4)
        exact = eliminated(dense(matrix), entries(b))
        gap = [p - q for p, q in zip(entries(found.solution), exact, strict=True)]
        relative = math.hypot(*gap) / math.hypot(*exact)
        smallest = invert_kronecker_sum(parts).smallest
        self.assertGreater(relative, 0.0)
        self.assertLessEqual(math.hypot(*gap), found.error_bound(smallest) * (1 + 1e-9))
        with self.assertRaises(ValueError):
            found.error_bound(0.0)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is not installed")
    def test_large_cores_that_are_almost_empty(self) -> None:
        """The path for difference operators gives the numbers of the plain product."""
        from uncertis.numerics.tensor._kernels import NumPyKernels, _Blocks

        n, rng = 128, random.Random(12)
        kernels = NumPyKernels()
        groups = [[a * n + i for a in range(3)] for i in range(n)]
        numbers = [0.0] * (3 * n * 2 * n)
        for i, rows in enumerate(groups):
            for row in rows:
                for j in (i - 1, i, i + 1):
                    if 0 <= j < n:
                        numbers[row * 2 * n + 2 * j + rng.randrange(2)] = rng.gauss(
                            0, 1
                        )
        block = kernels.matrix(numbers, 3 * n)
        link = kernels.linked(block, groups)
        self.assertIsInstance(link, _Blocks)
        other = kernels.matrix([rng.gauss(0, 1) for _ in range(2 * n * 5)], 2 * n)
        found = kernels.through(link, other)
        self.assertLess(abs(found - block @ other).max(), 1e-13)
        # A full matrix keeps its form.
        full = kernels.matrix([1.0] * (3 * n * 2 * n), 3 * n)
        self.assertNotIsInstance(kernels.linked(full, groups), _Blocks)
        # A system whose solution is known, with these cores in every contraction.
        line = [
            [2.0 * (i == j) - (abs(i - j) == 1) + 0.1 * (j == i + 1) for j in range(n)]
            for i in range(n)
        ]
        matrix = TensorMatrix.kronecker_sum([line] * 3)
        right = TensorTrain.from_vectors([[1.0] * n] * 3)
        with use_backend("numpy"):
            solution = solve_tensor_system(
                matrix, right, tolerance=1e-7, structure="coercive"
            )
        self.assertTrue(solution.converged, solution.reason)
        rest = matrix.apply(solution.solution, tolerance=0.0).train - right
        self.assertLess(rest.norm, 3e-7 * right.norm)

    def test_fixed_ranks(self) -> None:
        """ALS finds a solution whose ranks it is given, and says when it cannot."""
        rng = random.Random(24)
        n = (4, 3, 4, 3)
        matrix = TensorMatrix.kronecker_sum([positive(rng, m, 1.0) for m in n])
        exact = random_train(rng, n, 2)
        b = matrix @ exact
        start = TensorTrain(
            [
                [
                    [[rng.gauss(0, 1) for _ in range(right)] for _ in range(left)]
                    for _ in range(m)
                ]
                for m, left, right in zip(n, (1, 2, 2, 2), (2, 2, 2, 1), strict=True)
            ]
        )
        found = solve_tensor_system(
            matrix, b, tolerance=1e-9, method="als", start=start, max_sweeps=200
        )
        self.assertTrue(found.converged)
        self.assertLess(distance(entries(found.solution), entries(exact)), 1e-7)
        poor = solve_tensor_system(
            matrix, b, tolerance=1e-9, method="als", start=start.round(None, 1)
        )
        true = residual(dense(matrix), entries(poor.solution), entries(b))
        self.assertEqual(poor.converged, true <= 1e-9)
        with self.assertRaises(ValueError):
            solve_tensor_system(matrix, b, method="als")

    def test_wrong_claims_about_the_matrix_are_found(self) -> None:
        """No symmetry, no positive definiteness, wrong shapes and options."""
        b = TensorTrain.from_vectors([[1.0, 2.0], [1.0, -1.0]])
        skew = TensorMatrix.kronecker_sum([[[2.0, 1.0], [-1.0, 2.0]]] * 2)
        with self.assertRaises(ValueError):
            solve_tensor_system(skew, b)
        for n in (2, 40):
            bad = [[float(i == j) * (-1.0) ** i for j in range(n)] for i in range(n)]
            good = [[float(i == j) * 0.5 for j in range(n)] for i in range(n)]
            wrong = TensorMatrix.kronecker_sum([bad, good])
            side = TensorTrain.from_vectors([[1.0 + 0.1 * i for i in range(n)]] * 2)
            with self.assertRaises(IndefiniteError):
                solve_tensor_system(wrong, side)
            found = solve_tensor_system(wrong, side, structure="general")
            self.assertTrue(found.converged)
        good = TensorMatrix.identity((2, 2))
        for options in (
            {"method": "best"},
            {"structure": "nice"},
            {"tolerance": 0.0},
            {"max_rank": 0},
            {"start": TensorTrain.from_vectors([[1.0]])},
        ):
            with self.assertRaises(ValueError):
                solve_tensor_system(good, b, **options)
        with self.assertRaises(ValueError):
            solve_tensor_system(TensorMatrix.identity((2, 3)), b)

    def test_trivial_right_sides(self) -> None:
        """Zero, and a problem with a single index."""
        matrix = TensorMatrix.kronecker_sum([laplace(3)] * 2)
        zero = TensorTrain.from_vectors([[0.0] * 3] * 2)
        for solver in (solve_tensor_system, tensor_conjugate_gradient, tensor_gmres):
            found = solver(matrix, zero)
            self.assertTrue(found.converged)
            self.assertEqual(found.solution.norm, 0.0)
        one = solve_tensor_system(
            TensorMatrix.kronecker_sum([laplace(5)]),
            TensorTrain.from_vectors([[1.0] * 5]),
        )
        self.assertTrue(one.converged)
        exact = eliminated(laplace(5), [1.0] * 5)
        self.assertLess(distance(entries(one.solution), exact), 1e-10)

    def test_small_systems_without_a_structure_are_solved_as_a_whole(self) -> None:
        """A condition number of 1e9 is no obstacle, and scales are kept."""
        rng = random.Random(81)
        shape = (4, 3, 5)
        for backend in BACKENDS:
            for scale in (1.0, 1e-150, 1e150):
                parts = []
                for n in shape:
                    a = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)]
                    # One column nearly depends on the others.
                    for row in a:
                        row[0] = row[1] + 1e-3 * row[0]
                    parts.append(a)
                other = [
                    [[rng.gauss(0, 1e-9) for _ in range(n)] for _ in range(n)]
                    for n in shape
                ]
                matrix = TensorMatrix.sum_of_products([parts, other], shape)
                exact = TensorTrain.from_vectors(
                    [[rng.gauss(0, 1) for _ in range(n)] for n in shape]
                )
                with use_backend(backend), self.subTest(backend, scale=scale):
                    scaled = matrix.scaled(scale)
                    found = solve_tensor_system(
                        scaled, scaled @ exact, tolerance=1e-11, structure="general"
                    )
                    self.assertTrue(found.converged)
                    self.assertEqual(found.iterations, 0)
                    self.assertIn("as a whole", found.reason)
                    gap = (found.solution - exact).norm / exact.norm
                    self.assertLess(gap, 1e-5)
        # A limit of the ranks still needs the iteration.
        with use_backend(BACKENDS[-1]):
            full = TensorTrain.from_array(
                [[rng.gauss(0, 1) for _ in range(6)] for _ in range(6)]
            )
            unit = TensorMatrix.kronecker_product(
                [[[float(i == j) for j in range(6)] for i in range(6)]] * 2
            )
            low = solve_tensor_system(
                unit, full, tolerance=1e-8, structure="general", max_rank=2
            )
            self.assertFalse(low.converged)
            self.assertEqual(max(low.solution.ranks), 2)
            best = full.truncated(None, max_rank=2).relative_error
            self.assertAlmostEqual(low.residual, best, places=6)

    def test_both_backends_give_the_same_solution(self) -> None:
        """Arrays and lists differ only within the tolerance."""
        if len(BACKENDS) < 2:
            self.skipTest("NumPy is not installed")
        n, d = 10, 4
        bump = [math.exp(-((i / n - 0.4) ** 2) * 8.0) for i in range(n)]
        potential = TensorTrain.from_vectors([bump] * d).scaled(200.0)
        matrix = TensorMatrix.kronecker_sum([laplace(n)] * d)
        matrix = matrix + TensorMatrix.diagonal(potential)
        b = TensorTrain.from_vectors([[1.0] * n] * d)
        found = []
        for backend in BACKENDS:
            with use_backend(backend):
                found.append(solve_tensor_system(matrix, b, tolerance=1e-9))
                self.assertTrue(found[-1].converged)
        gap = (found[0].solution - found[1].solution).norm
        self.assertLess(gap / found[0].solution.norm, 1e-8)


class SeparableTests(unittest.TestCase):
    """Sums of exponentials and the direct solver that follows from them."""

    def test_the_bound_for_the_reciprocal_holds(self) -> None:
        """Forty digits at many places; the bound is met and not wasted."""
        with localcontext() as context:
            context.prec = 40
            for ratio, tolerance in (
                (1.0, 0.2),
                (30.0, 1e-3),
                (1e6, 1e-8),
                (1e4, 1e-12),
            ):
                found = exponential_sum(ratio, tolerance)
                self.assertLessEqual(found.error, tolerance)
                worst = Decimal(0)
                for i in range(120):
                    x = Decimal(ratio) ** (Decimal(i) / 119)
                    total = sum(
                        Decimal(w) * (-Decimal(t) * x).exp()
                        for w, t in zip(found.weights, found.exponents, strict=True)
                    )
                    worst = max(worst, abs(1 - x * total))
                self.assertLessEqual(float(worst), found.error * (1 + 1e-6) + 1e-15)
                self.assertGreater(float(worst), 0.05 * found.error)
        self.assertLessEqual(len(exponential_sum(1e6, 1e-8).weights), 80)
        for bad in ((0.5, 0.1), (math.inf, 0.1), (2.0, 1e-16), (2.0, 1.0)):
            with self.assertRaises(ValueError):
                exponential_sum(*bad)

    def test_the_error_bound_of_the_direct_solver_holds(self) -> None:
        """With and without mass matrices, for crude and fine sums."""
        rng = random.Random(31)
        for backend in BACKENDS:
            with use_backend(backend):
                for trial in range(16):
                    n = [rng.randint(1, 4) for _ in range(rng.randint(1, 3))]
                    parts = [positive(rng, m, 2.0) for m in n]
                    masses = [positive(rng, m, 0.5) for m in n] if trial % 2 else None
                    inverse = invert_kronecker_sum(
                        parts, masses, tolerance=10.0 ** -(1 + trial % 8)
                    )
                    b = random_train(rng, n, 2, 1e50 if trial % 3 else 1.0)
                    found = inverse.solve(b, 1e-3 * inverse.error)
                    full = dense(TensorMatrix.kronecker_sum(parts, masses))
                    exact = eliminated(full, entries(b))
                    x = entries(found.solution)
                    gap = [p - q for p, q in zip(x, exact, strict=True)]
                    weight = (
                        dense(TensorMatrix.kronecker_product(masses))
                        if masses
                        else dense(TensorMatrix.identity(n))
                    )
                    size = [
                        math.sqrt(
                            math.fsum(
                                p * q
                                for p, row in zip(
                                    v, times(weight, [[w] for w in v]), strict=True
                                )
                                for q in row
                            )
                        )
                        for v in (gap, x)
                    ]
                    bound = found.relative_error
                    self.assertLessEqual(size[0] / size[1], bound * (1 + 1e-6))
                    self.assertLess(bound, 1.3 * 10.0 ** -(1 + trial % 8))

    def test_an_indefinite_part_is_allowed_an_indefinite_sum_is_not(self) -> None:
        """Only the sum has to be positive definite."""
        parts = [[[-1.0, 0.0], [0.0, 3.0]], [[2.0, 0.0], [0.0, 5.0]]]
        inverse = invert_kronecker_sum(parts, tolerance=1e-10)
        self.assertAlmostEqual(inverse.smallest, 1.0)
        found = dense(inverse.matrix())
        for i, value in enumerate((1.0, 4.0, 5.0, 8.0)):
            self.assertAlmostEqual(found[i][i] * value, 1.0, delta=1e-9)
        parts[0][0][0] = -2.0
        with self.assertRaises(ValueError):
            invert_kronecker_sum(parts)
        for wrong in ([], [[[1.0, 2.0], [0.0, 1.0]]]):
            with self.assertRaises(ValueError):
                invert_kronecker_sum(wrong)
        with self.assertRaises(ValueError):
            invert_kronecker_sum([[[1.0]]], [[[-1.0]]])

    def test_a_rank_limit_enters_the_bound(self) -> None:
        """The bound of a truncated solution contains what was cut off."""
        n = 8
        inverse = invert_kronecker_sum([laplace(n)] * 3, tolerance=1e-9)
        b = TensorTrain.from_vectors([[1.0] * n] * 3)
        fine, crude = inverse.solve(b), inverse.solve(b, max_rank=2)
        self.assertEqual(fine.limited, ())
        self.assertEqual(crude.limited, (0, 1))
        gap = (fine.solution - crude.solution).norm / crude.solution.norm
        self.assertGreater(gap, 1e-6)
        self.assertGreaterEqual(crude.relative_error + fine.relative_error, gap)

    def test_the_torsion_of_a_box_in_many_dimensions(self) -> None:
        """The mean of ``-Laplace u = 1`` against a one-dimensional integral.

        In the eigenbasis of the difference matrix the sum over all grid points is an
        integral over products, computed here with the midpoint rule and without the
        library.
        """
        n, d = 10, 8
        inverse = invert_kronecker_sum([laplace(n)] * d, tolerance=1e-9)
        ones = [1.0] * n
        found = inverse.solve(TensorTrain.from_vectors([ones] * d))
        total = found.solution.contracted([ones] * d)
        values = [
            4.0 * (n + 1) ** 2 * math.sin(0.5 * math.pi * k / (n + 1)) ** 2
            for k in range(1, n + 1)
        ]
        shares = []
        for k in range(1, n + 1):
            wave = [math.sin(math.pi * k * (i + 1) / (n + 1)) for i in range(n)]
            shares.append(math.fsum(wave) ** 2 / math.fsum(v * v for v in wave))
        exact, h = 0.0, 0.01
        for m in range(-2600, 300):
            t = math.exp(m * h)
            one = math.fsum(
                s * math.exp(-t * v) for s, v in zip(shares, values, strict=True)
            )
            exact += h * t * one**d
        self.assertAlmostEqual(total / exact, 1.0, delta=1e-8)


class KrylovTests(unittest.TestCase):
    """Conjugate gradients and GMRES on trains."""

    def test_the_methods_agree(self) -> None:
        """A problem with a coupling, solved by three independent methods."""
        n, d = 7, 3
        points = [(i + 1) / (n + 1) for i in range(n)]
        bump = TensorTrain.from_vectors([[math.exp(-x) for x in points]] * d)
        matrix = TensorMatrix.kronecker_sum([laplace(n)] * d)
        matrix = matrix + TensorMatrix.diagonal(bump.scaled(30.0))
        b = TensorTrain.from_vectors([[1.0] * n] * d)
        near = invert_kronecker_sum([laplace(n)] * d, tolerance=1e-2).matrix(1e-3)
        exact = eliminated(dense(matrix), entries(b))
        for solver in (tensor_conjugate_gradient, tensor_gmres):
            found = solver(matrix, b, preconditioner=near, tolerance=1e-8)
            self.assertTrue(found.converged, solver.__name__)
            self.assertLess(distance(entries(found.solution), exact), 1e-7)
            self.assertAlmostEqual(
                found.residual,
                residual(dense(matrix), entries(found.solution), entries(b)),
                delta=1e-12,
            )

    def test_a_nonsymmetric_system(self) -> None:
        """GMRES without a preconditioner on a small problem with convection."""
        parts = [[[3.0, -1.5, 0.0], [-0.5, 3.0, -1.5], [0.0, -0.5, 3.0]]] * 2
        matrix = TensorMatrix.kronecker_sum(parts)
        b = TensorTrain.from_vectors([[1.0, 2.0, 0.0]] * 2)
        found = tensor_gmres(matrix, b, tolerance=1e-10)
        self.assertTrue(found.converged)
        exact = eliminated(dense(matrix), entries(b))
        self.assertLess(distance(entries(found.solution), exact), 1e-9)
        with self.assertRaises(ValueError):
            tensor_conjugate_gradient(matrix, b)
        negative = TensorMatrix.identity((3, 3)).scaled(-1.0)
        with self.assertRaises(IndefiniteError):
            tensor_conjugate_gradient(negative, b)

    def test_a_rank_limit_prevents_convergence(self) -> None:
        """The result says that the limit was too small."""
        n = 8
        matrix = TensorMatrix.kronecker_sum([laplace(n)] * 2)
        b = TensorTrain.from_vectors([[1.0] * n] * 2)
        near = invert_kronecker_sum([laplace(n)] * 2, tolerance=0.1).matrix()
        for solver in (tensor_conjugate_gradient, tensor_gmres):
            found = solver(matrix, b, preconditioner=near, max_rank=1)
            self.assertFalse(found.converged)
            self.assertTrue(found.limited)
            self.assertGreater(found.residual, 1e-8)


class CertificateTests(unittest.TestCase):
    """Bounds that contain every rounding error."""

    def exact_entries(self, train) -> list[Fraction]:
        """Return the entries as fractions."""
        rows = [[Fraction(1)]]
        for core in train.cores:
            rows = [
                [
                    sum(
                        (p * Fraction(m[a][b]) for a, p in enumerate(row)),
                        Fraction(0),
                    )
                    for b in range(len(m[0]))
                ]
                for row in rows
                for m in core
            ]
        return [row[0] for row in rows]

    def test_distances_are_the_exact_ones_rounded_up(self) -> None:
        """The square of the bound against fractions, also for tiny numbers."""
        rng = random.Random(41)
        for trial in range(20):
            shape = [rng.randint(1, 3) for _ in range(rng.randint(1, 3))]
            a = random_train(rng, shape, 3, (1.0, 1e-160, 1e150)[trial % 3])
            b = a.round((1e-12, 0.2)[trial % 2])
            exact = sum(
                (p - q) ** 2
                for p, q in zip(
                    self.exact_entries(a), self.exact_entries(b), strict=True
                )
            )
            bound = Fraction(certify_distance(a, b)) ** 2
            self.assertGreaterEqual(bound, exact)
            self.assertLessEqual(bound, exact * (1 + Fraction(1, 2**50)))
        same = random_train(rng, (2, 2), 2)
        self.assertEqual(certify_distance(same, same), 0.0)
        with self.assertRaises(ValueError):
            certify_distance(same, random_train(rng, (2, 3), 2))
        with self.assertRaises(ValueError):
            certify_distance(same, TensorTrain.from_vectors([[math.nan, 1.0]] * 2))

    def test_residuals_against_fractions(self) -> None:
        """``b - A x`` with fractions for small random problems."""
        rng = random.Random(42)
        for _ in range(12):
            d = rng.randint(1, 2)
            m, n = ([rng.randint(1, 3) for _ in range(d)] for _ in range(2))
            matrix = random_matrix(rng, m, n, 2)
            x, b = random_train(rng, n, 2), random_train(rng, m, 2)
            table = self.exact_entries(matrix.as_train())
            # The entries are ordered by pairs of row and column of every core.
            sums = dict.fromkeys(range(math.prod(m)), Fraction(0))
            values = self.exact_entries(x)
            for place, v in enumerate(table):
                row = column = 0
                rest = place
                digits = []
                for p, q in zip(reversed(m), reversed(n), strict=True):
                    rest, digit = divmod(rest, p * q)
                    digits.append(divmod(digit, q))
                for (i, j), p, q in zip(reversed(digits), m, n, strict=True):
                    row, column = row * p + i, column * q + j
                sums[row] += v * values[column]
            exact = sum((v - sums[i]) ** 2 for i, v in enumerate(self.exact_entries(b)))
            bound = Fraction(certify_residual(matrix, x, b)) ** 2
            self.assertGreaterEqual(bound, exact)
            self.assertLessEqual(bound, exact * (1 + Fraction(1, 2**50)))

    def test_a_certificate_for_a_large_system(self) -> None:
        """Whatever the method, and also for a solution that is wrong."""
        n, d = 12, 5
        parts = [laplace(n)] * d
        b = TensorTrain.from_vectors([[1.0] * n] * d)
        matrix = TensorMatrix.kronecker_sum(parts)
        found = solve_tensor_system(matrix, b, tolerance=1e-9)
        proof = certify_kronecker_solution(parts, found.solution, b)
        self.assertLess(proof.relative, 1e-7)
        self.assertAlmostEqual(
            proof.residual / tensor_residual(matrix, found.solution, b), 1.0, delta=1e-4
        )
        exact = invert_kronecker_sum(parts).smallest
        self.assertLessEqual(proof.smallest, exact * (1 + 1e-12))
        self.assertGreater(proof.smallest, exact * (1 - 1e-9))
        wrong = found.solution.scaled(1.01)
        self.assertGreater(
            certify_kronecker_solution(parts, wrong, b).absolute,
            0.0099 * found.solution.norm,
        )
        useless = certify_solution(matrix, found.solution, b, 1e-12)
        self.assertEqual(useless.relative, math.inf)

    def test_nothing_is_certified_without_a_reason(self) -> None:
        """Indefinite sums, parts that are not symmetric, bounds of zero."""
        b = TensorTrain.from_vectors([[1.0, 1.0]] * 2)
        for parts in (
            [[[-1.0, 0.0], [0.0, 1.0]]] * 2,
            [[[1.0, 1e-9], [0.0, 1.0]]] * 2,
        ):
            with self.assertRaises(ValueError):
                certify_kronecker_solution(parts, b, b)
        with self.assertRaises(ValueError):
            certify_solution(TensorMatrix.identity((2, 2)), b, b, 0.0)
        with self.assertRaises(ValueError):
            certify_residual(TensorMatrix.identity((2, 3)), b, b)


if __name__ == "__main__":
    unittest.main()
