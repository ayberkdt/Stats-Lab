"""Batch Gaussian log density with one factorization (ADR-0358).

References come from routes that share no code with the routine: exact
``Fraction`` arithmetic with an explicit inverse (adjugate) and determinant,
a closed form for a standard normal, and 40-digit mpmath values stored in
``tests/data/batch_gaussian_oracles.json``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import unittest
from fractions import Fraction
from pathlib import Path

from uncertis.numerics.linalg import (
    CholeskyFactorization,
    PythonBackend,
    WhiteningCholeskyFactorization,
    use_backend,
)
from uncertis.stats.multivariate import (
    BatchLogDensity,
    MultivariateNormal,
    batch_log_pdf,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
DATA = Path(__file__).parent / "data" / "batch_gaussian_oracles.json"
UNIT_ROUNDOFF = 2.0**-53

SIGMA = (
    (Fraction(4), Fraction(2), Fraction(0)),
    (Fraction(2), Fraction(5), Fraction(1)),
    (Fraction(0), Fraction(1), Fraction(3)),
)
MEAN = (Fraction(1, 2), Fraction(-1), Fraction(3, 4))
POINTS = (
    (Fraction(0), Fraction(0), Fraction(0)),
    (Fraction(1), Fraction(2), Fraction(-3)),
    (Fraction(1, 2), Fraction(-1), Fraction(3, 4)),
    (Fraction(-7, 3), Fraction(5, 7), Fraction(11, 5)),
    (Fraction(3), Fraction(3), Fraction(3)),
    (Fraction(-1, 8), Fraction(1, 16), Fraction(100)),
    (Fraction(2), Fraction(-5), Fraction(1, 3)),
)


def exact_determinant(matrix: tuple[tuple[Fraction, ...], ...]) -> Fraction:
    """Return the determinant of a 3 by 3 rational matrix by cofactors."""
    (a, b, c), (d, e, f), (g, h, i) = matrix
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def exact_inverse(
    matrix: tuple[tuple[Fraction, ...], ...],
) -> tuple[tuple[Fraction, ...], ...]:
    """Return the inverse of a 3 by 3 rational matrix by the adjugate."""
    (a, b, c), (d, e, f), (g, h, i) = matrix
    det = exact_determinant(matrix)
    cofactors = (
        (e * i - f * h, -(d * i - f * g), d * h - e * g),
        (-(b * i - c * h), a * i - c * g, -(a * h - b * g)),
        (b * f - c * e, -(a * f - c * d), a * e - b * d),
    )
    return tuple(
        tuple(cofactors[column][row] / det for column in range(3)) for row in range(3)
    )


def exact_quadratic(
    inverse: tuple[tuple[Fraction, ...], ...],
    point: tuple[Fraction, ...],
    mean: tuple[Fraction, ...],
) -> Fraction:
    """Return ``(x - mu)' inverse (x - mu)`` exactly."""
    centered = [x - m for x, m in zip(point, mean, strict=True)]
    return sum(
        (centered[i] * inverse[i][j] * centered[j] for i in range(3) for j in range(3)),
        Fraction(0),
    )


def as_floats(row: tuple[Fraction, ...]) -> tuple[float, ...]:
    """Return a rational row as exactly rounded floats."""
    return tuple(float(value) for value in row)


def build_law() -> MultivariateNormal:
    """Return the law of the rational fixture under the active backend."""
    return MultivariateNormal(as_floats(MEAN), tuple(as_floats(row) for row in SIGMA))


def relative(first: float, second: float) -> float:
    """Return ``|first - second| / max(|second|, tiny)``."""
    return abs(first - second) / max(abs(second), 1e-300)


class CountingBackend(PythonBackend):
    """Python backend that counts its factorizations."""

    def __init__(self) -> None:
        """Store the fixture."""
        super().__init__()
        self.factorizations = 0

    def factorize(self, matrix, *, jitter=0.0, symmetry_tolerance=None):  # type: ignore[no-untyped-def]
        """Count and delegate."""
        self.factorizations += 1
        return super().factorize(
            matrix, jitter=jitter, symmetry_tolerance=symmetry_tolerance
        )


class PlainFactor:
    """A factorization with only the older protocol's methods."""

    def __init__(self, inner: CholeskyFactorization) -> None:
        """Store the fixture."""
        self.inner = inner
        self.lower = inner.lower
        self.jitter = inner.jitter

    def solve_lower(self, right_hand_side):  # type: ignore[no-untyped-def]
        """Delegate."""
        return self.inner.solve_lower(right_hand_side)

    def solve(self, right_hand_side):  # type: ignore[no-untyped-def]
        """Delegate."""
        return self.inner.solve(right_hand_side)

    def multiply_lower(self, vector):  # type: ignore[no-untyped-def]
        """Delegate."""
        return self.inner.multiply_lower(vector)

    def log_det(self) -> float:
        """Delegate."""
        return self.inner.log_det()

    def inverse(self):  # type: ignore[no-untyped-def]
        """Delegate."""
        return self.inner.inverse()


class ExactReferenceTests(unittest.TestCase):
    """The batch against exact rational arithmetic."""

    def test_determinant_and_quadratic_forms_are_exact_before_the_log(self) -> None:
        """Determinant and quadratic forms are exact before the log."""
        law = build_law()
        det = exact_determinant(SIGMA)
        self.assertEqual(det, 44)
        inverse = exact_inverse(SIGMA)
        # the exact inverse really inverts Sigma
        for row in range(3):
            for col in range(3):
                entry = sum(
                    (SIGMA[row][k] * inverse[k][col] for k in range(3)),
                    Fraction(0),
                )
                self.assertEqual(entry, 1 if row == col else 0)
        self.assertLess(relative(law._factor.log_det(), math.log(44)), 1e-14)
        centered = [
            tuple(float(x - m) for x, m in zip(point, MEAN, strict=True))
            for point in POINTS
        ]
        norms = law._factor.whitened_squared_norms(centered)
        for point, norm in zip(POINTS, norms, strict=True):
            exact = exact_quadratic(inverse, point, MEAN)
            self.assertLess(relative(norm, float(exact)), 1e-14)

    def test_log_densities_match_the_exact_quadratic_form(self) -> None:
        """Log densities match the exact quadratic form."""
        law = build_law()
        inverse = exact_inverse(SIGMA)
        result = batch_log_pdf(law, [as_floats(p) for p in POINTS])
        self.assertIsInstance(result, BatchLogDensity)
        self.assertEqual(len(result), len(POINTS))
        constant = 3 * math.log(2.0 * math.pi) + math.log(44)
        for point, value in zip(POINTS, result.values, strict=True):
            quadratic = float(exact_quadratic(inverse, point, MEAN))
            expected = -0.5 * (constant + quadratic)
            self.assertLess(abs(value - expected), 1e-13 * max(1.0, abs(expected)))

    def test_standard_normal_closed_form(self) -> None:
        """Standard normal closed form."""
        law = MultivariateNormal((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)))
        points = [(0.0, 0.0), (1.0, 2.0), (-3.0, 0.5)]
        result = batch_log_pdf(law, points)
        for point, value in zip(points, result.values, strict=True):
            expected = -math.log(2.0 * math.pi) - 0.5 * (point[0] ** 2 + point[1] ** 2)
            self.assertLess(abs(value - expected), 1e-14)


class AgreementTests(unittest.TestCase):
    """The batch against ``log_pdf``, block sizes and backends."""

    def setUp(self) -> None:
        """Build the shared points."""
        self.points = [as_floats(point) for point in POINTS]

    def test_python_backend_is_bit_identical_to_log_pdf(self) -> None:
        """Python backend is bit identical to log pdf."""
        law = build_law()
        result = batch_log_pdf(law, self.points)
        for point, value in zip(self.points, result.values, strict=True):
            self.assertEqual(value, law.log_pdf(point))
        single = batch_log_pdf(law, [self.points[3]])
        self.assertEqual(single.values[0], law.log_pdf(self.points[3]))

    def test_chunk_sizes_give_identical_results(self) -> None:
        """Chunk sizes give identical results."""
        law = build_law()
        points = self.points * 3
        reference = batch_log_pdf(law, points, max_block=len(points)).values
        for size in (1, 2, 7, len(points), 1000):
            result = batch_log_pdf(law, points, max_block=size)
            self.assertEqual(result.values, reference)
            self.assertEqual(result.blocks, -(-len(points) // size))
            self.assertEqual(result.max_block, size)

    def test_blocks_never_exceed_the_declared_maximum(self) -> None:
        """Blocks never exceed the declared maximum."""
        law = build_law()
        sizes: list[int] = []
        original = law._factor.whitened_squared_norms

        class Spy(PlainFactor):
            """Record the size of every block."""

            def whitened_squared_norms(self, columns):  # type: ignore[no-untyped-def]
                """Run the helper."""
                sizes.append(len(columns))
                return original(columns)

        object.__setattr__(law, "_factor", Spy(law._factor))
        self.assertIsInstance(law._factor, WhiteningCholeskyFactorization)
        points = self.points * 2
        result = batch_log_pdf(law, points, max_block=4)
        self.assertEqual(sizes, [4, 4, 4, 2])
        self.assertEqual(result.blocks, 4)

    def test_labels_and_order_are_kept(self) -> None:
        """Labels and order are kept."""
        law = build_law()
        names = [f"row-{index}" for index in range(len(self.points))]
        reverse = batch_log_pdf(law, self.points[::-1], labels=names[::-1], max_block=3)
        forward = batch_log_pdf(law, self.points, labels=names, max_block=3)
        self.assertEqual(forward.labels, tuple(names))
        self.assertEqual(reverse.values, forward.values[::-1])
        self.assertEqual(forward.labelled()[2][0], "row-2")
        self.assertEqual(batch_log_pdf(law, self.points).labelled()[2][0], 2)

    def test_generator_input_and_a_plain_factor_fallback(self) -> None:
        """Generator input and a plain factor fallback."""
        law = build_law()
        expected = batch_log_pdf(law, self.points, max_block=2).values
        streamed = batch_log_pdf(law, (point for point in self.points), max_block=2)
        self.assertEqual(streamed.values, expected)
        object.__setattr__(law, "_factor", PlainFactor(law._factor))
        self.assertNotIsInstance(law._factor, WhiteningCholeskyFactorization)
        self.assertEqual(batch_log_pdf(law, self.points, max_block=3).values, expected)

    def test_one_factorization_serves_the_whole_batch(self) -> None:
        """One factorization serves the whole batch."""
        backend = CountingBackend()
        with use_backend(backend):
            law = build_law()
            self.assertEqual(backend.factorizations, 1)
            batch_log_pdf(law, self.points * 5, max_block=4)
            self.assertEqual(backend.factorizations, 1)
            rebuilt = [build_law().log_pdf(point) for point in self.points]
            self.assertEqual(backend.factorizations, 1 + len(self.points))
        self.assertEqual(rebuilt, list(batch_log_pdf(law, self.points).values))

    @unittest.skipUnless(HAS_NUMPY, "NumPy is not installed")
    def test_numpy_block_size_changes_values_by_rounding_only(self) -> None:
        """A ten-dimensional law: block sizes 1, 7 and N agree within 1e-13."""
        dimension = 10
        sigma = tuple(
            tuple(0.5 ** abs(i - j) for j in range(dimension)) for i in range(dimension)
        )
        state = 12345
        points = []
        for _ in range(64):
            row = []
            for _ in range(dimension):
                total = 0
                for _ in range(12):
                    state = (6364136223846793005 * state + 1442695040888963407) % 2**64
                    total += state >> 40
                row.append(3.0 * (total / 2**24 - 6.0))
            points.append(tuple(row))
        with use_backend("numpy"):
            law = MultivariateNormal((0.0,) * dimension, sigma)
            full = batch_log_pdf(law, points, max_block=len(points)).values
            for size in (1, 7):
                values = batch_log_pdf(law, points, max_block=size).values
                for value, reference in zip(values, full, strict=True):
                    self.assertLess(relative(value, reference), 1e-13)
        python_law = MultivariateNormal((0.0,) * dimension, sigma)
        self.assertEqual(
            batch_log_pdf(python_law, points, max_block=1).values,
            batch_log_pdf(python_law, points, max_block=len(points)).values,
        )

    @unittest.skipUnless(HAS_NUMPY, "NumPy is not installed")
    def test_numpy_backend_agrees_to_rounding(self) -> None:
        """Numpy backend agrees to rounding."""
        with use_backend("numpy"):
            law = build_law()
            self.assertIsInstance(law._factor, WhiteningCholeskyFactorization)
            points = self.points * 3
            full = batch_log_pdf(law, points, max_block=len(points)).values
            for size in (1, 2, 7):
                values = batch_log_pdf(law, points, max_block=size).values
                for value, reference in zip(values, full, strict=True):
                    self.assertLess(relative(value, reference), 1e-13)
            for point, value in zip(points, full, strict=True):
                self.assertLess(relative(value, law.log_pdf(point)), 1e-13)
        python_values = batch_log_pdf(build_law(), points).values
        for value, reference in zip(full, python_values, strict=True):
            self.assertLess(relative(value, reference), 1e-13)

    def test_python_factor_whitens_columns_like_single_calls(self) -> None:
        """Python factor whitens columns like single calls."""
        law = build_law()
        centered = [
            tuple(c - m for c, m in zip(point, law.mean, strict=True))
            for point in self.points
        ]
        norms = law._factor.whitened_squared_norms(centered)
        for column, norm in zip(centered, norms, strict=True):
            solved = law._factor.solve_lower(column)
            self.assertEqual(norm, math.fsum(w * w for w in solved))


class TailAndConditioningTests(unittest.TestCase):
    """Far tails and an ill-conditioned covariance."""

    def test_points_far_in_the_tail_stay_finite(self) -> None:
        """Points far in the tail stay finite."""
        law = build_law()
        inverse = exact_inverse(SIGMA)
        far = tuple(
            tuple(
                m + 70 * Fraction(direction, 1) * (1 if i == 0 else Fraction(1, 2))
                for i, m in enumerate(MEAN)
            )
            for direction in (1, -1)
        )
        result = batch_log_pdf(law, [as_floats(p) for p in far])
        constant = 3 * math.log(2.0 * math.pi) + math.log(44)
        for point, value in zip(far, result.values, strict=True):
            quadratic = float(exact_quadratic(inverse, point, MEAN))
            self.assertGreater(quadratic, 1500.0)
            self.assertTrue(math.isfinite(value))
            self.assertLess(value, -700.0)
            expected = -0.5 * (constant + quadratic)
            self.assertLess(abs(value - expected), 1e-13 * abs(expected))

    def test_standard_normal_at_forty_sigma(self) -> None:
        """Standard normal at forty sigma."""
        law = MultivariateNormal(
            (0.0,) * 3,
            tuple(tuple(1.0 if i == j else 0.0 for j in range(3)) for i in range(3)),
        )
        value = batch_log_pdf(law, [(40.0, 0.0, 0.0)]).values[0]
        expected = -1.5 * math.log(2.0 * math.pi) - 800.0
        self.assertLess(abs(value - expected), 1e-12)

    def test_overflowing_square_gives_minus_infinity(self) -> None:
        """Overflowing square gives minus infinity."""
        law = MultivariateNormal((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)))
        value = batch_log_pdf(law, [(1e200, 0.0)]).values[0]
        self.assertEqual(value, -math.inf)
        self.assertEqual(value, law.log_pdf((1e200, 0.0)))

    @unittest.skipUnless(HAS_NUMPY, "NumPy is not installed")
    def test_overflowing_square_is_silent_on_the_numpy_backend(self) -> None:
        """A square that overflows gives minus infinity without a warning."""
        import warnings

        with use_backend("numpy"):
            law = MultivariateNormal((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)))
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                value = batch_log_pdf(law, [(1e200, 0.0)]).values[0]
        self.assertEqual(value, -math.inf)

    def test_ill_conditioned_covariance_against_stored_mpmath_values(self) -> None:
        """Ill conditioned covariance against stored mpmath values."""
        record = json.loads(DATA.read_text(encoding="utf-8"))
        epsilon = Fraction(record["epsilon"])
        self.assertEqual(epsilon, Fraction(1, 2**40))
        covariance = tuple(
            tuple(float(1 + (epsilon if i == j else 0)) for j in range(3))
            for i in range(3)
        )
        points = [
            tuple(float(Fraction(v)) for v in entry["point"])
            for entry in record["records"]
        ]
        law = MultivariateNormal((0.0, 0.0, 0.0), covariance)
        condition = 3.0 / float(epsilon)
        self.assertGreater(condition, 3e12)
        result = batch_log_pdf(law, points, max_block=3)
        for entry, value in zip(record["records"], result.values, strict=True):
            reference = float(entry["log_density"])
            # A priori bound: Cholesky is backward stable to d u ||Sigma||, which
            # moves log det and the quadratic form by about d u kappa each.
            bound = 20.0 * 3 * UNIT_ROUNDOFF * condition * max(1.0, abs(reference))
            self.assertLess(abs(value - reference), bound)
        # the batch and the single-point route agree exactly here too
        for point, value in zip(points, result.values, strict=True):
            self.assertEqual(value, law.log_pdf(point))


class RefusalTests(unittest.TestCase):
    """Clear errors for bad laws, points and options."""

    def setUp(self) -> None:
        """Build the shared points."""
        self.law = build_law()
        self.good = [(0.0, 0.0, 0.0)]

    def test_non_positive_definite_covariance_is_refused_at_the_law(self) -> None:
        """Non positive definite covariance is refused at the law."""
        indefinite = ((1.0, 2.0), (2.0, 1.0))
        singular = ((1.0, 1.0), (1.0, 1.0))
        for matrix in (indefinite, singular):
            with self.assertRaisesRegex(ValueError, "positive definite"):
                MultivariateNormal((0.0, 0.0), matrix)

    def test_bad_arguments(self) -> None:
        """Bad arguments."""
        with self.assertRaises(TypeError):
            batch_log_pdf("not a law", self.good)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "at least one point"):
            batch_log_pdf(self.law, [])
        with self.assertRaisesRegex(ValueError, "expected 3"):
            batch_log_pdf(self.law, [(0.0, 0.0)])
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaisesRegex(ValueError, r"points\[1\]"):
                batch_log_pdf(self.law, [(0.0, 0.0, 0.0), (0.0, bad, 0.0)])
        for size in (0, -3, 1.5, True, "2"):
            with self.assertRaisesRegex(ValueError, "max_block"):
                batch_log_pdf(self.law, self.good, max_block=size)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "labels has 1 entries for 2"):
            batch_log_pdf(self.law, self.good * 2, labels=["only"])
        with self.assertRaises(TypeError):
            batch_log_pdf(self.law, [5.0])  # type: ignore[list-item]

    def test_factor_refuses_a_ragged_block(self) -> None:
        """Factor refuses a ragged block."""
        factor = self.law._factor
        with self.assertRaises(ValueError):
            factor.whitened_squared_norms([])
        with self.assertRaises(ValueError):
            factor.whitened_squared_norms([(1.0, 2.0)])

    @unittest.skipUnless(HAS_NUMPY, "NumPy is not installed")
    def test_numpy_factor_refuses_a_ragged_block(self) -> None:
        """Numpy factor refuses a ragged block."""
        with use_backend("numpy"):
            factor = build_law()._factor
        with self.assertRaises(ValueError):
            factor.whitened_squared_norms([])
        with self.assertRaises(ValueError):
            factor.whitened_squared_norms([(1.0, 2.0)])


if __name__ == "__main__":
    unittest.main()
