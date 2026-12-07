"""Boundary tests of the classical optimal-design routines away from the origin.

The information matrix of an uncentred monomial basis is nearly singular: at
``x = 1000 + i`` the cubic information matrix has a condition number near
``1e17``. These tests check that criteria, standardized variances,
certificates and designs stay right (or refuse) when the design points are
shifted or scaled.

Expected values do not come from the code under test. They are:

* exact rational arithmetic (``fractions.Fraction``) for ``log det M`` and
  ``tr M^-1`` of uniform designs on shifted and scaled points;
* the closed forms of the straight-line model on a uniform design with mean
  ``m`` and variance ``v``: ``M = [[1, m], [m, m^2 + v]]``,
  ``d(x) = 1 + (x - m)^2 / v``, ``tr M^-1 = (1 + m^2 + v) / v``, and
  ``lambda_min = 2 det / (tr + sqrt(tr^2 - 4 det))`` with ``det = v``;
* the Kiefer-Wolfowitz theorem: ``max_x d(x, xi) >= p`` for every design;
* invariance of the D criterion and of the D-optimal support under a shift of
  the design variable.
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.measurement.design.optimal.classical import (
    ApproximateDesign,
    ExactDesign,
    d_efficiency,
    d_optimal_design,
    design_criterion,
    efficient_rounding,
    equivalence_check,
    exchange_exact_design,
    polynomial_basis,
    standardized_variances,
)

OFFSETS = (0.0, 1e2, 1e3, 1e4, 1e6)
SCALES = (1e-6, 1e-3, 1.0, 1e3, 1e6)
LINE = polynomial_basis(1)


def exact_log_det(points: list[float], degree: int) -> float:
    """Return ``log det M`` of the uniform design on ``points`` exactly."""
    n = len(points)
    size = degree + 1
    xs = [Fraction(x) for x in points]
    matrix = [
        [sum(x ** (a + b) for x in xs) / n for b in range(size)] for a in range(size)
    ]
    det = Fraction(1)
    for k in range(size):
        pivot = matrix[k][k]
        det *= pivot
        for i in range(k + 1, size):
            factor = matrix[i][k] / pivot
            for j in range(k, size):
                matrix[i][j] -= factor * matrix[k][j]
    return math.log(det.numerator) - math.log(det.denominator)


def line_moments(points: list[float]) -> tuple[Fraction, Fraction]:
    """Return the exact mean and population variance of ``points``."""
    xs = [Fraction(x) for x in points]
    mean = sum(xs) / len(xs)
    return mean, sum((x - mean) ** 2 for x in xs) / len(xs)


def grid(offset: float, scale: float = 1.0, count: int = 11) -> list[float]:
    """Return ``scale * (offset + i)`` for ``i = 0 .. count - 1``."""
    return [scale * (offset + i) for i in range(count)]


class DCriterionAwayFromTheOrigin(unittest.TestCase):
    """``log det M`` equals the exact value, or the call refuses."""

    def test_the_reported_cases_are_exact(self) -> None:
        """Uniform design on 1000..1010: cubic 12.9901, quartic 21.2180."""
        design = ApproximateDesign.uniform(grid(1000.0))
        for degree in (3, 4):
            with self.subTest(degree=degree):
                value = design_criterion(design, polynomial_basis(degree), "D")
                self.assertAlmostEqual(
                    value, exact_log_det(grid(1000.0), degree), delta=1e-5
                )
        shifted = ApproximateDesign.uniform(grid(3000.0))
        value = design_criterion(shifted, polynomial_basis(4), "D")
        self.assertAlmostEqual(value, exact_log_det(grid(3000.0), 4), delta=1e-2)

    def test_sweep_over_offsets_scales_and_degrees(self) -> None:
        """A value is within ``1e-3`` of the exact one; otherwise a refusal.

        Cases with a condition number below ``1e10`` must give a value.
        """
        certified = {1: 1e6, 2: 1e6, 3: 1e4, 4: 1e3}
        for degree in (1, 2, 3, 4):
            for offset in OFFSETS:
                for scale in SCALES:
                    points = grid(offset, scale)
                    with self.subTest(degree=degree, offset=offset, scale=scale):
                        design = ApproximateDesign.uniform(points)
                        try:
                            value = design_criterion(
                                design, polynomial_basis(degree), "D"
                            )
                        except ValueError as error:
                            self.assertGreater(offset, certified[degree])
                            self.assertIn("certify", str(error))
                            continue
                        if value == -math.inf:
                            self.assertGreater(offset, certified[degree])
                            continue
                        self.assertAlmostEqual(
                            value, exact_log_det(points, degree), delta=1e-3
                        )
                        if offset <= certified[degree]:
                            self.assertTrue(math.isfinite(value))

    def test_a_shift_leaves_the_efficiency_unchanged(self) -> None:
        """``d_efficiency`` of two designs is the same on ``x`` and ``x + c``."""
        basis = polynomial_basis(3)
        base = [float(i) for i in range(11)]
        other = [0.0, 3.0, 7.0, 10.0]
        reference = d_efficiency(
            ApproximateDesign.uniform(other), ApproximateDesign.uniform(base), basis
        )
        for offset in (1e2, 1e3):
            with self.subTest(offset=offset):
                value = d_efficiency(
                    ApproximateDesign.uniform([offset + x for x in other]),
                    ApproximateDesign.uniform([offset + x for x in base]),
                    basis,
                )
                self.assertAlmostEqual(value, reference, delta=1e-6)

    def test_beyond_double_precision_is_not_a_finite_wrong_value(self) -> None:
        """A quartic on 1e6..1e6+10 is refused or reported singular."""
        design = ApproximateDesign.uniform(grid(1e6))
        try:
            value = design_criterion(design, polynomial_basis(4), "D")
        except ValueError:
            return
        self.assertEqual(value, -math.inf)


class InverseBasedCriteriaAwayFromTheOrigin(unittest.TestCase):
    """A, E, I and the variances follow the straight-line closed forms."""

    def test_a_criterion(self) -> None:
        """``tr M^-1 = (1 + m^2 + v) / v``."""
        for offset in OFFSETS:
            points = grid(offset)
            mean, var = line_moments(points)
            expected = float((1 + mean**2 + var) / var)
            with self.subTest(offset=offset):
                value = design_criterion(ApproximateDesign.uniform(points), LINE, "A")
                self.assertAlmostEqual(value / expected, 1.0, delta=1e-8)

    def test_e_criterion(self) -> None:
        """``lambda_min = 2 v / (tr + sqrt(tr^2 - 4 v))``."""
        for offset in OFFSETS:
            points = grid(offset)
            mean, var = line_moments(points)
            trace = 1 + mean**2 + var
            root = math.sqrt(float(trace**2 - 4 * var))
            expected = 2.0 * float(var) / (float(trace) + root)
            with self.subTest(offset=offset):
                value = design_criterion(ApproximateDesign.uniform(points), LINE, "E")
                self.assertAlmostEqual(value / expected, 1.0, delta=1e-8)

    def test_i_criterion_and_variances(self) -> None:
        """``d(x) = 1 + (x - m)^2 / v`` and ``I`` is its average."""
        for scale in SCALES:
            for offset in OFFSETS:
                points = grid(offset, scale)
                mean, var = line_moments(points)
                region = [points[0], points[5], points[-1], points[-1] * 1.5]
                expected = [float(1 + (Fraction(x) - mean) ** 2 / var) for x in region]
                design = ApproximateDesign.uniform(points)
                with self.subTest(offset=offset, scale=scale):
                    found = standardized_variances(design, LINE, region)
                    for got, want in zip(found, expected, strict=True):
                        self.assertAlmostEqual(got / want, 1.0, delta=1e-8)
                    average = design_criterion(design, LINE, "I", region=region)
                    self.assertAlmostEqual(
                        average / (sum(expected) / len(expected)), 1.0, delta=1e-8
                    )

    def test_a_design_that_cannot_be_certified_is_refused(self) -> None:
        """A quartic on 1000..1010 (condition about 3e11) is refused, not guessed."""
        design = ApproximateDesign.uniform(grid(1e3))
        basis = polynomial_basis(4)
        with self.assertRaisesRegex(ValueError, "certify"):
            standardized_variances(design, basis, [1e3])
        for name in ("A", "E", "I"):
            with (
                self.subTest(criterion=name),
                self.assertRaisesRegex(ValueError, "certify"),
            ):
                design_criterion(design, basis, name, region=[1e3, 1005.0])
        with self.assertRaisesRegex(ValueError, "certify"):
            equivalence_check(design, basis, [1e3, 1005.0])

    def test_a_quartic_search_on_1000_is_refused(self) -> None:
        """The same basis matrix cannot certify a design search either."""
        with self.assertRaisesRegex(ValueError, "certify"):
            d_optimal_design(grid(1e3), polynomial_basis(4))

    def test_the_determinant_is_refused_beyond_its_own_limit(self) -> None:
        """A cubic on 1e5..1e5+10 (condition about 3e14) has no certified value."""
        design = ApproximateDesign.uniform(grid(1e5))
        with self.assertRaisesRegex(ValueError, "certify"):
            design_criterion(design, polynomial_basis(3), "D")

    def test_e_of_an_underdetermined_design_is_zero(self) -> None:
        """One support point cannot determine a line: ``lambda_min = 0``."""
        design = ApproximateDesign.uniform([1e3])
        self.assertEqual(design_criterion(design, LINE, "E"), 0.0)

    def test_equivalence_check_is_consistent_with_the_trace_identity(self) -> None:
        """For a design on the grid ``max d >= p`` (Kiefer-Wolfowitz)."""
        for offset in (0.0, 1e2, 1e3):
            points = grid(offset)
            design = ApproximateDesign.uniform(points)
            with self.subTest(offset=offset):
                check = equivalence_check(design, polynomial_basis(3), points)
                self.assertGreaterEqual(check.max_variance, check.parameters - 1e-6)
                mean_support = math.fsum(check.support_variances) / len(points)
                self.assertAlmostEqual(mean_support, check.parameters, delta=1e-6)


class DOptimalDesignAwayFromTheOrigin(unittest.TestCase):
    """The optimal design and its certificate do not depend on the origin."""

    def test_support_is_translation_invariant(self) -> None:
        """The support on ``off + i`` is ``off`` plus the support on ``i``."""
        basis = polynomial_basis(3)
        base = d_optimal_design(grid(0.0), basis).design.condensed(min_weight=1e-3)
        for offset in (1e2, 1e3):
            with self.subTest(offset=offset):
                result = d_optimal_design(grid(offset), basis)
                found = result.design.condensed(min_weight=1e-3)
                self.assertEqual(len(found.points), len(base.points))
                for moved, origin in zip(found.points, base.points, strict=True):
                    self.assertAlmostEqual(moved[0] - offset, origin[0], delta=1e-9)
                for got, want in zip(found.weights, base.weights, strict=True):
                    self.assertAlmostEqual(got, want, delta=1e-4)

    def test_certificate_is_never_below_the_parameter_count(self) -> None:
        """A satisfied check has ``max d >= p``; here the optimum is reached."""
        for degree in (2, 3):
            for offset in (0.0, 1e2, 1e3):
                with self.subTest(degree=degree, offset=offset):
                    result = d_optimal_design(grid(offset), polynomial_basis(degree))
                    check = result.equivalence
                    p = degree + 1
                    self.assertTrue(result.converged)
                    self.assertGreaterEqual(check.max_variance, p - 1e-6)
                    self.assertLessEqual(check.max_variance, p * (1 + 1e-6))
                    self.assertTrue(check.satisfied)

    def test_log_det_is_the_exact_one(self) -> None:
        """``result.log_det`` equals ``log det`` of the returned weights."""
        basis = polynomial_basis(3)
        for offset in (0.0, 1e3):
            result = d_optimal_design(grid(offset), basis)
            xs = [Fraction(p[0]) for p in result.design.points]
            ws = [Fraction(w) for w in result.design.weights]
            total = sum(ws)
            matrix = [
                [
                    sum(w * x ** (a + b) for w, x in zip(ws, xs, strict=True)) / total
                    for b in range(4)
                ]
                for a in range(4)
            ]
            det = Fraction(1)
            for k in range(4):
                for i in range(k + 1, 4):
                    factor = matrix[i][k] / matrix[k][k]
                    for j in range(k, 4):
                        matrix[i][j] -= factor * matrix[k][j]
                det *= matrix[k][k]
            expected = math.log(det.numerator) - math.log(det.denominator)
            with self.subTest(offset=offset):
                self.assertAlmostEqual(result.log_det, expected, delta=1e-6)

    def test_information_is_returned_in_the_basis_given(self) -> None:
        """``information`` is ``sum w f f'`` of the original basis."""
        result = d_optimal_design(grid(100.0), polynomial_basis(2))
        self.assertAlmostEqual(result.information[0][0], 1.0, delta=1e-12)
        mean = sum(
            w * p[0]
            for p, w in zip(result.design.points, result.design.weights, strict=True)
        )
        self.assertAlmostEqual(result.information[0][1] / mean, 1.0, delta=1e-6)

    def test_a_nonsingular_quadratic_at_1e5_is_not_called_singular(self) -> None:
        """Candidates ``1e5 + i``, quadratic: converges (exact log det 6.6593)."""
        for method in ("multiplicative", "fedorov-wynn"):
            with self.subTest(method=method):
                result = d_optimal_design(
                    grid(1e5), polynomial_basis(2), method=method, tolerance=1e-3
                )
                self.assertTrue(result.converged)
                self.assertGreaterEqual(result.equivalence.max_variance, 3.0 - 1e-6)
                near = d_optimal_design(
                    grid(0.0), polynomial_basis(2), method=method, tolerance=1e-3
                )
                far = result.design.condensed(min_weight=1e-3)
                base = near.design.condensed(min_weight=1e-3)
                self.assertEqual(len(far.points), len(base.points))
                for moved, origin in zip(far.points, base.points, strict=True):
                    self.assertAlmostEqual(moved[0] - 1e5, origin[0], delta=1e-8)

    def test_a_basis_beyond_double_precision_is_refused(self) -> None:
        """A quartic on 1e6..1e6+10 raises ``ValueError`` instead of a design."""
        with self.assertRaises(ValueError):
            d_optimal_design(grid(1e6), polynomial_basis(4))

    def test_well_conditioned_problems_keep_their_answer(self) -> None:
        """The quadratic D-optimal design on [-1, 1] has support -1, 0, 1."""
        candidates = [-1.0 + 0.1 * i for i in range(21)]
        result = d_optimal_design(candidates, polynomial_basis(2), tolerance=1e-8)
        found = result.design.condensed(min_weight=1e-3)
        self.assertEqual(len(found.points), 3)
        for point, want in zip(found.points, (-1.0, 0.0, 1.0), strict=True):
            self.assertAlmostEqual(point[0], want, delta=1e-9)
        for weight in found.weights:
            self.assertAlmostEqual(weight, 1.0 / 3.0, delta=1e-4)


class ExactDesignGuards(unittest.TestCase):
    """Support points are distinct, bases have one length, thresholds are exact."""

    def test_repeated_support_points_are_refused(self) -> None:
        """``ExactDesign`` documents distinct points."""
        with self.assertRaisesRegex(ValueError, "distinct"):
            ExactDesign(((1.0,), (1.0,)), (1, 1))
        design = ExactDesign(((1.0,), (2.0,)), (1, 1))
        self.assertEqual(design.size, 2)

    def test_rounding_pools_repeated_points_of_an_approximate_design(self) -> None:
        """Weights ``(1/4, 1/4, 1/2)`` on ``1, 1, 2`` round to ``(2, 2)``."""
        design = ApproximateDesign(((1.0,), (1.0,), (2.0,)), (0.25, 0.25, 0.5))
        exact = efficient_rounding(design, 4)
        self.assertEqual(exact.points, ((1.0,), (2.0,)))
        self.assertEqual(exact.counts, (2, 2))

    def test_exchange_refuses_a_basis_of_inconsistent_length(self) -> None:
        """The documented ``ValueError``, not an ``IndexError``."""

        def ragged(point: tuple[float, ...]) -> tuple[float, ...]:
            """Return two values at ``x <= 1`` and three beyond."""
            return (1.0, point[0]) if point[0] <= 1.0 else (1.0, point[0], 1.0)

        design = ExactDesign(((0.0,), (1.0,)), (1, 1))
        with self.assertRaisesRegex(ValueError, "different lengths"):
            exchange_exact_design(design, [(0.0,), (1.0,), (2.0,)], ragged)

    def test_condensed_keeps_a_weight_equal_to_the_threshold(self) -> None:
        """The docstring drops weights *below* ``min_weight``."""
        even = ApproximateDesign(((0.0,), (1.0,)), (0.5, 0.5))
        self.assertEqual(len(even.condensed(min_weight=0.5).points), 2)
        uneven = ApproximateDesign(((0.0,), (1.0,)), (0.3, 0.7))
        self.assertEqual(uneven.condensed(min_weight=0.5).points, ((1.0,),))
        zero = ApproximateDesign(((0.0,), (1.0,)), (0.0, 1.0))
        self.assertEqual(zero.condensed().points, ((1.0,),))


class BasisAndCriterionRange(unittest.TestCase):
    """Basis values beyond the double range and bad criteria are named."""

    def test_overflowing_monomials_are_a_value_error(self) -> None:
        """``(1e200)**2`` is not a double; ``1e100`` squared still is."""
        basis = polynomial_basis(2)
        with self.assertRaisesRegex(ValueError, "double range"):
            basis((1e200,))
        self.assertEqual(basis((1e100,)), (1.0, 1e100, 1e200))

    def test_a_line_on_tiny_candidates_matches_the_unit_scale(self) -> None:
        """Candidates ``1e-200 (i - 5)``: the support is the two ends, weights 1/2."""
        scale = 1e-200
        points = [scale * (i - 5) for i in range(11)]
        result = d_optimal_design(points, LINE, tolerance=1e-8)
        found = result.design.condensed(min_weight=1e-3)
        self.assertEqual([p[0] / scale for p in found.points], [-5.0, 5.0])
        for weight in found.weights:
            self.assertAlmostEqual(weight, 0.5, delta=1e-6)

    def test_an_underflowing_basis_function_is_named(self) -> None:
        """At ``1e-200`` the square is zero; the reason is the basis values."""
        points = [1e-200 * (i - 5) for i in range(11)]
        with self.assertRaisesRegex(ValueError, "singular.*underflowed"):
            d_optimal_design(points, polynomial_basis(2))

    def test_criterion_must_be_a_known_string(self) -> None:
        """A number is a ``TypeError``, an unknown name a ``ValueError``."""
        design = ApproximateDesign.uniform([0.0, 1.0, 2.0])
        with self.assertRaises(TypeError):
            design_criterion(design, LINE, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            design_criterion(design, LINE, "X")
        lower = design_criterion(design, LINE, "d")
        self.assertAlmostEqual(lower, design_criterion(design, LINE, "D"), delta=0)


if __name__ == "__main__":
    unittest.main()
