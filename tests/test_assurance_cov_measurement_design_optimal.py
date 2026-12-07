"""Guard branches of the classical optimal design module.

Refusals are checked for exception type and the reason in the message.
Boundary values are checked against hand derivations: for the quadratic basis
``(1, x, x^2)`` the three-run design on ``{-1, 0, 1}`` has Vandermonde
determinant ``(0 + 1)(1 + 1)(1 - 0) = 2``, hence ``det M = 2^2 / 3^3 = 4/27``
for the normalized information, and a one-point design with a two-term basis
has the singular information ``[[1, 1], [1, 1]]``.

References:
    [EQ-OED-INFO-001], [EQ-OED-CRIT-001], [EQ-OED-KW-001], [EQ-OED-MULT-001],
    [EQ-OED-EXCH-001], [REF-ATKINSON-DONEV-TOBIAS-2007].

"""

from __future__ import annotations

import math
import unittest

from uncertis.measurement.design.optimal.classical import (
    ApproximateDesign,
    ExactDesign,
    LocalLinearization,
    d_efficiency,
    d_optimal_design,
    design_criterion,
    equivalence_check,
    exchange_exact_design,
    polynomial_basis,
    standardized_variances,
)

LINE = polynomial_basis(1)
QUADRATIC = polynomial_basis(2)
LOG_DET_OPTIMUM = math.log(4.0 / 27.0)


def singular_line_design() -> ApproximateDesign:
    """Return the one-point design whose line-model information is singular."""
    return ApproximateDesign.uniform([1.0])


class PointNormalization(unittest.TestCase):
    """Design points are validated when a design is built."""

    def test_empty_point_is_refused(self) -> None:
        """A point with no coordinates cannot enter a design."""
        with self.assertRaisesRegex(ValueError, "at least one coordinate"):
            ApproximateDesign.uniform([()])

    def test_non_numeric_point_is_a_type_error(self) -> None:
        """``None`` is neither a real number nor a sequence of reals."""
        with self.assertRaisesRegex(TypeError, "real number or a sequence"):
            ApproximateDesign.uniform([None])

    def test_empty_point_list_is_refused(self) -> None:
        """A design needs at least one support point."""
        with self.assertRaisesRegex(ValueError, "at least one point"):
            ApproximateDesign.uniform([])

    def test_points_of_mixed_dimension_are_refused(self) -> None:
        """A scalar and a pair cannot share a design."""
        with self.assertRaisesRegex(ValueError, "same dimension"):
            ApproximateDesign.uniform([1.0, (1.0, 2.0)])

    def test_dimension_of_a_design(self) -> None:
        """Two-coordinate points give dimension two; scalars give one."""
        self.assertEqual(ApproximateDesign.uniform([(0.0, 1.0)]).dimension, 2)
        self.assertEqual(ApproximateDesign.uniform([0.0, 1.0]).dimension, 1)


class WeightGuards(unittest.TestCase):
    """Weights must match the points, be non-negative and sum to one."""

    def test_one_weight_per_point(self) -> None:
        """Two weights for one point are refused."""
        with self.assertRaisesRegex(ValueError, "one entry per point"):
            ApproximateDesign((1.0,), (0.5, 0.5))

    def test_negative_weight_is_refused(self) -> None:
        """A weight of -0.5 is refused even if the total is one."""
        with self.assertRaisesRegex(ValueError, "non-negative"):
            ApproximateDesign((0.0, 1.0), (1.5, -0.5))

    def test_counts_must_match_points(self) -> None:
        """One count for two points is refused."""
        with self.assertRaisesRegex(ValueError, "one entry per point"):
            ExactDesign(((0.0,), (1.0,)), (1,))


class CondensedDesignGuards(unittest.TestCase):
    """Condensing refuses bad thresholds and pools clustered points."""

    def test_negative_radius_or_bad_threshold(self) -> None:
        """A negative radius and thresholds outside ``[0, 1)`` are refused."""
        design = ApproximateDesign.uniform([0.0, 1.0])
        for kwargs in ({"merge_distance": -1.0}, {"min_weight": 1.0}):
            with (
                self.subTest(**kwargs),
                self.assertRaisesRegex(ValueError, "merge_distance >= 0"),
            ):
                design.condensed(**kwargs)

    def test_a_weight_equal_to_the_threshold_is_kept(self) -> None:
        """Weights below ``min_weight`` are dropped, a weight equal to it is not.

        Weights 0.5 and 0.5 with a threshold of 0.5 keep both points; a
        threshold of 0.6 is above every weight and leaves no support point.
        """
        design = ApproximateDesign.uniform([0.0, 1.0])
        kept = design.condensed(min_weight=0.5)
        self.assertEqual(len(kept.points), 2)
        self.assertEqual(kept.weights, (0.5, 0.5))
        with self.assertRaisesRegex(ValueError, "no support point survives"):
            design.condensed(min_weight=0.6)

    def test_close_points_are_pooled_at_the_weighted_mean(self) -> None:
        """Points 0 and 0.1 with weights 0.6 and 0.4 within radius 0.2 merge.

        The pooled location is ``(0.6 * 0 + 0.4 * 0.1) / 1 = 0.04`` and the
        pooled weight is 1; the tolerance 1e-14 covers one rounding of the
        product 0.4 * 0.1.
        """
        design = ApproximateDesign((0.0, 0.1), (0.6, 0.4))
        pooled = design.condensed(merge_distance=0.2)
        self.assertEqual(len(pooled.points), 1)
        self.assertAlmostEqual(pooled.points[0][0], 0.04, delta=1e-14)
        self.assertAlmostEqual(pooled.weights[0], 1.0, delta=1e-14)


class BasisGuards(unittest.TestCase):
    """The regression basis is checked wherever it is evaluated."""

    def test_polynomial_basis_is_one_dimensional(self) -> None:
        """A two-coordinate point is refused by the monomial basis."""
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            QUADRATIC((0.0, 1.0))

    def test_basis_returning_nothing_is_refused(self) -> None:
        """An empty basis vector has no information matrix."""
        design = ApproximateDesign.uniform([0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "at least one function value"):
            design_criterion(design, lambda point: ())

    def test_basis_of_changing_length_is_refused(self) -> None:
        """A basis that returns one value at 0 and two at 1 is refused."""
        design = ApproximateDesign.uniform([0.0, 1.0])

        def ragged(point: tuple[float, ...]) -> tuple[float, ...]:
            """Return one function at the origin and two elsewhere."""
            return (1.0,) if point[0] == 0.0 else (1.0, point[0])

        with self.assertRaisesRegex(ValueError, "different lengths"):
            design_criterion(design, ragged)


class LocalLinearizationGuards(unittest.TestCase):
    """The local basis validates its response, nominal value and step."""

    def test_response_must_be_callable(self) -> None:
        """A number is not a response function."""
        with self.assertRaisesRegex(TypeError, "response must be callable"):
            LocalLinearization(5.0, (1.0,))  # type: ignore[arg-type]

    def test_nominal_must_be_non_empty(self) -> None:
        """A model with no parameters has no gradient basis."""
        with self.assertRaisesRegex(ValueError, "nominal must be non-empty"):
            LocalLinearization(lambda x, theta: 0.0, ())

    def test_step_must_be_positive(self) -> None:
        """Zero and negative relative steps are refused."""
        for step in (0.0, -1e-6):
            with (
                self.subTest(step=step),
                self.assertRaisesRegex(ValueError, "relative_step must be positive"),
            ):
                LocalLinearization(lambda x, theta: 0.0, (1.0,), relative_step=step)


class SingularDesignCriteria(unittest.TestCase):
    """A design with singular information has defined criterion values."""

    def test_standardized_variances_refuses_a_singular_design(self) -> None:
        """The variance ``f' M^-1 f`` does not exist for singular ``M``."""
        with self.assertRaisesRegex(ValueError, "singular"):
            standardized_variances(singular_line_design(), LINE, [0.0])

    def test_a_and_i_criteria_are_infinite(self) -> None:
        """Both ``tr M^-1`` and the average variance are ``inf`` if singular."""
        design = singular_line_design()
        self.assertEqual(design_criterion(design, LINE, "A"), math.inf)
        self.assertEqual(
            design_criterion(design, LINE, "I", region=[-1.0, 0.0, 1.0]), math.inf
        )
        self.assertEqual(design_criterion(design, LINE, "D"), -math.inf)

    def test_d_efficiency_of_a_singular_design_is_zero(self) -> None:
        """A singular design is worth nothing against a regular reference."""
        reference = ApproximateDesign.uniform([-1.0, 1.0])
        self.assertEqual(d_efficiency(singular_line_design(), reference, LINE), 0.0)

    def test_d_efficiency_needs_a_regular_reference(self) -> None:
        """A singular reference has ``log det = -inf`` and cannot be a yardstick."""
        regular = ApproximateDesign.uniform([-1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "reference information matrix"):
            d_efficiency(regular, singular_line_design(), LINE)

    def test_negative_equivalence_tolerance_is_refused(self) -> None:
        """The relative tolerance of the check cannot be negative."""
        design = ApproximateDesign.uniform([-1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "tolerance must be non-negative"):
            equivalence_check(design, LINE, [-1.0, 1.0], tolerance=-1e-3)


class DOptimalDesignGuards(unittest.TestCase):
    """The grid algorithm refuses bad settings and accepts a starting design."""

    GRID = [-1.0, 0.0, 1.0]

    def test_tolerance_and_iteration_limit_must_be_positive(self) -> None:
        """Zero tolerance and zero iterations are refused."""
        with self.assertRaisesRegex(ValueError, "tolerance must be positive"):
            d_optimal_design(self.GRID, QUADRATIC, tolerance=0.0)
        with self.assertRaisesRegex(ValueError, "max_iterations must be positive"):
            d_optimal_design(self.GRID, QUADRATIC, max_iterations=0)

    def test_initial_weights_must_be_positive_and_complete(self) -> None:
        """Two weights for three candidates, or a zero weight, are refused."""
        for start in ([1.0, 1.0], [1.0, 0.0, 1.0]):
            with (
                self.subTest(start=start),
                self.assertRaisesRegex(ValueError, "initial_weights must be positive"),
            ):
                d_optimal_design(self.GRID, QUADRATIC, initial_weights=start)

    def test_iteration_limit_is_reported_as_not_converged(self) -> None:
        """One iteration from uniform weights on five points is not enough.

        Uniform weights on ``{-1, -0.5, 0, 0.5, 1}`` are not D-optimal for the
        quadratic model (the optimum is supported on ``{-1, 0, 1}``), so the
        largest standardized variance exceeds ``p (1 + 1e-12)`` after one
        step; the result says so and the certificate is not satisfied.
        """
        result = d_optimal_design(
            [-1.0, -0.5, 0.0, 0.5, 1.0],
            QUADRATIC,
            tolerance=1e-12,
            max_iterations=1,
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.iterations, 1)
        self.assertFalse(result.equivalence.satisfied)
        self.assertLess(result.log_det, LOG_DET_OPTIMUM)

    def test_unnormalized_initial_weights_reach_the_optimum(self) -> None:
        """Weights (1, 2, 1) are normalized, and both methods reach the optimum.

        The optimum on three candidates for three parameters puts weight 1/3
        on each, with ``log det M = log(4/27)``. Convergence within a relative
        tolerance ``t`` bounds the D-efficiency below by ``exp(-t)``, so
        ``log det M`` lies within ``p t`` of the optimum, ``p = 3``.
        """
        tolerance = 1e-6
        for method in ("multiplicative", "fedorov-wynn"):
            with self.subTest(method=method):
                result = d_optimal_design(
                    self.GRID,
                    QUADRATIC,
                    method=method,
                    tolerance=tolerance,
                    initial_weights=[1.0, 2.0, 1.0],
                )
                self.assertTrue(result.converged)
                self.assertGreater(result.iterations, 0)
                self.assertLessEqual(result.log_det, LOG_DET_OPTIMUM + 1e-12)
                self.assertGreaterEqual(
                    result.log_det, LOG_DET_OPTIMUM - 3.0 * tolerance - 1e-12
                )


class ExchangeGuards(unittest.TestCase):
    """The exchange algorithm refuses bad settings and stops at the pass limit."""

    CANDIDATES = [-1.0, -0.5, 0.0, 0.5, 1.0]

    def test_pass_limit_must_be_positive(self) -> None:
        """Zero passes are refused."""
        start = ExactDesign(((0.0,), (1.0,)), (1, 1))
        with self.assertRaisesRegex(ValueError, "max_passes must be positive"):
            exchange_exact_design(start, self.CANDIDATES, LINE, max_passes=0)

    def test_singular_start_is_refused(self) -> None:
        """Three runs at one point carry singular line-model information."""
        start = ExactDesign(((1.0,),), (3,))
        with self.assertRaisesRegex(ValueError, "starting exact design is singular"):
            exchange_exact_design(start, self.CANDIDATES, LINE)

    def test_pass_limit_is_reported_as_not_converged(self) -> None:
        """One pass from ``{0, 0.5, 1}`` reaches ``{-1, 0, 1}`` but is not final.

        The best single exchange replaces 0.5 by -1 (Vandermonde determinant
        2 against 1.5 for replacing 0 by -1). The pass limit of one is then
        used up, so ``converged`` is false although no further exchange can
        improve; the log determinant is ``log(4/27)``.
        """
        start = ExactDesign(((0.0,), (0.5,), (1.0,)), (1, 1, 1))
        result = exchange_exact_design(start, self.CANDIDATES, QUADRATIC, max_passes=1)
        self.assertFalse(result.converged)
        self.assertEqual((result.passes, result.swaps), (1, 1))
        self.assertEqual(result.design.points, ((-1.0,), (0.0,), (1.0,)))
        self.assertEqual(result.design.counts, (1, 1, 1))
        self.assertAlmostEqual(result.log_det / LOG_DET_OPTIMUM, 1.0, delta=1e-12)
        self.assertLess(result.initial_log_det, result.log_det)


if __name__ == "__main__":
    unittest.main()
