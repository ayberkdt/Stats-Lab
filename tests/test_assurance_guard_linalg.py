"""Guard-branch checks for derivative providers, dense solves and MINRES-QLP.

Four groups of cases, each with an expected value that does not come from the
code under test:

* a derivative callback that returns text or truth values inside a sequence
  is a programming error and is reported like any other non-numeric entry;
* a diagonal system with subnormal entries has the exact solution
  ``b_i / d_i`` (computed here with ``fractions.Fraction`` from the stored
  doubles), and a component that does not fit in binary64 is ``inf`` without
  contaminating the other components;
* MINRES-QLP with a preconditioner ends at a zero residual when the system is
  solved exactly, so the preconditioned norm of the zero vector is zero;
* the digit margin of the reference arithmetic is ``floor(log10 |v|) + 1``
  integer digits plus one guard digit, checked on exact powers of ten.

References:
    [REF-GOLUB-VANLOAN-2013, Sections 3.1 and 3.4],
    [REF-CHOI-PAIGE-SAUNDERS-2011, Section 7], [REF-PYTHON-FRACTIONS]. Each
    case names the closed form it checks.

"""

from __future__ import annotations

import math
import unittest
from decimal import Decimal
from fractions import Fraction

from uncertis.numerics.autodiff.capabilities import (
    ProductProvider,
    finite_difference_provider,
)
from uncertis.numerics.benchmark.reference import _magnitude_digits
from uncertis.numerics.checked import solve_linear_checked
from uncertis.numerics.linalg import DenseOperator, DiagonalOperator, IdentityOperator
from uncertis.numerics.linalg.dense import lu_solve, solve_lower, solve_upper
from uncertis.numerics.linalg.minres_qlp import minres_qlp

try:
    import numpy
except ImportError:  # pragma: no cover - numpy is an optional extra
    numpy = None  # type: ignore[assignment]


def exact_quotient(numerator: float, denominator: float) -> float:
    """Return ``numerator / denominator`` rounded once, ``inf`` past the range.

    References:
        [REF-PYTHON-FRACTIONS]. The quotient of two stored doubles is formed
        exactly and rounded once.

    """
    quotient = Fraction(numerator) / Fraction(denominator)
    try:
        return float(quotient)
    except OverflowError:
        return math.inf if quotient > 0 else -math.inf


class NonNumericProductEntries(unittest.TestCase):
    """Entries of a callback result must be real numbers."""

    def test_text_and_truth_values_are_refused_in_a_sequence(self) -> None:
        """A string or a bool inside the returned sequence is invalid structure."""
        for label, entries in (
            ("text", ["1.5"]),
            ("true", [True]),
            ("false", [False]),
            ("complex", [1.0 + 0.0j]),
            ("none", [None]),
            *((("numpy bool", [numpy.bool_(True)]),) if numpy is not None else ()),
        ):
            with self.subTest(label):
                provider = ProductProvider(1, value=lambda x, e=entries: e)
                result = provider.value((1.0,))
                self.assertEqual(result.status, "invalid_structure")
                self.assertIsNone(result.values)
                self.assertIn("non-numeric entry", result.reason)

    def test_second_entry_is_checked_too(self) -> None:
        """One bad entry among good ones refuses the whole result."""
        provider = ProductProvider(2, outputs=2, value=lambda x: [1.0, "2.0"])
        result = provider.value((0.0, 0.0))
        self.assertEqual(result.status, "invalid_structure")

    def test_real_number_types_keep_working(self) -> None:
        """int, float, numpy floats, Fraction and Decimal entries are numbers."""
        entries: list[object] = [3, 1.5, Fraction(1, 4), Decimal("0.125")]
        expected = [3.0, 1.5, 0.25, 0.125]
        if numpy is not None:
            entries += [numpy.float64(2.5), numpy.float32(0.5), numpy.int64(7)]
            expected += [2.5, 0.5, 7.0]
        provider = ProductProvider(
            1, outputs=len(entries), value=lambda x: tuple(entries)
        )
        result = provider.value((1.0,))
        self.assertEqual(result.status, "converged")
        self.assertEqual(result.values, tuple(expected))

    def test_every_product_callback_is_checked(self) -> None:
        """Gradient, JVP, VJP and HVP results get the same treatment."""
        provider = ProductProvider(
            1,
            value=lambda x: 1.0,
            gradient=lambda x: ["1.0"],
            jvp=lambda x, v: [True],
            vjp=lambda x, w: ["1.0"],
            hvp=lambda x, v: [True],
            second_derivative="exact",
        )
        for result in (
            provider.gradient((1.0,)),
            provider.jvp((1.0,), (1.0,)),
            provider.vjp((1.0,), (1.0,)),
            provider.hvp((1.0,), (1.0,)),
        ):
            with self.subTest(result.capability):
                self.assertEqual(result.status, "invalid_structure")

    def test_finite_difference_value_callback_is_checked(self) -> None:
        """The finite-difference wrapper refuses text and truth values alike."""
        for label, entries in (("text", ["1.5"]), ("true", [True])):
            with self.subTest(label):
                provider = finite_difference_provider(
                    lambda x, e=entries: e, 1, products=["jvp"]
                )
                result = provider.jvp((1.0,), (1.0,))
                self.assertEqual(result.status, "invalid_structure")
                self.assertIn("non-numeric entry", result.reason)

    def test_finite_difference_gradient_callback_is_checked(self) -> None:
        """A text entry from the exact gradient used for the HVP is refused."""
        provider = finite_difference_provider(
            lambda x: x[0] ** 2,
            1,
            products=["hvp"],
            gradient=lambda x: ["2.0"],
        )
        result = provider.hvp((1.0,), (1.0,))
        self.assertEqual(result.status, "invalid_structure")

    def test_finite_difference_still_differentiates_numbers(self) -> None:
        """The derivative of ``x**2`` at 3 along 1 is 6 (central difference)."""
        provider = finite_difference_provider(
            lambda x: [x[0] ** 2], 1, products=["jvp"]
        )
        result = provider.jvp((3.0,), (1.0,))
        self.assertEqual(result.status, "converged")
        assert result.values is not None
        self.assertAlmostEqual(result.values[0], 6.0, places=6)


class SubnormalSystems(unittest.TestCase):
    """Systems whose entries or solutions leave the normal range."""

    def test_diagonal_solve_matches_the_exact_quotients(self) -> None:
        """A diagonal system gives ``b_i / d_i``, ``inf`` where that overflows."""
        for diagonal in (1e-300, 1e-308, 1e-310, 1e-315, 1e-320):
            for rhs in ((0.0, 1.0), (1.0, 0.0), (1.0, -1.0), (1e-300, 1e-300)):
                with self.subTest(diagonal=diagonal, rhs=rhs):
                    matrix = ((diagonal, 0.0), (0.0, diagonal))
                    expected = tuple(exact_quotient(v, diagonal) for v in rhs)
                    got = lu_solve(matrix, rhs)
                    for value, want in zip(got, expected, strict=True):
                        self.assertFalse(math.isnan(value))
                        if math.isinf(want) or want == 0.0:
                            self.assertEqual(value, want)
                        else:
                            self.assertAlmostEqual(value / want, 1.0, places=12)

    def test_overflowing_component_does_not_poison_the_other(self) -> None:
        """For ``b = (0, 1)`` and ``d = 1e-310`` the answer is ``(0, inf)``."""
        got = lu_solve(((1e-310, 0.0), (0.0, 1e-310)), (0.0, 1.0))
        self.assertEqual(got, (0.0, math.inf))

    def test_upper_triangular_overflow_propagates_by_the_true_sign(self) -> None:
        """With ``x_3 = 1e310`` and ``x_1 = -x_3`` the exact signs are kept."""
        d = 1e-310
        matrix = ((d, 0.0, d), (0.0, d, 0.0), (0.0, 0.0, d))
        got = lu_solve(matrix, (0.0, 0.0, 1.0))
        self.assertEqual(got, (-math.inf, 0.0, math.inf))

    def test_triangular_solves_keep_zero_coefficients_out_of_overflow(self) -> None:
        """``0 * inf`` is not a term: ``x = (-inf, 0, inf)`` and its mirror image."""
        d = 1e-310
        upper = ((d, 0.0, d), (0.0, d, 0.0), (0.0, 0.0, d))
        self.assertEqual(
            solve_upper(upper, (0.0, 0.0, 1.0)), (-math.inf, 0.0, math.inf)
        )
        lower = ((d, 0.0, 0.0), (0.0, d, 0.0), (d, 0.0, d))
        self.assertEqual(
            solve_lower(lower, (1.0, 0.0, 0.0)), (math.inf, 0.0, -math.inf)
        )

    def test_non_diagonal_subnormal_system(self) -> None:
        """``[[2d, d], [d, 2d]] x = (1e-300) (1, 1)`` has ``x_i = 1e-300 / (3 d)``."""
        d = 1e-310
        matrix = ((2 * d, d), (d, 2 * d))
        rhs = (1e-300, 1e-300)
        got = lu_solve(matrix, rhs)
        exact = Fraction(rhs[0]) / (Fraction(matrix[0][0]) + Fraction(matrix[0][1]))
        for value in got:
            self.assertAlmostEqual(value / float(exact), 1.0, places=12)

    def test_mirror_system_near_the_top_of_the_range(self) -> None:
        """Entries near ``1e300`` give ``x = (1/3, 1/3)`` for ``b = (1e300, 1e300)``."""
        matrix = ((2e300, 1e300), (1e300, 2e300))
        got = lu_solve(matrix, (1e300, 1e300))
        for value in got:
            self.assertAlmostEqual(value, 1.0 / 3.0, places=14)

    def test_ordinary_system_is_unchanged(self) -> None:
        """``[[2, 1], [1, 3]] x = (3, 5)`` has the solution ``(0.8, 1.4)``."""
        got = lu_solve(((2.0, 1.0), (1.0, 3.0)), (3.0, 5.0))
        self.assertAlmostEqual(got[0], 0.8, places=14)
        self.assertAlmostEqual(got[1], 1.4, places=14)

    def test_singular_matrix_is_still_refused(self) -> None:
        """A zero or rank-one matrix keeps its documented ``ValueError``."""
        with self.assertRaises(ValueError):
            lu_solve(((0.0, 0.0), (0.0, 0.0)), (1.0, 1.0))
        with self.assertRaises(ValueError):
            lu_solve(((1.0, 2.0), (2.0, 4.0)), (1.0, 1.0))
        with self.assertRaises(ValueError):
            lu_solve(((1e-310, 2e-310), (2e-310, 4e-310)), (1.0, 1.0))

    def test_checked_solve_of_a_subnormal_diagonal(self) -> None:
        """The checked solve returns its result object, not a NaN refusal."""
        d = 1e-310
        rhs = (1e-300, 1e-300)
        result = solve_linear_checked(((d, 0.0), (0.0, d)), rhs)
        want = float(Fraction(rhs[0]) / Fraction(d))
        for value in result.solution:
            self.assertAlmostEqual(value / want, 1.0, places=12)
        condition = result.evidence.condition_estimate
        self.assertFalse(condition is not None and math.isnan(condition))
        self.assertNotEqual(result.evidence.status, "bounded")

    def test_checked_solve_agrees_with_the_one_by_one_case(self) -> None:
        """The 2x2 diagonal ends in the same status as its 1x1 block."""
        d = 1e-310
        one = solve_linear_checked(((d,),), (1e-300,))
        two = solve_linear_checked(((d, 0.0), (0.0, d)), (1e-300, 1e-300))
        self.assertEqual(two.evidence.status, one.evidence.status)
        self.assertEqual(two.error_bound, one.error_bound)

    def test_checked_solve_of_a_non_diagonal_subnormal_system(self) -> None:
        """``[[2d, d], [d, 2d]]`` returns a result with the exact solution."""
        d = 1e-310
        rhs = (1e-300, 1e-300)
        result = solve_linear_checked(((2 * d, d), (d, 2 * d)), rhs)
        exact = Fraction(rhs[0]) / (Fraction(2 * d) + Fraction(d))
        for value in result.solution:
            self.assertAlmostEqual(value / float(exact), 1.0, places=12)

    def test_checked_solve_of_ordinary_and_large_systems(self) -> None:
        """Ordinary and ``1e300`` systems are bounded with ``condition`` 3."""
        for scale in (1.0, 1e300, 1e-200):
            with self.subTest(scale=scale):
                matrix = ((2 * scale, scale), (scale, 2 * scale))
                result = solve_linear_checked(matrix, (scale, scale))
                self.assertEqual(result.evidence.status, "bounded")
                self.assertIsNotNone(result.error_bound)
                for value in result.solution:
                    self.assertAlmostEqual(value, 1.0 / 3.0, places=14)
                self.assertAlmostEqual(result.evidence.condition_estimate or 0.0, 3.0)

    def test_checked_solve_still_refuses_singular_matrices(self) -> None:
        """Working-precision singularity keeps its message naming the exact mode."""
        with self.assertRaises(ValueError) as caught:
            solve_linear_checked(((1.0, 2.0), (2.0, 4.0)), (1.0, 1.0))
        self.assertIn("reference", str(caught.exception))


class MinresQlpPreconditionedExactSolve(unittest.TestCase):
    """A zero final residual is convergence, with or without ``M^-1``."""

    def assert_converged(self, result: object, expected: tuple[float, ...]) -> None:
        """Assert convergence and the closed-form solution within ``1e-9``."""
        self.assertTrue(result.converged, result.stop_reason)  # type: ignore[attr-defined]
        self.assertEqual(result.status, "converged")  # type: ignore[attr-defined]
        for got, want in zip(result.solution, expected, strict=True):  # type: ignore[attr-defined]
            self.assertAlmostEqual(got, want, delta=1e-9)

    def test_identity_preconditioner_on_a_scaled_identity(self) -> None:
        """``2 I x = (1, 0)`` has the solution ``(1/2, 0)``."""
        operator = DenseOperator(((2.0, 0.0), (0.0, 2.0)))
        result = minres_qlp(operator, (1.0, 0.0), preconditioner=IdentityOperator(2))
        self.assert_converged(result, (0.5, 0.0))
        self.assertEqual(result.true_residual_norm, 0.0)

    def test_same_system_without_preconditioner(self) -> None:
        """The unpreconditioned run of the same system converges to the same point."""
        operator = DenseOperator(((2.0, 0.0), (0.0, 2.0)))
        self.assert_converged(minres_qlp(operator, (1.0, 0.0)), (0.5, 0.0))

    def test_diagonal_positive_preconditioner(self) -> None:
        """``A = 2 I``, ``M^-1 = diag(1, 4)``, ``b = (1, 2)`` gives ``(1/2, 1)``."""
        operator = DenseOperator(((2.0, 0.0), (0.0, 2.0)))
        result = minres_qlp(
            operator, (1.0, 2.0), preconditioner=DiagonalOperator((1.0, 4.0))
        )
        self.assert_converged(result, (0.5, 1.0))

    def test_non_diagonal_system_with_a_diagonal_preconditioner(self) -> None:
        """``[[2,1],[1,2]] x = (1, 2)`` has the solution ``(0, 1)``."""
        operator = DenseOperator(((2.0, 1.0), (1.0, 2.0)))
        result = minres_qlp(
            operator, (1.0, 2.0), preconditioner=DiagonalOperator((1.0, 4.0))
        )
        self.assert_converged(result, (0.0, 1.0))

    def test_eigenvector_right_hand_side_ends_after_one_step(self) -> None:
        """For ``b = (3, 3)``, an eigenvector with eigenvalue 3, ``x = (1, 1)``."""
        operator = DenseOperator(((2.0, 1.0), (1.0, 2.0)))
        for label, preconditioner in (
            ("none", None),
            ("identity", IdentityOperator(2)),
            ("scaled", DiagonalOperator((2.0, 2.0))),
        ):
            with self.subTest(label):
                result = minres_qlp(operator, (3.0, 3.0), preconditioner=preconditioner)
                self.assert_converged(result, (1.0, 1.0))
                self.assertEqual(result.iterations, 1)

    def test_zero_right_hand_side(self) -> None:
        """``b = 0`` has the solution zero, with or without ``M^-1``."""
        operator = DenseOperator(((2.0, 1.0), (1.0, 2.0)))
        for preconditioner in (None, IdentityOperator(2)):
            with self.subTest(preconditioner=preconditioner):
                result = minres_qlp(operator, (0.0, 0.0), preconditioner=preconditioner)
                self.assert_converged(result, (0.0, 0.0))
                self.assertEqual(result.stop_reason, "zero_rhs")

    def test_indefinite_preconditioner_is_a_breakdown(self) -> None:
        """``M^-1 = diag(1, -1)`` is not positive definite: breakdown, not success."""
        operator = DenseOperator(((2.0, 1.0), (1.0, 2.0)))
        for rhs in ((1.0, 0.0), (1.0, 1.0), (0.0, 1.0)):
            with self.subTest(rhs=rhs):
                result = minres_qlp(
                    operator, rhs, preconditioner=DiagonalOperator((1.0, -1.0))
                )
                self.assertFalse(result.converged)
                self.assertEqual(result.status, "breakdown")
                self.assertEqual(result.stop_reason, "preconditioner_breakdown")


class MagnitudeDigits(unittest.TestCase):
    """``max(0, floor(log10 |v|) + 1) + 1`` digits, ``1`` for zero."""

    def test_values_by_hand(self) -> None:
        """Integer digits before the point plus one guard digit."""
        cases = (
            ("0", 1),
            ("0.001", 1),
            ("0.5", 1),
            ("1", 2),
            ("9.99", 2),
            ("10", 3),
            ("99", 3),
            ("100", 4),
            ("12345", 6),
            ("-250", 4),
        )
        for text, expected in cases:
            with self.subTest(text):
                self.assertEqual(_magnitude_digits(Decimal(text)), expected)


if __name__ == "__main__":
    unittest.main()
