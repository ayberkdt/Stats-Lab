"""Non-convergence exits and refusals of the multiple-precision references.

A reference value that cannot be resolved must raise, never return a number
that merely looks converged. The exits are driven in two ways. The iteration
caps are lowered with ``unittest.mock.patch`` so that a routine that would
converge given room is stopped early, and the result must be an
``ArithmeticError`` naming the series. The continued-fraction evaluator is fed
fractions whose value is known in closed form:

* ``1 + 1/(0 + 1/(1 + 1/(1 + ...)))`` equals ``1 + phi = phi^2 =
  (3 + sqrt 5)/2``, because the tail after the zero partial denominator is
  ``1/phi`` and ``1 / (1/phi) = phi``;
* ``1 + (-1)/(1 + 1/(1 + 1/(1 + ...)))`` equals ``1 - 1/phi = 1/phi^2 =
  (3 - sqrt 5)/2``.

Both start with a step that makes an intermediate term exactly zero, which the
modified Lentz method must replace by a tiny number rather than divide by.

References:
    [REF-LENTZ-1976], [REF-NIST-DLMF], [REF-HIGHAM-2002, Section 1.7]. The
    closed forms above and the Euler constant series ``log Gamma(1 + e) =
    -gamma e + O(e^2)`` give the expected values.

"""

from __future__ import annotations

import math
import unittest
from decimal import Decimal, localcontext
from unittest import mock

from uncertis.numerics.benchmark import reference
from uncertis.numerics.benchmark.reference import (
    ReferenceComparison,
    compare_to_reference,
    reference_erf,
    reference_erfc,
    reference_exp,
    reference_log_gamma,
    reference_regularized_gamma_p,
    ulp_error,
)

EULER_GAMMA = Decimal("0.5772156649015328606065120900824024310422")


def repeated_ones(first: tuple[Decimal, Decimal] | None = None):
    """Yield an optional first element, then ``(1, 1)`` forever."""
    if first is not None:
        yield first
    while True:
        yield Decimal(1), Decimal(1)


class ContinuedFractionEvaluator(unittest.TestCase):
    """The modified Lentz method survives zero intermediate terms."""

    def test_zero_partial_denominator(self) -> None:
        """1 + 1/(0 + 1/(1 + 1/(1 + ...))) is (3 + sqrt 5)/2.

        The first element has ``b_1 = 0``, so ``D_1 = 0`` and is replaced by the
        tiny number. The stopping rule bounds the truncation error by about
        ``10**-30`` of the value (the ratio of successive convergents errors is
        ``phi**-2 = 0.38``), so the relative comparison uses ``1e-28``.
        """
        with localcontext() as context:
            context.prec = 40
            value, used = reference._lentz(
                Decimal(1), repeated_ones((Decimal(1), Decimal(0))), 30
            )
            expected = (3 + Decimal(5).sqrt()) / 2
        self.assertLess(abs(value / expected - 1), Decimal("1e-28"))
        self.assertGreater(used, 10)

    def test_zero_continued_term(self) -> None:
        """1 + (-1)/(1 + 1/(1 + ...)) is (3 - sqrt 5)/2.

        With ``b_0 = 1``, ``a_1 = -1`` and ``b_1 = 1`` the term
        ``C_1 = b_1 + a_1/b_0`` is exactly zero and is replaced by the tiny
        number. The tolerance argument is the one of the previous test.
        """
        with localcontext() as context:
            context.prec = 40
            value, _ = reference._lentz(
                Decimal(1), repeated_ones((Decimal(-1), Decimal(1))), 30
            )
            expected = (3 - Decimal(5).sqrt()) / 2
        self.assertLess(abs(value / expected - 1), Decimal("1e-28"))

    def test_a_finite_fraction_that_ends_early_is_not_converged(self) -> None:
        """An iterator that stops before the tolerance is met raises."""
        with localcontext() as context:
            context.prec = 40
            with self.assertRaisesRegex(ArithmeticError, "did not converge"):
                reference._lentz(Decimal(1), iter([(Decimal(1), Decimal(1))]), 30)

    def test_iteration_cap_is_an_error_not_a_value(self) -> None:
        """With room for three elements the golden fraction is not resolved."""
        with localcontext() as context:
            context.prec = 40
            with mock.patch.object(reference, "_MAX_TERMS", 3):
                with self.assertRaisesRegex(ArithmeticError, "did not converge"):
                    reference._lentz(Decimal(1), repeated_ones(), 30)

    def test_erfc_fraction_refuses_when_capped(self) -> None:
        """``erfc(10)`` needs more than three fraction elements."""
        with mock.patch.object(reference, "_MAX_TERMS", 3):
            with self.assertRaisesRegex(ArithmeticError, "continued fraction"):
                reference_erfc(10, digits=20)


class SeriesCaps(unittest.TestCase):
    """A series that does not converge within its cap raises."""

    def test_erf_series_cap(self) -> None:
        """``erf(1.5)`` is summed by the series and needs more than three terms."""
        with mock.patch.object(reference, "_MAX_TERMS", 3):
            with self.assertRaisesRegex(ArithmeticError, "erf series"):
                reference_erf(1.5, digits=20)

    def test_incomplete_gamma_series_cap(self) -> None:
        """``P(5, 4)`` uses the series (x < a + 1) and needs many terms."""
        with mock.patch.object(reference, "_MAX_TERMS", 3):
            with self.assertRaisesRegex(ArithmeticError, "incomplete gamma series"):
                reference_regularized_gamma_p(5, 4, digits=20)

    def test_stirling_series_stops_when_terms_grow(self) -> None:
        """At z = 3 the asymptotic terms grow before reaching 40 digits.

        Stirling's series is asymptotic: for ``z = 3`` its smallest term is
        about ``e**(-2 pi z) ~ 6e-9``, far above ``1e-40``, so no number of
        terms reaches the tolerance and the routine must say so.
        """
        with localcontext() as context:
            context.prec = 50
            with self.assertRaisesRegex(ArithmeticError, "stopped decreasing"):
                reference._stirling(Decimal(3), 40)

    def test_stirling_series_cap(self) -> None:
        """At z = 1000 a cap of two terms stops the sum before 40 digits."""
        with localcontext() as context:
            context.prec = 50
            with mock.patch.object(reference, "_MAX_TERMS", 2):
                with self.assertRaisesRegex(ArithmeticError, "stopped decreasing"):
                    reference._stirling(Decimal(1000), 40)


class CancellationRefinement(unittest.TestCase):
    """Cancellation is resolved by more digits, or reported."""

    def test_log_gamma_just_above_one_resolves_the_cancellation(self) -> None:
        """The value log Gamma(1 + e) = -gamma e for e = 1e-60, rounded to 10 digits.

        Near the zero at 1 the shifted Stirling value and the log of the
        product cancel to 60 digits, so the value is recomputed with the lost
        digits added. The second-order term ``zeta(2) e**2 / 2`` is of relative
        size ``1e-60``, far below the 10 requested digits.
        """
        epsilon = Decimal("1e-60")
        with localcontext() as context:
            context.prec = 80
            argument = Decimal(1) + epsilon
        result = reference_log_gamma(argument, digits=10)
        with localcontext() as context:
            context.prec = 10
            expected = +(-EULER_GAMMA * epsilon)
        self.assertEqual(result, expected)

    def test_log_gamma_doubles_the_precision_after_an_exact_zero(self) -> None:
        """A zero from the shifted evaluation is retried at twice the digits.

        The evaluation is replaced by a stand-in that returns zero once and
        then the value 5, so the loop is observed: the second call must ask for
        twice the working digits of the first, and the value 5 is returned.
        """
        stand_in = mock.Mock(
            side_effect=[(Decimal(0), Decimal(1)), (Decimal(5), Decimal(5))]
        )
        with mock.patch.object(reference, "_log_gamma_once", stand_in):
            result = reference._log_gamma_value(Decimal("3.5"), 10)
        self.assertEqual(result, Decimal(5))
        self.assertEqual([call.args[1] for call in stand_in.call_args_list], [10, 20])

    def test_log_gamma_refuses_when_refinement_is_capped(self) -> None:
        """With a single refinement allowed the cancellation is reported."""
        with localcontext() as context:
            context.prec = 80
            argument = Decimal(1) + Decimal("1e-60")
        with mock.patch.object(reference, "_MAX_REFINEMENTS", 1):
            with self.assertRaisesRegex(ArithmeticError, "cancellation"):
                reference_log_gamma(argument, digits=10)

    def test_complement_that_stays_zero_is_refused(self) -> None:
        """A value that rounds to 1 at every precision has no resolvable 1 - v.

        Eight doublings of precision 10 end at 1280 digits, below the cap on
        the working precision, so the refinement count ends the loop.
        """
        with self.assertRaisesRegex(ArithmeticError, "complement"):
            reference._complement(lambda working: Decimal(1), 10)

    def test_complement_stops_at_the_digit_cap(self) -> None:
        """The loop is cut off once doubling from 3000 digits passes 4 * 5000."""
        calls: list[int] = []

        def always_one(working: int) -> Decimal:
            """Return exactly 1 and record the precision asked for."""
            calls.append(working)
            return Decimal(1)

        with self.assertRaisesRegex(ArithmeticError, "complement"):
            reference._complement(always_one, 3000)
        self.assertEqual(calls, [3000, 6000, 12000])

    def test_magnitude_digits_of_zero(self) -> None:
        """Zero needs one extra digit; 12345 (five integer digits) needs six."""
        self.assertEqual(reference._magnitude_digits(Decimal(0)), 1)
        self.assertEqual(reference._magnitude_digits(Decimal(12345)), 6)


class UlpAndComparison(unittest.TestCase):
    """The comparison helpers refuse bad references and report bad values."""

    def test_ulp_error_needs_a_decimal_reference(self) -> None:
        """A float reference is refused: it would hide the rounding it measures."""
        with self.assertRaisesRegex(ValueError, "finite Decimal"):
            ulp_error(1.0, 1.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "finite Decimal"):
            ulp_error(1.0, Decimal("Infinity"))

    def test_comparison_digits_must_be_an_integer(self) -> None:
        """A bool or a float is not a digit count."""
        for bad in (True, 30.0):
            with self.subTest(digits=bad):
                with self.assertRaisesRegex(TypeError, "digits must be an integer"):
                    compare_to_reference(
                        math.exp,
                        reference_exp,
                        [1.0],
                        digits=bad,  # type: ignore[arg-type]
                    )

    def test_non_finite_result_has_infinite_error(self) -> None:
        """An infinite result has an infinite ULP error and relative error."""
        result = compare_to_reference(lambda x: math.inf, reference_exp, [1.0])
        self.assertEqual(result.ulp_errors, (math.inf,))
        self.assertEqual(result.relative_errors, (math.inf,))
        self.assertFalse(result.within(1e300))

    def test_mean_ulp_is_the_arithmetic_mean(self) -> None:
        """The mean of the errors 0.5 and 1.5 is 1."""
        comparison = ReferenceComparison(
            points=((1.0,), (2.0,)),
            values=(1.0, 2.0),
            references=(Decimal(1), Decimal(2)),
            ulp_errors=(0.5, 1.5),
            relative_errors=(0.0, 0.0),
            digits=20,
        )
        self.assertEqual(comparison.mean_ulp, 1.0)
        self.assertEqual(comparison.max_ulp, 1.5)
        self.assertEqual(comparison.worst_point, (2.0,))


if __name__ == "__main__":
    unittest.main()
