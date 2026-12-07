"""Guard branches of the quadrature package must refuse or flag, not guess.

Every case drives one refusal or fallback of ``composite``, ``result``,
``gauss_kronrod``, ``double_exponential`` and ``transforms``. Expected values
come from closed forms:

* integrals of constants over an interval are ``constant * width``;
* the edge-tail estimate of ``truncation_term`` for ``|T(t)| = e^{-t}`` at
  step 1 is ``|T(t_e)| / r`` with the exact rate ``r = 1``;
* refusals are checked by exception type and a fragment naming the reason.

References:
    [REF-DAVIS-RABINOWITZ-1984], [REF-PIESSENS-QUADPACK-1983],
    [REF-TAKAHASI-MORI-1974].

"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.quadrature.composite import (
    QuadratureResult,
    composite_simpson,
    composite_trapezoid,
)
from uncertis.numerics.quadrature.double_exponential import tanh_sinh
from uncertis.numerics.quadrature.gauss_kronrod import gauss_kronrod
from uncertis.numerics.quadrature.result import check_tolerances, truncation_term
from uncertis.numerics.quadrature.transforms import (
    exp_sinh,
    sinh_sinh,
    tanh_sinh_interval,
)


def _result(**changes: object) -> QuadratureResult:
    """Build a valid ``QuadratureResult`` of the unit interval with changes.

    References:
        [REF-DAVIS-RABINOWITZ-1984]. No equation is evaluated.

    """
    fields: dict[str, object] = {
        "value": 1.0,
        "evaluations": 3,
        "method": "composite trapezoid",
        "lower": 0.0,
        "upper": 1.0,
        "intervals": 2,
    }
    fields.update(changes)
    return QuadratureResult(**fields)  # type: ignore[arg-type]


class CompositeGuardTests(unittest.TestCase):
    """Result metadata and composite rules refuse malformed input."""

    def test_result_rejects_zero_evaluations(self) -> None:
        """A result that claims zero evaluations is refused."""
        with self.assertRaisesRegex(ValueError, "evaluations must be positive"):
            _result(evaluations=0)

    def test_result_rejects_zero_intervals(self) -> None:
        """A result that claims zero subintervals is refused."""
        with self.assertRaisesRegex(ValueError, "intervals must be positive"):
            _result(intervals=0)

    def test_result_rejects_empty_range(self) -> None:
        """A result with ``upper <= lower`` is refused."""
        for upper in (0.0, -1.0):
            with self.subTest(upper=upper):
                with self.assertRaisesRegex(ValueError, "upper must be greater"):
                    _result(upper=upper)

    def test_result_rejects_non_string_method(self) -> None:
        """A method label that is not a string is a type error."""
        with self.assertRaisesRegex(TypeError, "method must be a string"):
            _result(method=3)

    def test_result_rejects_blank_method(self) -> None:
        """A method label of whitespace only is refused."""
        with self.assertRaisesRegex(ValueError, "method must not be empty"):
            _result(method="   ")

    def test_valid_result_is_kept(self) -> None:
        """The unmodified fixture passes every guard and keeps its fields."""
        result = _result()
        self.assertEqual(result.evaluations, 3)
        self.assertEqual(result.intervals, 2)

    def test_rules_reject_non_callable(self) -> None:
        """Both composite rules name a non-callable integrand."""
        for rule in (composite_trapezoid, composite_simpson):
            with self.subTest(rule=rule.__name__):
                with self.assertRaisesRegex(TypeError, "must be callable"):
                    rule(3.0, 0.0, 1.0, intervals=4)  # type: ignore[arg-type]

    def test_rules_reject_zero_intervals(self) -> None:
        """A valid range with zero subintervals is refused, not divided by."""
        for rule in (composite_trapezoid, composite_simpson):
            with self.subTest(rule=rule.__name__):
                with self.assertRaisesRegex(ValueError, "intervals must be positive"):
                    rule(lambda x: x, 0.0, 1.0, intervals=0)


class ResultHelperTests(unittest.TestCase):
    """The shared tolerance check and tail estimate at their edges."""

    def test_negative_tolerance_is_refused(self) -> None:
        """Either tolerance below zero is refused by name of the rule."""
        for abs_tol, rel_tol in ((-1.0, 1e-8), (0.0, -1e-8)):
            with self.subTest(abs_tol=abs_tol, rel_tol=rel_tol):
                with self.assertRaisesRegex(ValueError, "non-negative"):
                    check_tolerances(abs_tol, rel_tol)

    def test_truncation_term_one_sided(self) -> None:
        """Nodes on the positive side only give the positive tail alone.

        With ``|T(2)| = 1``, ``|T(1)| = e`` and step 1 the secant rate is
        ``log(e / 1) / 1 = 1``, so the tail is ``1 / 1 = 1``; the negative
        side has no node and contributes nothing. The tail is a quotient of
        a logarithm of ``e``, so a relative tolerance of 1e-12 allows for
        the last-bit difference of ``math.log`` between platforms.

        """
        tail = truncation_term({2.0: 1.0, 1.0: math.e}, 1.0)
        self.assertAlmostEqual(tail, 1.0, delta=1e-12)

    def test_truncation_term_negative_side_only(self) -> None:
        """Mirror of the one-sided case on the negative side."""
        tail = truncation_term({-2.0: 1.0, -1.0: math.e}, 1.0)
        self.assertAlmostEqual(tail, 1.0, delta=1e-12)


class GaussKronrodGuardTests(unittest.TestCase):
    """Adaptive Gauss-Kronrod refuses bad input and flags overflow."""

    def test_non_callable_is_refused(self) -> None:
        """A number in place of the integrand is a type error."""
        with self.assertRaisesRegex(TypeError, "must be callable"):
            gauss_kronrod(2.0, 0.0, 1.0)  # type: ignore[arg-type]

    def test_empty_range_is_refused(self) -> None:
        """``upper <= lower`` is refused for equal and reversed limits."""
        for lower, upper in ((1.0, 1.0), (2.0, 1.0)):
            with self.subTest(lower=lower, upper=upper):
                with self.assertRaisesRegex(ValueError, "upper must be greater"):
                    gauss_kronrod(lambda x: 1.0, lower, upper)

    def test_transform_overflow_is_refused(self) -> None:
        """A huge finite integrand on a half line overflows the weight.

        ``f = 1e305`` is finite, but the transformed integrand
        ``f(x) / t^2`` at a node ``t`` near 0 exceeds the double range, which
        the rule reports instead of returning an infinite sum as an
        estimate.

        """
        with self.assertRaisesRegex(ValueError, "overflowed near t = 0"):
            gauss_kronrod(lambda x: 1e305, 0.0, math.inf)

    def test_overflowing_area_is_not_converged(self) -> None:
        """An estimate that overflows is returned as not converged.

        The integral of ``1e307`` over ``[0, 100]`` is ``1e309``, beyond the
        largest double; the rule must neither claim convergence nor refine
        an infinite estimate.

        """
        result = gauss_kronrod(lambda x: 1e307, 0.0, 100.0)
        self.assertFalse(result.converged)
        self.assertFalse(math.isfinite(result.value))
        self.assertEqual(result.intervals, ((0.0, 100.0),))


class TanhSinhGuardTests(unittest.TestCase):
    """The unit-interval tanh-sinh rule refuses and flags at the ends."""

    def test_invalid_limits_without_complements(self) -> None:
        """Limits outside ``0 <= lower < upper <= 1`` are refused."""
        for lower, upper in ((0.5, 0.5), (0.7, 0.2), (-0.1, 0.5), (0.2, 1.5)):
            with self.subTest(lower=lower, upper=upper):
                with self.assertRaisesRegex(ValueError, "limits must satisfy"):
                    tanh_sinh(lambda u, c: 1.0, lower, upper)

    def test_non_finite_value_in_safe_range_is_refused(self) -> None:
        """A NaN at the central nodes is an error, not a silent zero."""
        with self.assertRaisesRegex(ValueError, "non-finite"):
            tanh_sinh(lambda u, c: math.nan, 0.0, 1.0)

    def test_non_finite_value_near_the_end_is_skipped(self) -> None:
        """A NaN closer than ``1e-20`` to the end is skipped and counted.

        The integrand is 1 except for ``u < 1e-20`` where it is NaN, so the
        exact integral over ``(0, 1)`` is ``1 - 1e-20``, which equals 1 in
        double precision; the skipped nodes carry mass below 1e-20 and the
        quadrature error is bounded by the default tolerance 1e-11.

        """
        result = tanh_sinh(lambda u, c: math.nan if u < 1e-20 else 1.0, 0.0, 1.0)
        self.assertTrue(result.converged)
        self.assertGreater(result.skipped_nodes, 0)
        self.assertAlmostEqual(result.value, 1.0, delta=1e-11)


class TransformGuardTests(unittest.TestCase):
    """Argument checks shared by the double-exponential transforms."""

    def test_non_callable_is_refused(self) -> None:
        """Every transform names a non-callable integrand."""
        calls = {
            "exp_sinh": lambda: exp_sinh(5, 0.0, math.inf),  # type: ignore[arg-type]
            "sinh_sinh": lambda: sinh_sinh(5),  # type: ignore[arg-type]
        }
        for name, call in calls.items():
            with self.subTest(rule=name):
                with self.assertRaisesRegex(TypeError, "must be callable"):
                    call()

    def test_non_integer_level_is_refused(self) -> None:
        """A float ``max_level`` is a type error, a boolean as well."""
        for level in (4.0, True):
            with self.subTest(level=level):
                with self.assertRaisesRegex(TypeError, "max_level must be an integer"):
                    tanh_sinh_interval(lambda x: x, 0.0, 1.0, max_level=level)  # type: ignore[arg-type]

    def test_empty_range_is_refused(self) -> None:
        """``upper <= lower`` is refused by the finite-interval rule."""
        for lower, upper in ((1.0, 1.0), (3.0, -3.0)):
            with self.subTest(lower=lower, upper=upper):
                with self.assertRaisesRegex(ValueError, "upper must be greater"):
                    tanh_sinh_interval(lambda x: 1.0, lower, upper)

    def test_non_real_value_at_an_end_node_is_refused(self) -> None:
        """A string returned near the end of the range is a type error.

        Nodes closer than about ``1e-15`` to an end are evaluated tolerantly
        (arithmetic failures count as zero), but a value of the wrong type
        is still an error: silently dropping it would hide a bug in the
        integrand.

        """
        with self.assertRaisesRegex(TypeError, "must be a real number"):
            tanh_sinh_interval(
                lambda x: "bad" if x < 1e-9 else 1.0,  # type: ignore[arg-type,return-value]
                0.0,
                1.0,
            )

    def test_constant_integrand_value(self) -> None:
        """Control: a constant integrates to ``constant * width``.

        The error estimate of the rule is below 1e-10 relative at the
        default tolerance, which bounds the deviation allowed here.

        """
        result = tanh_sinh_interval(lambda x: 3.0, -1.0, 1.0)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.value, 6.0, delta=6.0 * 1e-10)


if __name__ == "__main__":
    unittest.main()
