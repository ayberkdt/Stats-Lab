"""Boundary tests for the checked solve, the evidence record and the cache.

A numerical routine must refuse input it cannot check and must not report a
bound it did not prove. The tests drive the refusals of the evidence record
and of its JSON reader, the exits of the checked linear solve (exact
elimination with row swaps, a tolerance the doubles cannot resolve, an
approximate inverse that overflows, an empty residual) and the type rules of
the evaluation cache and its key.

Expected values: ``Fraction`` arithmetic for the exact solutions and their
rounding errors, hand values for the permutation systems, and closed forms for
the cache counters. Messages are matched by the fragment that names the
reason.

References:
    [REF-HIGHAM-2002], [EQ-LINALG-004], [REF-PYTHON-DATAMODEL].

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction
from typing import Any

from uncertis.numerics import checked
from uncertis.numerics.autodiff.cache import (
    EvaluationContext,
    EvaluationKey,
    point_bytes,
)
from uncertis.numerics.checked import solve_linear_checked
from uncertis.numerics.evidence import NumericalEvidence, PrecisionStep


def _evidence(**changes: Any) -> NumericalEvidence:
    """Return a valid ``estimated`` record with the given fields replaced.

    References:
        [REF-HIGHAM-2002]. No equation is evaluated.

    """
    fields: dict[str, Any] = {
        "method": "test",
        "implementation": "tests.cov",
        "dtype": "binary64",
        "requested_tolerance": None,
        "output_scale": None,
        "assumptions_checked": (),
        "status": "estimated",
        "error_kind": "not_available",
        "error_value": None,
        "residual": None,
        "condition_estimate": None,
        "rank": None,
        "convergence_reason": None,
        "precision_history": (),
        "fallback": None,
        "counts": {},
        "warnings": (),
        "scope": "a test record",
    }
    fields.update(changes)
    return NumericalEvidence(**fields)


class EvidenceConstructorTests(unittest.TestCase):
    """Refusals of the step and record constructors.

    References:
        [REF-HIGHAM-2002].

    """

    def test_precision_step_refusals(self) -> None:
        """Malformed steps are refused.

        A non-numeric error value, a non-text label or a non-bool flag.

        References:
            [REF-HIGHAM-2002]. Message fragments.

        """
        cases = (
            ({"error_value": "x", "error_kind": "estimated"}, "real number or None"),
            ({"label": 5}, "label must be a string"),
            ({"improved": "yes"}, "improved must be a bool"),
        )
        for changes, fragment in cases:
            fields: dict[str, Any] = {
                "label": "step",
                "digits": 16,
                "error_value": None,
                "error_kind": "not_available",
                "improved": True,
            }
            fields.update(changes)
            with self.subTest(fragment=fragment):
                with self.assertRaisesRegex(ValueError, fragment):
                    PrecisionStep(**fields)

    def test_record_refusals(self) -> None:
        """Each malformed field of a record is refused with its own reason.

        References:
            [REF-HIGHAM-2002]. Message fragments.

        """
        cases = (
            ({"method": 5}, "method must be a string"),
            ({"fallback": 5}, "fallback must be a string or None"),
            ({"requested_tolerance": 0.0}, "requested_tolerance must be positive"),
            ({"schema_version": "1"}, "schema_version must be an integer"),
            ({"precision_history": (1,)}, "must contain PrecisionStep items"),
            ({"assumptions_checked": "abc"}, "must be a sequence of strings"),
            ({"warnings": (1,)}, "must contain only strings"),
            ({"counts": [1]}, "counts must be a mapping"),
            ({"counts": {1: 1}}, "count names must be strings"),
            ({"counts": {"n": -1}}, "must be a non-negative integer"),
        )
        for changes, fragment in cases:
            with self.subTest(fragment=fragment):
                with self.assertRaisesRegex(ValueError, fragment):
                    _evidence(**changes)


class EvidenceReaderTests(unittest.TestCase):
    """Refusals of ``NumericalEvidence.from_dict``.

    References:
        [REF-HIGHAM-2002].

    """

    def _data(self) -> dict[str, Any]:
        """Return the dictionary form of a valid record with one step.

        References:
            [REF-HIGHAM-2002]. No equation is evaluated.

        """
        step = PrecisionStep("binary64", 16, 1.5, "estimated", True)
        return _evidence(precision_history=(step,)).to_dict()

    def test_valid_record_round_trips(self) -> None:
        """The reader inverts the writer.

        The refusals below start from a good record.

        References:
            [REF-HIGHAM-2002]. ``from_dict(e.to_dict()) == e``.

        """
        data = self._data()
        self.assertEqual(NumericalEvidence.from_dict(data).to_dict(), data)

    def test_container_refusals(self) -> None:
        """A non-mapping and badly typed containers are refused with the field named.

        References:
            [REF-HIGHAM-2002]. Message fragments.

        """
        with self.assertRaisesRegex(ValueError, "data must be a mapping"):
            NumericalEvidence.from_dict([1, 2])  # type: ignore[arg-type]
        for name, fragment in (
            ("precision_history", "precision_history must be a list"),
            ("assumptions_checked", "assumptions_checked must be a list"),
            ("warnings", "warnings must be a list"),
            ("counts", "counts must be a mapping"),
        ):
            data = self._data()
            data[name] = 5
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, fragment):
                    NumericalEvidence.from_dict(data)

    def test_encoded_float_refusals(self) -> None:
        """Malformed encoded floats are refused.

        A negative infinity is decoded and then refused as negative.

        References:
            [REF-HIGHAM-2002]. Message fragments.

        """
        cases = (
            ({"requested_tolerance": 1.0}, "must be null or an encoded float"),
            ({"residual": {"nonfinite": "nan"}}, "unknown nonfinite marker"),
            ({"residual": {"hex": "0x1p0"}}, "exactly 'hex' and 'repr'"),
            ({"residual": {"hex": "zz", "repr": "1.0"}}, "unreadable float"),
            ({"residual": {"hex": 5, "repr": "1.0"}}, "unreadable float"),
            (
                {"condition_estimate": {"nonfinite": "-inf"}},
                "condition_estimate must be non-negative",
            ),
        )
        for changes, fragment in cases:
            data = self._data()
            data.update(changes)
            with self.subTest(fragment=fragment):
                with self.assertRaisesRegex(ValueError, fragment):
                    NumericalEvidence.from_dict(data)

    def test_step_with_foreign_keys_is_refused(self) -> None:
        """A step that does not hold exactly the five documented keys is refused.

        References:
            [REF-HIGHAM-2002]. Message fragment.

        """
        data = self._data()
        data["precision_history"] = [{"label": "x"}]
        with self.assertRaisesRegex(ValueError, "precision step must hold exactly"):
            NumericalEvidence.from_dict(data)


class FractionHelperTests(unittest.TestCase):
    """The exact-to-double helpers of the checked solver.

    References:
        [REF-HIGHAM-2002, Chapter 2].

    """

    def test_round_up_never_returns_less_than_the_value(self) -> None:
        """``_fraction_up(1/3)`` is the double at or just above ``1/3``.

        References:
            [REF-HIGHAM-2002, Chapter 2]. The result ``u`` satisfies
            ``u >= 1/3`` and the double below it is under ``1/3``.

        """
        value = Fraction(1, 3)
        up = checked._fraction_up(value)
        self.assertGreaterEqual(Fraction(up), value)
        self.assertLess(Fraction(math.nextafter(up, 0.0)), value)

    def test_round_up_refuses_values_beyond_the_double_range(self) -> None:
        """No double bounds a value above the double range.

        This holds also for a value just above the largest double.

        References:
            [REF-HIGHAM-2002, Chapter 2]. Message fragment.

        """
        largest = Fraction(1.7976931348623157e308)
        for value in (Fraction(10) ** 400, largest + 1):
            with self.subTest(value=float(value) if value < 10**400 else "1e400"):
                with self.assertRaisesRegex(
                    ValueError, "not representable in binary64"
                ):
                    checked._fraction_up(value)


class CheckedLinearSolveTests(unittest.TestCase):
    """Exits of ``solve_linear_checked`` that a plain solve would hide.

    References:
        [REF-HIGHAM-2002, Chapters 7 and 12], [EQ-LINALG-004].

    """

    def test_tolerance_must_be_a_number(self) -> None:
        """A tolerance that is not a number is refused as a value error.

        References:
            [REF-HIGHAM-2002]. Message fragment.

        """
        with self.assertRaisesRegex(ValueError, "positive finite number"):
            solve_linear_checked([[1.0]], [1.0], tolerance="x")  # type: ignore[arg-type]

    def test_zero_right_hand_side_has_a_zero_residual_and_bound(self) -> None:
        """A zero right-hand side has a zero residual and bound.

        ``A x = 0`` has the solution 0 and nothing is divided by zero.

        References:
            [EQ-LINALG-004]. Hand derivation: the normwise backward error
            divides by ``||A|| ||x|| + ||b|| = 0``; the routine reports 0.

        """
        result = solve_linear_checked([[2.0, 0.0], [0.0, 3.0]], [0.0, 0.0])
        self.assertEqual(result.solution, (0.0, 0.0))
        self.assertEqual(result.error_bound, 0.0)
        self.assertEqual(result.evidence.residual, 0.0)
        self.assertEqual(result.evidence.status, "bounded")

    def test_reference_mode_swaps_rows_for_a_zero_pivot(self) -> None:
        """Permutation systems are solved exactly: the error bound is zero.

        References:
            [REF-GOLUB-VANLOAN-2013, Section 3.2]. Hand solutions: the
            swap system ``[[0,1],[1,0]] x = (2, 3)`` gives ``x = (3, 2)``;
            the anti-diagonal ``x = (3, 2, 1)`` for ``b = (1, 2, 3)``.

        """
        two = solve_linear_checked(
            [[0.0, 1.0], [1.0, 0.0]], [2.0, 3.0], mode="reference"
        )
        self.assertEqual(two.solution, (3.0, 2.0))
        self.assertEqual(two.error_bound, 0.0)
        three = solve_linear_checked(
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            [1.0, 2.0, 3.0],
            mode="reference",
        )
        self.assertEqual(three.solution, (3.0, 2.0, 1.0))
        self.assertEqual(three.error_bound, 0.0)

    def test_exactly_singular_matrix_is_refused_in_reference_mode(self) -> None:
        """A matrix with a zero column has no exact solution and is refused.

        References:
            [REF-GOLUB-VANLOAN-2013, Section 3.2]. Message fragment.

        """
        with self.assertRaisesRegex(ValueError, "exactly singular"):
            solve_linear_checked([[0.0, 1.0], [0.0, 2.0]], [1.0, 1.0], mode="reference")

    def test_reference_mode_reports_a_tolerance_the_doubles_cannot_meet(self) -> None:
        """A tolerance the doubles cannot meet is reported.

        ``3 x = 1`` has the solution 1/3, which no double equals.

        The bound is the exact rounding error of the returned double, rounded
        up; the status is ``limit_reached`` and a warning says why.

        References:
            [REF-HIGHAM-2002, Chapter 2]. Oracle: ``|float(1/3) - 1/3|`` in
            ``Fraction`` arithmetic. The bound may exceed it by at most one
            rounding up (relative ``2**-52``).

        """
        result = solve_linear_checked(
            [[3.0]], [1.0], tolerance=1e-300, mode="reference"
        )
        exact_error = abs(Fraction(result.solution[0]) - Fraction(1, 3))
        assert result.error_bound is not None
        self.assertGreaterEqual(Fraction(result.error_bound), exact_error)
        self.assertLessEqual(
            Fraction(result.error_bound), exact_error * (1 + Fraction(1, 2**52))
        )
        self.assertEqual(result.evidence.status, "limit_reached")
        self.assertTrue(
            any("not resolved" in text for text in result.evidence.warnings),
            result.evidence.warnings,
        )

    def test_overflowing_approximate_inverse_gives_no_bound(self) -> None:
        """An overflowing approximate inverse gives no bound.

        For ``1e-310 x = 1e-300`` the inverse is infinite.

        The solution is the quotient (hand value ``1e10`` up to the denormal
        rounding of ``1e-310``, so it is compared with the exact quotient of
        the two doubles to ``1e-15``), the status is ``limit_reached``, the
        error is not available and the warning names the overflow.

        References:
            [REF-HIGHAM-2002, Chapters 7 and 12]. Oracle: the quotient of the
            two doubles in ``Fraction`` arithmetic.

        """
        a, b = 1e-310, 1e-300
        result = solve_linear_checked([[a]], [b])
        exact = Fraction(b) / Fraction(a)
        self.assertLessEqual(
            abs(Fraction(result.solution[0]) - exact), exact * Fraction(1, 10**15)
        )
        self.assertIsNone(result.error_bound)
        self.assertEqual(result.evidence.status, "limit_reached")
        self.assertEqual(result.evidence.error_kind, "not_available")
        self.assertIsNone(result.evidence.error_value)
        self.assertTrue(
            any(
                "approximate inverse overflowed" in text
                for text in result.evidence.warnings
            ),
            result.evidence.warnings,
        )


class EvaluationKeyTests(unittest.TestCase):
    """Type-aware comparison of the environment key.

    References:
        [REF-PYTHON-DATAMODEL].

    """

    def test_frozensets_compare_element_by_element_with_types(self) -> None:
        """Frozensets compare element by element with types.

        ``{1.0, 2}`` differs from ``{1, 2}`` because ``1.0`` is not ``1``.

        References:
            [REF-PYTHON-DATAMODEL]. Docstring of ``EvaluationKey``.

        """
        first = EvaluationKey(mesh=frozenset({1, 2}))
        self.assertEqual(first, EvaluationKey(mesh=frozenset({2, 1})))
        self.assertEqual(hash(first), hash(EvaluationKey(mesh=frozenset({2, 1}))))
        self.assertNotEqual(first, EvaluationKey(mesh=frozenset({1.0, 2})))

    def test_other_objects_compare_by_type_and_equality(self) -> None:
        """Other objects compare by type and equality.

        Equal objects give equal keys only if they have the same type.

        References:
            [REF-PYTHON-DATAMODEL]. Docstring of ``EvaluationKey``.

        """

        class Tag:
            """A hashable object equal to every other ``Tag`` with its value."""

            def __init__(self, value: int) -> None:
                """Keep the value."""
                self.value = value

            def __eq__(self, other: object) -> bool:
                """Compare values with anything that has one."""
                return getattr(other, "value", None) == self.value

            def __hash__(self) -> int:
                """Hash the value."""
                return hash(self.value)

        class Twin(Tag):
            """A second type that is equal to ``Tag`` by value."""

        self.assertEqual(EvaluationKey(backend=Tag(1)), EvaluationKey(backend=Tag(1)))
        self.assertNotEqual(
            EvaluationKey(backend=Tag(1)), EvaluationKey(backend=Twin(1))
        )

    def test_comparison_with_a_foreign_object_is_not_implemented(self) -> None:
        """A key is not equal to a tuple; the comparison defers to the other operand.

        References:
            [REF-PYTHON-DATAMODEL]. ``__eq__`` returns ``NotImplemented``.

        """
        key = EvaluationKey()
        self.assertIs(key.__eq__(3), NotImplemented)
        self.assertNotEqual(key, (None,) * 6)


class EvaluationContextTests(unittest.TestCase):
    """Type refusals of the point encoding, the callbacks and the context.

    References:
        [REF-PYTHON-DATAMODEL].

    """

    def test_point_must_be_a_sequence_of_real_numbers(self) -> None:
        """Only sequences of real numbers are points.

        Text, a scalar and a boolean entry are refused; a good point has 8 bytes
        per entry.

        References:
            [REF-PYTHON-DATAMODEL]. Docstring of ``point_bytes``.

        """
        with self.assertRaisesRegex(TypeError, "must be a sequence of real numbers"):
            point_bytes("ab")
        with self.assertRaisesRegex(TypeError, "must be a sequence of real numbers"):
            point_bytes(3.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, r"point\[1\] must be a real number"):
            point_bytes([1.0, True])
        self.assertEqual(len(point_bytes([1.0, 2.0])), 16)

    def test_callback_results_must_be_numbers(self) -> None:
        """A boolean result and a non-numeric entry are refused, and nothing is stored.

        References:
            [REF-PYTHON-DATAMODEL]. Docstring of ``evaluate``.

        """
        context = EvaluationContext()
        with self.assertRaisesRegex(TypeError, "a real number or a sequence"):
            context.evaluate("value", [1.0], lambda: True)
        with self.assertRaisesRegex(
            TypeError, r"callback result\[1\] must be a real number"
        ):
            context.evaluate("value", [1.0], lambda: [1.0, "a"])
        statistics = context.statistics()
        self.assertEqual(statistics.stores, 0)
        self.assertEqual(statistics.failures, 2)

    def test_key_arguments_must_be_keys(self) -> None:
        """A context built from, or switched to, something that is not a key is refused.

        References:
            [REF-PYTHON-DATAMODEL]. Docstring of ``EvaluationContext``.

        """
        with self.assertRaisesRegex(TypeError, "key must be an EvaluationKey"):
            EvaluationContext("v1")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "key must be an EvaluationKey"):
            EvaluationContext().set_key("v1")  # type: ignore[arg-type]

    def test_entry_bound_must_be_a_positive_integer(self) -> None:
        """A bound of zero, a boolean or text is refused; ``None`` means unbounded.

        References:
            [REF-PYTHON-DATAMODEL]. Docstring of ``EvaluationContext``.

        """
        for bound in (0, -1, True, "2"):
            with self.subTest(bound=bound):
                with self.assertRaisesRegex(
                    ValueError, "max_entries must be a positive"
                ):
                    EvaluationContext(max_entries=bound)  # type: ignore[arg-type]
        self.assertIsNotNone(EvaluationContext(max_entries=None))

    def test_bounded_cache_drops_the_oldest_entry(self) -> None:
        """With ``max_entries = 2`` the third distinct point evicts the first.

        References:
            [REF-PYTHON-DATAMODEL]. Hand counters: 3 stores, 1 eviction,
            2 entries; the evicted point is recomputed.

        """
        context = EvaluationContext(max_entries=2)
        for x in (1.0, 2.0, 3.0):
            context.evaluate("value", [x], lambda x=x: x * x)
        statistics = context.statistics()
        self.assertEqual(
            (statistics.stores, statistics.evictions, statistics.entries), (3, 1, 2)
        )
        again = context.evaluate("value", [1.0], lambda: 1.0)
        self.assertFalse(again.from_cache)
        self.assertEqual(again.value, (1.0,))


if __name__ == "__main__":
    unittest.main()
