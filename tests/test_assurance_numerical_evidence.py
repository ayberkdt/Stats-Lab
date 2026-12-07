"""Numerical evidence record and its three pilots (provisional interface).

Every reference is independent of the code under test: linear systems are
solved exactly with ``fractions.Fraction`` by a small elimination written in
this file, and the normal tail is evaluated by mpmath at 60 digits.

Measured on the Hilbert system ``H x = H 1`` with the rounded matrix and
right-hand side: ``lu_solve`` accepts orders 6, 8, 10 and 11, and for each of
them the exact test ``||I - R A||_inf < 1`` holds, so ``checked`` mode gives
``bounded``. Order 12 (and larger) is refused by ``lu_solve`` as singular to
working precision, so ``checked`` raises ``ValueError`` and only ``reference``
mode answers. The side ``||I - R A||_inf >= 1`` is reached by the Vandermonde
matrices of order 12 and 13 and the Pascal matrices of order 14 and 15, which
``lu_solve`` accepts.
"""

from __future__ import annotations

import json
import math
import random
import unittest
from decimal import Decimal
from fractions import Fraction
from unittest import mock

from uncertis.numerics.checked import MODES, solve_linear_checked
from uncertis.numerics.evidence import (
    ERROR_KINDS,
    EVIDENCE_SCHEMA_VERSION,
    EVIDENCE_STATUSES,
    NumericalEvidence,
    PrecisionStep,
)
from uncertis.numerics.optimize import least_squares, least_squares_checked
from uncertis.stats.distributions import normal_upper_tail_checked
from uncertis.stats.distributions.location_scale import _checked_tail as checked_tail

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error


def _evidence(**changes: object) -> NumericalEvidence:
    """Return a valid ``estimated`` record with the given fields replaced."""
    fields: dict[str, object] = {
        "method": "test",
        "implementation": "tests.evidence",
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
    return NumericalEvidence(**fields)  # type: ignore[arg-type]


def _bounded(**changes: object) -> NumericalEvidence:
    """Return a valid ``bounded`` record with the given fields replaced."""
    fields: dict[str, object] = {
        "status": "bounded",
        "error_kind": "rigorous_bound",
        "error_value": 1e-12,
        "assumptions_checked": ("inputs are exact",),
        "requested_tolerance": 1e-9,
        "output_scale": 1.0,
    }
    fields.update(changes)
    return _evidence(**fields)


class EvidenceRecordTests(unittest.TestCase):
    """Refusals, serialisation and immutability of the record."""

    def test_tuples_are_the_documented_ones(self) -> None:
        """The enumerations and the schema version are as specified."""
        self.assertEqual(
            ERROR_KINDS,
            ("rigorous_bound", "estimated", "empirical", "not_available"),
        )
        self.assertEqual(
            EVIDENCE_STATUSES, ("bounded", "checked", "estimated", "limit_reached")
        )
        self.assertEqual(EVIDENCE_SCHEMA_VERSION, 1)

    def test_valid_records_are_accepted(self) -> None:
        """A record of every status can be built."""
        self.assertEqual(_bounded().status, "bounded")
        self.assertEqual(_evidence().error_value, None)
        _evidence(status="checked", error_kind="estimated", error_value=1e-9)
        _evidence(status="limit_reached", error_kind="empirical", error_value=0.5)
        _bounded(requested_tolerance=None, output_scale=None)
        _bounded(error_value=0.0)

    def test_every_refusal(self) -> None:
        """Each rule of the specification raises a ValueError."""
        nan = math.nan
        cases = {
            "unknown status": lambda: _evidence(status="done"),
            "unknown error kind": lambda: _evidence(error_kind="proved"),
            "bounded with an estimate": lambda: _bounded(error_kind="estimated"),
            "bounded without value": lambda: _bounded(error_value=None),
            "bounded negative value": lambda: _bounded(error_value=-1e-12),
            "bounded infinite value": lambda: _bounded(error_value=math.inf),
            "bounded without assumptions": lambda: _bounded(assumptions_checked=()),
            "bounded above the tolerance": lambda: _bounded(
                error_value=2e-9, requested_tolerance=1e-9, output_scale=1.0
            ),
            "not_available with a value": lambda: _evidence(error_value=1.0),
            "estimate without a value": lambda: _evidence(
                status="checked", error_kind="estimated"
            ),
            "empirical without a value": lambda: _evidence(
                status="checked", error_kind="empirical"
            ),
            "negative error value": lambda: _evidence(
                status="checked", error_kind="estimated", error_value=-1.0
            ),
            "negative residual": lambda: _evidence(residual=-1e-20),
            "negative condition": lambda: _evidence(condition_estimate=-1.0),
            "negative rank": lambda: _evidence(rank=-1),
            "negative count": lambda: _evidence(counts={"evaluations": -1}),
            "NaN tolerance": lambda: _evidence(requested_tolerance=nan),
            "NaN scale": lambda: _evidence(output_scale=nan),
            "NaN error": lambda: _evidence(
                status="checked", error_kind="estimated", error_value=nan
            ),
            "NaN residual": lambda: _evidence(residual=nan),
            "NaN condition": lambda: _evidence(condition_estimate=nan),
            "infinite residual": lambda: _evidence(residual=math.inf),
            "infinite error value": lambda: _evidence(
                status="checked", error_kind="estimated", error_value=math.inf
            ),
            "infinite scale": lambda: _evidence(output_scale=math.inf),
            "non-integer rank": lambda: _evidence(rank=1.5),
            "boolean count": lambda: _evidence(counts={"flag": True}),
        }
        for name, build in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                build()

    def test_infinite_condition_is_allowed(self) -> None:
        """Only the condition estimate may be infinite."""
        record = _evidence(condition_estimate=math.inf)
        self.assertEqual(record.condition_estimate, math.inf)

    def test_precision_step_refusals(self) -> None:
        """A step with an unknown kind or inconsistent value is refused."""
        PrecisionStep("exact", None, 0.0, "rigorous_bound", True)
        PrecisionStep("float", 15, None, "not_available", False)
        bad = {
            "unknown kind": lambda: PrecisionStep("x", 15, 1.0, "proved", True),
            "value with not_available": lambda: PrecisionStep(
                "x", 15, 1.0, "not_available", True
            ),
            "kind without value": lambda: PrecisionStep(
                "x", 15, None, "estimated", True
            ),
            "negative": lambda: PrecisionStep("x", 15, -1.0, "estimated", True),
            "NaN": lambda: PrecisionStep("x", 15, math.nan, "estimated", True),
            "zero digits": lambda: PrecisionStep("x", 0, None, "not_available", True),
        }
        for name, build in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                build()

    def _rich(self) -> NumericalEvidence:
        """Return a record that exercises every encoded field."""
        return _evidence(
            status="limit_reached",
            error_kind="rigorous_bound",
            error_value=0.1,
            requested_tolerance=1e-30,
            output_scale=3.0,
            assumptions_checked=("a", "b"),
            residual=2.0**-60,
            condition_estimate=math.inf,
            rank=4,
            convergence_reason="done",
            precision_history=(
                PrecisionStep("float", 15, None, "not_available", True),
                PrecisionStep("exact", None, 0.1, "rigorous_bound", False),
            ),
            fallback="decimal",
            counts={"b": 2, "a": 1},
            warnings=("w",),
        )

    def test_round_trip(self) -> None:
        """from_dict inverts to_dict, also after a JSON text round trip."""
        record = self._rich()
        self.assertEqual(NumericalEvidence.from_dict(record.to_dict()), record)
        text = record.to_json()
        self.assertEqual(NumericalEvidence.from_dict(json.loads(text)), record)
        self.assertEqual(
            NumericalEvidence.from_dict(record.to_dict()).condition_estimate, math.inf
        )
        self.assertEqual(
            NumericalEvidence.from_dict(_evidence().to_dict()), _evidence()
        )

    def test_floats_are_exact_in_the_dictionary(self) -> None:
        """Hex and repr are both written and give the exact double back."""
        record = _evidence(residual=0.1)
        data = record.to_dict()
        self.assertEqual(data["residual"], {"hex": (0.1).hex(), "repr": "0.1"})
        self.assertEqual(data["condition_estimate"], None)
        self.assertEqual(
            self._rich().to_dict()["condition_estimate"], {"nonfinite": "inf"}
        )
        self.assertEqual(list(data), sorted(data))

    def test_json_is_canonical(self) -> None:
        """No NaN token, compact separators, identical bytes for equal records."""
        text = self._rich().to_json()
        self.assertNotIn("NaN", text)
        self.assertNotIn(", ", text)
        self.assertEqual(text, self._rich().to_json())
        self.assertEqual(
            text, json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))
        )
        self.assertEqual(self._rich(), self._rich())
        self.assertEqual(hash(self._rich()), hash(self._rich()))

    def test_unknown_key_missing_key_and_version_are_refused(self) -> None:
        """from_dict is strict."""
        data = self._rich().to_dict()
        with self.assertRaises(ValueError):
            NumericalEvidence.from_dict({**data, "extra": 1})
        trimmed = dict(data)
        del trimmed["scope"]
        with self.assertRaises(ValueError):
            NumericalEvidence.from_dict(trimmed)
        with self.assertRaises(ValueError):
            NumericalEvidence.from_dict({**data, "schema_version": 2})
        broken = dict(data)
        broken["residual"] = {"hex": (0.5).hex(), "repr": "0.25"}
        with self.assertRaises(ValueError):
            NumericalEvidence.from_dict(broken)

    def test_counts_are_read_only_and_sorted(self) -> None:
        """The counts mapping is immutable and ordered by key."""
        record = self._rich()
        self.assertEqual(list(record.counts), ["a", "b"])
        with self.assertRaises(TypeError):
            record.counts["a"] = 5  # type: ignore[index]
        with self.assertRaises(AttributeError):
            record.status = "bounded"  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# Linear systems: references by exact rational elimination.
# --------------------------------------------------------------------------- #


def _exact_solve(
    a: tuple[tuple[float, ...], ...], b: tuple[float, ...]
) -> list[Fraction]:
    """Solve ``A x = b`` exactly by Gauss-Jordan elimination in fractions."""
    n = len(a)
    work = [
        [Fraction(v) for v in row] + [Fraction(t)] for row, t in zip(a, b, strict=True)
    ]
    for k in range(n):
        pivot = next(i for i in range(k, n) if work[i][k] != 0)
        work[k], work[pivot] = work[pivot], work[k]
        scale = work[k][k]
        work[k] = [v / scale for v in work[k]]
        for i in range(n):
            if i != k and work[i][k] != 0:
                factor = work[i][k]
                work[i] = [
                    u - factor * v for u, v in zip(work[i], work[k], strict=True)
                ]
    return [work[i][n] for i in range(n)]


def _true_error(
    a: tuple[tuple[float, ...], ...], b: tuple[float, ...], x: tuple[float, ...]
) -> Fraction:
    """Return ``||x* - x||_inf`` for the exact solution ``x*`` of the float system."""
    exact = _exact_solve(a, b)
    return max(abs(q - Fraction(v)) for q, v in zip(exact, x, strict=True))


def _hilbert(n: int) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
    """Return the rounded Hilbert matrix and the rounded right-hand side ``H 1``."""
    exact = [[Fraction(1, i + j + 1) for j in range(n)] for i in range(n)]
    matrix = tuple(tuple(float(v) for v in row) for row in exact)
    rhs = tuple(float(sum(row)) for row in exact)
    return matrix, rhs


def _vandermonde(n: int) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
    """Return the Vandermonde matrix of the nodes 1..n and a right-hand side."""
    matrix = tuple(tuple(float((i + 1) ** j) for j in range(n)) for i in range(n))
    return matrix, tuple(1.0 for _ in range(n))


def _pascal(n: int) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
    """Return the symmetric Pascal matrix and a right-hand side."""
    matrix = tuple(
        tuple(float(math.comb(i + j, i)) for j in range(n)) for i in range(n)
    )
    return matrix, tuple(1.0 for _ in range(n))


class LinearWellConditionedTests(unittest.TestCase):
    """Random integer systems: the bound holds and is not vacuous."""

    def test_bound_holds_and_is_tight(self) -> None:
        """40 systems of order 2..12: true error <= bound <= 1e-10 scale."""
        rng = random.Random(20260107)
        for case in range(40):
            n = 2 + case % 11
            matrix = tuple(
                tuple(
                    float(rng.randint(-9, 9) + (12 * n if i == j else 0))
                    for j in range(n)
                )
                for i in range(n)
            )
            truth = [rng.randint(-5, 5) for _ in range(n)]
            rhs = tuple(
                float(sum(Fraction(matrix[i][j]) * truth[j] for j in range(n)))
                for i in range(n)
            )
            with self.subTest(case=case, n=n):
                result = solve_linear_checked(matrix, rhs)
                evidence = result.evidence
                self.assertEqual(evidence.status, "bounded")
                self.assertEqual(evidence.error_kind, "rigorous_bound")
                self.assertIsNotNone(result.error_bound)
                self.assertEqual(result.error_bound, evidence.error_value)
                error = _true_error(matrix, rhs, result.solution)
                self.assertLessEqual(error, Fraction(result.error_bound))
                scale = max(abs(v) for v in result.solution)
                self.assertLessEqual(result.error_bound, 1e-10 * scale)
                self.assertEqual(evidence.output_scale, scale)
                self.assertEqual(evidence.rank, n)
                self.assertGreater(len(evidence.assumptions_checked), 0)

    def test_tolerance_met_is_bounded(self) -> None:
        """A met tolerance keeps status bounded and records the request."""
        matrix = ((4.0, 1.0), (1.0, 3.0))
        result = solve_linear_checked(matrix, (1.0, 2.0), tolerance=1e-9)
        self.assertEqual(result.evidence.status, "bounded")
        self.assertEqual(result.evidence.requested_tolerance, 1e-9)
        self.assertLessEqual(
            result.error_bound, 1e-9 * max(abs(v) for v in result.solution)
        )

    def test_impossible_tolerance_is_limit_reached_with_a_bound(self) -> None:
        """A tolerance of 1e-30 cannot be shown, but the proved bound is kept."""
        matrix = ((4.0, 1.0, 0.0), (1.0, 3.0, 1.0), (0.0, 1.0, 5.0))
        rhs = (1.0, 2.0, 3.0)
        result = solve_linear_checked(matrix, rhs, tolerance=1e-30)
        evidence = result.evidence
        self.assertEqual(evidence.status, "limit_reached")
        self.assertEqual(evidence.error_kind, "rigorous_bound")
        self.assertIsNotNone(result.error_bound)
        self.assertGreater(len(evidence.warnings), 0)
        self.assertLessEqual(
            _true_error(matrix, rhs, result.solution), Fraction(result.error_bound)
        )

    def test_exactly_solved_system_has_zero_bound(self) -> None:
        """When the float solution is exact the proved bound is zero."""
        result = solve_linear_checked(((2.0, 0.0), (0.0, 4.0)), (2.0, 8.0))
        self.assertEqual(result.solution, (1.0, 2.0))
        self.assertEqual(result.error_bound, 0.0)
        self.assertEqual(result.evidence.status, "bounded")

    def test_refinement_budget_zero_still_gives_a_bound(self) -> None:
        """max_refinements=0 skips the refinement and keeps the exact bound."""
        matrix, rhs = _hilbert(6)
        result = solve_linear_checked(matrix, rhs, max_refinements=0)
        self.assertEqual(result.evidence.counts["refinement_attempts"], 0)
        self.assertLessEqual(
            _true_error(matrix, rhs, result.solution), Fraction(result.error_bound)
        )


class LinearIllConditionedTests(unittest.TestCase):
    """Hilbert, Vandermonde and Pascal systems."""

    def test_hilbert_bound_holds_where_a_bound_is_claimed(self) -> None:
        """Orders 6, 8, 10, 11: bounded, with true error <= bound."""
        for n in (6, 8, 10, 11):
            matrix, rhs = _hilbert(n)
            with self.subTest(n=n):
                result = solve_linear_checked(matrix, rhs)
                self.assertEqual(result.evidence.status, "bounded")
                self.assertEqual(result.evidence.error_kind, "rigorous_bound")
                self.assertLessEqual(
                    _true_error(matrix, rhs, result.solution),
                    Fraction(result.error_bound),
                )

    def test_hilbert_12_is_refused_by_the_float_solver(self) -> None:
        """Order 12 is singular to working precision for lu_solve."""
        matrix, rhs = _hilbert(12)
        for mode in ("standard", "checked"):
            with self.subTest(mode=mode), self.assertRaises(ValueError) as caught:
                solve_linear_checked(matrix, rhs, mode=mode)
            self.assertIn("singular", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            solve_linear_checked(matrix, rhs)
        self.assertIn("reference", str(caught.exception))

    def test_no_bound_when_the_exact_test_fails(self) -> None:
        """Vandermonde 12, 13 and Pascal 14, 15 have ||I - R A||_inf >= 1."""
        cases = {
            "vandermonde12": _vandermonde(12),
            "vandermonde13": _vandermonde(13),
            "pascal14": _pascal(14),
            "pascal15": _pascal(15),
        }
        for name, (matrix, rhs) in cases.items():
            with self.subTest(name):
                result = solve_linear_checked(matrix, rhs)
                evidence = result.evidence
                self.assertEqual(evidence.status, "limit_reached")
                self.assertNotEqual(evidence.error_kind, "rigorous_bound")
                self.assertIsNone(result.error_bound)
                self.assertTrue(any("reference" in w for w in evidence.warnings))
                self.assertTrue(any("ill-conditioned" in w for w in evidence.warnings))
                self.assertIsNone(evidence.rank)

    def test_estimate_without_a_bound_scales_with_the_solution(self) -> None:
        """Multiplying the matrix by a power of two divides the estimate by it.

        The solution of ``(c A) x = b`` is ``1/c`` times that of ``A x = b``,
        and for ``c`` a power of two every binary64 operation of the solve is
        the scaled one. An error estimate must therefore scale by ``1/c``
        exactly; one formed from the condition number and the residual alone
        would not change at all.
        """
        matrix, rhs = _vandermonde(12)
        factor = 2.0**40
        scaled = tuple(tuple(factor * v for v in row) for row in matrix)
        plain = solve_linear_checked(matrix, rhs).evidence
        moved = solve_linear_checked(scaled, rhs).evidence
        self.assertEqual(plain.error_kind, "estimated")
        self.assertEqual(moved.error_kind, "estimated")
        assert plain.error_value is not None and moved.error_value is not None
        self.assertEqual(moved.error_value * factor, plain.error_value)

    def test_reference_mode_is_the_correctly_rounded_exact_solution(self) -> None:
        """Reference mode rounds each exact component to the nearest double."""
        systems = [_hilbert(n) for n in (6, 8, 10, 12)] + [
            _vandermonde(12),
            _pascal(14),
            (((3.0, 1.0), (1.0, 2.0)), (1.0, 1.0)),
        ]
        for matrix, rhs in systems:
            with self.subTest(n=len(matrix)):
                result = solve_linear_checked(matrix, rhs, mode="reference")
                exact = _exact_solve(matrix, rhs)
                self.assertEqual(result.solution, tuple(float(q) for q in exact))
                worst = max(
                    abs(Fraction(v) - q)
                    for v, q in zip(result.solution, exact, strict=True)
                )
                self.assertGreaterEqual(Fraction(result.error_bound), worst)
                self.assertEqual(result.evidence.status, "bounded")
                self.assertEqual(result.evidence.error_kind, "rigorous_bound")
                self.assertIsNone(result.evidence.fallback)

    def test_small_residual_large_error_is_not_called_bounded(self) -> None:
        """Hilbert 10: tiny scaled residual, large error; no false claim."""
        matrix, rhs = _hilbert(10)
        standard = solve_linear_checked(matrix, rhs, mode="standard")
        a_norm = max(sum(abs(Fraction(v)) for v in row) for row in matrix)
        x_norm = max(abs(Fraction(v)) for v in standard.solution)
        b_norm = max(abs(Fraction(v)) for v in rhs)
        residual = max(
            abs(
                Fraction(b)
                - sum(
                    Fraction(m) * Fraction(v)
                    for m, v in zip(row, standard.solution, strict=True)
                )
            )
            for row, b in zip(matrix, rhs, strict=True)
        )
        self.assertLess(residual / (a_norm * x_norm + b_norm), Fraction(1, 10**15))
        exact = _exact_solve(matrix, rhs)
        relative = max(
            abs(q - Fraction(v)) for q, v in zip(exact, standard.solution, strict=True)
        ) / max(abs(q) for q in exact)
        self.assertGreater(relative, Fraction(1, 10**6))
        self.assertNotEqual(standard.evidence.status, "bounded")
        self.assertNotEqual(standard.evidence.error_kind, "rigorous_bound")
        self.assertEqual(standard.evidence.error_kind, "not_available")
        self.assertEqual(standard.evidence.status, "estimated")
        self.assertIsNone(standard.error_bound)
        self.assertIsNotNone(standard.evidence.residual)
        verified = solve_linear_checked(matrix, rhs, mode="checked")
        self.assertGreaterEqual(
            Fraction(verified.error_bound), _true_error(matrix, rhs, verified.solution)
        )
        self.assertGreater(
            Fraction(verified.error_bound), Fraction(1, 10**6) * x_norm / 10
        )


class LinearRefusalTests(unittest.TestCase):
    """Singular, oversized, non-finite and invalid input."""

    def test_exactly_singular(self) -> None:
        """Reference raises; checked raises because lu_solve refuses the matrix."""
        singular = ((1.0, 2.0), (2.0, 4.0))
        with self.assertRaises(ValueError) as caught:
            solve_linear_checked(singular, (1.0, 2.0), mode="reference")
        self.assertIn("exactly singular", str(caught.exception))
        with self.assertRaises(ValueError):
            solve_linear_checked(singular, (1.0, 2.0), mode="checked")

    def test_solution_beyond_the_double_range_is_refused(self) -> None:
        """``1e-300 x = 1e300`` has no binary64 solution: a ValueError in every mode.

        The exact solution is ``1e600``. ``standard`` mode is the library
        solve and returns its infinity unchanged, with no claim.
        """
        for mode in ("checked", "reference"):
            with self.subTest(mode), self.assertRaisesRegex(ValueError, "binary64"):
                solve_linear_checked(((1e-300,),), (1e300,), mode=mode)

    def test_size_guard_names_the_limit(self) -> None:
        """Exact modes refuse an order above max_exact_size; standard does not."""
        matrix = ((2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 2.0))
        for mode in ("checked", "reference"):
            with self.subTest(mode=mode), self.assertRaises(ValueError) as caught:
                solve_linear_checked(
                    matrix, (1.0, 1.0, 1.0), mode=mode, max_exact_size=2
                )
            self.assertIn("max_exact_size=2", str(caught.exception))
        result = solve_linear_checked(
            matrix, (1.0, 1.0, 1.0), mode="standard", max_exact_size=2
        )
        self.assertEqual(result.solution, (0.5, 0.5, 0.5))

    def test_non_finite_and_invalid_input(self) -> None:
        """Non-finite entries, shapes and tolerances are refused."""
        good = ((2.0, 0.0), (0.0, 2.0))
        for bad in (math.nan, math.inf):
            for mode in MODES:
                with self.subTest(bad=bad, mode=mode), self.assertRaises(ValueError):
                    solve_linear_checked(
                        ((bad, 0.0), (0.0, 2.0)), (1.0, 1.0), mode=mode
                    )
                with self.subTest(rhs=bad, mode=mode), self.assertRaises(ValueError):
                    solve_linear_checked(good, (bad, 1.0), mode=mode)
        with self.assertRaises(ValueError):
            solve_linear_checked(((1.0, 2.0),), (1.0,))
        with self.assertRaises(ValueError):
            solve_linear_checked(good, (1.0, 2.0, 3.0))
        for tolerance in (0.0, -1e-9, math.nan, math.inf):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                solve_linear_checked(good, (1.0, 1.0), tolerance=tolerance)
        for name in ("max_refinements", "max_exact_size"):
            with self.subTest(name), self.assertRaises(ValueError):
                solve_linear_checked(good, (1.0, 1.0), **{name: -1})

    def test_unknown_mode(self) -> None:
        """A mode outside MODES is refused."""
        with self.assertRaises(ValueError):
            solve_linear_checked(((1.0,),), (1.0,), mode="exact")

    def test_standard_makes_no_claim(self) -> None:
        """Standard mode returns the library solution and no bound."""
        result = solve_linear_checked(
            ((4.0, 1.0), (1.0, 3.0)), (1.0, 2.0), mode="standard"
        )
        self.assertEqual(result.evidence.status, "estimated")
        self.assertEqual(result.evidence.error_kind, "not_available")
        self.assertIsNone(result.evidence.error_value)
        self.assertIsNone(result.error_bound)

    def test_determinism(self) -> None:
        """Equal inputs give equal results and identical JSON in every mode."""
        matrix, rhs = _hilbert(8)
        for mode in MODES:
            with self.subTest(mode=mode):
                first = solve_linear_checked(matrix, rhs, mode=mode)
                second = solve_linear_checked(matrix, rhs, mode=mode)
                self.assertEqual(first, second)
                self.assertEqual(first.evidence.to_json(), second.evidence.to_json())


# --------------------------------------------------------------------------- #
# Least squares.
# --------------------------------------------------------------------------- #

_TIMES = tuple(0.1 * i for i in range(12))
_EXACT_DATA = tuple(2.0 * math.exp(0.7 * t) for t in _TIMES)
_NOISY_DATA = tuple(
    2.0 * math.exp(0.7 * t) + 0.01 * math.sin(7.0 * t + 1.0) for t in _TIMES
)


def _exponential(data: tuple[float, ...]):
    """Return the residual and Jacobian of ``a exp(b t) - y``."""

    def residual(p: tuple[float, ...]) -> tuple[float, ...]:
        """Evaluate the residual."""
        return tuple(
            p[0] * math.exp(p[1] * t) - y for t, y in zip(_TIMES, data, strict=True)
        )

    def jacobian(p: tuple[float, ...]) -> list[tuple[float, float]]:
        """Evaluate the analytic Jacobian."""
        return [(math.exp(p[1] * t), p[0] * t * math.exp(p[1] * t)) for t in _TIMES]

    return residual, jacobian


class LeastSquaresTests(unittest.TestCase):
    """The first-order check and the covariance verdict."""

    def test_exponential_model_on_exact_data(self) -> None:
        """Exact data: the point is found, the check passes, covariance is valid."""
        residual, _ = _exponential(_EXACT_DATA)
        result = least_squares_checked(residual, (1.0, 0.3))
        evidence = result.evidence
        self.assertEqual(evidence.status, "checked")
        self.assertEqual(evidence.error_kind, "estimated")
        self.assertLessEqual(
            result.gauss_newton_step, 1e-8 * max(1.0, max(map(abs, result.x)))
        )
        self.assertAlmostEqual(result.x[0], 2.0, delta=1e-7)
        self.assertAlmostEqual(result.x[1], 0.7, delta=1e-7)
        self.assertTrue(result.covariance_valid)
        self.assertEqual(result.jacobian_rank, 2)
        self.assertEqual(evidence.rank, 2)
        self.assertGreater(result.jacobian_condition, 1.0)
        self.assertEqual(evidence.error_value, result.gauss_newton_step)
        self.assertIn("central differences", evidence.method)
        self.assertGreater(evidence.counts["residual_evaluations"], 0)

    def test_first_order_measure_at_a_noisy_minimum(self) -> None:
        """With a nonzero residual the gradient cosine at the fit is small."""
        residual, jacobian = _exponential(_NOISY_DATA)
        for provided in (None, jacobian):
            with self.subTest(analytic=provided is not None):
                result = least_squares_checked(residual, (1.0, 0.3), jacobian=provided)
                self.assertEqual(result.evidence.status, "checked")
                self.assertLess(result.gradient_cosine, 1e-6)
                self.assertGreater(result.evidence.residual, 1e-3)
                self.assertTrue(result.covariance_valid)
        analytic = least_squares_checked(residual, (1.0, 0.3), jacobian=jacobian)
        self.assertIn("analytic", analytic.evidence.method)

    def test_rank_deficient_model(self) -> None:
        """F = (a + b) t has a rank-one Jacobian: no valid covariance, not checked."""

        def residual(p: tuple[float, ...]) -> tuple[float, ...]:
            """Evaluate the residual of the degenerate model."""
            return tuple(
                (p[0] + p[1]) * t - y for t, y in zip(_TIMES, _NOISY_DATA, strict=True)
            )

        def jacobian(p: tuple[float, ...]) -> list[tuple[float, float]]:
            """Evaluate the Jacobian whose columns coincide."""
            return [(t, t) for t in _TIMES]

        result = least_squares_checked(residual, (1.0, 0.3), jacobian=jacobian)
        self.assertEqual(result.jacobian_rank, 1)
        self.assertFalse(result.covariance_valid)
        self.assertIn("rank 1 of 2", result.covariance_reason)
        self.assertNotEqual(result.evidence.status, "checked")
        self.assertEqual(result.evidence.status, "limit_reached")
        self.assertEqual(result.evidence.rank, 1)

    def test_reference_mode_is_refused(self) -> None:
        """A binary64 callback cannot support more than a check."""
        residual, _ = _exponential(_EXACT_DATA)
        with self.assertRaises(ValueError) as caught:
            least_squares_checked(residual, (1.0, 0.3), mode="reference")
        self.assertIn("callback", str(caught.exception))
        with self.assertRaises(ValueError):
            least_squares_checked(residual, (1.0, 0.3), mode="exact")

    def test_non_finite_re_evaluation_is_limit_reached(self) -> None:
        """A residual that fails at the re-evaluation cannot be checked."""
        residual, jacobian = _exponential(_EXACT_DATA)
        counter = {"calls": 0}

        def counting(p: tuple[float, ...]) -> tuple[float, ...]:
            """Count the calls of the plain run."""
            counter["calls"] += 1
            return residual(p)

        least_squares(counting, (1.0, 0.3), jacobian=jacobian, tolerance=1e-8)
        budget = counter["calls"]
        state = {"calls": 0}

        def poisoned(p: tuple[float, ...]) -> tuple[float, ...]:
            """Return NaN once the solver's own calls are used up."""
            state["calls"] += 1
            value = residual(p)
            if state["calls"] > budget:
                return (math.nan,) * len(value)
            return value

        result = least_squares_checked(poisoned, (1.0, 0.3), jacobian=jacobian)
        self.assertEqual(result.evidence.status, "limit_reached")
        self.assertEqual(result.evidence.error_kind, "not_available")
        self.assertFalse(result.covariance_valid)
        self.assertIsNone(result.gauss_newton_step)
        self.assertTrue(any("re-evaluated" in w for w in result.evidence.warnings))

    def test_status_is_never_bounded(self) -> None:
        """No mode and no outcome reports a proved bound."""
        residual, jacobian = _exponential(_EXACT_DATA)
        noisy, _ = _exponential(_NOISY_DATA)
        runs = [
            least_squares_checked(residual, (1.0, 0.3)),
            least_squares_checked(residual, (1.0, 0.3), jacobian=jacobian),
            least_squares_checked(noisy, (1.0, 0.3), mode="standard"),
            least_squares_checked(noisy, (1.0, 0.3), max_restarts=0),
            least_squares_checked(noisy, (1.0, 0.3), tolerance=1e-14, max_restarts=1),
        ]
        for run in runs:
            self.assertNotEqual(run.evidence.status, "bounded")
            self.assertNotEqual(run.evidence.error_kind, "rigorous_bound")

    def test_standard_mode_reports_only_the_solver(self) -> None:
        """Standard mode keeps the solver message and claims nothing."""
        residual, _ = _exponential(_EXACT_DATA)
        result = least_squares_checked(residual, (1.0, 0.3), mode="standard")
        self.assertEqual(result.evidence.status, "estimated")
        self.assertEqual(result.evidence.error_kind, "not_available")
        self.assertEqual(result.evidence.convergence_reason, result.result.message)
        self.assertIsNone(result.gauss_newton_step)
        self.assertFalse(result.covariance_valid)

    def test_determinism(self) -> None:
        """Equal inputs give equal evidence."""
        residual, _ = _exponential(_NOISY_DATA)
        first = least_squares_checked(residual, (1.0, 0.3))
        second = least_squares_checked(residual, (1.0, 0.3))
        self.assertEqual(first.evidence, second.evidence)
        self.assertEqual(first.evidence.to_json(), second.evidence.to_json())
        self.assertEqual(first.x, second.x)


# --------------------------------------------------------------------------- #
# Normal upper tail: references by mpmath at 60 digits.
# --------------------------------------------------------------------------- #

_TAIL_POINTS = (
    -40.0,
    -8.0,
    -3.5,
    -1.0,
    -1e-300,
    0.0,
    1e-300,
    0.5,
    1.0,
    2.999,
    3.0,
    3.001,
    6.0,
    10.0,
    20.0,
    30.0,
    37.5,
    38.4,
)


def _reference_tail(z: float) -> mpmath.mpf:
    """Return ``P(Z > z)`` at 60 digits."""
    return mpmath.erfc(mpmath.mpf(z) / mpmath.sqrt(2)) / 2


class NormalTailTests(unittest.TestCase):
    """The enclosure contains the true tail and is narrow."""

    def setUp(self) -> None:
        """Use 60 digits for every reference."""
        self._precision = mpmath.mp.dps
        mpmath.mp.dps = 60

    def tearDown(self) -> None:
        """Restore the precision."""
        mpmath.mp.dps = self._precision

    def test_enclosure_contains_the_reference(self) -> None:
        """Lower <= reference <= upper, narrow, with a valid error bound."""
        for mode in ("checked", "reference"):
            for z in _TAIL_POINTS:
                with self.subTest(z=z, mode=mode):
                    result = normal_upper_tail_checked(z, mode=mode)
                    reference = _reference_tail(z)
                    self.assertLessEqual(mpmath.mpf(result.lower), reference)
                    self.assertLessEqual(reference, mpmath.mpf(result.upper))
                    self.assertGreaterEqual(
                        mpmath.mpf(result.error_bound),
                        abs(mpmath.mpf(result.value) - reference),
                    )
                    self.assertLessEqual(
                        result.lower, result.value + result.error_bound
                    )
                    if result.value >= 2.2250738585072014e-308:
                        width = Fraction(result.upper) - Fraction(result.lower)
                        self.assertLessEqual(
                            width, 4 * Fraction(math.ulp(result.value))
                        )
                    self.assertEqual(result.evidence.status, "bounded")
                    self.assertEqual(result.evidence.error_kind, "rigorous_bound")
                    self.assertEqual(result.evidence.error_value, result.error_bound)

    def test_zero_encloses_one_half_exactly(self) -> None:
        """At z = 0 the enclosure is the single point 1/2."""
        for z in (0.0, -0.0):
            result = normal_upper_tail_checked(z)
            self.assertEqual(Fraction(result.lower), Fraction(1, 2))
            self.assertEqual(Fraction(result.upper), Fraction(1, 2))
            self.assertEqual(result.value, 0.5)
            self.assertEqual(result.error_bound, 0.0)

    def test_random_points_in_every_branch(self) -> None:
        """Points in the series, continued-fraction and complement branches."""
        rng = random.Random(7)
        points = (
            [rng.uniform(-3.0, 3.0) for _ in range(40)]
            + [rng.uniform(3.0, 12.0) for _ in range(40)]
            + [rng.uniform(-12.0, -3.0) for _ in range(20)]
            + [rng.uniform(12.0, 45.0) for _ in range(20)]
        )
        for z in points:
            with self.subTest(z=z):
                result = normal_upper_tail_checked(z)
                reference = _reference_tail(z)
                self.assertLessEqual(mpmath.mpf(result.lower), reference)
                self.assertLessEqual(reference, mpmath.mpf(result.upper))

    def test_reference_mode_returns_the_correctly_rounded_value(self) -> None:
        """Reference mode value equals the double nearest the true tail."""
        for z in _TAIL_POINTS + (2.0, 4.5, 7.25):
            with self.subTest(z=z):
                result = normal_upper_tail_checked(z, mode="reference")
                self.assertEqual(result.evidence.fallback, "decimal interval enclosure")
                self.assertEqual(result.value, float(_reference_tail(z)))

    def test_deviation_bound_is_rounded_up_on_both_sides(self) -> None:
        """The bound is at least the larger distance to an end of the enclosure.

        At three digits the differences ``0 - 1.2345`` and ``1.2346 - 0`` are
        not representable. A bound formed from the absolute value of the
        first, rounded towards plus infinity, is ``1.23``, below the true
        ``1.2346``.
        """
        cases = (
            (0.0, "1.2345", "1.2346"),
            (2.0, "1.2345", "1.2346"),
            (1.25, "1.2345", "1.2346"),
            (0.0, "-1.2346", "-1.2345"),
        )
        for value, low, high in cases:
            with self.subTest(value=value, low=low):
                enclosure = checked_tail._Interval(Decimal(low), Decimal(high))
                bound = checked_tail._deviation_up(value, enclosure, 3)
                exact = max(
                    abs(Fraction(value) - Fraction(low)),
                    abs(Fraction(value) - Fraction(high)),
                )
                self.assertGreaterEqual(Fraction(bound), exact)
                self.assertLessEqual(Fraction(bound), exact * Fraction(101, 100))

    def test_far_tails(self) -> None:
        """Beyond the double range the enclosure is [0, tiny] or [1 - tiny, 1]."""
        for z in (50.0, 1500.0, 1e300):
            with self.subTest(z=z):
                result = normal_upper_tail_checked(z)
                self.assertEqual(result.lower, 0.0)
                self.assertEqual(result.upper, 5e-324)
                self.assertEqual(result.value, 0.0)
        for z in (-1500.0, -1e300):
            with self.subTest(z=z):
                result = normal_upper_tail_checked(z)
                self.assertEqual(result.upper, 1.0)
                self.assertEqual(result.lower, math.nextafter(1.0, 0.0))

    def test_tolerance_bounded_and_limit_reached(self) -> None:
        """The kernel meets 1e-12 in the normal range, not among subnormals."""
        good = normal_upper_tail_checked(1.0, tolerance=1e-12)
        self.assertEqual(good.evidence.status, "bounded")
        self.assertLessEqual(good.error_bound, 1e-12 * good.lower)
        subnormal = normal_upper_tail_checked(38.4, tolerance=1e-12)
        self.assertEqual(subnormal.evidence.status, "limit_reached")
        self.assertEqual(subnormal.evidence.error_kind, "rigorous_bound")
        self.assertGreater(len(subnormal.evidence.warnings), 0)

    def test_wrong_kernel_is_detected_not_repaired(self) -> None:
        """A kernel off by 1e-9 gives limit_reached and a bound near 1e-9."""
        true_value = float(_reference_tail(1.5))

        def wrong(z: float) -> float:
            """Return the true tail times 1 + 1e-9."""
            return true_value * (1.0 + 1e-9)

        with mock.patch.object(checked_tail, "_upper_tail_kernel", wrong):
            result = normal_upper_tail_checked(1.5, tolerance=1e-12)
            plain = normal_upper_tail_checked(1.5)
        self.assertEqual(result.evidence.status, "limit_reached")
        self.assertEqual(result.evidence.error_kind, "rigorous_bound")
        self.assertEqual(result.value, true_value * (1.0 + 1e-9))
        self.assertGreater(result.error_bound, 0.9e-9 * true_value)
        self.assertLess(result.error_bound, 1.1e-9 * true_value)
        self.assertEqual(plain.evidence.status, "bounded")
        self.assertGreaterEqual(
            mpmath.mpf(plain.error_bound),
            abs(mpmath.mpf(plain.value) - _reference_tail(1.5)),
        )

    def test_standard_mode_and_precision_ladder(self) -> None:
        """Standard mode claims nothing; the ladder is recorded rung by rung."""
        standard = normal_upper_tail_checked(1.0, mode="standard")
        self.assertEqual(standard.lower, standard.value)
        self.assertEqual(standard.upper, standard.value)
        self.assertIsNone(standard.error_bound)
        self.assertEqual(standard.evidence.status, "estimated")
        self.assertEqual(standard.evidence.error_kind, "not_available")
        capped = normal_upper_tail_checked(1.0, tolerance=1e-40, max_digits=50)
        digits = [step.digits for step in capped.evidence.precision_history]
        self.assertEqual(digits, [30, 50])
        self.assertEqual(capped.evidence.status, "limit_reached")

    def test_invalid_input(self) -> None:
        """Non-finite z, bad tolerance, bad max_digits and bad mode are refused."""
        for z in (math.nan, math.inf, -math.inf):
            with self.subTest(z=z), self.assertRaises(ValueError):
                normal_upper_tail_checked(z)
        for tolerance in (0.0, -1.0, math.nan):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                normal_upper_tail_checked(1.0, tolerance=tolerance)
        with self.assertRaises(ValueError):
            normal_upper_tail_checked(1.0, max_digits=10)
        with self.assertRaises(ValueError):
            normal_upper_tail_checked(1.0, mode="exact")

    def test_determinism(self) -> None:
        """Equal inputs give equal results and identical JSON."""
        for mode in MODES:
            first = normal_upper_tail_checked(3.001, mode=mode)
            second = normal_upper_tail_checked(3.001, mode=mode)
            self.assertEqual(first, second)
            self.assertEqual(first.evidence.to_json(), second.evidence.to_json())


class ModeTests(unittest.TestCase):
    """The mode argument is checked by every function."""

    def test_modes_tuple(self) -> None:
        """MODES lists the three modes."""
        self.assertEqual(MODES, ("standard", "checked", "reference"))

    def test_unknown_mode_raises_everywhere(self) -> None:
        """A mode outside MODES raises ValueError in all three functions."""
        residual, _ = _exponential(_EXACT_DATA)
        calls = (
            lambda: solve_linear_checked(((1.0,),), (1.0,), mode="fast"),
            lambda: least_squares_checked(residual, (1.0, 0.3), mode="fast"),
            lambda: normal_upper_tail_checked(1.0, mode="fast"),
        )
        for call in calls:
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
