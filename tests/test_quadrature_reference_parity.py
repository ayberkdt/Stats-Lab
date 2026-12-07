"""Parity of the one-dimensional integrators with stored closed-form values.

``tests/data/quadrature_oracles.json`` holds definite integrals over finite,
half-infinite and infinite ranges (smooth, oscillatory, endpoint-singular,
peaked, kinked, wide, tiny, huge and shifted cases) whose values come from
closed forms evaluated offline by mpmath at two working precisions
(``tools/oracles/generate_quadrature_oracles.py``, which imports nothing from
``uncertis``). Each record also stores the number of digits to which mpmath's
own quadrature agrees with the closed form. This module integrates every
record with ``uncertis.numerics.quadrature.integration.integrate`` under each
of the three methods, with the default tolerances (``abs_tol = 0``,
``rel_tol = 1e-10``), and compares the result with the exact reference
(``fractions.Fraction`` on the stored text and on the returned double; no
third-party library is needed).

The acceptance rule is written here before any comparison was run and has not
been changed since (the file entered in a single commit, so the history
cannot show that; it is a statement, not evidence). When a method reports
``converged=True`` the true error must be at most

    ERROR_FACTOR * max(error_estimate, abs_tol, rel_tol * |ref|,
                       EPS_FACTOR * eps * |ref|).

A method that reports ``converged=False`` is counted and not failed, except
that ``"auto"`` must converge on every record of the classes in
``AUTO_MUST_CONVERGE``. A record that breaks a rule is not tuned away: it is
listed in ``KNOWN_SHORTFALLS`` (keyed by method, integrand, parameters, limits
and scale, so that regenerating the data cannot shift it) with the base-10
logarithm of the true relative error measured when it was found. The test
asserts that it still breaks the rule and that its error stays within one
decade of the recorded value in either direction, so that an improvement or a
partial repair is noticed and the entry must be updated.

References:
    [REF-PIESSENS-QUADPACK-1983], [REF-TAKAHASI-MORI-1974]. No new equation;
    each record names the integrand whose integral it checks.

"""

from __future__ import annotations

import ast
import json
import math
import unittest
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

from uncertis.numerics.quadrature.integration import integrate

DATA = Path(__file__).parent / "data" / "quadrature_oracles.json"
GENERATOR = (
    Path(__file__).parents[1] / "tools" / "oracles" / "generate_quadrature_oracles.py"
)

METHODS = ("auto", "gauss-kronrod", "double-exponential")
ABS_TOL = 0.0
REL_TOL = 1e-10
EPSILON = 2.220446049250313e-16

# The acceptance rule (see the module docstring), declared before any run.
ERROR_FACTOR = 10.0
EPS_FACTOR = 8.0
AUTO_MUST_CONVERGE = ("smooth", "half-line", "whole-line")
MINIMUM_RECORDS = 40
REQUIRED_CLASSES = (
    "smooth",
    "oscillatory",
    "endpoint",
    "peaked",
    "kinked",
    "half-line",
    "whole-line",
    "wide",
    "magnitude",
    "shifted",
)
SHORTFALL_WINDOW = 1.0

# Records on which a converged result breaks the rule, keyed by ``stable_key``,
# with log10 of the true relative error measured when found (see the module
# docstring). A new entry means a regression or a newly found defect and needs
# a recorded cause.
KNOWN_SHORTFALLS: dict[str, float] = {}

# Records on which ``"auto"`` does not converge although its class must.
KNOWN_AUTO_NONCONVERGENCE: set[str] = set()

# Records on which the call raised, with the exception name.
KNOWN_ERRORS: dict[str, str] = {}


def load() -> dict[str, Any]:
    """Read the stored oracle file.

    Returns:
        The parsed JSON document with ``meta`` and ``records``.

    References:
        No mathematical equation is evaluated.

    """
    return json.loads(DATA.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _limit(text: str) -> float:
    """Return a stored limit as a double (``"inf"`` and ``"-inf"`` allowed).

    References:
        No mathematical equation is evaluated.

    """
    return float(text)


def build_function(record: dict[str, Any]) -> Callable[[float], float]:
    """Return the float integrand named by a record.

    The identifiers are mapped here independently of the producer. Every
    parameter is read with ``float()`` and the whole function is multiplied by
    the stored magnitude factor.

    Args:
        record: One stored record.

    Returns:
        A function of one double.

    References:
        No mathematical equation is evaluated; the elementary functions are
        written out below.

    """
    p = {key: float(value) for key, value in record["params"].items()}
    scale = float(record["scale"])
    name = record["integrand"]
    base: dict[str, Callable[[float], float]] = {
        "exp": lambda x: math.exp(x),
        "exp_neg": lambda x: math.exp(-x),
        "exp_neg_sq": lambda x: math.exp(-x * x),
        "x2_exp_neg_sq": lambda x: x * x * math.exp(-x * x),
        "power": lambda x: x ** p["p"],
        "log": lambda x: math.log(x),
        "recip_1p": lambda x: 1.0 / (1.0 + x),
        "inv_cube": lambda x: 1.0 / (1.0 + x) ** 3,
        "rational": lambda x: 1.0 / (1.0 + x * x),
        "runge": lambda x: 1.0 / (1.0 + 25.0 * x * x),
        "lorentz": lambda x: 1.0 / (1.0 + ((x - p["c"]) / p["w"]) ** 2),
        "gaussian": lambda x: math.exp(-0.5 * ((x - p["c"]) / p["w"]) ** 2),
        "sin": lambda x: math.sin(x),
        "sin_k": lambda x: math.sin(p["k"] * x),
        "cos_k": lambda x: math.cos(p["k"] * x),
        "x_sin_k": lambda x: x * math.sin(p["k"] * x),
        "sqrt_disc": lambda x: math.sqrt(1.0 - x * x),
        "inv_sqrt_disc": lambda x: 1.0 / math.sqrt(1.0 - x * x),
        "abs_power": lambda x: abs(x - p["c"]) ** p["q"],
        "exp_neg_abs": lambda x: math.exp(-abs(x)),
        # 2 e^-|x| / (1 + e^-2|x|) does not overflow where cosh does (|x| > 710).
        "sech": lambda x: 2.0 * math.exp(-abs(x)) / (1.0 + math.exp(-2.0 * abs(x))),
        "x2_exp_neg": lambda x: x * x * math.exp(-x),
        "exp_neg_inv_sqrt": lambda x: math.exp(-x) / math.sqrt(x),
        "exp_neg_cos": lambda x: math.exp(-x) * math.cos(x),
    }
    function = base[name]
    return lambda x: scale * function(x)


def stable_key(method: str, record: dict[str, Any]) -> str:
    """Return a key of a (method, record) pair that does not depend on position.

    References:
        No mathematical equation is evaluated.

    """
    params = ",".join(f"{k}={v}" for k, v in sorted(record["params"].items()))
    return (
        f"{method}/{record['integrand']}/{params}/"
        f"{record['lower']},{record['upper']}/{record['scale']}"
    )


def log10_relative_error(value: float, ref: Fraction) -> float:
    """Return log10 of the true relative error (999 for a non-finite value).

    References:
        No mathematical equation is evaluated.

    """
    if math.isnan(value) or math.isinf(value):
        return 999.0
    error = abs(Fraction(value) - ref)
    if error == 0:
        return -30.0
    ratio = error / abs(ref)
    return math.log10(ratio.numerator) - math.log10(ratio.denominator)


def allowed_error(ref: Fraction, error_estimate: float) -> Fraction:
    """Return the largest true error the acceptance rule tolerates.

    References:
        No mathematical equation is evaluated.

    """
    size = abs(ref)
    largest = max(
        Fraction(error_estimate),
        Fraction(ABS_TOL),
        Fraction(REL_TOL) * size,
        Fraction(EPS_FACTOR * EPSILON) * size,
    )
    return Fraction(ERROR_FACTOR) * largest


def measure_all() -> list[dict[str, Any]]:
    """Integrate every record with every method and classify the outcome.

    Returns:
        One row per (record, method) with the outcome (``converged``,
        ``unconverged`` or ``raised``), the log10 relative error and whether
        the rule is broken.

    References:
        No mathematical equation is evaluated.

    """
    rows: list[dict[str, Any]] = []
    for record in load()["records"]:
        ref = Fraction(record["reference"])
        function = build_function(record)
        for method in METHODS:
            row: dict[str, Any] = {
                "id": record["id"],
                "key": stable_key(method, record),
                "class": record["class"],
                "method": method,
            }
            try:
                result = integrate(
                    function,
                    _limit(record["lower"]),
                    _limit(record["upper"]),
                    method=method,
                    abs_tol=ABS_TOL,
                    rel_tol=REL_TOL,
                )
            except (ValueError, ArithmeticError, TypeError) as error:
                row["outcome"] = "raised"
                row["error"] = type(error).__name__
                rows.append(row)
                continue
            row["value"] = result.value
            row["log10_error"] = log10_relative_error(result.value, ref)
            row["error_estimate"] = result.error_estimate
            row["evaluations"] = result.evaluations
            row["outcome"] = "converged" if result.converged else "unconverged"
            row["broken"] = False
            if result.converged:
                if math.isnan(result.value) or math.isinf(result.value):
                    row["broken"] = True
                else:
                    miss = abs(Fraction(result.value) - ref)
                    row["broken"] = miss > allowed_error(ref, result.error_estimate)
            rows.append(row)
    return rows


class QuadratureReferenceParityTests(unittest.TestCase):
    """Compare ``integrate`` with the stored closed-form references.

    References:
        [REF-PIESSENS-QUADPACK-1983]. No mathematical equation is evaluated.

    """

    rows: list[dict[str, Any]]

    @classmethod
    def setUpClass(cls) -> None:
        """Integrate all records once.

        References:
            No mathematical equation is evaluated.

        """
        cls.rows = measure_all()

    def test_data_file_is_well_formed(self) -> None:
        """Ids are unique, the meta block matches and the generator is standalone.

        References:
            [REF-PIESSENS-QUADPACK-1983]. No mathematical equation is evaluated.

        """
        document = load()
        meta = document["meta"]
        records = document["records"]
        self.assertEqual(meta["record_count"], len(records))
        self.assertGreaterEqual(len(records), MINIMUM_RECORDS)
        self.assertEqual(len({r["id"] for r in records}), len(records))
        self.assertGreaterEqual(meta["primary_digits"], 50)
        self.assertGreaterEqual(meta["min_agreement_digits"], 45)
        self.assertGreaterEqual(meta["min_quadrature_agreement_digits"], 30)
        counts: dict[str, int] = {}
        for record in records:
            counts[record["class"]] = counts.get(record["class"], 0) + 1
            self.assertGreaterEqual(record["agree_digits"], 45, record["id"])
            self.assertGreaterEqual(record["quad_agree_digits"], 30, record["id"])
            self.assertEqual(record["digits"], meta["primary_digits"])
            self.assertGreaterEqual(len(record["reference"].replace(".", "")), 40)
            self.assertLess(_limit(record["lower"]), _limit(record["upper"]))
        self.assertEqual(counts, meta["class_counts"])
        for klass in REQUIRED_CLASSES:
            self.assertIn(klass, counts)
        keys = [stable_key("auto", record) for record in records]
        self.assertEqual(len(set(keys)), len(keys))
        tree = ast.parse(GENERATOR.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("uncertis", imported)

    def test_converged_results_meet_the_acceptance_rule(self) -> None:
        """A converged result is within its error bound, or a known shortfall.

        References:
            [REF-PIESSENS-QUADPACK-1983]. No mathematical equation is evaluated.

        """
        unexpected: list[str] = []
        for row in self.rows:
            key = row["key"]
            if row["outcome"] == "raised":
                if KNOWN_ERRORS.get(key) != row["error"]:
                    unexpected.append(f"{key} raised {row['error']}")
                continue
            if row["outcome"] != "converged":
                continue
            if not row["broken"]:
                if key in KNOWN_SHORTFALLS:
                    unexpected.append(f"{key} now meets the rule; remove it")
            elif key not in KNOWN_SHORTFALLS:
                unexpected.append(
                    f"{row['id']} {key}: log10 error {row['log10_error']:.2f}, "
                    f"error estimate {row['error_estimate']:.3g}"
                )
            else:
                measured = KNOWN_SHORTFALLS[key]
                if abs(row["log10_error"] - measured) > SHORTFALL_WINDOW:
                    unexpected.append(
                        f"{key} changed to {row['log10_error']:.2f} from "
                        f"{measured:.2f}; update the entry"
                    )
        self.assertEqual(unexpected, [])

    def test_auto_converges_on_smooth_half_line_and_whole_line(self) -> None:
        """``"auto"`` converges on the classes that must converge.

        References:
            [REF-PIESSENS-QUADPACK-1983]. No mathematical equation is evaluated.

        """
        unexpected: list[str] = []
        for row in self.rows:
            if row["method"] != "auto" or row["class"] not in AUTO_MUST_CONVERGE:
                continue
            converged = row["outcome"] == "converged"
            if not converged and row["key"] not in KNOWN_AUTO_NONCONVERGENCE:
                unexpected.append(f"{row['id']} {row['key']}: {row['outcome']}")
            elif converged and row["key"] in KNOWN_AUTO_NONCONVERGENCE:
                unexpected.append(f"{row['id']} now converges; remove it")
        self.assertEqual(unexpected, [])

    def test_a_corrupted_reference_is_rejected(self) -> None:
        """A reference moved by a known amount breaks the rule.

        This is the negative control of the comparison: if the rule accepted
        a wrong reference, a pass above would mean nothing. Every converged
        row with a non-zero reference is scored again against the reference
        multiplied by ``1 + 1e-5`` and against its negative. Where the rule
        resolves one part in a million of the reference, both must be
        rejected. When this test was written that was every one of the 143
        such rows; the floor of 120 keeps the control from becoming empty.

        References:
            No mathematical equation is evaluated.

        """
        references = {r["id"]: Fraction(r["reference"]) for r in load()["records"]}
        resolved = 0
        accepted: list[str] = []
        for row in self.rows:
            ref = references[row["id"]]
            if row["outcome"] != "converged" or row["broken"] or ref == 0:
                continue
            estimate = row["error_estimate"]
            if allowed_error(ref, estimate) >= abs(ref) / 10**6:
                continue
            resolved += 1
            value = Fraction(row["value"])
            for wrong in (ref * (1 + Fraction(1, 10**5)), -ref):
                if abs(value - wrong) <= allowed_error(wrong, estimate):
                    accepted.append(row["key"])
        self.assertEqual(accepted, [])
        self.assertGreaterEqual(resolved, 120)

    def test_known_entries_exist_in_the_data(self) -> None:
        """Every known entry names an existing (method, record) pair.

        References:
            No mathematical equation is evaluated.

        """
        keys = {row["key"] for row in self.rows}
        self.assertLessEqual(set(KNOWN_SHORTFALLS), keys)
        self.assertLessEqual(set(KNOWN_ERRORS), keys)
        self.assertLessEqual(KNOWN_AUTO_NONCONVERGENCE, keys)

    def test_every_row_is_measured_and_the_summary_is_finite(self) -> None:
        """Every (record, method) pair has an outcome and a finite error.

        References:
            No mathematical equation is evaluated.

        """
        self.assertEqual(len(self.rows), len(load()["records"]) * len(METHODS))
        for row in self.rows:
            self.assertIn(row["outcome"], ("converged", "unconverged", "raised"))
            if "log10_error" in row:
                self.assertFalse(math.isnan(row["log10_error"]))


if __name__ == "__main__":
    unittest.main()
