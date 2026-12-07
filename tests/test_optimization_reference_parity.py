"""Parity of the optimizers and the root finder with stored high-precision values.

``tests/data/optimization_oracles.json`` holds three kinds of record, computed
offline with mpmath (``tools/oracles/generate_optimization_oracles.py``, which
imports nothing from ``uncertis``):

* ``least_squares``: six nonlinear regressions with a non-zero residual (data
  are the exact model plus ``1e-3 sin(7 i + 1)``, stored as decimal text). The
  stored minimiser is that of the problem defined by the *doubles* the text
  denotes, with its residual sum of squares, the standard errors
  ``sqrt(diag(s^2 (J'J)^-1))`` and labelled starting points;
* ``minimize``: Rosenbrock, a quadratic of condition number 1e8, Beale and a
  six-dimensional convex function, with closed-form minimisers;
* ``root``: six scalar roots (closed forms or 40-digit values).

This module solves each record with ``least_squares`` (analytic Jacobian,
default tolerance), ``minimize_bfgs`` and ``minimize_lbfgs`` (analytic
gradient, default tolerances), ``minimize_nelder_mead`` (defaults) and
``brent_root`` (``tolerance = 1e-14``, an absolute bracket width, chosen so that
the root-scale requirement below is not limited by the default ``1e-12``), and
measures

    LRE = -log10(|x - r| / |r|),   capped at 15.95,

against the exact reference (``fractions.Fraction`` on the stored text; no
third-party library is needed).

The requirements in ``MINIMUM_LRE`` and the rules below are written before any
comparison was run and have not been changed since (the file entered in a
single commit, so the history cannot show that; it is a statement, not
evidence):

* least squares from a ``near`` start that reports convergence: every
  parameter at least ``LS_PARAMETER`` and every standard error at least
  ``LS_STD_ERROR``; a run that reports non-convergence is listed, not failed,
  except that the ``near`` starts of the first three problems must converge;
  from a ``far`` start that reports convergence, every parameter must reach at
  least ``LS_FAR_PARAMETER`` (convergence reported at a point whose gradient
  test fails is a failure);
* BFGS and L-BFGS that report convergence: the minimiser (relative
  Euclidean error) at least ``BFGS`` digits; Nelder-Mead: ``NELDER_MEAD``;
  a run that reports non-convergence is listed, not failed;
* Brent: the root at least ``ROOT`` digits whatever the flag says, and the flag
  must be set.

A record that falls short is not tuned away: it is listed in
``KNOWN_SHORTFALLS`` (keyed by method, problem and start, so that regenerating
the data cannot shift it) with the LRE values measured when it was found. The
test asserts that it still falls short, so an improvement is noticed and the
entry must be removed, and that every recorded LRE stays within half a digit.

References:
    [REF-NOCEDAL-WRIGHT-2006, Chapter 10], [REF-BRENT-1973, Chapter 4]. No new
    equation; each record names the problem whose solution it checks.

"""

from __future__ import annotations

import ast
import copy
import json
import math
import unittest
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any
from unittest import mock

from uncertis.numerics.optimize import (
    brent_root,
    gauss_newton_covariance,
    least_squares,
    minimize_bfgs,
    minimize_lbfgs,
    minimize_nelder_mead,
)

DATA = Path(__file__).parent / "data" / "optimization_oracles.json"
GENERATOR = (
    Path(__file__).parents[1] / "tools" / "oracles" / "generate_optimization_oracles.py"
)

LRE_CAP = 15.95

# Declared requirements (see the module docstring), written before any run.
LS_PARAMETER = 8.0
LS_STD_ERROR = 6.0
LS_FAR_PARAMETER = 4.0
MINIMUM_LRE: dict[str, float] = {"bfgs": 6.0, "lbfgs": 6.0, "nelder-mead": 3.0}
ROOT = 12.0
MUST_CONVERGE_NEAR = ("exp_decay", "two_exp", "rational")
MINIMUM_RECORDS = 15
SHORTFALL_WINDOW = 0.5
# Rows the negative control must judge (53 of 60 when it was written).
JUDGED_FLOOR = 45
ROOT_TOLERANCE = 1e-14

# Records that fall short, keyed by ``method/problem/start`` with the LRE values
# measured when found: ``(parameters, standard errors)`` for least squares and
# ``(minimiser,)`` for the rest (see the module docstring). A new entry means a
# regression or a newly found defect and needs a recorded cause.
KNOWN_SHORTFALLS: dict[str, tuple[float, ...]] = {}

# ``near`` least-squares starts of the first three problems that did not
# converge, and records on which the call raised (with the exception name).
KNOWN_NONCONVERGENCE: set[str] = set()
KNOWN_ERRORS: dict[str, str] = {}

Vector = list[float]


# --- models, written independently of the producer -------------------------


def _model_exp_decay(t: float, p: Vector) -> tuple[float, Vector]:
    """Return ``a exp(-b t)`` and its partials.

    References:
        No mathematical equation is evaluated.

    """
    e = math.exp(-p[1] * t)
    return p[0] * e, [e, -p[0] * t * e]


def _model_two_exp(t: float, p: Vector) -> tuple[float, Vector]:
    """Return ``a1 exp(-b1 t) + a2 exp(-b2 t)`` and its partials.

    References:
        No mathematical equation is evaluated.

    """
    e1 = math.exp(-p[1] * t)
    e2 = math.exp(-p[3] * t)
    return p[0] * e1 + p[2] * e2, [e1, -p[0] * t * e1, e2, -p[2] * t * e2]


def _model_rational(t: float, p: Vector) -> tuple[float, Vector]:
    """Return ``(p1 + p2 t)/(1 + q1 t + q2 t^2)`` and its partials.

    References:
        No mathematical equation is evaluated.

    """
    den = 1.0 + p[2] * t + p[3] * t * t
    num = p[0] + p[1] * t
    value = num / den
    return value, [
        1.0 / den,
        t / den,
        -num * t / (den * den),
        -num * t * t / (den * den),
    ]


def _model_logistic(t: float, p: Vector) -> tuple[float, Vector]:
    """Return ``L / (1 + exp(-k (t - t0)))`` and its partials.

    References:
        No mathematical equation is evaluated.

    """
    u = math.exp(-p[1] * (t - p[2]))
    d = 1.0 + u
    return p[0] / d, [
        1.0 / d,
        p[0] * u * (t - p[2]) / (d * d),
        -p[0] * u * p[1] / (d * d),
    ]


def _model_gaussian(t: float, p: Vector) -> tuple[float, Vector]:
    """Return ``a exp(-(t - m)^2 / (2 s^2))`` and its partials.

    References:
        No mathematical equation is evaluated.

    """
    d = t - p[1]
    e = math.exp(-0.5 * d * d / (p[2] * p[2]))
    return p[0] * e, [
        e,
        p[0] * e * d / (p[2] * p[2]),
        p[0] * e * d * d / (p[2] ** 3),
    ]


def _model_power(t: float, p: Vector) -> tuple[float, Vector]:
    """Return ``a t^b`` and its partials.

    References:
        No mathematical equation is evaluated.

    """
    q = t ** p[1]
    return p[0] * q, [q, p[0] * q * math.log(t)]


MODELS: dict[str, Callable[[float, Vector], tuple[float, Vector]]] = {
    "exp_decay": _model_exp_decay,
    "two_exp": _model_two_exp,
    "rational": _model_rational,
    "logistic": _model_logistic,
    "gaussian": _model_gaussian,
    "power": _model_power,
}


# --- smooth problems: value and gradient ------------------------------------


def _rosenbrock(
    data: dict[str, Any],
) -> tuple[Callable[..., float], Callable[..., Vector]]:
    """Return the Rosenbrock objective and gradient.

    References:
        No mathematical equation is evaluated.

    """

    def f(x: Vector) -> float:
        """Return ``100 (y - x^2)^2 + (1 - x)^2``.

        References:
            No mathematical equation is evaluated.

        """
        return 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2

    def g(x: Vector) -> Vector:
        """Return the gradient of ``f``.

        References:
            No mathematical equation is evaluated.

        """
        return [
            -400.0 * x[0] * (x[1] - x[0] ** 2) - 2.0 * (1.0 - x[0]),
            200.0 * (x[1] - x[0] ** 2),
        ]

    return f, g


def _quadratic(
    data: dict[str, Any],
) -> tuple[Callable[..., float], Callable[..., Vector]]:
    """Return ``x'Ax/2 - b'x`` and its gradient from the stored entries.

    References:
        No mathematical equation is evaluated.

    """
    a = [[float(v) for v in row] for row in data["A"]]
    b = [float(v) for v in data["b"]]

    def f(x: Vector) -> float:
        """Return ``x'Ax/2 - b'x``.

        References:
            No mathematical equation is evaluated.

        """
        ax = [a[i][0] * x[0] + a[i][1] * x[1] for i in range(2)]
        return 0.5 * (x[0] * ax[0] + x[1] * ax[1]) - (b[0] * x[0] + b[1] * x[1])

    def g(x: Vector) -> Vector:
        """Return ``A x - b``.

        References:
            No mathematical equation is evaluated.

        """
        return [a[i][0] * x[0] + a[i][1] * x[1] - b[i] for i in range(2)]

    return f, g


def _beale(data: dict[str, Any]) -> tuple[Callable[..., float], Callable[..., Vector]]:
    """Return Beale's objective and gradient.

    References:
        No mathematical equation is evaluated.

    """
    c = (1.5, 2.25, 2.625)

    def f(x: Vector) -> float:
        """Return ``sum_k (c_k - x + x y^k)^2``.

        References:
            No mathematical equation is evaluated.

        """
        return sum((c[k - 1] - x[0] + x[0] * x[1] ** k) ** 2 for k in (1, 2, 3))

    def g(x: Vector) -> Vector:
        """Return the gradient of ``f``.

        References:
            No mathematical equation is evaluated.

        """
        r = [c[k - 1] - x[0] + x[0] * x[1] ** k for k in (1, 2, 3)]
        return [
            sum(2.0 * r[k - 1] * (x[1] ** k - 1.0) for k in (1, 2, 3)),
            sum(2.0 * r[k - 1] * x[0] * k * x[1] ** (k - 1) for k in (1, 2, 3)),
        ]

    return f, g


def _convex_6d(
    data: dict[str, Any],
) -> tuple[Callable[..., float], Callable[..., Vector]]:
    """Return the six-dimensional convex objective and gradient.

    References:
        No mathematical equation is evaluated.

    """
    m = [float(v) for v in data["m"]]
    w = [float(v) for v in data["w"]]

    def f(x: Vector) -> float:
        """Return ``sum w_i (e^u_i - u_i - 1) + (sum u_i)^2 / 2``, ``u = x - m``.

        References:
            No mathematical equation is evaluated.

        """
        u = [x[i] - m[i] for i in range(6)]
        return sum(w[i] * (math.exp(u[i]) - u[i] - 1.0) for i in range(6)) + (
            0.5 * sum(u) ** 2
        )

    def g(x: Vector) -> Vector:
        """Return the gradient of ``f``.

        References:
            No mathematical equation is evaluated.

        """
        u = [x[i] - m[i] for i in range(6)]
        total = sum(u)
        return [w[i] * (math.exp(u[i]) - 1.0) + total for i in range(6)]

    return f, g


SMOOTH: dict[
    str, Callable[[dict[str, Any]], tuple[Callable[..., float], Callable[..., Vector]]]
] = {
    "rosenbrock": _rosenbrock,
    "quadratic_cond_1e8": _quadratic,
    "beale": _beale,
    "convex_6d": _convex_6d,
}


def _root_function(record: dict[str, Any]) -> Callable[[float], float]:
    """Return the float function of a root record.

    References:
        No mathematical equation is evaluated.

    """
    c = {k: float(v) for k, v in record["constants"].items()}
    name = record["problem"]
    table: dict[str, Callable[[float], float]] = {
        "cos_fixed_point": lambda x: math.cos(x) - x,
        "cubic": lambda x: x * x * x - 2.0 * x - 5.0,
        "exp_shift": lambda x: math.exp(x) - c.get("c", 0.0),
        "lambert_one": lambda x: x * math.exp(x) - 1.0,
        "sqrt_scale": lambda x: x * x - c.get("c", 0.0),
        "exp_scale": lambda x: math.exp(x / c.get("s", 1.0)) - 3.0,
    }
    return table[name]


def load() -> dict[str, Any]:
    """Read the stored oracle file.

    Returns:
        The parsed JSON document with ``meta`` and ``records``.

    References:
        No mathematical equation is evaluated.

    """
    return json.loads(DATA.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def lre(value: float, ref: Fraction) -> float:
    """Return the log relative error of ``value`` against the exact ``ref``.

    References:
        No mathematical equation is evaluated.

    """
    if math.isnan(value) or math.isinf(value):
        return 0.0
    error = abs(Fraction(value) - ref)
    if error == 0:
        return LRE_CAP
    ratio = error / abs(ref)
    digits = math.log10(ratio.denominator) - math.log10(ratio.numerator)
    return max(0.0, min(LRE_CAP, digits))


def lre_vector(values: list[float], refs: list[Fraction]) -> float:
    """Return the LRE of the Euclidean norm of the error over that of ``refs``.

    References:
        No mathematical equation is evaluated.

    """
    if any(math.isnan(v) or math.isinf(v) for v in values):
        return 0.0
    error2 = sum((Fraction(v) - r) ** 2 for v, r in zip(values, refs, strict=True))
    if error2 == 0:
        return LRE_CAP
    ratio = error2 / sum(r * r for r in refs)
    digits = 0.5 * (math.log10(ratio.denominator) - math.log10(ratio.numerator))
    return max(0.0, min(LRE_CAP, digits))


def _row(key: str, kind: str, method: str, problem: str, start: str) -> dict[str, Any]:
    """Return the skeleton of a measured row.

    References:
        No mathematical equation is evaluated.

    """
    return {
        "key": key,
        "kind": kind,
        "method": method,
        "problem": problem,
        "start": start,
    }


def measure_least_squares(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Fit one regression from each stored start.

    References:
        No mathematical equation is evaluated.

    """
    model = MODELS[record["problem"]]
    ts = [float(t) for t in record["t"]]
    ys = [float(y) for y in record["y"]]
    refs = [Fraction(v) for v in record["parameters"]]
    errors = [Fraction(v) for v in record["std_errors"]]

    def residual(p: Vector) -> Vector:
        """Return ``model - data`` at the stored abscissas.

        References:
            No mathematical equation is evaluated.

        """
        return [model(t, list(p))[0] - y for t, y in zip(ts, ys, strict=True)]

    def jacobian(p: Vector) -> list[Vector]:
        """Return the analytic Jacobian, one row per observation.

        References:
            No mathematical equation is evaluated.

        """
        return [model(t, list(p))[1] for t in ts]

    rows = []
    for index, start in enumerate(record["starts"]):
        key = f"least_squares/{record['problem']}/{start['class']}{index}"
        row = _row(
            key, "least_squares", "least_squares", record["problem"], start["class"]
        )
        try:
            result = least_squares(
                residual, [float(v) for v in start["x0"]], jacobian=jacobian
            )
            covariance = gauss_newton_covariance(result) if result.converged else None
        except (ValueError, ArithmeticError, TypeError) as error:
            row["outcome"] = "raised"
            row["error"] = type(error).__name__
            rows.append(row)
            continue
        row["outcome"] = "converged" if result.converged else "unconverged"
        row["lre"] = (
            min(lre(v, r) for v, r in zip(result.x, refs, strict=True)),
            min(lre(math.sqrt(covariance[k][k]), errors[k]) for k in range(len(refs)))
            if covariance is not None
            else math.nan,
        )
        rows.append(row)
    return rows


def measure_minimize(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Minimise one smooth problem with three methods from each stored start.

    References:
        No mathematical equation is evaluated.

    """
    f, g = SMOOTH[record["problem"]](record["data"])
    refs = [Fraction(v) for v in record["minimiser"]]
    runners: dict[str, Callable[[Vector], Any]] = {
        "bfgs": lambda x0: minimize_bfgs(f, x0, gradient=g),
        "lbfgs": lambda x0: minimize_lbfgs(f, g, x0),
        "nelder-mead": lambda x0: minimize_nelder_mead(f, x0),
    }
    rows = []
    for method, run in runners.items():
        for index, start in enumerate(record["starts"]):
            key = f"{method}/{record['problem']}/{start['class']}{index}"
            row = _row(key, "minimize", method, record["problem"], start["class"])
            try:
                result = run([float(v) for v in start["x0"]])
            except (ValueError, ArithmeticError, TypeError) as error:
                row["outcome"] = "raised"
                row["error"] = type(error).__name__
                rows.append(row)
                continue
            row["outcome"] = "converged" if result.converged else "unconverged"
            row["lre"] = (lre_vector(list(result.x), refs),)
            rows.append(row)
    return rows


def measure_root(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Find one root by Brent's method.

    References:
        No mathematical equation is evaluated.

    """
    key = f"brent/{record['problem']}/bracket"
    row = _row(key, "root", "brent", record["problem"], "bracket")
    try:
        result = brent_root(
            _root_function(record),
            float(record["lower"]),
            float(record["upper"]),
            tolerance=ROOT_TOLERANCE,
        )
    except (ValueError, ArithmeticError, TypeError) as error:
        row["outcome"] = "raised"
        row["error"] = type(error).__name__
        return [row]
    row["outcome"] = "converged" if result.converged else "unconverged"
    row["lre"] = (lre(result.root, Fraction(record["root"])),)
    return [row]


def measure_all() -> list[dict[str, Any]]:
    """Solve every record and return the measured rows.

    References:
        No mathematical equation is evaluated.

    """
    rows: list[dict[str, Any]] = []
    for record in load()["records"]:
        if record["kind"] == "least_squares":
            rows += measure_least_squares(record)
        elif record["kind"] == "minimize":
            rows += measure_minimize(record)
        else:
            rows += measure_root(record)
    return rows


def requirement(row: dict[str, Any]) -> tuple[float, ...]:
    """Return the declared minimum LRE tuple of a row (matching ``row["lre"]``).

    References:
        No mathematical equation is evaluated.

    """
    if row["kind"] == "least_squares":
        if row["start"] == "near":
            return (LS_PARAMETER, LS_STD_ERROR)
        return (LS_FAR_PARAMETER, -math.inf)
    if row["kind"] == "root":
        return (ROOT,)
    return (MINIMUM_LRE[row["method"]],)


def falls_short(row: dict[str, Any]) -> bool:
    """Return whether a row that must meet a requirement does not.

    A least-squares or minimiser row is judged only if it reports convergence;
    a root row is judged whatever the flag says.

    References:
        No mathematical equation is evaluated.

    """
    if row["outcome"] == "raised":
        return False
    if row["kind"] != "root" and row["outcome"] != "converged":
        return False
    need = requirement(row)
    return any(
        minimum != -math.inf and not value >= minimum
        for value, minimum in zip(row["lre"], need, strict=True)
    )


class OptimizationReferenceParityTests(unittest.TestCase):
    """Compare the optimizers with the stored high-precision references.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. No mathematical equation is
        evaluated.

    """

    rows: list[dict[str, Any]]

    @classmethod
    def setUpClass(cls) -> None:
        """Solve all records once.

        References:
            No mathematical equation is evaluated.

        """
        cls.rows = measure_all()

    def test_data_file_is_well_formed(self) -> None:
        """Ids are unique, the meta block matches and the generator is standalone.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. No mathematical equation is
            evaluated.

        """
        document = load()
        meta = document["meta"]
        records = document["records"]
        self.assertEqual(meta["record_count"], len(records))
        self.assertGreaterEqual(len(records), MINIMUM_RECORDS)
        self.assertEqual(len({r["id"] for r in records}), len(records))
        self.assertGreaterEqual(meta["primary_digits"], 50)
        self.assertGreaterEqual(meta["min_agreement_digits"], 40)
        counts: dict[str, int] = {}
        for record in records:
            counts[record["kind"]] = counts.get(record["kind"], 0) + 1
            self.assertGreaterEqual(record["agree_digits"], 40, record["id"])
            if record["kind"] == "least_squares":
                self.assertLessEqual(record["gradient_norm_log10"], -45, record["id"])
                self.assertGreater(record["n"], record["p"])
                self.assertEqual(len(record["t"]), record["n"])
                self.assertEqual(len(record["y"]), record["n"])
                self.assertEqual(len(record["parameters"]), record["p"])
                self.assertEqual(len(record["std_errors"]), record["p"])
                self.assertGreater(Fraction(record["rss"]), 0)
                classes = {s["class"] for s in record["starts"]}
                self.assertEqual(classes, {"near", "far"})
            self.assertIn(record["kind"], ("least_squares", "minimize", "root"))
        self.assertEqual(counts, meta["kind_counts"])
        self.assertGreaterEqual(counts["least_squares"], 6)
        self.assertGreaterEqual(counts["minimize"], 4)
        self.assertGreaterEqual(counts["root"], 4)
        tree = ast.parse(GENERATOR.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("uncertis", imported)

    def test_least_squares_data_are_the_stored_text(self) -> None:
        """The stored minimiser is a stationary point of the stored doubles.

        The gradient ``J'r`` of the sum of squares at the stored parameters,
        evaluated in double arithmetic on the float data, is small compared
        with the size of its terms. This does not use the library.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. First-order condition.

        """
        for record in load()["records"]:
            if record["kind"] != "least_squares":
                continue
            model = MODELS[record["problem"]]
            theta = [float(v) for v in record["parameters"]]
            terms = [0.0] * record["p"]
            total = [0.0] * record["p"]
            for t, y in zip(record["t"], record["y"], strict=True):
                value, partials = model(float(t), theta)
                r = value - float(y)
                for k in range(record["p"]):
                    total[k] += r * partials[k]
                    terms[k] += abs(r * partials[k])
            for k in range(record["p"]):
                self.assertLess(abs(total[k]), 1e-9 * terms[k], record["problem"])

    def test_meets_declared_minimum_or_is_a_known_shortfall(self) -> None:
        """Every row meets its requirement, or is a known shortfall.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. No mathematical equation is
            evaluated.

        """
        unexpected: list[str] = []
        for row in self.rows:
            key = row["key"]
            if row["outcome"] == "raised":
                if KNOWN_ERRORS.get(key) != row["error"]:
                    unexpected.append(f"{key} raised {row['error']}")
                continue
            if row["kind"] == "root" and row["outcome"] != "converged":
                unexpected.append(f"{key} did not report convergence")
            if not falls_short(row):
                if key in KNOWN_SHORTFALLS:
                    unexpected.append(f"{key} now meets its requirement; remove it")
                continue
            if key not in KNOWN_SHORTFALLS:
                unexpected.append(
                    f"{key}: LRE {tuple(round(v, 2) for v in row['lre'])} "
                    f"< {requirement(row)}"
                )
                continue
            recorded = KNOWN_SHORTFALLS[key]
            for value, old in zip(row["lre"], recorded, strict=True):
                if not (
                    abs(value - old) <= SHORTFALL_WINDOW
                    or (math.isnan(value) and math.isnan(old))
                ):
                    unexpected.append(
                        f"{key} changed to {tuple(round(v, 2) for v in row['lre'])} "
                        f"from {recorded}; update the entry"
                    )
                    break
        self.assertEqual(unexpected, [])

    def test_near_starts_of_the_first_three_problems_converge(self) -> None:
        """Least squares converges from the near starts of three easy problems.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. No mathematical equation is
            evaluated.

        """
        unexpected: list[str] = []
        for row in self.rows:
            if (
                row["kind"] != "least_squares"
                or row["start"] != "near"
                or row["problem"] not in MUST_CONVERGE_NEAR
            ):
                continue
            converged = row["outcome"] == "converged"
            if (
                row["outcome"] == "unconverged"
                and row["key"] not in KNOWN_NONCONVERGENCE
            ):
                unexpected.append(f"{row['key']} did not converge")
            elif converged and row["key"] in KNOWN_NONCONVERGENCE:
                unexpected.append(f"{row['key']} now converges; remove it")
        self.assertEqual(unexpected, [])

    def test_corrupted_references_are_rejected(self) -> None:
        """Every judged row falls short when the references are moved by 1 %.

        This is the negative control of the comparison: the same solves are
        scored against a copy of the data in which every stored minimiser,
        parameter, standard error and root is multiplied by ``1.01``. The
        loosest requirement is three digits, so no row that is judged may
        pass. A row is judged when it has a finite requirement and reports
        convergence (a root row is always judged). When this test was
        written 53 of the 60 rows were judged.

        References:
            No mathematical equation is evaluated.

        """
        document = copy.deepcopy(load())
        factor = Fraction(101, 100)
        for record in document["records"]:
            for name in ("parameters", "std_errors", "minimiser"):
                if name in record:
                    record[name] = [str(Fraction(v) * factor) for v in record[name]]
            if "root" in record:
                record["root"] = str(Fraction(record["root"]) * factor)
        with mock.patch(f"{__name__}.load", return_value=document):
            rows = measure_all()
        self.assertEqual(
            [r["outcome"] for r in rows], [r["outcome"] for r in self.rows]
        )
        judged = 0
        passed: list[str] = []
        for row in rows:
            if row["outcome"] == "raised":
                continue
            if row["kind"] != "root" and row["outcome"] != "converged":
                continue
            judged += 1
            if not falls_short(row):
                passed.append(row["key"])
        self.assertEqual(passed, [])
        self.assertGreaterEqual(judged, JUDGED_FLOOR)

    def test_known_entries_exist_in_the_data(self) -> None:
        """Every known entry names an existing row.

        References:
            No mathematical equation is evaluated.

        """
        keys = {row["key"] for row in self.rows}
        self.assertLessEqual(set(KNOWN_SHORTFALLS), keys)
        self.assertLessEqual(set(KNOWN_ERRORS), keys)
        self.assertLessEqual(KNOWN_NONCONVERGENCE, keys)

    def test_measured_summary_is_finite(self) -> None:
        """Every LRE is at most 15.95 and no row is missing.

        References:
            No mathematical equation is evaluated.

        """
        starts = sum(len(r.get("starts", [])) for r in load()["records"])
        records = load()["records"]
        expected = sum(
            len(r["starts"]) * (3 if r["kind"] == "minimize" else 1)
            for r in records
            if r["kind"] != "root"
        ) + sum(1 for r in records if r["kind"] == "root")
        self.assertGreater(starts, 0)
        self.assertEqual(len(self.rows), expected)
        for row in self.rows:
            for value in row.get("lre", ()):
                self.assertTrue(math.isnan(value) or value <= LRE_CAP)


if __name__ == "__main__":
    unittest.main()
