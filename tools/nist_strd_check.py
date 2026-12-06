"""Check uncertis against the NIST Statistical Reference Datasets.

The certified data files are public (https://www.itl.nist.gov/div898/strd/)
and are not stored in this repository. Point the tool at a directory that
holds the ``.dat`` files (searched recursively, matched by file name):

    python tools/nist_strd_check.py <data dir> [--json results.json]

Each case gets one of the programme's statuses (ADR-0478):

- ``PASS``: at least the acceptance digits in every certified quantity.
- ``FAIL``: fewer digits, with a kind. For nonlinear regression the kind is
  ``declared`` (the solver reported non-convergence) or ``silent`` (it
  reported convergence). The other routines have no convergence flag; their
  kind is ``accuracy``, or ``declared`` when ``one_way_anova`` warned that
  the result depends on the rounding of the input. ``crash`` means an
  unexpected exception.
- ``NOT_RUN``: the data file is missing.

Correct digits are the log relative error ``-log10(|a - c| / |c|)``, capped at
15 (``-log10 |a|`` when the certified value is zero). The acceptance levels
are 6 digits for linear regression, ANOVA and univariate statistics and 4 for
nonlinear regression, as in the reference datasets' usual scoring. The
nonlinear models are typed from the files' model lines. With ``sympy``
installed their Jacobians are symbolic derivatives, which do not depend on the
library; without it, or with ``--difference``, ``least_squares`` uses its own
central differences and the report says so. ``--start-scale`` then passes the
magnitude of each starting value as ``typical_scale``.

This is a regression check against public reference values, not a
certification.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import sys
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.numerics.optimize import (  # noqa: E402
    gauss_newton_covariance,
    least_squares,
)
from uncertis.stats.descriptive import mean, standard_deviation  # noqa: E402
from uncertis.stats.inference import (  # noqa: E402
    InputRoundingWarning,
    fit_linear_model,
    one_way_anova,
)
from uncertis.stats.timeseries import acf  # noqa: E402

CAP = 15.0
ACCEPT = {"linear": 6.0, "nonlinear": 4.0, "anova": 6.0, "univariate": 6.0}

# Nonlinear models, typed from the model lines of the data files.
NONLINEAR_MODELS = {
    "Misra1a": "b1*(1-exp(-b2*x))",
    "Chwirut2": "exp(-b1*x)/(b2+b3*x)",
    "Chwirut1": "exp(-b1*x)/(b2+b3*x)",
    "Lanczos3": "b1*exp(-b2*x) + b3*exp(-b4*x) + b5*exp(-b6*x)",
    "Gauss1": "b1*exp(-b2*x) + b3*exp(-(x-b4)**2/b5**2) + b6*exp(-(x-b7)**2/b8**2)",
    "Gauss2": "b1*exp(-b2*x) + b3*exp(-(x-b4)**2/b5**2) + b6*exp(-(x-b7)**2/b8**2)",
    "DanWood": "b1*x**b2",
    "Misra1b": "b1*(1-(1+b2*x/2)**(-2))",
    "Kirby2": "(b1 + b2*x + b3*x**2)/(1 + b4*x + b5*x**2)",
    "Hahn1": "(b1+b2*x+b3*x**2+b4*x**3)/(1+b5*x+b6*x**2+b7*x**3)",
    "Nelson": "b1 - b2*x1*exp(-b3*x2)",
    "MGH17": "b1 + b2*exp(-x*b4) + b3*exp(-x*b5)",
    "Lanczos1": "b1*exp(-b2*x) + b3*exp(-b4*x) + b5*exp(-b6*x)",
    "Lanczos2": "b1*exp(-b2*x) + b3*exp(-b4*x) + b5*exp(-b6*x)",
    "Gauss3": "b1*exp(-b2*x) + b3*exp(-(x-b4)**2/b5**2) + b6*exp(-(x-b7)**2/b8**2)",
    "Misra1c": "b1*(1-(1+2*b2*x)**(-1/2))",
    "Misra1d": "b1*b2*x*((1+b2*x)**(-1))",
    "Roszman1": "b1 - b2*x - atan(b3/(x-b4))/pi",
    "ENSO": (
        "b1 + b2*cos(2*pi*x/12) + b3*sin(2*pi*x/12) + b5*cos(2*pi*x/b4)"
        " + b6*sin(2*pi*x/b4) + b8*cos(2*pi*x/b7) + b9*sin(2*pi*x/b7)"
    ),
    "MGH09": "b1*(x**2+x*b2)/(x**2+x*b3+b4)",
    "Thurber": "(b1+b2*x+b3*x**2+b4*x**3)/(1+b5*x+b6*x**2+b7*x**3)",
    "BoxBOD": "b1*(1-exp(-b2*x))",
    "Rat42": "b1/(1+exp(b2-b3*x))",
    "MGH10": "b1*exp(b2/(x+b3))",
    "Eckerle4": "(b1/b2)*exp(-(x-b3)**2/(2*b2**2))",
    "Rat43": "b1/((1+exp(b2-b3*x))**(1/b4))",
    "Bennett5": "b1*(b2+x)**(-1/b3)",
}

# Design rows of the linear problems: predictors as given in the files.
LINEAR_DESIGNS: dict[str, Callable[[Sequence[float]], list[float]]] = {
    "Norris": lambda x: [1.0, x[0]],
    "Pontius": lambda x: [1.0, x[0], x[0] ** 2],
    "NoInt1": lambda x: [x[0]],
    "NoInt2": lambda x: [x[0]],
    "Filip": lambda x: [x[0] ** k for k in range(11)],
    "Longley": lambda x: [1.0, *x],
    **{f"Wampler{k}": (lambda x: [x[0] ** p for p in range(6)]) for k in range(1, 6)},
}
LINEAR_WIDTH = {"Longley": 7}

ANOVA_SETS = ["SiRstv", *[f"SmLs0{k}" for k in range(1, 10)], "AtmWtAg"]
UNIVARIATE_SETS = [
    "PiDigits",
    "Lottery",
    "Lew",
    "Mavro",
    "Michelso",
    "NumAcc1",
    "NumAcc2",
    "NumAcc3",
    "NumAcc4",
]
NUMBER = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


@dataclass
class Case:
    """One checked case and its outcome."""

    section: str
    case: str
    status: str
    kind: str = ""
    digits: float | None = None
    details: dict[str, object] = field(default_factory=dict)


def digits(computed: float, certified: float) -> float:
    """Return the log relative error of ``computed``, capped at 15."""
    if computed == certified:
        return CAP
    if not math.isfinite(computed):
        return 0.0
    if certified == 0.0:
        error = abs(computed)
    else:
        error = abs(computed - certified) / abs(certified)
    return max(0.0, min(CAP, -math.log10(error)))


def data_rows(lines: Sequence[str], width: int) -> list[list[str]]:
    """Return the numeric rows of the given width after the last ``Data:`` line."""
    begin = [i for i, line in enumerate(lines) if line.strip().startswith("Data:")]
    rows = []
    for line in lines[begin[-1] + 1 :]:
        parts = line.split()
        if len(parts) == width and all(NUMBER.fullmatch(p) for p in parts):
            rows.append(parts)
    return rows


def find_files(root: Path) -> dict[str, Path]:
    """Map data-set names to ``.dat`` files under ``root``."""
    return {path.stem: path for path in sorted(root.rglob("*.dat"))}


def check_linear(name: str, path: Path) -> Case:
    """Fit a linear problem and compare coefficients, errors, sd and R^2."""
    lines = path.read_text().splitlines()
    stop = [i for i, line in enumerate(lines) if line.strip().startswith("Data:")][-1]
    coefficients, errors, sd, r2 = [], [], None, None
    for i, line in enumerate(lines[:stop]):
        match = re.match(r"^\s*B(\d+)\s+(\S+)\s+(\S+)\s*$", line)
        if match:
            coefficients.append(float(match.group(2)))
            errors.append(float(match.group(3)))
        match = re.match(r"^\s*Standard Deviation\s+(\S+)\s*$", line)
        if match and "Residual" in lines[i - 1]:
            sd = float(match.group(1))
        match = re.match(r"^\s*R-Squared\s+(\S+)\s*$", line)
        if match:
            r2 = float(match.group(1))
    rows = [[float(v) for v in r] for r in data_rows(lines, LINEAR_WIDTH.get(name, 2))]
    design = LINEAR_DESIGNS[name]
    try:
        fit = fit_linear_model([design(r[1:]) for r in rows], [r[0] for r in rows])
    except Exception as error:  # noqa: BLE001 - reported as a crash
        return Case("linear", name, "FAIL", "crash", None, {"error": repr(error)})
    found = {
        "coefficients": min(map(digits, fit.coefficients, coefficients)),
        "standard_errors": min(map(digits, fit.standard_errors, errors)),
        "residual_sd": digits(fit.residual_standard_error, sd),
        "r_squared": digits(fit.r_squared, r2),
    }
    worst = min(found.values())
    status = "PASS" if worst >= ACCEPT["linear"] else "FAIL"
    return Case(
        "linear", name, status, "" if status == "PASS" else "accuracy", worst, found
    )


def check_anova(name: str, path: Path, exact: bool) -> Case:
    """Run one-way ANOVA on float or Decimal input."""
    lines = path.read_text().splitlines()
    between = within = statistic = None
    for line in lines:
        match = re.match(r"^Between \S+\s+\d+\s+(\S+)\s+\S+\s+(\S+)\s*$", line.strip())
        if match:
            between, statistic = float(match.group(1)), float(match.group(2))
        match = re.match(r"^Within \S+\s+\d+\s+(\S+)\s+\S+\s*$", line.strip())
        if match:
            within = float(match.group(1))
    groups: dict[str, list[object]] = {}
    convert = Decimal if exact else float
    for label, value in data_rows(lines, 2):
        groups.setdefault(label, []).append(convert(value))
    case = f"{name} ({'Decimal' if exact else 'float'})"
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = one_way_anova(*groups.values())
    except Exception as error:  # noqa: BLE001 - reported as a crash
        return Case("anova", case, "FAIL", "crash", None, {"error": repr(error)})
    found: dict[str, object] = {
        "ss_between": digits(result.ss_between, between),
        "ss_within": digits(result.ss_within, within),
        "F": digits(result.statistic, statistic),
    }
    worst = min(v for v in found.values() if isinstance(v, float))
    warned = [str(w.message) for w in caught if w.category is InputRoundingWarning]
    if warned:
        found["warning"] = warned[0]
    status = "PASS" if worst >= ACCEPT["anova"] else "FAIL"
    kind = "" if status == "PASS" else ("declared" if warned else "accuracy")
    return Case("anova", case, status, kind, worst, found)


def check_univariate(name: str, path: Path) -> Case:
    """Compare the mean, standard deviation and lag-1 autocorrelation."""
    lines = path.read_text().splitlines()
    certified: dict[str, float] = {}
    patterns = {
        "mean": r"ybar:\s*(\S+)",
        "sd": r"\bs:\s*(\S+)",
        "r1": r"r\(1\):\s*(\S+)",
    }
    for line in lines:
        for key, pattern in patterns.items():
            match = re.search(pattern, line)
            if match and key not in certified:
                certified[key] = float(match.group(1))
    values = [float(r[0]) for r in data_rows(lines, 1)]
    try:
        found = {
            "mean": digits(mean(values), certified["mean"]),
            "sd": digits(standard_deviation(values, ddof=1), certified["sd"]),
            "r1": digits(acf(values, max_lag=1)[1], certified["r1"]),
        }
    except Exception as error:  # noqa: BLE001 - reported as a crash
        return Case("univariate", name, "FAIL", "crash", None, {"error": repr(error)})
    worst = min(found.values())
    status = "PASS" if worst >= ACCEPT["univariate"] else "FAIL"
    return Case(
        "univariate", name, status, "" if status == "PASS" else "accuracy", worst, found
    )


def _symbolic(text: str, parameters: int, nelson: bool):  # noqa: ANN202
    """Return the model and its Jacobian rows from sympy, or ``None``."""
    try:
        import sympy as sp
    except ImportError:
        return None
    bs = sp.symbols(" ".join(f"b{i + 1}" for i in range(parameters)))
    xs = sp.symbols("x1 x2") if nelson else (sp.Symbol("x"),)
    names = {f"b{i + 1}": bs[i] for i in range(parameters)}
    names.update({str(s): s for s in xs})
    expression = sp.sympify(text, locals=names)
    model = sp.lambdify((bs, xs), expression, "math")
    gradient = sp.lambdify((bs, xs), [sp.diff(expression, b) for b in bs], "math")
    return model, gradient


def _plain_model(text: str):  # noqa: ANN202
    """Return the model as a Python function without sympy."""
    code = compile(text, "<model>", "eval")
    scope = {k: getattr(math, k) for k in ("exp", "cos", "sin", "atan", "pi")}

    def model(b: Sequence[float], xs: Sequence[float]) -> float:
        local = {f"b{i + 1}": v for i, v in enumerate(b)}
        if len(xs) == 2:
            local.update(x1=xs[0], x2=xs[1])
        else:
            local["x"] = xs[0]
        return eval(code, scope, local)  # noqa: S307 - fixed table above

    return model


def check_nonlinear(
    name: str,
    path: Path,
    *,
    tolerance: float,
    max_iterations: int,
    difference: bool,
    start_scale: bool = False,
) -> list[Case]:
    """Solve a nonlinear problem from both starting values.

    With ``start_scale`` the central differences take the magnitude of each
    starting value as the parameter's typical scale.
    """
    lines = path.read_text().splitlines()
    starts, certified, errors = [], [], []
    for line in lines:
        match = re.match(r"^\s*b(\d+)\s*=\s*(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$", line)
        if match:
            starts.append((float(match.group(2)), float(match.group(3))))
            certified.append(float(match.group(4)))
            errors.append(float(match.group(5)))
    nelson = name == "Nelson"
    rows = [[float(v) for v in r] for r in data_rows(lines, 3 if nelson else 2)]
    if nelson:
        data = [((x1, x2), math.log(y)) for y, x1, x2 in rows]
    else:
        data = [((x,), y) for y, x in rows]
    text = NONLINEAR_MODELS[name]
    symbolic = None if difference else _symbolic(text, len(certified), nelson)
    model = symbolic[0] if symbolic else _plain_model(text)
    jacobian_source = "symbolic" if symbolic else "central differences"

    def residual(b: Sequence[float]) -> list[float]:
        return [y - model(b, xs) for xs, y in data]

    jacobian = None
    if symbolic:
        gradient = symbolic[1]

        def jacobian(b: Sequence[float]) -> list[list[float]]:
            return [[-g for g in gradient(b, xs)] for xs, _ in data]

    cases = []
    for k in (0, 1):
        case = f"{name} start {k + 1}"
        details: dict[str, object] = {"jacobian": jacobian_source}
        start = [s[k] for s in starts]
        scale = None
        if start_scale and jacobian is None:
            scale = [abs(value) for value in start]
            details["jacobian"] = "central differences, typical_scale=|start|"
        try:
            result = least_squares(
                residual,
                start,
                jacobian=jacobian,
                tolerance=tolerance,
                max_iterations=max_iterations,
                typical_scale=scale,
            )
        except Exception as error:  # noqa: BLE001 - reported as a crash
            details["error"] = repr(error)
            cases.append(Case("nonlinear", case, "FAIL", "crash", None, details))
            continue
        worst = min(map(digits, result.x, certified))
        details.update(message=result.message, iterations=result.iterations)
        if not result.converged:
            status, kind = "FAIL", "declared"
        elif worst >= ACCEPT["nonlinear"]:
            status, kind = "PASS", ""
            covariance = gauss_newton_covariance(result)
            details["standard_errors"] = min(
                digits(math.sqrt(covariance[i][i]), e) for i, e in enumerate(errors)
            )
        else:
            status, kind = "FAIL", "silent"
        cases.append(Case("nonlinear", case, status, kind, worst, details))
    return cases


def run(
    root: Path,
    *,
    tolerance: float,
    max_iterations: int,
    difference: bool,
    start_scale: bool = False,
) -> list[Case]:
    """Check every known data set found under ``root``."""
    files = find_files(root)
    cases: list[Case] = []

    def missing(section: str, name: str) -> Case:
        return Case(section, name, "NOT_RUN", "missing file")

    for name in LINEAR_DESIGNS:
        path = files.get(name)
        cases.append(check_linear(name, path) if path else missing("linear", name))
    for name in NONLINEAR_MODELS:
        path = files.get(name)
        if path is None:
            cases.append(missing("nonlinear", name))
            continue
        cases.extend(
            check_nonlinear(
                name,
                path,
                tolerance=tolerance,
                max_iterations=max_iterations,
                difference=difference,
                start_scale=start_scale,
            )
        )
    for name in ANOVA_SETS:
        path = files.get(name)
        for exact in (False, True):
            cases.append(
                check_anova(name, path, exact) if path else missing("anova", name)
            )
    for name in UNIVARIATE_SETS:
        path = files.get(name)
        cases.append(
            check_univariate(name, path) if path else missing("univariate", name)
        )
    return cases


def summary(cases: Sequence[Case]) -> str:
    """Return a Markdown table of counts and the failing cases."""
    sections = ["linear", "nonlinear", "anova", "univariate"]
    head = (
        "| Section | Cases | PASS | FAIL declared | FAIL silent | FAIL accuracy"
        " | FAIL crash | NOT_RUN |"
    )
    lines = [head, "|---|---|---|---|---|---|---|---|"]
    for section in sections:
        part = [c for c in cases if c.section == section]

        def count(status: str, kind: str | None = None, part=part) -> int:
            return sum(
                c.status == status and (kind is None or c.kind == kind) for c in part
            )

        lines.append(
            f"| {section} | {len(part)} | {count('PASS')} | {count('FAIL', 'declared')}"
            f" | {count('FAIL', 'silent')} | {count('FAIL', 'accuracy')}"
            f" | {count('FAIL', 'crash')}"
            f" | {count('NOT_RUN')} |"
        )
    failing = [c for c in cases if c.status == "FAIL"]
    if failing:
        lines += ["", "| Case | Kind | Digits |", "|---|---|---|"]
        for c in failing:
            shown = "" if c.digits is None else f"{c.digits:.2f}"
            lines.append(f"| {c.section}: {c.case} | {c.kind} | {shown} |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the check and print the summary.

    Exits with 1 when a nonlinear solve fails silently or any case crashes.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data", type=Path, help="directory holding the .dat files")
    library = inspect.signature(least_squares).parameters
    parser.add_argument(
        "--tolerance",
        type=float,
        default=library["tolerance"].default,
        help="least_squares tolerance (default: the library's, %(default)s)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=library["max_iterations"].default,
        help="least_squares trial limit (default: the library's, %(default)s)",
    )
    parser.add_argument(
        "--difference",
        action="store_true",
        help="use central differences for the nonlinear Jacobians",
    )
    parser.add_argument(
        "--start-scale",
        action="store_true",
        help="with central differences, pass typical_scale=|starting value|",
    )
    parser.add_argument("--json", type=Path, help="write every case to this file")
    args = parser.parse_args(argv)
    if not args.data.is_dir():
        parser.error(f"{args.data} is not a directory")
    cases = run(
        args.data,
        tolerance=args.tolerance,
        max_iterations=args.max_iterations,
        difference=args.difference,
        start_scale=args.start_scale,
    )
    print(summary(cases))
    if args.json:
        args.json.write_text(json.dumps([asdict(c) for c in cases], indent=1))
    return 1 if any(c.kind in ("silent", "crash") for c in cases) else 0


if __name__ == "__main__":
    raise SystemExit(main())
