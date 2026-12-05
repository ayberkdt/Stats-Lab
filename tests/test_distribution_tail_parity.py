"""Tail parity of the public distributions with stored high-precision values.

``tests/data/distribution_tail_oracles.json`` holds, for nineteen families and
several parameter regimes each, values of the density, distribution function,
survival function, their logarithms and the two inverses at points in the
bulk and in both tails. The primary value of every record is computed offline
with mpmath at two working precisions (``tools/oracles/
generate_distribution_tail_oracles.py``, which imports nothing from
``uncertis``); SciPy's value is stored beside it. This module repeats every
record with the ``uncertis`` function and measures the log relative error

    LRE = -log10(|x - r| / |r|),   capped at 15.95,

with the absolute error ``-log10(|x - r|)`` used when ``|r|`` is zero or below
the smallest normal double (a relative error is not meaningful there).

The minimum LRE per function and region is declared in ``MINIMUM_LRE`` below.
The values were written into the first version of this file before any
comparison was run and have not been changed since; the repository history
cannot show that (the file entered in a single commit), so it is a statement,
not evidence. A record that falls short is not tuned away: it is listed in
``KNOWN_SHORTFALLS`` (keyed by family, function, parameters and argument, so
that regenerating the data cannot shift it) with the LRE measured when it was
found. The test asserts that it still falls short, so an improvement is
noticed and the entry must be removed, and that its LRE stays within half a
digit of the recorded value in either direction, so a partial repair that
returns a finite but wrong value is noticed too. The first nine families (the
normal to the Poisson law) were recorded first, with 103 shortfalls; the
log-space tails of ADR-0352 repaired all of them, and the ten families added
with the repair (Rayleigh, Gumbel, logistic, Cauchy, chi-square, F,
generalized Pareto, Pareto, geometric, negative binomial) added four
shortfalls of functions that the repair does not touch (two Cauchy ``log_pdf``
values at scale 1e-300 and two negative binomial ``pmf`` values at 1000
successes). The discrete ``ppf``/``isf``
values are integers and must match exactly. Every continuous inverse record
also carries the residual of its stored root, which the test requires.

References:
    [REF-NIST-DLMF-GAMMA], [REF-NIST-DLMF-BETA]. No new equation; each record
    names the ``uncertis`` function whose equations it checks.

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

from uncertis.stats import distributions

DATA = Path(__file__).parent / "data" / "distribution_tail_oracles.json"
GENERATOR = (
    Path(__file__).parents[1]
    / "tools"
    / "oracles"
    / "generate_distribution_tail_oracles.py"
)

LRE_CAP = 15.95
SMALLEST_NORMAL = 2.2250738585072014e-308

# Minimum LRE per (function group, region). Written before any comparison was
# run (see the module docstring for what that claim can and cannot show).
# Regions of an evaluation point: ``bulk`` when the smaller tail mass is at
# least 1e-3, ``tail`` down to 1e-100, ``far`` below that. Regions of a
# probability level p: ``bulk`` when min(p, 1-p) > 1e-6, ``tail`` when it is in
# (1e-12, 1e-6], ``far`` when it is at most 1e-12.
MINIMUM_LRE: dict[tuple[str, str], float] = {
    ("value", "bulk"): 12.0,
    ("value", "tail"): 10.0,
    ("value", "far"): 8.0,
    ("log", "bulk"): 12.0,
    ("log", "tail"): 10.0,
    ("log", "far"): 10.0,
    ("inverse", "bulk"): 12.0,
    ("inverse", "tail"): 10.0,
    ("inverse", "far"): 8.0,
}

VALUE_FUNCTIONS = {"pdf", "pmf", "cdf", "sf"}
LOG_FUNCTIONS = {"logpdf", "logpmf", "logcdf", "logsf"}
INVERSE_FUNCTIONS = {"ppf", "isf"}
DISCRETE_FAMILIES = {"binomial", "poisson", "geometric", "negative_binomial"}

CONSTRUCTORS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "normal": lambda p: distributions.Normal(p["mu"], p["sigma"]),
    "lognormal": lambda p: distributions.LogNormal(p["mu"], p["sigma"]),
    "gamma": lambda p: distributions.Gamma(p["shape"], p["rate"]),
    "beta": lambda p: distributions.Beta(p["alpha"], p["beta"]),
    "student_t": lambda p: distributions.StudentT(p["nu"], p["mu"], p["sigma"]),
    "weibull": lambda p: distributions.Weibull(p["shape"], p["scale"]),
    "exponential": lambda p: distributions.Exponential(p["rate"]),
    "binomial": lambda p: distributions.Binomial(p["n"], p["p"]),
    "poisson": lambda p: distributions.Poisson(p["lam"]),
    "rayleigh": lambda p: distributions.Rayleigh(p["scale"]),
    "gumbel": lambda p: distributions.Gumbel(p["mu"], p["beta"], p["kind"]),
    "logistic": lambda p: distributions.Logistic(p["mu"], p["s"]),
    "cauchy": lambda p: distributions.Cauchy(p["loc"], p["scale"]),
    "chi_square": lambda p: distributions.ChiSquare(p["nu"]),
    "fisher_f": lambda p: distributions.FisherF(p["nu1"], p["nu2"]),
    "gpd": lambda p: distributions.GeneralizedPareto(p["mu"], p["sigma"], p["xi"]),
    "pareto": lambda p: distributions.Pareto(p["scale"], p["shape"]),
    "geometric": lambda p: distributions.Geometric(p["p"]),
    "negative_binomial": lambda p: distributions.NegativeBinomial(p["r"], p["p"]),
}

METHODS = {
    "pdf": "pdf",
    "pmf": "pmf",
    "cdf": "cdf",
    "sf": "sf",
    "logpdf": "log_pdf",
    "logpmf": "log_pmf",
    "logcdf": "log_cdf",
    "logsf": "log_sf",
    "ppf": "quantile",
    "isf": "isf",
}

# Records that fall short of their declared minimum, keyed by ``stable_key``,
# with the LRE measured when they were found (see the module docstring). The
# table lists the four records, all of the added families, that fall short of
# functions ADR-0352 does not change. The 103 records of the first nine
# families that fell short before ADR-0352 (all ``logcdf``/``logsf`` values
# where the probability underflows or is subnormal while its logarithm is an
# ordinary double) now meet their thresholds. A new entry means a regression or
# a newly found defect and needs a recorded cause.
KNOWN_SHORTFALLS: dict[str, float] = {
    # ``log_pdf`` of Cauchy(0, 1e-300) at |x| = 3.2e19: ``(x - loc) / scale``
    # overflows to infinity and the logarithm of the density is ``-inf``,
    # while the reference is -781.73.
    "cauchy/logpdf/0.0,1e-300/-3.1830988618379067e+19": 0.0,
    "cauchy/logpdf/0.0,1e-300/3.1830988618379067e+19": 0.0,
    # ``pmf`` of the negative binomial with 1000 successes: the log-gamma
    # terms are of size 7e3 and cancel, which leaves about 11.7 digits.
    "negative_binomial/pmf/1000,0.5/976": 11.658124764207997,
    "negative_binomial/pmf/1000,0.5/1023": 11.835323509404127,
}

# Records on which the uncertis function raised, with the exception name.
KNOWN_ERRORS: dict[str, str] = {}


def load() -> dict[str, Any]:
    """Read the stored oracle file.

    Returns:
        The parsed JSON document with ``meta`` and ``records``.

    References:
        No mathematical equation is evaluated.

    """
    return json.loads(DATA.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def reference(record: dict[str, Any]) -> Fraction | None:
    """Return the stored mpmath value as an exact fraction (``None`` for -inf).

    References:
        No mathematical equation is evaluated.

    """
    text = record["mpmath"]
    if text == "-inf":
        return None
    return Fraction(text)


def lre(value: float, ref: Fraction) -> float:
    """Return the log relative error of ``value`` against the exact ``ref``.

    The error is relative when ``|ref|`` is a normal double, absolute when
    ``ref`` is zero or below the smallest normal double. The result is capped
    at ``LRE_CAP`` (a correctly rounded value has LRE of about 15.95).

    References:
        No mathematical equation is evaluated.

    """
    if math.isnan(value) or math.isinf(value):
        return 0.0
    error = abs(Fraction(value) - ref)
    if error == 0:
        return LRE_CAP
    scale = abs(ref)
    if scale < Fraction(SMALLEST_NORMAL):
        scale = Fraction(1)
    ratio = error / scale
    digits = math.log10(ratio.denominator) - math.log10(ratio.numerator)
    return min(LRE_CAP, digits)


def evaluate(record: dict[str, Any]) -> float:
    """Evaluate the ``uncertis`` function a record names.

    References:
        No mathematical equation is evaluated.

    """
    law = CONSTRUCTORS[record["family"]](record["params"])
    method = getattr(law, METHODS[record["function"]])
    if "x" in record:
        return float(method(record["x"]))
    if "k" in record:
        return float(method(record["k"]))
    return float(method(record["p"]))


def stable_key(record: dict[str, Any]) -> str:
    """Return a key of a record that does not depend on its position.

    References:
        No mathematical equation is evaluated.

    """
    argument = record.get("x", record.get("k", record.get("p")))
    values = ",".join(repr(value) for value in record["params"].values())
    return f"{record['family']}/{record['function']}/{values}/{argument!r}"


def point_key(record: dict[str, Any]) -> tuple[str, str, str]:
    """Return a key identifying the evaluation point of a record.

    References:
        No mathematical equation is evaluated.

    """
    argument = record.get("x", record.get("k"))
    return (
        record["family"],
        json.dumps(record["params"], sort_keys=True),
        repr(argument),
    )


def region(record: dict[str, Any], masses: dict[tuple[str, str, str], float]) -> str:
    """Classify a record as ``bulk``, ``tail`` or ``far``.

    References:
        No mathematical equation is evaluated.

    """
    if record["function"] in INVERSE_FUNCTIONS:
        level = min(record["p"], 1.0 - record["p"])
        if level <= 1e-12:
            return "far"
        return "tail" if level <= 1e-6 else "bulk"
    mass = masses[point_key(record)]
    if mass >= 1e-3:
        return "bulk"
    return "tail" if mass >= 1e-100 else "far"


def group(function: str) -> str:
    """Return the threshold group of a function name.

    References:
        No mathematical equation is evaluated.

    """
    if function in VALUE_FUNCTIONS:
        return "value"
    return "log" if function in LOG_FUNCTIONS else "inverse"


def tail_masses(records: list[dict[str, Any]]) -> dict[tuple[str, str, str], float]:
    """Return min(cdf, sf) of the reference at each evaluation point.

    References:
        No mathematical equation is evaluated.

    """
    cdf: dict[tuple[str, str, str], Fraction] = {}
    sf: dict[tuple[str, str, str], Fraction] = {}
    for record in records:
        ref = reference(record)
        if ref is None:
            continue
        if record["function"] == "cdf":
            cdf[point_key(record)] = ref
        elif record["function"] == "sf":
            sf[point_key(record)] = ref
    masses: dict[tuple[str, str, str], float] = {}
    for key, value in cdf.items():
        smaller = min(value, sf[key])
        masses[key] = float(smaller) if smaller > 0 else 0.0
    return masses


def measure_all() -> list[dict[str, Any]]:
    """Evaluate every record; return id, region, group, LRE or error text.

    References:
        No mathematical equation is evaluated.

    """
    document = load()
    records = document["records"]
    masses = tail_masses(records)
    rows: list[dict[str, Any]] = []
    for record in records:
        row: dict[str, Any] = {
            "id": record["id"],
            "key": stable_key(record),
            "family": record["family"],
            "function": record["function"],
            "region": region(record, masses),
            "group": group(record["function"]),
            "record": record,
        }
        ref = reference(record)
        try:
            value = evaluate(record)
        except (ValueError, ArithmeticError, TypeError) as error:
            row["error"] = type(error).__name__
            rows.append(row)
            continue
        row["value"] = value
        if ref is None:
            row["lre"] = LRE_CAP if value == -math.inf else 0.0
        elif record["family"] in DISCRETE_FAMILIES and record["function"] in (
            INVERSE_FUNCTIONS
        ):
            row["lre"] = LRE_CAP if Fraction(value) == ref else 0.0
        else:
            row["lre"] = lre(value, ref)
        rows.append(row)
    return rows


def threshold(row: dict[str, Any]) -> float:
    """Return the declared minimum LRE of a measured row.

    Discrete quantiles are integers: an exact match is required.

    References:
        No mathematical equation is evaluated.

    """
    if row["family"] in DISCRETE_FAMILIES and row["function"] in INVERSE_FUNCTIONS:
        return LRE_CAP
    return MINIMUM_LRE[(row["group"], row["region"])]


class DistributionTailParityTests(unittest.TestCase):
    """Compare ``uncertis`` with the stored mpmath references.

    References:
        [REF-NIST-DLMF-GAMMA]. No mathematical equation is evaluated.

    """

    rows: list[dict[str, Any]]

    @classmethod
    def setUpClass(cls) -> None:
        """Evaluate all records once.

        References:
            No mathematical equation is evaluated.

        """
        cls.rows = measure_all()

    def test_data_file_is_well_formed(self) -> None:
        """Ids are unique, precisions agree and the generator is standalone.

        References:
            [REF-NIST-DLMF-GAMMA]. No mathematical equation is evaluated.

        """
        document = load()
        meta = document["meta"]
        records = document["records"]
        self.assertEqual(meta["record_count"], len(records))
        self.assertGreaterEqual(len(records), 500)
        self.assertEqual(len({r["id"] for r in records}), len(records))
        self.assertGreaterEqual(meta["primary_digits"], 50)
        self.assertGreaterEqual(meta["min_agreement_digits"], 45)
        for record in records:
            self.assertGreaterEqual(record["agree_digits"], 45, record["id"])
            if record["function"] in INVERSE_FUNCTIONS and (
                record["family"] not in DISCRETE_FAMILIES
            ):
                # Residual of the stored root, independent of the iteration.
                # A root 3e-13 from the support edge (Pareto isf at 1 - 1e-12)
                # is stored to 50 digits, which is 1e-37 of the mass there.
                self.assertGreaterEqual(record["residual_log10"], 36, record["id"])
            self.assertEqual(record["digits"], meta["primary_digits"])
            self.assertIn(record["family"], CONSTRUCTORS)
            self.assertIn("scipy", record)
        families = {record["family"] for record in records}
        self.assertEqual(families, set(CONSTRUCTORS))
        tree = ast.parse(GENERATOR.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("uncertis", imported)

    def test_every_family_covers_bulk_and_both_tails(self) -> None:
        """Each family has records in all three regions and for all inverses.

        References:
            [REF-NIST-DLMF-GAMMA]. No mathematical equation is evaluated.

        """
        by_family: dict[str, set[str]] = {}
        for row in self.rows:
            by_family.setdefault(row["family"], set()).add(row["region"])
        for family, regions in by_family.items():
            self.assertEqual(regions, {"bulk", "tail", "far"}, family)
        functions = {(r["family"], r["function"]) for r in self.rows}
        for family in CONSTRUCTORS:
            for name in ("cdf", "sf", "logcdf", "logsf", "ppf", "isf"):
                self.assertIn((family, name), functions)

    def test_minimum_lre_per_function_and_region(self) -> None:
        """Every record meets its declared minimum, or is a known shortfall.

        References:
            [REF-NIST-DLMF-GAMMA]. No mathematical equation is evaluated.

        """
        unexpected: list[str] = []
        for row in self.rows:
            if "error" in row:
                if KNOWN_ERRORS.get(row["key"]) != row["error"]:
                    unexpected.append(f"{row['id']} raised {row['error']}")
                continue
            need = threshold(row)
            if row["lre"] >= need:
                if row["key"] in KNOWN_SHORTFALLS:
                    unexpected.append(f"{row['id']} now meets {need}; remove it")
            elif row["key"] not in KNOWN_SHORTFALLS:
                unexpected.append(
                    f"{row['id']} {row['family']} {row['function']} "
                    f"{row['region']}: LRE {row['lre']:.2f} < {need}"
                )
            else:
                measured = KNOWN_SHORTFALLS[row["key"]]
                if row["lre"] < measured - 0.5:
                    unexpected.append(
                        f"{row['id']} worsened: {row['lre']:.2f} < {measured:.2f}"
                    )
                elif row["lre"] > measured + 0.5:
                    unexpected.append(
                        f"{row['id']} changed to {row['lre']:.2f} from "
                        f"{measured:.2f} but is still below {need}: a partial "
                        "repair; update the entry"
                    )
        self.assertEqual(unexpected, [])

    def test_known_entries_exist_in_the_data(self) -> None:
        """Every known shortfall and error names an existing record.

        References:
            [REF-NIST-DLMF-GAMMA]. No mathematical equation is evaluated.

        """
        keys = {row["key"] for row in self.rows}
        self.assertLessEqual(set(KNOWN_SHORTFALLS), keys)
        self.assertLessEqual(set(KNOWN_ERRORS), keys)

    def test_survival_function_is_not_one_minus_cdf_in_the_upper_tail(self) -> None:
        """The upper tail comes from ``sf``; ``1 - cdf`` would lose it.

        For every point whose upper-tail mass is at most 1e-13 the stored
        survival function is positive; ``1 - cdf`` computed from the
        ``uncertis`` cdf has fewer than 4 correct digits (negative control),
        while ``sf`` itself must be positive wherever the reference is a
        normal double.

        References:
            [REF-NIST-DLMF-GAMMA]. No mathematical equation is evaluated.

        """
        checked = 0
        controls = 0
        for row in self.rows:
            record = row["record"]
            if record["function"] != "sf" or "error" in row:
                continue
            ref = reference(record)
            if ref is None or not 0 < ref <= Fraction(1, 10**13):
                continue
            checked += 1
            if ref >= Fraction(SMALLEST_NORMAL):
                self.assertGreater(row["value"], 0.0, record["id"])
            law = CONSTRUCTORS[record["family"]](record["params"])
            argument = record.get("x", record.get("k"))
            naive = 1.0 - float(law.cdf(argument))
            if ref >= Fraction(SMALLEST_NORMAL):
                controls += 1
                self.assertLess(lre(naive, ref), 4.0, record["id"])
        self.assertGreater(checked, 15)
        self.assertGreater(controls, 15)

    def test_cdf_is_not_one_minus_sf_in_the_lower_tail(self) -> None:
        """The lower tail comes from ``cdf``; ``1 - sf`` would lose it.

        References:
            [REF-NIST-DLMF-GAMMA]. No mathematical equation is evaluated.

        """
        controls = 0
        for row in self.rows:
            record = row["record"]
            if record["function"] != "cdf" or "error" in row:
                continue
            ref = reference(record)
            if ref is None or not Fraction(SMALLEST_NORMAL) <= ref <= Fraction(
                1, 10**13
            ):
                continue
            law = CONSTRUCTORS[record["family"]](record["params"])
            argument = record.get("x", record.get("k"))
            naive = 1.0 - float(law.sf(argument))
            controls += 1
            self.assertLess(lre(naive, ref), 4.0, record["id"])
        self.assertGreater(controls, 15)

    def test_underflow_is_not_confused_with_exact_zero(self) -> None:
        """A positive reference below the smallest double gives 0 or subnormal.

        Where the exact value is positive but not representable, the plain
        function returns 0.0 or a subnormal (never a negative number or
        NaN) and the logarithm stays finite and accurate; where the value is
        exactly zero (outside the support) the logarithm is minus infinity.

        References:
            [REF-NIST-DLMF-GAMMA]. No mathematical equation is evaluated.

        """
        underflow = 0
        for row in self.rows:
            record = row["record"]
            if "error" in row:
                continue
            ref = reference(record)
            if ref is None or ref == 0:
                continue
            if record["function"] in VALUE_FUNCTIONS and 0 < ref < Fraction(
                SMALLEST_NORMAL
            ):
                underflow += 1
                self.assertGreaterEqual(row["value"], 0.0, record["id"])
                self.assertLess(row["value"], 1e-300, record["id"])
        self.assertGreater(underflow, 5)
        # Logarithms at the same points stay finite and meet their minimum.
        finite = 0
        for row in self.rows:
            record = row["record"]
            if record["function"] in LOG_FUNCTIONS and "error" not in row:
                ref = reference(record)
                if (
                    ref is not None
                    and ref < -700
                    and row["key"] not in KNOWN_SHORTFALLS
                ):
                    finite += 1
                    self.assertTrue(math.isfinite(row["value"]), record["id"])
        self.assertGreater(finite, 20)
        for name, law, outside in (
            ("gamma", distributions.Gamma(2.0, 1.0), -1.0),
            ("lognormal", distributions.LogNormal(0.0, 1.0), -1.0),
            ("weibull", distributions.Weibull(2.0, 1.0), -1.0),
            ("exponential", distributions.Exponential(1.0), -1.0),
            ("beta", distributions.Beta(2.0, 3.0), 2.0),
            ("beta below", distributions.Beta(2.0, 3.0), -1.0),
        ):
            self.assertEqual(law.pdf(outside), 0.0, name)
            self.assertEqual(law.log_pdf(outside), -math.inf, name)
        for law in (distributions.Binomial(10, 0.3), distributions.Poisson(2.0)):
            self.assertEqual(law.pmf(-1), 0.0)
            self.assertEqual(law.log_pmf(-1), -math.inf)
            self.assertEqual(law.cdf(-1), 0.0)
            self.assertEqual(law.sf(-1), 1.0)

    def test_refusals_for_invalid_levels_and_arguments(self) -> None:
        """Levels outside [0, 1], NaN levels and NaN points raise ValueError.

        References:
            [REF-NIST-DLMF-GAMMA]. No mathematical equation is evaluated.

        """
        for family, build in CONSTRUCTORS.items():
            sample = {
                "normal": {"mu": 0.0, "sigma": 1.0},
                "lognormal": {"mu": 0.0, "sigma": 1.0},
                "gamma": {"shape": 2.0, "rate": 1.0},
                "beta": {"alpha": 2.0, "beta": 3.0},
                "student_t": {"nu": 3.0, "mu": 0.0, "sigma": 1.0},
                "weibull": {"shape": 2.0, "scale": 1.0},
                "exponential": {"rate": 1.0},
                "binomial": {"n": 10, "p": 0.3},
                "poisson": {"lam": 2.0},
                "rayleigh": {"scale": 1.0},
                "gumbel": {"mu": 0.0, "beta": 1.0, "kind": "max"},
                "logistic": {"mu": 0.0, "s": 1.0},
                "cauchy": {"loc": 0.0, "scale": 1.0},
                "chi_square": {"nu": 3.0},
                "fisher_f": {"nu1": 3.0, "nu2": 4.0},
                "gpd": {"mu": 0.0, "sigma": 1.0, "xi": 0.2},
                "pareto": {"scale": 1.0, "shape": 2.0},
                "geometric": {"p": 0.3},
                "negative_binomial": {"r": 3, "p": 0.4},
            }[family]
            law = build(sample)
            for bad in (-0.1, 1.1, math.nan, math.inf):
                with self.assertRaises(ValueError, msg=f"{family} quantile {bad}"):
                    law.quantile(bad)
                with self.assertRaises(ValueError, msg=f"{family} isf {bad}"):
                    law.isf(bad)
            with self.assertRaises(ValueError, msg=f"{family} cdf nan"):
                law.cdf(math.nan)
        for law in (distributions.Binomial(10, 0.3), distributions.Poisson(2.0)):
            with self.assertRaises((TypeError, ValueError)):
                law.pmf(0.5)
            with self.assertRaises(ValueError):
                law.pmf(math.nan)

    def test_measured_summary_is_finite(self) -> None:
        """Every measured LRE is at most 15.95 and no row is missing.

        References:
            [REF-NIST-DLMF-GAMMA]. No mathematical equation is evaluated.

        """
        self.assertEqual(len(self.rows), len(load()["records"]))
        for row in self.rows:
            if "lre" in row:
                self.assertLessEqual(row["lre"], LRE_CAP)


if __name__ == "__main__":
    unittest.main()
