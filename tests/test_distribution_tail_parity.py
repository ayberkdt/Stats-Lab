"""Tail parity of the public distributions with stored high-precision values.

``tests/data/distribution_tail_oracles.json`` holds, for nine families and
several parameter regimes each, values of the density, distribution function,
survival function, their logarithms and the two inverses at points in the
bulk and in both tails. The primary value of every record is computed offline
with mpmath at two working precisions (``tools/oracles/
generate_distribution_tail_oracles.py``, which imports nothing from
``probstat``); SciPy's value is stored beside it. This module repeats every
record with the ``probstat`` function and measures the log relative error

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
returns a finite but wrong value is noticed too. The discrete ``ppf``/``isf``
values are integers and must match exactly. Every continuous inverse record
also carries the residual of its stored root, which the test requires.

References:
    [REF-NIST-DLMF-GAMMA], [REF-NIST-DLMF-BETA]. No new equation; each record
    names the ``probstat`` function whose equations it checks.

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

from probstat import distributions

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
DISCRETE_FAMILIES = {"binomial", "poisson"}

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
# with the LRE measured when they were found (see the module docstring). All
# are ``logcdf``/``logsf`` values. LRE 0.0 means ``-inf`` where the exact value
# is finite: the probability underflows to zero in double precision while its
# logarithm does not. A positive LRE below the minimum is a point in or near the
# subnormal band, where the probability keeps only a few digits and so does its
# logarithm. The generic ``log_cdf``/``log_sf`` of the families take the logarithm
# of the (underflowed or subnormal) probability. The normal law is not listed:
# it overrides both with a direct tail evaluation.
KNOWN_SHORTFALLS: dict[str, float] = {
    "lognormal/logcdf/0.0,1.0/3.639576006810799e-30": 0.0,
    "lognormal/logsf/0.0,1.0/2.747572789052031e+29": 0.0,
    "lognormal/logcdf/0.0,1.0/2.3984472014847067e-17": 7.82,
    "lognormal/logsf/0.0,1.0/4.169364242752443e+16": 7.82,
    "lognormal/logcdf/0.0,1.0/2.557140291010708e-19": 0.0,
    "lognormal/logsf/0.0,1.0/3.9106184495053676e+18": 0.0,
    "lognormal/logcdf/2.0,0.25/3.227391583863675e-07": 0.0,
    "lognormal/logsf/2.0,0.25/169171135.92947406": 0.0,
    "lognormal/logcdf/2.0,0.25/0.0005170963883183191": 7.82,
    "lognormal/logsf/2.0,0.25/105586.02083976303": 7.82,
    "lognormal/logcdf/2.0,0.25/0.0001661604281522652": 0.0,
    "lognormal/logsf/2.0,0.25/328586.96044711606": 0.0,
    "lognormal/logcdf/-5.0,3.0/3.248478304353991e-91": 0.0,
    "lognormal/logsf/-5.0,3.0/1.3975752801437692e+86": 0.0,
    "lognormal/logcdf/-5.0,3.0/9.296470125600448e-53": 7.82,
    "lognormal/logsf/-5.0,3.0/4.8835664665304905e+47": 7.82,
    "lognormal/logcdf/-5.0,3.0/1.1266557977587842e-58": 0.0,
    "lognormal/logsf/-5.0,3.0/4.029618438284106e+53": 0.0,
    "gamma/logsf/0.1,1.0/2293.367989075904": 0.0,
    "gamma/logsf/0.1,1.0/728.6412210663334": 7.82,
    "gamma/logsf/0.1,1.0/912.6456270662438": 0.0,
    "gamma/logsf/2.5,0.5/4627.842213047133": 0.0,
    "gamma/logcdf/2.5,0.5/3.233407780583128e-128": 7.82,
    "gamma/logsf/2.5,0.5/1492.9351679322076": 7.82,
    "gamma/logcdf/2.5,0.5/3.233407780583128e-160": 0.0,
    "gamma/logsf/2.5,0.5/1862.0107252230391": 0.0,
    "gamma/logcdf/1000.0,8.0/4.799233925637274": 0.0,
    "gamma/logsf/1000.0,8.0/610.3145074074904": 0.0,
    "gamma/logcdf/1000.0,8.0/27.55029175755282": 7.82,
    "gamma/logsf/1000.0,8.0/342.4719676423075": 7.82,
    "gamma/logcdf/1000.0,8.0/21.904608957365443": 0.0,
    "gamma/logsf/1000.0,8.0/377.7266972858018": 0.0,
    "beta/logcdf/2.0,5.0/2.5819888974716112e-161": 7.82,
    "beta/logcdf/2.0,5.0/2.5819888974716113e-201": 0.0,
    "beta/logcdf/100.0,150.0/1.92482652231599e-11": 0.0,
    "beta/logsf/100.0,150.0/0.9999999279830002": 0.0,
    "beta/logcdf/100.0,150.0/0.00012147010970557664": 7.82,
    "beta/logsf/100.0,150.0/0.9975369654244481": 7.82,
    "beta/logcdf/100.0,150.0/1.92488118239136e-05": 0.0,
    "beta/logsf/100.0,150.0/0.9992794896346849": 0.0,
    "student_t/logcdf/1.5,0.0,1.0/-1.1245005997832135e+213": 7.82,
    "student_t/logsf/1.5,0.0,1.0/1.1245005997832135e+213": 7.82,
    "student_t/logcdf/1.5,0.0,1.0/-2.422663101134615e+266": 0.0,
    "student_t/logsf/1.5,0.0,1.0/2.422663101134615e+266": 0.0,
    "student_t/logcdf/5.0,0.0,1.0/-1.5683925590993376e+200": 0.0,
    "student_t/logsf/5.0,0.0,1.0/1.5683925590993376e+200": 0.0,
    "student_t/logcdf/5.0,0.0,1.0/-1.5683925590993378e+64": 7.82,
    "student_t/logsf/5.0,0.0,1.0/1.5683925590993378e+64": 7.82,
    "student_t/logcdf/5.0,0.0,1.0/-1.5683925590993377e+80": 0.0,
    "student_t/logsf/5.0,0.0,1.0/1.5683925590993377e+80": 0.0,
    "student_t/logcdf/30.0,2.0,0.5/-5.405323172652564e+33": 0.0,
    "student_t/logsf/30.0,2.0,0.5/5.405323172652564e+33": 0.0,
    "student_t/logcdf/30.0,2.0,0.5/-116454157537.95885": 7.82,
    "student_t/logsf/30.0,2.0,0.5/116454157541.95885": 7.82,
    "student_t/logcdf/30.0,2.0,0.5/-54053231726523.64": 0.0,
    "student_t/logsf/30.0,2.0,0.5/54053231726527.64": 0.0,
    "weibull/logsf/0.5,1.0/5301898.110478398": 0.0,
    "weibull/logsf/0.5,1.0/542914.366512988": 7.82,
    "weibull/logsf/0.5,1.0/848303.6976765437": 0.0,
    "weibull/logsf/2.0,3.0/143.95577736564243": 0.0,
    "weibull/logcdf/2.0,3.0/3e-160": 7.82,
    "weibull/logsf/2.0,3.0/81.43368509298134": 7.82,
    "weibull/logcdf/2.0,3.0/3e-200": 0.0,
    "weibull/logsf/2.0,3.0/91.04562776310878": 0.0,
    "weibull/logcdf/10.0,0.5/5e-101": 0.0,
    "weibull/logsf/10.0,0.5/1.0844051544047668": 0.0,
    "weibull/logcdf/10.0,0.5/5e-33": 7.82,
    "weibull/logsf/10.0,0.5/0.9676238649779796": 7.82,
    "weibull/logcdf/10.0,0.5/5e-41": 0.0,
    "weibull/logsf/10.0,0.5/0.9894584741440777": 0.0,
    "exponential/logsf/1.0/2302.5850929940457": 0.0,
    "exponential/logsf/1.0/736.8272297580946": 7.82,
    "exponential/logsf/1.0/921.0340371976183": 0.0,
    "exponential/logsf/0.25/9210.340371976183": 0.0,
    "exponential/logsf/0.25/2947.3089190323785": 7.82,
    "exponential/logsf/0.25/3684.1361487904733": 0.0,
    "exponential/logsf/1024.0/2.2486182548769977": 0.0,
    "exponential/logsf/1024.0/0.7195578415606393": 7.82,
    "exponential/logsf/1024.0/0.8994473019507991": 0.0,
    "exponential/logsf/1.3064201766302604e-200/1.762514950537018e+203": 0.0,
    "exponential/logcdf/1.3064201766302604e-200/7.6545051729020975e-121": 7.82,
    "exponential/logsf/1.3064201766302604e-200/5.640047841718458e+202": 7.82,
    "exponential/logcdf/1.3064201766302604e-200/7.654505172902097e-201": 0.0,
    "exponential/logsf/1.3064201766302604e-200/7.050059802148072e+202": 0.0,
    "binomial/logcdf/1000,0.999/0": 0.0,
    "binomial/logcdf/1000,0.999/569": 0.0,
    "binomial/logcdf/1000,0.999/794": 0.0,
    "binomial/logcdf/1000,0.999/828": 8.98,
    "poisson/logsf/0.01/90": 4.8,
    "poisson/logsf/0.01/110": 0.0,
    "poisson/logsf/0.01/251": 0.0,
    "poisson/logsf/3.5/229": 5.41,
    "poisson/logsf/3.5/272": 0.0,
    "poisson/logsf/3.5/562": 0.0,
    "poisson/logsf/100.0/684": 6.36,
    "poisson/logsf/100.0/777": 0.0,
    "poisson/logsf/100.0/1363": 0.0,
    "poisson/logcdf/1000.0/0": 0.0,
    "poisson/logcdf/1000.0/16": 0.0,
    "poisson/logcdf/1000.0/74": 7.05,
    "poisson/logsf/1000.0/2435": 6.34,
    "poisson/logsf/1000.0/2633": 0.0,
    "poisson/logsf/1000.0/3818": 0.0,
}

# Records on which the probstat function raised, with the exception name.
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
    """Evaluate the ``probstat`` function a record names.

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
    """Compare ``probstat`` with the stored mpmath references.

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
                self.assertGreaterEqual(record["residual_log10"], 37, record["id"])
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
        self.assertNotIn("probstat", imported)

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
        ``probstat`` cdf has fewer than 4 correct digits (negative control),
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
