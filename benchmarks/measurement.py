"""Measurement benchmark: representative rows of Table 17.1 of the roadmap.

Each row runs a library method on a fixture of the roadmap catalogue
(``docs/research/measurement-roadmap/data/fixtures.json``), compares the
result with the oracle value stored there, and records the method, the
problem size ``n``, the number of seeds, the error against the oracle, the
Monte Carlo standard error (MCSE) for stochastic methods, the wall time and
the evaluation count. Nothing here compares probstat with another tool, and
no speed claim is made: wall times describe this machine and this run only.

Usage (from the repository root)::

    python benchmarks/measurement.py --quick       # illustrative sizes
    python benchmarks/measurement.py               # full sizes
    python benchmarks/measurement.py --quick --only M18
    python benchmarks/run.py --suite measurement --quick

Quick mode uses few seeds and small samples; it shows that every row runs and
that errors are of the expected order, and it is not strong statistical
evidence. Budgets (seeds, draws, repeats and a wall-time ceiling per row) are
declared in :data:`BUDGETS` and :data:`ROW_WALL_BUDGET_S` before any run, and
the output records whether each row stayed within its ceiling. A row that
exceeds it is reported, not hidden. Negative results are kept: the first-order
GUM on ``y = x^2``, the nested Monte Carlo bias and the normal-equations
solve of the Longley problem are rows of the output, not exclusions.

The exit status is 1 when a case fails to run (an exception, a missing data
file or a digest that disagrees with the fixture), unless ``--allow-failures``
is given. A large error is a result, not a failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ROADMAP_DATA = ROOT / "docs" / "research" / "measurement-roadmap" / "data"
FIXTURES_PATH = ROADMAP_DATA / "fixtures.json"
STRD_FOLDER = ROADMAP_DATA / "external" / "strd"

Z95 = 1.959963984540054
#: ``-log10`` of the relative error is capped here (double precision).
LRE_CAP = 15.0

#: Predeclared sizes per mode. ``seeds`` apply to stochastic cases only;
#: deterministic cases run once per repeat. ``repeats`` is the number of timed
#: calls of a deterministic case (the median is recorded after one untimed
#: warm-up call).
BUDGETS: dict[str, dict[str, int]] = {
    "quick": {"seeds": 5, "draws": 20_000, "outer": 400, "inner": 40, "repeats": 1},
    "full": {"seeds": 30, "draws": 200_000, "outer": 4_000, "inner": 200, "repeats": 5},
}
#: Wall-time ceiling in seconds for one whole row, per mode. A row that takes
#: longer is flagged ``within_budget = false`` in the output.
ROW_WALL_BUDGET_S: dict[str, dict[str, float]] = {
    "quick": {
        "M01": 30.0,
        "M04": 5.0,
        "M08": 10.0,
        "M10": 60.0,
        "M14": 10.0,
        "M18": 5.0,
    },
    "full": {
        "M01": 300.0,
        "M04": 20.0,
        "M08": 30.0,
        "M10": 900.0,
        "M14": 30.0,
        "M18": 10.0,
    },
}

Record = dict[str, Any]


# ---------------------------------------------------------------------------
# Oracle values
# ---------------------------------------------------------------------------


def load_fixtures(path: Path = FIXTURES_PATH) -> dict[str, dict[str, Any]]:
    """Return the fixtures of the roadmap catalogue by identifier.

    Args:
        path: Location of ``fixtures.json``.

    Returns:
        Mapping of fixture ID to its record.

    """
    document = json.loads(path.read_text(encoding="utf-8"))
    return {item["id"]: item for item in document["fixtures"]}


def file_digest(path: Path) -> str:
    """Return the SHA-256 hexadecimal digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def half_unit_relative(value: float) -> float:
    """Return the relative resolution of a value stored with few digits.

    The oracle numbers are stored with 7 to 10 significant digits, so even a
    perfect implementation differs from them by up to half a unit of the last
    stored digit; the output carries this floor next to each error.

    Args:
        value: Oracle value as stored.

    Returns:
        Half a unit of the last digit of ``repr(value)``, divided by ``|value|``.

    """
    text = repr(float(value)).lower()
    mantissa, _, exponent = text.partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    decimals = 0 if mantissa.endswith(".0") else decimals
    unit = 0.5 * 10.0 ** (int(exponent or 0) - decimals)
    return unit / abs(value) if value else unit


def log_relative_error(computed: float, certified: float) -> float:
    """Return ``-log10(|computed - certified| / |certified|)``, capped at 15."""
    if computed == certified:
        return LRE_CAP
    return min(LRE_CAP, -math.log10(abs(computed - certified) / abs(certified)))


def read_strd(name: str) -> tuple[list[float], list[float]]:
    """Read the ``(x, y)`` block of a StRD linear least-squares file.

    Args:
        name: File name in ``data/external/strd`` of the roadmap.

    Returns:
        Predictor and response.

    """
    lines = (STRD_FOLDER / name).read_text(encoding="ascii").splitlines()
    start = max(i for i, line in enumerate(lines) if line.strip().startswith("Data:"))
    rows = [list(map(float, ln.split())) for ln in lines[start + 1 :] if ln.strip()]
    return [r[1] for r in rows], [r[0] for r in rows]


def read_longley() -> tuple[list[list[float]], list[float]]:
    """Read the Longley design (with intercept) and response (lines 61 to 76)."""
    lines = (STRD_FOLDER / "Longley.dat").read_text(encoding="ascii").splitlines()
    rows = [[float(v) for v in line.split()] for line in lines[60:76]]
    return [[1.0, *r[1:]] for r in rows], [r[0] for r in rows]


def suite_generator() -> list[float]:
    """Return the 1000-point SP 1065 set, starting with the seed itself."""
    n = 1234567890
    out = []
    for _ in range(1000):
        out.append(n / 2147483647)
        n = 16807 * n % 2147483647
    return out


# ---------------------------------------------------------------------------
# Row machinery
# ---------------------------------------------------------------------------


@dataclass
class Measured:
    """One scored quantity of one run.

    Args:
        quantity: Name of the quantity.
        estimate: Value computed by the library.
        oracle: Oracle value.
        mcse: Monte Carlo standard error of ``estimate``; ``None`` when the
            method is deterministic.
        floor: Relative resolution of the stored oracle (``0`` if exact).
        lre: Log relative error when the case is an accuracy case.

    """

    quantity: str
    estimate: float
    oracle: float
    mcse: float | None = None
    floor: float = 0.0
    lre: float | None = None


@dataclass
class Outcome:
    """Result of one call of a case.

    Args:
        n: Problem size (draws, observations or data points).
        evaluations: Evaluation count; the unit is stated in ``unit``.
        unit: What one evaluation is.
        measured: Scored quantities.
        note: Free text carried to the output.

    """

    n: int
    evaluations: int
    unit: str
    measured: list[Measured]
    note: str = ""


@dataclass(frozen=True)
class Case:
    """One method on one fixture.

    Args:
        row: Table 17.1 identifier such as ``"M01"``.
        name: Case name, unique within the row.
        fixture: Fixture ID of the oracle.
        method: Library entry point and its main option.
        stochastic: Whether the method draws random numbers.
        run: ``(seed, sizes) -> Outcome``.

    """

    row: str
    name: str
    fixture: str
    method: str
    stochastic: bool
    run: Callable[[int, dict[str, int]], Outcome]


def _sample_sd_error(column: Sequence[float]) -> float:
    """Return the standard error of the sample standard deviation.

    Uses the fourth central moment, ``se(s^2) = sqrt((m4 - s^4) / n)`` and
    ``se(s) = se(s^2) / (2 s)``.
    """
    n = len(column)
    mean = math.fsum(column) / n
    m2 = math.fsum((v - mean) ** 2 for v in column) / n
    m4 = math.fsum((v - mean) ** 4 for v in column) / n
    return math.sqrt((m4 - m2 * m2) / n) / (2.0 * math.sqrt(m2))


# --- M01: scalar GUM (FX-03-SQUARE) ----------------------------------------


def _square_oracle(fixtures: dict[str, dict[str, Any]]) -> tuple[float, float]:
    """Return the exact mean and standard deviation of FX-03-SQUARE."""
    out = fixtures["FX-03-SQUARE"]["outputs"]
    return out["mean_exact"], math.sqrt(out["var_exact"])


def _m01_monte_carlo(seed: int, sizes: dict[str, int]) -> Outcome:
    """Run ``monte_carlo_vector`` on ``y = x^2``, ``x ~ N(1, 0.5)``."""
    from probstat.distributions import Normal
    from probstat.uq import monte_carlo_vector

    mean, sd = _square_oracle(load_fixtures())
    calls = 0

    def model(z: Sequence[float]) -> float:
        """Return ``z[0]^2`` and count the call."""
        nonlocal calls
        calls += 1
        return z[0] ** 2

    summary = monte_carlo_vector(
        model, [Normal(1.0, 0.5)], size=sizes["draws"], seed=seed
    )
    column = summary.columns[0]
    out = summary.outputs[0]
    assert out.mean is not None and out.standard_uncertainty is not None
    return Outcome(
        len(column),
        calls,
        "model call",
        [
            Measured(
                "mean",
                out.mean,
                mean,
                math.sqrt(statistics.variance(column) / len(column)),
            ),
            Measured("u", out.standard_uncertainty, sd, _sample_sd_error(column)),
        ],
    )


def _m01_gum(order: int) -> Callable[[int, dict[str, int]], Outcome]:
    """Return a case running ``propagate_gum`` of the given order."""

    def run(seed: int, sizes: dict[str, int]) -> Outcome:
        """Run the propagation (deterministic; ``seed`` and ``sizes`` unused)."""
        from probstat.uq import propagate_gum

        mean, sd = _square_oracle(load_fixtures())
        result = propagate_gum(lambda z: z[0] ** 2, [1.0], [[0.25]], order=order)
        return Outcome(
            1,
            1,
            "propagation",
            [
                Measured("mean", result.estimate[0], mean),
                Measured("u", math.sqrt(result.covariance[0][0]), sd),
            ],
            note="first-order propagation is biased here by construction"
            if order == 1
            else "second-order Taylor is exact for a quadratic",
        )

    return run


# --- M04 and M14: StRD least squares ----------------------------------------


def _strd_outcome(
    fixture: dict[str, Any],
    computed: tuple[Sequence[float], Sequence[float], float],
    n: int,
    evaluations: int,
    note: str = "",
) -> Outcome:
    """Compare coefficients, standard errors and residual SD with certified values."""
    out = fixture["outputs"]
    certified = out["certified_estimates"]
    sds = out["certified_sd"]
    coefficients, errors, residual = computed
    measured = [
        Measured(
            f"coefficient[{k}]",
            coefficients[k],
            certified[k],
            lre=log_relative_error(coefficients[k], certified[k]),
        )
        for k in range(len(certified))
    ]
    measured += [
        Measured(
            f"standard_error[{k}]",
            errors[k],
            sds[k],
            lre=log_relative_error(errors[k], sds[k]),
        )
        for k in range(len(sds))
    ]
    measured.append(
        Measured(
            "residual_sd",
            residual,
            out["certified_residual_sd"],
            lre=log_relative_error(residual, out["certified_residual_sd"]),
        )
    )
    return Outcome(n, evaluations, "fit", measured, note)


def _check_digest(fixture: dict[str, Any], name: str) -> None:
    """Refuse a data file whose digest differs from the fixture's."""
    expected = fixture["inputs"]["sha256"]
    actual = file_digest(STRD_FOLDER / name)
    if actual != expected:
        raise ValueError(f"{name}: SHA-256 {actual} differs from fixture {expected}")


def _m04_polynomial(
    fixture_id: str, name: str, degree: int
) -> Callable[[int, dict[str, int]], Outcome]:
    """Return a case fitting a StRD data set with ``polynomial_calibration``."""

    def run(seed: int, sizes: dict[str, int]) -> Outcome:
        """Fit the data set (deterministic)."""
        from probstat.measurement import polynomial_calibration

        fixture = load_fixtures()[fixture_id]
        _check_digest(fixture, name)
        x, y = read_strd(name)
        fit = polynomial_calibration(x, y, degree)
        return _strd_outcome(
            fixture,
            (fit.coefficients, fit.standard_errors, fit.residual_sd),
            len(x),
            1,
            f"degree {degree}",
        )

    return run


def _m14_least_squares(
    fixture_id: str, name: str, method: str, scaled: bool
) -> Callable[[int, dict[str, int]], Outcome]:
    """Return a case fitting a StRD data set with ``least_squares_fit``."""

    def run(seed: int, sizes: dict[str, int]) -> Outcome:
        """Fit the data set (deterministic)."""
        from probstat.measurement import least_squares_fit

        fixture = load_fixtures()[fixture_id]
        _check_digest(fixture, name)
        if name == "Longley.dat":
            design, y = read_longley()
        else:
            x, y = read_strd(name)
            degree = fixture["inputs"]["parameters"] - 1
            design = [[v**p for p in range(degree + 1)] for v in x]
        fit = least_squares_fit(
            design,
            y,
            method=method,  # type: ignore[arg-type]
            scale_columns=scaled,
        )
        return _strd_outcome(
            fixture,
            (fit.coefficients, fit.standard_errors, fit.residual_sd),
            len(y),
            1,
            f"{method}, columns {'scaled' if scaled else 'unscaled'}",
        )

    return run


# --- M08: Allan-family suites (FX-10-SP1065-SUITES) ---------------------------


def _m08_suites(seed: int, sizes: dict[str, int]) -> Outcome:
    """Compute the seven deviations at the five (data set, m) pairs of SP 1065."""
    from probstat.measurement import stability_suite

    outputs = load_fixtures()["FX-10-SP1065-SUITES"]["outputs"]
    inputs = load_fixtures()["FX-10-SP1065-SUITES"]["inputs"]
    data = {"NBS": inputs["nbs_frequency_data"], "1000": suite_generator()}
    measured: list[Measured] = []
    for key in ("NBS_m1", "NBS_m2", "1000_m1", "1000_m10", "1000_m100"):
        name, m = key.split("_m")
        got = stability_suite(data[name], 1.0, int(m))
        for deviation, value in outputs[key].items():
            measured.append(
                Measured(
                    f"{key}.{deviation}",
                    got[deviation],
                    value,
                    floor=half_unit_relative(value),
                )
            )
    return Outcome(
        len(data["1000"]),
        5,
        "suite (seven deviations)",
        measured,
        "overlapping and non-overlapping estimators differ at m = 10 and 100",
    )


# --- M10: EIG and EVSI -------------------------------------------------------


def _m10_nested(reuse: bool) -> Callable[[int, dict[str, int]], Outcome]:
    """Return a case running the nested Monte Carlo EIG on FX-12-EIG-SCALAR."""

    def run(seed: int, sizes: dict[str, int]) -> Outcome:
        """Estimate the EIG of one Gaussian reading (prior variance 4, noise 1)."""
        from probstat.design import (
            BayesianDesignProblem,
            nested_monte_carlo_information_gain,
        )
        from probstat.distributions import Normal
        from probstat.inverse import NoiseModel
        from probstat.modeling import JointInput, ProbabilisticModel, RandomInput
        from probstat.uq import QuantityOfInterest

        oracle = load_fixtures()["FX-12-EIG-SCALAR"]["outputs"]["EIG_nats"]
        prior = JointInput.independent(RandomInput("t", Normal(0.0, 2.0)))
        model = ProbabilisticModel(
            prior, lambda p: {"y": p["t"]}, (QuantityOfInterest("y", "y"),)
        )
        problem = BayesianDesignProblem(
            model, (NoiseModel("y", standard_deviation=1.0),)
        )
        estimate = nested_monte_carlo_information_gain(
            problem,
            ({},),
            outer=sizes["outer"],
            inner=sizes["inner"],
            reuse_samples=reuse,
            seed=seed,
        )
        return Outcome(
            estimate.outer_samples,
            estimate.model_evaluations,
            "forward-model evaluation",
            [
                Measured(
                    "EIG_nats",
                    estimate.value,
                    oracle,
                    estimate.standard_error,
                    floor=half_unit_relative(oracle),
                )
            ],
            f"declared bias direction: {estimate.bias}; the MCSE omits that bias",
        )

    return run


def _m10_closed_form(seed: int, sizes: dict[str, int]) -> Outcome:
    """Evaluate the closed-form EIG and the EVPI, EVSI of FX-14-EVPI-EVSI."""
    from probstat.design import shared_offset_information_gain
    from probstat.risk import normal_value_of_information

    fixtures = load_fixtures()
    eig = fixtures["FX-12-EIG-SCALAR"]["outputs"]["EIG_nats"]
    voi = fixtures["FX-14-EVPI-EVSI"]["outputs"]
    value = normal_value_of_information(0.3, 1.0, 0.5)
    return Outcome(
        1,
        2,
        "closed-form evaluation",
        [
            Measured(
                "EIG_nats",
                shared_offset_information_gain(4.0, 1.0, 0.0, 1),
                eig,
                floor=half_unit_relative(eig),
            ),
            Measured(
                "EVPI", value.evpi, voi["EVPI"], floor=half_unit_relative(voi["EVPI"])
            ),
            Measured(
                "EVSI",
                value.evsi,
                voi["EVSI_one_obs"],
                floor=half_unit_relative(voi["EVSI_one_obs"]),
            ),
        ],
    )


# --- M18: consensus (FX-06-PT-CONSENSUS) ---------------------------------------


def _m18_consensus(method: str) -> Callable[[int, dict[str, int]], Outcome]:
    """Return a case fitting the random-effects consensus of the PT fixture."""

    def run(seed: int, sizes: dict[str, int]) -> Outcome:
        """Fit the consensus value with one estimator of tau^2 (deterministic)."""
        from probstat.measurement import consensus_value

        fixture = load_fixtures()["FX-06-PT-CONSENSUS"]
        x, u = fixture["inputs"]["x"], fixture["inputs"]["u"]
        out = fixture["outputs"]
        fit = consensus_value(x, u, method=method)  # type: ignore[arg-type]
        wanted = {
            "DL": {
                "tau2": ("tau2_DL", fit.tau2),
                "mu": ("mu_DL", fit.mu),
                "Q": ("Q", fit.q),
                "birge_ratio": ("birge_ratio", fit.birge_ratio),
                "weighted_mean": ("weighted_mean_tau0", fit.weighted_mean),
            },
            "PM": {
                "tau2": ("tau2_PM", fit.tau2),
                "mu": ("mu_PM", fit.mu),
            },
            "REML": {"tau2": ("tau2_REML", fit.tau2)},
        }[method]
        measured = [
            Measured(
                quantity,
                value,
                out[key],
                floor=half_unit_relative(out[key]),
            )
            for quantity, (key, value) in wanted.items()
        ]
        return Outcome(len(x), 1, "fit", measured)

    return run


CASES: tuple[Case, ...] = (
    Case(
        "M01",
        "monte-carlo",
        "FX-03-SQUARE",
        "uq.monte_carlo_vector",
        True,
        _m01_monte_carlo,
    ),
    Case(
        "M01",
        "gum-first-order",
        "FX-03-SQUARE",
        "uq.propagate_gum order=1",
        False,
        _m01_gum(1),
    ),
    Case(
        "M01",
        "gum-second-order",
        "FX-03-SQUARE",
        "uq.propagate_gum order=2",
        False,
        _m01_gum(2),
    ),
    Case(
        "M04",
        "norris-linear",
        "FX-05-STRD-NORRIS",
        "measurement.polynomial_calibration degree=1",
        False,
        _m04_polynomial("FX-05-STRD-NORRIS", "Norris.dat", 1),
    ),
    Case(
        "M04",
        "pontius-quadratic",
        "FX-05-STRD-PONTIUS",
        "measurement.polynomial_calibration degree=2",
        False,
        _m04_polynomial("FX-05-STRD-PONTIUS", "Pontius.dat", 2),
    ),
    Case(
        "M08",
        "sp1065-suites",
        "FX-10-SP1065-SUITES",
        "measurement.stability_suite",
        False,
        _m08_suites,
    ),
    Case(
        "M10",
        "eig-evsi-closed-form",
        "FX-12-EIG-SCALAR",
        "design.shared_offset_information_gain; risk.normal_value_of_information",
        False,
        _m10_closed_form,
    ),
    Case(
        "M10",
        "eig-nested-mc",
        "FX-12-EIG-SCALAR",
        "design.nested_monte_carlo_information_gain reuse=False",
        True,
        _m10_nested(False),
    ),
    Case(
        "M10",
        "eig-nested-mc-reuse",
        "FX-12-EIG-SCALAR",
        "design.nested_monte_carlo_information_gain reuse=True",
        True,
        _m10_nested(True),
    ),
    Case(
        "M14",
        "longley-qr-scaled",
        "FX-13-STRD-LONGLEY",
        "measurement.least_squares_fit qr",
        False,
        _m14_least_squares("FX-13-STRD-LONGLEY", "Longley.dat", "qr", True),
    ),
    Case(
        "M14",
        "longley-svd-scaled",
        "FX-13-STRD-LONGLEY",
        "measurement.least_squares_fit svd",
        False,
        _m14_least_squares("FX-13-STRD-LONGLEY", "Longley.dat", "svd", True),
    ),
    Case(
        "M14",
        "longley-normal-unscaled",
        "FX-13-STRD-LONGLEY",
        "measurement.least_squares_fit normal",
        False,
        _m14_least_squares("FX-13-STRD-LONGLEY", "Longley.dat", "normal", False),
    ),
    Case(
        "M14",
        "norris-qr-scaled",
        "FX-05-STRD-NORRIS",
        "measurement.least_squares_fit qr",
        False,
        _m14_least_squares("FX-05-STRD-NORRIS", "Norris.dat", "qr", True),
    ),
    Case(
        "M14",
        "pontius-qr-scaled",
        "FX-05-STRD-PONTIUS",
        "measurement.least_squares_fit qr",
        False,
        _m14_least_squares("FX-05-STRD-PONTIUS", "Pontius.dat", "qr", True),
    ),
    Case(
        "M18",
        "consensus-dl",
        "FX-06-PT-CONSENSUS",
        "measurement.consensus_value DL",
        False,
        _m18_consensus("DL"),
    ),
    Case(
        "M18",
        "consensus-pm",
        "FX-06-PT-CONSENSUS",
        "measurement.consensus_value PM",
        False,
        _m18_consensus("PM"),
    ),
    Case(
        "M18",
        "consensus-reml",
        "FX-06-PT-CONSENSUS",
        "measurement.consensus_value REML",
        False,
        _m18_consensus("REML"),
    ),
)

ROW_TARGETS = {
    "M01": "Scalar GUM",
    "M04": "Instrument calibration",
    "M08": "Dynamic sensor and stability",
    "M10": "EIG and EVSI",
    "M14": "Statistical accuracy",
    "M18": "Proficiency testing and consensus",
}


def row_ids() -> tuple[str, ...]:
    """Return the row identifiers in report order."""
    return tuple(ROW_TARGETS)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def _scored(
    case: Case, outcome: Outcome, seed: int, wall: float, mode: str
) -> list[Record]:
    """Return one flat record per scored quantity of one run."""
    records = []
    for item in outcome.measured:
        error = item.estimate - item.oracle
        z = None
        if item.mcse is not None and item.mcse > 0.0:
            z = error / item.mcse
        records.append(
            {
                "row": case.row,
                "case": case.name,
                "fixture": case.fixture,
                "method": case.method,
                "mode": mode,
                "seed": seed if case.stochastic else None,
                "n": outcome.n,
                "quantity": item.quantity,
                "estimate": item.estimate,
                "oracle": item.oracle,
                "abs_error": abs(error),
                "rel_error": abs(error) / abs(item.oracle) if item.oracle else None,
                "oracle_resolution_rel": item.floor,
                "mcse": item.mcse,
                "z": z,
                "lre": item.lre,
                "evaluations": outcome.evaluations,
                "evaluation_unit": outcome.unit,
                "wall_time_s": wall,
                "note": outcome.note,
                "status": "ok",
                "error_text": None,
            }
        )
    return records


def run_case(case: Case, sizes: dict[str, int], mode: str) -> list[Record]:
    """Run one case over its seeds or repeats and return its records.

    A stochastic case runs once per seed ``1..seeds``. A deterministic case
    runs once untimed (warm-up) and then ``repeats`` timed times; the median
    wall time is recorded on a single record set.

    Args:
        case: Case to run.
        sizes: Budget of the mode.
        mode: ``"quick"`` or ``"full"``.

    Returns:
        Flat records; one failed record if the case raised.

    """
    records: list[Record] = []
    try:
        if case.stochastic:
            for seed in range(1, sizes["seeds"] + 1):
                start = time.perf_counter()
                outcome = case.run(seed, sizes)
                wall = time.perf_counter() - start
                records.extend(_scored(case, outcome, seed, wall, mode))
        else:
            case.run(1, sizes)
            walls = []
            outcome = case.run(1, sizes)
            for _ in range(sizes["repeats"]):
                start = time.perf_counter()
                outcome = case.run(1, sizes)
                walls.append(time.perf_counter() - start)
            records.extend(_scored(case, outcome, 1, statistics.median(walls), mode))
    except Exception as error:  # noqa: BLE001 - every failure is recorded
        records.append(
            {
                "row": case.row,
                "case": case.name,
                "fixture": case.fixture,
                "method": case.method,
                "mode": mode,
                "seed": None,
                "n": None,
                "quantity": None,
                "status": "failed",
                "error_text": f"{type(error).__name__}: {error}",
                "evaluations": 0,
                "wall_time_s": 0.0,
            }
        )
    return records


def run_rows(
    mode: str, only: Sequence[str] = ()
) -> tuple[list[Record], dict[str, float]]:
    """Run the selected rows of the benchmark.

    Args:
        mode: ``"quick"`` or ``"full"``.
        only: Row identifiers (``"M01"``); all rows when empty.

    Returns:
        Flat records and the wall time of each row in seconds.

    Raises:
        ValueError: For an unknown mode or row.

    """
    if mode not in BUDGETS:
        raise ValueError(f"mode must be one of {sorted(BUDGETS)}")
    wanted = tuple(item.upper() for item in only) or row_ids()
    unknown = [item for item in wanted if item not in ROW_TARGETS]
    if unknown:
        raise ValueError(f"unknown row(s) {unknown}; known: {list(ROW_TARGETS)}")
    sizes = BUDGETS[mode]
    records: list[Record] = []
    row_time: dict[str, float] = {}
    for row in row_ids():
        if row not in wanted:
            continue
        start = time.perf_counter()
        for case in CASES:
            if case.row == row:
                records.extend(run_case(case, sizes, mode))
        row_time[row] = time.perf_counter() - start
    return records, row_time


def summarize(
    records: Sequence[Record], row_time: dict[str, float], mode: str
) -> list[Record]:
    """Summarize records per (row, case).

    For each case: seed count, the worst quantity's median absolute and
    relative error over seeds, the median MCSE, the share of seed-quantity
    pairs with ``|z| <= 1.96``, the minimum LRE, the wall time and the
    evaluation count.

    Args:
        records: Output of :func:`run_rows`.
        row_time: Wall time per row.
        mode: Mode name, selecting the row budgets.

    Returns:
        One summary dictionary per case, in run order.

    """
    order: list[tuple[str, str]] = []
    groups: dict[tuple[str, str], list[Record]] = {}
    for record in records:
        key = (record["row"], record["case"])
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(record)
    summary = []
    for key in order:
        items = groups[key]
        first = items[0]
        base = {
            "row": key[0],
            "case": key[1],
            "fixture": first["fixture"],
            "method": first["method"],
        }
        if any(item["status"] == "failed" for item in items):
            failed = next(item for item in items if item["status"] == "failed")
            summary.append(
                {**base, "status": "failed", "error_text": failed["error_text"]}
            )
            continue
        seeds = sorted({item["seed"] for item in items if item["seed"] is not None})
        quantities: dict[str, list[Record]] = {}
        for item in items:
            quantities.setdefault(item["quantity"], []).append(item)
        worst_rel = max(
            statistics.median(
                v["rel_error"] if v["rel_error"] is not None else v["abs_error"]
                for v in values
            )
            for values in quantities.values()
        )
        worst_abs = max(
            statistics.median(v["abs_error"] for v in values)
            for values in quantities.values()
        )
        zs = [abs(item["z"]) for item in items if item["z"] is not None]
        mcses = [item["mcse"] for item in items if item["mcse"] is not None]
        lres = [item["lre"] for item in items if item["lre"] is not None]
        run_walls = {item["seed"]: item["wall_time_s"] for item in items}
        budget = ROW_WALL_BUDGET_S[mode].get(key[0])
        summary.append(
            {
                **base,
                "status": "ok",
                "n": first["n"],
                "seeds": len(seeds) if seeds else 1,
                "stochastic": bool(seeds),
                "median_abs_error_worst_quantity": worst_abs,
                "median_rel_error_worst_quantity": worst_rel,
                "oracle_resolution_rel_max": max(
                    item["oracle_resolution_rel"] for item in items
                ),
                "median_mcse": statistics.median(mcses) if mcses else None,
                "coverage_z_le_1_96": (sum(1 for z in zs if z <= Z95) / len(zs))
                if zs
                else None,
                "coverage_pairs": len(zs),
                "min_lre": min(lres) if lres else None,
                "evaluations": first["evaluations"],
                "evaluation_unit": first["evaluation_unit"],
                "wall_time_s_per_run": statistics.median(run_walls.values()),
                "row_wall_time_s": row_time.get(key[0]),
                "row_wall_budget_s": budget,
                "within_budget": None
                if budget is None or key[0] not in row_time
                else row_time[key[0]] <= budget,
                "note": first["note"],
            }
        )
    return summary


def format_table(summary: Sequence[Record]) -> str:
    """Return a plain-text table of the summary."""
    head = (
        f"{'row':<4} {'case':<26} {'seeds':>5} {'n':>7} {'rel.err':>10} "
        f"{'MCSE':>10} {'cov':>5} {'minLRE':>6} {'evals':>8} {'t/run s':>8}"
    )
    lines = [head, "-" * len(head)]
    for item in summary:
        if item["status"] != "ok":
            lines.append(
                f"{item['row']:<4} {item['case']:<26} FAILED: {item['error_text']}"
            )
            continue
        mcse = f"{item['median_mcse']:.2e}" if item["median_mcse"] is not None else "-"
        cov = (
            f"{item['coverage_z_le_1_96']:.2f}"
            if item["coverage_z_le_1_96"] is not None
            else "-"
        )
        lre = f"{item['min_lre']:.1f}" if item["min_lre"] is not None else "-"
        lines.append(
            f"{item['row']:<4} {item['case']:<26} {item['seeds']:>5} {item['n']:>7} "
            f"{item['median_rel_error_worst_quantity']:>10.2e} {mcse:>10} {cov:>5} "
            f"{lre:>6} {item['evaluations']:>8} {item['wall_time_s_per_run']:>8.3f}"
        )
    return "\n".join(lines)


def environment(mode: str, command: str, elapsed: float) -> dict[str, Any]:
    """Return hardware, software and provenance metadata of a run."""
    import probstat

    return {
        "command": command,
        "mode": mode,
        "budgets": BUDGETS[mode],
        "row_wall_budget_s": ROW_WALL_BUDGET_S[mode],
        "total_time_s": elapsed,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "backend": "pure Python standard library (no optional backend)",
        "probstat_version": getattr(probstat, "__version__", "unknown"),
        "fixtures_sha256": file_digest(FIXTURES_PATH),
        "peak_memory": "not recorded",
        "speed_claims": "none; wall times describe this machine and run only",
    }


def run_cli(
    *,
    quick: bool,
    only: str = "",
    json_path: str | None = None,
    allow_failures: bool = False,
    command: str = "python benchmarks/measurement.py",
) -> int:
    """Run the benchmark, print the table, write the JSON and return an exit status.

    Args:
        quick: Quick mode when true, full otherwise.
        only: Comma-separated row identifiers.
        json_path: Output path (default ``benchmarks/results/measurement-<mode>.json``).
        allow_failures: Return 0 even if a case failed to run.
        command: Command line recorded in the output.

    Returns:
        ``1`` if a case failed to run and failures are not allowed, else ``0``.

    """
    mode = "quick" if quick else "full"
    selected = [item.strip() for item in only.split(",") if item.strip()]
    print(f"probstat measurement benchmark, {mode} mode", flush=True)
    start = time.perf_counter()
    records, row_time = run_rows(mode, selected)
    elapsed = time.perf_counter() - start
    summary = summarize(records, row_time, mode)
    print(format_table(summary), flush=True)
    path = Path(
        json_path or ROOT / "benchmarks" / "results" / f"measurement-{mode}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": environment(mode, command, elapsed),
        "summary": summary,
        "records": records,
    }
    path.write_text(json.dumps(payload, indent=1, default=str) + "\n", "utf-8")
    failed = [item for item in summary if item["status"] != "ok"]
    over = [item for item in summary if item.get("within_budget") is False]
    print(
        f"Done in {elapsed:.1f} s: {len(summary)} cases, {len(failed)} failed to run, "
        f"{len({i['row'] for i in over})} row(s) over the wall-time ceiling. "
        f"Wrote {path}.",
        flush=True,
    )
    return 1 if failed and not allow_failures else 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--quick", action="store_true", help="small budgets")
    parser.add_argument("--only", default="", help="rows such as 'M01,M18'")
    parser.add_argument("--json", default=None, help="results file")
    parser.add_argument("--allow-failures", action="store_true")
    arguments = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        import probstat  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(ROOT / "src"))
    return run_cli(
        quick=arguments.quick,
        only=arguments.only,
        json_path=arguments.json,
        allow_failures=arguments.allow_failures,
        command="python benchmarks/measurement.py "
        + " ".join(sys.argv[1:] if argv is None else argv),
    )


if __name__ == "__main__":
    raise SystemExit(main())
