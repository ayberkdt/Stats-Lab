"""Measurement benchmark: representative rows of Table 17.1 of the roadmap.

Each row runs a library method on a fixture of the roadmap catalogue
(``docs/research/measurement-roadmap/data/fixtures.json``), compares the
result with the oracle value stored there, and records the method, the
problem size ``n``, the number of seeds, the error against the oracle, the
Monte Carlo standard error (MCSE) for stochastic methods, the wall time and
the evaluation count. Nothing here compares uncertis with another tool, and
no speed claim is made: wall times describe this machine and this run only.

Usage (from the repository root)::

    python benchmarks/measurement.py --quick       # illustrative sizes
    python benchmarks/measurement.py               # full sizes
    python benchmarks/measurement.py --quick --only M18
    python benchmarks/measurement.py --newer       # full sizes, newer rows only
    python benchmarks/run.py --suite measurement --quick

Quick mode uses few seeds and small samples; it shows that every row runs and
that errors are of the expected order, and it is not strong statistical
evidence. Budgets (seeds, draws, repeats and a wall-time ceiling per row) are
declared in :data:`BUDGETS` and :data:`ROW_WALL_BUDGET_S` before any run, and
the output records whether each row stayed within its ceiling. The peak
Python memory of each row (``tracemalloc``, one extra untimed call per case)
is reported beside its wall time. A row that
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
import random
import statistics
import sys
import time
import tracemalloc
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
#: warm-up call). ``boundaries`` is 1 when the slow group-sequential boundary
#: searches of row M07 run and 0 when they are skipped. The last five keys size
#: the laboratory cases of row M16: ``samples`` of the white-noise record,
#: ``filter_runs`` held-out trajectories per filter, ``replicates`` simulated
#: thermal sessions, and the seeds of the gyro and thermal studies
#: (``lab_seeds``) and of the slower structural study (``modal_seeds``).
BUDGETS: dict[str, dict[str, int]] = {
    "quick": {
        "seeds": 5,
        "draws": 20_000,
        "outer": 400,
        "inner": 40,
        "repeats": 1,
        "boundaries": 0,
        "samples": 16_384,
        "filter_runs": 12,
        "replicates": 15,
        "lab_seeds": 3,
        "modal_seeds": 2,
    },
    "full": {
        "seeds": 30,
        "draws": 200_000,
        "outer": 4_000,
        "inner": 200,
        "repeats": 5,
        "boundaries": 1,
        "samples": 65_536,
        "filter_runs": 30,
        "replicates": 150,
        "lab_seeds": 10,
        "modal_seeds": 5,
    },
}
#: Wall-time ceiling in seconds for one whole row, per mode. A row that takes
#: longer is flagged ``within_budget = false`` in the output.
ROW_WALL_BUDGET_S: dict[str, dict[str, float]] = {
    "quick": {
        "M01": 30.0,
        "M02": 10.0,
        "M03": 10.0,
        "M04": 5.0,
        "M05": 5.0,
        "M06": 15.0,
        "M07": 10.0,
        "M08": 10.0,
        "M09": 10.0,
        "M10": 60.0,
        "M11": 5.0,
        "M12": 5.0,
        "M13": 10.0,
        "M14": 10.0,
        "M15": 5.0,
        "M16": 120.0,
        "M17": 10.0,
        "M18": 5.0,
        "M19": 5.0,
        "M20": 5.0,
        "M21": 10.0,
        "M22": 5.0,
        "M23": 5.0,
    },
    "full": {
        "M01": 300.0,
        "M02": 60.0,
        "M03": 60.0,
        "M04": 20.0,
        "M05": 20.0,
        "M06": 30.0,
        "M07": 60.0,
        "M08": 30.0,
        "M09": 60.0,
        "M10": 900.0,
        "M11": 20.0,
        "M12": 20.0,
        "M13": 20.0,
        "M14": 30.0,
        "M15": 20.0,
        "M16": 900.0,
        "M17": 60.0,
        "M18": 10.0,
        "M19": 20.0,
        "M20": 20.0,
        "M21": 60.0,
        "M22": 20.0,
        "M23": 20.0,
    },
}

Record = dict[str, Any]

#: Environment variable that names a copy of the public PTB example certificate
#: used by row M13, and the SHA-256 digest that copy must have.
DCC_SAMPLE_VARIABLE = "UNCERTIS_DCC_SAMPLE"
DCC_SAMPLE_SHA256 = "dbb0db2a61586db263e5c63f6dc4771c0a0f23a8f9d1e731dedece84aa1ad226"


class NotRun(Exception):  # noqa: N818 - a reported outcome, not an error
    """A case that cannot run for a stated reason that is not a failure."""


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
        seed_key: Key of :data:`BUDGETS` giving the number of seeds.

    """

    row: str
    name: str
    fixture: str
    method: str
    stochastic: bool
    run: Callable[[int, dict[str, int]], Outcome]
    seed_key: str = "seeds"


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
    from uncertis.stats.distributions import Normal
    from uncertis.uq import monte_carlo_vector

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
        from uncertis.uq import propagate_gum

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
        from uncertis.measurement import polynomial_calibration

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
        from uncertis.measurement import least_squares_fit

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
    from uncertis.measurement import stability_suite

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
        from uncertis.inverse import NoiseModel
        from uncertis.measurement.design import (
            BayesianDesignProblem,
            nested_monte_carlo_information_gain,
        )
        from uncertis.stats.distributions import Normal
        from uncertis.uq import QuantityOfInterest
        from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput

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
    from uncertis.engineering.risk import normal_value_of_information
    from uncertis.measurement.design import shared_offset_information_gain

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
        from uncertis.measurement import consensus_value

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


# --- Helpers shared by the rows added for work package 17 ---------------------


def _stored(quantity: str, estimate: float, oracle: float) -> Measured:
    """Return a quantity scored against an oracle stored with few digits."""
    return Measured(quantity, estimate, oracle, floor=half_unit_relative(oracle))


def _exact(quantity: str, estimate: float, oracle: float) -> Measured:
    """Return a quantity scored against an exact (analytic or integer) oracle."""
    return Measured(quantity, estimate, oracle)


def _flag(quantity: str, estimate: bool, oracle: bool) -> Measured:
    """Return a yes/no result scored as 1 or 0 against the oracle decision."""
    return Measured(quantity, float(estimate), float(oracle))


def _binomial_error(rate: float, draws: int) -> float:
    """Return the standard error of an empirical proportion."""
    return math.sqrt(max(rate * (1.0 - rate), 1e-12) / draws)


# --- M02: multivariate GUM (FX-03-JCGM102-POLAR, -ADDITIVE, FX-02-SHARED-REF) --


def _m02_polar_gum(seed: int, sizes: dict[str, int]) -> Outcome:
    """Propagate the polar-coordinate model at the six cases of JCGM 102 9.3."""
    from uncertis.numerics import admath
    from uncertis.uq import propagate_gum

    outputs = load_fixtures()["FX-03-JCGM102-POLAR"]["outputs"]
    ux = 0.01

    def polar(z: Sequence[Any]) -> tuple[Any, Any]:
        """Return the magnitude and angle of ``(x1, x2)``."""
        return admath.hypot(z[0], z[1]), admath.atan2(z[1], z[0])

    measured: list[Measured] = []
    for x1, rho in ((0.001, 0.0), (0.01, 0.0), (0.1, 0.0)) + (
        (0.001, 0.9),
        (0.01, 0.9),
        (0.1, 0.9),
    ):
        key = f"x1={x1},r={rho:g}"
        guf = outputs[key]["GUF"]
        cov = [[ux**2, rho * ux**2], [rho * ux**2, ux**2]]
        result = propagate_gum(polar, [x1, 0.0], cov)
        measured += [
            _exact(f"{key}.R", result.estimate[0], guf[0]),
            _exact(f"{key}.u_R", result.standard_uncertainties[0], guf[2]),
            _exact(f"{key}.u_theta", result.standard_uncertainties[1], guf[3]),
        ]
        if rho:
            measured.append(_exact(f"{key}.r", result.correlation[0][1], guf[4]))
    return Outcome(
        2,
        6,
        "propagation",
        measured,
        "first-order propagation; its u(theta) of 10 rad at x1 = 0.001 is a "
        "known failure of linearization, kept as stored by the standard",
    )


def _m02_polar_rice(seed: int, sizes: dict[str, int]) -> Outcome:
    """Evaluate the Rice mean and standard deviation of R at x2 = 0."""
    from uncertis.uq import rice_moments

    outputs = load_fixtures()["FX-03-JCGM102-POLAR"]["outputs"]
    measured = []
    for x1 in (0.001, 0.01, 0.1):
        mean, sd = outputs[f"x1={x1},r=0"]["analytic_R_mean_sd"]
        got_mean, got_sd = rice_moments(x1, 0.01)
        measured += [
            _stored(f"x1={x1}.mean_R", got_mean, mean),
            _stored(f"x1={x1}.sd_R", got_sd, sd),
        ]
    return Outcome(1, 3, "closed-form evaluation", measured)


def _m02_polar_monte_carlo(seed: int, sizes: dict[str, int]) -> Outcome:
    """Run the Monte Carlo of the polar model at x1 = 0.001 and compare with Rice."""
    from uncertis.numerics import admath
    from uncertis.uq import draw_multivariate_normal, propagate_samples

    mean, sd = load_fixtures()["FX-03-JCGM102-POLAR"]["outputs"]["x1=0.001,r=0"][
        "analytic_R_mean_sd"
    ]
    ux = 0.01

    def polar(z: Sequence[Any]) -> tuple[Any, Any]:
        """Return the magnitude and angle of ``(x1, x2)``."""
        return admath.hypot(z[0], z[1]), admath.atan2(z[1], z[0])

    points = draw_multivariate_normal(
        [0.001, 0.0], [[ux**2, 0.0], [0.0, ux**2]], sizes["draws"], seed
    )
    summary = propagate_samples(polar, points)
    out = summary.outputs[0]
    assert out.mean is not None and out.standard_uncertainty is not None
    column = summary.columns[0]
    return Outcome(
        len(column),
        len(column),
        "model call",
        [
            Measured(
                "mean_R",
                out.mean,
                mean,
                math.sqrt(statistics.variance(column) / len(column)),
                half_unit_relative(mean),
            ),
            Measured(
                "u_R",
                out.standard_uncertainty,
                sd,
                _sample_sd_error(column),
                half_unit_relative(sd),
            ),
        ],
        "oracle is the Rice law, stored with four digits",
    )


def _m02_joint_factors(seed: int, sizes: dict[str, int]) -> Outcome:
    """Compute the joint coverage factors of JCGM 102 for two outputs."""
    from uncertis.uq import (
        bivariate_normal_box_factor,
        bonferroni_box_factor,
        chi_square_radius,
        joint_box_halfwidth,
    )

    out = load_fixtures()["FX-03-JCGM102-ADDITIVE"]["outputs"]
    return Outcome(
        2,
        5,
        "closed-form evaluation",
        [
            _stored("kp_GUF", math.sqrt(chi_square_radius(0.95, 2)), out["kp_GUF"]),
            _stored(
                "kq_bonferroni",
                bonferroni_box_factor(0.95, 2),
                out["kq_GUF_bonferroni"],
            ),
            _stored(
                "kq_independent", joint_box_halfwidth(0.95, 2), out["kq_if_independent"]
            ),
            _stored(
                "kq_exact_r0.5",
                bivariate_normal_box_factor(0.95, 0.5),
                out["kq_exact_case1"],
            ),
            _stored(
                "kq_exact_r0.9",
                bivariate_normal_box_factor(0.95, 0.9),
                out["kq_gaussian_r0.9"],
            ),
        ],
    )


# --- M03: nonlinear and implicit models (FX-03-IMPLICIT, FX-03-JCGM101-MASS) ----


def _m03_implicit(seed: int, sizes: dict[str, int]) -> Outcome:
    """Solve ``y^2 = x`` at ``x = 4`` and propagate ``u(x) = 0.1`` through it."""
    from uncertis.uq import implicit_propagation

    out = load_fixtures()["FX-03-IMPLICIT"]["outputs"]
    result = implicit_propagation(
        lambda y, x: [y[0] * y[0] - x[0]], [1.5], [4.0], [[0.1**2]]
    )
    assert result.jacobian is not None and result.standard_uncertainties is not None
    return Outcome(
        1,
        1,
        "implicit solve",
        [
            _exact("y", result.estimate[0], out["y"]),
            _exact("dy_dx", result.jacobian[0][0], out["dy_dx"]),
            _exact("u_y", result.standard_uncertainties[0], out["u_y"]),
            _flag("converged", result.converged, True),
        ],
    )


def _mass_model(z: Sequence[Any]) -> Any:
    """Return the mass-calibration model of JCGM 101 9.3 in milligrams."""
    m, dm, ra, rw, rr = z
    return (m + dm) * (1 + (ra - 1.2) * (1 / rw - 1 / rr)) - 100000.0


def _m03_mass_second_order(seed: int, sizes: dict[str, int]) -> Outcome:
    """Propagate the mass model to first and second order (JCGM 101 9.3)."""
    from uncertis.uq import propagate_gum

    out = load_fixtures()["FX-03-JCGM101-MASS"]["outputs"]
    x = [100000.0, 1.234, 1.2, 8000.0, 8000.0]
    u = [0.05, 0.02, 0.1 / math.sqrt(3), 1000 / math.sqrt(3), 50 / math.sqrt(3)]
    cov = [[u[i] ** 2 if i == j else 0.0 for j in range(5)] for i in range(5)]
    first = propagate_gum(_mass_model, x, cov)
    second = propagate_gum(_mass_model, x, cov, order=2)
    terms = second.second_order_terms
    assert terms is not None
    return Outcome(
        5,
        2,
        "propagation",
        [
            _stored("u_GUF1_mg", first.standard_uncertainties[0], out["u_GUF1_mg"]),
            _stored("u_GUF2_mg", second.standard_uncertainties[0], out["u_GUF2_mg"]),
            _stored("term_rho_a_rho_W", terms[(2, 3)], out["second_order_terms_mg"][0]),
            _stored("term_rho_a_rho_R", terms[(2, 4)], out["second_order_terms_mg"][1]),
        ],
        "the second-order terms matter: 0.0539 mg against 0.0750 mg",
    )


def _m03_mass_monte_carlo(seed: int, sizes: dict[str, int]) -> Outcome:
    """Run the Monte Carlo of the mass model against the exact u of the fixture."""
    from uncertis.stats.distributions import Normal, Uniform
    from uncertis.uq import monte_carlo_vector

    oracle = load_fixtures()["FX-03-JCGM101-MASS"]["outputs"]["u_exact_mg"]
    calls = 0

    def model(z: Sequence[float]) -> float:
        """Return ``dm`` and count the call."""
        nonlocal calls
        calls += 1
        return float(_mass_model(z))

    summary = monte_carlo_vector(
        model,
        [
            Normal(100000.0, 0.05),
            Normal(1.234, 0.02),
            Uniform(1.1, 1.3),
            Uniform(7000.0, 9000.0),
            Uniform(7950.0, 8050.0),
        ],
        size=sizes["draws"],
        seed=seed,
    )
    column = summary.columns[0]
    out = summary.outputs[0]
    assert out.standard_uncertainty is not None
    return Outcome(
        len(column),
        calls,
        "model call",
        [
            Measured(
                "u_mg",
                out.standard_uncertainty,
                oracle,
                _sample_sd_error(column),
                half_unit_relative(oracle),
            )
        ],
    )


# --- M05: gauge R&R (FX-06-GRR-BALANCED) -----------------------------------------


def _m05_gauge(seed: int, sizes: dict[str, int]) -> Outcome:
    """Fit the balanced crossed gauge study and read the variance components."""
    from uncertis.measurement import crossed_gauge_study

    fixture = load_fixtures()["FX-06-GRR-BALANCED"]
    data = fixture["inputs"]["Y_part_operator_replicate"]
    out = fixture["outputs"]
    study = crossed_gauge_study(data)
    measured: list[Measured] = []
    for term in ("P", "O", "PO", "E"):
        measured.append(
            _stored(f"SS_{term}", study.sums_of_squares[term], out["SS"][term])
        )
        measured.append(
            _stored(f"MS_{term}", study.mean_squares[term], out["MS"][term])
        )
    for name, value in out["components_unconstrained"].items():
        measured.append(_stored(f"component_{name}", study.components[name], value))
    measured += [
        _stored(
            "grr_variance",
            study.grr_variance,
            out["grr_variance_interaction_truncated_at_0"],
        ),
        _stored(
            "pct_contribution", study.percent_contribution, out["pct_contribution_grr"]
        ),
        _stored(
            "pct_study_variation",
            study.percent_study_variation,
            out["pct_study_variation_grr"],
        ),
        _stored("ndc", study.distinct_categories(1.41), out["ndc_1.41_convention"]),
        _flag(
            "interaction_negative", study.negative_components == ("interaction",), True
        ),
    ]
    return Outcome(
        sum(len(cell) for row in data for cell in row),
        1,
        "study fit",
        measured,
        "the raw negative interaction component is kept and flagged, not hidden",
    )


# --- M07: power and sequential designs ---------------------------------------


def _m07_power(seed: int, sizes: dict[str, int]) -> Outcome:
    """Evaluate ANOVA power and TOST power against the stored values."""
    from uncertis.measurement.design import anova_power, tost_power

    fixtures = load_fixtures()
    anova = fixtures["FX-08-ANOVA-POWER"]["outputs"]
    tost = fixtures["FX-08-TOST-POWER"]["outputs"]
    result = anova_power([0.0, 0.5, 1.0], 10, 1.0, alpha=0.05)
    return Outcome(
        30,
        2,
        "closed-form evaluation",
        [
            _exact("noncentrality", result.noncentrality, anova["noncentrality"]),
            _stored("F_crit", result.f_critical, anova["F_crit"]),
            _stored("anova_power", result.power, anova["power"]),
            _stored(
                "tost_power", tost_power(0.5, 0.15, 0.1, alpha=0.05), tost["power"]
            ),
        ],
    )


def _m07_group_sequential(seed: int, sizes: dict[str, int]) -> Outcome:
    """Compute the naive type I rate and, in full mode, the boundaries.

    The boundary searches take about 18 s per call, so quick mode (budget
    ``boundaries`` of 0) evaluates only the crossing probability of the naive
    rule; full mode adds the Pocock constant and the five O'Brien-Fleming
    boundaries.
    """
    from uncertis.measurement.design import (
        group_sequential_boundaries,
        sequential_crossing_probability,
    )

    out = load_fixtures()["FX-08-GROUP-SEQ"]["outputs"]
    looks = [0.2, 0.4, 0.6, 0.8, 1.0]
    measured = [
        _stored(
            "naive_type_I_exact",
            sequential_crossing_probability([1.96] * 5, looks),
            out["type_I_naive_1.96_each_look_exact"],
        )
    ]
    evaluations = 1
    note = (
        "testing at 1.96 at each of five looks gives a type I error of 0.14; "
        "boundary searches skipped in quick mode (about 18 s per call)"
    )
    if sizes["boundaries"]:
        pocock = group_sequential_boundaries(looks, alpha=0.05, kind="pocock")
        obf = group_sequential_boundaries(looks, alpha=0.05, kind="obrien-fleming")
        measured += [
            _stored("pocock_constant", pocock.constant, out["pocock_constant"]),
            _stored("obf_final_constant", obf.constant, out["obf_final_constant"]),
        ]
        measured += [
            _stored(f"obf_boundary[{k}]", value, out["obf_boundaries"][k])
            for k, value in enumerate(obf.boundaries)
        ]
        evaluations = 3
        note = "testing at 1.96 at each of five looks gives a type I error of 0.14"
    return Outcome(5, evaluations, "boundary search", measured, note)


def _m07_naive_peeking(seed: int, sizes: dict[str, int]) -> Outcome:
    """Simulate five-look testing at 1.96 and compare with the exact rate."""
    out = load_fixtures()["FX-08-GROUP-SEQ"]["outputs"]
    oracle = out["type_I_naive_1.96_each_look_exact"]
    rng = random.Random(seed)
    draws = sizes["draws"] // 4
    step = math.sqrt(0.2)
    hits = 0
    for _ in range(draws):
        walk = 0.0
        for k in range(1, 6):
            walk += rng.gauss(0.0, step)
            if abs(walk) / math.sqrt(0.2 * k) >= 1.96:
                hits += 1
                break
    rate = hits / draws
    return Outcome(
        draws,
        draws * 5,
        "simulated look",
        [
            Measured(
                "type_I_naive_simulated",
                rate,
                oracle,
                _binomial_error(oracle, draws),
                half_unit_relative(oracle),
            )
        ],
        "independent simulation check of the quadrature value; not a library call",
    )


# --- M09: DFT and spectral density (FX-10-DFT, FX-10-PSD-WHITE) --------------------


def _m09_dft(seed: int, sizes: dict[str, int]) -> Outcome:
    """Transform ``1 + 3 cos(2 pi 5 n / 64)`` and read the window constants."""
    from uncertis.measurement import (
        dft,
        hann_window,
        parseval_residual,
        window_constants,
    )

    out = load_fixtures()["FX-10-DFT"]["outputs"]
    x = [1.0 + 3.0 * math.cos(2.0 * math.pi * 5 * n / 64) for n in range(64)]
    spectrum = dft(x)
    constants = window_constants(hann_window(64))
    return Outcome(
        64,
        1,
        "transform",
        [
            _exact("X_0", spectrum[0].real, out["X_0"]),
            _exact("X_5", spectrum[5].real, out["X_5"]),
            _exact("parseval_residual", parseval_residual(x), out["parseval_residual"]),
            _exact(
                "hann_coherent_gain", constants.coherent_gain, out["hann_coherent_gain"]
            ),
            _exact("hann_enbw_bins", constants.enbw_bins, out["hann_enbw_bins"]),
        ],
    )


def _m09_psd_white(seed: int, sizes: dict[str, int]) -> Outcome:
    """Estimate the one-sided level and variance of white noise by Welch's method."""
    from uncertis.measurement import welch_psd

    fixture = load_fixtures()["FX-10-PSD-WHITE"]
    sigma, fs = fixture["inputs"]["sigma"], fixture["inputs"]["fs_Hz"]
    out = fixture["outputs"]
    length = 1024
    segments = max(4, sizes["draws"] // length)
    rng = random.Random(seed)
    x = [rng.gauss(0.0, sigma) for _ in range(length * segments)]
    spectrum = welch_psd(x, fs, segment_length=length)
    interior = spectrum.density[1 : length // 2]
    level = math.fsum(interior) / len(interior)
    level_oracle = out["psd_level_expected_units2_per_Hz"]
    return Outcome(
        len(x),
        len(x),
        "random draw",
        [
            Measured(
                "psd_level",
                level,
                level_oracle,
                level_oracle / math.sqrt(segments * len(interior)),
            ),
            Measured(
                "variance",
                spectrum.power,
                out["variance"],
                out["variance"] * math.sqrt(2.0 / len(x)),
            ),
        ],
        "non-overlapping segments; the MCSE of the level is the chi-square rule "
        "and ignores the window",
    )


# --- M11: correlated fusion (FX-11-COV-INTERSECTION, FX-02-SHARED-REF) ------------


def _m11_cov_intersection(seed: int, sizes: dict[str, int]) -> Outcome:
    """Fuse two estimates with covariance intersection (trace objective)."""
    from uncertis.measurement import covariance_intersection

    fixture = load_fixtures()["FX-11-COV-INTERSECTION"]
    out = fixture["outputs"]
    p1 = tuple(tuple(row) for row in fixture["inputs"]["P1"])
    p2 = tuple(tuple(row) for row in fixture["inputs"]["P2"])
    fused = covariance_intersection((0.0, 0.0), p1, (1.0, 1.0), p2)
    return Outcome(
        2,
        1,
        "fusion",
        [
            _exact("omega", fused.weight, out["omega"]),
            _exact("P_CI[0][0]", fused.covariance[0][0], out["P_CI"][0][0]),
            _exact("P_CI[1][1]", fused.covariance[1][1], out["P_CI"][1][1]),
            _exact("P_CI[0][1]", fused.covariance[0][1], out["P_CI"][0][1]),
            _exact(
                "P_independent[0][0]",
                fused.independent[0][0],
                out["P_if_independent"][0][0],
            ),
        ],
        "assuming independence halves the stated variance; CI keeps it at 1.6",
    )


def _m11_shared_reference(seed: int, sizes: dict[str, int]) -> Outcome:
    """Build the covariance of two readings that share a reference value."""
    from uncertis.uq import (
        MeasurementSource,
        SourceGraph,
        SourceObservation,
        SourceScope,
    )

    out = load_fixtures()["FX-02-SHARED-REF"]["outputs"]
    sources = [
        MeasurementSource("ref", 2.0, scope=SourceScope.REFERENCE, unit="K"),
        MeasurementSource("rep", 1.0, scope=SourceScope.OBSERVATION, unit="K"),
    ]
    observations = [
        SourceObservation("y1", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
        SourceObservation("y2", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
    ]
    graph = SourceGraph(sources, observations)
    naive = SourceGraph(
        [
            MeasurementSource("ref", 2.0, scope=SourceScope.OBSERVATION),
            MeasurementSource("rep", 1.0, scope=SourceScope.OBSERVATION),
        ],
        observations,
    )
    cov = graph.covariance()
    return Outcome(
        2,
        2,
        "graph evaluation",
        [
            _exact("cov[0][0]", cov[0][0], out["cov"][0][0]),
            _exact("cov[0][1]", cov[0][1], out["cov"][0][1]),
            _exact(
                "var_difference",
                graph.combination_variance([1.0, -1.0]),
                out["var_difference"],
            ),
            _exact("var_mean", graph.combination_variance([0.5, 0.5]), out["var_mean"]),
            _exact(
                "var_mean_if_independent",
                naive.combination_variance([0.5, 0.5]),
                out["var_mean_if_independent_assumed"],
            ),
        ],
        "treating the shared reference as independent understates var(mean) 4.5 -> 2.5",
    )


# --- M12: conformity (FX-14-JCGM106) -------------------------------------------------


def _m12_jcgm106(seed: int, sizes: dict[str, int]) -> Outcome:
    """Compute the conformance probabilities and global risks of JCGM 106."""
    from uncertis.engineering.risk import (
        conformance_probability,
        global_conformity_risks,
    )

    out = load_fixtures()["FX-14-JCGM106"]["outputs"]
    risks = global_conformity_risks(
        1500.0,
        0.12,
        0.04,
        lower=1499.8,
        upper=1500.2,
        accept_lower=1499.82,
        accept_upper=1500.18,
    )
    return Outcome(
        1,
        7,
        "closed-form evaluation",
        [
            _stored(
                "p_c_zener",
                conformance_probability(-5.47, 0.05, upper=-5.4),
                out["p_c_zener"],
            ),
            _stored(
                "p_c_container",
                conformance_probability(509.7, 8.6, lower=490.0),
                out["p_c_container"],
            ),
            _stored(
                "p_c_oil",
                conformance_probability(13.6, 1.8, lower=12.5, upper=16.3),
                out["p_c_oil"],
            ),
            _stored(
                "resistor_p_conform",
                risks.probability_conforming,
                out["resistor_p_conform"],
            ),
            _stored("resistor_RC", risks.consumer_risk, out["resistor_RC"]),
            _stored("resistor_RP", risks.producer_risk, out["resistor_RP"]),
            _stored(
                "resistor_P_accept", risks.probability_accept, out["resistor_P_accept"]
            ),
        ],
        "bearing examples (acceptance limit from a risk target) not run here",
    )


# --- M17: detection capability (FX-05-LOD-NORMAL, FX-05-LOD-POISSON) ------------


def _m17_normal(seed: int, sizes: dict[str, int]) -> Outcome:
    """Compute the critical signal and detection limit of a normal blank."""
    from uncertis.measurement import normal_detection_limits

    out = load_fixtures()["FX-05-LOD-NORMAL"]["outputs"]
    limits = normal_detection_limits(1.0, 2.0, alpha=0.05, beta=0.05)
    return Outcome(
        1,
        1,
        "closed-form evaluation",
        [
            _stored("y_C", limits.critical_signal, out["y_C"]),
            _stored("x_D", limits.minimum_detectable_value, out["x_D"]),
            _stored("net_x_C", limits.critical_value, out["net_x_C"]),
        ],
    )


def _m17_poisson(seed: int, sizes: dict[str, int]) -> Outcome:
    """Compute exact Poisson critical counts and the error of the normal rule."""
    from uncertis.measurement import poisson_critical_count

    out = load_fixtures()["FX-05-LOD-POISSON"]["outputs"]
    ten = poisson_critical_count(10.0, 0.05)
    four = poisson_critical_count(4.0, 0.05)
    return Outcome(
        1,
        2,
        "closed-form evaluation",
        [
            _exact("c_mean10", ten.critical_count, out["c"]),
            _stored(
                "alpha_actual_mean10", ten.false_positive, out["actual_false_positive"]
            ),
            _exact("c_mean4", four.critical_count, out["case_mean_4_c"]),
            _stored(
                "alpha_actual_mean4",
                four.false_positive,
                out["case_mean_4_actual_false_positive"],
            ),
            _stored(
                "normal_threshold_mean4",
                four.normal_threshold,
                out["case_mean_4_normal_threshold"],
            ),
            _stored(
                "alpha_normal_rule_mean4",
                four.normal_rule_false_positive,
                out["case_mean_4_normal_rule_false_positive"],
            ),
        ],
        "at mean 4 the normal rule's false-positive rate is 0.051, above 0.05",
    )


def _m17_achieved_rates(seed: int, sizes: dict[str, int]) -> Outcome:
    """Simulate the achieved alpha and beta of the normal detection limit."""
    from uncertis.measurement import normal_detection_limits

    inputs = load_fixtures()["FX-05-LOD-NORMAL"]["inputs"]
    limits = normal_detection_limits(
        inputs["s0"], inputs["slope"], alpha=inputs["alpha"], beta=inputs["beta"]
    )
    rng = random.Random(seed)
    draws = sizes["draws"]
    false_pos = sum(
        rng.gauss(0.0, inputs["s0"]) > limits.critical_signal for _ in range(draws)
    )
    false_neg = sum(
        rng.gauss(limits.detectable_signal, inputs["s0"]) <= limits.critical_signal
        for _ in range(draws)
    )
    return Outcome(
        draws,
        2 * draws,
        "random draw",
        [
            Measured(
                "achieved_alpha",
                false_pos / draws,
                inputs["alpha"],
                _binomial_error(inputs["alpha"], draws),
            ),
            Measured(
                "achieved_beta",
                false_neg / draws,
                inputs["beta"],
                _binomial_error(inputs["beta"], draws),
            ),
        ],
        "independent simulation of the stated detection limit",
    )


# --- M19: agreement and reliability (FX-06-ICC-SF1979, FX-06-KAPPA) ---------------


def _m19_icc(seed: int, sizes: dict[str, int]) -> Outcome:
    """Compute the mean squares and six intraclass correlations of SF 1979."""
    from uncertis.measurement import cronbach_alpha, intraclass_correlations

    fixture = load_fixtures()["FX-06-ICC-SF1979"]
    ratings = fixture["inputs"]["ratings_targets_by_judges"]
    out = fixture["outputs"]
    result = intraclass_correlations(ratings)
    measured = [
        _stored("BMS", result.bms, out["BMS"]),
        _stored("JMS", result.jms, out["JMS"]),
        _stored("EMS", result.ems, out["EMS"]),
        _stored("WMS", result.wms, out["WMS"]),
    ]
    for name in (
        "ICC(1,1)",
        "ICC(2,1)",
        "ICC(3,1)",
        "ICC(1,k)",
        "ICC(2,k)",
        "ICC(3,k)",
    ):
        measured.append(_stored(name, result.get(name).estimate, out[name]))
    measured.append(
        _stored(
            "cronbach_alpha",
            cronbach_alpha(ratings),
            out["cronbach_alpha_judges_as_items"],
        )
    )
    return Outcome(len(ratings), 1, "estimation", measured)


def _m19_kappa(seed: int, sizes: dict[str, int]) -> Outcome:
    """Compute Cohen's kappa (unweighted, linear, quadratic) and the CCC identity."""
    from uncertis.measurement import cohen_kappa, concordance_correlation

    fixture = load_fixtures()["FX-06-KAPPA"]
    table = fixture["inputs"]["table_raterA_rows_raterB_cols"]
    out = fixture["outputs"]
    plain = cohen_kappa(table)
    a: list[float] = []
    b: list[float] = []
    for i, row in enumerate(table):
        for j, count in enumerate(row):
            a += [float(i)] * int(count)
            b += [float(j)] * int(count)
    return Outcome(
        len(a),
        1,
        "estimation",
        [
            _stored("p_o", plain.raw_agreement, out["p_o"]),
            _stored("p_e", plain.chance_agreement, out["p_e"]),
            _stored("kappa", plain.kappa, out["kappa"]),
            _stored(
                "kappa_linear",
                cohen_kappa(table, weights="linear").kappa,
                out["kappa_linear"],
            ),
            _stored(
                "kappa_quadratic",
                cohen_kappa(table, weights="quadratic").kappa,
                out["kappa_quadratic"],
            ),
            _stored(
                "ccc_integer_scores",
                concordance_correlation(a, b),
                out["ccc_of_integer_scores"],
            ),
        ],
    )


# --- M20: scale-type meaningfulness (FX-02-ORDINAL-FLIP, FX-02-UNIT-COV) ------------


def _m20_ordinal_flip(seed: int, sizes: dict[str, int]) -> Outcome:
    """Show the mean order flipping under an admissible ordinal relabelling."""
    from uncertis.core import meaningfulness
    from uncertis.measurement import independence_count

    fixture = load_fixtures()["FX-02-ORDINAL-FLIP"]
    a, b = fixture["inputs"]["A"], fixture["inputs"]["B"]
    relabel = {int(k): v for k, v in fixture["inputs"]["map"].items()}
    out = fixture["outputs"]
    mapped_a = [relabel[v] for v in a]
    mapped_b = [relabel[v] for v in b]
    raw = independence_count([a, b])
    flipped = independence_count([mapped_a, mapped_b])
    pairs = (
        "row_reversals",
        "row_tie_mismatches",
        "column_reversals",
        "column_tie_mismatches",
    )
    measured = [
        _stored("mean_A", statistics.fmean(a), out["mean_A"]),
        _stored("mean_B", statistics.fmean(b), out["mean_B"]),
        _stored("mean_A_mapped", statistics.fmean(mapped_a), out["mean_A_mapped"]),
        _stored("mean_B_mapped", statistics.fmean(mapped_b), out["mean_B_mapped"]),
        _stored("median_A", statistics.median(a), out["median_A"]),
        _stored("median_B", statistics.median(b), out["median_B"]),
        _flag(
            "mean_meaningful_on_ordinal",
            meaningfulness("mean", "ordinal").meaningful,
            False,
        ),
        _flag(
            "median_meaningful_on_ordinal",
            meaningfulness("median", "ordinal").meaningful,
            True,
        ),
    ]
    measured += [
        _exact(f"invariant_{name}", getattr(flipped, name), getattr(raw, name))
        for name in pairs
    ]
    return Outcome(
        len(a),
        2,
        "scale diagnostic",
        measured,
        "the mean order flips under 5 -> 3 while every order count is unchanged; "
        "means and medians use plain arithmetic, the diagnostics are library calls",
    )


def _m20_unit_covariance(seed: int, sizes: dict[str, int]) -> Outcome:
    """Convert a covariance between units and check the offset-unit rule."""
    from uncertis.core import convert_covariance, convert_value

    fixture = load_fixtures()["FX-02-UNIT-COV"]
    out = fixture["outputs"]
    cov = fixture["inputs"]["cov_Pa2"]
    scaled = convert_covariance(cov, ["Pa", "Pa"], ["kPa", "kPa"])
    shifted = convert_covariance(((0.04,),), ["degC"], ["K"])
    return Outcome(
        2,
        3,
        "unit conversion",
        [
            _exact("cov_kPa2[0][0]", scaled[0][0], out["cov_kPa2"][0][0]),
            _exact("cov_kPa2[0][1]", scaled[0][1], out["cov_kPa2"][0][1]),
            _exact("cov_kPa2[1][1]", scaled[1][1], out["cov_kPa2"][1][1]),
            _exact(
                "corr_unchanged",
                scaled[0][1] / math.sqrt(scaled[0][0] * scaled[1][1]),
                out["corr_unchanged"],
            ),
            _exact(
                "degC_mean_20_to_K",
                convert_value(20.0, "degC", "K"),
                out["degC_mean_20_to_K"],
            ),
            _exact("degC_variance_to_K", shifted[0][0], out["degC_variance_0.04_to_K"]),
        ],
    )


# --- M21: alignment and missingness (FX-09-INTERP-COV, FX-09-PAIRWISE-NONPSD) --------


def _m21_interpolation(seed: int, sizes: dict[str, int]) -> Outcome:
    """Propagate covariance through linear interpolation with a shared term."""
    from uncertis.measurement import interpolate_with_covariance

    fixture = load_fixtures()["FX-09-INTERP-COV"]
    inp, out = fixture["inputs"], fixture["outputs"]
    cov = [
        [inp["sd_1"] ** 2, inp["rho"] * inp["sd_1"] * inp["sd_2"]],
        [inp["rho"] * inp["sd_1"] * inp["sd_2"], inp["sd_2"] ** 2],
    ]
    weight = inp["weight_on_second"]
    shared = inp["u_shared_calibration"] ** 2
    result = interpolate_with_covariance(
        [0.0, 1.0], [1.0, 2.0], cov, [weight], shared_variance=shared
    )
    ignored = interpolate_with_covariance(
        [0.0, 1.0],
        [1.0, 2.0],
        [[inp["sd_1"] ** 2, 0.0], [0.0, inp["sd_2"] ** 2]],
        [weight],
    )
    return Outcome(
        2,
        2,
        "interpolation",
        [
            _exact(
                "variance_interpolated",
                result.covariance[0][0],
                out["variance_interpolated"],
            ),
            _exact("shared_part", result.shared_variance, out["shared_part"]),
            _exact(
                "variance_if_ignored",
                ignored.covariance[0][0],
                out["variance_if_independent_and_no_shared"],
            ),
        ],
        "ignoring correlation and the shared term gives 0.0956 instead of 0.1581",
    )


def _m21_interpolation_simulation(seed: int, sizes: dict[str, int]) -> Outcome:
    """Simulate the interpolated value and compare its variance with the oracle."""
    fixture = load_fixtures()["FX-09-INTERP-COV"]
    inp = fixture["inputs"]
    oracle = fixture["outputs"]["variance_interpolated"]
    rng = random.Random(seed)
    w = inp["weight_on_second"]
    rho = inp["rho"]
    values = []
    for _ in range(sizes["draws"]):
        z1, z2 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
        e1 = inp["sd_1"] * z1
        e2 = inp["sd_2"] * (rho * z1 + math.sqrt(1.0 - rho * rho) * z2)
        values.append(
            (1.0 - w) * e1 + w * e2 + rng.gauss(0.0, inp["u_shared_calibration"])
        )
    draws = len(values)
    return Outcome(
        draws,
        draws,
        "random draw",
        [
            Measured(
                "variance_interpolated",
                statistics.variance(values),
                oracle,
                oracle * math.sqrt(2.0 / (draws - 1)),
            )
        ],
        "independent simulation; the MCSE of a variance assumes normal draws",
    )


def _m21_pairwise(seed: int, sizes: dict[str, int]) -> Outcome:
    """Detect the non-PSD pairwise-deletion correlation matrix of the fixture."""
    from uncertis.measurement import check_covariance, pairwise_correlation

    fixture = load_fixtures()["FX-09-PAIRWISE-NONPSD"]
    out = fixture["outputs"]
    result = pairwise_correlation(fixture["inputs"]["data_rows"])
    check = check_covariance(result.matrix)
    measured = [
        _exact("r12", result.matrix[0][1], out["r12"]),
        _exact("r23", result.matrix[1][2], out["r23"]),
        _exact("r13", result.matrix[0][2], out["r13"]),
        _flag(
            "positive_semidefinite",
            check.positive_semidefinite,
            out["min_eigenvalue"] >= 0.0,
        ),
    ]
    measured += [
        _exact(f"eigenvalue[{k}]", value, out["eigenvalues"][k])
        for k, value in enumerate(check.eigenvalues)
    ]
    return Outcome(
        len(fixture["inputs"]["data_rows"]),
        1,
        "matrix check",
        measured,
        "pairwise deletion yields a matrix with eigenvalue -1; no repair is applied",
    )


# --- M22: interpretation under measurement error (FX-13-*) ---------------------------


def _m22_attenuation(seed: int, sizes: dict[str, int]) -> Outcome:
    """Compute the reliability ratio, naive slope and SIMEX extrapolants."""
    from uncertis.measurement import (
        attenuated_slope,
        reliability_ratio,
        simex_extrapolate,
    )

    fixture = load_fixtures()["FX-13-ATTENUATION"]
    inp, out = fixture["inputs"], fixture["outputs"]
    lambdas = inp["simex_lambdas"]
    curve = [
        attenuated_slope(inp["beta"], inp["var_x"], inp["var_u"], lam)
        for lam in lambdas
    ]
    quadratic = simex_extrapolate(lambdas, curve, degree=2)
    return Outcome(
        len(lambdas),
        len(lambdas) + 2,
        "evaluation",
        [
            _exact(
                "reliability_ratio",
                reliability_ratio(inp["var_x"], inp["var_u"]),
                out["reliability_ratio"],
            ),
            _exact("naive_slope", curve[0], out["naive_slope_expected"]),
            _stored(
                "simex_quadratic_at_minus_1",
                quadratic,
                out["simex_quadratic_at_minus_1"],
            ),
            _exact(
                "simex_exact_at_minus_1",
                attenuated_slope(inp["beta"], inp["var_x"], inp["var_u"], -1.0),
                out["simex_exact_at_minus_1"],
            ),
        ],
        "the quadratic extrapolant (1.94) misses the true slope 2; "
        "the gap is the sensitivity to the extrapolant",
    )


def _m22_equivalence(seed: int, sizes: dict[str, int]) -> Outcome:
    """Run the TOST summary: not different, but not equivalent either."""
    from uncertis.measurement import equivalence_from_summary

    fixture = load_fixtures()["FX-13-NOT-EQUIVALENT"]
    inp, out = fixture["inputs"], fixture["outputs"]
    result = equivalence_from_summary(
        inp["difference"], inp["se"], inp["margin"], alpha=inp["alpha"]
    )
    return Outcome(
        1,
        1,
        "test",
        [
            _stored("p_two_sided", result.p_two_sided, out["p_two_sided"]),
            _stored("interval_lower", result.interval[0], out["tost_90pct_ci"][0]),
            _stored("interval_upper", result.interval[1], out["tost_90pct_ci"][1]),
            _flag("equivalent", result.equivalent, out["equivalent"]),
        ],
        "p = 0.74 (no difference found) does not establish equivalence",
    )


# --- M23: calibration value and recalibration (FX-14-CAL-VS-REPEATS, FX-15-DRIFT-OOT)


def _m23_calibration_value(seed: int, sizes: dict[str, int]) -> Outcome:
    """Rank ten repeats against two repeats plus one calibration by net value."""
    from uncertis.engineering.risk import (
        effective_noise_variance,
        normal_prior_value_of_information,
    )

    fixture = load_fixtures()["FX-14-CAL-VS-REPEATS"]
    inp, out = fixture["inputs"], fixture["outputs"]
    r_a = effective_noise_variance(
        10, inp["repeat_noise_var"], inp["shared_offset_var"]
    )
    r_b = effective_noise_variance(
        2,
        inp["repeat_noise_var"],
        inp["shared_offset_var"],
        calibrations=1,
        calibration_variance=inp["calibration_noise_var"],
    )
    cost_a = 10 * inp["cost_per_repeat"]
    cost_b = 2 * inp["cost_per_repeat"] + inp["cost_per_calibration"]
    a = normal_prior_value_of_information(
        inp["prior_mean"], inp["prior_var"], r_a, lambda q: q, cost=cost_a
    )
    b = normal_prior_value_of_information(
        inp["prior_mean"], inp["prior_var"], r_b, lambda q: q, cost=cost_b
    )
    return Outcome(
        2,
        2,
        "value evaluation",
        [
            _stored("r_eff_A", r_a, out["r_eff_A"]),
            _stored("r_eff_B", r_b, out["r_eff_B"]),
            _stored("EVSI_A", a.evsi, out["EVSI_A"]),
            _stored("EVSI_B", b.evsi, out["EVSI_B"]),
            _stored("net_A", a.net_value, out["net_A"]),
            _stored("net_B", b.net_value, out["net_B"]),
            _flag(
                "B_ranks_first", b.net_value > a.net_value, out["net_B"] > out["net_A"]
            ),
        ],
    )


def _m23_drift(seed: int, sizes: dict[str, int]) -> Outcome:
    """Compute out-of-tolerance probabilities and the longest safe interval."""
    from uncertis.measurement import LinearDriftModel, recalibration_interval

    fixture = load_fixtures()["FX-15-DRIFT-OOT"]
    inp, out = fixture["inputs"], fixture["outputs"]
    model = LinearDriftModel(
        inp["initial_bias_sd"],
        inp["drift_mean_per_month"],
        inp["drift_sd_per_month"],
        inp["tolerance"],
    )
    measured = [
        _stored(
            f"P_oot_month_{month}",
            model.out_of_tolerance_probability(float(month)),
            value,
        )
        for month, value in out["P_oot_by_month"].items()
    ]
    recommendation = recalibration_interval(
        model, risk_limit=0.05, candidates=range(1, 25), policy_maximum=24.0
    )
    measured.append(
        _exact(
            "longest_interval_months",
            float(recommendation.interval or 0),
            float(out["longest_interval_with_P_oot_le_0.05_months"]),
        )
    )
    return Outcome(
        24,
        len(out["P_oot_by_month"]) + 24,
        "risk evaluation",
        measured,
        "interval chosen by the risk limit 0.05, not by the 24-month policy maximum",
    )


# --- Helpers shared by the rows M06, M15 and M16 -----------------------------


_SHARED: dict[Any, Any] = {}
_LABS: dict[str, Any] = {}


def _shared(key: Any, factory: Callable[[], Any]) -> Any:
    """Return a value computed once per run, so a negative case reuses a record.

    The cache is cleared at the start of :func:`run_rows`; only stochastic
    cases use it, so the timed repeats of a deterministic case stay honest.
    """
    if key not in _SHARED:
        _SHARED[key] = factory()
    return _SHARED[key]


def _lab(name: str) -> Any:
    """Import ``examples/<name>.py`` as a module without running its report."""
    import importlib.util

    if name not in _LABS:
        path = ROOT / "examples" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"_bench_{name}", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _LABS[name] = module
    return _LABS[name]


def _check_path_digest(fixture: dict[str, Any], path: Path) -> str:
    """Refuse a data file whose SHA-256 differs from the fixture's; return it."""
    expected = fixture["inputs"]["sha256"]
    actual = file_digest(path)
    if actual != expected:
        raise ValueError(f"{path.name}: SHA-256 {actual} differs from fixture")
    return actual


def _text_stored(quantity: str, estimate: float, text: str) -> Measured:
    """Return a quantity scored against a decimal printed as ``text``."""
    decimals = len(text.split(".")[1]) if "." in text else 0
    value = float(text)
    return Measured(quantity, estimate, value, floor=0.5 * 10.0**-decimals / abs(value))


def _dot(u: Sequence[float], v: Sequence[float]) -> float:
    """Return the inner product of two equal-length sequences."""
    return math.fsum(a * b for a, b in zip(u, v, strict=True))


def _columns(rows: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the columns of a row-major table."""
    return [[row[j] for row in rows] for j in range(len(rows[0]))]


# --- M06: DOE (FX-07-*) ------------------------------------------------------

_EDDY_TERMS = {
    "Mean": "I",
    "X1": "A",
    "X2": "B",
    "X3": "C",
    "X1*X2": "AB",
    "X1*X3": "AC",
    "X2*X3": "BC",
    "X1*X2*X3": "ABC",
}


def _m06_eddy(seed: int, sizes: dict[str, int]) -> Outcome:
    """Fit the NIST eddy-current 2^3 factorial: coefficients, effects, SDs."""
    from uncertis.measurement.design import full_factorial, two_level_effects

    fixture = load_fixtures()["FX-07-NIST-EDDY"]
    out = fixture["outputs"]
    fit = two_level_effects(full_factorial(3), fixture["inputs"]["y_ohm"], "ABC")
    measured = [
        _stored(f"coefficient[{name}]", fit.coefficients[_EDDY_TERMS[name]], value)
        for name, value in out["coefficients"].items()
    ]
    measured += [
        _stored(f"effect[{name}]", fit.effects[_EDDY_TERMS[name]], value)
        for name, value in out["effects_high_minus_low"].items()
    ]
    sequence = out["residual_sd_sequence"]
    measured += [
        _stored(f"residual_sd[{k + 1}]", fit.residual_sd_sequence[k], value)
        for k, value in enumerate(sequence)
    ]
    return Outcome(8, 1, "fit", measured, "coefficient and effect are named apart")


def _m06_eddy_negative(seed: int, sizes: dict[str, int]) -> Outcome:
    """Read the regression coefficient as the high-minus-low effect (a trap)."""
    from uncertis.measurement.design import full_factorial, two_level_effects

    fixture = load_fixtures()["FX-07-NIST-EDDY"]
    effects = fixture["outputs"]["effects_high_minus_low"]
    fit = two_level_effects(full_factorial(3), fixture["inputs"]["y_ohm"], "ABC")
    measured = [
        _stored(
            f"coefficient_as_effect[{name}]", fit.coefficients[_EDDY_TERMS[name]], value
        )
        for name, value in effects.items()
    ]
    return Outcome(
        8,
        1,
        "fit",
        measured,
        "negative case: the handbook table lists coefficients under an effect "
        "heading; the effect is twice the coefficient",
    )


def _m06_fraction(seed: int, sizes: dict[str, int]) -> Outcome:
    """Build the 2^(4-1) design with D = ABC and check relation and aliases."""
    from uncertis.measurement.design import fractional_factorial, two_level_effects

    out = load_fixtures()["FX-07-FRAC-2-4-1"]["outputs"]
    design = fractional_factorial(3, {"D": "ABC"})
    matching = sum(
        design.aliases(effect) == ("+" + alias,)
        for effect, alias in out["alias_pairs"].items()
    )
    refused = False
    try:
        two_level_effects(
            design.rows, [float(i) for i in range(8)], design.factors, ["A", "AB", "CD"]
        )
    except ValueError:
        refused = True
    return Outcome(
        len(design.rows),
        1,
        "design",
        [
            _exact("resolution", float(design.resolution), float(out["resolution"])),
            _exact(
                "alias_pairs_matching", float(matching), float(len(out["alias_pairs"]))
            ),
            _flag(
                "defining_relation",
                design.defining_relation() == out["defining_relation"],
                True,
            ),
            _flag("aliased_terms_refused", refused, True),
        ],
    )


def _m06_fraction_negative(seed: int, sizes: dict[str, int]) -> Outcome:
    """Read a main effect from a resolution III half fraction (a trap)."""
    from uncertis.measurement.design import fractional_factorial, two_level_effects

    design = fractional_factorial(2, {"C": "AB"})
    response = [2.0 * row[0] * row[1] for row in design.rows]
    fit = two_level_effects(design.rows, response, design.factors, ["A", "B", "C"])
    return Outcome(
        len(design.rows),
        1,
        "design",
        [_exact("effect_C_main_effects_only", fit.effects["C"], 0.0)],
        "negative case: a planted AB interaction of size 2 appears as the main "
        "effect of C = AB (effect 4); the true effect of C is 0",
    )


def _m06_plackett_burman(seed: int, sizes: dict[str, int]) -> Outcome:
    """Check the 12-run Plackett-Burman design: orthogonality and aliasing."""
    from uncertis.measurement.design import plackett_burman_12

    out = load_fixtures()["FX-07-PB12"]["outputs"]
    rows = plackett_burman_12()
    cols = _columns(rows)
    gram = max(
        abs(_dot(cols[i], cols[j]) - (12.0 if i == j else 0.0))
        for i in range(11)
        for j in range(11)
    )
    ab = [a * b for a, b in zip(cols[0], cols[1], strict=True)]
    correlations = [_dot(ab, cols[j]) / 12.0 for j in range(2, 11)]
    low, high = out["AB_correlation_with_other_main_effects"]
    return Outcome(
        len(rows),
        1,
        "design",
        [
            _exact("runs", float(len(rows)), 12.0),
            _exact("max_abs_XtX_minus_12I", gram, 0.0),
            _stored("AB_correlation_min", min(correlations), low),
            _stored("AB_correlation_max", max(correlations), high),
        ],
    )


def _m06_plackett_burman_negative(seed: int, sizes: dict[str, int]) -> Outcome:
    """Treat the main-effect columns as orthogonal to interactions (a trap)."""
    from uncertis.measurement.design import plackett_burman_12

    cols = _columns(plackett_burman_12())
    ab = [a * b for a, b in zip(cols[0], cols[1], strict=True)]
    worst = max(abs(_dot(ab, cols[j])) / 12.0 for j in range(2, 11))
    return Outcome(
        12,
        1,
        "design",
        [_exact("max_abs_AB_correlation_with_mains", worst, 0.0)],
        "negative case: main effects are orthogonal to each other and not to "
        "two-factor interactions (correlation 1/3)",
    )


def _m06_definitive_screening(seed: int, sizes: dict[str, int]) -> Outcome:
    """Build the six-factor definitive screening design and check orthogonality."""
    import itertools

    from uncertis.measurement.design import (
        definitive_screening,
        paley_conference_matrix,
    )

    out = load_fixtures()["FX-07-DSD-6"]["outputs"]
    c = paley_conference_matrix(6)
    deviation = max(
        abs(sum(r[i] * r[j] for r in c) - (5 if i == j else 0))
        for i in range(6)
        for j in range(6)
    )
    rows = definitive_screening(6)
    stored = max(
        abs(a - b)
        for row, ref in zip(rows, out["design"], strict=True)
        for a, b in zip(row, ref, strict=True)
    )
    main = _columns(rows)
    quad = [[v * v for v in col] for col in main]
    inter = [
        [a * b for a, b in zip(main[i], main[j], strict=True)]
        for i, j in itertools.combinations(range(6), 2)
    ]
    return Outcome(
        len(rows),
        1,
        "design",
        [
            _exact("runs", float(len(rows)), float(out["runs"])),
            _exact("max_abs_CtC_minus_5I", float(deviation), 0.0),
            _exact("max_abs_difference_from_fixture_design", float(stored), 0.0),
            _exact(
                "max_abs_main_main",
                max(
                    abs(_dot(main[i], main[j]))
                    for i, j in itertools.combinations(range(6), 2)
                ),
                0.0,
            ),
            _exact(
                "max_abs_main_quadratic",
                max(abs(_dot(m, q)) for m in main for q in quad),
                0.0,
            ),
            _exact(
                "max_abs_main_interaction",
                max(abs(_dot(m, t)) for m in main for t in inter),
                0.0,
            ),
        ],
    )


def _m06_definitive_screening_negative(seed: int, sizes: dict[str, int]) -> Outcome:
    """Treat the quadratic effects of the screening design as orthogonal."""
    import itertools

    from uncertis.measurement.design import definitive_screening

    rows = definitive_screening(6)
    quad = [[v * v for v in col] for col in _columns(rows)]
    centred = [[v - math.fsum(col) / len(col) for v in col] for col in quad]
    worst = max(
        abs(_dot(a, b)) / math.sqrt(_dot(a, a) * _dot(b, b))
        for a, b in itertools.combinations(centred, 2)
    )
    return Outcome(
        len(rows),
        1,
        "design",
        [_exact("max_abs_correlation_quadratic_columns", worst, 0.0)],
        "negative case: the design separates main effects from quadratic and "
        "interaction effects, not the quadratic effects from each other",
    )


def _rotatability_gap(design: Sequence[Sequence[float]]) -> float:
    """Return ``|sum x1^4 - 3 sum x1^2 x2^2| / sum x1^4`` of a design."""
    m4 = math.fsum(r[0] ** 4 for r in design)
    m22 = math.fsum(r[0] ** 2 * r[1] ** 2 for r in design)
    return abs(m4 - 3.0 * m22) / m4


def _m06_response_surface(seed: int, sizes: dict[str, int]) -> Outcome:
    """Count the points of central composite and Box-Behnken designs (k = 3)."""
    from uncertis.measurement.design import box_behnken, central_composite

    out = load_fixtures()["FX-07-CCD-BBD"]["outputs"]
    ccd = central_composite(3, center_points=0)
    face = central_composite(3, alpha="face", center_points=2)
    bbd = box_behnken(3, center_points=3)
    axial = ccd[out["ccd_factorial"] :]
    alpha = max(max(abs(v) for v in row) for row in axial)
    return Outcome(
        len(ccd),
        1,
        "design",
        [
            _exact(
                "ccd_factorial",
                float(len(ccd) - len(axial)),
                float(out["ccd_factorial"]),
            ),
            _exact("ccd_axial", float(len(axial)), float(out["ccd_axial"])),
            _stored("alpha_rotatable", alpha, out["alpha_rotatable"]),
            _exact(
                "alpha_face_centred",
                max(max(abs(v) for v in row) for row in face),
                float(out["alpha_face_centred"]),
            ),
            _exact(
                "bbd_edge_points", float(len(bbd) - 3), float(out["bbd_edge_points"])
            ),
            Measured("rotatability_gap", _rotatability_gap(ccd), 0.0, floor=0.0),
        ],
        "rotatability gap is |sum x^4 - 3 sum x^2 y^2| / sum x^4",
    )


def _m06_response_surface_negative(seed: int, sizes: dict[str, int]) -> Outcome:
    """Call the face-centred composite design rotatable (a trap)."""
    from uncertis.measurement.design import central_composite

    face = central_composite(3, alpha="face", center_points=2)
    return Outcome(
        len(face),
        1,
        "design",
        [_exact("rotatability_gap_face_centred", _rotatability_gap(face), 0.0)],
        "negative case: alpha = 1 keeps the design inside the cube and loses "
        "rotatability (the rotatable alpha is 8^(1/4))",
    )


def _m06_lenth(seed: int, sizes: dict[str, int]) -> Outcome:
    """Compute Lenth's pseudo standard error, margins and the active effects."""
    from uncertis.measurement.design import lenth_test

    fixture = load_fixtures()["FX-07-LENTH"]
    out = fixture["outputs"]
    result = lenth_test(fixture["inputs"]["contrasts"])
    return Outcome(
        len(fixture["inputs"]["contrasts"]),
        1,
        "test",
        [
            _stored("s0", result.s0, out["s0"]),
            _stored("PSE", result.pse, out["PSE"]),
            _exact("df", result.dof, out["df"]),
            _stored("ME", result.margin_of_error, out["ME"]),
            _stored("SME", result.simultaneous_margin_of_error, out["SME"]),
            _stored("gamma", result.gamma, out["gamma"]),
            _exact(
                "active_count",
                float(len(result.active)),
                float(len(out["active_by_SME"])),
            ),
        ],
    )


def _m06_lenth_negative(seed: int, sizes: dict[str, int]) -> Outcome:
    """Run Lenth's test without effect sparsity: 8 of 15 contrasts active."""
    from uncertis.measurement.design import lenth_test

    rng = random.Random(3)
    contrasts = [5.0 + rng.gauss(0, 0.3) for _ in range(8)] + [
        rng.gauss(0, 0.3) for _ in range(7)
    ]
    result = lenth_test(contrasts)
    return Outcome(
        15,
        1,
        "test",
        [_exact("active_count_dense", float(len(result.active)), 8.0)],
        "negative case: the pseudo standard error is inflated when half of the "
        "contrasts are active, so fewer than the 8 planted effects are found",
    )


# --- M06 pure error (FX-07-NIST-EDDY, FX-07-CCD-BBD) ---------------------------

#: Constructed half-differences of the two replicates of the eddy-current
#: factorial: replicate 1 is ``y + d`` and replicate 2 is ``y - d``, so every
#: pair has mean ``y`` (the coefficients stay those of the handbook) and sum of
#: squares ``2 d^2`` about its mean. This is constructed data, not a fixture.
_EDDY_REPLICATE_OFFSETS = (0.02, -0.03, 0.05, -0.01, 0.04, -0.02, 0.03, -0.04)
#: Constructed centre-run deviations of the replicated central composite design.
_CCD_CENTRE_OFFSETS = (0.3, -0.1, -0.2, 0.0)
#: Standard deviation of the simulated runs of the pure-error simulation.
_PURE_ERROR_SIGMA = 0.5


def _replicate_groups(rows: Sequence[Sequence[float]]) -> list[list[int]]:
    """Return the run indices of each distinct setting, in order of appearance."""
    groups: dict[tuple[float, ...], list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(tuple(float(v) for v in row), []).append(index)
    return list(groups.values())


def _pure_error(
    groups: Sequence[Sequence[int]], y: Sequence[float]
) -> tuple[float, int]:
    """Return the pure-error sum of squares and degrees of freedom.

    The sum of squares is that of the responses about the mean of their own
    setting; the degrees of freedom are the runs minus the distinct settings.
    An unreplicated design returns ``(0.0, 0)``: it has no pure error.
    """
    total = 0.0
    for members in groups:
        mean = math.fsum(y[i] for i in members) / len(members)
        total += math.fsum((y[i] - mean) ** 2 for i in members)
    return total, sum(len(members) for members in groups) - len(groups)


def _main_effects_rss(rows: Sequence[Sequence[float]], y: Sequence[float]) -> float:
    """Return the residual sum of squares of the main-effects model of a 2^3 design."""
    from uncertis.measurement.design import two_level_effects

    fit = two_level_effects(rows, y, "ABC", ["A", "B", "C"])
    return math.fsum(
        (
            y[i]
            - fit.coefficients["I"]
            - math.fsum(fit.coefficients[t] * rows[i][j] for j, t in enumerate("ABC"))
        )
        ** 2
        for i in range(len(rows))
    )


def _m06_pure_error_replicated(seed: int, sizes: dict[str, int]) -> Outcome:
    """Split the residual of a replicated eddy-current 2^3 into pure error and fit.

    The 16 runs are the handbook responses plus and minus constructed offsets,
    so the pure error is known (``2 sum d^2`` on 8 degrees of freedom) and, for
    the main-effects model, the lack of fit is ``16`` times the sum of squared
    dropped handbook coefficients on 4 degrees of freedom (derived here:
    orthogonal columns).
    """
    from uncertis.measurement.design import full_factorial, two_level_effects

    fixture = load_fixtures()["FX-07-NIST-EDDY"]
    stored = fixture["outputs"]["coefficients"]
    base = fixture["inputs"]["y_ohm"]
    offsets = _EDDY_REPLICATE_OFFSETS
    rows = full_factorial(3) * 2
    y = [b + d for b, d in zip(base, offsets, strict=True)] + [
        b - d for b, d in zip(base, offsets, strict=True)
    ]
    fit = two_level_effects(rows, y, "ABC")
    measured = [
        _stored(f"coefficient[{name}]", fit.coefficients[_EDDY_TERMS[name]], value)
        for name, value in stored.items()
    ]
    sspe, dfpe = _pure_error(_replicate_groups(rows), y)
    sslof = _main_effects_rss(rows, y) - sspe
    dropped = [stored[name] for name in ("X1*X2", "X1*X3", "X2*X3", "X1*X2*X3")]
    sum_sq = math.fsum(c * c for c in dropped)
    sum_d2 = math.fsum(d * d for d in offsets)
    floor = 2.0 * max(half_unit_relative(c) for c in dropped)
    measured += [
        _exact("ss_pure_error", sspe, 2.0 * sum_d2),
        _exact("df_pure_error", float(dfpe), float(len(rows) - len(base))),
        _exact("ms_pure_error", sspe / dfpe, sum_d2 / 4.0),
        Measured("ss_lack_of_fit", sslof, 16.0 * sum_sq, floor=floor),
        _exact("df_lack_of_fit", float(len(rows) - 1 - 3 - dfpe), 4.0),
        Measured(
            "f_lack_of_fit",
            (sslof / 4.0) / (sspe / dfpe),
            16.0 * sum_sq / sum_d2,
            floor=floor,
        ),
    ]
    return Outcome(
        len(rows),
        1,
        "fit",
        measured,
        "constructed replicates; pure error, lack of fit and coefficients are "
        "named apart",
    )


def _m06_pure_error_unreplicated_negative(seed: int, sizes: dict[str, int]) -> Outcome:
    """Read the residual of an unreplicated 2^3 main-effects model as pure error."""
    from uncertis.measurement.design import full_factorial

    fixture = load_fixtures()["FX-07-NIST-EDDY"]
    base = fixture["inputs"]["y_ohm"]
    rows = full_factorial(3)
    sspe, dfpe = _pure_error(_replicate_groups(rows), base)
    residual_ms = _main_effects_rss(rows, base) / 4.0
    return Outcome(
        len(rows),
        1,
        "fit",
        [
            _exact("df_pure_error_unreplicated", float(dfpe), 0.0),
            _exact("ss_pure_error_unreplicated", sspe, 0.0),
            _exact(
                "ms_residual_as_pure_error",
                residual_ms,
                math.fsum(d * d for d in _EDDY_REPLICATE_OFFSETS) / 4.0,
            ),
        ],
        "negative case: an unreplicated design has no pure error (0 degrees of "
        "freedom); the residual of the main-effects model is mostly interaction "
        "(lack of fit) and far exceeds the pure error of the replicated runs",
    )


def _ccd_response(point: Sequence[float]) -> float:
    """Return a constructed noise-free quadratic response surface."""
    x1, x2, x3 = point
    return (
        10.0 + 2.0 * x1 - x2 + 0.5 * x3 + 1.5 * x1 * x1 - 0.5 * x2 * x3 + 0.25 * x3 * x3
    )


def _m06_pure_error_ccd_centre(seed: int, sizes: dict[str, int]) -> Outcome:
    """Count and score the pure error of a CCD with four centre runs.

    The run counts are the fixture's (8 factorial plus 6 axial) plus the
    centre runs; the pure error comes from the centre runs alone, with
    ``sum e^2 - (sum e)^2 / 4`` on 3 degrees of freedom (derived here).
    """
    from uncertis.measurement.design import central_composite

    out = load_fixtures()["FX-07-CCD-BBD"]["outputs"]
    centre = len(_CCD_CENTRE_OFFSETS)
    rows = central_composite(3, "rotatable", center_points=centre)
    y = [_ccd_response(r) for r in rows]
    for index, offset in enumerate(_CCD_CENTRE_OFFSETS):
        y[len(rows) - centre + index] += offset
    groups = _replicate_groups(rows)
    sspe, dfpe = _pure_error(groups, y)
    offsets = _CCD_CENTRE_OFFSETS
    expected_ss = math.fsum(e * e for e in offsets) - math.fsum(offsets) ** 2 / centre
    points = out["ccd_factorial"] + out["ccd_axial"]
    quadratic_terms = 1 + 3 + 3 + 3
    return Outcome(
        len(rows),
        1,
        "design",
        [
            _exact("runs", float(len(rows)), float(points + centre)),
            _exact("distinct_settings", float(len(groups)), float(points + 1)),
            _exact("df_pure_error", float(dfpe), float(centre - 1)),
            _exact("ss_pure_error", sspe, expected_ss),
            _exact("ms_pure_error", sspe / dfpe, expected_ss / (centre - 1)),
            _exact(
                "df_lack_of_fit_quadratic",
                float(len(groups) - quadratic_terms),
                float(len(rows) - quadratic_terms - (centre - 1)),
            ),
        ],
        "constructed response; the centre runs carry the only pure error",
    )


def _chi2_3_quantile(probability: float) -> float:
    """Return the chi-square(3) quantile by bisection on its closed-form cdf.

    The distribution function is ``erf(sqrt(x / 2)) - sqrt(2 x / pi) exp(-x / 2)``
    (derived here).
    """

    def cdf(x: float) -> float:
        return math.erf(math.sqrt(x / 2.0)) - math.sqrt(2.0 * x / math.pi) * math.exp(
            -x / 2.0
        )

    low, high = 0.0, 50.0
    for _ in range(200):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if cdf(mid) < probability else (low, mid)
    return 0.5 * (low + high)


def _m06_pure_error_simulation(seed: int, sizes: dict[str, int]) -> Outcome:
    """Check that the pure-error mean square is unbiased for sigma^2 and chi-square.

    Normal noise of standard deviation 0.5 is added to the 18 runs of the
    central composite design with four centre runs; the mean square of the
    pure error (3 degrees of freedom) averages ``sigma^2``, and
    ``SSPE / sigma^2`` is below the 0.95 quantile of chi-square(3) with
    probability 0.95.
    """
    from uncertis.measurement.design import central_composite

    rows = central_composite(3, "rotatable", center_points=4)
    groups = [g for g in _replicate_groups(rows) if len(g) > 1]
    runs = sizes["outer"]
    rng = random.Random(seed)
    sigma = _PURE_ERROR_SIGMA
    quantile = _chi2_3_quantile(0.95)
    values = []
    below = 0
    for _ in range(runs):
        noise = [rng.gauss(0.0, sigma) for _ in rows]
        sspe, dfpe = _pure_error(groups, noise)
        values.append(sspe / dfpe)
        below += sspe / sigma**2 <= quantile
    mean = statistics.fmean(values)
    mcse = statistics.stdev(values) / math.sqrt(runs)
    rate = below / runs
    return Outcome(
        runs,
        runs,
        "replicate",
        [
            Measured("mean_ms_pure_error", mean, sigma**2, mcse=mcse),
            Measured(
                "share_below_chi2_95", rate, 0.95, mcse=_binomial_error(rate, runs)
            ),
        ],
        "oracle sigma^2 = 0.25 and 0.95; the standard errors are empirical",
    )


# --- M13: digital certificate (pinned public PTB sample) ----------------------


def _m13_dcc_sample(seed: int, sizes: dict[str, int]) -> Outcome:
    """Read the pinned PTB mass-set certificate and score what was read.

    The certificate has no licence statement and is not part of the
    repository. The case runs only when ``UNCERTIS_DCC_SAMPLE`` names a copy
    whose SHA-256 equals :data:`DCC_SAMPLE_SHA256`; the expected numbers are the
    ones printed in that file (decimal text compared as written).
    """
    import os

    from uncertis.measurement import read_dcc, read_dcc_file, write_dcc

    location = os.environ.get(DCC_SAMPLE_VARIABLE)
    if not location:
        raise NotRun(f"not run: sample not supplied ({DCC_SAMPLE_VARIABLE} is not set)")
    path = Path(location)
    if not path.is_file():
        raise NotRun(f"not run: sample not supplied ({DCC_SAMPLE_VARIABLE} is no file)")
    digest = file_digest(path)
    if digest != DCC_SAMPLE_SHA256:
        raise ValueError(f"{path.name}: SHA-256 {digest} differs from the pinned one")
    document = read_dcc_file(path)
    two = {q.ref_type: q for q in document.select(subject="weightABC1234")}
    one = {q.ref_type: q for q in document.select(subject="weightABC5678")}
    again = read_dcc(write_dcc(document.quantities)).quantities
    measured = [
        _exact("quantities", float(len(document.quantities)), 14.0),
        _exact("skipped", float(document.skipped), 0.0),
        _exact("mass_2kg", two["basic_measuredValue"].value, float("2.00000020")),
        _exact(
            "U_2kg",
            two["basic_measuredValue"].expanded_uncertainty or math.nan,
            float("0.00000053"),
        ),
        _exact("k_2kg", two["basic_measuredValue"].coverage_factor or math.nan, 2.0),
        _exact(
            "p_2kg",
            two["basic_measuredValue"].coverage_probability or math.nan,
            0.95,
        ),
        _exact("mass_1kg", one["basic_measuredValue"].value, float("1.00000012")),
        _exact(
            "U_1kg",
            one["basic_measuredValue"].expanded_uncertainty or math.nan,
            float("0.00000030"),
        ),
        _exact("error_2kg", two["basic_measurementError"].value, float("0.0000002")),
        _exact("error_1kg", one["basic_measurementError"].value, float("0.0000001")),
        _flag("digest_matches", True, True),
        _flag(
            "round_trip_equal",
            [(q.value, q.expanded_uncertainty) for q in again]
            == [(q.value, q.expanded_uncertainty) for q in document.quantities],
            True,
        ),
    ]
    return Outcome(
        len(document.quantities),
        1,
        "certificate read",
        measured,
        f"sha256 {digest[:16]}... matches the pinned digest; schema "
        f"{document.schema_version}; the file is not part of the repository",
    )


# --- M15: real measurement data (FX-05-STRD-*, FX-06-NIST-NESTED) -------------


def _m15_strd(
    fixture_id: str, name: str, method: str
) -> Callable[[int, dict[str, int]], Outcome]:
    """Return a case fitting an observed StRD data file, with its provenance."""

    def run(seed: int, sizes: dict[str, int]) -> Outcome:
        """Fit the data set (deterministic) and score provenance and accuracy."""
        from uncertis.measurement import least_squares_fit, polynomial_calibration

        fixture = load_fixtures()[fixture_id]
        digest = _check_path_digest(fixture, STRD_FOLDER / name)
        text = (STRD_FOLDER / name).read_text(encoding="ascii")
        x, y = read_strd(name)
        degree = fixture["inputs"]["parameters"] - 1
        if method == "polynomial":
            fit = polynomial_calibration(x, y, degree)
            how = f"polynomial_calibration degree {degree}"
        else:
            design = [[v**p for p in range(degree + 1)] for v in x]
            fit = least_squares_fit(design, y, method="normal", scale_columns=False)
            how = "normal equations, columns unscaled"
        outcome = _strd_outcome(
            fixture,
            (fit.coefficients, fit.standard_errors, fit.residual_sd),
            len(x),
            1,
            f"{how}; sha256 {digest[:16]}... matches the fixture; the file is "
            "marked Observed Data",
        )
        outcome.measured += [
            _exact(
                "observations", float(len(x)), float(fixture["inputs"]["observations"])
            ),
            _flag("digest_matches", True, True),
            _flag("marked_observed_data", "Observed Data" in text, True),
        ]
        return outcome

    return run


def _read_mpc61() -> list[Any]:
    """Read the resistivity check-standard study as ``NestedReading`` records."""
    from uncertis.measurement import NestedReading

    path = ROADMAP_DATA / "external" / "nist" / "MPC61.DAT"
    readings = []
    for number, line in enumerate(path.read_text(encoding="ascii").splitlines()):
        fields = line.split()
        if number < 50 or len(fields) != 9:
            continue
        run, wafer, probe = (int(float(v)) for v in fields[:3])
        readings.append(
            NestedReading(run, wafer, probe, float(fields[7]), float(fields[8]))
        )
    return readings


def _m15_nested(seed: int, sizes: dict[str, int]) -> Outcome:
    """Compute the nested levels and probe biases of the NIST resistivity study."""
    from uncertis.measurement import gauge_biases, nested_levels

    fixture = load_fixtures()["FX-06-NIST-NESTED"]
    out = fixture["outputs"]
    path = ROADMAP_DATA / "external" / "nist" / "MPC61.DAT"
    digest = _check_path_digest(fixture, path)
    readings = _read_mpc61()
    probe = [r for r in readings if r.gauge == fixture["inputs"]["probe"]]
    levels = nested_levels(probe, repetitions=fixture["inputs"]["repetitions"])
    measured = [
        _stored("level1_run1", levels.level1[1], out["level1_run1_computed"]),
        _stored("level1_run2", levels.level1[2], out["level1_run2_computed"]),
        _stored(
            "level1_pooled", levels.level1["pooled"], out["level1_pooled_computed"]
        ),
        _exact("level1_df", float(levels.level1_dof), float(out["level1_df"])),
        _stored("level2_run1", levels.level2[1], out["level2_run1"]),
        _stored("level2_run2", levels.level2[2], out["level2_run2"]),
        _stored("level2_pooled", levels.level2["pooled"], out["level2_pooled"]),
        _exact("level2_df", float(levels.level2_dof), float(out["level2_df"])),
        _stored("level3_pooled", levels.level3, out["level3_pooled"]),
        _exact("level3_df", float(levels.level3_dof), float(out["level3_df"])),
    ]
    biases = gauge_biases(readings, fixture["inputs"]["probe"])
    for key, value in out["bias_2362"].items():
        wafer, run = key.split("_run")
        measured.append(_stored(f"bias[{key}]", biases[(int(wafer), int(run))], value))
    refused = False
    try:
        nested_levels(readings, repetitions=fixture["inputs"]["repetitions"])
    except ValueError:
        refused = True
    measured += [
        _exact("probe_readings", float(len(probe)), 60.0),
        _flag("digest_matches", True, True),
        _flag("mixed_gauges_refused", refused, True),
    ]
    return Outcome(
        len(probe),
        1,
        "analysis",
        measured,
        f"sha256 {digest[:16]}... matches the fixture; the printed level-1 values "
        "are not reproduced (see the negative case)",
    )


def _m15_nested_negative(seed: int, sizes: dict[str, int]) -> Outcome:
    """Score the handbook's printed level-1 values, which the data do not give."""
    from uncertis.measurement import nested_levels

    fixture = load_fixtures()["FX-06-NIST-NESTED"]
    printed = fixture["outputs"]["level1_printed_not_reproduced"]
    probe = [r for r in _read_mpc61() if r.gauge == fixture["inputs"]["probe"]]
    levels = nested_levels(probe, repetitions=fixture["inputs"]["repetitions"])
    return Outcome(
        len(probe),
        1,
        "analysis",
        [
            _exact("level1_run1_vs_printed", levels.level1[1], printed["run1"]),
            _exact("level1_run2_vs_printed", levels.level1[2], printed["run2"]),
            _exact(
                "level1_pooled_vs_printed", levels.level1["pooled"], printed["pooled"]
            ),
        ],
        "negative case (open discrepancy, kept): the printed 0.0658, 0.0758 and "
        "0.071 are about 0.974 times the root-mean-square values",
    )


# --- M16: thermal, IMU and modal laboratories ---------------------------------


def _m16_allan_white(seed: int, sizes: dict[str, int]) -> Outcome:
    """Overlapping Allan variance of white rate noise against sigma^2 / m."""
    from uncertis.measurement import (
        WhiteNoise,
        allan_deviation_interval,
        stability_estimate,
    )

    fixture = load_fixtures()["FX-10-ALLAN-WHITE"]
    expected = fixture["outputs"]["expected"]
    y = WhiteNoise(1.0).simulate(sizes["samples"], 1.0, random.Random(seed))
    measured = []
    for key, value in expected.items():
        m = int(key)
        interval = allan_deviation_interval(y, 1.0, m, alpha=0, confidence=0.95)
        estimate = stability_estimate(y, 1.0, m, "oavar")
        measured.append(
            Measured(
                f"AVAR(m={m})",
                estimate.variance,
                value,
                value * math.sqrt(2.0 / interval.edf),
            )
        )
    return Outcome(
        len(y),
        len(expected),
        "variance estimate",
        measured,
        "MCSE is sigma^2/m times sqrt(2/edf) with the SP 1065 white-FM degrees "
        "of freedom",
    )


def _m16_sp1065(seed: int, sizes: dict[str, int]) -> Outcome:
    """Run the IMU laboratory's SP 1065 check and generator on the fixture."""
    import re

    lab = _lab("imu_attitude_measurement_lab")
    fixture = load_fixtures()["FX-10-SP1065-SUITES"]
    deviation = lab.suite_deviation()
    stated = re.search(
        r"mean (\d\.\d+) and standard deviation (\d\.\d+)", fixture["independent_check"]
    )
    if stated is None:
        raise ValueError("fixture text does not give the generator mean and sd")
    data = lab.suite_generator()
    mean = math.fsum(data) / len(data)
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in data) / (len(data) - 1))
    return Outcome(
        len(data),
        35,
        "printed deviation",
        [
            _flag("max_relative_deviation_below_5e-7", deviation < 5e-7, True),
            _text_stored("generator_mean", mean, stated.group(1)),
            _text_stored("generator_sd", sd, stated.group(2)),
        ],
        f"largest relative difference from the 35 printed values {deviation:.3g}",
    )


def _m16_sp1065_negative(seed: int, sizes: dict[str, int]) -> Outcome:
    """Start the generator at n_1, and use the wrong estimator at m = 10."""
    import re

    from uncertis.measurement import stability_suite

    fixture = load_fixtures()["FX-10-SP1065-SUITES"]
    lab = _lab("imu_attitude_measurement_lab")
    data = lab.suite_generator()
    stated = re.search(r"mean (\d\.\d+) and standard", fixture["independent_check"])
    if stated is None:
        raise ValueError("fixture text does not give the generator mean")
    n = 1234567890
    shifted = []
    for _ in range(1000):
        n = 16807 * n % 2147483647
        shifted.append(n / 2147483647)
    suite = stability_suite(data, 1.0, 10)
    printed = fixture["outputs"]["1000_m10"]
    return Outcome(
        len(data),
        2,
        "estimate",
        [
            _exact(
                "generator_mean_from_n1",
                math.fsum(shifted) / 1000.0,
                float(stated.group(1)),
            ),
            _exact("ADEV_used_for_OADEV_m10", suite["ADEV"], printed["OADEV"]),
        ],
        "negative case: the 1000-point set starts with the seed n_0 (the mean "
        "from n_1 is 0.4893973); non-overlapping ADEV differs from OADEV at m = 10",
    )


def _m16_imu_gyro(seed: int, sizes: dict[str, int]) -> Outcome:
    """Characterize a simulated gyro by Allan analysis, then test a held-out filter."""
    from uncertis.core import RandomStream

    lab = _lab("imu_attitude_measurement_lab")

    def build() -> tuple[Any, Any, Any]:
        """Simulate the gyro, fit the noise model and run both filters."""
        stream = RandomStream(seed)
        record = lab.simulate_gyro(stream.child("gyro").generator())
        gyro = lab.characterize_gyro(record)
        sigma_n = lab.SIGMA_ACC / lab.GRAVITY
        truth = lab.GyroStarTrackerModel(
            lab.SIGMA_V, lab.SIGMA_U, sigma_n, lab.DT_FILTER
        )
        fitted = lab.GyroStarTrackerModel(
            gyro.sigma_v, gyro.sigma_u, sigma_n, lab.DT_FILTER
        )
        white = lab.GyroStarTrackerModel(
            gyro.sigma_v_white, lab.WHITE_ONLY_SIGMA_U, sigma_n, lab.DT_FILTER
        )
        runs = sizes["filter_runs"]
        good = lab.run_filter("fitted", fitted, truth, stream.child("holdout"), runs)
        bad = lab.run_filter("white only", white, truth, stream.child("holdout"), runs)
        return gyro, good, bad

    gyro, good, _ = _shared(("imu-gyro", seed, sizes["filter_runs"]), build)
    runs = sizes["filter_runs"]
    return Outcome(
        lab.GYRO_SAMPLES,
        3 + runs,
        "record or trajectory",
        [
            Measured(
                "sigma_v", gyro.sigma_v, gyro.sigma_v_expected, gyro.sigma_v_error
            ),
            Measured("sigma_u", gyro.sigma_u, lab.SIGMA_U, gyro.sigma_u_error),
            Measured("NEES_mean_fitted", good.nees_mean, 2.0, 2.0 / math.sqrt(runs)),
            _flag("held_out_consistent", good.consistent, True),
        ],
        "synthetic truth; held-out trajectories are independent of the record; "
        "the NEES mean has variance 4/runs",
    )


def _m16_imu_white_only(seed: int, sizes: dict[str, int]) -> Outcome:
    """Filter with a white-only gyro model on the same held-out trajectories."""
    runs = sizes["filter_runs"]
    key = ("imu-gyro", seed, runs)
    if key not in _SHARED:
        _m16_imu_gyro(seed, sizes)
    bad = _SHARED[key][2]
    return Outcome(
        _lab("imu_attitude_measurement_lab").GYRO_SAMPLES,
        runs,
        "trajectory",
        [
            Measured("NEES_mean_white_only", bad.nees_mean, 2.0, 2.0 / math.sqrt(runs)),
            _flag("held_out_consistent", bad.consistent, True),
        ],
        "negative case: ignoring the bias drift makes the filter overconfident; "
        "computed on the records of the preceding case, so its wall time is 0",
    )


def _m16_thermal_baselines(seed: int, sizes: dict[str, int]) -> Outcome:
    """Evaluate the single-node sensor-lag baselines of the thermal laboratory."""
    lab = _lab("thermal_correlation_measurement_lab")
    out = load_fixtures()["FX-16-LAB25-BASELINES"]["outputs"]
    checks = lab.baseline_checks()
    measured = [
        _stored(f"sensor_lag_K[{k}]", checks.lags[k], value)
        for k, value in enumerate(out["sensor_lag_K"])
    ]
    measured += [
        _stored("lag_peak_time_s", checks.peak_time, out["lag_peak_time_s"]),
        _stored("lag_peak_K", checks.peak_lag, out["lag_peak_K"]),
        Measured(
            "energy_balance_J",
            math.fsum(checks.energy),
            float(out["energy_balance_J"][0]),
            floor=1e-14,
        ),
        Measured(
            "zoh_step_vs_continuous", checks.zoh_step, checks.zoh_exact, floor=1e-14
        ),
    ]
    return Outcome(4, 4, "closed-form evaluation", measured)


def _m16_thermal_shared_reference(seed: int, sizes: dict[str, int]) -> Outcome:
    """Build the laboratory's source graph with the declared FX-02-SHARED-REF values."""
    lab = _lab("thermal_correlation_measurement_lab")
    out = load_fixtures()["FX-02-SHARED-REF"]["outputs"]
    graph = _fixture_graph(lab)
    cov = graph.covariance()
    return Outcome(
        2,
        2,
        "graph evaluation",
        [
            _exact("cov[0][0]", cov[0][0], out["cov"][0][0]),
            _exact("cov[0][1]", cov[0][1], out["cov"][0][1]),
            _exact(
                "var_difference",
                graph.combination_variance([1.0, -1.0]),
                out["var_difference"],
            ),
            _exact("var_mean", graph.combination_variance([0.5, 0.5]), out["var_mean"]),
        ],
        "the laboratory's build_graph run with u(reference) = 2, u(noise) = 1 and "
        "no offset or heater error, which is the model of the fixture",
    )


def _fixture_graph(lab: Any) -> Any:
    """Return ``lab.build_graph`` of two readings with the fixture's variances."""
    saved = (lab.U_NOISE, lab.U_OFFSET, lab.U_REFERENCE)
    lab.U_NOISE, lab.U_OFFSET, lab.U_REFERENCE = 1.0, 0.0, 2.0
    try:
        plan = lab.Plan((0, 0), (10.0, 20.0), lab.TRAIN_POWER)
        return lab.build_graph(plan, "s", lab.THETA_TRUE, lab.TAU_SENSOR, heater=0.0)
    finally:
        lab.U_NOISE, lab.U_OFFSET, lab.U_REFERENCE = saved


def _m16_thermal_independent_negative(seed: int, sizes: dict[str, int]) -> Outcome:
    """Treat the shared reference as independent errors (a trap)."""
    lab = _lab("thermal_correlation_measurement_lab")
    out = load_fixtures()["FX-02-SHARED-REF"]["outputs"]
    graph = _fixture_graph(lab)
    independent = lab.independent_covariance(graph.covariance())
    variance = 0.25 * (independent[0][0] + independent[1][1])
    return Outcome(
        2,
        2,
        "graph evaluation",
        [_exact("var_mean_independent", variance, out["var_mean"])],
        "negative case: the independent covariance claims 2.5 for a quantity "
        "whose variance is 4.5",
    )


def _thermal_study(seed: int, sizes: dict[str, int]) -> Any:
    """Return the replicate study of the thermal laboratory for one seed."""
    from uncertis.core import RandomStream

    lab = _lab("thermal_correlation_measurement_lab")

    def build() -> Any:
        """Simulate sessions, fit them three ways and test the held-out transient."""
        plans = RandomStream(lab.SEED).child("plans").generator()
        train = lab.make_plan(plans, lab.TRAIN_POWER, lab.READINGS_TRAIN, lab.TRAIN_END)
        holdout = lab.make_plan(
            plans, lab.HOLDOUT_POWER, lab.READINGS_HOLDOUT, lab.HOLDOUT_END
        )
        return lab.run_replicates(
            train, holdout, sizes["replicates"], RandomStream(seed).child("replicates")
        )

    return _shared(("thermal", seed, sizes["replicates"]), build)


def _m16_thermal_replicates(seed: int, sizes: dict[str, int]) -> Outcome:
    """Fit simulated thermal sessions and test a held-out transient."""
    lab = _lab("thermal_correlation_measurement_lab")
    study = _thermal_study(seed, sizes)
    r = sizes["replicates"]
    nominal = lab.LEVEL
    measured = []
    for k, name in enumerate(("G_bp", "G_ps")):
        measured.append(
            Measured(
                f"mean_{name}",
                study.mean_with[k],
                lab.THETA_TRUE[k],
                study.sd_with[k] / math.sqrt(r),
            )
        )
        measured.append(
            Measured(
                f"coverage_{name}",
                study.coverage_with[k],
                nominal,
                _binomial_error(nominal, r),
            )
        )
    for name, value in (
        ("holdout_pass", study.holdout_pass),
        ("holdout_point_coverage", study.holdout_point_coverage),
        ("flight_coverage", study.flight_coverage),
    ):
        measured.append(Measured(name, value, nominal, _binomial_error(nominal, r)))
    return Outcome(
        r,
        r * 3,
        "fit",
        measured,
        "synthetic sessions from the source graph; the coverage MCSE is binomial "
        "at the replicate level",
    )


def _m16_thermal_no_sensor_negative(seed: int, sizes: dict[str, int]) -> Outcome:
    """Fit the thermal sessions without the sensor lag model (a trap)."""
    lab = _lab("thermal_correlation_measurement_lab")
    study = _thermal_study(seed, sizes)
    r = sizes["replicates"]
    return Outcome(
        r,
        r,
        "fit",
        [
            Measured(
                "mean_G_bp_without_sensor",
                study.mean_without[0],
                lab.THETA_TRUE[0],
                study.sd_without[0] / math.sqrt(r),
            ),
            Measured(
                "coverage_G_bp_without_sensor",
                study.coverage_without[0],
                lab.LEVEL,
                _binomial_error(lab.LEVEL, r),
            ),
        ],
        "negative case (records of the preceding case, wall time 0): a model that "
        "ignores the thermocouple lag is biased and "
        "its intervals miss the truth",
    )


def _m16_thermal_independent_fit_negative(seed: int, sizes: dict[str, int]) -> Outcome:
    """Fit with the shared sources treated as independent (a trap)."""
    study = _thermal_study(seed, sizes)
    r = sizes["replicates"]
    return Outcome(
        r,
        r,
        "fit",
        [
            Measured(
                "claimed_sd_G_bp_independent",
                study.claimed_independent[0],
                study.sd_independent[0],
                study.sd_independent[0] / math.sqrt(2.0 * (r - 1)),
            )
        ],
        "negative case (records of the preceding case, wall time 0): the claimed "
        "standard deviation understates the observed "
        "spread of the fits",
    )


def _m16_modal_baseline(seed: int, sizes: dict[str, int]) -> Outcome:
    """Closed-form and library frequencies of the unit chain."""
    lab = _lab("structural_modal_measurement_lab")
    out = load_fixtures()["FX-16-LAB-BASELINES"]["outputs"]
    check = lab.baseline_check(random.Random(1))
    measured = [
        _stored(f"omega_library[{k}]", check.omega_library[k], out["omega"][k])
        for k in range(2)
    ]
    measured += [
        _stored(f"omega_closed_form[{k}]", check.omega[k], out["omega"][k])
        for k in range(2)
    ]
    measured += [
        _stored(
            f"u_first_order[{k}]", check.u_first_order[k], out["u_omega_first_order"][k]
        )
        for k in range(2)
    ]
    return Outcome(2, 2, "eigen-solve", measured)


def _m16_modal_monte_carlo(seed: int, sizes: dict[str, int]) -> Outcome:
    """Monte Carlo frequency uncertainty of the unit chain against first order."""
    lab = _lab("structural_modal_measurement_lab")
    out = load_fixtures()["FX-16-LAB-BASELINES"]["outputs"]
    check = lab.baseline_check(random.Random(seed))
    return Outcome(
        lab.BASE_DRAWS,
        lab.BASE_DRAWS,
        "closed-form eigenvalue",
        [
            Measured(
                f"u_omega_mc[{k}]",
                check.u_monte_carlo[k],
                out["u_omega_first_order"][k],
                check.u_standard_error[k],
            )
            for k in range(2)
        ],
        "the first-order value is the oracle; its difference from the exact "
        "propagation is of second order in the 1 % input uncertainty",
    )


def _modal_study(seed: int) -> tuple[Any, Any, Any, Any, Any]:
    """Acquire records, update both models and measure the held-out condition."""
    from uncertis.core import RandomStream

    lab = _lab("structural_modal_measurement_lab")

    def build() -> tuple[Any, Any, Any, Any, Any]:
        """Run steps 3 to 7 of the structural laboratory for one seed."""
        stream = RandomStream(seed)
        acq = lab.acquire(stream.child("acquisition"))
        data, _, _ = lab.identified_data(acq)
        full = lab.update(
            "frequencies and shapes", lab.chain(sensors=True), data, lab.THETA_TRUE
        )
        ignored = lab.update(
            "sensor mass ignored", lab.chain(sensors=False), data, lab.THETA_TRUE
        )
        measured, u_measured = lab.measure_held_out(stream.child("held-out"), acq)
        ok = lab.predict_held_out(
            "with sensor mass",
            full,
            lab.chain(sensors=True, added=lab.ADDED_MASS),
            measured,
            u_measured,
        )
        bad = lab.predict_held_out(
            "sensor mass ignored",
            ignored,
            lab.chain(sensors=False, added=lab.ADDED_MASS),
            measured,
            u_measured,
        )
        return full, ignored, ok, bad, acq

    return _shared(("modal", seed), build)  # type: ignore[no-any-return]


def _m16_modal_updating(seed: int, sizes: dict[str, int]) -> Outcome:
    """Update the stiffness scalings from records and predict a held-out mass."""
    lab = _lab("structural_modal_measurement_lab")
    full, _, ok, _, _ = _modal_study(seed)
    measured = [
        Measured(f"theta[{k + 1}]", full.theta[k], lab.THETA_TRUE[k], full.sd[k])
        for k in range(2)
    ]
    for k in range(2):
        combined = math.hypot(ok.u_measured[k], ok.u_predicted[k])
        measured.append(
            Measured(
                f"held_out_frequency_Hz[{k + 1}]",
                ok.predicted[k],
                ok.measured[k],
                combined,
            )
        )
    return Outcome(
        lab.MOUNTINGS * lab.SUBRECORDS,
        lab.MOUNTINGS * lab.SUBRECORDS + lab.HELD_RUNS,
        "record",
        measured,
        "synthetic truth theta = (0.93, 1.07); the MCSE is the posterior "
        "standard deviation, or the combined uncertainty for the held-out mass",
    )


def _m16_modal_ignored_mass(seed: int, sizes: dict[str, int]) -> Outcome:
    """Update with a model that ignores the accelerometer mass (a trap)."""
    lab = _lab("structural_modal_measurement_lab")
    _, ignored, _, bad, _ = _modal_study(seed)
    measured = [
        Measured(
            f"theta[{k + 1}]_ignored_mass",
            ignored.theta[k],
            lab.THETA_TRUE[k],
            ignored.sd[k],
        )
        for k in range(2)
    ]
    for k in range(2):
        combined = math.hypot(bad.u_measured[k], bad.u_predicted[k])
        measured.append(
            Measured(
                f"held_out_frequency_Hz[{k + 1}]_ignored_mass",
                bad.predicted[k],
                bad.measured[k],
                combined,
            )
        )
    return Outcome(
        lab.MOUNTINGS * lab.SUBRECORDS,
        2,
        "update",
        measured,
        "negative case (records of the preceding case, wall time 0): the model "
        "without the sensor mass fits the frequencies "
        "and is biased; the held-out mass shows it",
    )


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
    Case(
        "M02",
        "polar-gum",
        "FX-03-JCGM102-POLAR",
        "uq.propagate_gum (polar model)",
        False,
        _m02_polar_gum,
    ),
    Case(
        "M02",
        "polar-rice",
        "FX-03-JCGM102-POLAR",
        "uq.rice_moments",
        False,
        _m02_polar_rice,
    ),
    Case(
        "M02",
        "polar-monte-carlo",
        "FX-03-JCGM102-POLAR",
        "uq.draw_multivariate_normal; uq.propagate_samples",
        True,
        _m02_polar_monte_carlo,
    ),
    Case(
        "M02",
        "joint-coverage-factors",
        "FX-03-JCGM102-ADDITIVE",
        "uq.chi_square_radius; uq.bonferroni_box_factor; "
        "uq.bivariate_normal_box_factor",
        False,
        _m02_joint_factors,
    ),
    Case(
        "M03",
        "implicit-sqrt",
        "FX-03-IMPLICIT",
        "uq.implicit_propagation",
        False,
        _m03_implicit,
    ),
    Case(
        "M03",
        "mass-second-order",
        "FX-03-JCGM101-MASS",
        "uq.propagate_gum order=2",
        False,
        _m03_mass_second_order,
    ),
    Case(
        "M03",
        "mass-monte-carlo",
        "FX-03-JCGM101-MASS",
        "uq.monte_carlo_vector",
        True,
        _m03_mass_monte_carlo,
    ),
    Case(
        "M05",
        "grr-balanced",
        "FX-06-GRR-BALANCED",
        "measurement.crossed_gauge_study",
        False,
        _m05_gauge,
    ),
    Case(
        "M07",
        "anova-tost-power",
        "FX-08-ANOVA-POWER",
        "design.anova_power; design.tost_power",
        False,
        _m07_power,
    ),
    Case(
        "M07",
        "group-sequential",
        "FX-08-GROUP-SEQ",
        "design.group_sequential_boundaries; design.sequential_crossing_probability",
        False,
        _m07_group_sequential,
    ),
    Case(
        "M07",
        "naive-peeking-simulation",
        "FX-08-GROUP-SEQ",
        "stdlib random (independent check)",
        True,
        _m07_naive_peeking,
    ),
    Case(
        "M09",
        "dft-hann",
        "FX-10-DFT",
        "measurement.dft; measurement.window_constants",
        False,
        _m09_dft,
    ),
    Case(
        "M09",
        "psd-white",
        "FX-10-PSD-WHITE",
        "measurement.welch_psd",
        True,
        _m09_psd_white,
    ),
    Case(
        "M11",
        "covariance-intersection",
        "FX-11-COV-INTERSECTION",
        "measurement.covariance_intersection",
        False,
        _m11_cov_intersection,
    ),
    Case(
        "M11",
        "shared-reference",
        "FX-02-SHARED-REF",
        "uq.SourceGraph",
        False,
        _m11_shared_reference,
    ),
    Case(
        "M12",
        "jcgm106",
        "FX-14-JCGM106",
        "risk.conformance_probability; risk.global_conformity_risks",
        False,
        _m12_jcgm106,
    ),
    Case(
        "M17",
        "normal-limits",
        "FX-05-LOD-NORMAL",
        "measurement.normal_detection_limits",
        False,
        _m17_normal,
    ),
    Case(
        "M17",
        "poisson-critical-count",
        "FX-05-LOD-POISSON",
        "measurement.poisson_critical_count",
        False,
        _m17_poisson,
    ),
    Case(
        "M17",
        "achieved-alpha-beta",
        "FX-05-LOD-NORMAL",
        "measurement.normal_detection_limits + simulation",
        True,
        _m17_achieved_rates,
    ),
    Case(
        "M19",
        "icc-sf1979",
        "FX-06-ICC-SF1979",
        "measurement.intraclass_correlations",
        False,
        _m19_icc,
    ),
    Case(
        "M19",
        "cohen-kappa",
        "FX-06-KAPPA",
        "measurement.cohen_kappa",
        False,
        _m19_kappa,
    ),
    Case(
        "M20",
        "ordinal-flip",
        "FX-02-ORDINAL-FLIP",
        "foundations.meaningfulness; measurement.independence_count",
        False,
        _m20_ordinal_flip,
    ),
    Case(
        "M20",
        "unit-covariance",
        "FX-02-UNIT-COV",
        "core.convert_covariance",
        False,
        _m20_unit_covariance,
    ),
    Case(
        "M21",
        "interpolation-covariance",
        "FX-09-INTERP-COV",
        "measurement.interpolate_with_covariance",
        False,
        _m21_interpolation,
    ),
    Case(
        "M21",
        "interpolation-simulation",
        "FX-09-INTERP-COV",
        "stdlib random (independent check)",
        True,
        _m21_interpolation_simulation,
    ),
    Case(
        "M21",
        "pairwise-non-psd",
        "FX-09-PAIRWISE-NONPSD",
        "measurement.pairwise_correlation; measurement.check_covariance",
        False,
        _m21_pairwise,
    ),
    Case(
        "M22",
        "attenuation-simex",
        "FX-13-ATTENUATION",
        "measurement.reliability_ratio; measurement.simex_extrapolate",
        False,
        _m22_attenuation,
    ),
    Case(
        "M22",
        "not-equivalent",
        "FX-13-NOT-EQUIVALENT",
        "measurement.equivalence_from_summary",
        False,
        _m22_equivalence,
    ),
    Case(
        "M23",
        "calibration-vs-repeats",
        "FX-14-CAL-VS-REPEATS",
        "risk.effective_noise_variance; risk.normal_prior_value_of_information",
        False,
        _m23_calibration_value,
    ),
    Case(
        "M23",
        "drift-recalibration",
        "FX-15-DRIFT-OOT",
        "measurement.LinearDriftModel; measurement.recalibration_interval",
        False,
        _m23_drift,
    ),
    Case(
        "M06",
        "eddy-factorial",
        "FX-07-NIST-EDDY",
        "design.two_level_effects; design.full_factorial",
        False,
        _m06_eddy,
    ),
    Case(
        "M06",
        "eddy-coefficient-as-effect-negative",
        "FX-07-NIST-EDDY",
        "design.two_level_effects (coefficient read as effect)",
        False,
        _m06_eddy_negative,
    ),
    Case(
        "M06",
        "fraction-2-4-1",
        "FX-07-FRAC-2-4-1",
        "design.fractional_factorial; design.two_level_effects",
        False,
        _m06_fraction,
    ),
    Case(
        "M06",
        "fraction-main-effects-only-negative",
        "FX-07-FRAC-2-4-1",
        "design.fractional_factorial 2^(3-1) C = AB",
        False,
        _m06_fraction_negative,
    ),
    Case(
        "M06",
        "plackett-burman-12",
        "FX-07-PB12",
        "measurement.design.plackett_burman_12",
        False,
        _m06_plackett_burman,
    ),
    Case(
        "M06",
        "plackett-burman-interactions-negative",
        "FX-07-PB12",
        "design.plackett_burman_12 (interaction columns)",
        False,
        _m06_plackett_burman_negative,
    ),
    Case(
        "M06",
        "definitive-screening-6",
        "FX-07-DSD-6",
        "design.definitive_screening; design.paley_conference_matrix",
        False,
        _m06_definitive_screening,
    ),
    Case(
        "M06",
        "definitive-screening-quadratic-negative",
        "FX-07-DSD-6",
        "design.definitive_screening (quadratic columns)",
        False,
        _m06_definitive_screening_negative,
    ),
    Case(
        "M06",
        "ccd-bbd-points",
        "FX-07-CCD-BBD",
        "design.central_composite; design.box_behnken",
        False,
        _m06_response_surface,
    ),
    Case(
        "M06",
        "ccd-face-centred-negative",
        "FX-07-CCD-BBD",
        "design.central_composite alpha=face",
        False,
        _m06_response_surface_negative,
    ),
    Case(
        "M06",
        "lenth-active-effects",
        "FX-07-LENTH",
        "measurement.design.lenth_test",
        False,
        _m06_lenth,
    ),
    Case(
        "M06",
        "lenth-dense-effects-negative",
        "FX-07-LENTH",
        "design.lenth_test (eight active contrasts)",
        False,
        _m06_lenth_negative,
    ),
    Case(
        "M06",
        "pure-error-replicated-eddy",
        "FX-07-NIST-EDDY",
        "design.two_level_effects; pure error by setting (replicated 2^3)",
        False,
        _m06_pure_error_replicated,
    ),
    Case(
        "M06",
        "pure-error-unreplicated-negative",
        "FX-07-NIST-EDDY",
        "design.two_level_effects (residual read as pure error)",
        False,
        _m06_pure_error_unreplicated_negative,
    ),
    Case(
        "M06",
        "pure-error-ccd-centre-points",
        "FX-07-CCD-BBD",
        "design.central_composite centre runs; pure error by setting",
        False,
        _m06_pure_error_ccd_centre,
    ),
    Case(
        "M06",
        "pure-error-simulation",
        "FX-07-CCD-BBD",
        "design.central_composite; pooled pure-error mean square",
        True,
        _m06_pure_error_simulation,
        "seeds",
    ),
    Case(
        "M13",
        "dcc-mass-set-sample",
        "none (pinned PTB DCC sample, R20)",
        "measurement.read_dcc_file; write_dcc; sha256",
        False,
        _m13_dcc_sample,
    ),
    Case(
        "M15",
        "norris-observed",
        "FX-05-STRD-NORRIS",
        "measurement.polynomial_calibration degree=1; sha256",
        False,
        _m15_strd("FX-05-STRD-NORRIS", "Norris.dat", "polynomial"),
    ),
    Case(
        "M15",
        "pontius-observed",
        "FX-05-STRD-PONTIUS",
        "measurement.polynomial_calibration degree=2; sha256",
        False,
        _m15_strd("FX-05-STRD-PONTIUS", "Pontius.dat", "polynomial"),
    ),
    Case(
        "M15",
        "pontius-normal-unscaled",
        "FX-05-STRD-PONTIUS",
        "measurement.least_squares_fit normal, unscaled",
        False,
        _m15_strd("FX-05-STRD-PONTIUS", "Pontius.dat", "normal"),
    ),
    Case(
        "M15",
        "nist-nested-resistivity",
        "FX-06-NIST-NESTED",
        "measurement.nested_levels; measurement.gauge_biases; sha256",
        False,
        _m15_nested,
    ),
    Case(
        "M15",
        "nist-nested-printed-level1-negative",
        "FX-06-NIST-NESTED",
        "measurement.nested_levels vs printed level 1",
        False,
        _m15_nested_negative,
    ),
    Case(
        "M16",
        "imu-allan-white",
        "FX-10-ALLAN-WHITE",
        "measurement.WhiteNoise; stability_estimate; allan_deviation_interval",
        True,
        _m16_allan_white,
    ),
    Case(
        "M16",
        "imu-sp1065",
        "FX-10-SP1065-SUITES",
        "examples/imu lab: suite_deviation; suite_generator",
        False,
        _m16_sp1065,
    ),
    Case(
        "M16",
        "imu-sp1065-wrong-set-negative",
        "FX-10-SP1065-SUITES",
        "measurement.stability_suite (shifted set; ADEV at m=10)",
        False,
        _m16_sp1065_negative,
    ),
    Case(
        "M16",
        "imu-gyro-held-out-filter",
        "FX-10-ALLAN-WHITE",
        "examples/imu lab: characterize_gyro; run_filter (fitted)",
        True,
        _m16_imu_gyro,
        seed_key="lab_seeds",
    ),
    Case(
        "M16",
        "imu-white-only-filter-negative",
        "FX-10-ALLAN-WHITE",
        "examples/imu lab: run_filter (white-only model)",
        True,
        _m16_imu_white_only,
        seed_key="lab_seeds",
    ),
    Case(
        "M16",
        "thermal-sensor-lag-baselines",
        "FX-16-LAB25-BASELINES",
        "examples/thermal lab: baseline_checks",
        False,
        _m16_thermal_baselines,
    ),
    Case(
        "M16",
        "thermal-shared-reference",
        "FX-02-SHARED-REF",
        "examples/thermal lab: build_graph (uq.SourceGraph)",
        False,
        _m16_thermal_shared_reference,
    ),
    Case(
        "M16",
        "thermal-independent-covariance-negative",
        "FX-02-SHARED-REF",
        "examples/thermal lab: independent_covariance",
        False,
        _m16_thermal_independent_negative,
    ),
    Case(
        "M16",
        "thermal-held-out-replicates",
        "FX-02-SHARED-REF",
        "examples/thermal lab: run_replicates (sensor model, full covariance)",
        True,
        _m16_thermal_replicates,
        seed_key="lab_seeds",
    ),
    Case(
        "M16",
        "thermal-no-sensor-model-negative",
        "FX-02-SHARED-REF",
        "examples/thermal lab: run_replicates (no sensor lag)",
        True,
        _m16_thermal_no_sensor_negative,
        seed_key="lab_seeds",
    ),
    Case(
        "M16",
        "thermal-independent-fit-negative",
        "FX-02-SHARED-REF",
        "examples/thermal lab: run_replicates (independent covariance)",
        True,
        _m16_thermal_independent_fit_negative,
        seed_key="lab_seeds",
    ),
    Case(
        "M16",
        "modal-baseline-closed-form",
        "FX-16-LAB-BASELINES",
        "examples/modal lab: baseline_check; inverse.ModalStructure",
        False,
        _m16_modal_baseline,
    ),
    Case(
        "M16",
        "modal-baseline-monte-carlo",
        "FX-16-LAB-BASELINES",
        "examples/modal lab: baseline_check (Monte Carlo)",
        True,
        _m16_modal_monte_carlo,
    ),
    Case(
        "M16",
        "modal-updating-held-out-mass",
        "FX-16-LAB-BASELINES",
        "examples/modal lab: acquire; update; predict_held_out",
        True,
        _m16_modal_updating,
        seed_key="modal_seeds",
    ),
    Case(
        "M16",
        "modal-ignored-sensor-mass-negative",
        "FX-16-LAB-BASELINES",
        "examples/modal lab: update (no sensor mass)",
        True,
        _m16_modal_ignored_mass,
        seed_key="modal_seeds",
    ),
)

ROW_TARGETS = {
    "M01": "Scalar GUM",
    "M02": "Multivariate GUM",
    "M03": "Nonlinear and implicit",
    "M04": "Instrument calibration",
    "M05": "Gauge R&R",
    "M06": "Design of experiments",
    "M07": "Power and sequential",
    "M08": "Dynamic sensor and stability",
    "M09": "DFT and spectral density",
    "M10": "EIG and EVSI",
    "M11": "Correlated fusion",
    "M12": "Conformity",
    "M13": "Digital certificate",
    "M14": "Statistical accuracy",
    "M15": "Real measurement data",
    "M16": "End-to-end thermal, IMU and modal",
    "M17": "Detection capability",
    "M18": "Proficiency testing and consensus",
    "M19": "Agreement and reliability",
    "M20": "Scale-type meaningfulness",
    "M21": "Alignment and missingness",
    "M22": "Interpretation under measurement error",
    "M23": "Calibration value and recalibration",
}


def row_ids() -> tuple[str, ...]:
    """Return the row identifiers in report order."""
    return tuple(ROW_TARGETS)


#: Rows whose full-size run was not part of the first full run, which held
#: M01, M04, M08, M10, M14 and M18 only. ``--newer`` selects them; the full
#: sizes of M16 take minutes, so the test suite runs them only with
#: ``UNCERTIS_SLOW=1``.
NEWER_ROWS: tuple[str, ...] = tuple(
    row for row in ROW_TARGETS if row not in ("M01", "M04", "M08", "M10", "M14", "M18")
)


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


def measure_peak_memory(case: Case, sizes: dict[str, int]) -> int:
    """Return the peak Python allocation of one extra call of a case, in bytes.

    The call is made after, and apart from, the timed runs, because
    ``tracemalloc`` slows execution several-fold and would distort the wall
    times. It counts memory allocated by Python code during that call
    (``tracemalloc`` peak minus the traced size at the start); objects built
    earlier and kept in the shared caches are not counted again, and memory
    held by extension modules outside the Python allocator is not seen. A case
    that raises is measured up to the exception.

    Args:
        case: Case to run once with seed 1.
        sizes: Budget of the mode.

    Returns:
        Non-negative peak in bytes.

    """
    owned = not tracemalloc.is_tracing()
    if owned:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        start = tracemalloc.get_traced_memory()[0]
        try:
            case.run(1, sizes)
        except Exception:  # noqa: BLE001 - run_case records the failure
            pass
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        if owned:
            tracemalloc.stop()
    return max(0, peak - start)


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
            for seed in range(1, sizes[case.seed_key] + 1):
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
    except NotRun as reason:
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
                "status": "not_run",
                "error_text": str(reason),
                "evaluations": 0,
                "wall_time_s": 0.0,
            }
        )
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
    mode: str,
    only: Sequence[str] = (),
    peak_memory: dict[str, int] | None = None,
) -> tuple[list[Record], dict[str, float]]:
    """Run the selected rows of the benchmark.

    Args:
        mode: ``"quick"`` or ``"full"``.
        only: Row identifiers (``"M01"``); all rows when empty.
        peak_memory: When given, filled with the peak allocation in bytes of
            each row run (the largest over its cases, see
            :func:`measure_peak_memory`). The memory pass is made after each
            case and is not part of the row's wall time.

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
    _SHARED.clear()
    records: list[Record] = []
    row_time: dict[str, float] = {}
    for row in row_ids():
        if row not in wanted:
            continue
        elapsed = 0.0
        for case in CASES:
            if case.row != row:
                continue
            start = time.perf_counter()
            records.extend(run_case(case, sizes, mode))
            elapsed += time.perf_counter() - start
            if peak_memory is not None:
                peak_memory[row] = max(
                    peak_memory.get(row, 0), measure_peak_memory(case, sizes)
                )
        row_time[row] = elapsed
    return records, row_time


def summarize(
    records: Sequence[Record],
    row_time: dict[str, float],
    mode: str,
    peak_memory: dict[str, int] | None = None,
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
        peak_memory: Peak bytes per row from :func:`run_rows`, or ``None``.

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
        if any(item["status"] == "not_run" for item in items):
            summary.append(
                {**base, "status": "not_run", "error_text": items[0]["error_text"]}
            )
            continue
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
                "row_peak_memory_bytes": None
                if peak_memory is None
                else peak_memory.get(key[0]),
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
        f"{'row':<4} {'case':<40} {'seeds':>5} {'n':>7} {'rel.err':>10} "
        f"{'MCSE':>10} {'cov':>5} {'minLRE':>6} {'evals':>8} {'t/run s':>8}"
    )
    lines = [head, "-" * len(head)]
    for item in summary:
        if item["status"] == "not_run":
            lines.append(f"{item['row']:<4} {item['case']:<40} {item['error_text']}")
            continue
        if item["status"] != "ok":
            lines.append(
                f"{item['row']:<4} {item['case']:<40} FAILED: {item['error_text']}"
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
            f"{item['row']:<4} {item['case']:<40} {item['seeds']:>5} {item['n']:>7} "
            f"{item['median_rel_error_worst_quantity']:>10.2e} {mcse:>10} {cov:>5} "
            f"{lre:>6} {item['evaluations']:>8} {item['wall_time_s_per_run']:>8.3f}"
        )
    return "\n".join(lines)


def format_row_report(
    row_time: dict[str, float], peak_memory: dict[str, int] | None
) -> str:
    """Return a plain-text table of the wall time and peak memory of each row.

    Args:
        row_time: Wall time per row in seconds.
        peak_memory: Peak allocation per row in bytes, or ``None`` when it was
            not recorded.

    Returns:
        One line per row run.

    """
    head = f"{'row':<4} {'wall s':>9} {'peak KiB':>11}  target"
    lines = [head, "-" * len(head)]
    for row, seconds in row_time.items():
        peak = (
            "-"
            if peak_memory is None or row not in peak_memory
            else f"{peak_memory[row] / 1024.0:.1f}"
        )
        lines.append(f"{row:<4} {seconds:>9.2f} {peak:>11}  {ROW_TARGETS[row]}")
    return "\n".join(lines)


def environment(mode: str, command: str, elapsed: float) -> dict[str, Any]:
    """Return hardware, software and provenance metadata of a run."""
    import uncertis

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
        "uncertis_version": getattr(uncertis, "__version__", "unknown"),
        "fixtures_sha256": file_digest(FIXTURES_PATH),
        "peak_memory": "tracemalloc peak of one extra untimed call per case; "
        "Python allocations only; the row value is the largest over its cases",
        "speed_claims": "none; wall times describe this machine and run only",
    }


def run_cli(
    *,
    quick: bool,
    only: str = "",
    json_path: str | None = None,
    allow_failures: bool = False,
    command: str = "python benchmarks/measurement.py",
    newer: bool = False,
    memory: bool = True,
) -> int:
    """Run the benchmark, print the table, write the JSON and return an exit status.

    Args:
        quick: Quick mode when true, full otherwise.
        only: Comma-separated row identifiers.
        json_path: Output path (default ``benchmarks/results/measurement-<mode>.json``).
        allow_failures: Return 0 even if a case failed to run.
        command: Command line recorded in the output.
        newer: Also select the rows of :data:`NEWER_ROWS`; with no ``only`` the
            default output file is ``measurement-<mode>-newer.json`` so the
            first full run is not overwritten.
        memory: Record the peak memory of each row (see
            :func:`measure_peak_memory`).

    Returns:
        ``1`` if a case failed to run and failures are not allowed, else ``0``.

    """
    mode = "quick" if quick else "full"
    selected = [item.strip() for item in only.split(",") if item.strip()]
    suffix = ""
    if newer:
        selected = [*dict.fromkeys([*selected, *NEWER_ROWS])]
        suffix = "-newer" if only == "" else ""
    print(f"uncertis measurement benchmark, {mode} mode", flush=True)
    start = time.perf_counter()
    peak: dict[str, int] | None = {} if memory else None
    records, row_time = run_rows(mode, selected, peak)
    elapsed = time.perf_counter() - start
    summary = summarize(records, row_time, mode, peak)
    print(format_table(summary), flush=True)
    print(format_row_report(row_time, peak), flush=True)
    path = Path(
        json_path
        or ROOT / "benchmarks" / "results" / f"measurement-{mode}{suffix}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": environment(mode, command, elapsed),
        "summary": summary,
        "rows": {
            row: {
                "wall_time_s": seconds,
                "peak_memory_bytes": None if peak is None else peak.get(row),
            }
            for row, seconds in row_time.items()
        },
        "records": records,
    }
    path.write_text(json.dumps(payload, indent=1, default=str) + "\n", "utf-8")
    failed = [item for item in summary if item["status"] not in ("ok", "not_run")]
    not_run = [item for item in summary if item["status"] == "not_run"]
    over = [item for item in summary if item.get("within_budget") is False]
    print(
        f"Done in {elapsed:.1f} s: {len(summary)} cases, {len(failed)} failed to run, "
        f"{len(not_run)} not run, "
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
    parser.add_argument(
        "--newer",
        action="store_true",
        help="also run the rows added since the first full run (NEWER_ROWS)",
    )
    parser.add_argument(
        "--no-memory", action="store_true", help="skip the peak-memory pass"
    )
    arguments = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        import uncertis  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(ROOT / "src"))
    return run_cli(
        quick=arguments.quick,
        only=arguments.only,
        json_path=arguments.json,
        allow_failures=arguments.allow_failures,
        newer=arguments.newer,
        memory=not arguments.no_memory,
        command="python benchmarks/measurement.py "
        + " ".join(sys.argv[1:] if argv is None else argv),
    )


if __name__ == "__main__":
    raise SystemExit(main())
