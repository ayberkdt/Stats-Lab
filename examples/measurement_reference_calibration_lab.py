"""Reference calibration laboratory: a thermistor calibrated against a reference.

Run with ``PYTHONPATH=src python examples/measurement_reference_calibration_lab.py``.
The lab carries one synthetic bench calibration through every stage of an
``ExperimentCampaign``: a feasibility check against the precision floor of a
shared reference, a registered protocol, a randomized run plan with held-out
levels, raw CSV records (instrument ID, timestamp, reference ID and one
saturated indication), a quality review that flags an expired certificate,
an ordinary-least-squares and an errors-in-variables fit, inverse prediction
of a new item, validation on held-out levels with an extrapolation warning, a
tolerance decision with an inconclusive option, and the choice of the next
measurement. Three further campaigns show a design confounded with time, a
deliberately unsuccessful calibration and a reclassification of held-out runs.
The campaign record is written as JSON and Markdown, resumed from JSON with
its hashes checked, and one figure of the calibration residuals by session is
written to ``examples/generated/``. The regression tests are in
``tests/test_measurement_reference_calibration_lab.py``.

EVERY CASE IS SYNTHETIC. The thermistor, the reference thermometer, the
certificate, the readings and the tolerance are invented demonstration values;
no number is data from a real instrument, laboratory or standard, and the lab
claims no traceability.

Definitions:
    ``z = a (x + e_r) + b + s_k + d t + e``: indication ``z`` (degC) of the
        thermistor at reference reading ``x`` (degC), with gain ``a``, offset
        ``b``, common reference error ``e_r``, session offset ``s_k``, drift
        ``d`` per run position ``t`` (zero except in the confounded branch)
        and independent noise ``e``.
    shared reference offset: the standard uncertainty ``u_b`` of the
        reference calibration, which every reading shares; repeats do not
        reduce it.
    campaign: an ``ExperimentCampaign``, an append-only hash-chained record
        of the stages; a plan counts as performed only for ingested runs.
    held-out level: a reference level planned for validation and never used
        in the calibration unless it is explicitly reclassified.
    EIV fit: York's errors-in-variables line with stated point uncertainties.
    inverse prediction: ``x = (z - b) / a`` with the covariance of ``(a, b)``.
    conformity: probability that the measurand lies inside the tolerance,
        with an accept, reject or inconclusive decision.

Assumptions:
    - Gain, offset, noise and drift are fixed synthetic numbers; the line is
      the true model, so no model-form error is simulated. Each session has
      its own random offset that the fit does not model; the residuals by
      session show it, and a session variance component is not estimated.
    - York's fit treats the reference uncertainties as independent per point,
      although the reference error is common; the common part is added in
      quadrature to the inferred value instead.
    - The first-order uncertainty of the inverse prediction is a linearization;
      the lab prints its gap to a Monte Carlo value.
    - The decision rule thresholds are the user's rule; none is assumed by
      the library.
    - The recommendation step uses the standardized decision problem of
      the fixture (prior mean 0.3, prior variance 1, break-even 0), not the
      thermistor numbers.
    - The certificate date check is a metadata check; it confirms nothing
      about physical traceability.

Equations:
    EQ-MEAS-CAL-001: ordinary least-squares line and its covariance.
    EQ-MEAS-CAL-003: York errors-in-variables iteration.
    EQ-MEAS-CAL-004: inverse prediction with correlated coefficients.
    EQ-MEAS-HOLD-001: normalized error of a held-out level.
    EQ-MEAS-SRC-001: source-graph covariance with a shared source.
    EQ-MEAS-TRC-001: calibration chain and certificate selection.
    EQ-MEAS-PLAN-002: precision floor of a mean with a shared bias.
    EQ-MEAS-CONF-001: conformance probability and decision rule.
    EQ-MEAS-VOI-001: value of sample information of a normal observation.
    EQ-MEAS-VOI-002: effective noise variance with a shared offset.
    EQ-MEAS-DES-001: information gain with a shared offset.
    EQ-STAT-007: correlation of run order and level.

Diagnostics:
    - The York line on Pearson's data reproduces slope -0.48053341 and
      intercept 5.4799102, against the ordinary line -0.53957727.
    - The first-order inverse uncertainty 0.1368393 is compared with a Monte
      Carlo value; the relative gap near 1 percent is printed, not hidden.
    - The quality review lists every excluded record and flags the expired
      certificate and any plan confounded with time.
    - Validation reports the normalized error of each held-out level and an
      extrapolation warning for a level outside the calibrated range.
    - The confounded branch fails validation and the failing branch records a
      refused fit; both are kept in the record and the report.
    - The saved record is resumed with its configuration, evidence and chain
      hashes checked.

Cost and error:
    - 51 planned runs at cost 0.002 each against a budget of 0.15; a plan
      above the remaining budget is refused and recorded.
    - Monte Carlo: 20 000 draws in the campaign inference (relative standard
      error about 0.5 percent of the uncertainty) and 200 000 draws for the
      fixture check; fixed seeds, never expected values.
    - The recommendation numbers are closed-form; a simulation of
      2 000 000 draws in the fixture notes agrees within its error.
    - The whole lab runs in a few seconds.

References:
    REF-JCGM-100-2008: GUM, uncertainty of measurement.
    REF-JCGM-106-2012: evaluation of conformity with specified requirements.
    REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004: unified straight-line fit.
    REF-CANTRELL-2008: straight-line fits with uncertainties in both
        variables.
    REF-MONTGOMERY-2017: randomization of the run order.
    REF-RAIFFA-SCHLAIFER-1961: value of sample information.
    REF-ISO-IEC-17025-2017: calibration certificates and validity.
    REF-MATPLOTLIB: figures.

"""

from __future__ import annotations

import csv
import io
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from uncertis.core import resolve_stream
from uncertis.engineering.risk import decide_conformity
from uncertis.measurement import (
    CalibrationCertificate,
    TraceabilityGraph,
    TraceabilityNode,
    inverse_prediction,
    ols_line,
    york_line,
)
from uncertis.measurement.design import (
    shared_bias_sample_size,
    shared_offset_information_gain,
    shared_offset_information_limit,
)
from uncertis.uq import MeasurementSource, SourceGraph, SourceObservation, SourceScope
from uncertis.workflow import (
    CampaignBudget,
    CampaignBudgetError,
    CampaignInputError,
    ExperimentCampaign,
    ModelReference,
    ModelRegistry,
    QCPolicy,
)

SEED = 2026
OUTPUT = Path(__file__).parent / "generated"

GAIN = 1.012
OFFSET = 0.35
REFERENCE_ERROR = 0.15
NOISE_SD = 1.0
SESSION_SD = 0.25
FULL_SCALE = 100.0
SHARED_U = 0.2
LEVELS = (10.0, 20.0, 30.0, 40.0, 50.0)
HELD_OUT = (35.0, 60.0)
REPLICATES = 9
HELD_OUT_REPLICATES = 3
COST_PER_RUN = 0.002
BUDGET_COST = 0.15
MEASUREMENT_DATE = date(2026, 3, 10)
APPROVER = "synthetic-approver"
UPPER_LIMIT = 44.5
SCHEMA = (
    "record_id",
    "run_id",
    "reference",
    "indication",
    "unit",
    "timestamp",
    "instrument_id",
    "reference_id",
    "session",
)

# Pearson's data with York's weights (fixture FX-05-YORK-PEARSON).
PEARSON_X = (0.0, 0.9, 1.8, 2.6, 3.3, 4.4, 5.2, 6.1, 6.5, 7.4)
PEARSON_Y = (5.9, 5.4, 4.4, 4.6, 3.5, 3.7, 2.8, 2.8, 2.4, 1.5)
PEARSON_WX = (1000.0, 1000.0, 500.0, 800.0, 200.0, 80.0, 60.0, 20.0, 1.8, 1.0)
PEARSON_WY = (1.0, 1.8, 4.0, 8.0, 20.0, 20.0, 70.0, 70.0, 100.0, 500.0)

# Fixture FX-14-CAL-VS-REPEATS: a standardized decision problem.
VOI_PROBLEM = {
    "prior_mean": 0.3,
    "prior_variance": 1.0,
    "repeat_variance": 1.0,
    "shared_offset_variance": 0.5,
    "calibration_variance": 0.05,
    "cost_per_repeat": 0.002,
    "cost_per_calibration": 0.01,
}
VOI_OPTIONS = {"10 repeats": (10, 0), "1 calibration + 2 repeats": (2, 1)}


def shared_reference_covariance() -> dict[str, Any]:
    """Return the covariance of two readings that share one reference.

    The fixture model is ``z_i = x_i + b + e_i`` with ``var(b) = 4`` and
    ``var(e) = 1``.

    Returns:
        The covariance, the variance of the difference and of the mean, and
        the variance of the mean if the readings were wrongly independent
        (FX-02-SHARED-REF).

    References:
        [EQ-MEAS-SRC-001], [REF-JCGM-100-2008]. The variances are
        ``w^T Sigma w`` of the source graph.

    """
    shared = SourceGraph(
        [
            MeasurementSource("ref", 2.0, scope=SourceScope.REFERENCE, unit="K"),
            MeasurementSource("rep", 1.0, scope=SourceScope.OBSERVATION, unit="K"),
        ],
        [
            SourceObservation("y1", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
            SourceObservation("y2", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
        ],
    )
    naive = SourceGraph(
        [
            MeasurementSource("ref", 2.0, scope=SourceScope.OBSERVATION, unit="K"),
            MeasurementSource("rep", 1.0, scope=SourceScope.OBSERVATION, unit="K"),
        ],
        shared.observations,
    )
    return {
        "covariance": shared.covariance(),
        "var_difference": shared.combination_variance([1.0, -1.0]),
        "var_mean": shared.combination_variance([0.5, 0.5]),
        "var_mean_if_independent": naive.combination_variance([0.5, 0.5]),
    }


def york_pearson_case() -> dict[str, Any]:
    """Fit Pearson's data with York's weights and with ordinary least squares.

    Returns:
        The York fit and the ordinary fit (FX-05-YORK-PEARSON). The York
        standard errors are the unscaled ones; the scaled pair multiplies
        them by ``sqrt(S / (n - 2))`` as Cantrell prints them.

    References:
        [EQ-MEAS-CAL-003], [EQ-MEAS-CAL-001],
        [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004], [REF-CANTRELL-2008].

    """
    u_x = [1.0 / math.sqrt(w) for w in PEARSON_WX]
    u_y = [1.0 / math.sqrt(w) for w in PEARSON_WY]
    york = york_line(PEARSON_X, PEARSON_Y, u_x, u_y, 0.0)
    ols = ols_line(PEARSON_X, PEARSON_Y)
    scaled = york.scaled_covariance
    assert scaled is not None
    return {
        "york": york,
        "ols": ols,
        "scaled_u_slope": math.sqrt(scaled[0][0]),
        "scaled_u_intercept": math.sqrt(scaled[1][1]),
    }


def inverse_case(draws: int = 200_000) -> dict[str, Any]:
    """Invert a line with correlated coefficients and measure the gap.

    Returns:
        ``x = (z - b) / a`` for ``a = 2``, ``b = 1``, ``z = 7`` with the
        first-order uncertainty, a Monte Carlo value and their relative gap
        (FX-05-INVERSE).

    References:
        [EQ-MEAS-CAL-004], [REF-JCGM-100-2008, Section 5.1.2].

    """
    found = inverse_prediction(
        2.0,
        1.0,
        ((0.01, -0.004), (-0.004, 0.0064)),
        7.0,
        0.05,
        monte_carlo_draws=draws,
        seed=SEED,
    )
    return {"prediction": found, "draws": draws}


def precision_floor() -> dict[str, Any]:
    """Return the repeats needed for two targets under a shared bias.

    Returns:
        The plans for targets 0.25 and 0.20 with ``sigma = 1`` and
        ``u_b = 0.2`` (FX-08-SHARED-FLOOR): 45 repeats and infeasible.

    References:
        [EQ-MEAS-PLAN-002].

    """
    return {
        target: shared_bias_sample_size(1.0, SHARED_U, target)
        for target in (0.25, 0.20)
    }


def specific_risk_case() -> dict[str, Any]:
    """Decide conformity of a normal posterior against a lower limit.

    Returns:
        The decision under a permissive and a strict rule for mean 505, sd 5
        and lower limit 500 (FX-14-SPECIFIC-RISK): the specific risk of
        accepting is 0.1586552539, and the strict rule is inconclusive.

    References:
        [EQ-MEAS-CONF-001], [REF-JCGM-106-2012].

    """
    return {
        "permissive": decide_conformity(
            505.0, 5.0, lower=500.0, accept_threshold=0.8, reject_threshold=0.05
        ),
        "strict": decide_conformity(
            505.0, 5.0, lower=500.0, accept_threshold=0.95, reject_threshold=0.05
        ),
    }


def information_saturation(counts: tuple[int, ...] = (1, 5, 20)) -> dict[str, Any]:
    """Return the information gain of repeats that share an offset.

    Args:
        counts: Numbers of repeated readings.

    Returns:
        The gain in nats for each count and the limit (FX-12-EIG-SHARED-OFFSET
        with prior variance 4, noise variance 1, offset variance 0.5).

    References:
        [EQ-MEAS-DES-001].

    """
    gains = {n: shared_offset_information_gain(4.0, 1.0, 0.5, n) for n in counts}
    return {"gains": gains, "limit": shared_offset_information_limit(4.0, 0.5)}


def traceability_graph() -> TraceabilityGraph:
    """Return the synthetic chain whose reference certificate has expired.

    Returns:
        A national standard, the reference thermometer (certificate valid
        through 2025) and the thermistor under calibration.

    References:
        [EQ-MEAS-TRC-001], [REF-ISO-IEC-17025-2017].

    """
    nodes = [
        TraceabilityNode("NMI-STD", 0.02, "degC", None, "synthetic national standard"),
        TraceabilityNode("REF-THERM", SHARED_U, "degC", "NMI-STD", "reference"),
        TraceabilityNode("THERM-07", 0.05, "degC", "REF-THERM", "thermistor"),
    ]
    certificate = CalibrationCertificate(
        "SYN-CERT-001",
        "REF-THERM",
        "NMI-STD",
        "synthetic laboratory",
        date(2025, 1, 10),
        date(2025, 1, 10),
        date(2025, 12, 31),
        "temperature",
        "degC",
        0.0,
        100.0,
        SHARED_U,
        2.0,
        digest="synthetic",
    )
    return TraceabilityGraph(nodes, [certificate])


def synthesize_csv(
    plan: dict[str, Any],
    seed: int,
    *,
    drift: float = 0.0,
    saturate_one: bool = True,
    saturate_from: float | None = None,
) -> str:
    """Write the raw CSV text of a synthetic run of a plan.

    Args:
        plan: A plan record of the campaign.
        seed: Seed of the data stream.
        drift: Indication drift per run position (degC).
        saturate_one: Saturate one indication of the second session.
        saturate_from: Saturate every run at or above this level.

    Returns:
        CSV text with instrument ID, timestamp, reference ID and session.

    References:
        [REF-JCGM-100-2008]. No equation is evaluated beyond the line model of
        the lab docstring.

    """
    rng = resolve_stream(seed).generator()
    runs = plan["runs"]
    per_session = math.ceil(len(runs) / 3)
    offsets = [rng.gauss(0.0, SESSION_SD) for _ in range(3)]
    start = datetime(2026, 3, 10, 9, 0)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(SCHEMA + ("status", "independent_unit"))
    for run in runs:
        position = run["position"]
        session = position // per_session
        level = run["level"]
        indication = (
            GAIN * (level + REFERENCE_ERROR)
            + OFFSET
            + offsets[session]
            + drift * position
            + rng.gauss(0.0, NOISE_SD)
        )
        status = "ok"
        if (saturate_one and position == per_session + 4) or (
            saturate_from is not None and level >= saturate_from
        ):
            indication, status = FULL_SCALE, "saturated"
        writer.writerow(
            [
                f"R-{position + 1:04d}",
                run["run_id"],
                f"{level:g}",
                f"{indication:.6f}",
                "degC",
                (start + timedelta(minutes=5 * position)).isoformat(),
                "THERM-07",
                "REF-A",
                f"S{session + 1}",
                status,
                f"S{session + 1}-{level:g}",
            ]
        )
    return out.getvalue()


def item_indication(seed: int, true_value: float = 44.2, readings: int = 4) -> float:
    """Return the mean indication of a new item (the true value is synthetic).

    Args:
        seed: Seed of the stream.
        true_value: True temperature of the item.
        readings: Number of readings averaged.

    Returns:
        The mean indication.

    References:
        [REF-JCGM-100-2008]. No equation is evaluated beyond the line model.

    """
    rng = resolve_stream(seed).generator()
    values = [
        GAIN * (true_value + REFERENCE_ERROR) + OFFSET + rng.gauss(0.0, NOISE_SD)
        for _ in range(readings)
    ]
    return math.fsum(values) / readings


def make_campaign(name: str, registry: ModelRegistry) -> ExperimentCampaign:
    """Create a draft campaign for the bench calibration.

    Args:
        name: Campaign name.
        registry: Registry holding the model referenced by the campaign.

    Returns:
        The campaign in the draft state.

    References:
        [EQ-MEAS-SRC-001], [REF-JCGM-100-2008].

    """
    graph = traceability_graph()
    return ExperimentCampaign(
        name,
        objective={
            "estimand": "temperature of an item read by THERM-07",
            "target_u": 0.25,
            "tolerance_upper": UPPER_LIMIT,
        },
        seed=SEED,
        budget=CampaignBudget(cost=BUDGET_COST, evaluations=250_000),
        constraints={"reference_range": [0.0, 80.0], "max_runs": 120},
        models={
            "physical": ModelReference("linear-sensor", "1", "z = a x + b"),
        },
        unit="degC",
        reference_unit="degC",
        sources=graph.source_graph(["REF-THERM", "THERM-07"]),
        synthetic=True,
        registry=registry,
    )


def make_registry() -> ModelRegistry:
    """Return a registry with the linear sensor model.

    Returns:
        The registry.

    References:
        [REF-UNCERTIS-REPORTING]. No equation is evaluated.

    """
    registry = ModelRegistry()
    registry.register(
        "linear-sensor", "1", lambda x, a, b: a * x + b, "indication of a line"
    )
    return registry


def prepare(campaign: ExperimentCampaign) -> None:
    """Run feasibility and the protocol for a campaign.

    Args:
        campaign: A campaign in the draft state.

    References:
        [EQ-MEAS-PLAN-002].

    """
    campaign.assess_feasibility(sigma=NOISE_SD, shared_u=SHARED_U, targets=(0.25, 0.20))
    campaign.register_protocol(
        approved_by=APPROVER, description="synthetic bench calibration"
    )


def run_reference_campaign() -> dict[str, Any]:
    """Run the main campaign from feasibility to the next-measurement choice.

    Returns:
        The campaign, a snapshot of its JSON taken after the
        calibrations, the item indication and the refused over-budget plan.

    References:
        [EQ-MEAS-CAL-001], [EQ-MEAS-CAL-003], [EQ-MEAS-CAL-004],
        [EQ-MEAS-HOLD-001], [EQ-MEAS-CONF-001], [EQ-MEAS-VOI-001].

    """
    campaign = make_campaign("thermistor-reference-calibration", make_registry())
    prepare(campaign)
    plan = campaign.issue_plan(
        LEVELS,
        REPLICATES,
        validation_levels=HELD_OUT,
        validation_replicates=HELD_OUT_REPLICATES,
        cost_per_run=COST_PER_RUN,
        label="randomized levels, held-out levels",
    )
    raw = synthesize_csv(plan, campaign.child_seed("data/P1"))
    campaign.ingest(raw, plan_id="P1", schema=SCHEMA, seed_label="data/P1")
    campaign.review_quality(
        QCPolicy(),
        traceability=traceability_graph(),
        instrument_id="REF-THERM",
        when=MEASUREMENT_DATE,
    )
    campaign.calibrate(method="ols", primary=False)
    campaign.calibrate(method="york", u_reference=0.05, u_indication=NOISE_SD)
    snapshot = campaign.to_json()
    campaign.charge(evaluations=20_000, label="inverse prediction Monte Carlo")
    indication = item_indication(campaign.child_seed("data/item"))
    campaign.infer(
        indication=indication,
        u_indication=NOISE_SD / math.sqrt(4),
        u_reference_offset=SHARED_U,
        monte_carlo_draws=20_000,
        label="part-17",
    )
    campaign.validate(limit=2.0, u_indication=NOISE_SD, u_reference=SHARED_U)
    campaign.assess_conformity(
        upper=UPPER_LIMIT, accept_threshold=0.95, reject_threshold=0.05
    )
    campaign.record_decision(
        decided_by=APPROVER,
        text="Part 17 is neither accepted nor rejected: take more evidence",
    )
    campaign.propose_next(options=VOI_OPTIONS, **VOI_PROBLEM)
    refused = None
    try:
        campaign.issue_plan(
            LEVELS, 20, cost_per_run=COST_PER_RUN, label="one hundred more runs"
        )
    except CampaignBudgetError as error:
        refused = str(error)
    campaign.close("next measurement chosen; the larger plan exceeds the budget")
    return {
        "campaign": campaign,
        "snapshot": snapshot,
        "indication": indication,
        "refused": refused,
    }


def run_confounded_branch() -> ExperimentCampaign:
    """Run a campaign whose runs are in standard order while the indication drifts.

    Returns:
        The campaign after validation and a decision; the fit is biased and
        the held-out check fails, and both are recorded.

    References:
        [EQ-MEAS-CAL-001], [EQ-STAT-007].

    """
    campaign = make_campaign("thermistor-confounded-order", make_registry())
    prepare(campaign)
    plan = campaign.issue_plan(
        LEVELS,
        3,
        validation_levels=HELD_OUT[:1],
        validation_replicates=3,
        randomize=False,
        cost_per_run=COST_PER_RUN,
        label="standard order, drift 0.1 degC per run",
    )
    raw = synthesize_csv(
        plan, campaign.child_seed("data/P1"), drift=0.1, saturate_one=False
    )
    campaign.ingest(raw, plan_id="P1", schema=SCHEMA, seed_label="data/P1")
    campaign.review_quality(QCPolicy())
    campaign.calibrate(method="ols")
    campaign.validate(limit=2.0, u_indication=NOISE_SD, u_reference=SHARED_U)
    campaign.record_decision(
        decided_by=APPROVER, text="Calibration rejected: levels follow time"
    )
    return campaign


def run_failing_branch() -> ExperimentCampaign:
    """Run a calibration whose upper levels all saturate.

    Returns:
        The closed campaign: the fit was refused for invalid inputs, one
        failed attempt is recorded, and the campaign ends unsuccessful.

    References:
        [EQ-MEAS-CAL-001].

    """
    campaign = make_campaign("thermistor-saturated-range", make_registry())
    prepare(campaign)
    plan = campaign.issue_plan(
        LEVELS[:3], 3, cost_per_run=COST_PER_RUN, label="range too high"
    )
    raw = synthesize_csv(
        plan, campaign.child_seed("data/P1"), saturate_one=False, saturate_from=20.0
    )
    campaign.ingest(raw, plan_id="P1", schema=SCHEMA, seed_label="data/P1")
    campaign.review_quality(QCPolicy())
    try:
        campaign.calibrate(method="ols")
    except CampaignInputError:
        campaign.fail("calibration", "fewer than two usable levels")
    campaign.close("calibration unsuccessful: the upper range saturates")
    return campaign


def reclassification_demo(snapshot: str) -> dict[str, Any]:
    """Show that held-out runs cannot be used for calibration silently.

    Args:
        snapshot: JSON of the main campaign after its calibrations.

    Returns:
        The refusal text, the state after an explicit reclassification, and
        the refusal of a validation with no independent run left.

    References:
        [REF-JCGM-100-2008]. No equation is evaluated.

    """
    resumed = ExperimentCampaign.from_json(snapshot, registry=make_registry())
    held = sorted(
        {
            o.record.run_id
            for o in resumed.observations
            if resumed.run_role(o.record.run_id) == "validation"
        }
    )
    refusal = ""
    try:
        resumed.calibrate(run_ids=held[:2])
    except CampaignInputError as error:
        refusal = str(error)
    resumed.reclassify(held, to="calibration", reason="too few calibration levels")
    state = resumed.state.value
    resumed.calibrate(method="ols")
    second = ""
    try:
        resumed.validate(limit=2.0, u_indication=NOISE_SD)
    except CampaignInputError as error:
        second = str(error)
    return {
        "refusal": refusal,
        "state_after_reclassify": state,
        "validation_refusal": second,
        "n_calibration": resumed.result("calibrate")["n"],
    }


def residual_summary(campaign: ExperimentCampaign) -> dict[str, Any]:
    """Return the residual spread and session means of the primary fit.

    Args:
        campaign: A campaign with a calibration.

    Returns:
        The residuals per session, their pooled standard deviation and the
        largest difference between two session means.

    References:
        [REF-JCGM-100-2008]. No equation is evaluated beyond sample moments.

    """
    rows = campaign.result("calibrate")["residuals"]
    sessions: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        sessions.setdefault(row["session"], []).append(row)
    values = [r["residual"] for r in rows]
    mean = math.fsum(values) / len(values)
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))
    means = {
        name: math.fsum(r["residual"] for r in group) / len(group)
        for name, group in sessions.items()
    }
    return {
        "sessions": sessions,
        "sd": sd,
        "means": means,
        "spread": max(means.values()) - min(means.values()),
        "n": len(values),
    }


def residual_figure(campaign: ExperimentCampaign) -> str:
    """Draw the calibration residuals by session and save the figure.

    Args:
        campaign: The main campaign.

    Returns:
        The file name written under ``examples/generated``.

    References:
        [REF-MATPLOTLIB]. No equation is evaluated.

    """
    import matplotlib.pyplot as plt

    from uncertis.visualization import save_figure, theme

    summary = residual_summary(campaign)
    excluded = campaign.result("qc")["excluded"]
    axes = theme.new_axes(figsize=(7.6, 4.6))
    roles = ("series-3", "series-4", "series-5")
    markers = ("o", "s", "^")
    dodge = (-1.2, 0.0, 1.2)
    labels = []
    ordered = sorted(summary["sessions"].items())
    for (name, group), role, marker, shift in zip(
        ordered, roles, markers, dodge, strict=False
    ):
        colour = theme.role_colour(role)
        theme.points(
            axes,
            [r["reference"] + shift for r in group],
            [r["residual"] for r in group],
            color=colour,
            size=36.0,
            marker=marker,
            alpha=0.85,
        )
        labels.append((51.5, summary["means"][name], f"{name} mean", colour))
    theme.reference_line(axes, y=0.0, label="York fit")
    axes.set_xlim(7.0, 51.5)
    theme.direct_labels(axes, labels)
    theme.axis_labels(
        axes,
        "Reference reading",
        "Residual of the indication",
        x_unit="degC",
        y_unit="degC",
    )
    high = max(summary["means"], key=lambda k: summary["means"][k])
    low = min(summary["means"], key=lambda k: summary["means"][k])
    theme.title_block(
        axes,
        f"Session {high} reads {summary['spread']:.2f} degC above session {low}",
        f"York fit of {summary['n']} usable synthetic runs, residual sd "
        f"{summary['sd']:.2f} degC, sessions offset sideways; {len(excluded)} "
        "saturated reading excluded and not drawn",
    )
    path = save_figure(axes.figure, OUTPUT / "measurement-reference-calibration.png")
    plt.close(axes.figure)
    return path.name


def print_fixtures() -> None:
    """Print the closed-form and published-value checks of the lab.

    References:
        [EQ-MEAS-SRC-001], [EQ-MEAS-CAL-003], [EQ-MEAS-CAL-004],
        [EQ-MEAS-PLAN-002], [EQ-MEAS-CONF-001], [EQ-MEAS-DES-001].

    """
    shared = shared_reference_covariance()
    print("\n1. Shared reference (FX-02-SHARED-REF)")
    print(f"   covariance {shared['covariance']}")
    print(
        f"   var(difference) {shared['var_difference']:g}, var(mean) "
        f"{shared['var_mean']:g}, if independent {shared['var_mean_if_independent']:g}"
    )
    case = york_pearson_case()
    york, ols = case["york"], case["ols"]
    print("\n2. York test case on Pearson's data (FX-05-YORK-PEARSON)")
    print(
        f"   York slope {york.slope:.8f}, intercept {york.intercept:.7f}, "
        f"S {york.objective:.6f}, u(slope) {york.u_slope:.6f} "
        f"(scaled {case['scaled_u_slope']:.7f})"
    )
    print(f"   OLS  slope {ols.slope:.8f}, intercept {ols.intercept:.7f}")
    inv = inverse_case()["prediction"]
    print("\n3. Inverse prediction (FX-05-INVERSE)")
    print(
        f"   x = {inv.x:g}, first-order u = {inv.u_first_order:.10f}, Monte Carlo "
        f"{inv.u_monte_carlo:.5f} (gap {inv.relative_gap:+.2%})"
    )
    floor = precision_floor()
    print("\n4. Precision floor (FX-08-SHARED-FLOOR)")
    for target, plan in floor.items():
        what = f"n = {plan.n}" if plan.feasible else "infeasible for every n"
        print(f"   target u = {target:.2f}: {what} (floor {plan.floor_u:g})")
    risk = specific_risk_case()
    print("\n5. Specific risk (FX-14-SPECIFIC-RISK: mean 505, sd 5, lower 500)")
    for name, result in risk.items():
        text = (
            "none" if result.specific_risk is None else f"{result.specific_risk:.10f}"
        )
        print(
            f"   {name}: {result.decision}, p_c {result.conformance_probability:.10f}, "
            f"specific risk {text}"
        )
    saturation = information_saturation()
    print("\n6. Information saturation (FX-12-EIG-SHARED-OFFSET)")
    print(
        "   "
        + ", ".join(f"n={n}: {g:.6f}" for n, g in saturation["gains"].items())
        + f"; limit {saturation['limit']:.6f} nats"
    )


def print_campaign(campaign: ExperimentCampaign) -> None:
    """Print the stages of a campaign in short form.

    Args:
        campaign: The campaign to describe.

    References:
        [REF-UNCERTIS-REPORTING]. No equation is evaluated.

    """
    ledger = campaign.ledger()
    print(f"   state {campaign.state.value}; events {len(campaign.events)}")
    print(
        f"   runs planned {ledger.runs_planned}, performed {ledger.runs_performed}, "
        f"independent units {ledger.independent_units}; cost planned "
        f"{ledger.planned_cost:.3f}, actual {ledger.actual_cost:.3f}; "
        f"evaluations {ledger.evaluations}; failed {ledger.failed_attempts}, "
        f"refused {ledger.blocked_attempts}"
    )


def main() -> None:
    """Run the laboratory, print every number and write the record and figure.

    References:
        [EQ-MEAS-CAL-003], [EQ-MEAS-VOI-001], [EQ-MEAS-CONF-001].

    """
    print("Reference calibration laboratory (all cases synthetic)")
    print_fixtures()
    run = run_reference_campaign()
    campaign: ExperimentCampaign = run["campaign"]
    print("\n7. Main campaign: thermistor against a reference thermometer")
    print_campaign(campaign)
    feasibility = campaign.result("feasibility")["targets"]
    print(
        "   feasibility: "
        + "; ".join(
            f"u {r['target_u']:g}: "
            + (f"n = {r['n']}" if r["feasible"] else "infeasible")
            for r in feasibility
        )
    )
    qc = campaign.result("qc")
    print(f"   quality review: {qc['n_complete']} of {qc['n_records']} usable")
    for flag in qc["flags"]:
        print(f"     flag: {flag}")
    for method in ("ols", "york"):
        fit = campaign.fit_by_method(method)
        assert fit is not None
        f = fit["fit"]
        print(
            f"   {method}: slope {f['slope']:.5f} (u {f['u_slope']:.5f}), "
            f"intercept {f['intercept']:.4f} (u {f['u_intercept']:.4f}); "
            f"true gain {GAIN:g}"
        )
    inference = campaign.result("infer")[0]
    print(
        f"   part-17: x = {inference['x']:.3f} degC, u(fit) "
        f"{inference['u_first_order']:.3f}, u(combined) {inference['u_combined']:.3f}; "
        f"Monte Carlo gap {inference['relative_gap']:+.2%}"
    )
    for check in campaign.result("validate")["checks"]:
        note = " (extrapolation)" if check["extrapolation"] else ""
        print(
            f"   held-out {check['reference']:g} degC: normalized error "
            f"{check['normalized_error']:+.3f}, "
            f"{'passed' if check['passed'] else 'failed'}{note}"
        )
    conformity = campaign.result("conformity")
    print(
        f"   conformity (upper {UPPER_LIMIT:g}): {conformity['decision']}, "
        f"p_c {conformity['conformance_probability']:.4f}, evidence "
        f"{conformity['evidence_status']}"
    )
    print("   next measurement:")
    for row in campaign.result("proposal")[0]["ranking"]:
        print(
            f"     {row['option']}: EVSI {row['evsi']:.6f}, cost {row['cost']:.3f}, "
            f"net {row['net_value']:.6f}, EIG {row['expected_information_gain']:.4f}"
        )
    print(f"   recommendation: {campaign.result('proposal')[0]['recommendation']}")
    print(f"   over-budget plan refused: {run['refused']}")
    demo = reclassification_demo(run["snapshot"])
    print("\n8. Reclassifying held-out runs")
    print(f"   refused: {demo['refusal']}")
    print(
        f"   after reclassification the campaign is {demo['state_after_reclassify']}; "
        f"refit on {demo['n_calibration']} records"
    )
    print(f"   validation refused: {demo['validation_refusal']}")
    confounded = run_confounded_branch()
    summary = residual_summary(confounded)
    fit = confounded.fit
    assert fit is not None
    print("\n9. Confounded design (standard order, drift)")
    print_campaign(confounded)
    print(
        f"   OLS slope {fit.slope:.5f} (u {fit.u_slope:.5f}) against the true "
        f"gain {GAIN:g}: {(fit.slope - GAIN) / fit.u_slope:+.1f} standard "
        f"errors; residual sd {summary['sd']:.3f}"
    )
    for flag in confounded.result("qc")["flags"]:
        print(f"     flag: {flag}")
    for check in confounded.result("validate")["checks"]:
        print(
            f"   held-out {check['reference']:g} degC: normalized error "
            f"{check['normalized_error']:+.3f}, "
            f"{'passed' if check['passed'] else 'failed'}"
        )
    failing = run_failing_branch()
    print("\n10. Unsuccessful calibration branch")
    print_campaign(failing)
    for event in failing.events:
        if event.kind in ("blocked", "fail", "close"):
            print(f"   {event.kind}: {event.payload.get('reason', '')}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    record = campaign.export_record(OUTPUT / "reference-calibration-record.json")
    report = campaign.export_report(OUTPUT / "reference-calibration-report.md")
    resumed = ExperimentCampaign.from_json(record.read_text(encoding="utf-8"))
    print("\n11. Record")
    print(
        f"   resumed from JSON: state {resumed.state.value}, head "
        f"{resumed.head_sha256[:12]} "
        f"(equal: {resumed.head_sha256 == campaign.head_sha256})"
    )
    print(f"   wrote {record.name} and {report.name}")
    try:
        written = residual_figure(campaign)
    except ImportError:
        print("   Matplotlib is not installed; the figure is skipped")
        return
    print(f"   figure: {written}")


if __name__ == "__main__":
    main()
