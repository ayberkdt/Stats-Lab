"""Laboratories 2 to 5 as workflows with a record, a report and a fingerprint.

Laboratory 1 (reference calibration) runs through
:class:`~uncertis.workflow.campaign.ExperimentCampaign`. This module gives
laboratories 2 to 5 of work package 16 the same workflow contract: the same
states and allowed moves (:class:`~uncertis.workflow.campaign.CampaignState`
and ``TRANSITIONS``), the same append-only, hash-chained event record, the
same refusal rules and the same JSON and Markdown outputs. A
:class:`LaboratoryWorkflow` adds no formula. Every stage calls a function that
already exists (``measurement.laboratories`` for the thermal node and sensor,
the tilt of an accelerometer triple, the two-mass chain and the pixel row, and
``numerics.integrate_fixed_step`` for the independent step-size check).

The laboratories:

- ``"thermal"`` (laboratory 2): a thermal node heated by a power step and read
  by a first-order sensor; closed-form readings, the energy balance, the sensor
  lag and its peak, and a fixed-step check against the closed form.
- ``"imu"`` (laboratory 3): pitch and roll from a static accelerometer triple
  with the first-order uncertainty of each and its validity flag.
- ``"structural"`` (laboratory 4): a fixed-free two-mass chain; frequencies,
  mass-normalised shapes with a fixed sign, first-order frequency uncertainty
  and an independent added-mass condition.
- ``"remote_sensing"`` (laboratory 5): the area mean of a pixel row with
  common, structured and independent errors, with missing pixels and the
  independent-pixel answer beside the correct one.

Every laboratory is synthetic: its readings are closed-form model values, not
measurements, and the report says so. Physical execution and approvals stay
with people: the protocol, the decision and an abort take a named person.

Rules the class enforces:

- An out-of-order call raises :class:`CampaignTransitionError` and appends
  nothing.
- An invalid input blocks the stage (a ``blocked`` event and a
  :class:`CampaignInputError`); an unfavourable result (a failed quality or
  validation check) is stored and the run goes on.
- The record is append-only; the fingerprint is the SHA-256 of the schema, the
  configuration (laboratory, version and inputs) and the head of the event
  chain, so it is equal on two runs of the same inputs and changes with any
  input.
- A saved record resumes by replaying its stages from the recorded arguments;
  a changed input, event or result refuses.

Main entry points:
    ``LaboratoryWorkflow``: one laboratory run and its record.
    ``LABORATORIES``: the registered laboratory identifiers and versions.

Assumptions:
    Each laboratory's analytic assumptions (a linear thermal node with
    constant coefficients, isotropic accelerometer noise, independent
    stiffness uncertainties, a one-dimensional pixel row with exponentially
    correlated structured error) are those of ``measurement.laboratories``.

Common pitfalls:
    - A resumed record recomputes every stage; a record written on another
      platform whose libm differs in the last place can differ in the last
      digit and is refused, which is the intended failure.
    - The data of a laboratory are model values; nothing here claims a real
      instrument, spacecraft or satellite.

References:
    [EQ-WF-LAB-010], [EQ-MEAS-LAB-001], [EQ-MEAS-LAB-002],
    [EQ-MEAS-LAB-003], [EQ-MEAS-LAB-004], [REF-UNCERTIS-REPORTING].

"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.measurement import (
    TwoDofChain,
    heater_step_response,
    lag_peak,
    node_energy_balance,
    pixel_covariance,
    pixel_mean_uncertainty,
    tilt_from_gravity,
    tilt_uncertainty,
)
from uncertis.numerics import integrate_fixed_step
from uncertis.workflow.campaign import (
    TRANSITIONS,
    CampaignEvent,
    CampaignInputError,
    CampaignIntegrityError,
    CampaignState,
    CampaignTransitionError,
    _event_hash,
    canonical_json,
    sha256_text,
)

# a file-format identifier, kept from before the rename (ADR-0451)
SCHEMA_VERSION = "uncertis.laboratory-run/1"
"""Schema identifier written to every saved laboratory record."""

LABORATORY_VERSION = "1"
"""Version of the laboratory stage definitions."""

_S = CampaignState
Stage = Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]]

#: Stage kinds in the order of the workflow; a stage drops the later results.
STAGE_ORDER = (
    "feasibility",
    "protocol",
    "plan",
    "data",
    "qc",
    "inference",
    "validation",
    "decision",
    "next",
)


# ------------------------------------------------------------ thermal


@_equation("EQ-MEAS-LAB-003")
@_equation("EQ-WF-LAB-011")
def _thermal_feasibility(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Check the thermal parameters and locate the sensor-lag peak.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        Node time constant, final rise and the lag peak.

    Raises:
        ValueError: If a parameter is invalid or the step power is not
            positive.

    References:
        [EQ-MEAS-LAB-003], [EQ-WF-LAB-011]. The evaluated equation is the
        closed-form step response.

    """
    heat = inputs["heat"]
    g, c, tau = inputs["conductance"], inputs["capacitance"], inputs["tau_sensor"]
    if heat <= 0.0:
        raise ValueError("heat must be positive")
    heater_step_response(0.0, heat, g, c, tau)
    t_peak, peak = lag_peak(heat, g, c, tau)
    return {
        "tau_node": c / g,
        "final_rise": heat / g,
        "lag_peak_time": t_peak,
        "lag_peak": peak,
    }


@_equation("EQ-MEAS-LAB-003")
@_equation("EQ-WF-LAB-011")
def _thermal_plan(inputs: Mapping[str, Any], done: Mapping[str, Any]) -> dict[str, Any]:
    """Issue the acquisition schedule and say whether it brackets the lag peak.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The times and whether two consecutive times enclose the lag peak.

    Raises:
        ValueError: If the times are not strictly increasing and non-negative.

    References:
        [EQ-MEAS-LAB-003], [EQ-WF-LAB-011]. No mathematical equation is
        evaluated.

    """
    times = list(inputs["times"])
    if len(times) < 2 or times[0] < 0.0:
        raise ValueError("times need at least two non-negative entries")
    if any(b <= a for a, b in zip(times, times[1:], strict=False)):
        raise ValueError("times must be strictly increasing")
    peak = done["feasibility"]["lag_peak_time"]
    brackets = any(a <= peak <= b for a, b in zip(times, times[1:], strict=False))
    return {"times": times, "count": len(times), "brackets_lag_peak": brackets}


@_equation("EQ-MEAS-LAB-003")
def _thermal_data(inputs: Mapping[str, Any], done: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate the node and sensor rises at the planned times.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        Rows ``[time, node_rise, sensor_rise, lag]`` of synthetic readings.

    References:
        [EQ-MEAS-LAB-003]. The evaluated equation is the closed-form step
        response of a node and a first-order sensor.

    """
    rows = []
    for t in done["plan"]["times"]:
        r = heater_step_response(
            t,
            inputs["heat"],
            inputs["conductance"],
            inputs["capacitance"],
            inputs["tau_sensor"],
        )
        rows.append([r.time, r.node_rise, r.sensor_rise, r.lag])
    return {"synthetic": True, "rows": rows}


@_equation("EQ-MEAS-LAB-003")
@_equation("EQ-WF-LAB-011")
def _thermal_qc(inputs: Mapping[str, Any], done: Mapping[str, Any]) -> dict[str, Any]:
    """Check the energy balance at every planned time.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The largest relative imbalance and whether it is within tolerance.

    References:
        [EQ-MEAS-LAB-003], [EQ-WF-LAB-011]. The balance is stored plus
        dissipated energy against ``Q t``.

    """
    worst = 0.0
    for t in done["plan"]["times"]:
        stored, lost = node_energy_balance(
            t, inputs["heat"], inputs["conductance"], inputs["capacitance"]
        )
        supplied = inputs["heat"] * t
        if supplied > 0.0:
            worst = max(worst, abs(stored + lost - supplied) / supplied)
    return {
        "max_relative_imbalance": worst,
        "tolerance": inputs["energy_tolerance"],
        "passed": worst <= inputs["energy_tolerance"],
    }


@_equation("EQ-MEAS-LAB-003")
def _thermal_inference(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Report the lag of the dynamic sensor against an instantaneous reading.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The lag at each time (what an instantaneous reading would miss), the
        largest sampled lag and the analytic peak.

    References:
        [EQ-MEAS-LAB-003]. The lag is the stored ``node_rise - sensor_rise``.

    """
    lags = [row[3] for row in done["data"]["rows"]]
    return {
        "lags": lags,
        "max_sampled_lag": max(lags),
        "lag_peak_time": done["feasibility"]["lag_peak_time"],
        "lag_peak": done["feasibility"]["lag_peak"],
    }


@_equation("EQ-MEAS-LAB-003")
@_equation("EQ-NUM-ODE-001")
def _thermal_validation(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare a fixed-step integration of the model with the closed form.

    The node and sensor equations are integrated by the fourth-order
    Runge-Kutta method at each step size; the error against the closed form
    must fall as the step shrinks.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The largest sensor error at each step size and whether they fall.

    Raises:
        ValueError: If a step size does not divide the horizon.

    References:
        [EQ-MEAS-LAB-003], [EQ-NUM-ODE-001]. The closed form is the reference.

    """
    heat, g = inputs["heat"], inputs["conductance"]
    c, tau = inputs["capacitance"], inputs["tau_sensor"]
    horizon = done["plan"]["times"][-1]

    def rhs(_t: float, y: Sequence[float]) -> list[float]:
        """Return the slopes of node and sensor rises.

        Args:
            _t: Time (unused, the system is autonomous).
            y: Node and sensor rises.

        Returns:
            The two slopes.

        References:
            [EQ-MEAS-LAB-003]. The node balance ``C T' = Q - G T`` and the
            sensor ``tau T_s' = T - T_s``.

        """
        return [(heat - g * y[0]) / c, (y[0] - y[1]) / tau]

    errors = []
    for step in inputs["ode_steps"]:
        count = round(horizon / step)
        if count < 1 or not math.isclose(count * step, horizon, rel_tol=1e-9):
            raise ValueError("each ode step must divide the last time")
        path = integrate_fixed_step(rhs, 0.0, [0.0, 0.0], step=step, steps=count)
        errors.append(
            max(
                abs(s[1] - heater_step_response(t, heat, g, c, tau).sensor_rise)
                for t, s in zip(path.times, path.states, strict=True)
            )
        )
    falling = all(b < a for a, b in zip(errors, errors[1:], strict=False))
    return {
        "steps": list(inputs["ode_steps"]),
        "max_sensor_error": errors,
        "error_falls_with_step": falling,
    }


@_equation("EQ-MEAS-LAB-003")
@_equation("EQ-WF-LAB-011")
def _thermal_next(inputs: Mapping[str, Any], done: Mapping[str, Any]) -> dict[str, Any]:
    """Propose the next acquisition time when the schedule misses the lag peak.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The proposed times and the reason.

    References:
        [EQ-MEAS-LAB-003], [EQ-WF-LAB-011]. No mathematical equation is
        evaluated.

    """
    if done["plan"]["brackets_lag_peak"]:
        return {"proposed_times": [], "reason": "the schedule brackets the lag peak"}
    return {
        "proposed_times": [done["feasibility"]["lag_peak_time"]],
        "reason": "the schedule does not bracket the lag peak",
    }


# ---------------------------------------------------------------- imu


@_equation("EQ-MEAS-LAB-001")
@_equation("EQ-WF-LAB-012")
def _imu_feasibility(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Check the noise and gravity values and give the level uncertainty.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The first-order pitch uncertainty ``sigma / g`` in radians.

    Raises:
        ValueError: If the noise or the gravity is not positive.

    References:
        [EQ-MEAS-LAB-001], [EQ-WF-LAB-012]. The evaluated equation is the
        first-order tilt uncertainty at a level attitude.

    """
    level = tilt_uncertainty(0.0, inputs["sigma"], inputs["g"])
    return {"u_pitch_level": level.u_pitch, "u_roll_level": level.u_roll}


@_equation("EQ-MEAS-LAB-001")
@_equation("EQ-WF-LAB-012")
def _imu_plan(inputs: Mapping[str, Any], done: Mapping[str, Any]) -> dict[str, Any]:
    """Issue the abstract list of static attitudes (no rig commands).

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The pitch angles in degrees and the roll.

    Raises:
        ValueError: If no pitch is given or one is outside ``[-90, 90]``.

    References:
        [EQ-MEAS-LAB-001], [EQ-WF-LAB-012]. No mathematical equation is
        evaluated.

    """
    pitches = list(inputs["pitch_deg"])
    if not pitches or any(abs(p) > 90.0 for p in pitches):
        raise ValueError("pitch_deg needs entries in [-90, 90]")
    return {"pitch_deg": pitches, "roll_deg": inputs["roll_deg"]}


@_equation("EQ-MEAS-LAB-001")
def _imu_data(inputs: Mapping[str, Any], done: Mapping[str, Any]) -> dict[str, Any]:
    """Form the noise-free accelerometer triples of the planned attitudes.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        Rows ``[ax, ay, az]`` of synthetic readings.

    References:
        [EQ-MEAS-LAB-001]. The reading is ``(-g sin p, g cos p sin r,
        g cos p cos r)``.

    """
    g = inputs["g"]
    roll = math.radians(done["plan"]["roll_deg"])
    rows = []
    for p_deg in done["plan"]["pitch_deg"]:
        p = math.radians(p_deg)
        c = g * math.cos(p)
        rows.append([-g * math.sin(p), c * math.sin(roll), c * math.cos(roll)])
    return {"synthetic": True, "rows": rows}


@_equation("EQ-MEAS-LAB-001")
@_equation("EQ-WF-LAB-012")
def _imu_qc(inputs: Mapping[str, Any], done: Mapping[str, Any]) -> dict[str, Any]:
    """Check that every triple has the magnitude of gravity.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The largest relative departure of the norm from ``g``.

    References:
        [EQ-MEAS-LAB-001], [EQ-WF-LAB-012]. A static reading has norm ``g``.

    """
    worst = max(
        abs(math.hypot(*row) - inputs["g"]) / inputs["g"]
        for row in done["data"]["rows"]
    )
    return {
        "max_relative_departure": worst,
        "tolerance": inputs["norm_tolerance"],
        "passed": worst <= inputs["norm_tolerance"],
    }


@_equation("EQ-MEAS-LAB-001")
def _imu_inference(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Recover pitch and roll with their first-order uncertainty.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        Per attitude: pitch and roll in degrees, uncertainties in radians,
        the roll growth factor and the validity flag.

    References:
        [EQ-MEAS-LAB-001]. Pitch and roll by ``atan2`` and the first-order
        uncertainties ``sigma / g`` and ``sigma / (g cos pitch)``.

    """
    rows = []
    for ax, ay, az in done["data"]["rows"]:
        pitch, roll = tilt_from_gravity(ax, ay, az)
        u = tilt_uncertainty(pitch, inputs["sigma"], inputs["g"])
        rows.append(
            {
                "pitch_deg": math.degrees(pitch),
                "roll_deg": math.degrees(roll),
                "u_pitch": u.u_pitch,
                "u_roll": u.u_roll,
                "roll_growth": u.roll_growth,
                "first_order_valid": u.first_order_valid,
            }
        )
    return {"attitudes": rows}


@_equation("EQ-MEAS-LAB-001")
@_equation("EQ-WF-LAB-012")
def _imu_validation(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare the recovered angles with the planted ones.

    The roll is compared only where its first-order formula is valid; near
    ``+-90`` degrees of pitch it is undefined and is reported as such.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The largest pitch and roll errors in degrees and the pass flag.

    References:
        [EQ-MEAS-LAB-001], [EQ-WF-LAB-012]. The planted angles are the
        plan's.

    """
    pitch_err = 0.0
    roll_err = 0.0
    undefined = 0
    plan = done["plan"]
    for planted, got in zip(
        plan["pitch_deg"], done["inference"]["attitudes"], strict=True
    ):
        pitch_err = max(pitch_err, abs(got["pitch_deg"] - planted))
        if got["first_order_valid"]:
            roll_err = max(roll_err, abs(got["roll_deg"] - plan["roll_deg"]))
        else:
            undefined += 1
    return {
        "max_pitch_error_deg": pitch_err,
        "max_roll_error_deg": roll_err,
        "roll_undefined_count": undefined,
        "passed": max(pitch_err, roll_err) <= inputs["angle_tolerance_deg"],
    }


@_equation("EQ-MEAS-LAB-001")
@_equation("EQ-WF-LAB-012")
def _imu_next(inputs: Mapping[str, Any], done: Mapping[str, Any]) -> dict[str, Any]:
    """Name the attitudes whose roll is not usable and the ones to keep.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The pitch angles to avoid and to keep.

    References:
        [EQ-MEAS-LAB-001], [EQ-WF-LAB-012]. No mathematical equation is
        evaluated.

    """
    pairs = list(
        zip(done["plan"]["pitch_deg"], done["inference"]["attitudes"], strict=True)
    )
    return {
        "avoid_pitch_deg": [p for p, a in pairs if not a["first_order_valid"]],
        "keep_pitch_deg": [p for p, a in pairs if a["first_order_valid"]],
    }


# --------------------------------------------------------- structural


@_equation("EQ-MEAS-LAB-002")
@_equation("EQ-WF-LAB-013")
def _structural_feasibility(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Build the chain and give the frequency ratio.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The two natural frequencies and their ratio.

    Raises:
        ValueError: If a mass or stiffness is not positive.

    References:
        [EQ-MEAS-LAB-002], [EQ-WF-LAB-013]. The frequencies are the roots of
        the chain's eigenproblem.

    """
    modes = _chain(inputs).modes()
    return {
        "omega": list(modes.omega),
        "omega_ratio": modes.omega[1] / modes.omega[0],
    }


@_equation("EQ-MEAS-LAB-002")
def _chain(inputs: Mapping[str, Any], m2: float | None = None) -> TwoDofChain:
    """Return the chain of the inputs, optionally with another second mass.

    Args:
        inputs: Laboratory inputs.
        m2: Replacement second mass, or ``None``.

    Returns:
        The chain.

    References:
        [EQ-MEAS-LAB-002]. No mathematical equation is evaluated.

    """
    return TwoDofChain(
        inputs["m1"],
        inputs["m2"] if m2 is None else m2,
        inputs["k1"],
        inputs["k2"],
    )


@_equation("EQ-MEAS-LAB-002")
@_equation("EQ-WF-LAB-013")
def _structural_plan(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Declare the independent condition used for validation.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The base and the held-out second mass.

    Raises:
        ValueError: If the held-out mass equals the base mass.

    References:
        [EQ-MEAS-LAB-002], [EQ-WF-LAB-013]. No mathematical equation is
        evaluated.

    """
    if inputs["validation_m2"] == inputs["m2"]:
        raise ValueError("validation_m2 must differ from m2")
    return {"m2": inputs["m2"], "validation_m2": inputs["validation_m2"]}


@_equation("EQ-MEAS-LAB-002")
def _structural_data(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Compute the modes of the base condition.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        Eigenvalues, frequencies and the shapes.

    References:
        [EQ-MEAS-LAB-002]. The modes of the fixed-free two-mass chain.

    """
    modes = _chain(inputs).modes()
    return {
        "synthetic": True,
        "eigenvalues": list(modes.eigenvalues),
        "omega": list(modes.omega),
        "shapes": [list(s) for s in modes.shapes],
    }


@_equation("EQ-MEAS-LAB-002")
@_equation("EQ-WF-LAB-013")
def _structural_qc(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Check the mass normalisation, orthogonality and sign convention.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The departures of ``phi_i^T M phi_j`` from the identity, the sign
        convention flag and the pass flag.

    References:
        [EQ-MEAS-LAB-002], [EQ-WF-LAB-013]. Mass-normalised shapes satisfy
        ``phi^T M phi = I``.

    """
    shapes = done["data"]["shapes"]
    masses = (inputs["m1"], inputs["m2"])

    def gram(i: int, j: int) -> float:
        """Return ``phi_i^T M phi_j``.

        Args:
            i: First mode index.
            j: Second mode index.

        Returns:
            The mass-weighted inner product.

        References:
            [EQ-MEAS-LAB-002]. The mass inner product of two shapes.

        """
        return math.fsum(
            m * a * b for m, a, b in zip(masses, shapes[i], shapes[j], strict=True)
        )

    departure = max(abs(gram(0, 0) - 1.0), abs(gram(1, 1) - 1.0), abs(gram(0, 1)))
    positive = all(max(s, key=abs) > 0.0 for s in shapes)
    return {
        "max_gram_departure": departure,
        "largest_component_positive": positive,
        "passed": departure <= inputs["gram_tolerance"] and positive,
    }


@_equation("EQ-MEAS-LAB-002")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.1.2, Eq. (10)",
    review="locator_checked",
    relation="background",
)
def _structural_inference(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Propagate independent stiffness uncertainties to the frequencies.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        First-order ``u(omega)`` and the relative values.

    References:
        [EQ-MEAS-LAB-002], [REF-JCGM-100-2008]. First-order propagation of
        independent stiffness errors.

    """
    u = _chain(inputs).omega_uncertainty(inputs["rel_u_k1"], inputs["rel_u_k2"])
    omega = done["data"]["omega"]
    return {
        "u_omega": list(u),
        "relative_u": [a / b for a, b in zip(u, omega, strict=True)],
    }


@_equation("EQ-MEAS-LAB-002")
@_equation("EQ-WF-LAB-013")
def _structural_validation(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Check the held-out added-mass condition against two identities.

    Adding mass lowers every natural frequency, and the eigenvalues add up to
    the trace of ``M^-1 K``.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The held-out frequencies, whether they changed in the stated
        direction and the trace residual of both conditions.

    References:
        [EQ-MEAS-LAB-002], [EQ-WF-LAB-013]. The trace identity is
        ``lambda_1 + lambda_2 = (k1 + k2) / m1 + k2 / m2``.

    """
    held = _chain(inputs, done["plan"]["validation_m2"])
    modes = held.modes()
    base = done["data"]["eigenvalues"]

    def trace_gap(lams: Sequence[float], chain: TwoDofChain) -> float:
        """Return ``|sum(lambda) - trace(M^-1 K)|``.

        Args:
            lams: The two eigenvalues.
            chain: The chain they belong to.

        Returns:
            The absolute gap.

        References:
            [EQ-MEAS-LAB-002]. The trace of ``M^-1 K``.

        """
        trace = (chain.k1 + chain.k2) / chain.m1 + chain.k2 / chain.m2
        return abs(math.fsum(lams) - trace)

    heavier = done["plan"]["validation_m2"] > inputs["m2"]
    shifted = [
        (h < b) if heavier else (h > b)
        for h, b in zip(modes.eigenvalues, base, strict=True)
    ]
    return {
        "held_out_omega": list(modes.omega),
        "shift_in_expected_direction": all(shifted),
        "trace_gap_base": trace_gap(base, _chain(inputs)),
        "trace_gap_held_out": trace_gap(modes.eigenvalues, held),
        "passed": all(shifted),
    }


@_equation("EQ-MEAS-LAB-002")
@_equation("EQ-WF-LAB-013")
def _structural_next(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Name the mode with the larger relative frequency uncertainty.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The mode number (1 or 2) to measure better.

    References:
        [EQ-MEAS-LAB-002], [EQ-WF-LAB-013]. No mathematical equation is
        evaluated.

    """
    rel = done["inference"]["relative_u"]
    return {"refine_mode": 1 if rel[0] >= rel[1] else 2, "relative_u": rel}


# ----------------------------------------------------- remote sensing


@_equation("EQ-MEAS-LAB-004")
@_equation("EQ-WF-LAB-014")
def _pixels_feasibility(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Check the covariance parameters and compare with the target.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The area-mean uncertainty with the covariance, the independent-pixel
        value and whether the target is met.

    Raises:
        ValueError: If a parameter is invalid.

    References:
        [EQ-MEAS-LAB-004], [EQ-WF-LAB-014]. The evaluated equation is the
        variance of the mean of a covariance matrix.

    """
    r = pixel_mean_uncertainty(
        inputs["n"],
        inputs["sd_common"],
        inputs["sd_structured"],
        inputs["corr_length"],
        inputs["sd_independent"],
    )
    return {
        "u_mean": r.u_mean,
        "u_mean_if_independent": r.u_mean_if_independent,
        "meets_target": r.u_mean <= inputs["target_u"],
    }


@_equation("EQ-MEAS-LAB-004")
@_equation("EQ-WF-LAB-014")
def _pixels_plan(inputs: Mapping[str, Any], done: Mapping[str, Any]) -> dict[str, Any]:
    """Declare the missing or saturated pixels of the row.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The kept and the masked pixel indices.

    Raises:
        ValueError: If a masked index repeats, is outside the row or leaves
            no pixel.

    References:
        [EQ-MEAS-LAB-004], [EQ-WF-LAB-014]. No mathematical equation is
        evaluated.

    """
    n = inputs["n"]
    masked = sorted(inputs["masked"])
    if len(set(masked)) != len(masked) or any(not 0 <= i < n for i in masked):
        raise ValueError("masked pixels must be distinct indices of the row")
    kept = [i for i in range(n) if i not in set(masked)]
    if not kept:
        raise ValueError("no pixel is left")
    return {"kept": kept, "masked": masked}


@_equation("EQ-MEAS-LAB-004")
def _pixels_data(inputs: Mapping[str, Any], done: Mapping[str, Any]) -> dict[str, Any]:
    """Form the error covariance of the full pixel row.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The covariance matrix as nested lists.

    References:
        [EQ-MEAS-LAB-004]. The covariance is ``s_c^2 + s_s^2 exp(-|i - j| /
        L) + s_i^2 [i = j]``.

    """
    cov = pixel_covariance(
        inputs["n"],
        inputs["sd_common"],
        inputs["sd_structured"],
        inputs["corr_length"],
        inputs["sd_independent"],
    )
    return {"synthetic": True, "covariance": [list(row) for row in cov]}


@_equation("EQ-MEAS-LAB-004")
@_equation("EQ-WF-LAB-014")
def _pixels_qc(inputs: Mapping[str, Any], done: Mapping[str, Any]) -> dict[str, Any]:
    """Check the covariance is symmetric with a positive diagonal.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The largest asymmetry and the pass flag.

    References:
        [EQ-MEAS-LAB-004], [EQ-WF-LAB-014]. A covariance matrix is symmetric.

    """
    cov = done["data"]["covariance"]
    n = len(cov)
    asym = max(abs(cov[i][j] - cov[j][i]) for i in range(n) for j in range(n))
    positive = all(cov[i][i] > 0.0 for i in range(n))
    return {"max_asymmetry": asym, "passed": asym == 0.0 and positive}


@_equation("EQ-MEAS-LAB-004")
@_equation("EQ-WF-LAB-014")
def _pixels_inference(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Give the area-mean uncertainty of the kept pixels, correct and naive.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The uncertainty with the covariance of the kept pixels and the
        independent-pixel value, and their ratio.

    References:
        [EQ-MEAS-LAB-004], [EQ-WF-LAB-014]. ``u^2 = 1^T Sigma_kept 1 / m^2``.

    """
    cov = done["data"]["covariance"]
    kept = done["plan"]["kept"]
    m = len(kept)
    total = math.fsum(cov[i][j] for i in kept for j in kept) / (m * m)
    diag = math.fsum(cov[i][i] for i in kept) / (m * m)
    u, u_ind = math.sqrt(total), math.sqrt(diag)
    return {
        "pixels_used": m,
        "u_mean": u,
        "u_mean_if_independent": u_ind,
        "understatement_factor": u / u_ind,
    }


@_equation("EQ-MEAS-LAB-004")
@_equation("EQ-WF-LAB-014")
def _pixels_validation(
    inputs: Mapping[str, Any], done: Mapping[str, Any]
) -> dict[str, Any]:
    """Check the variance parts add up and the full-row value agrees.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The gap between the parts' sum and ``u^2`` (full row), and, when no
        pixel is masked, the gap between the two routes.

    References:
        [EQ-MEAS-LAB-004], [EQ-WF-LAB-014]. The variance parts are the
        common, structured and independent terms.

    """
    full = pixel_mean_uncertainty(
        inputs["n"],
        inputs["sd_common"],
        inputs["sd_structured"],
        inputs["corr_length"],
        inputs["sd_independent"],
    )
    parts_gap = abs(math.fsum(full.variance_parts) - full.u_mean**2)
    out: dict[str, Any] = {
        "variance_parts_gap": parts_gap,
        "parts_agree": parts_gap <= 1e-12 * full.u_mean**2,
    }
    if not done["plan"]["masked"]:
        route_gap = abs(done["inference"]["u_mean"] - full.u_mean)
        out["full_row_gap"] = route_gap
        out["passed"] = out["parts_agree"] and route_gap <= 1e-12 * full.u_mean
    else:
        out["passed"] = out["parts_agree"]
    return out


@_equation("EQ-MEAS-LAB-004")
@_equation("EQ-WF-LAB-014")
def _pixels_next(inputs: Mapping[str, Any], done: Mapping[str, Any]) -> dict[str, Any]:
    """Say whether averaging more pixels can reach the target.

    The common error does not average away, so its standard deviation is a
    floor for the area mean.

    Args:
        inputs: Laboratory inputs.
        done: Results of earlier stages.

    Returns:
        The floor and whether the target lies above it.

    References:
        [EQ-MEAS-LAB-004], [EQ-WF-LAB-014]. The floor is the common standard
        deviation.

    """
    floor = inputs["sd_common"]
    return {
        "floor": floor,
        "reachable_by_averaging": inputs["target_u"] > floor,
        "action": (
            "average more pixels"
            if inputs["target_u"] > floor
            else "reduce the common calibration error"
        ),
    }


# ------------------------------------------------------- registration


@dataclass(frozen=True)
class LaboratorySpec:
    """The definition of one laboratory workflow.

    Attributes:
        identifier: Registered identifier.
        number: Laboratory number in the roadmap.
        title: Human title.
        schema: Input name to kind (``"float"``, ``"int"`` or ``"floats"``).
        stages: Stage kind to the function that computes it.

    References:
        [EQ-WF-LAB-010]. No mathematical equation is evaluated.

    """

    identifier: str
    number: int
    title: str
    schema: Mapping[str, str]
    stages: Mapping[str, Stage]


LABORATORIES: Mapping[str, LaboratorySpec] = {
    "thermal": LaboratorySpec(
        "thermal",
        2,
        "Spacecraft thermal model correlation",
        {
            "heat": "float",
            "conductance": "float",
            "capacitance": "float",
            "tau_sensor": "float",
            "times": "floats",
            "energy_tolerance": "float",
            "ode_steps": "floats",
        },
        {
            "feasibility": _thermal_feasibility,
            "plan": _thermal_plan,
            "data": _thermal_data,
            "qc": _thermal_qc,
            "inference": _thermal_inference,
            "validation": _thermal_validation,
            "next": _thermal_next,
        },
    ),
    "imu": LaboratorySpec(
        "imu",
        3,
        "IMU and attitude measurement",
        {
            "sigma": "float",
            "g": "float",
            "roll_deg": "float",
            "pitch_deg": "floats",
            "norm_tolerance": "float",
            "angle_tolerance_deg": "float",
        },
        {
            "feasibility": _imu_feasibility,
            "plan": _imu_plan,
            "data": _imu_data,
            "qc": _imu_qc,
            "inference": _imu_inference,
            "validation": _imu_validation,
            "next": _imu_next,
        },
    ),
    "structural": LaboratorySpec(
        "structural",
        4,
        "Structural vibration and model updating",
        {
            "m1": "float",
            "m2": "float",
            "k1": "float",
            "k2": "float",
            "rel_u_k1": "float",
            "rel_u_k2": "float",
            "validation_m2": "float",
            "gram_tolerance": "float",
        },
        {
            "feasibility": _structural_feasibility,
            "plan": _structural_plan,
            "data": _structural_data,
            "qc": _structural_qc,
            "inference": _structural_inference,
            "validation": _structural_validation,
            "next": _structural_next,
        },
    ),
    "remote_sensing": LaboratorySpec(
        "remote_sensing",
        5,
        "Remote sensing and correlated measurements",
        {
            "n": "int",
            "sd_common": "float",
            "sd_structured": "float",
            "corr_length": "float",
            "sd_independent": "float",
            "masked": "ints",
            "target_u": "float",
        },
        {
            "feasibility": _pixels_feasibility,
            "plan": _pixels_plan,
            "data": _pixels_data,
            "qc": _pixels_qc,
            "inference": _pixels_inference,
            "validation": _pixels_validation,
            "next": _pixels_next,
        },
    ),
}
"""Registered laboratories by identifier; the version is
:data:`LABORATORY_VERSION`."""


@_equation("EQ-WF-LAB-010")
def _normalise_inputs(
    spec: LaboratorySpec, inputs: Mapping[str, Any]
) -> dict[str, Any]:
    """Check the input names and kinds and return a JSON-safe copy.

    Args:
        spec: The laboratory definition.
        inputs: Caller inputs.

    Returns:
        A dictionary with floats, integers and lists of them.

    Raises:
        CampaignInputError: If a name is missing or unknown, or a value has
            the wrong kind or is not finite.

    References:
        [EQ-WF-LAB-010]. No mathematical equation is evaluated.

    """
    missing = sorted(set(spec.schema) - set(inputs))
    unknown = sorted(set(inputs) - set(spec.schema))
    if missing or unknown:
        raise CampaignInputError(
            f"inputs of {spec.identifier}: missing {missing}, unknown {unknown}"
        )

    def number(value: Any, name: str, integer: bool) -> float | int:
        """Return a finite number of the declared kind.

        Args:
            value: Caller value.
            name: Input name for the message.
            integer: Whether an integer is required.

        Returns:
            The number as ``int`` or ``float``.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise CampaignInputError(f"{name} must be a number")
        if not math.isfinite(value):
            raise CampaignInputError(f"{name} must be finite")
        if integer:
            if int(value) != value:
                raise CampaignInputError(f"{name} must be an integer")
            return int(value)
        return float(value)

    out: dict[str, Any] = {}
    for name, kind in spec.schema.items():
        value = inputs[name]
        if kind == "float":
            out[name] = number(value, name, False)
        elif kind == "int":
            out[name] = number(value, name, True)
        else:
            if isinstance(value, str | bytes) or not isinstance(value, Sequence):
                raise CampaignInputError(f"{name} must be a sequence")
            out[name] = [number(v, name, kind == "ints") for v in value]
    return out


class LaboratoryWorkflow:
    """One laboratory run as an append-only record under the campaign states.

    Args:
        laboratory: Identifier in :data:`LABORATORIES`.
        inputs: The laboratory's inputs (names in its ``schema``).

    Raises:
        CampaignInputError: If the identifier is unknown or an input is
            missing, unknown, non-finite or of the wrong kind.

    References:
        [EQ-WF-LAB-010], [REF-UNCERTIS-REPORTING].

    """

    @_equation("EQ-WF-LAB-010")
    def __init__(self, laboratory: str, inputs: Mapping[str, Any]) -> None:
        """Create a run in the ``draft`` state.

        Args:
            laboratory: Identifier in :data:`LABORATORIES`.
            inputs: The laboratory's inputs.

        Raises:
            CampaignInputError: If the identifier or an input is invalid.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        if laboratory not in LABORATORIES:
            raise CampaignInputError(f"unknown laboratory {laboratory!r}")
        self._spec = LABORATORIES[laboratory]
        self._inputs = _normalise_inputs(self._spec, inputs)
        self._configuration = {
            "laboratory": laboratory,
            "version": LABORATORY_VERSION,
            "inputs": self._inputs,
        }
        self._configuration_sha256 = sha256_text(canonical_json(self._configuration))
        self._events: list[CampaignEvent] = []
        self._state = _S.DRAFT
        self._results: dict[str, dict[str, Any]] = {}

    # ---------------------------------------------------------- views

    @property
    @_equation("EQ-WF-LAB-010")
    def laboratory(self) -> str:
        """Return the laboratory identifier.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        return self._spec.identifier

    @property
    @_equation("EQ-WF-LAB-010")
    def inputs(self) -> dict[str, Any]:
        """Return a copy of the recorded inputs.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        copy: dict[str, Any] = json.loads(canonical_json(self._inputs))
        return copy

    @property
    @_equation("EQ-WF-LAB-010")
    def state(self) -> CampaignState:
        """Return the current state.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        return self._state

    @property
    @_equation("EQ-WF-LAB-010")
    def events(self) -> tuple[CampaignEvent, ...]:
        """Return the events recorded so far.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        return tuple(self._events)

    @property
    @_equation("EQ-WF-LAB-010")
    def head_sha256(self) -> str:
        """Return the hash of the last event (the configuration hash if none).

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        if self._events:
            return self._events[-1].event_sha256
        return self._configuration_sha256

    @property
    @_equation("EQ-WF-LAB-010")
    def configuration_sha256(self) -> str:
        """Return the SHA-256 of the laboratory, version and inputs.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        return self._configuration_sha256

    @property
    @_equation("EQ-WF-LAB-010")
    def fingerprint(self) -> str:
        """Return the reproducibility fingerprint of the run so far.

        It is the SHA-256 of the schema, the configuration hash and the head
        of the event chain, so equal inputs and equal stage calls give equal
        fingerprints and any change of input or result changes it.

        References:
            [EQ-WF-LAB-010]. The hash chain of the events.

        """
        return sha256_text(
            canonical_json(
                {
                    "schema": SCHEMA_VERSION,
                    "configuration": self._configuration_sha256,
                    "head": self.head_sha256,
                }
            )
        )

    @_equation("EQ-WF-LAB-010")
    def result(self, kind: str) -> dict[str, Any]:
        """Return the current result of a stage.

        Args:
            kind: A stage kind in :data:`STAGE_ORDER`.

        Returns:
            A copy of the stage result.

        Raises:
            KeyError: If the stage has no current result.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        copy: dict[str, Any] = json.loads(canonical_json(self._results[kind]))
        return copy

    # ------------------------------------------------------- engine

    @_equation("EQ-WF-LAB-010")
    def _append(
        self, kind: str, after: CampaignState, payload: Mapping[str, Any]
    ) -> CampaignEvent:
        """Append one hash-chained event and move to ``after``.

        Args:
            kind: Event kind.
            after: State after the event.
            payload: Event content.

        Returns:
            The event.

        References:
            [EQ-WF-LAB-010]. The event hash chain.

        """
        clean = json.loads(canonical_json(payload))
        previous = self.head_sha256
        sequence = len(self._events)
        digest = _event_hash(
            sequence, kind, str(self._state), str(after), clean, previous
        )
        event = CampaignEvent(
            sequence, kind, str(self._state), str(after), clean, previous, digest
        )
        self._events.append(event)
        self._state = after
        return event

    @_equation("EQ-WF-LAB-010")
    def _require(self, kind: str, target: CampaignState) -> None:
        """Refuse a move the state machine does not allow.

        Args:
            kind: The stage asked for.
            target: The state it would reach.

        Raises:
            CampaignTransitionError: If ``target`` is not reachable from the
                current state; nothing is appended.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        if target not in TRANSITIONS[self._state]:
            raise CampaignTransitionError(
                f"{kind} is not allowed in the state {self._state!s}"
            )

    @_equation("EQ-WF-LAB-010")
    def _stage(
        self,
        kind: str,
        target: CampaignState,
        args: Mapping[str, Any],
        compute: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """Run one stage: check the move, compute, record.

        Args:
            kind: Stage kind.
            target: State after a successful stage.
            args: Caller arguments, recorded for replay.
            compute: Function giving the result.

        Returns:
            A copy of the stage result.

        Raises:
            CampaignTransitionError: If the move is not allowed.
            CampaignInputError: If an input is invalid; a ``blocked`` event
                is recorded and the state does not change.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        self._require(kind, target)
        try:
            result = json.loads(canonical_json(compute()))
        except ValueError as error:
            self._append(
                "blocked",
                self._state,
                {"stage": kind, "args": dict(args), "reason": str(error)},
            )
            raise CampaignInputError(str(error)) from error
        self._append(kind, target, {"args": dict(args), "result": result})
        keep = STAGE_ORDER.index(kind) if kind in STAGE_ORDER else len(STAGE_ORDER)
        for later in STAGE_ORDER[keep + 1 :]:
            self._results.pop(later, None)
        self._results[kind] = result
        copy: dict[str, Any] = json.loads(canonical_json(result))
        return copy

    @_equation("EQ-WF-LAB-010")
    def _laboratory_stage(self, kind: str, target: CampaignState) -> dict[str, Any]:
        """Run a stage defined by the laboratory.

        Args:
            kind: Stage kind in the laboratory's ``stages``.
            target: State after the stage.

        Returns:
            The stage result.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        function = self._spec.stages[kind]
        return self._stage(
            kind, target, {}, lambda: function(self._inputs, self._results)
        )

    # -------------------------------------------------------- stages

    @_equation("EQ-WF-LAB-010")
    def assess_feasibility(self) -> dict[str, Any]:
        """Check the inputs and compute what the plan needs (``feasibility``).

        Returns:
            The stage result.

        References:
            [EQ-WF-LAB-010]. Delegates to the laboratory's functions.

        """
        return self._laboratory_stage("feasibility", _S.FEASIBILITY_ASSESSED)

    @_equation("EQ-WF-LAB-010")
    def register_protocol(self, *, approved_by: str) -> dict[str, Any]:
        """Register the protocol; a named person approves it.

        Args:
            approved_by: Name of the approving person, supplied by the caller.

        Returns:
            The stage result.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """

        def compute() -> dict[str, Any]:
            """Return the protocol record.

            Returns:
                Laboratory, version and approver.

            Raises:
                ValueError: If no approver is named.

            References:
                [EQ-WF-LAB-010]. No mathematical equation is evaluated.

            """
            if not isinstance(approved_by, str) or not approved_by.strip():
                raise ValueError("approved_by must name a person")
            return {
                "laboratory": self.laboratory,
                "version": LABORATORY_VERSION,
                "approved_by": approved_by,
            }

        return self._stage(
            "protocol", _S.PROTOCOL_REGISTERED, {"approved_by": approved_by}, compute
        )

    @_equation("EQ-WF-LAB-010")
    def issue_plan(self) -> dict[str, Any]:
        """Issue the plan (``plan``); a plan is not performed until ingested.

        Returns:
            The stage result.

        References:
            [EQ-WF-LAB-010]. Delegates to the laboratory's functions.

        """
        return self._laboratory_stage("plan", _S.PLAN_ISSUED)

    @_equation("EQ-WF-LAB-010")
    def ingest(self) -> dict[str, Any]:
        """Produce the laboratory's synthetic data (``data``).

        Returns:
            The stage result.

        References:
            [EQ-WF-LAB-010]. Delegates to the laboratory's functions.

        """
        return self._laboratory_stage("data", _S.DATA_INGESTED)

    @_equation("EQ-WF-LAB-010")
    def review_quality(self) -> dict[str, Any]:
        """Run the laboratory's quality check (``qc``).

        Returns:
            The stage result; a failed check is stored, not refused.

        References:
            [EQ-WF-LAB-010]. Delegates to the laboratory's functions.

        """
        return self._laboratory_stage("qc", _S.QC_REVIEWED)

    @_equation("EQ-WF-LAB-010")
    def infer(self) -> dict[str, Any]:
        """Run the laboratory's inference (``inference``).

        Returns:
            The stage result.

        References:
            [EQ-WF-LAB-010]. Delegates to the laboratory's functions.

        """
        return self._laboratory_stage("inference", _S.INFERENCE_COMPLETE)

    @_equation("EQ-WF-LAB-010")
    def validate(self) -> dict[str, Any]:
        """Run the laboratory's independent check (``validation``).

        Returns:
            The stage result; a failed check is stored, not refused.

        References:
            [EQ-WF-LAB-010]. Delegates to the laboratory's functions.

        """
        return self._laboratory_stage("validation", _S.VALIDATION_EVALUATED)

    @_equation("EQ-WF-LAB-010")
    def record_decision(self, *, decided_by: str, text: str) -> dict[str, Any]:
        """Record a decision made by a named person (``decision``).

        Args:
            decided_by: Name of the deciding person.
            text: The decision.

        Returns:
            The stage result.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """

        def compute() -> dict[str, Any]:
            """Return the decision record.

            Returns:
                Person and text.

            Raises:
                ValueError: If the person or the text is empty.

            References:
                [EQ-WF-LAB-010]. No mathematical equation is evaluated.

            """
            if not (isinstance(decided_by, str) and decided_by.strip()):
                raise ValueError("decided_by must name a person")
            if not (isinstance(text, str) and text.strip()):
                raise ValueError("the decision text must not be empty")
            return {"decided_by": decided_by, "text": text}

        return self._stage(
            "decision",
            _S.DECISION_RECORDED,
            {"decided_by": decided_by, "text": text},
            compute,
        )

    @_equation("EQ-WF-LAB-010")
    def propose_next(self) -> dict[str, Any]:
        """Propose the next step (``next``).

        Returns:
            The stage result.

        References:
            [EQ-WF-LAB-010]. Delegates to the laboratory's functions.

        """
        return self._laboratory_stage("next", _S.NEXT_PLAN_PROPOSED)

    @_equation("EQ-WF-LAB-010")
    def _terminal(
        self, kind: str, target: CampaignState, args: Mapping[str, Any]
    ) -> None:
        """Record a state-only event.

        Args:
            kind: Event kind.
            target: State after it.
            args: Arguments recorded for replay.

        Raises:
            CampaignInputError: If the reason or the person is empty.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """

        def compute() -> dict[str, Any]:
            """Check the arguments are non-empty text.

            Returns:
                An empty result.

            Raises:
                ValueError: If an argument is empty.

            References:
                [EQ-WF-LAB-010]. No mathematical equation is evaluated.

            """
            if any(not (isinstance(v, str) and v.strip()) for v in args.values()):
                raise ValueError(f"{kind} needs non-empty text arguments")
            return {}

        self._stage(kind, target, args, compute)

    @_equation("EQ-WF-LAB-010")
    def close(self, reason: str) -> None:
        """Close the run.

        Args:
            reason: Why the run ends.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        self._terminal("close", _S.CLOSED, {"reason": reason})

    @_equation("EQ-WF-LAB-010")
    def abort(self, reason: str, *, by: str) -> None:
        """Abort the run; a named person does it.

        Args:
            reason: Why the run is aborted.
            by: Name of the person.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        self._terminal("abort", _S.ABORTED, {"reason": reason, "by": by})

    @_equation("EQ-WF-LAB-010")
    def fail(self, reason: str) -> None:
        """Record a failure of the current stage.

        Args:
            reason: What failed.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        self._terminal("fail", _S.FAILED, {"reason": reason})

    @_equation("EQ-WF-LAB-010")
    def retry(self) -> None:
        """Return from ``failed`` to the state the failure left.

        Raises:
            CampaignTransitionError: If the run is not in ``failed``.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        if self._state is not _S.FAILED:
            raise CampaignTransitionError("retry needs the state failed")
        left = CampaignState(
            next(e.state_before for e in reversed(self._events) if e.kind == "fail")
        )
        self._stage("retry", left, {}, dict)

    # --------------------------------------------------- persistence

    @_equation("EQ-WF-LAB-010")
    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON-safe mapping.

        Returns:
            Schema, configuration, events, head and fingerprint.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        return {
            "schema": SCHEMA_VERSION,
            "configuration": self._configuration,
            "configuration_sha256": self._configuration_sha256,
            "events": [e.to_dict() for e in self._events],
            "head_sha256": self.head_sha256,
            "fingerprint": self.fingerprint,
        }

    @_equation("EQ-WF-LAB-010")
    def to_json(self) -> str:
        """Return the record as deterministic JSON (sorted keys).

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        return json.dumps(
            json.loads(canonical_json(self.to_dict())), sort_keys=True, indent=2
        )

    @_equation("EQ-WF-LAB-010")
    def export_record(self, path: str | Path) -> Path:
        """Write the JSON record to ``path``.

        Args:
            path: Destination file.

        Returns:
            The path written.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        target = Path(path)
        target.write_text(self.to_json() + "\n", encoding="utf-8", newline="\n")
        return target

    @_equation("EQ-WF-LAB-010")
    def export_report(self, path: str | Path) -> Path:
        """Write the Markdown report to ``path``.

        Args:
            path: Destination file.

        Returns:
            The path written.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        target = Path(path)
        target.write_text(self.to_markdown(), encoding="utf-8", newline="\n")
        return target

    @classmethod
    @_equation("EQ-WF-LAB-010")
    def from_json(cls, text: str) -> Self:
        """Resume a run from its record by replaying every stage.

        Args:
            text: JSON written by :meth:`to_json`.

        Returns:
            The run, in the state of the last event.

        Raises:
            CampaignIntegrityError: If the schema, configuration hash, an
                event, a result or the fingerprint does not match the replay.

        References:
            [EQ-WF-LAB-010]. The replayed hash chain must equal the stored one.

        """
        try:
            data = json.loads(text)
            config = data["configuration"]
            run = cls(config["laboratory"], config["inputs"])
        except (ValueError, KeyError, TypeError) as error:
            raise CampaignIntegrityError(f"unreadable record: {error}") from error
        if data.get("schema") != SCHEMA_VERSION:
            raise CampaignIntegrityError("unknown schema version")
        if config.get("version") != LABORATORY_VERSION:
            raise CampaignIntegrityError("unknown laboratory version")
        if data.get("configuration_sha256") != run.configuration_sha256:
            raise CampaignIntegrityError("configuration hash mismatch")
        for stored in data["events"]:
            run._replay(stored)
            mine = run._events[-1]
            if mine.to_dict() != stored:
                raise CampaignIntegrityError(
                    f"event {stored.get('sequence')} does not replay"
                )
        if data.get("head_sha256") != run.head_sha256:
            raise CampaignIntegrityError("head hash mismatch")
        if data.get("fingerprint") != run.fingerprint:
            raise CampaignIntegrityError("fingerprint mismatch")
        return run

    @_equation("EQ-WF-LAB-010")
    def _replay(self, stored: Mapping[str, Any]) -> None:
        """Call the stage that wrote a stored event.

        Args:
            stored: One stored event.

        Raises:
            CampaignIntegrityError: If the event kind is unknown or the call
                is refused in a way the record does not show.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        kind = stored.get("kind")
        payload = stored.get("payload", {})
        blocked = kind == "blocked"
        if blocked:
            kind = payload.get("stage")
            args = payload.get("args", {})
        else:
            args = payload.get("args", {})
        calls: dict[str, Callable[[], object]] = {
            "feasibility": self.assess_feasibility,
            "protocol": lambda: self.register_protocol(**args),
            "plan": self.issue_plan,
            "data": self.ingest,
            "qc": self.review_quality,
            "inference": self.infer,
            "validation": self.validate,
            "decision": lambda: self.record_decision(**args),
            "next": self.propose_next,
            "close": lambda: self.close(**args),
            "abort": lambda: self.abort(args.get("reason"), by=args.get("by")),
            "fail": lambda: self.fail(**args),
            "retry": self.retry,
        }
        if kind not in calls:
            raise CampaignIntegrityError(f"unknown event kind {kind!r}")
        try:
            calls[kind]()
        except CampaignInputError:
            if not blocked:
                raise CampaignIntegrityError(
                    f"event {stored.get('sequence')} was refused on replay"
                ) from None
        except (CampaignTransitionError, TypeError) as error:
            raise CampaignIntegrityError(
                f"event {stored.get('sequence')} does not replay: {error}"
            ) from error

    @_equation("EQ-WF-LAB-010")
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def to_markdown(self) -> str:
        """Return the report: findings first, then inputs, stages and history.

        Returns:
            Markdown text. The record is synthetic and the text says so.

        References:
            [EQ-WF-LAB-010], [REF-UNCERTIS-REPORTING]. No mathematical
            equation is evaluated.

        """
        spec = self._spec
        lines = [
            f"# Laboratory {spec.number}: {spec.title}",
            "",
            "Synthetic run: the data are model values, not measurements of a "
            "real instrument.",
            "",
            "## Findings",
            "",
            f"- State: {self._state!s}",
            f"- Fingerprint: `{self.fingerprint}`",
        ]
        for kind in ("qc", "validation"):
            if kind in self._results and "passed" in self._results[kind]:
                word = "passed" if self._results[kind]["passed"] else "did not pass"
                lines.append(f"- The {kind} check {word}.")
        lines += ["", "## Inputs", ""]
        lines += [f"- `{k}`: {json.dumps(v)}" for k, v in self._inputs.items()]
        lines += ["", "## Stage results", ""]
        for kind in STAGE_ORDER:
            if kind in self._results:
                lines.append(f"### {kind}")
                lines.append("")
                lines.append("```json")
                lines.append(json.dumps(self._results[kind], sort_keys=True, indent=2))
                lines += ["```", ""]
        lines += ["## History", ""]
        for e in self._events:
            lines.append(
                f"{e.sequence}. {e.kind}: {e.state_before} -> {e.state_after} "
                f"(`{e.event_sha256[:12]}`)"
            )
        return "\n".join(lines) + "\n"
