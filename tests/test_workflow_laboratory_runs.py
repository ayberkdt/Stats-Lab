"""Tests of laboratories 2 to 5 run as workflows.

For each laboratory the workflow result is compared with a direct call of the
laboratory functions at relative 1e-12; the stored fixture numbers (the
roadmap fixtures ``FX-16-LAB25-BASELINES`` and ``FX-16-LAB-BASELINES``) are
compared within half a unit of their last stored digit. The fingerprint is
checked for stability across two runs and for change with every input, and the
state machine for refusal of out-of-order stages. Every case is synthetic.

References:
    [EQ-WF-LAB-010], [EQ-MEAS-LAB-001], [EQ-MEAS-LAB-002],
    [EQ-MEAS-LAB-003], [EQ-MEAS-LAB-004], [REF-PROBSTAT-REPORTING].

"""

from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

from probstat.measurement import (
    TwoDofChain,
    heater_step_response,
    lag_peak,
    node_energy_balance,
    pixel_mean_uncertainty,
    tilt_from_gravity,
    tilt_uncertainty,
)
from probstat.workflow import (
    LABORATORIES,
    CampaignInputError,
    CampaignIntegrityError,
    CampaignState,
    CampaignTransitionError,
    LaboratoryWorkflow,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "docs" / "research" / "measurement-roadmap" / "data" / "fixtures.json"
_ALL: dict[str, dict[str, Any]] = {
    f["id"]: f for f in json.loads(FIXTURES.read_text(encoding="utf-8"))["fixtures"]
}
RTOL = 1e-12

THERMAL: dict[str, Any] = {
    "heat": 50.0,
    "conductance": 5.0,
    "capacitance": 500.0,
    "tau_sensor": 10.0,
    "times": [10.0, 50.0, 100.0, 300.0],
    "energy_tolerance": 1e-12,
    "ode_steps": [10.0, 5.0, 2.5],
}
IMU: dict[str, Any] = {
    "sigma": 0.01,
    "g": 9.80665,
    "roll_deg": 20.0,
    "pitch_deg": [0.0, 60.0, 80.0, 90.0],
    "norm_tolerance": 1e-12,
    "angle_tolerance_deg": 1e-9,
}
STRUCTURAL: dict[str, Any] = {
    "m1": 1.0,
    "m2": 1.0,
    "k1": 1.0,
    "k2": 1.0,
    "rel_u_k1": 0.01,
    "rel_u_k2": 0.01,
    "validation_m2": 1.5,
    "gram_tolerance": 1e-12,
}
PIXELS: dict[str, Any] = {
    "n": 10,
    "sd_common": 0.1,
    "sd_structured": 0.2,
    "corr_length": 2.0,
    "sd_independent": 0.3,
    "masked": [],
    "target_u": 0.15,
}
CASES: dict[str, dict[str, Any]] = {
    "thermal": THERMAL,
    "imu": IMU,
    "structural": STRUCTURAL,
    "remote_sensing": PIXELS,
}
#: One changed value per input name that the fingerprint must notice.
CHANGES: dict[str, dict[str, Any]] = {
    "thermal": {
        "heat": 51.0,
        "conductance": 5.5,
        "capacitance": 510.0,
        "tau_sensor": 11.0,
        "times": [10.0, 50.0, 100.0, 301.0],
        "energy_tolerance": 1e-11,
        "ode_steps": [10.0, 5.0],
    },
    "imu": {
        "sigma": 0.02,
        "g": 9.8,
        "roll_deg": 21.0,
        "pitch_deg": [0.0, 60.0, 80.0],
        "norm_tolerance": 1e-11,
        "angle_tolerance_deg": 1e-8,
    },
    "structural": {
        "m1": 1.1,
        "m2": 1.2,
        "k1": 1.3,
        "k2": 1.4,
        "rel_u_k1": 0.02,
        "rel_u_k2": 0.03,
        "validation_m2": 2.0,
        "gram_tolerance": 1e-11,
    },
    "remote_sensing": {
        "n": 11,
        "sd_common": 0.11,
        "sd_structured": 0.21,
        "corr_length": 2.5,
        "sd_independent": 0.31,
        "masked": [3],
        "target_u": 0.2,
    },
}


def fixture(fixture_id: str) -> dict[str, Any]:
    """Return one fixture record by its ID.

    Args:
        fixture_id: Identifier such as ``"FX-16-LAB25-BASELINES"``.

    Returns:
        The fixture dictionary.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    return _ALL[fixture_id]


def half_unit(value: float) -> float:
    """Return half a unit in the last digit of a stored decimal.

    Args:
        value: The stored number as parsed from the fixture file.

    Returns:
        ``0.5 * 10**(-decimals)`` from the shortest repr of ``value``.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    text = repr(float(value)).lower()
    mantissa, _, exponent = text.partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    if mantissa.endswith(".0"):
        decimals = 0
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


def run_all(laboratory: str, inputs: dict[str, Any]) -> LaboratoryWorkflow:
    """Run every stage of a laboratory and close it.

    Args:
        laboratory: Laboratory identifier.
        inputs: Its inputs.

    Returns:
        The closed workflow.

    References:
        [EQ-WF-LAB-010]. No mathematical equation is evaluated.

    """
    w = LaboratoryWorkflow(laboratory, inputs)
    w.assess_feasibility()
    w.register_protocol(approved_by="P. Approver")
    w.issue_plan()
    w.ingest()
    w.review_quality()
    w.infer()
    w.validate()
    w.record_decision(decided_by="P. Approver", text="accept the result")
    w.propose_next()
    w.close("finished")
    return w


class Base(unittest.TestCase):
    """Assertions shared by the laboratory tests."""

    def assertClose(self, actual: float, expected: float) -> None:
        """Assert relative agreement at 1e-12 (absolute near zero).

        Args:
            actual: Workflow value.
            expected: Direct value.

        References:
            [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - expected),
            RTOL * max(abs(expected), 1e-300) + 1e-300,
            msg=f"{actual} vs {expected}",
        )

    def assertStored(self, actual: float, stored: float) -> None:
        """Assert ``actual`` equals ``stored`` to half its last digit.

        Args:
            actual: Computed value.
            stored: Fixture value.

        References:
            [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - stored), half_unit(stored), msg=f"{actual} vs {stored}"
        )


class ThermalWorkflowTests(Base):
    """Laboratory 2 against its direct functions and fixture."""

    def test_fx_16_lab25_thermal_equals_direct_calls(self) -> None:
        """FX-16-LAB25-BASELINES: rows, lags and the peak equal direct calls."""
        w = run_all("thermal", THERMAL)
        rows = w.result("data")["rows"]
        for row, t in zip(rows, THERMAL["times"], strict=True):
            d = heater_step_response(t, 50.0, 5.0, 500.0, 10.0)
            for got, want in zip(
                row, (d.time, d.node_rise, d.sensor_rise, d.lag), strict=True
            ):
                self.assertClose(got, want)
        t_peak, peak = lag_peak(50.0, 5.0, 500.0, 10.0)
        inference = w.result("inference")
        self.assertClose(inference["lag_peak_time"], t_peak)
        self.assertClose(inference["lag_peak"], peak)

    def test_fx_16_lab25_thermal_stored_values(self) -> None:
        """FX-16-LAB25-BASELINES: stored node, sensor, lag and peak numbers."""
        out = fixture("FX-16-LAB25-BASELINES")["outputs"]
        w = run_all("thermal", THERMAL)
        rows = w.result("data")["rows"]
        for i, row in enumerate(rows):
            self.assertStored(row[1], out["T_node_K"][i])
            self.assertStored(row[2], out["T_sensor_K"][i])
            self.assertStored(row[3], out["sensor_lag_K"][i])
        inference = w.result("inference")
        self.assertStored(inference["lag_peak_time"], out["lag_peak_time_s"])
        self.assertStored(inference["lag_peak"], out["lag_peak_K"])

    def test_fx_16_lab25_thermal_energy_balance(self) -> None:
        """FX-16-LAB25-BASELINES: stored plus dissipated energy is 15000 J."""
        out = fixture("FX-16-LAB25-BASELINES")["outputs"]["energy_balance_J"]
        w = run_all("thermal", THERMAL)
        stored, lost = node_energy_balance(300.0, 50.0, 5.0, 500.0)
        self.assertStored(stored + lost, out[0])
        self.assertTrue(w.result("qc")["passed"])
        self.assertLess(w.result("qc")["max_relative_imbalance"], 1e-12)

    def test_thermal_step_check_falls_with_step(self) -> None:
        """The fixed-step error falls at 10, 5 and 2.5 s and the plan brackets."""
        w = run_all("thermal", THERMAL)
        v = w.result("validation")
        self.assertTrue(v["error_falls_with_step"])
        self.assertEqual(len(v["max_sensor_error"]), 3)
        self.assertTrue(w.result("plan")["brackets_lag_peak"])
        self.assertEqual(w.result("next")["proposed_times"], [])

    def test_thermal_unbracketed_schedule_proposes_the_peak(self) -> None:
        """A schedule without the peak interval gets the peak time proposed."""
        inputs = {**THERMAL, "times": [50.0, 100.0, 300.0]}
        w = run_all("thermal", inputs)
        t_peak, _ = lag_peak(50.0, 5.0, 500.0, 10.0)
        self.assertEqual(w.result("next")["proposed_times"], [t_peak])


class ImuWorkflowTests(Base):
    """Laboratory 3 against its direct functions and fixture."""

    def test_fx_16_lab_imu_equals_direct_calls(self) -> None:
        """FX-16-LAB-BASELINES: tilt and uncertainty equal direct calls."""
        w = run_all("imu", IMU)
        data = w.result("data")["rows"]
        got = w.result("inference")["attitudes"]
        for row, att in zip(data, got, strict=True):
            pitch, roll = tilt_from_gravity(*row)
            u = tilt_uncertainty(pitch, 0.01, 9.80665)
            self.assertClose(att["pitch_deg"], math.degrees(pitch))
            self.assertClose(att["roll_deg"], math.degrees(roll))
            self.assertClose(att["u_pitch"], u.u_pitch)
            if u.first_order_valid:
                self.assertClose(att["u_roll"], u.u_roll)
            self.assertEqual(att["first_order_valid"], u.first_order_valid)

    def test_fx_16_lab_imu_stored_values(self) -> None:
        """FX-16-LAB-BASELINES: stored analytic u(pitch) and u(roll)."""
        out = fixture("FX-16-LAB-BASELINES")["outputs"]["tilt"]
        att = run_all("imu", IMU).result("inference")["attitudes"]
        self.assertStored(att[0]["u_pitch"], out["pitch_0"]["u_pitch_analytic"])
        self.assertStored(att[1]["u_roll"], out["pitch_60"]["u_roll_analytic"])
        self.assertStored(att[2]["u_roll"], out["pitch_80"]["u_roll_analytic"])
        self.assertAlmostEqual(att[2]["roll_growth"], 5.8, delta=0.05)

    def test_imu_pitch_90_is_flagged_not_compared(self) -> None:
        """At 90 degrees the roll is undefined: flagged and left to the plan."""
        w = run_all("imu", IMU)
        self.assertEqual(w.result("validation")["roll_undefined_count"], 1)
        self.assertTrue(w.result("validation")["passed"])
        self.assertEqual(w.result("next")["avoid_pitch_deg"], [90.0])

    def test_imu_pitch_out_of_range_blocks_the_plan(self) -> None:
        """A pitch of 95 degrees is refused and recorded, state unchanged."""
        w = LaboratoryWorkflow("imu", {**IMU, "pitch_deg": [0.0, 95.0]})
        w.assess_feasibility()
        w.register_protocol(approved_by="P. Approver")
        before = w.state
        with self.assertRaises(CampaignInputError):
            w.issue_plan()
        self.assertIs(w.state, before)
        self.assertEqual(w.events[-1].kind, "blocked")
        again = LaboratoryWorkflow.from_json(w.to_json())
        self.assertEqual(again.fingerprint, w.fingerprint)


class StructuralWorkflowTests(Base):
    """Laboratory 4 against its direct functions and fixture."""

    def test_fx_16_lab_structural_equals_direct_calls(self) -> None:
        """FX-16-LAB-BASELINES: modes and u(omega) equal direct calls."""
        w = run_all("structural", STRUCTURAL)
        chain = TwoDofChain(1.0, 1.0, 1.0, 1.0)
        modes = chain.modes()
        data = w.result("data")
        for a, b in zip(data["omega"], modes.omega, strict=True):
            self.assertClose(a, b)
        for row, shape in zip(data["shapes"], modes.shapes, strict=True):
            for a, b in zip(row, shape, strict=True):
                self.assertClose(a, b)
        u = chain.omega_uncertainty(0.01, 0.01)
        for a, b in zip(w.result("inference")["u_omega"], u, strict=True):
            self.assertClose(a, b)

    def test_fx_16_lab_structural_stored_values(self) -> None:
        """FX-16-LAB-BASELINES: stored omega, ratio and first-order u(omega)."""
        out = fixture("FX-16-LAB-BASELINES")["outputs"]
        w = run_all("structural", STRUCTURAL)
        for a, b in zip(w.result("data")["omega"], out["omega"], strict=True):
            self.assertStored(a, b)
        self.assertStored(w.result("feasibility")["omega_ratio"], out["omega_ratio"])
        for a, b in zip(
            w.result("inference")["u_omega"], out["u_omega_first_order"], strict=True
        ):
            self.assertStored(a, b)

    def test_structural_held_out_condition(self) -> None:
        """Added mass lowers the frequencies and the trace identity holds."""
        w = run_all("structural", STRUCTURAL)
        v = w.result("validation")
        base = w.result("data")["omega"]
        for held, ref in zip(v["held_out_omega"], base, strict=True):
            self.assertLess(held, ref)
        self.assertLess(v["trace_gap_base"], 1e-12)
        self.assertLess(v["trace_gap_held_out"], 1e-12)
        self.assertTrue(w.result("qc")["passed"])

    def test_structural_held_out_equal_to_base_is_refused(self) -> None:
        """A held-out mass equal to the base mass blocks the plan."""
        w = LaboratoryWorkflow("structural", {**STRUCTURAL, "validation_m2": 1.0})
        w.assess_feasibility()
        w.register_protocol(approved_by="P. Approver")
        with self.assertRaises(CampaignInputError):
            w.issue_plan()


class RemoteSensingWorkflowTests(Base):
    """Laboratory 5 against its direct functions and fixture."""

    def test_fx_16_lab25_pixels_equals_direct_call(self) -> None:
        """FX-16-LAB25-BASELINES: the area-mean uncertainty equals the direct one."""
        w = run_all("remote_sensing", PIXELS)
        direct = pixel_mean_uncertainty(10, 0.1, 0.2, 2.0, 0.3)
        inference = w.result("inference")
        self.assertClose(inference["u_mean"], direct.u_mean)
        self.assertClose(
            inference["u_mean_if_independent"], direct.u_mean_if_independent
        )
        self.assertClose(w.result("feasibility")["u_mean"], direct.u_mean)

    def test_fx_16_lab25_pixels_stored_values(self) -> None:
        """FX-16-LAB25-BASELINES: u = 0.1795 against 0.11832 if independent."""
        out = fixture("FX-16-LAB25-BASELINES")["outputs"]
        inference = run_all("remote_sensing", PIXELS).result("inference")
        self.assertStored(inference["u_mean"], out["u_area_mean"])
        self.assertStored(
            inference["u_mean_if_independent"], out["u_area_mean_if_independent"]
        )
        self.assertGreater(inference["understatement_factor"], 1.5)

    def test_pixels_masked_row_uses_the_kept_covariance(self) -> None:
        """With pixels 2 and 7 masked, u is the kept sub-matrix mean."""
        w = run_all("remote_sensing", {**PIXELS, "masked": [2, 7]})
        kept = [0, 1, 3, 4, 5, 6, 8, 9]
        c, s, ell, i = 0.1, 0.2, 2.0, 0.3
        total = math.fsum(
            c * c + s * s * math.exp(-abs(a - b) / ell) + (i * i if a == b else 0.0)
            for a in kept
            for b in kept
        )
        self.assertClose(w.result("inference")["u_mean"], math.sqrt(total) / 8.0)
        self.assertTrue(w.result("validation")["passed"])

    def test_pixels_floor_and_target(self) -> None:
        """A target below the common error cannot be reached by averaging."""
        w = run_all("remote_sensing", {**PIXELS, "target_u": 0.05})
        nxt = w.result("next")
        self.assertFalse(nxt["reachable_by_averaging"])
        self.assertEqual(nxt["floor"], 0.1)

    def test_pixels_all_masked_is_refused(self) -> None:
        """Masking every pixel blocks the plan."""
        w = LaboratoryWorkflow("remote_sensing", {**PIXELS, "n": 2, "masked": [0, 1]})
        w.assess_feasibility()
        w.register_protocol(approved_by="P. Approver")
        with self.assertRaises(CampaignInputError):
            w.issue_plan()


class FingerprintTests(Base):
    """The fingerprint is stable and follows every input."""

    def test_fingerprint_is_stable_across_two_runs(self) -> None:
        """Two runs of the same inputs give the same record and fingerprint."""
        for lab, inputs in CASES.items():
            with self.subTest(lab=lab):
                a = run_all(lab, copy.deepcopy(inputs))
                b = run_all(lab, copy.deepcopy(inputs))
                self.assertEqual(a.fingerprint, b.fingerprint)
                self.assertEqual(a.to_json(), b.to_json())

    def test_fingerprint_changes_with_every_input(self) -> None:
        """Changing any one input changes the configuration and fingerprint."""
        for lab, inputs in CASES.items():
            base = LaboratoryWorkflow(lab, inputs)
            for name, value in CHANGES[lab].items():
                with self.subTest(lab=lab, name=name):
                    other = LaboratoryWorkflow(lab, {**inputs, name: value})
                    self.assertNotEqual(base.fingerprint, other.fingerprint)
                    self.assertNotEqual(
                        base.configuration_sha256, other.configuration_sha256
                    )

    def test_fingerprint_changes_with_a_stage_and_an_approver(self) -> None:
        """Running a stage, or naming another approver, changes the fingerprint."""
        w = LaboratoryWorkflow("imu", IMU)
        v = LaboratoryWorkflow("imu", IMU)
        start = w.fingerprint
        w.assess_feasibility()
        v.assess_feasibility()
        self.assertNotEqual(start, w.fingerprint)
        w.register_protocol(approved_by="A")
        v.register_protocol(approved_by="B")
        self.assertNotEqual(w.fingerprint, v.fingerprint)

    def test_unfavourable_result_is_recorded_not_refused(self) -> None:
        """A failed energy check is stored and the run goes on."""
        w = run_all("thermal", {**THERMAL, "energy_tolerance": 0.0})
        self.assertFalse(w.result("qc")["passed"])
        self.assertIs(w.state, CampaignState.CLOSED)
        self.assertIn("did not pass", w.to_markdown())


class StateMachineTests(Base):
    """Out-of-order stages are refused and append nothing."""

    STAGES: tuple[str, ...] = (
        "issue_plan",
        "ingest",
        "review_quality",
        "infer",
        "validate",
        "propose_next",
    )

    def call(self, w: LaboratoryWorkflow, name: str) -> Callable[[], Any]:
        """Return the stage method with its required arguments bound.

        Args:
            w: The workflow.
            name: Method name.

        Returns:
            A zero-argument callable.

        References:
            [EQ-WF-LAB-010]. No mathematical equation is evaluated.

        """
        if name == "register_protocol":
            return lambda: w.register_protocol(approved_by="P")
        if name == "record_decision":
            return lambda: w.record_decision(decided_by="P", text="t")
        if name == "close":
            return lambda: w.close("r")
        return getattr(w, name)  # type: ignore[no-any-return]

    def test_every_later_stage_is_refused_from_draft(self) -> None:
        """From the draft state every stage but feasibility is refused."""
        for lab, inputs in CASES.items():
            for name in (*self.STAGES, "register_protocol", "record_decision"):
                with self.subTest(lab=lab, stage=name):
                    w = LaboratoryWorkflow(lab, inputs)
                    with self.assertRaises(CampaignTransitionError):
                        self.call(w, name)()
                    self.assertEqual(w.events, ())
                    self.assertIs(w.state, CampaignState.DRAFT)

    def test_skipping_quality_review_is_refused(self) -> None:
        """Inference right after the data is refused and appends nothing."""
        for lab, inputs in CASES.items():
            with self.subTest(lab=lab):
                w = LaboratoryWorkflow(lab, inputs)
                w.assess_feasibility()
                w.register_protocol(approved_by="P")
                w.issue_plan()
                w.ingest()
                count = len(w.events)
                with self.assertRaises(CampaignTransitionError):
                    w.infer()
                with self.assertRaises(CampaignTransitionError):
                    w.validate()
                self.assertEqual(len(w.events), count)
                self.assertIs(w.state, CampaignState.DATA_INGESTED)

    def test_closed_run_accepts_nothing(self) -> None:
        """After close every stage is refused."""
        w = run_all("structural", STRUCTURAL)
        count = len(w.events)
        for name in ("assess_feasibility", *self.STAGES):
            with self.assertRaises(CampaignTransitionError):
                getattr(w, name)()
        self.assertEqual(len(w.events), count)

    def test_decision_and_protocol_need_a_named_person(self) -> None:
        """An empty approver or decider is refused as an input error."""
        w = LaboratoryWorkflow("thermal", THERMAL)
        w.assess_feasibility()
        with self.assertRaises(CampaignInputError):
            w.register_protocol(approved_by="  ")
        self.assertEqual(w.events[-1].kind, "blocked")
        self.assertIs(w.state, CampaignState.FEASIBILITY_ASSESSED)

    def test_fail_retry_abort_and_amend_paths(self) -> None:
        """A failure returns to the stage it left; abort ends the run."""
        w = LaboratoryWorkflow("thermal", THERMAL)
        w.assess_feasibility()
        w.register_protocol(approved_by="P")
        w.issue_plan()
        w.fail("sensor channel lost")
        self.assertIs(w.state, CampaignState.FAILED)
        with self.assertRaises(CampaignTransitionError):
            w.propose_next()
        w.retry()
        self.assertIs(w.state, CampaignState.PLAN_ISSUED)
        with self.assertRaises(CampaignTransitionError):
            w.retry()
        w.abort("stopped", by="P. Approver")
        self.assertIs(w.state, CampaignState.ABORTED)
        again = LaboratoryWorkflow.from_json(w.to_json())
        self.assertEqual(again.fingerprint, w.fingerprint)

    def test_repeated_quality_review_drops_later_results(self) -> None:
        """Reviewing again after inference drops the inference of the old review."""
        w = LaboratoryWorkflow("thermal", THERMAL)
        w.assess_feasibility()
        w.register_protocol(approved_by="P")
        w.issue_plan()
        w.ingest()
        w.review_quality()
        w.infer()
        w.review_quality()
        with self.assertRaises(KeyError):
            w.result("inference")
        self.assertTrue(w.result("qc")["passed"])


class RecordTests(Base):
    """Persistence, resume and tampering."""

    def test_json_round_trip_resumes_every_laboratory(self) -> None:
        """A saved record resumes to the same state, results and fingerprint."""
        for lab, inputs in CASES.items():
            with self.subTest(lab=lab):
                w = run_all(lab, inputs)
                r = LaboratoryWorkflow.from_json(w.to_json())
                self.assertEqual(r.fingerprint, w.fingerprint)
                self.assertEqual(r.state, w.state)
                self.assertEqual(r.result("inference"), w.result("inference"))
                self.assertEqual(r.to_markdown(), w.to_markdown())

    def test_partial_run_resumes_and_continues(self) -> None:
        """A run saved mid-way resumes and carries on to the same end."""
        w = LaboratoryWorkflow("remote_sensing", PIXELS)
        w.assess_feasibility()
        w.register_protocol(approved_by="P")
        w.issue_plan()
        r = LaboratoryWorkflow.from_json(w.to_json())
        for run in (w, r):
            run.ingest()
            run.review_quality()
            run.infer()
        self.assertEqual(r.fingerprint, w.fingerprint)

    def test_tampered_input_result_or_hash_is_refused(self) -> None:
        """An edited input, result or head hash fails the resume."""
        text = run_all("thermal", THERMAL).to_json()

        def edited(change: Callable[[dict[str, Any]], None]) -> str:
            """Return the record text after a change to its dictionary.

            Args:
                change: In-place edit.

            Returns:
                JSON text.

            References:
                [EQ-WF-LAB-010]. No mathematical equation is evaluated.

            """
            data = json.loads(text)
            change(data)
            return json.dumps(data)

        def inputs(d: dict[str, Any]) -> None:
            """Change an input.

            Args:
                d: Record dictionary.

            References:
                [EQ-WF-LAB-010]. No mathematical equation is evaluated.

            """
            d["configuration"]["inputs"]["heat"] = 51.0

        def result(d: dict[str, Any]) -> None:
            """Change a stored result.

            Args:
                d: Record dictionary.

            References:
                [EQ-WF-LAB-010]. No mathematical equation is evaluated.

            """
            d["events"][3]["payload"]["result"]["rows"][0][1] = 0.0

        def head(d: dict[str, Any]) -> None:
            """Change the head hash.

            Args:
                d: Record dictionary.

            References:
                [EQ-WF-LAB-010]. No mathematical equation is evaluated.

            """
            d["head_sha256"] = "0" * 64

        def schema(d: dict[str, Any]) -> None:
            """Change the schema version.

            Args:
                d: Record dictionary.

            References:
                [EQ-WF-LAB-010]. No mathematical equation is evaluated.

            """
            d["schema"] = "other/9"

        for change in (inputs, result, head, schema):
            with self.subTest(change=change.__name__):
                with self.assertRaises(CampaignIntegrityError):
                    LaboratoryWorkflow.from_json(edited(change))

    def test_inputs_are_checked(self) -> None:
        """Unknown laboratory, missing, unknown and non-finite inputs are refused."""
        with self.assertRaises(CampaignInputError):
            LaboratoryWorkflow("nope", {})
        with self.assertRaises(CampaignInputError):
            LaboratoryWorkflow("imu", {k: v for k, v in IMU.items() if k != "g"})
        with self.assertRaises(CampaignInputError):
            LaboratoryWorkflow("imu", {**IMU, "extra": 1.0})
        with self.assertRaises(CampaignInputError):
            LaboratoryWorkflow("imu", {**IMU, "sigma": float("nan")})
        with self.assertRaises(CampaignInputError):
            LaboratoryWorkflow("remote_sensing", {**PIXELS, "n": 10.5})
        with self.assertRaises(CampaignInputError):
            LaboratoryWorkflow("imu", {**IMU, "sigma": True})

    def test_invalid_physics_blocks_feasibility(self) -> None:
        """A negative conductance is a blocked event, not a result."""
        w = LaboratoryWorkflow("thermal", {**THERMAL, "conductance": -5.0})
        with self.assertRaises(CampaignInputError):
            w.assess_feasibility()
        self.assertEqual(w.events[-1].kind, "blocked")
        self.assertIs(w.state, CampaignState.DRAFT)

    def test_report_and_files(self) -> None:
        """The report says it is synthetic and carries the fingerprint."""
        w = run_all("imu", IMU)
        text = w.to_markdown()
        self.assertIn("Synthetic run", text)
        self.assertIn(w.fingerprint, text)
        with tempfile.TemporaryDirectory() as folder:
            record = w.export_record(Path(folder) / "r.json")
            report = w.export_report(Path(folder) / "r.md")
            self.assertEqual(
                LaboratoryWorkflow.from_json(record.read_text("utf-8")).fingerprint,
                w.fingerprint,
            )
            self.assertEqual(report.read_text("utf-8"), text)

    def test_registry_lists_four_laboratories(self) -> None:
        """Laboratories 2 to 5 are registered by identifier."""
        self.assertEqual(sorted(s.number for s in LABORATORIES.values()), [2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
