# ADR-0212: Laboratories 2 to 5 as workflows with a record, a report and a fingerprint

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

Laboratory 1 (reference calibration) runs through
`workflow.ExperimentCampaign`: the states of part A of work package 16, an
append-only hash-chained record, refusal of out-of-order stages, and JSON and
Markdown outputs (ADR-0161 amendment). Laboratories 2 to 5 (thermal model
correlation, IMU and attitude, structural vibration, remote sensing) exist as
standalone example scripts and as the analytic baselines of
`measurement.data.laboratories`; none of them could be run as a recorded
workflow, resumed, or compared by a fingerprint.

## Decision

1. **New module `workflow.laboratory_runs` (layer 7)**, standard library
   only, with `LaboratoryWorkflow`, `LaboratorySpec` and the registry
   `LABORATORIES` ("thermal", "imu", "structural", "remote_sensing", version
   "1"). The class reuses `CampaignState`, `TRANSITIONS`, `CampaignEvent`, the
   event hash and the campaign's error classes; it adds no formula. Every
   stage is one method (`assess_feasibility`, `register_protocol`,
   `issue_plan`, `ingest`, `review_quality`, `infer`, `validate`,
   `record_decision`, `propose_next`, `close`, plus `abort`, `fail`, `retry`)
   that calls an existing function:
   - thermal (laboratory 2): `heater_step_response`, `lag_peak`,
     `node_energy_balance` and the fixed-step check by
     `numerics.integrate_fixed_step` [EQ-WF-LAB-011];
   - IMU (laboratory 3): `tilt_from_gravity` and `tilt_uncertainty`
     [EQ-WF-LAB-012];
   - structural (laboratory 4): `TwoDofChain.modes` and `omega_uncertainty`
     [EQ-WF-LAB-013];
   - remote sensing (laboratory 5): `pixel_covariance` and
     `pixel_mean_uncertainty`, with missing pixels [EQ-WF-LAB-014].
2. **One record contract** [EQ-WF-LAB-010]. A configuration (laboratory,
   version, inputs) has a SHA-256; the first event chains from it. An
   out-of-order call raises `CampaignTransitionError` and appends nothing; an
   invalid input found in a stage is a `blocked` event and a
   `CampaignInputError` with the state unchanged; a failed quality or
   validation check is stored and the run goes on. Protocol approval, the
   decision and an abort take a named person. The data of every laboratory are
   closed-form model values and the report says so.
3. **Fingerprint and resume.** The fingerprint is the SHA-256 of the schema,
   the configuration hash and the head of the chain. `from_json` replays each
   stage from its recorded arguments and requires the replayed event to equal
   the stored one, so a changed input, argument or result is refused even when
   the hashes are recomputed.

## Consequences

- The workflow wraps the library kernels of the laboratories
  (`measurement.data.laboratories` and `numerics.integrate_fixed_step`). The
  replicated simulations, fits and figures of the example scripts
  (`examples/thermal_correlation_measurement_lab.py`,
  `examples/imu_attitude_measurement_lab.py`,
  `examples/structural_modal_measurement_lab.py`,
  `examples/remote_sensing_measurement_lab.py`) stay standalone; they are not
  run by the workflow and a layer-7 module does not import an example.
- A resumed record recomputes every stage and compares exactly, so a record
  written on a platform whose libm differs in the last place can be refused on
  another; the refusal is the intended failure.
- Open: the Weibull strength summary (laboratory part H) is not a workflow; a
  real FIDUCEO subset, accelerometer dynamics and a discrepancy term in
  laboratory 4, and the other applications of part H are not started. The
  campaign's calibration stages (`calibrate`, `infer_bayesian`,
  `search_design`) are specific to the straight-line calibration of laboratory
  1 and are not reused here.
- Every case is synthetic; no claim is made about real hardware.

## Verification evidence

`tests/test_workflow_laboratory_runs.py`, with fixture IDs in the test names.
Workflow values equal direct calls at relative 1e-12; stored values within half
a unit of the last stored digit:

- FX-16-LAB25-BASELINES (laboratory 2): sensor lag 0.5966, 0.6664, 0.4087 and
  0.05532 K at 10, 50, 100 and 300 s; node rises 0.951626, 3.93469, 6.32121 and
  9.50213 K; lag peak 0.7743 K at 25.58 s; stored plus dissipated energy 15000
  J at 300 s; the energy imbalance is below 1e-12 and the fixed-step sensor
  error falls with the steps 10, 5 and 2.5 s.
- FX-16-LAB-BASELINES (laboratories 3 and 4): `u(pitch)` 0.00102 at level,
  `u(roll)` 0.002039 at 60 degrees and 0.005872 at 80 degrees (growth 5.76),
  the roll flagged undefined at 90 degrees; `omega` 0.6180339887 and
  1.618033989, ratio 2.618033989, first-order `u(omega)` 0.002394 and 0.006267;
  added mass lowers both frequencies and the trace identity holds to 1e-12.
- FX-16-LAB25-BASELINES (laboratory 5): `u` 0.1795 against 0.11832 if the
  pixels were independent (factor 1.517); a kept-set value with two masked
  pixels equals the direct sub-matrix sum at 1e-12; the target 0.05 below the
  common error 0.1 is reported as not reachable by averaging.
- For each laboratory: two runs give identical JSON and fingerprint; changing
  any single input changes the configuration hash and the fingerprint; every
  later stage is refused from the draft state without an event; inference
  right after the data is refused; a closed run accepts nothing; an edited
  input, result, head hash or schema fails the resume.
