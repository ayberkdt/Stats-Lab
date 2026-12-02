# 16 — MeasurementStudy, ExperimentalStudy, ExperimentCampaign and aerospace applications [P1]

## Goal

Deliver coherent, reusable, testable workflows that follow the existing `UQStudy` and `InverseStudy` conventions. The goal is an end-to-end scientific record and recommendation, not a collection of unrelated demos.

- Physical experiment execution and hardware control remain external, human-approved processes.
- Reuse the current aerospace thermal, attitude, modal-updating, orbital and telemetry models after inspecting their signatures and limitations.
- Every synthetic case is clearly marked synthetic, including generated plots and data.

## A. Workflow contract and state machine

**Workflows.** The names are proposed: adapt them to the existing APIs while keeping a single orchestration interface.

- `MeasurementStudy`: load the measurement context and instrument and certificate records, evaluate capability, ingest calibration evidence, fit the calibration, correct or infer measurands, propagate uncertainty and generate the report.
- `ExperimentalStudy`: specify objective and estimands, protocol and candidate designs, prospective power or precision, run plan, data import, QC, analysis and validation.
- `ExperimentCampaign`: versioned protocol, multiple runs and instruments, current belief, resources and history, staged decisions and next-experiment suggestions.

**States:** draft → feasibility assessed → protocol registered → plan issued → data ingested → QC reviewed → inference complete → validation evaluated → decision recorded → next plan proposed / closed.

Allow explicit failure, incomplete, aborted and amendment transitions.

**Rules.**

- Preserve prior records and evidence. Never alter completed run plans or raw observations in place.
- Block a stage when its required inputs are invalid, not because a result is unfavourable.
- An independent validation run must not be used for calibration or model selection unless it is reclassified and a new validation is requested.
- Track the real run count, independent unit count, planned and actual cost, model evaluation budget, failed attempts and child seeds.

**Persistence.**

- Schema-versioned deterministic JSON and Markdown.
- Resume with configuration and evidence hashes.
- Callable models through a registered identifier and version, never arbitrary serialized code.
- Never pretend a plan was actually performed.

## B. Illustrative future API (adapt rather than blindly copying)

```python
# Proposed API, not code that exists at the audit SHA.
campaign = ExperimentCampaign(
    model=physical_model,
    observation_model=instrument_chain,
    objective=objective,
    constraints=approved_constraints,
    budget=budget,
    seed=2026,
)
capability = campaign.assess_feasibility()
plan = campaign.design(criterion="goal_information", include_calibration=True)
protocol = campaign.register_protocol(plan, approved_by="user-supplied")
campaign.ingest(raw_file, schema=declared_schema, run_id=executed_run_id)
campaign.review_quality(policy=predeclared_policy)
campaign.calibrate(calibration_data)
campaign.infer(method="bayesian")
campaign.validate(holdout=independent_runs)
campaign.assess_conformity(specification, decision_rule)
proposal = campaign.propose_next(criterion="net_evsi")
campaign.export_report("campaign_report.md")
campaign.export_record("campaign_record.json")
```

Every stage is callable independently, with a clear error and evidence status. Both frequentist and Bayesian paths are allowed, with explicit semantics.

**Report contents:**

- run sheet, actual versus planned, and equipment status;
- calibration residuals, the source table and covariance;
- diagnostics, uncertainty intervals and inference results;
- validation limits, decisions and alternative analyses;
- the proposed next measurement and its cost.

**Plots.** Use the existing visualization standards with light and dark accessibility checks, and captions built from computed values. No plot may hide failed fits or excluded data.

## C. Mandatory laboratory 1 — reference calibration (first vertical slice)

**Setup.**

- A low-risk benchtop displacement, temperature or reference-resistance model with known synthetic gain and offset and a common reference offset.
- A prospective target on corrected measurement uncertainty and budget.
- Randomized reference levels and repeated sessions (07).
- Raw CSV including instrument ID, timestamp, reference ID and one saturated indication (09).

**Analysis.**

- Fit the OLS baseline and errors-in-variables with covariance (05 B). Infer a new measurand with the calibration posterior (05 C).
- Hold out a reference level or session, and show uncertainty coverage and the extrapolation warning.
- Evaluate a user-defined engineering tolerance with an inconclusive option (14).
- Include an expired certificate, a confounded design and a deliberately unsuccessful calibration branch.

**Numeric acceptance for this lab.** Every number comes from a fixture:

- the shared-reference covariance (FX-02-SHARED-REF);
- the straight-line fits against the York test case (FX-05-YORK-PEARSON);
- inverse prediction with its first-order gap (FX-05-INVERSE);
- the precision floor (FX-08-SHARED-FLOOR);
- the conformity risks (FX-14-SPECIFIC-RISK).

**The recommendation step must reproduce the calibration-versus-repeats ranking** (FX-14-CAL-VS-REPEATS: net value 0.178972 for one calibration plus two repeats against 0.167831 for ten repeats). Additional repeated measurements must be compared with an improved independent reference measurement through EIG (FX-12-EIG-SHARED-OFFSET) and EVSI. An exact independent linear-Gaussian or quadrature oracle covers the simplified version.

Use this lab to drive P0 before further breadth.

## D. Laboratory 2 — spacecraft thermal model correlation

**Model.** Use a two- or three-node lumped thermal network from the existing inverse thermal correlation where available.

- Define temperature, thermal capacitance, conductance, heat-input uncertainty and the environmental boundary.
- Physical ODE energy balance with known units and initial conditions.
- Thermocouples have offset, time constant (FX-10-ZOH-FIRST-ORDER), shared reference, noise and irregular acquisition.

**Design.** Plan steady and transient experiment types, and sensor and sample schedules, within externally supplied admissible bounds. Compare local Fisher and goal-oriented criteria on the maximum predicted flight temperature, not only on the parameters (12).

**Identifiability and estimation.**

- Demonstrate steady-state confounding, and use an independent transient or calibration reference to improve estimability (11).
- Estimate conductance with joint nuisance and discrepancy.
- Validate on an untouched transient regime.
- Propagate to the flight-temperature prediction, with numerical integration error kept separate.

**Comparisons and checks.**

- Compare naive instantaneous sensors with the dynamic sensor model.
- Include negative results, prior sensitivity, credible and coverage bands, and conformity under a synthetic user-defined limit.
- Check energy conservation and a manufactured analytic solution, with independent step-size convergence. Baseline: a single node (time constant 100 s, heated by a 50 W step to a final rise of 10 K with G = 5 W/K) read by a first-order sensor (10 s) has a closed-form sensor reading. An adaptive ODE solver must converge to it as its tolerance tightens, and the sensor lags the node by 0.60 K at 10 s and 0.67 K at 50 s, with a peak of 0.77 K at 25.6 s, when node and sensor rise at the same rate (FX-16-LAB25-BASELINES: 0.5966, 0.6664, 0.7743, 25.58).
- Test holdout coverage across seeds.

No claim of real mission-hardware qualification.

## E. Laboratory 3 — IMU and attitude measurement

**Data.** Synthetic reference motion and inertial sensor observations: bias, scale, misalignment, temperature effect, colored noise and timing jitter.

**Design and estimation.**

- Choose admissible calibration orientations and rate profiles by identifiability, within an explicitly provided abstract design space (no actual rig commands).
- Estimate calibration parameters.
- Characterize noise with the Allan deviation and its uncertainty (FX-10-ALLAN-WHITE). Validate the estimators first on the SP 1065 suites (FX-10-SP1065-SUITES). Interpret slopes as in R117.
- Propagate to attitude state estimation with the existing filtering and consistency tools.

**Checks.**

- Hold out independent trajectories.
- Check reference quaternion and rotation-frame conventions and the state-covariance mapping.
- Compare independent sensor errors with common calibration sources, and report uncertainty and observability.
- Test the exact static gravity-vector geometry, a white-noise baseline and an analytic linear KF case. For the geometry, with isotropic noise sigma = 0.01 m/s² per axis and to first order, u(pitch) = sigma/g at any attitude more than a few sigma/g rad (about 0.2 degrees here) from ±90 degrees, while u(roll) = sigma/(g cos pitch) grows to 5.8 times its level value at 80 degrees and is undefined at 90 degrees (FX-16-LAB-BASELINES: 0.00102, 0.005872).

Use public data only if rights and metadata permit, and distinguish unknown instrument reference uncertainty.

## F. Laboratory 4 — structural vibration and model updating

**Model.** A low-order mass-spring or beam model, with accelerometer dynamics, input reference uncertainty, repeated mounting and run effects.

**Identification.**

- Select sensor locations and abstract excitation candidates for modal parameter identification.
- Recover the frequency response with Welch and cross spectra (FX-10-PSD-WHITE for the normalization), with uncertainty, modal frequencies and shapes.
- Compare modal updating with discrepancy.
- Demonstrate mirror-symmetry and alias ambiguity with frequency-only data, and show that an additional mode-shape observation improves identification in a specific case.

**Separation and validation.**

- Separate model errors from sensor uncertainties, and fit grouped variance components (06 B).
- Validate on an independent condition.
- Use an analytical eigenvalue baseline, an independent frequency fixture, and explicit mode-shape sign and scale conventions. Baseline: a fixed-free two-mass chain with unit masses and stiffnesses has omega = 0.618 and 1.618 rad/s. With 1 % independent stiffness uncertainty, first-order eigenvalue sensitivities give u(omega) = 0.0024 and 0.0063 rad/s, matching Monte Carlo (FX-16-LAB-BASELINES: 0.6180339887, 1.618033989, 0.002394, 0.006267).

Avoid claiming real structural qualification.

## G. Laboratory 5 — remote sensing and correlated measurements

**Data.** A small public FIDUCEO subset (R19), analysed with the error-correlation principles of R155, or a synthetic radiance grid with explicit provenance. Include common calibration error, detector noise, and spatial and channel correlation.

**Analysis.**

- Propagate radiance to a derived quantity through vector GUM and Monte Carlo (03).
- Estimate an area average and its uncertainty while preserving covariance.
- Compare incorrect independent pixels with the correct common error.
- Handle missing pixels, saturation and uncertainty propagation during resampling (FX-09-INTERP-COV).
- Use an analytical small covariance case. Baseline: the mean of ten pixels with common (0.10), exponentially correlated (0.20, length 2) and independent (0.30) errors has u = 0.1795. Treating all errors as independent gives 0.118 (FX-16-LAB25-BASELINES: 0.1795, 0.11832).

Use a real-data example only if the dataset and its usage conditions are verified. No invented satellite observations.

## H. Additional applications after the mandatory labs

Candidates:

- optical bench alignment;
- spacecraft power-test repeated measurements;
- orbit-determination range and clock calibration, and sensor scheduling;
- inverse heat conduction from embedded sensor data;
- wind-tunnel data and model comparison with declared simplified physical models;
- material strength qualification from destructive tests. NIST TN 1900 E14 (R160, read) gives the reference case: 32 alumina flexure specimens fitted by a Weibull model.
  - Characteristic strength 383 MPa, with a profile-likelihood interval of 369 to 398 MPa (FX-16-TN1900-E14: 383.492, 369.04, 397.76).
  - Mean strength 365 MPa, with a bootstrap interval of 349 to 379 MPa (FX-16-TN1900-E14: 364.94, 349.55, 379.65).
  - The two strengths are different measurands, and the report names the one it gives. The interval method (profile, Wald or bootstrap) is recorded, because the endpoints differ in the last digit.

Each uses the same workflow rather than a separate bespoke analysis. For orbital applications, use an external high-fidelity propagator adapter if one is supplied; verify the measurement time scale, frame and covariance, and compare numerical with observed errors. Do not extend hardware operating instructions: the focus is measurement science and statistical analysis.

## Acceptance

- At least one physical-data-format vertical slice and three fully reproducible engineering labs (synthetic accepted if labelled), with testable numeric output, end-to-end failure paths and independent numerical baselines.
- One public real-data verification example from 19 with provenance. If unavailable, record the blocker without mislabelling synthetic data.
- One shared observation model and source graph survives the design, calibration, inverse, validation, risk and next-plan stages.
- The report runs from a clean checkout, offline, with seeded outputs and a documented optional plot backend.
- The workflow demonstrates stopping on budget, and one recommendation that favours calibration over data volume (FX-14-CAL-VS-REPEATS).
- All limitations and human-approval boundaries are preserved.

**Sources:** R19, R117, R155, R160.
