# ADR-0161: Analytic baselines for the measurement laboratories

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 16 of the measurement roadmap defines a workflow contract and
five laboratories (reference calibration, spacecraft thermal correlation,
IMU and attitude, structural vibration, remote sensing), each with an
independent analytic baseline against which a numerical pipeline is checked,
and a materials example (NIST TN 1900 E14). The orchestration classes
(`MeasurementStudy`, `ExperimentalStudy`, `ExperimentCampaign`) depend on
the design, inverse and risk stages that other work packages deliver, and
are not part of this change. What the laboratories need now is the small set
of closed-form kernels that reproduce the baselines.

## Decision

1. **New module `measurement.data.laboratories` (layer 5)**, standard library
   only. No existing laboratory package fits: `methodlab` (layer 7) is a
   method-development harness, `measurement.quality_control.interlaboratory` concerns
   comparisons between laboratories, and the aerospace thermal and attitude
   models sit above layer 5, so the baselines live beside the measurement
   code they check. The module contains:
   - `tilt_from_gravity` and `tilt_uncertainty` (pitch and roll from a
     static accelerometer, first-order `sigma / g` and
     `sigma / (g cos pitch)`, the roll singularity at ±90 degrees reported
     as an infinite uncertainty and a `first_order_valid` flag that trips
     within three `sigma / g` of vertical) [EQ-MEAS-LAB-001];
   - `TwoDofChain` (fixed-free two-mass chain, closed-form eigenvalues,
     mass-normalised shapes with the sign fixed so the largest component is
     positive, first-order `u(omega)`) [EQ-MEAS-LAB-002];
   - `heater_step_response`, `lag_peak` and `node_energy_balance` (closed
     form node and first-order sensor after a heater step, the lag
     `tau_s dT_s/dt`, its peak, and the energy balance) [EQ-MEAS-LAB-003];
   - `pixel_covariance` and `pixel_mean_uncertainty` (area mean with common,
     exponentially correlated and independent errors) [EQ-MEAS-LAB-004];
   - `weibull_strength_summary` (maximum-likelihood Weibull fit from the
     existing `stats.inference.fit_weibull_mle`, observed-information covariance,
     profile-likelihood and Wald intervals for the scale, delta-method and
     parametric-bootstrap uncertainty of the mean strength) [EQ-MEAS-LAB-005].
     The summary names both measurands, characteristic strength and mean
     strength, and records the interval methods.
2. All cases are synthetic or published-value baselines; none is a claim
   about real hardware, and no FIDUCEO or satellite data are used.

## Consequences

- The workflow state machine, persistence with hashes, run and budget
  tracking, reports and plots of part A and B are open, as are laboratory 1
  as a vertical slice, the thermal network and ODE correlation, the IMU
  calibration and Allan characterization, modal updating with Welch spectra,
  a real FIDUCEO subset, vector-GUM propagation to a derived quantity, and
  the additional applications of part H other than E14.
- The adaptive-solver errors stored in FX-16-LAB25-BASELINES belong to a
  DOP853 run and are not reproduced; the library has no adaptive ODE
  solver. The test integrates the same two equations with a fixed-step RK4
  and checks fourth-order convergence to the closed form.
- Eigenvectors of the 2-DOF chain are closed form for two degrees of
  freedom only.
- The bootstrap interval of the mean strength depends on the random stream;
  it agrees with the stored interval within the 1.5 MPa the fixture states
  for a simulation, not digit for digit.

## Verification evidence

`tests/test_measurement_traceability_labs.py`, with fixture IDs in the test
names:

- FX-16-LAB-BASELINES: `u(pitch)` 0.00102 and `u(roll)` 0.00102, 0.002039
  and 0.005872 at pitch 0, 60 and 80 degrees (5.76 times the level value at
  80), infinite roll uncertainty at 90 degrees, simulation within 3 % at
  0, 60 and 80 degrees, the Rayleigh value `sqrt(2 - pi/2) sigma / g` at 90
  degrees; eigenvalues 0.3819660113 and 2.618033989, `omega` 0.6180339887
  and 1.618033989, ratio 2.618033989 (golden ratio squared) at relative
  1e-12, first-order `u(omega)` 0.002394 and 0.006267 rad/s against a
  simulation within 4 %; mass-orthonormal shapes and `K phi = lambda M phi`.
- FX-16-LAB25-BASELINES: node rise 0.951626, 3.93469, 6.32121, 9.50213 K,
  sensor rise 0.355006, 3.26826, 5.9125, 9.44681 K, lag 0.5966, 0.6664,
  0.4087, 0.05532 K at 10, 50, 100, 300 s, peak lag 0.7743 K at 25.58 s
  with equal node and sensor rates there, energy balance 15000 J, RK4
  convergence to the closed form (error below 1e-8 at 240 steps),
  `u(mean)` 0.1795 and 0.11832 if independent, a simulation within four
  standard errors.
- FX-16-TN1900-E14: shape 10.071, scale 383.492 MPa, `u` 1.44 and
  7.08 MPa, correlation 0.308, profile interval 369.04 to 397.76 MPa, Wald
  interval 369.63 to 397.36 MPa, mean strength 364.94 MPa with `u` 7.7 MPa,
  bootstrap mean and interval within 1.5 MPa of 365.02 and 349.55 to
  379.65 MPa, and the profile endpoints sitting at a log-likelihood drop of
  3.8415.

References: [REF-POSSOLO-2015], [REF-JCGM-100-2008], [REF-MITTAZ-2019],
[REF-FIDUCEO-FCDR].

## Amendment: the experiment campaign and the reference calibration laboratory

Date: 2026-12-02. The workflow contract of part A of work package 16 and its
first vertical slice (laboratory 1, part C) are delivered. Decisions 1 and 2
above do not change.

### Decision

3. **New module `workflow.campaign` (layer 7)** with `ExperimentCampaign`,
   the one orchestration interface (the proposed `MeasurementStudy` and
   `ExperimentalStudy` are not separate classes: their stages are methods of
   the campaign, each callable on its own with a clear error). The module
   follows the `UQStudy` conventions of one root seed with named child
   seeds, stage records with cost and provenance, and JSON and Markdown
   reports. It adds no formula; every number comes from the measurement,
   design and risk functions it calls (`ols_line`, `york_line`,
   `inverse_prediction`, `holdout_check`, `TraceabilityGraph.assess`,
   `shared_bias_sample_size`, `decide_conformity`,
   `effective_noise_variance`, `normal_value_of_information`,
   `shared_offset_information_gain`). It contains:
   - `CampaignState` and `TRANSITIONS`: draft, feasibility assessed,
     protocol registered, plan issued, data ingested, QC reviewed, inference
     complete, validation evaluated, decision recorded, next plan proposed,
     closed, plus failed, incomplete and aborted. An amendment returns to
     protocol registered under a new version; failed returns to the stage it
     left (`retry`); incomplete accepts more data. A call out of order raises
     `CampaignTransitionError` and appends nothing.
   - An append-only event record. Each event carries the state change, a
     JSON-safe payload and a SHA-256 hash that includes the previous
     event's hash. All derived state (plans, raw data, roles, fits, counts,
     seeds) is replayed from the events by one function, so a live campaign
     and a resumed one cannot differ. A completed plan and a raw
     observation are never edited: a correction is an `amend` or a
     `reclassify` event.
   - Blocking only for invalid inputs. A refusal (an undeclared column, a
     run no plan issued or one already ingested, a plan above the cost
     budget or the approved range, a fit with fewer than two usable levels)
     is a `blocked` event and a `CampaignInputError`. An unfavourable result
     is stored and the campaign goes on: an infeasible target, a plan
     confounded with time, an excluded record, an inapplicable certificate
     (under the predeclared policy `"flag"`; the policy `"block"` turns it
     into a refusal), a fit that did not converge, a failed held-out check,
     an inconclusive decision.
   - The validation rule. Runs planned as held-out take the role
     `uq.validation` and are never used by `calibrate`; asking for them is
     refused until `reclassify` moves them (validation to calibration only,
     with a reason). Reclassification keeps the raw records and the old
     events, drops the fit, inferences, validation and conformity from the
     current view, returns the campaign to QC reviewed, and opens a request
     for a new validation on independent runs, which `validate` reports
     until one exists.
   - A plan is reported as performed only for the runs whose data were
     ingested (`plan_status`: not performed, partially performed,
     performed). Counts of planned and performed runs, independent units
     (the `independent_unit` column, otherwise one per run), planned and
     actual cost, charged model evaluations, failed attempts, refusals and
     child seeds come from the record (`CampaignLedger`). A plan or a
     charge above the declared budget is refused and recorded.
   - Persistence: `to_json` writes sorted keys, `probstat.campaign/1` as the
     schema version, the SHA-256 of the configuration, of the evidence
     (plans, raw data, reclassifications, amendments) and of the chain head.
     `from_json` replays the events and refuses on a configuration, chain,
     state-change, raw-file or evidence mismatch. Models are stored as a
     registered identifier and version (`ModelRegistry`, `ModelReference`),
     never as code; a resume with a registry checks that each one resolves.
     `to_markdown` puts the findings first, then the run sheet, equipment
     and certificate status, calibration table and residuals by session,
     source table and covariance, inference, validation, conformity, the
     ranking of next measurements and the history.
   - People stay in the loop: protocol approval, amendments, the decision
     and an abort take a named person as a required argument; the campaign
     never infers one and never controls hardware.
4. **`examples/measurement_reference_calibration_lab.py`** is laboratory 1.
   A synthetic thermistor is calibrated against a reference thermometer
   (invented gain, offset, noise, session offsets and a common reference
   error). The lab runs the campaign from feasibility to the
   next-measurement choice with a randomized plan, held-out levels at
   35 degC (inside the calibrated range) and 60 degC (outside it), raw CSV
   with instrument ID, timestamp, reference ID and one saturated indication,
   an expired reference certificate, ordinary and York fits, inverse
   prediction with a Monte Carlo gap, validation, a tolerance decision with
   an inconclusive outcome, and the ranking of repeats against a
   calibration. Three more campaigns show a design confounded with time, a
   calibration that fails because the upper range saturates, and a
   reclassification. One figure (calibration residuals by session) goes
   through `save_figure`. The closed-form and published-value checks of
   part C are functions of the lab with fixture IDs:
   `shared_reference_covariance`, `york_pearson_case`, `inverse_case`,
   `precision_floor`, `specific_risk_case`, `information_saturation`. The
   lab contract test maps the lab to
   `tests/test_measurement_reference_calibration_lab.py`.

### Consequences

- Open: `MeasurementStudy` and `ExperimentalStudy` as separate entry points,
  the Bayesian inference path of the campaign (`infer` is the first-order
  frequentist inverse prediction with an optional Monte Carlo check), a
  campaign design stage that searches designs (`issue_plan` takes levels
  given by the caller), the grouped variance components of session effects
  (the lab shows the session offsets in the residuals and does not model
  them), campaign-level plots, laboratories 2 to 5 and the applications of
  part H.
- The York fit treats the reference uncertainties as independent per point;
  the common reference offset is added in quadrature to the inferred value
  (a stated simplification, not the full covariance of the shared source).
- The recommendation step of the lab uses the standardized decision
  problem of FX-14-CAL-VS-REPEATS, not the thermistor numbers.
- The certificate check is a metadata check; it confirms no traceability.
- Every number is synthetic; the lab claims nothing about a real instrument.

### Verification evidence

`tests/test_workflow_campaign.py` (state machine, append-only record,
blocking rules, reclassification, JSON round trip and tampering, resume,
aborted, failed, incomplete and amendment paths, budget) and
`tests/test_measurement_reference_calibration_lab.py`, with fixture IDs in
the test names:

- FX-02-SHARED-REF: covariance [[5, 4], [4, 5]], variance 2 of the
  difference, 4.5 of the mean and 2.5 if independence were assumed.
- FX-05-YORK-PEARSON: York slope -0.48053341, intercept 5.4799102, `S`
  11.866353, `u` 0.057985 and 0.294971 (scaled 0.0706203 and 0.359247),
  ordinary slope -0.53957727 and intercept 5.7611852.
- FX-05-INVERSE: `x` 3, first-order `u` 0.1368393218, gradient (0.5, -0.5,
  -1.5), Monte Carlo 0.13814 at 200 000 draws against the stored 0.1382
  within the combined standard error (gap +0.95 percent, stored 1 percent).
- FX-08-SHARED-FLOOR: 45 readings for `u` 0.25; 0.20 infeasible; the floor
  variance 0.04.
- FX-14-SPECIFIC-RISK: 0.1586552539 (accept at p_c 0.8413447461); the
  strict rule (accept at 0.95) is inconclusive.
- FX-14-CAL-VS-REPEATS: `r_eff` 0.6 and 0.5454545455, EVSI 0.1878311337 and
  0.1929716729, net value 0.167831 for ten repeats and 0.178972 for one
  calibration plus two repeats; the campaign recommends the calibration, and
  its information gain (0.5207 against 0.4904 nats) ranks the options alike.
- FX-12-EIG-SHARED-OFFSET: 0.649641, 0.952119 and 1.056482 nats at n = 1, 5
  and 20, limit 1.098612.

References: [REF-JCGM-100-2008], [REF-JCGM-106-2012],
[REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004], [REF-CANTRELL-2008],
[REF-ISO-IEC-17025-2017], [REF-RAIFFA-SCHLAIFER-1961].

## Amendment: standalone laboratories 2 and 3

Date: 2026-12-02.

Decision 3. Two laboratories are added as standalone scripts that call library
functions and do not use a workflow state machine (the orchestration classes
remain open as stated under Consequences):

- `examples/thermal_correlation_measurement_lab.py` (laboratory 2): a two-node
  linear network with closed-form modal response, read by thermocouples with a
  first-order lag [EQ-MEAS-LAB-101]; conductances by generalized least squares
  with the covariance of a source graph (white noise, channel offsets, a
  session-wide reference, a run-wide heater error); library calls are
  `inverse.identification.thermal_network` (backward Euler transient and energy residual),
  `measurement.signal.instruments.FirstOrderSensor`, `measurement.estimation.consistency.gls_fusion`,
  `uq.SourceGraph` and `measurement.data.laboratories` (FX-16-LAB25-BASELINES). The
  bias of a fit that omits the sensor lag has a first-order formula
  [EQ-MEAS-LAB-102].
- `examples/imu_attitude_measurement_lab.py` (laboratory 3): a quantized gyro
  record characterized with `measurement.signal.spectral.allan_deviation_interval`,
  `identify_noise_lag1` and `engineering.aerospace.attitude_estimation.fit_allan_noise`
  after validation on the SP 1065 suites; the angle drift of the gyro
  [EQ-MEAS-LAB-103], the quantization-equivalent angle random walk
  [EQ-MEAS-LAB-104], the cancellation of a common scale error in tilt
  [EQ-MEAS-LAB-105], and a two-state filter checked by NEES on held-out
  trajectories.

Consequences added. Both laboratories are synthetic. The thermal laboratory
uses a linear conduction network with a closed-form solution and reports the
backward Euler error of the library transient separately; the covariance of
the readings is rebuilt at the first-pass estimate because the heater column
is the model rise. No discrepancy term, prior sensitivity, radiative
nonlinearity, or goal-oriented design search is included. The IMU laboratory
does not choose calibration orientations and has no quaternion convention
check (the library has no quaternion code); flicker noise, misalignment,
temperature effects and timing jitter are not simulated. The Allan intervals
use the SP 1065 Table 5 approximation of the degrees of freedom. The
laboratories register themselves in `tests/test_lab_contract.py` and run in
CI with the other laboratories.

Verification evidence added. `tests/test_thermal_correlation_measurement_lab.py`
(25 tests): FX-16-LAB25-BASELINES lag 0.5966, 0.6664, 0.4087, 0.05532 K, peak
0.7743 K at 25.58 s, energy 15000 J, RK4 error falling 24 and 20 times per
step halving; FX-10-ZOH-FIRST-ORDER 0.8187307531 and 0.8646647168; two-node
energy balance 1.6e-15, single-node limit, backward Euler error ratio 2.02 and
2.01, graph covariance equal to the rank-one form, GLS agreement at 1e-8,
steady box-only information singular, bias of the unlagged fit 229 standard
errors, coverage 0.953 and 0.960 over 150 seeds, held-out pulse 0.940.
`tests/test_imu_attitude_measurement_lab.py` (27 tests): FX-10-SP1065-SUITES
35 deviations to 2.1e-8, FX-10-ALLAN-WHITE, FX-16-LAB-BASELINES (0.00102,
0.002039, 0.005872; Monte Carlo within 4 standard errors), common scale
cancellation `J . a = 2.7e-11`, rotation convention 1.1e-16 rad, analytic
steady-state covariance to rounding, NEES consistent for the fitted model and
failing (410 against 2.78) for white noise only.

## Amendment: standalone laboratory 4 and the study entry points

Date: 2026-12-02.

Decision 3. Laboratory 4 (structural vibration and model updating, part F of
work package 16) is added as a standalone script,
`examples/structural_modal_measurement_lab.py`, with five new equations
[EQ-MEAS-LAB-106] to [EQ-MEAS-LAB-110]:

- the accelerance as a modal sum and its value at resonance, which the lab
  fits to the H1 estimate of two accelerometer channels [EQ-MEAS-LAB-106];
- the random error of H1 given the realized force spectrum, used as the
  weight of the fit [EQ-MEAS-LAB-107];
- the first-order eigenvalue shift of a point mass and the stiffness bias of a
  model that ignores the accelerometer mass [EQ-MEAS-LAB-108];
- the scaling of the mass-normalized shapes by a force-gain error
  [EQ-MEAS-LAB-109];
- the mirror symmetry of a symmetric chain [EQ-MEAS-LAB-110].

Library calls: `measurement.data.laboratories.TwoDofChain` (baseline of
FX-16-LAB-BASELINES), `measurement.signal.spectral.cross_spectrum` and
`measurement.signal.signal.welch_psd` (spectra, normalization of FX-10-PSD-WHITE),
`measurement.quality_control.msa.one_way_components` (variance components of the run effect),
`numerics.optimize.least_squares` (modal fit) and `inverse.identification.modal`
(`ModalStructure`, `ModalData`, `ModalUpdatingProblem`, `modal_laplace`,
`simulate_modal_data`) for the updating. The lab reads five mountings of a
two-mass chain, separates the within-record error from the mounting effect,
updates two stiffness scalings from frequencies alone and from frequencies and
shapes, checks the prediction of an added-mass condition that was not used,
and shows two negative cases: a model without the accelerometer mass, and the
mirror ambiguity of frequency-only data. One figure goes through
`save_figure`; its title is computed from the results.

The two entry points `MeasurementStudy` and `ExperimentalStudy` that
decision 3 above left open are delivered by ADR-0174 as facades over
`ExperimentCampaign`; the statement in decision 3 that they are "not separate
classes" is superseded by that record, and the stages remain methods of the
campaign.

Consequences added. The laboratory is synthetic. The frequency response is the
exact modal sum, so the fit has no model error by construction, and the
excitation is periodic random with one period per segment (no leakage); the
force record has no noise. The identified frequencies are treated as
independent across modes (the library likelihood) although the run effect makes
them mildly correlated, and the coverage study shows 0.88 and 0.97 against a
nominal 0.95 (standard error 0.03), the lower value for the scaling whose
shape information is profiled. The mass-normalized shapes use one scale per
mode, so a force-gain error moves the scale and nothing else. Sensor and
excitation selection compares two candidates by closed-form peaks and by the
Laplace posterior for planning values of the errors; it does not search a
design space. Damping, accelerometer dynamics, a third mode and model-error
discrepancy terms are not modelled, and no claim is made about a real
structure.

Verification evidence added. `tests/test_structural_modal_measurement_lab.py`
(27 tests): FX-16-LAB-BASELINES omega 0.6180339887 and 1.618033989 (closed
form at relative 1e-12, stored values to half a unit), ratio 2.618033989,
eigen-solver difference 1.4e-16, first-order u(omega) 0.002394 and 0.006267
with the Monte Carlo at -1.1 and +0.9 standard errors; FX-10-PSD-WHITE
density 0.0018 for 0.3 and 100 Hz, Parseval power to 1e-12, lab noise density
0.01241 +/- 0.00007 against 0.01250; the accelerance at resonance of an
isolated mode, its limit 1/m, the H1 variance by regression simulation, the
mass-loading shift and its one-degree-of-freedom case; 15 modal fits with
chi-square per degree of freedom 0.91 to 1.08; between-mounting standard
deviation 0.0133 and 0.0358 Hz against within-record 0.0001 and 0.0004 Hz;
shape norm 0.9740 and 0.9732 against 0.9733 expected from the force-gain
error; stiffness 0.9307 +/- 0.0017 and 1.0731 +/- 0.0019 for truth 0.930 and
1.070 (frequencies only: 0.9317 +/- 0.0028 and 1.0719 +/- 0.0033); the model
without sensor mass at -21.9 and -20.7 standard errors, first-order bias
-0.0372 and -0.0428 against observed -0.0358 and -0.0413; held-out
frequencies at z of +0.1 and -0.2 with the sensor mass and +3.6 and +0.7
without; the first-order prediction uncertainty against 3000 Laplace draws
within four standard errors; mirror frequencies equal to 1e-12, weight 0.500
from frequencies alone and a log-posterior gap of -74084 with shapes.
`tests/test_workflow_studies.py` (17 tests): see ADR-0174.

## Amendment: standalone laboratory 5

Date: 2026-12-02.

Decision 4. Laboratory 5 (remote sensing and correlated measurements, part G
of work package 16) is added as a standalone script,
`examples/remote_sensing_measurement_lab.py`, with five new equations
[EQ-MEAS-LAB-111] to [EQ-MEAS-LAB-115]:

- the covariance of a two-channel radiance grid from a common calibration
  error, a spatially correlated structured error and independent detector
  noise, with channel correlation of the first two [EQ-MEAS-LAB-111];
- the inverse Planck law and the split-window derived quantity
  [EQ-MEAS-LAB-112];
- the area mean with the covariance kept, the independent-pixel value, the
  effective number of pixels and the budget by source [EQ-MEAS-LAB-113];
- the mean over valid pixels with the sub-covariance and the shift caused by
  dropping saturated pixels [EQ-MEAS-LAB-114];
- the processing operator `P` of filling and resampling and the covariance
  `P Sigma P^T` [EQ-MEAS-LAB-115].

No library module is added. The laboratory reuses `measurement.data.laboratories`
(`pixel_covariance`, `pixel_mean_uncertainty`, the baseline of
FX-16-LAB25-BASELINES), `measurement.data.quality.interpolate_with_covariance`
(the weights and the validation of every fill and resample, and the
fixture FX-09-INTERP-COV), `uq.propagate_gum` (autodiff Jacobian with the full
covariance) and `uq.propagate_samples` (Monte Carlo of correlated draws from a
Cholesky factor, `numerics.linalg.cholesky`). The scene is a declared temperature
field on a 4 x 5 grid at 900 and 830 cm^-1; no satellite observation is used
or invented and no dataset is read (the FIDUCEO option of the roadmap is not
taken). The lab propagates the grid to the area mean of
`T_11 + A (T_11 - T_12)`, shows the independent-pixel answer beside the
covariance answer for the complete grid, the valid pixels, a gap-filled grid
and a grid resampled to half-pixel centres, and judges both by the coverage of
their 95 % interval over 2000 simulated error realizations. One figure goes
through `save_figure`; its title is computed from the results.

Consequences added. The laboratory is synthetic. The covariance is declared,
not estimated; a real analysis needs a documented uncertainty model of the
instrument, and the lab makes no claim about any real sensor, scene or data
product. The derived quantity is smooth and nearly linear over the error
range, so the vector GUM and the Monte Carlo agree to the simulation error;
the lab does not exercise a strongly nonlinear derived quantity. Saturation is
decided on the observed radiance and removes the warmest pixel, so the
valid-pixel mean is shifted and the covariance does not account for the shift;
the lab reports it instead of correcting it. Interpolation is linear along a
row, with no extrapolation and a declared gap limit; rows with fewer than two
valid pixels or wider gaps raise `ValueError`. Channel correlation lowers the
uncertainty of this particular combination (0.376 K against 0.588 K without
it), which is not a general rule: another combination can be raised by it.

Verification evidence added. `tests/test_remote_sensing_measurement_lab.py`
(38 tests): FX-16-LAB25-BASELINES u = 0.1795 and 0.11832 for independent
pixels (stored values to half a unit, formulas at relative 1e-12), the vector
GUM equal to the closed form at 1e-12, the Monte Carlo 0.1796 +/- 0.0006 and
the stored 0.17973 within four standard errors, the one-row grid covariance
equal to `pixel_covariance`; FX-09-INTERP-COV variance 0.158125, shared part
0.04 and 0.095625 without correlation and shared term (stored values, formula
at 1e-12, Monte Carlo 0.1577 +/- 0.0007, and through the processing operator);
the grid covariance positive definite and equal to the sum of its three
sources; the inverse Planck law round trip at 1e-12; the true area mean equal
to the mean temperature plus 1.44 K; the sandwich recomputed from central
differences to 1e-6; the operator covariance equal to the library
`A Sigma A^T` at 1e-12 and the common term passing through unchanged;
refusals of extrapolation, thin rows, wide gaps and bad sizes. Full run: area
mean 291.612 K for truth 291.002 K, u = 0.3762 K by the vector GUM against
0.3750 +/- 0.0019 K by 20000 draws, independent pixels 0.2089 K (6.2 effective
pixels of 20), budget 0.2891 (calibration), 0.1899 (structured) and 0.1479 K
(noise); coverage of the 95 % interval 0.956 against 0.728 for independent
pixels, 0.909 against 0.687 for the 17 valid pixels (shift -0.228 K, -0.60
standard uncertainties), 0.940 against 0.684 for the filled grid and 0.956
against 0.688 for the resampled grid (binomial standard error 0.005).
