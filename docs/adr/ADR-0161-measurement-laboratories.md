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

1. **New module `measurement.laboratories` (layer 5)**, standard library
   only. No existing laboratory package fits: `methodlab` (layer 7) is a
   method-development harness, `measurement.interlaboratory` concerns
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
     existing `inference.fit_weibull_mle`, observed-information covariance,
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
