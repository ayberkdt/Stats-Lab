# ADR-0167: Slepian tapers, deviation intervals and smoothing

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 10 left three items open after ADR-0155: the Slepian (DPSS)
tapers for the multitaper spectrum, intervals for the modified, Hadamard and
total deviations, and (with the sine tapers only) no bandwidth statement.
Work package 11 has a Kalman filter and its consistency tests
(`measurement.estimation.consistency`) but no smoother and no way to fuse sensors that
report at their own irregular times with their own noise.

The work-package text and the repository do not contain the degrees-of-freedom
formulae of NIST SP 1065 for the modified, Hadamard and total deviations, nor
Greenhall's algorithm, and the handbook was not read for this work.

## Decision

1. **New module `measurement.signal.multitaper` (layer 5)**, standard library
   only:
   - `slepian_tapers`: the Percival-Walden symmetric tridiagonal matrix,
     its largest eigenvalues by Sturm bisection and its eigenvectors by
     inverse iteration with deflation (no dense eigen solver; `numerics.linalg` has
     only the Jacobi `symmetric_eigen`), the concentration eigenvalues from
     their definition through `slepian_concentration`, a fixed sign
     convention, and the residual of the iteration [EQ-MEAS-SIG-018];
   - `slepian_multitaper_psd`: one-sided density in quantity squared per
     hertz with equal or eigenvalue weights, the resolution `2 W fs` and a
     degrees-of-freedom label, with the normalization of FX-10-PSD-WHITE
     [EQ-MEAS-SIG-019];
   - `deviation_edf` and `deviation_interval`: the variance of the modified,
     Hadamard, total (and Allan) estimators is an exact quadratic form of the
     data, so the chi-square degrees of freedom are matched to its mean and
     variance for a stated Gaussian covariance (white FM by default). The
     interval reuses `allan_confidence_interval`; `edf` can be supplied
     [EQ-MEAS-SIG-020].
2. **New module `measurement.estimation.multirate_fusion` (layer 5)**:
   - `rts_smoother` on the output of `linear_kalman_filter`, and
     `batch_gls_smoother`, the dense information-form solution that serves as
     its independent check [EQ-MEAS-FUS-011], [EQ-MEAS-FUS-012];
   - `constant_velocity_discretization` and `first_order_discretization`
     (exact, `expm1`) [EQ-MEAS-FUS-013];
   - `async_fusion` with `SensorMeasurement`: time-ordered sequential
     updates between exact discretizations, equal times merged, Joseph form,
     innovations and NIS recorded, then the backward pass with time-varying
     transitions [EQ-MEAS-FUS-014].
3. **The SP 1065 formulae were not transcribed.** The degrees of freedom of
   decision 1 are derived from the estimator and are not SP 1065 values; the
   docstrings, the registry and this ADR say so. They agree with the Table 5
   white-FM form for the overlapping Allan variance, which is the only SP 1065
   form held in the repository, to 1.1 % at worst.
4. **The tridiagonal matrix was not read from the book.** It is written from
   memory of Percival and Walden and verified by what it must satisfy: its
   eigenvectors are eigenvectors of the band-limiting matrix, the concentration
   equals the spectral integral, the order matches, and a dense Jacobi solver
   finds the same vectors.

## Consequences

- Not started: Thomson's adaptive weighting and its degrees of freedom,
  Greenhall's algorithm and the SP 1065 formulae for the three deviations,
  intervals for other noise types without a user-supplied covariance,
  nonlinear or non-Gaussian smoothers, correlated sensor errors in the
  asynchronous routine, outlier handling, and the multi-rate NIS/NEES study of
  the roadmap.
- `deviation_edf` builds the quadratic form with `O(n^2)` evaluations of the
  estimator and is limited to 250 data; the 1000-point suite of FX-10-SP1065-SUITES
  therefore uses a supplied `edf`.
- The matched degrees of freedom describe the variance estimate of Gaussian
  data of the stated covariance. They are not valid under drift, outliers or
  gaps, and for non-white noise only as good as the covariance supplied.
- Tapers need `W = NW / N < 1/4`; `1 - lambda` below about 1e-12 is not
  resolved. The degrees-of-freedom label of the multitaper density ignores
  the correlation between tapered spectra.
- `async_fusion` takes the exact discretization from the caller as a
  function, so a wrong model is a wrong result; there is no model selection.
  The batch solution is dense (`O(((n + 1) d)^3)`) and meant as a check.
- No performance claim is made for any backend.

## Verification evidence

`tests/test_measurement_spectral_ext.py` (22 tests) and
`tests/test_measurement_fusion_ext.py` (17 tests):

- Slepian tapers, N = 64, NW = 4: seven tapers orthonormal to 1e-15,
  concentrations 0.9999999997, 0.9999999754, 0.9999988952, 0.9999696577,
  0.9994365497, 0.9927101159, 0.9374686049, iteration residual 1.1e-13;
  `A v = lambda v` for the sinc Toeplitz matrix to 1e-12; Simpson integral of
  `|V(f)|^2` over `(-W, W)` equals `lambda` to 1e-9 (N = 32, NW = 3); the
  dense Jacobi eigenvectors of the N = 24 matrix agree (|dot| = 1 to 1e-10);
  N = 1000 converges (residual below 1e-8).
- FX-10-PSD-WHITE: sigma = 0.3, fs = 100, N = 256, 120 seeded records,
  NW = 4: mean interior level 0.0017814 (equal weights, -1.3 standard
  errors from 0.0018) and 0.0017733 (eigenvalue weights, -1.9); the integral
  over 60 records is within 5 % of 0.09.
- Deviation degrees of freedom: three data, `m = 1`, Allan: 1.6 (hand, `tr Q = 1`,
  `tr Q^2 = 10/16`); overlapping Allan white FM against SP 1065 Table 5:
  39.557 vs 39.140 (n = 60, m = 1), 19.125 vs 19.075 (60, 4), 26.713 vs
  26.704 (100, 5); simulated `2 mean^2 / var` of 6000 variances agrees within
  4 standard errors for the modified (m = 2), overlapping Hadamard (m = 2) and
  total (m = 3) estimators of 24 data (empirical 10.72, 9.73 and 10.24 against
  10.64, 9.47 and 10.29).
- FX-10-SP1065-SUITES: NBS deviations (modified m = 2 74.788493, overlapping
  Hadamard m = 2 85.614872, total m = 2 93.903791, Hadamard m = 1 70.806073)
  within half a unit of the last stored digit, each inside its own interval
  (modified: edf 3.165, 57.13 to 138.36); the 1000-point modified deviation at
  `m = 10` equals 0.061723764 with chi-square limits recomputed from the
  quantiles to 1e-12.
- RTS smoother: all 16 states of a two-state run equal the batch solution to
  8e-15 (means) and 6e-15 (covariances); hand case `m_0^s = P_0^s = 2/3`,
  `m_1^s = 4/3`, `C = 1/2`.
- FX-11-KF-STEADY: `P^- = 0.2209975124`, `P_f = 0.1809975124` to 5e-11; the
  interior smoothed variance of a 300-step run is `P_f / (1 + P_f / P^-)`
  = 0.099500 to 1e-10, and a 60-step run equals the batch covariances to 1e-12.
- Discretization: constant velocity equals the Van Loan exponential to 1e-13;
  the semigroup property holds to 1e-14 for both models; the first-order
  noise equals a Simpson integral to 1e-12; FX-10-ZOH-FIRST-ORDER
  `a = 0.818731`; `dt = 1e-10` keeps its relative accuracy 1e-9.
- Asynchronous fusion: 12 measurements of a position and a velocity sensor at
  9 irregular times (velocity dropout from 3.1 to 7.3) equal the batch
  solution to 1e-10 in all 10 states; a first-order model with three sensors
  to 1e-11; shuffled input and a joint stacked update at equal times agree to
  1e-10 and 1e-12; a reading at the initial time gives 1.0 and 0.5; the
  empirical smoothed error variance over 400 seeded runs is 0.0857 against
  0.0910 reported (-0.8 standard errors).

References: [REF-PERCIVAL-WALDEN-1993], [REF-THOMSON-1982],
[REF-SATTERTHWAITE-1946], [REF-RILEY-2008], [REF-RAUCH-TUNG-STRIEBEL-1965],
[REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].
