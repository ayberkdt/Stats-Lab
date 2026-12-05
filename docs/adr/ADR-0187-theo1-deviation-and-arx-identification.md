# ADR-0187: Theo1 deviation and ARX identification

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 10 of the measurement roadmap lists the Theo1 deviation among
the frequency-stability estimators and ARX models among the identification
models "with rank, excitation and stability checks". ADR-0182 left Theo1
out because its formulae had not been read. The text of NIST SP 1065 now
available prints the structure of Theo1 (Section 5.2.15, pp. 29 to 30) but
not legibly its equation. Its bias constants (Table 12, p. 50) and degrees of
freedom (Table 3, p. 31) were read from page images of the handbook.

## Decision

1. **New module `measurement.signal.theo1` (layer 5)**, standard library only:
   `theo1_estimate` (phase data), `theo1_from_frequency`, `theo1_tau` and
   `Theo1Estimate` [EQ-MEAS-SIG-028]. The variance is
   `sum_i sum_delta (1 / s) {(x_i - x_(i+s)) + (x_(i+m) - x_(i+m-s))}^2 /
   (0.75 (N - m) (m tau0)^2)`, `s = m / 2 - delta`, `tau = 0.75 m tau0`.
   The normalization is the one that makes the printed statement "same
   expected value as the Allan variance for white FM noise" exact; it is
   verified that way and not read from the equation. Even `m` from 2 to
   `N - 1` is accepted and `m < 10` (the printed lower limit) is flagged.
2. **Bias factor and degrees of freedom** from the page images:
   `theo1_bias(alpha, m) = a + b / m^c` with the constants of Table 12
   (Eq. 53), `theo1_bias_corrected`, and `theo1_edf(alpha, n_phase, m)` with
   the five formulae of Table 3 and `r = 0.75 m` [EQ-MEAS-SIG-032],
   [EQ-MEAS-SIG-033]. `sp1065_edf` still refuses `theo1` (its estimator
   list is unchanged); the Table 9 (p. 42) restatement was not read from an
   image; the condition `tau0 <= T / 10` is not enforced because `T` is not
   defined. TheoBR, NewTheo1, TheoH and Greenhall's algorithm are not
   implemented.
3. **New module `measurement.dynamics.arx` (layer 5)**: `arx_regression`, `arx_fit`,
   `ArxFit`, `arx_denominator_stable`. The regression is solved by Householder
   QR, the covariance is `s^2 (Phi^T Phi)^-1` from the same factor
   [EQ-MEAS-SIG-029], a rank-deficient regressor is refused with the names
   of the dependent columns [EQ-MEAS-SIG-030], and the estimated denominator
   is tested by the Schur-Cohn step-down recursion already used for ARMA
   stability in `measurement.signal.signal` [EQ-MEAS-SIG-031]. Student-t intervals
   use `n - p` degrees of freedom.
4. **Out of scope:** ARMAX, output-error and state-space identification, order
   selection, Thomson weighting.

## Consequences

- `measurement.signal.signal` still computes the seven Allan-family deviations; Theo1
  is a separate estimator whose degrees of freedom `theo1_edf` can be passed
  as `edf` to the interval functions by the caller. The bias factor and
  degrees of freedom are the handbook's empirical fits.
- An ARX fit is biased for coloured equation error; the module says so and
  does not test for it. The stability verdict concerns the point estimate.
- The ARX rank check is a finite-record numerical test; it is not a proof of
  excitation order.

## Verification evidence

`tests/test_measurement_theo1_arx.py` (25 tests):

- Theo1, hand series `x = (0, 1, 3, 2, 5)`, `tau0 = 1`: `m = 2` gives
  `26 / 9 = 2.888889` and `m = 4` gives `0.375`, both at relative 1e-12;
  Figure 14 (`N = 11`, `m = 10`) gives 5 terms and `tau = 7.5`.
- FX-10-ALLAN-WHITE (white FM, `sigma^2 / m'` at `m' = 0.75 m`): the trace of
  the Theo1 quadratic form over `N = 46` phase points equals
  `1 / (0.75 m)` at relative 1e-12 for `m = 2, 4, 8, 12, 20`; a seeded Monte
  Carlo mean at `m = 10`, 300 replications, is 0.131668 against 0.133333
  (MCSE 0.0014956, difference 1.11 MCSE).
- ARX(2, 2), `a = (-1.5, 0.7)`, `b = (1.0, 0.5)`, delay 1, noiseless: all four
  parameters recovered with absolute error at most `4.4e-16`, `s^2 = 2e-30`.
  The noisy fit equals the normal-equation solution at 1e-8, a constant input
  is refused naming `b2`, and the Schur-Cohn verdict agrees with the roots of
  the quadratic in 400 of 400 random cases.
- ARX(1, 1), `a = -0.7`, `b = 0.5`, `sigma = 0.3`, `n = 300`, 500 seeded
  replications: the 95 % intervals cover 94.2 % (`a`) and 95.4 % (`b`).
- Theo1 bias (Table 12) and degrees of freedom (Table 3) recomputed from the
  printed constants and formulae at relative 1e-12; the white-FM bias is
  exactly 1; `N = 100`, `m = 20` white FM gives 22.2317 degrees of freedom.
  Bias-corrected white-FM Theo1, `m = 12`, 300 replications: mean 0.111765
  against `1 / 9 = 0.111111` (MCSE 0.0011638, 0.56 MCSE). For white PM the
  exact expectation of Theo1 times the Table 12 factor is within 10 % of
  `3 / tau^2` (ratios 0.917, 0.933, 0.939 at `m = 10, 20, 40`), an empirical
  fit and not an identity.
