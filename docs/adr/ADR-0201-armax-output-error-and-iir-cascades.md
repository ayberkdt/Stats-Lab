# ADR-0201: ARMAX and output-error identification, cascades of second-order sections

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 10 of the measurement roadmap lists ARMAX and output-error
models among the identification models "with rank, excitation and stability
checks" and asks for IIR filters with uncertain coefficients. ADR-0187 added
ARX least squares, which is consistent only for a white equation error, and
ADR-0173 added the exact output covariance of first- and second-order IIR
filters; filters above second order and the frequency-domain effect of an
uncertain coefficient were left open.

## Decision

1. **New module `measurement.dynamics.armax` (layer 5)**, standard library only. It
   imports `measurement.dynamics.arx` for the starting value and does not change it.
2. **ARMAX(na, nb, nc)** by extended least squares: the innovations in the
   regressor are replaced by the prediction errors of the current estimate and
   the linear problem is solved by Householder QR until the largest parameter
   change is at most a stated tolerance [EQ-MEAS-SIG-050]. The covariance is
   the sandwich `s^2 (Phi^T Psi)^-1 (Phi^T Phi) (Psi^T Phi)^-1` built from the
   final regressors and the final Jacobian of the prediction error; the
   Fisher form `s^2 (Psi^T Psi)^-1` would assume the efficient estimator.
   The fit is refused when the iteration does not converge, when an iterate
   has a `C` polynomial that is not minimum phase, when the ARX start leaves
   innovations that are numerically zero (noise-free data, `c` not
   identifiable) and when the regressor is rank deficient [EQ-MEAS-SIG-051].
3. **Output error OE(nb, nf)** by Gauss-Newton with step halving on the
   simulation error, from the ARX estimate or a supplied start; the
   simulation starts from rest and `discard` leading samples can be left out
   of the criterion [EQ-MEAS-SIG-052]. The covariance is `s^2 (J^T J)^-1` from
   the final sensitivity matrix; rank deficiency, an unstable `F`, a failed
   step search and non-convergence are refused [EQ-MEAS-SIG-053].
4. **Cascades of second-order sections** (`SecondOrderSection`,
   `cascade_frequency_response`, `cascade_filter`, `cascade_polynomials`):
   the response is the product of the section responses, the derivatives of
   magnitude and phase with respect to every coefficient follow by the product
   rule, and a coefficient covariance gives the first-order covariance of
   magnitude and phase at given frequencies [EQ-MEAS-SIG-054]. Time-domain
   filtering reuses the recursion of `measurement.dynamics.dynamic_calibration`.
   `sections_from_zpk` builds the sections from zeros, poles and a gain
   [EQ-MEAS-SIG-055]. A cascade is never stabilized.
5. **Derived here:** all formulas of this ADR are derived in the code and the
   registry and checked by independent routes; no literature value is
   reproduced.

## Consequences

- The ELS estimate is consistent under the stated conditions but is not the
  prediction-error estimate; with a `C` close to the unit circle the iteration
  is slow and may be refused, and a positive-real condition on `1 / C - 1/2`
  that guarantees convergence is not tested. The covariance is asymptotic; the
  Student-t quantile on `n - p` degrees of freedom is a finite-sample
  convention.
- Output-error identification assumes a system at rest at the start of the
  record, or a `discard` long enough to remove the transient; it does not
  estimate initial conditions. Gauss-Newton can converge to a local minimum;
  the ARX start is not guaranteed to be near the global one.
- Noise-free data are refused for `nc > 0`; for ARMAX the exact-recovery
  statement therefore holds for the ARX part (`nc = 0`) and, for the
  output-error model, for noise-free data.
- The first-order frequency-response covariance ignores the correlation
  between coefficient errors and input signal, and is a linearization: it is
  exact only for a small covariance relative to the distance of the poles from
  the unit circle. The time-domain output covariance of a cascade, state-space
  and Box-Jenkins models, order selection and a confidence region for the poles
  are not provided.

## Verification evidence

`tests/test_measurement_armax.py` (23 tests); no roadmap fixture prints a
value for these methods, so expected numbers are analytic identities, exact
recoveries or seeded Monte Carlo statements within a few Monte Carlo standard
errors (MCSE).

- ARMAX with `nc = 0` equals the ARX estimate and covariance (`1e-10`,
  `1e-8`). For ARMAX(1, 2, 1) the converged estimate satisfies `Phi^T e = 0`
  with innovations recomputed independently. ARMAX(1, 1, 1), `a = -0.7`,
  `b = 0.5`, `c = 0.5`, `sigma = 0.3`, `n = 6000`: estimates
  `(-0.69923, 0.50190, 0.48864)`, standard errors `(0.00626, 0.00393,
  0.01344)`, 15 iterations; the ARX estimate of `a` is `-0.7526` (0.0047 s.e.).
- ARMAX(1, 1, 1), `n = 200`, 80 seeded replications, tolerance `1e-5`: 95 %
  interval coverage 97.5 %, 96.25 % and 93.75 % (MCSE 2.44 %); mean standard
  error over empirical SD 0.973, 1.158 and 0.922. Noise-free data with `c = 0.4`
  refused (numerically zero); `c = 1.0` (seed 1) refused as not minimum phase;
  `c = -1.0` (seed 1) not converged in 100 iterations; `max_iter = 2` refused;
  a constant input refused ("do not excite").
- OE(2, 2), `b = (0.5, 0.3)`, `f = (-1.2, 0.5)`, noise-free: recovered with
  errors at most `5.6e-17`, `s^2 = 1.1e-31`; from the start `(0.1, 0.1, -0.5,
  0.1)` to `1e-8`. With `sigma = 0.2`, `n = 200` the gradient of the criterion
  vanishes and the covariance equals `s^2 (J^T J)^-1` of a central finite-
  difference Jacobian at `1e-5`. `sigma = 0.5`, `n = 3000`: estimates
  `(0.49916, 0.29741, -1.19493, 0.49474)` within 4 s.e. while the ARX
  estimate of `f_1` is `-0.6614` (37 s.e. from the truth). Coverage over 80
  replications (`n = 150`, `sigma = 0.2`): 92.5 %, 96.25 %, 91.25 % and 91.25 %.
  With `nf = 0` OE equals the ARX least squares at `1e-9`. Constant input, an
  unstable start, a wrong start length and `max_iter = 1` are refused.
- Cascades: a 6th- and a 5th-order bilinear Butterworth low-pass (`f_c = 100
  Hz`, `f_s = 1 kHz`) match `1 / sqrt(1 + (tan / tan)^(2N))` to `1e-10`, with
  `|H(f_c)| = 1 / sqrt 2`; the product polynomial reproduces the response to
  `1e-12` and the filtered output to `1e-9`; the steady-state sinusoid
  amplitude equals `|H|` within `2e-3`; one section equals
  `iir_filter_covariance` output to `1e-12`. The coefficient derivatives of
  magnitude and phase equal central differences at `1e-5` for all 15
  coefficients at three frequencies. With a dense covariance of relative size
  `1e-3` and 4000 seeded draws at 40, 120 and 250 Hz the Monte Carlo variance
  ratio to first order is 0.980, 0.997, 0.996 (magnitude) and 0.988, 0.997,
  0.976 (phase); the covariance is within 0.8, 0.5 and 0.04 MCSE.
  `sections_from_zpk` reproduces `g prod / prod` to `1e-12` and refuses an
  unpaired complex root and a non-finite gain; an unstable cascade is flagged
  and left unchanged.
