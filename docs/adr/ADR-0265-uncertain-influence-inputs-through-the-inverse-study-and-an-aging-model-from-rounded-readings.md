# ADR-0265: Uncertain influence inputs through the inverse study and an aging model from rounded readings

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`workflow.chain_inverse_problem` (ADR-0171) turns a parameterized chain into
an `InverseStudy` and takes the influence inputs of the chain (temperature,
pressure, loading) as known; its documentation says that uncertainty in them is
not propagated. The stage `InfluenceResponseStage` (ADR-0204) propagates the
inputs to the readings to first order, but nothing carried that uncertainty
through the inverse map to the estimate of the parameters. ADR-0243 left the
aging model with rounded readings open: the filter and the smoother treat the
readings as real numbers, and the code likelihood of that record covers the
variance function of repeated readings only.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests; the law of propagation of uncertainty and
the Gaussian posterior are named as the models and were not re-read.

## Decision

1. **A new module `workflow.chain_inverse_inputs` (layer 7)**, standard
   library only, that imports `workflow.chain_inverse` and
   `workflow.inverse_study` without changing them:
   - `UncertainInput` (name, nominal value, standard uncertainty and an
     optional sensitivity, a vector or a function of the parameters),
     `input_sensitivities` (given or central differences of the chain) and
     `input_noise_covariance` (`J_w diag(u^2) J_w'`, the record covariance that
     a shared input induces) [EQ-MEAS-INST-040];
   - `ChainInputInverse` and `chain_input_inverse`: the plain study at the
     nominal inputs, the derivative of its MAP in the inputs
     `A = -C0 J_theta' R^-1 J_w`, the propagated covariance `C0 + A U A'`,
     and a second `InverseStudy` whose noise is `R + J_w U J_w'` (the inputs
     as nuisance quantities), with the per-input variance shares
     [EQ-MEAS-INST-040];
   - a seeded Monte Carlo that draws the inputs and solves the MAP of the same
     data again for every draw, and a seeded replication study that draws an
     input for every record and scores the plain, the propagated and the
     marginal intervals [EQ-MEAS-INST-041].
2. **A new module `measurement.signal.instrument_chain_rounded_aging` (layer 5)**,
   standard library only:
   - `rounded_aging_log_likelihood` and `rounded_aging_derivatives`: the
     interval likelihood of codes of a step under the linear aging model
     `y = x (s0 + r t) + e`, with the analytic score and Hessian in
     `(s0, r, sd)` [EQ-MEAS-INST-042];
   - `fit_rounded_aging`, `least_squares_aging`: Newton maximization with a
     ridge and step halving, standard errors from the observed information, a
     fit with a given noise standard deviation, a `boundary` label when the
     noise runs to zero, and the least squares that is the unrounded fit (and
     the naive fit of `h c`) [EQ-MEAS-INST-043];
   - `rounded_aging_study`: the unrounded, the naive and the interval fit on
     the same seeded records, with bias and the coverage of Wald intervals
     [EQ-MEAS-INST-044].
3. **Both covariances are reported and named.** The propagated covariance is
   the law of propagation through the MAP; the marginal one is the covariance of
   a study with the inputs in the noise. They are equal when an input is
   confounded with a parameter and the marginal one is never larger in the
   trace. Neither replaces the other.
4. **The covariances are dense Gauss-Newton formulas**, not the Laplace stage's
   covariance action: with a prior standard deviation of 1e6 the action loses
   all digits (cancellation in `P (I + V L V') P'`), and the dense inverse does
   not. The Laplace stage still runs and is compared with the dense result.
5. **The aging model is the deterministic one** (the stochastic model of
   ADR-0234 at zero process variance, tested against its Kalman filter). A
   stochastic aging state with interval-censored readings is not provided.

## Consequences

- The first order needs small relative uncertainties of the inputs: products of
  uncertainties are dropped. The marginal covariance is exact only for a
  response linear in `w`; `A` is the Gauss-Newton derivative and misses the
  residual times the second derivative of the response (1.0e-6 absolute against
  a largest entry of 0.2995 on the test record, zero at zero residual).
- An input is one unknown value for the whole record. Inputs that vary
  independently from reading to reading (the default of the stage's own
  propagation) are not supported by the object, only through
  `input_noise_covariance` with a given sensitivity; the Monte Carlo draws one
  value per input per draw.
- The inputs are independent: a correlation between temperature and pressure
  is not modelled.
- The interval fit has no standard errors on the boundary (every cell contains
  the line) and its asymptotic standard errors are poor with a few tens of
  readings and a noise below one step: the Wald interval of `sd` covered 0.817
  against 0.9 nominal in the study.
- The naive fit of `h c` is not harmless for the gain and the rate: at `h = 1`
  and `sd = 0.3` its biases exceed three standard errors in 300 records, a
  small effect (-0.009 and +0.0009) next to its inflated noise (+0.103).
- A saturated or clipped code (an open cell) is not handled.

## Verification evidence

`tests/test_workflow_chain_inverse_inputs.py` (no roadmap fixture, oracles
recomputed in the tests; 21 tests):

- Test chain `y = g (1 + a (T - T0)) (1 + 0.01 (L - 5)) q + c p + b`, 8
  readings, noise 0.05, temperature 25 +- 2, pressure 1 +- 0.1, loading 5 +- 1.
  The covariance `C0`, the derivative `A`, `C_in`, `C_prop` and `C_marg`
  equal dense Gauss-Jordan algebra of the analytic Jacobians to 9.6e-11, 3.9e-11,
  9.3e-11, 8.9e-11 and 8.9e-11 (relative, asserted 1e-6); the Laplace stages of
  both studies equal the dense covariances to 1.5e-14 and 7.5e-11. The central
  difference sensitivities equal the formulas to 1e-7 and an independent hand
  difference.
- `J_w diag(u^2) J_w'` equals `InfluenceResponseStage.propagate` (shared
  temperature and cross input) to 1.7e-16 with the stage's own sensitivities
  and 1.9e-11 with central differences (asserted 1e-12 and 1e-7), and
  `effective_noise` equals `sigma^2 I` plus the stage covariance at 1e-12.
- With every uncertainty zero the MAP equals the plain study exactly, the three
  covariances are equal, and the marginal study agrees to 1e-8.
- `A` against central differences of the MAP re-solved by the inverse study at
  shifted inputs: 2.7e-10 (relative) at zero residual, 1.0e-6 absolute (largest
  entry 0.2995, asserted 1e-5) with noisy data.
- A response linear in `theta` and `w` (pattern `q^2`, `u = 0.4`): the marginal
  covariance equals the closed-form Gaussian posterior to 2.1e-10 and the mean
  to 1.2e-10; the Laplace stage to 2.4e-10; the marginal trace is 0.0018 of the
  propagated one. A shared offset with a flat prior (`1e5`): marginal equals
  propagated to 1.6e-11 and the variance of the offset is 0.1615178572
  against the closed form 0.1615178571.
- Seeded Monte Carlo (1200 draws, seed 11): the variances `6.612e-4` and
  `8.934e-4` against the first order `6.450e-4` and `8.973e-4`, 0.60 and -0.11
  standard errors (asserted 3.5); the mean 0.2 and 0.3 standard errors from the
  MAP. Replications (300, seed 2, level 0.9): the plain intervals cover 0.553
  (0.029) and 0.827 (0.022), the propagated and the marginal ones 0.870 (0.019)
  and 0.897 (0.018); the error variance of the plain MAP is `9.98e-4` and
  `2.645e-3` against `8.735e-4` and `2.413e-3` (1.5 and 1.0 standard errors).

`tests/test_measurement_instrument_chain_rounded_aging.py` (no roadmap fixture,
oracles recomputed in the tests; 23 tests):

- The log-likelihood equals `NormalDist` differences to 2.2e-16 (relative,
  asserted 1e-9) and Simpson integration of three cells to 1e-9; the
  probabilities of all `18^3` code triples of a three-reading record sum to one
  within 1e-12; the score equals central differences to 4.4e-11, 2.3e-9 and
  1.4e-10, the Hessian the differences of the score (asserted 1e-6) and second
  differences of the value (2.4e-5 of the largest entry, asserted 1e-4).
- The fit (40 readings, step 1, seed 1) is `(1.99546, -0.005254, 0.1803)` with
  standard errors `(0.02848, 0.002864, 0.04484)` after 6 iterations; the score
  at the fit is 5.7e-13, 4.4e-12 and -5.7e-14; no point of a 7 x 7 x 7 grid of
  plus or minus three standard errors is higher and the best grid point is the
  fit; the standard errors equal those of second differences of the value to
  1.4e-7, 1.1e-7 and 2.9e-8. With a given `sd` of 0.25 and 0.5 the
  two-parameter fit has score below 1e-7 and its covariance equals the
  inverse of the Hessian block.
- The unrounded fit equals the normal equations to 2.3e-15 and the Kalman
  filter at zero process variance with a diffuse prior to 4.2e-11 and 1.4e-9.
- As the step goes to zero (`h = 0.4` to `0.025`) the gap to the fit of `h c`
  falls by factors of 8.7 to 34 per halving for `s0` and the rate (order `h^4`,
  from 7.0e-4 to 1.0e-8 and from 4.2e-5 to 5.5e-10) and by 3.7 to 4.0 for `sd`
  (order `h^2`, 2.4e-2 to 1.1e-4); the gap to the unrounded fit stays below the
  bound `h/2` times the row sums of `(X'X)^-1 X'` and is 1.2e-6, 3.2e-7 and
  5.0e-6 at `h = 1e-4`. The midpoint expansion `h^2 sum (z^2 - 1) / (24 sd^2)`
  reproduces the likelihood remainder to 2.8e-4 and 6.9e-5 (relative) at
  `h = 0.02` and `0.01`.
- Boundary: codes that all lie in one wide cell give `boundary = "noise"`, no
  standard errors and no convergence flag.
- Seeded study (300 records, seed 5, `h = 1`, truth `(2, -0.01, 0.3)`): bias of
  `sd` +0.1028 (0.0027) naive, -0.0209 (0.0038) interval and -0.0103 (0.0020)
  unrounded, the naive excess 0.1131 against the classical `h^2/12`
  comparison 0.1163; coverage of `sd` 0.217 (0.024) naive, 0.817 (0.022)
  interval, 0.803 unrounded; bias of `s0` -0.0093 (0.0024) naive against
  -0.0037 (0.0023); of the rate +0.00087 (0.00022) naive against +0.00031
  (0.00021); coverage of `s0` and the rate 0.887 and 0.870 interval; no record
  failed.
