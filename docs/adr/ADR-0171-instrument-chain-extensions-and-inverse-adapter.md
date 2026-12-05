# ADR-0171: Instrument chain extension stages and the adapter to InverseStudy

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`measurement.signal.instrument_chain` composes a response, a drift, one noise stage,
clipping and a last quantizer, and gives an exact likelihood only for
deterministic stages, one white Gaussian noise stage and a quantizer. The
progress ledger of work package 04 lists as not started: heteroscedastic
noise, outlier mixtures, cross-channel noise, temperature dependence,
hysteresis inside the chain, and the adapter that lets `workflow.InverseStudy`
consume the chain that simulates the data. The adapter cannot live in
`measurement` (layer 5), because `workflow` is layer 7.

## Decision

1. **New module `measurement.signal.chain_stages` (layer 5), standard library
   plus `core` and `numerics.linalg`.** The new stages subclass `ChainStage` and
   plug into the existing `MeasurementChain`; the chain module changes only in
   one docstring sentence.
2. **Noise stages with exact likelihoods.** `HeteroscedasticNoiseStage`
   (`s = a + b |x|` or a user function, evaluated at the latent value)
   [EQ-MEAS-NOISE-007]; `OutlierMixtureNoiseStage` (contaminated normal with
   closed-form variance, fourth moment and excess kurtosis, a log-sum-exp
   density and the posterior outlier probability) [EQ-MEAS-NOISE-008];
   `CrossChannelNoiseStage` (a declared covariance, Cholesky sampling and the
   multivariate normal density through `|L^-1 r|^2`) [EQ-MEAS-NOISE-009].
3. **Deterministic stages.** `TemperatureResponseStage` has a gain and an
   offset that are linear in a declared temperature and a `linearize` with
   the quantity and the temperature columns, plus the first-order
   uncertainty with an optional correlation [EQ-MEAS-INST-007].
   `HysteresisStage` is the play operator of `instruments.Backlash` as a
   stage, with an explicit initial memory and no derivative from the value
   [EQ-MEAS-INST-008].
4. **`ExtendedMeasurementChain` refuses instead of approximating**
   [EQ-MEAS-INST-009]. It is a subclass that leaves `simulate` and
   `predict_latent` alone and corrects the capability flags for the new
   stages. Its `log_likelihood` has a closed form only for deterministic
   stages followed by one last noise stage. Noise before a hysteresis is
   refused for every input; hysteresis followed by noise is refused unless
   the caller passes `path_known=True`, which asserts that `q` is the actual
   input path from the declared initial memory. A stage after the noise, a
   second noise stage, correlated noise and non-white noise with a quantizer
   are refused with the reason in the message. The unguarded
   `MeasurementChain.log_likelihood` is not changed (it would evaluate a
   hysteresis chain at the given `q`); the guarded one is the extended
   chain's, reached through `as_extended` or `exact_log_likelihood`.
5. **Adapter `workflow.chain_inverse` (layer 7)** [EQ-WF-CHAININV-001].
   `ChainForwardModel` is a `DifferentiableForward` whose value is the latent
   prediction of the chain built at `theta` and whose Jacobian is a central
   finite difference; `chain_noise_covariance` takes the Gaussian covariance
   from a white or cross-channel stage; `chain_inverse_problem` builds the
   `NonlinearBayesProblem` with an independent Gaussian prior, and
   `ChainInverseProblem.study` returns an `InverseStudy`. Clipping,
   quantization, hysteresis, heteroscedastic noise (its covariance depends on
   `theta`) and a mixture are refused. `ChainInverseProblem.log_likelihood`
   is the normalized density of the chain.
6. **No new reference key.** The contamination model cites
   `REF-HUBER-1964` (recorded in the registry as not re-read here) and the
   linear-Gaussian posterior cites `REF-KAIPIO-SOMERSALO-2007`; the other
   formulas are derived here.

## Consequences

- A heteroscedastic or mixture stage is not combined with a quantizer, and a
  parameter-dependent covariance (heteroscedastic noise, noise parameters as
  inference variables) is not adapted to `InverseStudy`; both stay open in
  work package 04.
- The adapter's Jacobian is a finite difference: exact up to rounding for a
  response linear in the parameters and approximate otherwise. The inputs `q`
  and the temperature are taken as known; input uncertainty is not
  propagated into the study.
- Hysteresis in the adapter would need the path as part of the model and a
  non-smooth derivative; it is refused rather than approximated.
- The temperature-dependent response is linear in the temperature. Pressure
  dependence, aging and cross-sensitivity are not provided.

## Verification evidence

`tests/test_measurement_instrument_chain_ext.py` (26 tests) and
`tests/test_workflow_chain_inverse.py` (12 tests). No roadmap fixture holds
numbers for these items, so the oracles are closed forms recomputed in the
tests (analytic evidence) and a hand-worked hysteresis path; FX-02-SHARED-REF
supplies the cross-channel covariance.

- Heteroscedastic: `s(-2) = 0.4` for `a = 0.2`, `b = 0.1`; the log-likelihood of
  four readings equals the sum of normal log densities at relative 1e-12; the
  standardized residuals of 20000 draws (seed 11) have mean and variance
  within four standard errors of 0 and 1.
- Mixture (`s = 1`, `p = 0.1`, `k = 5`): variance 3.4, excess kurtosis
  13.4533; the density integrates to 1 to 1e-9 and its second and fourth
  moments equal the closed forms to 1e-8 by Simpson quadrature; `p = 0` and
  `k = 1` reduce to the normal at 1e-12; the log density at `e = 1e4` is
  finite and equals the wide component; the outlier probability at `e = 6` is
  0.999999; 40000 draws (seed 5) give a variance within four standard errors.
- Cross-channel (FX-02-SHARED-REF, `[[5, 4], [4, 5]]`): `log det = log 9` at
  1e-14, the log-likelihood of two samples equals the explicit 2 x 2 form at
  1e-12; 20000 draws (seed 21) reproduce the covariance entries, the
  difference variance 2 and the mean variance 4.5 within four standard errors;
  an independent-channel covariance gives a different likelihood.
- Temperature (`g0 = 2`, `b0 = 0.5`, `g1 = 0.01`, `b1 = -0.02`, `T_ref = 20`):
  at 35 degrees `g = 2.15`, `b = 0.2` and `r(3) = 6.65`; `dr/dT = 0.01` at
  `q = 3`; the two derivatives match central differences to 1e-9; the
  uncertainty formula matches at 1e-12 with and without correlation; the
  chain derivative is 2.15 for one temperature and `nan` when it varies by
  sample.
- Hysteresis (`h = 2`, `y0 = 0`): path `0..5` then `4, 3, 2, 1, 0` gives
  `0, 0, 1, 2, 3, 4` then `4, 4, 3, 2, 1`; the same input 3 gives 2 going up
  and 4 coming down (loop width `h`); 200 random inputs equal the case form at
  1e-12; `y0` changes the start (+1 and -1 for `y0 = +-5`); noise after it is
  refused without `path_known`, equals the normal sum with it; noise before it
  is refused with it.
- Extended chain: a quantized white-noise chain gives the same likelihood and
  codes as the base chain.
- Adapter (affine calibration of `(g, b)`, six inputs, `sigma = 0.5`, prior
  mean `(1.8, 0.2)`, prior sd `(0.5, 0.3)`, data from the chain with truth
  `(2.0, 0.5)`, seed 17): closed-form posterior mean
  `(1.967975597, 0.6125787685)` and variances `(0.01317545030, 0.03002001334)`;
  the study's MAP is `(1.96797559654610, 0.612578768452714)` and its Laplace
  marginal variances `(0.0131754503002, 0.0300200133422)`, both within 1e-6
  relative; the same problem posed as `LinearInverseProblem` gives the same
  MAP; the Jacobian equals `A` to 1e-9 and the adjoint dot test holds at
  1e-12; the normalized log-likelihood equals the study's misfit plus constant
  at 1e-12.
- Cross-channel calibration (covariance `[[0.05, 0.04], [0.04, 0.05]]`, four
  samples): the MAP equals the generalized-least-squares posterior mean at
  1e-6, and the white-noise assumption moves the offset estimate by more than
  1e-4.
- Temperature calibration (eight inputs at 10 to 40 degrees, `g1 = 0.02`,
  `b1 = -0.05`): the MAP equals the closed form with the known shift at 1e-6;
  on this predeclared case the estimate error against `(2.0, 0.5)` is 0.0215
  with the temperature in the chain and 0.1113 without it (the naive fit is
  biased); no general superiority is claimed.
- Refusals: heteroscedastic, mixture and missing noise; clipping, quantizer
  and hysteresis in the forward model; length mismatches and a bad prior.
