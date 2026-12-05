# ADR-0185: One likelihood adapter for inverse studies and design, noise parameters as inference variables, and calibration coverage

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work packages 01, 04 and 11 ask that the observation model used to simulate
data, to run an inverse study and to score a measurement-aware design is one
object, so that the three cannot drift apart. `workflow.chain_inverse`
([EQ-WF-CHAININV-001]) turns a parameterized `MeasurementChain` into the
problem `InverseStudy` consumes, and `measurement.design.MeasurementAwareDesignProblem`
([EQ-MEAS-DES-003]) takes a basis and a noise variance per candidate, but
nothing connected the two and nothing showed that the Jacobian, the
covariance and the expected information gain they imply are the same numbers.

Three gaps remained from ADR-0171:

- the chain's noise covariance was fixed at the prior mean, so a noise
  standard deviation could not be an unknown of the inverse problem;
- nothing checked that the intervals delivered by the Laplace posterior of
  the adapter are calibrated on repeated synthetic data;
- the refusal of hysteresis and heteroscedastic stages was tested only at
  the covariance function.

## Decision

1. **New module `workflow.likelihood_adapter` (layer 7)**, standard library
   only; `workflow` may import `measurement.design` (5), `measurement` (5) and `numerics.linalg`,
   and `tests/test_architecture.py` still passes.
   - `LikelihoodAdapter` holds the forward model, the dense noise covariance
     and the Gaussian prior of one chain builder. `inverse_problem(data)` is
     the existing `chain_inverse_problem`; `design_problem(theta0)` is a
     `MeasurementAwareDesignProblem` whose candidates are the samples of the
     record, whose basis rows are the rows of the Jacobian at `theta0` and
     whose variances are the diagonal of `Gamma`; `design_information_gain`
     scores all samples with `measurement.design.exact_design_information_gain`,
     `expected_information_gain` with `measurement.design.linear_gaussian_information_gain`
     and the full covariance (also for cross-channel noise), and
     `laplace_information_gain(study)` reads `1/2 (log det Sigma0 - log det
     Sigma_post)` from the Laplace covariance of a study
     [EQ-WF-CHAININV-002]. A parameter that moves the noise covariance is
     refused by the adapter and sent to the next class.
   - `NoiseInferenceProblem` has the normalized Gaussian likelihood with
     `Gamma(theta)` and its log-determinant, a Gaussian prior, a damped
     Newton MAP on central-difference derivatives and the Laplace covariance
     `(-H)^-1` [EQ-WF-CHAININV-003]. `InverseStudy` holds the covariance
     fixed, so this class does not go through it.
   - `coverage_study` repeats simulate, `map`, `laplace` for `R` seeded
     records, truth drawn from the prior or fixed, and returns the coverage
     of the Laplace intervals, its binomial MCSE and the standardized
     departure from the level [EQ-WF-CHAININV-004].
   - Hysteresis and heteroscedastic stages stay refused, in the adapter and
     in `NoiseInferenceProblem`. The message of a hysteresis carries
     `likelihood_status`; a heteroscedastic stage has an exact likelihood
     ([EQ-MEAS-NOISE-007]) but not a fixed covariance, so refusing it is not
     a claim that its density is unknown.
2. **Minimal edits to `workflow.chain_inverse`:** `ChainForwardModel.jacobian`
   is the public form of the Jacobian that `jvp` and `vjp` apply, and the
   constructor takes `check_at`, the point at which smoothness is checked
   (default zeros, unchanged), because `theta = 0` is not a valid chain when a
   standard deviation is a parameter.
3. **Not decided here:** building the adapter from a `uq.MeasurementSource`
   model (it is built from a measurement chain only); a heteroscedastic or mixture stage as a
   likelihood with parameter-dependent covariance on the design side (the
   Fisher information of [EQ-MEAS-DES-002] would be the extra term).

## Consequences

- The design and the inverse study read one Jacobian and one covariance; a
  change of the chain changes both.
- The noise parameter needs its own Newton solver and a finite-difference
  Hessian, accurate to about `1e-6` relative; it does not use the
  Gauss-Newton Krylov machinery of `InverseStudy`, so it is for small
  parameter counts.
- A Bayesian coverage study is nominal averaged over the prior; the fixed
  truth variant measures the frequentist coverage, which a prior centred
  elsewhere lowers. Neither is a guarantee for a nonlinear chain.
- The adapter does not propagate uncertainty of `q` or of a temperature
  input, and the Jacobian is a finite difference of the latent prediction.

## Verification evidence

`tests/test_workflow_likelihood_adapter.py` (18 tests). No roadmap fixture
carries numbers for the adapter; the oracles are closed forms recomputed in
the tests, and FX-02-SHARED-REF supplies the two-channel covariance
`[[5, 4], [4, 5]]` (scaled by 0.01).

- Same Jacobian and covariance: the basis rows of the design problem equal
  `forward.jacobian` exactly and `(q, 1)` to `1e-9`; the study's noise factor
  reproduces `Gamma` to `1e-14` and has `log det = m log 0.25` to `1e-12`; the
  design variance is `0.25`.
- Expected information gain on the affine calibration (six samples, prior
  `N((1.8, 0.2), diag(0.5^2, 0.3^2))`, `sigma = 0.5`): the closed form
  `1/2 log det(I + Sigma0 A' Gamma^-1 A)`, `exact_design_information_gain`,
  the dense formula and the Laplace posterior of two different seeded data
  sets agree within `1e-10` relative; the value is 2.04684 nats and the
  observed Laplace-versus-design difference is `1.3e-14` relative. With the
  FX-02-SHARED-REF covariance (eight samples, two channels) the dense and the
  Laplace gains agree with the block closed form within `1e-10` and the design
  problem refuses the correlated noise. The Laplace covariance equals the
  inverse of `diag(1/t^2) + A' Gamma^-1 A` to `1e-10` relative.
- Noise parameters: the log-likelihood equals `-m log s - RSS/(2 s^2) -
  (m/2) log 2 pi` at three values of `s` to `1e-12`, equals `-m/2 (log(2 pi
  s^2) + 1)` at the least-squares optimum, and the two-channel log-determinant
  `k (2 log s^2 + log det C)` is matched to `1e-12`. With a flat prior
  (`sd = 1e6`) and ten samples the MAP of `(g, b, s)` equals the least-squares
  fit `(2.03412, 0.442573, 0.327873)` to `1e-6` relative, for `s` and for
  `log s`, and the Laplace standard deviations equal `s / sqrt(Sxx)`,
  `s sqrt(sum q^2 / (m Sxx))` and `s / sqrt(2 m)` (for `log s`,
  `1 / sqrt(2 m) = 0.223607`) to `1e-5` relative.
- Coverage (60 replications, level 0.9, seed 5, truth from the prior):
  coverage 0.883333 and 0.916667, nominal MCSE 0.0387298, standardized
  departures -0.430331 and 0.430331, no unconverged MAP; the mean widths
  0.377607 and 0.569984 equal `2 z sd` from the closed-form precision to
  `1e-8` relative because the Laplace covariance does not depend on the data.
  The same seed repeats the study exactly.
- Refusals: a noise-then-hysteresis chain (`likelihood_status` not available),
  a heteroscedastic chain (`likelihood_status` available, refused anyway),
  clipping and an outlier mixture raise `ValueError` in the adapter; the first
  two also in `NoiseInferenceProblem`; a noise parameter in the fixed-noise
  adapter raises and names `NoiseInferenceProblem`.
