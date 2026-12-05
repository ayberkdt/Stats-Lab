# ADR-0285: Importance sampling for the nested inner loop and the information of a heteroscedastic measurement model

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.nested_monte_carlo_eig` estimates the expected information gain of a
nonlinear experiment with fresh prior draws in the inner loop. When the data
are informative the likelihood is concentrated in a small part of the prior,
the inner mean is dominated by a few draws, and the logarithm of the mean
gives a large upward bias. `measurement.design.bayesian.nested_control` lowers the variance
with randomized quasi-Monte Carlo rules and a control variate but keeps the
prior as the inner sampling law; importance sampling for the inner loop was
listed as not started.

The linear-Gaussian design criteria of `measurement.design.optimal.linear` assume a noise
standard deviation that does not depend on the parameters. For an instrument
whose spread grows with the reading the spread carries information about the
parameters, and the best design points change. The exact Fisher information of
such a model, with its mean and variance parts, was not available.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. Gauss-Newton steps, the Laplace
approximation, importance sampling with a normalised proposal, the Gaussian
score identities and the five-point difference stencil are classical and were
not read for this change.

## Decision

1. **New module `measurement.design.bayesian.nested_importance` (layer 5)**, standard library only,
   using `measurement.design.bayesian.nonlinear` and `measurement.design.bayesian.nested_control`. It
   changes no existing module; the public names are exported from
   `uncertis.measurement.design`:
   - `laplace_proposal` and `LaplaceProposal`: the Gaussian proposal of one
     reading, from damped Gauss-Newton steps on the negative log posterior
     kernel from the prior mean, with covariance `a (S^-1 + J' R^-1 J)^-1`
     at the mode and a widening factor `a >= 1` [EQ-MEAS-DES-100];
   - `importance_evidence` and `InnerEvidence`: the mean of the weights
     `L p / q` as the unbiased estimate of the evidence, with the effective
     sample size of the normalised weights [EQ-MEAS-DES-101];
   - `nested_eig_importance` and `ImportanceEigEstimate`: the nested gain with
     the importance inner loop, paired with the plain estimator through the
     same streams [EQ-MEAS-DES-102];
   - `prior_proposal`, `importance_reduction_study`,
     `ImportanceReductionStudy` and `ImportanceReductionRow`: the prior as a
     proposal, and bias, variance and variance ratio over seeded repetitions
     [EQ-MEAS-DES-103].
2. **New module `measurement.design.heteroscedastic_information` (layer 5)**, standard
   library only, independent of the other new module:
   - `HeteroscedasticModel`, `noise_of_mean`, `point_information` and
     `heteroscedastic_information` with `HeteroscedasticInformation`: the
     Fisher information `sum_j [g_mu g_mu' + 2 g_sigma g_sigma'] / sigma^2`
     split into its mean and variance parts, with exact gradients or
     four-point central differences [EQ-MEAS-DES-104, EQ-MEAS-DES-105];
   - `heteroscedastic_score`, `heteroscedastic_log_density` and
     `simulate_readings`: the score of a record [EQ-MEAS-DES-106];
   - `best_heteroscedastic_design` and `HeteroscedasticDesign`: the D or A
     optimal multiset of candidate points by exhaustive enumeration
     [EQ-MEAS-DES-107].
3. **The proposal depends on the outer reading only.** Conditional on the
   outer pair, the weights are independent with mean equal to the evidence for
   any proposal, so a proposal from a failed iteration or a poor fit costs
   efficiency and never bias; `converged` and the effective sample size are
   reported rather than hidden.
4. **The evidence estimate is the unnormalised mean of the weights.** A
   self-normalised ratio of weights estimates a posterior expectation, not the
   evidence, and in a linear-Gaussian model would not have zero variance.
   The normalised weights are used for the effective sample size only.
5. **The prior proposal reproduces the library estimator.** It uses the same
   streams `theta`, `noise` and `(inner, n)` and the same arithmetic, so value,
   standard error and evaluation count equal those of
   `nested_monte_carlo_eig` for the same seed.
6. **Derivatives.** The Laplace fit takes an analytic gradient when given and
   central differences with the relative step 1e-5 otherwise; the information
   takes exact gradients or the four-point stencil with the relative step 1e-3.
   The stencil error is below 1e-9 relative in every case tested.

## Consequences

- The importance loop costs more model evaluations than the plain loop (2536
  against 400 in the study, for central-difference fits), so the gain per
  evaluation is smaller than the gain per estimate: the variance ratio 0.0606
  becomes 0.384 when multiplied by the cost ratio.
- The estimate of the evidence is unbiased but its logarithm is not; the
  upward bias of the gain shrinks as the proposal approaches the posterior and
  does not vanish for a nonlinear model.
- A posterior that is multimodal or has heavier tails than the Gaussian
  proposal gives weights of large or infinite variance; the effective sample
  size shows it, and `inflation` widens the proposal.
- The variance part of the information is exact for independent Gaussian
  readings with a parameter-dependent standard deviation. Correlated readings,
  non-Gaussian noise and a standard deviation known only through a replicate
  sample are not covered.
- The exhaustive design search enumerates multisets and is capped at 200000;
  larger problems need an exchange search.
- Not covered: importance sampling for models with several posterior modes,
  adaptive or mixture proposals, importance sampling in the outer loop,
  quantized and dynamic heteroscedastic models, and the Bayesian (prior
  averaged) version of the heteroscedastic criteria.

## Verification evidence

`tests/test_nested_importance.py` (no roadmap fixture):

- Linear model, three readings, prior covariance ((1, 0.3), (0.3, 0.5)),
  noise 0.5: the proposal equals the closed conjugate posterior to 2.2e-16
  (exact Jacobian) and 3.6e-13 (central differences) after one iteration; the
  evidence `ln Z = -6.262946484` is reproduced to 3.6e-15 for `M = 1, 2, 9`,
  every log weight within 6.2e-15 and `ESS = M`; the outer terms equal
  `ln L - ln Z` to 5.3e-15 for `M = 1` and `M = 7`; the estimate with
  `N = 1500`, `M = 1` is 2.11876 (standard error 0.03373) against the closed
  gain 2.1210948447 (z = -0.07), the plain estimate with one prior draw 28.02.
- Prior proposal equal to `nested_monte_carlo_eig` (decay model, `N = 40`,
  `M = 8`, seed 5): value 1.1878562168 and standard error 0.1740282147 equal,
  1080 evaluations in both.
- Unbiasedness of `Z_hat` over 3000 estimates of `M = 4` draws against
  trapezoid-rule evidence: one-parameter model z = -0.59 (Laplace, standard
  deviation 0.0184) and 0.26 (prior, 0.809); two-parameter model z = -0.09
  (0.0971) and 0.19 (0.448); mean effective sample size 3.997 and 3.930 of 4
  against 1.545 and 2.462; mean error of `ln Z_hat` -0.00036 and -0.0041
  against -0.904 and -0.137.
- Fit of the decay model (four readings): mode (1.436118, 0.402827) in 5
  iterations, scaled gradient below 1e-5, covariance equal to the dense
  Gauss-Newton inverse to 1e-10; no iteration allowed returns the prior mean,
  not converged.
- Study (one-parameter decay model, noise 0.15, readings at 1 and 2, `N = 40`,
  `M = 4`, 30 repetitions, reference gain 1.0726683583 by Gauss-Hermite rules
  checked at 7.3e-6 and 2.1e-7): bias 1.1900 (prior) against 0.04598
  (Laplace), variance 0.3338 against 0.020227, ratio 0.0606 with a standard
  error of its logarithm of 0.318.

`tests/test_heteroscedastic_information.py` (no roadmap fixture):

- The information equals the dense joint-Gaussian information (own five-point
  differences of the mean vector and the covariance matrix, own elimination)
  to 1.3e-11, 5.0e-10 and 2.7e-13 relative for three models of two, four and
  three parameters; the two parts sum to the total to rounding.
- Hand cases: `sigma = c mu` to 1.8e-16 against `(1 + 2 c^2) g g' / (c mu)^2`;
  `diag(n / phi^2, 2 n / phi^2)` for a normal sample with a free standard
  deviation to 1e-12; a noise independent of `theta` gives a zero variance part
  and `J' R^-1 J` (1e-12 exact, 1e-8 differenced); differences equal exact
  gradients to 1.2e-11; additivity over repeated points to 1e-12.
- Score against five-point differences of the log density (2.1e-14, 6.6e-12,
  1.1e-12); over 6000 seeded records the z-scores of the three means are -1.09,
  -1.32, -0.15 and those of the six covariance entries between -0.90 and 0.19.
- D and A designs equal a brute-force scan of all ordered tuples (three
  readings, six candidates: (0, 0, 4), `ln det I = 9.532681`, `tr I^-1 =
  0.034769`); the four-reading D design is (0, 0, 2, 2) for constant noise and
  (0, 0, 4, 4) for `sigma = 0.2 mu`; a singular design scores `-inf` or `inf`.
