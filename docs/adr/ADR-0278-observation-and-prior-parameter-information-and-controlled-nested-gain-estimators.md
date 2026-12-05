# ADR-0278: Information of observation-matrix and prior parameters, and variance reduction of the nested gain estimator

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`inverse.filtering.state_space_information` gives the exact Fisher information, the
score and the design ranking for parameters in the transition, the process
covariance and the noise covariance of a linear Gaussian state-space model,
with a known observation matrix and a known prior. A sensor gain or position
and the mean or spread of the initial state are parameters of the same kind
and were not covered.

`measurement.design.nested_monte_carlo_eig` estimates the expected information gain of a
nonlinear experiment with independent draws in both loops. Its variance is
large and its inner log-mean gives an upward bias. Randomized quasi-Monte
Carlo rules and a control variate had been measured only on the outer
integrand with an exact inner expectation (`measurement.design.metrology.variance_reduction`).

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. Randomized lattices and scrambled Halton
points, the Kalman filter, the optimal coefficient of a control variate and the
fourth-moment form of the variance of a sample variance are classical and
were not read for this change.

## Decision

1. **New module `inverse.filtering.state_space_observation_information` (layer 6)**,
   standard library only, using the Kalman filter of this package and the
   matrix helpers of `inverse.filtering.state_space_information`. It changes no
   existing module; the public names are exported from `uncertis.inverse.filtering`:
   - `StateSpaceObservationModel`: `F`, `Q`, `R`, `H`, `m_0` and `P_0` are
     each a function of `theta` or a constant, with exact derivatives when
     given and central differences otherwise [EQ-MEAS-DES-090];
   - `stats.information`: the Fisher information by the differentiated filter and
     the exact second moment of the derivative of the innovation, with the
     augmented vector `(x, m, g_1, ..., g_p)` [EQ-MEAS-DES-091];
   - `score`, `log_likelihood` and `simulate`: the gradient of the
     log-likelihood along one record [EQ-MEAS-DES-092];
   - `ModelDerivatives`: the derivatives of the six objects.
2. **New module `measurement.design.bayesian.nested_control` (layer 5)**, standard library
   only, using `measurement.design.bayesian.nonlinear` and `uq.sampling`. It changes no
   existing module; the public names are exported from `uncertis.measurement.design`:
   - `linearize_experiment` and `LinearizedExperiment`: the first-order
     model at the prior mean, its exact gain and the log density ratio `h`
     whose mean is that gain [EQ-MEAS-DES-093];
   - `nested_eig_with_control` and `ReducedEigEstimate`: the nested
     estimate with a plain, shifted-lattice or scrambled-Halton rule in the
     outer and in the inner loop, replicates for an error estimate, and an
     outer or matched control [EQ-MEAS-DES-094, EQ-MEAS-DES-095];
   - `variance_reduction_study`, `VarianceReductionStudy` and
     `VarianceReductionRow`: the variance of named configurations over
     seeded repetitions with the standard error of the logarithm of the
     variance and of the ratio to a baseline [EQ-MEAS-DES-096].
3. **The outer control is unbiased relative to the nested estimator, the
   matched control is not.** `E[h] = G_lin` exactly, so the outer control
   leaves the expectation of the nested estimator unchanged for every fixed
   coefficient and keeps its upward bias. The matched control (the nested
   statistic of the linearized model with the same random numbers) cancels
   the inner bias to the extent that the two models agree and is exact in a
   linear model, but its expectation is `G_lin` only as the inner size grows;
   it is documented as a bias-cancelling approximation.
4. **Coefficient from an independent pilot.** A coefficient estimated on the
   same sample would bias the estimate by order `1 / n`; a pilot sample of
   plain draws on its own stream keeps `b` fixed for the main sample. The
   pilot evaluations are counted in `model_evaluations`.
5. **Plain draws reproduce the library estimator.** With plain rules, one
   replicate and no control the child streams are those of
   `nested_monte_carlo_eig`, and the value is equal for the same seed.

## Consequences

- The information of a parameter that enters only through a product, such as
  `H = theta_1 theta_2`, is singular (the exact answer) and the criteria of
  `rank_state_space_designs` need a parameterization in which the parameters
  are identifiable.
- A parameter in the prior mean or covariance is informative only through the
  readings; a state that is never seen carries no information.
- The variance ratios are measurements at the stated model, budget and seed.
  The log-ratio standard errors are 0.3 to 0.4 at 36 repetitions because the
  estimates have heavy tails, so only the matched control and its
  combination with the Halton rule are significant at two standard errors.
- The pilot control costs more forward evaluations than the baseline
  (5523 against 2448 in the study) and at equal cost does not beat plain
  draws. The linearization costs `2 p + 1` forward evaluations per design
  point; the evaluations of the linearized model are closed form and are not
  counted.
- The lattice rule needs a prime number of points per set, and a randomized
  rule needs at least two replicates for an error estimate.
- Not covered: a nonlinear observation operator in the state-space model,
  heteroscedastic or non-Gaussian noise, frequency-domain criteria for the
  new parameters, contrastive-bound estimators with a control, importance
  sampling for the inner loop, and a linearization at a point other than the
  prior mean chosen by the data.

## Verification evidence

`tests/test_state_space_observation_information.py` (no roadmap fixture):

- Dense stacked information by the product rule (mean `H F^t m_0`, covariance
  `H [F^t P_0 F'^s + sum F^(t-u) Q F'^(s-u)] H' + R`), relative gap 2.5e-16
  (scalar model, six parameters, five readings), 3.2e-16 (readings at 2, 3, 6
  of 6), 1.6e-16 (two states, eight parameters, four readings), 3.2e-16
  (readings at 1 and 3 of 4); central differences 2.8e-11 from exact
  derivatives.
- One reading of the scalar model by hand, six parameters: 2.2e-16 absolute.
- `H = theta_1 theta_2`: information equals `J' I_h J` to 2.5e-16 relative,
  determinant 5.7e-16 relative to the diagonal product; an unseen state has
  prior-mean information exactly 0.
- Equal to `inverse.filtering.state_space_information` for constant `H`, `m_0`, `P_0`:
  information and score differences 0.0 (two states, readings at 1, 2, 4, 5).
- Score against central differences of the log-likelihood (step 1e-5): 5.2e-10
  relative, eight parameters. Over 1500 seeded records the z-scores of the six
  score means lie in [-0.41, 1.98] and those of the 21 covariance entries
  against the information in [-1.22, 2.00].

`tests/test_nested_gain_control.py` (no roadmap fixture):

- `G_lin` equals the closed gain 2.1210948447 of the linear model (three
  readings) at 1e-12 and `measurement.design.linear_gaussian_information_gain`; the
  decay-model value 0.6340499621 equals the gain of its analytic Jacobian to
  1e-7; the mean of `h` over a Gauss-Hermite rule of order four equals the gain
  to 8.9e-16 (linear) and 3.3e-16 (decay).
- Plain draws, one replicate: value 0.6971444693 and standard error 0.138453308
  equal to `nested_monte_carlo_eig` (value exactly, standard error 1e-12),
  evaluations equal; coefficient zero equals the plain estimate exactly for the
  outer and the matched control, plain and Halton.
- Matched control in the linear model returns the closed gain to 1e-12 for ten
  seeds and rules.
- Unbiasedness: the paired difference of the outer control (`b = 1.3`) and
  the plain estimate has mean zero within four standard errors over 300
  seeds (linear) and 150 seeds (decay); the mean of 16 scrambled Halton
  points and of 13 shifted lattice points equals the closed evidence within
  four standard errors over 400 randomizations; Halton and lattice outer rules
  match plain draws in mean within four standard errors over 100 runs.
- Variance (decay model, noise 0.3, `n = 48`, `M = 16`, 36 repetitions): ratios
  to the plain estimator 0.427 (pilot control, 5523 evaluations), 0.215
  (matched control) and 0.053 (four Halton replicates and the matched control),
  with standard errors of the log ratio 0.317, 0.328 and 0.377.
- Bias against the exact gain 0.2729441380 (Gauss-Hermite rules, checked
  against the closed gain of a linear model to 4.6e-10): plain at `M = 4` 0.0966
  (standard error 0.0219), at `M = 32` 0.0289, matched control at `M = 4`
  0.0127.
