# ADR-0269: Posterior sensitivity for vector parameters and non-normal models, and a mean-reverting or trending sensor bias

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.inference.sbc_vector` gives the power-scaling sensitivity of a scalar
posterior for a normal prior: a closed form for a normal model and importance
estimates from draws. It does not cover a vector parameter, a power on the
likelihood, a non-normal prior or likelihood, or an epsilon contamination.
`measurement.estimation.bias_drift` fuses a fast sensor with a slow reference when the
sensor's bias is a random walk; a bias that reverts to a level or that trends
linearly was not available.

No source was read for this change. Every formula is derived here and checked
by independent routes in the tests. The exact discretization of the
Ornstein-Uhlenbeck process is a classical result that was not read; it is
checked against the continuous-time covariance and 50-digit arithmetic.

## Decision

1. **A new module `measurement.inference.posterior_sensitivity` (layer 5)**, standard
   library only. It changes no existing module. The public names are exported
   from `uncertis.measurement`:
   - `perturbation_sensitivity`, `power_scaling_sensitivity`,
     `contamination_sensitivity`, `PosteriorSensitivity` and
     `PowerScalingSensitivity`: the derivative of the posterior mean and
     covariance along a perturbation direction `u` is `Cov(f, u)` and
     `E[(f - m)(g - m)(u - ubar)]`, with `u = log p` (prior power),
     `u = log L` (likelihood power) or `u = q / p` (epsilon contamination),
     from weighted draws or quadrature nodes, with influence-function
     standard errors [EQ-MEAS-FUS-080], [EQ-MEAS-FUS-081];
   - `weighted_moments`, `perturbed_moments`, `power_scaled_moments`,
     `contaminated_moments` and `PosteriorMoments`: the moments of the
     reweighted posterior for a finite change [EQ-MEAS-FUS-081];
   - `product_grid`: trapezoid nodes and weights on a box, for quadrature.
2. **One mechanism for every perturbation.** The caller supplies the values of
   the direction at the points; no model is built in. The baseline points
   must be draws (or quadrature nodes with weights) of the posterior, and the
   standard errors assume independent draws.
3. **A new module `measurement.estimation.bias_dynamics` (layer 5)**, using
   `measurement.estimation.bias_drift` and `measurement.estimation.multirate_fusion`:
   - `MeanRevertingBiasModel`: an Ornstein-Uhlenbeck bias around a level with
     the exact discretization `phi = exp(-dt / tau)`,
     `Var w = (q_b tau / 2)(1 - phi^2)`, fused by the augmented-state filter
     and smoother; the diffusion `q_b` is that of the random walk, so
     `tau = infinity` is the random-walk bias [EQ-MEAS-FUS-082];
   - `TrendingBiasModel`: the bias level driven by a random slope, with the
     exact integrated-random-walk transition and covariance
     [EQ-MEAS-FUS-083];
   - `bias_misspecification_study` and `BiasModelScore`: seeded records of the
     true model fused by each assumed model, scored by coverage, root mean
     squared error, standardized error and log density [EQ-MEAS-FUS-084].
   The results reuse `BiasDriftFusion`; for the Ornstein-Uhlenbeck model the
   `run` attribute is in the deviation coordinates `(x, b - level)` while the
   bias means of the result include the level.
4. **The rates, the reversion time and the noise variances are known.** They
   are not estimated.

## Consequences

- The cost of the sensitivity is `O(n d^2)` for `n` points in `d` dimensions;
  a tensor grid grows as `m^d`, so `product_grid` is practical for one to
  three dimensions only. For more dimensions use draws.
- The standard error of the covariance derivative is first order and
  optimistic for a few hundred draws: the mean square of the standardized
  error was 1.40 at 500 draws and 1.075 at 2000 (see below).
- A contamination whose ratio `q / p` is heavy-tailed under the posterior makes
  the derivative noisy; the effective sample size of the reweighting is
  returned for finite changes.
- The filtered covariance of the Ornstein-Uhlenbeck model assumes a known
  `tau`. A wrong `tau` is the misspecification of the study, not an estimated
  quantity.
- A model that is both mean-reverting and trending, unknown noise variances,
  several sensors, quantile sensitivity and autocorrelated draws are not
  covered.

## Verification evidence

`tests/test_measurement_posterior_sensitivity.py` (20 tests) and
`tests/test_measurement_bias_dynamics.py` (18 tests). No roadmap fixture
covers this package, so no `FX-` identifier is used; the oracles are named in
the test modules.

- Normal prior `N((0.5, -1), [[2, 0.6], [0.6, 1.5]])` and three linear
  readings (posterior mean (1.26244, -0.224639)): the 121 x 121 trapezoid
  baseline moments equal the closed form to 1.1e-16; the derivatives with
  respect to the prior and likelihood powers equal Richardson differences of
  the closed-form posterior of `p^a L^c` to at most 8.5e-13 (mean) and 1.5e-13
  (covariance); the two mean derivatives are equal and opposite (1e-12).
  Reweighting to `a = 2`, `c = 0.5` equals the closed form to 2.4e-13.
- 6000 seeded exact draws: the largest of ten standardized errors of the
  derivatives is 2.30 (limit 4.5). Prior draws weighted by the likelihood
  (20000 draws) agree within 4.5 standard errors. Over 150 runs of 2000 draws
  the mean square of the standardized error is 0.880 (mean) and 1.075
  (variance); at 500 draws (300 runs) 1.04 and 1.40.
- One dimension: on the same 3000 draws the mean and standard-deviation
  derivatives equal `power_scaling_importance` exactly; by quadrature they
  equal `power_scaled_normal_posterior` to 1.4e-17.
- Student t: a likelihood with three degrees of freedom and a normal prior, and
  a product of Student t priors with four degrees in two dimensions, against
  differences of directly evaluated posteriors: largest gap 2.1e-13 and
  2.3e-13. A Student t (2 degrees) contamination of a normal prior: derivative
  of the mean 0.173577 against 0.173577 from differences (2.6e-8), and the
  posterior at `e = 0.35` equal to the direct evaluation.
- Contamination of the normal prior by a second normal, against the exact
  mixture posterior: derivatives to 7.1e-8 (mean) and 5.5e-8 (covariance);
  reweighting to `e = 0.2` to 6.7e-15 (mean) and 3.7e-14 (covariance).
- Ornstein-Uhlenbeck bias against dense conditioning with the continuous-time
  covariance: largest differences 4.0e-15 (means), 4.5e-15 (covariances) and
  9.0e-16 (log likelihood, relative) on 24 regular ticks with `tau = 7`, and
  1.2e-15, 2.2e-15, 2.2e-15 on irregular times with a level and an initial
  time. `tau = infinity` equals `BiasDriftModel` exactly; for `tau = 1e2` to
  `1e6` the gap in the bias mean is 7.07e-3 down to 7.04e-7, a tenfold fall
  per decade. The process variance equals 50-digit arithmetic to 1e-13.
- Trending bias: dense conditioning to 3.4e-14 (means), 3.7e-13 (covariances)
  and 4.3e-15 (log likelihood), also on irregular times and for a constant
  slope; the process covariance equals the Simpson integral to 1e-14; with a
  slope of prior variance 1e-14 it equals the random-walk model to 8.1e-13.
- Seeded coverage and misspecification (200 records, 30 ticks, a reference
  every 10): mean-reverting truth, coverage 0.915 (standard error 0.020) for
  the true model, 0.950 for the random walk and 0.305 for the constant bias
  (root mean squared bias error 0.145, 0.149 and 0.234; mean log density
  -2.31, -3.44, -8.14). Trending truth: coverage 0.975 for the true model,
  0.530 for the random walk and 0.055 for the constant bias (root mean squared
  bias error 0.102, 0.229, 0.662).
- Source: derived here; no source is cited for the identities or the models.
