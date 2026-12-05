# ADR-0244: Scale priors other than the conjugate one and nonlinear Bayesian propagation

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0148 and ADR-0172 gave the Bayesian Type A evaluation of a mean of normal
readings with the reference prior and the conjugate normal-inverse-gamma
family, and the propagation of those posteriors through a linear model. Two
items were left open: a prior of the standard deviation of another shape
(the conjugate family fixes it to an inverse gamma), and the posterior of a
nonlinear function of the input posteriors, for which no closed form exists.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests; the half-normal and half-Cauchy
families are named as prior shapes only.

## Decision

1. **A new module `uq.bayesian.scale_priors` (layer 2)**, standard library
   only, that imports `uq.bayesian.type_a` without changing it:
   - `ScalePrior` with the factories `half_normal_prior`, `half_cauchy_prior`,
     `uniform_prior` and `log_uniform_prior`, each optionally truncated to a
     support `(lower, upper)` [EQ-MEAS-GUM-060];
   - `scale_prior_posterior`: the flat prior on the mean and the scale prior
     give `p(sigma | x) ~ pi(sigma) sigma^-(n-1) exp(-S / (2 sigma^2))` and
     `mu | sigma ~ N(xbar, sigma^2 / n)`; the posterior of the mean is a scale
     mixture, integrated by Gauss-Legendre panels in `log sigma`, with the
     distribution function, density, quantile, equal-tail interval, standard
     deviation (`None` unless `n + k > 4`) and expectation (`None` unless
     `n + k > 3`) [EQ-MEAS-GUM-061];
   - `power_prior_posterior`: the closed form `t_{n-2+q}` of `pi = sigma^-q`,
     whose `q = 1` is the reference posterior and `q = 0` the uniform prior
     [EQ-MEAS-GUM-062];
   - `ScaleMixturePosterior.sample`: a tabulated inverse of `log sigma`
     followed by a normal draw [EQ-MEAS-GUM-065].
2. **A new module `uq.bayesian.nonlinear` (layer 2)**:
   - `propagate_quadrature`: one or two independent input posteriors; moments
     by Gauss-Legendre panels in `w` with `x = xbar + s sinh(w)`
     [EQ-MEAS-GUM-063]; the distribution function of the output from cells of
     exact posterior mass and the shortest coverage interval
     [EQ-MEAS-GUM-064];
   - `propagate_sampling`: any number of inputs, batch standard errors of the
     mean, the standard deviation and the ends of the shortest interval
     [EQ-MEAS-GUM-065];
   - `coverage_study`: a seeded simulation of the frequentist coverage of
     the interval for a fixed truth [EQ-MEAS-GUM-065].
3. **A moment that does not exist is `None`.** A scale prior with a heavy
   tail (uniform, log-uniform, half-Cauchy) can leave the mean or the
   variance of the mean infinite; the posterior reports `None` and the
   quadrature of the output reports no mean or standard deviation. An
   improper posterior of `sigma` (`n + k <= 2`) is refused.

## Consequences

- The log-uniform prior `1 / sigma` reproduces the reference posterior of
  EQ-MEAS-GUM-020 exactly; there is no other conjugacy, so the posterior
  quantities need the quadrature (about 1e-15 for the distribution function,
  limited by the 40-nat truncation of the tails of `log sigma`).
- The distribution function of the output is smoothed: first order in the
  cell width for two inputs and for a model that is not monotone on a cell;
  the interval ends of a two-input model are accurate to about 0.5 % of the
  output standard deviation at the default 160 cells per input. The ends of
  the shortest interval of a heavy-tailed output are ill-conditioned (the
  length is flat near its minimum); the length is accurate where the ends
  are not.
- The quadrature cannot detect a nonlinear model with infinite moments:
  `exp(X)` under a half-Cauchy prior returns a large number that is an
  artefact of the truncation at 1e-18 of the weight. Only the input
  variances are checked.
- The coverage study is a diagnostic for one truth. A prior that is wider than
  the data (half-Cauchy scale 1 for a true standard deviation 0.5) over-covers
  (0.9775 for `f = x^2`), the reference prior with a linear model gives the
  exact 0.95 (0.9525).
- Three or more inputs have no quadrature; use `propagate_sampling`.
- Priors on the mean other than flat, correlated inputs, a joint prior of
  the mean and the standard deviation other than a product, and readings
  that are not normal remain open.

## Verification evidence

`tests/test_uq_gum_bayes_scale_priors.py` (FX-03-TYPEA-T; the other oracles
are recomputed closed forms, a dense grid, an exhaustive scan or seeded
simulation):

- Uniform prior against the `t_{n-2}` law with scale `sqrt(S / (n (n - 2)))`
  (five readings of FX-03-TYPEA-T and nine readings): largest difference of
  the distribution function 1.1e-16, of five quantiles 1.8e-15, relative
  difference of the standard deviation 0.0; Cauchy law (uniform prior, three
  readings): 2.8e-17.
- FX-03-TYPEA-T with the log-uniform prior: standard deviation
  0.02306512518934 against the stored 0.02306512519 (within half a unit of
  the last digit) and the closed form (relative 1.5e-16), distribution
  function 2.1e-17, interval (9.9607176, 10.0512824) equal to
  `credible_interval` to 2e-15; `power_prior_posterior(q = 1)` equals the
  conjugate reference update (4 degrees of freedom).
- The log-uniform prior truncated to `[s e^-k, s e^k]`: largest error of
  the distribution function against `t_4` 2.2e-4, 1.0e-7, 1.3e-14 and 6.9e-18
  for `k = 2, 4, 8, 20` (the stated limit, decreasing).
- Dense grid of the joint posterior (300 cells in `log sigma`, 1201 in `mu`):
  half-normal prior (scale 0.05, FX-03-TYPEA-T readings) standard deviation
  relative 2.7e-15 and distribution function at cell edges 8.4e-8 after the
  Euler-Maclaurin correction (raw 8.9e-5); half-Cauchy prior (scale 0.5, nine
  readings) 1.7e-9 and 7.2e-8 (raw 9.1e-5); posterior mean equal to `xbar`
  to 0.
- Self-normalised importance sampler (40000 draws, seed 5): variance,
  distribution function at `xbar + s / sqrt(n)` and mean within 2.4 standard
  errors for the half-normal, half-Cauchy and uniform priors (z-values
  -1.14, 1.68, -2.30; -1.41, 1.61, -2.19; -0.44, 1.50, -0.86); library
  sampler (40000 draws, seed 7): distribution function at three points
  within 1.52 binomial standard errors, variance within 0.4 %.
- Linear model `3 X_1 - 2 X_2 + 1` of two inputs (eight readings each):
  mean 26.98 to 3.6e-15 and standard deviation to 2.3e-15 (half-normal, scale
  0.1), 0.0 and 1.9e-15 (half-Cauchy); the product `X_1 X_2` mean to 0 and
  standard deviation to 8.4e-14 and 2.7e-13 (relative); interval midpoint
  within 7.5e-6 and 4.8e-3 of the standard deviation.
- `exp(X - 10)`: distribution function against `cdf_X(10 + log y)` to
  4.6e-7; shortest interval (0.981635, 1.038776) with a length within 5.4e-6
  (relative) of a 99-point exhaustive scan. Exponential and normal laws from
  20000 cells: shortest 95 % interval `[0, 2.9957]` and `+-1.959964` within
  1e-3.
- Quadrature against 50000 seeded draws (seed 5), product and square: mean,
  standard deviation and interval ends within 2.5 standard errors (limit 4.5).
- Coverage of the 95 % interval, truth `mu = 10`, `sigma = 0.5`, eight
  readings: log-uniform prior with `f = 2 x - 3` 0.97 (100 data sets, standard
  error 0.017) and 0.9525 (400, 0.011); half-Cauchy (scale 1) with `f = x^2`
  0.99 (100) and 0.9775 (400, 0.0074); half-normal (scale 1) 0.9675 (400,
  0.0089).
