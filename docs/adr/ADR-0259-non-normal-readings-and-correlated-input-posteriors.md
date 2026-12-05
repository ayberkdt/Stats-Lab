# ADR-0259: Non-normal readings in the Bayesian evaluation and correlated input posteriors

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0148 gave the conjugate Bayesian evaluation of the mean of normal
readings, ADR-0244 added scale priors other than the conjugate one and the
propagation of independent input posteriors through a nonlinear model. Two
items were left open: readings whose error law is not normal (an outlier-prone
instrument, a quantized or rectangular indication) had no posterior, and
inputs that share a calibration were propagated as if they were independent.

No source was read for this change. The Student `t` and Laplace densities,
the Gauss-Legendre and Gauss-Hermite rules and the least-squares formulas are
textbook and are labelled as not re-read; the marginalization, the
tabulation of the distribution function, the exact rectangular posterior and
the correlated propagation are derived here and checked by independent routes
in the tests.

## Decision

1. **A new module `uq.bayesian.nonnormal` (layer 2)**, standard library
   only, that imports `uq.bayesian.scale_priors` without changing it:
   - `ErrorLaw`, `student_t_errors`, `laplace_errors`, `LocationPrior`,
     `flat_location_prior`, `normal_location_prior`: the standardized error
     law (Student `t` with known degrees of freedom, Laplace, rectangular)
     and a flat or normal prior of the location [EQ-MEAS-GUM-070];
   - `location_posterior`, `LocationPosterior`: the marginal posterior of the
     location for `t` and Laplace readings with a known scale or a scale
     prior of ADR-0244, as a mixture over Gauss-Legendre nodes of `log
     sigma`, tabulated on a grid with Hermite interpolation, with the mean,
     standard deviation, distribution function, quantile, shortest interval
     and sampling [EQ-MEAS-GUM-070], [EQ-MEAS-GUM-071];
   - `rectangular_posterior`, `RectangularPosterior`: the exact posterior for
     a rectangular error law of known or unknown half-width
     [EQ-MEAS-GUM-072];
   - the normal limit of the `t` posterior as the degrees of freedom grow is
     stated and tested [EQ-MEAS-GUM-073].
2. **A new module `uq.bayesian.correlated` (layer 2)**, standard library
   only, that imports `uq.bayesian.nonlinear` (for `SampledOutput` and two
   of its private helpers) and `numerics.linalg` without changing them:
   - `gaussian_joint_posterior`, `joint_posterior_from_samples`,
     `straight_line_posterior`, `GaussianJointPosterior`: the joint Gaussian
     posterior from a covariance, from uncertainties and a correlation matrix,
     from joint draws, and of the intercept and slope of a straight-line
     calibration [EQ-MEAS-GUM-074], [EQ-MEAS-GUM-076];
   - `gauss_hermite_rule`, `propagate_correlated_quadrature`,
     `CorrelatedOutput`: tensor Gauss-Hermite quadrature for one to three
     inputs [EQ-MEAS-GUM-074];
   - `propagate_correlated_sampling`, `propagate_joint_samples`: sampling of
     the joint posterior and propagation of given joint draws
     [EQ-MEAS-GUM-075].
3. **The scale of a non-normal law is a scale parameter.** For the `t` law
   `sigma` multiplies a standard `t` error and is not the standard deviation;
   for the rectangular law it is the half-width. The scale priors of ADR-0244
   are placed on this parameter.
4. **A moment that does not exist is `None`.** The marginal of the location
   has a power tail `|mu|^-e` (`e = n (nu + 1)` for a known `t` scale,
   `n + k - 1` for a scale prior of tail exponent `k`); the mean needs
   `e > 2` and the standard deviation `e > 3`, and `e <= 1` is rejected as
   improper. The grid extends until the tail is below `1e-13` of the central
   mass or `|w| = 50`, and the estimated remaining mass is reported.
5. **Interpolation is a guide, not the answer.** The distribution function
   returned by `LocationPosterior.cdf` integrates the density over the part of
   the grid cell to the left of the point; the quantile and the ends of the
   shortest interval are polished against it (Newton steps and a secant
   iteration on the equality of the end densities). The Hermite table is only
   used to locate them and to sample.
6. **Limits.** A normal location prior is available for a rectangular law
   only with a known half-width; a normal readings model with a prior on the
   mean other than flat is not added; the correlated quadrature is limited to
   three inputs and to a Gaussian joint posterior.

## Consequences

- With a flat location prior the posterior is symmetric only for symmetric
  data; the shortest interval is therefore computed, not assumed to be
  symmetric (the rectangular case with a flat prior is symmetric exactly).
- A heavy-tailed marginal (small `n + k`) has no variance and the interval
  is still available; with `n + k - 1 <= 2` the grid reaches `|w| = 50` and
  the reported truncated mass is the figure to read.
- The normal location prior must not conflict grossly with the readings: the
  grid is centred between them and a prior many posterior widths away from
  the data is badly resolved.
- The straight-line posterior with an unknown error scale is a Gaussian
  plug-in approximation of the bivariate `t` posterior.
- The sampled propagation of given joint draws assumes independent rows.
- A three-input quadrature of order 12 costs 1728 model evaluations.
- Correlated non-Gaussian inputs (a joint `t`, a copula), dependence between
  a location and its own scale in a downstream model, and more than three
  inputs by quadrature are not provided.

## Verification evidence

`tests/test_uq_gum_bayes_nonnormal.py` (no roadmap fixture; oracles recomputed
in the tests; 21 tests, about 20 s):

- Closed forms: one `t_4` reading with scale 2 gives the standard deviation
  `2 sqrt(2)` (difference -9.8e-15), the distribution function of `StudentT(4)`
  to 3.8e-15, quantiles to 8.8e-13 and the 95 % interval to 2.3e-13; one
  Laplace reading with scale 0.7 gives the distribution function to 2.7e-15
  and the 90 % interval to 3.7e-14; one Cauchy reading has no moments and the
  arctangent distribution function to 8.7e-15 with the 80 % interval to
  4.4e-13; a normal location prior with one `t_3` reading equals a 20000-cell
  Simpson sum to 3.0e-14 (mean), 2.5e-14 (standard deviation, relative) and
  1.3e-14 (distribution function).
- Dense grid written independently of the module (breakpoints at every
  reading): `t_4` with the log-uniform scale prior, mean 10.062755, standard
  deviation 0.1207350 for the eight readings, relative differences 2.6e-8,
  7.6e-5 (the grid is cut at 8.5 and 11.6) and 6.7e-7 (distribution function);
  `t_3` with the half-Cauchy prior 3.3e-8, 9.3e-5, 6.6e-7; Laplace readings
  with the log-uniform prior (mean 10.052520, standard deviation 0.1213000)
  2.2e-9, 7.1e-6, 1.4e-7; Laplace readings with a known scale and a normal
  location prior 1.4e-12, 6.7e-10, 1.1e-10; `t_5` with a half-normal scale
  prior and a normal location prior (mean 10.048199, standard deviation
  0.1015058) within the asserted 1e-6, 1e-4 and 2e-6.
- Normal limit: the standard deviation differs from that of
  `scale_prior_posterior` (0.12672185403249) by 1.39e-4, 1.41e-6 and 1.41e-8
  at `nu = 100, 10^4, 10^6` (times `nu`: 0.0139, 0.0141, 0.0141; ratios 98.9
  and 100.0); with the log-uniform prior and `nu = 10^7` the mean, standard
  deviation and 95 % interval equal the reference `t_(n-1)` law to 5.3e-9,
  1.4e-8 and 6.2e-9.
- Rectangular law: the uniform and log-uniform priors of the half-width
  reproduce the closed form `(R + |mu - c|)^-m` (standard deviations to 2.2e-16
  and 9.4e-16, density to 1.3e-14, tails to 3.4e-11, intervals to 1.8e-15,
  all relative or absolute as stated in the registry); a half-width grid with
  the exact conditional law agrees for four priors (asserted 1e-6 or 1e-3 for
  the truncated one), a brute-force grid over the location and the half-width
  agrees to 2.7e-11 (mean), 1 % (standard deviation) and 7.4e-4
  (distribution function); a known half-width gives the uniform and the
  truncated normal law (differences 7.1e-15 and 6.1e-16).
- Sampler: a seeded Metropolis chain (90000 states, seed 11) agrees with
  `t_4` readings within 0.32 standard errors for the mean and -2.3, 0.08 and
  0.56 standard errors for the three distribution values; the inverse sampler
  reproduces three levels within four binomial standard errors.

`tests/test_uq_gum_bayes_correlated.py` (no roadmap fixture; 15 tests, about
5 s):

- Gauss-Hermite rule: weights add up to one, `E z^(2k)` for `k < 8` to 2e-15
  at orders 4, 9, 12, 24 and 40, nodes for orders 2 and 3 to 1e-14.
- Correlated product: mean exact, variance to 4.6e-16 (relative) for five
  correlations; zero correlation equals the product of the one-dimensional
  rules and the closed form 0.7428262305516623 (difference 0); the lognormal
  moments of three correlated inputs to 0, 2.5e-16 and 4.6e-15 (mean,
  standard deviation, skewness); a linear model equals `f(m)`, `c' S c` and
  `propagate_gum` to 1.8e-15 and 1.6e-16; a difference with correlation
  `+-0.8` has the variance `u_1^2 + u_2^2 - 2 r u_1 u_2` to 1e-13.
- Sampling: 60000 seeded draws against the quadrature (mean 13.003016,
  standard deviation 2.451099) within 0.27 and 0.33 standard errors; joint
  draws propagated directly equal the sums to 1e-13.
- Straight line: the covariance equals the inverse normal matrix to 1e-13,
  the prediction variance equals `sigma^2 (1/n + (x_0 - xbar)^2 / Sxx)` to
  1e-12, and the inverse prediction `(9 - a) / b` has mean 4.451197 and
  standard deviation 0.0575202 by quadrature, within 0.58 and 0.85 standard
  errors of 40000 seeded draws.
