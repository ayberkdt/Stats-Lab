# ADR-0172: Functional measurands, Bayesian output propagation, profile-likelihood adapter, robust fusion and simulation-based calibration

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 03 of the measurement roadmap asks for time-dependent and field
results to be treated as vectors with a covariance, with pointwise and
simultaneous bands, and for the Bayesian reading of Type A evaluations
(`uq.bayesian.type_a`) to be carried through a measurement model. Work package 11
asks for the profile likelihood as the identifiability tool for nonlinear
ridges, for a robust mixture only under a declared error model, and for
simulation-based calibration of a Bayesian inference. The existing code
propagates a vector output (`uq.gum.propagation.propagate_gum`), samples joint inputs
(`uq.gum.monte_carlo`), computes a grid profile
(`inverse.profile_likelihood`) and fuses by least squares
(`measurement.estimation.consistency`), but none of these returned the covariance of a
curve with a simultaneous band, the law of a linear output of posterior
inputs, a classified profile with a Wald comparison, a robust estimate or a
rank test of a posterior.

## Decision

1. **New module `uq.gum.functional` (layer 2), standard library only.**
   - `propagate_functional_gum` evaluates `y(t; x)` on a grid and returns the
     estimate, the full covariance `J S J^T`, the standard uncertainties and
     the Jacobian (a singular input covariance is accepted)
     [EQ-MEAS-GUM-023].
   - `propagate_functional_mc` draws a normal input law, returns the sample
     mean and covariance with Monte Carlo standard errors of the mean and of
     the standard uncertainty and keeps the curves; a non-finite curve value
     raises, no draw is dropped [EQ-MEAS-GUM-024].
   - `simultaneous_band` and `gaussian_band` build the sup-t band from the
     largest standardized deviation over the grid; points of zero scale are
     excluded and reported, the factor carries a distribution-free standard
     error; `band_coverage` measures pointwise and simultaneous coverage on
     independent curves; `compare_functional` reports first order against
     Monte Carlo [EQ-MEAS-GUM-024]. The band and coverage types are named
     `CurveBand` and `CurveBandCoverage` to stay distinct from the regression
     bands of `measurement.data.interpretation`.
2. **New module `uq.bayesian.output` (layer 2).** `JointNormalInverseGamma`
   and `common_variance_inputs` describe inputs that share one variance
   parameter; `linear_output_posterior` returns the predictive Student-t law
   of `Y = c'X` [EQ-MEAS-GUM-025]. For independent inputs with their own
   variances `linear_output_independent` returns the mean and the variance
   only where they exist, and `sample_independent_output` and
   `summarize_draws` give seeded draws with Monte Carlo standard errors
   [EQ-MEAS-GUM-026]. A Student-t likelihood for non-normal Type A readings
   by quadrature is not defined by the roadmap and is not implemented.
3. **New module `measurement.inference.profile_likelihood_sbc` (layer 5).**
   - `profile_adapter` wraps `inverse.profile_likelihood`, returns the
     likelihood-ratio interval, a Wald interval from a numerical Hessian, a
     flatness measure and a classification `identified`,
     `practically_nonidentifiable` or `flat_profile`; a grid cannot prove
     structural non-identifiability and the result says so
     [EQ-MEAS-FUS-015].
   - `robust_fusion` fuses independent estimates with a declared Student-t
     (fixed degrees of freedom) or two-component scale-mixture error model by
     expectation-maximization, returns the weights, the outlier
     probabilities, an asymptotic standard uncertainty from the curvature of
     the marginal log-likelihood and the generalized-least-squares result
     alongside [EQ-MEAS-FUS-016].
   - `simulation_based_calibration` and `conjugate_normal_sbc` compute rank
     statistics of prior draws among posterior draws (ties placed uniformly
     at random among the equal draws), a chi-square test of the binned ranks
     and standardized moments that tag the direction of a failure
     [EQ-MEAS-FUS-017].
4. **No change to existing modules** apart from exports in the two package
   `__init__.py` files.

## Consequences

- A curve result keeps its covariance, so a band or an integrated quantity
  derived later does not have to assume independence between grid points.
- The predictive t law is exact only for a common variance parameter; the
  independent case has no closed-form law and is reported through its moments
  and draws.
- Robust fusion treats laboratory errors as independent and the error model as
  a declaration; its standard uncertainty is asymptotic. Estimating the
  degrees of freedom, correlated errors, SBC for vector parameters and
  non-conjugate samplers remain open, as do the uncertainty of integrated
  quantities and peak values of a curve, p-boxes, posterior sensitivity to
  priors, likelihood-informed subspaces, the thermal and structural inverse
  adapter and the multi-rate bias and drift scenario.

## Verification evidence

`tests/test_uq_gum_functional.py` and
`tests/test_measurement_inference_ext.py`, with fixture IDs in the test
names where a fixture exists:

- FX-02-SHARED-REF: curve covariance exactly `[[5, 4], [4, 5]]`, difference
  variance 2, mean variance 4.5, correlation 0.8.
- FX-03-JOINT: sup-t factor of two independent points within 4 standard
  errors of the joint box half-width 2.236476645, pointwise bands covering
  0.9025 and sup-t bands 0.95 on 40000 independent curves within 4 binomial
  standard errors.
- FX-03-TYPEA-T: single-input predictive law with location 10.006, scale
  0.01630950643 and standard deviation 0.02306512519 (half a unit of the
  stored digit), equal to `mean_posterior` at relative 1e-12.
- Exact affine curve covariance at relative 1e-12 against
  `S_00 + (t_j + t_k) S_01 + t_j t_k S_11`; seeded Monte Carlo covariance,
  mean and standard uncertainty within 4.5 standard errors; rank-one support
  with a zero-scale point excluded; nonlinear decay curve, first order versus
  Monte Carlo within 4.5 standard errors of `u`.
- Common-variance predictive law `t_10(2, 0.424918)` against a seeded
  `s^2`-then-`X` sampler (40000 draws): mean, three quantiles and standard
  deviation within 4.5 standard errors; independent t inputs (6 and 9
  degrees of freedom) with the variance sum rule; variance refused at 2
  degrees of freedom; a zero coefficient ignored.
- Profile adapter: slope profile of a straight line equal to
  `((t - b) / se)^2` to 1e-6, profile interval equal to the Wald interval
  within `h^2 / (8 d)` (observed `[1.84052, 2.14281]` against
  `[1.84045, 2.14288]`); a practically non-identifiable single parameter
  with largest ratio `(4/3)^2`.
- FX-11-OFFSET-CONFOUNDING: singular values 3.16228 and 0 with a flat offset
  profile (largest ratio about 2e-16, no Wald interval), and 3.24422 and
  0.689248 with the anchor, where the profile interval equals
  `c +- 1.959964 sqrt(6/5)`.
- Robust fusion (no stored fixture): GLS recovered at `nu = 1e12` to relative
  1e-9, the derived weight-ratio bound between the robust and the GLS
  estimate without an outlier, the t score equation and curvature, the
  mixture fixed point against an independently coded marginal likelihood, and
  an outlier 14 declared uncertainties away with weight 0.0231 and
  estimates 10.01711 and 10.01884 against 10.01449 (clean GLS) and 10.10014
  (contaminated GLS).
- Simulation-based calibration (no stored fixture): the exact conjugate
  posterior gives `X^2 = 19.12`, `p = 0.208` and no tags (seed 20261202);
  posterior standard deviation times 0.7 (`X^2 = 523.0`, overconfident),
  times 1.4 (`X^2 = 241.3`, underconfident) and a shift of 0.3 posterior
  standard deviations (`X^2 = 142.7`, `posterior_too_high`) are flagged; a
  discrete parameter with an exact posterior stays uniform when ties are
  placed uniformly among equal draws.

References: [REF-JCGM-101-2008], [REF-JCGM-102-2011], [REF-RAUE-ETAL-2009],
[REF-LANGE-LITTLE-TAYLOR-1989], [REF-DEMPSTER-LAIRD-RUBIN-1977],
[REF-TALTS-ETAL-2018].
