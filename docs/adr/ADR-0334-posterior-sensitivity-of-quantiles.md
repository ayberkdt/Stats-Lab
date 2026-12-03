# ADR-0334: Posterior sensitivity of quantiles

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.posterior_sensitivity` gives the first-order derivative of the
posterior mean and covariance along a perturbation direction (power scaling of
the prior or the likelihood, epsilon contamination) from weighted draws, and
said that the sensitivity of quantiles was not provided. A posterior quantile
is not a smooth function of moments: it is the root of a distribution
function, so its derivative needs the posterior density at the quantile.

## Decision

1. **New module `measurement.posterior_quantile_sensitivity` (layer 5)**,
   standard library only, for a scalar parameter represented by at least 20
   weighted draws:
   - `weighted_quantile`: the smallest draw whose cumulative normalized weight
     reaches `p`; `p` outside `(0, 1)` or NaN, negative, NaN, infinite or
     wrong-length weights and a zero total weight are refused;
   - `quantile_sensitivity`: `d q_p / d e = -Cov(1{theta <= q_p}, u) / f(q_p)`
     along any direction `u`, derived here from `F_e(q_e) = p` and
     `d F_e(x) / d e = Cov(1{theta <= x}, u)` [EQ-MEAS-FUS-150];
   - `power_scaling_quantile_sensitivity`: the directions `u = log p` and
     `u = log L` of the existing module;
   - `perturbed_quantile`: the quantile after an exact reweighting by a
     density ratio (the finite counterpart);
   - `quantile_bandwidth`: the default kernel bandwidth.
2. **Density.** `f(q_p)` is a Gaussian kernel estimate with the bandwidth
   `0.9 min(s, IQR / 1.34) n_eff^(-1/5)`; this is Silverman's rule of thumb,
   classical and not read, and a `bandwidth` argument overrides it
   [EQ-MEAS-FUS-151]. The rule is made for a whole density, not for a tail
   quantile.
3. **Standard error.** A delta-method approximation derived here: the
   influence function of `-C / f` includes the covariance at a fixed `q`, the
   kernel density at a fixed `q` and the sample quantile that moves both
   (with a Nadaraya-Watson regression of `u` on the draw for the term in `C`)
   [EQ-MEAS-FUS-151]. It is stated as an approximation: it assumes
   independent draws, ignores the kernel bias, and its calibration is
   measured by simulation, not proved.
4. **Autocorrelated draws are not covered**; thin the chain first, as the
   existing module says.
5. The module is named `posterior_quantile_sensitivity` and not
   `quantile_sensitivity` so that the package attribute of the function
   `quantile_sensitivity` does not hide a submodule of the same name.

## Consequences

- The sentence "Not provided: sensitivity of quantiles" in
  `measurement.posterior_sensitivity` is now out of date; the module is not
  edited here.
- The kernel bias of the density at a tail quantile is not part of the
  standard error: the 0.9 quantile estimates in the calibration run carry a
  bias of 0.0011, about 9% of one standard error of a single run. A tail
  quantile of a heavy-tailed posterior needs a larger sample or a chosen
  bandwidth.
- The quantile is resolved only to the spacing of the draws, so quadrature
  nodes (with weights `h_i pi_i`) give a coarse quantile and a standard error
  that is not statistical.
- Vector parameters, contamination directions with a worked closed form and
  autocorrelated draws remain open.

## Verification evidence

`tests/test_measurement_quantile_sensitivity.py`, no roadmap fixture: closed
forms recomputed in the test, central differences of closed-form quantiles
(step 1e-5) and seeded draws (15000 per case):

- normal model (prior `N(0, 2^2)`, six readings of noise 1.5, mean 1.2):
  prior-power quantile derivatives -0.05979, -0.09524, -0.12519 at 0.1, 0.5,
  0.9 against -0.06188, -0.09404, -0.12620 (closed form
  `power_scaled_normal_posterior`: `dmean + dsd z_p`, equal to central
  differences at relative 1e-7); likelihood-power derivatives 0.43508,
  0.09441, -0.26066 against 0.43708, 0.09404, -0.24900; every difference
  within 4 standard errors (largest standardized error 1.18);
- symmetric case (data mean at the prior mean): median derivative -0.00041
  (standard error 0.00044) and -0.00442 (0.00472) against 0, the 0.9 quantile
  within 4 standard errors of the exact -0.03216;
- exponential tilt `u = theta`: every quantile moves by the posterior
  variance 0.342857 (0.34649, 0.34061, 0.34485);
- importance-weighted draws of the `a = 1.5` posterior: derivatives within
  4 standard errors of the closed form at that power;
- gamma posterior against central differences of exact gamma quantiles:
  prior power -0.19681, -0.56593, -1.11707 against -0.19797, -0.53447,
  -1.08712, likelihood power 0.43564, 0.21415, -0.36177 against 0.42268,
  0.19755, -0.34992 (largest standardized error 2.39); finite reweighting to
  `a = 1.5`, `c = 0.7` against exact quantiles within 4 Monte Carlo
  standard errors of the sample quantile (largest 2.0);
- calibration of the standard error, 200 replications of 1500 draws:
  coverage of the 1.96 interval 0.94, mean standard error over the spread of
  the estimates 0.977 (asserted in 0.90 to 0.98 and 0.94 to 1.04);
- refusals: `p` of 0, 1, below 0, above 1, NaN, infinite; negative, NaN,
  infinite, zero-sum and wrong-length weights; fewer than 20 draws, NaN
  draws or directions, constant draws, non-positive and NaN bandwidths, a
  bandwidth whose kernel overflows, negative reweighting factors.
