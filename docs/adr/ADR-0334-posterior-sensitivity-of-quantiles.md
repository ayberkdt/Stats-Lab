# ADR-0334: Posterior sensitivity of quantiles

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.inference.posterior_sensitivity` gives the first-order derivative of the
posterior mean and covariance along a perturbation direction (power scaling of
the prior or the likelihood, epsilon contamination) from weighted draws, and
said that the sensitivity of quantiles was not provided. A posterior quantile
is not a smooth function of moments: it is the root of a distribution
function, so its derivative needs the posterior density at the quantile.

## Decision

1. **New module `measurement.inference.posterior_quantile_sensitivity` (layer 5)**,
   standard library only, for a scalar parameter represented by at least 20
   weighted draws:
   - `weighted_quantile`: the smallest draw whose cumulative normalized weight
     reaches `p`, with a compensated cumulative sum compared up to a relative
     allowance of 8 machine epsilons, so that `p = k / n` of `n` equal weights
     returns the `k`-th ordered draw; `p` outside `(0, 1)` or NaN, negative,
     NaN, infinite or wrong-length weights and a zero total weight are
     refused;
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
   [EQ-MEAS-FUS-151]. The rule is made for a whole density and is not tuned
   to a quantile; its relative bias at the quantile is of second order in
   the bandwidth.
3. **Standard error.** A delta-method approximation derived here: the
   influence function of `-C / f` includes the covariance at a fixed `q`, the
   kernel density at a fixed `q` and the sample quantile that moves both
   (with a Nadaraya-Watson regression of `u` on the draw for the term in `C`)
   [EQ-MEAS-FUS-151]. It is stated as an approximation: it assumes
   independent draws, ignores the kernel bias, and its calibration is
   measured by simulation, not proved. The code is also compared with a
   second implementation that differentiates smoothed functions numerically.
   The interval `estimate +- 1.96 se` **under-covers**: 0.9285 (Monte Carlo
   standard error 0.0058, 3.7 standard errors below 0.95) with 1500 plain
   draws, 0.933 (0.0056) with 1000, 0.9315 (0.0056) with importance weights
   of effective size 0.72 n and 800 draws. With 1500 plain draws removing the
   bias raises the coverage only to 0.9405 and using the true spread instead
   of the estimated error to 0.9425, so about half the shortfall is the bias
   and the rest is the run-to-run variation of the estimated error
   (coefficient of variation 0.14); with weights the bias is the main part
   (0.9485 after centring).
4. **Autocorrelated draws are not covered**; thin the chain first, as the
   existing module says.
5. The module is named `posterior_quantile_sensitivity` and not
   `quantile_sensitivity` so that the package attribute of the function
   `quantile_sensitivity` does not hide a submodule of the same name.
6. **Inputs.** Draws and directions of magnitude above `1e150` are refused;
   weights are rescaled by their maximum; the kernel is zero beyond 38
   bandwidths; a bandwidth or input that makes a sum overflow raises
   `ValueError`, never `OverflowError` or `ZeroDivisionError`.

## Consequences

- The sentence "Not provided: sensitivity of quantiles" in
  `measurement.inference.posterior_sensitivity` is now out of date; the module is not
  edited here.
- The kernel bias of the density at the quantile is not part of the
  standard error. For a normal posterior the second-order formula is
  `(h^2 / 2)(z^2 - 1) / sd^2` in relative terms: +1.40% at the 0.9 quantile
  and -2.17% at the median for 1500 draws, +0.71% and -1.11% for 8000. The
  exact smoothed-normal values at the rule's bandwidth are +1.30% and
  -2.10% for 1500 draws, +0.69% and -1.09% for 8000, +0.10% and -0.16% for a
  million. It falls like `n^(-2/5)` and is large only far in the tails. In the
  calibration run of 2000 replications of 1500 draws the mean estimate of
  the 0.9 quantile derivative lies 0.00177 (Monte Carlo standard error
  0.00026) above the exact -0.126201, which is 15% of one standard error of a
  single run and is what a +1.3% density bias gives (0.0016).
- The quantile is resolved only to the spacing of the draws, so quadrature
  nodes (with weights `h_i pi_i`) give a coarse quantile and a standard error
  that is not statistical.
- The calibration tests have a modest power and a limited meaning. The
  ratio of mean standard error to spread is asserted within four Monte
  Carlo standard errors of 1 (0.03 to 0.04 with 500 and 300 replications), so
  a standard error 15% too small fails; the coverage is asserted within four
  of the values of a 2000-replication reference run of this module (0.933
  and 0.9315), which makes that assertion a regression guard against changes
  of the code, not a check of the nominal level (the interval under-covers,
  see Decision 3). The terms of the influence function are pinned by the
  second implementation in `ReferenceTests`, not by the simulation.
- Vector parameters, contamination directions with a worked closed form and
  autocorrelated draws remain open.

## Verification evidence

`tests/test_measurement_quantile_sensitivity.py`, no roadmap fixture: closed
forms recomputed in the test, central differences of closed-form quantiles
(step 1e-5), an independent recomputation of the derivative and its error
(smoothed functions differentiated numerically, relative 1e-6), and seeded
draws (15000 per case):

- normal model (prior `N(0, 2^2)`, six readings of noise 1.5, mean 1.2):
  prior-power quantile derivatives -0.05979, -0.09523, -0.12522 at 0.1, 0.5,
  0.9 against -0.06188, -0.09404, -0.12620 (closed form
  `power_scaled_normal_posterior`: `dmean + dsd z_p`, equal to central
  differences at relative 1e-7); likelihood-power derivatives 0.43508,
  0.09445, -0.26067 against 0.43708, 0.09404, -0.24900; every difference
  within 4 standard errors (largest standardized error 1.18);
- symmetric case (data mean at the prior mean): median derivative -0.00041
  (standard error 0.00044) and -0.00438 (0.00472) against 0, the 0.9 quantile
  within 4 standard errors of the exact -0.03216;
- exponential tilt `u = theta`: every quantile moves by the posterior
  variance 0.342857 (0.34649, 0.34061, 0.34488);
- importance-weighted draws of the `a = 1.5` posterior: derivatives within
  4 standard errors of the closed form at that power;
- importance weights from a normal 1.8 times wider (effective sample size
  0.724 n): prior-power derivatives -0.06077, -0.09454, -0.11841 and
  likelihood-power 0.42928, 0.09653, -0.23181 within 4 standard errors of
  the closed forms (largest standardized error 2.33);
- gamma posterior against central differences of exact gamma quantiles:
  prior power -0.19680, -0.56589, -1.11625 against -0.19797, -0.53447,
  -1.08712, likelihood power 0.43564, 0.21421, -0.36135 against 0.42268,
  0.19755, -0.34992 (largest standardized error 2.39); finite reweighting to
  `a = 1.5`, `c = 0.7` against exact quantiles within 4 Monte Carlo
  standard errors of the sample quantile (largest 2.0); at `a = 1.05` the
  first-order error of the exact derivative (0.00105) equals the
  second-order term (0.00107), and the estimated derivative is within 4
  standard errors times the step of the second-order prediction;
- exact edges: `p = k / n` returns the `k`-th draw for `n = 100` and for
  15000 draws, and for the pairs (15, 22), (13, 23), (31, 39), (1, 49)
  where `fl(fl(k / n) n) < k` and (7, 25), (14, 25), (15, 29), (29, 35) where
  it is above `k`; 32 ulps above the level the next draw is returned; weights
  1 and then 100000 of 1e-16 reach the level to within 20 draws of the exact
  cumulative sum (a plain running sum would stay at 1); the indicator is inclusive (a 40-draw sample with the
  distribution-function derivative recomputed by hand); the weighted
  bandwidth uses the effective sample size (recomputed in the test);
- calibration of the standard error (500 replications of 1000 plain draws,
  300 replications of 800 weighted draws): the ratio within four Monte Carlo
  standard errors of 1, the coverage within four of the 2000-replication
  reference values of this code (0.933 and 0.9315, standard error 0.006),
  a regression guard (the measured coverage of 0.9285 to 0.933 is below the
  nominal 0.95);
- refusals: `p` of 0, 1, below 0, above 1, NaN, infinite; negative, NaN,
  infinite, zero-sum and wrong-length weights; fewer than 20 draws, NaN or
  oversized draws or directions, constant draws, non-positive and NaN
  bandwidths, bandwidths of 1e-310, 1e200 and 1e300, draws or directions of
  1e300, negative reweighting factors.
