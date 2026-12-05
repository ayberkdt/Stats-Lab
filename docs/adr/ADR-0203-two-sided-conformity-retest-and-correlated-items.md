# ADR-0203: Two-sided conformity, an optional retest and items with correlated errors

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`engineering.risk.conformity.scalar` holds the conformance probability, the decision with an
inconclusive region, the global consumer's and producer's risks of a normal
process, and the relative-noise risks of GUM-5. Work package 14 of the
measurement roadmap still lacked a reproduction of the printed JCGM 106
examples beyond the stored risks, global risks for a prior that is not
normal, a value of a retest for a two-sided specification, and a conformity
decision for two items whose measurement errors are correlated.

## Decision

1. **New module `engineering.risk.conformity.two_sided` (layer 6)**, standard library
   only, built on `engineering.risk.conformity.scalar` and `engineering.reliability.bivariate_normal_cdf`:
   - `measurement_capability_index`, `capability_conformance_probability`,
     `central_fraction_for_conformance`: expressions (12) to (14) of JCGM 106
     [EQ-MEAS-CONF-010];
   - `inspection_outcomes`: the four joint outcomes and the two conditional
     shares of an inspection with a binary rule [EQ-MEAS-CONF-011];
   - `global_risks_for_prior_density` and
     `acceptance_upper_for_consumer_risk`: expressions (23) and (24) for any
     prior density and the acceptance limit for a target consumer's risk
     [EQ-MEAS-CONF-012];
   - `two_sided_decision`, `two_sided_retest_gain`, `two_sided_retest_value`:
     the Bayes decision and the optional second reading for a tolerance
     interval, with the set of first readings where buying pays
     [EQ-MEAS-CONF-013], derived here;
   - `PairModel`, `pair_posterior`, `pair_conformance_probabilities`,
     `pair_global_risks`: Gaussian posterior of two true values, joint
     conformance by the bivariate normal distribution, and lot risks for an
     acceptance rectangle [EQ-MEAS-CONF-014], derived here.
2. **The expected loss after a retest is exact.** The accepted posterior
   means form one centred interval; the expectation of the terminal loss
   over the new posterior mean is a difference of bivariate normal
   distribution functions with correlation `tau / s`. Only the outer
   expectation over the first reading uses quadrature, split at the
   boundaries.
3. **The retest region is reported.** The first posterior means where the
   retest pays are returned as intervals, found on a grid and refined by
   Brent's method; a region narrower than the grid spacing can be missed, and
   the grid size is a parameter.
4. **Printed conventions are kept and flagged.** The producer's risk of
   expression (24) counts only rejection above the acceptance limit; the
   library function with the stated interval also rejects negative measured
   values, and both are available.

## Consequences

- The retest of a one-sided or vector specification, correlated errors of
  more than two items, a non-normal error or prior for the pair, and
  sequential stopping remain open in work package 14.
- The pair model takes the covariances as known; a shared offset whose size
  is itself uncertain is covered by the effective noise of
  `engineering.risk.conformity.scalar.effective_noise_variance` for one item, not here.
- The tensor rule of `pair_global_risks` needs a finite acceptance
  rectangle; its order is a parameter and agreed to 1e-12 between orders 48
  and 96 in the tests.

## Verification evidence

`tests/test_risk_conformity_two_sided.py`, with fixture IDs in the test
names where a stored or printed value exists:

- FX-14-JCGM106: expression (14) equals expression (11) at 1e-13; with
  `C_m = 1` the 95 % band is `[0.449, 0.551]`, printed 0.45 and 0.55; the
  resistor outcomes per 100 items are 83.54, 6.90, 0.99 and 8.57 (printed 83,
  7, 1 and 9; the printed 83, 84 and 16 subtract rounded entries); 98.8 % of
  accepted and 44.6 % of rejected items conform (printed 99 % and 44 %);
  `C_m = 2` gives `R_C` 0.098 % and `R_P` 1.47 % (printed 0.1 % and 1.5 %),
  `C_m = 10` gives 0.0408 % and 0.0717 % (printed 0.04 % and 0.07 %); the
  gamma(4, 4) prior mass above 2 is 0.042380 (stored 0.04238); the
  acceptance limit for `R_C` = 0.1 % is 1.67183 (`r` = 0.65634, stored
  0.6563 and 1.672) and the printed `R_P` is 0.075488 (stored 0.07549).
- FX-14-GLOBAL-RISK: the four outcomes reproduce 0.008006084834,
  0.01485088421 and the conditional risk 0.008448312275.
- Retest: the closed-form expected loss against direct quadrature to 3e-6 at
  seven first readings; two retest intervals symmetric about the centre
  bracketing the first-stage accept limits, with zero gain at their ends;
  zero cost gives the preposterior value, a prohibitive cost gives no
  retest; a seeded simulation of 120 000 items agrees with both expected
  costs within four standard errors.
- Pair: the posterior equals a normalised two-dimensional grid to 1e-9; the
  joint conformance probability equals a Simpson tensor sum to 1e-8; with no
  correlation the lot risks equal the single-item results squared to 1e-11;
  a seeded simulation of 250 000 correlated lots agrees within four standard
  errors; the acceptance probability of one item is the same for any error
  correlation.
