# ADR-0216: Hunter-Schmidt and empirical-Bayes heterogeneity estimators and a profile-likelihood interval of tau squared

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.comparison.meta_heterogeneity` (ADR-0209) holds the Hedges,
DerSimonian-Laird, Sidik-Jonkman, Paule-Mandel, ML and REML estimators of the
between-study variance `tau^2`, the Q-profile interval and permutation tests.
The metafor paper (Viechtbauer 2010, Section 2.4) also lists the
Hunter-Schmidt and the empirical-Bayes estimators, and the likelihood
estimators have no likelihood-based interval in the library. Work package 13
named these as not started.

## Decision

1. **New module `measurement.comparison.meta_heterogeneity_eb` (layer 5)**, standard
   library only; `measurement.comparison.meta_heterogeneity` is imported and not
   changed:
   - `tau2_hs_eb`, `HsEbEstimate`: the Hunter-Schmidt estimator
     `(Q - k) / S1` (`HS`), its `k`-corrected form `(k Q / (k - 1) - k) / S1`
     (`HSk`) and the empirical-Bayes estimator (`EB`), the fixed point of the
     scoring step `t <- t + (k Q(t) / (k - 1) - k) / sum w(t)` with the
     step halved at the boundary, with the standard errors of the R source
     [EQ-MEAS-INT-040]. The formulas are those of `rma.uni.R` of metafor
     5.2-1 (lines 1467-1485, 1787-1830, 1922-1944) specialised to `p = 1`,
     written here and not copied. The default convergence threshold is
     `1e-12` instead of the source's `1e-5`.
   - `tau2_profile_likelihood_interval`, `ProfileLikelihoodInterval`: the set
     `{t >= 0 : 2 (l(t_hat) - l(t)) <= chi^2_(level; 1)}` under ML or REML,
     derived here; a lower limit of zero when the boundary belongs to the
     set, and every piece reported when the profile is not unimodal
     [EQ-MEAS-INT-041].
2. **EB is the Paule-Mandel root.** The estimating equation of EB,
   `k Q(t) / (k - 1) = k`, is `Q(t) = k - 1`; the iteration is another route
   to the same root and is documented as such, not presented as a new
   estimator.
3. **The cut is the full chi-square(1) quantile.** At `tau^2 = 0` the
   likelihood-ratio statistic is a mixture with a point mass at zero, so the
   interval is conservative for a true value of zero; no boundary-corrected
   cut is offered.

## Consequences

- The source paper prints no value for HS, HSk, EB or a profile interval, so
  no printed number is reproduced; every result is checked by an independent
  route (dense matrices, an own bisection, closed forms, exact moments by
  trace identities, a dense grid, seeded simulation).
- The estimators have an intercept only; moderators, multilevel and
  multivariate meta-analysis stay open.
- The profile interval inherits the small-sample behaviour of the
  likelihood-ratio test: ML covers less than nominal at 13 studies.

## Verification evidence

`tests/test_measurement_meta_heterogeneity_ext.py`, no roadmap fixture:

- HS, HSk and EB on the 13 BCG trials: HS 0.228363 (SE 0.127905), HSk
  0.249170 (SE 0.150709), EB 0.318068 (SE 0.173663, 7 steps). HS and HSk equal
  the dense-matrix form `y'Py` (1e-12) and the trace standard error
  (1e-12); EB equals an own bisection of `k Q(t) / (k - 1) = k` on a dense
  `P` (1e-10), the Paule-Mandel estimate (1e-10) and the long form of the
  source's standard error (1e-12); equal variances give `(k - 1) s^2 / k - v`
  and `s^2 - v` (1e-13, 1e-11); the exact mean of HS and HSk and the exact
  variance of HS agree with 4000 seeded draws within 3.5 and 4 standard
  errors; the zero boundary, truncation, the source's threshold `1e-5`
  (within 1e-4) and the refusal of a run that does not converge.
- Profile interval on BCG: REML 0.115266 to 0.964695 around 0.313243, ML
  0.105077 to 0.833912 around 0.280028; the log-likelihood drop at each limit
  equals 3.841459 (1e-8), a 20001-point grid gives the same hull to one
  step, the closed-form profile for equal variances matches an own bisection
  (1e-8), the boundary rule agrees with `tau2_boundary_lr` on 60 seeded
  datasets under both likelihoods, and seeded coverage at `tau^2 = 0.3` (700
  replications) is REML 0.9500 (MCSE 0.0082) and ML 0.9271 (MCSE 0.0098), at
  `tau^2 = 0` (400 replications) REML 0.9875 (0.0056) and ML 0.9925 (0.0043).

References: [REF-METAFOR-SOURCE-5-2-1], [REF-VIECHTBAUER-2010].
