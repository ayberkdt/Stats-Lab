# ADR-0263: Ellipsoidal conformity regions in three or more components and the value of a retest

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`engineering.risk.regions.bivariate` (ADR-0248) gives the probability that a bivariate
normal true value lies in an ellipse or a polygon, with the specific and
global risks of such regions. A measurand in three or more components, for
example a position, an orientation error or a vector of coefficients, has an
ellipsoidal tolerance region as the natural generalisation, and the plane
code does not extend to it. Separately, `engineering.risk.conformity.two_sided`
(ADR-0203) values a retest for a two-sided interval with a bivariate normal
closed form; an interval open at one end, an informative prior with unequal
noise levels and the region of first readings in terms of the reading were
not covered by one routine.

## Decision

1. **New module `engineering.risk.regions.ellipsoid` (layer 6)**, standard library
   only, reusing `stats.multivariate.gaussian_ball_probability` (the Ruben series
   with a bounded truncation error, [EQ-MVN-BALL-001]):
   - `Ellipsoid` (centre, shape matrix, level; `ball` and `contains`) and
     `ellipsoid_probability`, the probability that `X ~ N(m, S)` in `R^k`
     lies in it, by the map `u = L'(x - c)` with `M = L L'` that turns the
     ellipsoid into a ball [EQ-MEAS-CONF-060];
   - `ellipsoid_specific_risk`, the posterior of the true value for a flat
     or normal prior and the specific consumer's and producer's risks of a
     reading [EQ-MEAS-CONF-061].
2. **New module `engineering.risk.conformity.retest` (layer 6)**:
   - `RetestProblem` and `retest_costs`, the expected cost of deciding now
     against one more reading with the decision taken on the posterior after
     both (the mean of the two readings for a flat prior and equal noise),
     one integral over the predictive law of the second reading
     [EQ-MEAS-CONF-062];
   - `retest_region` and `retest_value`, the first readings where the
     second reading pays and the expected costs of one, two and optional
     readings under a normal prior [EQ-MEAS-CONF-063].
3. **Failure is visible.** The ellipsoid series reports its truncation bound
   and `converged`; a region very far from the law, in units of the standard
   deviation, exhausts the term limit and returns a bound near one instead of
   a silent zero. The retest region scan can miss an interval narrower than
   its grid spacing, which the docstring states.
4. **Global risks of an ellipsoidal acceptance region are not provided**: the
   joint probability of acceptance and conformance is a `k`-dimensional
   integral that is not evaluated here.

## Consequences

- The plane results of ADR-0248 and the new ones agree at `k = 2`; the
  series is the more general route but costs more terms than the one-
  dimensional integral for an elongated law, so the plane code stays the
  recommended one for two components.
- `engineering.risk.conformity.retest` repeats for a two-sided interval what
  `engineering.risk.conformity.two_sided.two_sided_retest_value` already computes in
  closed form; the closed form remains the faster and the exact reference,
  and the new routine is the one that also handles an open end.
- Not started: global risks and a guard band for an ellipsoidal acceptance
  region, polyhedral and non-convex regions in three or more components, a
  retest value for a shaped region in two or more components, and a retest
  that chooses among several second instruments or a repeated number of
  readings.

## Verification evidence

`tests/test_risk_conformity_ellipsoid_retest.py` (24 tests, about 20 s):

- FX-14-SPECIFIC-RISK: an interval `[500, 600]` as a one-dimensional
  ellipsoid gives 0.15865525393 against the stored 0.1586552539 (within half
  a unit).
- FX-14-JCGM106: the container example as `[490, 590]` gives 0.98900955
  against 0.98901 (half a unit 5e-6); the oil and zener examples give
  decision costs 1 - 0.66262979 and 1 - 0.91924334 against the printed 0.66263
  and 0.91924, both accepted.
- Ellipsoid at `k = 2` against `engineering.risk.region_probability` for three tilted
  ellipses with correlated laws: largest difference 1.3e-13 (limit 1e-10).
- A centred sphere with an isotropic law at `k = 3` to `6` against the
  chi-square closed forms: 8.3e-17, and against `ChiSquare`: 0.
- A shifted sphere against the Poisson mixture: 2.0e-13.
- General tilted ellipsoids and correlated laws at `k = 3` to `6` against a
  one-dimensional integral with the section ellipsoid of one dimension less:
  0.66106326, 0.51471616, 0.39083115, 0.27995840 with differences 5.8e-14,
  4.6e-15, 7.0e-15, 2.9e-15, 23 to 35 terms and bounds 2e-13 to 4e-13.
- 40,000 seeded draws at `k = 3` and `k = 5`: 0.5 and -0.2 standard errors.
- Specific risks: the posterior equals the conditional law (1e-12); 1,500
  seeded draws give a standardised mean of 0.8 for the identity
  `E[1(y in A) (1(q in T) - P(q in T | y))] = 0`.
- Retest: the gain equals `two_sided_retest_gain` within 1.9e-15; the cost
  after the retest equals a nested numerical integral within 2.2e-15 for four
  problems (open upper, open lower and two-sided limits, flat and normal
  priors); 100,000 seeded trials at 0.12, 0.31 and 0.53 of the four-standard-
  error limit.
- Retest value for the two-sided problem against
  `engineering.risk.two_sided_retest_value`: one reading 0.4730238379, optional 0.2854376599,
  value of the option 0.1875861780, probability 0.92340, region (7.9288,
  11.8934), all within 1.3e-14; policy simulation of 80,000 trials within 0.02
  to 0.35 of four standard errors; for a lower limit the retest pays only for
  first readings in (8.0986, 8.8976) and always reading twice is worse than
  once (value -0.03288).
