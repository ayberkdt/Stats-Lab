# ADR-0304: A retest rule for elliptical and polygonal regions and stopping for a reading with a Student-t or Laplace error

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`engineering.risk.regions.bivariate` gives the risks of a single reading of a bivariate
measurand with an elliptical or polygonal acceptance region, and
`engineering.risk.conformity.retest` values a retest only for a scalar interval.
`engineering.risk.conformity.nonnormal` has the Student-t error for one reading and a
one-step look-ahead, and `engineering.risk.conformity.stopping` has cost-based stopping
rules for a finite problem, an unknown noise variance and a skew-normal error.
A retest rule for a shaped region and a stopping rule for a scalar reading
whose error is Student-t or Laplace were listed as not started.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests.

## Decision

1. **New module `engineering.risk.regions.retest_stopping` (package `engineering.risk`)**,
   standard library only, reusing the region probabilities and the nested rule
   of `engineering.risk.regions.bivariate`; it changes no existing module except the
   exports of `uncertis.engineering.risk`.
2. **Retest rule for a region** [EQ-MEAS-CONF-090], [EQ-MEAS-CONF-091]:
   `region_retest_risks` with a shrunk and an enlarged copy of the acceptance
   region; an item is accepted at once inside the shrunk copy, rejected
   outside the enlarged one and otherwise measured again and decided on the
   mean in the nominal region. The risks use the independence of the mean
   reading and half the difference of the two readings, so the integration is
   over the mean reading only; `simulate_region_retest` is the seeded check.
3. **Stopping rule for a Student-t or Laplace error** [EQ-MEAS-CONF-092],
   [EQ-MEAS-CONF-093]: `stopping_rule_risks` (accept, reject, distribution of
   the number of readings, both risks), `stopping_operating_characteristic`
   (at a fixed true value) and `simulate_stopping_rule`. The state is the
   unnormalised posterior on a grid of the true value cut at the tolerance
   limits, and the next reading is integrated in the angle
   `y = c + s tan(theta)`. The rule is a bound on the posterior probability of
   conformity, not a cost-based rule.
4. **Normal limit.** With the standard deviation fixed the Student-t law tends
   to the normal law as the degrees of freedom grow, and every result of the
   rule tends to that of the same rule with `normal_reading_error`. This is the
   limit stated and tested; the rule is not equal to the cost-based rules of
   `engineering.risk.conformity.stopping`, which stop on expected loss, so no equality with
   them is claimed.

## Consequences

- The stopping indicator is integrated by a composite rule, so the results are
  first-order accurate in the node spacing: with one Student-t reading and 24
  panels the acceptance probability is 0.37241 against 0.37758 by the
  existing code, and the default rule (36 nodes per reading) is accurate to
  about 1e-2 to 3e-2. The cost grows like `(nodes)^K`; `K <= 5`.
- The retest risks cost a few seconds per call for an ellipse, since the inner
  integral is a region probability at every node; the cost of the stopping
  rule for `K = 3` is under a second.
- Equal error covariance in the two readings and a normal prior are needed for
  the decomposition of the mean reading; unequal covariances, a retest of only
  one coordinate and non-convex regions are not covered.
- Not covered: a skewed error with the stopping rule, several items, a
  continuous reading with a cost-based stopping rule under a heavy-tailed
  error, a scale mixture or rectangular error in the stopping rule, and
  adaptive placement of the integration nodes at the decision boundaries.

## Verification evidence

`tests/test_risk_conformity_retest_stopping.py` (no roadmap fixture):

- An empty doubt zone gives the risks of `region_global_risks` to 1e-12; a doubt
  zone of relative width 1e-6 changes them by under 1e-5.
- The first-step probabilities equal region probabilities to 1e-12 and the
  identities consumer `= P(accept) - P(accept and conform)` and producer
  `= P(conform) - P(accept and conform)` hold to 1e-12.
- For two circles with scales 0.8 and 1.3 the probability of accepting after a
  retest is 0.181961 against 0.181938 from a polar integral that conditions on
  the first reading (difference 2.3e-5).
- A seeded simulation of 12,000 items for an ellipse and a triangle agrees
  with consumer's and producer's risks, acceptance and expected readings
  within four standard errors.
- One Student-t reading (5 degrees of freedom, prior and error sd 1, limits
  -1 and 1.5, bound 0.9): acceptance 0.37241, consumer's risk 0.025340,
  producer's 0.42747 against 0.37758, 0.025857, 0.42281 from
  `engineering.risk.global_risks_nonnormal` with the accepted readings found by bisection.
- Two normal readings with bounds 0.9 and 0.1: acceptance 0.85732 against
  0.85774, expected readings 1.70863 against 1.70784, consumer's risk 0.12401
  against 0.12423 from a recursion on the posterior mean.
- Student-t errors with 5 degrees of freedom and Laplace errors, three
  readings: `P(accept) + P(reject)` is 0.99997 and 1.00119; seeded simulations
  agree within four standard errors; the prior average of the operating
  characteristic equals the acceptance and the expected readings within 1e-2
  and 2e-2.
- Normal limit (two readings, 72 nodes): the largest gap of three results to
  the normal-error rule is 4.9e-2, 2.0e-2, 5.5e-6 and 5.7e-8 at 8, 80, 8000
  and 800000 degrees of freedom.
