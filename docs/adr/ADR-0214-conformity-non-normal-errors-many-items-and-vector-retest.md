# ADR-0214: Conformity with non-normal errors, many correlated items, a vector retest and a stopping rule

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`engineering.risk.conformity.scalar` and `engineering.risk.conformity.two_sided` give specific and global
risks for a normal measurement error, an optional retest of a scalar
two-sided specification and the joint conformance of two items with
correlated errors. Work package 14 of the measurement roadmap still lacked
risks for an error that is not normal (Student-t, rectangular, a scale
mixture), the probability that more than two correlated items all conform, a
retest value for a vector specification, and a sequential stopping rule.

## Decision

1. **New module `engineering.risk.conformity.nonnormal` (layer 6)**, standard library
   only, built on `engineering.risk.conformity.two_sided`, `stats.distributions.StudentT`,
   `numerics.integrate`, `numerics.optimize.brent_root` and
   `engineering.reliability.bivariate_normal_cdf`; `engineering.risk.conformity.two_sided` is not
   edited:
   - `MeasurementErrorLaw` with `normal_error`, `student_t_error`,
     `uniform_error` and `scale_mixture_error`; every law is fixed by its
     standard deviation `u` (a Student-t law needs `nu > 2`)
     [EQ-MEAS-CONF-020];
   - `specific_risks_nonnormal`: the posterior conformance probability, the
     specific consumer's and producer's risks and the density of the reading
     for a normal prior [EQ-MEAS-CONF-020];
   - `global_risks_nonnormal`: the joint consumer's and producer's risks of an
     acceptance interval, returned as the existing `GlobalConformityRisks`
     [EQ-MEAS-CONF-021];
   - `items_posterior`, `all_conform_probability`,
     `equicorrelated_all_conform_probability`,
     `simulate_all_conform_probability`: the posterior of `k` items and the
     probability that all conform [EQ-MEAS-CONF-022];
   - `VectorSpec`, `vector_decision`, `vector_best_retest`,
     `vector_retest_gain`, `vector_retest_value`: the optional second reading
     of the components of a box specification [EQ-MEAS-CONF-023];
   - `lookahead_decision`, `sequential_conformity_plan`: the one-step
     look-ahead rule and exhaustive backward induction on a grid
     [EQ-MEAS-CONF-024].
   Everything except the normal-error specific case is derived here.
2. **One-dimensional integrals are split where the integrand is not smooth.**
   The integrals of the specific and global risks are cut at the peak of the
   likelihood, at `y - e_max` and `y + e_max` for a rectangular error and at
   the acceptance limits shifted by the same amounts, so the adaptive rule
   never straddles a kink. A normal error reproduces
   `global_conformity_risks` to 1e-15 relative.
3. **The probability that all items conform is one-dimensional for an
   exchangeable correlation.** With a common correlation `rho >= 0` the items
   are independent given one common factor, so the probability is a single
   integral whatever `k` is. Any other correlation uses a seeded simulation
   and reports its standard error. A negative exchangeable correlation uses
   the simulation too; `all_conform_probability` chooses by inspecting the
   posterior correlation.
4. **The vector retest is exact in the last component and nested for two.**
   For independent components and a box, accepting is exactly an interval of
   the new posterior mean of the component read again, given the product
   `P_o` of the others' conformance probabilities, so the expected loss is a
   difference of bivariate normal probabilities (as in ADR-0203 with `P_o`
   as a factor). Two components read together add one nested Gauss-Legendre
   integral split at the point where the second reading stops mattering.
   More than two together are not offered. The retest set is chosen per
   state among all subsets of at most two components by the exact expected
   loss; the expectation over the first readings is a tensor rule with
   `order` nodes on each of six panels per component.
5. **The first-stage average has kinks and converges algebraically.** The
   expected cost with one reading of each component is exact in the last
   component and quadrature in the others; the option value is the integral
   of the gain. Both are reported with their convergence in the tests, and
   the retest probabilities (integrals of an indicator) are the least
   accurate outputs.
6. **Look-ahead is compared with backward induction on one grid chain.** The
   next posterior mean is moved onto a uniform grid with exact cell
   probabilities, the end cells taking the tails, so the problem is a finite
   Markov chain; the optimal cost `V`, the look-ahead cost `W` and the expected
   numbers of readings are exact for that chain and `V <= W` holds exactly.

## Consequences

- The vector retest requires independent components and a box tolerance; a
  correlated vector, a non-box region, and reading three or more components
  together are open. The tensor rule is practical up to three components.
- The non-normal error laws are symmetric with a stated standard deviation
  and the prior is normal; a skewed error, a non-normal prior combined with a
  non-normal error, and a lot-level risk of `k` items with correlated errors
  are open. `pair_global_risks` remains the lot-level result for two items.
- The look-ahead rule is a heuristic with a computable regret; no claim of
  optimality or of a bound on its regret is made.
- Sequential stopping with an unknown noise variance, and the requirement
  report of work package 14, are not started.

## Verification evidence

`tests/test_risk_conformity_nonnormal.py` (43 tests), with fixture IDs in the
test names where a stored value exists:

- FX-14-SPECIFIC-RISK: reading 505, `u = 5`, limit 500, prior mean 505 and
  sd 1e6 give a nonconformity probability of 0.15865525392843 (stored
  0.1586552539, difference 2.8e-11, half unit 5e-11).
- FX-14-GLOBAL-RISK with a normal error: consumer risk 0.008006084834450
  (stored 0.008006084834), producer risk 0.014850884211255 (0.01485088421),
  conditional consumer risk 0.00844831227504 (0.008448312275); with the
  acceptance interval `[8.5, 11.5]` 0.000194614774699 (0.0001946147747) and
  0.100304446275 (0.1003044463). All within half a unit of the last stored
  digit and equal to `global_conformity_risks` at 1e-12 relative.
- Error laws: each density has mass one and variance `u^2` by Simpson sums
  (mass and variance to 1e-9 and 1e-10 for the rectangular law, mass to 1e-4 and variance to 1e-5 for the heavy-tailed t(5)); the
  distribution function equals the integral of the density to 1e-8.
- Specific risks, reading 505, prior `N(500, 20^2)`, `u = 5`, tolerance
  `[500, 530]`: normal error 0.83401; Student-t with 4 degrees of freedom
  0.88140; rectangular 0.77681; mixture (weights 0.8 and 0.2, relative sds 1
  and 3) 0.89604. The rectangular error equals the truncated normal and the
  mixture equals the evidence-weighted mixture of conjugate posteriors, both
  at 1e-9 or better; the Student-t error equals a Simpson ratio at 1e-8. The
  total-probability identity `int p(y) P(q in T | y) dy = P(q in T)` holds to
  1e-5 for the t and the rectangular error, with the reading range cut at 7.5
  standard deviations.
- Large degrees of freedom: the specific conformance probability differs
  from the normal one by 4.4e-4, 4.4e-5 and 4.4e-6 at `nu` = 300, 3000 and
  30000; the global risks differ by 7.74e-7 (consumer) and 7.22e-7
  (producer) at `nu` = 3000 and by 7.73e-8 and 7.21e-8 at 30000, a ratio of
  10 for a factor 10 in `nu`. At the stated tolerance `nu = 30000` the global
  risks are within 1e-7 of the normal ones (relative 1e-5).
- Global risks with `u = 0.25`, process `N(10, 1)`, tolerance `[8, 12]`
  (consumer, producer): t(5) 0.0073092 and 0.0141878; rectangular 0.0088268
  and 0.0156364; mixture 0.0068094 and 0.0137510. With acceptance
  `[8.5, 11.5]`: rectangular 0 (the half-width 0.433 is below the guard
  band 0.5) and 0.100170; mixture 0.00049956 and 0.100371. The mixture
  equals the weighted normal results at 1e-11; the rectangular error equals
  a Simpson sum at 1e-9. A seeded simulation of 100 000 items per law and
  rule agrees within four standard errors in all twelve cases; the largest
  deviation is 2.45 standard errors (t(5), consumer risk 0.00797 against
  0.007309).
- Several items: at `k = 2` the posterior equals `pair_posterior` at 1e-12 and
  `P(both conform)` 0.7112278433924 equals `pair_conformance_probabilities`
  to 4e-16 (simulation of 300 000 draws 0.71171, 0.58 standard errors);
  three items with zero limits give 0.25 at `rho = 0.5` and 0.19774001301551
  at `rho = 0.3`, equal to the classical orthant formula (quoted as a check,
  not a source read in this work) at 1e-12; zero correlation gives the
  product to 1e-13 and unit correlation the interval intersection; four items
  with unequal means, sds and limits give 0.62625 (simulation 0.62675,
  0.40 standard errors); a shared offset over five items gives 0.75695
  against the independent product 0.71078 (simulation 0.75637, 0.53 standard
  errors); the posterior of three items equals an inverse-form computation at
  1e-12; a one-factor model with unequal loadings written in the test agrees
  with the simulation within four standard errors.
- Vector retest, losses 10 and 4, cost 0.05, tolerance `[0, 2]`: at one
  component the gain equals `two_sided_retest_gain` at 1e-12 (0.25644,
  -0.02806 and 0.46697 at means -0.2, 0.9 and 2.1) and the one-reading cost
  0.72847487450697 equals `two_sided_retest_value` exactly; the option value
  0.26039 is reached with errors 1.3e-2, 3.1e-3 and 1.1e-3 at orders 4, 8
  and 16. At a fixed state of two components (means 0.2 and 1.7) the expected
  loss after reading the first, the second and both is 1.88655, 2.22461 and
  1.33581; direct simulation of the new posterior means gives 1.8819, 2.2304
  and 1.3314 (standard errors about 0.004; -1.2, 1.6 and -1.0 standard
  errors); a brute-force tensor rule agrees with the nested rule to 1e-4 and
  the nested rule is converged to 1e-6 in `inner_order`. The component near
  a limit is read again (means 1.0 and 0.05: component 1, gain 0.985), both
  when both are near limits (0.05 and 1.95: gain 0.149), none at the centres
  (1.0 and 1.0). For two components (means 1.0 and 1.1, prior sd 0.6, noise
  0.5 and 0.3) the option value is 0.5221 at zero cost, 0.4458 at cost 0.05
  and exactly 0 at cost 100; the realised cost of the policy with one reading
  allowed in 3000 simulated vectors is 0.8797 (standard error 0.043) against
  0.8717 by quadrature at order 12, and the first-stage average of the exact
  conditional cost is 0.8865 (0.0082), 1.8 standard errors.
- Stopping rule, `N(1, 0.8^2)` prior, noise 0.6, losses 10 and 4, cost 0.02,
  401 grid points: with one reading allowed the look-ahead and optimal costs
  are both 1.28101 (continuous value 1.28116, grid 801 gives 1.28120); with
  two readings both 0.98514 and a continuous backward induction written in
  the test agrees to 1e-3; with three to six readings the look-ahead cost
  exceeds the optimum by 0.00477, 0.01220, 0.01799 and 0.02832 (optimal
  3.33 against look-ahead 2.78 readings at five). Where one reading never
  pays (prior mean 2.2, noise 1.6, cost 0.05, five readings allowed) the
  look-ahead rule reads never and costs 1.59326 while the optimum reads 2.82
  times on average and costs 1.39857.
