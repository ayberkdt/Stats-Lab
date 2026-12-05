# ADR-0227: Finite cost-based stopping, unknown noise variance and skew-normal errors in conformity

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`engineering.risk.conformity.nonnormal` (ADR-0214) gives specific and global risks for
symmetric non-normal errors, a vector retest and a stopping rule for a scalar
normal problem with a known noise variance: the one-step look-ahead rule and
exhaustive backward induction on a grid of posterior means
(`sequential_conformity_plan`). Work package 14 of the measurement roadmap
still lacked a cost-based stopping rule stated for a general finite problem
with its policy and an exhaustive check over all policies, a stopping rule and
conformity probability when the noise variance is unknown, and risks for a
skewed measurement error.

## Decision

1. **New module `engineering.risk.conformity.stopping` (layer 6)**, standard library only,
   built on `engineering.risk.conformity.two_sided`, `engineering.risk.conformity.nonnormal` (not
   edited), `stats.distributions.StudentT` and `engineering.reliability.bivariate_normal_cdf`:
   - `DiscreteConformityProblem`, `optimal_stopping_discrete`,
     `evaluate_discrete_policy`, `simulate_discrete_policy`,
     `DiscreteStoppingPlan`, `SimulatedCost`: a finite true-value set, a
     finite reading alphabet, a cost per reading, losses for a false accept
     and a false reject and a horizon; backward induction over histories in
     unnormalised joint form, the full policy table, the expected cost and
     readings [EQ-MEAS-CONF-030];
   - `NormalInverseGamma`, `concentrated_prior`: the conjugate state, the
     one-reading and batch updates, the Student-t measurand and predictive and
     the conformity probability [EQ-MEAS-CONF-031];
   - `unknown_variance_stopping`, `UnknownVarianceStopping`,
     `simulate_unknown_variance_policy`: optimal stopping on the
     two-dimensional state with a composite Gauss-Legendre rule in the angle
     `x = tan(theta)` for the Student-t predictive [EQ-MEAS-CONF-032];
   - `SkewNormalError`, `specific_risks_skew_normal`,
     `global_risks_skew_normal`: a zero-mean skew-normal error with a stated
     standard deviation, closed-form specific risks for a normal prior through
     bivariate normal probabilities and one-dimensional integrals for the
     global risks [EQ-MEAS-CONF-033], [EQ-MEAS-CONF-034],
     [EQ-MEAS-CONF-035].
   Everything is derived here; no source was read for the recursion or the
   conjugate formulas. The skew-normal mean, variance and stochastic
   representation are classical identities quoted without a source and
   checked by quadrature and simulation.
2. **Overlap with ADR-0214 is stated, not hidden.** For a normal known-variance
   problem `sequential_conformity_plan` already computes the optimal stopping
   cost on a grid. The new finite formulation adds what that function does not
   return (the policy as a table over reading histories, any likelihood such
   as a go/no-go gauge, exact evaluation of other rules, and the exhaustive
   check over all policies), and `unknown_variance_stopping` is compared with
   it in the limit of a concentrated prior.
3. **The finite problem is solved in joint form.** With `w_i(h)` the joint
   weight of true value `i` and history `h`, the recursion
   `J(h) = min(A(h), R(h), c P(h) + sum_j J(h j))` never divides by a
   posterior probability, a history of probability zero stops, and the policy
   continues only when that is strictly cheaper. The history tree is limited
   to two million nodes.
4. **Unknown variance gives a two-dimensional state.** After `n` readings the
   state is `(m, b)` with `kappa` and `a` deterministic; the next reading is
   Student-t with `2a` degrees of freedom, and `b' = b (1 + x^2 / (2a))`.
   The recursion integrates the predictive by `panels * order` nodes per
   stage (default 8 by 12), so the cost grows like `(panels * order)^horizon`
   and horizons above three are impractical. The value function has kinks,
   so the rule converges algebraically; the measured error of the one-reading
   cost is below 3.8e-4 at the default.
5. **A skewed error keeps the posterior in closed form.** For a normal prior
   the posterior is a skew-normal law, the specific conformance probability is
   a difference of bivariate normal probabilities divided by one normal
   probability, and the error distribution function is `2 Phi_2(z, 0; -delta)`.
   A reading with `Phi(a / sqrt(1 + b^2)) < 1e-300` is refused; far on the
   side where the error density is negligible the ratio loses relative
   accuracy.

## Consequences

- A cost-based stopping rule for the conformity decision now exists for a
  finite problem with any likelihood, for the normal known-variance problem
  on a grid (ADR-0214) and for the normal problem with an unknown variance;
  a continuous reading with a non-normal error, a non-normal prior combined
  with a stopping rule, and stopping for a vector specification are open.
- The unknown-variance rule assumes the conjugate prior in which the variance
  of the measurand scales with the noise variance; a prior on the measurand
  that does not scale with it is not covered.
- The skew-normal error has mean zero by construction, so a bias must be
  modelled separately; a skewed error combined with a stopping rule, a
  non-normal prior and several items are open.
- Stopping horizons above three with an unknown variance are not practical in
  pure Python.

## Verification evidence

`tests/test_risk_conformity_stopping.py` (39 tests, about 20 s). The finite
problem, the unknown-variance state and the skew-normal law have no stored
value of their own; FX-14-SPECIFIC-RISK and FX-14-GLOBAL-RISK are reproduced
with a skew-normal error of shape zero.

- Finite stopping, three true values (prior 0.3, 0.4, 0.3; only the middle one
  conforms), losses 1 and 1.5. Ternary readings, horizon 2, reading cost 0.05:
  optimal cost 0.45 against 0.6 for deciding at once, 1.68 readings; the
  minimum over all 41,472 action tables, each scored over the true value and
  all reading sequences, is 0.45 (difference 0.0). Binary readings, horizon 3,
  cost 0.04: optimal cost 0.48538 (0.6 at once), 2.647 readings; the minimum
  over all 1,446 policy trees is 0.48538 (difference 5.6e-17); the plan's own
  rule costs the same along paths (5.6e-17) and through
  `evaluate_discrete_policy`, and the expected readings agree at 1e-12.
  Seeded simulation of 120,000 runs: 0.48779 with standard error 0.00161 (1.5
  standard errors from 0.48538). Optimal cost by horizon 0 to 4: 0.6, 0.6,
  0.533, 0.48538, 0.48538; fixed-sample-size rules never beat the optimum;
  a cost of 5 gives no reading; a reading that identifies the true value at
  cost 0 gives cost 0.
- Unknown variance, state `(m, kappa, a, b) = (10.6, 1, 2.5, 0.4)`: sequential
  updates in all 24 orders equal the batch update at 1e-12; the updated
  density ratio at three pairs of points equals prior times likelihood at
  1e-11. After two readings (10.4, 10.9) the conformity probability for
  `[9, 11]` is 0.9377416512605452 from the Student-t law and 0.9377416512605458
  from a quadrature over the noise precision (difference 5.6e-16); the
  predictive distribution function equals its precision integral at 1e-9;
  100,000 simulated draws of the prior give 0.81495 against 0.81323 (1.40
  standard errors). With a concentrated prior and three readings the
  difference from the normal band is -6.75e-5, -7.0e-6, -7.0e-7 and -7.0e-8
  for shapes 100, 1000, 10^4 and 10^5, so the difference times the shape is
  constant to 0.4 % between shapes 1000 and 10^4 and to 0.04 % between 10^4
  and 10^5.
- Stopping with an unknown variance, losses 10 and 5, reading cost 0.05,
  tolerance `[9, 11]`: deciding at once costs 1.8677; one reading 1.2544 (the
  adaptive integral of the predictive gives 1.2541; the error of the angle
  rule is 3.7e-4, 3.7e-5, 5.1e-6 and 9.8e-7 with 96, 256, 640 and 1536
  nodes), two readings 1.0375 with 1.62 expected readings. Simulation of the
  hierarchical model: the one-step loss 1.2098 with standard error 0.0086
  against 1.2041 (0.66 standard errors); the realised cost of the optimal
  rule 1.170 (standard error 0.086, 1000 runs) against 1.252 at horizon one
  and 0.942 (0.113, 500 runs) against 1.037 at horizon two, both within one
  standard error. Against the known-variance problem with prior sd 0.5 and
  noise sd 0.4 the one-reading cost differs from the exact retest gain by
  -2.2e-3, -2.3e-4, -3.3e-5 and -1.3e-5 for shapes 100 to 10^5 (the floor is
  the quadrature error), and at two readings the cost 0.94893 equals the
  grid plan 0.94941 to 4.9e-4.
- Skew-normal error: for shapes -6, -1, 0, 2.5 and 12 the density has mass
  one and mean zero to 1e-10 and variance `u^2` to 1e-9 relative; the density
  equals a formula written with `math.erf` at 1e-12 and the distribution
  function equals a Gauss-Legendre integral of the density at 1e-10; 200,000
  draws for shape 4 and `u = 0.5` have mean 0.0007 (standard error 0.0011) and
  variance 0.2501. Specific risks, prior `N(10, 0.3^2)`, `u = 0.5`, tolerance
  `[9.5, 10.5]`: for shapes -4, 2.5 and 8 and readings 9.4, 10.2 and 10.9 the
  conformance probability equals the adaptive quadrature of prior times the
  error density to 3.1e-15 relative and the reading density to 3.5e-15; at
  shape 6 and reading 10.45 with prior sd 0.5 the probability is 0.6771
  against 0.7615 for a normal error; the total-probability identity holds to
  1e-7 and reflection of reading, prior, limits and shape reproduces the
  result to 1e-10. FX-14-SPECIFIC-RISK: 0.1586552539284 (stored 0.1586552539).
  FX-14-GLOBAL-RISK with shape zero: consumer 0.008006084834450 (stored
  0.008006084834), producer 0.014850884211255 (0.01485088421), conditional
  0.008448312275038 (0.008448312275); with acceptance `[8.5, 11.5]` 0.000194614774699
  (0.0001946147747) and 0.100304446275 (0.1003044463); the results equal
  `global_risks_nonnormal` with a normal error to 1e-9. Global risks for shape
  3, `u = 0.25`, process `N(10, 0.4^2)`, tolerance `[9.5, 10.5]`, acceptance
  `[9.6, 10.4]`: consumer 0.0338725 and producer 0.217561 (a normal error
  gives 0.0343964 and 0.219536), equal to the two-stage quadrature to 1e-15
  and the acceptance probability 0.605012 to 1.5e-13; 200,000 simulated
  items give 0.03389 and 0.217665 (0.04 and 0.11 standard errors).
