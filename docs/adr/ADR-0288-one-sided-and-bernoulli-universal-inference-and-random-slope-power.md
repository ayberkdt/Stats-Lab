# ADR-0288: One-sided and Bernoulli universal-inference e-processes and random slopes in the unbalanced power simulation

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.universal_inference.normal_mean` gives a running likelihood-ratio e-process for
the simple null `mu = mu_0` of a normal mean with unknown variance. Two
extensions were listed as not started: a one-sided null (`mu <= mu_0`), for
which the two-sided process is not valid because it rejects when the mean lies
below the boundary, and a non-normal model. `measurement.design.power.mixed_unbalanced`
simulates the arm contrast of an unbalanced two-arm design with a random
intercept and one residual variance; random slopes and unequal arm variances
were also listed as not started.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. The running likelihood-ratio
construction of universal inference, Ville's inequality, the Woodbury identity
and generalised least squares are classical and were not read.

## Decision

1. **New module `measurement.design.universal_inference.one_sided` (layer 5)**, standard
   library only, using `measurement.design.universal_inference.normal_mean` and changing no existing
   module; the public names are exported from `uncertis.measurement.design`:
   - `one_sided_t_log_e_process`, `one_sided_t_e_process` and
     `UniversalProcess`: the e-process of a normal mean with the likelihood
     maximised over the whole one-sided null in the denominator
     (`V_n = SS_n + n max(xbar_n - mu_0, 0)^2`) [EQ-MEAS-PLAN-090];
   - `bernoulli_log_numerator`, `bernoulli_log_e_process` and
     `bernoulli_e_process`: the Bernoulli process, two-sided or one-sided,
     with the Beta posterior mean as the predictable plug-in
     [EQ-MEAS-PLAN-091];
   - `bernoulli_exact_crossing` with `BernoulliExactCrossing`,
     `simulate_bernoulli_study`, `simulate_one_sided_t_study` and
     `OneSidedStudy`: the exact time-uniform crossing probability by a
     recursion over the number of successes, and seeded rejection rates with
     their standard errors against a shifted law [EQ-MEAS-PLAN-092].
2. **New module `measurement.design.power.mixed_random_slope` (layer 5)**, standard
   library only, using `measurement.design.power.mixed_unbalanced`:
   - `ArmVariance`, `random_slope_information` and
     `random_slope_contrast_variance`: the generalised least squares
     information with a random intercept, a random slope on the visit index
     and separate variance components in each arm, through the Woodbury
     identity written so that a zero slope variance is allowed
     [EQ-MEAS-PLAN-093];
   - `random_slope_known_variance_power` and `simulate_random_slope_power`:
     the exact power of the Wald test and its seeded simulation with the
     missing-at-random dropout of `measurement.design.MarDropout` [EQ-MEAS-PLAN-094].
3. **The one-sided process is never above the two-sided one** and equals it
   while the running estimate is on the alternative side of the null value.
   Its value is validity over the composite null, not power: the optional
   `restrict_estimate` projects the predictable estimate onto the alternative
   side, which any predictable estimate permits, and is reported beside the
   plain version.
4. **The exact recursion is offered for the unrestricted Bernoulli process
   only.** The projected estimate makes the numerator depend on the order of
   the readings, not only on `(n, S_n)`; those runs are checked by
   enumeration and by simulation.
5. **The slope draw is skipped when the slope variance is zero.** With zero
   slope variance and equal arm components the stream, the data and the
   decisions equal those of `simulate_unbalanced_mixed_power` with
   `analysis="known"` for the same seed.
6. **The simulated analysis is the Wald test with the true variance
   components.** It is valid under MAR and has the nominal size; a REML
   analysis with estimated slope variances is not provided.

## Consequences

- The e-process families remain the normal and the Bernoulli model; other
  exponential families, a confidence sequence for the Bernoulli rate and
  composite nulls with nuisance parameters other than the variance are open.
- The mixed-model power covers one random slope on the visit index; further
  random effects, estimated slope variances by REML and non-Gaussian
  responses are open.
- The projection of the predictable estimate improves the power slightly in
  the seeded runs (0.713 against 0.695 for the normal process); this is an
  observation, not a theorem.

## Verification evidence

`tests/test_design_universal_inference_one_sided.py` (no roadmap fixture):

- Normal denominator against a golden-section null maximum (7 decimals) and a
  random search of 4000 null parameters that never exceeds it; equal to the
  two-sided process at 1e-12 where the running mean is on the alternative
  side, mirror symmetry at 1e-12, below the two-sided value in 2000 of 4000
  comparisons; `log E_n <= log M_n` on 300 null sequences.
- Bernoulli numerator against the Beta function at 1e-12, the restricted
  maximum against a 19999-point grid (gap below 1e-6), and exact enumeration of
  all 4096 paths of length 12: `E[E_k] <= 1` for every rate in the null (equal
  to one for the simple null), time-uniform crossing probability at most
  `alpha` (0.0820 at `alpha` 0.2 for the simple null at 0.5, 0.0447 at the
  one-sided boundary 0.4), the recursion equal to the enumeration (largest
  difference 6.9e-18).
- Seeded type I error 0.0057 (MCSE 0.0028) at the normal boundary and 0 below
  it, while the two-sided process rejects 0.9367 of sequences with mean -1;
  Bernoulli simulations within four MCSE of the exact probabilities (0.5753
  against 0.5606 at rate 0.7); exact power 0.89125 at rate 0.75 and horizon 60.

`tests/test_design_mixed_power_random_slope.py` (no roadmap fixture):

- Information against the dense inverse of every cluster covariance (1.1e-14)
  and variance against the inverse of the full block-diagonal covariance
  (3.5e-16 and 3.9e-16); the random-intercept variance and power recovered to
  8.3e-15 with zero slope variance; the exact power from the dense standard
  error at 1e-11 (0.2657155 for effect 1.1, size 0.05).
- The simulation equal to `simulate_unbalanced_mixed_power` for the same seed
  with zero slope variance (rejections 27, 116, 31 and 90, mean estimate
  difference 0.0); size 0.0573 and 0.0520 (MCSE 0.0060 and 0.0057) with
  slopes, unequal arms and dropout; power 0.2670 against the exact 0.2657.
