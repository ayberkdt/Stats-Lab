# ADR-0291: Gain with an unknown noise covariance matrix under an inverse-Wishart prior and a goal-oriented gain for a nonlinear target

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.metrology.unknown_scale` gives the expected information gain of a
design when the noise covariance is known up to one scale with an
inverse-gamma prior. Its documentation lists a Wishart prior for a covariance
matrix as not covered: a measurement with several responses per run has an
unknown `d` by `d` covariance matrix, and the gain about the coefficients then
depends on the number of runs, the number of responses and the prior degrees of
freedom in a way that the scalar result does not describe. The behaviour of the
gain as the prior degrees of freedom grow, and its agreement with the scalar
result, were not stated or tested for matrices.

The gains of `measurement.design.bayesian.expected_gain` and `measurement.design.metrology.gain_estimators` are gains
about all the parameters. A mission quantity is often a function `g(theta)` of
them, and the best runs for `g` are not the D-optimal runs for `theta`.
`measurement.design.goal_oriented_variance` covers a linear quantity through the
posterior variance only; a mutual information about a nonlinear target, a
linearised version and a nested estimate were not available.

No source was read for this change beyond the reference ledger of the
measurement roadmap (R30a is cited for the goal-oriented formulation and was
read as an abstract only). Every formula is derived here and checked by an
independent route in the tests. The Wishart and inverse-Wishart laws, the
matrix-variate normal law, the Gaussian mutual information and the five-point
difference stencil are classical and were not read for this change.

## Decision

1. **New module `measurement.design.metrology.unknown_covariance` (layer 5)**, standard
   library only, using `stats.multivariate.wishart` (the multivariate log-gamma
   function) and `numerics.special.polygamma` (the digamma function), both below the
   design layer. It changes no existing module; the public names are exported
   from `uncertis.measurement.design`:
   - `matrix_t_log_density`: the log density of the matrix-t law obtained by
     integrating an inverse-Wishart covariance out of a matrix-normal law
     [EQ-MEAS-DES-110];
   - `wishart_noise_information_gain` and `WishartNoiseGain`: the closed-form
     gains about the coefficient matrix, about the covariance and about both,
     with the known-covariance gain and the penalty against it
     [EQ-MEAS-DES-111];
   - `wishart_excess_leading_term`: the leading term `n p d (d + 1) /
     (4 nu^2)` of the excess of the gain over the known-covariance gain
     [EQ-MEAS-DES-112];
   - `nested_wishart_noise_gain` and `WishartGainEstimate`: the nested Monte
     Carlo gain with Gaussian densities only [EQ-MEAS-DES-113];
   - `independent_prior_noise_gain`: the simulated gain when the prior of the
     coefficients is independent of the covariance, where the marginal law has
     no closed form [EQ-MEAS-DES-114].
2. **New module `measurement.design.metrology.goal_gain` (layer 5)**, standard library
   only, independent of the other new module:
   - `linear_target_information_gain`, `linearized_goal_gain`, `GoalGain` and
     `numerical_target_jacobian`: the Gaussian mutual information about a
     (possibly noisy) linear target and its linearisation at the prior mean
     [EQ-MEAS-DES-115];
   - `nested_goal_gain` and `GoalGainEstimate`: the nested estimate of the gain
     about a smoothed nonlinear target [EQ-MEAS-DES-116];
   - `best_goal_design`, `rank_goal_designs`, `GoalDesignResult` and
     `RankedGoalDesign`: exhaustive choice among multisets of candidate points
     and ranking of given designs [EQ-MEAS-DES-117].
3. **The gain with an unknown covariance is a closed form.** The expected
   `ln det` of a matrix-t variable is a sum of digamma differences (a product
   of independent beta variables), so the entropy of the marginal law minus the
   average entropy given the coefficients needs no quadrature. The gain about
   the covariance does not depend on the design points or on the prior of the
   coefficients; the gain about the pair is that gain plus the known-covariance
   gain.
4. **Reduction and limit.** For one response the gains equal those of
   `unknown_scale_information_gain` with shape `nu / 2`. As `nu` grows the gain
   about the coefficients tends to the known-covariance gain from above with
   the excess `n p d (d + 1) / (4 nu^2)`; the coefficient was found by a
   high-precision evaluation outside the repository and is tested, not proved.
5. **The nonlinear target is observed through target noise.** The nested
   estimator needs a density of the target, so the gain is defined for
   `g(theta) + h xi`; for a linear target it is exact at every `h`, and
   `h = 0` gives the gain of the target itself for the linearised version.
   The weights of the inner draws are self-normalised, so a small `h` needs a
   large inner sample.
6. **Linearisation at the prior mean.** The Jacobian is analytic when given
   and otherwise a five-point difference with the step `sqrt(V_kk) / 64`; a
   target that is flat at the prior mean is rejected, not guessed.
7. **Search.** The design search enumerates multisets and is capped at 200000;
   ties go to the first multiset in index order.

## Consequences

- The gain with an unknown covariance is larger than the known-covariance gain
  in every example tried, as for the scalar case; for designs of one size the
  penalty depends on `n`, `p`, `d` and `nu` only, so designs of one size rank
  as under known covariance.
- The closed form assumes the conjugate matrix-normal prior in which the
  covariance of the coefficients is scaled by the noise covariance. A prior
  independent of the covariance is available only by simulation, with an
  inner-sample bias of order `1 / M` of undetermined sign that the standard
  error omits.
- The noise covariance of the runs is `r_i Sigma` with known relative variances
  `r_i`; a covariance between runs, and an unknown covariance across runs for
  a single response, are not covered.
- The linearised goal gain is exact for a linear target and an approximation
  otherwise; in the quadratic example it exceeds the quadrature value by 0.0168
  nats. It is undefined for a target whose Jacobian is rank deficient.
- The nested goal gain converges to the gain of the smoothed target, not of the
  target; it is biased for small inner samples and for small `h`.
- Not covered: targets with more components than parameters, a non-Gaussian
  prior or noise, a prior of the covariance other than inverse-Wishart (for
  example separate scales for the responses), the Laplace and Markov-chain
  estimators of the goal-oriented literature, and sequential choice of runs.

## Verification evidence

`tests/test_design_wishart_goal.py` (21 tests, about 17 s; fixtures FX-12-EIG-SCALAR
and FX-12-COPT-CALIBRATION):

- FX-12-EIG-SCALAR: one reading, prior variance 4, noise variance 1, `d = 1`:
  `known_noise` 0.8047189562170503 against the stored 0.8047189562 (within half
  a unit of the last digit) and `0.5 ln 5` to 1e-15; at `nu = 1000` the excess
  of the gain about the coefficient is 4.99666e-7 against the leading term 5e-7.
- `d = 1` against `unknown_scale_information_gain` for `a = 0.6, 1.5, 3, 12`,
  two values of the scale matrix and a five-run design: gain about the
  coefficients, joint gain and penalty differ by at most 4.4e-15; the
  known-covariance term equals the dense Kronecker determinant formula
  (3.910955, difference 8.9e-16).
- Rate: for three runs of the straight line and `d = 2` the relative error of
  the leading term is 4.20e-3, 2.10e-3, 1.05e-3 and 5.26e-4 at `nu = 500, 1000,
  2000, 4000` (2.1 / `nu`); the gain is above the known-covariance gain at each.
- Matrix-t density: equal to the multivariate t density for one run and
  three responses (1.8e-15) and for two runs and one response (0); the entropy
  of the closed form for one run and two responses (1.628439) equals the
  integral of `-p ln p` (1.628437, difference 1.9e-6).
- Simulation of 4000 draws, seed 20261203 (`n = 2`, `d = 2`, `p = 2`, `nu = 5`):
  gain about the covariance 0.666503 (z = 0.53) and joint gain 2.639260
  (z = 1.05); the gain about the coefficients is 2.178980 and the
  known-covariance gain 1.972757.
- Nested estimate, 200 outer and 150 inner draws, seed 5: 1.0603 (standard error
  0.1326) against 1.11045 (z = 0.38); mean exact log conditional density
  -6.4093 (0.1764) against -6.2580 (z = 0.86). Independent prior, one run, 300
  outer and 200 inner draws, seed 9: 0.23952 (0.03721) against the grid value
  0.26632 (z = 0.72).
- Linear target: the closed form equals the dense joint-Gaussian determinant
  formula to 2.2e-16 (values 1.031489, 0.754508, 1.421459); the linearised gain
  of an affine two-component target equals it to 8.9e-16 with analytic and
  numerical Jacobians; the stencil is exact for a quartic (8.9e-16).
- Nested goal gain, linear target: 0.73920 (0.05366) against 0.716113 at
  `h = 0.3` (z = 0.43) and 0.51995 (0.05426) against 0.509781 at `h = 0.6`
  (z = 0.19). Quadratic target: three-way quadrature 0.200761, nested 0.16568
  (0.03338, z = 1.05), linearised 0.217595.
- Design choice: the exhaustive search equals a scan of the 125 ordered designs
  (1e-12): (0.5, 0.5, 0.5), gain 1.074217, 35 multisets; the D-optimal design
  (-1, 0, 1) for `theta` has goal gain 0.838133. FX-12-COPT-CALIBRATION: best
  multiset four runs at +1 and one at -1 (mass 0.8), `n` times the posterior
  variance of the prediction 0.999999998 (stored 1.0), equal weights 1.3599999966
  (stored 1.36). Nested and linearised rankings of three designs for an
  exponential target agree (0.614679, 0.526526, 0.100710 against 0.62574,
  0.49878, 0.09205).
