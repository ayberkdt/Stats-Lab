# ADR-0270: Expected information gain with an unknown noise scale and whole-plot changeover costs

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.metrology.gain_estimators` and `measurement.design.metrology.nonlinear_gain` score
a measurement design by the expected information gain when the noise
covariance is known, and `measurement.design.metrology.gain_estimators` searches designs with
a changeover cost that weights every factor by a cost per change and optimizes
the D criterion only. Two cases were not covered. The noise covariance of the
readings is often known only up to a scale, and the gain then changes, because
the readings carry information about the scale as well. And when some factors
are hard to change the cost of a run order depends only on the hard factors,
the number of whole plots matters in itself, and the A criterion is as
natural as the D criterion.

No source was read for this change. Every formula is derived here and checked
by independent routes in the tests. The entropy of a multivariate Student t
law and the digamma series are classical results that were not read; they are
checked numerically (scalar entropy by numerical integration, two-dimensional
entropy by simulation, digamma by its analytic values, its recurrence and a
difference quotient of the log-gamma function).

## Decision

1. **A new module `measurement.design.metrology.unknown_scale` (layer 5)**, standard
   library only, using `uncertis.numerics.linalg`, `measurement.design.optimal.classical`,
   `measurement.design.bayesian.expected_gain` and `measurement.design.metrology.gain`. It changes no existing
   module. The new public names are exported from `uncertis.measurement.design`.
2. **Gain with an unknown noise scale.** The readings are
   `y = F theta + e`, `e | s ~ N(0, s R)` with the relative variances `R` of the
   problem, `s ~ InvGamma(a, b)` and `theta | s ~ N(m, s V)`:
   - `multivariate_t_entropy`: the entropy of a multivariate t law
     [EQ-MEAS-DES-080];
   - `unknown_scale_information_gain` and `UnknownScaleGain`: the closed-form
     gain about `theta` and about `(theta, s)` with the known-noise gain and
     the difference between the two [EQ-MEAS-DES-081];
   - `unknown_scale_gain_quadrature`: the gain about `theta` by exp-sinh
     quadrature over the beta-prime variable, which does not use the digamma
     identity [EQ-MEAS-DES-081];
   - `nested_unknown_scale_gain` and `UnknownScaleGainEstimate`: a nested
     Monte Carlo estimate that uses only Gaussian densities and the
     conditional law of the scale [EQ-MEAS-DES-082];
   - `rank_unknown_scale_designs` and `RankedScaleDesign`: ranking of given
     designs by gain minus a cost per run [EQ-MEAS-DES-082].
3. **The prior of `theta` is relative to the noise scale** (conjugate model).
   The gain does not depend on the scale parameter `b` or on the prior mean.
   A Wishart prior for a noise covariance matrix is not covered.
4. **Whole-plot changeover costs.** `WholePlotCosts` names the hard factors,
   a cost per change of each and an optional initial state:
   - `whole_plot_order_cost` and `best_whole_plot_order` with
     `WholePlotCostReport`: the cost of an order, and the cheapest order by
     dynamic programming over the distinct hard-factor settings, with the
     number of transitions as the tie-break [EQ-MEAS-DES-083];
   - `whole_plot_exchange_design`, `enumerate_whole_plot_design` and
     `WholePlotDesignResult`: an exchange search and the exhaustive search
     for the D or A criterion minus a trade-off times the changeover cost,
     optionally under a budget on the cost and a budget on the number of
     transitions between whole plots [EQ-MEAS-DES-084].
5. **The criterion is not a GLS information of a split-plot model.** The runs
   are independent readings with the weighted information of the problem; the
   whole plots enter through the cost only. A criterion with a whole-plot
   variance component is in `measurement.design.split_plot.d_optimal`.

## Consequences

- The gain with an unknown scale differs from the known-noise gain by a term
  that depends only on the number of runs, the number of parameters and the
  shape `a`, so designs of one size rank as under known noise and only designs
  of different sizes can rank differently. The term vanishes as `a` grows
  (order `1/a^2`).
- The gain about `theta` is larger than the known-noise gain in every example
  tried (the prior of `theta` has heavier tails); this is an observation and is
  not proved here.
- The nested estimate is slow in pure Python (about 4 s for 1200 outer and 150
  inner draws of a two-reading design) and carries an inner-sample bias of
  undetermined sign that its standard error omits.
- The order search refuses more than 14 distinct hard-factor settings and the
  exhaustive search more than 200000 multisets. The exchange search is local.
- A budget on the number of transitions limits the number of distinct
  hard-factor settings of the design, not the number of level changes of each
  factor; with one hard factor of unit cost it equals a budget on the cost.
- A cost that depends on the levels a factor changes between (a ramp) is in
  `measurement.design.metrology.nonlinear_gain` and is not combined with the whole-plot
  budget here.

## Verification evidence

`tests/test_design_measurement_design_scale.py` (26 tests, about 20 s). The
fixture `FX-12-EIG-SCALAR` (prior variance 4, noise variance 1, gain
0.8047189562) is the known-noise limit of the unknown-scale gain; the other
oracles are named in the test module and carry no `FX-` identifier.

- `FX-12-EIG-SCALAR`: the known-noise term equals 0.8047189562 to its last
  digit, and the gain with an unknown scale differs from it by 1.2e-3, 1.2e-5,
  1.2e-7 and 1.2e-9 at `a = 10, 100, 1000, 10000`.
- Known-noise term against `measurement.design.exact_design_information_gain` (heteroscedastic
  four-run design, correlated prior): difference below 1e-12.
- Closed form against the exp-sinh quadrature for a five-run, three-parameter
  design with unequal noise variances at `a = 0.6, 1.5, 3, 12`: largest
  difference 1.8e-15, and for one reading of one parameter at `a = 1.2`:
  below 1e-10.
- The beta-prime density integrates to one to 1e-10 and has mean `(p/2)/(a-1)`
  to 1e-9 for three shape pairs.
- Entropy of a scalar t law against the numerical integral of `-p ln p`:
  differences 6.5e-8, 1.1e-15 and 1.2e-10 for `(nu, variance) = (2.5, 1.7),
  (6, 0.4), (3.5, 2.2)`; two-dimensional entropy against 40000 seeded draws
  within four standard errors.
- Gain for one reading of one parameter against a double numerical integral
  of the entropies of the exact predictive laws: difference 3.6e-14.
- Joint gain against the mean of `ln N(y; F theta, s R) - ln t(y)` over 30000
  seeded draws of a three-reading design: within four standard errors.
- Nested estimate (1200 outer, 150 inner, seed 11) 1.3430 with standard error
  0.0429 against the closed form 1.3917, within four standard errors.
- Ranking of the 65 multisets of two to four runs of a four-level problem
  against the quadrature route and a dense determinant: values to 1e-10, best
  design `(-1, -1, 0.4, 1)`; the difference to the known-noise gain is the
  same to 1.8e-15 across the 10, 20 and 56 designs of 2, 3 and 5 runs.
- Cheapest whole-plot order against all distinct orders of seven runs, five
  cost and initial-level settings: equal cost and number of transitions; equal
  to `measurement.design.best_run_order` with zero easy-factor weights to 1e-12.
- Exchange and exhaustive searches (D and A, `lambda = 0, 0.1, 0.3, 3`, 1716
  multisets) against a dense Gauss-Jordan brute force: scores to 1e-9; D
  optimum -0.2356 with four whole plots at `lambda <= 0.1`, -0.5233 with three
  at `lambda = 0.3`; with zero cost the design and the D value equal those of
  `measurement.design.changeover_exchange_design`; cost budgets 2, 6, 7 equal
  `measurement.design.enumerate_changeover_design`; with one hard factor of unit cost a
  budget on the transitions equals a budget on the cost for 0, 1 and 2.
