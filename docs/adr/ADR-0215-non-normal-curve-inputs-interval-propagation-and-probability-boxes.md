# ADR-0215: Non-normal curve inputs, interval propagation and probability boxes

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`uq.gum.functional` and `uq.gum.curve_functionals` propagate normal inputs to
a curve and to its integral and peak. Work package 3 of the measurement
roadmap still lacked the assigned non-normal laws of JCGM 101 clause 6.4 for
the curve Monte Carlo, and a route for inputs known only by bounds: the
roadmap asks for interval and p-box workflows when only bounds are known and
says that an epistemic interval must not be turned into a uniform law
without a declaration by the user.

## Decision

1. **New module `uq.pbox.intervals` (layer 2)**, standard library only. It
   imports `uncertis.stats.distributions` and the existing `uq` modules and edits
   none of them.
2. **Non-normal inputs** [EQ-MEAS-GUM-040]. `rectangular_law`,
   `triangular_law` and `student_t_law` build the laws of clauses 6.4.2,
   6.4.5 and 6.4.9 with the half-width or the standard deviation as the
   parameter; the arcsine law of clause 6.4.6 is the existing `ArcsineLaw`.
   `propagate_functional_laws` draws each input from its own child stream and
   returns the `FunctionalPropagation` record of the normal Monte Carlo.
   `linear_curve_moments` gives the closed-form mean and covariance of a
   curve that is linear in independent inputs (derived here), and
   `check_against_moments` standardizes the Monte Carlo difference by its
   standard errors.
3. **Interval propagation** [EQ-MEAS-GUM-041], [EQ-MEAS-GUM-042].
   `Interval` rounds every operation outward by one unit in the last place;
   `interval_exp`, `interval_log`, `interval_sin` and `interval_cos` widen by
   four units, a margin for the platform's libm that is stated as not
   proven. `natural_extension` evaluates a function written with these
   operators. `monotone_range` is exact for a function that is monotone in
   every input (two evaluations); the monotonicity is the caller's claim and
   `monotonicity_violations` is a seeded search for a counterexample, not a
   proof. `refine_range` bisects the widest input with pruning against the
   best point values and returns an enclosure of the minimum and of the
   maximum that stays valid when the budget ends early, with `converged`
   saying whether the tolerance was reached.
4. **Probability boxes** [EQ-MEAS-GUM-043] to [EQ-MEAS-GUM-045]. A `PBox` is
   `n` cells of equal probability built from the quantile functions of the
   stochastically smaller and larger bounding laws, for a precise law, the
   envelope of a finite family of laws or a bounds-only interval. `pbox_sum`
   and `pbox_product` pair the cells of independent inputs (derived here by a
   quantile coupling that places each variable in its cell). `frechet_cdf_bounds`
   gives the bounds of a sum or of a product of nonnegative variables for any
   dependence, with the supremum and the infimum taken exactly over the
   constant pieces of the discretised functions.
5. **Not decided here:** a p-box for functions other than a sum, a difference
   (negation then sum) and a product; sharp bounds for the product under
   partial dependence information; automatic monotonicity detection; a
   rigorous libm enclosure; moment bounds of a p-box beyond the mean; the
   continuous parameter envelope of a family (the caller supplies a family
   fine enough).

## Consequences

- An envelope of a finite family is exact for the laws given only; a
  parameter that varies over an interval is covered by a fine family, which
  is the caller's responsibility and is stated in the docstring.
- The independence bounds are valid for independent inputs and are enclosed
  by the Frechet bounds, which the tests check; their sharpness for a product
  with mixed signs is not claimed.
- A pairing of `n_x n_y` cells is limited to a million; condense the operands
  or the result (`pbox_condense`) for larger problems. Condensing is outward
  and never narrows the bounds.
- Interval arithmetic widens a point result by an ulp per operation even when
  the result is exact, and the natural extension inherits the dependency
  problem; `refine_range` is the remedy at the cost of evaluations.

## Verification evidence

`tests/test_uq_interval_pbox.py` (43 tests). Fixture FX-03-TYPEB supplies the
stored values; no other roadmap fixture exists for these results, so the
other expected values are analytic closed forms, enumeration or seeded
simulation inside a stated number of standard errors.

- FX-03-TYPEB: half-width 0.5 gives 0.288675, 0.204124 and 0.353553 within
  half a unit of the stored digit (computed 0.2886751346, 0.2041241452,
  0.3535533906).
- Moments: variances `a^2/3`, `a^2/6`, `a^2/2` and `s^2` of the scaled `t`
  law at 1e-12; the mean and covariance of a linear curve equal the entry by
  entry computation at 1e-14. A curve driven by a rectangular, a triangular,
  an arcsine and a `t_9` input (40000 draws, seed 20261203) agrees with the
  closed forms with a largest standardized difference of 1.66 (means) and
  1.25 (standard uncertainties). The trapezoid integral of `x_0 + x_1 t` on
  `[0, 2]` has closed-form variance `4 (0.25/3 + 1/6) = 1` (the library
  functional gives the same at 1e-12); the 40000-draw run gives mean 5.98972
  against 6 (standardized -2.07) and variance 0.98781 (standardized -1.94).
- Intervals: `Fraction` arithmetic on `0.1` and `0.2` lies inside the sum,
  difference, product, quotient and cube; dense sampling of sin, cos, exp,
  log, sqrt and abs (2001 points each) stays inside; the sine extremum at
  `pi/2` is captured on `[0, 4]`. `x exp(-y) + 3 z` has the exact monotone
  range `[exp(-1) - 3, 5]` at 1e-12 from two evaluations (9261 sampled
  points inside); `x - x^2` on `[0, 1]` is `[-1, 1]` by the natural extension
  and `[-4.8e-7, 0.250001]` after refinement at 1e-6; `y x (1 - x) + sin y`
  on `[0, 1] x [0, 2]` has the true range `[0, 1.424115]` and the refinement
  at 1e-3 returns `[-3.5e-323, 1.425115]` in 23514 evaluations; with a budget
  of 60 evaluations the run is flagged not converged and still encloses 6561
  sampled values.
- P-boxes: the bounds of a precise uniform law are `floor(n x)/n` and
  `(floor(n x) + 1)/n`; the sum of two uniforms with `n = 50` equals the
  discrete triangular counts `(k - 1) k / (2 n^2)` and
  `(k + 1)(k + 2) / (2 n^2)` at 1e-13 for `k = 2, .., 49`, encloses the exact
  `s^2/2`, `1 - (2 - s)^2/2` (and `uniform_sum_cdf`, agreement 1e-12), with
  largest gap 0.0897 (`n = 25`) and 0.0204 (`n = 100`) and mean bounds
  0.98 and 1.02; the product equals a pairwise enumeration at 1e-12 and
  encloses `s - s ln s`. Seeded simulations of 20000 draws for each of nine
  (sum) and four (product) parameter pairs stay inside with smallest
  standardized margins 4.03 and 4.10.
- Frechet: for uniform marginals with 60 cells the bounds lie within `1/60`
  of `max(0, s - 1)` and `min(1, s)`; the comonotone, countermonotone and
  independent sums and products and the independence bounds are enclosed;
  two intervals give the vacuous but ordered bounds; a Gaussian copula with
  correlation -0.9 and 0.9 stays inside with smallest nontrivial margin 63.8
  standard errors.
