# ADR-0231: Probability-box operations for monotone functions and dependence bounds

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`uq.pbox.intervals` (ADR-0215) bounds the sum and the product of two
probability boxes for independent inputs, and under any dependence through the
Frechet inequalities. A measurement function also contains quotients,
minima and maxima, and many functions that are monotone in each input without
being a sum or a product. Two questions stayed open: the box of such a
function for independent inputs, and bounds that use what is known about the
dependence, from nothing at all to the sign of a quadrant dependence, which
is tighter than the dependence-free bounds for a product.

## Decision

1. **New module `uq.pbox.operations` (layer 2)**, standard library only. It
   imports `uq.pbox.intervals` and edits none of the existing modules.
2. **Independent inputs** [EQ-MEAS-GUM-050]. `pbox_monotone` maps every pair of
   cells to the interval between the values of the function at the two
   corners given by the direction of each argument; `pbox_quotient`,
   `pbox_minimum` and `pbox_maximum` are the named cases. The directions are
   the caller's claim; a reversed cell image is refused, which is a test and
   not a proof.
3. **Any dependence** [EQ-MEAS-GUM-051]. `dependency_bounds` takes the
   maximum of `max(0, F + G - 1)` over the pairs of right ends with
   `g <= s`, and the minimum of `min(1, F_up(t-) + G_up(u-))` over the pairs of
   left ends with `g > s`. Only evaluations of `g` are needed; a function
   that decreases in an argument is handled by negating that p-box.
   `product_dependency_bounds` and `quotient_dependency_bounds` are the
   named cases. The upper bound uses the continuity of `g`.
4. **Minimum and maximum** [EQ-MEAS-GUM-052]. `minmax_cdf_bounds` evaluates
   the closed forms for independent inputs, any dependence and positive
   quadrant dependence, with infinite ends allowed.
5. **Quadrant dependence** [EQ-MEAS-GUM-053]. With `dependence="pqd"` or
   `"nqd"` the joint probabilities are at least the product of the marginals;
   the sign that does not help the function (negative for a product,
   positive for a quotient) returns the dependence-free bounds. The declared
   property is quadrant dependence, not the sign of a rank correlation,
   which is weaker.
6. **Not decided here:** infinite cell ends in the general map and in the
   dependence bounds; a rounded-outward evaluation of the pairs (the
   function values are taken as exact); partial dependence information such
   as a bound on the correlation coefficient; automatic detection of
   monotonicity; sharp bounds for functions that are not monotone in each
   argument.

## Consequences

- The dependence bounds equal `frechet_cdf_bounds` for the sum and the
  product, so the new module does not change a result of ADR-0215.
- A pairing or a table of `n_x n_y` entries is limited to a million, as in
  ADR-0215; condense the operands first for larger problems.
- Quadrant dependence is a strong assumption: it holds for the independent,
  comonotone and Farlie-Gumbel-Morgenstern (theta >= 0) couplings and for mixtures
  of the comonotone and independent couplings, but a nonnegative Spearman
  coefficient does not imply it (a table with coefficient 0.125 that fails
  the condition is in the tests). The Gaussian copula with correlation of one
  sign is quadrant dependent of that sign by a classical result that was not
  read here and is used only as a simulated check.
- The bounds are sharp on discrete laws of equal atoms (checked on three and
  four atoms against every permutation and, for three atoms, every joint
  table of a grid of masses); on continuous marginals the discretisation of
  the boxes widens them (by 1 over the cell count at most in the uniform sum
  check of the tests).

## Verification evidence

`tests/test_uq_pbox_operations.py` (28 tests). No roadmap fixture exists for
these results; the expected values are analytic closed forms, enumerations
or seeded simulations.

- Dependence bounds equal `frechet_cdf_bounds` for the sum and the product at
  1200 random thresholds each (largest difference below 1e-12; 0 observed).
- Pointwise optimality: on three and four equal atoms, six functions (sum,
  product, quotient, minimum, maximum, `x exp(-y)`), 1515 threshold cases,
  the bounds equal the smallest and largest probability over all
  permutations to 1e-12. For the quadrant bounds, three atoms, all integer
  joint tables with margins 1, 2, 3, 4 and 6 that satisfy the quadrant
  condition: equality to 1e-12 for the product, the sum and the quotient
  (more than 300 threshold cases) and for the minimum and the maximum.
- Exact laws inside the boxes: quotient of two uniform laws on `[1, 2]`
  (`2 z - 2 + 1 / (2 z)` and `3 - z / 2 - 2 / z`, widest gap 0.0396 with 50
  cells); product of two uniform laws under the comonotone (`sqrt(s)`),
  independent (`s - s ln s`) and Farlie-Gumbel-Morgenstern couplings (theta 1 and 0.4;
  the closed form agrees with a midpoint quadrature within 1e-8); minimum and
  maximum of two uniform laws under three couplings; countermonotone quotient
  `(2 z - 1) / (1 + z)`.
- Tightness: product of two uniform laws, 60 cells, `s = 0.1, 0.25, 0.5`:
  without dependence information `[0.1, 0.6333]`, `[0.25, 1]`, `[0.5, 1]`; under
  positive quadrant dependence `[0.1, 0.5331]`, `[0.25, 0.7583]`,
  `[0.5, 0.915]`.
- Ten seeded copulas, 20000 draws, uniform and triangular marginals: every
  empirical distribution function inside the dependence-free boxes (smallest
  nontrivial standardized margin 48.6 for the sum, 16.25 for the product,
  16.26 for the quotient and `x exp(-y)`, -0.03 for the minimum and the
  maximum, where a coupling attains the bound) and inside the quadrant boxes
  for the copulas of the matching sign (24.3, 23.9, 16.26, 16.26).
