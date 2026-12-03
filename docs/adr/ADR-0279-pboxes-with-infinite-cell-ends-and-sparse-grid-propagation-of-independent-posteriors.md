# ADR-0279: P-boxes with infinite cell ends through quotients, extrema and monotone maps, and sparse-grid propagation of independent posteriors

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`uq.interval_pbox` adds and multiplies p-boxes, and `uq.pbox_operations`
(ADR-0231) maps the cells of two p-boxes through any monotone function, forms
the quotient, the minimum and the maximum, and bounds the distribution
function under any dependence or quadrant dependence. All of those except the
minimum, the maximum and the sum refuse a cell end that is infinite, and a
p-box discretised from a normal, an exponential or any law with an unbounded
support has an unbounded first or last cell. The dependence-free bounds were a
table of distribution-function values, not a p-box that can be propagated
further.

`uq.gum_bayes_correlated` (ADR-0259) propagates a Gaussian joint posterior by
a tensor Gauss-Hermite rule for one to three inputs, whose cost is `n^m`.
Independent posteriors of four to six inputs had no quadrature route.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. The Williamson-Downs style combination
of Frechet bounds, the Frechet inequalities, the Smolyak combination of
one-dimensional rules and the Gauss rules are classical and were not read.

## Decision

1. **New module `uq.pbox_infinite` (layer 2)**, standard library only. It
   shares no computation with `uq.pbox_operations`, imports `uq.interval_pbox`
   without changing it, and exports from `probstat.uq`:
   - `pbox_monotone_unary` and `pbox_monotone_infinite`: the cell image of a
     monotone map of one or two arguments with the directions stated; an
     infinite end is mapped to the value of the function there, a NaN at a
     used corner or a cell concentrated at an infinite value is refused, and
     the monotone claim is tested on the grid of all distinct ends
     [EQ-MEAS-GUM-080];
   - `pbox_quotient_infinite`: interval division of every pair of cells for a
     divisor with every end positive or every end negative and a numerator of
     any sign; a divisor whose support contains or touches zero is refused
     with the support in the message [EQ-MEAS-GUM-081];
   - `pbox_extremum`: the minimum and the maximum as a p-box, independent (cell
     pairs), under any dependence or under positive quadrant dependence (the
     closed-form bounds discretised outward into `n` cells) [EQ-MEAS-GUM-082];
   - `dependency_free_cdf_bounds`, `dependency_free_pbox` and
     `quotient_dependency_free_bounds`: the Williamson-Downs style bounds with
     infinite ends, for `"any"`, `"pqd"` and `"nqd"`, as distribution-function
     bounds or discretised into a p-box [EQ-MEAS-GUM-083].
2. **New module `uq.sparse_grid_posteriors` (layer 2)**, standard library
   only, using `uq.gum_bayes_correlated.gauss_hermite_rule` and
   `uq.gum_bayes_scale_priors.gauss_legendre_rule` without changing them, and
   exported from `probstat.uq`:
   - `NormalPosterior`, `UniformPosterior`, `sparse_grid_rule` and
     `SparseGridRule`: the Smolyak combination with `k`-point Gauss rules,
     merged nodes and signed weights, exact for polynomials of total degree
     `2 L + 1` at level `L` [EQ-MEAS-GUM-084];
   - `propagate_sparse_grid` and `SparseGridOutput`: the mean and the variance
     of a model output as weighted sums over the nodes, with the weight norm
     `sum |w|` and a negative weighted variance reported as it is
     [EQ-MEAS-GUM-085].
3. **Infinite ends are limits, not arithmetic on symbols.** The caller's
   function is evaluated at `+-inf` and must take its limit there; where that
   limit does not exist (`0 * inf`, `inf - inf`, `inf / inf`) the pair of ends
   is refused instead of replaced by a guess. A pair whose value is NaN but
   that no cell uses (the opposite corners of a cell, for example) does not
   matter and is not refused.
4. **The dependence-free p-box is outward.** The step bounds jump only at the
   values of the function at the pairs of ends, and the cell ends are the
   quantiles `inf {s: F_lo(s) >= (i + 1) / n}` and `inf {s: F_up(s) > i / n}`,
   so the p-box counts are `floor(n F_lo)` and `ceil(n F_up)` and lie outside
   the step bounds by less than one cell.
5. **A negative weighted variance is a diagnostic, not a value.** The sparse
   rule has negative weights; the variance of a model that the level does not
   resolve can be negative and the standard deviation is then NaN.

## Consequences

- The quotient, the minimum, the maximum and any monotone map of independent
  boxes with unbounded cells give a box with unbounded cells, so the output
  keeps the heavy tail the inputs had instead of a truncation.
- A divisor that is only known to be positive in probability (a normal law, a
  uniform law that includes zero) cannot be used: the ratio is not determined
  by the p-box, and this is refused rather than truncated.
- The dependence-free bounds of the ratio need a numerator of one sign; the
  independent ratio does not.
- With Gauss rules that are not nested the sparse rule has fewer nodes than
  the tensor rule of the same total-degree exactness only from four inputs
  (389 against 4096 for six inputs at level 3); for three inputs it has more
  from level 3 (69 against 64). The tensor rule remains the better choice for
  three or fewer inputs, and a model that is not smooth gains nothing from a
  higher level.
- The sparse rule is for independent normal and bounded-uniform posteriors.
  Posteriors with heavier tails (a Student `t` posterior of a mean), skewed
  posteriors and correlated inputs are not covered; a correlated Gaussian
  posterior still goes through `uq.gum_bayes_correlated`.
- Not covered: nested rules (Gauss-Kronrod, Clenshaw-Curtis) and adaptive
  refinement, an error estimate of the sparse rule other than the comparison
  of two levels, dependence-free quotients with a numerator that changes sign,
  and p-boxes of dependent inputs through a partial dependence assumption
  other than quadrant dependence.

## Verification evidence

`tests/test_uq_pbox_infinite.py` (no roadmap fixture):

- Finite ends equal `uq.pbox_operations`: `pbox_monotone` (three pairs of
  boxes, six maps, with and without condensing: difference 0), `pbox_quotient`
  (0), `pbox_minimum` and `pbox_maximum` (0), the one-argument map equal to the
  two-argument map with a point mass, and `dependency_bounds` and
  `quotient_dependency_bounds` (13 500 values, `any`, `pqd`, `nqd`: 0).
- Infinite ends equal the enumeration of every cell pair over all four corners
  (a seven-cell normal envelope, a six-cell exponential envelope, four maps and
  the quotient with three numerators and both divisor signs; the counts
  `#{hi <= s}` and `#{lo <= s}` at nine thresholds exactly) and a double loop
  over every pair of ends that negates nothing (five maps, three dependence
  labels, nine thresholds, 270 values: 1.7e-16).
- Exact laws inside the boxes: exponential variable (rate 0.8) over a uniform
  variable on `[1, 2]`, `1 - (e^(-l z) - e^(-2 l z)) / (l z)`, at 99 thresholds
  (largest width 0.028, smallest margin 4.6e-5); minimum and maximum of
  exponential variables with rates 0.7 and 1.9 at 79 thresholds (largest
  width 0.0374). The identity map with a point mass returns the box of `X` cell
  by cell, and the discretisation of the dependence-free bounds lies outside
  the step bounds by at most 0.83 cells for `n = 5, 12, 40`.
- Seeded laws inside the boxes (20000 draws; seeds 3210 and 4321): independent
  quotient, `tanh(a) + exp(-b)`, minimum and maximum, and comonotone,
  countermonotone and Gaussian-copula couplings for the dependence-free
  bounds, all inside; smallest margins 6.14, 4.70 (independent), 10.84, 8.82
  and 16.18 (dependent) binomial standard errors.
- Refusals: a divisor that contains or touches zero (with the support in the
  message), a numerator that changes sign for the dependence-free quotient,
  undefined limits at used corners, non-monotone functions in the stated
  direction, cells at an infinite value, bad labels and sizes, and more than
  250 000 pairs.

`tests/test_uq_sparse_grid_posteriors.py` (no roadmap fixture):

- Exactness on every monomial of total degree at most `2 L + 1` against exact
  moments in rational arithmetic: 2137 monomials, ten cases of one to six
  inputs, largest relative error 6.1e-15; at degree `2 L + 2` the largest error
  is at least 0.042 in every case. The weights add up to one within 1.0e-13.
- One input equals the `(L + 1)`-point Gauss rule (nodes and weights to
  1e-13, `L = 0 .. 7`, both families) and the one-input tensor quadrature of
  `uq.gum_bayes_correlated` for mean and standard deviation (1e-12).
- Linear models of three to six inputs equal `c' m` and `sum c^2 v` (2.8e-14);
  products of independent inputs equal their closed form (1.7e-15) and are not
  exact one level lower (variance 2.7195 against 2.7244); a quadratic model
  of three mixed inputs equals the exact mean 3.63 and variance 3.38985
  (6.1e-16 and 1.3e-16).
- Three normal inputs against `propagate_correlated_quadrature` of order 14:
  largest relative difference 0.102, 1.98e-3, 4.05e-5, 2.69e-7, 1.84e-8,
  5.62e-10 and 2.43e-11 for levels 1 to 7 (7 to 1233 nodes); with a uniform
  input against a tensor rule built from the one-dimensional rules 5.9e-14
  (mean) and 4.0e-11 (variance) at level 7.
- Six mixed inputs at level 5 (4541 nodes): mean 1.763510 and variance 0.539021
  against 120 000 seeded draws (1.761962 and 0.539806), 0.73 and -0.34
  standard errors; level 0 is 139.8 standard errors away.
