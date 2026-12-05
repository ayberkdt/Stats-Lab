# ADR-0335: Lot risks for polytope acceptance and tolerance regions

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`engineering.risk.lot.correlated` gives the consumer's and producer's risks of a lot of
items whose tolerance and acceptance regions are boxes, and
`engineering.risk.regions.ellipsoid_lot` those of a lot of items with ellipsoidal
regions. `engineering.risk.regions.polyhedron` gives the probability that a normal
vector lies in a polyhedron `{x : A x <= c}` in any number of components, with
the standard error of a shifted lattice, and the specific and global risks of
one item with a polyhedral tolerance and acceptance region
(`polyhedron_global_risks`). A lot of items with such regions was not
covered: `conformity_lot` declines every region that is not a box and
`conformity_ellipsoid_lot` every region that is not an ellipsoid.

No source was read for this change. The single-item probabilities are those
already in `engineering.risk.regions.polyhedron` and are called unchanged. The products
over independent items, the propagation of the lattice errors and the test for
a region with an empty interior are derived here; the linear
program of the interior test is derived here and its simplex solver (with
Bland's rule) is classical and was not read.

## Decision

1. **New module `engineering.risk.regions.polytope_lot` (layer 6)**, standard library
   only, reusing `polyhedron_global_risks` and `Polyhedron`; it changes no
   existing module. Public names, exported from `uncertis.engineering.risk`:
   `PolytopeLotItem` (a group of `count` identical items with tolerance and
   acceptance polytopes, prior mean, process covariance and reading error
   covariance, the components of an item possibly correlated),
   `polytope_lot_risks` and `PolytopeLotRisks` [EQ-MEAS-CONF-130].
2. **Independent items only.** The events `{y_i in A_i}`, `{q_i in T_i}` and
   `{y_i in A_i, q_i in T_i}` are independent across items, so the three lot
   probabilities are products of the single-item probabilities (powers for a
   group of identical items) and the risks are differences of products;
   inclusion and exclusion over the items is not needed. A correlation of the
   true values between items or a shared calibration error is not supported and
   not detected, as in `conformity_ellipsoid_lot`.
3. **The propagated error is first order.** `polyhedron_global_risks`
   reports the standard errors of the shifted lattice copies, which are not
   bounds. The error of a lot probability `P = prod p_j^(n_j)` is propagated by
   the delta method, `sum_j n_j p_j^(n_j - 1) prod_(i != j) p_i^(n_i) e_j`
   [EQ-MEAS-CONF-131]; a risk, a difference of two such probabilities, carries
   the sum of their two errors. The first version summed `n_j e_j`, a valid
   bound of the telescoping inequality that drops the factor `P / p_j` and
   overstated the error by orders of magnitude for a large lot (found in
   review: 40 triangle items, 1.6e-3 against 2.3e-6). The single-item errors
   of the acceptance and the conformance probability are recovered from the
   two reported errors of the risks (`hypot` relations), which loses at most
   about `1.5e-8` of the joint error. The result is a linearisation, valid
   while `(n_j - 1) e_j` is small against `p_j`, and is called an error and not
   a bound.
4. **Regions need an interior, not boundedness, and the test is a linear
   program.** The probability of a polyhedron does not need a bounded region,
   so unbounded tolerance and acceptance regions are allowed (a half space is
   tested against its closed form). A region that is empty or has an empty
   interior has probability zero and is refused when the group is built. The
   first version used Fourier-Motzkin elimination without pruning, which
   refused ordinary polytopes (3-D with 13 or more faces, 4-D with 9 or more,
   found in review), refused a valid slab and failed on badly scaled normals.
   It is replaced by the Chebyshev-ball linear program: maximise `t` subject to
   `u_i . x + t <= beta_i` (unit normals by `math.hypot`, `beta_i = c_i /
   |a_i|`). The repository has no general linear-programming solver, so a small
   dense simplex method with Bland's rule (classical, not read) is a private
   helper; a shift makes the origin feasible, so no first phase is needed, and
   since the program is bounded by construction a pivot column without a
   positive entry (rounding) ends it at the current value. Two passes decide
   the interior (a re-review found that the first, `t > 1e-12 M` with `M = 1 +
   max |beta_i|`, refused a unit box beyond 6e11 from the origin, `box([0, 0],
   [1, 1e15])` and a unit box with a redundant face at 1e13): when pass 1
   fails, the program is solved again around its own optimum (offsets
   re-centred, cap 1) and the region has an interior when `t > 1e-14 (1 + max
   |beta_i|)` over the faces within distance 4 of the centre, so that the
   position of the region and far redundant faces do not set the scale. A unit
   box up to about 1e13 from the origin is accepted; a box of side 1e-9 at 1e6
   (about 8 ulps) and a unit box at 1e15 are refused with a message that says
   the interior could not be confirmed at that scale, which also covers empty
   and flat sets. An offset near 1e308 raises `ValueError`. The thresholds are
   judgements of the rounding noise, not derived bounds.
   There is no limit on the number of faces. Fourier-Motzkin elimination
   remains only in the tests, as an oracle for small regions. A normal so
   small that its scaled offset overflows is refused with `ValueError`.
   Non-convex regions are not provided.
5. **No guard band.** A common scale of the acceptance polytopes that meets a
   target lot risk is not offered here; `engineering.risk.regions.polyhedron_guard`
   gives the guard band of one item.

## Consequences

- The lot risks are differences of products, so their accuracy is absolute and
  they are not clamped at zero: a risk well below its first-order error is not
  resolved. The cost is one single-item evaluation per group, not per item.
- The error of a lot of `n` identical items is `n p^(n-1)` times that of one
  item, so it shrinks relative to the sum rule as the lot grows; it is a
  linearisation and is not valid when `(n - 1) e` is not small against `p`.
- The interior test costs a few milliseconds for a region of 40 faces in three
  components (a dense tableau of about 40 rows).
- Not started: a correlation between items (shared batch effect or calibration
  error) for polytope regions, a lot guard band for polytope regions, non-convex
  regions, and non-normal errors with polytope regions.

## Verification evidence

`tests/test_risk_conformity_polytope_lot.py` (FX-14-GLOBAL-RISK for the lot of
one item in one component, the other checks have no roadmap fixture); every
number below comes from the commands run for this change.

- FX-14-GLOBAL-RISK, a lot of one item (process N(10, 1), tolerance [8, 12],
  error variance 0.0625), 16381 lattice points with 4 copies, computed against
  stored: consumer's risk 0.008006084698440219 against 0.008006084834
  (1.4e-10), producer's 0.014850884075245152 against 0.01485088421 (1.3e-10),
  conditional consumer's 0.008448312131515848 against 0.008448312275
  (1.4e-10); acceptance [8.5, 11.5]: 0.00019461477175852782 against
  0.0001946147747 (2.9e-12) and 0.1003044462722672 against 0.1003044463
  (2.8e-11). The test asserts 1e-9, the lattice error of the single-item
  routine, and not half a unit of the last stored digit.
- Five items in one component against powers of normal distribution functions:
  `P(accept)` and `P(conform)` at relative 1e-12 (asserted), the joint
  probability against the power of the single-item value at relative 1e-12.
- Boxes in two components against the lot of `2n` scalar items of
  `lot_global_risks` (tensor order 24, error estimate at most 2.5e-10): three
  items with independent components, largest difference of the five
  probabilities 4.3e-8 (reported error of the risk 1.1e-7); two items with
  correlation 0.5 between true values and -0.3 between errors, largest
  difference 1.3e-7 (reported error 1.5e-6).
- Exact oracle for oblique polytopes: a box rotated by an orthogonal matrix
  (true values `R u`, errors `R w`, independent normal `u` and `w`), so that
  the probabilities are exact products of one-dimensional normal terms (the
  joint term by Simpson's rule, 4000 intervals). A lot of three items in two
  components (rotation 0.6 rad) and two items in three components (`R_z(0.4)
  R_x(0.9)`), 4093 points with 8 copies, differs from the exact products by
  -8.7e-6 (accept, reported error 1.9e-5), -8.9e-6 (conform, 2.5e-5), -5.8e-5
  (joint, 1.3e-4), 4.9e-5 (consumer's risk 0.0150, error 1.5e-4) and 4.9e-5
  (producer's risk 0.2609, error 1.5e-4); with 4 copies the differences over
  the reported errors were 2.57, -2.03, -0.18, 0.34 and -0.13. The test
  asserts four reported errors. Scaling the single-item lattice estimate of the
  joint probability by 0.999 makes it fail (the lot joint is then scaled by
  0.999^5); a 0.1 % error in the lot joint alone would pass, because the window
  is about 0.1 % of it.
- A lot of one triangle item equals `polyhedron_global_risks` field by field
  (equal floats). Two unlike one-component groups (3 and 2 items) multiply as
  the products of the powers of single-item results at relative 1e-12 and
  their errors follow the formula at 1e-12; this is a bookkeeping test and
  not a value check.
- A half space `x1 + 2 x2 <= 2` (tolerance) and `<= 1.8` (acceptance), four
  items, against powers of normal distribution functions: relative differences
  3.3e-8 and 3.0e-10 (reported errors 1.2e-7 and 2.8e-7).
- Seeded simulation (seed 20261203) of 15,000 whole lots of three triangle
  items (tolerance `x1 >= 0`, `x2 >= 0`, `x1 + x2 <= 2`, acceptance triangle
  widened by 1.1 about the centroid, 4093 points, 3 copies): lot values
  0.6882862 (accept), 0.7099756 (conform), 0.6043377 (joint), 0.0839485
  (consumer) and 0.1056379 (producer) differ from the simulation by 0.77,
  -0.66, -0.28, 1.75 and -0.52 standard errors (simulation minus lot, in units
  of the Monte Carlo error); the test asserts four standard errors plus the
  propagated error, and that four standard errors are below 0.017 so that the
  check can fail.
- First-order error against a finer lattice (12 triangle items, `P(accept)`
  0.2244, consumer's risk 0.0910; 4093 points with 3 copies against 16381
  points with 4 copies, the settings the test runs): differences 8.4e-8,
  5.3e-8, 3.6e-5, 3.6e-5, 3.6e-5 against sums of the two propagated errors
  6.5e-7, 4.3e-7, 1.0e-4, 1.0e-4, 1.0e-4; the ratio is 0.13, 0.12, 0.35, 0.35,
  0.35, the test asserts at most 2, and that twice the sum is below 30 times
  the difference. The error of 6 items is 0.432 of the sum rule `6 e` of one
  item and equals `6 p^5 e` to relative 1e-12. For 40 items (scratch run, 4093
  against 16381 points with 8 copies, not asserted) the first-order error of
  the consumer's risk 0.00566 is 2.3e-6 against a difference of 1.1e-6, where
  the sum rule gave 1.6e-3.
- Interior test, conditioning and scale: two almost identical half spaces in
  three components and 200 random near-identical pairs are accepted (the first
  version raised "unbounded program" on such pairs); unit boxes at 6e11 and
  1e13 are accepted with probability 0.9753; `box([0, 0], [1, 1e15])` and a
  redundant face at 1e13 are accepted; a unit box at 1e15, a box of side 1e-9
  at 1e6 and a set flat at offsets of 1e12 are refused; offsets of 1e308 raise
  `ValueError`.
- Interior test: 26 hand cases (degenerate sets in 1 to 3 components,
  redundant rows, the slab `|y + 1e-11 x| <= 0.01`, a thin box, normals of
  1e-200, 1e160 and 1e200) agree between the program and Fourier-Motzkin
  elimination in the test; 250 random regions agree, with at least 20 of each
  answer; tangent polytopes with 20 and 40 faces in three components and 12 and
  16 faces in four components are accepted.
- Widening the acceptance triangle by 1.1 gives consumer's risk 0.0839 and
  producer's 0.1056, narrowing it by 0.9 gives 0.0340 and 0.2479 (4093 points,
  2 copies). Multiplying all lengths by 1000 changes the five probabilities by
  at most 3.3e-16.
- Refusals: contradictory and flat regions in the plane, a tetrahedron empty
  only through all four inequalities, a 20-face region with every offset
  negative, a normal of 1e-320, NaN and infinity in offsets, normals, mean and
  covariances, a covariance that is not positive definite, counts 0, -3, 2.5,
  `True` and NaN, an empty lot, a wrong entry, a dimension mismatch and a
  lattice size or copy count refused by the single-item routine.
