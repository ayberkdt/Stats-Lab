# ADR-0335: Lot risks for polytope acceptance and tolerance regions

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`risk.conformity_lot` gives the consumer's and producer's risks of a lot of
items whose tolerance and acceptance regions are boxes, and
`risk.conformity_ellipsoid_lot` those of a lot of items with ellipsoidal
regions. `risk.conformity_polyhedron` gives the probability that a normal
vector lies in a polyhedron `{x : A x <= c}` in any number of components, with
the standard error of a shifted lattice, and the specific and global risks of
one item with a polyhedral tolerance and acceptance region
(`polyhedron_global_risks`). A lot of items with such regions was not
covered: `conformity_lot` declines every region that is not a box and
`conformity_ellipsoid_lot` every region that is not an ellipsoid.

No source was read for this change. The single-item probabilities are those
already in `risk.conformity_polyhedron` and are called unchanged. The products
over independent items, the propagation of the lattice errors and the test for
a region with an empty interior are derived here; the Fourier-Motzkin
elimination used for that test is classical and was not read.

## Decision

1. **New module `risk.conformity_polytope_lot` (layer 6)**, standard library
   only, reusing `polyhedron_global_risks` and `Polyhedron`; it changes no
   existing module. Public names, exported from `probstat.risk`:
   `PolytopeLotItem` (a group of `count` identical items with tolerance and
   acceptance polytopes, prior mean, process covariance and reading error
   covariance, the components of an item possibly correlated),
   `polytope_lot_risks`, `PolytopeLotRisks` [EQ-MEAS-CONF-130] and the constant
   `MAX_ELIMINATION_ROWS` that bounds the emptiness check.
2. **Independent items only.** The events `{y_i in A_i}`, `{q_i in T_i}` and
   `{y_i in A_i, q_i in T_i}` are independent across items, so the three lot
   probabilities are products of the single-item probabilities (powers for a
   group of identical items) and the risks are differences of products;
   inclusion and exclusion over the items is not needed. A correlation of the
   true values between items or a shared calibration error is not supported and
   not detected, as in `conformity_ellipsoid_lot`.
3. **The propagated error is a standard error.** `polyhedron_global_risks`
   reports the standard errors of the shifted lattice copies, which are not
   bounds. Because every factor is at most one, the error of a product is at
   most the sum of the errors of its factors, so `sum n_j e_j` propagates them
   [EQ-MEAS-CONF-131]; the single-item errors of the acceptance and the
   conformance probability are recovered from the two reported errors of the
   risks (`hypot` relations), which loses at most about `1.5e-8` of the joint
   error. The sum overstates the error of independent runs and is named an
   error and not a bound.
4. **Regions need an interior, not boundedness.** The probability of a
   polyhedron does not need a bounded region, so unbounded tolerance and
   acceptance regions are allowed (a half space is tested against its closed
   form). A region that is empty or has an empty interior has probability
   zero, and is refused when the group is built, by Fourier-Motzkin
   elimination; a region whose elimination holds more than 20,000 inequalities
   is refused as too large to check, and not silently accepted. Non-convex
   regions are not provided.
5. **No guard band.** A common scale of the acceptance polytopes that meets a
   target lot risk is not offered here; `risk.conformity_polyhedron_guard`
   gives the guard band of one item.

## Consequences

- The lot risks are differences of products, so their accuracy is absolute and
  they are not clamped at zero: a risk below its propagated error is not
  resolved. The cost is one single-item evaluation per group, not per item.
- The error is proportional to the lot size: a lot of four items has exactly
  four times the error of one for the same lattice.
- The emptiness check can grow quickly with the number of inequalities and the
  components; its limit is `MAX_ELIMINATION_ROWS`.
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
- A lot of one triangle item equals `polyhedron_global_risks` field by field
  (equal floats). Two unlike groups (2 triangle items, 3 box items) equal the
  products of the powers of single-item results at relative 1e-12.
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
- Propagated error against a finer lattice (the same lot, 4093 points with 3
  copies against 16381 points with 2 copies): differences 6.6e-8, 3.8e-8,
  6.3e-5, 6.3e-5, 6.3e-5 against sums of the two propagated errors 6.3e-7,
  3.7e-7, 1.7e-4, 1.7e-4, 1.7e-4; the ratio is 0.10, 0.10, 0.38, 0.38, 0.38
  and the test asserts at most 2. The errors of a lot of four items are 4.0
  times those of one item.
- Widening the acceptance triangle by 1.1 gives consumer's risk 0.0839 and
  producer's 0.1056, narrowing it by 0.9 gives 0.0340 and 0.2479 (4093 points,
  2 copies). Multiplying all lengths by 1000 changes the five probabilities by
  at most 3.3e-16.
- Refusals: contradictory and flat regions in the plane, a tetrahedron empty
  only through all four inequalities, a region of 400 random inequalities in 5
  components (elimination limit), NaN and infinity in offsets, normals, mean
  and covariances, a covariance that is not positive definite, counts 0, -3,
  2.5, `True` and NaN, an empty lot, a wrong entry, a dimension mismatch and a
  lattice size or copy count refused by the single-item routine.
