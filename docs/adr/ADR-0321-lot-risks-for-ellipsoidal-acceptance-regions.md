# ADR-0321: Lot risks and guard band for ellipsoidal acceptance regions

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`engineering.risk.lot.correlated` gives the consumer's and producer's risks of a lot of
items whose tolerance and acceptance regions are boxes, with an exchangeable
correlation between the true values and between the reading errors.
`engineering.risk.regions.ellipsoid_global` gives the global risks and the guard band of
one item with an elliptical or ellipsoidal tolerance and acceptance region in
`k` components, including the probability that a normal vector lies in an
ellipsoid (a non-negative chi-square mixture) and the joint probability by a
polar cubature. A lot of items with such regions was not covered, and
`conformity_lot` declines every region that is not a box.

No source was read for this change. The chi-square mixture for the probability
of an ellipsoid is classical and was not re-derived; it is the one already in
`engineering.risk.regions.ellipsoid` ([REF-RUBEN-1962] is the existing reference of that
module). The products over independent items, the bound on their series error,
the monotonicity of the lot consumer's risk in the scale of the acceptance
regions and its use for a guard band are derived here.

## Decision

1. **New module `engineering.risk.regions.ellipsoid_lot` (layer 6)**, standard library
   only, reusing `ellipsoid_global_risks` and `scale_ellipsoid`; it changes no
   existing module. Public names, exported from `uncertis.engineering.risk`:
   - `LotEllipsoidItem` (a group of `count` identical items with tolerance and
     acceptance ellipsoids, prior mean, process covariance and reading error
     covariance, the components of an item possibly correlated),
     `ellipsoid_lot_risks` and `EllipsoidLotRisks` [EQ-MEAS-CONF-110];
   - `ellipsoid_lot_guard_band` and `EllipsoidLotGuardBand` [EQ-MEAS-CONF-111].
2. **Correlation across items is not supported.** Items are independent; groups
   may differ in dimension, shape, centre, laws and count. A process
   correlation between items or a shared calibration error would need an
   integral over the common factor around the whole single-item risks, which
   costs `nodes^k` evaluations of a cubature that already takes 0.2 s at `k =
   2` and 2 s at `k = 3` on the development machine; it was not built. Nothing
   in the code detects such a dependence, so the module and the equation
   record say so.
3. **The new probability routines are not new.** The ellipsoid probability and
   the polar cubature are called unchanged. What is new is the product over
   items, the propagated series bound `sum n_j b_j` (valid because every factor
   is at most one), a cubature error indicator that repeats the rule with three
   quarters of the nodes per axis for the whole lot, and the guard band: a
   bracket from `g = 1` by doubling or halving and Brent's method with a
   tolerance of `scale_tolerance` times the upper end of the final bracket
   `[g / 2, g]`, refusing a target at or above `1 - P(conform)` before any
   search. The search works on the computed risk, and a fixed-order cubature
   that loses accuracy for wide regions could return a wrong scale near the
   ceiling (found in review: configuration A, orders (8, 5), 0.99 of the
   ceiling gave 6.84, the true scale being below 4). The cubature indicator is
   therefore evaluated at every doubling and at the result, and the search is
   refused when it exceeds 10 % of `min(target, ceiling - target)`.
4. **Scale-free tolerances.** The guard band scale is a ratio and its tolerance
   is relative; the series and cubature tolerances are those of the single-item
   routine (relative). The risks do not change when all lengths are multiplied
   by a constant.

## Consequences

- The lot risks are differences of products, so their accuracy is absolute;
  the cubature error of a lot risk is at most the sum of `count` times the
  single-item error over the groups (orders (6, 4), configuration A: 9.13e-3
  for one item, 1.50e-2 for the lot of three, in the review), and the
  `cubature_error` indicator, which needs orders of at least 3, tracks it. A
  risk far below it is not resolved. For a narrow reading error relative to the region the orders must
  be raised, as for the single item (configuration A below differs from the
  result at orders (24, 14) by 4.8e-6 at orders (12, 8), and from that at (20,
  12) by 1.6e-7 at (16, 10)).
- The cost is one single-item evaluation per group, not per item; `k = 3` took
  5.7 times (orders (10, 6)) and 12 times (orders (16, 10)) as long as `k = 2`
  in the timings made for this work.
- Not started: a correlation between items (shared batch effect or calibration
  error) for non-box regions, a lot guard band that fixes the producer's risk,
  lot regions that are neither boxes nor ellipsoids, and non-normal errors with
  ellipsoidal regions.

## Verification evidence

`tests/test_risk_conformity_ellipsoid_lot.py` (no roadmap fixture; no test name
carries an `FX-` identifier; every expected number is recomputed in the test by
another route):

- Balls with isotropic laws: three plane balls (`mu = (0.3, 0.6)`, process
  variance 0.25, error variance 0.04, tolerance radius 1.1, acceptance radius
  0.9) give `P(conform) = 0.43684036234727` and `P(accept) = 0.05170848554751`
  for the lot, against the cube of a noncentral chi-square law summed in the
  test as a Poisson mixture: relative differences -7.0e-15 and -6.6e-14. Two
  balls in three components: `P(conform) = 0.19663244928399`, `P(accept) =
  0.00817954311385`, relative differences -1.2e-14 and -4.4e-14. The
  noncentralities are 1.36 and 2.80 (plane) and 3.32 and 6.25 (three
  components).
- Products: a lot of one item equals `ellipsoid_global_risks` exactly (`==`);
  for three plane items the risks equal `pa^3 - pj^3` and `pc^3 - pj^3` of the
  single-item routine at relative 1e-12; a count of 2 equals two groups of one
  and the order of the groups is irrelevant (1e-15); the series bound equals
  `n` times the single-item bound (relative 1e-12, value 4.7e-13).
- Cubature indicator: for configuration A the indicator is 4.66e-6 and the
  difference to orders (20, 12) is 1.6e-7 in both risks; the test asserts the
  indicator below 1e-4 and the difference below 1e-6.
- Simulation (seeded, 4000 lots, never an expected value): configuration A
  (three plane items, correlated process and reading errors; consumer's risk
  0.04911 against 0.04750, producer's 0.25399 against 0.25175), B (two items
  in three components with correlated errors; 0.02271 against 0.02575 and
  0.17980 against 0.18500) and C (two plane items and one in three components;
  0.01072 against 0.00975 and 0.19807 against 0.19825); all fifteen
  probabilities (accept, conform, joint, consumer, producer for each
  configuration) are within 1.4 standard errors; the test requires four.
- Monotone sequence (configuration A, orders (8, 5)): at `g = 1.5, 1.25, 1,
  0.8, 0.6` the consumer's risk is 0.1610, 0.0999, 0.0454, 0.0167, 0.00365 and
  the producer's 0.00336, 0.0966, 0.2503, 0.4027, 0.5456, strictly monotone.
- Boxes: for balls with diagonal laws (two items, plane and three components)
  the lot probabilities lie between those of inscribed and circumscribed boxes
  evaluated with `lot_global_risks`: plane `P(accept)` 0.4965 < 0.7376 < 0.8157,
  `P(conform)` 0.7500 < 0.9267 < 0.9577, `P(accept and conform)` 0.4739 <
  0.7318 < 0.8118; three components 0.1007 < 0.3622 < 0.5641, 0.3038 < 0.7227 <
  0.8656, 0.0832 < 0.3542 < 0.5582. The risks lie between `P(accept)` inner
  minus `P(joint)` outer and the reverse; those bounds are valid but wide
  (plane consumer's risk -0.315 < 0.00583 < 0.342, producer's -0.062 < 0.195 <
  0.484), and the lower bound is negative, so the box route bounds the
  probabilities tightly and the risks only loosely.
- Units: lengths times 1000 change the consumer's and producer's risks by
  relative -5.9e-14 and -1.3e-14.
- Guard band, at orders where the cubature error is small (the first version
  of the test used orders (5, 4), where it is about 1e-2, and checked only
  self-consistency): configuration A, orders (8, 5), target 2 % of the risk at
  `g = 1` (9.08e-4) gives `g = 0.4716` after several halvings (11
  evaluations, indicator 1.2e-5) and the risk recomputed at orders (20, 12)
  is 7.9e-7 from the target; two groups of plane balls, orders (10, 6), target
  1.5 times the risk at `g = 1` (0.00921) gives `g = 1.04711` (8 evaluations),
  recomputed at orders (18, 12) 4.3e-7 from the target, and the same lot with
  lengths times 1000 gives the same scale to relative 3.3e-14. Targets of 0.99
  and 0.999 of the ceiling `1 - P(conform) = 0.3469` for configuration A at
  orders (8, 5) are refused (indicator 0.0768 at scale 2). A target at the
  ceiling, above it, 1, 0, a negative one, nan and infinity are refused, as
  are a zero `scale_tolerance` and a radial order of 2. The ceiling does not
  depend on the cubature orders.
- Indicator at low orders: for configuration A at orders (3, 3) with
  `estimate_error` the indicator is 0.110 against a true difference 0.0177 to
  orders (24, 14); orders below 3 with `estimate_error` are refused (before the
  review the indicator was exactly 0 at orders 2 and 3, with a true error of
  0.0924 at (2, 2)).
- Refusals: an empty lot, an entry that is not a `LotEllipsoidItem`, a count of
  0, -1, `True` or 2.0, regions of different dimension, a prior mean of the
  wrong length, a non-positive-definite covariance, a tolerance or acceptance
  region that is not an `Ellipsoid` and an order below 2.
- Python 3.11, 3.12 (pytest) and 3.13 (unittest) all pass; the guide block
  gives the same six digits under 3.11 and 3.12.
