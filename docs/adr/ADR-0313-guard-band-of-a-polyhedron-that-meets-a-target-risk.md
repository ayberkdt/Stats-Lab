# ADR-0313: A guard band of a polyhedron that meets a target risk

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`engineering.risk.regions.polyhedron` gives the global and specific risks of a
polyhedral tolerance and acceptance region in any number of components, and
`Polyhedron.scaled` shrinks a region about a point. What was missing is the
step that a user needs: the shrinking at which the global consumer's risk
equals a target, with the producer's risk that this costs, and a guard band
for a target on the specific consumer's risk at the worst accepted reading.
For ellipsoids (`engineering.risk.regions.ellipsoid_global.ellipsoid_guard_band`) and
for polygons and ellipses in the plane
(`engineering.risk.regions.bivariate.guard_banded_region`, a target on the specific
risk) such a search exists; for a polyhedron the ledger listed it as not
started and ADR-0292 stated that the root search was not provided.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. The log-concavity of a Gaussian measure
translated by an affine function (Prekopa's theorem) is classical and was not
read; the tests check its consequence, not the theorem.

## Decision

1. **New module `engineering.risk.regions.polyhedron_guard` (layer 6)**, standard
   library only, using `engineering.risk.regions.polyhedron` for the lattice
   probabilities and `numerics.optimize.brent_root` for the root. It changes no
   existing module; the public names are exported from `uncertis.engineering.risk`:
   - `inset_polyhedron`: every face moved inward by a common distance, the
     erosion of the base polyhedron by a ball for a distance that is not
     negative (a negative distance widens it); the other shrinking, by a
     factor about a centre, is `Polyhedron.scaled` [EQ-MEAS-CONF-100];
   - `polyhedron_guard_band` and `PolyhedronGuardBand`: the factor or the
     distance at which the global consumer's risk equals a target, by
     bracketing from the neutral parameter (factor 1, distance 0) and Brent's
     method on the deterministic lattice rule, with the acceptance region,
     the risks including the producer's risk, the standard error of the
     consumer's risk that the rule reports at the root, the slope of the risk
     at the root and the parameter error (that standard error divided by the
     slope) [EQ-MEAS-CONF-101];
   - `polyhedron_specific_guard_band`, `PolyhedronSpecificGuardBand` and
     `polyhedron_vertices`: the same for a target on the largest specific
     consumer's risk over the acceptance region, which is attained at a
     vertex [EQ-MEAS-CONF-102].
2. **The root is that of the rule.** The lattice rule uses fixed shifts, so
   the consumer's risk is the same deterministic function of the parameter on
   every call and Brent's method applies. The root is that of the rule and
   not of the exact risk; the result reports the rule's standard error at the
   root, which is the spread of the shifted copies and is neither a bound nor
   reliable for a small number of copies (a comparison run during this work found
   a difference of 6.3 parameter errors between two lattice assemblies of the
   same box in two components at 2 copies, and an exact quadrature put a root
   3.0 parameter errors away at 2 copies and 0.95 at 8, so the parameter error
   is an order of magnitude only), and the parameter error derived from it is a heuristic.
3. **Monotonicity is derived for the exact risk.** The rule is assumed close to it: a sign change brackets a root of the rule, and the uniqueness of that root is not shown (at a fixed lattice point the integrand need not be monotone in the offsets, and no non-monotone case was found). The acceptance regions are
   nested (the factor family when the centre lies in the base region, the
   distance family always), the consumer's risk `P(y in A, q not in T)` does
   not decrease when `A` grows, and strictly increases while `A` gains a set
   of positive measure. So for the exact risk a sign change brackets the root, and the module
   refuses a centre that is not strictly inside the base region. A target at or above
   `1 - P(conform)` is refused; a target above the risk of the base region
   widens it.
4. **The specific risk is rigorous at the vertices and refused for unbounded
   regions.** The conformance probability given a reading is the Gaussian
   measure of the convex tolerance region translated by an affine function of
   the reading, log-concave by Prekopa's theorem; the risk is largest where it
   is smallest, and a concave function on a compact convex polytope attains
   its minimum at a vertex. The largest specific risk over a bounded
   acceptance polyhedron, and so over its boundary, is the largest over its
   vertices, which are enumerated from every `k`-subset of faces. An unbounded
   region is refused because the minimum may lie at infinity. A base region
   that already meets the target is returned unchanged and never widened.
   Unlike `engineering.risk.guard_banded_region`, no numerical search over the boundary is
   involved; the vertex risks are lattice probabilities, exact for `k = 1`.

## Consequences

- Each evaluation of the global consumer's risk is a lattice integral in
  `2k - 1` levels. A search takes 12 to 16 evaluations: at 8 copies 15
  evaluations took 16.0 s in two components and 14 took 30.2 s in three; the
  tests use 2 copies, about a quarter of that. The vertex search costs the
  number of vertices times a `k`-level lattice per parameter value, 18.8 s for
  4 vertices and 11 parameter values in the plane at 8 copies.
- Enumerating vertices costs `C(r, k)` linear systems for `r` faces; the
  default limit is 200,000 subsets and a larger problem raises an error.
- The factor family needs a centre in the base region (the vertex mean for the
  specific search, the prior mean by default for the global search); the
  distance family needs none but the unit of the distance is that of the
  coordinates (each offset moves by `d` times the length of its normal) and
  its first trial is the root mean square standard deviation of the reading
  error.
- A target that no non-empty region meets is refused for the specific search:
  the risk at the centre, or at the last non-empty region, is above it.
- The distance tolerance is in units of the root mean square reading standard
  deviation, so the result does not depend on the units; a negative distance
  is the inset of the faces as given (a redundant face that touches the region
  cuts the widened region), not the dilation; the factor needs a centre
  strictly inside the base region; vertex tolerances are relative to the extent
  of the region.
- Not covered: a target on the producer's risk or on the conditional
  consumer's risk, a guard band of a non-convex region, and a rigorous bound on
  the lattice error (only its estimate is reported).

## Verification evidence

`tests/test_risk_conformity_polyhedron_guard.py` (FX-14-GLOBAL-RISK), all at
4093 lattice points with 2 copies; the numbers come from the commands run for
this change:

- FX-14-GLOBAL-RISK at one component (process N(10, 1), tolerance [8, 12],
  `u = 0.25`): the stored consumer's risk 0.0001946147747 gives the factor
  0.7500002 and the distance 0.4999996 (the acceptance [8.5, 11.5] is the
  factor 0.75 and the distance 0.5), the producer's risk at the root 0.1003043
  against the stored 0.1003044463 (difference 1.2e-7); the stored 0.008006084834
  gives the factor 1.0000006 with the producer's risk 0.0148507 against the
  stored 0.01485088421; the slopes are 0.00411 in the factor and -0.00205 in the
  distance, the reported error of the consumer's risk 1.1e-9 and the parameter
  errors 2.6e-7 and 5.1e-7; the target 0.012 gives the factor 1.0486.
- A quadrilateral in the plane, target 0.03: factor 0.86487, consumer's risk
  0.0300000, producer's risk 0.17327, reported error 2.4e-4, parameter error
  1.4e-3, against 0.86454 by the same search on `engineering.risk.region_global_risks`
  (difference 3.3e-4, 0.23 of the parameter error). The consumer's risk rises
  and the producer's falls over the factors 0.5, 0.8, 1.1 (0.00223, 0.0205,
  0.0892 and 0.414, 0.213, 0.0662) and the distances 0.5, 0.0, -0.4 (0.00474,
  0.0592, 0.174 and 0.354, 0.104, 0.0190). 25,000 seeded items at the root:
  consumer's risk 0.03044 (standard error 0.00109), producer's risk 0.17452
  (0.00240) against 0.17327.
- Boxes: in two components the factor 0.9359003 equals the root of the same
  risk by the same Brent search on `engineering.risk.normal_box_probability` on the vector
  `(y, q)` (difference -5.5e-10); in three components the consumer's risk from
  those probabilities at the root is 0.01 + 6.4e-9 (factor 0.89159). The
  assembly of `engineering.risk.lot_global_risks` uses the order `(q, y)` and so a
  different lattice: its consumer's risk at the same root is 8.0e-5 away, which
  is the rule error and is the reason for comparing roots with the
  `(y, q)` assembly.
- Specific risk: for an interval with prior N(10, 1), error variance 0.0625
  and target 0.05 the factor and the distance equal a Brent search on the
  closed-form endpoint risk within 1e-9; for the quadrilateral and target 0.05
  the factor is 0.4930657 with boundary risk 0.0500000 against 0.4930636 for
  `engineering.risk.guard_banded_region` (difference 2.1e-6) and the worst vertex
  (-0.239599, -0.239599) against its boundary point (-0.239595, -0.239595);
  16 seeded points on the edges give at most 0.0447 against 0.0500; for a
  tetrahedron in three components five seeded interior points stay below the
  largest vertex risk and the centroid below half of it.
- Vertices: a cube has 8 exact corners, an octahedron with a redundant face 6,
  a simplex 4, an interval 2; the 3-4-5 triangle moved inward by its inradius 1
  has the single vertex (1, 1) within 1e-9 and is empty at 1.01; a strip, a
  quadrant, a slab and a half line are refused as unbounded.
