# ADR-0495: Conformity risks of polyhedra and ellipsoids far in the tail

- Status: Accepted
- Date: 2026-12-07

## Context

ADR-0489 repaired the conformity risks that have a closed form or a series
of non-negative terms and listed what it left as it was: the specific risk
of a general polyhedron, still `1 - P` of a lattice estimate, and the
ellipsoid integral outside the equal-region case. Both were examined again
against references that do not use the routine under test: exact normal
tails for half-spaces, products of side probabilities for rotated boxes and
parallelepipeds, a radial integral of positive terms for polygons, and
Marcum's function as a series of modified Bessel functions for discs, each
with mpmath at two working precisions. Severity follows ADR-0481: P1 is a
wrong result reported as valid, P2 a loss of accuracy or a restriction that
is reported, P3 a documentation defect.

1. **`polyhedron_specific_risk` lost the risk of a general polyhedron in
   the tail (P1).** The risk was `1 - P` with `P` from a randomized lattice
   rule. On 64 regions (polygons with one to six near faces, parallelepipeds
   in two, three and four dimensions, prisms) 39 have a risk below `1e-6`
   that is a positive double. For 26 of them the routine returned `0.0`.
   A polygon with two near faces at ten standard deviations has the risk
   `1.865e-13` and returned `0.0`; a parallelepiped in three dimensions with
   the risk `1.108e-11` returned `7.85e-12`; one in four dimensions with
   `1.398e-10` returned `3.52e-13`.
2. **`risk_resolution` was below the error (P1).** In 11 of the 64 cases
   the error exceeded the stated resolution: by a factor of 840 for the
   polygon above and of 283 for the parallelepiped in four dimensions. A
   returned `0.0` carried the resolution `2.2e-16`.
3. **`polyhedron_global_risks` returned negative and wrong risks with a
   standard error of zero (P1).** The risks are differences of lattice
   estimates. A lattice of `N` points has no point in a region of
   probability below `1/N`; there the estimates agree to the last bit, the
   reported standard error is `0.0`, and the difference is rounding. For an
   interval rule (standard normal true value, error standard deviation
   `0.1`) with tolerance `|q| <= 6` and acceptance `|y| <= 6.5` the
   consumer's risk `1.874e-9` was returned as `8.29e-14` and the producer's
   risk `7.28e-17` as `-1.874e-9`, both with the error field `0.0`. With
   tolerance `8` and acceptance `7.5` the consumer's risk was `-6.17e-14`
   and the producer's `2.18e-14` against `8.347e-14`. With tolerance `3`,
   acceptance `6` and error standard deviation `0.4` the producer's risk
   was `-1.23e-6`.
4. **`ellipsoid_global_risks` with an acceptance region much wider than
   the tolerance region (P1).** With an acceptance ellipsoid five times
   the tolerance ellipsoid the producer's risk is the mass of a thin shell
   far outside the tolerance region. For three components the plain rule
   with a radial order of 6 and an angular order of 4 returned a producer's
   risk of `-0.0458` with `converged=True`, and `-1.19e-4` with a radial
   order of 12. With the default arguments the direct integral treated
   both risks alike, spent its node budget on rays that carry nothing, and
   stopped with `converged=False`, a producer's risk of `3.9e-7` and an
   error estimate of `2.2e-4`; the value computed now is `2.07e-21`. When
   the budget ran out on a disc the reported producer's risk was that of
   the fixed-node rule, `3.1e-6` for a risk of `8.4e-35` (reported with
   `converged=False`). Discs with the default arguments were already
   computed correctly.
5. **`region_global_risks` did not state its resolution (P2).** The nested
   rule of the planar regions truncates each normal variable at eight
   standard deviations, which omits up to `1.3e-15` per level, and takes
   the risks as differences. For two squares of half width `9` and `10`
   (error standard deviation `1`) the consumer's risk, below `1e-17`, was
   returned as `1.22e-15`. Nothing in the result or the documentation said
   that a value of that size is not resolved.
6. **A test of recorded digests failed under Python 3.11 (P3).** The
   builtin `sum` of floats is compensated from Python 3.12 on. Three of
   the sampling workloads whose digests were recorded under 3.12 or later
   therefore differ in the last bit under 3.11; the guard of the test named
   the platform only.

## Decision

1. **The complement of a polyhedron is integrated from positive terms.**
   With the law standardised and the faces written `u_i'z <= c_i` in the
   order of increasing `c_i`, the complement is the disjoint union of the
   pieces `{u_i'z > c_i, u_j'z <= c_j for j < i}`. The probability of piece
   `i` is `int_(t > c_i) phi(t) F_i(t) dt`, where `F_i(t)` is the
   probability of the earlier faces in the coordinates orthogonal to `u_i`
   given `u_i'z = t`: an interval of the line for `k = 2`, in closed form,
   and the same construction one dimension lower for `k = 3`. The outer
   integral is an adaptive Gauss-Kronrod rule (7 and 15 nodes) with a
   relative tolerance of `1e-12`. Every term is positive, so a small risk
   keeps its relative accuracy.
2. **When it is used.** The lattice difference is evaluated first. The
   face-wise value is computed when the resolution of the difference
   exceeds `1e-9` of the risk (`k <= 2`) or `1e-2` of it (`k = 3`), and it
   replaces the difference when its own resolution is the smaller. The
   threshold for `k = 3` is looser because the next evaluation is dearer.
   `risk_resolution` is then the estimated error of the face-wise integral
   plus its rounding. It is an estimate, not a bound, and the docstring
   says so.
3. **Four and more dimensions get two bounds.** The face-wise construction
   is correct for `k = 4` but took between 255 and 367 seconds per call on
   the four test regions, because one more dimension multiplies the cost by
   the number of faces times the nodes of an outer integral. For `k >= 4`
   the same test of the difference leads to `max_i Q(c_i) <= risk <= sum_i
   Q(c_i)`, with `Q` the normal upper tail of the standardised offsets
   (Boole's inequality and the largest single event). When the bounds are
   closer together than the resolution of the difference, or the difference
   lies outside them, the routine returns the upper bound with the distance
   of the bounds as `risk_resolution`. The bounds coincide to the digits
   that matter when one face carries the risk; with several faces at the
   same distance the upper bound overstates by the probability of the
   overlaps.
4. **Global risks of a polyhedron are held inside bounds that need no
   lattice.** The consumer's risk is at most `P(q outside T)`, the
   producer's at most `P(y outside A)`, and their difference equals the
   difference of those two probabilities. So each risk lies between
   `max(0, own - other)` and `own`. A value outside is moved to the nearer
   bound, so no risk is negative. When the upper bound of a risk is below
   `1/N` its reported error is the distance of its bounds; in at most three
   dimensions the two outside probabilities are then computed face by face
   and the other risk is that risk plus their difference. The smaller of
   two risks far in the tail is bounded, not computed: it is returned with
   an error field that covers it.
5. **The ellipsoid integral computes the smaller risk directly and the
   larger one from an exact difference.** `consumer - producer = P(accept)
   - P(conform)`, and both probabilities are series of non-negative terms.
   Only the smaller risk is integrated; the larger is the smaller plus the
   absolute difference when the error of the identity is at most a tenth of
   the target accuracy of the larger. The rays are taken in the order of
   decreasing mass, and a ray stops refining at an absolute floor of one
   hundredth of the radial tolerance times the running value over the
   number of rays. The result records for each risk whether every ray was
   finished. A difference that the plain rule makes negative is returned
   as zero with `converged=False`, and when the budget runs out the risk
   that was integrated directly is reported, not the difference of the
   fixed-node rule.
6. **`region_global_risks` states its resolution and returns no negative
   risk.** The docstrings of the function and of its result say that a
   risk carries an absolute error of up to about `5e-15` besides the error
   of the rule, that a risk not above that value is not resolved, and that
   `polyhedron_global_risks` bounds the same risk for a polygon. A
   difference that rounding makes negative is returned as zero. The values
   are otherwise unchanged.
7. **The digest guard names the Python version.** The test of recorded
   digests runs on Windows with Python 3.12 or later, the conditions under
   which the digests were recorded.

## Consequences

- Changed values. A specific risk of a general polyhedron in two or three
  dimensions changes wherever the lattice difference did not resolve it.
  In the tail this is the repair. For ordinary risks in the plane the
  value moves by the old lattice error, toward the exact value: over the
  ordinary cases of the review the largest absolute error fell from
  `9.7e-6` to `1.6e-15` for polygons and from `1.05e-4` to `7.3e-18` for
  parallelepipeds in three dimensions. Code that compared such a value to
  a stored number at a tolerance tighter than the old `risk_resolution`
  will see a difference.
- Cost. A call in three dimensions that takes the face-wise path took
  `1.57 s` on average against `0.75 s` (parallelepipeds) and `1.04 s`
  against `0.71 s` (prisms); in two dimensions the time is unchanged
  (`0.43 s` against `0.44 s`). The three-component ellipsoid case with a
  wide acceptance region took 42 s against 124 s on the same machine, and
  the wide discs use a quarter of the nodes (2480 to 2540 against 10280 to
  10340).
- `polyhedron_global_risks` no longer returns a negative risk, and its
  error fields are no longer zero where the lattice is blind. The
  probabilities `probability_accept`, `probability_conform` and
  `accept_and_conform` are still the lattice estimates, so the risks need
  not equal their differences.
- `ellipsoid_global_risks`: of sixteen stored cases outside the
  wide-acceptance regime fourteen are bit-identical before and after. One
  changes in the eleventh digit of the producer's risk
  (`7.807671080661932e-06` to `7.807671080639504e-06`) with fewer nodes
  (12220 to 7780); one changes in the node count only.
- Restriction, declared. For `k >= 4` a small specific risk of a general
  polyhedron is an upper bound, sharp only when one face dominates.
- Restriction, declared. The smaller of two global risks of a polyhedron
  far in the tail is bounded by its error field, not computed.
- Restriction, declared. `converged` of `ellipsoid_global_risks` covers
  the radial integrals, not the angular rule. In the three-component case
  the producer's risk is `7.9e-22`, `2.07e-21`, `2.30e-21` and `1.89e-21`
  at the angular orders 8, 10, 12 and 16, with `converged=True` at 8 and
  10 and `False` at 12 and 16 (node budget); `error_estimate` is
  `1.3e-13` in all four. A risk far below `error_estimate` is known in
  order of magnitude only.
- Restriction, declared. `region_global_risks` does not resolve a risk
  below about `5e-15`, and its cost grows with the size of the regions in
  units of the error standard deviation (0.3 s, 11 s and 108 s for squares
  of half width 2, 4 and 6 with error standard deviations 0.5, 0.2 and
  0.1).
- Not verified. The face-wise path for `k = 3` has references for boxes,
  parallelepipeds and prisms only; a general polyhedron in three
  dimensions with oblique faces that meet at a vertex near the mean has no
  independent reference. The stated resolution of the face-wise value was
  exceeded by the error in three of the 39 tail cases, by a factor of at
  most 2.1 (relative errors of at most `2.3e-13`).

## Verification

"Before" is the code preceding this record; the test files were run
against both trees. Failed counts include failed subtests.

| Check | Before | After |
|---|---|---|
| Specific risk, 39 regions with a risk below `1e-6`: returned `0.0` | 26 | 0 |
| Same regions, largest relative error: polygons, parallelepipeds in 2 and 3 dimensions, prisms | `1.0` in each family | `3.4e-13`, `1.3e-14`, `2.1e-14`, `8.7e-15` |
| Parallelepipeds in 4 dimensions, tail, largest relative error (upper bound returned) | `1.0` | `2.5e-11` |
| Polygon, two near faces at ten standard deviations, risk `1.865e-13` | `0.0`, resolution `2.2e-16` | relative error `3.6e-15` |
| Parallelepiped, 3 dimensions, risk `1.108e-11` | `7.85e-12` | relative error `4.3e-15` |
| Parallelepiped, 4 dimensions, risk `1.398e-10` | `3.52e-13` | relative error `2.5e-11`, resolution `3.2e-11` |
| 64 regions: error above `risk_resolution` | 11 | 3, by a factor of at most 2.1 |
| Ordinary risks, largest absolute error: polygons, parallelepipeds in 3 dimensions | `9.7e-6`, `1.05e-4` | `1.6e-15`, `7.3e-18` |
| Ordinary risks in 4 dimensions and prisms (lattice value kept) | `1.08e-4`, `2.0e-5` | the same numbers |
| Guide example, three components, six oblique faces, risk `3.95526e-4` (the last coordinate in closed form, the other two by a composite rule at three panel counts) | `3.8167e-4`, resolution `2.5e-5` | `3.955257e-4`; the guide now prints the conformance probability `0.999604` instead of `0.999618` |
| Global risks, interval, tolerance 6, acceptance 6.5, `u = 0.1`: consumer `1.874e-9`, producer `7.28e-17` | `8.29e-14` and `-1.874e-9`, error fields `0.0` | `1.873697e-09` and `0.0`, error fields `9.9e-11` |
| Global risks, tolerance 8, acceptance 7.5, `u = 0.1`: consumer `4.7e-23`, producer `8.347e-14` | `-6.17e-14` and `2.18e-14`, error fields `0.0` | `0.0` and `8.347223e-14`, error fields `1.2e-15` |
| Global risks, tolerance 3, acceptance 6, `u = 0.4`: producer `1.7e-17` | `-1.23e-6` | `0.0`, error field `2.5e-8` |
| Ellipsoid, three discs with acceptance radius 3, 4 and 6 times the tolerance radius, producer `3.1e-8`, `1.13e-10`, `5.7e-25`: largest relative error, nodes | `1.2e-14`, 10280 to 10340 | `1.2e-14`, 2480 to 2540 |
| Ellipsoid, three further discs, producer down to `1.27e-59`: largest relative error of producer and consumer | not run | `9.2e-15` and `6.3e-15`, `converged=True` |
| Ellipsoid, three components, acceptance five times the tolerance, defaults: time, `converged`, producer, error estimate | 124 s, `False`, `3.9e-7`, `2.2e-4` | 42 s, `True`, `2.07e-21`, `1.3e-13` |
| Same case, radial order 6 and 12 with angular order 4: producer, `converged` | `-0.0458` and `-1.19e-4`, `True` | `0.0` and `0.0`, `False` |
| Discs with `max_evaluations=300`, producer `8.4e-35` and `2.3e-42` | `3.1e-6` and `8.8e-6`, `converged=False` | at most twice the reference, `converged=False` |
| Ellipsoid, three discs with a narrower acceptance region: largest relative error of consumer and producer | not run | `1.9e-9` and `1.7e-13` |
| Planar squares of half width 9 and 10, `u = 1`: consumer below `1e-17` | `1.22e-15`, no statement | `1.22e-15`, documented as not resolved; `polyhedron_global_risks` returns a value with an error field below `1e-17` |
| `tests/test_assurance_polyhedron_tails.py` (26 tests) | 76 failed, 21 passed | 26 passed |
| `tests/test_assurance_ellipsoid_wide_acceptance.py` (4 tests) | 6 failed, 2 passed | 4 passed |
| Recorded digests under Python 3.11 | three workloads differ in the last bit | skipped with the reason |

The face-wise construction in four dimensions, before it was replaced by
the bounds, agreed with the exact risk of the four parallelepipeds to
between `2.2e-15` and `3.1e-14` relative; the bounds were chosen for the
cost alone.

## References

- [EQ-MEAS-CONF-081] for the specific risk of a polyhedral region, the
  face-wise complement and the two bounds; [EQ-MEAS-CONF-080] for the
  lattice rule and [REF-GENZ-BRETZ-2009] for its construction.
- [EQ-MEAS-CONF-082] for the global risks of a polyhedral acceptance
  region and the bounds that hold them.
- [EQ-MEAS-CONF-070] for the global risks of an ellipsoidal acceptance
  region; [EQ-MEAS-CONF-052] and [EQ-MEAS-CONF-050] for the nested rule of
  the planar regions.
- [REF-KRONROD-1965] and [REF-PIESSENS-QUADPACK-1983] for the adaptive
  Gauss-Kronrod rule of the outer integral.
- [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4] for the specific and global
  risks.
- ADR-0489 for the closed forms and series that precede this record and
  for the list of cases it left unchanged; ADR-0481 for the severity
  scale.
