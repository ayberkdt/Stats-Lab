# ADR-0338: Lot risks for polytope regions with a reading error shared by the items

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`engineering.risk.regions.polytope_lot` gives the consumer's and producer's risks of a
lot of items with polytope tolerance and acceptance regions as products over
independent items, and states that a shared calibration error across items is
not supported. `engineering.risk.lot.common_error` handles a shared error for
scalar items by conditioning. A lot of items with polytope regions read with
one instrument whose error is common to every reading was not covered.

No source was read for this change. The single-item probabilities are those of
`engineering.risk.regions.polyhedron` and are called unchanged. The conditioning on the
shared error, the tensor Gauss-Hermite evaluation in the whitened error, the
averaging of the lattice errors and the comparison of two orders are derived
here. The pivoted Cholesky factorisation is classical and was not read.

## Decision

1. **New module `engineering.risk.regions.polytope_lot_shared`**, standard library
   only, reusing `polytope_lot_risks`, `polyhedron_global_risks`, `Polyhedron`
   and `PolytopeLotItem`; it changes no existing module. Public names,
   exported from `uncertis.engineering.risk`: `polytope_lot_risks_shared_error` and
   `SharedErrorPolytopeLotRisks` [EQ-MEAS-CONF-140].
2. **Conditioning.** Every reading is `y_i = q_i + e_i + u` with one `u ~ N(0,
   Su)` of the dimension `k` of the items (so all groups must have one
   dimension). Given `u` the items are independent and the acceptance polytope
   is moved by `-u`; `P(accept) = E_u[prod pa_i(u)]`, `P(accept and conform) =
   E_u[prod pj_i(u)]`, `P(conform) = prod pc_i`, and the risks are differences.
   The result is not what independent items with the variance of `u` added to
   the reading error give, and the tests show the difference.
3. **Quadrature.** `Su = F F'` by a pivoted Cholesky factorisation with a
   rank threshold of `1e-12` times the largest diagonal element, and a matrix
   is accepted as positive semidefinite when the remaining Schur complement is
   below that threshold; a matrix near it is decided by the threshold, so no
   test sits near it. The expectation over `u = F z` is a tensor product of the
   probabilists' Gauss-Hermite rule of `uq.modeling.gauss_hermite` with `order`
   nodes per direction, each node calling `polyhedron_global_risks` for each
   group with the moved acceptance polytope [EQ-MEAS-CONF-141]. The integrands
   are smooth and not polynomial, so the rule is not exact and no bound is
   claimed.
4. **Limits.** The rank of `Su` is at most 3 and the number of single-item
   calls, `G (order**r + (order - 1)**r)` for `G` groups, is at most 1000,
   because the cost of a tensor rule grows as
   `order**r` and each call costs from a fraction of a second to seconds; the
   dimension `k` of the items is not limited by this. `order` is 2 to 30.
   Refusals are `ValueError` with a message that says what was refused. With
   `Su = 0` the result is that of `polytope_lot_risks` (the same calls).
5. **Two errors, reported separately.** The rule is run at `order` and at
   `order - 1`; the values at `order` are returned, and the absolute
   differences of the acceptance probability, the joint probability and the
   two risks are reported as the quadrature error, a heuristic indication of
   the error of the lower order, not a bound. The lattice error is the
   quadrature average of the first-order node errors of [EQ-MEAS-CONF-131]
   (node errors are not combined in quadrature, since the lattice copies of
   different nodes are correlated). Neither is a bound.

## Consequences

- The cost is `G (order**r + (order - 1)**r)` single-item evaluations (`G`
  groups), which is seconds to minutes for two or three components; the
  lattice
  parameters are those of the single-item routine.
- A shared error with a different law, a correlation of the true values between
  items (an exchangeable correlation with polytope regions) and non-convex
  regions are not provided.
- The sentence in `engineering.risk.regions.polytope_lot` that a shared calibration
  error is not supported still holds for that module; it now has a pointer
  to this one in the guide.

## Verification evidence

`tests/test_risk_conformity_polytope_lot_shared.py` (no roadmap fixture). The
numbers below come from the commands run for this change.

- `Su = 0` (two components, a triangle with a widened triangle, three items)
  equals `polytope_lot_risks` field by field with exact equality.
- One component, interval regions (4 items, process N(10, 0.5^2), tolerance
  [9, 11], acceptance [9.2, 10.8], reading error 0.25, shared error 0.2),
  order 8 against `lot_risks_common_error`: consumer's risk 0.0133994204 against
  0.0133994825, producer's 0.3819565659 against 0.3819566380, `P(accept)`
  0.4614909370 against 0.4614909269 (all within the asserted 1e-7). The same lot
  with the variance of the shared error added to the reading error has
  consumer's risk 0.0139998 and `P(accept)` 0.45691, so the shared error is
  not that.
- Quadrature estimate: order 3 against order 8, the estimate of order 3 is
  above its true difference to order 8 and below 20 times it; at order 8 the
  estimates of the four quantities are below 1e-6.
- Rotated boxes in two components against one-dimensional normal terms with
  the test's own Simpson rule (120 panels over the shared error, the result
  equal to 360 panels to 1e-15 in the case tried), 4093 points with 2 copies:
  a shared error of rank one along 0.4 rad with the items rotated by 0.6 rad
  (3 items, order 5), and a full rank `Su` rotated with the boxes (2 items,
  order 4). The window of each quantity is `4 * reported lattice error + 2 *
  reported quadrature error + 1e-6`. In both cases the added-variance
  shortcut's `P(accept)` is asserted to lie outside the window of `P(accept)`;
  in the full rank case the order
  4 window is 2.8e-4 and the shortcut is further from the exact value than
  that (the reviewer measured 4.5e-4) and the module is 4e-6 from the exact value (at order 3
  the window was 1.8e-3, wider than the shortcut's offset, which is why the
  order was raised). The lattice of 2 copies on rotated boxes is noisy: the
  joint probability of one rotated item without a shared error was measured
  off its exact value by 9.3e-5 against a reported error of 1.06e-4.
- A seeded simulation of 25000 whole lots (seed 20261203) agrees with order 8
  within four Monte Carlo standard errors for `P(accept)`, `P(conform)` and the
  consumer's risk.
- A shared variance of 1e300 and of 1.7e308 (order 2) gives rank 1 and
  `P(accept)` below 1e-12, not the result for no shared error; a matrix is
  divided by its largest absolute entry before the symmetry test, so `((1e-12,
  9e-13), (0, 1e-12))`, `((1e-8, 9e-13), (0, 1e-8))` and `((1e12, 9e11), (0,
  1e12))` are refused as not symmetric. Seventeen groups at order 30 in one
  direction (1003 calls) are refused.
- Refusals: a matrix of the wrong size, not symmetric, not positive
  semidefinite, with `nan` or infinite entries or a boolean, an order outside
  2 to 30, a rank of 4, order 10 and 11 in three directions, unlike dimensions,
  an empty lot.
- Not checked: a published table (none was read), lots with more than two
  components of the shared error against an independent route, and the
  platform dependence of the lattice noise beyond the stated windows.
