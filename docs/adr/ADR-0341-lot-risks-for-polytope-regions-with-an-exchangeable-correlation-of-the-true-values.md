# ADR-0341: Lot risks for polytope regions with an exchangeable correlation of the true values

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`engineering.risk.regions.polytope_lot` gives the lot risks of polytope regions for
items that are independent of one another, and
`engineering.risk.regions.polytope_lot_shared` adds one reading error shared by every
item. A correlation between the true values of the items (a batch effect of
the process, which moves the tolerance probability as well as the acceptance
probability) was not covered for polytope regions.

No source was read for this change. The single-item probabilities are those of
`engineering.risk.regions.polyhedron`, called unchanged. The conditioning on the lot
effect, the tensor Gauss-Hermite evaluation and the two reported errors are
derived here, and the factorisation and the node rule are those of the
shared-error module (imported, not changed). The pivoted Cholesky
factorisation is classical and was not read.

## Decision

1. **New module `engineering.risk.regions.polytope_lot_exchangeable`**, standard
   library only. Public names, exported from `uncertis.engineering.risk`:
   `polytope_lot_risks_exchangeable` and `ExchangeablePolytopeLotRisks`
   [EQ-MEAS-CONF-142]. It imports the private `_factor` and `_nodes` and the
   limits of `engineering.risk.regions.polytope_lot_shared` and changes no existing
   module.
2. **Conditioning.** The true value of an item is `x_i = m_j + g + d_i` with
   one `g ~ N(0, Sg)` for the lot. Given `g` the items are independent with
   the mean shifted by `g`, so the single-item routine is called with the mean
   `m_j + g` and the polytopes unchanged. `P(accept)`, `P(conform)` and
   `P(accept and conform)` are expectations over `g` of products of
   single-item probabilities; the risks are differences. Unlike the shared
   reading error, `P(conform)` depends on `g`.
3. **Quadrature and limits** as in the shared-error module: rank of `Sg` at
   most 3, `G (order**r + (order - 1)**r)` single-item calls at most 1000,
   `order` 2 to 30, rank threshold `1e-12` times the largest diagonal element.
   With `Sg = 0` the result is that of `polytope_lot_risks`.
4. **Two errors, reported separately**: the difference between order and
   order - 1 (`quadrature_error_*`, now including the probability of
   conformity) and the lattice errors averaged with the quadrature weights.
   Neither is a bound.

## Consequences

- The cost is that of the shared-error module. Other correlation structures
  of the true values (other than one common lot effect, for example a
  correlation that differs between groups) and non-convex regions are not
  provided.
- `engineering.risk.regions.polytope_lot` says that a process correlation between
  items is not supported; that sentence holds for that module and a pointer to
  this one is proposed for the next edit of it.

## Verification evidence

`tests/test_risk_conformity_polytope_lot_exchangeable.py` (no roadmap
fixture). Numbers come from the commands run for this change (windows are
3 times the reported lattice error plus 2 times the reported quadrature error
plus 1e-7; the lattice error is 0 in one component).

- `Sg = 0` (two groups) equals `polytope_lot_risks` field by field with exact
  equality.
- One group of 2 items (mean 10.15, process variance 0.0625, reading variance
  0.0625, tolerance [9, 11], acceptance [9.2, 10.8], `Sg = 0.09`), order 5
  against the independent Simpson oracle: `P(accept)` 0.82106 against 0.82138,
  `P(conform)` 0.97127 against 0.97045 (windows 0.0027 and 0.0037).
- Two off-centre groups (3 and 2 items), order 9: `P(accept)` 0.417838
  against 0.417860, `P(accept and conform)` 0.413878 against 0.413899,
  `P(conform)` 0.798626 against 0.798603, consumer's risk 0.003961 against
  0.003961, producer's risk 0.384749 against 0.384704. With the sign of `g`
  flipped for the second group the oracle gives `P(accept)` 0.41087 and `P(accept
  and conform)` 0.40721, outside the windows (1.3e-4 and 1.3e-4). The second
  group is centred in its tolerance, so `P(conform)` is unchanged by the flip
  (asserted equal to 1e-12) and is not used for it.
- The same lot with `Sg` added to the process variance of independent items
  has consumer's risk 0.00528 against 0.00396 (asserted outside the window
  of 7e-6) and `P(conform)` 0.7736 against 0.7986.
- Quadrature estimate: order 5 against order 12, the actual difference is
  below twice the reported difference and the reported difference is above
  1e-4 for the three probabilities (order 5 reports 0.0037, 0.0033, 0.0037;
  order 9 reports 6e-5, 1.5e-4, 6.6e-5).
- Seeded simulation of 25000 whole lots (seed 20261203) agrees within four
  Monte Carlo standard errors for `P(accept)`, `P(conform)` and the consumer's
  risk.
- Refusals: nan, infinite, boolean, string, huge-integer and negative
  entries, a wrong size, an order out of range, an empty lot, unlike
  dimensions, a lattice parameter out of range, a rank of 4, three components
  at order 10 and seventeen groups at order 30.
- Not checked: more than one component of the lot effect against an
  independent route (only the call budget and the rank refusal), and a
  published table (none was read).
