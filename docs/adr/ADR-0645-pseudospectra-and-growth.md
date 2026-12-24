# ADR-0645: Suprema over a line with a lower and an upper bound

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0643

## Context

For matrices far from normal the eigenvalues say little about growth and about the effect of small
changes. The usual quantities are suprema over a line: the pseudospectral abscissa, the distance to
instability, the largest gain, the largest norm of `exp(t A)`. Programs compute them by a search and
return one number. A search can miss a narrow peak.

## Decision

1. Every function returns `SpectralBounds` with a value at a point and an upper bound.
2. The search follows Burke, Lewis and Overton, but it decides nothing. The value is checked with the norm of
   the resolvent.
3. The upper bound covers the line with discs. The size of a disc comes from the norms of six powers of
   the resolvent, not only from the distance to the nearest singular matrix. For exponentials,
   intervals in time are halved until the bound is near the value.
4. The bounds hold up to an allowance for rounding errors, so they are called bounded, not proved.
5. `kreiss_constant` has a narrow lower bound only. Its upper bound is that of `transient_growth`.
6. The numerical range comes with an inner and an outer polygon.

## Measurements

100 random matrices with 2 to 7 rows, half of them far from normal, against searches on fine grids with
another library: both bounds contained the reference in every case in which the reference was found (it
missed two narrow sets). The campaign with 300 cases is in
`docs/research/groups-and-operators/verification.md`.

| Quantity | width of the bounds, median | longest time |
|---|---|---|
| growth of exponentials | `1e-3` | 1.1 s |
| abscissa | `8e-5` | 0.4 s |
| distance to instability | `1e-3` | 0.3 s |
| largest gain | `1e-3` | 0.2 s |
| growth of powers | `3e-13` | 0.01 s |

With discs from the first power alone a chain of eight states needed 9,151 discs; with six powers 115.

## Consequences

- The cost grows with the third power of the number of rows and with the number of discs. Some
  dozens of rows are practical.
- A smaller tolerance needs more discs next to the peak, about like its inverse root.
