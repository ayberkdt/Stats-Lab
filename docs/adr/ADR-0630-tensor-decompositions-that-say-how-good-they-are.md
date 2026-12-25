# ADR-0630: Tensor decompositions that say how good they are

- Status: Accepted
- Date: 2026-12-23
- Builds on: ADR-0624, ADR-0629

## Context

The library had a train by interpolation, a Tucker form and a canonical form. Missing
were decompositions for large tables with small ranks, for tables with missing or wrong
entries, for nonnegative parts, for very fine grids, and a tree instead of a chain. Each
one needs an answer to the question whether it has succeeded.

## Decision

1. `train_decomposition` returns a train together with its error. Random vectors are an
   option; the part that they have not found is kept and measured, so that the error does
   not depend on chance.
2. The Tucker form can be improved in further passes, and it reports limits.
3. The canonical form has a nonnegative variant. Its error is now the norm of a
   difference that is formed. The old formula lost half of the digits and could not show
   errors below `1e-8`.
4. Functions and operators on grids with `2^L` points are written in binary digits.
5. The pivots of the interpolation become smaller when the test at random entries
   fails. With thirty indices the errors of the bonds added up to several times the
   tolerance, and the method did not converge although the ranks were small.
6. A train can be fitted to scattered entries, with weights and with a loss that ignores
   wrong entries. Some entries are kept back. Success needs four things: a small error at
   them, twice as many entries as unknowns, enough entries for every value of every
   index, and a second fit from disturbed cores that ends at the same table.
7. The hierarchical Tucker form is provided for complete tables, to compare its ranks
   with those of a train. It has no algebra of its own.

## Measurements

- 100 random tables with three to five indices, ranks one to three and five times as many
  random entries as unknowns: all were found, and no claim was false. Two hundred tables
  with too few entries: no success was claimed (`benchmarks/tensor_targets.py`).
- The first version found 89 of them, and one of its claims was false: a part of the train
  vanished at all known entries, and 3 % of the other ones were wrong. This is the reason
  for the second fit in point 6.
- One table had an error of `1e-7` at the entries that were kept back and of 5 % over
  all. The train had too many unknowns for the number of entries. This is the reason for
  the second condition in point 6.
- With a tenth of the entries wrong by several times the size of the table, the robust
  fit found all wrong entries and no other in eight of eight cases.

## Consequences

- The search for a train from scattered entries is a problem with local minima. More
  starts help, and time is the price.
- `canonical_decomposition` needs a little more time per sweep and shows small errors.
- Rank growth by one in all bonds together is simple. Tables with very different ranks
  are reduced at the end.
