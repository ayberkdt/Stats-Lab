# ADR-0308: Graeco-Latin squares of orders 2 modulo 4 by a search for an orthogonal mate

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.blocking.mixture_crossover.graeco_latin_square` builds a Graeco-Latin
square of every order whose prime-power factors are all at least 3, by the
direct product, and refuses every order that is 2 modulo 4 (6, 10, 14, ...)
because the factor 2 has no orthogonal pair. For order 6 no Graeco-Latin
square exists (Tarry's result, quoted in the repository and not re-derived),
but orders 10 and 14 have them, and no construction for those was available.

No source was read for this change. Every statement the module makes about
mates is derived here, and each is checked by an independent route in the tests
except the `no_mate` verdict of the order-10 square 0 (22191 cover nodes),
which rests on the module alone; the only `no_mate` verdict that needs
backtracking and has an independent oracle is that of a randomly filled square
of order 6 with 32 transversals. The
exact-cover idea of Knuth's algorithm X, the equivalence between a mate and a
partition into transversals, cycle switching of Latin squares and the absence
of transversals of the cyclic square of even order are classical and were not
read; each is checked in the tests as stated below.

## Decision

1. **New module `measurement.design.blocking.orthogonal_mate_search` (layer 5)**, standard library
   only, reusing `is_latin_square`, `is_graeco_latin_square` and
   `graeco_latin_square`. It changes no existing module; the public names are
   exported from `uncertis.measurement.design`:
   - `enumerate_transversals` and `TransversalEnumeration`: the transversals
     of a Latin square by backtracking with bit masks, with the node count
     and a completeness flag [EQ-MEAS-DOE-120];
   - `find_orthogonal_mate` and `MateSearch`: an exact-cover search for `n`
     disjoint transversals covering every cell, with a node budget shared by
     both phases. The result is `found`, `no_mate` (the whole tree was
     explored, with the reason, including the case of a square without
     transversals) or `not_found_within_budget`; a budget stop is a status and
     never an exception [EQ-MEAS-DOE-121];
   - `latin_cycle_switch` and `random_latin_square`: cycle switches of two
     rows, which keep a Latin square, and a seeded walk of 200 of them from
     the cyclic square [EQ-MEAS-DOE-122];
   - `search_graeco_latin_square` and `GraecoLatinSearch`: a search over the
     squares `random_latin_square(order, seed=seed + k)`, `k = 0, 1, ...`;
     `graeco_latin_square_search` returns a stored pair for order 10 at once,
     searches the other orders 2 modulo 4 above 6, delegates the remaining
     orders to `graeco_latin_square`, refuses 2 and 6 and raises
     `OrthogonalMateNotFound` (not a `ValueError`) when a search found no mate.
2. **The pair of order 10 is stored as a constant**
   (`ORDER_10_LATIN`, `ORDER_10_GREEK`, from `search_graeco_latin_square(10,
   seed=0)`, square 1 of the sequence), and the tests rerun the search from the
   seed and from the stored square.
3. **Order 6 is only searched, not proved.** For each square tried the search
   over the transversals is exhaustive and finds no mate; the module reports
   `no_mate_among_squares_tried` and says that this is no statement about other
   squares. Tarry's result stays quoted.

## Consequences

- Order 14 was not found: the enumeration of the transversals of a seeded
  square of order 14 reached 662 transversals within 200000 nodes (1.5 s) and
  6136 within 2000000 nodes (11.6 s) without finishing, so the search returns
  `not_found_within_budget` and `graeco_latin_square_search(14)` raises
  `OrthogonalMateNotFound`. A square of that order has far more transversals
  than a pure Python listing handles, and the exact-cover step has not been
  reached for it. Orders 18 and above are likewise not searched in practice.
- The walk of cycle switches is not claimed to sample Latin squares
  uniformly, and at a prime order it stays in the isotopy class of the cyclic
  square (it is meant for the even orders 10, 14, ...); the number of squares with a mate is not estimated; the
  sequence from seed 0 is one reproducible sequence, and its second square has
  a mate.
- The existing refusals in `graeco_latin_square`, `mols` and
  `orthogonal_latin_squares` are unchanged; their messages say that the
  direct product does not apply, which stays true.
- Further work: orders 14 and above need a faster transversal listing or a
  structured start (a quasi-difference matrix, which was not read), and a
  proof for order 6 is outside this module.

## Verification evidence

Fixtures: no roadmap fixture applies; the oracles are named without the `FX-`
prefix. Test file `tests/test_design_orthogonal_mate_search.py` (20 tests),
run under Python 3.12 (pytest) and Python 3.11 (unittest).

- Transversals: the listing of the cyclic squares of orders 3 to 8 and of
  seeded squares of orders 5, 6 and 7 equals an enumeration over all
  permutations of the columns; the cyclic squares of orders 3, 5 and 7 have 3,
  15 and 133 transversals, and the cyclic squares of orders 2, 4, 6, 8 and 10
  have none.
- Mates: the finite-field squares of orders 3, 5 and 7 get a mate that
  passes `check_mols` with `n^2` distinct pairs; each Greek class of the
  pairs of orders 5 and 7 is in the listing of the transversals; the mate
  existence of seeded squares of orders 4 (12 squares), 5 (12 randomly filled
  squares, outside the isotopy class of the cyclic square, with and without a
  mate) and 6 (3) equals a row-by-row search over permutations of the symbols
  that uses no transversals; so does a randomly filled square of order 6 with
  32 transversals, 8 cover nodes and no mate.
- Order 6: 30 seeded squares all give `no_mate` with the exhaustive flag.
- Budget: 50 nodes, and 100 nodes beyond the enumeration of the order-10
  square (93786 nodes, 844 transversals), give `not_found_within_budget`; a
  budget equal to the nodes used gives `found`; order 14 with 100000 nodes
  gives `not_found_within_budget`.
- Order 10: the stored pair is Latin, has 100 distinct ordered symbol pairs
  each once and `check_mols` count 100; the search from seed 0 gives
  outcomes (`no_mate`, `found`) with 796 and 844 transversals and returns the
  stored pair; the stored first square has 844 transversals and the same mate;
  `analyze_graeco_latin_square` accepts the pair (63 error degrees of freedom,
  residual sum of squares below `1e-12` of the total for an exactly additive
  response).
- Cycle switches: each of 60 steps from the cyclic squares of orders 7 and
  10 gives a Latin square that differs from its predecessor in exactly the
  two rows switched.
