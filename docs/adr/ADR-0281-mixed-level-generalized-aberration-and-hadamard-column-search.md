# ADR-0281: Mixed-level generalized aberration and a search for nonregular minimum-aberration designs

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.factorial.word_length_pattern` computes the J-characteristics, the generalized
word-length pattern and the generalized resolution of two-level designs. A
design with three-level or four-level factors, or a mixture of levels, had no
such pattern, and no routine constructed a nonregular two-level design of
small aberration: the regular fractions have `measurement.design.factorial.two_level.minimum_aberration`,
and the Plackett-Burman design of `FX-07-PB12` was available only as one fixed
matrix.

No source was read for this change. The pattern from orthonormal contrasts,
the Paley and Sylvester constructions and the character argument for regular
fractions are classical and were not read; every other formula is derived here
and checked by an independent route in the tests.

## Decision

1. **New module `measurement.design.factorial.mixed_aberration` (layer 5)**, standard library only.
   It changes no existing module; the public names are exported from
   `uncertis.measurement.design`:
   - `orthonormal_contrasts`, `mixed_word_length_pattern` and
     `MixedWordLength`: the pattern `A_s = n^-2 sum_S sum_a J_{S,a}^2` from
     orthonormal contrasts (orthogonal polynomials by default, user contrasts
     checked for orthonormality), with the strength [EQ-MEAS-DOE-100];
   - `mixed_exact_pattern`: the same pattern as exact fractions from the
     coincidence of runs, `A_s = n^-2 sum_{i,i'} e_s(w_1, ..., w_k)` with
     `w_j = s_j [x_ij = x_i'j] - 1` (derived here), which proves the
     invariance to the contrasts and to level labels and gives the total
     identity `n^2 (1 + sum A_s) = prod s_j sum m_g^2` [EQ-MEAS-DOE-101];
   - `hadamard_matrix`, `is_hadamard` and `hadamard_columns`: Sylvester,
     Paley I, Paley II and doubling constructions, each verified by
     `H H' = N I` before it is returned, and the candidate columns after
     normalizing one column to ones [EQ-MEAS-DOE-102];
   - `column_subset_pattern`, `minimum_aberration_hadamard` and
     `HadamardSearch`: the pattern of chosen columns by XOR and popcount,
     the exhaustive search over subsets with the table of distinct patterns
     and their counts, and a swap search with random restarts
     [EQ-MEAS-DOE-103, EQ-MEAS-DOE-104].
2. **Two levels reduce to the existing pattern.** The single contrast of a
   two-level factor is `-1, +1`, so the mixed-level pattern equals
   `generalized_word_length_pattern`; the two codes are tested to be equal as
   fractions.
3. **For a regular `p`-level fraction the pattern counts every nonzero word
   of the defining subgroup, not the pairs `{w, 2w}`.** `A_s` is therefore
   `p - 1` times the ordinary word count of length `s` (twice it for three
   levels, four times for five). For two levels the two counts agree. The
   definition is kept because it is the one for which the pattern equals the
   sum of squared J-characteristics.
4. **The search is over column subsets of one given Hadamard matrix.**
   Column permutations and sign changes do not change the pattern, so a
   subset is the unit. The exhaustive search is exact for the matrix given;
   the swap search is a heuristic with no guarantee. Only one Hadamard matrix
   per order and construction is built here, so the nonregular designs of
   order 16 that do not come from the Sylvester matrix are reachable only by
   passing such a matrix in.

## Consequences

- The mixed-level contrast route is limited to 12 columns by default; the
  exact form has no limit on the number of columns and costs `n^2 k^2`.
- A level that never occurs in a column is a level only when `levels` is
  given; otherwise the number of levels is the largest code plus one.
- The 16-run Sylvester columns give only regular fractions, so for order 16
  the search reproduces `measurement.design.factorial.two_level.minimum_aberration` and does not
  find a nonregular design. Nonregular minimum-aberration designs come from
  orders 12, 20, 24, 28 and 36 with the matrices built here.
- The swap search matched the exhaustive minimum in all 15 small cases
  checked with six restarts, which is evidence and not a guarantee. For orders
  28 and 36 the optimum is not known here.
- Not covered: generalized resolution for mixed levels, a search over
  mixed-level designs, Hadamard matrices of order 16 other than Sylvester,
  designs with run sizes that are not Hadamard orders, and a search that uses
  the equivalence classes of Hadamard matrices to avoid repeated work.

## Verification evidence

`tests/test_design_mixed_aberration.py` (`FX-07-PB12` for the cyclic matrix,
the other oracles without a roadmap fixture):

- Pattern from orthogonal polynomials against a naive enumeration with
  Helmert contrasts on five designs (3^(4-2); 12 runs with levels 2, 3, 2, 2;
  two random designs with levels (2, 3, 4) and (3, 3, 2, 4); five runs with
  repeated rows): largest gap 3.6e-15. Exact fractions against the contrast
  form: 2.7e-15. Random level permutations: fractions equal. Random orthogonal
  rotations of the contrasts of every factor: 8.9e-16.
- Two levels equal `measurement.design.factorial.word_length_pattern` (fractions) for six columns
  of `FX-07-PB12` and for a random 8-run, 5-column design.
- Regular fractions against the words of the defining subgroup found by
  scanning `GF(p)^k`: `3^(4-2)` A = (0, 0, 8, 0); `3^(5-2)` A_3 = 2, A_4 = 6;
  `3^(6-3)` A_3, A_4, A_5 = 8, 6, 12; `5^(3-1)` A_3 = 4. Total identity equal
  on five designs (729, 288, 240, 648, 54).
- Hadamard matrices of orders 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40 and
  44 pass a plain `H H' = N I` check; Sylvester entries equal
  `(-1)^popcount(i & j)`; `FX-07-PB12` with a constant column is Hadamard.
- Exhaustive 12-run search, `k = 3 .. 8`, for the cyclic and the Paley matrix
  equals a direct enumeration of column products (minimum, optimal count and
  the whole table); `k = 5`: minimum (0, 0, 10/9, 5/9, 0) in 396 of 462
  subsets, the other 66 with A_5 = 4/9. Sixteen runs, `k = 4, 5`, equal the
  enumeration; `k = 5 .. 8` equal `measurement.design.factorial.two_level.minimum_aberration(k,
  k - 4)` (for `k = 8`, (0, 0, 0, 14, 0, 0, 0, 1)). Projections of the
  12-run five-column result onto three and four columns have A = (0, 0, 1/9)
  and (0, 0, 4/9, 1/9); every four-column projection of the 16-run
  five-column result is a full factorial. All twelve normalizing columns give
  the same table of patterns for `k = 5`.
- Swap search with six restarts and seed 3 equals the exhaustive minimum for
  orders 12 (`k = 3 .. 9`), 16 (`k = 4 .. 9`) and 20 (`k = 5, 6`, minima
  (0, 0, 2/5, 1/5, 0) and (0, 0, 4/5, 23/25, 8/25, 4/25)); one restart is
  never below the optimum and is repeatable by seed.
