# ADR-0177: Incomplete blocks, Graeco-Latin squares, constrained mixtures and run sheets

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 07 of the measurement roadmap lists blocking designs, mixtures
with component bounds and an exported plan among the physical-experiment
tools. `measurement.design.blocking.protocols` has randomized complete blocks, cyclic Latin
squares and the protocol and randomization records (ADR-0168), and
`measurement.design.factorial.mixtures` has simplex designs with lower bounds only through
pseudo-components. Four items were not started: balanced incomplete block
designs, Graeco-Latin squares, mixtures with lower and upper bounds, and a
run sheet a person can fill in. The parity example FX-07-NIST-EDDY was
already reproduced by `measurement.design.factorial.two_level.two_level_effects`.

## Decision

New module `measurement.design.blocking.incomplete_blocks` (layer 5), standard library only:

1. **Balanced incomplete block designs** [EQ-MEAS-DOE-015] to
   [EQ-MEAS-DOE-017].
   - `check_bibd` tests, by enumeration, that no treatment repeats in a
     block, block sizes and replications are equal, every pair occurs
     `lambda` times, the blocks are incomplete, `b k = v r` and
     `r (k - 1) = lambda (v - 1)`; it names each violation.
     `bibd_parameters` derives `r` and `b` from `(v, k, lambda)` and tests
     integrality and Fisher's inequality.
   - Exact constructions: `all_subsets_bibd`, `cyclic_bibd` (base block
     developed mod `v`, accepted only when the result is a BIBD),
     `difference_set_bibd` for the listed `(v, k, lambda)` = (7, 3, 1),
     (7, 4, 2), (11, 5, 2), (13, 4, 1), (15, 7, 3), (19, 9, 4), (21, 5, 1),
     (23, 11, 5), and `affine_plane_bibd` for prime order.
   - `randomized_bibd` permutes blocks, relabels treatments and shuffles
     the order inside blocks from independent seeded streams; the record
     (method `balanced-incomplete-block/fisher-yates/v1`) is audited by
     `audit_blocks_ext_randomization`.
   - `analyze_bibd` and `analyze_bibd_plan` give the intrablock analysis:
     adjusted totals `Q_i`, effects `k Q_i / (lambda v)`, adjusted means,
     the adjusted treatment sum of squares, the F test and the efficiency
     factor `lambda v / (r k)`.
2. **Graeco-Latin squares** [EQ-MEAS-DOE-018], [EQ-MEAS-DOE-019].
   `orthogonal_latin_squares` builds `(i + j)` and `(2 i + j)` mod `n` for an
   odd prime `n`, and `c i + j` over GF(4) for `n = 4`; orthogonality is
   checked before return. Orders 2 and 6 are refused with the statement that
   no pair exists; every other order is refused as not constructed.
   `randomized_graeco_latin` permutes rows, columns and both symbol sets;
   `analyze_graeco_latin_square` gives the four-way analysis of variance
   (order at least 4).
3. **Constrained mixtures** [EQ-MEAS-DOE-020], [EQ-MEAS-DOE-021].
   `constrained_mixture_feasibility` tests `sum L <= 1 <= sum U` and reports
   tightened bounds; `constrained_mixture_design` and `extreme_vertices`
   enumerate the extreme vertices (free component as remainder, the others at
   a bound) in exact rational arithmetic; the design reports the vertex
   average and the centroids of the facets (faces one dimension below the
   region).
4. **Run sheets** [EQ-MEAS-DOE-022]. `run_sheet_rows`, `run_sheet_csv` and
   `run_sheet_markdown` export the randomization record of a protocol after
   auditing it, with the protocol fingerprint on every CSV row and in the
   Markdown header, plus blank columns for the actual setting, the response
   and notes.

## Consequences

- Randomization of a BIBD reaches only designs isomorphic to the standard
  one, and of a Graeco-Latin square only the squares isotopic to the
  standard pair; neither is a uniform draw from all designs with the same
  parameters.
- The intrablock analysis treats blocks as fixed and ignores inter-block
  information; a BIBD whose analysis leaves no error degrees of freedom is
  refused. A noiseless response makes `F` a ratio of rounding errors; check
  `ss_error` against `ss_total` first.
- Not implemented: BIBD constructions beyond the three families (for
  example designs from finite fields of non-prime order, resolvable designs
  from other sources, group-divisible and partially balanced designs),
  recovery of inter-block information, Graeco-Latin squares of other orders
  (8, 9, 10, 12, ...), centroids of edges and of faces below facets, and
  volume centroids. The extreme-vertices construction credited to McLean and
  Anderson and the BIBD literature were not read here; the constructions are
  derived and enumerated, and the references cited are those already in the
  reference list.
- A run sheet records the intended order; it does not show that the
  experiment followed it. The module does not register its methods in
  `measurement.design.blocking.protocols.reproduce_randomization`; use
  `audit_blocks_ext_randomization`, which delegates the protocol methods.
- NIST eddy-current parity (FX-07-NIST-EDDY) is covered by
  `measurement.design.factorial.two_level.two_level_effects`; no new code was needed.

## Verification evidence

`tests/test_design_blocks_ext.py` (45 tests):

- FX-07-NIST-EDDY, each within half a unit of the stored last digit:
  coefficients `I 2.65875`, `A 1.55125`, `B -0.43375`, `C 0.10625`,
  `AB 0.06375`, `AC 0.12375`, `BC 0.14875`, `ABC 0.07125`; high-minus-low
  effects `A 3.1025`, `B -0.8675`, `C 0.2125`, `AB 0.1275`, `AC 0.2475`,
  `BC 0.2975`, `ABC 0.1425`; residual SD sequence computed
  `1.741062, 0.572724, 0.30429, 0.267371, 0.233408, 0.191213, 0.180312`
  against stored `1.74106, 0.572724, 0.30429, 0.267371, 0.233408, 0.191213,
  0.180312`. The effect is twice the coefficient.
- BIBD: the eight listed difference sets and the affine planes of order 2,
  3, 5 and 7 satisfy `b k = v r` and `r (k - 1) = lambda (v - 1)`; each
  non-zero residue is a base-block difference exactly `lambda` times; the
  3-subsets of 5 give `(5, 10, 6, 3, 3)`; the Fano plane has efficiency
  `7/9`; `(6, 3, 1)` and `(8, 3, 2)` are refused (non-integer `r` and `b`);
  a ring of four pairs and a base block `{0, 1, 2}` mod 7 are refused.
- Intrablock analysis on the 3-subsets of four treatments: efficiency
  `8/9`; `SS_E` and `SS_Trt(adj)` equal the exact rational least-squares
  residuals of the full model to relative 1e-12; a noiseless additive
  response recovers the effects to 1e-12 with `SS_E < 1e-12 SS_T`; a
  block-only response gives zero adjusted effects while the raw means
  differ by more than 3.
- Randomization: determinism per seed, BIBD conditions kept, digest equal to
  an independent `hashlib` SHA-256, an edited order and a re-hashed edited
  order fail the audit.
- Graeco-Latin: orthogonal Latin pairs for orders 3, 4, 5, 7, 11, 13; the
  order-4 squares equal the rows derived by hand from `x^2 = x + 1`; orders 2
  and 6 refused with the nonexistence message and 1, 8, 9, 10, 12 refused as
  unsupported; 32 seeded randomizations stay orthogonal; the order-5 `SS_E`
  equals the exact residual of the full model (8 error degrees of freedom).
- Mixtures: bounds `[0, 0.5]` give the three edge midpoints; `[0, 0.6]` give
  six vertices, centroid `(1/3, 1/3, 1/3)` and facet centroids
  `(0, 0.5, 0.5)` and `(0.6, 0.2, 0.2)`; four cases (three to five
  components) equal an independent exact enumeration of all active-bound
  solutions; infeasible, inverted and out-of-range bounds are refused;
  `0.1 + 0.2 + 0.7` is exactly one.
- Run sheets: CSV round trip with the fingerprint equal to an independent
  SHA-256 of the canonical JSON on all 21 rows; Markdown header and 21 table
  rows with an escaped `|`; an amendment changes the fingerprint and keeps
  the runs; block, Latin and Graeco-Latin layouts; a missing, edited or
  unknown-method record is refused.
