# ADR-0253: Split-plot optimal design and the aberration of nonregular two-level designs

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.split_plot.layout` and `measurement.design.blocking.kenward_roger` analyse split-plot layouts, and
`measurement.design.factorial.two_level` gives the word-length vector and minimum aberration of the
regular `2^(k-p)` fractions. Two questions had no tool: which split-plot
layout to run when the whole-plot variance ratio is known, and how to rank
two-level designs that are not regular fractions, such as the 12-run
Plackett-Burman design (`FX-07-PB12`), whose aliasing is partial and has no
defining relation.

No source was read for this change. The split-plot information is derived
here from generalized least squares with a block-diagonal covariance. The
J-characteristics, the generalized word-length pattern and the generalized
resolution are classical definitions that were not read; they are labelled so
in the registry and checked by direct enumeration. The paper cited for the
split-plot structure (`REF-JONES-NACHTSHEIM-2009`) was not read either.

## Decision

1. **A new module `measurement.design.split_plot.d_optimal` (layer 5)**, standard library
   only, exported from `uncertis.measurement.design`:
   - `split_plot_model_matrix`, `split_plot_information` and
     `split_plot_d_criterion`: the information `X' V^-1 X` with
     `V = I + eta Z Z'` in the closed form `X'X - sum_j eta / (1 + k_j eta)
     s_j s_j'` [EQ-MEAS-DOE-080] and its log-determinant, equal to the
     completely randomized criterion at `eta = 0` [EQ-MEAS-DOE-081];
   - `split_plot_coordinate_exchange` and `SplitPlotExchangeResult`: a seeded
     coordinate exchange over candidate levels with hard-to-change factors
     constant within a whole plot, best of several starts
     [EQ-MEAS-DOE-082].
2. **A new module `measurement.design.factorial.word_length_pattern` (layer 5)**, exported from
   `uncertis.measurement.design`: `j_characteristic` [EQ-MEAS-DOE-083],
   `generalized_word_length_pattern` with `GeneralizedWordLength` (exact
   fractions, generalized resolution, strength), `compare_aberration` and
   `minimum_aberration_index` [EQ-MEAS-DOE-084], and
   `projection_aberration_ranking` with `ProjectionAberration`
   [EQ-MEAS-DOE-085].
3. **The variance ratio is an input**, not estimated; the models are the main
   effects, with two-factor products, or second order.
4. **The pattern is compared as exact fractions** (denominator `n^2`), so the
   lexicographic order has no tolerance.
5. No existing module is changed except `measurement.design.__init__`.

## Consequences

- The information costs `O(n p^2)`, with no `n x n` matrix. The exchange
  re-evaluates the whole information for each trial, so a sweep costs
  `O(levels (n q) n p^2)`; the tests use at most 16 runs and 10 terms (a
  second-order search of 5 starts takes about 0.4 s). Larger layouts were not
  timed.
- The exchange is a local search. It reached the enumerated optimum in every
  small case tested, but one or two of twelve starts ended singular, and the
  optimum of a larger layout is not certified. The criterion is D only (no I,
  A or G criterion), and there is no split-split-plot or multi-stratum
  layout.
- The generalized pattern enumerates `2^k` subsets and is limited to 16
  columns by default. The ranking of projections is an enumeration of
  `C(k, m)` subsets (5000 by default); no search that constructs a nonregular
  minimum-aberration design is provided, only the comparison of given ones.
- Only two-level designs are covered; mixed-level generalized aberration is
  not.

## Verification evidence

`tests/test_design_split_plot_optimal.py` (23 tests, about 16 s). The roadmap
fixture `FX-07-PB12` supplies the 12-run design; every other oracle is
computed in the test by an independent route and named without the `FX-`
prefix.

- Information against a dense `X' V^-1 X` with `V` built as an `n x n` matrix
  and inverted by Gauss-Jordan elimination, 45 layouts (plot sizes (4, 4, 4),
  (2, 3, 5, 1), (3, 3, 3, 3, 2), three models, ratios 0, 0.3, 1, 5, 250): largest
  relative gap `6.4e-15` (limit `1e-12`).
- Criterion at `eta = 0` against `log det X'X` by elimination for three
  models: relative `1e-12`; decreasing in `eta` over 0, 0.1, 1, 10; a design
  with fewer runs than terms gives `-inf`.
- Exchange against enumeration of every design on the grid. Three whole plots
  of two runs, one hard and one easy factor, levels `-1, 0, 1`, interaction
  model, 19683 designs: `eta = 0.5` optimum `5.5451774445` (48 designs),
  exchange `5.5451774445` (11 of 12 starts, one singular); `eta = 2` optimum
  `3.7125959808`, exchange `3.7125959808`; `eta = 0` optimum
  `6.9314718056` (the pooled criterion by `X'X`, 72 designs), exchange
  `6.9314718056` from all 12 starts. Two hard and one easy factor, two
  levels, main-effects model, 4096 designs, `eta = 1`: optimum
  `3.3479528671` (192 designs), exchange `3.3479528671` (10 of 12 starts).
  Hard factors constant within each whole plot; the same seed gives the same
  design. A second-order case of 16 runs reaches `14.8485271696` and its
  criterion equals the dense one to 1e-9.
- Pattern of `FX-07-PB12` against the exact fractions of a direct enumeration
  of all 2047 column products: identical; `J` is 0 for one and two columns
  (strength 2), `|J| = 4` for all 165 triples, equal to 12 times the `+-1/3`
  correlation of `FX-07-PB12` for every triple; generalized resolution
  `11/3 = 3.66667`; pattern `A_3 = 18.3333`, `A_4 = 36.6667`, `A_5 = A_6 =
  29.3333`, `A_7 = 36.6667`, `A_8 = 18.3333`, `A_11 = 1`.
- Projections of the 12-run design onto 3, 4, 5 and 6 columns: the counts of
  each pattern and the resolution equal the independent enumeration (165
  projections with `A = (0, 0, 1/9)`; 330 with `(0, 0, 4/9, 1/9)`; 396 and 66
  with `A_5 = 0` and `4/9` onto five columns; resolution 11/3 each).
- Regular fractions: the pattern equals `measurement.design.factorial.two_level.aberration_vector`
  and the resolution equals `FractionalFactorial.resolution` for seven
  fractions including signed generators; the minimum of the ordinary vectors
  over the six `2^(5-2)` fractions on base `A, B, C` equals that of
  `measurement.design.factorial.two_level.minimum_aberration(5, 2)`.
- Identity `sum_S J_S^2 = 2^k sum_g m_g^2`: exact for the 12-run design
  (24576), a six-run design with repeated rows and a `2^(7-3)` fraction. Row
  order and column signs leave the pattern unchanged; a full factorial has
  infinite resolution.
