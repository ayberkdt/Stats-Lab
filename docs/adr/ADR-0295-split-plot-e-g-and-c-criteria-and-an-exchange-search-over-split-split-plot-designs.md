# ADR-0295: Split-plot E-, G- and c-criteria and an exchange search over split-split-plot designs

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.split_plot.d_optimal` searches D-optimal split-plot designs and
`measurement.design.split_plot.ai_criteria` adds the A and I criteria and, for three error
strata, the information, the D criterion, the generalized-least-squares fit and
the expected mean squares of a given layout. Three other criteria of the
covariance of the fixed effects, the E criterion (the smallest eigenvalue of the
information), the G criterion (the largest prediction variance over a candidate
region) and the c criterion (the variance of a stated linear combination), had
no routine, and a search for a split-split-plot layout had none either. Both
were listed as not started in work package 07.

No source was read for this change. The three definitions are classical and
were not read; the split-plot forms and the exchange are derived here and
checked by independent routes in the tests.

## Decision

1. **New module `measurement.design.split_plot.egc_criteria`**, standard library only,
   built on the information of `measurement.design.split_plot.d_optimal` and the three-stratum
   criterion of `measurement.design.split_plot.ai_criteria`, which it does not change. The
   public names are exported from `uncertis.measurement.design`:
   - `split_plot_e_criterion`: `lambda_min(M)` of the information at a known
     variance ratio [EQ-MEAS-DOE-110];
   - `split_plot_c_criterion`: `c' M^-1 c` for a stated vector `c` over the
     model terms [EQ-MEAS-DOE-110];
   - `split_plot_g_criterion`, `SplitPlotGResult` and `region_grid`: the
     largest prediction variance over a candidate set (the grid of the levels
     by default), the point that attains it and the mean over the set
     [EQ-MEAS-DOE-110];
   - all three equal the completely randomized criteria at ratio zero
     [EQ-MEAS-DOE-111];
   - `split_split_plot_exchange` and `SplitSplitPlotExchangeResult`: a
     coordinate exchange for the D criterion of a layout with whole-plot,
     sub-plot and run factors and two variance ratios [EQ-MEAS-DOE-112].
2. **The G criterion is a scan of finite candidate points.** A continuous
   maximum would need a global optimizer of a quadratic form on a box. The scan
   is exact on the points given and reports where the maximum is; the guide
   advises comparing two grids.
3. **E is reported as the eigenvalue, not its inverse**, so a larger value is
   better, and a singular information gives a value of the order of the
   rounding error clamped at zero, not exactly zero.
4. **The exchange follows the existing split-plot search.** The draws, the
   order of the sweeps and the absolute gain threshold of `1e-12` are those of
   `split_plot_coordinate_exchange`, with one more stratum. With one run per
   sub-plot the `log det` equals that search at ratio `eta_w / (1 + eta_s)` less
   `p log(1 + eta_s)`, and the layout is the same when `eta_s = 0`.

## Consequences

- The search is local. In the enumerated cases the best of ten starts equals
  the optimum, but one case has only 2 of 10 starts reaching it, so a single
  start is not enough.
- The criterion is recomputed from scratch at every candidate move, which is
  affordable for the small layouts of the tests and slow for large ones; a
  rank-one update of the information is not implemented.
- Only the D criterion is searched over split-split-plot layouts. An exchange
  for E, G or c over split-plot or split-split-plot layouts, a continuous
  region for G and closed-form mean squares of unbalanced split-split-plot
  layouts remain open in work package 07.
- Ties at `eta_s > 0` can make the returned layout differ from the split-plot
  search with the same seed, with the same `log det`.

## Verification evidence

`tests/test_design_split_plot_further_criteria.py` (no roadmap fixture, every
oracle recomputed by an independent route; 20 tests):

- The information `X' V^-1 X` from a dense covariance inverted in rational
  arithmetic for four designs of 12 runs in four whole plots (seeds 11, 3, 12
  and 14 of the test generator; interactions, quadratic and main-effects
  models) and ratios `0, 1/2, 3/2, 7`: the E criterion against a cyclic Jacobi
  eigenvalue routine of the test, largest relative gap `1.1e-15`; the c
  criterion against the exact solve, `2.4e-15`; the G criterion against the
  exact exhaustive scan of the 27 or 9 grid points (value, argmax and mean),
  `1.6e-15`.
- Ratio zero: E, c and G equal the criteria of the plain `X'X` with gaps `0`,
  `6.9e-16` and `5.0e-16`.
- `2^2` factorial in two whole plots: `lambda_min = 4 / (1 + 2 eta)`, 4 at
  `eta = 0` and 4/3 at `eta = 1`, at `1e-12`.
- Eigenvector contrast gives `1 / lambda_min` (gap `3.0e-15`), 20 random unit
  contrasts stay below it; the c criteria of the unit vectors add up to the A
  criterion; G equals the largest c criterion of the prediction contrasts on a
  25-point region; a finer grid never lowers G; the criteria are monotone in
  the ratio; singular designs give `inf` for c and G.
- Exchange against enumeration of every layout (seed 20261203, ten starts):
  optimum `3.178054` in 64 layouts (10 of 10 starts), `5.325957` in 128
  layouts (9 of 10), `5.542569` in 8 layouts (2 of 10) and, with three levels,
  `0.256910` in 216 layouts (10 of 10); the best of the starts equals the
  optimum and the returned layouts have the dense `log det` and information.
- Reduction: with one run per sub-plot the `log det` equals the split-plot
  search less `p log(1 + eta_s)` within `1e-11` for three ratio pairs, two
  models and two seeds, with identical layouts and evaluation counts at
  `eta_s = 0`; the criterion itself obeys the same identity at `1e-11`.
- Refusals of a wrong contrast length, a zero or non-finite contrast, an empty
  region, negative or non-finite ratios, an unknown model, fewer than two
  levels and invalid sizes and counts.
