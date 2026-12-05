# ADR-0267: A- and I-optimal split-plot designs and split-split-plot layouts

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.split_plot.d_optimal` (ADR-0253) searches D-optimal split-plot designs
for a known whole-plot variance ratio, and `measurement.design.split_plot.layout` and
`measurement.design.blocking.kenward_roger` analyse split-plot layouts with two error strata. Two
gaps were recorded: no criterion other than D (the trace of the inverse
information and the average prediction variance over the design region are
the usual alternatives), and no layout with three error strata (whole plot,
subplot, sub-subplot), where the subplot and the run errors are separate
variance components.

No source was read for this change. The criteria are derived here from
generalized least squares with a block-diagonal covariance; the definitions
of the A and I criteria and the expectation of a quadratic form are classical
and were not read, which the registry records say. The paper cited for the
split-plot structure (`REF-JONES-NACHTSHEIM-2009`) was not read either.

## Decision

1. **A new module `measurement.design.split_plot.ai_criteria` (layer 5)**, standard library
   only, exported from `uncertis.measurement.design`. The existing modules are not
   changed.
2. **A and I criteria** of a split-plot design for a known ratio:
   `split_plot_a_criterion` is `tr M^-1` and `split_plot_i_criterion` is the
   average prediction variance `tr(M^-1 R)` [EQ-MEAS-DOE-090], with `R` the
   exact moment matrix of the model terms over a box region
   (`region_moment_matrix`, `model_term_exponents`) [EQ-MEAS-DOE-091]. Both
   are those of a completely randomized design at ratio zero.
3. **A coordinate exchange for A, I or D**, `split_plot_criterion_exchange`
   with `SplitPlotCriterionResult`: the search of [EQ-MEAS-DOE-082] with the
   chosen loss minimized, best of several seeded starts, the I region being
   the box spanned by the candidate levels [EQ-MEAS-DOE-092].
4. **Three strata**: `split_split_plot_information` and
   `split_split_plot_d_criterion` give `X' V^-1 X` and its log-determinant in
   closed form for unbalanced layouts [EQ-MEAS-DOE-093];
   `split_split_plot_gls` and `SplitSplitPlotFit` give the generalized
   least-squares fit and `M^-1` [EQ-MEAS-DOE-094];
   `balanced_three_stratum_mean_squares` and `ThreeStratumMeanSquares` give
   the expected mean squares of the balanced three-way layout
   [EQ-MEAS-DOE-095].
5. **The two ratios are inputs**, not estimated. "Sub-subplot stratum
   absent" is implemented and tested in two ways: a zero subplot ratio
   (exactly the split-plot information) and one run per subplot (the
   split-plot information at `eta_w / (1 + eta_s)` divided by `1 + eta_s`).

## Consequences

- The exchange evaluates the whole information for every trial, as the D
  search does; three whole plots of two runs with three levels and twelve
  starts take about 0.07 s per criterion, and a second-order search of 16
  runs (four whole plots of four runs, one hard and two easy factors, five
  starts) about 1 s. Larger layouts were not timed.
- The exchange is a local search. In the two enumerated cases it reached the
  optimum of every criterion, but not from every start (for example 10 of 12
  starts at ratio 0.5), so several starts are needed; the optimum of a larger
  layout is not certified.
- The I criterion is the variance of the mean response over a box, not of a
  new observation; regions other than a box and weighted regions are not
  provided. The model is the intercept, main effects, two-factor products and
  squares.
- Only A, I and D are provided (no G, no weighted or compound criterion). The
  search covers two strata; there is no search for three strata, only the
  evaluation of given layouts.
- The expected mean squares are those of the balanced layout with one
  treatment factor per stratum and main effects only; interactions and
  unbalanced layouts have the information and the fit, but no closed-form
  expected mean squares.
- With estimated ratios the generalized least-squares standard errors are too
  small; no Kenward-Roger style correction is given for three strata.

## Verification evidence

`tests/test_design_split_plot_criteria.py` (24 tests, about 10 s). The
roadmap names no fixture for this package, so every oracle is named without
the `FX-` prefix and is recomputed by an independent route.

- A and I criteria against a dense generalized-least-squares computation
  (`V` built as an `n x n` matrix and inverted by Gauss-Jordan elimination,
  region moments from a three-point Gauss-Legendre rule): 45 full-rank
  layouts, three models, ratios 0 to 250, largest relative gap `1.5e-13`
  for both (limit `1e-12`). Region moments against the Gauss-Legendre
  average: gap `2.2e-16`. The 2^2 factorial: `A = 3/4`, `I = 5/12` exact.
  Monte Carlo check of `I`: `0.80161` (MCSE `0.00264`) against the exact
  `0.80092`.
- Ratio zero equal to `tr (X'X)^-1` and `tr((X'X)^-1 R)` for three models;
  both criteria increasing over the ratios 0, 0.1, 1, 10.
- Exchange against enumeration (designs counted up to the order of runs and
  whole plots): three whole plots of two runs, levels -1, 0, 1, interaction
  model, ratios 0, 0.5, 2, optima `A = 3/4, 9/8, 9/4`,
  `I = 1/3, 7/12, 4/3` and `D = 6.9314718056, 5.5451774445, 3.7125959808`,
  all reached; four whole plots of two runs, levels -1, 1, main model,
  ratios 0, 1, 4, optima `A = 3/8, 7/8, 19/8`, `I = 5/24, 13/24, 37/24` and
  `D = 6.2383246250, 4.0411000477, 1.8438754704`, all reached. The D optima
  of the first case equal those found over all 19683 ordered designs in
  ADR-0253.
- Three strata: information against the dense matrix for unbalanced layouts,
  largest relative gap `1.0e-15`; log determinant `6.5424069256` and
  `5.4497574486` against elimination (gaps `1.8e-15`, `4.4e-15`); the
  reduction at a zero subplot ratio exact and the one-run-per-subplot
  reduction to `4.2e-16`; the fit equal to the dense normal equations and
  noise-free data recovered to `1e-12`; a seeded simulation (3000
  replications) with the sample variances of the four coefficients within
  1.11 Monte Carlo standard errors of `sigma^2 M^-1`
  (`1.0209, 1.0519, 1.0073, 0.2871` against `1.0500, 1.0712, 0.9819, 0.2929`).
- Expected mean squares against the dense `tr(PV)` and `mu' P mu` for layouts
  of 16 and 36 runs, largest relative gap `4.6e-16`; the degrees of freedom
  equal `tr P` and add up to `a n s r - 1`.
- Lint and types: `ruff check`, `ruff format` and `mypy --strict` on the new
  module and the test file.
