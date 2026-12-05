# ADR-0347: Linear Gaussian model with structured source-graph errors, posterior, MAP and allocation design

- Status: Accepted (experimental APIs)
- Date: 2026-12-04

## Context

`uq.SourceLikelihood` builds the dense `n x n` covariance of a source graph
(`SourceGraph.covariance()`) and factors it, which costs `O(n^2)` memory and
`O(n^3)` time. `uq.source_graph_covariance` keeps the structure
`D + F W F^T` with a Woodbury solve, but it built the dense design matrix
(one column per observation-scope source instance, so `n x (n + s)`) before
splitting it, and its solve silently leaves the Woodbury route for the dense
matrix when an independent variance is zero. The inverse-problem and design
code had no model that used the structured covariance for the likelihood, the
posterior, the MAP point and the design score together.

No source was read for this change. The Gaussian formulas are classical and
were not read; the posterior is the one already registered as EQ-INV-LG-001
to EQ-INV-LG-004. The reduction to parameter space, the expected information
gain of a linear goal, the choice of the fixed gradient step and the
allocation search through the model's own covariance are derived here.

## Decision

1. **New module `uq.sources.linear_model`**, standard library only, layer 2.
   Public names exported from `uncertis.uq`: `LinearSourceModel`,
   `SourceData`, `LinearSourcePosterior`, `MapEstimate`, `GoalInformation`,
   `SourceAllocation`, `SourceAllocationSearch`, `search_source_allocation`,
   `shared_offset_model` (EQ-MEAS-SRC-024 to EQ-MEAS-SRC-028).
2. **Model.** `y = H theta + e`, `e ~ N(0, R)`, `R` a
   `SourceGraphCovariance`, `theta ~ N(m0, S0)`. Every use of `R^-1` is a
   structured solve; `ln det R` is the determinant lemma; the only dense
   matrices are `p x p`. Posterior precision `S0^-1 + H^T R^-1 H` costs `p`
   solves. `graph.covariance()` and `to_dense()` are never called (tested by
   patching both to raise).
3. **MAP.** A Newton step (exact for this model) or gradient iterations with
   the fixed step `1/L`, `L` the largest absolute row sum of the posterior
   precision. The gradient comes from the analytic score, central differences
   of the log posterior, or reverse-mode differentiation of the
   theta-dependent log posterior. For the reverse-mode route `R^-1 r` is
   written as `R^-1 y - (R^-1 H) theta` from solves done before recording,
   so the tape has `O(n p)` operations and no solve is differentiated. The
   result records method, gradient source, iteration and gradient counts,
   gradient norm and `converged`; a result with `converged = False` is
   returned as such.
4. **Refusals.** Data carry observation identifiers and are matched to the
   graph by content and order: shuffled or mismatched identifiers raise
   `ValueError` and are never reordered. A covariance with a zero independent
   variance is refused at construction (no dense fallback), and so is an
   independent variance below 1e-8 of the total variance of its observation:
   the Woodbury solve cancels terms of size `1/d`, and with `D = (d0, 1, 1)`,
   one shared offset of variance 1, `H = 1`, prior `N(0, 1)` and
   `y = (1, 2, 0.5)` (exact posterior mean 0.5, gain `0.5 ln 2`) the module
   returned 2.8e-16 and 0 at `d0 = 1e-16`. Every structured solve is also
   refined once (`x + R^-1 (v - R x)`, with `R x` from the stable low-rank
   product). Without it the Woodbury error `1e-16 / ratio` of the solves is
   multiplied by the conditioning of `Q` in the posterior mean (relative error
   3.9e-6 at ratio 1.15e-8 on a random `n = p = 3` case, against 5.6e-13 for a
   dense Cholesky route); with it 9.9e-14 on the same case, and the Fisher
   matrix error goes from 5.9e-8 to 1.1e-15. The log-determinant of the
   determinant lemma is not refined: its absolute error, and so that of the
   log likelihood and the evidence, stays about `1e-16 / ratio`, at most about
   1e-8. Data that are not
   finite real numbers are refused (`TypeError` for complex, text, boolean,
   `None`; `ValueError` for NaN and infinity). A rectangular source is
   refused unless `allow_non_normal=True`. A singular goal (`C S0 C^T`) is
   refused.
5. **Design.** `search_source_allocation` enumerates integer `(n, k)` with
   `n >= 1` within a budget, builds the model of each with a caller-supplied
   factory (`shared_offset_model` for the shared-offset problem), scores it by
   the expected information gain, reports ties and rejected allocations and
   refuses an infeasible budget. It has the ordering and tie rule of
   `measurement.design.search_calibration_allocation`, which it is tested against
   (after the fix of item 7); the two agree wherever both accept the input.
   The refusal of item 4 is conservative for this problem: with equal small
   independent variances on every reading the structured result is exact far
   below the 1e-8 ratio, but `shared_offset_model` and
   `search_source_allocation` still refuse noise or calibration standard
   uncertainties of 1e-4 or less of the offset uncertainty, which the closed
   form of `measurement.design.search_calibration_allocation` answers.
6. **Change to existing code (no change of output).**
   `uq.sources.covariance.source_graph_covariance` accumulates the
   sensitivities in one pass over the observations instead of building the
   dense design matrix; the diagonal, factor and weights are equal to the
   previous ones (compared exactly against the previous algorithm on a graph
   with six scopes, a zero-variance source and a zero sensitivity).
   `SourceGraphCovariance.independent_variances` is a new read-only property
   returning `D`. No signature or default changed.
7. **Fixed defect in `measurement.design.search_calibration_allocation`** (output changes
   for budgets just below a multiple of a cost): its ranges were
   `floor(budget / cost)` while its feasibility test allows a relative slack
   of 1e-12, so with budget 0.3 and costs 0.1 the allocation `(3, 0)`
   (`3 * 0.1 = 0.30000000000000004` passes the test) was never enumerated and
   `(2, 1)` was returned as best, with 5 scored and 1 rejected instead of 6
   and 6. The ranges now use the same slack. The regression test fails before
   the fix and passes after; numerical output for budgets that are exact
   multiples of the costs is unchanged. The ranges are also extended by one
   when the product test still accepts the next count (budget
   4.299999999995699, cost 0.1: `floor` gives 42, `43 * 0.1` passes), in this
   function and in `search_source_allocation`.
8. **Stability.** The module sits in `uq`, labelled provisional by package;
   it is experimental and its docstring says so. Registering
   `uq.sources.linear_model` as experimental is left to the package-level
   mechanism that another change adds.

## Derivations

Notation: `r = y - H theta`, `R` symmetric positive definite, `Q = S0^-1 +
H^T R^-1 H`.

- **Score and Fisher (EQ-MEAS-SRC-024).** `ell = -1/2 (n ln 2 pi + ln det R +
  r^T R^-1 r)` with `R` free of `theta`. `d r / d theta = -H`, so
  `grad ell = H^T R^-1 r`, and `-d^2 ell / d theta d theta^T = H^T R^-1 H`,
  which does not depend on `y`; it is the Fisher information.
- **Posterior (EQ-MEAS-SRC-025).** `ln p(theta | y) = ell(theta) + ln p(theta)
  + const` is quadratic in `theta` with Hessian `-Q` and gradient
  `H^T R^-1 (y - H theta) - S0^-1 (theta - m0)`. Setting the gradient to zero
  gives `Q m = S0^-1 m0 + H^T R^-1 y`; completing the square gives covariance
  `Q^-1`. Evidence: `p(y) = p(y | theta) p(theta) / p(theta | y)` holds at
  every `theta`; at `theta = m` the posterior density is
  `(2 pi)^(-p/2) (det Q)^(1/2)`, hence the formula of the module.
- **Information gain (EQ-MEAS-SRC-026).** For `g = C theta`, the prior of `g`
  is `N(C m0, C S0 C^T)` and the posterior `N(C m, C Q^-1 C^T)`, whose
  covariance does not depend on `y`. The mutual information is
  `h(g) - h(g | y)`, and for a Gaussian `h = 1/2 ln det (2 pi e Sigma)`, so
  the gain is `1/2 (ln det C S0 C^T - ln det C Q^-1 C^T)`.
- **Gradient step (EQ-MEAS-SRC-027).** The objective is a quadratic with
  Hessian `-Q`. The largest absolute row sum of a symmetric matrix bounds its
  spectral radius (Gershgorin), so `L >= lambda_max(Q)`. For a quadratic with
  curvature at most `L` a step `1/L` increases the log posterior (descent lemma for the negative
  log posterior),
  and the gradient shrinks by `1 - lambda_i / L` in each eigendirection, so
  the iteration converges for `Q` positive definite. A Newton step
  `theta + Q^-1 grad` lands on the zero of the linear gradient. The reverse
  mode objective `-1/2 r^T z - 1/2 (theta - m0)^T S0^-1 (theta - m0)` with
  `z = R^-1 y - (R^-1 H) theta` has gradient
  `1/2 (H^T z + (R^-1 H)^T r) - S0^-1 (theta - m0)`, which is the analytic
  gradient because `R^-1` is symmetric.
- **Allocation (EQ-MEAS-SRC-028).** With `b` of variance `s` shared by `n`
  readings and `k` calibration readings `c = b + d`, `Var d = r_c`, the
  covariance of the data is `D + F W F^T` with the single column `F = 1`
  and weight `s`. The posterior precision of `(theta, b)` is
  `[[1/v + n/r, n/r], [n/r, a + n/r]]` with `a = 1/s + k/r_c` (EQ-MEAS-DES-006).
  Eliminating `b` (Schur complement) gives the precision of `theta`
  `1/v + n/r - (n/r)^2 / (a + n/r) = 1/v + 1 / (r/n + 1/a)`: the posterior of
  `theta` is that of one reading of `theta` (the mean of the `n` readings,
  corrected by the calibration) with variance `r/n + (1/s + k/r_c)^-1`. The
  gain `1/2 ln(1 + v / (r/n + 1/a))` is the score of EQ-MEAS-DES-006; the
  module obtains it from the covariance of the graph and the two agree to 1e-12
  in the tests.

## Consequences

- A structured likelihood, posterior, MAP and design path exists for linear
  Gaussian models with source-graph errors; nonlinear means, a covariance that
  depends on `theta`, non-Gaussian sources and singular (PSD) covariances are
  not covered and are refused or absent.
- Each structured solve rebuilds the `r x r` capacitance matrix
  (`O(n r^2)`); the gradient iterations call one solve per gradient, so
  gradient iterations are slow at large `n` (149 iterations, about 1.5 s at
  `n = 400` for the analytic gradient). Newton is the route for large `n`.
- `SourceLikelihood` is unchanged and still dense.
- Defect found (not changed): `LowRankPlusDiagonalCovariance.solve` and
  `log_det` fall back to the dense matrix when an independent variance is zero
  instead of refusing. The new model refuses first; the base class is
  untouched.

## Verification evidence

Commands run in the worktree (Python 3.12 unless stated), numbers from the
output.

- `python -m pytest tests/test_linear_source_model.py`: 44 passed
  (Python 3.11 under unittest: `Ran 44 tests ... OK (skipped=1)`, the SciPy
  comparator skipped). New in the second commit: tiny independent variances
  (`d0 = 1e-16, 1e-14, 1e-10` refused; `d0 = 1e-6` accepted, posterior mean
  and gain within 1e-8 of Fraction values), budget boundary (the two tests of
  `AllocationBoundaryTests` fail on the previous `measurement.design` code and pass now),
  a posterior-mean case at ratio 1.5e-8 (error below 1e-13, 1e-9 without
  the refinement), the `(43, 0)` boundary of both searches, agreement of the
  two searches over 200 seeded non-multiple budgets, the
  order of the diagonal accumulation, and `design_matrix` patched to raise in
  the no-dense test.
- AF-05: posterior mean `(3/5, 0)`, covariance `diag(3/5, 1)`, precision
  `diag(5/3, 1)` equal to exact fractions at relative 1e-12; log likelihood
  at 0 equals `-0.5 (2 + ln 3 + 2 ln 2 pi)` = -3.38718 to 1e-12 and equals
  dense `MultivariateNormal`, dense `SourceLikelihood` (value and gradient)
  and, when installed, `scipy.stats.multivariate_normal.logpdf`; evidence
  equals `linear_gaussian_posterior(...).log_evidence` and the dense
  `N(H m0, R + H S0 H^T)` density to 1e-12; goal variances 0.6, 1, 1.6;
  EIG `0.5 ln(5/3)` = 0.255413, 0 and `0.5 ln(5/4)`.
- A 6 x 3 model with a correlated prior and two shared sources against exact
  rational Gauss-Jordan (Fisher, posterior mean and precision at 1e-12,
  evidence at 1e-11).
- Gradients: reverse mode equals analytic at relative 1e-12, central
  differences at 1e-6. MAP by Newton and by gradient iterations with all
  three gradients equals the posterior mean at 1e-6 (tolerance 1e-10), the
  analytic Newton at 1e-11.
- AF-02: solve of ones 1/17 to 1e-15, `ln det` = `ln 17` to 1e-13, subset
  `[3, 0]` gives `[[5, 4], [4, 5]]`; `1 / Fisher` is 17/4 for the shared
  graph and 5/4 for the diagonal-only graph (difference 3); sessions without
  a campaign offset give a block-diagonal covariance.
- AF-03 / AF-10: effective variances 1/2, 11/24, 7/12, 17/16 for
  `(4,0), (3,1), (2,2), (1,3)`; best `(3, 1)` with gain
  `0.5 ln(35/11)` = 0.578726 to 1e-13; 10 scored and 10 rejected; scores,
  best, ties and rejected counts equal `measurement.design.search_calibration_allocation`
  at 1e-12 for five budget/cost/tolerance cases.
- Scale: `n = 2000`, three shared sources (rank 6), model, posterior and MAP:
  tracemalloc peak 1.84 MB against 32 MB for an `n x n` list of pointers
  (5.7%; the test bound is 10% with a peak ratio below 3 when `n` halves),
  1.8 s.
- Timing (`e06_timing.py`): dense `SourceLikelihood`
  construction 0.155 s, 15.4 s and 260 s at `n = 100, 400, 1000`; structured
  setup including the Fisher matrix 0.0027 s, 0.0097 s and 0.034 s. The two
  agree on the log likelihood (relative difference at most 2e-16) and the
  score (at most 1.18e-14, at `n = 400`).
- `python -m pytest tests/test_documentation_contract.py
  tests/test_architecture.py tests/test_stability.py
  tests/test_api_reference.py tests/test_measurement_protocols.py`: all
  passed (the last one 39 passed, 14 subtests, before and after the change to
  `source_graph_covariance`).
- `ruff check`, `ruff format --check` and `mypy --strict` on the changed
  source files: no findings.
