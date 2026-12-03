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

1. **New module `uq.linear_source_model`**, standard library only, layer 2.
   Public names exported from `probstat.uq`: `LinearSourceModel`,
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
   variance is refused at construction (no dense fallback). Data that are not
   finite real numbers are refused (`TypeError` for complex, text, boolean,
   `None`; `ValueError` for NaN and infinity). A rectangular source is
   refused unless `allow_non_normal=True`. A singular goal (`C S0 C^T`) is
   refused.
5. **Design.** `search_source_allocation` enumerates integer `(n, k)` with
   `n >= 1` within a budget, builds the model of each with a caller-supplied
   factory (`shared_offset_model` for the shared-offset problem), scores it by
   the expected information gain, reports ties and rejected allocations and
   refuses an infeasible budget. It has the ordering and tie rule of
   `design.search_calibration_allocation`, which it is tested against.
6. **Change to existing code (no change of output).**
   `uq.source_covariance.source_graph_covariance` accumulates the
   sensitivities in one pass over the observations instead of building the
   dense design matrix; the diagonal, factor and weights are equal to the
   previous ones (compared exactly against the previous algorithm on a graph
   with six scopes, a zero-variance source and a zero sensitivity).
   `SourceGraphCovariance.independent_variances` is a new read-only property
   returning `D`. No signature or default changed.
7. **Stability.** The module sits in `uq`, labelled provisional by package;
   it is experimental and its docstring says so. Registering
   `uq.linear_source_model` as experimental is left to the package-level
   mechanism that another change adds.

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

- `python -m pytest tests/test_linear_source_model.py`: 36 passed
  (Python 3.11 under unittest: `Ran 36 tests ... OK (skipped=1)`, the SciPy
  comparator skipped).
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
  best, ties and rejected counts equal `design.search_calibration_allocation`
  at 1e-12 for five budget/cost/tolerance cases.
- Scale: `n = 2000`, three shared sources (rank 6), model, posterior and MAP:
  tracemalloc peak 1.84 MB against 32 MB for an `n x n` list of pointers
  (5.7%; the test bound is 10% with a peak ratio below 3 when `n` halves),
  1.8 s.
- Timing (`.claude/tmp/eng/e06_timing.py`): dense `SourceLikelihood`
  construction 0.155 s, 15.4 s and 260 s at `n = 100, 400, 1000`; structured
  setup including the Fisher matrix 0.0027 s, 0.0097 s and 0.034 s. The two
  agree on the log likelihood (relative difference at most 2e-16) and the
  score (at most 5.3e-15).
- `python -m pytest tests/test_documentation_contract.py
  tests/test_architecture.py tests/test_stability.py
  tests/test_api_reference.py tests/test_measurement_protocols.py`: all
  passed (the last one 39 passed, 14 subtests, before and after the change to
  `source_graph_covariance`).
- `ruff check`, `ruff format --check` and `mypy --strict` on the changed
  source files: no findings.
