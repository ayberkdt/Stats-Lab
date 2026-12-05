# ADR-0348: Factor reuse for many right-hand sides, a backward-error report, an opt-in symmetry guard and a scale-free pivot threshold for `lu_solve`

- Status: Accepted (experimental APIs; one bug fix)
- Date: 2026-12-04

## Context

The dense backends of ADR-0081 return a retained `CholeskyFactorization`
whose `solve` handles one right-hand side per call. Callers with several
right-hand sides (the columns of an inverse, a block of predictions) had to
call `solve` in a loop; for the NumPy backend each call costs `2 n`
interpreter steps of the row-wise triangular sweeps, so the loop repeats that
overhead `k` times. There was also no way to state how well a computed
solution solves its system, independent of the conditioning, and no way to
ask the Cholesky routines to refuse a matrix whose two triangles disagree:
`cholesky` and `factorize` read the lower triangle only and silently ignore
the upper one.

`lu_solve` compared each pivot with `1e-14 * max(1, max|A|)`. The floor `1`
makes the test depend on the units of the matrix: `lu_solve(((1e-20,),),
(1.0,))` raised "singular to working precision" for a perfectly conditioned
one-by-one system, although the documented rule of [EQ-LINALG-004] is
`1e-14 max|A_ij|`.

The rules that bind this change: the public boundary stays tuples; the
default output and every existing signature stay; NumPy is imported only on
explicit selection; the `DenseBackend` and `CholeskyFactorization` protocols
must not be changed in a way that makes an object written against the older
protocol invalid.

No source was read for this change. The Cholesky and triangular algorithms are
those of ADR-0008 and ADR-0081 and are unchanged. The normwise backward error
is a classical quantity that was not read here (see [EQ-LINALG-FACT-001]); the
symmetry test is a definition [EQ-LINALG-FACT-002].

## Decision

1. **`solve_many(rhs_columns)` on both factorizations.** It takes `k >= 1`
   columns (each of length `n`) and returns `k` tuple vectors. The Python
   factorization loops over the columns, transposing `L` once; column `j` is
   bit-identical to `solve(b_j)`. The NumPy factorization stacks the columns
   into an `n x k` array and runs the existing row-wise forward and backward
   sweeps once on the block (`numpy.linalg` has no triangular solver; the
   sweep is the library's own). An empty list or a column of the wrong length
   raises `ValueError`. Like `solve`, it does not test the entries for
   finiteness.
2. **Protocol compatibility.** `solve_many` and `scaled_residual` are declared
   on a new runtime-checkable protocol `ReusableCholeskyFactorization`, which
   extends `CholeskyFactorization`; the older protocol is unchanged. An object
   with only the old methods is still a `CholeskyFactorization` and is not a
   `ReusableCholeskyFactorization` (tested). The factory methods keep their
   declared return type `CholeskyFactorization`; both backends return objects
   that satisfy the extended protocol. The `DenseBackend` protocol itself is
   not changed: the keyword of item 4 is declared on a separate protocol,
   `SymmetryGuardedBackend`, so that a custom backend written against the
   older protocol still conforms to `DenseBackend` under `mypy --strict` (an
   earlier version of this change put the keyword on `DenseBackend` and
   broke that). The typed check is the assignment of an old-style backend to a
   `DenseBackend` variable in `tests/test_linalg_factor_reuse.py`; it is
   verified only when mypy is run on that file by hand
   (`MYPYPATH=src python -m mypy --strict --follow-imports=silent
   tests/test_linalg_factor_reuse.py`), because CI runs
   `python -m mypy src/uncertis` (`.github/workflows/ci.yml`, line 25) and so
   does not type-check the tests. `SymmetryGuardedBackend` inherits the runtime
   check of `DenseBackend`: `isinstance` accepts it but tests method names
   only, so it returns `True` for an old-style backend too and cannot tell
   whether the keyword is accepted. Only a type checker can.
3. **Backward-error report.** `numerics.linalg.scaled_residual(matrix, solution,
   right_hand_side, *, jitter=0.0, norm="inf")` returns a frozen
   `ScaledResidual` holding `eta = ||b - A x|| / (||A|| ||x|| + ||b||)` and
   its four norms [EQ-LINALG-FACT-001]. The declared norm family is `"inf"`
   (vector maximum, largest absolute row sum; the default), `"1"` (vector sum,
   largest column sum) or `"fro"` (Euclidean, Frobenius). The factorizations
   expose it as `scaled_residual(matrix, solution, right_hand_side, *,
   norm="inf")` and apply their recorded `jitter`, so the measured matrix is
   `A + delta I`. Both backends evaluate it with the same reference routine
   (an exactly rounded sum of rounded products in binary64), so it resolves
   `eta` down to about the unit roundoff `2^-53` and no further; a smaller
   value is not a certified zero. When the denominator vanishes the value is
   `0.0` (it vanishes only if `A x = b = 0`).
4. **Opt-in symmetry guard.** `symmetry_tolerance: float | None = None` on
   `numerics.linalg.cholesky`, `numerics.linalg.solve_spd`, and on the methods `cholesky`,
   `factorize` and `solve_spd` of `PythonBackend` and `NumPyBackend` (and of
   `SymmetryGuardedBackend`, not of `DenseBackend`). When given, a matrix with some
   `|a_ij - a_ji| > tol * max|a|` raises `ValueError` before any
   factorization (a matrix with a NaN or infinite entry is refused first, with its own message
   and the same one on both backends; the diagonal counts in `max|a|`; a negative
   or non-finite tolerance, or a non-square matrix, raises `ValueError`). The
   check runs on the matrix as passed, before the jitter is added. The public
   helper is `numerics.linalg.check_symmetric(matrix, tolerance)`. **The default stays
   `None`**: existing callers (the multivariate normal, the Gaussian process,
   the covariance factors and their tests) pass matrices that are symmetric
   only to rounding or that they build from one triangle; a default check
   would either refuse them or need a tolerance chosen on their behalf, which
   would change results that the suite pins bit for bit. The current
   behaviour (lower triangle only) is documented in the `cholesky` docstring,
   in the package docstring and pinned by a test.
5. **`lu_solve` threshold.** The pivot threshold is `1e-14 * max|A|` with no
   absolute floor, as [EQ-LINALG-004] already stated. A zero matrix is still
   singular (`|pivot| <= 0`). This is a behaviour change for matrices with
   `max|A| < 1`: a system whose smallest pivot lies between `1e-14 max|A|` and
   `1e-14` is now solved instead of refused. It is the only behaviour change of
   `lu_solve`. The absolute floor is kept for the callers whose matrix is built
   from probabilities, `I - Q` or `I - gamma P` (entries bounded by one). It
   refuses a system whose smallest LU pivot is at most `1e-14`. For a single
   sticky state, whose own pivot is `1 - fl(1 - eps)`, that bounds the error
   that comes from `1 - fl(1 - eps)` differing from `eps` by up to `u/2` at
   about `u / (2e-14)`, roughly 0.6%. It is not a general guarantee: the floor
   tests pivots, not leaving probabilities. A chain whose escape is spread
   over many pivots, for example a cycle of 100 transient states each leaving
   with probability `1.6e-16` (last pivot about `n eps = 1.6e-14`), passes the
   floor and returns an absorption probability of 1.441 (the true value is 1),
   with the same output under the base source and under this commit
   (checked in the second review, and again with the same script). Such
   errors are of order `u / eps`, exactly as before this change. A consistent
   elimination (a GTH-style diagonal built from the row's off-diagonal sum)
   would remove the mechanism; it would change results and is separate work,
   not done here. The callers (seven source files, table below) call a helper
   `numerics.linalg.dense.lu_solve_probability_scale(matrix, rhs)` (its name has no
   leading underscore; it is only not re-exported) that applies
   `1e-14 * max(1, max|A|)`, the pre-ADR threshold. It is not exported from
   `uncertis.numerics.linalg`, `lu_solve` has no new keyword, and the two functions
   share one elimination loop, so the helper refuses exactly what the old
   `lu_solve` refused and returns the same bits otherwise.
   The threshold is relative to the largest entry, so uniform scaling does not
   change which systems are refused; rows scaled very differently can still be
   refused (`((1e-20, 0), (0, 1))` is refused), and that is documented rather
   than changed.
6. **Benchmark `benchmarks/dense_perf.py`.** A standalone script (not added to
   `benchmarks/run.py`) that records, for the workload P-DENSE, case id, `n`,
   number of right-hand sides, backend, the SHA-256 of the input, residual
   and error against a manufactured solution, at least 7 timed repeats after
   one warm-up in shuffled order, median and 10th/90th percentile times, the
   split of the NumPy factorization into conversion, kernel and remainder, and
   ratios of medians with a percentile bootstrap interval; raw JSON goes to
   `benchmarks/results/dense_perf.json`.

## Consequences

- `solve_many` is experimental, like the other names added here
  (`ReusableCholeskyFactorization`, `ScaledResidual`, `scaled_residual`,
  `check_symmetric`, and the `symmetry_tolerance` keyword); the package
  `numerics.linalg` is labelled stable and the labels of the new names are stated here
  and in the package docstring. No existing name changes.
- For one right-hand side, NumPy `solve_many` is slower than `solve` at the
  sizes where the measured interval excludes 1 (below); callers with one column
  should keep calling `solve`.
- The Python backend gains nothing that the measurement can show from
  `solve_many` (it saves the repeated transposes of `L`); its value there is a
  uniform interface.
- `lu_solve` accepts small-scale systems it used to refuse. No test that was
  run depended on the old floor (evidence below). The callers whose matrix is
  built from probabilities or discount factors were the exception in
  principle, and they keep the old refusal: they call
  `numerics.linalg.dense.lu_solve_probability_scale`, which applies the pre-ADR
  threshold `1e-14 max(1, max|A|)` (see "Callers of `lu_solve`"). An earlier
  version of this change left them on the scale-free rule and returned invalid
  results for sticky chains: `MarkovChain(((1 - 1.6e-16, 1.6e-16), (0, 1)))`
  gave an absorption probability of 1.441 (the true value is 1) and
  `discrete_mission_outcome` a success probability of 1.081 (the true value is
  0.75), and `ewma_arl(0.1, 9.0, n_states=3)` gave a negative run length
  (about `-2.3e16`). The cause is that `1 - fl(1 - eps)` and `eps` differ by up
  to `u/2` in absolute terms, so below `eps ~ 1e-14` the row sums that build
  `I - Q` and `R` disagree by a relative amount up to `u / (2 eps)`. The old
  floor refuses a single sticky state at that size (its pivot is below
  `1e-14`), and that refusal is what the guard restores. It does not protect
  chains whose escape probability is spread over several pivots (see item 5).
  The unguarded version is not what is committed now.
- Callers with a coefficient matrix near singular still change, and are not
  guarded (the Jacobian, Gram and data-scale callers in the table also accept
  small-scale input that was refused). Two were run: a VAR with a root within
  rounding of 1 (`VARFit._process_mean` returns a huge mean instead of `None`)
  and the ARMA state-space covariance. For `arma_state_space(ar=(phi,))` with
  `phi = 1 - 2^-52`, `1 - 1e-15`, `1 - 4e-15` and `-(1 - 1e-15)` the base
  refused and this commit returns the initial variance `1 / (1 - phi^2)`, with
  relative error at most about `2e-15` against exact `Fraction` arithmetic; for
  `phi = 1 - 6e-15` base and this commit agree bit for bit. The result is exact
  for the stored coefficients up to the conditioning of the system; no
  probability or other bounded quantity can leave its range. These callers are
  not changed. `tests/test_hot_path_equivalence.py` is not edited.
- Pre-existing and unrelated, not fixed: `cusum_arl_ar1(0.5, 12.0, phi=0.3,
  n_states=2, n_z=2, quad=8)` returns `-57.73` (a negative run length from a
  coarse grid that the function accepts) under the base source and under this
  commit; the default grid gives `8913.9`.
- The residual helper does not estimate the condition number or a forward error
  bound; they are not provided. Only the symmetric-definite Cholesky path is
  covered; QR/SVD least-squares diagnostics and a bounded factor cache are
  separate work.
- Not covered: a symmetry guard in `inverse_spd`, `log_det_spd`,
  `cholesky_semidefinite` and the covariance classes; `solve_many` for a
  general LU factorization (`lu_solve` still solves one system per call).

## Verification evidence

All commands from the worktree with `PYTHONPATH="src;tests"`, Python 3.12.1,
NumPy 2.2.6 on Windows 11 (Intel64 family 6 model 158, 12 logical CPUs).
Python 3.11.15 has no NumPy, so the NumPy cases skip there.

- `python -m pytest tests/test_linalg_factor_reuse.py -q -p no:cacheprovider`:
  39 passed, 101 subtests passed. Python 3.11.15
  (`python -m unittest test_linalg_factor_reuse`): 39 tests, OK, 1 skipped.
- `python -m pytest tests/test_linalg_factor_reuse.py tests/test_linalg_backend.py
  tests/test_hot_path_equivalence.py -q -p no:cacheprovider`: 81 passed, 322
  subtests passed. `tests/test_hot_path_equivalence.py` is the unmodified file of
  the base commit: its reference copy of the old `lu_solve` passes against the
  new code because its inputs (`N(0, 1)` entries and fixed singular and pivoting
  cases) never enter the changed regime. The intended difference is pinned in
  `test_linalg_factor_reuse.py` instead (`LuSolveIntendedDifference`: a local
  copy of the old rule refuses `1e-3 [[1, 1], [1, 1 + 1e-12]]`, `lu_solve` solves
  it within `10 kappa u`, and the two rules agree on three matrices with
  `max|A| >= 1`).
- `python -m pytest tests/test_probability_scale_floor.py -q -p no:cacheprovider`:
  14 passed, 1510 subtests passed (Python 3.11.15, unittest: 14 tests, OK). It
  covers the helper against a copy of the old rule on 1,500 random matrices,
  sticky chains, `mean_first_passage_times`, `discrete_mission_outcome`,
  `policy_evaluation`, and four run-length sites (`cusum_arl`, `ewma_arl`,
  `cusum_two_sided_arl`, `cusum_two_sided_residual_arl`) with the helper swapped
  for plain `lu_solve` to show that each separates the two rules. No
  separating input was found for `monitor_delay_ar1` (0 of 180 `ewma_arl_ar1`
  and 0 of 144 `cusum_arl_ar1` settings scanned) or for
  `engineering.aerospace.health_monitoring`, so those two sites are not pinned by a test.
  The grids of the second part of "Callers of `lu_solve`" (82 and 124 cases)
  come from scripts that are not committed.
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py -q -p no:cacheprovider`
  (after `python tools/generate_api_reference.py`, 6378 to 6383 public names):
  16 passed.
- `python -m ruff check` on the changed source, test and benchmark files: all
  checks passed; `python -m ruff format --check`: 11 files already formatted;
  `python -m mypy --strict` on `numerics/linalg/dense.py`, `numerics/linalg/backend.py`,
  `numerics/linalg/__init__.py`: no issues found in 3 source files; and on
  `tests/test_linalg_factor_reuse.py` (with `--follow-imports=silent`): no issues
  found in 1 source file. That file contains a custom backend with the
  signatures of the protocol before this change, assigned to a `DenseBackend`
  variable (`OLD_STYLE`), and the two concrete backends assigned to
  `SymmetryGuardedBackend`; mypy rejected the former when the keyword was on
  `DenseBackend`.
- Fails before the fix: with the old threshold line restored, 3 tests of the
  first version of the file failed (`test_scalar_regression`,
  `test_power_of_two_scaling_is_bit_exact` and the `scale=1e-20` subtest of
  `test_scaled_systems_are_solved`) with "matrix is singular to working
  precision"; with the fix they pass.
- Hilbert systems `lcm(1..2n-1) H_n`, `n = 4..10` (integer entries exact in
  binary64), three right-hand sides each, both backends, against an exact
  `Fraction` Gauss-Jordan solve. Exact `kappa_inf` runs from 2.838e4 (n = 4) to
  3.536e13 (n = 10). Allowances fixed beforehand (see the test module): backward
  error at most `n^2 (3n + 1) u`; forward error at most `(3n + 1) kappa u`,
  which holds for these matrices because they are totally positive (the exact
  `L D L'` factor has no negative entry for any `n` used, asserted in the test),
  so `|L||L'| = A`; the generic allowance for a symmetric positive-definite
  matrix is `n (3n + 1) kappa u` (used for the random matrix of the NumPy
  comparison). Observed for the first right-hand side: forward error at most
  0.11 `kappa u` (Python backend at most 0.03) and exact backward error at most
  0.25 `u` (a script over the test helpers, run before the last edit; the
  numerical code it exercises did not change after it).
- Non-finite input to the symmetry check: `((1, .5), (.5, nan))`,
  `((nan, .5), (.5, 1))`, `((inf, 1), (1, 2))`, `((1, 1), (1, -inf))` and
  `((1, nan), (nan, 1))` give the same exception type and message on the
  reference backend, the NumPy backend and `numerics.linalg.cholesky`, with warnings
  turned into errors; an overflowing difference (`1e308` against `-1e308`) gives
  the same asymmetry message without a warning.

### Callers of `lu_solve`

22 source files call `lu_solve`. Evidence, in three parts.

**1. Test suites, old and new threshold side by side.** A throwaway plugin (not
kept, so the pass counts below cannot be reproduced from committed files; only
the number of calls and the zero-difference result were logged) wrapped
`lu_solve` and ran the old and the new threshold on every call. This was done
for the scale-free rule before the guard below; with the guard the probability
callers return the old outcomes by construction.

- 41 test files (the 15 that mention `lu_solve` and 26 chosen by name or
  import): 988 passed, 9 skipped (slow tier), 245,236 calls, zero differences.
- Six more files (`test_methodlab`, `test_sequential_decisions`,
  `test_release_0_27_cross_checks`, `test_measurement_cubature9`,
  `test_stochastic_processes`, `test_ctmc`): 160 passed, 2,206 calls, zero
  differences.

The tests pin no dependence on the old floor; they cannot show that no input in
the field depends on it, because the test data are of order one and the two
rules differ only when `max|A| < 1` and a pivot lies in `(1e-14 max|A|, 1e-14]`.

**2. Runs against the base source.** `git archive 724d313f src` was extracted
into a scratch directory, and a script (not committed) ran the callers on a
grid under the base source, under the previous commit e187e006 (scale-free rule
for every caller) and under this commit. Chains `((1 - e, e), (0, 1))`,
three-state mission chains, irreducible chains `((1 - e, e), (.5, .5))` and
discounted systems, for `e` in `1.6e-16, 2e-16, 3e-16, 5e-16, 1e-15, 3e-15,
9.9e-15, 1.01e-14, 1e-13, 2^-50, 1e-3`, plus CUSUM, EWMA and two-sided charts
over a range of thresholds.

- 82 cases (each recorded as the float hex or the exception text): this commit
  and the base source agree on all 82 (0 differences); the base refused 39.
- Under e187e006, 25 of those 82 differed from the base: `absorption`
  returned an analysis for the 8 chains with `e` from `1.6e-16` to `9.9e-15`
  (all refused by the base), `mean_first_passage_times` and
  `discrete_mission_outcome` likewise, and `policy_evaluation` with discount
  `1 - 2^-53` returned `2^53`. For `e = 1.6e-16` that version gave an
  absorption probability of 1.4412 (true value 1), a mission success
  probability of 1.0809 and failure 0.3603 (true values 0.75 and 0.25), and
  a mean first passage time `m_01 = 2^53` (true value `1 / e = 6.25e15`).
  For `e = 9.9e-15` it gave an absorption probability of 1.0019.
- A second scan with few cells (124 cases: `ewma_arl(0.1, w, n_states = 1, 3,
  5, 7)` for `w = 7 ... 14.5`, and `cusum_arl(0.5, h, n_states = 2, 3, 5)` for
  `h = 20 ... 58`): this commit and the base agree on all 124 (the base refused
  97); e187e006 differed on 39, in 17 of which it returned a negative run
  length (for example `ewma_arl(0.1, 9.0, n_states=3)` gave `-2.26e16`).
  These runs have few cells, so that the entries of `I - P` are below 1
  (inferred from the sizes, not checked case by case).
- `MarkovChain(((1 - 2^-50, 2^-50), (0, 1))).absorption()` is refused again, as
  in the base. Under e187e006 it returned `2^50` and probability 1.0 exactly,
  because `2^-50` is a power of two and the row sums agree; that was the
  only case the earlier text of this ADR reported.

**3. Per-caller classification** (from the call sites). "Guarded" means the
call uses `lu_solve_probability_scale`.

| Caller (site) | Matrix | Scale | Guarded | Reason |
|---|---|---|---|---|
| `stats.processes.markov.absorption` | `I - Q` over the transient states | entries in `[-1, 1]`, `max|A|` below 1 possible | yes | probabilities; row sums of `I - Q` and `R` must agree to `u`; run in part 2 |
| `stats.processes.markov.mean_first_passage_times` | `I - P` without one state | as above | yes | same; run in part 2 |
| `stats.processes.markov.stationary_distribution` | `P' - I` with the last row replaced by ones | `max|A| >= 1` | no | the row of ones gives `max|A| >= 1`, so the two thresholds coincide (reasoned; the new test only checks that the stationary vector of one chain sums to 1) |
| `engineering.systems.phased_markov.discrete_mission_outcome` | through `absorption` | as above | yes (by `absorption`) | run in part 2 |
| `engineering.risk.sequential.markov_decision.policy_evaluation` | `I - gamma P_pi` | entries in `[-1, 1]` | yes | discounted probabilities; run in part 2 (discount `1 - 2^-53` refused again) |
| `measurement.quality_control.monitors` (`cusum_arl`, `ewma_arl`) | `I - P` of the Brook-Evans chain | `max|A|` below 1 for few cells | yes | substochastic matrix; run in part 2 |
| `measurement.quality_control.monitor_delay_ar1` | `I - P` on node pairs | as above | yes | same |
| `measurement.quality_control.monitor_two_sided` | `I - P` of the joint chain | as above | yes | same |
| `measurement.quality_control.monitor_two_sided_ar1` | `I - P`, sparse rows | as above | yes | same |
| `engineering.aerospace.health_monitoring.cusum_arl_numerical` | `I - K` of the Nystrom kernel plus the atom | entries bounded by about 1 | yes | a discretized probability kernel; run in part 2 (`cusum_aero`, 0 differences on the grid) |
| `stats.timeseries.var` (`_process_mean`) | `I - sum A_i` | coefficients | no | coefficient matrix, not a probability; the result is exact for the stored coefficients up to conditioning; run for a 1-D fit (below) |
| `stats.timeseries.arma` (stationary covariance) | `I - T (x) T` | coefficient products | no | same argument; run for `ar=(phi,)` (see the consequences above) |
| `methodlab.combinators.extrapolation_weights` | rows `1` and `h^q` | first row is ones, `max|A| >= 1` | no | thresholds identical |
| `measurement.signal.spectral_adaptive` (`ar_autocovariance`) | Yule-Walker system with `mat[0][0] = 1` | `max|A| >= 1` | no | thresholds identical (the second review ran `phi = 1 - 2^-52 ... 1 - 1e-14`: same output under base and this commit) |
| `stats.causal.synthetic_control` | KKT matrix with a row and column of ones | `max|A| >= 1` | no | thresholds identical |
| `inverse.sampling.laplace`, `inverse.identification.thermal_network`, `stats.inference.estimation.moments`, `measurement.estimation.cubature_ninth_degree` | Jacobians, Gram matrices | physical units | no | where the units make the Jacobian small, the old floor produced spurious singular reports; for a flat Jacobian that is rounding noise a large step is now returned and the callers' own line search and positivity loops must absorb it; reasoned from the code, not run on such inputs |
| `stats.inference.regression.quantile`, `stats.inference.regression.robust`, `measurement.comparison.meta_multilevel`, `measurement.dynamics.armax`, `measurement.quality_control.msa_operator_layouts`, `measurement.signal.instrument_chain_rounded_aging` | data-driven normal equations | data scale | no | small-scale data was refused and is now accepted; near-singularity relative to the data scale is still refused |

The monitor and Markov callers were run on the grid of part 2; for the other
rows the reasoning is from the code. Where the table says "not run", that is
the status, not a finding of no effect.

`VARFit._process_mean` on a 1-D fit with coefficient `1 - 2^-50` and intercept
1 returns `None` under the base and `1125899906842624.0` under this commit,
and `None` for coefficient 1; coefficients `1 - 2^-40`, `1 - 1e-12` and `0.9`
give `1.0995e12`, `1.0000e12` and `10.0` under both. The base already returned
a mean of up to `1e14` times the intercept for any system entry above `1e-14`,
so the change moves an arbitrary cut to an exactly singular system. The
caller (the bias-corrected bootstrap of `VARFit.impulse_response_bands`) is
not changed: the process mean only selects a fallback there, and a fit with a
root that close to 1 has a meaningless process mean either way. No caller
documents a dependence on the absolute floor.

### Benchmark

`python benchmarks/dense_perf.py --threads 1` on the code of this change (BLAS
and OpenMP threads set to 1; OpenBLAS 0.3.29 bundled with NumPy; 7 repeats after
one warm-up in shuffled order; one machine, so the target of two designated
environments is not met). The raw records are in
`benchmarks/results/dense_perf.json`. The run was made before the commit, so the
record names the parent commit 16eaa200 (not the branch base 724d313f) with a dirty tree; it also stores the SHA-256 of
`numerics/linalg/dense.py`, `numerics/linalg/backend.py` and `benchmarks/dense_perf.py` (line
endings normalized to LF), which tie it to the committed files. Medians in
milliseconds:

| n | k | backend | factor | `solve` x k | `solve_many` |
|---|---|---|---|---|---|
| 32 | 1 | python | 0.502 | 0.102 | 0.101 |
| 32 | 1 | numpy | 0.152 | 0.162 | 0.288 |
| 32 | 32 | python | 0.502 | 3.20 | 2.81 |
| 32 | 32 | numpy | 0.152 | 4.69 | 0.380 |
| 128 | 1 | python | 27.2 | 1.53 | 1.46 |
| 128 | 1 | numpy | 1.37 | 0.533 | 1.02 |
| 128 | 32 | python | 27.2 | 47.9 | 42.4 |
| 128 | 32 | numpy | 1.37 | 18.0 | 1.48 |
| 512 | 1 | python | 1600 | 25.4 | 24.1 |
| 512 | 1 | numpy | 41.9 | 3.81 | 7.51 |
| 512 | 32 | python | 1600 | 824 | 741 |
| 512 | 32 | numpy | 41.9 | 102 | 8.95 |
| 2048 | 1 | numpy | 769 | 39.4 | 45.8 |
| 2048 | 32 | numpy | 769 | 1140 | 110 |

Every case reports a backward error of at most 3.5e-16 and an error against the
manufactured solution of at most 1.0e-15 (the system is built so that `b = A x`
is exact). Ratios of medians with a 95% percentile bootstrap interval (7 repeats
make these intervals coarse):

- `solve_many` against `k = 32` calls of `solve`, NumPy backend: 12.3 [10.5,
  15.3] at n = 32, 12.2 [10.5, 13.3] at n = 128, 11.4 [7.9, 18.1] at n = 512,
  10.4 [8.6, 12.5] at n = 2048. With one column the ratio is 0.56 [0.44, 0.70],
  0.52 [0.44, 0.62], 0.51 [0.36, 0.81] and 0.86 [0.51, 1.01]: `solve_many` is
  slower than `solve` where the interval excludes 1 (n = 32, 128 and 512) and not
  distinguishable from it at n = 2048. Python backend: 1.14 [0.99, 1.5], 1.13
  [0.98, 1.25] and 1.11 [0.88, 1.54] for `k = 32` and 1.01, 1.05 and 1.05 for
  `k = 1` at n = 32, 128, 512; every interval includes 1, so no gain is shown
  there.
- Speed-up of the NumPy backend (Python median divided by NumPy median),
  factorization through the tuple API: 3.3 [2.7, 3.9] at n = 32, 19.8 [16.4,
  21.6] at n = 128, 38.2 [34.3, 49.5] at n = 512. Factorization plus
  `solve_many` with `k = 32`: 6.0 [5.3, 6.8], 24.3 [21.7, 25.6], 46 [38, 58];
  with `k = 1`: 1.41 [1.03, 1.65], 12.1 [9.9, 12.5], 32.8 [29.6, 42.6].
- Crossover (the same ratio, Python over NumPy): a single `solve` on a prepared
  factor is faster in pure Python at n = 32 (0.63 [0.49, 0.83]) and faster with
  NumPy at n = 128 (2.9 [2.4, 3.3]) and n = 512 (6.7 [4.7, 10.1]); a single
  `solve_many` shows 0.35 [0.28, 0.43], 1.43 [1.13, 1.7] and 3.2 [2.4, 5.8]. For
  factorization plus `k = 32` separate `solve` calls, pure Python is faster at
  n = 32 (0.76 [0.62, 0.95]) and NumPy at n = 128 (3.8 [3.3, 4.4]) and n = 512
  (16.2 [11.6, 21.6]).
- Where the NumPy factorization spends its time at n = 2048 (median of 7): 0.271
  s converting the tuple matrix to an array, 0.206 s in the LAPACK kernel and
  0.293 s in the remainder (finiteness check, the triangular copy and the tuple
  view of the factor, taken as the difference of the medians), of 0.769 s. At n
  = 512: 12.1 ms, 4.1 ms and 25.7 ms of 41.9 ms. The tuple boundary dominates once
  the kernel is fast.
- No claim is made beyond these runs: one machine, one BLAS, a well-conditioned
  diagonally dominant family, the first `k` columns of one manufactured block;
  accuracy is recorded for the `solve_many` path only.
