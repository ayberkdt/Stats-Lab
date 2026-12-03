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
   that satisfy the extended protocol. The new keyword on the
   `DenseBackend` methods (item 4) fails only if a caller passes it to a
   backend written before it existed.
3. **Backward-error report.** `linalg.scaled_residual(matrix, solution,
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
   `linalg.cholesky`, `linalg.solve_spd`, and on the `DenseBackend` methods
   `cholesky`, `factorize` and `solve_spd`. When given, a matrix with some
   `|a_ij - a_ji| > tol * max|a|` raises `ValueError` before any
   factorization (a NaN difference counts as a violation; a negative or
   non-finite tolerance, or a non-square matrix, raises `ValueError`). The
   check runs on the matrix as passed, before the jitter is added. The public
   helper is `linalg.check_symmetric(matrix, tolerance)`. **The default stays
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
   `1e-14` is now solved instead of refused. It is the only behaviour change.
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
  `linalg` is labelled stable and the labels of the new names are stated here
  and in the package docstring. No existing name changes.
- For one right-hand side, NumPy `solve_many` is slower than `solve`
  (measured below); callers with one column should keep calling `solve`.
- The Python backend gains little from `solve_many` (it saves the repeated
  transposes of `L`); its value there is a uniform interface.
- `lu_solve` accepts small-scale systems it used to refuse. No existing test
  or caller that was run depended on the old floor (evidence below). The
  reference copy of the old algorithm in `tests/test_hot_path_equivalence.py`
  has its threshold changed to match.
- The residual helper does not estimate the condition number or a forward error
  bound; they are not provided. Only the symmetric-definite Cholesky path is
  covered; QR/SVD least-squares diagnostics and a bounded factor cache are
  separate work.
- Not covered: a symmetry guard in `inverse_spd`, `log_det_spd`,
  `cholesky_semidefinite` and the covariance classes; `solve_many` for a
  general LU factorization (`lu_solve` still solves one system per call).

## Verification evidence

All commands from the worktree with `PYTHONPATH="src;tests"`, Python 3.12.1,
NumPy 2.2.6 on Windows 11 (Intel Core family 6 model 158, 12 logical CPUs).
Python 3.11.15 has no NumPy, so the NumPy cases skip there.

- `python -m pytest tests/test_linalg_factor_reuse.py -q -p no:cacheprovider`:
  32 passed, 89 subtests passed. Under Python 3.11.15
  (`python -m unittest test_linalg_factor_reuse`): 32 tests, OK, 1 skipped.
- Fails before the fix: with the old threshold line restored,
  `test_scalar_regression`, `test_power_of_two_scaling_is_bit_exact` and the
  `scale=1e-20` subtest of `test_scaled_systems_are_solved` fail with
  "matrix is singular to working precision"; 3 failed, 30 passed. With the
  fix, all pass.
- Callers of `lu_solve`: 22 source files call it (`aerospace/health_monitoring`,
  `causal/synthetic_control`, `inference/{moment_fitting,quantile_regression,
  robust}`, `inverse/{laplace_nonlinear,thermal_correlation}`,
  `measurement/{armax,cubature_ninth_degree,instrument_chain_rounded_aging,
  meta_multilevel,monitors,monitor_delay_ar1,monitor_two_sided,
  monitor_two_sided_ar1,msa_operator_layouts,spectral_adaptive}`,
  `methodlab/combinators`, `processes/markov`, `risk/markov_decision`,
  `timeseries/{arma,var}`). I ran 41 test files: the 15 that mention
  `lu_solve` and 26 more chosen because their names or imports match those
  modules (`pytest -p lu_probe <41 files>`, with a throwaway plugin that is
  not committed: it wraps `lu_solve` and runs the old and the new threshold
  side by side on every call, logging any difference in the outcome or in the
  values): 988 passed, 9 skipped (slow tier), 245,236
  `lu_solve` calls, zero differences. Test files that reach the callers only
  indirectly, and the nine slow-tier tests, were not run.
- `python -m pytest tests/test_linalg_backend.py tests/test_hot_path_equivalence.py
  tests/test_linalg_factor_reuse.py -q -p no:cacheprovider`: 55 passed, 262
  subtests passed (run after the final code; the reference threshold in
  `test_hot_path_equivalence.py` mirrors the new one).
- Hilbert systems `lcm(1..2n-1) H_n`, `n = 4..10` (integer entries exact in
  binary64), three right-hand sides each, both backends, against an exact
  `Fraction` Gauss-Jordan solve. Exact `kappa_inf` runs from 2.838e4 (n = 4) to
  3.536e13 (n = 10). Allowances fixed beforehand: forward error at most
  `(3n+1) kappa u` and backward error at most `n^2 (3n+1) u` with
  `u = 2^-53`. Observed for the first right-hand side (command: a short script
  over the test helpers): forward error at most 0.11 `kappa u` (Python at most
  0.03) and exact backward error at most 0.25 `u`.
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py -q -p no:cacheprovider`: 14 passed.
  `python tools/generate_api_reference.py` then `python -m pytest
  tests/test_api_reference.py`: 2 passed; the count of public names went from
  6378 to 6382.
- `python -m ruff check` on the changed source, test and benchmark files: all
  checks passed; `python -m ruff format --check`: 5 files already formatted;
  `python -m mypy --strict` on `linalg/dense.py`, `linalg/backend.py`,
  `linalg/__init__.py`: no issues found in 3 source files.

Benchmark, `python benchmarks/dense_perf.py --threads 1` (BLAS and OpenMP
threads set to 1; OpenBLAS 0.3.29 bundled with NumPy; 7 repeats after one
warm-up; one machine, so the target of two designated environments is not
met). The raw records are in `benchmarks/results/dense_perf.json` and name the
base commit with a dirty tree, because the benchmark was run before the commit
that adds it. Medians in milliseconds:

| n | k | backend | factor | `solve` x k | `solve_many` |
|---|---|---|---|---|---|
| 32 | 1 | python | 0.633 | 0.127 | 0.132 |
| 32 | 1 | numpy | 0.205 | 0.203 | 0.353 |
| 32 | 32 | python | 0.633 | 3.73 | 3.72 |
| 32 | 32 | numpy | 0.205 | 5.79 | 0.510 |
| 128 | 1 | python | 23.1 | 1.29 | 1.25 |
| 128 | 1 | numpy | 1.41 | 0.607 | 0.908 |
| 128 | 32 | python | 23.1 | 41.6 | 35.6 |
| 128 | 32 | numpy | 1.41 | 18.6 | 1.61 |
| 512 | 1 | python | 1925 | 28.4 | 28.8 |
| 512 | 1 | numpy | 51.7 | 3.95 | 7.63 |
| 512 | 32 | python | 1925 | 975 | 747 |
| 512 | 32 | numpy | 51.7 | 141 | 12.2 |
| 2048 | 1 | numpy | 942 | 32.7 | 45.4 |
| 2048 | 32 | numpy | 942 | 1068 | 129 |

Every case reports a backward error of at most 3.5e-16 and an error against
the manufactured solution of at most 1.0e-15 (the system is built so that
`b = A x` is exact). Ratios of medians with a 95% bootstrap interval:

- `solve_many` against `k = 32` calls of `solve`, NumPy backend: 11.3
  [4.7, 24.2] at n = 32, 11.5 [9.1, 14.5] at n = 128, 11.5 [8.5, 16.5] at
  n = 512, 8.3 [7.5, 10.9] at n = 2048. With one column it is slower than
  `solve`: 0.58 [0.43, 1.66], 0.67 [0.48, 0.75], 0.52 [0.27, 1.00], 0.72
  [0.58, 0.82]. Python backend, `k = 32`: 1.00 [0.68, 1.53], 1.17 [0.91, 1.26],
  1.30 [0.93, 1.56] (intervals include 1); the same ratios in an unpinned run
  were 0.91, 1.12 and 1.33 [1.14, 1.48].
- Speed-up of the NumPy backend (Python median divided by NumPy median),
  factorization through the tuple API: 3.1
  [1.5, 5.4] at n = 32, 16.4 [12.5, 19.0] at n = 128, 37.2 [27.2, 42.6] at
  n = 512. Factorization plus `solve_many` with `k = 32`: 5.5 [2.4, 8.3],
  19.5 [16.6, 25.7], 40.2 [32.1, 47.1]; with `k = 1`: 1.4 [0.8, 2.4] (not
  distinguishable from 1), 10.8 [7.8, 12.3], 30.6 [24.5, 38.5].
- Crossover (the same ratio, Python over NumPy): for a single solve on a
  prepared factor the Python backend is faster at n = 32 (0.37 [0.22, 0.67]
  for `solve_many`), the two are not distinguishable at n = 128 (1.37
  [0.98, 1.75]), and NumPy is faster at n = 512 (3.8 [2.1, 5.2]). Factorization
  plus `k = 32` separate `solve` calls at n = 32 is faster in pure Python
  (0.73 [0.28, 0.96]).
- Where the NumPy factorization spends its time at n = 2048 (median of 7):
  0.29 s converting the tuple matrix to an array, 0.21 s in the LAPACK kernel
  and 0.44 s in the remainder (finiteness check, the triangular copy and the
  tuple view of the factor), of 0.94 s. At n = 512: 17 ms, 4.4 ms and 30 ms of
  52 ms. The tuple boundary dominates once the kernel is fast.
- No claim is made beyond these runs: one machine, one BLAS, a well-conditioned
  diagonally dominant family, the first `k` columns of one manufactured block.
