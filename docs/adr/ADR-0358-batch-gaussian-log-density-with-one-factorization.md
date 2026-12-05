# ADR-0358: Batch Gaussian log density with one factorization

- Status: Accepted (experimental APIs)
- Date: 2026-12-04

## Context

`MultivariateNormal.log_pdf` evaluates one point per call. A caller with a
sample or a design of `n` points either loops over the call (the law keeps its
Cholesky factor, but every call re-validates the point, re-reads `log det` and
adds interpreter overhead) or, worse, rebuilds the law for each point and pays
one factorization per point. The dense backends already retain the factor of a
covariance (ADR-0081) and offer `solve_many` for several right-hand sides
(ADR-0348), but no routine whitens a block of centred points, and the NumPy
backend's single-vector sweep cannot be reused across points.

The formula is the classical Gaussian log density with the Mahalanobis term
evaluated by whitening, `|L^-1 (x - mu)|^2`, a sum of squares that cannot
cancel. No source was read for this change; the equation record (EQ-DIST-MVN-008)
says so.

## Decision

1. **`uncertis.stats.multivariate.batch_log_pdf(law, points, *, labels=None,
   max_block=1024)`** returns a frozen `BatchLogDensity` (`values`, `labels`,
   `blocks`, `max_block`; `labelled()` gives `(label or index, value)` pairs).
   It reads the factor the law retained at construction, so the covariance is
   factored once, whatever the number of points. The constant
   `d log(2 pi) + log det` is formed once. Points are consumed in blocks of at
   most `max_block` (a generator is accepted and never held in full); the
   largest intermediate holds `max_block * d` numbers and there is no
   `(n, d, d)` array. Order is the input order; labels, if given, are returned
   in the same order and must match the point count.
2. **Block step on the factorization.** A new runtime-checkable protocol
   `numerics.linalg.WhiteningCholeskyFactorization` (extends `CholeskyFactorization`;
   the older protocol and `DenseBackend` are unchanged) declares
   `whitened_squared_norms(centered_columns)`. The Python factorization runs
   `solve_lower` per column and adds the squares with `math.fsum`, the same
   operations as `MultivariateNormal.mahalanobis_squared`. The NumPy
   factorization stacks the block into an `n x k` array, runs the existing
   row-wise forward sweep once, squares in NumPy (an overflowing
   square is silent there; see the overflow limits in item 3) and adds each column with `math.fsum`
   without converting the whitened block to tuples. A factorization that lacks
   the method (a third-party backend) is served by a per-row `solve_lower` and
   `fsum`, tested with a stand-in object.
3. **Agreement with `log_pdf`, stated.** `log_pdf` is not changed. Under the
   Python backend the batch value of every point equals the `log_pdf` value
   **bit for bit**, because both evaluate the same operations in the same
   order (`-0.5 * ((d * log(2 pi) + log det) + quadratic)`); the test asserts
   exact equality, also for a single point. It is by construction, not by a
   bound. Under the NumPy backend the block sweep sums each substitution row
   in a different order than the single-vector sweep, so the two differ by
   rounding; the test bounds the relative difference by `1e-13` (the task
   asked for about `1e-13`), and the benchmark observed at most `1.9e-16`
   relative (`2.8e-14` absolute at `d = 50`). **Block size.** Exact
   invariance under `max_block` holds only under the Python backend. Under the
   NumPy backend the values also depend on `max_block` by rounding, because
   the matrix-vector products of the block sweep sum in an order that depends
   on the number of columns: the largest relative difference observed (in
   review, `max_block` 1, 2, 7, 33, 128 against `N`) was `2.2e-16` for a
   well-conditioned covariance, `3.2e-15` at condition number `1e8` and
   `4.6e-14` at `1e14`; the NumPy test uses a ten-dimensional fixture where
   differences occur and asserts `1e-13`. The cross-backend `1e-13` figure
   applies to well-conditioned covariances; the two Cholesky factors differ
   by about `u kappa`, and `log_pdf` shows the same gap. **Overflow.** One
   huge component whose square overflows gives `-inf`; finite squares whose
   sum overflows make `math.fsum` raise `OverflowError`; an overflow inside
   the forward solve gives `nan` (with a `RuntimeWarning` under NumPy).
   `log_pdf` behaves the same way.
4. **Refusals.** A non-positive-definite covariance is refused when the law is
   built (`ValueError: covariance must be positive definite`, existing
   behaviour, tested for an indefinite and a singular matrix); `batch_log_pdf`
   raises `TypeError` for a non-law and for a mean carrying derivative
   variables, and `ValueError` for no point, a wrong dimension, a non-finite
   entry (the message names `points[i]`), a `max_block` that is not a positive
   integer, and a label count that differs from the point count.
5. **No behaviour change.** No existing function was altered except for the
   added methods and protocol. No defect of existing code was found.

## Consequences

- New public names `batch_log_pdf`, `BatchLogDensity` (in `stats.multivariate`, a
  provisional package) and `WhiteningCholeskyFactorization` (in `numerics.linalg`, a
  stable package) are experimental; the integration step registers
  `uncertis.stats.multivariate.batch_normal` as an experimental module.
- Accuracy in the ill-conditioned case is the accuracy of the Cholesky factor:
  for `Sigma = 1 1' + 2^-40 I` (condition number about `3.3e12`) the observed
  relative error against the 40-digit mpmath values was `5.4e-13` or smaller
  (largest at the point of density `-4.0e10`), far below the a priori allowance
  of `60 u kappa max(1, |ref|)`; the allowance is the only claim.
- The speed gain over a loop of `log_pdf` is modest on the Python backend
  (1.3 to 2.4 times) because the per-point triangular solve dominates; on the
  NumPy backend it is 4.4 to 11 times. Against rebuilding the law per point
  the gain is 5.8 to 91 times (extrapolated). See the table below. These are
  one machine and one run.
- The existing `log_pdf` still recomputes `log det` per call; changing that
  was out of scope.

## Verification evidence

Commands run in the worktree with `PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_batch_gaussian.py -q -p no:cacheprovider`:
  21 passed.
- Python 3.11.15, `python -m unittest test_batch_gaussian`: 21 tests, OK
  (skipped=4: the four NumPy-only tests, NumPy is absent there).
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py tests/test_stability.py tests/test_api_reference.py -q -p no:cacheprovider`
  (after `python tools/generate_api_reference.py`): 16 passed.
- `python -m pytest tests/test_architecture.py tests/test_stability.py tests/test_linalg_factor_reuse.py tests/test_batch_gaussian.py -q -p no:cacheprovider`:
  67 passed, 101 subtests passed; and
  `python -m pytest tests/test_linalg_backend.py tests/test_multivariate_laws.py tests/test_multivariate_protocols.py -q -p no:cacheprovider`:
  68 passed, 48 subtests passed (the neighbours of the changed backend and law).
- `python -m ruff check` and `python -m ruff format --check` on the seven
  files I created or changed (code, test, benchmark, oracle script): all
  checks passed, 7 files already formatted. `python -m mypy --strict` on
  `batch_normal.py`, `backend.py` and the two `__init__.py`: no issues.
- `import uncertis` leaves no numpy or scipy module in `sys.modules`
  (fresh interpreter, empty list).

What the tests check, against independent routes: a 3 by 3 rational covariance
`[[4,2,0],[2,5,1],[0,1,3]]` (determinant 44 by cofactors) and seven rational
points with an exact adjugate inverse; the exact inverse really multiplies to
the identity; `log det` against `log(44)` (relative `1e-14`); the
whitened squared norms against the exact quadratic forms (relative `1e-14`);
the final densities against `-(d log 2 pi + log 44 + q)/2` with the exact `q`
(`1e-13`); a standard normal in closed form; chunk sizes 1, 2, 7, `N` and 1000
giving identical values under the Python backend and within `1e-13` under
NumPy (and block counts `ceil(N / size)`); a spy factor that
shows no block exceeds `max_block`; labels and reversed order; a generator
input; the per-row fallback factor; a counting backend that shows one
factorization for the law and none for the batch while rebuilding costs one per
point; points at squared Mahalanobis distance about 1670 (41 sigma; value below
`-700`, finite); a standard normal at 40 sigma (value `-800 - 1.5 log 2 pi`
within `1e-12`); a single overflowing square (`-inf`, equal to `log_pdf`, silent
under NumPy); the ill-conditioned covariance above against 40-digit values
stored in `tests/data/batch_gaussian_oracles.json` (generated by
`tools/oracles/generate_batch_gaussian_oracles.py` from mpmath at 60 and 90
digits, agreeing to 45 digits); the refusals.

Benchmark (`python benchmarks/batch_gaussian.py`, written to
`benchmarks/results/batch_gaussian.json`; Python 3.12.1, NumPy 2.2.6, Windows
11, Intel Family 6 Model 158, 12 logical CPUs; median of 5 runs after a
warm-up; one machine). The `rebuild` column is timed on 100 points and
multiplied by `n`, so it is an extrapolation.

| backend | d | n | loop (s) | batch (s) | loop / batch | rebuild / batch |
|---|---|---|---|---|---|---|
| python | 3 | 1000 | 0.0083 | 0.0042 | 1.96 | 6.6 |
| python | 3 | 10000 | 0.1287 | 0.0545 | 2.36 | 5.8 |
| python | 10 | 1000 | 0.0208 | 0.0110 | 1.88 | 12.0 |
| python | 10 | 10000 | 0.2197 | 0.1330 | 1.65 | 11.4 |
| python | 50 | 1000 | 0.1621 | 0.1215 | 1.33 | 39.0 |
| python | 50 | 10000 | 2.0384 | 1.2840 | 1.59 | 27.9 |
| numpy | 3 | 1000 | 0.0437 | 0.0079 | 5.53 | 19.1 |
| numpy | 3 | 10000 | 0.4532 | 0.0411 | 11.02 | 21.7 |
| numpy | 10 | 1000 | 0.0777 | 0.0178 | 4.37 | 18.6 |
| numpy | 10 | 10000 | 0.7112 | 0.0690 | 10.30 | 38.3 |
| numpy | 50 | 1000 | 0.2276 | 0.0401 | 5.68 | 91.4 |
| numpy | 50 | 10000 | 2.4789 | 0.4612 | 5.38 | 60.8 |

The `rebuild` median is over 2 runs (`max(2, repeats // 2)`), not 5, and the
factorization counts of the NumPy records come from a Python counting backend
(the count of the factorize calls, not a NumPy measurement). Factorization
counts (a counting backend, untimed): constructing the law, 1;
`batch_log_pdf`, 0 more; 50 calls of `log_pdf`, 0 more; 5 rebuilds, 5. The
largest batch-minus-loop difference was 0 on the Python backend and
`2.8e-14` absolute, `1.9e-16` relative on NumPy. The speedup is a benchmark of
this machine; the specification's proposal of 2 times at `N >= 10^4` is met on
the NumPy backend at every `d` and on the Python backend only for `d = 3`
(2.36 times); at `d = 10` and `50` the Python route gives 1.65 and 1.59 times.
The tests did not run under Linux in a container (no container run was made
for this work package).
