# ADR-0437: Variance-reduced stochastic gradient for finite sums (SVRG and SAGA)

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-05

## Context

`optimization.sgd_minimize` (ADR-0390) runs plain, projected and averaged SGD
on a stochastic objective; its estimator variance does not vanish at the
optimum, so a constant step stalls at a noise floor and a decaying step is
slow. For a finite sum `f(x) = (1/n) sum_i f_i(x)` two methods remove that
floor: SVRG (a snapshot full gradient corrects each component gradient) and
SAGA (a table of the last gradient seen of each component). The ledger row
MR-10-02 listed them as not implemented. A search of `src/probstat` for
`svrg`, `saga` and `variance_reduced` found only unrelated text.

## Decision

1. **Module** `probstat.optimization.variance_reduced` (experimental in
   `MODULE_STABILITY`, exported from `probstat.optimization`): `svrg_minimize`,
   `saga_minimize`, `VarianceReducedResult`, `sample_ids`,
   `uniform_component_objective`.
2. **Interface.** `component(x, i) -> (loss_i, grad_i)` for `i` in `range(n)`.
   `step_size` has no default (the admissible range depends on the
   smoothness constant). Optional box through `bounds`, applied by
   `optimization.project_box` after every step; the start must lie in the box.
   The stationarity measure is `box_gradient_mapping` of `sgd` (step 1), used
   read-only.
3. **SVRG** (EQ-OPT-VR-001): `n` evaluations for the snapshot gradient, then
   `m` inner steps (default `2 n`) of two evaluations each. Snapshot rule
   `"last"` or `"random"` (an index drawn uniformly in `1..m` before the epoch
   from the child stream `("variance_reduced", "snapshot", epoch)`; the iterate
   at that step is kept). Memory: `3 d` floats (iterate, snapshot, snapshot
   gradient).
4. **SAGA** (EQ-OPT-VR-002): the table is built at `x0` with one pass
   (`n` evaluations, counted as a full-gradient pass); one evaluation per
   step; an epoch is `n` steps by default. Memory `(n + 1) d` floats. The
   result carries the final table and `table_mean_drift`, the largest
   coordinate gap between the running mean and the mean recomputed from the
   table.
5. **Sample identifiers.** Epoch `e` draws identifiers in blocks of 256 from
   `RandomStream(seed).child("variance_reduced", "ids", e, block)`, using
   `randrange(n)`; `sample_ids(n, seed, epoch, start, count)` returns any slice
   by recomputing only the blocks it touches, so the sequence depends only on
   `(seed, epoch, position)` and not on how work is split among workers. The
   result holds a SHA-256 digest of the `epoch:id` pairs of the inner steps
   taken, and the sequence itself with `record_ids=True`.
6. **Cost accounting.** Every component call is counted. `gradient_evaluations`
   covers the optimizer (inner steps, snapshot passes, table initialization);
   `full_gradient_passes` and `full_gradient_evaluations` count the passes over
   all components; `monitoring_evaluations` counts optional passes made only to
   track the objective and gradient mapping (`monitor=True` or a `tolerance`).
   SVRG's snapshot pass supplies the boundaries `0..epochs-1` at no extra
   cost, SAGA's table is stale so each boundary costs `n` monitoring calls.
7. **Status rules.** A run ends with `"max_iterations"` after the epoch
   budget. With `tolerance`, the full gradient mapping at an epoch boundary is
   evaluated from all components with exactly rounded sums; if its norm is at
   most the tolerance the status is `"converged"` and `converged` is `True`:
   a deterministic statement about that point (not an estimate). Without a
   tolerance `converged` is `False`. Convexity is not checked, so the word
   "converged" certifies stationarity of the mapping, not global optimality.
8. **Failure accounting** (as in `sgd_minimize`, no silent drop). A component
   whose loss or any gradient entry is not finite is counted
   (`nonfinite_evaluations`, `failed_sample_ids`, `failure_rate`) and either
   raises `ValueError` naming the sample (`on_nonfinite="raise"`, default) or
   stops the run with `status="nonfinite"` keeping the last valid iterate (and
   SAGA table). There is no option that skips the sample. A gradient of the
   wrong length is a `ValueError`, not a counted failure.
9. **Unbiasedness (derived here).** For SVRG, given `x` and `w`,
   `E_i[grad f_i(x) - grad f_i(w) + mu] = grad f(x) - mu + mu = grad f(x)`.
   For SAGA, given the table and `j` uniform, `E_j[g_j - phi_j + a] = grad f(x)
   - a + a`. Both statements need uniform draws, which `sample_ids` provides.
10. **Convergence statements and what was read.** The papers (Johnson and Zhang
    2013; Defazio, Bach and Lacoste-Julien 2014) were not available to this
    work (no download is allowed) and were not read. The hypotheses recalled
    for them, flagged as unverified against the sources, are: components convex
    and `L`-smooth, strongly convex average, a step of order `1/L` for SVRG
    with an inner length of the order of the condition number (geometric
    decrease of the expected objective gap per epoch) and of order
    `1/(mu n + L)` for SAGA (geometric decrease of the expected squared
    distance to the solution). No bibliography key was added; the module,
    the equation records and this record name the papers in plain text with
    "classical, not read" and no page numbers. The code checks none of the
    hypotheses and the tests assert only an empirical envelope.

## Consequences

- On the 24-component ridge fixture of the tests (`L = 6.0`, strong convexity
  `0.5`, step `0.1/L` for SVRG), the exact objective gap at the start of epochs
  0, 1, 2, 3, 4 is `2.2e-1`, `2.4e-2`, `3.6e-3`, `2.8e-4`, `1.5e-5` (the
  calibration run, `.claude/tmp/math/m29w/calib.py` outside the repository, not
  a guarantee). At the equal budget of 1440 component evaluations, SVRG reached a gap of
  about `8e-14`; constant-step SGD at 0.05/L and 0.2/L reached `7.5e-3` and
  `2.7e-2` and a `2/(k+10)` schedule `3.4e-4`. This is one fixture; the tests
  assert only that the variance-reduced gap is at least 100 times smaller than
  the best of three SGD runs, and no general superiority is claimed.
- SVRG pays two evaluations per inner step; storing snapshot gradients would
  trade memory `n d` for one evaluation. Not done.
- Not covered: mini-batches, adaptive steps or inner lengths, SARAH/SVRG++
  variants, non-box constraints, nonconvex guarantees, parallel execution
  (identifiers are worker-independent but the loop is serial), restarts.

## Verification evidence

Commands run at the repository root (base 9c55d815) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_variance_reduced.py`: 33 passed (Python 3.12);
  `python -m unittest test_variance_reduced` under the uv Python 3.11: 33
  tests OK.
- Oracles in the tests (none imports the module): the ridge optimum and the
  box optimum in exact `Fraction` (active-set enumeration), an exact rational
  replay of both algorithms on the recorded identifiers (final iterate, SAGA
  table), identifiers recomputed from `RandomStream`, exact gradients for the
  tolerance certificate, fixtures MI-47 and MI-48 through the finite-sum route.
- Negative controls (kept out of the commit): the SAGA running-mean update with
  the wrong sign fails `test_interpolation_case_recovers_the_generating_point`;
  the SAGA table difference with the wrong sign fails `test_mi47_two_point_mean`;
  the SVRG snapshot-gradient term with the wrong sign fails
  `test_svrg_last_matches_exact_replay`; storing the negated gradient in the
  SAGA table fails `test_box_solution_and_feasibility` (each run stopped at the
  first failure).
