# ADR-0437: Variance-reduced stochastic gradient for finite sums (SVRG and SAGA)

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-05

## Context

`numerics.optimize.sgd_minimize` (ADR-0390) runs plain, projected and averaged SGD
on a stochastic objective; its estimator variance does not vanish at the
optimum, so a constant step stalls at a noise floor and a decaying step is
slow. For a finite sum `f(x) = (1/n) sum_i f_i(x)` two methods remove that
floor: SVRG (a snapshot full gradient corrects each component gradient) and
SAGA (a table of the last gradient seen of each component). The ledger row
MR-10-02 listed them as not implemented. A search of `src/uncertis` for
`svrg`, `saga` and `variance_reduced` found only unrelated text.

## Decision

1. **Module** `uncertis.numerics.optimize.stochastic.variance_reduced` (experimental in
   `MODULE_STABILITY`, exported from `uncertis.numerics.optimize`): `svrg_minimize`,
   `saga_minimize`, `VarianceReducedResult`, `sample_ids`,
   `uniform_component_objective`.
2. **Interface.** `component(x, i) -> (loss_i, grad_i)` for `i` in `range(n)`.
   `step_size` has no default (the admissible range depends on the
   smoothness constant). Optional box through `bounds`, applied by
   `numerics.optimize.project_box` after every step; the start must lie in the box.
   The stationarity measure is `box_gradient_mapping` of `sgd` (step 1), used
   read-only.
3. **SVRG** (EQ-OPT-VR-001): `n` evaluations for the snapshot gradient, then
   `m` inner steps (default `2 n`) of two evaluations each. Snapshot rule
   `"last"` (option I of Johnson and Zhang, Figure 1; the default) or
   `"random"` (option II: an index `t` drawn uniformly in `{0, ..., m - 1}`
   before the epoch from the child stream `("variance_reduced", "snapshot",
   epoch)`; the iterate `w_t` after `t` steps is kept, `t = 0` being the epoch's
   snapshot). Memory held between steps: `3 d` floats (iterate, snapshot,
   snapshot gradient), `4 d` with `"random"` (the stored candidate). A full
   pass accumulates the mean loss and gradient in streaming exactly rounded
   sums (Shewchuk partials, equal to `math.fsum`), so it needs `O(d)` memory
   and not the `n d` floats of a list of gradients (a test measures the peak
   with `tracemalloc`).
4. **SAGA** (EQ-OPT-VR-002): the table is built at `x0` with one pass
   (`n` evaluations, counted as a full-gradient pass); one evaluation per
   step; an epoch is `n` steps by default. Memory `(n + 1) d` floats. The
   result carries the final table, the running mean (`table_mean`) and
   `table_mean_drift`, the largest coordinate gap between the running mean and
   the mean recomputed from the table.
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
   stops the run with `status="nonfinite"`. There is no option that skips the
   sample. A gradient of the wrong length is a `ValueError`, not a counted
   failure. A non-finite evaluation can come from the data or from an iterate
   that has diverged (for example a step size that is far too large makes the
   loss overflow at a finite iterate), and the run does not decide which. The
   reported state is the last one with a finite evaluation: if the failing
   evaluation was the first one made at an iterate produced by an inner step,
   that step is undone (iterate, SAGA table row and mean, step and projection
   counters, digest and recorded identifiers return to their values before the
   step; `epochs_completed` follows the step count); a failure in a boundary
   pass (snapshot, monitoring or table initialization) keeps the boundary
   iterate. A step whose unprojected result would not be finite is refused
   before any state changes, the previous iterate is kept, no sample is
   blamed, and `failure_kind` is `"iterate"` (`"component"` for a non-finite
   evaluation, `"none"` otherwise).
9. **Unbiasedness.** For SVRG, given `x` and `w`, `E_i[grad f_i(x) - grad f_i(w)
   + mu] = grad f(x) - mu + mu = grad f(x)` (also Johnson and Zhang, text
   below Eq. (7)). For SAGA the table is fixed before `j` is drawn, so
   `E_j[phi_j] = a` and `E_j[g_j - phi_j + a] = grad f(x)` (also Defazio, Bach
   and Lacoste-Julien, Section 3). Both need uniform draws, which
   `sample_ids` provides.
10. **Sources read and what they say.** Both papers were read from local
    copies: [REF-JOHNSON-ZHANG-2013] (the NIPS 2013 paper: Section 2, Figure 1,
    Section 3 Theorem 1) and [REF-DEFAZIO-BACH-LACOSTE-JULIEN-2014] (arXiv
    v3: Sections 1 to 3, Section 5 Lemma 1, Theorem 1, Corollary 1, and the
    statement of Theorem 2 in Appendix C). The proofs were not checked line by
    line and the experiments were not read. Statements, with the hypotheses
    they need:
    - SVRG, Theorem 1 (p. 3): the procedure with option II only; every
      component convex and `L`-smooth (their Eq. (5)); the average
      `gamma`-strongly convex (Eq. (6)); `alpha = 1/(gamma eta (1 - 2 L eta) m)
      + 2 L eta/(1 - 2 L eta) < 1`; conclusion `E P(w_s) <= P(w*) + alpha^s
      [P(w_0) - P(w*)]` at the snapshots. Option I, the default here and the
      choice the authors use in practice, is not covered. The paper treats the
      unconstrained problem: the projected variant (`bounds`) is covered by no
      theorem read here (the proximal SVRG of Xiao and Zhang was not read).
    - SAGA, Theorem 1 and Corollary 1 (pp. 7 and 8): every `f_i`
      `mu`-strongly convex with `L`-Lipschitz gradient, step `1/(2(mu n +
      L))`, `E||x_k - x*||^2 <= (1 - mu/(2(mu n + L)))^k [||x_0 - x*||^2 +
      n/(mu n + L) (f(x_0) - <f'(x*), x_0 - x*> - f(x*))]` per single step `k`,
      also with a proximal term, so the box projection is covered. The
      relaxation to strong convexity of the average (rate `1 - mu/(6(mu n +
      L))`, step `1/(3(mu n + L))`) is an unproved remark on p. 2. Theorem 2
      (non-strongly convex, each `f_i` convex, step `1/(3L)`): `E F(x_k) -
      F(x*) <= (4n/k) [(2L/n)||x_0 - x*||^2 + f(x_0) - <f'(x*), x_0 - x*> -
      f(x*)]` for the average iterate `x_k = (1/k) sum_{t=1}^k x^t`.
    - The code checks none of these hypotheses. The tests use settings outside
      them (see Consequences) and assert only empirical envelopes.

## Consequences

- On the 24-component ridge fixture of `tests/test_variance_reduced.py`
  (`RidgeProblem(n=24, d=3)`; each component is 0.5-strongly convex, the average
  has strong convexity 1.21 (smallest eigenvalue of its Hessian; the others are
  1.50 and 1.57) and `L = 6.0`), SVRG with step `0.1/L`, seed 1, `x0 = 0` has
  exact objective gap at the starts of epochs 0 to 4 of `1.2e-1`, `1.0e-2`,
  `3.8e-4`, `2.3e-5` and `3.4e-6`, and `1.9e-14` after 12 epochs (1440
  component evaluations). SAGA with step `0.2/L`, 40 epochs (984 evaluations),
  reaches `1.2e-22`. At the same budgets `sgd_minimize` (one component per
  iteration, same seed) reaches, for constant steps `0.05/L`, `0.2/L` and the
  schedule `2/(k + 10)`: `4.2e-3`, `1.5e-2`, `1.9e-4` (1440 evaluations) and
  `2.2e-3`, `2.0e-2`, `3.5e-3` (984 evaluations). This is one fixture and one
  seed; the tests assert only that the variance-reduced gap is at least 100
  times smaller than the best of the three SGD runs, and no general
  superiority is claimed.
- The settings of the envelope tests lie outside the theorems: with step
  `0.1/L`, `m = 48`, `L = 6` and `gamma = 1.21` the `alpha` of Johnson and
  Zhang's Theorem 1 is above 1 (their condition would need `m` of at least
  about 83), the default snapshot rule is option I, and the SAGA step `0.2/L =
  1/30` exceeds `1/(2(mu n + L)) = 1/36` for the component modulus `mu = 0.5`.
  The envelopes (0.3 per epoch for SVRG against observed ratios of about 0.13
  to 0.16, 0.6 for SAGA) are empirical with wide margins.
- SVRG pays two evaluations per inner step; storing snapshot gradients would
  trade memory `n d` for one evaluation. Not done.
- Not covered: mini-batches, adaptive steps or inner lengths, SARAH/SVRG++
  variants, non-box constraints (and any proof for the projected SVRG),
  nonconvex guarantees, parallel execution (identifiers are worker-independent
  but the loop is serial), restarts, saving the snapshot component gradients
  (which would trade `n d` floats for one evaluation per step).

## Verification evidence

Commands run at the repository root (base 9c55d815) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_variance_reduced.py`: 39 passed (Python 3.12);
  `python -m unittest test_variance_reduced` under the uv Python 3.11: 39
  tests OK.
- Oracles in the tests (none imports the module): the ridge optimum and the
  box optimum in exact `Fraction` (active-set enumeration), an exact rational
  replay of both algorithms on the recorded identifiers (final iterate, SAGA
  table), identifiers recomputed from `RandomStream`, exact gradients for the
  tolerance certificate, fixtures MI-47 and MI-48 through the finite-sum route.
- Added in the second pass: the option-II index `t` in `{0, ..., m - 1}` (a
  test finds a seed with `t = 0`, which returns the snapshot, and the
  mutant `randrange(1, m + 1)` fails two tests), the exact running mean of SAGA
  compared with the mean of the exact table, failure tests for SVRG (at the
  iterate and at the anchor) and SAGA, a divergence test, an overflow test, and
  a `tracemalloc` test (peak about 13 kB against more than 640 kB for a pass
  that keeps the gradients).
- Negative controls (kept out of the commit): the SAGA running-mean update with
  the wrong sign fails `test_interpolation_case_recovers_the_generating_point`;
  the SAGA table difference with the wrong sign fails `test_mi47_two_point_mean`;
  the SVRG snapshot-gradient term with the wrong sign fails
  `test_svrg_last_matches_exact_replay`; storing the negated gradient in the
  SAGA table fails `test_box_solution_and_feasibility` (each run stopped at the
  first failure).
