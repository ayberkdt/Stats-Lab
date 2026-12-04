# ADR-0371: Goal-oriented sensor selection with the matrix-free QoI covariance

- Status: Accepted (experimental)
- Date: 2026-12-04

## Context

For a linear(ized) Gaussian problem `y = A x + eps`, `x ~ N(mu, P P')`, the
decision-relevant object is often the `q x q` posterior covariance `G C_S G'`
of a few quantities of interest `G x`, and the design question is which rows
`S` of `A` (candidate sensors) to use. The library had the parts, none of them
joined:

- `design.linear_optimal`: `linear_design_criteria` (goal value
  `trace(Q C Q')`, EQ-DES-LIN-004), `greedy_linear_design(criterion="goal")`
  with the rank-one update (EQ-DES-LIN-006) and `exhaustive_linear_design`
  (EQ-DES-LIN-008). All of them take candidate rows as a dense matrix and
  form the `n x n` posterior covariance.
- `design.linear_optimal_extended`: `greedy_operator_a_design` and
  `operator_d_criterion`. They avoid a dense posterior, but they score the A
  criterion `trace(C)` (a Hutchinson estimate) or the D criterion, never a
  goal, and take dense candidate rows.
- `design.measurement_design_eig`: `goal_oriented_variance` and
  `goal_oriented_exchange_design`. Dense, for the exact EIG family.
- `inverse.qoi_posterior_covariance` (ADR-0362): the exact `G C_post G'` by
  `q` conjugate-gradient solves on `I + K'K`, from actions of `A`, `A'`, `P`,
  `P'` and `G'`. No design module used it.

Nothing selected sensors for a goal from operator actions, so a problem with
`n = 1000` or more could not be designed without a dense posterior.

## Decision

`probstat.design.goal_sensor_selection` adds two public names, experimental
like the rest of `design`: `greedy_goal_sensor_design` and
`GoalSensorDesignResult`. It reuses `inverse.qoi_posterior_covariance` for
every candidate evaluation and the existing operators `SelectionOperator`,
`ComposedOperator` and `DiagonalCovariance`; it does not reimplement the CG
solve, the whitening or the QoI algebra. No existing module changes except the
export list of `probstat.design`.

1. **Criterion (EQ-DES-GSEL-001).** `J(S) = sum_i w_i (G C_S G')_ii`, weights
   `w_i >= 0` with at least one positive (all one by default). For `w = 1` this
   is the goal value of EQ-DES-LIN-004; for general `w` it equals
   `trace(Q C Q')` with `Q = diag(sqrt w) G`, which is how the dense routes are
   called in the tests.
2. **Selection.** Candidate `j` is row `j` of `A`; `A` is an operator or a
   dense matrix, noise is independent with a variance per candidate. Each round
   evaluates `J(S + {j})` for every eligible `j` not in `S` by one call of
   `qoi_posterior_covariance` on `SelectionOperator(N, S+{j}) A` with the
   diagonal noise of those rows, and keeps the smallest value. Exact ties go to
   the lowest index. A restriction of `A` to rows still applies all of `A`, so
   an application costs the same for every `S`.
3. **Accounting.** The result carries the criterion path `values`, the `gains`,
   the value of every candidate in every round (`candidate_values`), the margin
   to the runner-up, the solves, CG iterations and applications of `I + K'K`
   per round and in total, the largest true relative residual, and the totals of
   the applications of `A`, `P` and `G`. A round is one sweep over the remaining
   candidates. A final sweep that ends the run early is recorded as a round
   without a selected index.
4. **Accuracy and ties (derived here).** ADR-0362 shows that an entry of the
   returned matrix errs by at most `10 tol sqrt(C0_ii C0_jj)`, with `C0 = G C0 G'`
   the prior covariance of the quantities. For a diagonal entry this is
   `10 tol (G C0 G')_ii`, so every computed `J` errs by at most
   `e = 10 tol sum_i w_i (G C0 G')_ii`; `e` is reported as `value_error_bound`.
   If the runner-up exceeds the winner by more than `2 e`, then
   `J*(winner) <= J(winner) + e < J(runner) - e <= J*(runner)`, and the same
   holds for every other candidate, so the winner is the exact minimiser among
   the evaluated candidates; the round is flagged `resolved`. A round whose best
   gain is not above `2 e` adds no sensor (stop reason `"no_resolved_gain"`):
   such a gain is below what the stopping rule can resolve.
5. **Rank-one update in the QoI space (derived here, not used).** Let
   `C = C_S`, `a` a candidate row with noise variance `s^2`, `u = G C a` and
   `d = a' C a`. Sherman-Morrison, `C+ = C - C a a' C/(s^2 + d)` (EQ-DES-LIN-006),
   multiplied by `G` on the left and `G'` on the right gives
   `G C+ G' = G C G' - u u'/(s^2 + d)`, so the criterion falls by
   `sum_i w_i u_i^2/(s^2 + d)`. The QoI route obtains `u` and `d` of one
   candidate from `[[G C G', u], [u', d]]`, the covariance of the quantities with
   the row `a'` appended, which costs `q + 1` solves, against `q` for
   recomputing `S + {j}`. The update is therefore not cheaper through the
   existing function and the routine recomputes. The identity is tested against
   recomputation (floats, and exactly in `Fraction` arithmetic), and the solve
   counts `q + 1` against `q` are asserted. A cheaper variant would need the
   solution vectors `(I + K'K)^-1 P' g_i`, which `QoICovariance` does not return;
   with them `u` of every candidate is a product of `A P` with the solution and
   only `d` needs a solve per candidate. That change to `qoi_covariance` is not
   made here.
6. **Greedy is not optimal.** Two exhibited cases, both with exhaustive
   comparison in the tests. With rows `(1, 0)`, `(-2, -2)`, `(2, -2)`, unit
   noise, prior `I`, goal `2 x_1` and budget 2, greedy takes row 0 (`J = 2`) and
   then row 1 (`J = 10/7`), whereas the pair `{1, 2}` gives `4/9`; all three are
   exact `Fraction` values. In an `n = 6`, `N = 8`, `q = 3` integer case with
   weights `(1, 2, 1)` and budget 4, greedy ends at 20.0466 on `{2, 3, 4, 7}` and
   the exhaustive optimum is 15.5386 on `{2, 3, 5, 7}`; the same dense greedy
   route picks the same four sensors as the new routine.
7. **Refusals.** An empty candidate set, a repeated or out-of-range candidate
   index, a budget of zero, a non-integer budget, a budget larger than the number
   of eligible candidates, invalid weights (wrong length, negative, not finite,
   all zero), invalid noise variances, a goal with zero prior variance (the
   weighted trace of `G C0 G'` is zero, for example a zero quantity matrix or a
   quantity outside the range of a rank-deficient prior), and everything
   `qoi_posterior_covariance` refuses (dimension mismatches, a non-positive
   tolerance, a solve that does not converge, a failed true-residual check).
   No partial result is returned for a refused input.

Not covered: costs and budgets in cost units, repeated sensors, correlated
noise across candidates, an exhaustive matrix-free search, lazy evaluation
(the criterion is not submodular in general, so a lazy greedy would not be
valid), nonlinear forward maps beyond a Jacobian wrapped as an operator.

## Consequences

- The cost is `q` solves per remaining candidate per round, so a run of budget
  `k` over `N` candidates takes `q (N + (N - 1) + ... + (N - k + 1))` solves.
  The rank-one variant would reduce this only after the change to
  `qoi_covariance` described above.
- At the sizes of the tests the bound `e` is far above the actual error
  (the CG solves finish in a few iterations, so the error is near rounding),
  and it is a bound, not an estimate.
- The greedy path can be suboptimal by a large margin; the exhaustive oracle
  is available through the dense reduction used in the larger test.
- `probstat.design` is already experimental; no change to `MODULE_STABILITY`.
  `docs/api-reference.md` and `docs/api-signatures.json` list the two names
  (regenerated).

## Verification evidence

Commands run from the worktree `eng-e31` with `PYTHONPATH="src;tests"`:

- `python -m unittest test_goal_sensor_selection`: 28 tests OK on Python 3.12
  (also `python -m pytest tests/test_goal_sensor_selection.py`: 28 passed) and 28
  tests OK on Python 3.11.15 (7.1 s).
- References are independent routes: the data-space formula
  `G C0 G' - G C0 A_S' (A_S C0 A_S' + R_S)^-1 A_S C0 G'` in exact `Fraction`
  arithmetic for every candidate of every round of the small case; the dense
  `greedy_linear_design(criterion="goal")` and `exhaustive_linear_design` on the
  `n = 6` case; the same dense routes on the data-space model of the pair
  `(A x, G x)` (dimension `N + q = 13`) for `n = 1000`.
- Small case (`n = 6`, `N = 8`, `q = 3`, weights 1, 2, 1, budget 4): indices
  `(4, 3, 2, 7)` equal the dense greedy; values 68.4265, 48.3461, 32.6451,
  20.0466 against the prior value 108; every candidate value within the bound
  `e = 1.08e-7` of its exact value (largest error below `1e-10`); 78 solves
  (8, 7, 6, 5 evaluations of 3 solves each) and `cg_iterations + 2 solves =`
  414 applications of `I + K'K`.
- Counts: wrappers around `A`, `P` and `G` give exactly the reported counts
  (applications of `A` forward and transpose both equal the applications of
  `I + K'K`; `P'` additionally once per solve for the right-hand sides; `G'`
  once per solve).
- Larger case (`n = 1000`, `N = 10` blurred point readings, Brownian prior,
  three local averages, weights 1, 2, 1, budget 3): the operators are wrapped in
  a sentinel that raises when a unit vector is applied, shown to fire on
  `linalg.materialize`; the selection and the three values equal the dense
  data-space route within `1e-8`, all rounds resolved, 81 solves in rounds of
  10, 9 and 8 evaluations, under 100 CG iterations per solve. At tolerance
  `1e-3` the last round's values stay inside the bound against exact `Fraction`
  values of the data-space model. The sentinel catches exact unit-vector probes
  only, not scaled or random probes (as in ADR-0362); it is evidence of
  structure, not of memory.
- Ties and near ties: identical rows tie exactly and the lowest index wins with
  margin `0.0`; a pair of rows whose exact margin is `5.8e-11` is reported
  unresolved; a positive exact gain below `2 e` is not taken.
- Mutations of the new module, each run against the test file (26 tests at the
  time of the first eight): picking the largest value fails 8 tests, ties to the
  highest index 2, ignoring the weights 8, removing the factor 10 of the bound 1,
  re-evaluating chosen candidates 6, using the noise of the wrong candidate 5,
  taking the initial value from the first posterior 6. Two mutants survived the
  first run (stopping on a non-positive gain instead of `2 e`, and resolving a
  round at margin zero instead of `2 e`); the near-tie tests were added and now
  fail 1 test each for those two.
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py -q -p no:cacheprovider`:
  see the notes file for the final line.
- `python -m unittest test_oracle_registry test_release_evidence`: 94 tests OK
  after `python tools/generate_api_signatures.py`.
