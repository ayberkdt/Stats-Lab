# ADR-0371: Goal-oriented sensor selection with the matrix-free QoI covariance

- Status: Accepted (experimental)
- Date: 2026-12-04

## Context

For a linear(ized) Gaussian problem `y = A x + eps`, `x ~ N(mu, P P')`, the
decision-relevant object is often the `q x q` posterior covariance `G C_S G'`
of a few quantities of interest `G x`, and the design question is which rows
`S` of `A` (candidate sensors) to use. The library had the parts, none of them
joined:

- `measurement.design.optimal.linear`: `linear_design_criteria` (goal value
  `trace(Q C Q')`, EQ-DES-LIN-004), `greedy_linear_design(criterion="goal")`
  with the rank-one update (EQ-DES-LIN-006) and `exhaustive_linear_design`
  (EQ-DES-LIN-008). All of them take candidate rows as a dense matrix and
  form the `n x n` posterior covariance.
- `measurement.design.optimal.linear_robust`: `greedy_operator_a_design` and
  `operator_d_criterion`. They avoid a dense posterior, but they score the A
  criterion `trace(C)` (a Hutchinson estimate) or the D criterion, never a
  goal, and take dense candidate rows.
- `measurement.design.metrology.gain_estimators`: `goal_oriented_variance` and
  `goal_oriented_exchange_design`. Dense, for the exact EIG family.
- `inverse.qoi_posterior_covariance` (ADR-0362): the exact `G C_post G'` by
  `q` conjugate-gradient solves on `I + K'K`, from actions of `A`, `A'`, `P`,
  `P'` and `G'`. No design module used it.

Nothing selected sensors for a goal from operator actions, so a problem with
`n = 1000` or more could not be designed without a dense posterior.

## Decision

`uncertis.measurement.design.optimal.goal_sensors` adds two public names, experimental
like the rest of `measurement.design`: `greedy_goal_sensor_design` and
`GoalSensorDesignResult`. It reuses `inverse.qoi_posterior_covariance` for
every candidate evaluation and the existing operators `SelectionOperator`,
`ComposedOperator` and `DiagonalCovariance`; it does not reimplement the CG
solve, the whitening or the QoI algebra. No existing module changes except the
export list of `uncertis.measurement.design`.

1. **Criterion (EQ-DES-GSEL-001).** `J(S) = sum_i w_i (G C_S G')_ii`, weights
   `w_i >= 0` with at least one positive (all one by default). For `w = 1` this
   is the goal value of EQ-DES-LIN-004; for general `w` it equals
   `trace(Q C Q')` with `Q = diag(sqrt w) G`, which is how the dense routes are
   called in the tests.
2. **Selection.** Candidate `j` is row `j` of `A`; `A` is an operator or a
   dense matrix, noise is independent with a variance per candidate. `A`, `G`
   and the prior factor are resolved and wrapped once before the loop (a dense
   prior factor is not copied per candidate). Each round scores every eligible
   `j` not in `S` by `J(S + {j})` and keeps the smallest; exact ties go to the
   lowest index; the eligible candidates may be given in any order. A
   restriction of `A` to rows still applies all of `A`, so an application costs
   the same for every `S`. Two routes (`method`):
   - `"rank_one"` (default): the identity of item 5, one call of
     `qoi_posterior_covariance` per chunk of candidates with the quantities
     `[G; rows of the chunk]`; none in the first round.
   - `"recompute"`: one call per candidate on the rows `S + {j}` (`q` solves
     each); the reference route of the tests.
3. **Accounting.** The result carries the criterion path `values`, the `gains`,
   the value and the a posteriori error bound of every candidate in every round,
   the margin to the runner-up, the solves, CG iterations and applications of
   `I + K'K` per round and in total, the largest true relative residual, and
   the application counts of `A`, `P` and `G` measured by wrappers. A round is
   one sweep over the remaining candidates; a final sweep that ends the run
   early is recorded as a round without a selected index.
4. **Accuracy, ties and the stop rule (derived here).** The QoI covariance
   returns `w_i` with a true residual `r_i`, `||r_i|| = rho_i ||b_i||`,
   `rho_i <= 10 tol` (enforced by the function). Since `||(I + K'K)^-1|| <= 1`,
   an entry errs by at most `beta_i beta_j (rho_i + rho_j)/2`, with
   `beta_i^2 = (G C0 G')_ii` (ADR-0362 has the bound `10 tol beta_i beta_j`;
   this is its form in the measured residuals). For recomputation the value
   bound is `sum_i w_i beta_i^2 rho_i`. For the rank-one value
   `J(S) - sum_i w_i u_i^2/(s^2 + d)` the errors of `u` (`<= beta_i gamma
   eta_i`, `eta_i = (rho_i + rho_c)/2`) and of `d` (`<= gamma^2 rho_c`,
   `gamma^2 = a'C0 a`), with `|u_i| <= beta_i gamma` and
   `D_lo = s^2 - gamma^2 rho_c`, give the added term
   `sum_i w_i beta_i^2 gamma^2 [eta_i (2 + eta_i)/D_lo + gamma^2 rho_c/(s^2 D_lo)]`;
   it is finite only when `D_lo > 0`. The bounds cover the CG truncation in
   exact arithmetic of the inner products; rounding is not included (the
   first, solve-free round carries an allowance of `64 eps J(empty)`). Two
   versions are reported and used differently:
   - the **a posteriori** bounds, from the measured residuals, decide: a round
     is `resolved` when every other candidate exceeds the winner by more than
     the sum of the two bounds, and a round whose best gain is not above its
     bound adds no sensor (stop reason `"no_resolved_gain"`);
   - the **a priori** bound (`rho = 10 tol`, the largest over all evaluated
     candidates) is reported as `value_error_bound`; for recomputation it is
     `10 tol sum_i w_i (G C0 G')_ii`; for the rank-one route it can be `inf` at
     a loose tolerance.
   `resolved = False` means that the bounds do not certify the choice; it does
   not mean that the computed values are inaccurate. On small problems the
   bounds are far above the actual error: `K_S'K_S` has rank at most `|S|`, so
   `I + K_S'K_S` has at most `|S| + 1` distinct eigenvalues and CG stops in at
   most `|S| + 1` iterations in exact arithmetic whatever the tolerance (the
   a priori factor 10 and the condition number `1 + lambda_max` play no part).
   Because a gain below its bound is not taken, the routine can stop earlier
   than `greedy_linear_design`, which takes any positive gain: on the data of the
   near-tie test the dense route gives two sensors and this routine one, at a
   loose tolerance. It agrees with the dense route when every round is
   resolved and gains are above their bounds.
5. **Rank-one identity in the QoI space (derived here).** Let `C = C_S`, `a` a
   candidate row with noise variance `s^2`, `u = G C a` and `d = a' C a`.
   Sherman-Morrison, `C+ = C - C a a' C/(s^2 + d)` (EQ-DES-LIN-006), gives
   `G C+ G' = G C G' - u u'/(s^2 + d)`, so `J` falls by
   `sum_i w_i u_i^2/(s^2 + d)`. Comparing `q + 1` solves for one candidate
   (its row appended to the quantities) with `q` for recomputing it suggests
   that the update is not cheaper; per candidate it is not, but one call per round with the quantities
   `[G; rows of all remaining candidates R]` returns `G C G'`, every `u_j` (cross
   block) and every `d_j` (diagonal) in `q + |R|` solves, against `q |R|`. The
   routine uses it. In the first round (`S` empty) `C = C0`, so `u_ij =
   (P'g_i)'(P'a_j)` and `d_j = |P'a_j|^2` need no solve. The obstacle is the
   size of the call, not the solve count: the quantity matrix returned is
   `(q + c) x (q + c)` for `c` candidates and costs `(q + c)^2 r`
   multiplications for its inner products, which is quadratic in `N`; the
   routine therefore takes the candidates in chunks (`chunk_size`, default 64),
   each costing `q` extra solves. Counts: six-state case (`N = 8`, `q = 3`,
   budget 4) 27 solves (rounds of 0, 10, 9 and 8) against 78; `n = 1000`
   (`N = 10`, `q = 3`, budget 3) 23 solves (0, 12, 11) against 81.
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

- The cost of the default route for budget `k` over `N` eligible candidates,
  without early stop and in one chunk per round, is `sum_{t=1}^{k-1} (q + N - t)`
  solves (no solve in the first round); recomputation costs
  `q (N + (N - 1) + ... + (N - k + 1))`. Candidate subsets replace `N` by the
  number of eligible candidates, chunking adds `q` per extra chunk, and a run
  that stops with `no_resolved_gain` pays a full last sweep without selecting.
- At the sizes of the tests the bounds are far above the actual error, because
  CG stops in at most `|S| + 1` iterations; they are bounds, not estimates. A
  random-problem test with tolerances 0.3, 0.1 and 0.03 (where CG stops at the
  tolerance) reaches 1.5e-2 of the a posteriori bound for the rank-one route and
  0.58 for recomputation.
- The a priori bound of the rank-one route is `inf` when a candidate variance
  is below `gamma^2 10 tol`, which happens at loose tolerances; the a posteriori
  bounds still decide.
- The greedy path can be suboptimal by a large margin; the exhaustive oracle is
  available through the dense reduction used in the larger test.
- `uncertis.measurement.design` is already experimental; no change to `MODULE_STABILITY`.
  `docs/api-reference.md` and `docs/api-signatures.json` list the names and the
  new keywords `method` and `chunk_size` (regenerated).
- Corrections to the first version: the rank-one route replaces the claim that
  it is not cheaper; a dense prior factor is resolved once (the first commit
  built a `DenseOperator` per evaluation, 35 for 33 evaluations in the
  reviewer's reproducer); the equation record states that the budget is
  checked against the eligible candidates.

## Verification evidence

Commands run from the worktree with `PYTHONPATH="src;tests"`:

- `python -m unittest test_goal_sensor_selection`: 35 tests OK on Python 3.12.1
  and on Python 3.11.15; `python -m pytest tests/test_goal_sensor_selection.py`:
  35 passed.
- References are independent routes: the data-space formula
  `G C0 G' - G C0 A_S' (A_S C0 A_S' + R_S)^-1 A_S C0 G'` in exact `Fraction`
  arithmetic for every candidate of every round of the small case and of 8
  random integer problems; the dense `greedy_linear_design(criterion="goal")`
  and `exhaustive_linear_design` on the `n = 6` case; the same dense routes on
  the data-space model of the pair `(A x, G x)` (dimension `N + q = 13`) for
  `n = 1000`.
- Small case (`n = 6`, `N = 8`, `q = 3`, weights 1, 2, 1, budget 4): both routes
  select `(4, 3, 2, 7)`, as the dense greedy does; values 68.4265, 48.3461,
  32.6451, 20.0466 against the prior value 108; every candidate value within
  its a posteriori bound (plus a 1e-11 rounding allowance) and within the a
  priori bound of its exact value, largest error below `1e-10`. Rank one: 27
  solves (0, 10, 9, 8) and 133 applications of `I + K'K`; recompute: 78 solves
  (24, 21, 18, 15) and 414 applications.
- Counts: wrappers around `A`, `P` and `G` give exactly the reported counts;
  `precision_applications = cg_iterations + 2 solves` on both routes, with a
  zero right-hand side included; per-solve iterations are at most `|S| + 1`.
- Bounds that can fail (`BoundStressTest`): 8 random integer problems
  (`n = 6`, `N = 9`, `q = 2`, budget 5) at tolerances 0.3, 0.1, 0.03 on both
  routes; no value outside its a posteriori or a priori bound, the largest
  error is 1.5e-2 of the a posteriori bound (rank one) and 0.58 (recompute),
  and every resolved round selects the exact minimiser. A bound smaller by a
  factor of 1e6 (mutation) fails 3 tests (rank one) and 2 tests (recompute).
- Larger case (`n = 1000`, `N = 10` blurred point readings, Brownian prior,
  three local averages, weights 1, 2, 1, budget 3): a sentinel raises on
  exact unit-vector probes of `A` (forward) and `P` (both ways), shown to fire
  on `numerics.linalg.materialize`; `A'` is applied to data-space unit vectors, one per
  candidate row, which is legitimate and not guarded. Both routes select the
  same three sensors as the dense data-space route, with values within the
  a priori bound plus `1e-10`; rank one 23 solves (0, 12, 11), recompute 81.
  The sentinel catches exact probes only, not scaled or random ones (as in
  ADR-0362); it is evidence of structure, not of memory.
- Ties, near ties, empty and unsorted inputs: identical rows tie exactly and
  the lowest index wins with margin `0.0`; at tolerance 0.3 (recompute) a pair
  with exact margin 5.8e-11 is computed as a tie and reported unresolved, while
  the solve-free first round of the rank-one route computes it and certifies
  it; a positive exact gain of 5.8e-11 below its bound stops the run where the
  dense route takes the sensor; a run can select nothing (prior covariance
  returned); candidates in any order give the dense greedy of those rows; a
  dense prior factor causes 3 `DenseOperator` constructions (A, G, P) on both
  routes.
- Mutations of the module against the test file: picking the largest value,
  ties to the highest index, ignoring the weights, the rank-one sign, the
  rank-one denominator without noise, the first-round denominator without noise,
  stopping on a non-positive gain, resolving without the bounds, chunking
  ignored and the two 1e-6 scalings of the a posteriori bound each fail at least one test (1 to 13).
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py tests/test_release_evidence.py
  tests/test_oracle_registry.py -q -p no:cacheprovider`: 110 passed, 102
  subtests passed.
