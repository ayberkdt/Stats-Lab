# ADR-0441: Wasserstein distributionally robust expectation on a finite support

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-05

## Context

`engineering.risk.measures.dro` (ADR-0391) bounds the worst-case expectation of a finite-scenario
loss over total-variation and Kullback-Leibler balls around nominal
probabilities. Document 11 of the mathematical-infrastructure specification
defers Wasserstein ambiguity: it must not be offered through a broad dual
formula without a theorem and a test, and the radius must stay a modelling
input that is never calibrated. Requirement row MR-11-08 therefore reads
"Wasserstein DRO is not implemented". The narrow case that can be solved
exactly and checked from first principles is a finite one: an empirical
distribution on `n` atoms, a finite candidate set that may carry the worst-case
mass, a stated ground distance, an order `p >= 1` and a radius `rho`.

## Decision

1. **Module.** `uncertis.engineering.risk.measures.wasserstein_dro` (experimental, exported from
   `uncertis.engineering.risk`): `worst_case_expectation_wasserstein` (losses, distance
   matrix), `worst_case_expectation_wasserstein_points` (points, a loss callable
   or values, a metric), `ground_distance_matrix` (`euclidean`, `l1`, `linf`,
   `discrete`, or a callable), `wasserstein_dual_bound` and the result class
   `WassersteinWorstCase`, plus the constants `WASSERSTEIN_METRICS` and
   `MAX_WASSERSTEIN_ORDER` (64). The existing LP-like code was inspected and not
   reused: `solve_convex_qp` is a strictly convex QP method with active sets,
   `engineering.risk.regions.polytope_lot._simplex` is a private dense floating-point
   routine for a Chebyshev-ball program, and `stats.information.transport` solves the
   plain transportation problem without a budget row (it is used in the tests as
   an independent check of the transport distance). Its `power_cost_matrix`
   (Euclidean `|x - y|^p`) overlaps `ground_distance_matrix(metric="euclidean")`,
   but it is not reused: the new function also offers `l1`, `linf`, `discrete`
   and callables and forms `d` itself (the order is applied exactly inside the
   solver). The small exact simplex of
   this module is therefore new, private to it and tested against independent
   routes.
2. **The program (EQ-RISK-DRO-003, derived here).** Let `P = sum_i p_i
   delta_{x_i}`, candidates `z_1..z_m` with losses `L_j`, `c_ij = d(x_i, z_j)^p`
   and `B = rho^p`. For `q` supported on the candidates, `W_p(P, q) <= rho` holds
   iff some coupling `pi` of `P` and `q` has `sum_ij pi_ij c_ij <= B` (the
   minimum over couplings is attained, the set of couplings being compact).
   Maximizing over `q` and `pi` together is the linear program
   `max sum_ij pi_ij L_j` subject to `sum_j pi_ij = p_i`, `pi >= 0`,
   `sum_ij pi_ij c_ij <= B`. Mass can only be sent to listed candidates: the
   candidate set is part of the model, and putting the atoms into it lets the
   mass stay where it is (`rho = 0` then returns the empirical expectation).
3. **Feasibility.** Every coupling costs at least `B_min = sum_i p_i min_j c_ij`
   (each atom pays at least its cheapest candidate), and this cost is attained.
   A radius with `rho^p < B_min` has no plan: the result has status
   `infeasible_certified`, no plan, and reports `min_radius = B_min^(1/p)`.
4. **Solver.** A dense tableau simplex in exact `Fraction` arithmetic (every
   float input is the exact rational it denotes; weights are normalized
   exactly). The starting basis holds, for each atom, its cheapest candidate
   and the budget slack; it is feasible exactly when `B >= B_min`, so no first
   phase exists. After eliminating the basis columns, the budget row has
   coefficients `c_ij - c_{i,j0(i)}` and right-hand side `B - B_min`, the
   marginal rows have unit coefficients on their own block, and the reduced
   costs are `L_j - L_{j0(i)}`. Entering column: lowest index with a positive
   reduced cost; leaving row: minimum ratio, ties by lowest basic index
   (Bland's rule, a safeguard against cycling by Bland's theorem, classical, not
   read; an effect of the rule cannot be shown by a test here: an exhaustive
   search of the degenerate-pivot graph on small instances found no cycle under
   any pivot rule, so the rule is not a tested property). The program is
   bounded (the feasible set is a compact polytope), so an unbounded ray is
   reported as `breakdown`, never expected. A pivot cap (default 20000) returns
   `max_iterations`; a limit `n * m <= 2500` (default) is enforced because the
   tableau is dense. The exact route is meant for small supports; no claim is
   made for large ones.
5. **Certificate (derived here).** For every `lambda >= 0` and every feasible
   `pi`: `sum_ij pi_ij L_j = sum_ij pi_ij (L_j - lambda c_ij) + lambda sum_ij
   pi_ij c_ij <= sum_i p_i max_j (L_j - lambda c_ij) + lambda B`. The result
   carries the multiplier `lambda = max(0, -d_slack)` of the final basis, the
   exact bound `dual_value` at that `lambda`, and `dual_gap = dual_value - value`.
   Status is `converged` only if the final basis has no positive reduced cost,
   the plan is exactly feasible (marginals, non-negativity, budget) and the gap
   is exactly zero; otherwise the status is `breakdown` (a failed final check)
   or `max_iterations` (the plan is attained, the dual bound is an upper bound,
   the optimum lies between them). `wasserstein_dual_bound` evaluates the bound
   at any `lambda`. `V` is concave and non-decreasing in `B`; the multiplier is a
   supergradient of `V` in `B`, and its slope at an optimal basis (in the
   `max_iterations` state it is only the multiplier of the current basis).
6. **Vertex structure (derived here).** A basic solution has `n + 1` basic
   columns, so at most `n + 1` plan entries are non-zero: at most one atom
   splits its mass between two candidates. The value is unique; the worst
   distribution is not unique in general.
7. **Saturation.** For `B >= B_sat = sum_i p_i min_{j in argmax L} c_ij` every
   atom can reach a candidate of maximal loss, so `V = max_j L_j`; below it the
   value is smaller (the last atom to be moved is partly moved). The result
   reports `max_loss_radius` (the float root of `B_sat`, rounded up until its exact
   power reaches `B_sat`, so feeding it back gives `saturated`) and `saturated`,
   decided in exact arithmetic. `min_radius` is rounded up the same way.
8. **Total-variation correspondence (derived here).** Take the discrete
   ground distance `d(x, z) = 1[x != z]` and candidates equal to the atoms.
   For two distributions `p`, `q` on the same finite set, any coupling has
   `P(X != Y) = 1 - sum_i pi_ii >= 1 - sum_i min(p_i, q_i)` (since
   `pi_ii <= min(p_i, q_i)`), and the coupling `pi_ii = min(p_i, q_i)` with the
   residual masses coupled independently attains it (the residual supports
   `{p_i > q_i}` and `{q_i > p_i}` are disjoint, so the product coupling puts no
   mass on the diagonal); and `1 - sum_i min(p_i,
   q_i) = ||p - q||_1 / 2`. Hence `W_p(p, q)^p = ||p - q||_1 / 2` for every `p >=
   1` (the cost `1[x != y]` is unchanged by the power), the ball `W_1 <= rho` is
   `||q - p||_1 <= 2 rho`, and the value equals
   `worst_case_expectation_tv(L, p, rho, convention="tv")`. With order `p` the
   radius enters as `rho^p`, so the ball of order `p` and radius `rho` is the
   total-variation ball of radius `rho^p`. Two hypotheses are implicit: the
   candidates are exactly the atoms, and the atoms are distinct points (a
   duplicated atom with a different loss is a different label for the TV module
   but the same point for the metric). The tests assert both orders.
9. **Left out, on purpose.** No closed form is implemented. The Lipschitz
   bound for type-1 balls on an unbounded support, and the dual formulas for
   Wasserstein ambiguity on continuous supports, are published results whose
   statements and hypotheses were not read for this work; they are not
   implemented under any name. The only closed-form statement used (and only as
   a test bound) is derived here: for a loss with `|L(z) - L(x)| <= K d(x, z)`
   and a coupling of cost `<= rho`, `sum pi_ij L_j <= sum_i p_i L(x_i) + K rho`.
   The radius is never calibrated and carries no confidence meaning; a larger
   radius is not a larger confidence level.
10. **Floating point.** For an integer order the powers `d^p` and `rho^p` are
    formed exactly from the float values given; for a non-integer order they
    are float powers converted to fractions, and the stated ground cost is that
    rounded number. Results are float roundings of the exact optimum, with the
    exact values in `value_exact`, `plan_exact`, `weights_exact`,
    `multiplier_exact`.
11. **Registration.** `engineering.risk.measures.wasserstein_dro` is registered experimental; the
    seven names are exported from `uncertis.engineering.risk`; new equation record
    EQ-RISK-DRO-003.

## Consequences

- The module answers one narrow question exactly and certifies the answer. It
  is not a statement about a continuous support or about out-of-sample risk.
- Cost: a dense tableau of `(n + 1) x (n m + 2)` fractions; fractions of float
  inputs have power-of-two denominators that grow through the pivots. The tests
  use `n * m` up to 42 (the Lagrangian test, `n = 6`, `m = 7`) and finish in a few seconds; the default cap `n * m <= 2500`
  is a guard, not a speed claim.
- A candidate set that does not contain the atoms makes a small radius
  infeasible; the result then names the smallest feasible float radius (`min_radius`) instead of
  returning a value.
- Not covered: moment or support constraints on the worst-case law other than
  the candidate set, calibration of the radius, the general dual (Kantorovich)
  reformulation, a solver for large `n * m`, and any statistical guarantee.

## Verification evidence

Commands run at the repository root (base 9d3ca1af) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_wasserstein_dro.py`: 21 tests passing (26
  subtests), about 18 s on the reference machine; the same file passes under
  the Python 3.11 interpreter with `python -m unittest` (21 tests, 15 s).
  Fixtures and oracles: `rho = 0` with the atoms among the candidates returns
  the empirical expectation `1 + 7/4 + 1/4 = 3` (hand sum in `Fraction`); a
  radius reaching the saturation radius 4 returns the maximum loss 9 exactly and
  radius 3.5 does not; the two-atom case `L = (0, 10)`, `rho = 1/4` gives
  `q = (1/4, 3/4)`, value `15/2`, multiplier 10; one atom with costs `(0, 1, 4)`,
  order 2, losses `(0, 3, 4)`: values `3/4, 3, 41/12, 4` at `rho = 1/2, 1, 3/2, 2`
  (the concave envelope by hand), multipliers 3 and 1/3, and at order 1 and
  `rho = 3/2` the value `7/2`, so the order matters; infeasible radius 1.9
  against `B_min = 2` is certified and the boundary radius 2 is feasible.
  Agreement of `value_exact` with an enumeration of all `C(n m + 1, n + 1)` bases
  in `Fraction` (`2 x 3` and `3 x 3`, 40 seeds, four radii each) and with the
  minimum of the one-parameter dual over its breakpoints (80 seeds, `n` up to 6,
  `m` up to 7, distances in 0..2 with many ties and zero weights, orders 1 and
  2; every status `converged`, every value equal). The dual gap is exactly zero,
  and the bound at 125 random multipliers is never below the value. Plans are
  exactly feasible with at most `n + 1` non-zero entries. The value is
  non-decreasing and concave on a radius grid of step 1/4 for 10 random
  instances. The total-variation comparison (discrete metric, candidates equal
  to the atoms) agrees with `worst_case_expectation_tv(..., convention="tv")`
  within `1e-10` on 15 random laws and 7 radii each, and the order-3 case
  gives `45/8` on both. The Wasserstein distance of the returned distribution,
  recomputed by `stats.information.discrete_wasserstein`, is at most the radius (and
  equals it, within `1e-6`, when the budget is spent and the multiplier is
  positive: then the plan minimizes the cost among couplings with the same
  second marginal; with multiplier 0 it need not, and a case with spent budget,
  multiplier 0 and transport distance 5/4 against radius 3/2 is a test). A pivot cap of 0 returns
  `max_iterations` with the attained value 5 and a dual bound of at least 7.5.
- `min_radius` and `max_loss_radius` fed back: the reported radii are rounded up
  until their exact power reaches the threshold; 300 random cases (orders 1, 2,
  3, 1.5, 2.5) are feasible and saturated when fed back, and for integer orders
  the next smaller float is infeasible. Integer-order overflow (order 64, radius
  `1e10`) raises `ValueError`.
- Negative controls (kept out of the commit), each applied to a copy of `src/`:
  budget `rho` instead of `rho^p`, the sign of `lambda B` in the dual, the
  budget right-hand side without `B_min`, the ground cost not raised to `p`, and
  the saturation threshold taken over all candidates each fail at least one test.
  Reversing the Bland tie-break survives (18 passed at that time): no tested
  instance cycles under either rule, so the anti-cycling rule is not covered by
  a test.
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py tests/test_math_reference.py
  tests/test_oracle_registry.py`: 83 passed (7875 subtests) in 524 s.
- `ruff check` and `ruff format --check` on the new files and `mypy --strict` on
  the module: clean.
- Timing of the exact route (one run each, random instance, order 1): `n = m =
  10` 23 pivots, 0.04 s; `n = m = 20` 100 pivots, 0.77 s.
