# ADR-0457: Euclidean projection onto a simplex and the Lipschitz form of Wasserstein DRO

- Status: Accepted (additions to two experimental modules; no existing function changes)
- Date: 2026-12-05

## Context

Requirement row MR-11-08 of the mathematical-infrastructure ledger (document 11)
lists, as still open, "the Lipschitz closed form, and the simplex projection" next
to the exact finite-support Wasserstein program of ADR-0441. Two things were
inspected before writing code.

- The only existing simplex projection is `uncertis.stats.causal.project_to_simplex`
  (float, unit sum, EQ-CAUSAL-SC-002). `engineering.risk.measures.dro` projects
  nowhere: its total-variation and KL routines work by mass transfer and a scalar
  dual. The projection added here is therefore not a second copy inside `dro.py`;
  it adds what the existing one lacks (a scaled simplex, exact arithmetic, the
  threshold and an exact optimality certificate). The old function is in another
  package and is not owned by this change, so it is not rewired; a test checks that
  both give the same point for the unit sum.
- ADR-0441 left the Lipschitz bound out because the published theorem had not been
  read. It still has not been read: no source could be fetched for this work. The
  formula is therefore derived here with a proof (below) and offered only under
  hypotheses that code checks or that the caller must declare.

## Decision

1. **Projection (EQ-RISK-DRO-004).** `engineering.risk.measures.dro.project_onto_simplex(values,
   radius=1.0)` returns a `SimplexProjection` for `P_z(v) = argmin {|w - v|^2 : w >= 0,
   sum w = z}`. For `z > 0` the optimality conditions of the strictly convex program are
   `w_i = max(v_i - theta, 0)` with `theta` the root of `sum_i max(v_i - theta, 0) = z`
   (derived here). With `u_1 >= ... >= u_n` sorted and `S_k = u_1 + ... + u_k`, the
   function `k -> u_k - (S_k - z) / k` is positive exactly up to the support size, so
   `theta = (S_k - z) / k` at the largest such `k`; `k = 1` always qualifies because
   `u_1 - (u_1 - z) = z > 0`. For `z = 0` the point is the origin and the threshold
   reported is `max v`. All arithmetic is in `Fraction` (float inputs are the rationals
   they denote), so the point is the exact projection of those rationals and the
   result carries `point_exact`, `threshold_exact`, `support_size` and `kkt_violation`
   (the largest exact violation of feasibility, of the signs of
   `mu_i = w_i - v_i + theta` and of `mu_i w_i = 0`; zero for every output). Sorting
   algorithms of this kind are published (Held, Wolfe and Crowder 1974; Duchi et al.
   2008; Condat 2016): classical, not read; no bibliography key is added. The cost is
   `O(n log n)` exact operations, with fractions of float inputs growing slowly; 2000
   entries take well under a second.
2. **Lipschitz closed form (EQ-RISK-DRO-005).**
   `engineering.risk.measures.wasserstein_dro.worst_case_expectation_wasserstein_lipschitz`
   returns `LipschitzWorstCase` with value `sum_i p_i L(x_i) + rho K`. Statement (derived
   here): let `P` be an empirical law on `R^d` with atoms `x_i`, let the ground distance
   of `W_1` be a norm `|.|`, let `L` be `K`-Lipschitz for `|.|`, and let the support
   contain a ray `x + t u` (`|u| = 1`) from an atom along which
   `(L(x + t u) - L(x)) / t -> K` (growth rate `K` at infinity). Then
   `sup {E_Q[L] : W_1(P, Q) <= rho} = sum_i p_i L(x_i) + rho K`.
   *Upper bound.* For `Q` with `W_1(P, Q) <= rho` take a coupling `pi` of cost at most
   `rho` (the infimum over couplings is attained); `E_Q[L] - E_P[L] = int (L(y) - L(x))
   d pi <= K int |y - x| d pi <= K rho`. *Lower bound.* For an atom `x` of weight
   `p > 0` and `delta in (0, p]` move mass `delta` from `x` to `x + (rho / delta) u`;
   the transport cost is `rho`, and the gain is `delta (L(x + (rho/delta) u) - L(x)) =
   rho (L(x + t u) - L(x)) / t` with `t = rho / delta -> infinity`, which tends to
   `rho K`. The supremum is in general not attained.
   If the start `x0` of the ray has weight zero, mass is moved from an atom `a` of
   positive weight instead, at distance `D = |x0 - a|` from `x0`: moving `delta` from
   `a` to `x0 + t u` with `t = (rho - delta D) / delta` costs `delta (D + t) = rho`,
   and the gain `(rho - delta D) (L(x0 + t u) - L(x0)) / t + delta (L(x0) - L(a))`
   tends to `rho K` as `delta -> 0` (the extra distance is the constant `D`).
   *Hypotheses as code.* The function has no order argument (type 1 only). It requires
   `support_unbounded` to be passed as `True` (a bool; `False` is refused, a non-bool
   is a `TypeError`), `norm` to be one of `euclidean`, `l1`, `linf` (the norm that
   measures both `K` and the radius; `discrete` and callables are refused), and
   `growth_rate` equal to `lipschitz_constant` exactly. A growth rate below `K` is
   refused with a message that the formula would overstate the worst case (only the
   upper bound holds); one above `K` is refused as impossible. With `atoms` given, the
   pairwise necessary condition `|L_i - L_k| <= K |x_i - x_k|` is checked exactly (squares
   for the Euclidean norm, so no root is taken) and a violating pair is refused. What
   code cannot check: that `L` is `K`-Lipschitz on all of `R^d`, and its behaviour at
   infinity; these stay declarations, listed in `hypotheses` of the result.
   The radius is an input; nothing is calibrated and no confidence meaning is given.
3. **Where it sits.** Both additions are in the two experimental modules owned by
   this change (`engineering.risk.measures.dro`, `engineering.risk.measures.wasserstein_dro`), so
   `MODULE_STABILITY` is unchanged. New public names, exported from
   `uncertis.engineering.risk`: `SimplexProjection`, `project_onto_simplex`,
   `LipschitzWorstCase`, `LIPSCHITZ_NORMS`, `worst_case_expectation_wasserstein_lipschitz`. The
   private exact-conversion helper (`exact_fraction`, formerly `_exact` in
   `wasserstein_dro`) lives in the new `engineering/risk/measures/_shared.py`, and both
   modules import it from there (ADR-0453). The module text of `wasserstein_dro.py` no longer says that no
   Lipschitz closed form is implemented; it names the new function and says the
   published theorem was not read. EQ-RISK-DRO-003's source line is amended the same way;
   EQ-RISK-DRO-004 and EQ-RISK-DRO-005 are new.

## Tests

`tests/test_dro_simplex_lipschitz.py` (31 tests). Projection: hand cases in `Fraction`
(`(2, 0, -1) -> (1, 0, 0)`; `(3/5, 1/2, 2/5)` with `theta = 1/6`; scaled and zero radius);
an exact bisection on the threshold; an enumeration of every support with the closest
feasible point; the optimality conditions entry by entry (including 200 float entries);
random feasible points never closer; idempotence and translation invariance; agreement
with `stats.causal.project_to_simplex` to `1e-12`; refusals. Lipschitz: hand cases; the
finite-support transport program of ADR-0441 on nested integer grids `[-R, R]` for
`L(z) = sqrt(1 + z^2)` (values strictly increase, stay below the closed form, the gap
shrinks by a factor below 3/5 at each doubling from `R = 4` to `R = 8` on, and is below
1/200 at `R = 32`); for `L = |z|`
the program gives exactly the mean `1` on `[-1, 1]` and exactly the closed form `2` from
`[-2, 2]` on; for 24 random piecewise-linear `K`-Lipschitz losses (`b z + sum_j d_j |z - c_j|` with one
to four kinks, `K = |b| + sum_j |d_j|`) on random grids and radii the program never
exceeds the closed form (a check of that family, not of every Lipschitz loss); a two-dimensional
case where the l1 and linf constants differ (3 and 4, both attained by the program);
every refusal. Negative controls (mutants kept out of the commit, each failing at least
one test): wrong threshold, a support test that always holds, no clipping, premium without
`K`, a smaller growth rate accepted, a bounded support accepted, the l1 and linf checks
swapped.

## Consequences

- A simplex projection with a stated, exactly checked certificate is available for the
  risk package; the causal-inference function is unchanged and remains the float
  implementation of its own method.
- The Lipschitz form is cheap (exact arithmetic on `n` numbers) and is the
  limit of the finite-support program as the candidate set grows, as the tests show; it
  does not replace the program when the support is bounded or the growth rate is below
  `K`.
- Open: the published theorem for Lipschitz losses (statement and hypotheses) has not
  been compared with the derivation here; duality for continuous or moment-constrained
  supports; losses with growth rate below `K` (the worst case lies between the empirical
  mean and the bound and is not given); order `p > 1`; large supports for the
  finite-support program.

## Verification evidence

Commands run at the repository root (base 25052f56):

- `python -m unittest tests.test_dro_simplex_lipschitz` under Python 3.12 and under 3.11
  (`uv run --python 3.11 --no-project`): 31 tests, OK on both.
- `test_documentation_contract`, `test_architecture`, `test_stability`, `test_api_reference`,
  `test_math_reference`, `test_oracle_registry`, `test_math_infra_contracts`, `test_wasserstein_dro`
  and `test_risk_cvar_dro` together: 212 tests, OK (1 skipped).
- `python -m mypy src/uncertis`: no issues found in 1053 source files.
- `ruff check` and `ruff format --check` on the four changed Python files, with the local version and with
  `ruff>=0.6,<0.17`: all checks passed, already formatted.
- `tools/generate_api_reference.py`, `tools/generate_api_signatures.py` and
  `tools/generate_math_reference.py` were rerun; only the pages with a real content change are committed.
- Frozen reference tests were not touched; the modules' existing tests pass unchanged.
