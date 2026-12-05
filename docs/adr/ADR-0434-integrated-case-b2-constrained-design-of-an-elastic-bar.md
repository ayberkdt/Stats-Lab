# ADR-0434: Integrated case B2, constrained design of a serial elastic bar

- Status: Accepted (a benchmark study and its test; no library module changes)
- Date: 2026-12-05

## Context

Document 13 asks for end-to-end studies that show the new pieces composing.
Case B2 is a structural design problem on a manufactured bar: the interior-point
solver (ADR-0421), the convex QP solver (ADR-0420), the sparse assembly of the
bar stiffness (ADR-0383) and its sparse Cholesky factor (ADR-0427), the
Rockafellar-Uryasev CVaR form (ADR-0391) and the independent random streams of
`core` are used together on a problem whose solution is known in closed
form. The study lives in `benchmarks/case_b2_elastic_bar.py` and imports only
the public API; it is not a library API. The sequential quadratic programming
route (ADR-0428) is not merged at the time of writing and is left as a note.

## Decision

### 1. The problem and its closed-form KKT solution (derived here)

Bar of `n` elements in series, lengths `h_i > 0`, moduli `E_i > 0`, areas `a_i`,
end load `F`. The compliance is `C(a) = F^2 sum_i h_i / (E_i a_i)` (the work of
the load: each element carries the force `F`, so the elongation of element `i`
is `F h_i / (E_i a_i)` and `C = F u_tip`). The design problem is

    min C(a)  subject to  a_i >= a_min,  sum_i h_i a_i <= V.

*Convexity.* `a -> 1 / a` is convex on `a > 0`, so `C` is convex (strictly: its
Hessian is `diag(2 F^2 h_i / (E_i a_i^3))`, positive definite) and the
constraints are affine. Because every constraint is affine, the linear
constraint qualification holds at every feasible point, so the KKT conditions
are necessary at a minimizer without a Slater point (a strictly feasible point
exists when `a_min sum h < V`, for example `a = ((a_min sum h + V) / (2 sum h)) 1`, but it
is not needed). They are sufficient by convexity, and the minimizer is the unique global one. The "global certificate" of the
report is exactly this statement plus an exact KKT point; no numerical
certificate is computed for an approximate point.

*KKT.* With `L = C + nu (sum h a - V) + sum mu_i (a_min - a_i)`, `nu, mu_i >= 0`
(the sign convention of `nlp.py`; `mu_i` is `lower_multipliers[i]`), stationarity
reads `-F^2 h_i / (E_i a_i^2) + nu h_i - mu_i = 0`. The left term is negative for
every `a`, so `nu > 0` (the volume is saturated). For a free coordinate
(`mu_i = 0`): `a_i = F / sqrt(nu E_i)`, i.e. `a_i = s / r_i` with `r_i = sqrt(E_i)`
and `s = F / sqrt(nu)`: free areas are proportional to `1 / sqrt(E_i)`. For a
bounded coordinate (`a_i = a_min`): `mu_i = h_i (nu - F^2 / (E_i a_min^2))`, and
`mu_i >= 0` iff `s <= a_min r_i`.

*Equal moduli.* All coordinates are free or all are bounded alike, so the
design is uniform, `a_i = V / sum h`, `nu = F^2 (sum h)^2 / (E V^2)`. Jensen
(or Cauchy-Schwarz): `(sum h)^2 <= (sum h_i a_i)(sum h_i / a_i)`, so
`C >= F^2 (sum h)^2 / (E V)` with equality iff `a` is constant.

*General moduli, no active bound.* Cauchy-Schwarz with weights `sqrt(h_i a_i)`
and `sqrt(h_i / (E_i a_i))` gives `(sum h_i / r_i)^2 <= (sum h_i a_i)(sum h_i / (E_i
a_i))`, hence `C >= F^2 (sum h_i / r_i)^2 / V`, with equality iff `a_i` is
proportional to `1 / r_i`. This is a second derivation of the free solution;
once a bound carries a positive multiplier (the free solution violates it) the
inequality is strict; with a zero multiplier (the weakly active case) it stays tight.

*Active lower bounds (water filling).* Sort `r_1 >= ... >= r_n` (stiffest
first). For `k` bounded elements (the first `k`):
`s_k = (V - a_min sum_{i<=k} h_i) / sum_{i>k} h_i / r_i`. Take the smallest
`k` with `s_k >= a_min r_{k+1}` (free areas `s_k / r_i >= a_min`; `k = n - 1`
always qualifies when `V >= a_min sum h`, in exact arithmetic; in floats, when `V`
is within rounding of `a_min sum h`, the routine returns the one-point design
with `nu = None` instead of failing). Then `mu_i >= 0` on the bounded
set: for `k >= 1` the test failed at `k - 1`, so `s_{k-1} < a_min r_k`, and with
`N = V - a_min sum_{i<k} h_i`, `D = sum_{i>=k} h_i / r_i`, `s_{k-1} = N / D` and
`s_k = (N - a_min h_k) / (D - h_k / r_k)`, the inequality `s_k <= a_min r_k`
is equivalent to `N <= a_min r_k D`, that is to `s_{k-1} <= a_min r_k`; and
`r_i >= r_k` for `i < k` gives `s_k <= a_min r_i`. So the output is a KKT point,
hence the minimizer. If `a_min sum h = V` the feasible set is one point and the
multipliers are not unique (LICQ fails); if `a_min sum h > V` there is no
design, certified by the affine row (`V - a_min sum h < 0` against `a >= a_min`).

*Exact arithmetic.* With `E_i` squares of rationals every quantity is rational:
`s`, `a`, `nu = F^2 / s^2`, `mu`. Values of the named cases (all with `F = 1`,
`h = (1, 1/2, 2, 1)` unless stated; `a_min = 1/10`, `V = 3` for the first
two): uniform (`h = (1, 2, 1/2, 3/2)`, `E = 4`, `V = 5`): `a = 1`, `nu = 1/4`,
`C = 5/4`; nonuniform (`E = (1, 4, 9, 16)`): `s = 18/13`,
`a = (18/13, 9/13, 6/13, 9/26)`, `nu = 169/324`, `C = 169/108`; bounds active
(`a_min = 1/2`): `a = (6/5, 3/5, 1/2, 1/2)`, `nu = 25/36`, `mu = (0, 0, 1/2,
4/9)`, `C = 29/18`; weakly active (`a_min = 9/26`): the nonuniform design with
`a_4 = a_min` and `mu_4 = 0`; no slack (`V = 9/4`, `a_min = 1/2`): `a = 1/2`.

### 2. Derivatives and the sparse route

Gradient and Hessian: `dC/da_i = -F^2 h_i / (E_i a_i^2)`,
`d^2C/da_i^2 = 2 F^2 h_i / (E_i a_i^3)`, off-diagonal zero. The sparse route
assembles `K = sum_i a_i c_i b_i b_i'` (`c_i = E_i / h_i`, `b_i` the difference
vector of the element, node 0 eliminated), factors it by `sparse_cholesky`
(ordering `rcm`), and gets `u = K^{-1} f`, `C = f'u`, the adjoint gradient
`-c_i (b_i'u)^2` (no extra solve) and the Hessian-vector product (derived
here) `H v = 2 [(K_i u)' K^{-1} (sum_j v_j K_j u)]_i` from `C = f'K^{-1}f` and
`dK/da_j = c_j b_j b_j'`, one extra solve with the same factor. It does not use
the diagonal structure of the series bar; for it `b_i'K^{-1}b_j = delta_ij / k_i`
and the product reduces to the closed formula, which is what the comparison
tests. A test pins that the product is diagonal rather than assuming it.

### 3. Solvers and evidence

`minimize_interior_point` on the problem with the volume row as an affine
inequality block (`linear=True`) and `a_min` as a variable bound; tolerance
`1e-9` on the scaled original KKT residual. Reported: status, KKT components
(unscaled and scaled), active and weakly active labels, LICQ flag, multipliers,
history, evaluation counts. `solve_convex_qp` is used for the one place where a
QP form applies: the model `min g'd + d'Hd/2` with the exact (affine)
constraints on `a + d`, `g`, `H` the gradient and Hessian at the expansion
point. At an exact KKT point of the convex problem its solution is `d = 0` with
the multipliers of the problem (the SQP subproblem of ADR-0428); it is run at
the exact solution and at the interior-point solution. The compliance itself is
not quadratic, so no QP form of the design problem exists.

### 4. Uncertain modulus

Scenario `s`: `E_i^s = E_i m_is`, `m_is = exp(sigma_i z_is - sigma_i^2 / 2)`,
`z` independent standard normal, `E[m] = 1`. With `phi = 1 / m` (mean
`exp(sigma^2) > 1`), `C_s(a) = F^2 sum_i h_i phi_is / (E_i a_i)`. Three designs:

- deterministic: nominal `E_i` (the closed form of Decision 1);
- sample-average mean (derived here): `(1/S) sum_s C_s = F^2 sum_i h_i phibar_i /
  (E_i a_i)`, the deterministic problem with effective modulus `E_i / phibar_i`,
  so the closed form of Decision 1 applies in floating point; it is also solved
  by the interior-point method in the test;
- CVaR at level `alpha`: with the Rockafellar-Uryasev form
  [REF-ROCKAFELLAR-URYASEV-2000], variables `(a, eta, t)`, objective
  `eta + sum_s t_s / ((1 - alpha) S)`, rows `C_s(a) - eta - t_s <= 0`, `t >= 0`,
  the volume row and `a >= a_min`. Each row is convex in `(a, eta, t)`, the
  objective is linear, so the problem is convex and a KKT point is a global
  minimizer of the sample problem; the value at the optimum is `CVaR_alpha` of
  the scenario compliances of the returned design, which the study compares with
  `engineering.risk.cvar_representation`.

Training scenarios of replicate `r` come from `RandomStream(root).child("train",
r)`, the test sample from `child("test")`; the test sample is never used to
build a design, only to evaluate (mean, CVaR at the same level, worst case)
over `R` replicates, with paired differences. Two errors are reported side by
side: `se`, the spread over the training replicates conditional on the one shared
test sample, and `test_sample_mcse`, the Monte Carlo error of that sample (an
influence-function estimate: the standard deviation of `eta + (L - eta)^+ / (1 - alpha)`
over `sqrt(m)`, per design and per paired difference). The second is common to all
replicates, so it does not average out; `se_combined` is the root of the sum of
squares. A
replicate whose CVaR solve does not converge is counted and excluded from the
summaries, never dropped silently.

### 5. Weak-duality bound for the CVaR design (derived here)

`CVaR_alpha(C(a)) = max_q sum_s q_s C_s(a)` over the envelope `Q = {0 <= q_s <=
1 / ((1 - alpha) S), sum q = 1}` (Decision 1 of ADR-0391). For any `q` in `Q`,
`min_a CVaR >= max_q min_a sum_s q_s C_s(a)` (weak duality). Dropping `a >= a_min`
only lowers the inner minimum. With `g_i(q) = F^2 sum_s q_s phi_is / E_i` the
weighted objective is `sum_i h_i g_i / a_i` and Cauchy-Schwarz with weights
`sqrt(h_i a_i)`, `sqrt(h_i g_i / a_i)` gives `(sum_i h_i sqrt(g_i))^2 <= (sum h a)
(sum h g / a)`, so the inner minimum over `sum h a <= V` is `(sum_i h_i
sqrt(g_i))^2 / V`. Since `f(q) = sum_i h_i sqrt(g_i)` is concave in `q`, Frank-Wolfe
steps raise it (the linear step puts mass `1 / ((1 - alpha) S)` on the scenarios
with the largest gradient); every iterate lies in `Q`, so every value is a valid
bound. `certified_gap = CVaR(design) - bound` is then a certified bound on the
suboptimality of the design for the training-sample problem (not for the true
distribution). The study stores `q` and the gap of every CVaR design.

### 6. Layout of the report

JSON with the top-level keys of the B1 report: `schema_version` (1), `case`,
`profile`, `command`, `problem_definition`, `units`, `assumptions`,
`derivative_provider`, `backend`, `optimizer_settings`, `linear_solver_settings`,
`model_and_mesh_version`, `seed_lineage`, `budgets`, `failure_handling`,
`objective_history`, `kkt_or_residual_evidence`, `studies`, `validation_plan`,
`unresolved_findings`, `timing_seconds` (and `title`); the case data is under
`studies`. Wall times
sit in `timing_seconds` and describe one machine.

## Consequences

- Deterministic cases (command output of the stored run): the interior-point
  solver converges in 8 to 10 iterations on the uniform, nonuniform and
  bounds-active cases with design error at most `9.4e-10`, multiplier error at
  most `3.2e-9` and scaled KKT residual about `1e-10`. The weakly active case needs
  19 iterations and has a design error of `7.8e-6` and a multiplier error of
  `2.6e-5`: with a zero multiplier at an active bound strict complementarity
  fails and the diagnostics label `lower[3]` weakly active. The no-slack case
  converges to the single feasible point while the diagnostics report
  `licq = fails`; its multipliers are not compared. The infeasible case ends
  with `infeasible_certified`.
- The sparse assembled compliance, gradient and Hessian product agree with the
  formulas to a relative error of `1.8e-10`, `5.7e-10`, `5.9e-10` at `n = 10^4`
  (and `1e-14` to `1e-13` below `n = 100`); the factor has `2n - 1` entries and
  no fill for the bar's tridiagonal matrix. The error grows with `n` as the
  stiffness matrix becomes ill conditioned; the study states the measurement,
  not a bound.
- Scenario study (6 elements, `sigma = (.05, .1, .2, .3, .4, .5)`, nominal `E = 4`,
  `alpha = 0.8`, 40 training scenarios, 20 replicates, a test sample of 20000):
  mean test CVaR 2.01 (deterministic), 1.99 (mean design) and 1.98 (CVaR design),
  each with a test-sample Monte Carlo error of about 0.0035 (replicate se 0.0011 and
  0.0008 on top, combined 0.0037 and 0.0033). The paired differences carry a
  smaller error because the test sample is shared: CVaR design minus mean design
  `-0.0097` (replicate se 0.0012, test-sample error 0.0005, combined 0.0013; lower
  in 19 of 20 replicates), CVaR design minus deterministic `-0.0287` (0.0008,
  0.0008, combined 0.0011; 20 of 20). Relative to the test CVaR the gain is 1.4 %
  against the deterministic design and 0.49 % against the mean design. The price
  is in the mean: test mean compliance 1.664 (CVaR design) against 1.650 (mean
  design, combined error 0.0018 on the difference `+0.0140`) and 1.652
  (deterministic). The designs move area to the uncertain elements (the first
  replicate's CVaR design is `(0.85, 0.85, 0.96, 0.93, 1.16, 1.25)`). These are
  results for this one distribution family and level, on synthetic data; they
  claim nothing about a real structure. The training CVaR of the CVaR design
  differs from its test CVaR by `+0.021` on average (se 0.018, 1.15 se from
  zero): consistent with the expected optimism of a sample optimum, not
  established by 20 replicates.
- Dual bound: the certified gap of every stored CVaR design lies between `1.0e-9`
  and `1.1e-8` (largest relative gap `5.8e-9`) after 2000 Frank-Wolfe steps, so
  each design is optimal for its training-sample problem to that tolerance.
- Findings: (a) in the weakly active case the interior-point error is three to
  four orders above the nondegenerate cases, as expected without strict
  complementarity; (b) at the no-slack case the QP model at the interior-point
  point is reported infeasible-certified because the point violates the volume
  row by rounding while the exact point gives status `converged`; (c) the
  CVaR design has a numerical global certificate for its sample problem (the
  weak-duality bound above); it says nothing about the true-distribution CVaR.
- Not covered: the SQP route (after ADR-0428 is merged), a distribution other
  than independent lognormal, a chance-constrained design, a two-dimensional
  structure, any physical validation.

## Verification evidence

Commands run at the repository root (base 9c55d815) with
`PYTHONPATH="src;tests"`.

- `python benchmarks/case_b2_elastic_bar.py` writes
  `benchmarks/results/case_b2_elastic_bar.json` (about 80 s of wall time; `--profile smoke` runs a reduced version).
- `python -m pytest tests/test_case_b2_elastic_bar.py`: 40 passed on Python
  3.12; `python -m unittest tests.test_case_b2_elastic_bar` on Python 3.11:
  40 tests OK in about 7 s.
- Oracles written in the test (none is imported from the benchmark): enumeration
  of the bounded sets in `Fraction` (4 named and 300 random cases, `n` from 2 to
  6, perfect-square moduli), hand values above, exact optimality by 1200 sampled
  feasible designs, the series displacements in `Fraction`, a rewrite of the
  sampler, the scenario losses and the tail-mean CVaR, the weak-duality bound
  recomputed from the stored `q` (every design is at or above it, 100 random feasible
  designs too), and the influence-function error of the test CVaR.
- Negative controls (kept out of the commit): `a` proportional to `sqrt(E)`
  instead of `1/sqrt(E)` fails 12 tests; a Hessian-vector product missing the
  factor 2 fails 3; a dropped difference in the element jump (a wrong transpose
  of the assembly) fails 3; a wrong tail level in the CVaR problem fails 2; an inflated dual bound fails 1.
- `tests/test_documentation_contract.py`, `tests/test_architecture.py`,
  `tests/test_stability.py`; `ruff check` and `ruff format --check` on the new
  Python files; `python tools/generate_oracle_registry.py` (check mode).
- The commit also touches `tools/oracle_registry_metadata.py` (one line excusing the
  stored JSON as a study record), `docs/oracle-registry.json` and
  `docs/oracle-coverage.md` (regenerated with `--write`, one line each).
