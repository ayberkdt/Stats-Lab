# ADR-0391: CVaR optimization forms and finite-scenario ambiguity sets

- Status: Accepted (two new experimental modules; no existing function changes)
- Date: 2026-12-04

## Context

`engineering.risk.conditional_value_at_risk` (EQ-RISK-CVAR-001, `engineering/risk/measures/loss_measures.py`) is the
repository's only definition of the conditional value-at-risk: it evaluates
`VaR + E[(L - VaR)^+] / (1 - alpha)` on a weighted sample and splits an atom at
the quantile. It gives a number, not what an optimizer needs: the auxiliary
variable `eta` as a decision variable, the set of minimizers, a subgradient of
the risk with respect to the scenario losses, a smooth surrogate with a stated
error, or a mean-variance alternative with its gradient. A search of `src/` for
`softplus`, `ambigu`, `worst_case`, `distributionally`, `mean_variance` and
`greedy` in `engineering/risk/`, `engineering/reliability/` and `numerics/optimize/` found nothing of that
kind. `stats.information.total_variation_distance` and `stats.information.kl_divergence`
are distances, not ambiguity sets, and `engineering.reliability.chance_constraints`
(`solve_chance_constrained`) is a chance-constraint solver; none was changed.
The risk package may import only from layers below it (`tests/test_architecture.py`),
so the new modules compute their own divergence and use only
`core` and `engineering.risk.measures.loss_measures`.

All results below are for a finite scenario list with probabilities `p_i` and
losses `L_i` (larger is worse). Proofs marked "derived here" are this ADR's own;
the representation `CVaR = min_eta F(eta)` is that of
[REF-ROCKAFELLAR-URYASEV-2000] and [REF-ROCKAFELLAR-URYASEV-2002], whose text
was not read for this work. The Gibbs variational inequality, Pinsker's
inequality, the strong duality of the KL ball and the greedy rule of the L1
ball (a fractional knapsack) are classical and were not read; they are
re-derived here, so each is "classical, not read; derived here". No other
source is cited.

## Decision

New modules `uncertis.engineering.risk.measures.cvar_optimization` (EQ-RISK-CVAROPT-001 to 003) and
`uncertis.engineering.risk.measures.dro` (EQ-RISK-DRO-001 and 002), exported from `uncertis.engineering.risk` and
listed as experimental in `MODULE_STABILITY`. Tests are in
`tests/test_risk_cvar_dro.py`. The existing `measures.py` is untouched and every
value of the new representation is computed next to, and compared with, its
number (`representation_gap`, `exact_value`).

### 1. Rockafellar-Uryasev function, minimizers, subgradient (derived here)

`F(eta) = eta + sum_i p_i (L_i - eta)^+ / (1 - alpha)` is convex and piecewise
linear. Its one-sided derivatives are `F'(eta-) = 1 - P(L >= eta) / (1 - alpha)`
and `F'(eta+) = 1 - P(L > eta) / (1 - alpha)`. `eta` minimizes `F` iff
`F'(eta-) <= 0 <= F'(eta+)`, i.e. `P(L > eta) <= 1 - alpha <= P(L >= eta)`. The
smallest such `eta` is `inf{l : F_L(l) >= alpha} = VaR_alpha`; the largest is
`inf{l : F_L(l) > alpha}`. They differ when `F_L = alpha` on a plateau, where "equals" is
within the `1e-10` cumulative tolerance of `engineering/risk/measures/loss_measures.py` (a mass of `4e-11`
past `alpha` still counts as a plateau, a test pins this) (for losses 0, 1, 2, 3 at `alpha = 0.5` the minimizers are all of `[1, 2]`), and
`cvar_representation` returns the interval as `eta_interval`; a test compares
both ends with the exact minimizer set in `Fraction` arithmetic on 2000 random
cases. The tail fill stops when the remaining mass is below `1e-15 n`, so the
rounding residue of normalised weights is not given to the next group of equal
losses; `quantile_tie` is judged with the same tolerance.

Since `(L_i - eta)^+ = max_{0 <= s_i <= 1} s_i (L_i - eta)`, `F(eta) = max_s
{eta (1 - sum p_i s_i / (1 - alpha)) + sum p_i s_i L_i / (1 - alpha)}`, bilinear
in `(eta, s)` over a compact convex `s`-set, so the minimum over `eta` and the
maximum over `s` may be exchanged (Sion's minimax theorem). The inner minimum over
`eta` is finite only if `sum p_i s_i = 1 - alpha`. With `t_i = p_i s_i`:

    CVaR_alpha(L) = max { sum_i t_i L_i / (1 - alpha) : 0 <= t_i <= p_i, sum_i t_i = 1 - alpha }.

This is a fractional knapsack with unit weights: fill `t` from the largest loss
down and split the atom at the boundary. That is the fractional mass at ties, and it reproduces `E[(L - VaR)^+]` plus the
needed fraction of the atom at `VaR`. A maximizer `t*` gives a subgradient
`t*_i / (1 - alpha)` of the convex function `L -> CVaR` (the maximum of linear
functions of `L`). It is the gradient when the boundary does not cut a group of
equal losses; otherwise any split of the group is a subgradient and
`quantile_tie` is `True`.

### 2. Softplus smoothing (derived here)

`softplus(u) = max(u, 0) + log(1 + e^(-|u|))` and `log(1 + e^(-|u|)) in (0,
log 2]`, so `(u)^+ <= tau softplus(u / tau) <= (u)^+ + tau log 2`. Summing with
weights `p_i / (1 - alpha)`: `F <= F_tau <= F + tau log 2 / (1 - alpha)`
pointwise in `eta`. Hence `min F <= min F_tau <= F(eta*) + tau log 2 / (1 -
alpha) = CVaR + tau log 2 / (1 - alpha)`: the smoothed minimum never falls below
the exact value and exceeds it by at most `tau log 2 / (1 - alpha)`. The bound is attained for a constant loss at `alpha = 1/2`
(then `eta* = L` and the bias is `tau log 2 / 0.5`), so it cannot be improved.
`F_tau'' > 0`, and `F_tau' = 1 - E[sigmoid((L - eta) / tau)] / (1 - alpha)` is
increasing from below zero to one, so the minimizer is the unique root found by
bisection after a doubling bracket (capped; `1 - alpha` rounding to one, that
is `alpha` below about `1.1e-16`, is refused because the function then has no
finite minimizer in floating point). `converged` says whether the bracket
closed; the upper bias bound is claimed only when it did, while `value >=
CVaR` holds for every `eta` since `F_tau >= F`. By the envelope theorem the gradient of the
smoothed risk with respect to `L_i` is `p_i sigmoid((L_i - eta*) / tau) / (1 -
alpha)`; it sums to one. The value is labelled approximate in the type and the
documentation.

### 3. Mean-variance (derived here)

`J = E[L] + lambda Var[L]`. For the scenario law `Var = sum p_i (L_i - m)^2` and
`dVar / dL_i = 2 p_i (L_i - m)` (the dependence of `m` cancels since `sum p_i (L_i
- m) = 0`), so `dJ / dL_i = p_i (1 + 2 lambda (L_i - m))` and the design gradient
is `sum_i (dJ / dL_i) grad L_i`, i.e. `2 E[(L - E L) grad L]` in the variance
part. For an equally weighted independent sample the
unbiased variance has divisor `n - 1`; its gradient `1/n + 2 lambda (L_i - m) /
(n - 1)` is unbiased for the gradient of the true variance because the variance
estimator is unbiased for every design. The plug-in (divisor `n`) gradient is
smaller in its variance part by `(n - 1) / n`. The two conventions are an
explicit argument (`variance="scenario"` or `"sample"`) because they answer
different questions; the sample convention refuses unequal weights and `n < 2`.
A test enumerates all eight samples of size 3 from `xi in {-1, 3}` with
`L = (x - xi)^2 / 2` at `x = 3`: the true gradient is 18, the sample-convention
mean is 18 and the plug-in mean is `38/3`.

### 4. Worst case over an L1 ball (derived here)

Radius convention: `rho` bounds `||q - p||_1`; the total-variation distance is
`rho / 2` (`convention="tv"` takes that). Let `m = min(rho / 2, 1)`, `L_max =
max L`, `c_i = L_max - L_i >= 0`. For a feasible `q`, `d = q - p` has
`sum d = 0` and `sum d^+ = sum d^- = ||d||_1 / 2 <= m`, so

    sum_i d_i L_i = sum_i d_i (L_i - L_max) = sum_i d^-_i c_i - sum_i d^+_i c_i <= sum_i d^-_i c_i,

with `0 <= d^-_i <= p_i` and `sum d^- <= m`. Maximizing `sum d^-_i c_i` is a
fractional knapsack with unit weights: take `d^-` from the largest `c_i` (lowest
losses) first, up to `m` or up to all mass below `L_max`, the amount moved being
`min(m, 1 - P(L = L_max))` (the atoms at `L_max` have `c = 0`). Giving the removed
mass to the atoms at `L_max` makes `d^+ c = 0` and keeps `||d||_1 = 2 sum d^-
<= rho`, so the bound is attained. This is the greedy transfer implemented; ties
inside a level are split in proportion to the probability (equally when those
are zero). A scenario of probability zero may receive mass (the ball is in the
simplex of the listed scenarios).

Corollary used as a second route and as the dual bound: after the transfer the
remaining mass `1 - m` is the top `1 - m` of `p`, so the worst value is `m L_max
+ (1 - m) CVaR_m(L)` (equal to `L_max` when `m` exceeds the mass below `L_max`),
and for every `eta` the top-`(1 - m)` sum is at most `(1 - m) eta + E[(L -
eta)^+]`. `dual_bound = m L_max + (1 - m) eta + E[(L - eta)^+]` at the lower
`m`-quantile is therefore an upper bound and `dual_gap` is zero up to rounding.
MI-56: `p = (.5, .5)`, `L = (0, 10)`, `rho = 0.4` gives `q = (.3, .7)`, value 7;
`rho = 0` gives 5; `rho = 1` gives 10.

### 5. Worst case over a KL ball (derived here)

`sup { q . L : KL(q || p) <= rho }`, `q` absolutely continuous with respect to
`p`. Weak duality: for `eta > 0` and `q << p`, `KL(q || p) - E_q[L / eta] + log
E_p[e^(L / eta)] = KL(q || p e^(L/eta) / Z) >= 0` (`Z = E_p e^(L/eta)`), so `q . L
<= eta KL(q || p) + eta log E_p e^(L / eta) <= eta rho + eta log E_p e^(L / eta)
= phi(eta)` for feasible `q`. Strong duality on a finite support: with `Lambda(t)
= log E_p e^(tL)` the function `phi(eta) = eta rho + eta Lambda(1 / eta)` is
convex (perspective) and `phi'(eta) = rho - KL(q_eta || p)` for the tilt `q_eta
propto p e^(L / eta)`, because `Lambda(t) - t Lambda'(t) = -KL(q_t || p)`. With
`t = 1 / eta`, `KL(q_t || p) = t Lambda'(t) - Lambda(t)` has derivative `t
Lambda''(t) > 0` unless `L` is constant on the support, so the divergence
decreases strictly in `eta`, tends to 0 as `eta -> infinity` and to `rho_max =
-log P(L = L_max)` as `eta -> 0`. For `0 < rho < rho_max` there is a unique root
`eta*`; its tilt `q*` has `KL = rho` and, since `q_eta . L = eta KL(q_eta || p) +
eta Lambda(1 / eta)`, `q* . L = phi(eta*)`: primal equals dual and `q*` is the
worst case. Limits: `rho = 0` returns `p`; `rho >= rho_max` returns `p` conditioned
on the highest loss (feasible, value `L_max`, the trivial upper bound; the dual
infimum is the limit `eta -> 0` and is not attained); constant `L` returns `p`
and `L`. Zero probabilities cannot carry mass (`q << p`): they are refused by
default and removed, reported in `removed`, with `zero_weights="restrict"`.

Computation. With `s = (L_max - L_min) / eta`, the tilt is `q_i propto p_i
exp(s c_i)` with `c_i = (L_i - mean) / (L_max - L_min)` centred (`sum p_i c_i =
0`). For `s max|c_i| <= 1` everything is evaluated around the nominal mean:
`r_i = expm1(s c_i) - s c_i` (series for small argument), `E = sum p_i r_i`,
`Z = 1 + E`, `q_i = p_i (1 + s c_i + r_i) / Z`, `KL = s (s V + sum p_i c_i r_i) /
Z - log1p(E)` with `V = sum p_i c_i^2`, and the dual is `mean + (spread / s)
(rho + log1p(E))`. Both terms of `KL` are of order `s^2`, so a radius of `1e-60`
is resolved (the earlier form `s sum q x - lse` subtracted two numbers of order
`s` and was noise below `1e-14`). Otherwise the maximum-shifted log-sum-exp form
is used. The bracket starts at `s = sqrt(2 rho / V)` (the small-radius estimate)
and is doubled or halved, then bisected until `4 ulp`.

The returned weights are the tilt at the feasible end (`lower`, never the
infeasible one), the divergence of the final weights is recomputed directly as
`sum p_i h((q_i - p_i) / p_i)` with `h(d) = (1 + d) log(1 + d) - d` (series for
small `d`, so no cancellation), and the strength is reduced until it is at most
`rho`; failing that the nominal law is returned. The dual is evaluated at both
ends of the bracket and the smaller is used together with the always valid
bound `min(L_max, mean + spread sqrt(rho / 2))` (Pinsker's inequality, classical,
not read, with `q . L - p . L <= spread ||q - p||_1 / 2`); it is never reported
below the primal value (a deficit within rounding is clamped, a larger one
replaces the dual by the fallback bound, `dual_source="pinsker_range"`, and sets
`converged=False`). `converged=True` thus means: the bracket closed, the weights
are feasible, and the dual is a weak-duality bound, so the worst case lies in
`[value, dual_value]` up to the rounding of the final sums (about `1e-16` times
the loss scale). Tests cover radii `1e-4` to `1e-60` against a 130-digit
two-point solve, truncated bisections (`max_iterations` 1 to 20), 150 random
problems over radii `1e-40` to `0.5`, and refuse a loss range that overflows
(`max L - min L` not finite, in both ambiguity sets). MI-57 tests solve the worst
two-point law directly in 60-digit `decimal` arithmetic (bisection on the
divergence in `q`, no dual) and compare.

## Consequences

- `engineering/risk/measures/loss_measures.py` is unchanged. A value from `cvar_representation` equals
  `conditional_value_at_risk` within rounding on 300 random weighted cases with
  ties, checked against exact tail filling in `Fraction` arithmetic.
- The smoothed CVaR is an approximation with the one-sided bound above; do not
  use it where the exact value is needed. The subgradient at ties is not unique.
- Mean-variance is for the scenario law or an equally weighted independent
  sample; it is not a coherent risk measure and the sample gradient is unbiased
  only under independence.
- The L1 ball allows mass on scenarios of probability zero; the KL ball does
  not. A radius is a modelling input; nothing here calibrates it or attaches a
  confidence level to it.
- Not covered: an LP or epigraph solve of the CVaR (the minimization over a
  design is left to the caller, with the representation giving `F`, its
  subgradient and the minimizer set); Wasserstein ambiguity; moment ambiguity;
  a joint solve of the design and the ambiguity weights; ambiguity sets over
  continuous distributions; calibration of the radius from data.

## Verification evidence

Commands run at the repository root (base 63c6e0a5); `PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_risk_cvar_dro.py -q -p no:cacheprovider`: 46
  passed (Python 3.12.1). `python -m unittest test_risk_cvar_dro` under Python
  3.11.15: 46 tests, OK, 8.6 s. The module covers MI-49, MI-56 and MI-57.
- Negative controls (defects applied one at a time and reverted): fractional
  tail dropped, softplus replaced by the hinge, mean-variance gradient without
  the factor 2, sample variance with divisor `n`, transfer from the highest
  losses, L1 radius used as the mass, KL dual without `eta rho`, wrong sign of the
  log-sum-exp in the divergence; each is caught by at least one test.
- `python -m ruff check` and `python -m ruff format --check` on the two modules,
  the test file, `engineering/risk/__init__.py` and `core/stability.py`: clean;
  `python -m mypy --strict` on the two modules: no issues.
- `python tools/generate_api_reference.py`, `tools/generate_api_signatures.py`
  and `tools/generate_math_reference.py` regenerated. `python -m pytest
  tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py
  tests/test_math_reference.py tests/test_oracle_registry.py -q -p
  no:cacheprovider`: 83 passed, 7746 subtests passed in 583 s (before the review fixes; after
  them the documentation contract, API reference, math reference, stability and
  architecture tests: 24 passed, 7725 subtests passed in 306 s).
