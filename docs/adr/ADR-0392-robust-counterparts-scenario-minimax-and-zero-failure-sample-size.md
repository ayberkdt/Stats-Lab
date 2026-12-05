# ADR-0392: Robust counterparts, scenario minimax and the zero-failure sample size

- Status: Accepted (one new experimental module, one new function, two small repairs of existing code)
- Date: 2026-12-04

## Context

Fixtures MI-53 to MI-55 and MI-58 ask for exact robust counterparts of an
affine constraint, an epigraph wrapper for a finite-scenario minimax, tests of
the Gaussian chance margin, and the zero-failure sample size. A search of
`src/` found no support-function or robust-counterpart symbol. Existing pieces
that were reused: `engineering.reliability.minimize_constrained` (augmented Lagrangian over
the library BFGS, EQ-REL-AUGLAG-001), `engineering.reliability.normal_linear_chance_margin`
and `normal_linear_violation_probability` (EQ-REL-CHANCE-NORMAL-001),
`stats.inference.clopper_pearson_bound` (EQ-INF-CI-CP-002),
`engineering.reliability.success_run_sample_size` (EQ-REL-DATA-004), `core.random_streams`.
The specification's candidate names (`UncertaintySet`, `SupportResult`, ...)
were not adopted literally; the names below describe what each object is.

## Decision

New module `engineering/reliability/robust.py` (experimental in `MODULE_STABILITY`):

1. **Ellipsoid** (EQ-REL-ROBUST-001, derived here; classical, not read). For
   `xi = mu + L z`, `||z||_2 <= rho`: `max a + b'xi = a + b'mu + rho ||L'b||_2`,
   since `b'L z <= ||L'b|| ||z||` (Cauchy-Schwarz) with equality at
   `z = rho L'b / ||L'b||`. If `L'b = 0` every `z` is optimal: the support is
   not differentiable in `b`, one maximiser (`z = 0`) is reported and `unique`
   is false (it stays true for `rho = 0` or `L = 0`).
2. **Box** (EQ-REL-ROBUST-002, derived here). The problem separates;
   `max sum b_i r_i z_i` over `|z_i| <= 1` is `sum r_i |b_i|` at `z_i = sign(b_i)`;
   a zero `b_i` with `r_i > 0` is free (`z_i = 0` reported, `unique` false).
3. `RobustSupport` carries the value, the maximiser, a subgradient in `b`
   (the maximiser itself) and `certified = True`: it is the exact maximum of the
   stated affine form. The affine form is an explicit input; nothing applies the
   formula to a nonlinear `g`. `robust_affine_constraint` composes it with
   `a(x)`, `b(x)` (convex in `x` for affine `a`, `b`).
4. **Heuristic inner search** `sampled_worst_case`: the maximum over sampled
   points of the set, always `certified = False`, labelled a lower bound on the
   worst case. No sampled violation is not a robustness statement.
5. **Epigraph minimax** (EQ-REL-ROBUST-003, derived here):
   `min_x max_j f_j = min_(x,t) { t : f_j(x) <= t }`, solved by
   `minimize_constrained`. At a stationary point the multipliers sum to one
   (stationarity of `t + sum lam_j (f_j - t)` in `t`). Result: design, value,
   active set, multipliers, `certified = False` (local method).
6. **Relation to the chance margin** (derived here): for `xi ~ N(mu, L L')` the
   counterpart with `rho = Phi^-1(1 - eps)` equals the negative of
   `normal_linear_chance_margin`; this is tested.
7. `stats.inference.zero_failure_sample_size(confidence, violation_level)`
   (EQ-INF-CI-ZERO-001, derived here from the zero-success closed form of
   EQ-INF-CI-CP-002): smallest `n` with `n log1p(-eps) <= log1p(-c)`, found by
   the ceiling and checked against both neighbours. Near-ties (product within
   1e-9 relative of `log1p(-c)`, `n <= 4096`) are decided exactly with
   `Fraction` arithmetic on the two floats (`(1 - eps)^n <= 1 - c`), so
   `(c, eps) = (0.578125, 0.25)` gives 3, as `clopper_pearson_bound` agrees
   (it returns exactly 0.25 at `n = 3`). From `n = 2^53` on there is no
   neighbour search (the float product cannot separate consecutive integers):
   the ceiling is returned, correct to float resolution; this keeps
   `eps = 1e-30` and `1e-300` instantaneous. It agrees with
   `success_run_sample_size(1 - eps, c)` for ordinary `eps`. They differ for
   very small `eps`: at `(c, eps) = (0.999999, 1e-9)` this function gives
   13815510552 (equal to an 80-digit decimal oracle) and `success_run_sample_size`
   gives 13815510942. The cause is the argument of `success_run_sample_size`:
   `1 - 1e-9` is rounded to a float whose tail is 9.99999972e-10, and the
   function is exact for that float (80-digit check). It is a limit of the
   reliability-argument interface, not an arithmetic error, and was not
   changed.

Repairs of existing code, each shown by a test:

- `normal_linear_chance_margin` took `Phi^-1(1 - eps)`. For `eps <= 2^-54`
  (about 5.55e-17) `1 - eps` is 1 and the call raised; for `eps` up to about
  1.7e-16 it silently returned `Phi^-1(2^-53)` (about 1.5e-3 relative error);
  at `eps = 1e-15` the margin differed from the true quantile by about 1.25e-5
  relative. It now uses `Phi^-1(eps)` with the opposite sign (same value
  mathematically, no cancellation). For ordinary `eps` the output changes by
  at most about 9e-14 absolute (in the last digits).
- `minimize_constrained` scaled the finite-difference steps of each inner BFGS
  solve by the size of that solve's start. An outer iterate near zero (but not
  zero) collapsed the step, the inner solver judged the gradient unreliable and
  stopped at once, the penalty then grew without bound. The epigraph form of
  MI-55 with the start value `t0 = 2.8899999999999997` (instead of `2.89`)
  showed it: `converged=False`, multipliers near 1e47. An optional keyword
  `typical_scale` (default `None`, behaviour unchanged) is forwarded to the
  inner solver; the minimax wrapper passes `max(|x0_i|, 1)`.

8. **Far starts of the minimax.** The epigraph variable is shifted and
   scaled (`s = (t - t0) / max(|t0|, 1)`, constraints divided by the same
   factor; the multipliers are unchanged) because the solver's step test is
   relative to `||(x, t)||`, which `t` dominated: from `x0 = 1000` the solver
   returned the start with zero multipliers and `converged = True`. The
   wrapper now also reports `converged = True` only if the multipliers sum to
   one within 1e-3 and `||sum_j lam_j grad f_j|| <= 1e-3 (1 + max_j ||grad f_j||)`
   (central differences; reported as `stationarity_residual`). MI-55 now
   converges from 1000, 300, -1000, 100, 30 and the other starts.

## Consequences

- MI-53, MI-54, MI-55 and MI-58 pass (see below). Wasserstein sets, polytope
  support through a linear-programming backend, and cutting-plane generation
  with a certified inner separation are not implemented.
- The minimax result is local and uncertified; a convex dual bound would need
  convexity of every scenario and is not computed.
- Zero failures never show that a probability is zero; the bound needs
  independent identically distributed trials not used to select the design.

## Verification evidence

Commands run at the repository root (base 63c6e0a5) with `PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_robust_counterparts.py -q`: 44 passed.
- Deliberately wrong variants (kept out of the commit), each failing at least one
  test: quantile at `1 - eps` (1 failure), sign of the margin (4), `Lb` for
  `L'b` (5), radius dropped (7), box sign (4), box without absolute value (2),
  `log(1 - eps)` for `log1p` (1), floor for ceiling (3).
- Exact references: `Fraction(999,1000)**2994 > 1/20 >= Fraction(999,1000)**2995`;
  the Clopper-Pearson bound at 2994 and 2995 against 60-digit decimal arithmetic.
