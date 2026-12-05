# ADR-0346: One-sided exact binomial bound and two-phase importance sampling

- Status: Accepted (experimental APIs)
- Date: 2026-12-04

## Context

Two checks of the engineering acceptance set had no implementation behind
them.

1. **AF-12, zero observed events.** `stats.inference.clopper_pearson_interval`
   returns the two-sided interval. A statement such as "no failure in 1000
   independent trials, so the probability is below `b` with 95 percent
   confidence" needs the one-sided limit, which is not the 95 percent
   two-sided endpoint (that one is a 97.5 percent one-sided limit).
2. **AF-13, a cheap model on every importance draw and the expensive one on a
   random subset.** `uq.monte_carlo.estimate_importance_sampling` evaluates one
   integrand on every draw, `uq.monte_carlo.multifidelity` needs a model
   covariance, and nothing combined importance weights with a randomly
   selected correction by a known selection probability.

No source was read for this change. The one-sided Clopper-Pearson limit is
classical and was not read; the interval of `clopper_pearson_interval` is
reused through its beta-quantile routine and is not changed. The two-phase
term and its variance are derived here. The defensive mixture is a short
consequence of `q >= alpha p`; the name is the usual one and no published
method is implemented under it.

## Decision

1. **`stats.inference.clopper_pearson_bound(successes, trials, *, confidence=0.95,
   side="upper")`** returns a float [EQ-INF-CI-CP-002]. The upper limit is
   `B(c; x + 1, n - x)` (`1` at `x = n`), the lower limit is
   `B(1 - c; x, n - x + 1)` (`0` at `x = 0`), with the existing private beta
   quantile (Brent root of the regularized incomplete beta, absolute
   tolerance `1e-15`); the two closed forms at `x = 0` (upper,
   `-expm1(log1p(-c)/n)`) and `x = n` (lower, `exp(log1p(-c)/n)`) are
   returned directly because the root search has an absolute tolerance and
   loses relative accuracy for very large `n` (a review measured a relative
   error of 3.2e-5 at `n = 1e12`). `trials = 0`, `successes > trials`, a confidence
   outside `(0, 1)` and an unknown `side` raise `ValueError`. The docstring
   states that the limit is for independent identically distributed
   Bernoulli draws, that it equals the endpoint of the two-sided interval at
   level `2c - 1` only for `c > 1/2` (the interval does not exist below) and only up to the
   interval's root-search tolerance (relative gap about 9.7e-9 at `n = 1e9` and 3.2e-5 at `n = 1e12` at zero or all
   successes; the interval keeps the root search and is unchanged), and is not valid for weighted or dependent draws.
   `clopper_pearson_interval` is unchanged.
2. **New module `uq.monte_carlo.two_phase_importance`**, standard library only,
   layer 3, labelled experimental in its docstring (the package label stays
   `provisional`; `PACKAGE_STABILITY` holds package keys only and
   `tests/test_stability.py` asserts that its keys are exactly the packages).
   Public names exported from `uncertis.uq.monte_carlo`:
   `estimate_two_phase_importance`, `TwoPhaseImportanceResult`,
   `two_phase_contribution`, `check_selection_support`, `defensive_mixture`,
   `DefensiveMixture` [EQ-MC-IS-002, EQ-MC-IS-003].
3. **Estimator.** For each of `n` independent draws `z ~ q`:
   `w = p(z)/q(z)`, `s = s(z)`, one uniform `u` from the same generator and
   `B = (u < s)`; term `Y = w (L + B (H - L) / s)`; `H` is called only when
   `B = 1`. The estimate is the mean of the terms, the standard error is the
   sample standard error of the terms (it contains the selection
   randomness), and the result reports the cheap and expensive call counts
   separately. `estimate.evaluations` is their unweighted sum (it must be at
   least `sample_size`, so the expensive count alone cannot be used); it is a
   call count and not a cost, and `TwoPhaseImportanceResult.cost(c_L, c_H)`
   gives the weighted cost for a cost-normalized comparison. The standard
   error is a plug-in value: it is 0 when every term is equal (no rare draw
   occurred), which is degenerate and not a statement of certainty. `L` and
   `H` must be deterministic; the declared-point check evaluates them once.
   The stream is the draw followed by `u` for every draw whatever `s` is, so
   a seed fixes the result.
4. **Refusals.** `s` outside `[0, 1]` or not finite is refused. `s = 0` is
   refused at any draw unless the draw is one of the declared
   `zero_selection_points`; those are checked up front by
   `check_selection_support`, which evaluates both models there and refuses
   when `H != L` exactly. `q = 0` at a draw, `sample_size < 2`, a
   non-callable and a negative weight are refused. There is no clipping of
   `s` to a floor and no fallback.
5. **Defensive mixture.** `defensive_mixture(alpha, p, sample_p, r, sample_r)`
   returns the proposal `q = alpha p + (1 - alpha) r` with `density`,
   `sample` (one uniform picks the component, the chosen sampler gets the
   same generator) and `weight_bound = 1/alpha`; `alpha` must lie in
   `(0, 1]`.

### Derivation (derived here)

Fix `z` with `q(z) > 0`. Given `z`, `B` is Bernoulli with mean `s(z) > 0`, so

`E[Y | z] = w (L + s (H - L) / s) = w H`.

Averaging over `z ~ q` gives `E[Y] = E_q[w H] = sum_z p(z) H(z) = E_p[H]` when
`q > 0` wherever `p > 0` (the identity of EQ-MC-IS-001). Where
`s(z) = 0` the term is `w L`, which has mean `w H` only if `H(z) = L(z)`; this
is why `s = 0` needs the declared check. The conditional variance is
`Var(Y | z) = w^2 (H - L)^2 Var(B) / s^2 = w^2 (H - L)^2 (1 - s) / s`, and by
the law of total variance

`Var(Y) = Var(w H) + E_q[w^2 (H - L)^2 (1 - s) / s]`.

The second term is non-negative, so for the same number of draws the
correction cannot lower the variance of full high-fidelity importance
sampling; it saves expensive calls, and whether the cost-normalized
efficiency improves depends on `s` and on how well `L` predicts `H`.
Without the factor `1/s` the term `w (L + B (H - L))` has mean
`E_q[w (L + s (H - L))]`, which is biased in general and unbiased when `s = 1` wherever `p (H - L) != 0`.

Defensive mixture: `q = alpha p + (1 - alpha) r >= alpha p`, so `p/q <= 1/alpha`
wherever `p > 0`.

## Consequences

- The bound is a counting statement. It is not a statement about weighted
  importance-sampling draws, dependent draws (subset simulation levels,
  Markov chains) or a model whose classification of an event is itself
  uncertain; those need their own error estimates.
- The two-phase standard error is the plug-in standard error of independent
  terms. It does not include a pilot used to choose `s`, and `s` must be
  fixed before any `H` value is seen; an `s` tuned on the same draws is not
  covered.
- The weight bound `1/alpha` bounds the weights and not the variance; the
  extra term of the variance can still be large where `s` is small and
  `H - L` is not.
- The equation records sit directly after their anchors inside the existing
  registry sections; no new section heading was added.
- `PACKAGE_STABILITY` is unchanged; module-level labels live in the module
  docstring. A module-level label table would need a change of the stability
  test and is not proposed here.
- `docs/math-reference` is generated from the registry and was not
  regenerated in this change.
- Review round: a variant of the term, `w (L if not B else H/s)`, passed the
  first 33 tests. Library-path tests with `L = (1/3, 1/4)` and `s < 1` now
  catch it: with `two_phase_contribution` replaced by
  `lambda w, L, H, B, s: w * (L if not B else H / s)` the variant is killed by
  3 tests (a fourth test, the refusal test, also errors because the
  replacement lacks the validation).

## Verification evidence

`tests/test_rare_event_bounds_two_phase.py` (41 tests). Numbers come from the
commands run for this change.

- AF-12: `clopper_pearson_bound(0, 1000)` equals `1 - 0.05**(1/1000)` to
  1e-12 (0.00299125); `n = 0` and `successes > n` raise `ValueError`; the
  limits solve the binomial tail equations written out with `math.comb`
  (to 1e-12); `upper(c)` equals `clopper_pearson_interval(2c - 1).upper`
  and `lower(c)` equals its `.lower` for `c` in 0.9, 0.95, 0.975 (to 1e-12);
  the exact coverage over 399 probabilities is at least 0.95 for `n = 25`;
  the lower limit at `x = n` equals `alpha**(1/n)`. The two-sided 95 percent
  upper endpoint at zero events is 0.00368208, above the one-sided 0.00299125.
- AF-13 by `fractions.Fraction` enumeration of the four outcomes `(z, B)`:
  mean 1/10, variance 3/100, one non-zero outcome 2/5 with probability 1/4;
  uncorrected `E[w B H]` = 1/20 (negative control); full high-fidelity
  importance sampling has variance 1/100. With a non-zero cheap model
  `L = (1/3, 1/4)` the mean is still 1/10 and the variance equals
  `Var(w H) + E[w^2 (H - L)^2 (1 - s) / s]` exactly.
- Seeded study, 200 replicates of 400 draws (seeds 20261204 to 20261403):
  mean of the replicate estimates 0.10051 with MCSE 0.000620625 (difference
  0.00051 against a limit of 4 MCSE = 0.00248); pooled term variance 0.0301003
  against 0.03 (limit 4 standard errors from the exact fourth central
  moment); the variance of the replicate means 7.70351e-05 against the mean
  reported standard error squared 7.52509e-05 (ratio 1.02; the limit is
  `4 sqrt(2/199)`); fraction of selected draws 0.37935 against 3/8.
- `s = 0` at a draw where `H - L = 1`, with and without declaring the point,
  and `check_selection_support` on that point raise `ValueError`; `s = 0` at
  a declared point with `H = L` is accepted and charges one cheap and one
  expensive support call; `s` of 1.5, -0.1 and NaN raise `ValueError`.
- Defensive mixture, `alpha = 1/2`, `r = (0.1, 0.9)`: density 0.5 at both
  points, weights 1.8 and 0.2, bound 2; `p/q <= 1/alpha` holds for 200 random
  exact discrete laws; seeded mixture draws match the frequencies 0.5 and 0.7
  within 4 standard deviations; the estimator with the mixture proposal is
  unbiased within 4 MCSE over 100 replicates.
- Added in the review round: closed forms at `n = 1e9` and `1e12` within
  relative 1e-12 of a `decimal` evaluation; library-term enumeration of the
  four outcomes for `L = 0` and `L = (1/3, 1/4)` (mean 1/10, exact
  variances); a 200-replicate study with `L = (1/3, 1/4)` (seeds 77000 to
  77199, mean within 4 MCSE of 1/10, pooled variance within 4 standard
  errors of the exact value); a counting wrapper showing `H` is called once
  per selected draw only; the zero-error degenerate case.
- `python -m pytest tests/test_rare_event_bounds_two_phase.py` 41 passed
  (about 7 s); the same module under Python 3.11.15 with `unittest` 41 passed
  (about 3 s).
- `python -m pytest tests/test_documentation_contract.py
  tests/test_architecture.py tests/test_stability.py` 14 passed;
  `tests/test_api_reference.py` 2 passed after
  `python tools/generate_api_reference.py`.
- `ruff check`, `ruff format` and `mypy --strict` on the new module, the
  edited `confidence.py` and the test file are clean.
