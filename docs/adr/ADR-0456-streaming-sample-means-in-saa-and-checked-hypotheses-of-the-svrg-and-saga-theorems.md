# ADR-0456: Streaming sample means in SAA and checked hypotheses of the SVRG and SAGA theorems

- Status: Accepted (additive fields and two new functions; no existing value changes)
- Date: 2026-12-05

## Context

Two ledger rows of document 10 were `partial`.

- MR-10-04 (streaming moments): the SAA routes of
  `numerics.optimize.stochastic.sample_average` reported their sample means
  only as exactly rounded `math.fsum` sums, with a two-pass `fsum` variance in
  `replicated_saa`; the streaming accumulators of `stats.descriptive`
  (`RunningMoments`, `WeightedRunningMoments`) were not used, and the result
  of `solve_saa` carried no variance at all.
- MR-10-02 (SGD, SVRG, SAGA): ADR-0437 states the two convergence theorems it
  read and says that the code checks none of their hypotheses and that no test
  setting satisfies them.

## Decision

1. **Streaming moments (`sample_average.py`).**
   - `SampleAverageObjective.last_loss_moments()` returns a
     `WeightedRunningMoments` built from the weights and losses that the last
     value pass already collected. No scenario is evaluated again and no counter
     changes (a test counts the loss callback calls).
   - `SAAResult` gets three fields with defaults, after the existing ones:
     `value_streaming` (the same `F_N(x)` as `value`, by West's recurrence),
     `loss_variance` (the weighted variance with `kind="reliability"`, which for
     equal weights is the sample variance with divisor `N - 1`; `nan` for one
     scenario) and `value_standard_error` (`sqrt(loss_variance / n_eff)` with the
     weight-based effective sample size). Failed scenarios follow the declared
     policy: `"exclude"` leaves them out of the moments, `"penalty"` enters the
     penalty as that scenario's loss.
   - `SAAValidationReport` gets `lower_bound_streaming`,
     `lower_bound_se_streaming`, `holdout_values_streaming` and
     `holdout_ses_streaming`, computed with `RunningMoments` (Welford) from the
     same losses.
   - **Which of the two a field holds.** The fields that existed before
     (`value`, `optimal_values`, `lower_bound_estimate`, `lower_bound_se`,
     `holdout_values`, `holdout_ses`, `gap_estimates`, `gap_ses`) keep their
     exactly rounded `math.fsum` values, bit for bit; every new field whose name
     ends in `_streaming`, and `loss_variance` and `value_standard_error`, comes
     from the streaming accumulators. The two agree to rounding, not bit for
     bit. The module text and the docstrings say so.
   - **Import.** `stats.descriptive` and `numerics.optimize` are both layer 1, so
     the static layer test passes, but `stats.descriptive.__init__` imports
     `numerics.optimize` (through `brent_root` and `minimize_bfgs`), and a
     module-level import of `stats.descriptive.streaming` from the
     package-initialization path of `numerics.optimize` fails with a circular
     `ImportError` (observed when the import was tried). The accumulators are
     therefore imported inside the two functions that use them, with a
     `TYPE_CHECKING` import for the annotation. A test imports both packages in
     both orders in a fresh interpreter.
2. **Checked hypotheses (`variance_reduced.py`).** Both papers were read again
   from the local copies for this record (Johnson and Zhang, Section 3 with the
   inequalities (5) and (6) and Figure 1; Defazio, Bach and Lacoste-Julien,
   Section 2 and Section 5, Theorem 1 and Corollary 1). The signs of Johnson and
   Zhang's inequalities (5) (`<=`) and (6) (`>=`) were confirmed from the rendered
   page, because the text extraction lost them; (5) is read with the square on
   `||w - w'||`, which the printed inequality lacks (a typo). New names in the module
   `__all__`: `svrg_theorem_check`, `saga_theorem_check`, `saga_initial_quantity`,
   `ConvergenceTheoremCheck`, `TheoremHypothesis`.
   - `svrg_theorem_check(smoothness, strong_convexity, step_size,
     steps_per_epoch, snapshot, components_convex, bounds)` checks: option II
     (`snapshot="random"`), no box, convex components (declared), `gamma <= L`
     (the paper's own assumption `L >= gamma >= 0`, stated right after (6) on
     p. 2; averaging (5) over the components and comparing with (6) shows that
     both can hold only if `gamma <= L`), `1 - 2 L eta > 0`, and
     `alpha < 1` with `alpha = 1 / (gamma eta (1 - 2 L eta) m) + 2 L eta / (1 - 2
     L eta)`. It returns `alpha` as the factor per stage, or the list of unmet
     hypotheses.
   - `saga_theorem_check(n, component_strong_convexity, smoothness, step_size,
     components_strongly_convex, bounds)` checks the declaration that every
     component is `mu`-strongly convex (`components_strongly_convex`, default
     `True`; `False` makes the theorem inapplicable), `mu <= L` (a
     `mu`-strongly convex function with an `L`-Lipschitz gradient has
     `mu <= L`) and that the step equals `1 / (2 (mu n + L))` up to four units
     in the last place of that quotient (a larger or smaller step is refused: the
     factor is proved for that step only); the factor is `1 - mu / (2 (mu n + L))` per
     single step. A box is accepted and recorded as the proximal form, because
     the paper states Theorem 1 for a composite objective; the caller then
     supplies the quantity `f(x_0) - <f'(x*), x_0 - x*> - f(x*)` for the box
     optimum. The relaxations of the paper (strong convexity of the average only,
     step `1 / (3 (mu n + L))`; Theorem 2) are not implemented.
   - `ConvergenceTheoremCheck.bound(units, initial)` returns
     `factor ** units * initial` and refuses when the theorem does not apply.
     `saga_initial_quantity` returns `||x_0 - x*||^2 + n / (mu n + L) * gap`.
   - The functions check the arithmetic among the declared constants; they cannot
     verify that the constants are true for the problem. A constant that is not a real
     number raises `TypeError`, a non-finite or non-positive one `ValueError`: the
     functions use `core._checks.strict_positive_real` (ADR-0453), and an `SVRG`
     box with infinite limits still counts as a box. The function names and
     the dataclasses are not exported from `numerics.optimize.__init__` in this
     package (that file belongs to the integration step); they are importable
     from the module.

## Consequences

- Existing numbers do not change: `solve_saa` and `replicated_saa` return the
  same `value`, `optimal_values`, holdout values and errors as before, and the
  loss and gradient callback counts are unchanged. `tests/test_sgd_saa.py`
  passes unchanged.
- ADR-0437 said that the setting of its envelope tests lies outside the
  theorems: `alpha > 1` for `L = 6`, `gamma = 1.21`, `eta = 0.1 / L`, `m = 48`,
  and that `m` of at least about 83 would be needed; and that the SAGA step
  `0.2 / L = 1/30` exceeds `1 / (2 (mu n + L)) = 1/36` for `mu = 0.5`, `n = 24`,
  `L = 6`. Both statements are reproduced exactly in
  `TheoremCheckTests` (the least admissible `m` is 83 by a Fraction search).
- A ridge least-squares fixture with exact constants satisfies both theorems.
  Data: eight rows `a_i` in `Z^2` with `A'A = [[11, 4], [4, 17]]`, whose
  characteristic polynomial `t^2 - 28 t + 171 = (t - 9)(t - 19)` gives the
  eigenvalues `9/8` and `19/8` of `A'A / 8`; `lam = 1`; hence `mu = 1`,
  `L = 6`, `gamma = 17/8`, and the smoothness of the average `27/8`. SVRG with
  option II, `eta = 1 / (8 L)` and `m = 150` has `alpha = 0.534` (checked);
  SAGA with `n = 8` has the theorem step `1/28` and factor `27/28` per step.
  Means over 40 seeds of the exact suboptimality (SVRG), of `||x_k - x*||^2`
  (SAGA) and of the suboptimality through `F - F* <= (27/16) ||x - x*||^2`
  (exact for a quadratic) are below the bounds, with ratios of observed to bound
  between `0.28` (SVRG after one stage) and `6e-5` (SVRG after four stages). The SAGA bound is also
  checked with the box `[-1/4, 1/4]^2`, whose exact optimum (enumeration of the
  active sets in `Fraction`) has an active coordinate and a non-zero gradient.
  These are bound checks, not rate fits: the bounds are loose, and an SVRG
  stage bound that omitted the second term of `alpha` would still pass them, so
  the factor formula is pinned by a hand case (`L = 2`, `gamma = 1`,
  `eta = 1/16`, `m = 100`: `alpha = 41/75` in `Fraction`).
- A bound on an expectation is checked by a mean over seeds; the check is not a
  statistical test, and the margins stated above are what makes it robust.
- Not covered: Theorem 2 of the SAGA paper, the unproved remarks of the paper,
  the proximal SVRG, option I of SVRG, the sampling of the constants from data
  (the caller supplies them), and the export of the new names from the package
  `__init__`.

## Verification evidence

Commands run at the repository root (base 25052f56) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_stochastic_hypotheses.py`: 26 passed, 28 subtests
  passed under Python 3.12; `python -m unittest tests.test_stochastic_hypotheses`
  under Python 3.11 (`uv run --python 3.11 --no-project`): 26 tests, OK.
- Together with `tests/test_variance_reduced.py`, `tests/test_sgd_saa.py`,
  `tests/test_architecture.py` and `tests/test_documentation_contract.py`:
  131 passed, 1 skipped (the slow tier of `test_sgd_saa.py`), 45 subtests passed.
- Oracles in the tests (none imports the module under test for its expected
  value): `Fraction` mean, variance and effective size of the losses at the
  returned point (equal and unequal weights, exclusion, penalty, holdout and
  lower bound of `replicated_saa`), the exact ridge optimum by Cramer's rule,
  the exact box optimum by enumeration of the active sets, the eigenvalues from
  the characteristic polynomial, and the two theorem formulas written out again
  in the test.
- Negative controls (kept out of the commit): `alpha` without its second term
  fails `test_svrg_alpha_hand_case` and
  `test_adr_0437_setting_is_outside_the_theorem`; the SAGA factor without the
  factor 2 fails `test_saga_factor_hand_case`; the initial quantity without the
  factor `n` fails `test_saga_factor_hand_case`; the population variance in place
  of the reliability variance fails five streaming tests; the standard error
  with the sample count in place of the effective size fails
  `test_weights_follow_the_reliability_convention`; a perturbation of the
  collected losses fails six streaming tests.
