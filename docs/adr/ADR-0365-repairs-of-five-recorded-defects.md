# ADR-0365: Repairs of five recorded defects

- Status: Accepted
- Date: 2026-12-04

## Context

The table "Findings in existing code" in
`docs/research/engineering-infrastructure-progress.md` listed five rows that
were open. Each is quoted here with its decision.

1. "`Beta(a, 1).sf` with a shape below about 1e-8 loses digits by cancellation;
   at `a = 1e-20` it returns 0 or about 1e-16 where the exact value is near
   1e-20 (`Beta(1e-20, 1).sf(0.1)` gives 1.1e-16, exact 2.3e-20)".
2. "`cusum_arl_ar1(0.5, 12.0, phi=0.3, n_states=2, n_z=2, quad=8)` returns a
   negative run length (-57.73) on a coarse grid it accepts".
3. "`standardized_double_double` returns NaN when `(x - mu) / sigma` overflows".
4. "`design.design_information` refuses zero readings while
   `calibration_information_gain` accepts them".
5. "The module docstring of `linalg/krylov.py` says "Experimental (added in
   0.28)" while its names carry the stable label".

No equation is added. The closed forms used for item 1 are classical and were
not read in a source; they are checked against mpmath at 50 digits.

## Decision

Each defect was reproduced by a test written before the change and run against
a copy of the base source (`.claude/tmp/eng/e25w/src`, commit `fc630761`).

1. **Beta, one shape equal to one.** `Beta(a, 1).sf(x)` is `1 - x^a` and
   `Beta(1, b).cdf(x)` is `1 - (1 - x)^b`. The pair routine
   (`regularized_beta_pair`) takes its reflected branch for these tails and
   forms `1 - y` with `y` close to one, so a shape of 1e-20 returns 1.1e-16
   (`Beta(1e-20, 1).sf(0.1)`) where the value is 2.30259e-20; the relative
   error grows like `1e-16 / (shape |log x|)` and was already 5e-11 at a shape
   of 1e-6. The fix is in `Beta.cdf`/`Beta.sf` only: when one shape is exactly
   one, the reflected branch would be taken (the point passed to the pair
   routine is not below `2 / (s + 3)`, `s` the other shape) and the closed
   form `-expm1(s log b)` is below 1e-3, that closed form is returned.
   Everywhere else the established route runs, so the result is unchanged bit
   for bit. `log_cdf`, `log_sf` and the inverse functions follow because they
   call these values. The test also found that `Beta(1, 1e-20).quantile(p)`
   raised `ValueError: math domain error`, since the start value used
   `log1p(-center)` with `center = a / (a + b)` rounded to 1.0; for a center of
   exactly 0 or 1 the start is now `log(a) - log(b)`, the same logit. Other
   starts are unchanged. Not repaired: shapes other than one with a tiny
   second shape (for example `Beta(2, 1e-20).sf`) have the same subtraction
   in the reflected branch; no recorded defect asks for them and the closed
   form does not exist there.
2. **CUSUM run length on a coarse grid.** The Nystroem matrix `P` has negative
   entries on every grid (Lagrange weights), so a non-negativity check would
   refuse every grid; its row sums are the quadrature of a density and stay
   within 1e-3 of one even on the failing grids. What does fail is the solution
   of `(I - P) u = 1`: the exact `u` is at least one at every state, and on the
   recorded grid the minimum node value is -58.66. `_remaining` now raises
   `ValueError("the grid is too coarse ...")` when a node value is below
   `1 - 1e-6`. Nothing is clipped. The check is necessary, not sufficient:
   with `h = 12`, `phi = 0.3` and `quad = 12`, 5 nodes in the statistic pass it
   with a run length near 95 and 14 nodes give about 8600 while 26 and 40
   nodes give about 9050 and 9260, so an accepted grid is not a converged one
   and the refinement sweep remains the evidence. The check sits in
   `_remaining`, shared with `monitor_steady_ar1`; the four existing monitor
   test files pass unchanged.
3. **`standardized_double_double` overflow.** The function documented that the
   remainder is 0 when the high part is not finite, but its branch tested only
   `|hi| < 0.7` and the finiteness of `two_sum`'s error; `two_product` of an
   infinite quotient then gave a NaN remainder. The finiteness of `hi` joins
   the first branch, so the pair is `(+-inf, 0.0)` with the sign of `x - mu`.
   Callers: `Normal.cdf/sf/log_cdf/log_sf` now return the limits (1, 0, 0, -inf
   and the mirror values) instead of NaN, and `_interval_mass._standardize`
   (ADR-0357) keeps its own test `not isfinite(high)`, which the infinity
   still satisfies; the workaround is left in place. A case where
   `x - mu` itself overflows already returned `(+-inf, 0.0)`.
4. **Zero readings.** Both behaviours are documented and pinned by tests:
   `tests/test_design_measurement_research.py` and AF-03 in
   `tests/test_engineering_acceptance_fixtures.py` require
   `design_information(model, 0)` to raise, and AF-03 requires
   `calibration_information_gain(..., 0, ...)` to be zero. Mathematically both
   are defensible: the second is the limit of `1/2 ln(1 + v / r_eff)` as
   `r_eff` grows, the first has no corrected mean to describe. Per the rule
   for documented behaviour, both are kept and the docstrings of the two
   functions now state the difference and that they agree for `n >= 1`. This
   row is closed as "documented, not a defect"; no code changes.
5. **Krylov label.** `package_stability("probstat.linalg.krylov")` is
   `"stable"` (the `linalg` package; the module has no entry in
   `MODULE_STABILITY`). The module docstring now says so. The sibling modules
   `linalg/operators.py` and `linalg/covariance_operators.py` carry the same
   "Experimental (added in 0.28)" text against the same stable label; they were
   not in the recorded row and are left for a separate text change.

## Consequences

- `Beta(a, 1).sf`, `Beta(1, b).cdf` and the functions built on them keep full
  digits for tiny shapes; moderate shapes and points return the same doubles
  as before.
- A CUSUM or EWMA delay call on a grid that gives a run length below one now
  raises `ValueError` instead of returning the number. Calls that returned a
  value of at least one are unchanged.
- `Normal` with a scale so small that `(x - mu) / sigma` overflows returns the
  limiting probability instead of NaN.
- The behaviour of `design_information` is unchanged; the difference is
  documented.
- `Beta(1, 1e-20).quantile` returns a value instead of raising.

## Verification evidence

Run in `D:/Probability-and-Statistics-Library/.claude/worktrees/eng-e25`
with `PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_recorded_defect_repairs.py -q -p no:cacheprovider`:
  18 passed, 107 subtests passed. The same file against the base source
  (`PYTHONPATH=.claude/tmp/eng/e25w/src;tests`): 37 failed (counting
  subtests), 10 passed, 83 subtests passed. Eight tests fail there:
  `test_recorded_example`, `test_logs_and_inverse_follow`,
  `test_recorded_call_is_refused`, `test_refinement_sweep_never_returns_below_one`,
  `test_returns_signed_infinity_with_zero_remainder`,
  `test_normal_functions_take_the_limits`, `test_docstring_matches_registry`
  and `test_the_difference_is_documented` (which checks the new text); the Beta
  cdf/sf tests fail by subtest. The ordinary-input pins and the behaviour pins
  of item 4 pass on both.
- Under Python 3.11.15 (`python.exe -m unittest test_recorded_defect_repairs`):
  Ran 18 tests, OK.
- The Beta references are `1 - x^a` and `1 - (1 - x)^b` from mpmath at 50
  digits (checked against 80 digits), printed by
  `tools/oracles/generate_beta_shape_one_oracles.py`; the test requires 4e-15
  relative error on 64 points. The overflow test compares the pair with exact
  `Fraction` arithmetic to `2^-100`.
- Existing monitor suites with the new check: 82 passed, 1510 subtests passed
  (`test_measurement_monitor_delay_ar1.py`,
  `test_measurement_monitor_steady_ar1.py`,
  `test_measurement_monitor_two_sided_ar1.py`,
  `test_probability_scale_floor.py`).
- Bit identity against the base source, float hex, same inputs in both: Beta
  (19 x 19 shapes, 13 points, 7 probabilities; cdf, sf, log_cdf, log_sf, pdf,
  quantile, isf; 28519 values) differs in 373 entries: shape-one tails, their
  logarithms and inverses (149), and 224 quantiles or inverses that raised on
  the base. The standardization pair, `Normal` and 192 monitor calls (20161
  values) differ in 6: the overflow point (NaN, now the limits) and one EWMA
  grid that returned -71 000 on the base and is now refused.
- `tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py`: 14 passed. `tests/test_oracle_registry.py
  tests/test_release_evidence.py`: 94 passed. Related distribution, design
  and tail suites: 208 and 45 passed.
- `ruff check` and `mypy --strict` on the edited files: clean. `ruff format
  --check` flags `_continuous.py` at a line (502) that this change does not
  touch; it was left alone.
