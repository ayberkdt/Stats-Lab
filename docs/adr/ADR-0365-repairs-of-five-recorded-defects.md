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
4. "`measurement.design.design_information` refuses zero readings while
   `calibration_information_gain` accepts them".
5. "The module docstring of `numerics/linalg/krylov.py` says "Experimental (added in
   0.28)" while its names carry the stable label".

No equation is added. The closed forms used for item 1 are classical and were
not read in a source; they are checked against mpmath at 50 digits.

## Decision

Each defect was reproduced by a test written before the change and run against
an unmodified copy of the source at the base commit `fc630761`.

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
   call these values. The gate is applied only when no shape is a variable:
   a `Dual` shape equal to one still raises `TypeError` in `cdf` and `sf`, as
   before, because the closed form would drop its derivative. The test also
   found that `Beta(1, 1e-20).quantile(p)` raised `ValueError: math domain
   error`, since the start value used `log1p(-center)` with `center = a / (a +
   b)` rounded to 1.0. When the center rounds to 0 or 1 and a shape is
   exactly one, the start is now `log(a) - log(b)`, the same logit, because the
   unit-shape tail is then repaired. When neither shape is one, the quantile
   still raises `ValueError`, now with a message that names the cause: the
   solver would bracket on the cancelling reflected tail and return a wrong
   point (a trial start gave `Beta(1000, 1e-20).quantile(1e-300)` near 1
   where the value is 0.528 and `Beta(2, 1e-20).quantile(1e-20)` near 1 where
   it is 0.841). Not repaired: tails with a tiny non-unit shape that cancel,
   for example `Beta(2, 1e-20).cdf(0.9)` and `Beta(1e-20, 2).sf(0.1)` (both
   return 0.0 where the value is 1.40259e-20); no recorded defect asks for
   them and no closed form exists there. The closed form applies to tail
   values below 1e-3; for a shape between about 1e-5 and 9e-4 a tail of 1e-3
   or more keeps the established route and its error of up to 2.5e-13
   (for example `Beta(9.5e-4, 1).sf(0.3)`).
2. **CUSUM run length on a coarse grid.** The Nystroem matrix `P` has negative
   entries on every grid (Lagrange weights), so a non-negativity check would
   refuse every grid (4 of 16 entries are negative on the recorded grid,
   13750 of 28224 on the default grid). The row sums are the probability of no
   signal and lie in [0.849, 1.00085] on the recorded grid, [0.395, 1.034] on
   (3, 3, 8) and [0.096, 1.0] on the default grid, so a bound on them would
   catch some failing grids but not the recorded one. What does fail is the
   solution of `(I - P) u = 1`: the exact `u` is at least one at every state,
   and on the recorded grid the minimum node value is -58.66. `_remaining` now raises
   `ValueError("the grid is too coarse ...")` when a node value is below
   `1 - 1e-6`. Nothing is clipped. The check is necessary, not sufficient:
   with `h = 12`, `phi = 0.3`, `n_z = 6` and `quad = 12`, 5 nodes in the
   statistic pass it with a run length of 321.6 and 14 nodes give 8602.4,
   while 20, 26 and 40 nodes give 9577.8, 9047.7 and 9257.8 (not monotone), so
   an accepted grid is not a converged one and the refinement sweep remains
   the evidence. The check sits in `_remaining`, shared with
   `monitor_steady_ar1`, so the steady-state delays, the limit designs, the
   estimated-lag studies and the limit corrections propagate it; the public
   `Raises:` sections now say so. The four existing monitor test files pass
   unchanged.
3. **`standardized_double_double` overflow.** The function documented that the
   remainder is 0 when the high part is not finite, but its branch tested only
   `|hi| < 0.7` and the finiteness of `two_sum`'s error; `two_product` of an
   infinite quotient then gave a NaN remainder. The finiteness of `hi` joins
   the first branch, so the pair is `(+-inf, 0.0)` with the sign of `x - mu`.
   Callers: `Normal.cdf/sf/log_cdf/log_sf` now return the limits (1, 0, 0, -inf
   and the mirror values) instead of NaN; `log_gaussian_density` changes from
   `(nan, nan, nan)` to `(-inf, inf, inf)` at `1e300` and to `(-inf, -inf,
   inf)` at `-1e300` for a scale of 1e-300 (the correct limits); and
   `_interval_mass._standardize`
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
5. **Krylov label.** `package_stability("uncertis.numerics.linalg.krylov")` is
   `"stable"` (the `numerics.linalg` package; the module has no entry in
   `MODULE_STABILITY`). The module docstring now says so. The sibling modules
   `numerics/linalg/operators.py` and `numerics/linalg/covariance_operators.py` carry the same
   "Experimental (added in 0.28)" text against the same stable label; they were
   not in the recorded row and are left for a separate text change.

## Consequences

- `Beta(a, 1).sf`, `Beta(1, b).cdf` and the functions built on them keep full
  digits for tail values below 1e-3; shapes of 0.1 and above return the same
  doubles as before.
- The refusal looks at the smallest node value of the solution, not at the
  returned number, so it is wider than "negative results". A call that
  returned a value of at least one on the base is refused when a node value
  is below one. On the default grids this happens for strong
  autocorrelation or large limits. A sweep of 24 calls (CUSUM `k = 0.5`,
  `h` in 2, 5, 12 and EWMA `lambda = 0.2`, `phi` in 0, 0.5, 0.9, 0.95)
  refuses 8; the other 16 are bit-identical. Reviewed examples on the
  default grids: `ewma_arl_ar1(0.2, 3.0, phi=0.9)` returned 44.757 (a finer
  grid gives 33.088); `cusum_arl_ar1(0.25, 2.0, phi=0.9)` returned 22.826
  (finer grids 25.5 to 28.2); `cusum_arl_ar1(0.5, 12.0, phi=0.9)` returned
  174.93 (finer grid 164.89); `cusum_arl_ar1(0.5, 12.0, phi=0.0)` returned
  -191164; `cusum_limit_for_arl_ar1(1.0, 100.0, phi=0.9)`, which gave a limit
  of 2.112, now raises. Where grids were refined, the base value was off by
  6 to 35 percent. The steady-state delays, limit designs, estimated-lag
  studies and limit corrections raise in the same cases.
- `Normal` with a scale so small that `(x - mu) / sigma` overflows returns the
  limiting probability instead of NaN.
- The behaviour of `design_information` is unchanged; the difference is
  documented.
- `Beta(1, 1e-20).quantile` returns a value instead of raising; a pair with
  a tiny shape and no unit shape still raises, with a clearer message.
- A `Dual` shape in `Beta.cdf` and `Beta.sf` still raises `TypeError`.

## Verification evidence

Run from the repository root with `src` and `tests` on the module path.

- `python -m pytest tests/test_recorded_defect_repairs.py -q -p no:cacheprovider`:
  27 passed, 308 subtests passed. The same file against the base source:
  96 failed counting subtests, 15 passed, 225 subtests passed; twelve tests fail
  there (the recorded and refinement cases, the EWMA, strong-autocorrelation,
  steady-state and limit-design refusals, the Beta recorded example, the logs
  and inverse, the unit-shape quantile, the overflow pair, the Normal limits and
  the two docstring checks). The ordinary-input pins and the behaviour pins of
  item 4 pass on both. Under Python 3.11.15 (`-m unittest`): 27 tests, OK
  (one skipped for the optional mpmath comparison).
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
  quantile, isf; 28519 values) differs in 163 entries: 149 shape-one tails,
  their logarithms and inverses, and 14 quantiles of `Beta(1, 1e-20)` that
  raised on the base. The 210 other quantiles that raised on the base still
  raise. The standardization pair, `Normal` and 96 monitor calls (20161
  values) differ in 6: the overflow point (NaN, now the limits) and one EWMA
  grid that returned -72078.36 on the base and is now refused.
- `tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py`: 14 passed. `tests/test_oracle_registry.py
  tests/test_release_evidence.py`: 94 passed. Related distribution, design
  and tail suites: 208 and 45 passed.
- `ruff check` and `mypy --strict` on the edited files: clean. `ruff format
  --check` flags `_continuous.py` at a line (502) that this change does not
  touch; it was left alone.
