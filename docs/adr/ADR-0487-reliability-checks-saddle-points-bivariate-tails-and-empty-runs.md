# ADR-0487: Reliability checks: saddle points of FORM, bivariate normal tails and sampling runs with no failure

- Status: Accepted
- Date: 2026-12-07

## Context

Three results of `uncertis.engineering.reliability` were wrong or
misleading while the routines reported success. Each was reproduced on the
previous code before any change. Severity follows ADR-0481: P1 is a wrong
result reported as valid, P2 a loss of accuracy or a failure that is
reported.

1. **`form_hlrf` converging at a saddle point of the distance (P1).** The
   limit state `G(u) = 5 - u1 - 0.3 u2^2` with the default start (the
   origin) returned `converged=True`, `beta = 4.99999999930111` and
   `probability = 2.8665e-7`. The point `(5, 0)` is stationary for the
   distance to the origin on `G = 0`, so the two convergence tests (the
   residual `|G|` and the alignment of the gradient with the point) pass,
   but it is a saddle: the nearest points of the surface are at distance
   `3.726779962504098` (`u2 = +-3.33`), and the failure probability computed
   with mpmath is `2.20949e-4`, about 770 times the reported value. A start at
   `(0, 0.5)` reaches the nearest point.
2. **`bivariate_normal_cdf` and `series_system_bounds` in the far tail
   (P1).** The Gauss-Legendre scheme has an absolute error of about `1e-15`,
   and for `|rho| >= 0.925` it drops terms by an absolute cutoff, so the
   relative error is unbounded where the value is small.
   `bivariate_normal_cdf(-15, -15, 0.99)` returned `3.670966199312859e-51`
   (the value of `Phi(-15)`) where the correct value is `1.0481445e-51`, a
   relative error of 2.5. For two components with `beta = 15` and
   correlation 0.99, `series_system_bounds` returned lower and upper
   Ditlevsen bounds both equal to `3.670966e-51` while the exact union
   probability is `6.293788e-51`; at `beta = 30` the bounds were
   `4.906714e-198` against `9.650257e-198`. Of the 12 pairs `beta` in {3, 8,
   15, 30} and `rho` in {0.5, 0.9, 0.99} the bounds missed the union in
   these two. On a grid of the 28 limit pairs `h <= k` from {-38, -30, -15,
   -8, -3, 0, 2} and the 9 correlations {-0.99, -0.5, 0, 0.5, 0.9, 0.925,
   0.95, 0.99, 0.999999}, 169 cells have a true value above `1e-300`. In 41
   of them the old relative error exceeded `1e-10`. The function returned
   `0.0` in 4 cells where the value is positive (`6.47e-69` at `(-15, 0,
   -0.5)`), and `5.31e-103` at `(-15, -15, -0.5)` where the value is
   `7.51e-200`, a relative error of `7.07e96`.
3. **Sampling estimators with no observed failure (P2).**
   `design_point_importance_sampling` with a centre far from the failure
   domain and no failing sample (1000 samples, centre at the origin,
   `beta = 6`) returned probability 0, standard error 0, the interval
   `[0, 0]` with the method text "degenerate Monte Carlo mean" and an
   effective sample size of 1000. `line_sampling` along a direction that
   points away from the failure domain returned probability 0, standard
   error 0 and a coefficient of variation of infinity, with every distance
   infinite. A zero standard error states a certainty that the sample does
   not contain.
4. **An overflow in the first form of the repaired tail evaluation (P2).**
   The recomputation described in Decision 2 first located the maximum of
   its integrand by a ternary search that stops a rounding step inside the
   interval. When the maximum lies at the lower end of the interval (a
   correlation close to -1) that point can lie thousands of logarithmic
   units below the value at the end, and the exponential used to scale the
   integrand overflowed: `bivariate_normal_cdf(-2.9999999998823075,
   -2.9999999999750715, -0.9999999999999999)` raised `OverflowError`. A
   dependent test (`test_design_points_stage_finds_all_branches` of the
   study workflow) showed it. The tree before this change returns `0.0` for
   this call, which is correct to the double range, because the true value
   is below `exp(-8e16)`.

## Decision

1. **`form_hlrf(check_minimum=True)` tests the converged point for a
   negative second-order term.** The HL-RF fixed point satisfies the first
   order conditions of `min |u|` subject to `G(u) = 0`, which hold at
   minima, saddle points and maxima alike. With `alpha = -grad G / |grad G|`
   and the signed index `beta = alpha . u`, let `t_1 .. t_(n-1)` be an
   orthonormal basis of the tangent space (the first `n - 1` rows of the
   rotation whose last row is `alpha`, the construction of `sorm`). With
   `h = 1e-3 max(1, |u|)` the second differences and normal curvatures are

   `d_k = (G(u + h t_k) - 2 G(u) + G(u - h t_k)) / h^2`,
   `kappa_k = d_k / |grad G|`,

   with the sign convention of `sorm` and `principal_curvatures` (positive
   `kappa` bends the surface away from the origin). The Lagrangian of the
   distance has the second-order form `(1 + beta kappa_k)` along `t_k`, so
   `1 + beta kappa_k <= 0` for some `k` means the point is not a local
   minimum of the distance. The result then has `converged=False`,
   `minimum_check="refuted"` and the message "stationary point is not a
   local minimum of the distance (1 + beta*kappa <= 0 along a tangent
   direction)". The new field `FORMResult.minimum_check` has three values:
   `"not_checked"` (the check was disabled or the iteration did not
   converge), `"not_refuted"` and `"refuted"`. Only diagonal entries of the
   second-order form are examined, so `"not_refuted"` proves neither a
   local nor the global minimum, and the docstring says so. The check costs
   `2 (n - 1)` evaluations of the limit state, which are counted in
   `evaluations`; it runs only after convergence.
2. **The upper tail of the bivariate normal law is recomputed from a sum of
   positive terms when the scheme value is small.** `bivariate_normal_cdf`
   keeps the Drezner-Wesolowsky/Genz scheme (now a private function with
   the same body). If `rho` is 0, `|rho| >= 1`, or the scheme value is
   finite and at least `1e-4`, that value is returned unchanged. Otherwise
   the tail is computed from the one-dimensional integral

   `P(X > h, Y > k) = int_h^inf phi(x) Q((k - rho x) / s) dx`,
   `s = sqrt(1 - rho^2)`,

   with `Q` the standard normal upper tail, evaluated in logarithms: by
   `log(erfc(t / sqrt 2) / 2)` for an argument `t` below 8 and by
   `log_standard_normal_sf` above. The integrand is positive and its logarithm is
   concave, so no cancellation limits the relative accuracy. The maximiser
   is found by a ternary search; the integral is taken over the part of
   `[h, inf)` where the integrand exceeds its maximum by the factor
   `exp(-60)`, with the maximum factored out so that results down to the
   smallest double stay representable. The interval is cut at
   `k/rho +- s 2^i` (`i = 0 .. 39`), where the factor `Q` changes over a
   width of order `s`, and each piece is integrated by 20-point
   Gauss-Legendre rules with bisection until the whole and the halves agree
   to `1e-14` of the running sum (depth at most 48; a failure to reach it is
   a `ValueError` that names `h`, `k` and `rho`). A piece that is split
   hands its two half estimates down, so no interval is evaluated twice.
   A keyword `relative_tail` (default `True`) selects this recomputation;
   `relative_tail=False` returns the scheme value in every case. The
   callers that add and subtract these values, where a relative error
   below the absolute error of the other terms gains nothing, pass
   `False`: the two-sided and non-normal conformity risks and the
   multi-parameter decision. Their results are those of the scheme, as
   before this record.
3. **The tail evaluation takes the value at the lower end of the interval
   when it is the larger one,** and returns `0.0` when the logarithm of the
   largest integrand value is below `log(5e-324) - 11`, since the integral
   is then below the smallest double (the interval is shorter than `4e4`).
   This removes the overflow of item 4.
4. **Estimators that observe no failure say so.** A new warning class
   `NoFailureObservedWarning(UserWarning)` is defined in
   `uncertis.engineering.reliability.adaptive` and exported from the
   package. `line_sampling` (same module) issues it when no line has a
   positive probability, and `design_point_importance_sampling` (module
   `simulation`) issues it when no sample fails. In both cases the
   probability stays 0, the standard error is `nan`, and for importance
   sampling the interval is `(0, 1)` at the requested confidence with the
   method text "no failure observed: the sample gives no information on the
   probability". The estimate is then an instance of a private subtype of
   `MonteCarloEstimate` that does not require a finite standard error. Runs
   with at least one failure take the previous code path and return the
   previous values.

## Consequences

- New keyword `form_hlrf(check_minimum=True)` and appended field
  `FORMResult.minimum_check` (default `"not_checked"`). Every default call
  of `form_hlrf` that converges costs `2 (n - 1)` more evaluations (2 more
  for two variables; measured: 55 became 57 and 10 became 12).
  `check_minimum=False` restores the previous behaviour exactly.
- A converged point that fails the check is now `converged=False`. The
  result still holds the stationary point, its `beta` and its
  `probability` (here `2.8665e-7`); a caller must read `converged` or
  `minimum_check` before using them. Callers inside the package that call
  `form_hlrf` with defaults (the aerospace reliability models, system
  and design-optimization routines, the study workflow) now meet this
  refusal; they were not individually re-checked for how they read
  `converged`.
- `bivariate_normal_cdf` and everything built on it (`series_system_bounds`)
  change where the scheme value is below `1e-4`: the result now has a
  relative error of at most `1.47e-13` against mpmath on the 169-cell grid
  of Context 2, where the old one had an absolute error. Values at or
  above `1e-4` are unchanged. The tail path is much slower than the scheme:
  `5.3e-4` s per call against `8.6e-6` s at `(-15, -15, 0.99)`, and
  `7.8e-4` s against `1.7e-5` s at `(-8, -8, 0.5)` (the fastest of three
  rounds of 20 calls); at `(0, 0, 0.5)`, where the scheme value is above
  `1e-4`, the times are of the same order (`7.4e-6` s and `1.2e-5` s). A
  grid of 4900 calls with limits in `[-6, 6]`, 2001 of them below `1e-4`,
  takes `1.19` s against `0.12` s. The first form of the tail path took
  `9.26` s on that grid; handing the half estimates down, starting the
  cuts at `s` and the `erfc` form below 8 brought it to this. On 936
  further cases with limits up to 30 and correlations up to `0.999999`
  the mean number of integrand evaluations per tail call fell from 1108
  to 513 with the same errors: at most `1.2e-13` relative for results in
  the normal range, and `2.2e-6`, `1.1e-9` and `1.1e-9` for the three
  results that are subnormal (`7.4e-319`, `9.0e-316`, `7.3e-316`), which
  have fewer than 53 bits.
- A value below the smallest double is returned as `0.0`, without a
  warning. `bivariate_normal_cdf` can raise `ValueError` if the adaptive
  integration does not reach its tolerance; no argument tried reached that
  limit.
- `line_sampling` and `design_point_importance_sampling` with no observed
  failure now return `standard_error = nan`, and importance sampling the
  interval `(0, 1)`, where they returned 0 and `[0, 0]`. Code that compares
  the standard error with a number or a coefficient of variation computed
  from it sees `nan`. The warning class is defined in
  `uncertis.engineering.reliability.adaptive` and exported from
  `uncertis.engineering.reliability`.
- The docstring of `bivariate_normal_cdf` describes both paths, their
  cost and the keyword.
- Not changed: `line_sampling` still reports `standard_error = 0.0` when every
  line has a failure at the same distance (for example a linear limit
  state); that is a result of the sample, not an absence of failures. The
  second-order test cannot show that a refuted-free point is the global
  minimum of the distance, and it has no tolerance at `1 + beta kappa = 0`.
  The check uses the limit state in standard-normal space with a fixed
  step; a limit state that is not smooth at that scale can pass or fail it
  by the step alone. `subset_simulation` and the other estimators were not
  changed; its default coefficient of variation is still not calibrated.

## Verification

References are mpmath at 30 to 50 digits (the integral of the conditional
law above, and the quadrature of `Phi(5 - 0.3 x^2)` for the saddle case).
The reliability test module is skipped when mpmath is not installed. The
"before" column is the tree before this change.

| Check | Before | After |
|---|---|---|
| `G = 5 - u1 - 0.3 u2^2` from the origin | `converged=True`, `beta = 4.99999999930111`, `probability = 2.8665e-7`, 10 evaluations | `converged=False`, `minimum_check="refuted"`, 12 evaluations |
| Same, start `(0, 0.5)` | `converged=True`, `beta = 3.726779962504098`, 55 evaluations | same `beta`, `"not_refuted"`, 57 evaluations |
| `G = 5 - u1 + 0.3 u2^2` from the origin | `converged=True`, `beta = 4.99999999930111`, 10 evaluations | same, `"not_refuted"`, 12 evaluations |
| Exact failure probability of the saddle case | `2.20949e-4` | unchanged (reference) |
| `bivariate_normal_cdf(-15, -15, 0.99)`, reference `1.0481445e-51` | `3.670966199312859e-51`, relative error 2.5 | `1.0481444872164754e-51`, relative error `2.5e-16` |
| `series_system_bounds`, `beta = 15`, `rho = 0.99`, exact union `6.293788e-51` | lower = upper = `3.670966e-51` | lower = upper = `6.293788e-51` |
| Same, `beta = 30`, exact union `9.650257e-198` | `4.906714e-198` | `9.650257e-198` |
| Ditlevsen bounds bracket the exact union, 12 pairs | 10 of 12 | 12 of 12 |
| Relative error on the 169-cell grid of Context 2 | 41 cells above `1e-10`, worst `7.07e+96` | 0 cells above `1e-10`, worst `1.47e-13` at `(-30, -15, 0)` |
| `bivariate_normal_cdf(-1, -0.5, -0.95)` and `(-2.5, 2.4, -0.9999)`, relative error | `5.72e-15`, `7.69e-14` | `1.68e-15`, `3.27e-15` |
| `bivariate_normal_cdf(-2.9999999998823075, -2.9999999999750715, -0.9999999999999999)` | `0.0` | `0.0` (the first form of the tail evaluation raised `OverflowError`; not re-run) |
| `design_point_importance_sampling`, no failure | `se = 0.0`, interval `[0, 0]`, no warning | `se = nan`, interval `(0, 1)`, `NoFailureObservedWarning` |
| `line_sampling`, direction away from failure | `se = 0.0`, no warning | `se = nan`, `NoFailureObservedWarning` |
| Runs with failures (importance sampling 500 samples, line sampling 50 and 40 lines) | probability `9.998587928617627e-10`, `9.865876420282626e-10`, `2.1893154745127506e-07` | identical, no warning |
| `tests/test_assurance_reliability_checks.py` | collection error (the new warning class does not exist); with that import stubbed: 19 failed (10 tests, 9 subtests), 6 passed | 17 passed, 147 subtests |
| `bivariate_normal_cdf(-15, -15, 0.99, relative_tail=False)` | no such keyword | `3.670966199312859e-51`, the scheme value |
| Grid of 4900 calls, limits in `[-6, 6]` | `0.12` s | `1.19` s |
| `test_design_points_stage_finds_all_branches` (`tests/test_uq_study_extensions.py`) | not run on this tree | 1 passed |

## References

- [REF-HASOFER-LIND-1974] and [REF-RACKWITZ-FIESSLER-1978] for the
  HL-RF iteration whose fixed points are the stationary points of the
  distance; [EQ-REL-HLRF-001] and [EQ-REL-FORM-002].
- [REF-BREITUNG-1984] and [REF-DERKIUREGHIAN-2005] for the curvature
  convention of the second-order test; [EQ-REL-SORM-001].
- [REF-GENZ-2004] and [REF-DREZNER-WESOLOWSKY-1990] for the quadrature
  scheme that is kept above `1e-4`; [EQ-REL-BVN-001] and [EQ-REL-BVN-002].
- [REF-MELCHERS-BECK-2018, Chapters 5 and 6] for system bounds and for
  sampling estimators of a failure probability; [EQ-REL-SYS-003],
  [EQ-REL-ISDP-001], [EQ-REL-LINE-001] and [EQ-MC-SE-001].
- ADR-0481 for the severity scale.
