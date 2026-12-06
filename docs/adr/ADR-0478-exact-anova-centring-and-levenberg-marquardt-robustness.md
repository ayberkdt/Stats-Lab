# ADR-0478: Exact ANOVA centring, trust-region Levenberg-Marquardt, QR covariance, entry planet constants and the one-point directional rule

- Status: Accepted
- Date: 2026-12-06

## Context

A check of the library against the certified values of the NIST Statistical
Reference Datasets ([REF-NIST-STRD-LLS] and the companion ANOVA and nonlinear
regression collections) found defects in four routines. A review of two
modules found two more.

1. **`stats.inference.one_way_anova` on SmLs09.** The data have 13 constant
   leading digits, values such as `1000000000000.4`. The routine returned
   3.91 correct digits for the sum of squares between groups, with no
   warning. It already centres the data on one observation. Exact rational
   arithmetic on the same binary64 inputs gives the same 3.91 / 4.26 digits;
   on the decimal data it gives 15. The loss is the rounding of
   values near `1e12` to binary64 before the call (an error of `2.4e-5` for
   `1000000000000.4`, at most `4.9e-5` over the set), not the algorithm. No float routine can recover these digits.
2. **`numerics.optimize.least_squares` (Levenberg-Marquardt).**
   - BoxBOD: a trial step made the user's residual raise `OverflowError`. The
     loop caught only `ValueError`, so the solve crashed.
   - MGH17: the same crash happened from the first starting values.
   - Eckerle4: the damping was scaled by the current `diag(J'J)`. Far from
     the data, the width and centre columns fade, their damping fades with
     them, and the iterates walked off to `b3 = 3.4e4` (`7.0e3` with
     `tol 1e-15` and 1000 steps), where the iteration limit stopped them.
   - ENSO: the solver reported convergence with 3.9 correct digits; the
     certified values ask for at least four.
   - Several solves found the minimum but reported `converged=False`
     ("damping exceeded"), because no step could lower the cost at rounding
     level.
3. **`numerics.optimize.central_jacobian`.** It uses the step
   `eps^(1/3) max(|x_i|, typ_i)` with `typ_i = 1` (Dennis-Schnabel; SciPy uses
   the same floor). On Hahn1 and Kirby2, whose smallest coefficients are
   near `1e-7` and `2e-5`, that step is many times the coefficient. Without
   an analytic Jacobian, `least_squares` reported convergence on Kirby2 from
   both starts with 2.6 correct digits, and on Hahn1 from the first start
   with none. The convergence tests used the same inaccurate Jacobian, so
   they could not see the error.
4. **`numerics.optimize.gauss_newton_covariance`.** It inverted `J'J`.
   Forming the Gram matrix squares the condition number.
   - At the certified Bennett5 solution, the standard errors it gave had 7.4
     correct digits. `R^-1 R^-T` from a QR factor of the same `J` gives 10.3
     to 10.5, depending on how the residuals are evaluated. On the other
     problems the two routes differ by less than the effect of evaluating the
     residuals.
   - Take a six-row Jacobian with columns `1`, `1 + k 1e-6` and `(k 1e-6)^2`
     (condition number `5.7e11`). Against an exact rational inverse, its
     covariance had a relative error of `8e-4`.
5. **`engineering.aerospace.entry_reconstruction`.** The equations of motion
   used Earth's `mu` and radius (imported from `ascent`), so the
   reconstruction could not be set up for another planet.
6. **`measurement.estimation.directional_cubature_transform`.** It accepted
   `line_points=1`. One Gauss-Hermite point is the node `u'z = 0`, which
   carries no variance along the direction `u`. The image covariance is then
   wrong even for the identity map: for `P = [[1, 0.5], [0.5, 2]]` and the
   gradient `(1, 0)` it returned `[[0, 0], [0, 1.75]]`, the part of `P` left
   after removing the variance along the direction.

## Decision

1. **ANOVA.** `one_way_anova` accepts `Decimal` observations alongside
   `Fraction`.
   - When any observation is exact, every observation is shifted by the
     first one in rational arithmetic, then converted to float.
   - Integers wider than `2^53` (Python or NumPy) stay exact on this path.
   - A non-finite `Decimal`, or one whose decimal exponent exceeds 340 in
     magnitude, is refused with `ValueError` before any arithmetic. Such a
     value would make a `Fraction` with an enormous numerator or denominator.
   - Only the centred values must fit binary64. Each nonzero difference from
     the first observation must lie in the normal binary64 range, so offset
     data such as `1.7e308 + k 1e150` are accepted, and a difference that
     would underflow or overflow is refused with `ValueError`.
   - Float input, lists of floats and numeric arrays take the previous path
     unchanged. The docstring states how many digits binary64 rounding leaves
     for offset decimal data.
2. **Levenberg-Marquardt.** `least_squares` becomes the trust-region form of
   [REF-MORE-1978], written from the paper's equations.
   - **Step.** Each iteration factors `J = QR` once. The step `p(lambda)`
     minimizes `||J p + r||^2 + lambda ||D p||^2`, where `D` is the running
     maximum of the column norms. The step is Gauss-Newton when it lies
     within `1.1 Delta`. Otherwise `lambda` solves `||D p(lambda)|| = Delta`
     to `0.1 Delta` by Moré's safeguarded Newton iteration, which re-factors
     only the `2n x n` matrix `[R; sqrt(lambda) D]`. When `J` is rank
     deficient, `lambda` is at least `sqrt(eps)`, so the step has no
     component along the null space and an unidentified parameter stays
     where it is.
   - **Radius.** The ratio of actual to predicted reduction of `||r||^2`
     accepts the step (at least `1e-4`) and updates `Delta`. `Delta` starts at
     `100 ||D x0||`, or at `100 ||D||` when `x0 = 0`, and is reduced to the
     scaled length of the first step if that is shorter.
   - **Stopping tests.**
     - The actual and predicted relative reductions are at most `tol`, or at
       rounding level. These do not stop the solve when the radius cut a step
       that the model predicted well (`rho >= 3/4` with `lambda > 0`). The
       radius grows next, and stopping there would end a solve that is still
       far from its minimum, as a zero start with large columns showed.
     - `Delta <= tol ||D x||`, or `Delta` at rounding level of `x`.
     - `r` is exactly orthogonal to every column of `J`. An earlier version
       stopped when the largest cosine was at most `tol`. One heavily
       weighted residual row makes that cosine small away from the minimum,
       so the test now asks for exact zero.
   - **Converged only at a minimum.** A stop counts as convergence only if
     the largest cosine between `r` and a Jacobian column at the final point
     is at most `10 sqrt(tol)`, or at most `10 nu / ||r||`.
     - At a minimum the cosine is bounded by the square root of the predicted
       Gauss-Newton reduction, which the stopping tests make small.
     - `nu` is the rounding noise of `r`, measured at the final point. Each
       coordinate moves by four units in the last place, up and down, and
       `nu` is the part of the change in `r` that `J` does not explain. This
       costs two residual evaluations and covers zero-residual problems and
       residuals that round coarsely, such as a model with a large common
       offset. A floor computed from the size of the model terms was tried
       first. It depended on where the model was centred.
     - A stop with a larger cosine is a stall and is reported as a failure.
       Without this check, the radius test let `y = a exp(b t)` started at
       `b = 20` "converge" at a cost of `1e36`.
   - **Unidentified parameters.** A parameter is reported, with
     `converged=False` and its index in the message, when two things hold:
     its column has fallen to `eps` times the largest norm it reached, and
     moving it by its own size changes `r` by less than `eps ||r||`. Each
     test alone misfires. The first misfires after a far start, where columns
     shrink by twenty orders on the way to a well-identified minimum. The
     second misfires for estimates near zero. BoxBOD's first start ends at
     `b2 ~ 111`, where the model is constant.
   - **Degenerate minima are failures.** At a minimum where a column vanishes,
     such as `y = a^2 t` fitted to data with a negative slope (the minimum is
     `a = 0`), the parameter is not identified to first order. There the
     column is small but above rounding level (`2.9e-9` of its largest norm
     in the test), so the first-order check fails rather than the test above.
     The solve reports `converged=False`, names the parameter whose column
     has fallen, and says that the point may be a degenerate minimum. This is
     conservative: a caller who expects such a minimum reads the message.
   - **Difference-Jacobian check.** Without `jacobian`, every test above uses
     the central-difference Jacobian `J(h)`, so its truncation error can move
     the point that they accept. A claimed convergence is therefore checked
     once more. The Jacobian at `h / 2` gives the Richardson Jacobian
     `J_R = (4 J(h/2) - J(h)) / 3`, whose leading `h^2` error cancels. The
     Gauss-Newton steps `p_h` and `p_R` from the two Jacobians differ by about
     the error that `J(h)` puts into the solution. If
     `||D_R (p_R - p_h)|| > sqrt(tol) ||D_R x||`, with `D_R` the column norms
     of `J_R`, the solve is reported as not converged, and the message says
     to pass `jacobian`, or `typical_scale` for small parameters. On the NIST
     problems the estimate tracked the actual worst-parameter error within
     a factor of about two (`1.1e-3` against `2.8e-3` on Kirby2, `5.1e-7`
     against `5.5e-7` on Misra1c), with one pessimistic case: `3.0e-7`
     against `2.5e-8` on Misra1d from the second start. The check
     costs one more difference Jacobian. It is skipped when either Jacobian
     is rank deficient. An earlier form compared the largest cosine with the
     Richardson Jacobian. It missed the Kirby2-shaped regression test: in an
     ill-conditioned problem a parameter error of `1e-3` leaves the cosine
     small.
   - **Domain errors.** A trial point whose residual raises `ValueError` or
     `ArithmeticError` is a rejected step.
   - **`tolerance`** must lie in `(0, 1)`.
   - **Finite differences.** A new keyword `typical_scale` is passed to
     `central_jacobian`. Its default stays one. An intermediate version used
     `|x0|` as the typical scale. Review showed that this fails when the start
     is many times the solution, so the scale is now the caller's statement.
   - **Unchanged.** A start exactly at a stationary point that is not a
     minimum, where `J'r = 0`, is still accepted, as before. The first-order
     check cannot tell it from a minimum.
3. **Covariance.** `gauss_newton_covariance` forms `R^-1 R^-T` from the
   Householder factor of `J` and multiplies by `s^2`. The estimand is
   unchanged.
   - A diagonal entry of `R` at most `10 n eps` times its column norm is a
     rank-deficient `J`, and is refused with `ValueError` naming the column.
     The test compares each column with itself, so a column that is only
     small is not refused.
   - Also refused with `ValueError`, each with its own reason: fewer
     residuals than parameters, a non-finite `J`, and a parameter variance
     outside the normal binary64 range. The previous route refused all three
     as "matrix must be positive definite", which hid the reason.
   - The previous Cholesky route on `J'J` refused the Jacobian of the context
     once the step fell to `1e-8` (condition number `5.7e15`), although its
     columns are independent. At step `1e-6` the new route has a relative
     error of `2.4e-10` against the exact inverse.
4. **`central_jacobian`** keeps its default. The pure relative step
   `eps^(1/3) |x_i|` fails in the other direction, on coordinates near zero
   whose natural scale is one. The docstring states the failure mode and the
   remedy.
5. **Entry reconstruction.** `EntryReconstructionSetup` gains `planet_radius`
   and `gravitational_parameter`, defaulting to Earth's values. Both are
   validated as positive. The truth, the filter and the batch propagation all
   use them. The model stays planar and non-rotating, as documented.
6. **Directional cubature.** `directional_cubature_transform` refuses
   `line_points=1` with `ValueError`. With two or more points the rule
   integrates every polynomial of total degree two, so a linear map gets
   `A m`, `A P A'` and `P A'` exactly. The line rule itself still allows one
   point, for expectations.

## Consequences

The nonlinear figures come from all 27 NIST StRD nonlinear problems, two
starts each (54 solves):
- models typed from the files' model lines;
- analytic Jacobians from symbolic differentiation;
- correct digits as the smallest log relative error against the certified
  parameters, with four as the acceptance level.

| Settings | Code | Correct | Declared failure | Silent failure | Crash |
|---|---|---|---|---|---|
| Defaults (`tol 1e-10`, `max_iterations=200`) | before | 46 | 5 | 1 (ENSO) | 2 |
| Defaults | after | 48 | 6 | 0 | 0 |
| `tol 1e-15`, `max_iterations=1000` | before | 34 | 18 | 0 | 2 |
| `tol 1e-15`, `max_iterations=1000` | after | 53 | 1 (BoxBOD start 1) | 0 | 0 |

Before, `max_iterations` bounded accepted steps and rejected trials were not
counted. After, it bounds all trial steps. The budgets of the two rows are
therefore not equal.

- **Iteration limit.** With the defaults, five of the six declared failures
  stop at the 200-trial limit: MGH09, MGH10 and MGH17 from the first start,
  Bennett5 from both. All five are solved with `tol 1e-15` and 1000 trials.
  Because rejected trials now count, the same `max_iterations` achieves less
  than before on some problems.
- **MGH09 start 1.** This was solved before (4.8 digits) and is now a
  declared failure at the default limit.
- **ENSO.** At the default tolerance ENSO reaches 4.1 digits; with
  `tol 1e-15` it reaches 6.6.
- **Digits per solve.** On the solves correct in both runs, the change per
  solve ranged from -1.7 to +3.2 digits with the defaults, and from -3.3 to
  +0.6 with `tol 1e-15`, because the stopping point within the tolerance
  moved. The median over the correct solves went from 7.3 to 8.0 digits with
  the defaults.
- **Finite differences.** The same 54 solves without `jacobian`:

  | Settings | Scale | Code | Correct | Declared failure | Silent failure | Crash |
  |---|---|---|---|---|---|---|
  | Defaults | default | before | 42 | 6 | 4 | 2 |
  | Defaults | default | after | 44 | 10 | 0 | 0 |
  | Defaults | `typical_scale=\|x0\|` | after | 48 | 6 | 0 | 0 |
  | `tol 1e-15`, `max_iterations=1000` | default | before | 30 | 20 | 2 | 2 |
  | `tol 1e-15`, `max_iterations=1000` | default | after | 41 | 13 | 0 | 0 |
  | `tol 1e-15`, `max_iterations=1000` | `typical_scale=\|x0\|` | after | 51 | 3 | 0 | 0 |

  - Before, the silent failures were Kirby2 (both starts, 2.6 digits),
    Hahn1 start 1 and ENSO start 1. The previous code has no `typical_scale`.
  - After, the difference-Jacobian check declares Kirby2 from both starts
    at the defaults. With `tol 1e-15`, Kirby2 start 1 is declared by the
    first-order check and start 2 by this one.
  - With `tol 1e-15` and the default scale the check also declares Misra1a
    to Misra1d, which reach 6.3 to 7.6 digits. Seven of these eight solves
    fall short of `sqrt(tol)`. Misra1d start 2 (7.6 digits, error `2.5e-8`)
    does not, and there the check is a false alarm. With `typical_scale`
    it declares MGH09 and MGH17 start 1 (6.7 and 7.2 digits). Without the check, these solves would count as correct,
    and Kirby2 would stay silent.
  - With `typical_scale=|x0|`, Hahn1 and Kirby2 are solved from both
    starts.
- **Standard errors.** With `tol 1e-15`, the library's standard errors agree
  with an independent QR computation (NumPy) to 0.1 digit on all 53 correct
  solves. All reach at least 6.4 digits except Lanczos1 (about 3). Lanczos1
  is a zero-residual problem: its residuals are near `8e-14`, while
  evaluating the model in binary64 costs about `5e-16`. That leaves about
  three digits in `s` for any floating-point evaluation of the model. Above
  about nine digits, the evaluation of the residuals, not the factorization,
  sets the digits of a standard error.
- **SmLs09.** Given as `Decimal`, it reaches 15 digits for the two sums of
  squares and `F`. Float input still gives 3.91 digits, the limit of binary64
  input.

Interface changes:
- Callers who relied on `converged=True` at a plateau, a stall or a
  degenerate minimum now see `False`, with the reason in the message.
- A residual that overflows at a trial point now gives a rejected step, not a
  crash.
- `tolerance` outside `(0, 1)` now raises `ValueError`.
- `least_squares` gains the keyword `typical_scale`.
- `LeastSquaresResult.iterations` counts trial steps, accepted or rejected,
  which is what `max_iterations` bounds. Before, it counted accepted steps.
- A claimed convergence costs two extra residual evaluations when the
  cosine exceeds `10 sqrt(tol)`, and, without `jacobian`, one more
  difference Jacobian.
- Without `jacobian`, a solve whose difference Jacobian moves the solution by
  more than `sqrt(tol)` (scaled) is reported as not converged.
- `gauss_newton_covariance` refuses a numerically rank-deficient `J`, with a
  message naming the column, and the degenerate inputs listed above. A badly
  scaled `J` with independent columns, which the Cholesky route refused, now
  gets a finite covariance. It is large for the small columns.
- `one_way_anova` accepts `Decimal` input and refuses exact input whose
  centred values leave the normal binary64 range.
- `line_points=1` in `directional_cubature_transform` (and in
  `orbit_uncertainty`, which forwards it) now raises `ValueError`.

Regression tests:
- `tests/test_numerical_regressions_round3.py` holds them, with
  `tests/test_measurement_directional_cubature.py` and
  `tests/test_aerospace_orbit_uncertainty.py` for the last item.
- The first file has 26 tests. On the previous code 22 of them fail,
  counting failures inside subtests.
- The four that pass there are two pins of intended behaviour (float ANOVA
  input stays exact for the rounded data; `central_jacobian` keeps its
  default step) and two guards against mistakes of intermediate versions
  (estimates near zero taken for plateaus; a zero start with large columns
  stopped early).

The findings, the full certified-reference tables and the open remainders
(a runtime diagnostic for float ANOVA input, an adaptive finite-difference
step, the default trial budget) are tracked in
`docs/research/numerical-assurance-progress.md`.

## Addendum: reproducible reference check

`tools/nist_strd_check.py` repeats the certified-reference check on a
directory of NIST data files that the user supplies. The files are public
and stay outside the repository. The tool:
- runs the 11 linear, 27 nonlinear (both starts), 11 ANOVA (float and
  `Decimal`) and 9 univariate sets;
- uses symbolic Jacobians when `sympy` is installed, otherwise the solver's
  central differences, and reports which;
- gives each case a status, `PASS`, `FAIL` with its kind (`declared`,
  `silent`, `accuracy`, `crash`) or `NOT_RUN`, with acceptance at 6 digits
  (4 for nonlinear);
- exits with 1 on a silent nonlinear failure or a crash.

On the development machine it reproduced the tables above in 11 seconds.
`tests/test_nist_strd_check.py` exercises it on synthetic files whose
certified values are exact.

## Addendum: run-time diagnostic for float ANOVA input

Float input still gets the results of the exact arithmetic on its binary64
values, and no float routine can recover digits lost when decimal data were
rounded. The loss is now reported. `one_way_anova` bounds, to first order,
the relative change of `SS_B` and `SS_W` when every observation moves by up
to half a unit in its last place ([EQ-INF-ANOVA-002]). An integer of
magnitude at most `2^53` counts as exact. Above `1e-6`, fewer than six digits
are guaranteed, and the routine emits `InputRoundingWarning` (a new
`UserWarning` exported from `uncertis.stats.inference`). The message gives
the bound, the guaranteed digits and the remedy (`Decimal` or `Fraction`
input). Results are unchanged.

- **NIST sets.** It fires on SmLs07, SmLs08 and SmLs09 as floats, and on no
  other set and no `Decimal` input. The stated digits (2.6) were 1.3 to 1.4
  below those kept (3.9 to 4.0, the smaller sum of squares); on the other
  sets the bound was 1.1 to 1.7 digits below.
- **Exact dyadic data.** Values such as `1e9 + k / 1024` are exact, but a
  float cannot say so, and they warn. The message is conditional ("data
  rounded from decimal values may keep only ...").
- **Cost.** A quick Cauchy-Schwarz bound, `2 u max|x| sqrt(N / SS)`, decides
  first. The per-value pass runs only when it exceeds the level. For `1e6`
  values, the time stayed within measurement noise.

## Addendum: default trial budget and the message at the limit

The main record left one regression: `max_iterations` now bounds trial
steps, and at the unchanged default of 200 that is a smaller budget than 200
accepted steps were. MGH09 from its first start passed before and failed
after.

**Decision.** The default becomes 1000 trials. At the limit the message is
`iteration limit reached after N trial steps; the largest cosine between r
and a Jacobian column is C, and a minimum needs at most 10 sqrt(tolerance)`.
The cosine tells a run that is close to a minimum from one that is far.

**Evidence.** Residual plus Jacobian evaluations over the 54 NIST nonlinear
solves, analytic Jacobians, `tol 1e-10`:

| Code | Limit | Solved | Total | Largest |
|---|---|---|---|---|
| before | 200 accepted steps | 46 | 8,288 | 602 |
| before | 1000 accepted steps | 49 | 15,404 | 3,002 |
| after | 200 trials | 48 | 3,745 | 396 |
| after | 1000 trials | 53 | 6,132 | 1,507 |

- With 1000 trials the solver uses fewer evaluations in total than the
  previous one did at its default, and solves seven more problems.
- MGH09 start 1 needs 510 trials (902 evaluations, against 509 before and
  740 for MINPACK through SciPy 1.14.1). MGH17 start 1 needs 494, MGH10
  start 1 279, and Bennett5 759 and 205. The value 1000 is the limit of the
  second protocol of this record, fixed before these runs.
- The remaining failure, BoxBOD start 1, stops after three trials as a
  plateau.

**Cost.** A solve that cannot converge and does not stall now runs up to
1000 trials. Callers who need the old bound pass `max_iterations`.

**Not changed.** The library's wrappers that pass `max_iterations=200` of
their own keep it. Since ADR-0478 that is 200 trials, not 200 accepted
steps; their tests pass unchanged.

**Tool.** `tools/nist_strd_check.py` now takes its solver settings from the
library's defaults and reports a float ANOVA case that warned as
`declared`. `--start-scale` passes the starting values as `typical_scale`.

