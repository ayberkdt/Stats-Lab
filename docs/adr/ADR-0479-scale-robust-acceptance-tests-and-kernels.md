# ADR-0479: Scale-robust acceptance tests and kernels from the core numerical audit

- Status: Accepted
- Date: 2026-12-06

## Context

An audit of the core numerical routines probed each one with inputs whose
scale differs from one: very large or very small data, rows or variables of
mixed size, objectives with no minimum. Each finding below was reproduced
before any change, and each has a test that fails on the previous code.
The severity scale is that of the assurance programme: P0 is a wrong answer
reported as success, P1 a wrong answer or a false refusal in ordinary use,
P2 a loss of accuracy, P3 a malformed-input or documentation matter.

1. **`numerics.optimize.solve_convex_qp` (P0).** Minimising `x^2/2 + q x`
   subject to `x <= 1` returned `converged` with `x = 0` for `q = -2e9` and
   `q = -2e12`; the solution is `x = 1`. The band that decides which rows
   contain the start used the reference length of the problem, which
   contains `||q|| / ||H||`, so a large linear term put the start on a row
   it was not on. The acceptance test then divided every residual by a
   norm of the whole problem, which hid the error.
2. **Mixed scales in the same solver (P0).** On separable box problems
   `min sum h_i x_i^2 / 2 + q_i x_i`, `x_i <= u_i` with `|q|` spanning nine
   decades, 26 of 400 seeded problems were reported `converged` with a
   component wrong by more than `1e-6` relative; with thirteen decades,
   145 of 400. Two examples: a bound `x_3 <= -16.9` violated by 15.7 beside
   a variable of `-1.7e12`, and a variable left exactly one unit from its
   bound beside `q_1 = -1.3e10`.
3. **`numerics.linalg.solve_saddle_point_minres` (P1).** With a constraint
   row of size `1e12` the solve reported `converged` with a relative
   stationarity residual of 2.39 and `x` wrong by 97 %. The stacked
   residual norm is dominated by the large block.
4. **`numerics.optimize.minimize_bfgs` and `minimize_nelder_mead` (P1).**
   On `f(x) = x`, which has no minimum, BFGS returned `converged=True` at
   `x = -5.8e17` (relative step test met) and Nelder-Mead at `-1.8e308`.
5. **`numerics.linalg.cholesky_semidefinite` and `symmetrize` (P1).** The
   floors were `tolerance * max(1, largest entry)`. For a matrix of size
   `1e-26` the off-diagonal entry of the factor was dropped, and
   `DenseMatrixCovariance([[1e-12, 0], [0, -1e-12]])` was accepted as a
   covariance.
6. **`core._scalar.log_beta` (P1).** `lgamma(a) + lgamma(b) - lgamma(a + b)`
   cancels for a large argument: `log_beta(1e15, 1)` gave `-32.0` (exact
   `-34.5388`), `log_beta(1e300, 1)` gave `0.0`.
7. **Descriptive statistics (P1).** `variance([0.1, 0.1, 0.1,
   0.10000000000000002])` gave `4.81e-35` (exact `3.61e-35`), and
   `variance` of `1e15 + i` gave `8.265625` (exact `8.25`): the rounded
   mean was subtracted. `standard_deviation` of data of size `1e-170`
   returned `0.0` and raised `OverflowError` at `1e160`. `median([-1e308,
   1e308])` returned `inf`. `WeightedRunningMoments` gave a reliability
   variance of `1.84` at weight scale `1e-170` (the value at scale one is
   `3.2857`) and raised at `1e160`.
8. **`inverse.forward.non_gaussian_laws` (P1).** Its private
   `log(exp(a) - exp(b))` raised `ValueError` for nearly equal arguments and
   lost eight digits for `(0, -1e-10)`.
9. **Singular value decomposition (P2).** Squared column norms underflow
   below about `1e-154` and overflow above `1e154`: at scale `1e-170` both
   singular values were zero.
10. **Automatic differentiation (P2).** The derivative of `tanh` was
    `1 - tanh(x)^2`: eight correct digits at `x = 10`, four at `15`, none
    at `20`. The gradient of `atan2` formed `x^2 + y^2` and failed below
    `1e-154`.
11. **`numerics.residual_implicit_tangent` and `_adjoint` (P2).** The
    convergence gate compared `|F_u^-1 F|_inf` with `|u|_inf`. A state
    `(3e-10, 1)` whose first root is `1e-10` was certified, with a tangent
    of `1.67e-11` where `5e-11` is correct.
12. **Shape of arguments (P3).** `solve_lower` returned a truncated
    solution for a short right-hand side; `cholesky` and `symmetric_eigen`
    factorised the leading block of a 2 x 3 argument.

## Decision

1. **Convex QP start band.** The band uses `max(|b_in|, |b_eq|, |x_0|)`,
   without the minimiser length.
2. **Convex QP acceptance, row by row.** The scaled stationarity, equality
   and inequality residuals are the largest row value of
   `max(0, |r_i| - floor) / t_i`, where `t_i` is the size of the terms of
   row `i` (`sum_j |H_ij x_j|`, `|q_i|`, the multiplier terms; for a
   constraint row `sum_j |a_ij x_j|` and `|b_i|`) and the floor is eight
   ulps of the largest scale of the problem. Complementarity is compared
   with `nu_i` times the row terms. A row of small numbers is therefore not
   judged against a large one (the componentwise residual of
   [REF-HIGHAM-2002, Chapter 7]). What is not resolved is an error of a component
   below about `8 eps max(||x||, ||q|| / ||H||)`; it is stated in the class
   documentation. The floor is needed: without it eleven tests of the SQP
   method and one of the QP fail on problems whose solution is exact to
   rounding.
3. **Saddle-point blocks.** `converged` also needs the stationarity block
   within tolerance of `max(||f||, ||(H + delta I) x||, ||A'y||)` and the
   feasibility block within tolerance of `max(||g||, ||A x||, gamma ||y||)`.
   A failing block gives `stagnation` with stop reason
   `stationarity_residual` or `feasibility_residual`. No row scaling is
   applied: the rows of a matrix-free `A` are not available. A badly scaled
   system is therefore declared, not solved.
4. **Unbounded objectives.** BFGS accepts the relative-step stop only if
   the relative gradient `max_i |g_i| max(|x_i|, typ_i) / max(|f|, 1)` is at
   most `eps^(1/3)` [REF-DENNIS-SCHNABEL-1996, Section 7.2]. Nelder-Mead
   stops with `converged=False` when a vertex is non-finite or the best
   vertex exceeds `max(1, |x_0|) / eps`.
5. **Semidefinite factor and symmetry test.** The floors of
   `cholesky_semidefinite` are relative to the largest entry `m`:
   `tolerance * m` for a remainder, `tolerance * sqrt(m)` for a factor
   pivot. `symmetrize` compares a mirror mismatch with `tolerance * m`. A
   non-finite entry is refused.
6. **`log_beta`.** For a larger argument of at least eight the three
   log-gamma values are replaced by their Stirling forms and the large
   terms are combined analytically [REF-DIDONATO-MORRIS-1992]. On 5,041
   pairs from `1e-3` to `1e6` against a 60-digit reference the worst error
   is `5.1e-14` with the switch at 4, `1.8e-15` at 6, `3.3e-15` at 8,
   `5.9e-15` at 15 and `6.4e-14` at 100. Eight is used: the series is
   summed through `z^-15`, whose truncation is below `1e-16` from there.
7. **Descriptive statistics.** The centre is the mean with one residual
   correction, the sums are the corrected two-pass form
   [REF-CHAN-GOLUB-LEVEQUE-1983], and deviations are divided by a power of
   two before squaring. `variance` still underflows or raises when the true
   variance is not representable; `standard_deviation`, `z_scores` and
   `pearson_correlation` do not. The type-7 quantile and the mean use a
   halved form only when the plain one overflows. `WeightedRunningMoments`
   keeps its weight sums divided by a power of two when the weights are
   outside `2^±256`.
8. **`log(exp(a) - exp(b))`.** The private copy is removed; the routine of
   `stats.distributions` is used (`log(-expm1(.))` near equal arguments).
   `core._scalar.sorted_quantile` gets the same overflow guard as the
   quantile.
9. **SVD.** The matrix is multiplied by the power of two that brings its
   largest entry into `[1/2, 1)` and the singular values are scaled back.
   `U` and `V` are unchanged. A singular value or pseudo-inverse entry
   outside the float range raises `ValueError`.
10. **Derivatives.** `sech(x)^2` is `4 e / (1 + e)^2` with `e = exp(-2|x|)`
    for `|x| > 1` and `1 - tanh(x)^2` below; `atan2` uses `(x / r) / r` with
    `r = hypot(x, y)` when `x^2 + y^2` is outside `(1e-280, 1e280)`. Both
    are built from differentiable operations, so second derivatives follow.
11. **Implicit gate.** Each component of the Newton correction is compared
    with its own size, `|du_i| <= tolerance * max(|u_i|, u_floor)`. Where
    every `|F_k|` is within eight ulps of `(|F_u| |u|)_k` the residual is
    at its rounding level, the correction is rounding, and the former
    comparison with `|u|_inf` is used. Without that exception a root
    `(sqrt(t), 0)` exact to rounding was refused, because the correction of
    the zero component (about `1e-17`) was compared with
    `tolerance * u_floor = 1e-20`.
12. **Shapes.** `cholesky`, `cholesky_semidefinite` and `symmetric_eigen`
    refuse a non-square argument; `solve_lower` and `solve_upper` refuse a
    right-hand side whose length differs from the number of rows. The
    triangular solves do not check the row lengths or the finiteness of the
    solution: packed rows remain accepted and a NaN still propagates, as
    before. Five assertions of `tests/test_hot_path_equivalence.py` that
    recorded an `IndexError`, a truncated solution or the leading-block
    result for such arguments now assert the refusal.

## Consequences

- **Statuses that can change for existing callers.**
  - `solve_convex_qp` may return `stagnation` where it returned
    `converged`. On the separable box problems with six decades of `|q|`,
    391 of 400 converge (400 before, of which 3 were wrong); with nine
    decades 390 (26 wrong before, 3 after, all within the stated floor);
    with thirteen 353 (145 wrong before, 12 after, all within the floor).
    The sequential quadratic programming method consumes this solver; its
    tests are unchanged.
  - `solve_saddle_point_minres` may return `stagnation` for badly scaled
    blocks. `SaddleSolveResult` has two new fields with default `0.0`.
  - `minimize_bfgs` returns `converged=False` when the step test is met
    with a relative gradient above `eps^(1/3)`.
  - `residual_implicit_tangent` and `residual_implicit_adjoint` raise
    `PrimalNotConvergedError` for a small component that is not converged.
  - `cholesky_semidefinite`, `symmetrize` and the covariance classes built
    on them refuse an indefinite or asymmetric matrix of small scale that
    the absolute floor let through.
- **Values that change.** `log_beta` for a larger argument of at least
  eight (by `2e-14` at `(20, 30)`, `7e-12` at `(1e4, 2e4)`; the old value
  was the inaccurate one). `variance`, `covariance`, `z_scores` and
  `pearson_correlation` in their last digits when the rounded mean was not
  the exact one. The derivative of `tanh` for `|x| > 1`. Singular values of
  matrices outside `[1e-154, 1e154]`.
- **Measured accuracy.** `log_beta`: worst error `1.6e-15` over 4,907
  pairs from `1e-300` to `1e300` (was `1.0`), relative where `|ln B| >= 1`
  and absolute below. `variance` on 2,000 seeded samples with offsets up to
  `3e15`: at most 2.0 ulps against exact rational arithmetic. `tanh`
  derivative on 1,000 points in `[-8, 8]`: at most 3.0 ulps against a
  40-digit reference (was `2.3e6`).
- **Not changed, recorded as open** in
  `docs/research/numerical-assurance-progress.md`: the saddle-point solve
  does not equilibrate; the QP floor; a saved `WeightedRunningMoments`
  state of weights near `1e-170` stores a squared-weight total of zero;
  quantile types other than 7 and 1 keep the plain interpolation;
  `sorted_quantile` does not validate its probability; nested forward
  derivatives of the same variable; `brent_root` at a pole; the status
  vocabulary of `minres_qlp` on an inconsistent system; absolute gradient
  tolerances of BFGS.

## Verification

Each test file fails on the code of `f5a3923d` and passes now:

| File | Before | After |
|---|---|---|
| `tests/test_assurance_convex_qp_scale.py` | 76 failed, 9 passed | 13 passed, 324 subtests |
| `tests/test_assurance_saddle_point_residual.py` | 3 failed, 4 passed | 7 passed |
| `tests/test_assurance_unbounded_objectives.py` | 8 failed, 4 passed | 12 passed |
| `tests/test_assurance_dense_scale.py` | 44 failed, 14 passed | 24 passed, 44 subtests |
| `tests/test_assurance_scalar_kernels.py` | 46 failed, 10 passed | 15 passed, 352 subtests |
| `tests/test_assurance_descriptive_scale.py` | 77 failed, 23 passed | 29 passed, 95 subtests |
| `tests/test_assurance_autodiff_tails.py` | 22 failed, 7 passed | 9 passed, 34 subtests |

Failed counts include failed subtests. The bit patterns of the singular
value decomposition and of `cholesky_semidefinite` on 50 seeded matrices
each, and of `WeightedRunningMoments` on 300 seeded streams, are unchanged
at ordinary scale.

## References

[REF-HIGHAM-2002], [REF-DENNIS-SCHNABEL-1996], [REF-DIDONATO-MORRIS-1992],
[REF-CHAN-GOLUB-LEVEQUE-1983], [REF-GOLUB-VANLOAN-2013], [REF-WEST-1979],
[REF-NOCEDAL-WRIGHT-2006].
