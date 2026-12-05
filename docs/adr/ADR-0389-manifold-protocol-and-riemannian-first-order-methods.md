# ADR-0389: A manifold protocol and Riemannian first-order methods

- Status: Accepted (two new modules, meant to be experimental; no existing function changes)
- Date: 2026-12-04

## Context

Orthogonality, unit norm and rotation constraints are geometry, not box or
penalty constraints. A search of `src/` and `tests/` for `manifold`,
`retraction`, `riemann`, `stiefel` and `grassmann` found no optimizer on a
manifold; the optimizers of `uncertis.numerics.optimize` are Euclidean
(`minimize_bfgs`, `trust_region_newton_cg`, `adam_minimize`). `measurement/
rotations.py` has `Quaternion`, `skew` and `rotation_to_quaternion` for
rotations as measurement quantities, but `measurement` is layer 5 and
`numerics.optimize` layer 1 in `tests/test_architecture.py`, so the optimizer cannot
import it; the Rodrigues formula is therefore written again in
`manifolds.py` and tested against an independent series. The
QR factorization is the existing `numerics.linalg.householder_qr`.

Boumal's monograph on optimization on smooth manifolds is the reference named
for the exact geometry; it was not read here and no bibliography key is added.
Formulas are labelled "classical, not read" or "derived here" in the equation
records.

## Decision

`uncertis.numerics.optimize.manifold.embedded` and `uncertis.numerics.optimize.manifold.first_order`
(both registered as experimental in `MODULE_STABILITY`, exported from the
package `__init__`).

1. **Representation.** A point and a tangent vector are flat tuples of floats
   (matrices row by row), so one optimizer serves every manifold and a product
   manifold is a concatenation of blocks. All manifolds here are embedded with
   the metric inherited from the ambient Euclidean space.
2. **Protocols** (`typing.Protocol`, runtime checkable like those of
   `core.observation_protocols`): `Manifold` (`name`, `ambient_size`,
   `dimension`, `check_point`, `check_tangent`, `inner`, `norm`,
   `project_tangent`, `retract`), `TransportManifold` (adds `transport`),
   `HessianManifold` (adds `riemannian_hvp`). `check_point` and `check_tangent`
   return the constraint residual and raise `ValueError` when it exceeds the
   tolerance (default `1e-9`); `tolerance=math.inf` returns the residual
   without raising, which the drift reports use.
3. **Manifolds.** `EuclideanSpace`; `Sphere(n)` (`Pi_x z = z - x x'z`,
   retraction `(x+v)/||x+v||`); `Stiefel(n, p)` (embedded Frobenius metric,
   `Pi_X Z = Z - X sym(X'Z)`, QR retraction with the sign of `R_jj` fixed
   positive, a rank-deficient `X + V` refused); `SpecialOrthogonal3`
   (`Pi_R Z = R skew(R'Z)`, retraction `R expm(skew(R'V))` by Rodrigues' formula
   with `sinc` and `sinc(t/2)^2/2` as coefficients); `ProductManifold` (sum
   metric, block retraction, projection, transport and Hessian action; a block
   length mismatch is refused).
4. **What is a retraction and what is the exponential map.** Every `retract`
   satisfies `R_x(0) = x` and `DR_x(0) = id` (checked by `check_retraction`
   from a scan `t = 2^-j` along the unit direction `v/||v||`, so that a tiny `v`
   cannot hide an error: identity error, point residual and the slope of the
   error `||R_x(tu) - x - tu||`, about 2; a scan with a single measurable error
   is reported `conclusive=False`, never as a pass). The sphere and Stiefel retractions
   are not exponential maps (the test shows the sphere one differs from
   `x cos|v| + v sin|v|/|v|` by more than 0.1 at `|v| = 1`). On SO(3) the
   Frobenius metric is bi-invariant, so `R expm(W)` is the exponential map of
   that metric (classical, not read; a geodesic test composes two half steps).
   The Frobenius norm of `R W` is `sqrt(2)` times the rotation angle.
5. **Hessian action** (derived here, EQ-OPT-RIEM-008). For an embedded
   submanifold the Riemannian Hessian is the tangent projection of the ambient
   derivative of the Riemannian gradient. Sphere: `Pi_x(H v) - (x'g) v`.
   Stiefel and SO(3): `Pi_X(H V - V sym(X'G))`. The projected ambient Hessian
   alone is wrong; a test shows it differs from the finite-difference value by
   more than `1e-3` at random points. `riemannian_hessian_eigenvalues` builds
   the matrix in an orthonormal tangent basis (Gram-Schmidt of projected unit
   vectors) for small problems and gives the second-order check.
6. **Steepest descent** (`riemannian_steepest_descent`). Armijo backtracking
   along the retraction, `f(R_x(t d)) <= f(x) + c t <g, d> + 8 eps max(|f|, 1)`.
   The slack accepts decreases that rounding cannot resolve. A failed
   retraction (`ValueError`) or a non-finite trial value shrinks the step and
   is counted in `retraction_failures`. The first trial has metric length
   `initial_step`; later trials start from the minimizer of the quadratic
   through the previous search (value, slope and accepted step), limited to two
   decades around the previous step, and from the previous step when the
   quadratic gap is below `64 eps max(|f|, 1)` (unresolved).
7. **Conjugate gradient** (`riemannian_conjugate_gradient`).
   `d_new = -g_new + beta T(d_old)` with the projection transport `T`
   (a vector transport, not parallel transport); `beta` is Polak-Ribiere plus
   or Fletcher-Reeves; `<g, d> >= -1e-8 ||g|| ||d||` resets `d = -g` (counted in
   `resets`); a periodic restart every `dim` steps (`restarts`); when the
   search fails along a conjugate direction it is reset once to `-g`. The line
   search is the Armijo backtracking above followed by one trial at the
   minimizer of the quadratic through `f(0)`, the slope and the accepted step
   (within a factor 20 of it, only when the curvature gap exceeds
   `64 eps max(|f|, 1)`, kept only if it satisfies Armijo and does not raise the
   value). Steepest descent does not use the extra trial. No strong-Wolfe
   theory is claimed.
8. **Result** `RiemannianResult` follows `TrustRegionResult` (`x`, `value`,
   `gradient_norm`, `iterations`, `converged`, `stop_reason`, counts) and adds
   `status` from the common status vocabulary (`converged`, `max_iterations`,
   `stagnation`, `nonfinite`), `retractions`, `retraction_failures` (retractions
   that raised), `nonfinite_values` (trial values that were not finite),
   `resets`,
   `restarts`, `point_residual` (drift off the manifold), the gradient-norm
   history and `as_optimization_result()`, the existing `OptimizationResult`.
   `converged` means only that the tangent gradient norm met its absolute
   tolerance: the message says "first-order stationary point ... second-order
   condition not checked". Starting exactly at a stationary point stops at
   iteration zero (`e3` of MI-42 is a maximum).
9. **Refusals.** A start off the manifold, a non-finite value or gradient at
   the start, an invalid option, a manifold without the protocol, a conjugate
   gradient on a manifold without `transport`. A non-finite gradient later in
   the run gives `status="nonfinite"`, never success. A search whose every trial
   had a non-finite objective value (and no retraction error) stops with
   `status="nonfinite"`, `stop_reason="nonfinite_objective"`; any other failed
   search is `stagnation` / `line_search`. `riemannian_hessian_eigenvalues`
   raises `TypeError` for a manifold, or a product with a component, that has no
   `riemannian_hvp` (`ProductManifold.hessian_available`).

## Consequences

- Exact stationary-point detection is a gradient test, so a run confined to a
  symmetry plane ends at a saddle with `converged=True`: `x'diag(1,2,5)x` from
  `(0, 1e-3, 1)/norm` ends at `e2` with value 2 and Hessian eigenvalues
  `(-2, 6)`. The user must call `riemannian_hessian_eigenvalues` to exclude a
  minimum.
- The Stiefel PCA objective is invariant under `X -> X Q`, so its Hessian has
  `p(p-1)/2` zero eigenvalues at every stationary point (three for `p = 3`);
  "strict" minimum statements must be read modulo that symmetry.
- A function-value Armijo test cannot resolve decreases below rounding noise.
  Gradient tolerances near or below `sqrt(eps)` for `|f|` of order one may end
  as `max_iterations`. The result does not claim convergence it did not meet.
- Conjugate gradient and the line search. With the Armijo search alone the
  conjugate gradient was worse than steepest descent on a 60-dimensional
  Rayleigh quotient (tolerance `1e-7`: 440 iterations, 516 evaluations against
  241 and 291; tolerance `1e-9`: no convergence in 1000 iterations against
  425). The beta formulas, the transport and the reset logic are pinned by a
  test and are not the cause; conjugacy needs a nearly exact line search and an
  Armijo step is only accurate to a factor of about two. One
  quadratic-interpolation trial after the accepted step (conjugate gradient
  only) gives, on the same problem, 59 / 105 (tolerance `1e-6`), 75 / 122
  (`1e-7`) and 189 / 236 (`1e-9`) iterations / evaluations against 150 / 200,
  241 / 291 and 425 / 475 for steepest descent, and 35 / 56 against 53 / 75 on
  a 30-dimensional Euclidean quadratic (`1e-7`). The same trial slows steepest
  descent (391 iterations at `1e-7` in a trial run), which is why it is not
  used there.
- Retraction coefficients written naively (`(1 - cos t)/t^2`) also pass the
  absolute tests, because their error is multiplied by `t^2`; the half-angle
  form is kept for relative accuracy of the coefficient, not because a test
  fails without it.
- Not covered (deferred): SPD manifold with the affine-invariant metric
  (MI-45), the Riemannian trust region on the tangent Steihaug operator,
  quasi-Newton with transport, polar retraction, Grassmann quotient,
  Pymanopt/Manopt comparison, a Wolfe-condition line search, products whose
  components are not embedded with a flat metric (the product transport uses
  each component's own).

## Verification evidence

Commands run at the repository root (base 63c6e0a5), `PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_riemannian.py`: 62 passed, 1 skipped (the slow
  tier, `UNCERTIS_SLOW=1`, a conjugate-gradient run on a sphere with n = 10^5,
  passed in 103 s when enabled). Under Python 3.11.15, `python -m unittest
  test_riemannian`: 63 tests, OK (skipped=1).
- `python -m pytest tests/test_documentation_contract.py
  tests/test_architecture.py tests/test_stability.py tests/test_api_reference.py
  tests/test_math_reference.py tests/test_oracle_registry.py`: 83 passed, 7749
  subtests passed; after the review fixes the same command without the oracle
  registry: 24 passed, 7728 subtests passed. `ruff check` and `ruff format --check` on the two modules and
  the test file, and `mypy --strict` on the two modules: clean.
- MI-42, run from `(0.5, 0.6, 0.7)/norm`: steepest descent converges in 12
  iterations (15 objective evaluations), conjugate gradient in 24 (32), both to
  value 1 and a point at `+-e1`. Hessian eigenvalues from
  `riemannian_hessian_eigenvalues`: `(-8, -6)` at e3, `(2, 8)` at e1, `(-2, 6)`
  at e2, equal to the closed form `2 d_i - x'g`. The central-difference
  quotient along the retraction reaches a relative error below `1e-7` and its
  error falls by a factor below 0.4 per halving of `t`.
- MI-43: from a start near span(e1, e2), steepest descent converges in 7
  iterations (8 evaluations), conjugate gradient in 11 (12), value `-8` to
  `2e-15`, projector error `1.6e-8` and `3.0e-8` against `diag(1, 1, 0)` at
  gradient tolerance `1e-7`. A dense `C = Q diag(9, 7, 5, 2, 1.5, 1, 0.5) Q'` with
  `p = 3` reaches `-21` to 10 places; its Hessian has three eigenvalues at zero
  (symmetry) and the fourth above 0.5.
- MI-44: the exponential at angles `1e-12, 1e-8, 1e-4, 0.5, 2, pi - 1e-9, pi,
  pi + 1e-9, 4, 3 pi` differs from a 60-digit Taylor series by at most `3.4e-16`.
  Starting from random rotations both methods reach a proper-rotation target
  with value below `1e-18` in 6 to 7 iterations and `det = 1`, drift below
  `1e-15`. For the target `diag(1, 1, -1)` the methods end at value 2 (8
  iterations for the run reported); the minimum over 4000 sampled rotations is
  2.0000000167.
- MI-46: the sum metric equals the block dot products; wrong lengths raise; the
  coupled gradient matches the retraction quotient (relative error below
  `1e-7`) and the same check rejects a gradient without the cross term. The
  mutant that retracts to `x + v` has a point residual above `1e-3`, the one
  with `R(0) != x` an identity error above 0.05, and `check_retraction` reports
  both as inconsistent.
- Negative controls (mutants made in the source and not kept): a wrong sign in
  the sphere projection, no positive-diagonal sign in the QR retraction, the
  SO(3) retraction `expm(-W)`, the sphere and the Stiefel Hessian actions
  without their curvature term, a sphere retraction without normalization, an
  unprojected gradient, and a conjugate gradient without the descent reset each
  fail at least one test. An old direction that is not transported and an
  Armijo test with the wrong sign passed the first version of the tests; the
  test `test_search_directions_are_tangent_and_values_decrease` was added and
  fails for both. Two changes are not detected and are not defects: not
  transporting the old gradient (only `<g_new, .>` of it enters `beta`, which
  projects) and the naive `(1 - cos t)/t^2` coefficient (its error is
  multiplied by `t^2`).
