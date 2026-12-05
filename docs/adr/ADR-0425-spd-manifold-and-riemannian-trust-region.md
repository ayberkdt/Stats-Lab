# ADR-0425: The SPD manifold with the affine-invariant metric and a Riemannian trust-region method

- Status: Accepted (two new experimental modules; one existing function, `riemannian._gradient_of`, changes, and `riemannian._tangent_basis` gains a hook; see the Amendment)
- Date: 2026-12-04

## Context

ADR-0389 left three items open for document 09 of the mathematical-infrastructure
specification: the manifold of symmetric positive-definite matrices (MI-45), a
Riemannian trust region on the tangent Steihaug operator, and Taylor checks of
the Hessian along the retraction. The existing pieces reused here are the
protocols of `numerics/optimize/manifold/embedded.py` (`Manifold`, `HessianManifold`),
`numerics.optimize.unconstrained.trust_region.steihaug_cg`, `numerics.linalg.symmetric_eigen` (Jacobi),
`numerics.linalg.matmul`, `riemannian.riemannian_hessian_eigenvalues` and the private
`riemannian._tangent_basis` (the edits to `riemannian.py` are listed in the
Amendment).

Two properties of the SPD manifold differ from the embedded manifolds of
ADR-0389 and shape the design:

1. The metric is not the ambient dot product, so the Riemannian gradient is not
   the tangent projection of the ambient gradient. The first-order methods of
   `riemannian.py` use `project_tangent` as the gradient map; on this manifold
   `project_tangent` is `sym`, so before the amendment they minimized along the
   Euclidean gradient direction, reported a stationarity norm in the wrong
   metric, could report `converged` while the true gradient norm was 58 times
   the tolerance (measured), stagnated far from the solution from an
   ill-conditioned start, and `check_gradient` flagged a correct gradient with a
   relative error of 8. The amendment makes them call `riemannian_gradient`
   when the manifold has it; the trust region always did.
2. Steihaug CG measures `||p||` in the Euclidean norm. For a metric that is not
   the ambient one the CG must run in coordinates where the Euclidean norm is
   the metric norm.

Sources: Boumal's monograph, Absil, Mahony and Sepulchre, and Bhatia's book on
positive definite matrices are the usual references for the geometry; none was
read for this work and no bibliography key is added. Formulas are labelled
"classical, not read" or "derived here" in the equation records.

## Decision

`uncertis.numerics.optimize.manifold.spd` and
`uncertis.numerics.optimize.manifold.trust_region` (registered experimental,
exported from `uncertis.numerics.optimize`; records EQ-OPT-RIEM-009 and
EQ-OPT-RIEM-010).

1. **`SymmetricPositiveDefinite(n, retraction="exponential")`.** Points and
   tangent vectors are flat row-major matrices; the tangent space is `Sym(n)`,
   `dim = n (n + 1)/2`. Metric `<U, V>_P = tr(P^-1 U P^-1 V)`, computed in the
   eigenbasis of `P` as `sum_ij U~_ij V~_ji / (l_i l_j)`.
   - Point check by `symmetric_eigen` of the symmetric part. A matrix whose
     smallest eigenvalue is at most `16 n eps` times the largest is refused for
     every tolerance (including `math.inf`), never clipped; the tolerance
     applies to the symmetry residual `||P - P'||_F / (1 + ||P||_F)` only. This
     departs from the protocol sentence "`tolerance=inf` never raises" for
     positivity, because the geometry is undefined without it; it is stated in
     the class pitfalls. The decomposition of the last point is cached with the
     point itself as the key.
   - Gradient map `P sym(G) P` (`riemannian_gradient`); `project_tangent` is
     `sym` and is documented as the Frobenius projection, not the gradient map.
   - Exponential map `P^(1/2) exp(P^(-1/2) U P^(-1/2)) P^(1/2)`, the default
     `retract`; a symmetrization against rounding and a refusal of an
     exponent above 709, of a non-finite result and (amendment) of a
     numerically singular result such as an underflowed `exp`. Alternative
     `retraction="quadratic"`: `P + U + U P^-1 U / 2 = P^(1/2)(I + W + W^2/2)
     P^(1/2)`, positive definite for every symmetric `U` in exact arithmetic because
     `1 + w + w^2/2` has the negative discriminant `-1` (its minimum is 1/2),
     and equal to the geodesic to second order (EQ-OPT-RIEM-009). In floating
     point a result whose condition number exceeds `1/(16 n eps)` is refused
     like any other point (it occurs for `||W||` above about 1e8).
   - `logarithm` and `distance` (`||log(P^(-1/2) Q P^(-1/2))||_F`).
   - Hessian action `P sym(E) P + sym(V sym(G) P)` with `E` the ambient
     Hessian action. Derivation: the geodesics `P^(1/2) exp(tW) P^(1/2)` solve
     `P'' = P' P^-1 P'`, which fixes the connection `nabla_U V = D V[U] -
     sym(U P^-1 V)`; the derivative of the gradient field `P S P` along `V`
     (`S = sym(G)`) is `V S P + P S V + P sym(E) P`, and subtracting
     `sym(V P^-1 P S P) = sym(V S P)` gives the formula. It is verified, not
     assumed: the Taylor test along the geodesic has a second-order error of
     slope 3 only with the connection term, and the closed forms below agree.
   - `to_orthonormal_frame` / `from_orthonormal_frame`: in the eigenbasis of
     `P`, `V -> P^(-1/2) V P^(-1/2)` is an isometry onto `Sym(n)` with the
     Frobenius norm.
   - The class satisfies `Manifold` and `HessianManifold` and not
     `TransportManifold` (no transport is provided).
2. **`riemannian_trust_region(manifold, objective, gradient, hessian_action,
   initial, ...)`.** Per attempt: Riemannian gradient (the manifold's
   `riemannian_gradient` or else `project_tangent`), Steihaug CG (imported)
   on frame coordinates with the Hessian action `w -> frame(Hess[unframe w])`,
   the inexact-Newton tolerance `min(0.5, sqrt(||g||)) ||g||`, retraction, and
   the ratio test of `trust_region_newton_cg` (same radius rules, same
   unresolved-ratio rule below `16 eps |f|`). A manifold without frame maps is
   used with the identity frame after a check at every iterate that
   `inner(x, g, g)` equals the ambient dot product, and a product manifold with
   an SPD component is refused before the first iteration (amendment: the
   check along the gradient alone missed a start at the identity and a start
   where the SPD block of the gradient vanishes). A
   retraction that raises, a trial that fails `check_point`, and a non-finite
   objective reject the step (counted in `retraction_failures` and
   `nonfinite_values`). Statuses: `converged` (first-order, only for
   `stop_reason == "gradient"`), `max_iterations`, `stagnation`
   (`radius_collapse`) and `nonfinite`.
3. **Negative curvature at a stationary start.** A start exactly at a
   stationary saddle or maximum (MI-42's `e3`) has gradient zero and every
   first-order stop, including this one by default, reports it as converged at
   iteration 0. With `escape_saddles=True` the method builds the dense tangent
   Hessian in a metric-orthonormal basis (`dim` Hessian actions; small
   manifolds only, `ambient_size <= 400`, checked at entry) and, if its
   smallest eigenvalue is
   below `-negative_curvature_tolerance`, tries the step `Delta d` along the
   eigenvector (sign chosen to decrease `f`), decided by the usual ratio test.
   If no negative curvature is found the stop is the ordinary first-order one;
   the eigenvalue is for that iterate, not a certificate. The result records
   `minimum_curvature` (smallest eigenvalue of the last test, positive or not)
   and `second_order_checked`; `converged` with `second_order_checked == False`
   is first-order stationarity only. A start next to the saddle needs no flag
   if the gradient at the start exceeds the tolerance: Steihaug's own
   negative-curvature exit leaves it. From `(1e-9, 0, sqrt(1 - 1e-18))` the
   start gradient is below the tolerance and the method stops at iteration 0
   (measured), so use `escape_saddles=True` there.
4. **`check_second_order`.** Compares `f(R_x(t v))` with the first- and
   second-order models and reports the log-log slopes (about 2 and 3), with
   the window of `t` used (entries whose second-order error exceeds
   `64 eps (1 + |f|)`). For a retraction that is not second order the second
   slope is 2 away from stationary points, because the `t^2` coefficient has
   the extra term `<g, a>` with `a` the covariant acceleration of the curve;
   the exponential, the quadratic retraction and the sphere normalization are
   second order.

Expected values (all derived here, none from the modules):

- Scalar geodesic `p exp(u/p)` (metric `uv/p^2`); `p = 2`, `u = 1` gives
  `2 e^(1/2)`.
- Karcher mean of commuting matrices `diag(1,2)`, `diag(4,8)`, `diag(16,32)`:
  the objective `f = (1/2) sum ||log(P^(-1/2) A_i P^(-1/2))||^2` is separable
  in the diagonal and minimized by the geometric means `diag(4, 8)`; the value
  is `(1/2) * 4 (ln 4)^2 = 2 (ln 4)^2`.
- Karcher mean of two matrices is the geodesic midpoint `A # B`, the unique
  positive definite solution of `G A^-1 G = B`. With `X = [[1,1],[0,1]]`,
  `S = [[2,1],[1,2]]`, `A = X X' = [[2,1],[1,1]]`, `B = X S^2 X' =
  [[18,9],[9,5]]` (`A B != B A`), `G = X S X' = [[6,3],[3,2]]` and
  `G A^-1 G = B` exactly (checked in `Fraction`). The value is
  `d(A,B)^2 / 4 = (ln 3)^2` since `A^-1 B` has the eigenvalues of `S^2`, 1
  and 9.
- `f = tr(P)`: gradient `P^2`, Hessian action `sym(V P)` and
  `<Hess[V], V>_P = tr(P^-1 V^2)`, which is the second derivative of `tr` along
  the geodesic.
- `f = tr(A P) - log det P`: ambient gradient `A - P^-1`, Hessian action
  `P^-1 V P^-1`; at `P = A^-1` the gradient vanishes and `<Hess[V], V>_P =
  <V, V>_P`, so the six Hessian eigenvalues are all 1.

## Consequences

- MI-45 is implemented. The first-order methods of ADR-0389 now work on this
  manifold (steepest descent; conjugate gradient needs a transport, which the
  class does not provide), because `_gradient_of` uses `riemannian_gradient`
  when present. They refuse a product with an SPD component.
- The Hessian action of the trust region is applied through
  `riemannian_hvp` for every manifold in `manifolds.py` with a Hessian action
  (sphere, Stiefel, SO(3), Euclidean, products of them); quasi-Newton with
  transport, a Riemannian Newton method with an exact tangent solve, other
  SPD metrics (log-Euclidean, Bures-Wasserstein) and the Grassmann quotient
  are not covered.
- The Karcher-mean fixtures use a central difference of the exact gradient as
  the Hessian action in the test; the trust region reaches a gradient norm
  near `1e-9` there, which is the noise level of the Jacobi eigenvalue
  computation and of the finite difference, so the tests use a gradient
  tolerance of `1e-8`.
- The cost of every SPD operation is `O(n^3)` pure Python per point (one Jacobi
  decomposition, cached for the last point); the module is meant for small
  matrices.

## Amendment

These defects of the first version are fixed, with a test each.

- `riemannian._gradient_of` (used by `riemannian_steepest_descent`,
  `riemannian_conjugate_gradient` and `check_gradient`) takes
  `manifold.riemannian_gradient` when the manifold has it, else
  `project_tangent` as before. No manifold of `manifolds.py` has that method, so
  sphere, Stiefel, SO(3), Euclidean and their products take the old path; a
  one-off comparison of the full results of both methods on a sphere and a
  Stiefel problem before and after was `repr`-identical, and a test compares
  the old path with a subclass whose gradient map is `project_tangent`. A
  product that contains a component with `riemannian_gradient` or frame maps is
  refused by these methods (`manifolds.py` is not edited).
- `riemannian._tangent_basis` returns `manifold.tangent_basis(x)` when the
  manifold has one. `SymmetricPositiveDefinite.tangent_basis` maps the
  Frobenius-orthonormal basis of `Sym(n)` through the frame, so the dense
  Hessian of the escape test (and `riemannian_hessian_eigenvalues`) works at
  every scale of `P`; the absolute Gram-Schmidt threshold `1e-8` of the generic
  path found no direction at `P = 1e9 I` and is not changed.
- `exponential` and `retract` refuse a numerically singular result.
- `minimum_curvature` is set by every second-order test; `second_order_checked`
  is new.
- A product with an SPD component and an escape request on a manifold above 400
  variables are refused at entry.

## Verification evidence

Commands run at the repository root (base b19a6e28), `PYTHONPATH="src;tests"`.
The measured numbers are listed in the notes of the work package and
reproduced by `python -m pytest tests/test_riemannian_spd_trust_region.py`.

- `python -m pytest tests/test_riemannian_spd_trust_region.py`: 53 passed
  (Python 3.12.1); `python -m unittest test_riemannian_spd_trust_region` under
  Python 3.11.15 and 3.13: 53 tests, OK.
- Taylor slopes of `f = tr(AP) - log det P` along the geodesic from a
  3 x 3 point: gradient slope 2, Hessian slope 3 for both retractions. The
  mutant without the connection term has Hessian slope below 2.4, the mutant
  `sym(G)` as the gradient map has gradient slope below 1.3, and the additive
  retraction `P + V` has Hessian slope below 2.4.
- Karcher means: `diag(4, 8)` from two starts to `1e-7`, value
  `2 (ln 4)^2` to 12 places; `[[6,3],[3,2]]` to `1e-6` for both retractions,
  value `(ln 3)^2` to 11 places.
- MI-42: the trust region converges to `+-e1` with value 1, in fewer iterations
  than steepest descent, to the same point as steepest descent and conjugate
  gradient; Hessian eigenvalues at the solution `(2, 8)`. From `e3` with
  `escape_saddles=True` it reaches value 1 (curvature `-8` at `e3`); from
  `e2` as well (curvature `-2`; the result's `minimum_curvature`
  after the run is the curvature 2 of the minimizer, where the last test ran);
  without the flag it stops at iteration 0.
- MI-43: value `-8` and projector `diag(1, 1, 0)` to `1e-7`, the same projector as
  conjugate gradient to `1e-6`; from the stationary `X = (e1, e3)` (value
  `-6`) the escape reaches `-8`.
- Negative controls (mutants in the source, not kept) are listed in the notes.
