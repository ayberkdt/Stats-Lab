# ADR-0458: Product manifold with a symmetric positive-definite factor

- Status: Accepted
- Date: 2026-12-05

## Context

`ProductManifold` (sum metric, block retractions) could be built from a
`SymmetricPositiveDefinite` factor, but the Riemannian trust region and the
first-order methods refused such a product. The affine-invariant metric
`<U, V>_P = tr(P^-1 U P^-1 V)` is not the ambient dot product, so the
gradient of the SPD block is `P sym(G) P` and not the projection `sym(G)`, and
Steihaug-CG needs the block frame that turns the metric into the Euclidean one.
The product combined neither map, so a guard (`_has_hidden_metric`) refused the
whole product (requirement MR-09-02, "a product with an SPD factor is refused").

## Decision

1. `ProductManifold` gains four methods, all block by block:
   - `riemannian_gradient(x, G)`: the factor's `riemannian_gradient` when it has
     one (SPD: `P sym(G) P`), its `project_tangent` otherwise. With the sum
     metric the product gradient is the concatenation of the factor gradients
     (derived here: `<g, v>_x = sum_k <g_k, v_k>_{x_k} = sum_k <G_k, v_k>`).
   - `to_orthonormal_frame` and `from_orthonormal_frame`: the factor's frame
     maps, the identity for a factor with the ambient metric. A factor without
     frame maps whose metric differs from the dot product at the block of `x` is
     refused with a `ValueError` naming the metric, so the frame stays an
     isometry.
   - `tangent_basis(x)`: the factor bases padded with zeros, orthonormal in the
     sum metric (the SPD factor supplies its own basis, so no absolute
     Gram-Schmidt threshold is used on a metric that scales with `P`).
2. `_tangent_basis` (the helper that builds a tangent basis, used by the
   trust-region escape test and by `riemannian_hessian_eigenvalues`) moves from
   `first_order` to `embedded` so the product can use it; `first_order` and
   `trust_region` import it from there.
3. `_has_hidden_metric` returns `False` for an object that has its own
   `riemannian_gradient`, which a `ProductManifold` now has. An object that
   exposes `components` with a metric-bearing component and no gradient map of
   its own is refused as before. The product itself does the check for its
   components: `ProductManifold.riemannian_gradient` raises `ValueError` for a
   component that has orthonormal frame maps and no gradient map of its own
   when its metric is not the dot product at the gradient block (the same test
   as the frame check, with the tolerance `1e-8` of the trust region). A
   component without frame maps keeps the `project_tangent` gradient as in the
   base code.
4. The conjugate gradient and L-BFGS still need a transport (or the ambient
   metric); the SPD factor has no transport, so a product with it reports
   `transport_available() == False` and those methods refuse it (`TypeError`).
   Steepest descent, `check_gradient`, the trust region (with
   `escape_saddles`) and `riemannian_hessian_eigenvalues` run.

Two existing tests asserted the refusal (`test_riemannian_spd_trust_region`,
`test_product_with_spd_component_is_refused` and
`test_first_order_methods_refuse_a_product_with_an_spd_block`); they now assert
that the same problems converge.

## Consequences

- Behaviour changes for a product with an SPD factor (refused before,
  accepted now) and for a product with a framed factor that has no gradient
  map and a metric other than the dot product (refused before and refused now,
  at the gradient map of the product instead of in the first-order method). A product of embedded factors maps the gradient with the same
  `project_tangent` and uses the identity frame, so its results do not change
  (the existing product tests pass without change).
- Not provided: a vector transport on the SPD factor, hence no conjugate
  gradient or L-BFGS on such a product.

## Verification evidence

Commands run at the repository root (base 25052f56):

- `python -m unittest tests.test_product_spd_manifold`: 16 tests.
- Fixture `S^2 x SPD(2)`, `f = x'Ax + tr(Q^-1 P) - log det P`, `A = diag(1, 2, 5)`,
  `Q = [[2, 1/2], [1/2, 1]]`: the trust region reaches `(+-e1, Q)` with value
  `3 - log det Q` (closed form) to 1e-12, from six starts; the Riemannian Hessian
  spectrum at the minimum is `{1, 1, 1, 2, 8}` (closed form: the SPD block is the
  identity, the sphere block `2 (a_i - a_1)`); `x'Ax + d(P, Q)^2` is minimized by
  steepest descent to value 1 at `(e1, Q)`.
- Per-factor agreement of the product with `Sphere` and `SymmetricPositiveDefinite`
  (metric, norm, gradient map, retraction, Hessian action, frame) to 1e-12;
  Taylor checks of the product retraction (first-order slope above 1.8, Hessian
  slope near 3).
- Mutants killed: Frobenius metric and plain projection on the SPD block (per-factor
  agreement test fails), the SPD Hessian action without its connection term
  (Taylor slope 2.0 against 2.8).
