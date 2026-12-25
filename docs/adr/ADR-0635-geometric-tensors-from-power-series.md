# ADR-0635: Geometric tensors from local power series

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0560, ADR-0619, ADR-0620

## Context

The library had geometry for special purposes: optimization on a list of manifolds, the
geometry of Fisher information for some families, and integration on Lie groups. There was
no general object for a tensor in given coordinates, no covariant derivative, no curvature
and no geodesic for a metric that a user writes down. The word tensor was used for tables
with many indices only.

Programs for tensor calculus usually differentiate symbolically. That needs an algebra
system, and the expressions become long. Difference quotients lose half of the digits with
every derivative, and curvature needs two of them.

## Decision

1. A new package `numerics.geometry`, apart from `numerics.tensor`. Tensors there have a
   chart, a point and the kind of every index. Operations without a meaning raise an error.
2. A field is a function of the coordinates. It is evaluated with truncated power series, and
   every derivative is read from the coefficients. Operations between fields ask for the
   order that they need.
3. With fractions as coordinates the arithmetic is exact. Functions without rational values
   then raise an error. This makes identities testable without a tolerance.
4. Christoffel symbols are a class of their own with their own rule for a change of
   coordinates.
5. Forms are stored by their increasing components. Exterior derivative, wedge product,
   interior product and pullback need no metric. Integrals report an estimate of their error.
6. The equation of the geodesics is recorded and integrated with the Taylor integrator of
   ADR-0620. The geodesic between two points is found by Newton's method with the derivative
   from the same program. The result says whether it converged.
7. Conventions follow [REF-WALD-1984] for the signs of the curvature. They are stated in one
   place and are fixed by a test with two covariant derivatives.

## Measurements

- Schwarzschild and Kerr: all components of the Ricci tensor are exactly zero in fractions,
  and the square of the curvature is equal to the closed form. In floating-point numbers the
  components are below `1e-15`. One evaluation of the Ricci tensor takes 6 ms.
- Random polynomial metrics with two to four coordinates: all symmetries, both identities of
  Bianchi and the Ricci identity hold exactly.
- Random forms with up to four coordinates: 92 instances of `d d = 0`, of the product rule, of
  Cartan's formula and of the rules for pullbacks hold exactly.
- Spheres and hyperbolic spaces with two to four dimensions: constant curvature within
  `1e-13`.
- Geodesics: great circles within `6e-15`; the hyperbolic plane within `2e-14`; twenty
  distances on the ellipsoid WGS 84 within 5 nanometres of GeographicLib 2.1, 0.5 s for each;
  the distance of two positive matrices within `1e-15` of the closed form. Three turns of a
  circular orbit around a black hole: the radius changes by `4e-15`.
- The theorem of Stokes on a curved surface patch: difference `2e-16`.

## Consequences

- The cost grows quickly with the dimension. For the derivative of the curvature in four
  dimensions 1.3 s are needed with fractions. Symmetries of the components are used for the
  connection and one pair of indices of the curvature only.
- `logarithm` finds a geodesic, not always the shortest one. No statement about conjugate
  points is made.
- There are no global manifolds with several charts, no fibre bundles and no torsion.
- Fields on a manifold are not discretized. For equations on curved surfaces the operators
  have to be combined with a method of `numerics.pde`.
