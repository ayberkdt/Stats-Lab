# ADR-0277: A cubature rule of degree seven and non-stationary correlation builders

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0225 added a fully symmetric cubature rule of degree five to the third-degree
rule of the cubature smoother, and ADR-0239 added exponential distance-decay and
AR(1) covariance builders for correlated readings. Two items were left open in
work package 11: a rule that integrates polynomials of degree six and seven
exactly (the covariance of a map of degree three is then exact), and
correlation builders whose length scale or metric changes with the position.

No source was read for this change. The rule is derived here from the moment
equations of a fully symmetric rule. The Gibbs form of the squared-exponential
correlation with an input-dependent length scale is classical and was not read;
what is derived here is the Gram-matrix identity that makes it positive
semidefinite. Gaussian conditioning and Isserlis' pairing formula are classical
and were not read; both are checked in the tests by independent routes.

## Decision

1. **A new module `measurement.estimation.cubature_seventh_degree` (layer 5)**, standard
   library only:
   - `seventh_degree_rule`, `SeventhDegreeRule`: a rule without a centre on
     two axis orbits, the pair orbit `+-s e_i +- s e_j` and the triple orbit
     `+-t e_i +- t e_j +- t e_k`, with `s^2 = (n + 4) / 2`,
     `t^2 = (n + 4) / 3` and the axis radii from a two-atom moment problem
     solved in exact rational arithmetic [EQ-MEAS-FUS-090];
   - `cubature7_expectation`, `cubature7_transform`, `Cubature7Moments`: the
     mean, covariance and cross-covariance of a nonlinear image of a Gaussian
     [EQ-MEAS-FUS-091].
2. **A new module `measurement.inference.nonstationary_correlation` (layer 5)**, standard
   library only, importing the scaling and the positive-definiteness check of
   `measurement.inference.correlation_builders` without changing it:
   - `gibbs_correlation`, `gibbs_covariance`, `squared_exponential_correlation`:
     the squared-exponential correlation with a length scale that is a
     function of the position (one number or one per coordinate) and the
     stationary builder it reduces to [EQ-MEAS-FUS-092];
   - `warped_correlation`, `warped_covariance`: a stationary squared-exponential
     or exponential correlation of warped inputs [EQ-MEAS-FUS-093];
   - `gaussian_field_posterior`, `FieldPosterior`: the posterior mean and
     covariance of a Gaussian field at all its points given noisy readings at
     some of them [EQ-MEAS-FUS-094].
3. **The family parameter is fixed.** The three mixed-moment equations leave one
   free radius; the member `t^2 = (n + 4) / 3` is used because it gives a real
   rule for `n = 1` to `6` (and above) with simple rational pair and triple
   radii and weights. Other members are not offered.
4. **One dimension is the Gauss-Hermite rule.** With no pair or triple orbit
   the two axis orbits are the four-point rule; there is no separate code path.
5. **Positive definiteness is checked, not assumed.** Both builders return the
   covariance `D C D + diag(v)` and refuse it when a Cholesky factorization
   fails, as the stationary builders do.

## Consequences

- The rule has `4 n + 2 n (n - 1) + 4 n (n - 1) (n - 2) / 3` points (4, 12,
  32, 72, 100 and 244 for `n = 1 .. 6`; the pair orbit has weight zero at
  `n = 5` and is omitted). The tensor Gauss-Hermite rule with four nodes per
  dimension, which is also exact to degree seven, has 4096 points at `n = 6`
  against 244 here.
- The weights are positive for `n <= 5` and the pair weight is negative from
  `n = 6`. The outermost axis nodes lie far out (squared radius 24 at `n = 4`,
  51.4 at `n = 5` and 96.9 at `n = 6`, weights of order `1e-4` to `4e-6`), so a
  map that is large or undefined far from the mean can make the rule poor; the
  fifth-degree rule has a radius `sqrt(n + 2)` and does not have this property.
- A covariance computed with negative weights can be indefinite; `cubature7_transform`
  returns it as computed and adds no noise.
- The exactness is for polynomials: the covariance of a map is exact when the
  products of its components have degree at most seven. For smooth non-polynomial
  maps the rule is more accurate than the fifth-degree rule in the mean in the
  tested case but not systematically in the covariance.
- Where the length scale is short the Gibbs correlation between readings a
  fixed distance apart is small, and the matrix is then close to diagonal there;
  the Cholesky check refuses a matrix that is not positive definite and the
  caller adds an independent variance.
- A warp that compresses the inputs (a bounded or flat map) gives a numerically
  singular but semidefinite matrix.
- A length scale that is estimated, random or defined on a graph, a Gibbs
  kernel for the Matern family, a warp with fitted parameters, a filter or a
  smoother on the degree-seven rule, and rules of degree nine or more are not
  provided.

## Verification evidence

`tests/test_measurement_cubature7_nonstationary.py` (no roadmap fixture,
oracles recomputed in the tests; 32 tests, about 12 s plus the package import):

- Exactness: every monomial of total degree at most seven equals the exact
  Gaussian moment for `n = 1 .. 6` (8, 36, 120, 330, 792 and 1716 monomials,
  largest relative error 2.4e-15); the seven even monomial classes also hold for
  `n = 7 .. 12` (1e-11 relative). At degree eight the largest monomial error is
  24.0, 6.0, 24.6, 91.7, 264 and 603 for `n = 1 .. 6` (in one dimension the rule
  gives 81 for `E x^8 = 105`); odd monomials of degree nine and eleven vanish.
- Structure: 4, 12, 32, 72, 100 and 244 points, weights summing to one to
  1e-15, negative weights only from `n = 6`, pair radius `(n + 4) / 2` with
  weight `2 (5 - n) / (n + 4)^3` and triple radius `(n + 4) / 3` with weight
  `27 / (8 (n + 4)^3)`. For `n = 1` the nodes and weights equal the four-point
  Gauss-Hermite rule (difference 0 and 1.4e-17) and the closed form
  `+-sqrt(3 +- sqrt 6)`.
- Propagation: `E u^6`, `E u^4 v^2` and `E u^3 v^3 + u` of two linear forms with a
  non-diagonal covariance and a non-zero mean equal Isserlis closed forms to
  1e-12; a linear map gives `A m`, `A P A'` and `P A'` to 1e-12; the covariance
  and cross-covariance of a cubic map in three dimensions equal 16-node tensor
  quadrature (5.1e-15 relative) where the fifth-degree rule misses by 5.8. A
  smooth nonlinear map has mean errors 2.2e-6, 6.8e-4 and 4.7e-4 against the
  tensor rule (fifth-degree rule 4.7e-4, 5.6e-3 and 1.1e-2). A scalar nonlinear
  mean is 1.04304 against 1.04372 (tensor) and 1.04471 from 150000 seeded draws
  (standard error 0.00372, -0.45 standard errors).
- Gibbs correlation: a constant length equals the stationary builder and
  `stats.processes.CovarianceKernel` (nine layouts, 1.1e-16) and the anisotropic
  closed form; lengths 1 and 3 at distance 2 give `sqrt(0.6) exp(-0.4)`; a
  trapezoidal integral of the product of two normal densities equals the closed
  form (2.2e-16); in two dimensions it is the Hadamard product of two
  one-dimensional matrices; sixty random layouts factor by Cholesky with
  smallest eigenvalue 0.218.
- Warped correlation: the identity warp equals both stationary builders, `x^3`
  and `(cos x, sin x)` equal their closed forms (1e-12); 45 random layouts and
  three warps are semidefinite (above -1e-12), the injective ones factor with
  smallest eigenvalues 2.5e-3 and 8.5e-4.
- Field posterior: under the Gibbs and the warped prior the posterior equals the
  information form (largest differences 5.6e-16 and 7.7e-15 in the means, 9.0e-16
  and 9.5e-16 in the covariances) and scalar updates in two orders (9.9e-15 at
  most); in 400 seeded draws the 95 % intervals cover in 0.953 and 0.947 (Monte
  Carlo standard errors 0.0055 and 0.0062); a short length scale gives a midpoint
  variance 0.745 against 0.0029 for a long one.
