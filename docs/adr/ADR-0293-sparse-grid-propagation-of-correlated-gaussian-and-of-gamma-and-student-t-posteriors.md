# ADR-0293: Sparse-grid propagation of correlated Gaussian posteriors and of gamma and Student t posteriors

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`uq.bayesian.correlated` (ADR-0259) propagates a Gaussian joint posterior by
a tensor Gauss-Hermite rule whose cost is `n^m`, so it stops at three inputs.
`uq.sparse_grid.posteriors` (ADR-0279) reduces the cost for four or more
inputs, but only for independent normal and uniform posteriors. A joint
posterior of four to eight correlated inputs (a calibration with several
coefficients, a shared reference) had no quadrature route, and the posteriors
of a variance or a rate (gamma) and of a mean from few readings (Student t)
had no sparse-grid route.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. The Smolyak combination, the Golub-Welsch
eigenvalue construction of Gauss rules and the three-term recurrence of the
gamma polynomials are classical and were not read.

## Decision

1. **New module `uq.sparse_grid.correlated` (layer 2)**, standard library only,
   built on `uq.bayesian.correlated`, `uq.sparse_grid.posteriors` and
   `uncertis.numerics.linalg` without changing them, and exported from `uncertis.uq`:
   - `correlated_sparse_grid_rule` and `propagate_correlated_sparse_grid`: the
     rule of `d` standard normal inputs mapped by `x = m + A z` with
     `A A' = S`, `A` the lower Cholesky factor or the symmetric square root;
     exact for every polynomial of total degree at most `2 L + 1` in the
     original variables [EQ-MEAS-GUM-090];
   - `gauss_laguerre_rule` and `GammaPosterior`: the generalized
     Gauss-Laguerre rule of the gamma law as the eigenvalues of the Jacobi
     matrix of its recurrence, Newton-polished, with Christoffel weights
     [EQ-MEAS-GUM-091];
   - `StudentTPosterior`: the t law as the normal scale mixture
     `c + s Z / sqrt(lambda)`, `lambda ~ Gamma(nu / 2, rate nu / 2)`, using two
     latent dimensions of the grid [EQ-MEAS-GUM-092];
   - `mixed_sparse_grid_rule` and `propagate_mixed_sparse_grid`: the Smolyak
     combination over the latent dimensions of independent normal, uniform,
     gamma and t inputs, with nodes mapped to the inputs and merged
     [EQ-MEAS-GUM-093].
2. **The result type is the existing one.** Both propagations return
   `uq.sparse_grid.posteriors.SparseGridOutput` and the rules return
   `SparseGridRule`, so a negative weighted variance is reported as it is with
   a NaN standard deviation, as before.
3. **The t rule is an approximation, and says so.** `1 / sqrt(lambda)` is not
   a polynomial, so no degree of exactness is claimed for a t input; the error
   falls with the level and is checked against the closed second moment, an
   independent integral of the density and seeded sampling. The moments of
   order `nu` and above of a t law do not exist, and a model that needs them is
   not resolved at any level.
4. **A rule cached under `functools.cache` must not skip validation.**
   `gauss_laguerre_rule` validates its arguments and then calls a cached
   helper, because a cached public function would return the result for `1`
   when called with `True` and for `2` when called with `2.0`. (The existing
   `gauss_hermite_rule` is cached on its public signature and is not changed
   here.)
5. **A symmetric square root with a negative eigenvalue is refused.** An
   eigenvalue below `-1e-10` of the largest one raises `ValueError`; smaller
   negative values are taken as zero.

## Consequences

- Four to eight correlated inputs cost 9 to 3905 evaluations (levels 1 to 4,
  four to eight inputs) instead of `n^m`; the choice between the Cholesky
  factor and the symmetric root changes the nodes but not the integral of any
  polynomial of the stated degree, and for a smooth non-polynomial model the
  two agree to the resolution of the level.
- A gamma posterior of a positive input (a variance, a rate, a duration) can
  be propagated together with normal and uniform inputs, exactly for
  polynomials of the stated degree.
- A Student t posterior is available at the price of two latent dimensions
  and a slow, algebraic convergence for a heavy tail (error 2.6e-4 at level 12
  for `nu` = 5 against 6.7e-6 at level 10 for `nu` = 12).
- Correlated gamma or t inputs (a joint posterior that is not Gaussian) are
  not covered: the inputs of `propagate_mixed_sparse_grid` are independent.
- Not covered: a copula or a transformation that makes non-Gaussian inputs
  correlated, nested rules and adaptive refinement, and an error estimate
  other than the comparison of two levels.

## Verification evidence

`tests/test_uq_sparse_grid_extended.py` (no roadmap fixture):

- Correlated Gaussian inputs, seven cases (`d`, `L` = 4, 1; 4, 2; 5, 2; 6, 2;
  8, 1; 8, 2; 5, 3; 9 to 241 nodes): all 3119 monomials of total degree at most
  `2 L + 1` against the exact moments of `N(m, S)` in rational arithmetic
  (Stein recursion, a route that shares nothing with the whitened rule), both
  factors, largest error 9.8e-14 relative to `max(|exact|, 1)`; weights add up
  to one within 1e-13; at degree `2 L + 2` the largest error is 0.87, 3.4 and
  8.6 for 4, 1; 5, 2; 6, 2.
- Linear model of eight correlated inputs against `c' m` and `c' S c`, levels
  1 to 3: 2.1e-14. Cubic model of three correlated inputs against
  `propagate_correlated_quadrature` of order 4 (mean and standard deviation,
  both factors): 1.4e-15. Diagonal covariance with one zero spread against
  `propagate_sparse_grid` for a non-polynomial model of five inputs, levels 2,
  3, 4 and both factors: 1.6e-14. Identity covariance: nodes and weights equal
  those of `sparse_grid_rule` to 1e-13. Both factors give the same mean and
  variance of a cubic model of six correlated inputs (1e-12).
- Eight correlated inputs at level 4 (3905 nodes): mean 2.125123 and variance
  0.0603462 against 100 000 seeded draws (seed 20261203), -0.34 and -0.16
  standard errors; level 0 is more than four standard errors away; levels 2, 3
  and 4 settle (difference of the means below 1e-5).
- Gauss-Laguerre rule: exact moments `E[G^k]`, `k <= 2 n - 1`, for shapes 0.5,
  1, 2.5, 7, 20 and orders 1, 2, 3, 5, 9, 13: 1.1e-15; positive ordered nodes
  and weights; the two-point rule of the exponential law `2 -+ sqrt 2`,
  `(2 +- sqrt 2) / 4` to 1e-14; degree `2 n` not exact; `E cos(G)` of shape 3.2
  with 30 nodes against a composite Simpson integral of the density: 4.5e-14;
  refusals of order and shape (including `True` and `2.0`).
- Mixed inputs, four cases of two to five gamma, normal and uniform inputs at
  levels 2 and 3: all 744 monomials of total degree at most `2 L + 1` against
  exact moments, 1.5e-15, and not exact at `2 L + 2` (above 1e-6). Normal and
  uniform inputs only: nodes equal and weights within 1e-13 of
  `sparse_grid_rule`. Product of three gamma inputs: mean and variance 2.1e-16
  from the closed forms. Sum of four gamma inputs with a common scale: mean and
  variance to 1e-13.
- Student t input: the mean of a linear model is the location (1e-13); the
  second moment `nu / (nu - 2)` at `nu` = 30 has relative error falling with
  the level, 1.0e-7 at level 12; `exp(-(x - 0.5)^2 / 2)` against a composite
  Simpson integral of the density (200 000 panels): error 1.4e-4 at level 4 and
  6.7e-6 at level 10 for `nu` = 12, 2.6e-4 at level 12 for `nu` = 5; `nu` =
  4000 within 4.9e-6 of the normal input; zero scale is the constant; a model
  of a t, a normal and a gamma input at level 8 (8061 nodes) against 200 000
  seeded draws: 0.92 and -1.45 standard errors, level 0 more than four
  standard errors away.
- Refusals: gamma and t parameters, level and input-count limits, an input
  that is not a posterior, more than twelve latent dimensions, a model value
  that is not finite, a factor name other than the two, a negative level.
