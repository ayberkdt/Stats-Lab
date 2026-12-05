# ADR-0323: Sparse-grid propagation of beta and lognormal posteriors

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`uq.sparse_grid.posteriors` (ADR-0279) and `uq.sparse_grid.correlated`
(ADR-0293) propagate independent normal, uniform, gamma and Student t input
posteriors through a model on a Smolyak sparse grid. The posterior of a
fraction or a proportion known to lie in a range (a beta law on `[a, b]`) and
the posterior of a positive input with a multiplicative spread (a lognormal
law) had no route.

No source was read for this change. The Smolyak combination, the
Golub-Welsch construction of Gauss rules and the Jacobi recurrence are
classical and were not read. The substitution of the Jacobi recurrence to the
unit interval, the latent mapping and
the exactness statements are derived here and checked by independent routes in
the tests.

## Decision

1. **New module `uq.sparse_grid.beta_lognormal` (layer 2)**, standard library
   only, built on `uq.sparse_grid.posteriors` and `uq.sparse_grid.correlated`
   without changing them, and exported from `uncertis.uq`:
   - `beta_recurrence`, `beta_gauss_rule`, `BetaPosterior`: the Gauss rule of
     the `Beta(alpha, beta)` law as the eigenvalues of the Jacobi matrix of its
     monic recurrence, Newton-polished, with Christoffel weights
     [EQ-MEAS-GUM-130];
   - `beta_rule_moment_error`: the diagnostic that returns the largest
     relative error of the moments up to degree `2 n - 1` and the relative
     error of the variance of the rule;
   - `LognormalPosterior`: `exp(m + s Z)` with the Gauss-Hermite rule of `Z`
     [EQ-MEAS-GUM-131];
   - `beta_lognormal_sparse_grid_rule` and
     `propagate_beta_lognormal_sparse_grid`: the Smolyak combination over the
     latent dimensions of independent beta, lognormal, normal, uniform, gamma
     and Student t inputs, nodes mapped to the inputs and merged
     [EQ-MEAS-GUM-132].
2. **The mixing is complete.** The existing `NormalPosterior`,
   `UniformPosterior`, `GammaPosterior` and `StudentTPosterior` are reused
   unchanged, so all six kinds mix freely (at most ten inputs, twelve latent
   dimensions). The result types are the existing `SparseGridRule` and
   `SparseGridOutput`; a negative weighted variance is reported with a NaN
   standard deviation, as before. The module imports the private helpers
   `_output`, `_hermite`, `_legendre`, `_indices` and `_check_level` of the
   two existing modules, as `uq.sparse_grid.correlated` already imports those
   of `uq.sparse_grid.posteriors`.
3. **What the lognormal rule is exact for.** The Gauss-Hermite rule in the log
   is exact for every polynomial of total degree at most `2 L + 1` in the
   **logs** of the inputs, not in the inputs: `x^r = exp(r m + r s z)` is not a
   polynomial in `z`. The moments `E[X^r] = exp(r m + r^2 s^2 / 2)` are
   approximated with an error that falls with the level and depends on `r s`
   only (relative error), so a model with a high power of a lognormal input
   with a large log spread needs a high level (measured table below).
4. **Shapes are refused outside `[1e-3, 1e5]`.** A shape that is not positive
   and finite is refused (a bool or a non-real value raises `TypeError`, as
   for the other input kinds, a value that is not finite or out of range
   raises `ValueError`). Shapes outside `[1e-3, 1e5]` are refused too, as a
   conservative choice: the loss of accuracy is one-sided (below) and the
   symmetric range also refuses accurate pairs such as `(1e7, 1e7)` and
   `(1e-8, 1e8)` in the variance, and its lower end is about three decades
   stricter than the measurements need. The recurrence adds `alpha` to the
   integer `k - 1` and treats `k = 0` and `k = 1` by their cancelled forms.
5. **A cached rule does not skip validation.** `beta_gauss_rule` validates its
   arguments and then calls a cached helper (as `gauss_laguerre_rule`), so
   `True` and `2.0` are not taken for `1` and `2`.

## Consequences

- A beta input (a proportion, a utilisation, a fraction between two limits)
  and a lognormal input (a positive quantity with a multiplicative spread)
  can be propagated together with the earlier kinds: exactly for polynomials
  of total degree at most `2 L + 1` in beta, normal, uniform and gamma
  inputs, approximately for lognormal and Student t inputs.
- The rule loses accuracy when `beta` is much smaller than `alpha` (measured
  with `beta_rule_moment_error`, below): the nodes crowd near `u = 1` within
  the standard deviation `sqrt(alpha beta) / s^1.5`, where doubles are spaced
  1.1e-16. The raw moments hide the loss for a law concentrated there, the
  variance shows it.
- Correlated beta or lognormal inputs are not covered (a copula or a
  transformation); nested rules, adaptive refinement and an error estimate
  other than the comparison of two levels are not covered; shape parameters
  outside `[1e-3, 1e5]` and a beta rule of more than 40 nodes are refused.

## Verification evidence

`tests/test_uq_sparse_grid_beta_lognormal.py` (no roadmap fixture, 23 tests,
about 12 s under pytest including the package import, 6 s under Python 3.11):

- Recurrence: nine coefficients at six shape pairs (1, 1), (2, 3),
  (0.5, 0.5), (2.5, 1.75), (5.25, 0.75), (12, 7.5) against the Stieltjes
  procedure on the exact rational moments, largest relative difference
  2.2e-16.
- Beta rule: 384 monomials of degree at most `2 n - 1` for `n` = 1, 2, 3, 5,
  8, 13 and the six shape pairs against the exact moments
  `prod (alpha + i) / (alpha + beta + i)`, largest relative error 2.9e-15; the
  degree `2 n` is not exact for `n` up to 5 (smallest relative error 1.2e-7,
  asserted above 1e-8); nodes inside `(0, 1)`, positive weights adding up to
  one within 1e-14; the two-point rule of the uniform law
  `1/2 -+ sqrt(3)/6` to 1e-14; swapping the shapes mirrors the nodes (1e-13);
  refusals of shapes (not positive, nan, inf, below 1e-3, above 1e5, bool),
  orders (0, 41, -1, a float, bool), reversed ends and negative log spread.
- Accuracy diagnostic: over the 81 shape pairs of `{1e-3, 1e-2, 0.1, 1, 10,
  1e2, 1e3, 1e4, 1e5}` and orders 2, 3, 5, 8, 10, 15, 20, 30, 40 the largest
  relative error of the moments is 6.9e-12 (at `alpha = 1e-3`, `beta = 1e5`,
  order 20) and that of the variance 1.9e-10 (at `alpha = 1e5`,
  `beta = 1e-3`, order 40). Outside the range, with the limits lifted in a
  scratch run, the loss is one-sided: the variance error is 0.11 at
  `(1e8, 1e-8)` and 71 at `(1e9, 1e-9)` but 3.7e-16 and 1.8e-16 at the
  mirrored pairs, 3.5e-14 at `alpha = beta = 1e7` (order 40);
  `alpha = beta = 1e-15` has a raw moment error of 4.9e-10 at order 40
  (`1e-20`: 2.8e-6) and `alpha = beta = 1e-6` 8.6e-14. Against the same
  Jacobi matrix evaluated with 60 digits (mpmath, a scratch run, the test
  suite does not use it) the largest absolute node error is 1.1e-16 at
  `(1e5, 1e-3)` and 5.6e-17 at `(1e-3, 1e5)` (order 20), and 4.2e-15 at
  `(1e8, 1e-8)` against 7.5e-18 at `(1e-8, 1e8)` (order 12): the data do not
  separate the rounding of the nodes from the error of the eigenvalue solver.
  `alpha = beta = 1e-300` raised `ZeroDivisionError` and shapes of `1e200`
  `OverflowError` in the first versions. The test asserts below 1e-9 at the
  corners of the range, orders 3, 10 and 40, as a guard on the accepted range
  (it is not a check of the recurrence form; the Stieltjes comparison is).
- Beta `(1, 1)` against the uniform rule: the one-dimensional rules at levels
  0 to 6 within 8.9e-16 in nodes and weights, and a non-polynomial model of
  four inputs with 41 and 137 nodes (levels 2 and 3) with the same number of
  evaluations and mean and variance within 1.7e-16 and 1.1e-15 of
  `propagate_sparse_grid`.
- Polynomial models: the cubic `1 + 2 x1 x2 - x3^2 + x1 x2 x3` of three beta
  inputs on different ranges has exact mean -18.2667 and variance 38.3228
  (rational arithmetic); the sparse mean is within 4.4e-16 at levels 1 to 4,
  the variance within 3.3e-16 at level 3 and 1.8e-15 at level 4, and wrong at
  levels 1 and 2 (relative error 0.050 and 4.8e-4, asserted above 1e-3 at
  level 1). Three mixed cases of two to four beta, normal, gamma and uniform
  inputs at levels 2 and 3 (30, 27 and 43 nodes): 218 monomials of total
  degree at most `2 L + 1` against exact moments, largest error 8.5e-16, and
  degree `2 L + 2` not exact (4.5e-4, 0.35, 0.018). The product of a beta, a
  normal and a gamma input has mean and variance within 2.2e-16 of the
  independence formulas.
- Lognormal: `E[X^r]` against `exp(r m + r^2 s^2 / 2)`, `m` = 0.3, `s` = 0.5,
  relative error by level 0, 2, 4, 6, 8: `r` = 1 (`r s` = 0.5) 1.2e-1,
  1.2e-4, 3.0e-8, 3.3e-12, 1.5e-16; `r` = 2 (`r s` = 1) 3.9e-1, 6.4e-3,
  2.5e-5, 4.4e-8, 4.4e-11; `r` = 4 (`r s` = 2) 8.6e-1, 1.9e-1, 1.2e-2, 3.3e-4,
  5.2e-6. The test asserts a strict fall with the level while above 1e-14, the
  ordering in `r s` at every level and the level-8 and level-4 bounds. The
  relative error is the same for `(r, s)` = (1, 1) and (2, 0.5) to 1e-12 (it
  depends on `r s`). `(ln X)^k` is exact for `k <= 2 L + 1` (levels 1 to 3,
  1.1e-16 to 2.2e-16) and not at `2 L + 2` (relative error 0.12, 0.094,
  0.058); `ln x1 ln x2 + (ln x3)^2` of three lognormal inputs at level 4 has
  mean and variance within 0 and 5.6e-16 of the Gaussian-moment closed forms
  (165 nodes). One dimension equals the Gauss-Hermite rule mapped by `exp`
  (1e-13); zero spread is the constant; a node beyond the double range is
  refused.
- Four mixed inputs (beta `(2, 5)` on `[0, 2]`, lognormal `(0.1, 0.4)`, gamma
  `(3, 0.5)`, normal `(1, 0.3)`; `exp(-x1 x2 / 2) sin(x3) + sqrt(1 + x4^2)`):
  level 7 (5346 nodes) mean 1.945008 and variance 0.126596 against 200 000
  seeded draws (seed 20261203, mean 1.945206 with standard error 8.0e-4,
  variance 0.127701 with standard error 5.5e-4 from the sample fourth moment):
  -0.25 and -2.0 standard errors, inside the asserted four; level 6 and 7 means
  differ by less than 1e-4; level 0 (mean 2.14162, variance 0) is more than 200
  standard errors away in both. A Student t input mixed with a beta and a
  lognormal input has the linear mean exact (1e-13).
- Python 3.11 and 3.12 results agree (the 23 tests pass on both; the guide
  block gives the same values).
