# ADR-0331: Correlated non-Gaussian input posteriors through a Gaussian copula on the sparse grid

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

The sparse-grid modules of `uncertis.uq` propagate independent inputs of the
normal, uniform, gamma, Student t, beta and lognormal kinds
(`sparse_grid_posteriors`, `sparse_grid_extended`,
`sparse_grid_beta_lognormal`) and correlated Gaussian inputs
(`correlated_sparse_grid_rule`). Inputs with such marginal posteriors that are
dependent had no route: the correlation of a non-Gaussian input is not a
parameter of its law. Work package 03 of the measurement roadmap asks for the
simplest dependence structure that keeps every marginal exactly: a Gaussian
copula with a correlation matrix `R`.

## Decision

1. **New module `uq.sparse_grid.copula` (layer 2)**, standard library only,
   reusing and leaving unchanged the three sparse-grid modules:
   - `copula_input_value` and `correlation_cholesky_factor` [EQ-MEAS-GUM-140]:
     `w ~ N(0, I)`, `z = L w` with `L L' = R`, `x_i = F_i^-1(Phi(z_i))`. A
     normal input is `m + s z` and a lognormal input `exp(m + s z)`; the uniform,
     gamma, beta and Student t inputs use `quantile` of the existing
     `uncertis.stats.distributions` classes for `z <= 0` and `isf` at `Phi(-z)` for
     `z > 0`, so no new inverse CDF and no new inversion is written. A matrix is
     refused if it is not of the size of the inputs and square, has a NaN or
     infinity, a diagonal entry farther than `1e-12` from one, an asymmetry above
     `1e-12`, or a squared Cholesky pivot not above `1e-10` (a stated threshold,
     not a property of the mathematics).
   - `copula_sparse_grid_rule` and `propagate_copula_sparse_grid`
     [EQ-MEAS-GUM-141]: the Smolyak rule of `d` independent standard normal
     variables (Gauss-Hermite in each `w_j`) mapped as above, with the weights of
     the rule in `w`.
   - `copula_spearman_rho` and `copula_correlation_from_spearman`
     [EQ-MEAS-GUM-142]: `rho_S = (6 / pi) asin(r / 2)` and its inverse, classical
     and already EQ-MOD-COPULA-FIT-001, re-derived here from the orthant
     probability.
2. **What the rule is exact for.** Every polynomial in `w` of total degree at
   most `2 L + 1` is integrated exactly, hence every polynomial in `z`. A model
   that is a polynomial in the inputs is therefore integrated exactly **only when
   every input is normal**. For every other marginal `F^-1(Phi(z))` is not a
   polynomial in `z` (a normal distribution function for the uniform input,
   inverse distribution functions for the gamma, beta and Student t inputs, an
   exponential for the lognormal input), so the rule is an approximation whose
   error falls with the level. The independent modules, which integrate the
   native variable of each family, are exact for polynomial models of uniform,
   gamma and beta inputs and this rule is not. For a Student t input both are
   approximations (the independent rule is a scale mixture in two dimensions,
   this one is one dimension), and the lognormal input is the same rule in both.
   The copula keeps every marginal law exactly; the rule approximates its
   moments.
3. **Student t inputs need more than two degrees of freedom** (a finite
   variance) and take one dimension here (the inverse CDF), not the two of the
   scale mixture of the independent module.
4. **Only the Gaussian copula is provided.** Other dependence structures (a
   Student t copula, Archimedean and vine copulas, tail dependence) are not.

## Consequences

- With `R = I` the rule equals the independent rules of the existing modules
  for normal and lognormal marginals (the same rule) and **differs** from them
  for the uniform, gamma, beta and Student t marginals. For uniform, gamma and
  beta the existing modules are exact for polynomial models and this rule
  converges to the same integral with the level; for Student t both are
  approximations of the same integral. The roadmap check "with `R = I` the result equals the
  independent propagation within 1e-12" therefore holds for normal and lognormal
  marginals only; for the others the difference is measured (below), not
  asserted to be zero.
- The convergence with the level is slow for a bounded map: the variance of a
  uniform input has relative error 1.6e-1, 4.7e-3 and 3.6e-5 at levels 2, 6 and
  12, and the product of two distribution functions behind the Spearman check
  has error 3.3e-2 and 3.4e-5 at levels 4 and 12 (r = -0.6). Level 12 is the
  largest level of the family. The error of a given model is not known in
  advance: compare two or three levels, as for the lognormal input.
- A near-singular correlation matrix is decided by the pivot threshold `1e-10`
  and by rounding near it. The tests pin the threshold at a factor of 100 on each
  side (a squared pivot of 1e-8 accepted, 1e-12 refused) and the symmetry
  tolerance `1e-12` at a factor of 1e3 and 10 (an asymmetry of 1e-9 refused,
  1e-13 accepted); they do not rely on a matrix at the threshold itself.
- A Student t input with `2 < nu <= 4` has a finite variance but no finite
  moment of order `nu` and above, and the rule still returns a number: use a
  model whose moments exist.
- The Student t refusal at `nu <= 2` is this module's choice (a finite variance
  is required); the quantile functions accept any positive `nu`.
- The Cholesky ordering of the inputs does not change the marginals but changes
  the nodes, so the result for a non-polynomial model differs between orderings
  by the quadrature error (not tested).
- A copula fixes the dependence of the normal scores, not the Pearson
  correlation of the inputs, which depends on the marginals (not given in
  closed form here): for gamma `(3, 0.5)` and beta `(2, 5)` on `[0, 4]` at
  `r = 0.6` it is 0.584608 (a tensor Gauss-Hermite rule of order 16 built from
  the distribution classes, asserted in the tests). The rank correlation is the
  quantity the matrix controls.
- `copula_spearman_rho` and `copula_correlation_from_spearman` duplicate
  `uq.modeling.spearman_to_latent_correlation` (EQ-MOD-COPULA-FIT-001): `uq` is
  layer 2 and `uq.modeling` layer 3, so `uq` cannot import it, and a test checks
  that the two agree to 1e-15.
- A hybrid construction (native one-dimensional rules for inputs with a zero row
  of `R`, Hermite scores for the correlated ones) would meet the `R = I`
  equality for every marginal, but the result would jump by the quadrature error
  when an off-diagonal entry moves from zero to a tiny value, and a Student t
  input would change between one and two dimensions. It was not built.
- The `isf` branch keeps the relative accuracy of the upper tail for the gamma
  and Student t inputs; near the end of a beta or uniform range only absolute
  accuracy is possible in doubles, which does not matter for the moments.

## Verification evidence

`tests/test_uq_sparse_grid_copula.py` (no roadmap fixture, so no `FX-`
identifier). Every number below is from a command run for this record.

- Round trip `F(x(z)) = Phi(z)` on `z = -7, -6.9, ..., 7`: largest relative error
  2.6e-14 (gamma `(2, 1.5)`), 6.1e-11 (beta `(2, 5)` on `[-1, 3]`) and 6.6e-15
  (Student t `(1, 0.5, 8)`), asserted below 1e-9; the normal and lognormal maps
  are the exact expressions.
- Check 1 (`R = I`): normal and lognormal marginals against
  `propagate_beta_lognormal_sparse_grid` and `propagate_sparse_grid`, the same
  evaluation counts and mean and variance differences 0.0 at levels 2, 3 and 5,
  asserted within 1e-12. Gamma `(3, 0.5)` with beta `(2, 5)` on `[0, 4]` and
  the polynomial model `1 + a + b / 2 + 0.3 a b + 0.1 a^2`: the independent rule
  gives the exact mean 3.885714 and the copula rule differs by 3.0e-3, 2.0e-4,
  8.5e-7 and 2.3e-9 at levels 1, 2, 4 and 8 (variance 0.59, 2.7e-2, 4.8e-6 and
  1.1e-8).
- Check 2 (all-normal marginals, three correlated inputs, a non-polynomial
  model, levels 2, 3 and 5): equal to `propagate_correlated_sparse_grid` with
  differences 0.0 and equal evaluation counts, asserted within 1e-12.
- Exactness in the scores: the mean of `g^p`, `g` a linear form of three
  correlated normal inputs, equals the Gaussian moment `(p - 1)!! v^(p / 2)` at
  level 3 for `p = 6` (relative error 4.8e-16), differs by 0.48 for `p = 8` at
  level 3, and agrees at level 4 for `p = 8` (3.5e-16); the variance of `g^3` is
  exact at level 3.
- Check 3, linear models. Normal marginals: the closed form `c' S c` at level 1
  within 1e-12 and a seeded simulation (6000 draws) within -0.63 and -0.69
  standard errors for the mean and variance, the variance of independent inputs
  (3.0 against 1.0) being far away. Gamma `(3, 0.5)`, beta `(2, 5)` on `[0, 4]`
  and Student t `(1, 0.5, 8)` with correlations 0.6, -0.3 and 0.4: the mean error
  against the closed marginal means is 1.9e-4 at level 3 and 3.7e-8 at level 5,
  and 1500 seeded draws give z-scores +1.13 for the mean and -0.51 for the
  variance (rule 0.540558, simulation 0.551388, standard error 2.1e-2); the
  variance of independent inputs is 122 standard errors away. Lognormal `(0.2,
  0.3)`, uniform `[1, 3]` and normal `(-1, 0.7)`: mean error 9.7e-8 at level 3
  and 8.9e-16 at level 6, and 8000 draws give z-scores -0.35 and +0.28
  (variance 0.895390 against 0.891289); independent inputs are 79.7 standard
  errors away. The sampler is written in the test (`random.Random` and
  `statistics.NormalDist`) and shares no code with the module.
- Error by level for non-polynomial maps (one input): the mean of the gamma
  `(2, 1.5)` input 1.9e-3, 1.0e-4, 1.4e-6, 4.7e-9 and 1.9e-11 at levels 1, 2, 4,
  6 and 12 (not monotone: 5.5e-7 at level 3 against 1.4e-6 at level 4, and
  4.7e-9 at level 6 against 8.2e-9 at level 7), its second moment 5.3e-4, 9.3e-8 and 1.3e-11 at
  levels 2, 6 and 12, and the variances of the gamma, beta, uniform and Student
  t `(1, 0.5, 8)` inputs at levels 1, 2, 4, 6, 8 and 12:
  gamma 1.6e-1, 2.0e-3, 9.0e-7, 3.0e-7, 6.2e-9, 3.5e-11; beta 8.4e-2, 6.7e-3,
  2.7e-5, 2.7e-7, 1.5e-8, 7.6e-11; uniform 4.0e-1, 1.6e-1, 2.7e-2, 4.7e-3,
  8.8e-4, 3.6e-5; Student t 1.5e-1, 2.2e-2, 4.6e-4, 9.6e-6, 2.0e-7, 8.7e-11. The
  mean of `x1 x2` for gamma `(3, 0.5)` and beta `(2, 5)` on `[0, 4]` with
  correlation 0.6 against a tensor Gauss-Hermite rule of order 16 (2.037740,
  within 4.4e-16 of order 24): 4.2e-4, 1.9e-6, 5.9e-8 and 1.8e-9 at levels 2, 4,
  6 and 8 (independent inputs give 1.714286).
- Check 4 (Spearman, `r = 0.7`, relation 0.682911, `r` itself being 0.017 away):
  ten batches of 6000 seeded draws of the scores give the mean rank correlation
  0.680837 with standard error 2.5e-3, -0.82 standard errors from the relation
  and -7.6 from `r`; the ranks of increasing functions of gamma and Student t
  draws equal those of the scores to 1e-12; the sparse-grid rule applied to
  `F_1(x_1) F_2(x_2)` gives `12 E[...] - 3` within 3.4e-5, 5.1e-6 and 4.5e-5 of the
  relation for `r` = -0.6, 0.2 and 0.7 at level 12 (3.3e-2, 1.2e-2 and 3.5e-2 at
  level 4), and 4.5e-5 for a gamma with a Student t marginal at `r = 0.7`.
- Check 5 (refusals): a diagonal entry 1.0000001 or 2, an asymmetric matrix, a
  singular matrix (`r = 1`), a matrix with `r = 1.5`, an indefinite
  three-by-three matrix, NaN, infinite, boolean and string entries, a matrix of
  3 rows for 2 inputs and of 2 rows for 3 inputs, a ragged and a non-square
  matrix, an empty matrix, a level outside 0 to 12 (and a boolean or float
  level), no inputs, eleven inputs, a float as an input, a Student t input with 2
  degrees of freedom, a NaN model value and a lognormal value beyond `exp(700)`.
- Fault injection: eleven edits of the module, each made on a copy and run
  against the test file, and ten of them failed at least one test: the sum over
  the wrong triangle of `L`, the transpose of `L`, `asin(r)` for `asin(r / 2)`,
  the gamma rate taken as the scale, a dropped Student t scale, a normal score
  damped by 1 %, a wrong width of the beta range, swapped tail branches of the
  beta map and of the uniform map, and a pivot test loosened to `-1`. The edit
  that no test detects replaced the symmetrised entry `(R_ij + R_ji) / 2` by
  `R_ij`, which changes the factor by at most the stated symmetry tolerance
  `1e-12` (an equivalent edit within the tolerance). The beta in the round-trip
  test is on `[-1, 3]` so that an edit of its range is seen.
- Time of the test file: 30 tests in 12.0 s under pytest 3.12 (the package
  import is about 4 s of it), 7.0 s under Python 3.11 and 6.9 s under 3.13
  with unittest.

