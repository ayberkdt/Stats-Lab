# ADR-0297: Functional principal components and simultaneous bands for concurrent functional regression

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.inference.functional_band` gives a simultaneous band for the mean of one
group of curves on a common grid (ADR-0256) and `measurement.inference.functional_two_sample`
a band for the difference of two groups (ADR-0283). Both list functional
principal components and covariates as not implemented. Curves from an
instrument or a sensor are usually summarized by a few principal components,
and their dependence on a covariate such as a load, a temperature or an
operating setting calls for a band for the coefficient curves of a
concurrent linear model, where the response at each point of the grid depends
on the covariates through a coefficient that varies along the grid.

No source was read for this change. The covariance eigen-decomposition with
quadrature weights, least squares and the multiplier bootstrap are classical
and were not read; the band is derived here. Everything is checked by
independent routes in the tests (dense loops, exact rational arithmetic,
known-rank curves, a known cosine process, simulation within MCSE).

## Decision

1. **A new module `measurement.inference.functional_regression` (layer 5)**, standard
   library only. It uses `uncertis.numerics.linalg.symmetric_eigen` (layer 0) and
   imports nothing from the other functional modules.
   - `functional_pca(curves, grid=, n_components=, tolerance=)` returns the
     eigenvalues, eigenfunctions with unit norm in the trapezoid-weighted
     inner product, fractions of variance explained, scores and the total
     variance, from the eigenpairs of `W^(1/2) C W^(1/2)` [EQ-MEAS-INT-090].
     The sign of each component is fixed: the entry of largest absolute
     value (the first one on a tie within 1e-9) is positive. Components are
     kept down to the numerical rank by default; asking for more is an
     error. The result reconstructs curves from the first `K` components and
     computes the scores of new curves [EQ-MEAS-INT-091].
   - `concurrent_functional_band(curves, design, ...)` fits `y_i(t_j) = x_i'
     beta(t_j)` by least squares at each grid point and returns the
     coefficient curves, standard errors and, for every coefficient, the band
     `betahat +- c_k se` whose constant `c_k` is the seeded multiplier
     bootstrap quantile of the maximum over the grid of the studentized
     deviation, studentized wild (default) or Gaussian maximum
     [EQ-MEAS-INT-092], [EQ-MEAS-INT-093]. A joint constant over all
     coefficients and grid points, the pointwise `t` (or normal) constant and
     the Bonferroni constant are returned beside it.
   - For a single column of ones the band, the constants and the notes equal
     those of `simultaneous_mean_band` for the same seed, method and
     multiplier.
2. **Grid points with no residual spread** (residual sum of squares below
   `(1e-12 max(1, max |y|))^2 n`) have no standard error, are left out of
   the maxima and of the Bonferroni count, and get a band of zero width with
   a note, as in ADR-0256.
3. **Concurrent model only.** The covariates do not depend on the grid;
   smoothing, curves on different grids, sparse or noisy curves, functional
   predictors and prediction bands are not covered.

## Consequences

- The eigenfunctions inherit the trapezoid rule: for curves that are rough
  relative to the grid the components are those of the discretized
  covariance, not of the underlying operator.
- Components beyond the numerical rank are not returned, because their
  directions are arbitrary; the number retained is at most `min(n - 1, m)`.
- The residuals of the bootstrap are not rescaled by their leverage. With few
  curves and a high-leverage design the studentized constant of a coefficient
  can fall below the pointwise `t` constant (1.56 against 2.16 for the
  covariate coefficient of 16 curves and 3 covariates, 2000 draws) and the
  coverage can be below the target; the Gaussian maximum was above the
  pointwise constant in the same data. A leverage rescaling was tried on this
  data and on 12 curves with a Gaussian covariate (whole-curve coverage 0.93
  and 0.87 for the wild option, 0.93 and 0.88 with the rescaling) and was
  not adopted because it did not repair the small-sample undercoverage.
  Neither option has a finite-sample guarantee.
- Cost: the bootstrap needs `B m n p` operations in pure Python and the
  eigen-decomposition `m^3` per sweep.

## Verification evidence

`tests/test_functional_regression.py` (15 tests, about 15 s of its own
time). No roadmap fixture covers this package, so no `FX-` identifier is
used; the oracles are named in the test module.

- Components against dense computations: the eigen equation `C W phi =
  lambda phi` holds at 1e-9 and the weighted Gram matrix of the components
  equals the identity at 1e-10 for 14 curves on an unequally spaced grid of
  8 points (eigenvalues 2.0448, 0.18493 and 0.032567, fractions 0.88483 and
  0.080024, total variance 2.3109); the nonzero eigenvalues equal those of
  the dual `n x n` matrix at 1e-9; the scores equal the dense inner products
  at 1e-10, have zero mean and variance equal to the eigenvalue.
- Sign: every component has a positive entry of largest absolute value;
  reversing the order of the curves and negating the data leave the
  components unchanged at 1e-8 (the scores change sign).
- Known rank: 20 curves of rank 3 on 15 points have exactly 3 components,
  are reconstructed to 1e-10 and have eigenvalues equal to those of the
  sample covariance of the known scores at 1e-9; asking for 4 components is
  an error.
- Truncation: the mean squared weighted reconstruction error equals the sum
  of the discarded eigenvalues at relative 1e-8 for every `K` from 0 to 8.
- Seeded convergence for a cosine process with eigenvalues `1 / k^2` (41
  points, 3 seeded data sets per size): the mean error of the first
  eigenfunction is 0.1026 for 50 curves and 0.01832 for 1600 curves, and
  the relative errors of the first eigenvalue stay within `4 sqrt(2 / n) +
  0.02`.
- Band against exact arithmetic: for 16 curves on 5 points and 3 covariates
  the coefficients, residual variances, standard errors and band limits equal
  the exact rational solution of the normal equations at relative 1e-11.
- Equal to the one-sample band: with a column of ones the constant, joint
  constant, pointwise and Bonferroni constants, mean, standard error and
  limits equal those of `simultaneous_mean_band` at 1e-12 for both methods
  and both multiplier laws, with a constant grid point and its note.
- The constants recomputed with dense loops (every draw refitted with exact
  normal equations) agree at 1e-8 for the wild Rademacher, the wild Gaussian
  and the Gaussian maximum, per coefficient and jointly.
- One grid point: each coefficient constant is 1.9533 and 1.9637 against
  1.959964 (four quantile standard errors 0.0373, 40000 draws); two
  orthogonal coefficients with constant squared residuals give the joint
  constant 1.94532 against `Phi^-1((1 + sqrt(0.9)) / 2) = 1.94882` (standard
  error 0.00662).
- Invariances: duplicated grid points leave the constants unchanged at
  1e-12, `y -> 3y - 7` scales the band by 3 and shifts the intercept band,
  a covariate rescaled by 5 leaves its constant unchanged at 1e-9.
- Whole-curve coverage (20 curves, 5 points, intercept and uniform covariate,
  smooth correlated errors, 150 data sets, 300 draws, MCSE 0.0178): 0.9467
  for the intercept curve and 0.9667 for the slope curve, 0.9533 for both
  under the joint constant, against 0.9000 and 0.9067 for the pointwise bands.
