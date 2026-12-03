# ADR-0320: Permutation test of two mean curves and weighted functional components

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.functional_two_sample` (ADR-0283) tests the equality of two mean
curves with studentized statistics (the maximum and the integral of the Welch
`t`), and `measurement.functional_regression` (ADR-0297) computes functional
principal components for the trapezoid weights of the grid. Two things were
still missing: a permutation test whose statistics are the raw sup-norm and
the integrated square of the difference of the group means (no division by a
standard error, so that the test weighs every grid point by the size of the
difference, as a distance between two mean curves does), and components for
an inner product with other weights than the trapezoid rule (for example
Simpson weights, or weights that give some stretch of the grid more
influence), with the cumulative explained variance and the truncation error
at hand.

No source was read for this change. The permutation argument, the covariance
operator and the eigen-decomposition of a symmetric matrix are classical and
were not read; the statistics, the tie rule, the symmetric form of the
weighted eigenproblem and the reconstruction identities are derived here.
Everything is checked by independent routes in the tests (a second
enumeration, rational arithmetic, a replay of the seeded draws, power
iteration on the nonsymmetric matrix, curves of known rank).

## Decision

1. **A new module `measurement.functional_mean_curves` (layer 5)**, standard
   library only. It uses `probstat.linalg.symmetric_eigen` (layer 0) and
   imports nothing from the other functional modules.
   - `mean_curve_permutation_test(group1, group2, grid=, permutations=,
     max_exact=, seed=)` returns the difference of the group means, the
     sup-norm statistic `max_j |d_j|` and the integrated statistic
     `sum_j w_j d_j^2` with trapezoid weights [EQ-MEAS-INT-100], and their
     permutation p-values [EQ-MEAS-INT-101]: the exact `#{T(pi) >= T_obs} /
     C(N, n1)` when `C(N, n1) <= max_exact` (all relabellings enumerated,
     the observed one included) and `(1 + #{T(pi_b) >= T_obs}) / (1 + B)`
     over `B` seeded random relabellings otherwise. A permuted statistic at
     least `T_obs (1 - 1e-9)` counts as at least `T_obs`.
   - `weighted_functional_pca(curves, grid=, weights=, n_components=,
     tolerance=)` returns eigenvalues, components with unit norm in the
     weighted inner product, fractions and cumulative fractions of variance,
     scores and the total variance, from the symmetric matrix `W^(1/2) S
     W^(1/2)` [EQ-MEAS-INT-102]. The result reconstructs curves from the
     first `K` components, gives the truncation error as the discarded
     variance and the smallest number of components reaching a cumulative
     fraction [EQ-MEAS-INT-103]. The sign convention is that of
     `functional_pca`: the entry of largest absolute value is positive.
2. **The null is exchangeability.** The permutation test is exact for the
   hypothesis that the two groups have the same distribution. It is not an
   exact test of equal means when the covariances or the sizes differ; the
   studentized test of ADR-0283 is the better choice there.
3. **Overlap with existing modules, stated.** For trapezoid weights
   `weighted_functional_pca` gives the same eigenvalues, components and total
   variance as `functional_pca` (largest difference 0 in the cross-check).
   The new function adds the `weights` argument, the cumulative fractions,
   `truncation_error` and `components_for`; it is not a different method for
   the trapezoid case.
4. **Not covered**: more than two groups, paired curves, curves on different
   grids, smoothing, a multiplicity adjustment over the two statistics,
   tests of equal covariance, and components of sparse or noisy curves.

## Consequences

- The sup-norm statistic is dominated by the grid point with the largest
  raw difference and the integrated one by the broad part of the difference;
  the measured power against a local shift is higher for the sup-norm
  (0.735 against 0.495) and against a broad shift higher for the integrated
  statistic (0.690 against 0.530), 200 records of 5 + 5 curves each, so the
  choice should follow the alternative of interest. Neither statistic is
  corrected for the choice between the two.
- With `n1 = n2` a relabelling and its complement have the same statistic, so
  exact p-values are multiples of `2 / C(N, n1)`; the smallest attainable
  p-value is `1 / C(N, n1)` (or `2 / C(N, n1)` for equal sizes), 0.0079 for
  5 + 5 curves. With 3 + 3 curves the smallest p-value is 0.1, so the test
  cannot reject at 0.05.
- The exact enumeration costs `C(N, n1) n1 m` operations in pure Python:
  measured 0.15 s for 8 + 6 curves (3003 relabellings) and 0.53 s for 8 + 8
  curves (12870) on 8 grid points.
- The components inherit the quadrature: for curves rough relative to the
  grid they are those of the discretized covariance operator. Weights must be
  strictly positive; components beyond the numerical rank are not returned.

## Verification evidence

`tests/test_functional_mean_curves.py` (16 tests, about 10 s of its own time
and 23 s with the import under pytest on Python 3.12, 8.5 s under unittest on
Python 3.11). No roadmap fixture covers this package, so no `FX-`
identifier is used; the oracles are named in the test module.

- Statistics against direct formulas: for 5 + 4 curves on 8 unequal grid
  points the difference, `T_sup` and `T_L2` equal the direct formulas at
  1e-12, the weights equal those from the interval lengths at 1e-15.
- Exact p-values against a second enumeration in exact fractions: integer
  curves (3 + 3, grid 0, 1, 3) with ties give 6 and 10 of 20 (`T_sup =
  1.66667`, `T_L2 = 3.66667`), float curves (5 + 4) give 1 and 8 of 126.
- Swapping the groups leaves the statistics (1e-13) and p-values (1e-15)
  unchanged; adding an offset curve and multiplying by 3 leaves the p-values
  unchanged and multiplies `T_sup` by 3 (1e-12).
- Smallest p-values: completely separated 4 + 4 and 3 + 5 curves give
  `2 / 70` and `1 / 56`; a sampled p-value with 199 draws equals the count of
  an independent replay of the seeded draws with direct statistics.
- Sampled against exact (6 + 6 curves, 924 relabellings, 20000 draws): exact
  p-values 0.192641 and 0.318182, sampled 0.192140 and 0.321284, differences
  0.18 and 0.94 Monte Carlo standard errors against a band of 4. A sampler
  that draws the labels independently and ignores the group sizes is 11.8
  and 8.6 standard errors away and would be rejected by the same band. A
  missing `+ 1` in the sampled p-value changes it by about 4e-5 and would not
  be detected by this check; the form `k / (B + 1)` with `k >= 1` and the
  replay above cover it.
- Size under equal laws (1000 seeded records of 5 + 5 curves of a Gaussian
  process, exact p-values): rejection rate at 0.05 of 0.041 for `T_sup` and
  0.044 for `T_L2`, below the bound 0.0776 (4 standard errors of 0.0069
  above 0.05). A test with a true level of 0.10 would exceed the bound with
  probability about 0.99 (normal approximation of the rejection count).
- Power (200 records each, 5 + 5 curves): broad shift 1.2: 0.530 and 0.690;
  local shift (peak 2.0, width 0.15): 0.735 and 0.495 (standard errors about
  0.03 to 0.035); each above the floor 0.1116 that the test asserts.
- Components against power iteration with deflation on the nonsymmetric
  `S W` (14 curves, 8 unequal points): eigenvalues 0.288481, 0.0541553,
  0.00322180 agree to relative 1.2e-15, 3.8e-16, 2.7e-16, vectors to
  `1 - |<phi, psi>|` below 1.2e-15, the eigen equation to 6.7e-16, the
  weighted Gram matrix to 1e-10 (asserted), the trace to 1e-10; the same
  agreement at 1e-8 for Simpson weights on a uniform grid; weights times 4
  give eigenvalues times 4 and components divided by 2.
- Known functions: 16 curves from three Gram-Schmidt functions with Hadamard
  scores of standard deviations 3, 1.5, 0.7 have exactly 3 components with
  the known eigenvalues, fractions, scores and functions (up to sign) at
  1e-10, 1e-9 and 1e-9, and are reconstructed at 1e-10.
- Reconstruction and truncation: all components return the data (largest
  error 4.9e-15 for 14 curves) for 6 and 14 curves; the directly computed
  weighted error equals the discarded variance at relative 1e-8 for every
  `K`; `truncation_error` equals it at 1e-12.
- Agreement with `functional_pca` for trapezoid weights: eigenvalues,
  components and total variance (largest difference 0.0 on the 14 curves).
- Refusals: groups with fewer than two curves, ragged or non-finite curves,
  a grid that is not strictly increasing, fewer than 99 permutations,
  non-positive or wrongly sized weights, equal curves, too many components,
  a tolerance of 1 or more.
