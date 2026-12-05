# ADR-0320: Permutation test of two mean curves and weighted functional components

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.inference.functional_two_sample` (ADR-0283) tests the equality of two mean
curves with studentized statistics (the maximum and the integral of the Welch
`t`), and `measurement.inference.functional_regression` (ADR-0297) computes functional
principal components for the trapezoid weights of the grid. Two things were
missing: a permutation test whose statistics are the raw sup-norm and the
integrated square of the difference of the group means (no division by a
standard error, so that the distance between the mean curves is in the units
of the measurand, groups of two curves are allowed, and a grid point with a
near-zero group variance causes no trouble), and components for an inner
product with other weights than the trapezoid rule (Simpson weights, for
example), with the cumulative explained variance and the truncation error at
hand.

No source was read for this change. The permutation argument, the covariance
operator and the eigen-decomposition of a symmetric matrix are classical and
were not read; the statistics, the tie rule, the symmetric form of the
weighted eigenproblem and the reconstruction identities are derived here.
Everything is checked by independent routes in the tests (a second
enumeration, rational arithmetic, a replay of the seeded draws, power
iteration on the nonsymmetric matrix, curves of known rank).

## Decision

1. **A new module `measurement.inference.functional_mean_curves` (layer 5)**, standard
   library only, with `mean_curve_permutation_test(group1, group2, grid=,
   permutations=, max_exact=, seed=)`. It returns the difference of the group
   means, the sup-norm statistic `max_j |d_j|` and the integrated statistic
   `sum_j w_j d_j^2` with trapezoid weights [EQ-MEAS-INT-100], and their
   permutation p-values [EQ-MEAS-INT-101]: the exact `#{T(pi) >= T_obs} /
   C(N, n1)` when `C(N, n1) <= max_exact` (all relabellings enumerated, the
   observed one included) and `(1 + #{T(pi_b) >= T_obs}) / (1 + B)` over `B`
   seeded random relabellings otherwise. A permuted statistic at least
   `T_obs (1 - 1e-9)` counts as at least `T_obs`. The reported statistics
   are the values the counts were made against. The grid check and the
   trapezoid weights are those of `functional_two_sample`. Each group needs
   two curves; with 2 + 2 curves the smallest p-value is 1/3 and with 3 + 3
   curves 0.1.
2. **Weighted components extend `functional_pca`, not a new function.** A
   keyword-only argument `weights=None` (default: the trapezoid weights, so
   every earlier result is unchanged) replaces `W` in the symmetric matrix
   `W^(1/2) S W^(1/2)` [EQ-MEAS-INT-102]. `FunctionalPCA` gains
   `cumulative_fractions`, `rank` (the numerical rank), `truncation_error(K)`
   (the discarded variance) and `components_for(fraction)` [EQ-MEAS-INT-103],
   next to `reconstruct` and `transform`. `components_for` raises when the retained components
   (`n_components` below the rank, or eigenvalues dropped by a large
   `tolerance`) reach a cumulative fraction more than 1e-9 below the target;
   a shortfall of at most 1e-9 (rounding, or eigenvalues of the order of
   `m` 1e-12 dropped by the default rank threshold when the target is 1)
   returns the number retained.
   An earlier draft of this package had a separate function and
   result class that copied `functional_pca` line for line; it was removed
   after review.
3. **The null is exchangeability.** The permutation test is exact (up to the
   tie tolerance) for the hypothesis that the two groups have the same
   distribution, not for equal means alone. In a seeded simulation of the
   review (400 records, equal mean curves, 6 grid points, 4 curves of
   standard deviation 2.0 against 10 of 0.5) the rejection rate at 0.05 was
   0.30 and 0.29 for the new statistics and 0.18 and 0.15 for the studentized
   ones of ADR-0283: the studentized test is less distorted, neither is
   valid. Those numbers come from the review's script, not from this
   package's tests. Both module docstrings say when to use which: this test
   for a distance in the units of the measurand, for groups of two curves or
   for near-zero group variances, and the studentized test when the grid
   points have very different spreads.
4. **Tie tolerance.** The p-values are exact only up to the relative
   tolerance 1e-9, the same rule as `functional_permutation_test`: near-ties
   count as ties (conservative), and when the data spread exceeds `T_obs` by
   about 1e7 or more rounding can hide a true tie and the p-value can be
   slightly too small (one case in 2000 integer cases of the review: 0.9
   against an exact 1.0).
5. **Not covered**: more than two groups, paired curves, curves on different
   grids, smoothing, a multiplicity adjustment over the two statistics,
   tests of equal covariance, and components of sparse or noisy curves.

## Consequences

- The sup-norm statistic is dominated by the grid point with the largest
  raw difference and the integrated one by the broad part of the difference;
  the measured power against a local shift is higher for the sup-norm
  (0.735 against 0.495) and against a broad shift higher for the integrated
  statistic (0.690 against 0.530), 200 records of 5 + 5 curves each (the
  ordering is measured, not asserted by the tests), so the choice should
  follow the alternative of interest. Neither statistic is corrected for the
  choice between the two.
- With `n1 = n2` a relabelling and its complement have the same statistic, so
  exact p-values are multiples of `2 / C(N, n1)`; the smallest attainable
  p-value is `1 / C(N, n1)` (or `2 / C(N, n1)` for equal sizes), 0.0079 for
  5 + 5 curves, 1/3 for 2 + 2 and 0.1 for 3 + 3, where the test cannot reject
  at 0.05.
- The exact enumeration costs `C(N, n1) n1 m` operations in pure Python:
  measured 0.15 s for 8 + 6 curves (3003 relabellings) and 0.53 s for 8 + 8
  curves (12870) on 8 grid points.
- The components inherit the quadrature: for curves rough relative to the
  grid they are those of the discretized covariance operator. Weights must be
  strictly positive; components beyond the numerical rank are not returned.
- `FunctionalPCA` gained two fields (`cumulative_fractions`, `rank`) at the
  positions after `fractions`; code that constructs the class by position
  must be updated (none in the repository does).

## Verification evidence

`tests/test_functional_mean_curves.py` (20 tests; 40.3 s under pytest on Python 3.12 on a loaded machine, 9.8 s under unittest on Python 3.11.15 and 9.3 s on Python 3.13.14). No roadmap fixture covers this package, so no `FX-`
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
- Default weights: `weights=None` equals explicit trapezoid weights computed
  in the test at 1e-13 (eigenvalues) and 1e-12 (components); the existing
  tests of `functional_pca` and `functional_two_sample` pass unchanged (53
  tests with the new file, pytest 3.12; 33 of them under unittest on 3.11.15
  and 3.13.14).
- Sign and truncation: the largest entry of every component is positive for
  random weights, `transform` equals the stored scores at 1e-10, and
  `components_for(0.99)` after `n_components=1` (cumulative fraction below
  0.99) raises; with `tolerance=1e-3` (rank 3 against 7) a target of 1 raises
  and a target 5e-10 above the retained cumulative fraction returns the
  number retained; with the default tolerance a target of 1 returns the
  rank.
- Smallest p-values: 2 + 2 completely separated curves give 1/3, equal group
  means give a zero statistic and `p = 1`, 2 + 3 gives 0.1; the reported
  statistics reproduce the exact counts by direct enumeration.
- Refusals: groups with fewer than two curves, ragged or non-finite curves,
  a grid that is not strictly increasing, fewer than 99 permutations,
  non-positive or wrongly sized weights, equal curves, too many components,
  a tolerance of 1 or more.
