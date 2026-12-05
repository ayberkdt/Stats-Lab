# ADR-0283: Two-sample simultaneous bands and global permutation tests for curves

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.inference.functional_band` gives a simultaneous band for the mean of one
group of curves on a common grid (ADR-0256) and lists bands for the
difference of two groups of curves as not implemented. Comparing two groups
of curves, for example an instrument before and after a repair or two
laboratories measuring the same response curve, needs a band for the
difference of the mean curves that allows unequal group sizes and unequal
covariances, and a single global test of the equality of the two mean curves.

No source was read for this change. Every formula is derived here and checked
by independent routes in the tests; the multiplier bootstrap, the Welch
statistic and the permutation argument are classical and are not cited, only
checked.

## Decision

1. **A new module `measurement.inference.functional_two_sample` (layer 5)**, standard
   library only, importing nothing from `measurement.inference.functional_band`:
   - `mean_difference_band(group1, group2, ...)` returns the band
     `d +- c se` for the difference of the mean curves with the Welch standard
     error, `c` being the seeded simulated quantile of `max_j |T_j|` under a
     multiplier bootstrap with independent multipliers in the two groups,
     studentized wild (default) or Gaussian maximum [EQ-MEAS-INT-080],
     [EQ-MEAS-INT-081]. Pointwise constants (with Welch-Satterthwaite degrees
     of freedom for the wild option) and the Bonferroni constant are returned
     beside it.
   - With `reference=` (a known constant curve) in place of the second group
     the band is the one-sample band of `simultaneous_mean_band` shifted by
     the reference, with the same constant for the same seed.
   - `functional_permutation_test(group1, group2, ...)` returns the Welch `t`
     at each grid point, the maximum and the trapezoid-integrated squared `t`
     [EQ-MEAS-INT-082] and their permutation p-values, exact by enumeration
     of the label assignments when `C(n1 + n2, n1) <= max_exact` and sampled
     with a seeded generator otherwise [EQ-MEAS-INT-083].
2. **Ties are counted with a relative tolerance of 1e-9**, so rounding noise
   does not change an exact p-value; a group variance below 1e-13 of the
   pooled variance of a grid point is taken as zero.
3. **Both procedures are for two independent groups on one common grid.**
   Paired curves, more than two groups, covariates, curves on different grids
   and smoothing are not covered.

## Consequences

- The wild band is slightly conservative at these sizes (whole-curve coverage
  0.975 against the target 0.95 for 18 and 31 curves on 6 points, 200 data
  sets, MCSE 0.0154), the Gaussian maximum is closer to nominal but, like the
  one-sample version, ignores the estimation of the standard errors. Neither
  has a finite-sample guarantee.
- The comparison constants are not part of the simultaneous guarantee: the
  pointwise band covers the whole curve far less often (0.735 here).
- The sampled permutation test is valid for any number of draws but its
  resolution is `1 / (B + 1)`; the exact test needs the enumeration
  `C(n1 + n2, n1)` of statistics, about 20000 by default.
- Cost: the bootstrap needs `B (n1 + n2) m` operations in pure Python and the
  permutation test `B n1 m` for the sampled version.

## Verification evidence

`tests/test_functional_two_sample.py` (18 tests, about 15 s of its own time).
No roadmap fixture covers this package, so no `FX-` identifier is used; the
oracles are named in the test module.

- Direct formulas: the difference, the Welch standard error, the Welch
  degrees of freedom, the pointwise `t` constants and the band limits equal
  direct computations at 1e-12 (1e-10 for the degrees of freedom).
- Equal to the one-sample band for a known constant second curve: the
  constant equals that of `simultaneous_mean_band` at 1e-12 for both methods
  and both multiplier laws, and the limits equal the shifted one-sample limits
  at 1e-11, including a data set with a constant grid point.
- The constant recomputed by dense loops from the same seeded draws agrees at
  1e-9 for the wild Rademacher and the Gaussian maximum.
- Gaussian maximum: one grid point gives 1.959964 within four quantile
  standard errors (40000 draws), two grid points with exactly zero
  correlation give `Phi^-1((1 + sqrt(0.9)) / 2)` within four standard errors;
  duplicated columns leave the constant unchanged at 1e-12 and an affine map
  `y -> 3y - 7` scales the band by 3.
- Whole-curve coverage (18 and 31 curves, standard deviations 1 and 2.4,
  200 data sets): 0.975 for the band and 0.735 for the pointwise band (MCSE
  0.0154); the simultaneous constant exceeded every pointwise constant in all
  200 data sets.
- Exact permutation distribution of a 4 + 5 curve case: both p-values
  3 / 126 and both statistics equal a second enumeration (`S_max` 5.112115,
  `S_int` 21.99427); an integer case with ties equals a count with rational
  arithmetic; swapping the groups keeps the statistics and p-values; the
  sampled p-value (20000 draws) agrees with the exact one of a 6 + 6 case
  within four standard errors.
- Size under the null (10 + 10 curves, 5 points, 199 permutations, 400 data
  sets, MCSE 0.0109): 0.0700 for the maximum and 0.0675 for the integrated
  statistic. Power against the shift `s (0, 0.5, 1, 0.5, 0)` (150 data sets):
  0.040 and 0.040 at `s = 0`, 0.193 and 0.213 at 0.5, 0.947 and 0.960 at 1.2.
