# ADR-0326: The stacked likelihood-ratio test of multiple imputations

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0211 gave the pooled likelihood-ratio statistic `D_3` of Meng and Rubin as
it is printed in the book of van Buuren and coded in `mitml` and `mice`. It
averages the per-imputation estimates and evaluates the complete-data
likelihoods at the averages, so it needs the likelihood as a function of the
parameters, can be negative, and depends on the parametrisation in which the
estimates are averaged. Chan and Meng (arXiv:1711.08822, version 3) propose to
stack the `m` completed data sets and to use the maximised log-likelihood of
the stacked data set, which removes those properties; their Algorithm 1 is the
test they recommend.

One source was read in this change: the text extraction of the paper
(Sections 1 to 4.1, equations 1.1 to 1.10, 2.1 to 2.15, 3.1 and 3.2, Theorems 1
to 4, Algorithms 1 and 2, Table 1, Appendix A.1, A.4 and the imputation
procedure of A.6). The proofs and the real-data examples were not read. The
matrix determinant lemma, the Bartlett decomposition of the Wishart law, the
normal density and the golden-section search are classical and were not read.
The restricted maximum of the worked model, the parametrisation of the Wishart
draw and the closed form of the gap are derived here and checked by
independent routes in the tests.

## Decision

1. **A new module `measurement.inference.imputation_stacked_lr` (layer 5)**, standard
   library only, that imports nothing from `measurement.inference.imputation_lr` and
   changes none of its names:
   - `stacked_lr_test` and `stacked_lr_test_from_data` with
     `StackedLikelihoodRatioTest`: Algorithm 1 from the three maximised
     log-likelihoods (each completed data set, the stacked data set, the null
     on the stacked data set) or from two caller functions of a data set
     [EQ-MEAS-QC-100], with the reference law `F` with `k` and
     `h (m - 1) ((1 + r_m) / r_m)^2` degrees of freedom and the chi-square law
     for `r_m = 0` [EQ-MEAS-QC-101];
   - `fit_common_mean`, `multivariate_normal_loglik`, `common_mean_dimensions`
     and `CommonMeanFit`: the worked model, a multivariate normal mean with
     the null that all means are equal, in closed form [EQ-MEAS-QC-102];
   - `impute_normal_rows`: proper Bayesian imputation of wholly missing rows
     under the Jeffreys prior [EQ-MEAS-QC-103]; the closed form of the gap
     for the model is [EQ-MEAS-QC-104].
2. **Only the recommended test is implemented.** The paper's second proposal
   (Algorithm 2, `LRT-2`), the stacked variants of its Appendix A.4 for
   dependent data, the existing `LRT-1` and the small-sample degrees of
   freedom of Barnard and Rubin (which the paper recommends for small `n`) are
   not.
3. **One threshold for rounding.** The gap `delta_L - delta_hat_L` and the
   stacked likelihood ratio are non-negative by construction. A negative value
   of size at most `1e-9 (1 + |a| + |b|)` is rounding, is set to zero and is
   reported in `notes`; a larger one means that a supplied value is not a
   maximum and raises `ValueError`. The odds are never truncated otherwise.
4. **The chi-square tail replaces `F` for `df > 1e9`.** The chi-square law
   over `k` is the limit of `F` as the denominator degrees of freedom grow,
   and the two agree to 2e-8 relative at that point (measured).
5. **The statistic is not named `D_4`.** The paper calls it `LRT-3` with the
   statistic `D_L^diamond` (the "robust MI LRT"); no source read here equates
   it with another label.
6. **The worked model refuses singular samples by one threshold.**
   `fit_common_mean` needs more rows than columns, and both it and
   `impute_normal_rows` scale the sample covariance to its correlation matrix
   and raise `ValueError` when a variance is not positive or the smallest
   squared Cholesky pivot is at most `1e-12`. The decision does not depend on
   the scale or divisor, so the two functions agree: thirty rows
   `(a, a + 1e-9 g)` for seeds 1 to 8 were decided by rounding before (seeds 5
   and 6 were accepted by one function and refused by the other) and are all
   refused by both now.

## Consequences

- The caller needs only the maximised complete-data log-likelihood for a data
  set, as a number or a function, never the likelihood at other parameter
  values.
- The odds of missing information `r_m` is estimated from all of `psi` under
  equal fractions of missing information, and its estimate is biased upward
  in small samples in the worked model (below).
- Appendix A.6 of the paper prints the Wishart draw with "scale matrix S_obs"
  (PDF page 34), which read literally under `E W = df * scale` is not the
  posterior; the module uses the derived posterior scale `A^-1` and checks it
  by moments (including the precision moment `E C^-1`, which would see a wrong
  degrees of freedom).
- The test is conservative at half missing in a larger independent run: a
  reviewer's 3000-replicate simulation (own code, not in the repository) at
  `n = 40`, `m = 5` rejected 0.038 (error 0.0035) of true nulls at nominal 0.05
  with 50 percent missing, and 0.046 with 30 percent. The 300-replicate rates
  of this ADR cannot resolve that. The upward bias of `r_m` at small `n` is
  consistent with it: that run gave a mean `r_m` of 1.41 at `n = 40` against
  1.2, and this ADR's own run 1.48.
- The reference law is an approximation that ignores the uncertainty of the
  estimated `r_m`; the null rejection rates below are measured, not
  guaranteed.
- Row independence is assumed when the stacked log-likelihood is the sum of
  the completed-data log-likelihoods (Section 3.1 of the paper); the variants
  of its Appendix A.4 for dependent data are not implemented.
- `D_3` is untouched.

## Verification evidence

All numbers are from `tests/test_measurement_imputation_stacked_lr.py` (26
tests) or from running the test helpers with the same seeds; no roadmap
fixture covers this test. Python 3.12 and 3.11 both pass.

- **Worked model** (`NORMAL-MLE`): the closed-form full log-likelihood equals
  the row-by-row sum (relative difference 0), no one of 60 random
  perturbations exceeds it; the restricted fit equals a golden-section search
  over the common mean (difference in the mean 3.9e-8, relative difference in
  the maximum 2.2e-16); the likelihood-ratio statistic equals
  `n log(1 + q)` at 1e-12; a Nelder-Mead maximisation in a precision
  parametrisation reproduces both maxima (relative differences 1.1e-15 and
  2.2e-16).
- **Combining rule** (`STACK-ALGEBRA`): at `m = 6`, `n = 60` the statistic
  11.5407 with `r_m = 1.21639` and 83.0017 denominator degrees of freedom
  equals the determinant-identity route of EQ-MEAS-QC-104 (relative
  differences 6.0e-15 for `r_m`, 2.0e-15 for `d_hat`, 5.4e-15 for `D`); the p-value
  0.00104753 equals midpoint-rule integration of the `F` density (difference
  1.2e-11) and `f_sf` agrees with it for four other `(k, df, D)` to 2.1e-10.
- **Special cases**: `m` identical completed sets (2, 5 and 9) give `r_m = 0`,
  `D` equal to the complete-data statistic over `k` (relative difference at
  most 3.6e-15) and the chi-square p-value (difference 6.7e-16). For `r_m` of
  0.0185, 0.00185 and 0.000185 the `F` p-value is within 5.8e-6, 7.0e-8 and
  1.5e-8 relative of the chi-square one.
- **Imputation law** (`IMPUTE-LAW`): 6000 Bartlett draws give the mean and the
  variance of each Wishart entry within 1.2 standard errors of the closed
  forms (largest standardised deviation 1.14); the mean and variance of the
  completed-data mean over 4000 imputations lie within 0.8 standard errors
  of the derived values.
- **Non-negativity and invariance (check 1)**: over 200 collections at
  `n = 20`, `m = 3`, half of the rows missing, the smallest statistic is 6.2e-6
  and the smallest `r_m` 0.265, with no refusal; `D_3` on the same
  collections is negative 9 times. On a collection at `n = 100` with half of
  the rows missing and `m = 3`, `D_3` is 0.0821, -0.0361 and 0.0787 with the
  estimates averaged as mean and covariance, as cubed mean and covariance, and
  as mean and precision matrix, while the stacked statistic, which depends on the
  maxima only, is 0.0912. On a further collection (`n = 20`, `m = 2`) the
  statistic and `r_m` recomputed from simplex maxima in the precision
  parametrisation, without the closed forms, equal the closed-form values to
  1.3e-14 and 2.6e-14 relative (the test asserts 1e-5).
- **Agreement with `D_3` (check 2)**: the relative difference `|D / D_3 - 1|`
  at `n = 150`, `m = 20`, six seeded collections each, has mean 0.0076 and
  maximum 0.0188 at 4 percent missing, mean 0.0368 and maximum 0.0929 at 20
  percent, and mean 0.218 and maximum 0.323 at 50 percent. The two statistics
  are close at small missing fractions and diverge as it grows, for these
  seeds; this is a measurement, not a bound.
- **Null rejection (check 3)**: `n = 40`, `m = 5`, `alpha = 0.05`, 300
  replicates (Monte Carlo error 0.0126 at the nominal rate): 0.0533 with 30
  percent of the rows missing and 0.0333 with 50 percent. Referring `d_hat`
  to `chi^2_1` without the factor `1 + r_m` rejects 0.120 and 0.163 of the
  time on the same replicates, so the window can fail. Both rates are within
  1.32 Monte Carlo errors of nominal; the second is below it, and no claim is
  made about its direction.
- **Limit law**: 8000 draws from the limit law of Theorem 4 with `r_m = 1.2`,
  `k = 1`, `h = 5`, `m = 3` (error 0.0024) give a share of `F` p-values below
  0.05 of 0.04925 (the test uses `m = 3` only; with `h` replaced by `k` the
  share is 0.024). A reviewer's quadrature over `M_3` gives 0.04933 for
  `m = 3` and 0.04983 for `m = 5`.
- **Odds of missing information**: for wholly missing rows the derived value
  is `r = n_mis / n_obs`, so `(1 + 1/m) r = 1.2` at half missing and `m = 5`.
  The mean estimate is 1.275 at `n = 100` (150 replicates, error 0.032) and 1.482
  at `n = 40` (300 replicates, error 0.035): biased upward in small samples.
- **Power (check 3)**: against `mu_2 - mu_1 = 0.8` at `n = 40`, half of the rows
  missing, `m = 5` and `alpha = 0.05` (150 shared collections), the stacked test
  rejects 0.480 (Monte Carlo error 0.041), `D_3` 0.367 (0.039) with mean and
  covariance averaged and 0.233 (0.035) with the mean cubed (the precision
  parametrisation, 0.380 in an earlier version, is no longer in the test). The
  stacked rate exceeds them by 0.113 and 0.247 with paired errors 0.031 and
  0.037; the `D_3` rates differ by 0.133 with
  paired error 0.031 between the cubed-mean and the mean parametrisations.
  This is one alternative at one size; no general ordering is claimed. The
  power is not size-adjusted: a reviewer's 600-collection null run (own code)
  gave rejection rates of 0.037 for the stacked test and 0.050, 0.053 and 0.018
  for `D_3` (mean and covariance, precision, cubed mean), so the stacked test
  is the more conservative of the first three and still has more power.
- Run time of the test file: see the hand-back (it depends on the load of the
  machine).
