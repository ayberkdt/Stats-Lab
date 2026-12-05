# ADR-0211: Reiter's small-sample degrees of freedom and the likelihood-ratio D3 for multiple imputations

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0193 added the pooled multivariate Wald test `D_1` with the large-sample
degrees of freedom of equation (5.4) of van Buuren, and the pooling `D_2` of
chi-square statistics. It left out the small-sample degrees of freedom of
Reiter (2007), because the book does not print the expression, and the
likelihood-ratio statistic `D_3`, because it needs the complete-data
log-likelihoods at the pooled estimates. It also recorded that the printed
`df2 = 14.4` of the book's `D1()` output could not be reproduced and
attributed the difference to Reiter's correction. Since then the source files
of the R packages `mitml` 0.4-5 and `mice` 3.20.0 have been read as text, so
the expression is known and the claim can be tested.

## Decision

1. **New module `measurement.inference.imputation_lr` (layer 5)**, standard library
   only, importing `measurement.inference.imputation_vector` without editing it:
   - `reiter_df(k, m, r_1, nu_com)` and `multivariate_wald_d1_reiter(pooled,
     nu_com, ...)`: the expression evaluated in `internal-pool.R` lines 69 to
     85 of `mitml` [EQ-MEAS-QC-040], written from the formula. `nu_com =
     infinity` returns the large-sample `nu_1`, `r_1 = 0` returns `nu*`.
     The call is refused for `k (m - 1) <= 4` (a pole of the expression) and
     when `c_2 <= 0`, where the expression is no longer a degrees of freedom.
   - `observed_data_df` and `barnard_rubin_df`: `nu_obs = nu_com (nu_com + 1)
     / (nu_com + 3) / (1 + r)` and `1 / (1 / nu_m + 1 / nu_obs)` of lines 19
     to 23 [EQ-MEAS-QC-041]. The book prints `nu_obs` with an ambiguous
     parenthesisation; the reading with the division by `1 + r` is the one
     that agrees with the R file and with `rubin_pool`.
   - `likelihood_ratio_d3(log_likelihood_full, log_likelihood_null,
     estimates_full, estimates_null, k, complete_data_df)`: equations (5.10)
     to (5.14) with caller-supplied log-likelihood functions of the imputation
     index and the parameter [EQ-MEAS-QC-042]. The pooled values are the means
     of the per-imputation estimates. The two warning signals of the section
     (`r_3 > 10`, `D_3 < 0`) are emitted as `UserWarning` and kept in the
     result. A negative raw `r_3` is set to zero (the `positive` option of
     `mitml`, `testModels.R` line 151) and reported; `D_3 <= 0` has `P_3 = 1`.
     `nu_3` is `nu_1` with `r_3` (as `mitml` and `mice` do) or Reiter's value
     when the complete-data degrees of freedom are given.
2. **`D_3 = D_1` for a normal linear model with known variance** is derived
   here and tested [EQ-MEAS-QC-043]; it needs a common design so that `U_l` is
   the same for all imputations.
3. **The code is written from the formulas.** The R files are GPL; they were
   read as text and never run, and no code was copied. The papers of Reiter
   (2007), Meng and Rubin (1992), Li, Raghunathan and Rubin (1991) and
   Raghunathan (2015) were not read.

## Consequences

- The small-sample `D_1` (the book advises it for `n < 100`) and `D_3` are
  available. `D_3` refits nothing: the caller supplies the log-likelihoods, so
  the cost of the constrained refits stays with the caller's model.
- **The printed `df2 = 14.4` is not reproduced.** With `k = 2`, `m = 10`,
  `nu_com = 21` and the printed `riv = 0.63` the expression gives 11.838
  (11.79 to 11.89 over the rounding box 0.625 to 0.635), and the printed 14.4
  would need `r_1` near 0.41. The printed statistic 4.23, df2 14.4 and `p`
  0.036 are mutually consistent, so the printed row is not a typographical
  slip in one column; it is also not what the `mitml` expression gives at the
  printed `riv`. The source of the difference (another version of the code
  behind the book's output, or another `riv`) is not known and was not
  guessed. ADR-0193 attributed the difference to Reiter's correction; the
  correction lowers the degrees of freedom from 85.4 to 11.8 and so overshoots
  the printed value.
- Reiter's expression has a validity limit: for a small `nu_com` and a large
  relative increase (`c_2 <= 0`) it is refused. In the type I error
  simulation 15 of 2000 replicates were refused.
- The `Not implemented` paragraph of `imputation_vector`, ADR-0193 item 4 and
  the sentence of [EQ-MEAS-QC-031] on the printed 14.4 predate this decision;
  they are left as written, and this record supersedes their statements on
  Reiter's expression and `D_3`.
- `D_3` of the book's `nhanes2` output (`D_3 = 9.57`) cannot be reproduced
  because the log-likelihoods are not printed; its printed `df2` and `p` are.
- Still open: the Raghunathan (2015) correction in the multivariate test,
  `D_3` for models whose log-likelihood at fixed pooled parameters is hard to
  evaluate, and the pooled `D_4` of `mitml`.

## Verification evidence

`tests/test_measurement_imputation_lr.py` (19 tests; no roadmap fixture;
printed values within half a unit of the last printed digit, closed forms at
relative 1e-12 unless stated; names with `vb53` are the printed outputs of
section 5.3):

- `reiter_df` equals exact rational arithmetic (different grouping of the
  terms) at 1e-12 for five parameter sets; `k = 2`, `m = 10`, `r_1 = 0.63`,
  `nu_com = 21` gives 11.838083083.
- `vb53`, printed `D1()` df2: 11.79 to 11.89 over the rounding box, printed
  14.4 not reproduced; the root of `reiter_df = 14.4` in `r_1` lies in
  (0.40, 0.42); `Pr[F_{2,11.838} > 4.23] = 0.041107` against the printed
  0.036; `Pr[F_{2,14.4} > 4.23]` rounds to the printed 0.036.
- `vb53`, printed `D3()`: `nu = 18.0325` rounds to the printed 18 and
  `Pr[F_{2,18.03} > 9.57] = 0.0014703` to the printed 0.00147, over the
  rounding box of the statistic and of `riv`.
- Limit: `nu_1 - reiter_df` is 43.87, 7.82, 0.849, 0.0856, 0.00857 and
  0.000857 at `nu_com` = 1e2 to 1e7, so the gap times `nu_com` settles near
  8.57e3 and the relative gap at 1e7 is 1.0e-5; `reiter_df` is below `nu_1`
  and increasing in `nu_com` on a grid; `r_1 = 0` gives `nu*`.
- Scalar form: `1 / (1 / nu_m + 1 / nu_obs)` equals the closed form of
  `barnard.rubin.R` and the `df_adjusted` of `rubin_pool` at 1e-12 for three
  values of `nu_com`; the large-sample form equals `(m - 1) / lambda^2`.
- `D_3 = D_1`: on a seeded known-variance linear model (`m = 8`, `n = 30`,
  `k = 2` of 4 coefficients) statistic, `r`, `nu` and `p` agree at relative
  1e-9 for between-imputation noise 0.3, 1.0 and 2.5, and with Reiter's df
  (`nu_com = 26`).
- Hand examples: `a = (1, 2, 6)`, `b = (0, 1, 2)` give `d_hat = 0`, `d_bar =
  -4`, `r_3 = 8`, `D_3 = -4/9`, `p = 1` and a warning; `b = (0, 3, 6)` with
  equal `a` gives `d_bar = 6`, raw `r_3 = -12` truncated to 0, `D_3 = 6` and
  the chi-square reference; between-imputation noise 40 gives `r_3 > 10`, a
  warning and `D_3 > 0`.
- Seeded simulation of the type I error at nominal 0.05 (`n = 25`, `m = 10`,
  30 % of the outcomes missing completely at random, proper normal-regression
  imputation, `k = 2` tested slopes, 2000 replicates, 1985 usable): 0.0841
  (MCSE 0.0062) with the large-sample `nu_1` and 0.0489 (MCSE 0.0048) with
  Reiter's value, as the book reports qualitatively (the small-sample value is
  the more conservative one).

References: [REF-VAN-BUUREN-2018], [REF-MITML-0-4-5], [REF-MICE-3-20-0],
[REF-BARNARD-RUBIN-1999].
