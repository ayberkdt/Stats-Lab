# ADR-0193: Multivariate pooling of multiple imputations (D1 and D2)

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`measurement.inference.imputation_vector.rubin_pool_vector` pools a vector estimand
with Rubin's rules [EQ-MEAS-QC-017] but gives no joint test of several
parameters, such as the dummy variables of one categorical predictor. The
total covariance `T = U_bar + (1 + 1/m) B` is unreliable for a joint test when
`m` is small, because `B` is then poorly estimated and, for `m <= k`, rank
deficient. Section 5.3 of van Buuren, "Flexible Imputation of Missing Data"
(2nd edition, online), prints the pooled multivariate Wald statistic `D_1`
with the proportional total variance of Li, Raghunathan and Rubin, and the
statistic `D_2` that pools `m` chi-square statistics, with equation numbers
and a worked `mice` output. Only the text extraction of that section was
read; Li, Raghunathan and Rubin (1991), Reiter (2007) and Meng and Rubin
(1992) were not.

## Decision

1. **Extend `measurement.inference.imputation_vector`** (layer 5, standard library
   only; the `F` and chi-square tails come from
   `stats.inference.testing.sampling_distributions`, already used by the layer):
   - `multivariate_wald_d1(pooled, null_value, components)` returns a
     `MultivariateWaldTest`: `r_1 = (1 + 1/m) trace(B U_bar^-1) / k`,
     `T~ = (1 + r_1) U_bar`, `D_1` of equation (5.3), `nu_1` and the `p`-value
     of equation (5.5) [EQ-MEAS-QC-030]. A subset of the components can be
     tested; `U_bar`, `B` and `r_1` are restricted to it.
   - `d1_degrees_of_freedom(k, m, r_1)` implements both branches of equation
     (5.4) [EQ-MEAS-QC-031].
   - `pool_chi_square_d2(statistics, k)` returns a `PooledStatisticTest` with
     `D_2`, `r_2` and `nu_2` of equations (5.6), (5.7) and (5.9) and the
     `p`-value of (5.8) [EQ-MEAS-QC-032].
2. **Limits are defined, not guessed.** With `r_1 = 0` (no between-imputation
   variance) `nu_1 = infinity` and the reference law is `k D_1 ~ chi-square_k`;
   likewise for `r_2 = 0`. A negative `D_2` has `p`-value one.
3. **`r_1` is the average relative increase of [EQ-MEAS-QC-017].** The source
   writes `r_1 = r_bar` "from Equation (2.29)", which is not in the text that
   was read; the trace form is the one the module already used, and the
   identification with equation (2.29) is not verified from the book.
4. **Not implemented:** the small-sample degrees of freedom of Reiter (2007)
   (the section does not print the formula), the Raghunathan (2015)
   correction (it points to an equation outside the text), and the likelihood
   ratio statistic `D_3` (equations 5.10 to 5.14) because it needs the
   complete-data log-likelihoods at the pooled estimates, which are not
   inputs of this module.

## Consequences

- Tests of a block of coefficients on multiply imputed data are available
  with only the pooled output of `rubin_pool_vector`. For small samples
  (`n < 100`) the book recommends the Reiter correction, which is now in
  `measurement.inference.imputation_lr` (ADR-0211);
  the `D_1` `p`-value from `nu_1` is the large-sample one and is liberal
  compared with it. The printed `df2 = 14.4` of the book's `D1()` output
  (`k = 2`, `m = 10`, complete-data degrees of freedom 21, `r_1 = 0.63`) is not
  reproduced: equation (5.4) gives 85.38 and Reiter's small-sample formula
  (as written in the mitml 0.4-5 source, ADR-0211) gives 11.84 for the same
  inputs. An earlier version of this record called 14.4 Reiter's value; that
  was not checked and is wrong.
- `D_2` needs `m > 20` imputations for adequate power and is optimistic for
  large samples with fractions of missing information above 0.3, as the
  source reports; the function does not warn.
- The data behind the book's `nhanes2` outputs are not printed, so neither
  `D_1 = 4.23` nor `D_2 = 2.26` is reproduced from data.

### Verification evidence

`tests/test_measurement_imputation_wald.py` (16 tests; no roadmap fixture;
printed values within half a unit of the last printed digit, closed forms at
relative 1e-12):

- Printed `D1()` output of section 5.3 (`k = 2`, `m = 10`): the `p`-value
  `Pr[F_{2,14.4} > 4.23]` is 0.03588, printed 0.036; over the rounding box of
  the printed inputs it lies between 0.03569 and 0.03608.
- Equation (5.4) for `k = 2`, `m = 10`, `r_1 = 0.63`: `nu_1 = 85.3765`,
  recomputed at 1e-12, and different from the printed 14.4, which Reiter's
  formula (11.84, ADR-0211) does not give either.
- Printed `D2()` output: statistics constructed to have `D_2 = 2.26` and
  `r_2 = 1.81` (both reproduced at 1e-12) give `nu_2 = 17.6193`, printed 17.6,
  and `p = 0.13378`, printed 0.134.
- `m = 2`, `k = 2`, `U = I`: `r_1 = 7.5`, `D_1 = 20/17`, `nu_1 = 1.5 (17/15)^2`.
- `k = 1`: `T~` equals the scalar total variance of `rubin_pool`, and `D_1 =
  (Q_bar - Q_0)^2 / T`, both at 1e-12.
- `D_1`, `r_1` and `nu_1` unchanged under a nonsingular linear change of the
  parameters (1e-9); testing a subset of components equals pooling the
  subvector (1e-12).
- `B = 0`: `r_1 = 0`, `nu_1 = infinity`, `p = chi_square_sf(k D_1, k)`.
- `D_2` for `d = (1, 4, 9)`: `r_2 = 4/3`, `D_2 = 6/7`, `nu_2 = 6.125`
  (`k = 1`); the factor `k^(-3/m)` for `k = 3`; identical statistics; a
  negative `D_2`.

References: [REF-VAN-BUUREN-2018], [REF-RUBIN-1987].
