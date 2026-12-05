# ADR-0196: Kenward-Roger adjustment for REML mixed models

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`stats.inference.regression.mixed_models` reports Satterthwaite denominator degrees of freedom
for t tests of fixed effects (ADR-0100). Small unbalanced layouts, such as a
split plot with missing split plots or a repeated-measures study with few
subjects, need more: the covariance `(X' Sigma^-1 X)^-1` of the fixed effects
evaluated at estimated variance components is biased and too small, and a
joint test of several coefficients needs an F reference with its own
denominator degrees of freedom. Work packages 06, 07 and 13 of the
measurement roadmap name the Kenward-Roger approximation for this.

The sources read for this decision are the text extraction of Halekoh and
Hojsgaard (2014, J. Stat. Softw. 59(9)), Appendix A.1 and A.2 (its pages 30
and 31, where the extraction garbles the equations, also on a rendering),
and the files `KR_modcomp.R` and `KR_vcovAdj.R` of the pbkrtest R package
(CRAN GitHub mirror, master branch). Kenward and Roger (1997) itself was not
read.

## Decision

1. **Three public names in `stats.inference.regression.mixed_models`** (layer 2, standard
   library only): `kenward_roger_covariance(fit)` returns the adjusted
   covariance `Phi_A = Phi + 2 Lambda`; `kenward_roger_test(fit, L,
   beta_h=None)` returns a frozen `KenwardRogerTest` with the Wald-type
   statistic on `Phi_A`, the scaling `lambda`, the denominator degrees of
   freedom `m` and the p-value of `lambda F` on `F(d, m)`; both follow
   [EQ-LMM-009].
2. **The covariance is written as a sum of known matrices.** The fit is
   decomposed into the parameters `gamma` (the lower-triangle elements of
   every `Sigma_b,k = sigma^2 T_k T_k'`, then `sigma^2`) and the matrices
   `G_r = Z_k (I (x) E_ab) Z_k'` as in the paper, so correlated slopes,
   several terms and nested terms are covered. The algebra is dense in `n`
   (`O(M n^3)` for `M` covariance parameters), meant for the small
   unbalanced studies the adjustment is for.
3. **Refusals.** ML fits, fits with a variance component on the boundary and
   fits whose information matrix is not positive definite raise
   `ValueError`; they are not silently replaced by a pseudo-inverse.
   Restriction matrices that are not of full row rank are reduced by
   Gram-Schmidt, as the paper's Section 6.7 describes.
4. **Degenerate exact cases.** When `1 - A2/d` and `1 - c2 B` are both below
   `1e-11` the ratio is set to 1 (Appendix A.2) and the scaling is set to 1,
   the value of the exact test in the balanced cases where this occurs.
5. **Places where the paper's text was not followed literally, settled with
   the pbkrtest R source.** (a) The paper's `rho = (1/2)(D/V1)^2 V0/V2`
   (A.2) differs from its items (f)-(g) by the factor `d/2`; the R source
   (`KR_modcomp.R`, line 262) has `rho = (1/d)(D/V1)^2 V0/V2`, and the code
   follows that (and the balanced split plot with `d = 1` gives `m = 2` only
   with it). (b) Item 8 of A.1 gives `W = 2 I_E^-1` while item 7 names
   `M = 2 I_E`; the R source (`KR_vcovAdj.R`, line 174) uses `W = 2 M^-1` and the
   closed-form REML variances of the balanced one-way model require it.
   (c) The scaling follows the source (`KR_modcomp.R`, line 268): 1 when
   `|m - 2| < 0.01`, else `m (1 - A2/d)/(m - 2)`; `V0` is set to zero when
   `|V0| < 1e-10` (line 254). (d) The source falls back to a pseudo-inverse
   for a nearly singular `M`; the code refuses.
6. **The constants `c1, c2, c3`** are not printed in the paper's text. They
   are taken from the R source (`KR_modcomp.R`, lines 234-237, read) and
   agree with the exact cases below. They are written in [EQ-LMM-009];
   the original Kenward-Roger (1997) paper was not read. The ratio guard
   `D/V1` follows the paper's A.2 rule because the source's helper
   (`.divZero`) is not among the files read.

## Consequences

- The printed examples of the paper cannot be reproduced: the sugar-beet
  responses (denominator df 2 and 20, 17.77283 in the unbalanced layout) and
  the random-coefficient simulation are not tabulated in the text. The layout
  of the sugar-beet experiment is complete, so the degrees of freedom 2 and
  20 are reproduced on simulated responses; the 17.77283 and the F values of
  the paper are not.
- The roadmap's unbalanced split-plot analysis, the gauge-study fixed effects
  and the run-level mixed models can call the adjustment on their REML fits;
  none of those functions calls it yet.
- Several random-effect terms with the same grouping factor and correlated
  columns work through the same decomposition, but only the intercept,
  intercept-plus-slope and crossed-block cases were tested.
- Generalized linear mixed models, ML fits, boundary fits and the parametric
  bootstrap of the paper (`PBmodcomp`) are not covered.

## Verification evidence

`tests/test_mixed_kenward_roger.py` (18 tests, no roadmap fixture applies, so
the oracle name replaces a fixture ID):

- Balanced split plot of the paper's Section 3.1 (3 blocks, 2 harvesting
  times, 5 sowing times, whole-plot random effect), simulated responses:
  harvesting `m = 2.0000000000000018` (exact 2) and sowing
  `m = 20.0` (exact 20), `lambda = 1` to 1e-10; the scaled statistics
  0.7043484151653586 and 7.533106860664159 against the classical split-plot
  ANOVA F 0.7043484159877974 and 7.533106859784577 (computed from sums of
  squares); Satterthwaite gives 1.999999137 and 19.99999935.
- Unbalanced split plot (two split plots removed), contrast sow2 - sow3:
  KR `m = 18.05407` against Satterthwaite 18.07989, `lambda = 1`.
- Balanced one-way (6 groups of 4): `W` equals the closed-form variances and
  covariance of the REML ANOVA estimators to 1e-8 relative, `Phi_A = Phi`,
  `m = 5.0000000000000036` (exact `a - 1 = 5`).
- Balanced random coefficients (12 subjects, 4 times), joint test of both
  coefficients: `m = 10.000000000000004` (exact `a - d = 10`),
  `lambda = 10/11`, `lambda F = 25.434485865562838` against Hotelling
  `F = 25.434485991683854` (relative 5e-9), `Phi_A = Phi` to 1e-12.
- Refusals for ML fits, boundary fits, wrong-width, zero and mismatched
  `beta_h` inputs; dependent rows of `L` give the single-row result.

References: [REF-HALEKOH-HOJSGAARD-2014], [REF-PBKRTEST-SOURCE],
[REF-KUZNETSOVA-ETAL-2017],
[REF-SEARLE-CASELLA-MCCULLOCH-1992].
