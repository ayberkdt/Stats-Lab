# ADR-0205: Sonoluminescent parity, fold-over aliasing and inter-block information

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.factorial.two_level` holds the two-level fractional factorials with their alias
algebra, `two_level_effects`, Lenth's method and a fold-over, and
`measurement.design.blocking.incomplete_blocks` holds the balanced incomplete block designs with the
intra-block analysis. Work package 07 of the measurement roadmap still lacked
a reproduction of a printed fractional-factorial case beyond the eddy-current
study, a check of the fold-over alias algebra against the data columns, and
the recovery of inter-block information, which an intra-block analysis
discards.

## Decision

1. **New module `measurement.design.blocking.alias_tables` (standard library only)**, built
   on `measurement.design.factorial.two_level` and `measurement.design.blocking.incomplete_blocks`, which are imported and not
   changed:
   - `nist_label`, `word_from_nist_label`: the handbook numbering of effects
     (`BG` is `27`) [EQ-MEAS-DOE-040];
   - `alias_effect_table`, `AliasEffectTable`, `AliasedEffect`: effect of
     every alias set with the effect of each member word, ranked by absolute
     size, and the cumulative residual standard deviation
     [EQ-MEAS-DOE-041];
   - `foldover_aliasing`, `FoldoverAliasing`, `empirical_alias_sets`: the
     defining words that survive a fold-over, the words confounded with the
     block indicator, and the alias partition found by comparing columns of
     the combined runs, with the agreement of the two [EQ-MEAS-DOE-042];
   - `interblock_analysis`, `InterblockFit`, `interblock_weights`,
     `combined_contrast_variance`: intra-block, inter-block and weighted
     estimates of treatment effects of a balanced incomplete block design,
     with the weights estimated from the data or supplied
     [EQ-MEAS-DOE-043], [EQ-MEAS-DOE-044], derived here.
2. **The handbook is reproduced where the data agree and the differences are
   recorded.** The printed numbers come from the text of the pages; the Yates
   table and the plots are images and were not read. The data (16 rows of
   `INN.DAT`, SHA-256 1ae4064c...bad1db2) are copied into the test with the
   source and hash, and every printed value is compared at half a unit of its
   last printed digit; the values that fail are asserted to fail by the
   amount stated below, not adjusted.
3. **The estimated weights are plug-in weights.** The returned variance of the
   combined contrast treats them as known and is optimistic; the combined
   estimator with estimated weights is compared with the intra-block
   estimator in a seeded simulation, which is evidence, not a proof of a
   uniform improvement. When the estimated block-total variance falls below
   the within-block variance it is raised to it (`truncated`), and
   estimating the weights is refused for `b <= v`.
4. **No new fixture identifier.** The roadmap catalogue has no fixture for
   these tools, so the tests carry no `FX-` identifier; the benchmark row of
   work package 17 is not changed.

## Consequences

- The `2^(7-3)` fraction of the study has every defining word of even
  length, so a full fold-over repeats the same 16 settings; only a fold-over
  on a subset of the letters separates anything (on `X2`, the interactions
  of `X2` with the other factors become free of other two-factor terms).
  `foldover_aliasing` reports this instead of building a 32-run design that
  adds nothing.
- The inter-block analysis assumes one blocking factor, equal block sizes
  and independent normal-like errors; designs with `b = v` (symmetric) have
  inter-block estimates with no residual degrees of freedom and need
  supplied variances. Partially balanced designs, resolvable designs with
  replicates as a stratum, and unequal block sizes are not covered.
- The alias table lists one effect per alias set; it makes no claim about
  which of the confounded words is responsible, which the handbook states as
  well.

## Verification evidence

`tests/test_design_fractional_parity.py` (no roadmap fixture, so no `FX-`
identifiers):

- Design: the rows from `E = BCD`, `F = ACD`, `G = ABC` equal the 16 rows of
  `INN.DAT`; the data columns obey `5 = 234`, `6 = 134`, `7 = 123`; the
  defining words are 1237, 1256, 1346, 1457, 2345, 2467 and 3567 (resolution
  IV); the seven sets of three two-factor interactions printed in section
  5.6.2.6 are reproduced, every main effect is aliased with four three-factor
  interactions, and the remaining three-factor interactions form one set of
  seven.
- Mean and effects (computed, exact decimals): mean 110.60625 (printed
  110.6063, a tie at half a unit, reproduced); `X1*X3` 70.0125 (printed
  70.0125, reproduced); `X7` -78.1125 (printed -78.1), `X1` 66.2125 (66.2),
  `X2*X3` -63.4625 (-63.5), `X1*X2` -59.5625 (-59.6) and `X2` -78.6125
  (-78.6) reproduced at the printed digit; `X6` -9.0375, `X5` 7.4875 and
  `X4` 3.7125 inside the ranges of section 5.6.2.2. The ranked order of the
  15 sets of section 5.6.2.6 is reproduced, with all of the first seven above
  50 and the last eight below 20.
- Not reproduced: the printed `X2` effect -78.6126 (computed -78.6125, exact;
  a difference of 1e-4, one unit of the printed digit); `X3` = 63.5 in
  section 5.6.2.10 (computed 63.8125; 63.5 is the size of the group `X2*X3`
  = -63.4625); section 5.6.2.7 puts `X1*X2` in a cluster with
  `|effect| > 60` (computed 59.5625); the coefficient 33.106245 of `X1` in the
  prediction equation (computed 33.10625, five units of the last printed
  digit, probably single-precision rounding in the source).
- Prediction equation: the coefficients are half the effects; -39.3063,
  -39.0563, 35.00625, 31.90625 and -29.781 are reproduced. The printed term
  `X1 X5` with coefficient -31.7313 is not the data's `X1*X5` (coefficient
  -0.28125, effect -0.5625, ranked last in section 5.6.2.6): -31.7313 is half
  the effect -63.4625 of the set `X2*X3 = X4*X5 = X1*X7` that section
  5.6.2.6 ranks sixth. Taken literally the printed equation has residual
  standard deviation 65.38 on 8 degrees of freedom; with `X2*X3` in place of
  `X1 X5` it has 16.82. The source is not corrected here.
- Cumulative residual standard deviation: 94.9108 for the mean alone (printed
  "95") and 16.8176 after the seven terms (printed "17"), each
  `sqrt(RSS_j / (16 - 1 - j))`, equal to the orthogonality identity
  `RSS_j = SS_total - 16 sum c^2` and to the residuals of the fitted
  seven-term model to 1e-9; the sequence then falls to 13.07 with the eighth
  set, a drop of 3.75 against 6.1 or more for each of the first seven.
- Fold-over: for `C = AB` the full fold-over is the `2^3` factorial with
  `ABC` confounded with blocks; for `D = ABC` folding on `A` removes `ABCD`
  and folding on `A` and `B` keeps it and repeats the original runs; for the
  sonoluminescent fraction a full fold-over keeps all seven words and
  repeats the 16 runs, and folding on `X2` keeps 1346, 1457 and 3567, removes
  1237, 1256, 2345 and 2467 and leaves `X1*X2`, `X2*X3`, `X2*X4`, `X2*X5`,
  `X2*X6` and `X2*X7` unaliased; in every case the algebraic and the
  column-comparison partitions agree to order 4.
- Inter-block information: noise-free data are recovered by the intra-block,
  inter-block and combined estimates to 1e-11 on the designs `(5, 10, 6, 3,
  3)` and `(4, 6, 3, 2, 1)`; with block effects and no error the intra and
  combined estimates stay exact while the inter-block estimate is off by more
  than 0.05; the intra-block effects and the error variance equal
  `analyze_bibd` to 1e-12; the inter-block effects and the block-total
  variance equal an exact rational least-squares fit of the block totals to
  1e-10; with supplied variances the combined effects and the contrast
  variance equal an exact rational generalized-least-squares solution of the
  random-block model to 1e-10 on the all-triples design on 5 treatments, on
  the affine plane of order 3 and (effects) on the Fano plane (`b = v`).
- Variances (design `(5, 10, 6, 3, 3)`, `sigma = 1`, `sigma_b = 0.5`, 10 000
  seeded data sets, four contrasts): mean squared error of a treatment
  difference 0.39922 (intra; formula 0.4, MCSE of one contrast 0.0057), 3.48935 (inter;
  formula 3.5) and 0.35642 (combined at the true weights; formula 0.358974),
  all within four MCSE, with biases within four standard errors; the combined
  estimator at the true weights is better than the intra-block and the
  inter-block estimators, and with estimated weights the mean squared error is
  0.36436, also below the intra-block value. The combined variance equals
  `2 sigma^2 / r` at `sigma_b = 0` and tends to `2 k sigma^2 / (lambda v)` as
  `sigma_b` grows.
