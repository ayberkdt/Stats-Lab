# ADR-0324: Generalized pivotal intervals for single gauge components and gauge ratios

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.msa_intervals` gives modified large-sample intervals only for
non-negative combinations of mean squares (the repeatability, the gauge
variance and the total variance of a balanced crossed gauge study), and a
percentile parametric bootstrap whose simulated coverage is 0.82 to 0.87. The
single components `sigma_O^2`, `sigma_PO^2` and `sigma_P^2` are differences of
mean squares and the gauge ratios are quotients, so the first construction
does not apply. The modified large-sample interval for a combination with
negative coefficients is a published interval whose formula was not read, so
it is not implemented under that name.

## Decision

1. **New module `measurement.msa_pivotal` (layer 5)**, standard library only:
   - `pivotal_combination_interval`: the generalized pivotal interval of
     `sum c_i E_i` with coefficients of any sign, from the chi-square laws of
     independent mean squares, `R_i = nu_i ms_i / W_i`, percentiles of a
     stated number of seeded draws, with a batch Monte Carlo standard error of
     each end [EQ-MEAS-MSA-080];
   - `crossed_pivotal_intervals`: the four pivots drawn once and shared by
     the components, the gauge variance and the ratios `GRR / total`,
     `sigma_P^2 / GRR` and `sigma_P^2 / total` [EQ-MEAS-MSA-081];
   - `PivotalInterval` (ends, level, method, draws, Monte Carlo standard
     errors, fraction of negative component pivots, notes) and
     `CrossedPivotalIntervals`.
2. **Negative pivot draws.** The ends of a single component are those of the
   untruncated pivot, then both cut at zero, which does not change which
   non-negative values are covered. Inside the gauge variance and the ratios
   the component pivots are truncated at zero, as the fit truncates its
   estimates; this changes the pivot and can change the coverage. The fraction
   of negative draws is returned and a note is added when it exceeds half the
   tail probability.
3. **Derived here, classical and not read.** The pivot is derived here from
   the chi-square laws of the balanced mean squares. The generalized pivotal
   quantity concept and the independence and chi-square laws are classical
   and were not read in this work. No guarantee of exact coverage is claimed
   for any quantity with more than one term.
4. **No modified large-sample interval with negative coefficients.** It is
   not implemented; `mls_interval` still refuses a negative coefficient.

## Consequences

- The single components and the ratios now have an interval with a stated
  method, number of draws and Monte Carlo error. The interval is random
  (seeded) and is not exact; where the simulated coverage falls short it is
  stated next to the numbers below and in [EQ-MEAS-MSA-082].
- The three ratios are monotone functions of one another draw by draw, so
  their intervals carry one coverage, not three.
- The intervals of ratios involving a part variance with small degrees of
  freedom are long-tailed; the Monte Carlo error of the upper end can be
  large (FX-06-GRR-BALANCED: the upper end of `sigma_P^2 / GRR` has a Monte
  Carlo standard error of 9.5 on a value of 338.3 with 20000 draws, seed 1).
- The modified large-sample interval for a combination with negative
  coefficients, the Burdick-Borror-Montgomery intervals for the single
  components and the ratios as published, and a comparison with them remain
  open.

## Verification evidence

`tests/test_measurement_msa_pivotal.py` (11 tests). Fixture IDs in the test
names and docstrings; every other oracle is an independent route.

- FX-06-GRR-BALANCED: the point estimates equal the stored components 0.014,
  -0.0007916666667, 0.03329166667, 2.139875, the truncated gauge variance
  0.04729166667 and the gauge contribution 2.162234245 per cent within half a
  unit of the last stored digit; the repeatability interval (15 degrees of
  freedom, 60000 draws, seed 3) differs from the exact chi-square ends
  0.00763959 and 0.0335349 by 1.82 and -1.33 Monte Carlo standard errors.
- One term: 200000 draws, `ms = 2.5`, `nu = 18`, `c = 0.5`: ends 0.713228 and
  2.73169 against the exact 0.713688 and 2.73365, differences -0.34 and -0.34
  Monte Carlo standard errors (0.00134 and 0.00575). For `ms = 0.35`, `nu = 2`
  the pivotal ends 0.0938378 and 13.8585 against `mls_interval` 0.0948798 and
  13.8243, within four Monte Carlo standard errors (0.00032 and 0.169).
- Difference of two mean squares (`0.5 * 9 * 3.0 / W_1 - 0.5 * 18 * 1.2 / W_2`):
  by Simpson quadrature of the chi-square density the distribution function at
  the percentiles of 100000 draws is 0.024353 and 0.974278 against 0.025 and
  0.975 (differences -6.5e-4 and -7.2e-4, window 1.97e-3); 8000 quadrature
  intervals give 0.024353 as well; the mass at 1e6 is 1 - 2e-12.
- Negative component pivots: the fraction of negative interaction pivots in
  FX-06-GRR-BALANCED is 0.54851 over 100000 draws against the F(8, 15) tail
  0.54964 beyond `MS_PO / MS_E = 0.8869` (difference -0.0011, window 0.0063);
  the interaction interval is [0, 0.01547] (20000 draws, seed 1) with a note.
- Ratios from one set of draws: `GRR / total` and `sigma_P^2 / GRR` ends agree
  through `1 / (1 + x)`, and `sigma_P^2 / total` and `GRR / total` through
  `1 - x`, within 1e-6 (measured at most 1.1e-8).
- Modified large-sample comparison (measured, not an equality): the gauge and
  total variance of FX-06-GRR-BALANCED and of two simulated studies, 40000
  draws; the largest relative differences of the ends are 0.064 (a lower end)
  and 0.069 (an upper end), both for the total variance; the test window is
  0.15. For the stored study the total variance is [0.8654, 19.00] against
  [0.8131, 17.79].
- Coverage in the test: 50 simulated whole studies per cell, six cells, 1000
  draws: coverage 0.90 to 1.00, repeatability within four standard errors
  of 0.95, floor 0.80 (this size cannot see a shortfall of a few per cent).
- Coverage measured offline, 1500 studies per cell, 4000 draws (standard error
  0.0056 at 0.95), designs 10 x 3 x 2, 5 x 4 x 3 and 20 x 3 x 3 and variances
  (4, 1, 0.5, 1) and (4, 0.02, 0.5, 1): between 0.928 and 0.965 for every
  quantity. The gauge variance with the small operator variance fell short:
  0.941, 0.928 and 0.949 (0.924, 0.937 and 0.955 in a second run), where the
  pivot without truncation covered 0.942, 0.949 and 0.962 and the modified
  large-sample interval 0.951, 0.953 and 0.965. Repeatability 0.931 at 5 x 4 x 3
  equals the 0.933 of the exact interval on the same studies. Details in
  [EQ-MEAS-MSA-082]; these runs are not part of the test suite.
- Seed reproducibility: two calls with one seed agree by `repr` and field by
  field, another seed does not.
