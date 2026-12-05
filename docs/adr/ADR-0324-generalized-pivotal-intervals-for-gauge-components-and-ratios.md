# ADR-0324: Generalized pivotal intervals for single gauge components and gauge ratios

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.quality_control.msa_intervals` gives modified large-sample intervals only for
non-negative combinations of mean squares (the repeatability, the gauge
variance and the total variance of a balanced crossed gauge study), and a
percentile parametric bootstrap whose simulated coverage is 0.82 to 0.87. The
single components `sigma_O^2`, `sigma_PO^2` and `sigma_P^2` are differences of
mean squares and the gauge ratios are quotients, so the first construction
does not apply. The modified large-sample interval for a combination with
negative coefficients is a published interval whose formula was not read, so
it is not implemented under that name.

## Decision

1. **New module `measurement.quality_control.msa_pivotal` (layer 5)**, standard library only:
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
2. **Negative pivot draws.** The ends of a single component are those of
   the untruncated pivot, then both cut at zero; the cut does not change
   whether a positive value is covered, and for a true value of zero it can
   only add coverage. Inside the gauge variance and the ratios the component
   pivots are truncated at zero, as the fit truncates its estimates; this
   changes the pivot and can change the coverage. `negative_fraction` counts
   the negative pivot draws of a single component or combination, and for the
   gauge variance and the ratios the draws with a truncated component pivot.
   A note about a cut is added only when an end is at zero. An end cut at zero
   has no Monte Carlo standard error (`None`). A chi-square draw that
   underflows to zero is refused.
3. **Derived here, classical and not read.** The pivot is derived here from
   the chi-square laws of the balanced mean squares. The generalized pivotal
   quantity concept and the independence and chi-square laws are classical
   and were not read in this work. Published generalized confidence intervals
   for gauge studies (for example in [REF-BURDICK-BORROR-MONTGOMERY-2005])
   were not read; the intervals here, in particular the truncation of the
   component pivots at zero inside the gauge variance and the ratios, are this
   package's construction, and no equivalence with any published interval was
   checked or is claimed. No guarantee of exact coverage is claimed for any
   quantity with more than one term.
4. **No modified large-sample interval with negative coefficients.** The
   published intervals for those combinations were not read and are not
   implemented; `mls_interval` still refuses a negative coefficient.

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

`tests/test_measurement_msa_pivotal.py` (17 tests). Fixture IDs in the test
names and docstrings; every other oracle is an independent route.

- FX-06-GRR-BALANCED: the point estimates equal the stored components 0.014,
  -0.0007916666667, 0.03329166667, 2.139875, the truncated gauge variance
  0.04729166667 and the gauge contribution 2.162234245 per cent within half a
  unit of the last stored digit; the repeatability interval (15 degrees of
  freedom, 60000 draws, seed 3) differs from the exact chi-square ends
  0.00763959 and 0.0335349 by 1.82 and -1.33 Monte Carlo standard errors.
- One term: 100000 draws, `ms = 2.5`, `nu = 18`, `c = 0.5`: ends 0.714285 and
  2.74240 against the exact 0.713688 and 2.73365, differences 0.32 and 0.80
  Monte Carlo standard errors (0.00184 and 0.0110). For `ms = 0.35`, `nu = 2`
  (100000 draws, seed 21) the pivotal ends 0.0939416 and 13.5786 against
  `mls_interval` 0.0948798 and 13.8243, within four Monte Carlo standard errors
  (0.00049 and 0.215).
- Difference of two mean squares (`0.5 * 9 * 3.0 / W_1 - 0.5 * 18 * 1.2 / W_2`):
  by Simpson quadrature of the chi-square density the distribution function at
  the percentiles of 100000 draws is 0.024353 and 0.974278 against 0.025 and
  0.975 (differences -6.5e-4 and -7.2e-4, window 1.97e-3); 8000 quadrature
  intervals give 0.024353 as well; the mass at 1e6 is 1 - 2e-12.
- Negative component pivots: the fraction of negative interaction pivots in
  FX-06-GRR-BALANCED is 0.54982 over 50000 draws against the F(8, 15) tail
  0.54964 beyond `MS_PO / MS_E = 0.8869` (difference 0.00018, window 0.0089);
  the interaction interval is [0, 0.01547] (20000 draws, seed 1) with a note
  that says the lower end is cut at zero and has no Monte Carlo error. The
  notes of the gauge variance and the three ratios (20000 draws, seed 17) say
  that 0.543 of the draws had a truncated component pivot and none claims an
  end at zero.
- Combination pivot: `4 * 0.9 / W_1 - 12 * 1.0 / W_2` has the negative
  fraction 0.5014 over 20000 draws (seed 3) against the F(4, 12) tail beyond
  0.9, 0.49404 (window 0.0141), the lower end is cut at zero with `None` as
  its error and a note; the three-term case with coefficients 0.25, -0.5, 0.1
  has 0.1672 negative draws.
- Components of the crossed study by quadrature (40000 draws, seed 2, 1000
  Simpson intervals): the distribution function at 10 interior ends of
  FX-06-GRR-BALANCED and of a simulated 6 x 8 x 3 study with large operator
  and interaction variances differs from 0.025 or 0.975 by at most 0.00099
  (window 0.0031).
- Gauge variance and combination from the same draws (20000 draws, seed 5):
  with no truncation (0 negative component draws, 6 x 8 x 3 study) the ends
  agree to 1.4e-16 relative; on FX-06-GRR-BALANCED (0.547 truncated draws) the
  lower end of the gauge variance is 0.023016 against 0.021631 for the
  combination, the upper ends 1.46065 and 1.45933.
- Monte Carlo error scale: for the one-term pivot (20000 draws, seed 31) the
  batch error is 0.87 and 1.03 times the order-statistic error
  `sqrt(q (1 - q) / D) / f_T(x_q)` at the lower and upper end (window 0.5 to
  1.5). Measured calibration against the standard deviation over seeds: within
  about 7 per cent at 20000 draws, 15 to 18 per cent low at 1000 draws for a
  difference of mean squares; a note appears when a batch has fewer than 10
  draws beyond an end.
- Ratios from one set of draws: `GRR / total` and `sigma_P^2 / GRR` ends agree
  through `1 / (1 + x)`, and `sigma_P^2 / total` and `GRR / total` through
  `1 - x`, within 1e-6 (measured at most 1.1e-8).
- Modified large-sample comparison (measured, not an equality): the gauge and
  total variance of FX-06-GRR-BALANCED and of two simulated studies, 40000
  draws; the largest relative differences of the ends are 0.064 (a lower end)
  and 0.069 (an upper end), both for the total variance; the test window is
  0.15. For the stored study the total variance is [0.8654, 19.00] against
  [0.8131, 17.79]. The pivotal interval compared is that of the untruncated
  combination with the coefficients of [EQ-MEAS-MSA-011], not the truncated
  `grr_variance` of `crossed_pivotal_intervals`.
- Coverage in the test: 50 simulated whole studies per cell, three cells
  (10 x 3 x 2 and 20 x 3 x 3 with the small operator variance, 5 x 4 x 3 with
  the large one), 1000 draws: coverage 0.90 to 1.00, repeatability within four
  standard errors of 0.95, floor 0.80 (this size cannot see a shortfall of a
  few per cent).
- Coverage measured offline, 1500 studies per cell, 4000 draws (standard error
  0.0056 at 0.95), designs 10 x 3 x 2, 5 x 4 x 3 and 20 x 3 x 3 and variances
  (4, 1, 0.5, 1) and (4, 0.02, 0.5, 1): between 0.928 and 0.965 for every
  quantity. The gauge variance with the small operator variance fell short:
  0.941, 0.928 and 0.949 (0.924, 0.937 and 0.955 in a second run), where the
  pivot without truncation covered 0.942, 0.949 and 0.962 and the modified
  large-sample interval 0.951, 0.953 and 0.965. The shortfall of the truncated
  gauge variance is entirely at the lower end: in 1500 studies per design with
  the small operator variance (2000 draws, seed 12345) the
  true value lay below the lower end in 0.061, 0.074 and 0.048 of the studies
  and above the upper end in 0.000, 0.000 and 0.001 (nominal 0.025 each), so
  the upper end is conservative and the lower end must not be read as a
  one-sided bound. Repeatability 0.931 at 5 x 4 x 3
  equals the 0.933 of the exact interval on the same studies. Details in
  [EQ-MEAS-MSA-082]; these runs are not part of the test suite.
- Refusals: a degree of freedom of 0.01 (chi-square draw underflowed) raises
  `ValueError`, as do a zero repeatability mean square, a boolean degree of
  freedom (`TypeError`) and a boolean seed (`TypeError`).
- Pinned composition: the part pivot (`MS_PO` subtracted, not `MS_E`), the
  composition and truncation of the gauge variance and the `1 / sqrt(20)` of
  the batch error each make at least one test fail when changed (replacing
  `MS_PO` by `MS_E` in the part, dropping the interaction from the gauge
  variance, leaving it untruncated, or dropping `1 / sqrt(20)`).
- Seed reproducibility: two calls with one seed agree by `repr` and field by
  field, another seed does not.
