# ADR-0256: Score interval for a ratio of proportions and simultaneous bands for the mean of curves

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.comparison.noninferiority_ratio` tests a ratio of two proportions against a
margin with the score statistic and the constrained maximum-likelihood
estimates of ADR-0241, but it gives no confidence interval for the ratio
(its module text lists the interval as not implemented). For
functional data, `measurement.data.interpretation` calibrates a max-statistic
constant from a known covariance (`simultaneous_constant`); a band for the
mean of curves observed on a common grid, with the constant estimated from the
curves themselves, was not available.

No source was read for this change. Every formula is derived here and checked
by independent routes in the tests; the multiplier bootstrap is classical and
is not cited, only checked.

## Decision

1. **A new module `measurement.comparison.ratio_interval` (layer 5)**, standard library
   only, importing `measurement.comparison.noninferiority_ratio` and
   `measurement.comparison.noninferiority` without editing them:
   - `ratio_score_interval(x1, n1, x2, n2, level)`: the set of ratios not
     rejected by the two-sided score test, its two ends found by bracketing
     and bisection on `log theta` [EQ-MEAS-INT-070]; `ratio_score_statistic`
     exposes the statistic at any ratio.
   - Zero counts are closed forms: no responders in group one gives a lower
     end of 0, none in group two an infinite upper end, none in both
     `[0, inf)`; each is named in `notes`.
   - `ratio_interval_coverage(n1, n2, p1_grid, p2_grid, level)`: exact
     coverage by enumeration of all tables, with the minimum and the mean over
     the grid [EQ-MEAS-INT-071].
2. **A new module `measurement.inference.functional_band` (layer 5)**:
   `simultaneous_mean_band(curves, ...)` returns the band `ybar +- c se` with
   `c` the seeded simulated quantile of the maximum of studentized deviations
   [EQ-MEAS-INT-072], by a studentized wild bootstrap (default, Rademacher or
   Gaussian multipliers) or by the Gaussian maximum with the sample
   correlation [EQ-MEAS-INT-073]. The pointwise and Bonferroni constants are
   returned beside it.
3. **No small-sample correction.** The Miettinen-Nurminen factor
   `(N - 1) / N` is not applied, and no continuity correction is offered.
4. **The band is for the mean curve only**, on one common grid; constant grid
   points have zero width and are left out of the maximum.

## Consequences

- The score interval is not conservative: its exact minimum coverage over the
  grid of 361 proportions is 0.9275 at `n = (12, 12)` and 0.9351 at
  `(25, 25)`, with means 0.9528 and 0.9516. A user who needs at least the
  nominal level at small samples needs an exact or corrected interval, which
  is not provided.
- The grid minimum is an upper bound of the minimum over all proportions.
- The Gaussian maximum ignores the estimation of the standard errors and
  under-covers slightly at `n = 30`; the studentized wild option is the
  default for that reason. Neither has a finite-sample guarantee.
- The simulation costs `B n m` operations per band in pure Python; a band with
  `n = 30`, `m = 8` and `B = 300` takes about 24 ms (default wild option, one run on the development machine).

## Verification evidence

`tests/test_ratio_interval_functional_band.py` (20 tests, about 20 s). No
roadmap fixture covers this package, so no `FX-` identifier is used; the
oracles are named in the test module.

- Inversion: on nine tables the statistic at the ends equals plus and minus
  1.959964 to 1e-9; a geometric grid of 181 ratios (level 0.9) is inside the
  interval exactly when `|z| <= z_crit`; the statistic decreases on 60 random
  tables.
- One-sided test of `measurement.comparison.noninferiority_ratio`: `p = 0.025` at the
  lower end (higher is better) and at the upper end (lower is better) to 1e-9,
  and the decision flips within a relative step of 1e-6.
- Swapping the groups gives `[1 / U, 1 / L]` to 1e-12, with zero counts.
- Table `(1, 1; 0, 1)` solved by hand: lower end `2 / z_crit^2 = 0.520636`.
- Exact coverage against a second enumeration with `math.comb`: 16 points of
  `n = (9, 11)` agree at 1e-12; the probabilities sum to 1 at 1e-12.
- Coverage report (361 grid points, level 0.95): minimum 0.92751 and mean
  0.95277 at `n = (12, 12)`; minimum 0.93507 and mean 0.95159 at `(25, 25)`.
- Seeded simulation, `n = (40, 40)`, 1200 draws: 0.9450 against exact 0.94785
  at `(0.3, 0.4)` and 0.9583 against 0.95061 at `(0.15, 0.1)`, both inside
  four MCSE (0.0064).
- Band: mean, standard error and limits equal direct formulas at 1e-12; one
  grid point gives `z_(0.975)` and two orthogonal points give
  `Phi^-1((1 + sqrt(0.95)) / 2)` within four quantile standard errors; three
  copies of a column give the same constant exactly; an affine map of the
  curves maps the band at 1e-10.
- Seeded coverage of the whole mean curve, `n = 30`, `m = 8`, 160 data sets
  (MCSE 0.0172): studentized wild 0.9563 (pointwise 0.7688, Bonferroni
  0.9625); Gaussian maximum 0.9375 (pointwise 0.7438, Bonferroni 0.9500). The
  constants are ordered pointwise < simultaneous < Bonferroni on the test data
  for both methods and the coverage is ordered on every data set.
