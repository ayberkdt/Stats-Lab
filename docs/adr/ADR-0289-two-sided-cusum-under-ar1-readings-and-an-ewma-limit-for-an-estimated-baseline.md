# ADR-0289: The two-sided CUSUM under autocorrelated readings and an EWMA limit that accounts for an estimated baseline

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.quality_control.monitor_two_sided` gives the run length of the two-sided CUSUM for
independent readings, and `measurement.quality_control.monitor_delay_ar1` and
`measurement.quality_control.monitor_steady_ar1` give the upper one-sided CUSUM and the EWMA
under AR(1) readings; the two-sided chart under AR(1) readings was left out
because the pair of statistics together with the last reading lives on a
three-dimensional state. `measurement.quality_control.monitor_baseline_ar1` designs a CUSUM
limit for an estimated baseline by a bootstrap, but an EWMA limit that depends
on the baseline estimated from `m` in-control readings was not available: the
asymptotic limit of `measurement.quality_control.monitors.EwmaMonitor` ignores that `xbar` and
`s` are random.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. The repeat-or-redraw (lattice AR(1))
chain and the equivariance of the EWMA under a change of scale are classical
and were not read; both are checked in the tests.

## Decision

1. **New module `measurement.quality_control.monitor_two_sided_ar1` (layer 5)**, standard
   library only, using the private helpers of `measurement.quality_control.monitor_two_sided`,
   `measurement.quality_control.monitors` and `measurement.quality_control.monitor_steady_ar1`; it changes no
   existing module and its public names are exported from
   `uncertis.measurement`:
   - `cusum_markov_lattice_arl`, `cusum_markov_lattice_signal_probabilities`,
     `dar1_chain`, `cusum_lattice_dar1_arl`,
     `cusum_lattice_dar1_signal_probabilities` and
     `cusum_lattice_dar1_limit`: the exact rational chain on
     `(C+, C-, last reading)` for readings that are a finite Markov chain on
     integers, with the repeat-or-redraw chain as the lattice AR(1)
     [EQ-MEAS-QC-080];
   - `cusum_two_sided_arl_ar1` and `cusum_two_sided_signal_probabilities_ar1`:
     the joint grid of the two statistics and the last reading for Gaussian
     AR(1) readings [EQ-MEAS-QC-081];
   - `cusum_two_sided_residual_arl`: the chart of prediction errors with a
     known coefficient, as an independent two-stage chain [EQ-MEAS-QC-082];
   - `cusum_two_sided_run_length_study`, `RunLengthStudy` and
     `cusum_two_sided_limit_ar1`: seeded run lengths on readings or on
     residuals with a possibly wrong filter coefficient, and the threshold for
     a target run length [EQ-MEAS-QC-083].
2. **New module `measurement.quality_control.monitor_ewma_baseline` (layer 5)**, standard
   library only:
   - `ewma_baseline_conditional_arl`, `ewma_arl_estimated_baseline` and
     `EstimatedBaselineRunLength`, `ewma_estimated_baseline_study` and
     `BaselineChartStudy`: the conditional run length given the baseline, its
     average over the baseline and a simulation from raw readings
     [EQ-MEAS-QC-084];
   - `ewma_width_for_arl`, `ewma_exceedance_probability`,
     `ewma_limit_estimated_baseline` and `EstimatedBaselineLimit`: the width
     for which the conditional run length reaches a target with a stated
     probability [EQ-MEAS-QC-085], with the rates at which it tends to the
     known-baseline width [EQ-MEAS-QC-086].
3. **Exact where the state is finite, a stated approximation otherwise.** On
   integers the chain is solved in rational arithmetic and compared with
   exhaustive enumeration. For Gaussian readings the grid is an approximation
   that converges with the grids and carries an error of a few percent at the
   default sizes; the documentation says so and the tests compare it with the
   one-sided Nystroem solution and with seeded runs.
4. **Equal-width cells for the last reading, with the conditional mean and
   variance of the cell.** Equiprobable cells were tried first and converged
   much more slowly (see EQ-MEAS-QC-081); the variance of the next reading
   includes the spread of the previous reading inside its cell.
5. **The estimated baseline is a width and a shift.** By scale equivariance the
   EWMA run length given `(xbar, s)` is the known-baseline run length at the
   width `L s / sigma` and the shift `(mu - xbar) / sigma`; the averaged run
   length therefore reuses `ewma_arl` and inherits its discretization, which
   cancels in comparisons at the same number of cells.
6. **The exceedance limit is computed from one root per quadrature node.**
   `{CARL >= tau}` is `{L W >= width*(Z / sqrt(m))}` and `width*` does not
   depend on `L`, so the probability is a sum of chi-square survival
   functions and the limit is a cheap root; with the scale known it is one
   root solve.
7. **A clustered Gauss-Legendre rule for the baseline mean.** The run length is
   a narrow bump in the shift and a Gauss-Hermite rule of 16 nodes is 0.3
   percent off at `m = 25`; the composite rule is within 1e-8 of Simpson
   integration.

## Consequences

- The grid chain costs `(n^2 n_z)^3` operations; the default `(6, 10)` takes
  about two seconds and refinements beyond 500 states are impractical in pure
  Python. At the default sizes the run length is a few percent above seeded
  runs in the cases tried.
- The exact lattice chain is for readings with a finite state space and says
  nothing exact about Gaussian readings.
- With the scale estimated the mean run length is dominated by baselines with a
  large estimated scale and can be astronomically large for short baselines;
  the harmonic average and the mass left out of the quadrature are reported.
- The exceedance limit with an estimated scale tends to the known-baseline
  limit only at the rate `m^-1/2`, not `1 / m`; a user who wants a limit close
  to the known one needs a long baseline.
- The residual chart is exact only for a known coefficient; a coefficient taken
  from a fit that is wrong is simulated, not computed.
- Not covered: an out-of-control exceedance design (the shift in the process
  makes the run length not even in the baseline error), an estimated
  autocorrelation together with an estimated baseline for the EWMA, CUSUM
  limits that account for an estimated baseline by a quadrature (the bootstrap
  of `measurement.quality_control.monitor_baseline_ar1` remains the only such rule), and
  non-normal readings.

## Verification evidence

`tests/test_measurement_monitor_two_sided_ar1.py` (no roadmap fixture):

- Exact lattice chain: at `phi = 0` equal as fractions to `cusum_lattice_arl`
  (six cases); run lengths 12, 149/15, 9, 69/7 at `phi = 0, 1/4, 1/2, 3/4`
  for the three-point law with `k = 0`, `h = 3`, equal to a float tail sum to
  1e-9; signal probabilities equal to the walk over every path (`3^8`, `5^6`
  and a skewed two-state chain with nine readings); the correlation of the
  repeat-or-redraw chain is `phi^t` for `t = 1, 2, 3` as fractions; the integer
  threshold search equals a scan of every threshold.
- Gaussian grid: at `phi = 0` equal to `cusum_two_sided_arl` to 2.2e-16
  relative (56.73695); in control at `phi = 0.5` the grids 3/4, 4/8, 5/16 and
  6/20 give 24.1611, 21.3636, 21.1216, 21.0466 against 20.9397 (standard error
  0.1696) from 12000 seeded runs; the upper chart against `cusum_arl_ar1`:
  113.55 against 115.19 at `phi = -0.5` and 26.097 against 26.051 at
  `phi = 0.5` (`k = 0.5`, `h = 2`).
- Residual chart: in control 58.46781 for every `phi`; shifted 13.4236
  against 13.376 (standard error 0.131), 3.6183 against 3.6213 (0.0162) and
  14.9755 against 14.9699 (0.1665) from seeded runs.
- Threshold: 6.296933 for a target of 100 at `phi = 0.5` on the `(4, 6)` grid,
  bracketed by an exhaustive scan; 4.008806 for 150 at `phi = 0` equal to a
  bisection on the independent chain to 1e-6.

`tests/test_measurement_monitor_ewma_baseline.py` (no roadmap fixture):

- Conditional run length equal to a Brook-Evans chain for `N(a, b^2)` readings
  to 1e-9 relative; the averaged run length equal to Simpson integration to
  1e-8 relative (222.14811, `m = 25`, `L = 2.86`, 21 cells) and unchanged to
  2e-5 when the rule orders are raised (100.937 against 108.447 known,
  `m = 40`, `L = 2.4`); seeded baselines give 105.19 (standard error 4.35) and
  an exceedance fraction 0.2875 (0.0131) against 0.2948.
- Width with the scale known: `ARL(L, z_q / sqrt(m)) = 370` to 1e-6 and the
  exceedance probability 0.9 to 1e-8; with the scale estimated (`m = 30`) the
  width is 3.8894 against 2.8718 and the probability is 0.9 to 1e-8, seeded
  draws giving 0.893 (binomial error 0.0095).
- Rates: `m (ARL_m - ARL_inf)` tends to the finite-difference constant
  -11137 (-11063 at `m = 12800`), `m (L_m - L_0)` to 28.805 (28.789 at
  `m = 25600`), and `sqrt(m)(L_m - L_0)` to 2.602 with the gap times
  `sqrt(m)` near 15.
