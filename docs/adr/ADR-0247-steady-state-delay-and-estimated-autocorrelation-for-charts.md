# ADR-0247: Steady-state delay and estimated autocorrelation for charts under AR(1) readings

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0233 gave the run length and the conditional expected detection delay of the
EWMA and of the upper one-sided CUSUM when the readings are a stationary AR(1)
process, and listed three items as not started: a steady-state delay (a change
after an infinitely long in-control run), an estimated autocorrelation, and
corrected limits chosen to restore a target in-control run length. In practice
the autocorrelation is estimated from a Phase I record, so the limits inherit
the sampling error of the estimate, and the run length obtained is random.

No source was read for this change. The chart statistics are those of
[REF-PAGE-1954] and [REF-ROBERTS-1959]; every formula below is derived here and
checked by an independent route in the tests. The variance `(1 - phi^2) / n`
of the lag-one sample autocorrelation is a classical large-sample result that
was not read; the tests compare it with a replicated estimator.

## Decision

1. **A new module `measurement.quality_control.monitor_steady_ar1` (layer 5)**, standard library
   only, that imports `measurement.quality_control.monitor_delay_ar1` without changing it.
2. **Steady-state delay** [EQ-MEAS-QC-060]: `ewma_steady_delay_ar1` and
   `cusum_steady_delay_ar1` return `lim E[T - tau | T > tau]` as `tau` grows, as
   `l g / l 1`, with `l` the left Perron eigenvector (the quasi-stationary law of
   the (statistic, last noise value) pair on the same Nystroem grid) found by
   power iteration, and `g` the mean delay from each node. The residual-chart
   versions `ewma_residual_steady_delay` and `cusum_residual_steady_delay` apply
   the shifts of [EQ-MEAS-QC-053]; at `phi = 0` they are the steady-state delay of
   independent readings, which the library had not offered.
3. **Estimated autocorrelation** [EQ-MEAS-QC-061, EQ-MEAS-QC-062]:
   `lag_one_estimate_law` gives the normal law of the sample lag-one
   autocorrelation; `ewma_limit_for_arl_ar1` and `cusum_limit_for_arl_ar1` design
   the limit for a target run length at a given `phi`; `ewma_estimated_phi_study`
   and `cusum_estimated_phi_study` return an `EstimatedLimitStudy` with the run
   length actually obtained at the true `phi` for the limit designed at the
   estimate, averaged over the law of the estimate by Gauss-Hermite quadrature:
   mean, standard deviation, mean false-alarm rate and quantiles.
4. **Correction of the limit** [EQ-MEAS-QC-063]: `ewma_limit_correction` and
   `cusum_limit_correction` return the constant added to the designed limit so
   that the mean run length (`criterion="arl"`) or the mean false-alarm rate
   (`"rate"`) equals the target. It depends on a planning `phi` and on the record
   length.
5. **Not implemented, stated plainly.** The two-sided CUSUM; a law of the
   estimate other than normal (the bias of a short record is an argument, not
   computed); an estimate of `phi` that is itself estimated jointly with the
   mean and variance of the baseline; a guarantee for one chart, since only the
   expectation over the law of the estimate is set; estimates above about 0.6 to
   0.7 on the default grids (the design is then inaccurate, and nodes beyond
   `+-0.95` are rejected).

## Consequences

- The steady-state delay is close to the delay after five in-control readings
  for these charts (EWMA `lambda = 0.2`, `L = 2`, `delta = 1`, `phi = 0.5`:
  6.0272 against 6.0258, and 5.0659 against 5.0702 at `phi = -0.5`), so for these
  designs the quasi-stationary law is reached within a few readings; this was
  not checked for designs with much longer run lengths.
- The mean in-control run length with an estimated autocorrelation exceeds the
  target, and the run length of a single chart is widely spread (EWMA
  `lambda = 0.2`, target 100, true `phi = 0.4`, 100 readings: mean 108.49,
  quantiles 61.66, 100.00 and 183.45 at 0.05, 0.5 and 0.95).
- The estimate-dependent design costs one run-length solve per quadrature node
  and per secant step; with the (10, 8, 24) grid a study takes about 4 s and a
  correction about 5 s. The correction is a plug-in at a planning `phi`.
- Tests take about 70 s because every study solves dense systems and the
  simulations are seeded; the file is longer than the usual 20 s.
- Not started: the two-sided CUSUM, a joint estimate of the baseline, a
  correction as a function of the estimate (not a constant), a confidence
  statement for a single chart, and a higher-order autoregression.

## Verification evidence

`tests/test_measurement_monitor_steady_ar1.py` (21 tests, about 70 s). The
roadmap has no fixture for these charts, so the oracles are named `ORACLE-...`:

- ORACLE-STEADY-CED: the steady-state delay equals `CED(150)` of
  `ewma_delay_ar1` / `cusum_delay_ar1` on the same grid within 1e-9 relative:
  EWMA `lambda = 0.2`, `L = 2.7`, `delta = 1`: 9.189615 at `phi = 0.5` and
  8.543213 at `phi = -0.4`; CUSUM `k = 0.5`, `h = 3`, `phi = 0.5`: 6.813743.
- ORACLE-STEADY-BE: at `phi = 0` the result equals a Brook-Evans cell chain
  written in the test (left Perron vector by power iteration, 60 and 120 cells,
  extrapolated with the `1 / N^2` error) within 5e-4: EWMA 8.575132 against
  8.575121 (shift 1) and 3.313041 against 3.313044 (shift 2); CUSUM 5.852717
  against 5.852716. ORACLE-STEADY-RESIDUAL-BE: the residual charts at `phi = 0`
  give 8.575121 and 5.852717 against the same references.
- ORACLE-STEADY-SHEWHART: `lambda = 1`, `phi = 0` gives `1 / P(signal)` within
  1e-8. ORACLE-STEADY-SIMPSON: `lambda = 1`, `L = 2` against a Simpson solution
  (161 points) of the one-dimensional problem with its own power iteration:
  13.482149 and 13.482149 (`phi = 0.5`, shift 0.7), 9.834696 and 9.834696
  (`phi = -0.4`), 25.924810 and 25.924810 (`phi = 0.5`, shift 0), within 1e-6.
  ORACLE-STEADY-RESIDUAL-SHEWHART: `1 + (1 - p_a) / p_b` within 1e-8: 11.583796
  at `phi = 0.6` and 4.156678 at `phi = -0.3`.
- ORACLE-STEADY-ORDER: 8.5424, 8.5750 and 9.1896 at `phi = -0.5`, 0 and 0.5.
- ORACLE-STEADY-SIM (seeded simulation after 40 in-control readings, given no
  signal; tolerance four MCSE plus one percent): EWMA `lambda = 0.2`, `L = 2.7`,
  `phi = 0.5`: grid 9.2157, simulated 9.2327 (MCSE 0.1034, 5304 kept of 14000);
  CUSUM `k = 0.5`, `h = 3`, `phi = -0.5`: 5.7212 against 5.7006 (MCSE 0.0220,
  13731 kept).
- ORACLE-LAW and ORACLE-LAW-SIM: mean `phi + bias`, standard deviation
  `sqrt((1 - phi^2) / n)`; 3000 records of 200 readings at `phi = 0.4`: mean
  0.38644 against 0.4 and standard deviation 0.064747 against 0.064807.
- ORACLE-DESIGN: `ARL(L(x); x) = 100` within 1e-8 at `phi = 0` and 0.4 for the EWMA
  and CUSUM (widths 2.3605 and 3.1053, thresholds 2.8523 and 4.3399 on the
  (10, 8, 24, 4) grid); for `lambda = 1` the width equals `Phi^(-1)(1 - 1 / (2 T))`
  within 1e-7 at `T = 50` and 370.
- ORACLE-MONOTONE, ORACLE-MEDIAN, ORACLE-LONG-RECORD: the designed limit and the
  realized run length increase with the estimate; the median estimate gives
  100.000 (EWMA, CUSUM; 1e-8); `n = 1e9` gives mean 100.000001 and mean rate
  0.0100000 (1e-6). ORACLE-LAW-NODES: 5 nodes 108.4870 against 9 nodes 108.4867.
- ORACLE-ESTIMATED-SIM (4000 replicates, estimate drawn from the law, limit by
  polynomial interpolation of the designed limits, fresh AR(1) data; tolerance
  four MCSE plus one percent): EWMA `lambda = 0.2`, target 100, `phi = 0.4`,
  100 readings: quadrature 108.487, simulated 107.497 (MCSE 1.938); CUSUM
  `k = 0.5`: 104.129 against 101.969 (MCSE 1.645).
- ORACLE-CORRECTION: `c = -0.049214` (EWMA, `arl`), `+0.018813` (EWMA, `rate`),
  `-0.080833` (CUSUM, `arl`); the corrected study has mean run length 100.000
  and mean rate 0.0100000 within 1e-7. ORACLE-CORRECTED-SIM: simulated mean run
  length 102.20 (MCSE 1.77) against 100.
- ORACLE-END-TO-END (3000 Phase I records of 200 readings, the sample lag-one
  autocorrelation, then a run): quadrature with the normal law centered at
  `phi` 103.995, simulated 98.73 (MCSE 1.83); the law with the measured bias
  `-0.0136` gives 98.974. The first comparison needs the five percent allowance
  in the test: the normal law without the finite-record bias of the estimator
  overstates the mean run length by about five percent.
- Caveat on grids: the design uses (10, 8, 24, `z_span` 4) in the tests. A
  design at the estimate 0.8 gives the width 4.23 on that grid and 4.17 on
  (16, 14, 48), so quadrature nodes above about 0.7 carry grid error (for 100
  readings at `phi = 0.4` the node at 0.81 has weight 2.2e-5 and the node at 0.69
  has weight 2.8e-3).
