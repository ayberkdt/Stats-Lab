# ADR-0233: Detection delay of control charts under serial dependence

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

The monitors of `measurement.quality_control.monitors` have an exact run length only for
independent standardized readings (the Brook-Evans chain, [EQ-MEAS-QC-012]),
and `false_alarm_study` simulates the in-control behaviour of a monitor under
AR(1) data without giving a deterministic value or a detection delay
([EQ-MEAS-QC-018]). Telemetry is usually autocorrelated, so the question
"how many readings does the chart need after a shift, and what does a chart of
prediction errors give instead" had no deterministic answer in the library.

No source was read for this change. The chart statistics are those of
[REF-PAGE-1954] and [REF-ROBERTS-1959] as already used in the repository; every
formula below is derived here and checked by an independent route in the tests.

## Decision

1. **A new module `measurement.quality_control.monitor_delay_ar1` (layer 5)**, standard library
   only, with six functions on a stationary unit-variance Gaussian AR(1)
   process `z_t = phi z_(t-1) + sqrt(1 - phi^2) e_t`:
   - `ewma_arl_ar1` and `cusum_arl_ar1`: average run length of the two-sided
     EWMA and of the upper one-sided CUSUM, with an optional sustained shift
     of the readings [EQ-MEAS-QC-050];
   - `ewma_delay_ar1` and `cusum_delay_ar1`: the conditional expected delay
     `E[T - tau | T > tau]` after a shift that starts after `tau` in-control
     readings [EQ-MEAS-QC-052];
   - `ewma_residual_delay` and `cusum_residual_delay`: the same charts applied
     to the one-step prediction errors for a known `phi`, which are
     independent in control, with the shift the residuals see after the change
     [EQ-MEAS-QC-053].
2. **Method (derived here).** The pair (statistic, last noise value) is a
   Markov chain, so the mean remaining run length `u(y, z)` solves a Fredholm
   equation of the second kind. It is solved by a Nystroem method: Chebyshev
   nodes and barycentric Lagrange interpolation in both coordinates, the
   integral over the next noise value cut at the points where the statistic
   reaches a limit or the CUSUM reflection, Gauss-Legendre quadrature on each
   piece, and a dense linear solve [EQ-MEAS-QC-051]. A first design of this
   change used a cell (Brook-Evans type) chain on the pair; its error fell only
   about linearly in the width of the cells of the last noise value (EWMA
   `lambda = 0.2`, `L = 2.7`, `phi = 0.5`: 48.8, 43.3, 42.3, 41.7 for 9, 15, 25
   and 41 cells against 41.89 from the final method), so it was replaced.
3. **Not implemented, stated plainly.** The two-sided CUSUM (its joint grid with
   the last noise value is too large for a dense solve), a model other than a
   Gaussian AR(1) with known `phi` (an estimated `phi` is not propagated into
   the delay), a change that is not a sustained mean shift, and a
   steady-state (infinitely long in-control run) delay; `change_time` is an
   integer count of in-control readings.
4. **The accuracy is a property of the grid, not assumed.** The defaults
   (14 statistic nodes, 12 noise nodes, 48 quadrature points, `z_span = 6`) give
   relative errors of about 0.1 to 0.8 percent for the designs in the tests;
   very long run lengths (a negative `phi` with wide limits: EWMA
   `lambda = 0.2`, `L = 2`, `phi = -0.5`, 503.9 on the (12, 10) grid and 522.1
   on (18, 16)) and `|phi|` near one need more nodes, and the caller should
   raise `n_states` and `n_z` until the value stops changing.

## Consequences

- Positive autocorrelation shortens the in-control run length and negative
  autocorrelation lengthens it; the numbers are in the verification evidence.
- A chart of prediction errors keeps the independent in-control run length for
  every `phi` but sees a persistent shift as `delta (1 - phi) / sqrt(1 - phi^2)`
  after the first changed reading, so it is slower than the chart of the
  readings for `phi > 0` and faster for `phi < 0` in the cases checked.
- The dense solve costs about `(n_states n_z)^3 / 3` operations; the defaults
  take about one second. A delay with `change_time >= 1` builds two or three
  matrices.
- Not started: the two-sided CUSUM under dependence, a Markov-switching or
  higher-order autoregressive reading model, an estimated autocorrelation, a
  steady-state delay, and corrected limits chosen to restore a target
  in-control run length.

## Verification evidence

`tests/test_measurement_monitor_delay_ar1.py` (15 tests, about 20 s). The
roadmap has no fixture for these charts, so the oracles are named `ORACLE-...`:

- ORACLE-BE-EWMA and ORACLE-BE-CUSUM: at `phi = 0` the result equals the
  Brook-Evans chain extrapolated in the cell count (`(N_2^2 f(N_2) - N_1^2
  f(N_1)) / (N_2^2 - N_1^2)` with `N = 101, 201` and `100, 200`) within 1e-4
  relative. EWMA `lambda = 0.2`, `L = 2.7`: 237.7042 against 237.7047 (shift 0)
  and 8.76767 against 8.76766 (shift 1). CUSUM `k = 0.5`, `h = 3`: 117.5957
  against 117.5957 and 6.40391 against 6.40391.
- ORACLE-SHEWHART: `lambda = 1` equals `1 / P(|z + delta| >= L)` at `phi = 0`
  within 1e-8. ORACLE-SHEWHART-SIMPSON: at `lambda = 1`, `L = 2`, a Simpson
  solution of the one-dimensional equation (161 points) gives 25.728478 at
  `phi = 0.5` and 24.124238 at `phi = -0.4`; the solver gives 25.728478 and
  24.124238 (within 1e-6).
- ORACLE-RESIDUAL-ARL: the residual charts at `phi = +-0.6` give 237.7048
  (EWMA) and 117.5957 (CUSUM), equal to the extrapolated independent values
  within 1e-4. ORACLE-RESIDUAL-SHIFT: for `lambda = 1` the residual delay equals
  the closed form `1 + (1 - p_a) / p_b` (13.737006 at `phi = 0.6`, `tau = 0`;
  12.937401 at `tau = 1` and 4; 4.916076 and 4.873163 at `phi = -0.3`) within
  1e-8; ORACLE-PHI-ZERO: residual and reading charts coincide at `phi = 0`
  within 1e-5.
- ORACLE-CONVERGENCE: EWMA `lambda = 0.2`, `L = 2.7`, `phi = 0.5` gives 45.124,
  41.880, 41.894 and CUSUM `k = 0.5`, `h = 3` gives 45.570, 44.052, 44.019 on
  the grids (8, 6), (12, 10), (16, 14); the last two differ by less than 2e-3
  relative and the coarse one is farther from the finest.
- Seeded simulation of the library monitors (`EwmaMonitor`, `CusumMonitor`,
  `false_alarm_study`), grid value against simulated mean with its standard
  error (MCSE) and the standardized difference z; the test accepts four MCSE
  plus one percent of the value:
  - in-control run length at `phi = 0.5` (EWMA 0.2 and 2, CUSUM 0.5 and 2.5;
    3000 runs): 17.758 against 17.712 (MCSE 0.288, z -0.16) and 34.293 against
    35.473 (0.596, z 1.98); at `phi = -0.5` with narrower limits (3000 runs):
    EWMA 0.2 and 1.6, 91.87 against 92.60 (1.686, z 0.44), CUSUM 0.5 and 1.5,
    36.09 against 35.56 (0.669, z -0.79);
  - zero-state delay with shift 1 (3000 runs), `phi = 0.5`: EWMA 6.365 against
    6.279 (0.087), CUSUM 6.356 against 6.394 (0.096); `phi = -0.5`: EWMA 5.114
    against 5.140 (0.039), CUSUM 5.034 against 5.073 (0.043);
  - conditional delay after five in-control readings (3000 runs, 2379 to 2980
    kept), `phi = 0.5`: EWMA 6.025 against 5.993 (0.102), CUSUM 5.983 against
    6.037 (0.102); `phi = -0.5`: EWMA 5.070 against 5.046 (0.040), CUSUM 4.730
    against 4.749 (0.043);
  - residual charts (3000 runs), `phi = 0.5`, `tau = 0`: EWMA 10.381 against
    10.481 (0.153), CUSUM 10.527 against 10.138 (0.155, z -2.50); `tau = 5`:
    EWMA 9.669 against 9.408 (0.153), CUSUM 9.223 against 9.453 (0.164);
    `phi = -0.5`, `tau = 0`: 3.324 against 3.304 and 3.210 against 3.235
    (MCSE 0.023); `tau = 5`: 3.184 against 3.209 and 2.887 against 2.911
    (MCSE 0.026 and 0.024).
- Caveat on the grids used in the simulation tests: relative differences
  between the (12, 10) grid and a (18, 16, 64-point) grid are 9.6e-4 and 1.2e-3
  (in-control run length at `phi = 0.5`), at most 1.7e-4 for the delays and
  5.4e-3 and 7.8e-3 for the narrower negative-`phi` designs; the in-control
  run length of the wide negative-`phi` design differs by 3.5 and 5.2 percent
  and is not used as a test target.
