# ADR-0222: Benchmark pure-error cases, peak memory and a full run of the newer rows

- Status: Accepted
- Date: 2026-12-03

## Context

ADR-0162 added the measurement benchmark (`benchmarks/measurement.py`, Table
17.1 of the validation roadmap). Row M06 scored aliases and coefficients
against effects but no pure error, although the matrix lists it as required
evidence; the recorded environment said "peak memory: not recorded"; and the
first full-size run held only rows M01, M04, M08, M10, M14 and M18, the newer
rows having been run in quick mode only.

## Decision

1. **Pure-error cases in row M06**, implemented in the benchmark with the
   standard library (no library API changed):
   - `pure-error-replicated-eddy` (FX-07-NIST-EDDY): the 2^3 responses of the
     handbook plus and minus constructed offsets `d`, so the coefficients stay
     those of the handbook, the pure error is `2 sum d^2` on 8 degrees of
     freedom and, for the main-effects model, the lack of fit is `16` times
     the sum of squared dropped coefficients on 4 degrees of freedom (derived
     here, orthogonal columns);
   - `pure-error-ccd-centre-points` (FX-07-CCD-BBD): 8 + 6 + 4 runs, 15
     distinct settings, 3 degrees of freedom, `sum e^2 - (sum e)^2 / 4` from
     the centre runs;
   - `pure-error-simulation` (seeded): the pooled pure-error mean square is
     unbiased for `sigma^2` and `SSPE / sigma^2` is below the chi-square(3)
     0.95 quantile with probability 0.95 (quantile by bisection on the closed
     form distribution function, derived here);
   - `pure-error-unreplicated-negative` (FX-07-NIST-EDDY): an unreplicated
     design has 0 pure-error degrees of freedom; the residual of the
     main-effects model read as pure error is far too large.
   The replicates and centre deviations are constructed data, not fixtures;
   their oracles are analytic and carry resolution 0 (the lack of fit carries
   the resolution of the stored coefficients).
2. **Peak memory per row** with `tracemalloc`: one extra, untimed call of each
   case after its timed runs (tracing would distort wall times); the row value
   is the largest peak over its cases. It is passed through an optional
   dictionary of `run_rows`, `summarize` and `run_cli`, printed beside the wall
   time, and written to the JSON as `rows`; `--no-memory` skips it.
3. **Full-size run of the newer rows**: `NEWER_ROWS` (all rows except M01, M04,
   M08, M10, M14, M18) and `--newer` (also in `benchmarks/run.py --suite
   measurement`), with output `benchmarks/results/measurement-full-newer.json`
   so the first full run is not overwritten. The test suite runs row M12 at
   full size and a selection test with the runner replaced; running all newer
   rows at full size needs `UNCERTIS_SLOW=1`, the repository's slow tier.

## Consequences

- `run_rows` keeps its two-value return; the memory dictionary is optional.
- The peak counts Python allocations of one call: objects cached by earlier
  cases and memory held by extension modules are not counted, and the 650 KiB
  common to the small rows is the parse of the fixture file.
- Row wall times no longer include the memory pass. The default `run_cli`
  records memory, which adds one call per case.
- Rows M02, M03 and M07 exceed their full-size ceiling of 60 s on this
  machine and are flagged, as M10 was before; M13 is reported as not run
  because the pinned sample is not supplied (ADR-0197).
- External parity runs, the integration tiers (wheel, sdist, Python versions)
  and a pure-error function in the library API remain open.

## Verification evidence

`tests/test_measurement_benchmark.py` (36 passed, 2 skipped: the slow-tier
test without `UNCERTIS_SLOW=1` and the certificate test without its sample):

- FX-07-NIST-EDDY, replicated: pure error 0.0168 (= `2 sum d^2`, `sum d^2 =
  0.0084`) on 8 df, mean square 0.0021, lack of fit 0.7453 (= `16 * 0.046582`
  from the stored coefficients) on 4 df, F 88.7262; all agree at 1e-12
  absolute; the eight coefficients agree with the stored ones within half a
  unit of the last stored digit.
- FX-07-NIST-EDDY, unreplicated: pure-error df 0 and sum of squares 0; the
  main-effects residual mean square 0.093163 (= `2 sum c^2` of the four
  dropped coefficients) against the replicated pure error 0.0021, a ratio of
  44.4 (relative error 43.4).
- FX-07-CCD-BBD: 18 runs, 15 distinct settings, 3 df, sum of squares 0.14,
  mean square 0.046667, lack-of-fit df 5 for the 10-term quadratic model.
- Simulation, seeds 1 to 5 with 400 replicates: mean square 0.2367, 0.2470,
  0.2543, 0.2552, 0.2685 against 0.25 (largest error 1.67 MCSE); share below
  the quantile 0.9625, 0.94, 0.9425, 0.9375, 0.9475 against 0.95. The full run
  (30 seeds of 4000 replicates) has 0.92 of the seed-quantity pairs within
  1.96 MCSE (median MCSE 0.0033); the quantile is 7.814728 and its integral
  (Simpson) is 0.95 at 1e-12; the sum of squares equals the pairwise-difference
  formula at 1e-12.
- Peak memory: a case that holds 2 MB reports at least 2 MB, a trivial one
  less than 100 kB, tracing is off afterwards, and every row run carries a
  non-negative integer peak in the summary, the JSON and the printed report.
- Full run of the newer rows (`python benchmarks/measurement.py --newer`,
  828.1 s, 67 cases, 0 failed, 1 not run): wall time in seconds and peak in
  KiB per row: M02 156.9 and 39135, M03 66.1 and 50070, M05 3.5 and 656, M06
  5.1 and 657, M07 144.6 and 655, M09 43.1 and 8062, M11 0.09 and 655, M12 0.69
  and 655, M15 0.29 and 657, M16 186.3 and 7319, M17 13.0 and 655, M19 0.09 and
  656, M20 0.06 and 655, M21 30.0 and 6284, M22 0.05 and 655, M23 1.1 and 655;
  M13 not run. M02, M03 and M07 are over their 60 s ceiling.
