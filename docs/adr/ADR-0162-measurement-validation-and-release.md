# ADR-0162: Measurement validation, benchmarks and release gate

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 17 of the measurement roadmap asks that a feature count as
complete only with evidence at the level of the algorithm and of the
integrated workflow: tests tied to independent oracle fixtures, benchmarks
with predeclared budgets, and a recorded release gate. The oracle catalogue
(`docs/research/measurement-roadmap/data/fixtures.json`) holds 128 fixtures,
and the repository tests already cite most of them by ID. Nothing yet checked
that the citation stays complete, that a test does not name a fixture that
does not exist, or that a fixture whose note describes a trap is exercised on
the trap. The benchmark suite (`benchmarks/`) covered the core uncertainty
categories but no measurement row.

## Decision

1. **Test tiers.**
   - Fast: closed forms, edge cases, invariances, schema and architecture
     contracts; fixed seeds; no wall-clock assertions.
   - Scientific: independent oracles, predeclared seeds, tolerances from the
     Monte Carlo standard error (MCSE) or a binomial interval.
   - Slow: nested simulations, large inverse and dynamic covariance problems,
     real public data; run at least once per release candidate.
   - Integration: whole campaigns, supported Python versions, no-extras path,
     wheel and sdist in a clean environment.
2. **Fixture discipline, enforced by a contract test.**
   `tests/test_measurement_fixture_coverage.py` reads `fixtures.json` and
   checks that every fixture ID appears in a test file (name, docstring or
   comment); that every `FX-..` string in a test exists in the catalogue; and
   that the tests of the five trap fixtures reference the trap: both York
   standard-error conventions (FX-05-YORK-PEARSON), the raw negative variance
   component (FX-06-GRR-BALANCED), the first-order gap of the inverse
   prediction (FX-05-INVERSE), the normal rule at a Poisson background mean
   of 4 (FX-05-LOD-POISSON), and the non-PSD pairwise matrix
   (FX-09-PAIRWISE-NONPSD). The check reads function sources through the
   syntax tree and matches the identifiers and stored numbers that only a
   trap-exercising test contains. A fixture without a test is listed in
   `OPEN_ITEMS` (an open item of the progress ledger); any other missing
   fixture fails the test with the coverage count in the message, and an
   entry that has become covered fails it too, so the list only shrinks.
3. **Tolerance policy.** Unchanged from the roadmap and stated here as the
   rule the benchmark follows: analytic values at relative 1e-12 against the
   formula; stored or printed values within half a unit of the last stored
   digit; Monte Carlo only as an independent check within a few MCSE with a
   fixed seed; accuracy cases against certified values by log relative error
   (LRE), with a threshold justified by the condition of the problem.
4. **Measurement benchmark** (`benchmarks/measurement.py`, run as
   `python benchmarks/run.py --suite measurement [--quick] [--only M01,M18]`
   or directly). Rows of Table 17.1 covered, with the fixtures used:

   | Row | Fixture | Library method |
   |---|---|---|
   | M01 | FX-03-SQUARE | `monte_carlo_vector`; `propagate_gum` order 1 and 2 |
   | M04 | FX-05-STRD-NORRIS, FX-05-STRD-PONTIUS | `polynomial_calibration` |
   | M08 | FX-10-SP1065-SUITES | `stability_suite` (seven deviations, five cases) |
   | M10 | FX-12-EIG-SCALAR, FX-14-EVPI-EVSI | closed forms; nested Monte Carlo EIG with and without sample reuse |
   | M14 | FX-13-STRD-LONGLEY, FX-05-STRD-NORRIS, FX-05-STRD-PONTIUS | `least_squares_fit` (QR, SVD, normal equations) |
   | M18 | FX-06-PT-CONSENSUS | `consensus_value` (DL, PM, REML) |

   Per case it records method, `n`, seed count, error against the oracle
   (absolute and relative, with the resolution of the stored oracle digits),
   MCSE and `z` for stochastic methods, LRE for accuracy cases, wall time and
   evaluation count with its unit. Budgets are declared in the module before
   any run: seeds, draws, nested sizes, repeats and a wall-time ceiling per
   row, for quick and full modes; the output states whether a row stayed
   within its ceiling. Deterministic cases run one untimed warm-up and then
   the declared number of timed repeats (median). Oracle values are read from
   `fixtures.json` (its SHA-256 is recorded) and the StRD data files are
   checked against the digests stored in their fixtures. Negative results are
   kept: first-order GUM on `y = x^2`, the normal-equations solve of Longley,
   and the bias of the nested estimators. Quick mode is illustrative, not
   strong statistical evidence. Peak memory is not recorded; the backend is
   the pure Python standard library; the benchmark makes no speed claim
   against SciPy, PyDynamic or any other tool.
   Exit status is 1 only when a case cannot run (exception, missing file,
   digest mismatch), never because an error is large.
5. **Release-gate record.** The gate commands of the roadmap package are run
   from its directory and their exit codes recorded below. `build_docs.py`
   is not run here because it rewrites the tables of the roadmap.

## Consequences

- A fixture can no longer lose its test, or be cited under a mistyped ID,
  without a failing test that names the fixture and prints the coverage.
- Trap checks are textual: they prove that a test mentions the trap (the
  York scaled covariance, the negative component, the Monte Carlo gap, the
  mean-4 normal rule, the PSD refusal), not that its assertions are strong
  enough; the test authors remain responsible for that.
- The benchmark reads the roadmap directory, so it runs from a checkout, not
  from an installed wheel. Wall times depend on the machine and on what else
  runs on it; they are recorded, not asserted.
- Open: benchmark rows M02, M03, M05 to M07, M09, M11 to M13, M15 to M17 and
  M19 to M23; peak-memory recording; external parity runs (PyDynamic, R
  `lme4`, NIST Consensus Builder); slow-tier and integration-tier runs
  (wheel and sdist, Python 3.11 to 3.13, no-extras); README and release
  metadata.

## Verification evidence

Fixture coverage (`tests/test_measurement_fixture_coverage.py`): all 128
catalogue fixtures are named in a test file; FX-05-GUM5-EX1, the last one
without a test when the contract was first run (127 of 128), is covered by
`tests/test_measurement_gum5_ex1.py`, which reproduces the stored values
including the printed 0.0041 that needs correlated certificate values
(0.003222 under independence). No test mentions an ID outside the
catalogue, `OPEN_ITEMS` is empty, and the five trap fixtures pass the trap
check.

Benchmark, quick mode (`benchmarks/results/measurement-quick.json`, 17
cases, 0 failed to run, 12.9 s on the run recorded) and full mode
(`benchmarks/results/measurement-full.json`, 17 cases, 0 failed to run,
1657.6 s). Median relative error of the worst quantity, full mode:

- M01 FX-03-SQUARE, 30 seeds of 200000 draws: Monte Carlo 1.59e-03 with
  median MCSE 2.43e-03 and 85 % of the seed-quantity pairs within 1.96 MCSE;
  first-order GUM 2.0e-01 (mean 1 against the exact 1.25: the oracle gap);
  second-order GUM 0.
- M04 FX-05-STRD-NORRIS: relative error 3.36e-13, minimum LRE 12.5;
  FX-05-STRD-PONTIUS: 2.21e-13, minimum LRE 12.7.
- M08 FX-10-SP1065-SUITES: 35 values (seven deviations, five cases), worst
  relative difference from the stored value 2.08e-08, which is the stored
  digit resolution.
- M10 FX-12-EIG-SCALAR closed form 6.45e-11 (stored-digit resolution, with
  EVPI and EVSI of FX-14-EVPI-EVSI); nested Monte Carlo, 30 seeds,
  N = 4000, M = 200, 804000 model evaluations per run: 1.31e-02 with median
  MCSE 1.47e-02, 93 % within 1.96 MCSE; with sample reuse (N = 4000
  evaluations): 9.37e-03, MCSE 1.42e-02, 93 %.
- M14 FX-13-STRD-LONGLEY: QR scaled 4.18e-12 (LRE 11.4), SVD scaled
  3.59e-12 (LRE 11.4), normal equations unscaled 5.47e-08 (LRE 7.3); Norris
  and Pontius by `least_squares_fit` at minimum LRE 12.5 and 12.7.
- M18 FX-06-PT-CONSENSUS: DL 4.74e-10, PM 3.41e-10, REML 6.03e-07 (tau^2
  stored with 7 digits).

The full run took 1657.6 s on a machine shared with a test-suite run, so its
wall times are inflated; row M10 exceeded its declared 900 s ceiling and the
output flags it (`within_budget` false). The quick run stayed within every
ceiling.

Roadmap gate, run from `docs/research/measurement-roadmap`:

- `python -I tools/verify_refs.py . --offline`: exit 0 (2 s);
  `entries: 195 status counts: {'metadata_match': 159, 'no_doi': 36}`.
- `python -I tools/compute_fixtures.py .`: exit 0 (297 s);
  `fixtures: 128 failed: []`. The regenerated `data/fixtures.json` is
  byte-identical to the committed one (`git status` of the roadmap directory
  is clean).
- `python -I tools/check_roadmap.py .`: exit 0 (under 1 s);
  `files=26 refs=195 cited_refs=195 fixtures=128 cited_fixtures=128 errors=0 warnings=0`.
- `python tools/build_docs.py .`: not run (it rewrites the tables).

Other checks: `ruff check` and `ruff format` on the new files; the new tests
(`tests/test_measurement_fixture_coverage.py`,
`tests/test_measurement_benchmark.py`) run in about 8 s.

References: [REF-UNCERTIS-VALIDATION], [REF-NIST-STRD-LLS].

## Amendment 2026-12-02: benchmark rows M02 to M23

The benchmark of `benchmarks/measurement.py` covered rows M01, M04, M08, M10,
M14 and M18 of Table 17.1. It now also covers M02, M03, M05, M07, M09, M11,
M12, M17, M19, M20, M21, M22 and M23, each with the structure of the first
six rows: predeclared sizes in `BUDGETS`, a wall-time ceiling per row in
`ROW_WALL_BUDGET_S` (quick and full), the error against the stored oracle with
the oracle resolution (half a unit in the last stored digit; 0 for analytic
oracles), the MCSE for stochastic cases, and the evaluation count. The budget
`boundaries` is new: the Pocock and O'Brien-Fleming boundary searches of M07
take about 18 s per call, so quick mode skips them (`boundaries` 0) and full
mode runs them (`boundaries` 1). The test file runs every new row in quick
mode (`tests/test_measurement_benchmark.py`).

New cases (fixture; library entry points):

- M02: `polar-gum` and `polar-rice` and `polar-monte-carlo` (FX-03-JCGM102-POLAR;
  `uq.propagate_gum`, `uq.rice_moments`, `uq.propagate_samples`);
  `joint-coverage-factors` (FX-03-JCGM102-ADDITIVE; `uq.chi_square_radius`,
  `uq.bonferroni_box_factor`, `uq.bivariate_normal_box_factor`).
- M03: `implicit-sqrt` (FX-03-IMPLICIT; `uq.implicit_propagation`),
  `mass-second-order` and `mass-monte-carlo` (FX-03-JCGM101-MASS).
- M05: `grr-balanced` (FX-06-GRR-BALANCED; `measurement.crossed_gauge_study`).
- M07: `anova-tost-power` (FX-08-ANOVA-POWER, FX-08-TOST-POWER),
  `group-sequential` (FX-08-GROUP-SEQ), `naive-peeking-simulation` (an
  independent simulation, not a library call).
- M09: `dft-hann` (FX-10-DFT), `psd-white` (FX-10-PSD-WHITE; `welch_psd`).
- M11: `covariance-intersection` (FX-11-COV-INTERSECTION), `shared-reference`
  (FX-02-SHARED-REF; `uq.SourceGraph`).
- M12: `jcgm106` (FX-14-JCGM106; `engineering.risk.conformance_probability`,
  `engineering.risk.global_conformity_risks`).
- M17: `normal-limits` (FX-05-LOD-NORMAL), `poisson-critical-count`
  (FX-05-LOD-POISSON), `achieved-alpha-beta` (simulated alpha and beta of the
  normal detection limit with binomial MCSE).
- M19: `icc-sf1979` (FX-06-ICC-SF1979), `cohen-kappa` (FX-06-KAPPA).
- M20: `ordinal-flip` (FX-02-ORDINAL-FLIP; the means and medians are plain
  arithmetic, the diagnostics `meaningfulness` and `independence_count` are
  library calls), `unit-covariance` (FX-02-UNIT-COV).
- M21: `interpolation-covariance` and `interpolation-simulation`
  (FX-09-INTERP-COV), `pairwise-non-psd` (FX-09-PAIRWISE-NONPSD).
- M22: `attenuation-simex` (FX-13-ATTENUATION), `not-equivalent`
  (FX-13-NOT-EQUIVALENT).
- M23: `calibration-vs-repeats` (FX-14-CAL-VS-REPEATS), `drift-recalibration`
  (FX-15-DRIFT-OOT).

Not run, and why: M06 (DOE) was not added in this amendment. M13 (digital
certificate) needs the PTB sample file, which is not in the repository. M15
(real data) would need files beyond the StRD files already covered by M04 and
M14. M16 (end-to-end thermal, IMU and modal) needs the full workflows. The
external references of Table 17.1 that need other software (R `lme4`, `irr`
and `psych`, PyDynamic, NIST Consensus Builder) were not run; every new row
is compared with the oracle values stored in `fixtures.json` only, so the
"external parity" column of Table 17.1 stays open for those rows.

Quick mode, `benchmarks/results/measurement-quick.json` (47 cases, 0 failed to
run, 0 rows over their ceiling, 19.3 s on the run recorded, seeds 1 to 5,
20000 draws). Median relative error of the worst quantity; deterministic cases
are at or below the resolution of the stored digits:

- M02 polar GUM 2.8e-16 (the first-order u(theta) of 10 rad at x1 = 0.001 is
  the stored value, a known failure of linearization); Rice moments 3.6e-04
  (four stored digits); polar Monte Carlo 3.9e-03 with median MCSE 4.1e-05
  (absolute), 90 % of seed-quantity pairs within 1.96
  MCSE; joint factors 1.0e-04 (stored with four or five digits).
- M03 implicit 6.0e-14; mass second order 7.6e-05 (u 0.0538516 first order,
  0.0749635 second order, stored digit resolution); mass Monte Carlo 2.2e-03,
  MCSE 3.9e-04 (absolute, mg), 100 % within 1.96 MCSE.
- M05 gauge R&R 2.7e-10; the raw interaction component stays negative.
- M07 ANOVA and TOST power 1.4e-10; naive five-look rate by quadrature 1.5e-04
  (quick mode skips the boundary searches); simulated rate 2.3e-02 with MCSE
  4.9e-03 (5000 draws), 100 % within 1.96 MCSE.
- M09 DFT and Hann constants 5.7e-14; white-noise PSD 4.6e-03, MCSE 4.7e-04.
- M11 covariance intersection 2.2e-16; shared reference 0.
- M12 JCGM 106 7.1e-06 (five stored digits).
- M17 normal limits 3.0e-11; Poisson critical counts 9.4e-11, with the normal
  rule at mean 4 reproducing 0.0511 above 0.05; simulated alpha and beta 1.6e-02
  with MCSE 1.5e-03.
- M19 ICC 4.4e-10; kappa 1.3e-10.
- M20 ordinal flip 2.0e-10 with the order counts unchanged under 5 -> 3; unit
  covariance 0.
- M21 interpolation covariance 2.9e-16; simulation 6.4e-03, MCSE 1.6e-03;
  pairwise matrix 2.2e-16 with the minimum eigenvalue -1 detected.
- M22 attenuation 1.3e-10 (quadratic SIMEX 1.941259 against the true 2);
  not equivalent 4.9e-11, decision "not equivalent".
- M23 calibration value 2.7e-10 (option B ranks first); drift 3.9e-06, longest
  interval 7 months.

Quick mode is illustrative: five seeds and 20000 draws are not strong
statistical evidence, and the `within 1.96 MCSE` shares rest on 5 to 10 pairs.
Full mode was not rerun for this amendment (the earlier full run took 1657.6 s,
more than ten minutes), so `benchmarks/results/measurement-full.json` still
holds the 17-case run of the first six rows and has no new row.

## Amendment 2026-12-02: benchmark rows M06, M15 and M16

The three rows that the previous amendment left out are now in
`benchmarks/measurement.py`: M06 (design of experiments), M15 (observed
measurement data with stored digests) and M16 (the thermal, IMU and structural
laboratories with holdouts). They follow the structure of the other rows
(predeclared sizes in `BUDGETS`, a wall-time ceiling per row in
`ROW_WALL_BUDGET_S` for quick and full, the error against the stored oracle
with its resolution, MCSE for stochastic cases, evaluation counts) and run in
quick mode in `tests/test_measurement_benchmark.py`. M13 (digital certificate)
stays not run: it needs a pinned public PTB sample that is not in the
repository.

Changes to the harness: `Case` has a field `seed_key` that names the budget
entry giving the number of seeds (default `seeds`); five budget entries are
new (`samples`, `filter_runs`, `replicates`, `lab_seeds`, `modal_seeds`,
see the comment above `BUDGETS`); a small per-run cache lets a negative case
reuse the records of the case before it (its wall time is then 0, which its
note says); the table column of the case name is 40 characters wide.

Negative cases are separate cases whose name ends in `-negative`, so the
headline error of a case is not the error of a deliberate trap. Their
estimate is the result of the wrong procedure and their oracle is the true
value; the test requires that they miss it (beyond the stored resolution, or
beyond 2 MCSE in at least one seed for stochastic ones).

M06, no downloads, deterministic, fixture then library entry points:

- `eddy-factorial` (FX-07-NIST-EDDY; `measurement.design.two_level_effects`): eight
  coefficients, seven high-minus-low effects and seven residual standard
  deviations against the stored five or six digits; `-negative`: the
  coefficient read as the effect (X1 1.55125 against 3.1025).
- `fraction-2-4-1` (FX-07-FRAC-2-4-1; `measurement.design.fractional_factorial`):
  I = ABCD, resolution 4, 7 of 7 alias pairs, refusal of A, AB, CD together;
  `-negative`: the 2^(3-1) fraction C = AB reads a planted AB effect as the
  main effect of C (4 against 0).
- `plackett-burman-12` (FX-07-PB12): X^T X = 12 I and the AB correlation with
  the other main effects -1/3 and 1/3; `-negative`: the interaction column is
  not orthogonal to the mains (1/3).
- `definitive-screening-6` (FX-07-DSD-6): 13 runs, C^T C = 5 I, the stored
  design, and the three orthogonalities, all exactly 0; `-negative`: the
  quadratic columns are mutually correlated (largest correlation 0.133).
- `ccd-bbd-points` (FX-07-CCD-BBD): 8 factorial, 6 axial, alpha 1.681792831,
  alpha 1 for the face-centred design, 12 Box-Behnken edge points, rotatability
  gap 0; `-negative`: the face-centred design has gap 1.4.
- `lenth-active-effects` (FX-07-LENTH): s0, PSE, df, ME, SME, gamma and the two
  active effects; `-negative`: with eight of 15 contrasts active (seed 3) the
  test finds none of the eight (0 against 8).

Not covered in M06: pure error. The two-level design functions have no
replicate-based error estimate (the only lack-of-fit code is in
`measurement.calibration.calibration_nonlinear`), and none of the six fixtures has
replicates, so there is nothing to score.

M15, no downloads, files already in the repository, each SHA-256 digest
checked against the fixture before any number is scored (a mismatch is a
failed case):

- `norris-observed`, `pontius-observed` (FX-05-STRD-NORRIS,
  FX-05-STRD-PONTIUS; `measurement.polynomial_calibration`): log relative
  error of coefficients, standard errors and residual standard deviation
  against the certified values (minimum 12.5 and 12.7), the observation count,
  the digest and the "Observed Data" mark in the file header.
  `pontius-normal-unscaled` is the real-data limitation: normal equations
  without column scaling lose half a digit (minimum 12.2).
- `nist-nested-resistivity` (FX-06-NIST-NESTED; `measurement.nested_levels`,
  `measurement.gauge_biases`): three levels of probe 2362 with their degrees
  of freedom, ten biases, the digest, and the refusal of mixed probes;
  `-negative`: the printed level-1 values 0.0658, 0.0758 and 0.071 are not
  reproduced (relative difference 2.7 %), which the fixture records as an
  open discrepancy.

M16, laboratory library paths from `examples/`, loaded as modules and not run
as reports; synthetic references with holdouts:

- IMU: `imu-allan-white` (FX-10-ALLAN-WHITE; the overlapping Allan variance
  against sigma^2/m at m = 1, 4, 16, 64, MCSE from the SP 1065 degrees of
  freedom); `imu-sp1065` (FX-10-SP1065-SUITES; the laboratory's check of all
  35 printed deviations below 5e-7, the generator mean and standard deviation
  stored in the fixture text); `imu-gyro-held-out-filter` (Allan
  characterization of a simulated gyro against the synthetic truth, then the
  NEES of the fitted filter on held-out trajectories against its expectation
  2); `-negative`: the set started at n_1 (mean 0.4893973 against 0.4897745),
  ADEV used where OADEV is stored (m = 10), and the white-only filter.
- Thermal: `thermal-sensor-lag-baselines` (FX-16-LAB25-BASELINES),
  `thermal-shared-reference` (FX-02-SHARED-REF: the laboratory's
  `build_graph` run with u(reference) = 2, u(noise) = 1 gives the stored
  covariance, difference variance and mean variance) and
  `thermal-held-out-replicates` (parameters, 95 % coverage and held-out
  coverage of simulated sessions); `-negative`: the independent covariance
  (2.5 for 4.5), the fit without the sensor lag, and the fit with independent
  shared sources.
- Structural: `modal-baseline-closed-form` and `modal-baseline-monte-carlo`
  (FX-16-LAB-BASELINES: frequencies, first-order and Monte Carlo
  uncertainty) and `modal-updating-held-out-mass` (the stiffness scalings
  against the synthetic truth, and the frequencies of a held-out added mass);
  `-negative`: the model that ignores the accelerometer mass.

M16 scores two fixtures beyond the three named in Table 17.1
(FX-16-LAB25-BASELINES and FX-16-LAB-BASELINES), because they are the stored
oracles of the thermal and the structural laboratory. The synthetic truths of
the gyro, the thermal network and the structural chain are the constants of
the laboratory files, not stored fixture values.

Quick mode, `benchmarks/results/measurement-quick.json` (79 cases, 0 failed to
run, 0 rows over their ceiling, 44.8 s for the whole suite on the run
recorded). Rows: M06 0.83 s (ceiling 15 s; the ceiling includes the one-off
import of the design package), M15 0.10 s (5 s), M16 24.9 s (120 s). Median
relative error of the worst quantity:

- M06: eddy 1.7e-06 (stored digits), PB12 1.0e-06 (0.333333 stored), fraction,
  screening 0, CCD and Box-Behnken 2.9e-10, Lenth 7.7e-11. Negative cases:
  eddy 0.5 (relative), fraction 4 (absolute), PB12 0.333, screening 0.133,
  face-centred rotatability gap 1.4, Lenth 0 found of 8 planted.
- M15: Norris and Pontius 3.4e-13 and 2.2e-13 (minimum LRE 12.5 and 12.7),
  Pontius normal equations 6.1e-13 (LRE 12.2), nested 1.0e-03 (within
  the stored resolution), printed level 1 2.7e-02.
- M16: Allan variance of white noise 8.1e-02 with median MCSE 3.5e-03
  (absolute; 16384 samples, 100 % of 20 pairs within 1.96 MCSE); SP 1065
  1.2e-07; gyro filter NEES mean error 0.50 (absolute) against MCSE 0.58 with
  12 trajectories, 100 % within; white-only filter NEES error 297
  (absolute, MCSE 0.58; 0 % within); thermal baselines 1.7e-04 (four stored digits), shared
  reference 0, held-out replicates 95 % of 21 pairs within 1.96 MCSE (15
  sessions per seed, 3 seeds); no sensor model 0 % within, independent fit
  67 % of 3 pairs within; modal closed form 1.5e-04 (stored four digits),
  Monte Carlo 5.3e-03 with MCSE 2.2e-05 (absolute), 100 % within; held-out
  mass 75 % of 8 pairs within 1.96 MCSE (2 seeds); ignored sensor mass 12 %.

The quick numbers are illustrative: 2 to 5 seeds, 12 trajectories and 15
sessions are not strong statistical evidence, and the shares within 1.96 MCSE
rest on 3 to 21 pairs. Full mode was not run for this amendment (its cost,
dominated by the structural study at 5 seeds and the thermal study at 10 seeds
of 150 sessions, is not justified here), so
`benchmarks/results/measurement-full.json` has none of the new rows and the
full-mode ceilings of M06, M15 and M16 (30 s, 20 s, 900 s) are declared and
not yet measured.
