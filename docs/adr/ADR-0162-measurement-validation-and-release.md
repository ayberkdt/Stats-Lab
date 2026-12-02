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

References: [REF-PROBSTAT-VALIDATION], [REF-NIST-STRD-LLS].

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
- M12: `jcgm106` (FX-14-JCGM106; `risk.conformance_probability`,
  `risk.global_conformity_risks`).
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
