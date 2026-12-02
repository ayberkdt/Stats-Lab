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
