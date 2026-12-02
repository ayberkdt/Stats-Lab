# 17 — Verification, benchmarks, documentation and release gate [All priorities]

## Quality contract

A feature is not complete because its functions exist, its docs compile or CI is green. Completion requires evidence at the level of the algorithm and of the integrated workflow.

Follow the repository's actual rules, and inspect them before editing:

- contribution rules and the equation registry schema;
- bibliography keys (the existing bibliography and registry, R33);
- architecture checks, docs examples and generator commands.

Every public method has:

- a source or derivation;
- assumptions and valid range;
- failure behaviour;
- tests, numerical complexity and an example.

**Source discipline.**

- Checking source metadata is not reading the mathematics. Record the exact sections read, the equations derived, and the licence, at the verification levels defined in 19.
- For inaccessible paid standards, cite the catalogue only and mark clause-level compliance unverified.
- Do not copy proprietary code, datasets or standard tables.

## Test tiers

- **Fast.**
  - Deterministic analytic fixtures (20), edge cases, and covariance and source invariants.
  - Unit, coordinate and order invariance; likelihood normalization; exact tiny DOE.
  - Schema and serialization, architecture and public API contracts.
  - Avoid flaky wall-clock assertions. Use fixed seeds and numerically justified tolerances.
- **Scientific.**
  - Independent oracle fixtures: closed form, high precision, exact enumeration, independent numerical solve, official worked examples, and published values reproduced (20).
  - Derivative and adjoint checks.
  - Repeated-dataset calibration, coverage and bias, Monte Carlo error and failure rates.
  - Use predeclared seeds, and tolerances based on MCSE or binomial intervals, not cherry-picked exact outputs.
  - Independent implementations must not share code with the code under test.
- **Slow.**
  - Larger inverse and dynamic covariance examples, simulation-based assurance, nested EIG/EVSI convergence, hierarchical MCMC and real public benchmark fixtures.
  - Stress tests on data size and conditioning.
  - Run the slow tier in separate jobs if the existing architecture supports it. Do not move tests to the slow tier to hide failures. Document cost and coverage, and run the slow evidence at least once per release candidate.
- **Integration.**
  - Full campaign tests: an aborted run, a missing sensor, a shared reference, calibration expiry, a nonidentifiable model, uncertain conformity, a resource constraint, resume and replay, and holdout separation.
  - Python 3.11 to 3.13, or the currently supported versions.
  - Test the no-extras and optional-backend paths. Install and import the wheel and sdist in a clean environment.
  - Test old API results and RNG semantics.

## Fixture discipline

Every repository test that uses a number from 20 names the fixture ID in its test name and in a comment, copies the inputs and oracle values literally, and derives its tolerance from the source of the oracle as 20 prescribes.

A test for a fixture whose note describes a trap must exercise the trap:

- both York standard-error conventions;
- the raw negative variance component;
- the first-order gap in inverse prediction;
- the anti-conservative normal rule at a Poisson background mean of 4;
- the non-PSD pairwise matrix.

The traceability matrix (21) lists the fixtures of each work package. A fixture without a repository test is an open item in the progress ledger.

## Numerical and performance policies

**Tolerances.**

- Justify every tolerance by numerical condition, analytic reference precision, solver tolerance or stochastic error.
- Distinguish absolute from relative tolerance near zero.
- Use exact or independent references for simple cases, and scaled residual checks for ill-conditioned problems.
- Never require bit-identical results across unsupported numerical backends or platforms. Preserve existing bit-equivalence contracts where relevant.

**Covariance.** Validate PSD covariance without silent repairs. Test singular PSD, nearly singular SPD and inconsistent inputs (FX-09-PAIRWISE-NONPSD).

**Benchmarks.**

- Record n, dimensions, cost or evaluations, peak memory or a reasonable proxy, hardware, backend and version, warm-up and repeat count.
- Benchmark pure Python, and an optional backend only when available.
- Make no speed claim relative to SciPy, PyDynamic or other tools without a like-for-like workload and tolerances.
- Guard memory for dense covariance materialization and for nested simulation budgets. Use operators or streaming where correct.

## Required external benchmark matrix

**Table 17.1. Twenty-three benchmark rows; 22 are tied to fixtures in 20 (M13 has none yet), each with an external reference where one exists.**

| ID | Target | Fixtures (20) | External reference | Evidence required |
|---|---|---|---|---|
| M01 | Scalar GUM | FX-02-TN1900-E1, FX-03-TN1900-E8-E9, FX-02-GUM-H6, FX-03-TN1900-E4, FX-03-TN1900-E26, FX-03-GUM5-EX3, FX-03-GUM5-EX15, FX-03-GUM5-EX6, FX-03-GUM5-EX7, FX-03-GUM-H1, FX-03-JCGM101-GAUGE, FX-03-GUM5-EX8, FX-03-GUM5-EX2, FX-03-GUM5-EX5, FX-05-GUM5-EX11, FX-03-JCGM101-TOL, FX-03-GUM-ROUNDING, FX-03-TN1900-E2, FX-03-TN1900-E3, FX-03-WS, FX-03-TYPEB, FX-03-TYPEA-T, FX-03-KRAGTEN | JCGM 100 H.1 and 7.2.6, JCGM 101 7.9 and 9.5 (R03, R05, read); NIST TN 1900 examples (R160, read); GUM-5 examples (R09b, read) | mean, u, coverage, nu_eff, adaptive stopping, rounding; unreproduced printed values excluded |
| M02 | Multivariate GUM | FX-03-JCGM102-POLAR, FX-03-JCGM102-ADDITIVE, FX-03-JCGM102-RX, FX-03-TN1900-E15, FX-03-GUM-H2, FX-03-GUM-H4, FX-03-GUM5-EX4, FX-02-SHARED-REF, FX-03-JOINT | JCGM 102 (R06, read) example 9.3, Tables 6 and 7; JCGM 100 H.2 (R03, read); dense oracle | covariance, correlation, joint region validity |
| M03 | Nonlinear and implicit | FX-03-TN1900-E11, FX-03-TN1900-E13, FX-03-SQUARE, FX-03-IMPLICIT, FX-03-GUM-H1, FX-03-JCGM101-MASS, FX-03-GUM5-EX14, FX-03-GUM5-EX16 | 2026 amendment (R04, read): second-order terms of GUM H.1.7 | mean, variance, second-order terms, failure mass |
| M04 | Instrument calibration | FX-05-TN1900-E18, FX-05-TN1900-E16, FX-05-TN1900-E25, FX-05-TN1900-E27, FX-05-YORK-PEARSON, FX-05-TN1900-E17, FX-05-TN1900-E7, FX-05-DEMING, FX-05-INVERSE, FX-05-FIELLER, FX-05-STRD-NORRIS, FX-05-STRD-PONTIUS, FX-05-GUM5-EX9, FX-05-GUM5-EX1, FX-05-GUM5-EX13, FX-05-GUM-H3 | GUM-5 Examples 1, 9 and 13 (R09b, read); JCGM 100 H.3 (R03, read); Cantrell Table 2 (R56, read); NIST StRD Norris and Pontius certified values (R22, read); NIST MPC (R11) | coefficients, both standard-error conventions, inverse prediction, log relative error |
| M05 | Gauge R&R | FX-06-TN1900-E28, FX-06-GRR-BALANCED, FX-06-NIST-NESTED, FX-06-GUM5-EX12, FX-06-GUM-H5 | NIST resistivity gauge case study (R11, read; level 1 not reproduced); R `lme4` pinned | components, negative and boundary cases, MLS intervals, nested levels |
| M06 | DOE | FX-07-NIST-EDDY, FX-07-FRAC-2-4-1, FX-07-PB12, FX-07-DSD-6, FX-07-CCD-BBD, FX-07-LENTH | NIST eddy-current case study (R15, read); other NIST DOE examples | aliases, coefficients versus effects, pure error |
| M07 | Power and sequential | FX-08-NIST-SAMPLESIZE, FX-08-ANOVA-POWER, FX-08-TOST-POWER, FX-08-GROUP-SEQ, FX-08-SHARED-FLOOR, FX-08-DESIGN-EFFECT | NIST handbook sample-size examples (read); tabulated group-sequential constants | probability, uncertainty, stop |
| M08 | Dynamic sensor and stability | FX-10-ZOH-FIRST-ORDER, FX-10-SP1065-SUITES, FX-10-TN1900-E20 | NIST SP 1065 test suites (R32, read); PyDynamic (R17) pinned | response, covariance, phase; seven Allan-family deviations |
| M09 | DFT and filter uncertainty | FX-10-DFT, FX-10-PSD-WHITE | GUM2DFT (R124) conventions; direct matrix and Monte Carlo | covariance including Re/Im correlation |
| M10 | EIG and EVSI | FX-12-EIG-SCALAR, FX-12-EIG-SHARED-OFFSET, FX-12-FISHER-HETERO, FX-14-EVPI-EVSI | exact conjugate and discrete cases | bias, MCSE, cost and ranking |
| M11 | Correlated fusion and inverse | FX-11-COV-INTERSECTION, FX-02-SHARED-REF | independent dense posterior | coverage, covariance, identifiability |
| M12 | Conformity | FX-14-JCGM106, FX-14-GUM5-EX10, FX-14-SPECIFIC-RISK, FX-14-GLOBAL-RISK | JCGM 106 (R07, read) examples of 7.3, 7.4, 9.5.3, 9.5.4; GUM-5 Example 10 (R09b, read) | conformance probability, global risks, acceptance limit from a risk target |
| M13 | Digital certificate | none | pinned public PTB DCC sample (R20) | schema version and field semantics |
| M14 | Statistical accuracy | FX-13-STRD-LONGLEY, FX-05-STRD-NORRIS, FX-05-STRD-PONTIUS | NIST StRD (R22) certified values, read | log relative error per parameter and condition |
| M15 | Real measurement data | FX-05-STRD-NORRIS, FX-05-STRD-PONTIUS, FX-06-NIST-NESTED | NIST StRD files marked Observed Data and the NIST resistivity gauge study (R22, R11), stored with SHA-256; FIDUCEO (R19) for remote sensing | provenance, real limitations, digests |
| M16 | End-to-end thermal, IMU and modal | FX-10-ALLAN-WHITE, FX-10-SP1065-SUITES, FX-02-SHARED-REF | analytic and synthetic references with holdouts | all stages, negative cases |
| M17 | Detection capability | FX-05-LOD-NORMAL, FX-05-LOD-POISSON | ISO 11843 (R35) example if read | critical value, x_D, achieved alpha and beta with MCSE |
| M18 | Proficiency testing and consensus | FX-06-TN1900-E10, FX-06-TN1900-E30, FX-06-TN1900-E12, FX-06-PT-CONSENSUS, FX-06-TN1900-E21, FX-06-TN1900-E23 | NIST Consensus Builder (R72) pinned | tau, Birge ratio, degrees of equivalence |
| M19 | Agreement, reliability, G-theory | FX-06-TN1900-E31, FX-06-TN1900-E24, FX-06-ICC-SF1979, FX-06-KAPPA, FX-06-FLEISS, FX-06-KRIPPENDORFF, FX-06-CCC-BIAS, FX-06-GTHEORY | R `irr`/`psych` pinned; Shrout-Fleiss (R45) tables after reading | kappa, alpha, ICC, CCC with intervals; D-study coefficients |
| M20 | Scale-type meaningfulness | FX-02-ORDINAL-FLIP, FX-02-UNIT-COV | constructed invariance cases | diagnostic set and invariance under admissible maps |
| M21 | Data alignment and missingness | FX-09-INTERP-COV, FX-09-PAIRWISE-NONPSD | dense oracle | covariance after resampling; non-PSD detection |
| M22 | Interpretation under measurement error | FX-13-ATTENUATION, FX-13-NOT-EQUIVALENT | analytic | attenuation, SIMEX extrapolant sensitivity, TOST decision |
| M23 | Calibration value and recalibration | FX-14-CAL-VS-REPEATS, FX-15-DRIFT-OOT | analytic | net value ranking, interval choice |

**External fixtures.**

- Record source URL, access date, the precise dataset or table, licence, hash and transformations.
- If a source is inaccessible or not redistributable, document how to obtain it legally, provide an independent analytic fallback, and mark external parity partial.
- Do not insert unverifiable reference values.

**Benchmark table.** For each benchmark, record method, seed count, bias or error, coverage interval, computational and physical cost, convergence and expected failures. Retain negative results. Quick and full modes use predeclared budgets; quick mode is illustrative, not strong statistical evidence.

## Documentation and release

**Learning path.** Add a foundation path from first-principles measurement concepts to advanced adaptive design. Teach these before introducing advanced terms: measurand, scale type, uncertainty, error, covariance, calibration, independent units, DOE, dynamic sensors, posterior and validation, and decisions. Provide worked examples with common pitfalls and failure cases.

**Reference material.** Add a mathematical reference and equations, the API reference, the architecture map, ADRs, the changelog, and README capabilities and limitations. Update generated figures and presentations with the actual scripts. Do not hand-edit generated outputs that will be overwritten.

**Release metadata.** Make the stable or experimental status of public names explicit. Synchronize version metadata, the README badge, `CITATION.cff`, the changelog and module "added in" notes as the release policy requires. Do not publish a release or package without authorization.

## Gate commands

Inspect the current CI for the canonical commands.

```bash
python -m pip install -e '.[dev,visualization]'
python -m ruff check .
python -m mypy src/probstat
python tools/ci_test_report.py
python -m pytest -q tests
python benchmarks/run.py --quick
# run the new measurement benchmark in quick and full modes
# run the new labs and all required examples under MPLBACKEND=Agg
# regenerate API/math references, registry, figures and deck data as required
# build wheel/sdist, twine check --strict, clean wheel smoke test
```

The roadmap package carries its own gate. Run it from the roadmap directory before the package is handed over, and again after any change to `data/` or the Markdown files:

```bash
python -I tools/verify_refs.py . --offline   # metadata cache agrees with the ledger
python -I tools/compute_fixtures.py .        # every fixture passes its independent check
python tools/build_docs.py .                 # regenerate the tables of 19, 20, 21, 22 and the summaries in CHANGES_v3 and README_TR (datawiz)
python -I tools/check_roadmap.py .           # citations, fixture numbers, cross-references
```

**Recording results.**

- Run the applicable commands and record the exact exit code, duration, tests passed, failed and skipped, and the environment.
- If the heavy full suite cannot run, state the precise coverage and do not claim the full gate.
- Do not rely on a previously successful SHA.
- Check `git diff --check`, generated-artifact consistency, and that no unintended dataset or credential is committed. Confirm licence compliance.

**Final summary.** It contains:

- the actual before and after SHA;
- files and APIs;
- test and benchmark metrics;
- limitations and source verification depth;
- pending work and reproducible commands.

No fake certification or invented numerical improvement.

**Sources:** R03, R04, R05, R06, R07, R09b, R11, R15, R17, R19, R20, R22, R32, R33, R35, R45, R56, R72, R124, R160.
