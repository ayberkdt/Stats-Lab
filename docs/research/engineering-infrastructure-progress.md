# Engineering infrastructure: progress ledger

This ledger tracks the 2026-12-03 engineering-infrastructure specification
(performance, derivatives, real data, verification, research) against the
checkout. The specification is a proposal, and its numerical targets are
proposed acceptance criteria, not measurements.

Status values:

- `verified`: implemented, tested against an independent oracle, tests run
  and passing, evidence below.
- `partial`: part verified; the rest is listed as open.
- `proposed`: not started.
- `blocked`: needs a resource that is not available; the blocker is named.
- `deferred`
- `rejected`

Related records:

- Baseline: `main` at `724d313f`, clean working tree. Environment, commands,
  exit codes and log digests are in
  [engineering-baseline.json](engineering-baseline.json).
- Acceptance fixtures AF-01 to AF-15 and their status are in
  [engineering-acceptance-fixtures.md](engineering-acceptance-fixtures.md).
- Guide: [engineering infrastructure](../foundations/engineering-infrastructure.md).
- All new APIs are experimental. `core.MODULE_STABILITY` labels the new
  modules inside older packages.

A skip is recorded as absence of evidence, not as a pass.

## Baseline (G0)

| Item | Result | Source |
|---|---|---|
| Lint, types | `ruff check .`: all checks passed; `mypy`: no issues in 867 source files | baseline commands |
| Core benchmarks, quick | 23 problems, 348 runs, 20 failed (all declared expected failures on the four-branch problems), 0 unexpected, 18 skipped | `benchmarks/run.py --quick` |
| Measurement benchmarks, quick | 84 cases, 0 failed to run, 1 not run, 0 over the wall-time ceiling | `benchmarks/run.py --suite measurement --quick` |
| Test suite, Windows, Python 3.12.1 | 12,434 passed, 86 skipped (83 slow tier, 2 `UNCERTIS_DCC_SAMPLE` not set, 1 Matplotlib-absent test), 0 failed | 4 pytest shards |
| Test suite, Linux, Python 3.12 (Docker) | 12,520 run, 95 skipped, 0 failed | 4 unittest shards |
| GitHub CI at `724d313f` | test (3.11), test (3.12), test (3.13) and package jobs succeeded | GitHub Actions |
| Dense backend timing | NumPy over pure Python: SPD factor + solve + logdet 4.3x (n=100), 19.5x (200), 52.7x (400); GP likelihood + gradient 2.2x, 3.9x, 7.7x | `tools/time_dense_backend.py` |

## Work queue

| Queue item | Status | Evidence or open part |
|---|---|---|
| Q00 baseline audit | verified | the baseline section above |
| Q01 oracle registry and fixture harness | partial | 10 fixtures through existing APIs (ADR-0342) and 5 through new APIs. A generated registry of 25 entries (the acceptance fixtures and ten stored-data fixtures, the last added being `CALIB-AI-01`, ADR-0380) and the 128 `FX-` measurement fixtures (65 published examples, 52 closed forms, 5 cross-route, 4 secondary, 2 convention), each with consumer tests, tolerances as written in them, value links and producer-import checks, plus a coverage matrix and mutation checks (three at fixture level), is verified (ADR-0364, ADR-0375, ADR-0376, ADR-0380). The registry does not check a catalogue class against its cited source, nor the cited location in the reference. |
| Q02 dense factor reuse and batch likelihood | partial | `solve_many`, the backward-error report and the opt-in symmetry check are verified (ADR-0348), and so is the batch Gaussian log density with one factorization (ADR-0358). The two designated benchmark environments are open. |
| Q03 structured covariance source graph | partial | The source-graph factor is built without the dense design matrix, and `LinearSourceModel` never forms the dense covariance (memory guard tested). A stochastic Lanczos log-determinant with a separately reported truncation indicator, an audit of the trace estimator and an opt-in true-residual check in conjugate gradients are verified (ADR-0363). Preconditioned conjugate gradients (Jacobi and block-Jacobi), MINRES for symmetric indefinite systems and the matrix-free trace term of the Gaussian Fisher information are verified (ADR-0367). A deflated Hutchinson trace estimator, unbiased for every subspace and with a variance estimate, is verified (ADR-0377); it is worse than plain Hutchinson on a flat spectrum. Adaptive budget splits, a deflated log-determinant, incomplete-factorization and multigrid preconditioners and preconditioned MINRES are open. |
| Q04 derivative products and strict policy | partial | AF-04 is verified (ADR-0343). A gradient-provider protocol with four adapters, an exact-only policy and a cross-check of two providers is verified (ADR-0373). A separate account of value and gradient work, second derivatives, vector-valued functions and engines that accept a provider are open. |
| Q05 linear source posterior and design | partial | AF-02, AF-03, AF-05 and AF-10 are verified on the structured route (ADR-0347). A campaign hook that checks a dataset manifest and a data report with provenance, label, splits and cache keys are verified (ADR-0372). The report is a record of what was done: it has no citation text, held-out results, residual diagnostics, uncertainty calibration or timing. |
| Q06 streaming moments and weights | partial | AF-06 and AF-12 are verified (ADR-0342, ADR-0346). A mergeable log-weight accumulator, a counted non-finite policy and a bounded-memory benchmark are verified (ADR-0354). Exact minimum and maximum of `RunningMoments` and `RunningCovariance`, a model-call counter and a persisted, mergeable JSON state of six accumulators are verified (ADR-0366). The state of `P2Quantile` and `ReservoirSampler`, extremes of the weighted and log-weight accumulators and HDF5 or Parquet adapters are open. |
| Q07 indexed seeds and deterministic executor | partial | Indexed block streams, the serial, thread and process executor and the checkpoints are verified (ADR-0350), and so are bounded retry, cancellation and checkpoint integrity checks (ADR-0359). A block timeout that terminates a stuck process worker is verified (ADR-0374). Cluster templates, remote schedulers, a thread timeout, a limit on worker start-up and a timeout for the whole run are open. |
| Q08 JAX CPU adapter | blocked | JAX is not installed in the baseline environment. |
| Q09 implicit solve and ODE adjoint | partial | AF-07 and AF-08 are verified (ADR-0344, ADR-0345). A reverse sweep with uniform checkpointing through fixed-step RK4 is verified (ADR-0353). A reverse-mode gradient of a cost at a terminal event of the fixed-step RK4 flow, with a number of evaluations that does not depend on the parameter count, is verified (ADR-0369). A reset at the located event with a run to a final time, forward and reverse, with the jump of the sensitivity (the discrete saltation term), is verified (ADR-0378); several resets, a change of mode, adaptive steps and other methods are open. |
| Q10 dynamic likelihood and quantization derivatives | partial | The exact score and information of the Kalman innovation likelihood are verified against the stacked Gaussian, with exact derivatives of the model objects from dual numbers (ADR-0356). Log masses of quantized, censored and truncated Gaussian readings in the far tails and the repairs of the undithered quantizer routes are verified (ADR-0357). Step-dependent `F`, `Q`, `H`, `R` and `B` and known controls in the Kalman score and information are verified (ADR-0370). The mass, log mass and slopes of the non-subtractive dithered quantizer, and its score, are verified in the far tails by positive box integrals where a corner is ten standard deviations out or the box is narrow (ADR-0375); a wide bin nearer than ten standard deviations keeps a closed-form error up to 9.3e-13. The exact score of the extended Kalman filter objective, with the Jacobians differentiated as functions of the estimate, is verified against central differences, exact rational arithmetic and the linear score (ADR-0379). The unscented, iterated and ensemble filters, an information for the nonlinear model, smoother derivatives and a step-dependent prior are open. |
| Q11 matrix-free posterior and goal design | partial | The posterior covariance of a few quantities of interest from operator actions, with a low-rank route and its truncation bound, is verified (ADR-0362). Greedy goal-oriented sensor selection through that covariance, with error bounds and solve counts, is verified for linear forward maps (ADR-0371). Sensor costs, correlated noise, a matrix-free exhaustive search and nonlinear posteriors are open. |
| Q12 external SciPy, R, GTC, OpenTURNS parity | partial | Tail parity of 19 distribution families against stored mpmath references, with SciPy beside them (ADR-0349, extended by ADR-0352). R, GTC and OpenTURNS are not installed. |
| Q13 CUQIpy, PyDynamic, CARA parity | blocked | none of these packages is installed |
| Q14 stochastic calibration harness | partial | Six calibration cases and two negative controls at one sample size each (ADR-0351). Stopping a bounded Monte Carlo mean on a confidence sequence is verified, with a benchmark of coverage under optional stopping (ADR-0360). The coverage of the MCMC mean standard error, two negative controls, simulation-based calibration of the library sampler and the coverage of the multilevel Monte Carlo standard error and bias estimate are measured, with a protocol written before the recorded run (ADR-0368). The coverage of the reported standard error of the cross-entropy, improved cross-entropy and sequential importance sampling routes is measured with a protocol written before the recorded run (ADR-0380): no shortfall is detected for the first two on the linear tails except one boundary row, and the sequential route understates its uncertainty. Line sampling, subset simulation, design-point mixtures, Hamiltonian samplers, quantile MCSE and the adaptive multilevel driver are open. |
| Q15 data contracts and provenance | partial | Dataset manifests, offline CSV ingestion, unit splits and derived-cache keys are verified on synthetic files (ADR-0355). A campaign hook, `ExperimentCampaign.ingest_manifest`, checks a manifest against the campaign and records its digest, label, file hash and splits (ADR-0372). Tab-separated and JSON Lines files under the manifest, with the same table, hash and cache-key contract, and their campaign route are verified (ADR-0381). Binary formats, compressed files, downloads, unit conversion and authenticity of the source are open. |
| Q16–Q18 real-data slices | deferred | each data set needs a download and a provenance record |
| Q19–Q23 research tracks R1 to R4 | deferred | the prior-art gate needs literature reading first |
| Q24 cross-platform release evidence | partial | A public signature snapshot identical on Windows and Linux and on Python 3.11 to 3.13, its check, and an offline release evidence manifest are verified (ADR-0361). The CI `package` job (Ubuntu, Python 3.13) builds the sdist and the wheel in a clean build environment, runs `twine check --strict` on both, installs the wheel alone in a second clean environment and runs `tools/smoke_test_wheel.py` in isolated mode from another directory: the distribution is imported from the installed files and not from `src`, its version equals the metadata, `py.typed` and the licence files are installed, every module imports, every name in an `__all__` resolves, and a propagation and a FORM analysis reproduce the closed form. The workflow file was read; no CI run was made for this entry. The job does not install the sdist, runs on one platform and one interpreter, An offline SBOM in the CycloneDX 1.6 field names is stored in `docs/sbom.cdx.json` with a sync check, the manifest records it and the `package` job prints the hashes of the built files (ADR-0382; the workflow was read, no CI run was made). No lockfile, vulnerability scan, signing, provenance or reproducible build exists. |

## Verified packages

### Acceptance-fixture harness (ADR-0342)

Status: verified for the ten fixtures covered through existing APIs: AF-01,
AF-02, AF-03, AF-05 (dense route), AF-06, AF-09, AF-10, AF-11, AF-14 and
AF-15 (PyDynamic parity not run).

- `tests/test_engineering_acceptance_fixtures.py`: 74 tests on Windows
  (Python 3.12, pytest). Under Docker `python:3.11-slim` and
  `python:3.12-slim` with unittest: 74 run, OK, 2 skipped (NumPy backend,
  SciPy comparator).
- The producer imports nothing from `uncertis`, NumPy or SciPy; a meta-test
  checks this.

### Derivative products and kinks (ADR-0343)

Status: verified for AF-04.

- Covered: the exact values `J v`, `J' w`, `H v` and the gradient; the dot
  test; Hessian-vector symmetry; Taylor slopes 1.99991 (JVP) and 3.00306
  (HVP); strict mode in forward and reverse mode, restored after an exception,
  nested and isolated per thread.
- Not covered: batched directions, a gradient-provider protocol, JAX, and
  branch detection beyond `abs` at 0 and `hypot` at the origin.

### Implicit-solve derivatives (ADR-0344)

Status: verified for small dense systems.

- Covered:
  - AF-07 in the residual and the linear form;
  - a 5x5 nonsymmetric system against exact fractions (tangent errors up to
    1.7e-16, adjoint gradient 9e-16);
  - nonlinear systems against central differences of a Newton re-solve;
  - the refusals.
- Not covered: a condition-number estimate, factorization reuse, sparse or
  matrix-free systems, and constrained (KKT) systems.

### ODE and event-time sensitivity (ADR-0345)

Status: verified for fixed-step RK4 with one event and no reset.

- Covered:
  - AF-08;
  - the default event derivative against an independent complex-step
    derivative of the computed event time (5.6e-17 to 1.7e-16);
  - the `O(h^3)` gap between the locator and flow modes;
  - the interpolated sensitivity at the event;
  - touch, unresolved-dip and non-transversal refusals;
  - NaN from the event function;
  - a dip-then-crossing negative control.
- 49 tests on Windows (3.12, 3.11) and in Docker (3.11, 3.12).
- Not covered:
  - Euler, Heun and adaptive steps;
  - resets and several events;
  - a reverse sweep.
- Known limit: a touch that a coarse step does not resolve is missed, and the
  run then returns a later root or goes to `max_steps`.

### One-sided binomial bound and two-phase importance sampling (ADR-0346)

Status: verified for AF-12 and AF-13.

- Covered:
  - the closed form at n = 1000, k = 0;
  - the relation between the one-sided and two-sided limits;
  - exact coverage at n = 25;
  - AF-13 by exact enumeration (mean 1/10, variance 3/100, uncorrected 1/20);
  - a seeded 200-replicate study (mean 0.10051, MCSE 0.000621).
- Not covered:
  - weighted or dependent draws for the bound;
  - an adaptive selection probability;
  - a cost-normalized efficiency study.

### Linear Gaussian model with source-graph errors (ADR-0347)

Status: verified for linear Gaussian models whose covariance does not depend
on the parameters (AF-02, AF-03, AF-05, AF-10).

- 44 tests on Windows (3.12, and 3.11 with 1 SciPy skip). Docker (3.11, 3.12)
  with the design tests: 130 run, OK, 1 skipped.
- One structured solve refinement keeps the posterior mean within 1e-13 of
  exact fractions at the 1e-8 refusal ratio; it was 3.9e-6 without the
  refinement.
- Timing on one machine before the refinement, at n = 1000: the dense
  `SourceLikelihood` setup took 260 s and the structured setup 0.034 s.
  - Largest relative log-likelihood difference: 2.1e-16.
  - Largest score difference: 1.18e-14.
- At n = 2000 after the refinement: peak traced memory 1.82 MB (5.7 percent of
  `8 n^2` bytes) and 4.8 s under `tracemalloc`.
- Not covered:
  - nonlinear means;
  - a covariance that depends on the parameters;
  - a singular covariance;
  - an accelerated backend.

### Factor reuse, backward error and symmetry check (ADR-0348)

Status: verified for `solve_many`, `scaled_residual`, the symmetry check and
the `lu_solve` threshold; partial for the performance evidence (one machine,
one BLAS, one well-conditioned family).

- Covered:
  - both backends (`solve_many`, the residual, the symmetry and non-finite
    refusals);
  - AF-01;
  - Hilbert matrices of order 4 to 10 against exact rational solves;
  - the scaled `lu_solve` case;
  - the probability-scale callers: the helper refuses exactly what the old
    rule refused on 1500 random matrices, and the Markov, policy-evaluation,
    CUSUM and EWMA sites are pinned by tests (14 tests, 1510 subtests).
- Benchmark (`benchmarks/dense_perf.py`, one thread, one machine):
  `solve_many` against 32 `solve` calls on the NumPy backend 10.4 to 12.3
  times; NumPy factorization over pure Python 38.2 times at n = 512.
- Not covered:
  - a symmetry check in `inverse_spd`, `log_det_spd` and
    `cholesky_semidefinite`;
  - `solve_many` for a general LU;
  - condition estimates;
  - a second machine;
  - test pins for the `monitor_delay_ar1` and `health_monitoring` sites (no
    input separating the two thresholds was found).

### Tail parity of distribution functions (ADR-0349)

Status: verified for the comparison; the `log_cdf` and `log_sf` shortfalls
it found are repaired by ADR-0352 (below).

- 1943 records in nine families, three or four regimes each, tail masses
  1e-12, 1e-300, 1e-320, 1e-400 and 1e-1000, inverses at six levels with a
  stored residual. The generator output is byte-identical between runs.
- 103 records fall below their declared minimum, all `log_cdf` or `log_sf`
  (67 `-inf`, 36 with 4.8 to 9.0 digits).
- Not covered: the other families, further regimes.

### Block executor (ADR-0350)

Status: verified for the scope below.

- Covered:
  - serial, thread and process runs bitwise equal for 1, 2 and 4 workers;
  - completion order and the in-flight cap do not change the samples;
  - interrupted runs resumed (also a process failure resumed on threads);
  - corrupt and mismatched manifests refused;
  - a worker crash reported;
  - a failed `os.replace` leaves the old manifest.
- 34 tests; Windows (3.12 ten runs, 3.11 five runs) and Docker (3.11, 3.12,
  ten runs each).
- Not covered: retry, cancellation, timeouts, fork contexts, memory
  benchmarks, cluster templates. The process speed-up was 2.62 times with 4
  workers in one run and lower in others; it is noisy and unproven.

### Stochastic calibration (ADR-0351)

Status: verified for the cases listed; partial against the full scope.

- Validation run, 1000 replicates per case: coverages 0.927 and 0.878 (two
  failed calibration cases), 0.947, 0.941, 0.957 and 0.946 (passed), and the
  negative controls 0.864 and 0.333 (detected).
- Protocol digest `2872c5c5…`; every replicate's output is kept in
  `benchmarks/results/`.
- Not covered: sequential stopping, adaptive importance sampling, MCMC,
  multilevel estimators, probabilities below 1e-3, more than one sample size.

### Log-probabilities in the far tails (ADR-0352)

Status: verified for the 19 families of the tail-parity data and the
large-parameter cases below; the listed limits keep the old value.

- Rule: at or above a probability of 1e-314 the old value bit for bit;
  below it the log-space route, except where a routine declines or fails.
  The threshold sits inside the subnormal range because the old value was
  measured more accurate than the new route between the smallest normal
  double and 1e-314 at some count-law and Student t points (worst 3.3
  digits); below 1e-314 the new route was the more accurate one at all 61
  count-law and 20 Student t points measured.
- Bitwise: 5877 `log_cdf` and `log_sf` values at probabilities of at least
  1e-314 are identical for the old and the new code.
- Tail parity: 173 records were below their declared minimum with the old
  code (103 in the first nine families, 70 in the ten new ones); 4 remain,
  none of them a `log_cdf` or `log_sf` value (Cauchy `log_pdf` at scale
  1e-300; negative binomial (1000, 0.5) `pmf` at 11.7 and 11.8 digits).
- Large parameters against 50-digit mpmath: Poisson means 1 to 1e11 at least
  14.6 digits, binomial `n` 1e3 to 1e9 at least 14.97. A tiny `p`, or `p`
  near one, with a shape in the billions gives 7 to 12 digits in the deep
  tail.
- 40 tests in the two test files.
- Not covered: Student t with `nu > 1e8` where `t^2 < 1e-4 nu`; poor old
  values between 1e-314 and 1e-280, which are kept (worst 4.64 digits,
  `NegativeBinomial(5, 1e-12).log_sf(735000000000000)`); gamma shapes near
  1e-300 at small `x`; a gamma rate of 1e300 (12.6 digits, older code); the
  speed at gamma shape 1e12 (245 ms per call).

### Reverse sweep through the fixed-step RK4 flow (ADR-0353)

Status: verified for fixed-step RK4 with the limits below.

- Covered:
  - exact `Fraction` discrete objectives and derivatives for linear decay
    (also with an initial state that depends on the parameter), for a
    time-dependent right-hand side with a start time other than zero, and
    for costs and an observation map that depend on the parameters;
  - Lotka-Volterra and a damped oscillator against the forward tangent
    (relative 1e-12) and a central difference of the same discrete objective
    (slope between 1.8 and 2.2);
  - the dot-product identity, with a negative control that forgets a
    transpose;
  - checkpoint intervals 1, 2, 3, 5, 7, 12 and 50 bit-identical, with the
    evaluation counts of [EQ-NUM-ODE-008];
  - 100 parameters, and the refusals.
- Two deliberately wrong versions (stage times at the step start, parameter
  terms of the costs dropped) each fail one test.
- 34 tests; Windows (3.12, 3.11) and Docker (3.11, 3.12).
- Cost, one machine, pure Python, median of 5, `x' = A x` with an `n x n`
  parameter matrix, 40 steps:

  | Parameters | Forward tangent (ms) | Adjoint, tape (ms) | Adjoint, user products (ms) |
  |---:|---:|---:|---:|
  | 9 | 37.3 | 9.4 | 2.9 |
  | 36 | 346.1 | 31.3 | 9.7 |
  | 100 | 3278.0 | 149.6 | 39.9 |
  | 196 | 11244.0 | 177.7 | 38.9 |

  The evaluation counts do not depend on the parameter count: 160 dual
  evaluations for the tangent; 280 plain evaluations and 160
  vector-Jacobian product pairs for the adjoint. The times are noisy; a
  rerun gave 24.7 ms at 100 parameters with user products.
- Not covered: events, resets, adaptive steps, other methods, optimal
  checkpoint schedules, memory in bytes.

### Mergeable log-weight accumulator and non-finite policy (ADR-0354)

Status: verified for the accumulator, the policy and the benchmark; partial
against the specification's list of accumulators (the audit table is in
ADR-0354).

- Covered:
  - exact `Fraction` references for the effective sample size and the
    normalized weight;
  - every contiguous split, and every partition into at most three blocks, of
    a 12-value stream with empty blocks and a zero weight, merged in rotating
    orders;
  - weights at `exp(+800)` and `exp(-800)`, log-weights near 1e5 and 5e307;
  - values near 1e12;
  - the non-finite policy of three accumulators, including old pickled
    states;
  - existing outputs bit-identical against a stored digest;
  - `merge_tree` over `run_blocks` results with 1, 2 and 4 workers and
    processes.
- An independent review compared the accumulator with 400-bit mpmath on
  adversarial streams (relative error at most 3e-15 for the effective sample
  size and the largest normalized weight).
- 30 tests in the new file; Windows (3.12, 3.11) and Docker (3.11, 3.12).
- Benchmark, one machine: `tracemalloc` peak 4.07 to 4.08 MiB at 1e5, 1e6 and 1e7
  samples; wall time 0.14 s, 2.22 s and 29.92 s. The 1e7 time includes the
  import, about 3 percent.
- Not covered: minimum and maximum, model-call and error counters, persisted
  accumulator state, the policy for covariance, exceedance, P2 and reservoir
  accumulators, self-normalized means on log-weight streams, memory ceilings
  across processes.

### Dataset manifests and offline CSV ingestion (ADR-0355)

Status: verified for CSV files; partial against the specification.

- Covered, with synthetic files that the tests write:
  - sizes and SHA-256 against `hashlib`;
  - corrupted manifests, changed files, unknown schema versions and schema
    or unit drift refused;
  - unsafe paths refused (`..`, absolute paths, drive letters, Windows
    aliases, case, links and junctions out of the root);
  - malformed rows, invalid cells and duplicate ids or keys compared after
    parsing;
  - missing cells kept apart from zero;
  - permuted rows with an order-free digest;
  - unit splits reproducible, with no unit in two parts;
  - the derived-cache key changes with a file, a column definition, a split
    or a configuration.
- 50 tests; Windows (3.12, 3.11) and Docker (3.11, 3.12). The symbolic-link
  test needs a privilege on Windows, and the junction test runs on Windows
  only.
- Not covered: HDF5, NetCDF, Parquet, CDF and FITS adapters; downloads, an
  offline flag and a raw cache; compressed files; unit and time conversion;
  a campaign hook; blocked-bootstrap uncertainty.

### Log bin masses for quantized, censored and truncated readings (ADR-0357)

Status: verified for the log-mass kernel, the censored and truncated
likelihoods and the repairs of the undithered quantizer routes; partial for
the dithered quantizer (audited, not repaired).

- Covered:
  - 236 reference bins computed to 40 digits by an independent mpmath
    generator: 0, 5, 20, 40 and 1000 standard deviations on both sides,
    saturation bins, narrow and straddling bins, extreme widths and scales,
    converter codes;
  - masses that sum to one in log space, a score with expectation zero, and
    information equal to exact and 40-digit sums;
  - central differences, closed forms of the censored and truncated
    likelihoods, the refusals;
  - a frozen replay of 1300 bins, bit-identical to the old routes outside the
    repaired regimes.
- An independent review compared the kernel with its own mpmath route of 90
  digits on 30,000 random bins and an adversarial set (log mass within
  4.5e-16), and found every changed public function bit-identical to the old
  code outside the regimes on 335,581 values. It found the overflow of wide
  bins and the bins that straddle the 25-sigma switch, which the follow-up
  commit fixed (code 25000 at step 0.001: error 3.8e-10 before, 1.8e-15
  after).
- 26 tests; Windows (3.12, 3.11) and Docker (3.11, 3.12), with the instrument,
  instrument-chain and design suites.
- `Quantizer(step=1e-3).code_probabilities` takes 0.55 s against 0.24 s
  before, and `fisher_information` 0.70 s against 0.39 s (one machine).
- Not covered: the far tails of the dithered quantizer, the 9-sigma cut and
  the narrow-bin derivatives of `bin_probabilities`, the interval masses of
  `inverse.forward.non_gaussian_laws`, and the instrument-chain likelihood on
  its own (it inherits the repair).

### Batch Gaussian log densities (ADR-0358)

Status: verified for the stated cases.

- Covered:
  - a rational 3 by 3 case in exact `Fraction` arithmetic (determinant 44,
    adjugate inverse, quadratic forms);
  - closed forms;
  - bit-identity with `log_pdf` under the Python backend;
  - block sizes 1, 2, 7, `n` and 1000;
  - far tails;
  - overflow behaviour;
  - a covariance with condition number 3.3e12 against stored 40-digit mpmath
    values;
  - the refusals;
  - the fallback for a factorization without the block method.
- An independent review compared 66 cases with its own 50-digit mpmath route
  (dimensions 1 to 50, condition numbers up to 1e14, far tails, a mean offset
  of 1e8). The batch was as accurate as `log_pdf` in every case (largest
  error ratio 1.10, on NumPy), and 2100 random points were bit-identical to
  `log_pdf` under the Python backend.
- 21 tests; Windows (3.12, 3.11) and Docker (3.11, 3.12; the NumPy tests are
  skipped there).
- Benchmark, one machine, median of 5: the batch is 1.3 to 2.4 times faster
  than a loop of `log_pdf` on the Python backend and 4.4 to 11 times on NumPy
  (dimensions 3, 10, 50; 1e3 and 1e4 points).
- Not covered: other laws, means that carry derivatives, blocks of Gaussian
  process predictions.

### Exact score of the Kalman innovation likelihood (ADR-0356)

Status: verified for the time-invariant linear Gaussian model with parameters
in `F`, `Q`, `H`, `R`, `m_0` and `P_0`, with missing readings.

- Covered:
  - the existing score and log-likelihood against the readings written as one
    Gaussian vector with exact derivatives (1e-12);
  - central differences, with a step study and its slope;
  - closed forms;
  - score moments (within 4 Monte Carlo standard errors);
  - the information against `measurement.design.state_space_fisher_information`;
  - transcendental `admath` functions through the dual adapter;
  - the refusals.
- An independent review compared the score and the information with its own
  50-digit mpmath route on 32 random models (every parameter type, a shared
  parameter, gaps at the ends and in runs) and found agreement to rounding.
  A battery of 240 valid calls was bit-identical to the code before the
  change, and every model function is called as often as before (10 times
  per `score` with central differences).
- 19 tests; Windows (3.12, 3.11) and Docker (3.11, 3.12), with the two
  existing state-space test modules (48 tests).
- Not covered: matrices that change with the step, partly missing readings,
  a diffuse prior, correlated process and measurement noise, a singular `R`,
  controls in the score, nonlinear filters, smoother derivatives, EM and
  non-Gaussian likelihoods.

### Confidence-sequence stopping for Monte Carlo means (ADR-0360)

Status: verified for independent bounded draws with a common mean.

- Covered:
  - a stopping helper on the existing empirical-Bernstein and Hoeffding
    confidence sequences, with no confidence-sequence arithmetic of its own;
  - the refusals: draws outside the bounds, malformed bounds, an empty
    sequence;
  - determinism for a seed;
  - a coverage regression check (it detects only gross miscoverage, about
    0.15 or more);
  - the stored benchmark record.
- Benchmark `benchmarks/sequential_stopping.py`, validation partition run
  once (10 min 14 s), digest `eec47635...abce` from literals only. Coverage
  for cases S1 to S4:
  - sequence: 0.9910, 1.0000, 0.9900, 0.9860 (1000 replicates each);
  - nominal normal rule: 0.9445, 0.9406, 0.9242, 0.9493 (10000 each);
  - nominal Student rule: 0.9445, 0.9447, 0.9275, 0.9475 (10000 each).
- An independent review rebuilt both sequences from their formulas without
  the module and matched the helper bit for bit on three cases of its own.
  It recomputed the stored summary from the replicates exactly and found the
  inverted interval and the bounds checks that the follow-up commit fixed.
- 18 tests; Windows (3.12, 3.11) and Docker (3.11, 3.12).
- Not covered: unbounded or dependent draws, weighted and importance-sampling
  integrands, QMC, the hedged-capital sequence, other batch sizes and goals.

### Retry, cancellation and checkpoint integrity (ADR-0359)

Status: verified for the stated scope (experimental).

- Covered:
  - a retried run equals an unfailed run bit for bit, for serial 1,
    thread 1, 2, 4 and process 1, 2, 4 workers;
  - exhausted retries, undeclared types, `KeyboardInterrupt`, and exceptions
    that cannot cross the process boundary;
  - attempts in the result, the error and the manifest, kept across a resume,
    with identical manifest bytes for identical parallel runs;
  - cancellation after k blocks and then a resume, bit-identical to a full
    run (serial exactly k; thread and process at least k);
  - no total on a cancelled run;
  - repeated block ids and gaps named exactly, recovery from a complete
    temporary file (opt-in), a default call with a leftover temporary file
    unchanged;
  - thread-cap variables read and recorded, never set, inherited by spawned
    workers;
  - default outputs pinned to the executor before the change (block digests,
    manifest SHA-256).
- An independent review compared 80 default scenarios (serial, thread,
  process, resume paths, failures, damaged manifests) with the module before
  the change, field by field and byte for byte on the checkpoint directory.
  The only difference is the remote traceback text of a `SystemExit` in a
  process worker. Its findings (a `BlockRun` that was no longer hashable,
  process-mode retry of exceptions that cannot be pickled, temporary-file
  adoption on default calls) are fixed.
- 35 tests, with the 34 existing executor tests; Windows (3.12, 3.11) and
  Docker (3.11, 3.12).
- Not covered: delay or backoff between retries, timeouts that kill workers,
  cluster submission, MPI, a Slurm template, cancelling a running block,
  attempt numbers across calls, concurrent runs on one checkpoint and the
  behaviour of the replace under power loss.

### Public signature snapshot and release evidence manifest (ADR-0361)

Status: verified for the snapshot, its check and the manifest; the release
gates of Q24 are partial.

- Covered:
  - the signature snapshot of every public name, byte-identical from Windows
    (3.12, 3.11) and Docker (3.11, 3.12, 3.13);
  - detection of a changed default, a renamed parameter, a parameter kind
    change, an added required parameter and a removal for stable and
    provisional names, with the deprecation rule and the regeneration command
    in the message, including functions wrapped by `functools.cache`;
  - labels of the names in each experimental module, end to end;
  - the manifest built offline, benchmark digests against `hashlib`, the
    queue table against an independent scan, the test-log parser on mixed and
    empty logs;
  - `repository_counts` identical to the tool before the change on the same
    tree.
- An independent review found the snapshot identical under four hash seeds
  and on all five environments, and confirmed that the manifest holds no user
  name, host name or path. It found the mislabelled experimental names (a
  defect of the API reference generator), the cached functions recorded
  without a signature and tests that failed on new experimental names. The
  follow-up commit fixed them.
- 64 tests; Windows (3.12, 3.11) and Docker (3.11, 3.12, 3.13; the two git
  tests are skipped there).
- Not covered: building and installing the wheel and sdist in a clean
  environment, extras tested separately, an SBOM, a lockfile, a
  vulnerability scan, licence fields, a CI job that runs `--check`, a stored
  manifest of a real release, and the methods of public classes.

### Posterior covariance of quantities of interest (ADR-0362)

Status: verified for linear and Gauss–Newton posteriors (experimental).

- Covered:
  - the exact route against exact `Fraction` formulas, including a
    rank-deficient prior and cross covariances, and against AF-05;
  - the low-rank route at every rank from 1 to full (monotone error, the
    bound, exact at full rank) with exact and computed eigenpairs and with a
    `MatrixFreeLIS`;
  - the failure of the bound when Lanczos misses a repeated eigenvalue, and a
    scaled adjoint that no check inside the routine detects (both
    documented);
  - the refusals and an `n = 1000` case behind a sentinel for unit-vector
    probes.
- An independent review computed the matrix with its own exact routes on two
  cases (a non-square prior factor and a non-diagonal noise covariance; an
  operator with block-diagonal noise), agreeing to 7e-15. It found no
  violation of the bound in 205 random cases with exact eigenpairs, and found
  the overclaim for approximate pairs that the follow-up commit corrected.
- Benchmark, one machine: at `n = 1000`, 2000 and 4000 the exact route took
  0.26, 0.51 and 1.13 s with about 210 to 221 applications of `I + K'K`. The
  peak traced memory at `n = 4000` was 2.1 MB, against 128 MB for one `n x n`
  array.
- 28 tests; Windows (3.12, 3.11) and Docker (3.11, 3.12).
- Not covered: nonlinear posteriors beyond Gauss–Newton, sampling
  comparisons, differentiable design, preconditioners other than the prior,
  and a bound for approximate eigenpairs.

### Stochastic Lanczos log-determinant and trace-estimator audit (ADR-0363)

Status: verified for what is listed (experimental); partial against the whole
specification section.

- Covered:
  - stochastic Lanczos quadrature with Rademacher probes from a recorded seed,
    the standard error over probes, the counts, a truncation indicator and the
    refusals;
  - exact closed-form checks: the Laplacian trace `2n` and determinant
    `n + 1`, a low-rank-plus-identity and a diagonal operator, and the
    per-probe `z' log(M) z` from the cosine eigenvectors;
  - the tridiagonal quadrature against the dense `symmetric_eigen` on 120
    random tridiagonals (graded, clustered, deflating);
  - an audit of `hutchinson_trace` at `n = 10, 100, 1000` with Wilson
    coverage and error slopes against the number of probes;
  - an audit of `conjugate_gradient`: the true-residual check, the curvature
    check, a manufactured Laplacian solution against the condition-number
    bound, and a drift example. `conjugate_gradient` and `lanczos_eigenpairs`
    give bit-identical results to c9a281a4 in 180 comparisons.
- Benchmark, one machine (validation partition, 4 min 17 s, 18 rows): the
  standard error is calibrated at 16 and 64 probes and 4 to 28 percent low at
  4 probes. Failures recorded: the new estimator on `lap-1000` with 20 steps
  (coverage 0.083 at 64 probes, mean error 30.1, mean truncation indicator
  34.1) and on `lap-100` (0.915); `hutchinson_trace` on `lowrank-1000`
  (0.867 at 64 probes, 60 replicates; the cause is not investigated). The
  stored results come from the first quadrature routine; six replicates
  recomputed with the current one differ by at most 6.3e-12.
- 26 tests; Windows (3.12, 3.11) and Docker (3.12).
- Not covered: a rigorous truncation bound; preconditioning, deflation,
  variance reduction (Hutch++) and Gaussian probes; operators beyond
  `n = 1000`; reorthogonalization in the benchmark sweep. A Lanczos breakdown
  is not raised, since the probe's quadrature is then exact; a negative
  eigenvalue in the invariant subspace is still caught by the Ritz check.

### Oracle registry (ADR-0364)

Status: verified (tooling and tests; no library change).

- Covered: AF-01 to AF-15 and eight stored-data fixtures (`CALIB-TL-01`, the
  trace and log-determinant records of ADR-0363, was added at integration, and
  `CALIB-MM-01`, the MCMC and multilevel calibration records of ADR-0368, after
  it). `TAIL-DITHER-01`, the dithered tail records of ADR-0375, makes the
  registry 24 entries with nine stored-data fixtures, and `CALIB-AI-01`, the
  adaptive importance sampling calibration records of ADR-0380, makes it 25
  entries with ten stored-data fixtures. ADR-0376 adds the 128
  `FX-` fixtures under `measurement_fixtures` (next section);
  CRLF-normalised digests; the producer import scan through repository
  modules and the allowed third-party list; consumer discovery for the
  `AF-NN` family; three defects in five variants, all caught, each with a
  clean control run.
- External-library fixtures: 3 (`RPARITY-01` firm; the SciPy comparators of
  AF-01 and AF-05 are optional). Statistical tags: 8, of which 6 are
  replicated (AF-13, `CALIB-SC-01`, `CALIB-SEQ-01`, `CALIB-TL-01`,
  `CALIB-MM-01`, `CALIB-AI-01`).
- An independent review found an external-library tag on AF-07 that its
  comparator does not support, wrong metadata for AF-13, AF-04 and
  `CALIB-SC-01`, and errors instead of messages for deleted files; the
  follow-up commit corrected them.
- 29 tests; Windows (3.12, 3.11) and Docker (3.12).
- Not covered here: the `FX-` measurement fixtures (registered later, ADR-0376);
  the unknown-ID check for ID families other than `AF-NN`; mutation checks for a
  dropped failed sample, swapped time units, a wrong tail and leakage;
  replicated statistical calibration for AF-02 and AF-14 (single-seed windows
  only); no `published_reference` fixture. A tolerance text check fails only
  when the last copy of the text disappears from its file.

### Repairs of five recorded defects (ADR-0365)

Status: verified (four repaired, one settled as documented). No new API.

- Covered:
  - `Beta(a, 1).sf` and `Beta(1, b).cdf` return `-expm1(s log b)` where the
    reflected branch would cancel and the tail is below 1e-3
    (`Beta(1e-20, 1).sf(0.1)` is 2.30259e-20, it was 1.1e-16); the logarithms
    and inverses follow, and `Beta(1, 1e-20).quantile` returns a value instead
    of raising;
  - the AR(1) CUSUM and EWMA functions raise `ValueError` when a node value of
    the solution of `(I - P) u = 1` is below one (the recorded call returned
    -57.73, its smallest node value was -58.66); the steady-state, limit-design,
    estimated-lag and limit-correction functions propagate it;
  - `standardized_double_double` returns `(+-inf, 0.0)` when
    `(x - mu) / sigma` overflows, and `Normal` returns the limiting
    probabilities instead of NaN;
  - the zero-reading difference between `design_information` and
    `calibration_information_gain` is documented and pinned by tests;
  - the module docstring of `numerics/linalg/krylov.py` carries the stable label.
- Evidence: 27 tests with 308 subtests; against the base source the same file
  gives 96 failed counting subtests (twelve tests fail there). Beta against
  mpmath at 50 digits on 64 points (4e-15 relative). Monitor suites unchanged:
  82 passed, 1510 subtests. Python 3.11.15: 27 tests OK (one skipped for the
  optional mpmath comparison).
- Bit identity against the base source: Beta, 28519 values, 163 differ (149
  unit-shape tails, logarithms and inverses, and 14 quantiles of
  `Beta(1, 1e-20)` that raised on the base); the standardization pair,
  `Normal` and 96 monitor calls, 20161 values, differ in 6. A sweep of 24
  default-grid monitor calls refuses 8 and leaves 16 bit-identical.
- Not covered: tails with a tiny non-unit shape (`Beta(2, 1e-20).cdf(0.9)` and
  `Beta(1e-20, 2).sf(0.1)` return 0.0 where the value is 1.40259e-20, and their
  quantiles raise); a grid that passes the new check is not certified
  converged, so the refinement sweep remains the evidence; the same wrong
  docstring text in `numerics/linalg/operators.py` and
  `numerics/linalg/covariance_operators.py`.

### Extremes, call counters and persisted accumulator state (ADR-0366)

Status: verified for the items listed as covered (experimental). One defect in
existing code repaired.

- Covered:
  - exact minimum and maximum of `RunningMoments` and per coordinate of
    `RunningCovariance`, merged by `min` and `max`, with the empty, policy and
    earlier-pickle behaviour;
  - `ModelCallCounter`: every call is counted once, as a success, a declared
    failure, an `undeclared` failure or a non-finite result, and counts add
    exactly under `merge`;
  - `to_state()` and `from_state(state)` for six accumulators: versioned JSON,
    floats as exact `float.hex` text, refusal of a state of the wrong type,
    version, shape or internal consistency with the field named in the message;
  - cancel and resume of `run_blocks` with accumulator states (serial, thread
    and spawn process pool): the merged totals equal those of an uninterrupted
    run bit for bit.
- Evidence: 28 tests with 214 subtests; Python 3.11.15: 76 tests OK over the
  new and two existing streaming test files. A bit-identity battery of the
  existing outputs against the base module gives the same digest on both
  interpreters. Four in-memory mutations are caught.
- Not covered: states of `P2Quantile` and `ReservoirSampler`; extremes of the
  weighted and log-weight accumulators; HDF5 and Parquet adapters; exact
  streaming quantiles; thread safety; a checksum or signature of a state (a
  hand-edited state that stays consistent is accepted).

### Preconditioned conjugate gradients, MINRES and the Fisher trace term (ADR-0367)

Status: verified for the items listed as covered (experimental).

- Covered:
  - preconditioned CG with the stopping test on the unpreconditioned residual,
    `verify_residual`, application counts and the preconditioner breakdown;
  - Jacobi and block-Jacobi preconditioners with their refusals and
    `setup_cost`;
  - MINRES (derived here, the published method was not read) on indefinite
    diagonal and tridiagonal systems against exact `Fraction` solutions and
    against an exact Krylov minimum-residual oracle, with the true-residual
    check, the symmetry probe and the singular cases;
  - `gaussian_fisher_trace_term` against the dense reference from exact
    rational arithmetic within 4 standard errors, exact for a diagonal `R`,
    with solve and operator counts and refusals;
  - bit identity of the default call (69 cases in the test, 600 in a one-off
    sweep).
- Evidence: 43 tests; Python 3.11.15: 43 tests OK. The golden digests of the
  existing solvers, the QoI covariance and trace and log-determinant suites
  and the contract, API reference, release evidence and oracle registry suites
  pass.
- Not covered: preconditioned MINRES; incomplete factorization and multigrid
  preconditioners; preconditioners from `CovarianceLike` objects; a shared
  Krylov space for the `p + 1` solves of a probe; a certified symmetry check.
  A singular operator with an inconsistent right-hand side has no reliable
  stopping signal in `minres`.

### Calibration of MCMC and multilevel Monte Carlo uncertainty (ADR-0368)

Status: verified (benchmark, stored results and tests; no library change).

- Covered: coverage of `estimate +/- 2 MCSE` for the posterior mean of
  `adaptive_metropolis` on a normal, a correlated bivariate normal and a gamma
  target at 200, 1000 and 5000 draws per chain (400 replicates per row);
  the spread of the estimates against the reported MCSE; ESS and split R-hat
  distributions; two negative controls; simulation-based calibration of the
  library chain on a conjugate normal model (thinned, unthinned, exact and two
  controls, 20 runs of 300 data sets each); coverage of
  `multilevel_monte_carlo` for the finest-level mean and the continuum limit on
  three fixed allocations, and the reported bias against the exact bias.
- Result of the validation run (written protocol, one recorded run of 1097 s):
  - the coverage of the 12 calibration rows is 0.927 to 0.968, and one row,
    `gamma1d-d200` (0.927), is below the nominal 0.9545 by the Wilson rule;
    the ratio of the spread of the estimates to the reported MCSE is 0.92 to
    1.05;
  - both negative controls are flagged by the coverage rule (0.000 to 0.475);
    R-hat does not detect `nc-rate-gamma` and stays at most 1.008 at 5000
    draws in both controls;
  - the pooled rank test rejects both controls and the unthinned chain and
    does not reject the thinned chain (pooled p 0.634);
  - the interval `2 SE` of `multilevel_monte_carlo` covers the finest-level
    mean in 0.948 to 0.963 of the replicates and the continuum limit in 0.000
    to 0.542; `bias_estimate` is about twice the exact bias (median ratios
    2.21, 2.15 and 2.01).
- Evidence: protocol committed before the first recorded run; the test file has
  15 tests; 123 tests passed over the test file, the oracle registry and the
  documentation, architecture, stability and release-evidence suites;
  Python 3.11.15: 44 tests OK (one skipped, the optional SciPy comparison).
  Registered as `CALIB-MM-01`.
- Not covered: quantile MCSE (`mcse_quantile`), bulk and tail ESS,
  rank-normalized R-hat; `random_walk_metropolis` coverage (only inside SBC);
  multimodal or heavy-tailed targets; more than two dimensions; Hamiltonian
  samplers; fewer than four chains; `adaptive_multilevel_monte_carlo`;
  non-smooth payoffs; a multiplicity correction across rows (15 calibration
  rows: the probability of at least one chance refutation is at most about
  0.35).

### Reverse-mode gradient through a terminal event of fixed-step RK4 (ADR-0369)

Status: verified for fixed-step RK4, one terminal event and the `"locator"`
derivative, with the stated limits (experimental).

- Covered: the closed-form falling body; the decay event against a
  complex-step derivative of an independent locator, with the third-order
  discretisation error measured on a ladder of step sizes; agreement with the
  forward routine on the same discrete object (an oscillator with a time- and
  parameter-dependent event, a parameter-dependent initial state,
  Lotka-Volterra, 16 parameters, an event in the first step, an event on a grid
  point); central differences of the same discrete objective; `dJ/dx_0`;
  checkpoint intervals bit-identical with the counts of EQ-NUM-ODE-008; user
  products and a user event gradient; the refusals; six mutation checks that
  each fail 5 to 18 of the 35 tests.
- Evidence: 35 tests; Python 3.11.15: 118 tests OK over the new file and the
  two existing ODE files. Event sensitivity and adjoint outputs of the base
  commit are byte-identical to the current ones.
- Cost, one machine, pure Python (`x' = A x`, `p = n^2`, 23 steps, median of
  3): 273 right-hand-side evaluations and 94 vector-Jacobian products at 23
  steps, for every size; the two routes agree to a relative 1e-14 or better.

  | n | p | reverse, tape (ms) | reverse, user products (ms) | forward `rk4_event_sensitivity` (ms) |
  |---|---|---|---|---|
  | 3 | 9 | 25.4 | 10.4 | 53.8 |
  | 6 | 36 | 53.5 | 21.1 | 627.3 |
  | 10 | 100 | 129.0 | 46.0 | 3856.6 |
  | 14 | 196 | 280.1 | 78.1 | 12606.2 |

  The forward time covers the event and all `p` time sensitivities; it also
  returns `dt*/dtheta`, which the reverse routine does not.
- Not covered: resets and the saltation term; several events and changes of
  event order; adaptive steps and other methods; the `"flow"` derivative;
  time-varying parameters; optimal checkpoint schedules; memory in bytes;
  larger horizons.

### Time-varying models and controls in the Kalman score (ADR-0370)

Status: verified (experimental).

- Already present and extended in place: `StateSpaceObservationModel` (score,
  information, `at`, `derivatives`, `simulate`), `kalman_filter(controls=...)`
  and `LinearGaussianStateSpace.control_matrix`. The time-invariant
  `StateSpaceParameterModel` is not touched.
- Covered: step-dependent `F`, `Q`, `H`, `R` and `B` (a sequence or a function
  of the parameter and the step), exact or central derivatives per step, known
  controls in the log-likelihood, score, information and simulation, missing
  readings at varying steps, the refusals (sequence length, shape at a named
  step, non-positive-definite or overflowing innovation covariance at a named
  step, control count, length, missing control matrix, a step-dependent
  prior), and bit identity with the base on a grid.
- Evidence: 32 tests; Python 3.11.15: 32 tests OK. Agreement with the exact
  dense stacked Gaussian in `Fraction` arithmetic below 1e-15 (scaled) with exact
  derivatives; the test tolerances are 1e-12 (exact) and 1e-9 (central).
  Related suites: 81 passed, 89 subtests; oracle registry 29 tests OK.
  `tests/frozen_state_space_observation_base.py` is a frozen copy of the base
  module, used only by the new test.
- Not covered: nonlinear filters; smoother derivatives; a step-dependent
  prior; a varying observation dimension; partially missing reading vectors;
  random or unknown controls.

### Goal-oriented sensor selection with matrix-free QoI covariance (ADR-0371)

Status: verified (experimental).

- Covered: agreement of the rank-one route and the recompute route with the
  dense route (selection and values, weighted and unweighted, candidate subsets
  in any order); exact `Fraction` values of every candidate in every round of
  the six-state case; a posteriori and a priori error bounds on 8 random
  problems (a bound smaller by 1e6 fails); greedy against exhaustive on two
  cases (greedy is not optimal); solve counts against wrappers around `A`,
  `P` and `G` (27 solves against 78 at six states, 23 against 81 at `n = 1000`);
  chunking; exact ties; a run that selects nothing; the refusals.
- Evidence: 35 tests; Python 3.11.15: 35 tests OK. Documentation, architecture,
  stability, API reference, release evidence and oracle registry suites: 110
  passed, 102 subtests.
- Not covered: costs; repeated sensors; correlated noise; a matrix-free
  exhaustive search; nonlinear forward maps beyond a wrapped Jacobian; rounding
  in the error bounds; a benchmark file.

### Manifest-checked campaign ingestion and data report (ADR-0372)

Status: verified for comma-separated text through the indication reader
(experimental); partial against the whole specification section.

- Covered: `ExperimentCampaign.ingest_manifest` with the label, the optional
  pinned digest, columns and units, size and SHA-256 of every raw file, a
  second hashed read, the declared splits and a derived-cache key; refusals
  recorded as `blocked` events with the error type only; resume that derives
  every stored field again from the manifest and the text; the data report
  (JSON and Markdown) and the `DataClaimError` of `claim="real_data"`; bit
  identity of `ingest` against the base module.
- Evidence: 60 tests with 27 subtests; Python 3.11.15: 60 tests OK. The new
  file with the existing campaign, manifest-ingestion, documentation,
  architecture, stability, API reference and release-evidence suites: 257
  passed, 1 skipped, 173 subtests.
- Not covered: other file formats, compressed files, downloads, an offline
  flag or raw cache, unit and time conversion, authenticity of the source, a
  blocked bootstrap, a leakage check between campaign roles and split parts,
  splits across manifests. The report is a record of what was done: it has no
  citation text, held-out results, residual diagnostics, uncertainty
  calibration or timing.

### One gradient-provider protocol (ADR-0373)

Status: verified (experimental) for the protocol, the four adapters, the strict
policy and the cross-check; partial against the whole derivative-provider item.

- Covered:
  - `GradientProvider` and `GradientResult`, with `EvaluatorGradientProvider`,
    `ProductGradientProvider`, `Rk4AdjointProvider` and
    `Rk4EventAdjointProvider`; every adapter returns the numbers of the route it
    wraps with `==`;
  - stored hex literals of `value_and_gradient` and `reverse_gradient` on three
    points, the exact-arithmetic gradient of a cubic, the closed form of the RK4
    decay adjoint and of the falling-body event gradient;
  - counts (1 and 0, 1 and 1, 7, and 6 then 5 for an `auto` fallback);
  - the strict policy: an explicit finite-difference option refused at
    construction, a fallback refused before any difference work, per request;
    `ExactOnlyProvider`; a user `vjp_y`, `vjp_theta` or `event_gradient`
    reported as not exact;
  - `compare_gradients`, including NaN and infinite entries, found a wrong
    coordinate (relative difference `0.01/1.01`).
- Evidence: 36 tests; Python 3.11.15: 36 tests OK. The contract, architecture,
  stability, API reference and release-evidence suites: 81 passed, 105
  subtests. An independent review corrected the handling of non-finite entries,
  the refusal after a fallback at a non-finite value, the exactness of the
  adjoint adapters with a user derivative, and the wording of the work counts.
- Not covered: a separate account of value work and gradient work, a work
  account that is comparable across routes, second derivatives (the
  Hessian-vector product keeps its `DerivativeProduct`), vector-valued
  functions, the `implicit_derivatives` adjoints, JAX and complex-step routes
  (none exists), an error estimate for finite differences, and accepting a
  provider as the gradient source of HMC, NUTS, ADVI, MAP or design (they still
  take the `GradientEvaluator` options). An analytic gradient is the caller's
  claim and `exact_only` accepts it.

### Block timeouts that stop a stuck process worker (ADR-0374)

Status: verified (process-mode timeout; thread and serial runs deliberately
refuse it).

- Covered: `run_blocks(timeout=)`, `BlockTimeout` and the outcome `"timeout"`;
  argument refusals; refusal in thread and serial mode before any block starts;
  bit identity without a timeout and with a timeout that never fires (pinned
  block digests and manifest SHA-256); a stuck block fails with a timeout
  record; retry then success with the total of a clean run and byte-identical
  manifests, also with two simultaneous timeouts; retries exhausted; `retry_on`
  that excludes the timeout; resume; cancellation in timed mode; an ordinary
  exception, a transient `OSError`, a dead worker (attributed to its block), a
  `SystemExit`, an unpicklable result and a worker that cannot import the task;
  130 handles waited on in chunks and 32 workers (at most 63 handles in one
  wait); no child process left afterwards.
- Evidence: 27 tests, 13 subtests; Python 3.11.15: 27 tests OK; Linux
  (`python:3.12-slim`): 27 tests OK, and 96 tests OK (1 skipped) with the two
  older parallel test files, which pass unchanged (69 passed, 84 subtests). The
  contract, architecture, stability, API reference and release-evidence
  suites: 81 passed, 104 subtests.
- Not covered: cluster templates and remote schedulers; a timeout in thread and
  serial mode (refused); a limit on worker start-up; a timeout for the whole
  run; memory limits; killing descendants of a worker. The timeout is a
  minimum, not a precise limit.

### The dithered quantizer in the far tails (ADR-0375)

Status: verified for the regime of the box integrals (a nearer corner at least
ten standard deviations out, or a narrow box at any distance, for the score and
the log mass); partial for wide boxes nearer than ten standard deviations, which
keep the closed form.

- Covered: mass, log mass, both slopes, the score, the bin law and the
  information against 538 records at 40 digits and 6 information rows, out to
  `1e100` standard deviations; the largest representable distances; boxes of
  standardized size `1e-170`; continuity at four standard deviations and
  monotonicity of the log likelihood across it; the jump at seven edges of the
  regime, measured by bisection (at most `9e-13` in the log mass); bit identity
  outside the regime against a frozen copy of the closed form and stored base
  values. On the base source the two defect tests fail (`ValueError` "zero
  probability"; relative error `2.94e-11`).
- Evidence: 32 tests, 15 subtests; Python 3.11.15: 32 tests OK; Linux
  (`python:3.12-slim`, with the oracle registry test): 61 tests OK. The
  contract, architecture, stability, API reference, release-evidence and
  oracle registry suites: 142 passed, 132 subtests. Registered as
  `TAIL-DITHER-01`.
- Not covered: a wide box nearer than ten standard deviations keeps the
  closed-form loss (up to `9.3e-13`); the bin law keeps its cut at nine standard
  deviations plus the box; beyond 35 standard deviations the mass carries the
  error of the exponential of the log mass (`1.4e-13` worst); for `alpha` below
  one the slope in `sigma` loses about `eps` over the net value; no end codes
  exist for this quantizer.

### The measurement fixtures in the oracle registry (ADR-0376)

Status: partial (verified for what is registered; tooling only, no library
change).

- Covered: 128 `FX-` fixtures, all with a consumer (65 published examples, 52
  closed forms, 5 cross-route checks, 4 secondary examples, 2 conventions);
  reference kinds, tolerances as written in the tests (pooled per test), value
  links over 304 consumer records (195 `literal_match`, 49 `no_literal_match`,
  37 `stored_file`, 23 `file_level_only`), unregistered hyphenated `FX-`
  identifiers, producer imports, external files, digest and reason; three
  fixture-level mutations (a doubled Welch-Satterthwaite degrees of freedom, a
  Type A uncertainty without the square root, a swapped weighted-kappa scheme),
  each caught with a clean control run.
- Evidence: `python tools/generate_oracle_registry.py --write`, then without
  `--write`: exit 0; `test_oracle_registry`: 59 tests OK on Python 3.12 and
  3.11.15; the contract, architecture, stability and release-evidence suites:
  79 passed, 104 subtests.
- Not covered: whether a value link is a real comparison; the catalogue class
  against the cited source; source locations in the cited documents (43 of the
  65 published fixtures cite a location that the reference entry does not
  name); mutations for the secondary-example and convention kinds;
  `test_fx_NN_*` tests without the hyphenated identifier in their text; the
  printed-value discrepancy flag (29 fixtures) is recorded, not checked against
  what the tests assert.

### Deflated Hutchinson trace estimator (ADR-0377)

Status: verified (experimental): the estimator, its identity, unbiasedness,
variance estimate, refusals and accounting.

- Covered: exactness (basis mode, `k = n`, a rank-3 matrix with `k = 4`)
  against `Fraction` traces; accounting of the split and of the counted
  applications for six budgets; seed determinism; unbiasedness over 150 seeds
  for three spectra and a nonsymmetric matrix, with wrong estimators (mean
  divided by `p - 1`, no projection, exact part counted twice, probes drawn from
  the sketch stream) failing the same rule; the variance formula at rank 0 and
  the calibration of the reported variance; the variance ratios against
  `hutchinson_trace` at `n = 40` and 30 applications (over 200 seeds, 578, 66
  and 0.036 for the three spectra; the tests assert above 10, above 10 and below
  0.5); the refusals.
- Evidence: 15 tests; Python 3.11.15: 15 tests OK (about 24 s on Python 3.12).
  The contract, architecture, stability, API reference, release-evidence, math
  reference, oracle registry and trace tests: 133 passed, 7833 subtests.
- Not covered: adaptive or tuned budget splits and the guarantees of the
  published algorithm (only its arXiv abstract page was read); a deflated
  log-determinant; Gaussian probes; `A'` products; the Fisher trace term of
  ADR-0367 and the other trace consumers, which still call `hutchinson_trace`
  or their own solves; operators beyond dense `n = 40` in the tests; a
  benchmark protocol file. A matrix of the form `c I + (decaying part)` is a bad
  case: the deflated variance is 3.45 against 0.196 without the shift.

### A reset at an event, forward and reverse (ADR-0378)

Status: verified (experimental) for one reset at the located event of the
fixed-step RK4 flow, forward and reverse, with automatic derivatives and a
terminal cost.

- Covered: the exact bouncing ball (a quadratic flow, so the discrete object is
  the exact one) against a complex-step derivative of the closed form and the
  hand-written saltation expression, including the dependence of the post-reset
  step on the event time; a forced pendulum with a reset that depends on `t` and
  `theta`, against a complex-step derivative of an independent implementation of
  the whole discrete object and against central differences; forward against
  reverse; checkpoint intervals 2, 3, 7, 40 and 500 bit-identical; counts that do
  not change with the parameter count; the ball with linear drag against the
  exact flow (objective error fourth order, gradient error third order, measured
  on one parameter set); the refusals with their reasons (second event, event at
  the final time, no event, a search cut by `max_steps`, immediate re-crossing)
  and errors from user functions that propagate unchanged; the adapter to the
  gradient-provider protocol.
- Evidence: 40 tests in the new test file; with the event, event-adjoint, ODE
  adjoint and provider tests, 194 tests OK on Python 3.12 and 3.11.15; the
  contract, architecture, stability and reference tests passed. Ten mutants of
  the new module, each caught by 1 to 7 tests. Hexadecimal dumps of the existing
  routes before and after the change are byte-identical, and five digests are
  stored in the test.
- Not covered: several resets, a different right-hand side after the reset, a
  state dimension that changes, a running cost or an event-time cost after the
  reset, user Jacobians and event gradients for the reset route, adaptive steps,
  other methods, the derivative of the exact hybrid flow, a derivative at a
  parameter where the event step or the step count changes.

### Exact score of the extended Kalman filter objective (ADR-0379)

Status: verified (experimental): the score of the EKF objective, its agreement
with independent routes, the linear special case and the refusals. The items
under "not covered" are not.

- Already present: the exact score of the linear Kalman likelihood, the dual
  derivatives of model objects and the EKF value. No derivative of the EKF
  objective existed. The new module reuses the dual numbers of
  `numerics/autodiff.py`.
- Covered: the score on two nonlinear models against central differences of
  `extended_kalman_filter` (test bound 1e-9; measured relative differences
  1.8e-12 and 2.8e-12, and 1.1e-11 with a zero parameter); a two-state
  polynomial model against exact rational arithmetic (test bounds 1e-10 and
  1e-12); a linear model with seven parameters against
  `StateSpaceObservationModel.score` (test bounds 1e-10 and 1e-12); per-step
  terms that sum to the totals; missing readings; constant covariances; the
  refusals.
- Evidence: 14 tests OK on Python 3.12.1 and 3.11.15; the contract,
  architecture, stability, API reference and math reference tests passed.
- Not covered: an expected information of the EKF objective (not offered), the
  unscented, iterated and ensemble filters, smoothers, controls and
  step-dependent objects, central-difference Jacobians, reverse mode, a timing
  of the cost, the bias of the quasi-likelihood estimate.

### Calibration of adaptive importance sampling uncertainty (ADR-0380)

Status: verified (a benchmark, stored results and tests; no library change).

- Covered: coverage of `estimate +/- 2 SE`, the ratio of the reported standard
  error to the spread, bias, effective-size splits and flags for
  `cross_entropy_importance_sampling`, `improved_cross_entropy` and
  `sequential_importance_sampling` on two-dimensional problems with closed-form
  failure probabilities (29 units of 400 replicates, `P_f` from 2.3e-2 to
  2.9e-7), with four negative controls and a power computation for the rule.
- Result of the validation run (protocol committed before any recorded run; one
  development run and one validation run, the validation run not repeated):
  - default cross-entropy and improved cross-entropy on the linear tails:
    no shortfall detected (coverage 0.93 to 0.97); `ce-n200-b3` (373 of 400) is
    refuted at the boundary, and pooled after the fact with two other seed sets
    it gives 560 of 600;
  - the improved method on the corner problem has coverage 0.9075, a standard
    error that is right and an estimate 7.1 percent high;
  - `sequential_importance_sampling` undercovers (0.930, 0.928, 0.870, 0.8125 on
    the linear tails) and returns no flag;
  - three of four negative controls are flagged by the coverage rule, one
    marginally; the fixed proposal with weights of infinite variance is not
    detected at 2000 draws, and the power of the rule against it was not
    measured.
- Evidence: 157 tests passed (136 subtests) over the new test file, the oracle
  registry, the contract, architecture, stability and release-evidence suites;
  Python 3.11.15: 78 tests OK for the new test file and the oracle registry.
  Registered as `CALIB-AI-01`. `python tools/generate_oracle_registry.py
  --write` and then the check without the flag: exit 0.
- Not covered: `line_sampling`, `subset_simulation`, design-point mixtures, the
  two-phase estimator, dimensions above 2, `P_f` near 1e-9, other intervals,
  peak memory, other platforms. Absence of undercoverage in 400 replicates is
  not a proof of a valid interval.

### Tab-separated and JSON Lines data under the dataset manifest (ADR-0381)

Status: verified (experimental) for the stated scope: tab-separated and JSON
Lines text under the manifest, the reader and the campaign route. Binary formats
are open.

- Already present: `load_jsonl_limited` (no columns, types or manifest),
  `read_dataset_csv` (any one-character delimiter, so a tab worked without a
  name, test or manifest declaration), `IngestTable` and
  `derived_cache_key(parse_format=...)`.
- Covered: the three formats give one table (equal table digests, different file
  hashes and cache keys); the declared format is enforced; type, unit, hash,
  malformed-line, repeated-key, absent-key and undeclared-key refusals with line
  numbers; the byte order mark; resource limits with line numbers; the campaign
  route (ingest, resume, forged format, edited text, refusals); the comma route
  against stored literals made at the base commit.
- Evidence: 63 tests in the new file; with the contract, architecture,
  stability, API reference, math reference, measurement-protocol and the two
  existing dataset and campaign test files, 235 passed, 1 skipped, 7893
  subtests; Python 3.11.15: 173 tests OK (1 skipped, symbolic links).
- Not covered: Parquet, HDF5, NetCDF and other binary formats, compressed files,
  downloads, a units row or units line and a decimal comma in a campaign, a JSON
  document that is one array of rows, nested JSON values, IANA-style tab text
  without quoting, byte-level equality of a table across formats.

### Offline software bill of materials in the release evidence (ADR-0382)

Status: verified for the generator, the stored record with its sync check, the
manifest key and the CI step read by structure. Q24 stays partial.

- Already present: the release evidence manifest (ADR-0361), the signature
  snapshot check and the CI `package` job. No SBOM, CycloneDX schema or
  dependency record existed.
- Covered: the SBOM generator and `docs/sbom.cdx.json` with its sync check;
  hashes against `hashlib`; the dependency list against `tomllib`; the manifest
  key; the CI step by structure (the workflow was read, no CI run was made).
- Evidence: `tests/test_sbom.py` has 37 tests; with the release evidence,
  contract, architecture, stability and oracle registry tests, 176 passed, 159
  subtests (Python 3.12) and 176 tests OK under Python 3.11.15;
  `python tools/generate_sbom.py --check`: exit 0.
- Not covered: vulnerability scanning, lock files, signing, provenance,
  validation against the full CycloneDX schema (characters 0 to 200000 of the
  262666 of the 1.6 schema file were read), reproducible builds of the wheel
  and the sdist themselves, other platforms.

## Findings in existing code

| Finding | Status |
|---|---|
| `measurement.design.search_calibration_allocation` enumerated `floor(budget / cost)` while its cost test allows a relative slack of 1e-12, so budget 0.3 with costs 0.1 lost the best allocation | fixed (ADR-0347), regression tests |
| `numerics.linalg.cholesky`, `solve_spd`, `log_det_spd` and the dense backends read only the lower triangle of an asymmetric matrix without an error | opt-in `symmetry_tolerance` added (ADR-0348); the default and `log_det_spd` are unchanged |
| `numerics.linalg.lu_solve` refuses a well-conditioned scaled system (`((1e-20,),)`) because its pivot threshold has an absolute floor | fixed (ADR-0348); the callers that solve probability systems keep the floor, because the scale-free rule gave absorption probabilities above 1 and negative run lengths there |
| `measurement.design.design_information` refuses zero readings while `calibration_information_gain` accepts them | documented, not a defect (ADR-0365); both behaviours are pinned by tests, and the two agree for `n >= 1` |
| The small-object collision probability is about 0.25 percent above the exact value in AF-11, and its reported error estimate equals that excess | recorded, not a defect of the documented approximation |
| The Gaussian-process golden test in `tests/test_hot_path_equivalence.py` is pinned to the Windows C runtime of the recording interpreter; it skips on Linux and fails on Windows under the uv build of Python 3.11.15 at `724d313f` | open; GitHub CI (Linux) is unaffected |
| `log_cdf` and `log_sf` return `-inf`, or lose most digits in the subnormal band, where the probability underflows but its logarithm is an ordinary double (103 records in nine families, the same defect in seven more) | fixed (ADR-0352) except the limits listed under ADR-0352 above |
| Markov absorption on a chain whose escape is spread over many transient states (100 states, each left with probability 1.6e-16) is accepted and returns 1.441 | documented (ADR-0348); the pivot floor does not detect it; unchanged from earlier versions |
| `cusum_arl_ar1(0.5, 12.0, phi=0.3, n_states=2, n_z=2, quad=8)` returns a negative run length (-57.73) on a coarse grid it accepts | fixed (ADR-0365): `ValueError` when a node value of the solution is below one; a grid that passes is not certified converged |
| `Beta(a, 1).sf` with a shape below about 1e-8 loses digits by cancellation; at `a = 1e-20` it returns 0 or about 1e-16 where the exact value is near 1e-20 (`Beta(1e-20, 1).sf(0.1)` gives 1.1e-16, exact 2.3e-20) | fixed (ADR-0365) for a unit shape and a tail below 1e-3; tiny non-unit shapes are not repaired (next rows) |
| `Exponential.isf(1.0)` and `Rayleigh.isf(1.0)` returned `-0.0` | fixed (ADR-0352) |
| The documentation checker skipped quoted `inf` and `-inf` values, so three stale `-inf` claims in the engineering guide passed | fixed; the values are now compared |
| `tools/generate_api_reference.py` gave the names of an experimental module without `__all__` the label of its package, so 15 names such as `AdjointGradient` and `LogWeightAccumulator` lacked the experimental marker | fixed (ADR-0361) |
| `measurement.design.quantized_score` raises `ValueError` ("zero probability") for an undithered bin beyond about 38 standard deviations, whose log mass is an ordinary double | fixed (ADR-0357) |
| `Quantizer.log_likelihood` and `code_probabilities` are off by up to 9.8e-12 beyond 25 standard deviations, up to 7.8e-10 in bins across that edge, and up to 3e-6 for steps of 1e-12 sigma | fixed (ADR-0357); the old values are kept bit for bit elsewhere |
| The non-subtractive dithered quantizer loses five digits from 15 standard deviations on and raises beyond 38 | repaired in the regime of ADR-0375 (a corner at least ten standard deviations out, or a narrow box); the review measured about two and a half digits lost at 15 standard deviations and five from about 20, not from 15; a wide bin between four and ten standard deviations keeps a closed-form error up to 9.3e-13, and the bin law keeps its nine-sigma cut |
| `standardized_double_double` returns NaN when `(x - mu) / sigma` overflows | fixed (ADR-0365); the workaround inside the log-bin-mass kernel (ADR-0357) stays |
| `core.run_blocks` resumed from a manifest that lists the same block id twice; the last entry won without a word | fixed (ADR-0359); `CheckpointError` names the ids |
| `StateSpaceObservationModel` raised an internal `zip` error for a derivative function that returns the wrong shape | fixed (ADR-0356); the error names the object and the parameter |
| `Beta(1, 1e-20).quantile` raised `ValueError: math domain error`, because the start value used `log1p(-center)` with `center` rounded to 1.0 | fixed (ADR-0365); it returns a value, and a pair with a tiny shape and no unit shape still raises, with a message that names the cause |
| `Beta(2, 1e-20).cdf(0.9)` and `Beta(1e-20, 2).sf(0.1)` return 0.0 where the value is 1.40259e-20, and their quantiles raise (a tiny non-unit shape) | open; recorded in ADR-0365, no closed form exists there |
| Default-grid AR(1) monitor calls returned unconverged or negative values: `ewma_arl_ar1(0.2, 3.0, phi=0.9)` gave 44.757 (a finer grid gives 33.088) and `cusum_arl_ar1(0.5, 12.0, phi=0.0)` gave -191164 | fixed (ADR-0365): these calls now raise; of 24 default-grid calls 8 are refused and 16 are bit-identical |
| A CUSUM run length that passes the new check is not certified: with `h = 12`, `phi = 0.3`, `n_z = 6` and `quad = 12`, 5 statistic nodes give 321.6 and 14 give 8602.4, against 9577.8, 9047.7 and 9257.8 for 20, 26 and 40 | documented (ADR-0365); the refinement sweep remains the evidence |
| `log_gaussian_density` returned `(nan, nan, nan)` at 1e300 for a scale of 1e-300 | fixed (ADR-0365) with `standardized_double_double`; it returns `(-inf, inf, inf)` there |
| `RunningCovariance.correlation` raised `ZeroDivisionError` when both variances were so small that their product underflowed (three points at the 1e-160 scale), and returned 0 when it overflowed | fixed (ADR-0366); the roots are multiplied where the product is not a normal positive double, and other results are bit-identical |
| The `bias_estimate` of `multilevel_monte_carlo` is about twice the exact bias on Euler paths of geometric Brownian motion (median ratio 2.21, 2.15 and 2.01 on three allocations; 10th to 90th percentile 1.08 to 5.20 at the smallest) | observation, not changed (ADR-0368): the weak rate fitted to the first levels is 0.50 to 0.69 against the asymptotic 1, so the extrapolation is biased upward; one replicate of 400 has an undefined estimate (rate -0.0077) |
| `ExperimentCampaign.ingest_manifest` refuses a file with a byte order mark that `read_dataset_csv` accepts, because the unchanged indication reader does not accept it | documented (ADR-0372); not a defect of the existing code, a consequence of replaying the stored text |
| `numerics.linalg.conjugate_gradient` declared convergence from the recursive residual alone, so for `diag((i + 1)^5)`, `i < 40`, tolerance `1e-13` it reported `"residual_tolerance"` with a true relative residual of `1.3e-13` | opt-in `verify_residual` added (ADR-0363); the default is unchanged |
| The module docstring of `numerics/linalg/krylov.py` says "Experimental (added in 0.28)" while its names carry the stable label | fixed (ADR-0365); `numerics/linalg/operators.py` and `numerics/linalg/covariance_operators.py` carry the same wrong text and are not changed |
| The producer import scan of the oracle registry counted `__import__("scipy")` as a possible `uncertis` import | fixed (ADR-0376); a dynamic import with a literal name is read as an import of that module |
| For 43 of the 65 published `FX-` fixtures the entry of the cited source in `docs/references.md` does not name the location the fixture cites (FX-03-GUM-H1 cites REF-JCGM-100-2008, H.1) | recorded (ADR-0376) as `location_named_in_reference_entry: false`; the reference entries are not changed |
| 29 `FX-` fixtures carry a printed-value discrepancy flag, and a literal match for one of them can be a printed value (FX-06-NIST-NESTED matches the printed 0.0658 in a test that asserts the computed value differs from it) | recorded, not checked (ADR-0376) |
| `measurement.load_jsonl_limited` split lines with `str.splitlines`, which also ends a line at U+0085, U+2028 and U+2029, so a valid JSON Lines line holding one of them in a string was refused as an unterminated string | fixed (ADR-0381); lines end at a line feed, a carriage return, a vertical tab, a form feed and U+001C to U+001E, and every input the base accepted parses to the same values |
| `campaign_data_report(...)["report_sha256"]` changes for every campaign, comma campaigns included, because the not-covered text names the new formats | recorded (ADR-0381): a pinned report digest must be re-pinned; the ingest event, the dataset record and the campaign record are unchanged |
| A comma file over the default resource limits that is ingested under raised limits cannot be applied or resumed | open; left as it was to keep the comma route bit-identical (ADR-0381); a tab-separated or JSON Lines file is read once more under the default limits and refused before anything is committed |
| `sequential_importance_sampling` reports a standard error that understates the scatter (mean ratio to the empirical standard deviation 0.91, 0.94, 0.84 and 0.76 from `P_f` 2.3e-2 to 2.9e-7; coverage of `estimate +/- 2 SE` 0.930, 0.928, 0.870 and 0.8125) and returns no effective size or flag | observation, not changed (ADR-0380); the docstring said so qualitatively, the figures are now measured |
| `improved_cross_entropy` on the corner-shaped failure region is 7.1 percent high (14.7 standard errors of the mean) with a standard error that is right; its docstring quantifies the bias of the stopping rule only for a linear state | observation, not changed (ADR-0380) |
