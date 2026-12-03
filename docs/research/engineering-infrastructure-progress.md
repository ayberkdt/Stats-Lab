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
- All new APIs are experimental. `foundations.MODULE_STABILITY` labels the new
  modules inside older packages.

A skip is recorded as absence of evidence, not as a pass.

## Baseline (G0)

| Item | Result | Source |
|---|---|---|
| Lint, types | `ruff check .`: all checks passed; `mypy`: no issues in 867 source files | baseline commands |
| Core benchmarks, quick | 23 problems, 348 runs, 20 failed (all declared expected failures on the four-branch problems), 0 unexpected, 18 skipped | `benchmarks/run.py --quick` |
| Measurement benchmarks, quick | 84 cases, 0 failed to run, 1 not run, 0 over the wall-time ceiling | `benchmarks/run.py --suite measurement --quick` |
| Test suite, Windows, Python 3.12.1 | 12,434 passed, 86 skipped (83 slow tier, 2 `PROBSTAT_DCC_SAMPLE` not set, 1 Matplotlib-absent test), 0 failed | 4 pytest shards |
| Test suite, Linux, Python 3.12 (Docker) | 12,520 run, 95 skipped, 0 failed | 4 unittest shards |
| GitHub CI at `724d313f` | test (3.11), test (3.12), test (3.13) and package jobs succeeded | GitHub Actions |
| Dense backend timing | NumPy over pure Python: SPD factor + solve + logdet 4.3x (n=100), 19.5x (200), 52.7x (400); GP likelihood + gradient 2.2x, 3.9x, 7.7x | `tools/time_dense_backend.py` |

## Work queue

| Queue item | Status | Evidence or open part |
|---|---|---|
| Q00 baseline audit | verified | the baseline section above |
| Q01 oracle registry and fixture harness | partial | 10 fixtures through existing APIs (ADR-0342) and 5 through new APIs. There is no registry beyond the test modules. |
| Q02 dense factor reuse and batch likelihood | proposed | — |
| Q03 structured covariance source graph | partial | The source-graph factor is built without the dense design matrix, and `LinearSourceModel` never forms the dense covariance (memory guard tested). The sparse and matrix-free solvers of the specification are open. |
| Q04 derivative products and strict policy | partial | AF-04 is verified (ADR-0343). There is no unified gradient-provider protocol. |
| Q05 linear source posterior and design | partial | AF-02, AF-03, AF-05 and AF-10 are verified on the structured route (ADR-0347). There is no recorded campaign report with provenance. |
| Q06 streaming moments and weights | partial | AF-06 and AF-12 are verified (ADR-0342, ADR-0346). The chunked-reader tests of the specification are open. |
| Q07 indexed seeds and deterministic executor | proposed | — |
| Q08 JAX CPU adapter | blocked | JAX is not installed in the baseline environment. |
| Q09 implicit solve and ODE adjoint | partial | AF-07 and AF-08 are verified (ADR-0344, ADR-0345). The ODE sensitivity is forward (tangent) only; there is no reverse sweep or checkpointing. |
| Q10 dynamic likelihood and quantization derivatives | proposed | — |
| Q11 matrix-free posterior and goal design | proposed | — |
| Q12 external SciPy, R, GTC, OpenTURNS parity | proposed | — |
| Q13 CUQIpy, PyDynamic, CARA parity | blocked | none of these packages is installed |
| Q14 stochastic calibration harness | proposed | — |
| Q15–Q18 real-data manifests and slices | deferred | each data set needs a download and a provenance record |
| Q19–Q23 research tracks R1 to R4 | deferred | the prior-art gate needs literature reading first |
| Q24 cross-platform release evidence | proposed | — |

## Verified packages

### Acceptance-fixture harness (ADR-0342)

Status: verified for the ten fixtures covered through existing APIs: AF-01,
AF-02, AF-03, AF-05 (dense route), AF-06, AF-09, AF-10, AF-11, AF-14 and
AF-15 (PyDynamic parity not run).

- `tests/test_engineering_acceptance_fixtures.py`: 74 tests on Windows
  (Python 3.12, pytest). Under Docker `python:3.11-slim` and
  `python:3.12-slim` with unittest: 74 run, OK, 2 skipped (NumPy backend,
  SciPy comparator).
- The producer imports nothing from `probstat`, NumPy or SciPy; a meta-test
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

## Findings in existing code

| Finding | Status |
|---|---|
| `design.search_calibration_allocation` enumerated `floor(budget / cost)` while its cost test allows a relative slack of 1e-12, so budget 0.3 with costs 0.1 lost the best allocation | fixed (ADR-0347), regression tests |
| `linalg.cholesky`, `solve_spd`, `log_det_spd` and the dense backends read only the lower triangle of an asymmetric matrix without an error | documented; open |
| `linalg.lu_solve` refuses a well-conditioned scaled system (`((1e-20,),)`) because its pivot threshold has an absolute floor | open |
| `design.design_information` refuses zero readings while `calibration_information_gain` accepts them | open |
| The small-object collision probability is about 0.25 percent above the exact value in AF-11, and its reported error estimate equals that excess | recorded, not a defect of the documented approximation |
| The Gaussian-process golden test in `tests/test_hot_path_equivalence.py` is pinned to the Windows C runtime of the recording interpreter; it skips on Linux and fails on Windows under the uv build of Python 3.11.15 at `724d313f` | open; GitHub CI (Linux) is unaffected |
