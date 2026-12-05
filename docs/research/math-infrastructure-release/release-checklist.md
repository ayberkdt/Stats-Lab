# Staged release checklist

A release is proposed, never published, from this checklist. Each gate lists the lines to check; every
checkable line names what backs it: a test file, a command or a file, written as `test: <path>`,
`command: <command>` or `file: <path>`. A `<name>` inside a command is a placeholder for a path the
person running the check chooses. `tests/test_campaign_report.py` fails when a listed file or test is
missing, when a command names a script or file that is missing, and when a checkable line names nothing.
`tests/test_release_evidence_m5.py` runs the cheap commands and the file and test-target checks in the
default run, and runs the expensive ones (lint, types, the benchmark quick run, the evidence manifest, the
wheel and sdist build, `twine check`, the install into a clean environment and both smoke scripts) only with
`UNCERTIS_SLOW=1`; the whole-suite command G0-2 is never run from inside the suite. The person who signs a
gate runs the commands and records the outcome in the handoff report (`handoff-report-template.md`) in the
Result column, with the exit status.

Commands run at the repository root. With the package not installed in the interpreter, set `PYTHONPATH=src`
(the commands that import `uncertis`, such as G5-1, fail with `ModuleNotFoundError` without it). `<out>` is a
new empty directory outside the repository; `build` and `twine` come from the package index and need
network access, unless `setuptools>=77` and `wheel` are installed and the build runs with `--no-isolation`.
G4-4 writes its results and its report to the paths given after `--json` and `--report`, so no tracked file
changes; without those two options the run rewrites `benchmarks/results/quick.json` and `docs/benchmarks.md`.

A gate is passed only when every line in it has a recorded result. Local results do not by themselves
show release readiness: the continuous-integration run of the same commit is a separate line of
evidence (G0-2 and G5-7 to G5-9 are run there). New programming interfaces stay experimental until the
project's promotion criteria are met; a release does not change a label.

## Lines

| Gate | Line | Check | Backed by | Result |
|---|---|---|---|---|
| G0 baseline | G0-1 | Commit, environment and changed files are captured in a release evidence manifest | `command: python tools/release_evidence.py --out-dir <out>`; `test: tests/test_release_evidence.py` | |
| G0 baseline | G0-2 | Existing tests run with their failures listed, not hidden | `command: python tools/ci_test_report.py` | |
| G0 baseline | G0-3 | The engineering baseline record exists | `file: docs/research/engineering-baseline.json` | |
| G1 mathematical kernels | G1-1 | Every fixture MI-01 to MI-58 has a status, an oracle and a test in the ledger | `file: docs/research/math-infrastructure-progress.md`; `test: tests/test_math_infra_contracts.py` | |
| G1 mathematical kernels | G1-2 | Oracle values come from an independent route and are registered | `test: tests/test_oracle_registry.py`; `file: tests/math_infra_oracles.py` | |
| G1 mathematical kernels | G1-3 | The sparse interior-point tests run under a no-dense guard on `materialize` (a dense matrix built through `matvec` or `to_dense` is not seen) | `file: tests/linalg_helpers.py`; `test: tests/test_interior_point_sparse.py` | |
| G1 mathematical kernels | G1-4 | Lint is clean | `command: python -m ruff check .` | |
| G1 mathematical kernels | G1-5 | Types are clean | `command: python -m mypy src/uncertis` | |
| G1 mathematical kernels | G1-6 | Layering of the packages holds | `test: tests/test_architecture.py` | |
| G2 solver | G2-1 | Constrained solvers recompute stationarity and feasibility at the returned point | `test: tests/test_interior_point.py`; `test: tests/test_qp_active_set.py`; `test: tests/test_kkt_equality_qp.py` | |
| G2 solver | G2-2 | Sparse and matrix-free routes agree with the dense twin | `test: tests/test_interior_point_sparse.py` | |
| G2 solver | G2-3 | Krylov breakdown and stagnation are reported under their own status | `test: tests/test_linalg_gmres.py`; `test: tests/test_minres_qlp.py`; `test: tests/test_linalg_minres_preconditioned.py` | |
| G2 solver | G2-4 | The status vocabulary is closed and an unknown status is never a success | `test: tests/test_solver_status.py` | |
| G3 differentiability | G3-1 | Tangent and adjoint residuals are recomputed, and a Taylor or re-solve check agrees | `test: tests/test_implicit_derivatives.py`; `test: tests/test_reduced_functional.py` | |
| G3 differentiability | G3-2 | Solution-derivative certificates refuse a degenerate active set | `test: tests/test_solution_derivatives.py`; `test: tests/test_nlp_solution_adapter.py` | |
| G3 differentiability | G3-3 | Gradient providers declare their capabilities and sources | `test: tests/test_gradient_provider.py` | |
| G4 engineering integration | G4-1 | The four integrated cases run on their fast tier | `test: tests/test_case_b1_inverse_diffusion.py`; `test: tests/test_case_b2_elastic_bar.py`; `test: tests/test_case_b3_dynamic_calibration.py`; `test: tests/test_case_b4_budgeted_design.py` | |
| G4 engineering integration | G4-2 | Each stored result converts to a valid campaign report | `test: tests/test_campaign_report.py`; `file: benchmarks/results/case_b1_inverse_diffusion.json`; `file: benchmarks/results/case_b2_elastic_bar.json`; `file: benchmarks/results/case_b3_dynamic_calibration.json`; `file: benchmarks/results/case_b4_budgeted_design.json` | |
| G4 engineering integration | G4-3 | A statistical target is preregistered and the report is refused without it | `test: tests/test_campaign_report.py` | |
| G4 engineering integration | G4-4 | The quick benchmark suite runs | `command: python benchmarks/run.py --quick --json <out>/quick.json --report <out>/benchmarks.md` | |
| G5 packaging | G5-1 | The public API snapshot matches the code | `command: python tools/generate_api_signatures.py --check`; `test: tests/test_api_reference.py` | |
| G5 packaging | G5-2 | The stability label of the campaign report module is registered (other new modules are not checked by any test) | `test: tests/test_campaign_report.py`; `test: tests/test_stability.py` | |
| G5 packaging | G5-3 | Every cited equation and reference key resolves | `test: tests/test_documentation_contract.py` | |
| G5 packaging | G5-4 | Integration contracts resolve | `test: tests/test_campaign_report.py` | |
| G5 packaging | G5-5 | The software bill of materials matches the tree | `command: python tools/generate_sbom.py --check`; `file: docs/sbom.cdx.json` | |
| G5 packaging | G5-6 | Dependency licences and notices are present | `file: LICENSE`; `file: LICENSES` | |
| G5 packaging | G5-7 | A wheel and an sdist build | `command: python -m build --outdir <out> .` | |
| G5 packaging | G5-8 | Distribution metadata passes | `command: python -m twine check --strict <out>/*` | |
| G5 packaging | G5-9 | The wheel installed in a clean environment passes the smoke tests (installation, every module imports, one call in each domain) | `command: python -I tools/smoke_test_wheel.py`; `command: python -I tools/smoke_test_domains.py` | |
| G5 packaging | G5-10 | The wheel holds the packages, the typing marker and the licences, and no test, documentation or tooling file; the sdist holds no tooling directory | `test: tests/test_release_evidence_m5.py` | |

## Declarations (not checkable lines)

These are statements the person signing the release makes; no test can hold them.

- The environments used are named, and results are labelled by environment. Where only the dependency-free
  environment was available, the report says so and does not claim a result for an accelerated one.
- Optional tools are installed only where the environment policy allows it; none becomes required.
- The reference implementation and explicit backend selection are preserved.
- Known failures that were present before the change are listed with their identifiers, not counted as passes.
- Documentation, examples and the architecture test were run for the commit under review.
