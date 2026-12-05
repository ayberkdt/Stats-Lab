# Handoff report: mathematical infrastructure programme

Measured at commit `25052f56`; valid for that commit only. This report is the record of one run: every count
and result below was read at that commit plus the release-evidence package (ADR-0463), not recomputed since. The
alias package `probstat` and `uncertis._moved` were removed after this run (ADR-0464); the counts of modules and
wheel members that include them are marked where they occur. The fifth wave
(packages m43 to m51) was built at the same time on separate branches and is not part of this state; the
rows it changes are open here. Every number below comes from a command named in section 5. Results are
labelled by environment: Windows 11 (AMD64), CPython 3.12.1 unless another version is named, and
CPython 3.11.15 for the Python 3.11 runs. No Linux run was made for this report: the Linux result of the
same commit is the continuous run (`.github/workflows/ci.yml`).

## Refresh

To record a later commit, run the commands of section 5 again at that commit and replace section 1 (commits),
the counts of section 3 (public names, stability labels), section 5 (every row), section 6 (every value), the
counts in sections 7 to 9 and section 12 (every Result and every verdict). Sections 2, 4, 10, 11 and 13 hold
prose and the fixture matrix; read them against the new state before keeping them. Change the commit named in the
first paragraph last, so that no mixed state carries the new name.

## 1. Commits

| Commit | Subject | Branch or base |
|---|---|---|
| `44b584ea` | variable and constraint scaling, contract helpers, fixture oracles and the ledger (ADR-0393; wave 1 closes with ADR-0383 to ADR-0393) | main line |
| `80ff0d8f` | guide sections 12 to 19, wave 2 (ADR-0420 to ADR-0427) | main line |
| `9d3ca1af` | guide sections 20 to 28, wave 3 (ADR-0428 to ADR-0439) | main line |
| `dfabbb7a` | guide sections 29 to 36, wave 4 (ADR-0440 to ADR-0450) | main line |
| `1fa1021d` | guide section 37, verification helpers (ADR-0447) | main line |
| `ae309736` | guide section 38, regularized bilevel approximation (ADR-0449) | main line |
| `3e4090be` | packages grouped into domain subpackages (ADR-0452) | main line |
| `25052f56` | one definition for each shared private helper (ADR-0453) | base of this report |

The package commits of each wave are in the history under the ADR number in their subject; the ledger
sections "Packages of wave 1" to "Packages of wave 4" list the package, the ADR and the tests of each.

## 2. Files

The programme touched many files across the domains; they are not listed one by one here. Where to find them:

| Path | Created or changed | Purpose |
|---|---|---|
| `src/uncertis/numerics/linalg/`, `src/uncertis/numerics/optimize/`, `src/uncertis/numerics/implicit/` | created and changed | sparse storage, Krylov solvers, KKT algebra, factorizations, preconditioners, optimization methods, solution derivatives |
| `src/uncertis/inverse/`, `src/uncertis/engineering/risk/measures/` | created and changed | adjoints, Laplace posterior, goal-oriented variance, CVaR and distributionally robust forms |
| `src/uncertis/core/campaign_report.py`, `solver_status.py`, `resource_records.py` | created | campaign report, status vocabulary, resource records |
| `tests/` | created | one test module per package, `math_infra_oracles.py`, `linalg_helpers.py` |
| `benchmarks/`, `benchmarks/results/` | created | integrated cases B1 to B4 and their stored results |
| `docs/adr/ADR-0383` to `ADR-0450`, `ADR-0463` | created | decisions and verification evidence |
| `docs/foundations/mathematical-infrastructure.md`, `docs/research/math-infrastructure-progress.md` | created | guide (sections 1 to 38) and ledger |
| `docs/research/math-infrastructure-release/` | created and changed | integration contracts, checklist, template and this report |
| `tools/smoke_test_domains.py`, `tests/test_release_evidence_m5.py` | created | per-domain smoke test and the release-evidence tests of this report |

## 3. Public APIs

New public names are `experimental` (ADR-0393); the labels below are read from `core.stability.MODULE_STABILITY`
for the module that defines the name. The public surface has 6,950 names (`docs/api-signatures.json`).

| Name | Module | Stability label | Equation or ADR |
|---|---|---|---|
| `CSRMatrix` | `numerics.linalg.sparse` | experimental | ADR-0383 |
| `gmres` | `numerics.linalg.gmres` | experimental | ADR-0384 |
| `solve_symmetric_indefinite` | `numerics.linalg.kkt` | experimental | ADR-0386 |
| `solve_convex_qp` | `numerics.optimize.convex.inequality_qp` | experimental | ADR-0420 |
| `minimize_interior_point` | `numerics.optimize.constrained.interior_point` | experimental | ADR-0421, ADR-0439, ADR-0445 |
| `kkt_solution_map` | `numerics.implicit.kkt` | experimental | ADR-0422 |
| `GaussNewtonOperator` | `inverse.gaussian.goal_oriented` | experimental | ADR-0424 |
| `riemannian_trust_region` | `numerics.optimize.manifold.trust_region` | experimental | ADR-0425 |
| `ilu0` | `numerics.linalg.incomplete_factorization` | experimental | ADR-0426 |
| `sparse_cholesky` | `numerics.linalg.sparse_factorization` | experimental | ADR-0427 |
| `minimize_sqp` | `numerics.optimize.constrained.sqp` | experimental | ADR-0428 |
| `minres_qlp` | `numerics.linalg.minres_qlp` | experimental | ADR-0430 |
| `smoothed_aggregation_amg` | `numerics.linalg.amg` | experimental | ADR-0446 |
| `ResourceRecord` | `core.resource_records` | experimental | ADR-0447 |
| `CampaignReport`, `check_preregistration` | `core.campaign_report` | experimental | ADR-0450 |

## 4. Equations and ADRs

ADR-0383 to ADR-0393 (wave 1), ADR-0420 to ADR-0427 (wave 2), ADR-0428 to ADR-0439 (wave 3), ADR-0440 to
ADR-0450 (wave 4) and ADR-0463 (this report). Each ADR states, for every formula, whether it is derived there,
read in a source, or classical and not read; equation records are in `docs/equation-registry.md` under the
keys the ADRs cite. This report adds no equation. The values the per-domain smoke calls compare with are
closed forms written next to each call in `tools/smoke_test_domains.py` (a sum of a geometric series, a
Gaussian value at zero, a Tikhonov solution of the identity problem, minimum-variance weights).

## 5. Tests and commands

All commands ran at the repository root; commands that import `uncertis` ran with `PYTHONPATH=src`.

| Command | Exit status | Result | Environment |
|---|---|---|---|
| `python tools/generate_api_signatures.py --check` | 0 | snapshot equals the code | Python 3.12.1, Windows 11 |
| `python tools/generate_sbom.py --check` | 0 | stored record equals the one built from `pyproject.toml` | Python 3.12.1, Windows 11 |
| `python tools/release_evidence.py --out-dir <out>` | 0 | manifest, Markdown and bill of materials written; 165 s | Python 3.12.1, Windows 11 |
| `python -m ruff check .` | 0 | all checks passed with 0.17.2 and with the pinned 0.16.10 | Python 3.12.1, Windows 11 |
| `python -m mypy src/uncertis` | 0 | no issues in 1,053 source files (counted with the alias modules; removed after this run, ADR-0464); 236 s | Python 3.12.1, Windows 11 |
| `python -m pytest` on the 25 test modules of the checklist (G0 to G5, without the new module) | 0 | 957 passed, 3 skipped (slow tier), 456 subtests passed; 658 s | Python 3.12.1, Windows 11 |
| `python benchmarks/run.py --quick` (as run; the checklist command now names `--json` and `--report` paths outside the repository) | 0 | 348 runs, 20 failed (0 unexpected), 18 skipped; 181 s; the two tracked files it rewrote were restored | Python 3.12.1, Windows 11 |
| `python -m build --outdir <out> .` | 0 | one wheel, one sdist; built with Python 3.12.1 only | Python 3.12.1, Windows 11, build 1.6.1 |
| `python -m twine check --strict <out>/*` | 0 | both PASSED; run with Python 3.12.1 only | Python 3.12.1, Windows 11, twine 7.0.0 |
| `python -I tools/smoke_test_wheel.py` in a clean environment with the wheel | 0 | 1,052 modules imported (counted with the alias modules; removed after this run, ADR-0464), 0 skipped; FORM and Monte Carlo agree with the closed form | Python 3.12.1 and 3.11.15, Windows 11 |
| `python -I tools/smoke_test_domains.py` in a clean environment into which the sdist was installed (built from it by pip) | 0 | 11 calls ok | Python 3.12.1, Windows 11 |
| `python -I tools/smoke_test_domains.py` in the wheel environments | 0 | 11 calls ok | Python 3.12.1 and 3.11.15, Windows 11 |
| `python -m pytest tests/test_release_evidence_m5.py` (default tier) | 0 | 26 passed, 11 skipped (slow tier), 147 subtests passed; 59 s | Python 3.12.1, Windows 11 |
| `python -m unittest tests.test_release_evidence_m5` (default tier) | 0 | 37 tests, OK, 11 skipped (slow tier); 53 s | Python 3.11.15, Windows 11 |
| `python -m pytest` on every `tests/test_*.py` file (645), in 8 partitions run at the same time | 0 in each | 15,823 passed, 116 skipped (slow tier and unavailable features), 0 failed, 47,592 subtests passed; the longest partition took 45 min | Python 3.12.1, Windows 11 |
| `python -m pytest` on the documentation, architecture, stability, API, math-reference, oracle, contract, campaign-report and release-evidence tests | 0 | 304 passed, 12 skipped, 8,399 subtests passed; 475 s | Python 3.12.1, Windows 11 |
| `UNCERTIS_SLOW=1 python -m unittest tests.test_release_evidence_m5.WheelPipelineTests` | 0 | 7 tests passed (member lists, metadata and sdist members on the wheel built with Python 3.12.1 only); 492 s (build, venv and install included) | Python 3.12.1, Windows 11 |
| `UNCERTIS_SLOW=1 python -m pytest tests/test_lbfgs_box.py -k mi17` | 0 | 2 passed (4,000 and 10^5 unknowns); 202 s | Python 3.12.1, Windows 11 |

## 6. Measured data

| Quantity | Value | Command |
|---|---|---|
| Wheel members | 1,061 (1,053 package modules and 1 alias module, 1 typing marker, 6 metadata files); the alias package and `uncertis._moved` were removed after this run (ADR-0464) | `python -m build` and a read of the zip |
| Wheel and sdist size | about 7.3 MB and 6.6 MB | `python -m build` |
| Test methods defined | 15,825 | `release_evidence.py` |
| Equation records, references, ADRs | 3,404, 1,203, 428 (the manifest ran before ADR-0463 was added, so the ADR count does not include it) | `release_evidence.py` |
| Public names | 6,950 | `release_evidence.py` |
| Wall times | see section 5 | each command; the machine was shared with other jobs, so the times are upper bounds of an idle run |
| Whole suite, 8 partitions | 25 to 45 min per partition | `python -m pytest` per partition |

The digests of the wheel and the sdist are not recorded: a built archive carries member time stamps, so its
digest differs between builds of one commit. The stored bill of materials (`docs/sbom.cdx.json`) is
compared by the command of G5-5 instead.

## 7. Implemented and verified

- The checklist: every line is backed (file, test module with test methods, or command) and the cheap
  commands pass (`test_release_evidence_m5.ChecklistTargetTests`).
- The wheel: members, metadata, no data or test file, no tooling directory, every source module present,
  `twine check --strict`, clean install and both smoke scripts, in the slow tier
  (`test_release_evidence_m5.WheelPipelineTests`) and by the commands of section 5.
- The per-domain smoke script, with negative controls (`DomainSmokeTests`).
- The ledger rows marked `verified`, 101 of 135 requirement rows and 57 of 58 fixtures.

## 8. Implemented, not verified

- The listed whole-suite command G0-2 was not run to its end; the same files ran under pytest in partitions (section 12). The suite was run before this report was committed, so it did not run the final text of this section.
- Results on Linux and Python 3.13: only the continuous run holds them.
- The 32 `partial` requirement rows of the ledger: each states its open part in the ledger.
- Requirement row MR-13-05 (staged checklist and handoff report) stays `partial`, not `verified`. Open: the
  listed whole-suite command G0-2 was not run to its end; no Linux, Python 3.13 or continuous-run result is
  held here; the continuous workflow does not run the per-domain smoke script; the wheel pipeline ran on one
  platform and on Python 3.12.1 for the build, the metadata check and the member checks.

## 9. Not done

- G0-2 with the listed command (`tools/ci_test_report.py`): replaced by the partitioned pytest run.
- A release: the checklist proposes one; none is made.
- Two requirement rows are still `proposed` at this base: MR-08-03 (event sensitivity) and MR-12-08 (Lean
  targets, owned by another line of work).
- Packages m43 to m51 of the fifth wave are not merged into this state.

## 10. Limitations and deferred queue

- The results of the wheel pipeline hold for one platform; the build, `twine check` and the member checks ran
  on one interpreter (3.12.1) and the smoke scripts on two. The build test uses `--no-isolation` when
  `setuptools>=77` and `wheel` are installed, and is skipped with a reason when an isolated build cannot reach
  the package index.
- The built archives are not byte-reproducible, so no digest is recorded.
- G5-2 checks the stability label of the campaign report module and the package labels (`test_stability`);
  a module-level label in `MODULE_STABILITY` is checked by the test of the package that adds the module (a
  search of `tests/` for the registry finds seven test files, one of them `test_campaign_report`), not by one test
  over all modules.
- The continuous workflow runs `tools/smoke_test_wheel.py` only; the per-domain script is not yet a step
  of `.github/workflows/ci.yml`. Deferred, in order: add the per-domain script to the workflow; run G0-2 and
  G5-7 to G5-9 on Linux for the integration commit; re-run this report when the fifth wave is merged.

## 11. Assumptions and decisions

- The wheel is built in an empty directory outside the repository, so that no build directory or egg-info
  appears in the checkout. The run recorded here copied the listed top-level files and `src`; the test now
  builds from `git archive HEAD`, the tracked tree of the commit.
- A gate with a line that was not run is reported as open, not passed, even when every other line passed. The
  whole suite was run as eight pytest partitions in parallel because the serial command was too slow on a
  shared machine; the partitions cover every test file once.
- Fixture MI-17 is reported `partial` as in the ledger: its 10^5 case passed in the slow tier but is skipped
  in the default run.
- `PYTHONPATH=src` is part of the command text of the checklist now (preamble), because G5-1 fails without
  it in an interpreter that has not installed the package.

## 12. Release gates

| Gate | Line | Check | Backed by | Result |
|---|---|---|---|---|
| G0 baseline | G0-1 | Commit, environment and changed files are captured in a release evidence manifest | `command: python tools/release_evidence.py --out-dir <out>`; `test: tests/test_release_evidence.py` | exit 0; manifest, Markdown rendering and bill of materials written (counts: 15,825 test methods, 3,404 equations, 428 ADRs, 6,950 public names; the manifest ran before ADR-0463 was added); 165 s on Windows, Python 3.12.1 |
| G0 baseline | G0-2 | Existing tests run with their failures listed, not hidden | `command: python tools/ci_test_report.py` | not run (stopped); substitute: 8 pytest partitions of the same 645 test files, each with exit 0 (15,823 passed, 116 skipped, 0 failed, 47,592 subtests passed). The listed command ran serially for a while and was stopped, because its run time on this shared machine was several hours; it is never started from inside the suite |
| G0 baseline | G0-3 | The engineering baseline record exists | `file: docs/research/engineering-baseline.json` | exit 0; the file exists (checked by `test_release_evidence_m5.ChecklistTargetTests`) |
| G1 mathematical kernels | G1-1 | Every fixture MI-01 to MI-58 has a status, an oracle and a test in the ledger | `file: docs/research/math-infrastructure-progress.md`; `test: tests/test_math_infra_contracts.py` | exit 0; ledger file and `test_math_infra_contracts` in the run of section 5 |
| G1 mathematical kernels | G1-2 | Oracle values come from an independent route and are registered | `test: tests/test_oracle_registry.py`; `file: tests/math_infra_oracles.py` | exit 0; `test_oracle_registry` in the run of section 5 |
| G1 mathematical kernels | G1-3 | The sparse interior-point tests run under a no-dense guard on `materialize` (a dense matrix built through `matvec` or `to_dense` is not seen) | `file: tests/linalg_helpers.py`; `test: tests/test_interior_point_sparse.py` | exit 0; `linalg_helpers.py` exists, `test_interior_point_sparse` in the run of section 5 |
| G1 mathematical kernels | G1-4 | Lint is clean | `command: python -m ruff check .` | exit 0; ruff 0.17.2 and the pinned ruff 0.16.10: all checks passed |
| G1 mathematical kernels | G1-5 | Types are clean | `command: python -m mypy src/uncertis` | exit 0; mypy: no issues in 1,053 source files (counted with the alias modules, removed after this run, ADR-0464); 236 s |
| G1 mathematical kernels | G1-6 | Layering of the packages holds | `test: tests/test_architecture.py` | exit 0; `test_architecture` in the run of section 5 |
| G2 solver | G2-1 | Constrained solvers recompute stationarity and feasibility at the returned point | `test: tests/test_interior_point.py`; `test: tests/test_qp_active_set.py`; `test: tests/test_kkt_equality_qp.py` | exit 0; three test modules in the run of section 5 |
| G2 solver | G2-2 | Sparse and matrix-free routes agree with the dense twin | `test: tests/test_interior_point_sparse.py` | exit 0; `test_interior_point_sparse` in the run of section 5 |
| G2 solver | G2-3 | Krylov breakdown and stagnation are reported under their own status | `test: tests/test_linalg_gmres.py`; `test: tests/test_minres_qlp.py`; `test: tests/test_linalg_minres_preconditioned.py` | exit 0; three test modules in the run of section 5 |
| G2 solver | G2-4 | The status vocabulary is closed and an unknown status is never a success | `test: tests/test_solver_status.py` | exit 0; `test_solver_status` in the run of section 5 |
| G3 differentiability | G3-1 | Tangent and adjoint residuals are recomputed, and a Taylor or re-solve check agrees | `test: tests/test_implicit_derivatives.py`; `test: tests/test_reduced_functional.py` | exit 0; two test modules in the run of section 5 |
| G3 differentiability | G3-2 | Solution-derivative certificates refuse a degenerate active set | `test: tests/test_solution_derivatives.py`; `test: tests/test_nlp_solution_adapter.py` | exit 0; two test modules in the run of section 5 |
| G3 differentiability | G3-3 | Gradient providers declare their capabilities and sources | `test: tests/test_gradient_provider.py` | exit 0; `test_gradient_provider` in the run of section 5 |
| G4 engineering integration | G4-1 | The four integrated cases run on their fast tier | `test: tests/test_case_b1_inverse_diffusion.py`; `test: tests/test_case_b2_elastic_bar.py`; `test: tests/test_case_b3_dynamic_calibration.py`; `test: tests/test_case_b4_budgeted_design.py` | exit 0; four case modules in the run of section 5 (one slow-tier test of B3 skipped) |
| G4 engineering integration | G4-2 | Each stored result converts to a valid campaign report | `test: tests/test_campaign_report.py`; `file: benchmarks/results/case_b1_inverse_diffusion.json`; `file: benchmarks/results/case_b2_elastic_bar.json`; `file: benchmarks/results/case_b3_dynamic_calibration.json`; `file: benchmarks/results/case_b4_budgeted_design.json` | exit 0; `test_campaign_report` (67 tests) and the four stored files |
| G4 engineering integration | G4-3 | A statistical target is preregistered and the report is refused without it | `test: tests/test_campaign_report.py` | exit 0; `test_campaign_report` (67 tests) |
| G4 engineering integration | G4-4 | The quick benchmark suite runs | `command: python benchmarks/run.py --quick` | exit 0; 348 runs, 20 failed (0 unexpected), 18 skipped; 181 s. The command as run rewrote two tracked files, which were restored; the checklist command now writes its results and report outside the repository |
| G5 packaging | G5-1 | The public API snapshot matches the code | `command: python tools/generate_api_signatures.py --check`; `test: tests/test_api_reference.py` | exit 0 with `PYTHONPATH=src`; without it the command fails with `ModuleNotFoundError` (the checklist now says so); `test_api_reference` in the run of section 5 |
| G5 packaging | G5-2 | The stability label of the campaign report module is registered (other new modules are not checked by any test) | `test: tests/test_campaign_report.py`; `test: tests/test_stability.py` | exit 0; `test_campaign_report` and `test_stability` in the run of section 5 |
| G5 packaging | G5-3 | Every cited equation and reference key resolves | `test: tests/test_documentation_contract.py` | exit 0; `test_documentation_contract` in the run of section 5 |
| G5 packaging | G5-4 | Integration contracts resolve | `test: tests/test_campaign_report.py` | exit 0; `test_campaign_report` in the run of section 5 |
| G5 packaging | G5-5 | The software bill of materials matches the tree | `command: python tools/generate_sbom.py --check`; `file: docs/sbom.cdx.json` | exit 0; stored bill of materials equals the one built from `pyproject.toml` |
| G5 packaging | G5-6 | Dependency licences and notices are present | `file: LICENSE`; `file: LICENSES` | exit 0; both files exist (`ChecklistTargetTests`) and are in the wheel |
| G5 packaging | G5-7 | A wheel and an sdist build | `command: python -m build --outdir <out> .` | exit 0; one wheel (1,061 members, counted with the alias package, removed after this run, ADR-0464) and one sdist; build 1.6.1, Python 3.12.1 only |
| G5 packaging | G5-8 | Distribution metadata passes | `command: python -m twine check --strict <out>/*` | exit 0; twine 7.0.0: wheel PASSED, sdist PASSED; Python 3.12.1 only |
| G5 packaging | G5-9 | The wheel installed in a clean environment passes the smoke tests (installation, every module imports, one call in each domain) | `command: python -I tools/smoke_test_wheel.py`; `command: python -I tools/smoke_test_domains.py` | exit 0 on Python 3.12.1 and 3.11.15 (wheel) and 3.12.1 (sdist): 1,052 modules imported (counted with the alias modules, removed after this run, ADR-0464), FORM and Monte Carlo example agree with the closed form, one call in each of the domains |
| G5 packaging | G5-10 | The wheel holds the packages, the typing marker and the licences, and no test, documentation or tooling file; the sdist holds no tooling directory | `test: tests/test_release_evidence_m5.py` | exit 0; slow tier of `test_release_evidence_m5` on Python 3.12.1: 7 tests passed (member lists, metadata, sdist, twine, clean install) |

G0 baseline: open (G0-2 listed command not run to completion; the partitioned pytest run named in its Result is a substitute, not the listed command)
G1 mathematical kernels: passed, every line ran with exit 0.
G2 solver: passed, every line ran with exit 0.
G3 differentiability: passed, every line ran with exit 0.
G4 engineering integration: passed, every line ran with exit 0 (the quick benchmark run has 20 expected failures and 0 unexpected ones).
G5 packaging: passed on Windows. The build, `twine check` and the member and metadata checks ran on Python 3.12.1 only; `tools/smoke_test_wheel.py` and `tools/smoke_test_domains.py` ran in clean environments on Python 3.12.1 and 3.11.15 (the sdist environment on 3.12.1 only). The Linux and Python 3.13 results are the continuous run's.

## 13. Fixture matrix MI-01 to MI-58

Status is one of `pass`, `fail`, `skip`, `not implemented`, or `partial`. The oracle is the independent route
named in the ledger (exact rational arithmetic, closed form, enumeration, independent algorithm). 57 fixtures
pass and 1 is `partial`, as in the ledger of the base commit.

| Fixture | Status | Oracle | Test |
|---|---|---|---|
| MI-01 | pass | ``A = [[1, 2, 0], [0, -1, 3]]``, adjoint action and dot test; `mi_01` in `tests/math_infra_oracles.py` | `ExistingOperatorContractTest.test_forward_and_transpose_products_are_exact`; `test_derivative_capabilities.DotTestTests.test_mi01_exact_products_and_dot` |
| MI-02 | pass | ``f = 1/2 x'Qx``, ``Q = [[4, 1], [1, 3]]``, at ``x = (2, -1)``; `mi_02` in `tests/math_infra_oracles.py` | `ExistingDerivativeContractTest.test_quadratic_value_gradient_and_hessian_vector_products` |
| MI-03 | pass | ``F(x) = (x1^2 + x2, x1 x2)`` at ``(2, 3)``; `mi_03` in `tests/math_infra_oracles.py` | `ExistingDerivativeContractTest.test_jacobian_products_are_exact` |
| MI-04 | pass | variable scaling ``S = diag(1e-3, 1e3)`` with ``x = S z``; `mi_04` in `tests/math_infra_oracles.py` | `ScalingMapTest`; `ScalingRouteTest` |
| MI-05 | pass | wrong transpose, stale cache and NaN callback; `mi_05` in `tests/math_infra_oracles.py` | `ExistingOperatorContractTest.test_wrong_transpose_is_detected_with_the_exact_inner_products`; `NanNeverSucceedsTest`; `test_benchmark_orbit.LinearizationCacheTest`; `test_derivative_capabilities.DotTestTests.test_mi05_wrong_transpose_is_detected`; `test_derivative_capabilities.CachedProviderTests.test_mi05_stale_cache_after_model_version_change`; `test_derivative_capabilities.FailureStatusTests.test_nan_callback_is_nonfinite`; `test_evaluation_cache.InvalidationTests.test_stale_record_and_expected_key_are_refused` |
| MI-06 | pass | sparse storage worked example of the specification; `mi_06` in `tests/math_infra_oracles.py` | `test_linalg_sparse.Mi06FixtureTests`; `test_sparse_lu.SpecificationExampleTests.test_solve_and_transpose_solve_recover_x_in_every_configuration` |
| MI-07 | pass | SPD ``A = [[4, 1], [1, 3]]``, ``b = (1, 2)``, ``x = (1/11, 7/11)``; `mi_07` in `tests/math_infra_oracles.py` | `LibraryAgreementTest.test_mi_07_conjugate_gradient_and_preconditioned_variant`; `test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi07_exact_fractions_plain_and_jacobi`; `test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi07_zero_rhs_and_exact_start_no_iterations`; `test_krylov_audit.SpdFixtureTests.test_mi07_spd_system_against_fractions` |
| MI-08 | pass | symmetric indefinite ``[[0, 1], [1, 0]]``, ``b = (2, 3)``; `mi_08` in `tests/math_infra_oracles.py` | `LibraryAgreementTest.test_mi_08_minres_on_an_indefinite_system`; `test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi08_cg_refuses_indefinite_swap_matrix`; `test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi08_negative_curvature_on_first_direction`; `test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi08_zero_curvature_diag_one_minus_one`; `test_krylov_audit.ZeroDenominatorTests.test_zero_curvature_is_breakdown` |
| MI-09 | pass | nonnormal ``A = [[1, 10, 0], [0, 1, 10], [0, 0, 1]]``; `mi_09` in `tests/math_infra_oracles.py` | `test_linalg_gmres.Mi09NonNormalTests` |
| MI-10 | pass | rectangular ``A = [[1, 0], [0, 1], [1, 1]]``, ``b = (1, 2, 4)``; `mi_10` in `tests/math_infra_oracles.py` | `LibraryAgreementTest.test_mi_10_least_squares_plain_damped_and_rank_deficient`; `test_krylov_audit.SpdFixtureTests.test_mi10_rectangular_least_squares_against_fractions` |
| MI-11 | pass | the Krylov test matrices of document 03; `mi_11` in `tests/math_infra_oracles.py` | `test_linalg_gmres.ExactAgreementTests`; `test_linalg_gmres.ScalingTests`; `test_linalg_gmres.PreconditionerTests`; `test_linalg_gmres.RestartTests`; `test_linalg_minres_preconditioned.PreconditionedMinresTests.test_indefinite_shifted_tridiagonal_with_spd_scaling`; `test_linalg_minres_preconditioned.PreconditionedMinresTests.test_ill_conditioned_diagonal_and_extreme_scaling`; `test_linalg_minres_preconditioned.PreconditionedMinresTests.test_preconditioner_contract_refusals`; `test_incomplete_factorization.NearDependentArnoldiTests`; `test_krylov_audit.ZeroDenominatorTests.test_scales_inside_the_supported_range_still_converge`; `test_krylov_audit.ZeroDenominatorTests.test_extreme_scales_end_without_exception_or_false_success`; `test_krylov_audit.TrueResidualGateTests.test_single_precision_operator_never_reports_a_false_success` |
| MI-12 | pass | ``f = 1/2 x' diag(1, 10, 100) x - b'x``, ``b = (1, 2, 3)``; `mi_12` in `tests/math_infra_oracles.py` | `test_lbfgs_box.QuadraticFixtureTests.test_mi12_solution_objective_and_scaled_residual` |
| MI-13 | pass | ``f = 1/2 //x - (2, -1)//^2`` on ``[0, 1]^2``; `mi_13` in `tests/math_infra_oracles.py` | `test_lbfgs_box.ProjectedResidualTests.test_mi13_solution_signs_and_zero_residual`; `test_lbfgs_box.ProjectedResidualTests.test_wrong_sign_at_a_bound_is_not_kkt` |
| MI-14 | pass | ``f = -x^2/2`` at ``x = 1``, trust radius ``1/2``; `mi_14` in `tests/math_infra_oracles.py` | `test_operator_least_squares.TestMI14TrustRegionAudit` |
| MI-15 | pass | residual ``r(x) = (x^2 - 4, x - 2)``, ``x0 = 1``; `mi_15` in `tests/math_infra_oracles.py` | `test_operator_least_squares.TestMI15` |
| MI-16 | pass | Rosenbrock, extended Rosenbrock, ill-scaled quadratic, rank-deficient LS; `mi_16` in `tests/math_infra_oracles.py` | `test_lbfgs_box.BenchmarkFunctionTests`; `test_operator_least_squares.TestMI16LeastSquares` |
| MI-17 | partial | ``n = 10^5`` diagonal quadratic, operator only; `mi_17` in `tests/math_infra_oracles.py` | `test_lbfgs_box.LargeScaleTests.test_mi17_four_thousand_unknowns_fast_tier`; `test_operator_least_squares.TestMatrixFree.test_matrix_free_n_10000` (the default run uses 4,000 unknowns; the stated n = 10^5 is `test_mi17_hundred_thousand_unknowns_slow_tier`, which passed with `UNCERTIS_SLOW=1` but is skipped in the default run, so the fixture stays `partial`) |
| MI-18 | pass | equality QP ``H = diag(2, 4)``, ``q = 0``, ``A = (1, 1)``, ``b = 3``; `mi_18` in `tests/math_infra_oracles.py` | `test_kkt_equality_qp.EqualityQPTests.test_mi18_every_route`; `test_kkt_equality_qp.EqualityQPTests.test_mi18_wrong_sign_is_detected`; `test_kkt_equality_qp.EqualityQPTests.test_multiplier_is_minus_the_sensitivity`; `test_kkt_equality_qp.SaddleOperatorTests.test_schur_complement_against_exact_inverse` |
| MI-19 | pass | ``min 1/2 //x - (2, 0)//^2`` subject to ``x1 + x2 <= 1``; `mi_19` in `tests/math_infra_oracles.py` | `test_qp_active_set.Mi19Tests` |
| MI-20 | pass | inconsistent and redundant equality constraints; `mi_20` in `tests/math_infra_oracles.py` | `test_kkt_equality_qp.ConstraintAnalysisTests`; `test_kkt_equality_qp.EqualityQPTests.test_mi20_inconsistent_equalities`; `test_kkt_equality_qp.EqualityQPTests.test_mi20_redundant_consistent_nonunique_multipliers` |
| MI-21 | pass | indefinite ``H = diag(-1, 2)`` with the constraint ``x1 = 0``; `mi_21` in `tests/math_infra_oracles.py` | `test_kkt_equality_qp.EqualityQPTests.test_mi21_cg_is_not_applicable_to_the_whole_kkt_matrix`; `test_kkt_equality_qp.EqualityQPTests.test_mi21_indefinite_hessian_positive_on_null_space`; `test_kkt_equality_qp.EqualityQPTests.test_mi21_same_hessian_without_constraints_is_unbounded`; `test_kkt_equality_qp.EqualityQPTests.test_mi21_unbounded_along_a_constrained_direction` |
| MI-22 | pass | manufactured sparse saddle system, block-diagonal preconditioning; `mi_22` in `tests/math_infra_oracles.py` | `test_kkt_equality_qp.SaddleMinresTests`; `test_sparse_factorization.QuasiDefiniteTests.test_mi22_construction_with_a_dual_block`; `test_sparse_factorization.QuasiDefiniteTests.test_larger_kkt_system_without_dense_storage` |
| MI-23 | pass | ``min (x - 2)^2`` subject to ``x <= 1``; `mi_23` in `tests/math_infra_oracles.py` | `test_qp_active_set.Mi23Tests`; `test_interior_point.FixtureTests.test_mi23_active_inequality`; `test_interior_point.ProblemModelTests.test_sign_convention_residual_at_the_exact_points`; `test_sqp.FixtureTests.test_mi23_active_inequality`; `test_interior_point_sparse.FixtureTests.test_mi23_active_inequality`; `test_filter_line_search.SameFixturesTests.test_mi23_to_mi26` |
| MI-24 | pass | ``min x^2 + y^2`` subject to ``x + y = 1``, ``L = f + lambda c``; `mi_24` in `tests/math_infra_oracles.py` | `test_interior_point.FixtureTests.test_mi24_equality_multiplier_sign`; `test_qp_active_set.EqualityMixTests.test_mi24_with_inactive_inequality`; `test_sqp.FixtureTests.test_mi24_equality_multiplier_sign`; `test_interior_point_sparse.FixtureTests.test_mi24_equality_multiplier_sign`; `test_filter_line_search.SameFixturesTests.test_mi23_to_mi26` |
| MI-25 | pass | ``min (x - 2)^2 + y^2`` on ``x^2 + y^2 <= 1``; `mi_25` in `tests/math_infra_oracles.py` | `test_interior_point.FixtureTests.test_mi25_nonlinear_active_constraint`; `test_interior_point.ProblemModelTests.test_lagrangian_hessian_of_mi25_is_two_plus_two_nu`; `test_sqp.FixtureTests.test_mi25_nonlinear_active_constraint`; `test_sqp.QuasiNewtonTests.test_bfgs_matrix_learns_the_lagrangian_hessian_not_the_objective_one`; `test_interior_point_sparse.FixtureTests.test_mi25_nonlinear_active_constraint`; `test_nlp_solution_adapter.FixtureTests.test_mi25_with_parameter_in_the_objective`; `test_filter_line_search.SameFixturesTests.test_mi23_to_mi26` |
| MI-26 | pass | ``min x^2`` subject to ``x^2 = 1``; `mi_26` in `tests/math_infra_oracles.py` | `test_interior_point.FixtureTests.test_mi26_two_local_roots_no_uniqueness_claim`; `test_sqp.FixtureTests.test_mi26_two_local_roots_no_uniqueness_claim`; `test_filter_line_search.SameFixturesTests.test_mi23_to_mi26` |
| MI-27 | pass | ``min x^2`` subject to ``x >= 1`` and ``x <= 0``; `mi_27` in `tests/math_infra_oracles.py` | `test_qp_active_set.InfeasibleTests`; `test_interior_point.FixtureTests.test_mi27_infeasible_pair_has_a_checked_certificate`; `test_interior_point.FixtureTests.test_mi27_equality_pair_and_exact_certificate_of_non_dyadic_data`; `test_interior_point.FixtureTests.test_feasible_linear_system_gets_no_certificate`; `test_interior_point.FixtureTests.test_tampered_certificates_are_refused`; `test_sqp.FixtureTests.test_mi27_infeasible_pair_certified_only_by_the_linear_certificate`; `test_sqp.FixtureTests.test_nonlinear_infeasibility_is_never_certified`; `test_filter_line_search.SameFixturesTests.test_mi27_certificate_and_mi28_to_mi30` |
| MI-28 | pass | ``min x^2`` subject to ``x^2 = 0``; `mi_28` in `tests/math_infra_oracles.py` | `test_interior_point.FixtureTests.test_mi28_singular_jacobian_is_reported`; `test_sqp.FixtureTests.test_mi28_singular_jacobian_is_reported`; `test_filter_line_search.SameFixturesTests.test_mi27_certificate_and_mi28_to_mi30` |
| MI-29 | pass | ``min -log x`` on ``0 < x <= 2``; `mi_29` in `tests/math_infra_oracles.py` | `test_interior_point.FixtureTests.test_mi29_trial_outside_the_domain_is_rejected`; `test_sqp.FixtureTests.test_mi29_domain_trial_is_rejected_and_state_kept`; `test_interior_point_sparse.FixtureTests.test_mi29_domain_trial_rejected_and_bound_multiplier`; `test_filter_line_search.SameFixturesTests.test_mi27_certificate_and_mi28_to_mi30` |
| MI-30 | pass | redundant constraints, a weakly active bound, tiny scaled rows; `mi_30` in `tests/math_infra_oracles.py` | `test_interior_point.FixtureTests.test_mi30_redundant_rows_weak_bound_and_row_scaling`; `test_interior_point.FixtureTests.test_tiny_row_needs_scaling`; `test_sqp.FixtureTests.test_mi30_weakly_active_bound_and_redundant_rows`; `test_filter_line_search.SameFixturesTests.test_mi27_certificate_and_mi28_to_mi30` |
| MI-31 | pass | ridge ``min 1/2 (x - theta)^2 + lambda x^2 / 2``; `mi_31` in `tests/math_infra_oracles.py` | `test_solution_derivatives.MI31RidgeTests`; `test_solution_derivatives.BilevelTests.test_mi_31_value_and_gradient` |
| MI-32 | pass | ``min (x1^2 + x2^2)/2`` subject to ``x1 + x2 = theta``; `mi_32` in `tests/math_infra_oracles.py` | `test_solution_derivatives.MI32EqualityTests` |
| MI-33 | pass | ``min (x - theta)^2 / 2`` subject to ``x >= 0``; `mi_33` in `tests/math_infra_oracles.py` | `test_solution_derivatives.MI33BoundTests`; `test_nlp_solution_adapter.FixtureTests.test_weakly_active_inequality_switch` |
| MI-34 | pass | ``min (x - theta)^4``; singular inner Hessian; `mi_34` in `tests/math_infra_oracles.py` | `test_solution_derivatives.MI34SingularTests` |
| MI-35 | pass | ``min //x - (theta, 0)//^2 / 2`` subject to ``//x//^2 <= 1``; `mi_35` in `tests/math_infra_oracles.py` | `test_solution_derivatives.MI35CircleTests` |
| MI-36 | pass | nonsymmetric residual ``R(z, theta) = A(theta) z - b``; `mi_36` in `tests/math_infra_oracles.py` | `test_solution_derivatives.MI36NonsymmetricTests` |
| MI-37 | pass | 1D Poisson control, ``-u'' = m sin(pi x)``, ``u(0) = u(1) = 0``; `mi_37` in `tests/math_infra_oracles.py` | `test_reduced_functional.Mi37PoissonControlTests` |
| MI-38 | pass | distributed thermal inverse problem on three nodes, all exact; `mi_38` in `tests/math_infra_oracles.py` | `test_reduced_functional.Mi38ThermalInverseTests` |
| MI-39 | pass | static bar with an end load, compliance and its gradient; `mi_39` in `tests/math_infra_oracles.py` | `test_reduced_functional.Mi39StaticBarTests` |
| MI-40 | pass | ODE parameter identification, ``x' = -a x``, fixed-step RK4; `mi_40` in `tests/math_infra_oracles.py` | `test_reduced_functional.Mi40OdeIdentificationTests` |
| MI-41 | pass | linear Gaussian posterior with a goal; `mi_41` in `tests/math_infra_oracles.py` | `test_goal_posterior.Mi41Tests`; `test_goal_posterior.LowRankTests`; `test_goal_posterior.LargeNoDenseTests.test_ten_thousand_unknowns`; `test_goal_posterior.DenseExactTests`; `test_goal_posterior.AnisotropicPriorTests`; `test_goal_posterior.AssumptionTests`; `test_goal_posterior.LowRankAccountingTests`; `test_laplace_posterior.Mi41Tests` |
| MI-42 | pass | Rayleigh quotient ``f = x'Dx`` on the sphere, ``D = diag(1, 2, 5)``; `mi_42` in `tests/math_infra_oracles.py` | `test_riemannian.MI42SphereRayleighTests`; `test_riemannian_spd_trust_region.MI42SphereTrustRegion`; `test_riemannian_lbfgs.RayleighTests.test_diagonal_1_2_5` |
| MI-43 | pass | Stiefel PCA ``f = -tr(X'CX)``, ``C = diag(5, 3, 1)``, ``p = 2``; `mi_43` in `tests/math_infra_oracles.py` | `test_riemannian.MI43StiefelPCATests`; `test_riemannian_spd_trust_region.MI43StiefelTrustRegion`; `test_riemannian_lbfgs.BrockettTests.test_qr_retraction`; `test_riemannian_lbfgs.BrockettTests.test_polar_retraction` |
| MI-44 | pass | SO(3) orthogonal Procrustes ``f = //R - R0//_F^2 / 2``; `mi_44` in `tests/math_infra_oracles.py` | `test_riemannian.MI44ProcrustesTests`; `test_riemannian_spd_trust_region.OtherManifolds.test_so3_procrustes` |
| MI-45 | pass | SPD manifold with the affine-invariant metric; `mi_45` in `tests/math_infra_oracles.py` | `test_riemannian_spd_trust_region.MI45ScalarAndMatrixGeodesics`; `test_riemannian_spd_trust_region.MetricAndGradient` |
| MI-46 | pass | product manifold ``S^1 x R^2`` with a cross-coupled objective; `mi_46` in `tests/math_infra_oracles.py` | `test_riemannian.MI46ProductTests`; `test_riemannian_spd_trust_region.OtherManifolds.test_product_sphere_times_euclidean_mi46` |
| MI-47 | pass | ``xi in {-1, 3}`` equiprobable, ``f = (x - xi)^2/2``; `mi_47` in `tests/math_infra_oracles.py` | `test_sgd_saa.Mi47Tests`; `test_variance_reduced.FixtureThroughFiniteSumTests.test_mi47_two_point_mean` |
| MI-48 | pass | ``x in [0, 1]``, ``xi in {2, 4}`` equiprobable, ``f = (x - xi)^2/2``; `mi_48` in `tests/math_infra_oracles.py` | `test_sgd_saa.Mi48Tests`; `test_variance_reduced.FixtureThroughFiniteSumTests.test_mi48_box_optimum_at_the_bound` |
| MI-49 | pass | CVaR of the losses ``(0, 1, 4, 10)`` with equal weights; `mi_49` in `tests/math_infra_oracles.py` | `LibraryAgreementTest.test_mi_49_conditional_value_at_risk`; `test_risk_cvar_dro.CVaRRepresentationTest.test_mi49_fractional_tail_value_is_eight`; `test_risk_cvar_dro.CVaRRepresentationTest.test_agrees_with_measures_and_exact_on_random_scenarios` |
| MI-50 | pass | linear regression, exact mean-loss gradient; `mi_50` in `tests/math_infra_oracles.py` | `test_sgd_saa.Mi50Tests` |
| MI-51 | pass | failed and nonfinite samples are counted, never dropped silently; `mi_51` in `tests/math_infra_oracles.py` | `test_sgd_saa.Mi51Tests` |
| MI-52 | pass | worker-count invariance of sample identifiers and aggregates; `mi_52` in `tests/math_infra_oracles.py` | `test_sgd_saa.ScenarioLineageTests` |
| MI-53 | pass | exact robust counterparts of an affine constraint; `mi_53` in `tests/math_infra_oracles.py` | `test_robust_counterparts.EllipsoidTests.test_mi53_ellipsoid_worst_case_exact`; `test_robust_counterparts.EllipsoidTests.test_mi53_box_worst_case_exact`; `test_robust_counterparts.BoxTests` |
| MI-54 | pass | Gaussian linear chance constraint; `mi_54` in `tests/math_infra_oracles.py` | `LibraryAgreementTest.test_mi_54_gaussian_chance_margin`; `test_robust_counterparts.GaussianChanceMarginTests` |
| MI-55 | pass | finite-scenario minimax ``min_x max((x - 1)^2, (x + 1)^2)``; `mi_55` in `tests/math_infra_oracles.py` | `test_robust_counterparts.ScenarioMinimaxTests`; `test_robust_counterparts.SampledSearchTests` |
| MI-56 | pass | total-variation (L1) ambiguity, ``p = (1/2, 1/2)``, ``L = (0, 10)``; `mi_56` in `tests/math_infra_oracles.py` | `test_risk_cvar_dro.TotalVariationTest` |
| MI-57 | pass | KL ambiguity, ``p = (1/2, 1/2)``, ``L = (0, 10)``; `mi_57` in `tests/math_infra_oracles.py` | `test_risk_cvar_dro.KLTest` |
| MI-58 | pass | zero-failure sample size, ``delta = 0.05``, ``eps = 10^-3``; `mi_58` in `tests/math_infra_oracles.py` | `LibraryAgreementTest.test_mi_58_zero_failure_sample_size`; `test_robust_counterparts.ZeroFailureTests` |
