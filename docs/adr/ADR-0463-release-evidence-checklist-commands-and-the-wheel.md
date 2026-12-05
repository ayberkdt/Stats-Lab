# ADR-0463: Release evidence: checklist commands, the wheel and a completed handoff report

- Status: Accepted (one new test module, one new smoke script, two edited documents, one new document; no library code changes)
- Date: 2026-12-05

## Context

Requirement MR-13-05 of the mathematical-infrastructure ledger was `partial`
after ADR-0450. The staged checklist (gates G0 to G5) named commands, and the
test of ADR-0450 only checked that what each line names exists: no test ran a
command, no completed handoff report existed for the programme, and the
evidence of G4 and G5 (build of the sdist and the wheel, metadata check, install
into a clean environment, smoke test) had never been produced.

What exists, read before writing anything: `tools/smoke_test_wheel.py` (checks
that the installed `uncertis` is not the source tree, that the version equals
the metadata version, that `py.typed` and both licence files are installed,
that every module imports and that a Monte Carlo and a FORM analysis of a
linear limit state equal the closed form); `tools/generate_sbom.py` and
`tools/generate_api_signatures.py` with their `--check` modes;
`tools/release_evidence.py`; the continuous workflow
(`.github/workflows/ci.yml`), which builds in a virtual environment with
`build` and `twine`, installs the wheel with pip and runs the smoke script;
`MANIFEST.in` (prunes `tests`) and the setuptools settings in
`pyproject.toml` (packages found under `src`, package data `py.typed` only).

Findings while running the listed commands at the repository root:

- `python tools/generate_api_signatures.py --check` (G5-1) fails with
  `ModuleNotFoundError: No module named 'uncertis'` in an interpreter that has
  not installed the package. The command works with `PYTHONPATH=src`. The
  checklist did not say so.
- `python tools/release_evidence.py --out-dir <out>` (G0-1) takes about 165
  seconds, and `python benchmarks/run.py --quick` (G4-4) about 180 seconds and
  rewrites two tracked files (`benchmarks/results/quick.json`,
  `docs/benchmarks.md`).
- `python tools/ci_test_report.py` (G0-2) runs the whole suite. A test that
  started it would run itself again.
- The smoke script calls one function in two domains (`uq` and
  `engineering.reliability` through `stats.distributions`); a wheel that
  imports but has a broken part of another domain would pass it.

## Decision

1. `tests/test_release_evidence_m5.py` runs the checklist. A table in the test
   classifies every command of the checklist as cheap or slow; a command that
   is in the checklist and in neither table fails the test, and so does a stale
   table entry.
   - Default run: every `test:` target is a module that defines test methods
     (read with `ast`, not imported), every `file:` target exists and is not
     empty, and the two cheap commands run with exit status 0 (the signature
     snapshot check and the bill-of-materials check). Negative controls: a
     module with no test method yields none; the bill-of-materials check exits
     with status 1 on a changed record.
   - Slow tier (`UNCERTIS_SLOW=1`): the evidence manifest, `ruff`, `mypy`, the
     quick benchmark run (its results and report are written to `<out>`
     through `--json` and `--report`, so no tracked file changes), and the
     wheel pipeline: build of the sdist and the wheel from `git archive HEAD`
     (the tracked tree of the commit, in a directory outside the repository),
     the member list and metadata of the wheel, the sdist members,
     `twine check --strict`, installation into a new virtual environment
     (offline, no dependencies) and both smoke scripts run with `-I`. The
     build uses `--no-isolation` when `setuptools>=77` and `wheel` are
     installed; otherwise it is isolated and skipped with a reason when its
     output shows a network error. `ruff` runs only when the installed version
     is inside the pin of `pyproject.toml`. Skipped with a reason when `build`,
     `twine`, `ruff` or `mypy` is not installed, or git is not available.
   - Never run from the test: the whole-suite command G0-2, with the reason
     recorded in the test.
2. What the wheel contains. Read from the built wheel in the slow tier and, in
   the default run, from the tree: the only file under `src/uncertis` that is
   not Python is `uncertis/py.typed`; no module uses a
   package-resource API (`importlib.resources`, `pkg_resources`,
   `pkgutil.get_data`), so no data file is needed; the licence files are named
   by the setuptools settings and exist. The wheel has exactly the top-level
   entries `uncertis/` and the metadata directory (the alias package was
   removed by ADR-0464), no `tests`, `docs`, `benchmarks`, `examples`, `formal`
   or `.claude` directory and no `test_*.py` file anywhere (the one package
   directory named `benchmarks`, `uncertis/inverse/benchmarks`, is on an
   explicit allow-list), every source module in both directions, no required
   dependency, and the sdist carries no `.claude` entry and no test directory.
   A function that judges a member list has negative controls for nine
   defects.
3. `tools/smoke_test_domains.py` calls one function in each domain
   (`core`, `numerics` with `numerics.linalg`, `numerics.optimize`, `stats`,
   `uq`, `inverse`, `measurement`, `engineering`, `workflow`, `methodlab`,
   `visualization`); each result has a short derivation next to the call and a
   tolerance for rounding only. A test requires a call for every top-level
   package of `src/uncertis`.
4. The checklist is edited: the preamble says which tests run what and that
   commands run at the repository root with `PYTHONPATH=src` when the package
   is not installed, that `<out>` is a new empty directory, that `build` and
   `twine` need network access, and that G4-4 rewrites two tracked files;
   G5-9 gains the per-domain smoke command and a line G5-10 names the wheel
   content test. The template gains the status `partial` (a fixture that runs
   at a smaller size than stated) and says how to fill the Result column.
5. `docs/research/math-infrastructure-release/handoff-report.md` is the
   completed report for the programme at the base commit. Tests check that
   its sections equal the template, no placeholder or empty section remains,
   every gate row carries `exit <n>` or `not run`, a gate whose row says that
   the listed command was not run, stopped or replaced has the verdict `open`
   and every other gate `passed`, the fixture matrix lists MI-01 to MI-58 and
   reports no fixture better than the ledger, no local path, session or tool
   wording appears, and the commit it names is an ancestor of HEAD (skipped
   when git is missing or the repository is shallow). The report is a run
   record of that commit (`25052f56`) and is valid for it only; it has a
   refresh paragraph. The tests check the snapshot's own consistency and do
   not compare its rows with the live checklist, which may move on. The report
   contains no local path; versions are named, digests of the built archives
   are not (they change between builds of one commit).

## Consequences

- The module has 40 tests: 29 run by default (under half a minute) and 11 only
  in the slow tier.
- A new command in the checklist needs a classification in the test.
- G0-2 stays a human or continuous-run step. The report records that the
  serial command was too slow on a shared machine and that the same test
  files ran as eight parallel pytest partitions instead (15,823 passed, 116
  skipped, none failed); the report marks G0-2 `not run` and the gate G0
  `open`, and the report test requires that.
- Requirement MR-13-05 stays `partial` in the ledger. Open: G0-2 with the
  listed command; Linux, Python 3.13 and the continuous run; the per-domain
  smoke script in the workflow; the build, metadata and member checks on one
  interpreter only.
- The continuous workflow still runs only the first smoke script; adding the
  per-domain script to it is a change to a file outside this package and is
  listed as deferred in the report.
- The build needs no network access when `setuptools>=77` and `wheel` are
  installed; otherwise the isolated build needs the package index and the
  test is skipped with a reason when the index is not reachable.
- No library behaviour changes.

## Verification

Commands run at the repository root (base 25052f56); the machine was shared
with other jobs.

- `python -m pytest tests/test_release_evidence_m5.py`: 29 passed, 11 skipped
  with a reason (slow tier), 127 subtests passed (Python 3.12.1); under
  Python 3.11 with `unittest`: 40 tests, OK, 11 skipped.
- `UNCERTIS_SLOW=1 python -m unittest tests.test_release_evidence_m5.WheelPipelineTests`:
  7 tests passed (build 1.6.1, twine 7.0.0, Python 3.12.1) when the build was
  made from a copy of the listed files and `src`; the build from `git archive
  HEAD` and the alias-free member check were not run in that tier at this
  commit.
- Negative controls, each a change to a copy of the report or to the tree,
  reverted: a result removed from a gate row, a drive path, a fixture reported
  `pass` that the ledger holds `partial`, a section heading renamed, a gate
  with an unrun line declared passed, a fixture row deleted, a changed gate
  text, the word "session": all eight killed by the report tests. A wrong
  expected value in the per-domain script and a data file under `src/uncertis`:
  both killed.
- Whole suite, every `tests/test_*.py` file once, eight pytest partitions
  (Python 3.12.1, Windows): 15,823 passed, 116 skipped, none failed.
- The commands of the handoff report, section 5, with exit status and results.
