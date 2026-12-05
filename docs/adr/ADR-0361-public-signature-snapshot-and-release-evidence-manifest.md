# ADR-0361: Public signature snapshot and release evidence manifest

- Status: Accepted (tooling; no library API changes)
- Date: 2026-12-04

## Context

`docs/api-reference.md` lists every public name with its kind and the first
line of its docstring, and `tests/test_api_reference.py` keeps it current. It
does not record how a name is called. A stable function could therefore lose a
parameter, change a default or become keyword-only without any test failing,
although the stability policy (ADR-0048) allows that only after a deprecation
period.

A second gap concerns evidence about a state of the repository. The numbers
that describe a checkout are spread over several places: the presentation tool
counts tests, equations, references and ADRs; the progress ledger holds the
status of each queue item; `benchmarks/results/` holds stored results with the
environment each was made in; `core.stability` holds the labels.
Nothing collects them for one commit, so a statement such as "this checkout
was verified" has no single record that names the commit, the interpreter and
the digests of the stored results.

This change adds a signature snapshot with a test that guards it, and a tool
that writes a manifest of what was observed in a checkout. It is tooling: no
equation is evaluated, no library module changes and no equation record is
added. A SHA-256 digest ([REF-NIST-FIPS-180-4]) shows that bytes are unchanged
and says nothing about who produced them.

## Decision

1. **`tools/generate_api_signatures.py` writes `docs/api-signatures.json`.**
   It reuses the package grouping and the module discovery of
   `tools/generate_api_reference.py`, so both files cover the same names.
   For each public module (36 packages and the public subpackages that define
   `__all__`; 38 modules in all) and each exported name it stores:
   - `kind`: class, function, module or constant;
   - `stability`: the label of the package, except that a name defined in a
     module (or below it) that `MODULE_STABILITY` labels experimental is
     experimental, whether or not that module has an `__all__` (see "Defect
     found in existing code" below);
   - `signature` for classes and functions, written as text such as
     `(function, lower, upper, *, method='auto', abs_tol=0.0, ...)`, or
     `type` for a constant. A callable wrapped by `functools.cache` or
     `lru_cache` is recorded as a function with the signature of the wrapped
     function.
   The file has one name per line, so a changed signature is a one-line diff.
2. **The text is the same on every platform and on Python 3.11 to 3.13.**
   Three rules came from running the generator in five environments:
   - Annotations are not recorded (their text differs between versions and an
     annotation does not change how a name is called).
   - A default is written as its `repr` when it is `None`, a `bool`, an `int`,
     a `str`, `bytes`, `Ellipsis` or a tuple, list, frozenset or dict of such
     values; an enumeration member is written `Type.NAME`; any other object is
     written `<TypeName>`.
   - A float default is written with ten significant digits. Three defaults
     (`confidence=erf(1/sqrt(2))` of the Allan-deviation functions) are
     evaluated when the module is imported, and the Windows and Linux C
     libraries differ in the last bit (`0.6826894921370857` against
     `0.6826894921370859`). A change of a float default below ten digits is
     therefore not detected.
   - An enumeration class is written `(value)`: Python 3.11 reports
     `(value, names=None, *, module=None, ...)` and Python 3.12 and later
     report `(*values)` for the same class.
3. **A stable or provisional entry is compared; an experimental one is not.**
   Adding, changing or removing an experimental name never fails a test; the
   file is refreshed at the next regeneration.
   `compare_snapshots(committed, fresh)` returns one message per removed,
   added or changed name that is stable or provisional in either snapshot.
   A name that is experimental in both is skipped, as is a module whose names
   are all experimental: experimental names carry no compatibility promise.
   The message for a removed or changed stable or provisional name quotes the
   deprecation rule (keep the old name working, wrap it with
   `uncertis.core.deprecated(since=..., removal=..., alternative=...)`,
   record it in the changelog, ADR-0048, `CONTRIBUTING.md` section 2) and the
   command that regenerates the file (the message for a removal gives the rule
   first and the command last). A label change in either direction
   (promotion or demotion) is also a difference, so a promotion is recorded in
   the snapshot. `python tools/generate_api_signatures.py --check` runs the
   same comparison from the command line and exits 1 on a difference.
4. **`tools/release_evidence.py` writes `manifest.json` and `manifest.md`**
   (default directory `release-evidence/`, listed in `.gitignore`). The JSON
   has the keys `schema`, `kind`, `statement`, `not_done`, `generated_utc`,
   `git`, `environment`, `package`, `counts`, `count_definitions`,
   `stability`, `benchmark_results`, `ledger_queue` and `test_logs`:
   - `git`: the HEAD SHA; the number (not the names) of changed paths in the
     working tree; with `--baseline REV` the resolved baseline SHA and the
     numstat of `REV..HEAD` (files, insertions, deletions, binary files, and
     the same per top-level directory). The diff is asked with `--no-renames`,
     `--no-ext-diff` and `--no-textconv` and file names unquoted
     (`core.quotepath=off`), so it does not depend on the user's git
     configuration. A baseline that does not resolve is recorded as
     unresolved, not replaced. In a partial clone git may fetch missing
     objects from the remote when it computes the diff; the tool does not try
     to prevent that, so "no network" holds for the tool's own code, not for
     git in such a clone.
   - `environment`: Python version, implementation, `platform.platform()` and
     machine. No user name, host name, path or environment variable is read.
   - `package`: the version in `pyproject.toml`, the imported
     `uncertis.__version__`, whether they agree and whether the import comes
     from the checkout.
   - `counts`: public names, equations, tests, references, ADRs and packages.
     `build_presentation_data.exact_counts` is new and returns the exact
     numbers; `repository_counts` now floors them as before, so the manifest
     and the deck read the repository through the same code. The test count is
     the presentation tool's: test methods defined in classes of
     `tests/test_*.py`, not the cases a runner collects (`count_definitions`
     says so in the file).
   - `stability`: the package and module tables of `core.stability` and
     the number of public names per label (read from the snapshot).
   - `benchmark_results`: for each JSON file of `benchmarks/results/` the size,
     the SHA-256 of the bytes in this checkout (`sha256`), the SHA-256 after
     `CRLF` becomes `LF` (`sha256_lf`) and the environment fields the file
     itself records (Python, platform, machine, processor, command, mode,
     time stamp). The two digests exist because a text file checked out on
     Windows with `core.autocrlf` has different bytes from the same file on
     Linux (measured here: `quick.json` has digest `4bc726db...` in this
     working tree and `78c2b818...` as the committed blob; the `LF` digest
     equals the blob's).
   - `ledger_queue`: each row of the `Work queue` table of the progress ledger
     as `id`, `title` and `status`, and a count per status. These are errors:
     a missing section, an empty table, a row without an identifier or status,
     a status outside `verified`, `partial`, `proposed`, `blocked`, `deferred`,
     `rejected` (the set the ledger uses), and a table row after a break in
     the table (a blank line inside it would otherwise drop the rows below).
     A range may be written `Q16–Q18` or `Q16 – Q18`.
   - `test_logs`: for each `--test-log LABEL=PATH` the SHA-256 and size of the
     file and, from its last 60 lines, every pytest or unittest summary found.
     The reported format, counts and duration are those of the last summary;
     `summaries` and `mixed_formats` say how many there were. `all_passed` is
     false if any summary shows a failure or error (a later pytest failure is
     not hidden by an earlier unittest `OK`, nor the reverse), true only if
     every summary ran at least one test and passed, and null otherwise. A
     unittest name such as `expected failures=2` is counted as
     `expected_failures`, not as failures. A run of zero tests (`Ran 0 tests ...
     OK`, `NO TESTS RAN`, pytest `no tests ran`) has `no_tests_run` true and no
     verdict. An unrecognized log has no verdict either; the path is not
     recorded.
5. **What the manifest does not do** is part of the file: it does not run the
   suite or any benchmark, uses no network and states that it is evidence of
   what was checked, not a certification. The Markdown rendering carries the
   same statement.
6. **Nothing in `src/uncertis` changes**, so no module registration, export or
   stability entry is needed. `CONTRIBUTING.md` section 2 gained a paragraph on
   regenerating the snapshot.

## Consequences

- Changing, removing or renaming a stable or provisional public name now fails
  `tests/test_release_evidence.py` until the snapshot is regenerated and
  committed, and the message for a removal or change points to the deprecation
  rule. The file therefore shows in a diff, for review, what changed in the
  public surface.
- Not detected (the file guards the call signature only):
  - the value behind an object default: only its type name is recorded, for
    example `<GaussianProcessRegularization>` in `engineering.reliability.ak_mcs`,
    `<ChartPalette>` in `visualization.chart_theme`, `<range>` in two
    surrogate functions, and the marker of a dataclass default factory
    (`<_HAS_DEFAULT_FACTORY_CLASS>`, in 38 dataclass signatures such as
    `core.DesignCandidate`); a change to such a default goes unnoticed;
  - the value of a constant (only its type is recorded, and for a `typing`
    alias a private class name such as `_CallableGenericAlias`);
  - a float default that changes below ten significant digits;
  - methods and attributes of classes (only the class call signature),
    dataclass fields, annotations and return annotations;
  - the behaviour, output or numerical result behind an unchanged signature,
    which is the job of the existing tests;
  - experimental names, by design.
- The text was checked on Python 3.11, 3.12 and 3.13. Python 3.14 is untested;
  the private `typing` class names recorded for constants and the
  `inspect.signature` behaviour for exception classes (recorded as
  `unavailable`) may differ there.
- Adding a public name to a stable or provisional package now needs a second
  regeneration command (`generate_api_signatures.py`) beside the API reference.
- The snapshot is about 1 MB (6,463 names). A merge of two branches that both
  add names will conflict textually in this file; the resolution is to
  regenerate it.
- The manifest records numbers the repository holds; it does not check them.
  A manifest written from a dirty working tree says how many paths were
  changed (`dirty_paths`), not which. Digests are not signatures: a manifest
  is as trustworthy as the place it is kept, and a digest must be compared
  with an expected value obtained elsewhere.
- The test file builds the snapshot and imports every package once (about
  7 s on first use) and shares that import between its classes; the AST count
  of test methods (about 4 to 6 s) is cached per file in
  `build_presentation_data.count_tests`, so a second call in the same process
  is fast. Measured on Windows: 15.0 s (Python 3.12, `unittest`, warm), 16.0 s
  (3.12, byte-code cache empty), 23.7 s (3.11, `unittest`) and 21.9 s (3.12, `pytest`); in Docker with the
  repository mounted read-only and three containers running at once, 38 to
  40 s.
- The ledger entry for Q24 should read `partial`, not `verified`: the manifest and the signature snapshot exist and are tested, but
  the cross-platform part of the release checklist (wheel and sdist in a clean
  environment, installed smoke test, extras) and an independent reviewer are
  not covered by this change.

## Defect found in existing code

`tools/generate_api_reference.py` (`_module_labels`) took the names of a
`MODULE_STABILITY` module from that module's `__all__`. Four of the eight
modules (`uq.monte_carlo.two_phase_importance`, `numerics.ode.adjoint`,
`numerics.ode.event_sensitivity`, `stats.descriptive.log_weights`) define none, so
their exports were labelled with the package's label in
`docs/api-reference.md`: 15 names, 9 shown as stable (`AdjointGradient`,
`rk4_adjoint_gradient`, `LogWeightAccumulator` and others) and 6 as
provisional (`defensive_mixture`, `estimate_two_phase_importance` and
others). The first snapshot inherited the error, and a change to
`LogWeightAccumulator` would have been answered with a demand for a
deprecation period.

- Reproducer on `dea6915b`: `generate_api_reference._module_labels(
  "uncertis.numerics", "stable")` returns 18 names and none of
  `AdjointGradient`, `EventSensitivity`, `FixedTimeSensitivity`,
  `rk4_adjoint_gradient`, `rk4_event_sensitivity`, `rk4_state_sensitivity`,
  `NonTransversalEventError`, `UnresolvedEventError`; for
  `("uncertis.stats.descriptive", "stable")` it returns an empty dict (it should name
  `LogWeightAccumulator`).
- Fix: for a labelled module, besides the names in its `__all__`, every
  exported class or routine whose `__module__` is that module or below it gets
  the module's label. `docs/api-reference.md` was regenerated (15 labels
  changed) and so was the snapshot (460 stable, 2,792 provisional and 3,211
  experimental names, instead of 469, 2,798 and 3,196).
- Regression tests: `ModuleLabelTests` (every `MODULE_STABILITY` module end to
  end: snapshot, fresh snapshot, `_module_labels` and the row in the API
  reference), and `test_labels_equal_the_label_of_the_defining_module`, which
  compares every recorded label with `package_stability(obj.__module__)`.

## Verification evidence

Commands run in the worktree (based on `dea6915b`) with
`PYTHONPATH="src;tests"`.

- Snapshot identity across interpreters: the generator output was written in
  five environments and compared byte for byte (`cmp`, SHA-256): Windows
  Python 3.12.1, Windows Python 3.11.15, and Docker `python:3.11-slim`,
  `python:3.12-slim` and `python:3.13-slim` (Linux). All five files are
  identical (SHA-256 `2c26cbb17afc182b...`, 6,463 names in 38 modules, after
  the review fixes; `468465121cbcb06c...` before them). Before the
  enumeration and float rules, the same comparison showed three differences:
  enumeration class signatures (3.11 against 3.12 and later) and three float
  defaults (Windows against Linux).
- `python -m pytest tests/test_release_evidence.py -q -p no:cacheprovider`:
  64 passed, 67 subtests passed.
- Python 3.11.15 (`python.exe -m unittest test_release_evidence`): 64 tests,
  OK.
- Docker `python:3.11-slim`, `python:3.12-slim`, `python:3.13-slim`
  (`python -m unittest test_release_evidence`, repository mounted read-only):
  64 tests, OK (skipped=2) in each; the two skips are the git tests, because
  the image has no git.
- Detection on real code: with `ddof: int = 0` of `stats.descriptive.variance`
  changed to `1` in the source, `python tools/generate_api_signatures.py
  --check` printed `uncertis.stats.descriptive.variance (stable) changed from
  (values, *, ddof=0) to (values, *, ddof=1)` followed by the deprecation rule
  and exited 1; with the source restored it exited 0. Two further source
  mutations: changing the `nonfinite` default of
  `stats.descriptive.LogWeightAccumulator` (an experimental module without
  `__all__`) is now tolerated (`--check` exit 0; before the label fix it was
  reported as a stable change), and adding a required parameter to the
  provisional, `functools.cache`-wrapped `uq.gauss_hermite_rule` is reported
  (`uncertis.uq.gauss_hermite_rule (provisional) changed from (order) to
  (order, extra)`; before the fix `--check` printed nothing).
- Counts refactor: `repository_counts(root)` of the tool at `dea6915b`
  (`git show dea6915b:tools/build_presentation_data.py`) and of the new tool,
  run on the same tree, are identical (`identical: True`; 13,034 test
  methods at that moment, floors 13000, 3250, 1150, 350).
- `python tools/generate_api_reference.py` then `python -m pytest
  tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py -q -p no:cacheprovider`:
  16 passed. `python -m pytest tests/test_documentation_examples.py -q
  -p no:cacheprovider -k "Readme or verification_floors or links or counts"`
  (the deck-count and README-floor tests that read the changed presentation
  tool): 12 passed (after the review fixes, with the regenerated
  `docs/api-reference.md`).
- Manifest run: `python tools/release_evidence.py --baseline HEAD~3
  --test-log w=<pytest log> --test-log l=<unittest log>` wrote both files; its
  counts were 350 ADRs, 3,276 equations, 1,193 references, 12,988 test
  methods, 36 packages and 6,463 public names, and its stability table 469
  stable, 2,798 provisional and 3,196 experimental names (before this change's
  own ADR and test file were counted, and before the label fix; with it the
  table is 460, 2,792 and 3,211).
- `python -m ruff check` and `python -m ruff format --check` on the three tool
  files and the test file, and `python -m mypy --strict` on the two new tools:
  see the notes file for the exact lines.
