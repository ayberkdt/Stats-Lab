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
environment each was made in; `foundations.stability` holds the labels.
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
   - `stability`: the label of the package, or of the module that defines the
     name when `MODULE_STABILITY` gives that module another label;
   - `signature` for classes and functions, written as text such as
     `(function, lower, upper, *, method='auto', abs_tol=0.0, ...)`, or
     `type` for a constant.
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
   `compare_snapshots(committed, fresh)` returns one message per removed,
   added or changed name that is stable or provisional in either snapshot.
   A name that is experimental in both is skipped, as is a module whose names
   are all experimental: experimental names carry no compatibility promise.
   The message for a removed or changed stable or provisional name quotes the
   deprecation rule (keep the old name working, wrap it with
   `probstat.foundations.deprecated(since=..., removal=..., alternative=...)`,
   record it in the changelog, ADR-0048, `CONTRIBUTING.md` section 2) and the
   command that regenerates the file. A label change in either direction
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
     the same per top-level directory). A baseline that does not resolve is
     recorded as unresolved, not replaced.
   - `environment`: Python version, implementation, `platform.platform()` and
     machine. No user name, host name, path or environment variable is read.
   - `package`: the version in `pyproject.toml`, the imported
     `probstat.__version__`, whether they agree and whether the import comes
     from the checkout.
   - `counts`: public names, equations, tests, references, ADRs and packages.
     `build_presentation_data.exact_counts` is new and returns the exact
     numbers; `repository_counts` now floors them as before, so the manifest
     and the deck read the repository through the same code. The test count is
     the presentation tool's: test methods defined in classes of
     `tests/test_*.py`, not the cases a runner collects (`count_definitions`
     says so in the file).
   - `stability`: the package and module tables of `foundations.stability` and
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
     as `id`, `title` and `status`, and a count per status. A missing section,
     an empty table or a row without an identifier or status is an error.
   - `test_logs`: for each `--test-log LABEL=PATH` the SHA-256 and size of the
     file and, from its last 60 lines, the format (pytest, unittest or
     unrecognized), the outcome counts, the duration and whether all tests
     passed. An unrecognized log has no verdict (`all_passed` is null); the
     path is not recorded.
5. **What the manifest does not do** is part of the file: it does not run the
   suite or any benchmark, uses no network and states that it is evidence of
   what was checked, not a certification. The Markdown rendering carries the
   same statement.
6. **Nothing in `src/probstat` changes**, so no module registration, export or
   stability entry is needed. `CONTRIBUTING.md` section 2 gained a paragraph on
   regenerating the snapshot.

## Consequences

- Changing, removing or renaming a stable or provisional public name now fails
  `tests/test_release_evidence.py` until the snapshot is regenerated and
  committed, and the message for a removal or change points to the deprecation
  rule. The file therefore shows in a diff, for review, what changed in the
  public surface.
- Not covered: methods of public classes (only the class signature is
  recorded), attributes and fields of dataclasses, return annotations, the
  semantics or numerical output behind a signature, a float default that
  changes below ten digits, and experimental names. Compatibility of
  behaviour is the job of the existing tests; this file guards the call
  signature only.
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
- The test file takes about 16 to 24 seconds on Windows (Python 3.11 and 3.12), nearly all of it
  importing every package (about 11 s on first use) and counting the test
  methods (about 6 s). In a full run the import cost is shared with other
  modules.
- The ledger entry for Q24 should read `partial`, not `verified`: the manifest and the signature snapshot exist and are tested, but
  the cross-platform part of the release checklist (wheel and sdist in a clean
  environment, installed smoke test, extras) and an independent reviewer are
  not covered by this change.

## Verification evidence

Commands run in the worktree (`eng-e21`, based on `dea6915b`) with
`PYTHONPATH="src;tests"`.

- Snapshot identity across interpreters: the generator output was written in
  five environments and compared byte for byte (`cmp`): Windows Python 3.12.1,
  Windows Python 3.11.15, and Docker `python:3.11-slim`, `python:3.12-slim`
  and `python:3.13-slim` (Linux). All five files are identical (SHA-256
  `468465121cbcb06c...`, 6,463 names in 38 modules). Before the enumeration
  and float rules, the same comparison showed three differences: enumeration
  class signatures (3.11 against 3.12 and later) and three float defaults
  (Windows against Linux).
- `python -m pytest tests/test_release_evidence.py -q -p no:cacheprovider`:
  46 passed, 53 subtests passed.
- Python 3.11.15 (`python.exe -m unittest test_release_evidence`): 46 tests,
  OK.
- Docker `python:3.11-slim`, `python:3.12-slim`, `python:3.13-slim`
  (`python -m unittest test_release_evidence`, repository mounted read-only):
  46 tests, OK (skipped=2) in each; the two skips are the git tests, because
  the image has no git.
- Detection on real code: with `ddof: int = 0` of `statistics.variance`
  changed to `1` in the source, `python tools/generate_api_signatures.py
  --check` printed `probstat.statistics.variance (stable) changed from
  (values, *, ddof=0) to (values, *, ddof=1)` followed by the deprecation rule
  and exited 1; with the source restored it exited 0.
- `python tools/generate_api_reference.py` then `python -m pytest
  tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py -q -p no:cacheprovider`:
  16 passed. `python -m pytest tests/test_documentation_examples.py -q
  -p no:cacheprovider -k "Readme or verification_floors or links or counts"`
  (the deck-count and README-floor tests that read the changed presentation
  tool): 12 passed.
- Manifest run: `python tools/release_evidence.py --baseline HEAD~3
  --test-log w=<pytest log> --test-log l=<unittest log>` wrote both files; its
  counts were 350 ADRs, 3,276 equations, 1,193 references, 12,988 test
  methods, 36 packages and 6,463 public names, and its stability table 469
  stable, 2,798 provisional and 3,196 experimental names (before this change's
  own ADR and test file were counted).
- `python -m ruff check` and `python -m ruff format --check` on the three tool
  files and the test file, and `python -m mypy --strict` on the two new tools:
  see the notes file for the exact lines.
