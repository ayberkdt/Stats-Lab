# ADR-0376: The measurement fixtures in the oracle registry

- Status: Accepted (tooling only; no library code changed)
- Date: 2026-12-04

## Context

ADR-0364 added a generated oracle registry (`docs/oracle-registry.json`,
`docs/oracle-coverage.md`) for 23 entries (AF and CALIB fixtures). It said
plainly that the 128 `FX-` measurement fixtures were not in it. They live in a
separate catalogue (`docs/research/measurement-roadmap/data/fixtures.json`,
produced by `tools/compute_fixtures.py` and described in `20_ORACLE_FIXTURES.md`),
and their consumers are spread over many test files. Nothing checked that a
fixture had a test, that the reference kind it claims is one of a fixed set, or
that a test naming an `FX-` identifier was reading a catalogued fixture.

## Decision

The registry gets a new top-level key, `measurement_fixtures`. The 23 existing
`entries` are untouched and keep their digests.

- Catalogue record: path, digest (SHA-256 after CRLF becomes LF), the files
  that read it, the producer script and its import check, the external files
  the records point at, and the regenerate command.
- One record per fixture (128): id, work package, title, catalogue evidence
  class, reference kind, catalogue check, printed-value discrepancy flag, a
  digest of the catalogue record, the source (REF key, location, whether the
  reference entry names that location, the token searched), data files, other
  references, and consumers.
- Reference kind follows the catalogue evidence class: published value
  reproduced is `published_example`, analytic is `closed_form`, independent
  numeric is `cross_route`, plus `secondary_example` and `convention`.
- Each consumer is a `test_*.py` file under `tests` (not the registry test, and
  not `tests/oracle_mutations.py`, which names three fixtures to patch their
  code). A consumer lists its tests, the subset that names the identifier in
  their own text (`named_in_body`; the other tests are attributed because
  their class names it in a docstring or in a helper such as `setUp`), the
  scopes, the assertions, the tolerances and a value link.
- Tolerances are read from the syntax tree and are written as in the tests:
  keyword tolerances, a positional `places`, the default `places=7`, `exact`,
  `bound<=LIMIT` (the sign and the limit of an order assertion), and, for a
  helper of the test file such as `assertStored`, `assertRel` or
  `assertMonteCarlo`, `via NAME: key=value` with the value passed in the call
  (positional or keyword) or else the default of the helper; a helper without
  such a parameter is read from the `rel_tol`/`abs_tol` keywords of an
  `isclose` in its body, or its first order assertion. They are pooled over
  the whole of each listed test: every assertion in the test counts, whichever
  value it checks, so a tolerance may belong to another fixture's assertion in
  the same test. One record (FX-02-SHARED-REF,
  `tests/test_measurement_protocols.py`, helper `assert_matrix_close`, which
  only calls another helper) stays `not resolved`.
- Value link: `stored_file` (the module reads `fixtures.json`, uses the
  identifier as a string constant, and is not the catalogue's own structure
  test `tests/test_measurement_fixture_coverage.py`, which checks a trap note
  and the presence of an output key, not a value), `literal_match` (a number
  written in a test with at least three significant digits equals a stored
  output rounded to those digits), `no_literal_match`, or `file_level_only`.
- Checks: the count is 128; every consumer file and test exists; every kind is
  valid; every hyphenated `FX-` identifier found in the tests is a catalogued
  fixture (an unregistered one is a problem); the catalogue producer imports no
  `uncertis` module and only mpmath, numpy and scipy from outside the standard
  library; the external files are all registered; a changed digest needs
  `--reason` and keeps the old digest in `history`. The command-line check
  strips `history` from every data record, including the catalogue and the
  external files.
- Scanner change: `import_scan` reads a dynamic import with a literal name
  (`__import__("scipy")`, `importlib.import_module("scipy")`) as an import of
  that module; before, it counted as a possible `uncertis` import. For a
  producer declared independent this is looser: `__import__("numpy")` is now
  accepted when numpy is allowed, which is why the catalogue generator's own
  `__import__("scipy")` passes. It is stricter only for a producer declared to
  import `uncertis` whose only dynamic import is a literal name of another
  module. A literal name of a repository module is followed into that module,
  and `__import__("uncertis...")` is still an import of `uncertis`. The AF and
  CALIB results are unchanged (the 23 `entries` are identical to the base).
  Test variants that used literal names now use computed names; new tests cover
  the literal cases, including a repository module.
- Three mutations, one per reference kind that tests can reach: doubled
  Welch-Satterthwaite degrees of freedom (`FX-03-WS`, closed form), Type A
  without the square root (`FX-03-TN1900-E2`, published example), and swapped
  weighted-kappa scheme (`FX-06-KAPPA`, cross route). Each is an in-memory
  patch, matched to existing tests, with a clean control run; a test checks
  that the result changes inside and returns afterwards and that the source
  files are unchanged. The two other kinds (`secondary_example`, `convention`)
  have no mutation.

## Consequences

Registered: 128 fixtures, all with at least one consumer test:
65 published_example, 52 closed_form, 5 cross_route, 4 secondary_example,
2 convention. Consumer links over 304 consumer records: 195 literal_match,
49 no_literal_match, 37 stored_file, 23 file_level_only. Per fixture, the
strongest link is stored_file for 28, literal_match for 93, no_literal_match
for 7 (FX-03-IMPLICIT, FX-03-JCGM101-TOL, FX-07-FRAC-2-4-1, FX-07-DSD-6,
FX-09-PAIRWISE-NONPSD, FX-11-COV-INTERSECTION, FX-12-FISHER-HETERO). The 304
records hold 761 test records, of which 129 are attributed through a class
docstring or helper and do not name the identifier in their own text.

Findings.

1. 29 fixtures carry a printed-value discrepancy flag. The registry records
   only the flag; no check reads the tests for what they assert there. A
   literal match for a flagged fixture can be a printed or counterfactual
   value (FX-06-NIST-NESTED matches the printed 0.0658 in a test that asserts
   the computed value differs from it), so for these fixtures a
   `literal_match` does not show that the recomputed value is the oracle.
2. 65 fixtures have a published source; for 43 the REF entry in
   `docs/references.md` does not name the location the fixture cites
   (for example FX-03-GUM-H1 cites REF-JCGM-100-2008, H.1). The registry
   records this as `location_named_in_reference_entry: false`; it is a gap in
   the reference entries, not in the tests.
3. The registry does not verify that the catalogue evidence class matches the
   source; it records the class. `FX-03-TYPEB` is analytic and has no source,
   which is consistent.
4. Docstring numbers are not compared with the stored outputs: the generator
   skips docstrings, so nothing here supports a statement about them.
5. The JCGM101-MASS and GUM5-EX7 numbers differ in the tests because the tests
   use different inputs; not an inconsistency.
6. Every hyphenated `FX-` identifier in the tests is one of the 128 catalogue
   identifiers, and the table in `20_ORACLE_FIXTURES.md` agrees with the
   catalogue (a test covers this). The existing
   `tests/test_measurement_fixture_coverage.py` checks the same identifier
   coverage; the registry check adds the kind, the consumers and the
   tolerances.
7. The scanner treated `__import__("scipy")` as a possible `uncertis` import
   (changed above).
8. The Q01 ledger row said no fixture is a published reference; 65 are now
   registered as published examples (their reproduction is asserted by tests).
9. Before the follow-up, helper tolerances passed positionally were lost
   (21 calls in 15 fixtures; FX-03-TN1900-E4 passes `1e-3` to `assertRel`,
   whose default is `1e-12`), the `isclose` tolerance inside a helper was
   shown as not resolved (16 records), and the command-line check failed
   after a reasoned refresh of the catalogue digest. All three are fixed and
   tested.
10. Four `mypy --strict` errors in `tests/test_oracle_registry.py` exist at
    the base and are not introduced here.

Not covered. A value link is a syntactic match, not a proof that the test
compares the right quantity. `no_literal_match` and `file_level_only` consumers
may still be sound (they compute the expected value in the test). Tolerances
are pooled per test, not per assertion, and the registry does not judge them.
Test names of the form `test_fx_NN_...` whose text lacks the hyphenated
identifier are not seen by the identifier check. The catalogue class is not
checked against the cited source. Source locations are not read in the cited
documents. No fixture is checked by an independent run here beyond what the
existing tests do. Mutations cover three of five kinds.

## Verification evidence

Commands run at the repository root (base 6edb7b12). The `PYTHONPATH` value
is `src;tests` on Windows and `src:tests` on Linux and macOS.

- `python tools/generate_oracle_registry.py --write`, then
  `python tools/generate_oracle_registry.py` (check mode): exit 0.
- `python -m unittest test_oracle_registry`: 59 tests OK on Python 3.12 and on
  3.11.15.
- Mutation report from `--write`: the three new mutations caught by 1, 1 and
  3 existing tests; the existing ones unchanged.
- `python -m pytest tests/test_documentation_contract.py
  tests/test_architecture.py tests/test_stability.py
  tests/test_release_evidence.py -q -p no:cacheprovider`: 79 passed,
  104 subtests passed in 226.85 s.
- `ruff check` and `ruff format --check` on the changed files: clean.
  `mypy --strict` on the changed files reports only the 4 errors in
  `tests/test_oracle_registry.py` that exist at the base.
- Counts above are read from `docs/oracle-registry.json`.
