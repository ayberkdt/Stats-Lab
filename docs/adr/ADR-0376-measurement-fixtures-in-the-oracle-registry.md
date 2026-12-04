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
- Each consumer (a test file) lists its tests, the scopes, the assertions, the
  tolerances as asserted (read from the syntax tree: keyword tolerances,
  positional `places`, the default `places=7`, `exact`, bounds, and the
  tolerance of a helper such as `assertStored`, `assertRel` or
  `assertMonteCarlo` resolved from the same file), and a value link:
  `stored_file` (the module reads `fixtures.json` and uses the id as a string),
  `literal_match` (a number written in a test with at least three significant
  digits equals a stored output rounded to those digits), `no_literal_match`,
  or `file_level_only`.
- Checks: the count is 128; every consumer file and test exists; every kind is
  valid; every `FX-` identifier found in the tests is a catalogued fixture
  (an unregistered one is a problem); the catalogue producer imports no
  `probstat` module and only mpmath, numpy and scipy from outside the standard
  library; the external files are all registered; a changed digest needs
  `--reason` and keeps the old digest in `history`.
- Scanner change: `import_scan` now reads a dynamic import with a literal name
  (`__import__("scipy")`, `importlib.import_module("scipy")`) as an import of
  that module. Before, it was only reported as dynamic. This affects the AF and
  CALIB producer checks only in that they can now be stricter; their results
  are unchanged. Test variants that used literal names now use computed names,
  and a new test covers the literal case.
- Three mutations, one per reference kind that tests can reach: doubled
  Welch-Satterthwaite degrees of freedom (`FX-03-WS`, closed form), Type A
  without the square root (`FX-03-TN1900-E2`, published example), and swapped
  weighted-kappa scheme (`FX-06-KAPPA`, cross route). Each is an in-memory
  patch, matched to existing tests, with a clean control run. The two other
  kinds (`secondary_example`, `convention`) have no mutation.

## Consequences

Registered: 128 fixtures, all with at least one consumer test:
65 published_example, 52 closed_form, 5 cross_route, 4 secondary_example,
2 convention. Consumer links: 195 literal_match, 44 no_literal_match,
42 stored_file, 26 file_level_only, over 307 consumer records. Per fixture, the
strongest link is stored_file for 31, literal_match for 91, no_literal_match
for 6 (FX-03-IMPLICIT, FX-03-JCGM101-TOL, FX-07-FRAC-2-4-1, FX-07-DSD-6,
FX-11-COV-INTERSECTION, FX-12-FISHER-HETERO).

Findings.

1. 29 fixtures carry a printed-value discrepancy flag; the tests treat the
   printed value as a non-oracle there and assert the recomputed value.
2. 65 fixtures have a published source; for 43 the REF entry in
   `docs/references.md` does not name the location the fixture cites
   (for example FX-03-GUM-H1 cites REF-JCGM-100-2008, H.1). The registry
   records this as `location_named_in_reference_entry: false`; it is a gap in
   the reference entries, not in the tests.
3. The registry does not verify that the catalogue evidence class matches the
   source; it records the class. `FX-03-TYPEB` is analytic and has no source,
   which is consistent.
4. Docstring numbers against stored outputs: only rounding-level differences.
5. The JCGM101-MASS and GUM5-EX7 numbers differ in the tests because the tests
   use different inputs; not an inconsistency.
6. Every `FX-` identifier in the tests is one of the 128 catalogue
   identifiers, and the table in `20_ORACLE_FIXTURES.md` agrees with the
   catalogue (a test covers this).
7. The scanner treated `__import__("scipy")` as dynamic only (fixed above).
8. The Q01 ledger row said no fixture is a published reference; 65 now are
   registered as published examples (their reproduction is asserted by tests).

Not covered. Whether a value link is a real comparison is a syntactic match,
not a proof that the test compares the right quantity. `no_literal_match` and
`file_level_only` consumers may still be sound (they compute the expected value
in the test). The tolerances are those written in the tests; the registry does
not judge them. The catalogue class is not checked against the cited source.
Source locations are not read in the cited documents. No fixture is checked
by an independent run here beyond what the existing tests do. Mutations cover
three of five kinds.

## Verification evidence

Run from the worktree with `PYTHONPATH="src;tests"`.

- `python tools/generate_oracle_registry.py` (check mode): exit 0.
- `python -m unittest test_oracle_registry`: 52 tests OK on Python 3.12 and on
  3.11.15.
- Mutation report from `--write`: the three new mutations caught, with 1, 1 and
  3 matching tests; the existing ones unchanged.
- `python -m pytest tests/test_documentation_contract.py
  tests/test_architecture.py tests/test_stability.py -q -p no:cacheprovider`:
  14 passed in 185.97 s.
- `ruff check` and `ruff format --check` on the changed files: clean.
  `mypy` on the changed files reports only the 4 errors in
  `tests/test_oracle_registry.py` that already exist at HEAD.
- Counts above are read from `docs/oracle-registry.json`.
