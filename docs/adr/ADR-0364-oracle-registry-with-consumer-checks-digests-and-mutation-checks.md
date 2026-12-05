# ADR-0364: Oracle registry with consumer checks, digests and mutation checks

- Status: Accepted (tooling and tests; no library API changes)
- Date: 2026-12-04

## Context

Reference values for the engineering checks live in several places: the
independent producer `tests/engineering_oracles.py` and its consumer
(ADR-0342), consumers that carry their own expected values (AF-04, AF-07,
AF-08, AF-12 and AF-13, ADR-0343 to ADR-0346), three generators under
`tools/oracles/` with their JSON files in `tests/data/` (ADR-0349, ADR-0357,
ADR-0358), an R script with its parity file (`tools/r_oracles/parity.R`,
`tests/data/r_parity.json`), and the stored records of the stochastic
calibration and sequential stopping benchmarks (ADR-0351, ADR-0360). Nothing
listed them together. A fixture could lose its last consumer, a stored file
could change without a visible diff in what it certifies, and a producer that
was meant to be independent could start to import the code it checks, without
any test failing. Nor was it recorded which kind of reference each check
rests on.

The release evidence manifest (ADR-0361) already records a SHA-256 digest of
every benchmark file and the digest taken after `CRLF` becomes `LF`, so that
Windows and Linux checkouts agree. The registry reuses that convention.

No source was read for this change; it is bookkeeping about existing checks.
No equation is added.

## Decision

1. **Registry.** `docs/oracle-registry.json` is built by
   `tools/generate_oracle_registry.py` from hand-written metadata
   (`tools/oracle_registry_metadata.py`) and from facts read in the
   repository. It holds 22 fixtures: AF-01 to AF-15 (the identifiers of
   ADR-0342) and seven stored-data fixtures (`TAIL-DIST-01`, `TAIL-QUANT-01`,
   `BATCH-GAUSS-01`, `RPARITY-01`, `CALIB-SC-01`, `CALIB-SEQ-01`, and
   `CALIB-TL-01` for the stored trace and log-determinant benchmark of
   ADR-0363). ADR-0368 adds `CALIB-MM-01`, so the registry now holds 23
   fixtures and eight stored-data fixtures. ADR-0375 adds the stored-data
   fixture `TAIL-DITHER-01` (24 entries, nine stored-data fixtures), and
   ADR-0376 adds a `measurement_fixtures` section that lists the 128 `FX-`
   measurement fixtures beside the entries. ADR-0380 adds the stored-data fixture
   `CALIB-AI-01` for the adaptive importance sampling calibration records (25
   entries, ten stored-data fixtures). An entry has
   the immutable ID, the estimand, the oracle type tags, the producer, the
   consumers, the stored data files, the tolerance records, the packages, the
   ADR and the regeneration command. Where the code does not show a value the
   entry says `not recorded` (the read level of a published source for every
   acceptance fixture and for R parity, the ADR of the R parity suite, the
   environment recorded in `batch_gaussian_oracles.json`).
2. **Oracle types.** The six types of the specification (`exact_rational`,
   `arbitrary_precision`, `published_reference`, `external_library`,
   `statistical`, `metamorphic`). An entry may carry several tags. Each tag
   after the first needs evidence that the test checks: either that the
   producer function reaches the `decimal` module (by syntax tree), or a text
   token that must occur inside a named test function of a named file (so a
   comparator in another test of the same file does not count). A tag is `optional` when its
   check is skipped without a third-party library, and a statistical tag says
   whether it is replicated. A comparison that the consumer does not make is
   not tagged: the SciPy values stored in the tail oracle file are not
   compared (only their presence is checked), so `TAIL-DIST-01` has no
   external-library tag, and the Monte Carlo checks of AF-09 and AF-11 call no
   library function, so they are not tagged either. No fixture is tagged
   `published_reference`.
3. **Digests.** Each data file carries `sha256_lf`, the SHA-256 of the bytes
   after `CRLF` becomes `LF`, and its size in those bytes. The raw-byte digest
   is not stored, because a Windows checkout changes it. A refresh is a
   reviewed act: `--write` refuses to change the digest of a data file unless
   `--reason TEXT` is given, and then keeps the previous digest and the reason
   in the file record.
4. **Producer independence by syntax tree.** The producer file of a Python
   entry is scanned for an import of `uncertis` at any depth, a relative
   import, a dynamic import call, `eval` or `exec`, and a string constant that
   starts with `uncertis`. Imports that resolve to a file of the repository
   (next to the producer, in `tests`, `tools`, `benchmarks` or the root) are
   followed recursively, so a helper module that imports `uncertis` makes the
   producer fail. The result must equal the `imports_uncertis` that the entry
   declares, in both directions. For a producer declared independent, the
   third-party modules reached must be within its `allowed_third_party` list
   (none for `tests/engineering_oracles.py`, `mpmath` for the quantized and
   batch generators, `mpmath`, `numpy` and `scipy` for the tail generator).
   The modules found and the repository files reached are stored. The R script is declared `not applicable`: it names uncertis
   targets as text labels (167 lines of the script contain the word) and does not call it.
5. **Consumers.** For an acceptance fixture the generator finds the consumers:
   a test file that calls `fixture("AF-NN")` or defines a test named
   `test_af_NN_*`, with the names of those tests. A bare mention of an ID in a
   list does not make a consumer. For a stored-data fixture the consumer files
   are declared and each must contain a stated text (the data file name).
6. **Tolerances.** Each tolerance record states the kind and the value as the
   consumer writes it, together with a source text that must still occur in the
   named file or class. The check fails when the last copy of that text
   disappears. It does not fail when one tolerance is loosened while another
   copy of the same text remains (for example the first of several
   `delta=1e-15` in a file changed to `delta=1e-3`), and it is brittle against
   a reformat of the line. The recorded value is a statement about the
   consumer, to be read with that limit; the check is not a proof that every
   assertion uses it.
7. **Evidence axes and coverage matrix.** `docs/oracle-coverage.md` is
   generated: oracle types by `uncertis` package, then each fixture with the
   axes E1 to E4 of the certification ladder, the data files with digests, the
   unregistered files with a reason, and the mutation outcomes. The rule that
   maps a tag to an axis is stored in the registry: exact and metamorphic to
   E1, arbitrary precision and published reference to E2, external library to
   E3, statistical to E4 only when replicated. An axis that only an optional
   check shows is marked `*`. E0, E5 and E6 are never claimed. Axes are a
   reading of the tags, not a certification rank.
8. **Test.** `tests/test_oracle_registry.py` fails on: an unknown fixture ID
   used by a consumer (checked over every test file, for the `AF-NN` family);
   a registered fixture with no consumer; a duplicate or malformed ID; a data
   file whose digest differs from the registry (the message quotes the
   regeneration command and the registry command); a producer that imports
   `uncertis` where the registry says it does not (directly or through a
   repository module), or imports a third-party module that is not allowed; a
   deleted consumer, tolerance or evidence file (reported, not raised); a tolerance, tag evidence
   or package claim that no longer holds; and a JSON file under `tests/data`
   or `benchmarks/results` that is neither registered nor listed as
   unregistered with a reason. It tests each of these checks on a corrupted
   copy of an entry or on a scratch file, and compares the stored registry and
   the Markdown with what the generator builds now. Seven stored benchmark
   records (performance and benchmark files, with no test that uses them as an
   expected value) are listed as unregistered (eight since ADR-0362 added
   `qoi_covariance.json`).
9. **Mutation checks.** `tests/oracle_mutations.py` installs three defects of
   the specification list in memory with `unittest.mock`, never in the source:
   the log-determinant omitted (`numerics.linalg.log_det_spd` and every `log_det` method
   of the backend and covariance classes return 0.0), the sign of an adjoint
   flipped (the adjoint of `linear_implicit_adjoint` and
   `residual_implicit_adjoint`, and separately the product of `value_and_vjp`),
   and a shared covariance diagonalized (`SourceGraph.covariance` and
   `source_graph_covariance`). Each is run against the matched existing test
   cases, with a control run without the defect that must pass. The outcome is
   stored in the registry (`mutation_checks`), and the test requires that the
   stored failing tests still fail.

## Consequences

- The registry makes visible which fixtures exist, what each rests on, and
  what is not covered. The matrix shows 14 fixtures with an exact or
  closed-form tag, 9 with arbitrary precision, 0 with a published reference,
  3 with an external-library tag (2 of them optional: AF-01 and AF-05;
  `RPARITY-01` is the only firm one; AF-07 has none, because its only NumPy
  comparator is in a test of a 5 by 5 system, not of the AF-07 scalar fixture),
  5 with a statistical tag (3 replicated: AF-13, `CALIB-SC-01` and
  `CALIB-SEQ-01`) and 3 with a metamorphic tag.
- `--check` (no flag) runs the same `validate` as the test and, when the stored
  registry is stale, prints the entries and fields that differ. `--write`
  refuses to write while `validate` reports a problem.
- To register a new benchmark or data file: add an entry to `DATA_ENTRIES` in
  `tools/oracle_registry_metadata.py` if a test compares code with it, or a
  line with the reason to `UNREGISTERED_DATA_FILES` if not, then run
  `python tools/generate_oracle_registry.py --write`. A new `AF-NN` consumer
  needs only the `--write` run.
- Registering a new data file or fixture is a deliberate edit of the metadata
  table, followed by `python tools/generate_oracle_registry.py --write`.
- A reference refresh now has a digest history with a reason in the registry
  diff.
- Not covered: the measurement fixtures `FX-*` and their external data under
  `docs/research/measurement-roadmap/`; the unknown-ID check reads only the
  `AF-NN` family, so a misspelled `TAIL-` or `CALIB-` ID in a consumer is not
  seen (those consumers are declared by file and text, and an ID built at run
  time is not seen); only three of the
  defects of the specification list have a mutation check (no check yet for a
  dropped failed sample, swapped time units, a wrong tail or leakage); the
  optional comparators are skipped without NumPy or SciPy, so an
  environment without them shows no E3 for AF-01 and AF-05; AF-02 and AF-14
  carry single-seed statistical windows and so show no E4; the import scan
  follows static imports only: a module obtained with `importlib` or
  `__import__` under a computed name, a path inserted into `sys.path` at run
  time that leads outside the repository, code run with `exec` from text read
  at run time, and a file that the producer opens and runs are not followed
  (the calls themselves are flagged when written literally), and for R the
  independence is declared without a scan; the unaccounted-file check does
  not look at `docs/research/measurement-roadmap/data/`.
- The omit-logdet count of 14 failing tests includes 4 refusal subtests
  (`test_af_01_indefinite_and_singular_matrices_are_refused`) that fail
  because the patched `log_det_spd` no longer factorizes, not because a
  log-determinant term is missing; the other 10 fail on a zero value.
- The test module takes about 18 to 19 s on Windows (measured below); the
  mutation checks are the larger part, but the split was not measured.

## Verification evidence

Commands run in the worktree (based on `c9a281a4`) with
`PYTHONPATH="src;tests"`.

- `python tools/generate_oracle_registry.py --write` wrote the registry and the
  matrix and exited 0; `python tools/generate_oracle_registry.py` (check) then
  exited 0.
- Registered fixtures by first (primary) type: `exact_rational` 14,
  `arbitrary_precision` 4, `external_library` 1, `statistical` 2. By any tag:
  14, 9, 0, 4, 5 and 3 for exact, arbitrary precision, published reference,
  external library, statistical and metamorphic.
- Mutation outcomes (control run clean in each case; failing tests counted
  without the NumPy and SciPy ones): omit the log-determinant, caught (14
  tests fail in `Af01SpdFactorisationTest`, `Af02SharedCalibrationCovarianceTest`
  and `Af05LinearGaussianPosteriorTest`); flip the adjoint of an implicit
  solve, caught (5 tests in `test_implicit_derivatives`); flip the
  vector-Jacobian product, caught (6 tests in `test_derivative_products`);
  diagonalize the dense covariance of a source graph, caught (9 tests); and
  the structured covariance, caught (7 tests). All five were caught; none
  escaped.
- `python -m pytest tests/test_oracle_registry.py tests/test_documentation_contract.py
  tests/test_architecture.py tests/test_stability.py -q -p no:cacheprovider`:
  43 passed, 13 subtests passed (after the review fixes; 36 passed before).
- Python 3.11.15 (`python.exe -m unittest test_oracle_registry`): 29 tests, OK
  (19.3 s).
- Docker `python:3.12-slim` (`python -m unittest test_oracle_registry
  test_engineering_acceptance_fixtures`, repository mounted read-only):
  103 tests, OK (skipped=2, the NumPy and SciPy comparators), in 41.6 s.
- `python -m ruff check` and `python -m ruff format` on the four new Python
  files: clean; `python -m mypy --strict tools/generate_oracle_registry.py
  tests/oracle_mutations.py`: no issues.
