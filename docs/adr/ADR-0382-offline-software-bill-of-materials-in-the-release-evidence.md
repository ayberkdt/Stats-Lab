# ADR-0382: An offline software bill of materials in the release evidence

- Status: Accepted (tooling only; no library code changed)
- Date: 2026-12-04

## Context

ADR-0361 added a release evidence manifest (`tools/release_evidence.py`) and the
CI `package` job builds the sdist and the wheel, runs `twine check --strict` and
smoke-tests the installed wheel. Nothing records, in a machine-readable form,
what the package declares it needs (runtime dependencies and optional extras)
or the digests of the two built files. The progress ledger entry for the
cross-platform release evidence (Q24) lists "no SBOM" as a gap.

A search of the repository for `cyclonedx` and `sbom` before this change found
only that ledger sentence. No schema was in the repository, so the field names
below were read from the official CycloneDX source:

- Source: `schema/bom-1.6.schema.json` of the `CycloneDX/specification`
  repository on GitHub, branch `master`, schema `$id`
  `http://cyclonedx.org/schema/bom-1.6.schema.json` (JSON Schema draft-07),
  specification version 1.6. It was read on 2026-12-04 through a page-fetch
  tool that returns a summary of the text, not the raw file; the first 200000
  of 262666 characters were read. The prose specification and the last part of
  the schema were not read, and the schema was not executed against the record.
  The entry is [REF-CYCLONEDX-BOM-1-6].

Facts read from it and used here: a document requires `bomFormat`
(`"CycloneDX"`) and `specVersion`; `serialNumber`, `version`, `metadata`,
`components` and `dependencies` are optional; `metadata.timestamp` is
optional; a component requires `type` and `name` and allows `bom-ref`,
`version` (a string described as a single version identifier), `purl`,
`scope` (`required`, `optional`, `excluded`), `hashes`, `licenses`,
`description` and `properties`; a hash is `alg` (`SHA-256` among others) and
`content` (hexadecimal); a dependency is `ref` and `dependsOn`; a property is
`name` (required) and `value`; a component of `type` `file` exists.

## Decision

1. **`tools/generate_sbom.py`** builds the record from `pyproject.toml` (read
   with `tomllib`) and, when given paths, from the bytes of the built wheel and
   sdist. It is standard library only, does not import `probstat`, uses no
   network and records no path, user name or host name.
   - `metadata.component`: the package (`name`, `version`, `purl`
     `pkg:pypi/<normalised name>@<version>`, `bom-ref` equal to the purl,
     SPDX `licenses` id from `project.license`, `description`, and the property
     `probstat:requires-python`).
   - One `library` component for each requirement of `project.dependencies`
     (scope `required`; listed in `dependencies[].dependsOn`) and of each
     `project.optional-dependencies` extra (scope `optional`; not in
     `dependsOn`, because the package does not depend on them). Today the
     runtime list is empty, so `dependsOn` is `[]`. `bom-ref` is
     `dependency:runtime:<name>` or `dependency:extra:<extra>:<name>`; the
     same requirement in two extras is two components.
   - CycloneDX `version` holds one version identifier, and a requirement such
     as `numpy>=1.26` is a constraint, not a version. The component therefore
     has no `version`; the constraint is the property
     `probstat:version-constraint`, the extra is `probstat:extra`, an
     environment marker (text, not evaluated) is `probstat:marker`, and the
     requirement as written is `probstat:declared`. The `purl` has no version.
   - With `--wheel` and `--sdist`: one `file` component each, named by its base
     file name, with `hashes` `[{"alg": "SHA-256", "content": ...}]` and the
     property `probstat:artifact-kind`. A path that is not a file is refused
     (`FileNotFoundError`, exit status 2 on the command line); a file name that
     does not contain the package version is refused (`ValueError`).
   - Requirement strings are read by a deliberately small reader: name,
     optional extras in brackets, comma-separated comparison clauses
     (`~=`, `==`, `===`, `!=`, `<=`, `>=`, `<`, `>`) and an optional marker. A
     URL requirement or anything else is refused rather than guessed. The
     fuller grammar of requirement strings was not read.
2. **Reproducible bytes.** Keys are sorted, components are sorted by `bom-ref`,
   properties by name, indentation is two spaces, text is ASCII with one final
   LF. There is no `serialNumber`, and `metadata.timestamp` appears only when
   `--timestamp` supplies it. The output is a function of `pyproject.toml` and
   of the bytes of the given files.
3. **Stored record and check.** `docs/sbom.cdx.json` is the record built
   without artifacts and without a time stamp (`python tools/generate_sbom.py
   --write`). `check_stored` (`python tools/generate_sbom.py --check`, exit 1 on
   a difference) compares it, read with `CRLF` as `LF`, with the text built now,
   as the signature snapshot is compared. The test
   `StoredRecordTests.test_stored_record_is_current` runs it.
4. **Release evidence manifest.** `release_evidence.build_manifest` has the new
   key `sbom` (built by `sbom_record`): `format`, `stored_file`,
   `stored_in_sync`, `stored_problems`, `generated_sha256` (of the LF text built
   now, with the artifact hashes when paths were given), `components` and
   `artifacts` (kind, base name, SHA-256). The command line takes `--wheel` and
   `--sdist`, passes them on and also writes `sbom.cdx.json` into the output
   directory; the Markdown rendering has a section "Software bill of
   materials". `schema` stays 1: a key was added, none was removed or changed.
5. **CI.** The `package` job has one new step after the smoke test: `python
   tools/generate_sbom.py --wheel dist/*.whl --sdist dist/*.tar.gz` (prints the
   record to the job log) and `python tools/generate_sbom.py --check`. The
   workflow stores no artifacts, so nothing is uploaded; there is no network
   step, scanner or new action. The glob must match exactly one file each, or
   argument parsing fails the step.

## Not covered

Vulnerability scanning, lock files and the transitive dependencies of the
optional extras (they are named and constrained, not resolved), signing and
provenance attestations. Validation of the record against the full CycloneDX
schema was not run (no validator was installed or downloaded); the test checks
the field names against the facts listed in the context. A digest in the record
shows that bytes are unchanged and says nothing about who produced them. The
wheel and sdist hashes of a CI run are printed in the job log only; they are
not compared with anything, and the sdist and the wheel of two builds need not
be byte-identical (this change does not make the build reproducible).

## Consequences

- Changing a dependency, an extra, the version, the licence or the description
  in `pyproject.toml` now fails `tests/test_sbom.py` and the CI check until
  `docs/sbom.cdx.json` is regenerated; a release bump therefore touches that
  file too.
- The manifest of ADR-0361 gains a key; a consumer that rejects unknown keys
  would need an update. The existing key test lists it.
- `docs/sbom.cdx.json` is not a release SBOM by itself: it has no artifact
  hashes. The release one is produced from the built files in the job log or
  with `release_evidence.py --wheel --sdist`.

## Verification evidence

Commands run at the repository root (base 88d0ac61), Windows, Python 3.12
unless stated:

- `python -m unittest test_sbom` (with `PYTHONPATH="src;tests"`): `Ran 25 tests`,
  `OK`; the same under Python 3.11.15: `Ran 25 tests`, `OK`.
- `python -m unittest test_release_evidence`: `Ran 65 tests`, `OK`.
- `python tools/generate_sbom.py --check`: exit status 0.
- `python tools/generate_sbom.py --wheel <file> --sdist <file>` on two small
  files named with the package version printed a record whose `file`
  components carry `SHA-256` hashes; the digest of one of them
  (`cbc80bb5...` for the bytes `s\n`) equals `hashlib.sha256(b"s\n")` computed
  separately; the tests hash temporary files of 2.5 MB, empty and short content
  against `hashlib`.
- Independent routes in the tests: the dependency list is compared with
  `tomllib` and a hand-written split of each requirement string; hashes with
  `hashlib`; the workflow with text scans (exactly the two original actions,
  no `curl`, `wget`, scanner or `upload-artifact`).
- `ruff check` and `ruff format` on the new and edited files: clean.
