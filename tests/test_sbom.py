"""The offline software bill of materials (ADR-0382).

Expected values come from routes that do not share code with the generator:
``tomllib`` read and split by hand in the test, ``hashlib`` over temporary
files, a field-name check written from the published schema, and text scans of
the workflow file.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
    "project"
]["version"]


def _load_tool(name: str) -> ModuleType:
    """Import ``tools/<name>.py`` as a module."""
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SBOM = _load_tool("generate_sbom")
EVIDENCE = _load_tool("release_evidence")

COMPONENT_KEYS = {
    "bom-ref",
    "description",
    "hashes",
    "licenses",
    "name",
    "properties",
    "purl",
    "scope",
    "type",
    "version",
}
HASH_ALGS = {
    "MD5",
    "SHA-1",
    "SHA-256",
    "SHA-384",
    "SHA-512",
    "SHA3-256",
    "SHA3-384",
    "SHA3-512",
    "BLAKE2b-256",
    "BLAKE2b-384",
    "BLAKE2b-512",
    "BLAKE3",
}
HASH_CONTENT = re.compile(r"^[a-f0-9]{64}$")


def _project() -> dict[str, object]:
    """Return the ``[project]`` table of the repository's ``pyproject.toml``."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project: dict[str, object] = data["project"]
    return project


def _make_root(directory: Path, pyproject: str) -> Path:
    """Write a ``pyproject.toml`` into ``directory`` and return it."""
    (directory / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    return directory


SYNTHETIC = """\
[project]
name = "Demo_Package"
version = "1.2.3"
description = "demo"
requires-python = ">=3.11"
license = "MIT"
dependencies = ["Foo.Bar >= 1.0, <2 ; python_version < '3.12'", "plain"]

[project.optional-dependencies]
alpha = ["numpy>=1.26"]
beta = ["numpy~=1.26", "zlib-thing[extra1,extra2]==2.0"]
"""


class RequirementParsingTests(unittest.TestCase):
    """Reading requirement strings."""

    def test_accepted_forms(self) -> None:
        """Name, constraint and marker are split as written by hand."""
        cases = {
            "numpy>=1.26": ("numpy", ">=1.26", ""),
            "ruff>=0.6,<0.17": ("ruff", ">=0.6,<0.17", ""),
            "pytest >= 8.0 , != 8.1": ("pytest", ">=8.0,!=8.1", ""),
            "plain": ("plain", "", ""),
            "a[x,y]==1.0": ("a", "==1.0", ""),
            "b>1; sys_platform == 'win32'": ("b", ">1", "sys_platform == 'win32'"),
        }
        for text, (name, constraint, marker) in cases.items():
            with self.subTest(text=text):
                got = SBOM.parse_requirement(text)
                self.assertEqual(
                    (got["name"], got["constraint"], got["marker"]),
                    (name, constraint, marker),
                )

    def test_unsupported_forms_are_refused(self) -> None:
        """A URL requirement and garbage are not guessed at."""
        for text in ("pkg @ https://example.invalid/x.whl", "numpy>=", "!!", ""):
            with self.subTest(text=text), self.assertRaises(ValueError):
                SBOM.parse_requirement(text)

    def test_malformed_version_extras_and_markers_are_refused(self) -> None:
        """Forms that are not valid requirement strings are not passed on."""
        for text in (
            "numpy>=1.*",
            "numpy~=1",
            "numpy>=abc",
            "numpy[a b]>=1",
            "numpy[]>=1",
            "numpy>=1.0;",
            "numpy>=1;python_version<'3.12';extra",
            "numpy>=1,",
            "numpy>=1 numpy<2",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                SBOM.parse_requirement(text)

    def test_star_and_compatible_release_forms_are_accepted(self) -> None:
        """``==1.*`` and ``~=1.2`` are valid and kept."""
        self.assertEqual(SBOM.parse_requirement("x==1.*")["constraint"], "==1.*")
        self.assertEqual(SBOM.parse_requirement("x~=1.2")["constraint"], "~=1.2")

    def test_name_normalisation(self) -> None:
        """Runs of ``-``, ``_`` and ``.`` become one ``-``; case folds."""
        self.assertEqual(SBOM.normalise_name("Foo.Bar__baz-Qux"), "foo-bar-baz-qux")


class ContentTests(unittest.TestCase):
    """What the record lists, against ``pyproject.toml`` read by ``tomllib``."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build the record once."""
        cls.sbom = SBOM.build_sbom(ROOT)

    def test_own_component(self) -> None:
        """The package, its version and its licence."""
        project = _project()
        own = self.sbom["metadata"]["component"]
        self.assertEqual(own["name"], project["name"])
        self.assertEqual(own["version"], project["version"])
        self.assertEqual(own["licenses"], [{"license": {"id": project["license"]}}])
        purl = f"pkg:pypi/{str(project['name']).lower()}@{project['version']}"
        self.assertEqual(own["purl"], purl)
        self.assertEqual(own["bom-ref"], purl)

    def test_runtime_dependencies_and_extras_equal_pyproject(self) -> None:
        """Every declared requirement is listed once, with its constraint."""
        project = _project()
        runtime = project["dependencies"]
        extras = project["optional-dependencies"]
        assert isinstance(runtime, list) and isinstance(extras, dict)

        def norm(text: str) -> str:
            name = re.split(r"[<>=!~\s\[;]", text)[0]
            return re.sub(r"[-_.]+", "-", name).lower()

        expected = [("runtime", norm(t), t) for t in runtime]
        for extra, texts in extras.items():
            expected += [(extra, norm(t), t) for t in texts]
        found = []
        for comp in self.sbom["components"]:
            if comp["type"] != "library":
                continue
            props = {p["name"]: p["value"] for p in comp["properties"]}
            where = props.get("probstat:extra", "runtime")
            found.append((where, comp["name"], props["probstat:declared"]))
            constraint = re.sub(r"^[A-Za-z0-9._-]+", "", props["probstat:declared"])
            self.assertEqual(props.get("probstat:version-constraint", ""), constraint)
            self.assertEqual(
                comp["scope"], "required" if where == "runtime" else "optional"
            )
        self.assertEqual(sorted(found), sorted(expected))

    def test_core_has_no_runtime_dependency(self) -> None:
        """The core is standard library only, so nothing is depended on."""
        self.assertEqual(_project()["dependencies"], [])
        [edge] = self.sbom["dependencies"]
        self.assertEqual(edge["dependsOn"], [])
        self.assertEqual(edge["ref"], self.sbom["metadata"]["component"]["bom-ref"])

    def test_field_names_follow_the_published_schema(self) -> None:
        """Only keys the CycloneDX 1.6 component object allows, valid values."""
        self.assertEqual(self.sbom["bomFormat"], "CycloneDX")
        self.assertEqual(self.sbom["specVersion"], "1.6")
        self.assertEqual(self.sbom["version"], 1)
        self.assertLessEqual(
            set(self.sbom),
            {
                "bomFormat",
                "specVersion",
                "version",
                "metadata",
                "components",
                "dependencies",
            },
        )
        self.assertLessEqual(set(self.sbom["metadata"]), {"component", "timestamp"})
        refs = []
        for comp in [*self.sbom["components"], self.sbom["metadata"]["component"]]:
            self.assertLessEqual(set(comp), COMPONENT_KEYS)
            self.assertIn(comp["type"], {"library", "file"})
            self.assertIn("name", comp)
            if comp["type"] == "file":
                self.assertNotIn("scope", comp)
                for item in comp["hashes"]:
                    self.assertEqual(set(item), {"alg", "content"})
                    self.assertIn(item["alg"], HASH_ALGS)
            elif comp is not self.sbom["metadata"]["component"]:
                self.assertIn(comp["scope"], {"required", "optional"})
            for choice in comp.get("licenses", []):
                self.assertEqual(len(choice), 1)
                self.assertIn(next(iter(choice)), {"license", "expression"})
                if "license" in choice:
                    self.assertEqual(len(choice["license"]), 1)
                    self.assertIn(next(iter(choice["license"])), {"id", "name"})
            for prop in comp.get("properties", []):
                self.assertEqual(set(prop), {"name", "value"})
            refs.append(comp["bom-ref"])
        self.assertEqual(len(refs), len(set(refs)))

    def test_synthetic_runtime_dependency(self) -> None:
        """A runtime dependency is required and depended on; an extra is not."""
        with tempfile.TemporaryDirectory() as directory:
            root = _make_root(Path(directory), SYNTHETIC)
            sbom = SBOM.build_sbom(root)
        by_ref = {c["bom-ref"]: c for c in sbom["components"]}
        marker = "python_version < '3.12'"
        foo_ref = (
            "dependency:runtime:foo-bar#"
            + hashlib.sha256(marker.encode()).hexdigest()[:8]
        )
        self.assertEqual(
            sorted(by_ref),
            sorted(
                [
                    "dependency:extra:alpha:numpy",
                    "dependency:extra:beta:numpy",
                    "dependency:extra:beta:zlib-thing",
                    foo_ref,
                    "dependency:runtime:plain",
                ]
            ),
        )
        foo = by_ref[foo_ref]
        props = {p["name"]: p["value"] for p in foo["properties"]}
        self.assertEqual(props["probstat:version-constraint"], ">=1.0,<2")
        self.assertEqual(props["probstat:marker"], "python_version < '3.12'")
        self.assertEqual(foo["scope"], "required")
        self.assertEqual(
            sbom["dependencies"],
            [
                {
                    "dependsOn": sorted([foo_ref, "dependency:runtime:plain"]),
                    "ref": "pkg:pypi/demo-package@1.2.3",
                }
            ],
        )
        beta = {
            p["name"]: p["value"]
            for p in by_ref["dependency:extra:beta:numpy"]["properties"]
        }
        self.assertEqual(beta["probstat:version-constraint"], "~=1.26")


class LicenceAndMarkerTests(unittest.TestCase):
    """Licence shapes and one name split over several markers."""

    def _licences(self, line: str) -> object:
        """Return ``licenses`` of the package component for a licence line."""
        with tempfile.TemporaryDirectory() as directory:
            text = SYNTHETIC.replace('license = "MIT"', line)
            root = _make_root(Path(directory), text)
            own = SBOM.build_sbom(root)["metadata"]["component"]
        return own.get("licenses")

    def test_single_identifier_is_an_id(self) -> None:
        """One identifier goes to ``license.id``."""
        self.assertEqual(
            self._licences('license = "BSD-3-Clause"'),
            [{"license": {"id": "BSD-3-Clause"}}],
        )

    def test_expressions_are_expressions(self) -> None:
        """A space, a parenthesis or a LicenseRef makes an ``expression``."""
        for text in ("MIT OR Apache-2.0", "(MIT)", "LicenseRef-x", "GPL-2.0+"):
            with self.subTest(text=text):
                self.assertEqual(
                    self._licences(f'license = "{text}"'), [{"expression": text}]
                )

    def test_licence_table_is_not_recorded(self) -> None:
        """A ``license`` table has no record, and no key is invented."""
        self.assertIsNone(self._licences('license = {text = "MIT"}'))

    def test_same_name_over_markers_gives_distinct_components(self) -> None:
        """Two markers give two components; a repeated one is refused."""
        both = (
            "[\"numpy>=1.26; python_version<'3.12'\", "
            "\"numpy>=2; python_version>='3.12'\"]"
        )
        text = SYNTHETIC.replace('["numpy>=1.26"]', both)
        with tempfile.TemporaryDirectory() as directory:
            root = _make_root(Path(directory), text)
            sbom = SBOM.build_sbom(root)
            again = SBOM.build_sbom(root)
        refs = [
            c["bom-ref"]
            for c in sbom["components"]
            if c["bom-ref"].startswith("dependency:extra:alpha:numpy")
        ]
        self.assertEqual(len(refs), 2)
        self.assertEqual(len(set(refs)), 2)
        self.assertEqual(sbom, again)
        twice = SYNTHETIC.replace('["numpy>=1.26"]', '["numpy>=1.26", "numpy>=1.26"]')
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                SBOM.build_sbom(_make_root(Path(directory), twice))


class DeterminismTests(unittest.TestCase):
    """The same inputs give the same bytes."""

    def test_two_builds_are_byte_identical(self) -> None:
        """No time stamp and no serial number by default."""
        one = SBOM.render_json(SBOM.build_sbom(ROOT))
        two = SBOM.render_json(SBOM.build_sbom(ROOT))
        self.assertEqual(one, two)
        data = json.loads(one)
        self.assertNotIn("serialNumber", data)
        self.assertNotIn("timestamp", data["metadata"])
        self.assertTrue(one.endswith("}\n") and "\r" not in one)
        self.assertTrue(one.isascii())

    def test_timestamp_only_when_supplied(self) -> None:
        """The supplied text is recorded as given."""
        data = SBOM.build_sbom(ROOT, timestamp="2026-12-04T00:00:00Z")
        self.assertEqual(data["metadata"]["timestamp"], "2026-12-04T00:00:00Z")

    def test_timestamp_must_be_an_rfc3339_date_time(self) -> None:
        """Other text is refused; offsets and fractions are accepted."""
        for good in ("2026-12-04T00:00:00Z", "2026-12-04T01:02:03.5+01:00"):
            with self.subTest(good=good):
                data = SBOM.build_sbom(ROOT, timestamp=good)
                self.assertEqual(data["metadata"]["timestamp"], good)
        for bad in (
            "yesterday",
            "2026-12-04",
            "2026-13-01T00:00:00Z",
            "2026-12-04 00:00:00Z",
            "2026-12-04T00:00:00z",
            "2026-12-04T00:00:00",
            "",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SBOM.build_sbom(ROOT, timestamp=bad)

    def test_no_path_leaks(self) -> None:
        """Neither the checkout path nor a temporary directory is recorded."""
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / f"probstat_library-{VERSION}-py3-none-any.whl"
            wheel.write_bytes(b"w")
            text = SBOM.render_json(SBOM.build_sbom(ROOT, wheel=wheel))
            self.assertNotIn(directory.replace("\\", "/"), text.replace("\\\\", "/"))
        self.assertNotIn(str(ROOT).replace("\\", "/"), text.replace("\\\\", "/"))


class ArtifactHashTests(unittest.TestCase):
    """Hashes of the built wheel and sdist."""

    def test_hashes_equal_hashlib(self) -> None:
        """A file larger than the read block is hashed correctly."""
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / f"probstat_library-{VERSION}-py3-none-any.whl"
            sdist = Path(directory) / f"probstat_library-{VERSION}.tar.gz"
            wheel_bytes = bytes(range(256)) * 10_000 + b"tail"
            sdist_bytes = b""
            wheel.write_bytes(wheel_bytes)
            sdist.write_bytes(sdist_bytes)
            sbom = SBOM.build_sbom(ROOT, wheel=wheel, sdist=sdist)
        files = {c["name"]: c for c in sbom["components"] if c["type"] == "file"}
        self.assertEqual(set(files), {wheel.name, sdist.name})
        self.assertEqual(
            files[wheel.name]["hashes"],
            [{"alg": "SHA-256", "content": hashlib.sha256(wheel_bytes).hexdigest()}],
        )
        self.assertEqual(
            files[sdist.name]["hashes"][0]["content"], hashlib.sha256(b"").hexdigest()
        )
        for comp in files.values():
            self.assertRegex(comp["hashes"][0]["content"], HASH_CONTENT)
            self.assertEqual(comp["bom-ref"], f"file:{comp['name']}")

    def test_changing_a_byte_changes_only_that_hash(self) -> None:
        """The digest follows the content."""
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / f"x-{VERSION}-py3-none-any.whl"
            wheel.write_bytes(b"a")
            first = SBOM.build_sbom(ROOT, wheel=wheel)
            wheel.write_bytes(b"b")
            second = SBOM.build_sbom(ROOT, wheel=wheel)
        self.assertNotEqual(first, second)
        strip = lambda s: [c for c in s["components"] if c["type"] != "file"]  # noqa: E731
        self.assertEqual(strip(first), strip(second))

    def test_missing_artifact_is_refused(self) -> None:
        """A missing path, a directory and a foreign version are not skipped."""
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / f"x-{VERSION}.tar.gz"
            with self.assertRaises(FileNotFoundError):
                SBOM.build_sbom(ROOT, sdist=missing)
            folder = Path(directory) / f"d-{VERSION}"
            folder.mkdir()
            with self.assertRaises(FileNotFoundError):
                SBOM.build_sbom(ROOT, wheel=folder)
            other = Path(directory) / "x-9.9.9.tar.gz"
            other.write_bytes(b"z")
            with self.assertRaises(ValueError):
                SBOM.build_sbom(ROOT, sdist=other)

    def test_version_is_matched_by_field_not_substring(self) -> None:
        """``10.27.01`` is not ``0.27.0``; normalised spellings are equal."""
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            bad = folder / "probstat_library-10.27.01-py3-none-any.whl"
            bad.write_bytes(b"x")
            with self.assertRaises(ValueError):
                SBOM.build_sbom(ROOT, wheel=bad)
            odd = folder / "probstat_library-0.27.0-1-py3-none-any.whl"
            odd.write_bytes(b"x")
            SBOM.build_sbom(ROOT, wheel=odd)  # build tag is a separate field
            short = folder / f"probstat_library-{VERSION}.whl"
            short.write_bytes(b"x")
            with self.assertRaises(ValueError):
                SBOM.build_sbom(ROOT, wheel=short)
            sdist_bad = folder / "probstat_library-10.27.01.tar.gz"
            sdist_bad.write_bytes(b"x")
            with self.assertRaises(ValueError):
                SBOM.build_sbom(ROOT, sdist=sdist_bad)
            noname = folder / f"{VERSION}.tar.gz"
            noname.write_bytes(b"x")
            with self.assertRaises(ValueError):
                SBOM.build_sbom(ROOT, sdist=noname)

    def test_normalised_spelling_of_the_version_is_accepted(self) -> None:
        """Setuptools writes ``1.0rc1`` for ``1.0-rc1``; an epoch is refused."""
        text = SYNTHETIC.replace('version = "1.2.3"', 'version = "1.0-rc1"')
        with tempfile.TemporaryDirectory() as directory:
            root = _make_root(Path(directory), text)
            good = Path(directory) / "demo_package-1.0rc1.tar.gz"
            good.write_bytes(b"s")
            sbom = SBOM.build_sbom(root, sdist=good)
            self.assertEqual(sbom["metadata"]["component"]["version"], "1.0-rc1")
            other = Path(directory) / "demo_package-1.0rc2.tar.gz"
            other.write_bytes(b"s")
            with self.assertRaises(ValueError):
                SBOM.build_sbom(root, sdist=other)
            epoch = Path(directory) / "demo_package-1!1.0rc1.tar.gz"
            epoch.write_bytes(b"s")
            with self.assertRaises(ValueError):
                SBOM.build_sbom(root, sdist=epoch)

    def test_command_line_refuses_with_status_2(self) -> None:
        """The CLI prints the reason on stderr and writes nothing to stdout."""
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = SBOM.main(["--wheel", str(ROOT / "no-such-file.whl")])
        self.assertEqual(status, 2)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("refused", err.getvalue())


class StoredRecordTests(unittest.TestCase):
    """The stored record equals the generator output (like the signature snapshot)."""

    def test_stored_record_is_current(self) -> None:
        """No difference between ``docs/sbom.cdx.json`` and a fresh build."""
        self.assertEqual(SBOM.check_stored(ROOT), [])
        stored = (ROOT / SBOM.STORED).read_bytes().decode("utf-8")
        self.assertEqual(
            stored.replace("\r\n", "\n"), SBOM.render_json(SBOM.build_sbom(ROOT))
        )

    def test_check_stored_reports_stale_missing_and_crlf(self) -> None:
        """A changed version or a missing file is reported; CRLF is read as LF."""
        with tempfile.TemporaryDirectory() as directory:
            root = _make_root(Path(directory), SYNTHETIC)
            self.assertEqual(len(SBOM.check_stored(root)), 1)
            (root / "docs").mkdir()
            stored = root / SBOM.STORED
            stored.write_bytes(SBOM.render_json(SBOM.build_sbom(root)).encode())
            self.assertEqual(SBOM.check_stored(root), [])
            stored.write_bytes(stored.read_bytes().replace(b"\n", b"\r\n"))
            self.assertEqual(SBOM.check_stored(root), [])
            _make_root(root, SYNTHETIC.replace("1.2.3", "1.2.4"))
            [message] = SBOM.check_stored(root)
            self.assertIn("generate_sbom.py --write", message)

    def test_check_flag_exit_status(self) -> None:
        """``--check`` exits 0 on the repository and 1 on a stale copy."""
        with redirect_stdout(io.StringIO()):
            self.assertEqual(SBOM.main(["--check"]), 0)
        with tempfile.TemporaryDirectory() as directory:
            root = _make_root(Path(directory), SYNTHETIC)
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(SBOM.main(["--root", str(root), "--check"]), 1)
            self.assertIn("generate_sbom.py --write", out.getvalue())
            with redirect_stdout(io.StringIO()):
                self.assertEqual(SBOM.main(["--root", str(root), "--write"]), 0)
                self.assertEqual(SBOM.main(["--root", str(root), "--check"]), 0)
            self.assertEqual(
                (root / SBOM.STORED).read_bytes(),
                SBOM.render_json(SBOM.build_sbom(root)).encode("ascii"),
            )

    def test_out_writes_the_exact_lf_bytes(self) -> None:
        """``--out`` writes the bytes of ``render_json``, with no CR."""
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "record.json"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(SBOM.main(["--out", str(target)]), 0)
            data = target.read_bytes()
        self.assertEqual(data, SBOM.render_json(SBOM.build_sbom(ROOT)).encode())
        self.assertNotIn(b"\r", data)

    def test_stdout_bytes_equal_render_json(self) -> None:
        """The stdout route writes the same bytes on every platform."""
        done = subprocess.run(
            [sys.executable, "-I", str(ROOT / "tools" / "generate_sbom.py")],
            capture_output=True,
            check=True,
            cwd=tempfile.gettempdir(),
        )
        self.assertEqual(
            done.stdout, SBOM.render_json(SBOM.build_sbom(ROOT)).encode("ascii")
        )
        self.assertNotIn(b"\r", done.stdout)

    def test_bad_timestamp_is_refused_on_the_command_line(self) -> None:
        """Status 2 and nothing on stdout."""
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = SBOM.main(["--timestamp", "yesterday"])
        self.assertEqual((status, out.getvalue()), (2, ""))
        self.assertIn("RFC 3339", err.getvalue())


class ReleaseEvidenceTests(unittest.TestCase):
    """The record in the release evidence manifest."""

    def test_sbom_record_without_artifacts(self) -> None:
        """Stored file in sync, digest of the LF text, no artifact."""
        record = EVIDENCE.sbom_record(ROOT)
        text = SBOM.render_json(SBOM.build_sbom(ROOT))
        self.assertEqual(record["format"], "CycloneDX 1.6 JSON")
        self.assertTrue(record["stored_in_sync"])
        self.assertEqual(record["stored_problems"], [])
        self.assertEqual(record["stored_file"], "docs/sbom.cdx.json")
        self.assertEqual(
            record["generated_sha256"], hashlib.sha256(text.encode()).hexdigest()
        )
        self.assertEqual(record["artifacts"], [])
        self.assertEqual(record["components"], len(json.loads(text)["components"]))

    def test_sbom_record_with_artifacts(self) -> None:
        """The artifact digests equal ``hashlib``; the stored file is unaffected."""
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / f"p-{VERSION}-py3-none-any.whl"
            wheel.write_bytes(b"wheel bytes")
            record = EVIDENCE.sbom_record(ROOT, wheel=wheel)
        self.assertEqual(
            record["artifacts"],
            [
                {
                    "kind": "wheel",
                    "name": wheel.name,
                    "sha256": hashlib.sha256(b"wheel bytes").hexdigest(),
                }
            ],
        )
        self.assertTrue(record["stored_in_sync"])

    def test_stale_stored_record_shows_in_the_manifest_record(self) -> None:
        """A stored file that is out of date is reported, not hidden."""
        with tempfile.TemporaryDirectory() as directory:
            root = _make_root(Path(directory), SYNTHETIC)
            record = EVIDENCE.sbom_record(root)
        self.assertFalse(record["stored_in_sync"])
        self.assertEqual(len(record["stored_problems"]), 1)

    def test_manifest_has_the_key_and_the_markdown_section(self) -> None:
        """``build_manifest`` carries ``sbom`` and the rendering shows it."""
        record = EVIDENCE.sbom_record(ROOT)
        manifest = {
            "statement": "s",
            "generated_utc": "t",
            "git": {"sha": "x", "dirty_paths": 0, "baseline": None},
            "environment": {
                "python": "3",
                "implementation": "i",
                "platform": "p",
                "machine": "m",
            },
            "package": {"pyproject": "1", "imported": "1", "consistent": True},
            "counts": {},
            "stability": {"packages": {}, "names": {}},
            "benchmark_results": [],
            "ledger_queue": {"by_status": {}, "items": []},
            "sbom": record,
            "test_logs": [],
            "not_done": [],
        }
        markdown = EVIDENCE.render_markdown(manifest)
        self.assertIn("## Software bill of materials", markdown)
        self.assertIn(record["generated_sha256"], markdown)


class WorkflowTests(unittest.TestCase):
    """Structure of the ``package`` job (the file is only read)."""

    @classmethod
    def setUpClass(cls) -> None:
        """Read the workflow text."""
        text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        cls.text = text.replace("\r\n", "\n")
        start = cls.text.index("\n  package:\n")
        cls.job = cls.text[start:]

    def test_package_job_generates_the_record_from_the_built_files(self) -> None:
        """One step runs the generator with the wheel and the sdist."""
        steps = re.split(r"\n      - ", self.job)
        [step] = [s for s in steps if "generate_sbom.py" in s and "--wheel" in s]
        self.assertIn("--wheel dist/*.whl", step)
        self.assertIn("--sdist dist/*.tar.gz", step)
        self.assertIn("generate_sbom.py --check", step)
        self.assertNotIn("uses:", step)
        self.assertIn("set -euo pipefail", step)
        self.assertNotIn("continue-on-error", step)
        self.assertNotIn("||", step)
        self.assertNotIn("shell:", step)
        names = [
            line.strip()[len("- name: ") :]
            for line in self.job.splitlines()
            if line.strip().startswith("- name: ")
        ]
        self.assertLess(
            names.index("Build sdist and wheel"),
            names.index("Print the software bill of materials of the built artifacts"),
        )
        self.assertEqual(
            names[-1], "Print the software bill of materials of the built artifacts"
        )

    def test_no_network_scanner_or_new_action(self) -> None:
        """The workflow gains no new action, upload or scanner."""
        uses = set(re.findall(r"uses: (\S+)", self.text))
        self.assertEqual(uses, {"actions/checkout@v7", "actions/setup-python@v7"})
        for word in ("curl", "wget", "pip-audit", "trivy", "grype", "upload-artifact"):
            self.assertNotIn(word, self.text)

    def test_generator_imports_only_the_standard_library(self) -> None:
        """No ``import probstat`` and no third-party import in the tool."""
        source = (ROOT / "tools" / "generate_sbom.py").read_text(encoding="utf-8")
        imported = set(re.findall(r"^(?:from|import) (\w+)", source, flags=re.M))
        self.assertLessEqual(
            imported,
            {
                "__future__",
                "argparse",
                "hashlib",
                "json",
                "re",
                "sys",
                "tomllib",
                "collections",
                "datetime",
                "pathlib",
                "typing",
            },
        )


if __name__ == "__main__":
    unittest.main()
