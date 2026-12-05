"""Release evidence: the checklist commands, the wheel and the handoff report.

ADR-0463, requirement MR-13-05. ``test_campaign_report`` checks that every
line of ``release-checklist.md`` names something that exists. This module runs
what the lines name:

- the cheap commands (the stored signature snapshot and software bill of
  materials) and the file and test-target checks run in the default tier;
- the expensive commands (lint, types, the benchmark quick run, the release
  evidence manifest, the wheel and sdist build, ``twine check``, the install
  into a clean environment and the smoke tests) run only with
  ``UNCERTIS_SLOW=1`` and are skipped with their reason otherwise;
- the whole-suite command is never run from inside the suite (it would
  run this test again); it is skipped with that reason.

What the wheel contains is read from the built wheel (slow tier) and, in the
default tier, from the source tree and the packaging settings it is built
from. The handoff report of the programme is checked against the checklist
and the ledger: every gate line has a recorded result, no local path or
session wording appears, and no fixture is reported better than the ledger
has it.

Expected values come from routes outside the code under test: the zip and tar
members read with the standard library, the metadata read with ``email``, a
syntax-tree scan of the sources, and the ledger table read as text.
"""

from __future__ import annotations

import ast
import email
import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
RELEASE_DOCS = ROOT / "docs" / "research" / "math-infrastructure-release"
CHECKLIST = RELEASE_DOCS / "release-checklist.md"
REPORT = RELEASE_DOCS / "handoff-report.md"
LEDGER = ROOT / "docs" / "research" / "math-infrastructure-progress.md"
SLOW = os.environ.get("UNCERTIS_SLOW") == "1"

NL = chr(10)
TOKEN = re.compile(r"`(test|command|file): ([^`]+)`")

# How each command of the checklist is run here. A new command in the
# checklist must be added to one of the two tables (the test below fails
# until it is), so no command can sit in the document unexamined.
CHEAP_COMMANDS = frozenset(
    {
        "python tools/generate_api_signatures.py --check",
        "python tools/generate_sbom.py --check",
    }
)
SLOW_COMMANDS = {
    "python tools/release_evidence.py --out-dir <out>": "about three minutes",
    "python tools/ci_test_report.py": "runs this test again (the whole suite)",
    "python -m ruff check .": "needs ruff",
    "python -m mypy src/uncertis": "several minutes, needs mypy",
    "python benchmarks/run.py --quick": "runs the benchmark quick suite",
    "python -m build --outdir <out> .": "needs build and the package index",
    "python -m twine check --strict <out>/*": "needs twine and the built files",
    "python -I tools/smoke_test_wheel.py": "needs the installed wheel",
    "python -I tools/smoke_test_domains.py": "needs the installed wheel",
}


def checklist_rows() -> list[tuple[str, str, str, str]]:
    """Return ``(gate, line id, check, backed by)`` for every checklist row.

    Returns:
        One tuple per row of the checklist table.

    References:
        No mathematical equation is evaluated.

    """
    rows = []
    for line in CHECKLIST.read_text(encoding="utf-8").splitlines():
        if re.match(r"^\| G\d ", line):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            rows.append((cells[0], cells[1], cells[2], cells[3]))
    return rows


def listed(kind: str) -> list[str]:
    """Return the values of every backing token of one kind, in order.

    Args:
        kind: ``"test"``, ``"command"`` or ``"file"``.

    Returns:
        The token values, duplicates kept.

    References:
        No mathematical equation is evaluated.

    """
    return [
        value.strip()
        for *_, backed in checklist_rows()
        for token, value in TOKEN.findall(backed)
        if token == kind
    ]


def run(
    command: str,
    *,
    cwd: Path = ROOT,
    out: Path | None = None,
    timeout: float = 600.0,
) -> subprocess.CompletedProcess[str]:
    """Run a checklist command with this interpreter at ``cwd``.

    The leading ``python`` becomes ``sys.executable``, ``<out>`` becomes
    ``out`` and ``<out>/*`` the files in it, and ``PYTHONPATH`` is the source
    directory of the repository (the package is not installed in the
    interpreter that runs the tests).

    Args:
        command: The command text of the checklist.
        cwd: Working directory.
        out: Replacement for the ``<out>`` placeholder.
        timeout: Seconds before the run is abandoned.

    Returns:
        The completed process, output captured as text.

    References:
        No mathematical equation is evaluated.

    """
    words: list[str] = []
    for word in shlex.split(command):
        if "<out>" in word and out is not None:
            if word.endswith("/*"):
                words.extend(sorted(str(p) for p in out.iterdir()))
            else:
                words.append(word.replace("<out>", str(out)))
        else:
            words.append(word)
    assert words[0] == "python"
    words[0] = sys.executable
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(  # noqa: S603
        words,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
        check=False,
    )


def defined_test_methods(path: Path) -> list[str]:
    """Return ``Class.method`` for every ``test_*`` method of ``TestCase`` classes.

    The module is parsed, not imported, so no test code runs.

    Args:
        path: A test module.

    Returns:
        Qualified names of the test methods.

    References:
        No mathematical equation is evaluated.

    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and any(
            "TestCase" in ast.unparse(base) for base in node.bases
        ):
            found += [
                f"{node.name}.{item.name}"
                for item in node.body
                if isinstance(item, ast.FunctionDef) and item.name.startswith("test")
            ]
    return found


def resource_uses(source: str) -> list[str]:
    """Return the package-resource APIs a module's source names.

    Args:
        source: Python source text.

    Returns:
        Dotted names such as ``importlib.resources`` or ``pkgutil.get_data``.

    References:
        No mathematical equation is evaluated.

    """
    found = []
    for node in ast.walk(ast.parse(source)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] + [
                f"{node.module}.{alias.name}" for alias in node.names
            ]
        elif isinstance(node, ast.Attribute):
            names = [ast.unparse(node)]
        found += [
            n
            for n in names
            if n.startswith(("importlib.resources", "pkg_resources"))
            or n == "pkgutil.get_data"
        ]
    return found


def wheel_member_problems(names: list[str], info: str) -> list[str]:
    """Return what is wrong with the member names of a wheel.

    A wheel holds the two packages, the typing marker, the metadata
    directory ``info`` with both licence files, and no data, test,
    documentation or tooling file.

    Args:
        names: Member names of the wheel.
        info: Name of the metadata directory.

    Returns:
        Problems, empty when the member list is as expected.

    References:
        No mathematical equation is evaluated.

    """
    problems = []
    tops = sorted({name.split("/")[0] for name in names})
    if tops != ["probstat", "uncertis", info]:
        problems.append(f"top-level entries {tops}")
    for name in names:
        if ".claude" in name:
            problems.append(f"tooling directory in {name}")
        if not name.startswith("uncertis/") and any(
            part in {"tests", "docs", "benchmarks", "examples", "formal"}
            for part in name.split("/")
        ):
            problems.append(f"repository directory in {name}")
    for needed in (
        "uncertis/py.typed",
        f"{info}/licenses/LICENSE",
        f"{info}/licenses/LICENSES/JOE-KUO-SOBOL.txt",
    ):
        if needed not in names:
            problems.append(f"missing {needed}")
    extra = [n for n in names if not n.endswith(".py") and ".dist-info/" not in n]
    if extra != ["uncertis/py.typed"]:
        problems.append(f"non-Python members {extra}")
    return problems


class ChecklistTargetTests(unittest.TestCase):
    """Files, test targets and commands of the checklist, run where cheap."""

    def test_every_command_is_classified(self) -> None:
        """A command is run here, or skipped with a reason; none is unlisted."""
        commands = set(listed("command"))
        self.assertTrue(commands)
        known = CHEAP_COMMANDS | set(SLOW_COMMANDS)
        self.assertEqual(sorted(commands - known), [])
        self.assertEqual(sorted(known - commands), [], "a table entry is stale")
        self.assertFalse(CHEAP_COMMANDS & set(SLOW_COMMANDS))

    def test_every_test_target_holds_tests(self) -> None:
        """A listed test file defines at least one test method."""
        targets = sorted(set(listed("test")))
        self.assertGreater(len(targets), 20)
        for target in targets:
            with self.subTest(target=target):
                path = ROOT / target
                self.assertTrue(path.is_file(), target)
                self.assertGreaterEqual(len(defined_test_methods(path)), 1, target)

    def test_every_listed_file_exists_and_is_not_empty(self) -> None:
        """A listed file exists and has content."""
        for target in sorted(set(listed("file"))):
            with self.subTest(target=target):
                path = ROOT / target
                self.assertTrue(path.exists(), target)
                if path.is_file():
                    self.assertGreater(path.stat().st_size, 0, target)
                else:
                    self.assertTrue(any(path.iterdir()), target)

    def test_a_target_without_tests_would_be_seen(self) -> None:
        """Negative control: a module with no test method yields no names."""
        with tempfile.TemporaryDirectory() as folder:
            empty = Path(folder) / "test_none.py"
            empty.write_text(
                "import unittest\n\nclass A(unittest.TestCase):\n    pass\n\n"
                "def test_function():\n    pass\n",
                encoding="utf-8",
            )
            self.assertEqual(defined_test_methods(empty), [])

    def test_cheap_commands_pass(self) -> None:
        """The stored snapshot and bill of materials equal the code, exit 0."""
        for command in sorted(CHEAP_COMMANDS):
            with self.subTest(command=command):
                done = run(command, timeout=240.0)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_the_bill_of_materials_check_fails_on_a_changed_record(self) -> None:
        """Negative control: a stored record that differs gives exit status 1."""
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder)
            shutil.copy(ROOT / "pyproject.toml", copy / "pyproject.toml")
            (copy / "docs").mkdir()
            stored = (ROOT / "docs" / "sbom.cdx.json").read_text(encoding="utf-8")
            (copy / "docs" / "sbom.cdx.json").write_text(
                stored.replace("uncertis", "uncertix", 1), encoding="utf-8"
            )
            script = ROOT / "tools" / "generate_sbom.py"
            done = subprocess.run(  # noqa: S603
                [sys.executable, str(script), "--check", "--root", str(copy)],
                capture_output=True,
                text=True,
                check=False,
                timeout=120.0,
            )
            self.assertEqual(done.returncode, 1, done.stdout + done.stderr)

    def test_the_continuous_run_has_the_wheel_steps(self) -> None:
        """The commands of G5-7 to G5-9 are the steps of the workflow file."""
        workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(
            encoding="utf-8"
        )
        for fragment in ("-m build --outdir", "twine check --strict", "-I "):
            self.assertIn(fragment, workflow)
        self.assertIn("tools/smoke_test_wheel.py", workflow)


class PackagingContentTests(unittest.TestCase):
    """What a wheel will contain, read from the tree and the settings."""

    def test_only_python_files_and_the_typing_marker_are_packaged(self) -> None:
        """No data, test or tooling file sits inside a package directory."""
        extra = []
        for folder in ("uncertis", "probstat"):
            base = ROOT / "src" / folder
            for path in base.rglob("*"):
                if path.is_dir() or "__pycache__" in path.parts:
                    continue
                if path.suffix not in {".py", ".pyc"}:
                    extra.append(path.relative_to(ROOT / "src").as_posix())
        self.assertEqual(extra, ["uncertis/py.typed"])

    def test_no_module_reads_a_packaged_data_file(self) -> None:
        """The wheel needs no data file: no module uses package-resource APIs."""
        offenders = []
        for path in (ROOT / "src").rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            if not re.search(r"resources|pkg_resources|get_data", source):
                continue  # cheap pre-filter: only these files can name the APIs
            hit = resource_uses(source)
            if hit:
                offenders.append(f"{path.relative_to(ROOT).as_posix()}: {hit}")
        self.assertEqual(offenders, [])

    def test_the_resource_scan_sees_the_apis_it_looks_for(self) -> None:
        """Negative control: each way to read a packaged file is found."""
        for source in (
            "import importlib.resources" + NL,
            "from importlib import resources" + NL,
            "from importlib.resources import files" + NL,
            "import pkg_resources" + NL,
            "import pkgutil" + NL + "x = pkgutil.get_data('a', 'b')" + NL,
        ):
            with self.subTest(source=source):
                self.assertTrue(resource_uses(source))
        self.assertEqual(resource_uses("import json" + NL + "import importlib"), [])

    def test_the_wheel_member_check_sees_each_defect(self) -> None:
        """Negative control: each defect of a member list is reported.

        The defects are a data file, a test file, a tooling directory, a
        missing marker or licence, and an extra top-level entry.
        """
        info = "uncertis-1.0.dist-info"
        good = [
            "uncertis/__init__.py",
            "uncertis/py.typed",
            "probstat/__init__.py",
            f"{info}/METADATA",
            f"{info}/licenses/LICENSE",
            f"{info}/licenses/LICENSES/JOE-KUO-SOBOL.txt",
        ]
        self.assertEqual(wheel_member_problems(good, info), [])
        for label, bad in (
            ("data file", good + ["uncertis/core/table.csv"]),
            ("test directory", good + ["tests/test_x.py"]),
            ("tooling directory", good + [".claude/settings.json"]),
            ("no marker", [n for n in good if not n.endswith("py.typed")]),
            ("no licence", [n for n in good if not n.endswith("/LICENSE")]),
            ("extra top level", good + ["other/__init__.py"]),
        ):
            with self.subTest(defect=label):
                self.assertTrue(wheel_member_problems(bad, info))

    def test_packaging_settings(self) -> None:
        """The settings keep tests and tooling out and the licences in."""
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('where = ["src"]', text)
        self.assertRegex(text, r'(?m)^uncertis = \["py\.typed"\]\s*$')
        self.assertIn('license-files = ["LICENSE", "LICENSES/*"]', text)
        manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        self.assertIn("prune tests", manifest)
        self.assertTrue((ROOT / "LICENSE").is_file())
        self.assertTrue((ROOT / "LICENSES" / "JOE-KUO-SOBOL.txt").is_file())

    def test_the_smoke_test_names_files_the_tree_has(self) -> None:
        """Every file the smoke test requires is built from a file that exists."""
        spec = importlib.util.spec_from_file_location(
            "smoke_wheel", ROOT / "tools" / "smoke_test_wheel.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        required = set(module.REQUIRED_FILES)
        self.assertIn("uncertis/py.typed", required)
        for name in required - {"uncertis/py.typed"}:
            base = Path(name).name
            self.assertTrue(
                (ROOT / base).is_file() or (ROOT / "LICENSES" / base).is_file(),
                name,
            )


class DomainSmokeTests(unittest.TestCase):
    """The per-domain smoke script, run against the source tree."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the script."""
        spec = importlib.util.spec_from_file_location(
            "smoke_domains", ROOT / "tools" / "smoke_test_domains.py"
        )
        assert spec is not None and spec.loader is not None
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_every_top_level_package_has_a_call(self) -> None:
        """A directory of ``src/uncertis`` without a call would go unseen."""
        packages = {
            p.name
            for p in (ROOT / "src" / "uncertis").iterdir()
            if p.is_dir() and (p / "__init__.py").is_file()
        }
        called = {check.__name__ for check in self.module.CHECKS}
        self.assertEqual(sorted(packages - called), [])

    def test_the_calls_pass_on_the_source_tree(self) -> None:
        """Exit status 0 with the source tree on the path."""
        done = run("python tools/smoke_test_domains.py", timeout=240.0)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("domain smoke test passed", done.stdout)

    def test_a_failing_call_gives_exit_status_one(self) -> None:
        """Negative control: a wrong result and a raised error are both failures."""

        def wrong() -> str:
            return "wrong value"

        def raising() -> str:
            raise RuntimeError("boom")

        for check in (wrong, raising):
            with self.subTest(check=check.__name__):
                with mock.patch.object(self.module, "CHECKS", (check,)):
                    with mock.patch("builtins.print"):
                        self.assertEqual(self.module.main(), 1)

    def test_the_hand_derived_values(self) -> None:
        """The values the calls compare with follow from the stated formulas."""
        # annuity factor (1 - 1.05^-10) / 0.05, evaluated here from the formula
        self.assertAlmostEqual((1.0 - 1.05**-10) / 0.05, 7.7217349, places=6)
        # Sigma = diag(1, 3): weights proportional to 1 / sigma^2
        precision = (1.0, 1.0 / 3.0)
        total = sum(precision)
        self.assertAlmostEqual(precision[0] / total, 0.75, places=12)
        self.assertAlmostEqual(1.0 / total, 0.75, places=12)


class HandoffReportTests(unittest.TestCase):
    """The completed handoff report of the programme."""

    @classmethod
    def setUpClass(cls) -> None:
        """Read the report, the template and the ledger."""
        cls.text = REPORT.read_text(encoding="utf-8")
        cls.template = (RELEASE_DOCS / "handoff-report-template.md").read_text(
            encoding="utf-8"
        )
        cls.ledger = LEDGER.read_text(encoding="utf-8")

    def test_has_every_section_of_the_template_in_order(self) -> None:
        """The headings of the template, the same numbers, the same order."""
        want = re.findall(r"(?m)^## (\d+\. .+)$", self.template)
        have = re.findall(r"(?m)^## (\d+\. .+)$", self.text)
        self.assertEqual(have, want)

    def test_no_section_is_left_as_a_placeholder(self) -> None:
        """No ``<...>`` template placeholder and no empty section remains."""
        self.assertNotRegex(self.text, r"`<[a-z |]+>`")
        for body in re.split(r"(?m)^## \d+\. .+$", self.text)[1:]:
            self.assertGreater(len(body.strip()), 40)

    def test_gate_rows_copy_the_checklist_and_carry_a_result(self) -> None:
        """Each checklist line is in section 12 with its text and a result."""
        section = self.text.split("## 12. Release gates")[1].split("## 13.")[0]
        rows = {}
        for line in section.splitlines():
            if re.match(r"^\| G\d ", line):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                self.assertEqual(len(cells), 5, line[:60])
                rows[cells[1]] = cells
        want = checklist_rows()
        self.assertEqual(list(rows), [row[1] for row in want])
        for gate, line_id, check, backed in want:
            with self.subTest(line=line_id):
                cells = rows[line_id]
                self.assertEqual(cells[:4], [gate, line_id, check, backed])
                self.assertRegex(cells[4], r"^(exit \d+|not run)\b")

    def test_a_gate_is_not_passed_with_an_unrun_line(self) -> None:
        """Section 12 states the gates that stay open because a line did not run."""
        section = self.text.split("## 12. Release gates")[1].split("## 13.")[0]
        unrun = {
            cells[0]
            for line in section.splitlines()
            if re.match(r"^\| G\d ", line)
            for cells in [[c.strip() for c in line.strip().strip("|").split("|")]]
            if cells[4].startswith("not run")
        }
        for gate in sorted(unrun):
            self.assertRegex(
                section, rf"(?i){re.escape(gate)}[^\n]*(open|not passed)", gate
            )

    def test_no_local_path_session_wording_or_attribution(self) -> None:
        """Repository text names no drive, user path, session or tool author."""
        for pattern in (
            r"[A-Za-z]:[\\/]",
            r"/(Users|home)/",
            r"(?i)\bsession\b",
            r"(?i)\bagent\b",
            r"(?i)\bassistant\b",
            r"(?i)co-authored",
            r"(?i)generated with",
        ):
            with self.subTest(pattern=pattern):
                self.assertNotRegex(self.text, pattern)

    def test_environments_are_named(self) -> None:
        """Section 5 labels results by interpreter and platform."""
        section = self.text.split("## 5. Tests and commands")[1].split("## 6.")[0]
        self.assertRegex(section, r"Python 3\.1[123]")
        self.assertRegex(section, r"Windows")

    def test_fixture_matrix_is_the_ledger_fixtures_and_not_better(self) -> None:
        """Ids as in the ledger; a fixture reported ``pass`` passes in the ledger."""
        section = self.text.split("## 13. Fixture matrix MI-01 to MI-58")[1]
        matrix = {}
        for line in section.splitlines():
            if re.match(r"^\| MI-\d\d ", line):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                self.assertEqual(len(cells), 4, line[:40])
                matrix[cells[0]] = cells
        self.assertEqual(list(matrix), [f"MI-{n:02d}" for n in range(1, 59)])
        ledger = {}
        for line in self.ledger.splitlines():
            if re.match(r"^\| MI-\d\d ", line):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                ledger[cells[0]] = cells[-1]
        allowed = {"pass", "partial", "fail", "skip", "not implemented"}
        for fixture, cells in matrix.items():
            with self.subTest(fixture=fixture):
                self.assertIn(cells[1], allowed)
                self.assertTrue(cells[2] and cells[3])
                if cells[1] == "pass":
                    self.assertEqual(ledger[fixture], "pass")

    def test_the_template_names_the_partial_status(self) -> None:
        """The status vocabulary of the template includes ``partial``."""
        self.assertIn("`partial`", self.template)


@unittest.skipUnless(SLOW, "slow tier: set UNCERTIS_SLOW=1")
class WheelPipelineTests(unittest.TestCase):
    """G5-7 to G5-9: build, metadata, install into a clean environment, smoke."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build the sdist and the wheel from a copy of the sources."""
        if importlib.util.find_spec("build") is None:
            raise unittest.SkipTest("the build package is not installed")
        cls.folder = Path(tempfile.mkdtemp(prefix="uncertis-wheel-"))
        cls.addClassCleanup(shutil.rmtree, cls.folder, ignore_errors=True)
        source = cls.folder / "source"
        source.mkdir()
        for name in (
            "pyproject.toml",
            "README.md",
            "LICENSE",
            "MANIFEST.in",
            "CHANGELOG.md",
            "CITATION.cff",
        ):
            shutil.copy(ROOT / name, source / name)
        shutil.copytree(
            ROOT / "LICENSES", source / "LICENSES", ignore=shutil.ignore_patterns("")
        )
        shutil.copytree(
            ROOT / "src",
            source / "src",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
        )
        cls.out = cls.folder / "dist"
        done = run(
            "python -m build --outdir <out> .", cwd=source, out=cls.out, timeout=900.0
        )
        if done.returncode != 0:
            raise AssertionError(done.stdout + done.stderr)
        cls.wheel = next(cls.out.glob("*.whl"))
        cls.sdist = next(cls.out.glob("*.tar.gz"))

    def test_build_produced_one_wheel_and_one_sdist(self) -> None:
        """Both artifacts exist with the version of the package."""
        import uncertis

        self.assertEqual(len(list(self.out.iterdir())), 2)
        self.assertEqual(
            self.wheel.name, f"uncertis-{uncertis.__version__}-py3-none-any.whl"
        )
        self.assertEqual(self.sdist.name, f"uncertis-{uncertis.__version__}.tar.gz")

    def test_wheel_members(self) -> None:
        """Only the packages, the typing marker and the metadata are inside."""
        import uncertis

        info = f"uncertis-{uncertis.__version__}.dist-info"
        with zipfile.ZipFile(self.wheel) as archive:
            names = archive.namelist()
        self.assertEqual(wheel_member_problems(names, info), [])

    def test_wheel_has_every_module_of_the_source_tree(self) -> None:
        """The modules in the wheel are the modules under ``src``, both ways."""
        with zipfile.ZipFile(self.wheel) as archive:
            inside = {n for n in archive.namelist() if n.endswith(".py")}
        outside = {
            p.relative_to(ROOT / "src").as_posix()
            for p in (ROOT / "src").rglob("*.py")
            if "__pycache__" not in p.parts
        }
        self.assertEqual(sorted(inside ^ outside), [])

    def test_wheel_metadata(self) -> None:
        """Name, version, Python requirement and licence; no required dependency."""
        import uncertis

        with zipfile.ZipFile(self.wheel) as archive:
            raw = archive.read(f"uncertis-{uncertis.__version__}.dist-info/METADATA")
        meta = email.message_from_bytes(raw)
        self.assertEqual(meta["Name"], "uncertis")
        self.assertEqual(meta["Version"], uncertis.__version__)
        self.assertEqual(meta["Requires-Python"], ">=3.11")
        self.assertEqual(meta["License-Expression"], "BSD-3-Clause")
        required = [
            r for r in (meta.get_all("Requires-Dist") or []) if "extra ==" not in r
        ]
        self.assertEqual(required, [])

    def test_sdist_members(self) -> None:
        """The sdist carries the sources and licences, no tests and no tooling dir."""
        with tarfile.open(self.sdist) as archive:
            names = archive.getnames()
        self.assertFalse([n for n in names if ".claude" in n])
        self.assertFalse([n for n in names if "/tests/" in n or "/docs/" in n])
        for needed in ("pyproject.toml", "LICENSE", "README.md", "CHANGELOG.md"):
            self.assertTrue(any(n.endswith("/" + needed) for n in names), needed)

    def test_twine_check(self) -> None:
        """G5-8: the distribution metadata passes the strict check."""
        if importlib.util.find_spec("twine") is None:
            self.skipTest("the twine package is not installed")
        done = run("python -m twine check --strict <out>/*", out=self.out)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(done.stdout.count("PASSED"), 2, done.stdout)

    def test_clean_environment_install_and_smoke_tests(self) -> None:
        """G5-9: install into a new environment and run both smoke scripts."""
        env = self.folder / "env"
        subprocess.run(  # noqa: S603
            [sys.executable, "-m", "venv", str(env)], check=True, timeout=300.0
        )
        scripts = env / ("Scripts" if os.name == "nt" else "bin")
        python = scripts / ("python.exe" if os.name == "nt" else "python")
        install = subprocess.run(  # noqa: S603
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                "--no-input",
                str(self.wheel),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=600.0,
        )
        self.assertEqual(install.returncode, 0, install.stdout + install.stderr)
        for script, marker in (
            ("smoke_test_wheel.py", "smoke test passed"),
            ("smoke_test_domains.py", "domain smoke test passed"),
        ):
            with self.subTest(script=script):
                done = subprocess.run(  # noqa: S603
                    [str(python), "-I", str(ROOT / "tools" / script)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                    timeout=900.0,
                    cwd=self.folder,
                )
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertIn(marker, done.stdout)
                if script == "smoke_test_wheel.py":
                    # it prints where uncertis was imported from: the new env
                    self.assertIn(str(env), done.stdout)


@unittest.skipUnless(SLOW, "slow tier: set UNCERTIS_SLOW=1")
class ExpensiveCommandTests(unittest.TestCase):
    """The expensive commands of G0, G1 and G4, run only in the slow tier."""

    def _run(self, command: str, module: str | None = None) -> None:
        """Run one checklist command and require exit status 0."""
        if command not in SLOW_COMMANDS:
            self.fail(f"{command} is not a listed slow command")
        if module is not None and importlib.util.find_spec(module) is None:
            self.skipTest(f"{module} is not installed ({SLOW_COMMANDS[command]})")
        with tempfile.TemporaryDirectory() as folder:
            done = run(command, out=Path(folder), timeout=1800.0)
        self.assertEqual(done.returncode, 0, done.stdout[-2000:] + done.stderr[-2000:])

    def test_release_evidence_manifest(self) -> None:
        """G0-1: the manifest is written."""
        self._run("python tools/release_evidence.py --out-dir <out>")

    def test_lint(self) -> None:
        """G1-4: ruff finds nothing."""
        self._run("python -m ruff check .", "ruff")

    def test_types(self) -> None:
        """G1-5: mypy finds nothing."""
        self._run("python -m mypy src/uncertis", "mypy")

    def test_quick_benchmarks(self) -> None:
        """G4-4: the quick benchmark suite exits 0 and its files are restored.

        The run rewrites ``benchmarks/results/quick.json`` and
        ``docs/benchmarks.md``; both are put back as they were.
        """
        for relative in ("benchmarks/results/quick.json", "docs/benchmarks.md"):
            path = ROOT / relative
            self.addCleanup(path.write_bytes, path.read_bytes())
        self._run("python benchmarks/run.py --quick")


class WholeSuiteCommandTests(unittest.TestCase):
    """G0-2 is the suite itself."""

    def test_whole_suite_command_is_never_run_from_inside_the_suite(self) -> None:
        """The reason is recorded; running it here would run this test again."""
        command = "python tools/ci_test_report.py"
        self.assertIn(command, SLOW_COMMANDS)
        self.assertIn("again", SLOW_COMMANDS[command])
        self.assertTrue((ROOT / "tools" / "ci_test_report.py").is_file())


if __name__ == "__main__":
    unittest.main()
