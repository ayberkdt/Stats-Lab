"""The public signature snapshot and the release evidence manifest (ADR-0361).

Expected values come from routes that do not share code with the tools:
``hashlib`` over the files, a line scan of the ledger and the test files,
hand-written signature texts and synthetic logs, and mutations of a copy of
the committed snapshot.
"""

from __future__ import annotations

import copy
import enum
import getpass
import hashlib
import importlib
import importlib.util
import inspect
import json
import platform
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_PATH = ROOT / "docs" / "api-signatures.json"
HAS_GIT = shutil.which("git") is not None and (ROOT / ".git").exists()


def _load_tool(name: str) -> ModuleType:
    """Import ``tools/<name>.py`` as a module."""
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SIGNATURES = _load_tool("generate_api_signatures")
EVIDENCE = _load_tool("release_evidence")


_FRESH: list[dict[str, Any]] = []


def fresh_snapshot() -> dict[str, Any]:
    """Build the snapshot of the code once and reuse it in this module."""
    if not _FRESH:
        _FRESH.append(SIGNATURES.build_snapshot())
    return _FRESH[0]


class Colour(enum.Enum):
    """A scratch enumeration for the default-rendering tests."""

    RED = 1


def _with_defaults(
    a: int,
    b: int = 0,
    /,
    c: int = 1,
    *rest: int,
    d: None = None,
    e: float = 1.0,
    **extra: int,
) -> None:
    """Scratch function with every parameter kind."""


class SignatureRenderingTests(unittest.TestCase):
    """Defaults and signatures are written the same way on every platform."""

    def test_literal_defaults(self) -> None:
        """Literals keep their repr; floats use ten significant digits."""
        cases = [
            (None, "None"),
            (True, "True"),
            (3, "3"),
            ("x", "'x'"),
            (b"b", "b'b'"),
            (0.1, "0.1"),
            (1.0, "1.0"),
            (-2.0, "-2.0"),
            (1e-10, "1e-10"),
            (float("inf"), "inf"),
            (float("-inf"), "-inf"),
            (1e16, "1e+16"),
            (0.00017482633870405, "0.0001748263387"),
            ((1, 2), "(1, 2)"),
            ((1,), "(1,)"),
            ((), "()"),
            ((1.5, "a"), "(1.5, 'a')"),
            (frozenset({3, 1, 2}), "frozenset({1, 2, 3})"),
            (Colour.RED, "Colour.RED"),
        ]
        for value, expected in cases:
            with self.subTest(value=expected):
                self.assertEqual(SIGNATURES.render_default(value), expected)
        self.assertEqual(SIGNATURES.render_default([1, 2]), "[1, 2]")
        self.assertEqual(SIGNATURES.render_default({"k": 1.0}), "{'k': 1.0}")
        self.assertEqual(SIGNATURES.render_default(float("nan")), "nan")

    def test_non_literal_default_hides_memory_address(self) -> None:
        """An arbitrary object is written as its type name."""
        text = SIGNATURES.render_default(object())
        self.assertEqual(text, "<object>")
        self.assertEqual(SIGNATURES.render_default(len), "<builtin_function_or_method>")

    def test_last_bit_of_a_float_default_is_not_recorded(self) -> None:
        """Two values one unit in the last place apart render identically.

        ``erf(1/sqrt(2))`` is a default evaluated at import time; the C
        libraries of Windows and Linux give ``0.6826894921370857`` and
        ``0.6826894921370859``.
        """
        first, second = 0.6826894921370857, 0.6826894921370859
        self.assertNotEqual(first, second)
        self.assertEqual(
            SIGNATURES.render_default(first), SIGNATURES.render_default(second)
        )
        self.assertEqual(SIGNATURES.render_default(first), "0.6826894921")
        self.assertNotEqual(
            SIGNATURES.render_default(0.5), SIGNATURES.render_default(0.5000001)
        )

    def test_parameter_kinds_and_markers(self) -> None:
        """Positional-only, var-positional, keyword-only and var-keyword."""
        text = SIGNATURES.render_signature(inspect.signature(_with_defaults))
        self.assertEqual(text, "(a, b=0, /, c=1, *rest, d=None, e=1.0, **extra)")

    def test_bare_star_and_empty(self) -> None:
        """A keyword-only parameter without ``*args`` gets a bare ``*``."""

        def keyword_only(x: int, *, y: int = 2) -> None:
            """Scratch function."""

        def nothing() -> None:
            """Scratch function."""

        def positional_only(x: int, /) -> None:
            """Scratch function."""

        render = SIGNATURES.render_signature
        self.assertEqual(render(inspect.signature(keyword_only)), "(x, *, y=2)")
        self.assertEqual(render(inspect.signature(nothing)), "()")
        self.assertEqual(render(inspect.signature(positional_only)), "(x, /)")

    def test_annotations_are_not_part_of_the_text(self) -> None:
        """Changing only an annotation does not change the text."""

        def plain(x, y=1):  # type: ignore[no-untyped-def]
            """Scratch function."""

        def annotated(x: list[int], y: int = 1) -> str:
            """Scratch function."""
            return ""

        render = SIGNATURES.render_signature
        self.assertEqual(
            render(inspect.signature(plain)), render(inspect.signature(annotated))
        )

    def test_enumeration_class_signature_is_fixed(self) -> None:
        """Python 3.11 and 3.12 disagree about ``inspect.signature(Enum)``."""
        entry = SIGNATURES.describe(Colour, "class")
        self.assertEqual(entry, {"kind": "class", "signature": "(value)"})

    def test_describe_constant_and_function(self) -> None:
        """A constant records its type, a function its signature."""
        self.assertEqual(
            SIGNATURES.describe(2.5, "constant"), {"kind": "constant", "type": "float"}
        )
        self.assertEqual(
            SIGNATURES.describe(_with_defaults, "function"),
            {
                "kind": "function",
                "signature": "(a, b=0, /, c=1, *rest, d=None, e=1.0, **extra)",
            },
        )


class SnapshotSyncTests(unittest.TestCase):
    """``docs/api-signatures.json`` matches the code, as far as it promises."""

    committed: dict[str, Any]
    fresh: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        """Read the committed snapshot and build a fresh one."""
        cls.committed = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        cls.fresh = fresh_snapshot()

    def test_snapshot_is_in_sync_for_stable_and_provisional_names(self) -> None:
        """Stable and provisional names must equal the committed snapshot.

        Names that are experimental in both the snapshot and the code are not
        compared: an experimental name may change in any release (ADR-0048),
        so its entry may lag until the next regeneration. Run
        ``PYTHONPATH=src python tools/generate_api_signatures.py`` to refresh
        the file.
        """
        problems = SIGNATURES.compare_snapshots(self.committed, self.fresh)
        self.assertEqual(problems, [], "\n".join(problems))

    def test_every_exported_name_is_listed_once(self) -> None:
        """Count the names through ``__all__`` of every package, independently."""
        import pkgutil

        import probstat

        expected = 0
        listed = 0
        for info in pkgutil.iter_modules(probstat.__path__):
            if not info.ispkg or info.name.startswith("_"):
                continue
            package = importlib.import_module(f"probstat.{info.name}")
            modules = [package]
            for child in pkgutil.iter_modules(package.__path__):
                if child.ispkg and not child.name.startswith("_"):
                    sub = importlib.import_module(f"{package.__name__}.{child.name}")
                    if getattr(sub, "__all__", None):
                        modules.append(sub)
            for module in modules:
                names = list(module.__all__)
                self.assertEqual(len(names), len(set(names)), module.__name__)
                expected += len(names)
                recorded = self.committed["modules"][module.__name__]
                listed += len(recorded)
                self.assertEqual(sorted(recorded), sorted(names), module.__name__)
        self.assertEqual(expected, listed)
        self.assertEqual(self.committed["public_names"], expected)

    def test_committed_text_is_the_generator_output_for_the_same_data(self) -> None:
        """Rendering the committed data again gives the committed text.

        A Windows checkout with ``core.autocrlf`` may hold ``CRLF`` line ends;
        the comparison is made after they are normalised.
        """
        raw = SNAPSHOT_PATH.read_bytes().decode("utf-8")
        text = raw.replace("\r\n", "\n")
        self.assertNotIn("\r", text)
        self.assertEqual(SIGNATURES.render(self.committed), text)
        self.assertTrue(text.isascii())

    def test_no_entry_depends_on_a_memory_address_or_a_version(self) -> None:
        """No signature carries an address, a function repr or an enum repr."""
        text = SNAPSHOT_PATH.read_text(encoding="utf-8")
        for pattern in (r"0x[0-9a-fA-F]{4,}", r"<function", r"<class", r" at 0x"):
            with self.subTest(pattern=pattern):
                self.assertIsNone(re.search(pattern, text))
        for entries in self.committed["modules"].values():
            for entry in entries.values():
                self.assertIn(
                    entry["kind"], {"class", "function", "module", "constant"}
                )
                self.assertIn(
                    entry["stability"], {"stable", "provisional", "experimental"}
                )

    def test_hand_read_signatures_of_stable_names(self) -> None:
        """Three stable signatures, written from the source files."""
        modules = self.committed["modules"]
        self.assertEqual(
            modules["probstat.statistics"]["variance"]["signature"],
            "(values, *, ddof=0)",
        )
        self.assertEqual(
            modules["probstat.numerics"]["integrate"]["signature"],
            "(function, lower, upper, *, method='auto', abs_tol=0.0, "
            "rel_tol=1e-10, limit=200, max_level=9)",
        )
        self.assertEqual(
            modules["probstat.distributions"]["Normal"]["signature"],
            "(mu=0.0, sigma=1.0)",
        )
        for module, name in (
            ("probstat.statistics", "variance"),
            ("probstat.numerics", "integrate"),
            ("probstat.distributions", "Normal"),
        ):
            self.assertEqual(modules[module][name]["stability"], "stable")

    def test_stability_labels_match_the_stability_tables(self) -> None:
        """A name's label is its module override, else its package label."""
        from probstat.foundations.stability import (
            MODULE_STABILITY,
            PACKAGE_STABILITY,
        )

        for dotted, entries in self.committed["modules"].items():
            package_label = PACKAGE_STABILITY[dotted.split(".")[1]]
            for entry in entries.values():
                if entry["stability"] != package_label:
                    self.assertEqual(entry["stability"], "experimental")
                    self.assertNotEqual(package_label, "experimental")
        self.assertTrue(set(MODULE_STABILITY.values()) <= {"experimental"})


class SnapshotDetectionTests(unittest.TestCase):
    """A changed, removed or renamed public name is detected."""

    committed: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        """Read the committed snapshot."""
        cls.committed = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    def _pick(self, label: str) -> tuple[str, str]:
        """Return the first function of a label with a recorded signature."""
        for module, entries in sorted(self.committed["modules"].items()):
            for name, entry in sorted(entries.items()):
                if (
                    entry["stability"] == label
                    and entry["kind"] == "function"
                    and entry["signature"] != "unavailable"
                ):
                    return module, name
        raise AssertionError(f"no {label} function in the snapshot")

    def test_identical_snapshots_have_no_problem(self) -> None:
        """A snapshot equals itself."""
        self.assertEqual(
            SIGNATURES.compare_snapshots(self.committed, copy.deepcopy(self.committed)),
            [],
        )

    def test_changed_stable_signature_is_reported_with_the_rule(self) -> None:
        """Edit one stable signature in a copy; the message names the rule."""
        module, name = "probstat.statistics", "variance"
        fresh = copy.deepcopy(self.committed)
        fresh["modules"][module][name]["signature"] = "(values, *, ddof=1)"
        problems = SIGNATURES.compare_snapshots(self.committed, fresh)
        self.assertEqual(len(problems), 1)
        self.assertIn("probstat.statistics.variance", problems[0])
        self.assertIn("(values, *, ddof=0)", problems[0])
        self.assertIn("(values, *, ddof=1)", problems[0])
        self.assertIn("deprecated(", problems[0])
        self.assertIn("ADR-0048", problems[0])

    def test_removed_or_renamed_stable_name_points_to_the_deprecation_rule(
        self,
    ) -> None:
        """Remove ``variance`` and add ``variance2``: both are reported."""
        module = "probstat.statistics"
        fresh = copy.deepcopy(self.committed)
        entry = fresh["modules"][module].pop("variance")
        fresh["modules"][module]["variance2"] = entry
        problems = SIGNATURES.compare_snapshots(self.committed, fresh)
        self.assertEqual(len(problems), 2)
        removed = next(p for p in problems if p.startswith(f"{module}.variance "))
        self.assertIn("no longer exported", removed)
        self.assertIn("deprecation period", removed)
        self.assertIn("deprecated(since=", removed)
        added = next(p for p in problems if p.startswith(f"{module}.variance2"))
        self.assertIn("regenerate", added)

    def test_provisional_name_is_compared_too(self) -> None:
        """A provisional signature change is reported."""
        module, name = self._pick("provisional")
        fresh = copy.deepcopy(self.committed)
        fresh["modules"][module][name]["signature"] = "(changed)"
        problems = SIGNATURES.compare_snapshots(self.committed, fresh)
        self.assertEqual(len(problems), 1)
        self.assertIn(f"{module}.{name} (provisional)", problems[0])

    def test_experimental_names_may_change(self) -> None:
        """Changing, removing or adding experimental names is not reported."""
        module, name = self._pick("experimental")
        fresh = copy.deepcopy(self.committed)
        fresh["modules"][module][name]["signature"] = "(changed)"
        fresh["modules"][module]["brand_new_name"] = {
            "kind": "function",
            "signature": "()",
            "stability": "experimental",
        }
        victim = next(
            n
            for n, e in sorted(fresh["modules"][module].items())
            if e["stability"] == "experimental" and n != name
        )
        del fresh["modules"][module][victim]
        self.assertEqual(SIGNATURES.compare_snapshots(self.committed, fresh), [])

    def test_promotion_and_demotion_are_reported(self) -> None:
        """A label change of a name is a difference in either direction."""
        module, name = self._pick("experimental")
        promoted = copy.deepcopy(self.committed)
        promoted["modules"][module][name]["stability"] = "provisional"
        problems = SIGNATURES.compare_snapshots(self.committed, promoted)
        self.assertEqual(len(problems), 1)
        self.assertIn("from experimental to provisional", problems[0])
        demoted = copy.deepcopy(self.committed)
        module, name = "probstat.statistics", "variance"
        demoted["modules"][module][name]["stability"] = "experimental"
        problems = SIGNATURES.compare_snapshots(self.committed, demoted)
        self.assertEqual(len(problems), 1)
        self.assertIn("from stable to experimental", problems[0])

    def test_removed_module_with_stable_names_is_reported(self) -> None:
        """Dropping a whole stable module lists every one of its names."""
        fresh = copy.deepcopy(self.committed)
        removed = fresh["modules"].pop("probstat.statistics")
        problems = SIGNATURES.compare_snapshots(self.committed, fresh)
        promised = [n for n, e in removed.items() if e["stability"] != "experimental"]
        self.assertGreater(len(promised), 10)
        self.assertEqual(len(problems), len(promised))

    def test_monkeypatched_stable_function_is_detected_end_to_end(self) -> None:
        """Replace a stable function by one with another signature."""
        import probstat.numerics

        def integrate(function, lower, upper, extra=1):  # type: ignore[no-untyped-def]
            """Scratch replacement with a different signature."""

        with mock.patch.object(probstat.numerics, "integrate", integrate):
            fresh = SIGNATURES.build_snapshot()
        problems = SIGNATURES.compare_snapshots(self.committed, fresh)
        self.assertEqual(len(problems), 1)
        self.assertIn("probstat.numerics.integrate (stable)", problems[0])
        self.assertIn("(function, lower, upper, extra=1)", problems[0])

    def test_monkeypatched_experimental_function_is_tolerated(self) -> None:
        """The same replacement on an experimental function is not reported."""
        module_name, name = self._pick("experimental")
        module = importlib.import_module(module_name)

        def replacement(only_this):  # type: ignore[no-untyped-def]
            """Scratch replacement with a different signature."""

        with mock.patch.object(module, name, replacement):
            fresh = SIGNATURES.build_snapshot()
        self.assertEqual(
            fresh["modules"][module_name][name]["signature"], "(only_this)"
        )
        self.assertEqual(SIGNATURES.compare_snapshots(self.committed, fresh), [])


class NumstatAndLogTests(unittest.TestCase):
    """Parsers of git and test-log text, on synthetic input."""

    def test_numstat_summary(self) -> None:
        """Insertions, deletions, binary files and directories."""
        text = (
            "10\t2\tsrc/a.py\n"
            "3\t0\tsrc/sub/b.py\n"
            "-\t-\tdocs/figure.png\n"
            "1\t1\tREADME.md\n"
            "5\t4\tdocs/x.md\n"
        )
        result = EVIDENCE.parse_numstat(text)
        self.assertEqual(result["files"], 5)
        self.assertEqual(result["insertions"], 19)
        self.assertEqual(result["deletions"], 7)
        self.assertEqual(result["binary_files"], 1)
        self.assertEqual(
            result["by_directory"],
            {
                ".": {"files": 1, "insertions": 1, "deletions": 1},
                "docs": {"files": 2, "insertions": 5, "deletions": 4},
                "src": {"files": 2, "insertions": 13, "deletions": 2},
            },
        )
        self.assertEqual(EVIDENCE.parse_numstat("")["files"], 0)

    def test_pytest_summary_lines(self) -> None:
        """A quiet summary, a decorated one and a failing one."""
        quiet = "...\n12434 passed, 86 skipped in 123.45s (0:02:03)\n"
        result = EVIDENCE.parse_test_log(quiet)
        self.assertEqual(result["format"], "pytest")
        self.assertEqual(result["counts"], {"passed": 12434, "skipped": 86})
        self.assertEqual(result["duration_s"], 123.45)
        self.assertIs(result["all_passed"], True)
        decorated = "=== 5 passed, 1 warning in 0.50s ===\n"
        result = EVIDENCE.parse_test_log(decorated)
        self.assertEqual(result["counts"], {"passed": 5, "warning": 1})
        self.assertIs(result["all_passed"], True)
        failing = "=== 2 failed, 8 passed, 1 error in 3.00s ===\n"
        result = EVIDENCE.parse_test_log(failing)
        self.assertEqual(result["counts"], {"failed": 2, "passed": 8, "error": 1})
        self.assertIs(result["all_passed"], False)

    def test_unittest_summary_lines(self) -> None:
        """OK with skips, and FAILED."""
        good = "....\n" + "-" * 70 + "\nRan 74 tests in 3.201s\n\nOK (skipped=2)\n"
        result = EVIDENCE.parse_test_log(good)
        self.assertEqual(result["format"], "unittest")
        self.assertEqual(result["counts"], {"run": 74, "skipped": 2})
        self.assertEqual(result["duration_s"], 3.201)
        self.assertIs(result["all_passed"], True)
        bad = "Ran 10 tests in 1.0s\n\nFAILED (failures=1, errors=2)\n"
        result = EVIDENCE.parse_test_log(bad)
        self.assertEqual(result["counts"], {"run": 10, "failures": 1, "errors": 2})
        self.assertIs(result["all_passed"], False)
        plain = "Ran 3 tests in 0.1s\n\nOK\n"
        self.assertEqual(EVIDENCE.parse_test_log(plain)["counts"], {"run": 3})

    def test_unrecognised_log_claims_nothing(self) -> None:
        """Silence is not success: an unknown log has no verdict."""
        for text in ("", "all good\n", "Ran tests\n"):
            with self.subTest(text=text):
                result = EVIDENCE.parse_test_log(text)
                self.assertEqual(result["format"], "unrecognized")
                self.assertIsNone(result["all_passed"])
                self.assertEqual(result["counts"], {})

    def test_log_records_carry_a_digest_and_no_path(self) -> None:
        """The record has the label, size and SHA-256 of the file bytes."""
        content = b"x\nRan 4 tests in 0.2s\n\nOK\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unit.log"
            path.write_bytes(content)
            records = EVIDENCE.summarise_test_logs([f"linux={path}", str(path)])
        self.assertEqual([r["label"] for r in records], ["linux", "unit.log"])
        for record in records:
            self.assertEqual(record["sha256"], hashlib.sha256(content).hexdigest())
            self.assertEqual(record["bytes"], len(content))
            self.assertNotIn(directory, json.dumps(record))
            self.assertEqual(record["counts"], {"run": 4})


class QueueTableTests(unittest.TestCase):
    """The ledger queue is read as data."""

    def test_synthetic_table(self) -> None:
        """Ranges, escaped pipes, back-ticked status and a CRLF text."""
        text = (
            "# Ledger\n\n## Work queue\n\n"
            "| Queue item | Status | Evidence or open part |\n"
            "|---|---|---|\n"
            "| Q00 first item | verified | done a \\| b |\n"
            "| Q01 second, with comma | `partial` | open |\n"
            "| Q16–Q18 range | deferred | — |\n"
            "| Q24 last | proposed | — |\n\n"
            "## Next\n\n| Q99 not read | verified | x |\n"
        ).replace("\n", "\r\n")
        rows = EVIDENCE.parse_queue_table(text)
        self.assertEqual(
            rows,
            [
                {"id": "Q00", "title": "first item", "status": "verified"},
                {"id": "Q01", "title": "second, with comma", "status": "partial"},
                {"id": "Q16–Q18", "title": "range", "status": "deferred"},
                {"id": "Q24", "title": "last", "status": "proposed"},
            ],
        )

    def test_malformed_ledgers_are_refused(self) -> None:
        """A missing section, an empty table and a row without status fail."""
        with self.assertRaises(ValueError):
            EVIDENCE.parse_queue_table("# nothing\n")
        with self.assertRaises(ValueError):
            EVIDENCE.parse_queue_table("## Work queue\n\n| a | b |\n|---|---|\n")
        with self.assertRaises(ValueError):
            EVIDENCE.parse_queue_table(
                "## Work queue\n\n| a | b |\n|---|---|\n| Q01 x |  | y |\n"
            )
        with self.assertRaises(ValueError):
            EVIDENCE.parse_queue_table(
                "## Work queue\n\n| a | b |\n|---|---|\n| not an item | done | y |\n"
            )

    def test_real_ledger_statuses(self) -> None:
        """Each ledger row appears in the manifest with its status."""
        path = ROOT / "docs" / "research" / "engineering-infrastructure-progress.md"
        lines = path.read_text(encoding="utf-8").splitlines()
        start = lines.index("## Work queue")
        expected: list[tuple[str, str]] = []
        for line in lines[start + 1 :]:
            match = re.match(r"^\| (Q\d+[^|]*?) \| (\w+) \|", line)
            if match:
                expected.append((match.group(1), match.group(2)))
            elif expected and not line.startswith("|"):
                break
        queue = EVIDENCE.ledger_queue(ROOT)
        got = [(f"{i['id']} {i['title']}", i["status"]) for i in queue["items"]]
        self.assertEqual(got, expected)
        self.assertGreaterEqual(len(got), 19)
        self.assertEqual(got[0][0], "Q00 baseline audit")
        allowed = {"verified", "partial", "proposed", "blocked", "deferred", "rejected"}
        self.assertTrue({status for _, status in got} <= allowed)
        tally: dict[str, int] = {}
        for _, status in expected:
            tally[status] = tally.get(status, 0) + 1
        self.assertEqual(queue["by_status"], dict(sorted(tally.items())))


class ManifestTests(unittest.TestCase):
    """The manifest for this checkout builds offline with the expected keys."""

    manifest: dict[str, Any]
    log_dir: tempfile.TemporaryDirectory[str]

    @classmethod
    def setUpClass(cls) -> None:
        """Build one manifest with the network switched off."""
        cls.log_dir = tempfile.TemporaryDirectory()
        cls.log_path = Path(cls.log_dir.name) / "tests.log"
        cls.log_path.write_bytes(b"Ran 7 tests in 0.5s\n\nOK (skipped=1)\n")
        with mock.patch("socket.socket", side_effect=AssertionError("network")):
            cls.manifest = EVIDENCE.build_manifest(
                ROOT,
                baseline="HEAD" if HAS_GIT else None,
                test_logs=[f"unit={cls.log_path}"],
                snapshot=fresh_snapshot(),
            )

    @classmethod
    def tearDownClass(cls) -> None:
        """Remove the scratch log."""
        cls.log_dir.cleanup()

    def test_top_level_keys(self) -> None:
        """Exactly the documented keys, JSON serialisable."""
        self.assertEqual(
            set(self.manifest),
            {
                "schema",
                "kind",
                "statement",
                "not_done",
                "generated_utc",
                "git",
                "environment",
                "package",
                "counts",
                "count_definitions",
                "stability",
                "benchmark_results",
                "ledger_queue",
                "test_logs",
            },
        )
        self.assertEqual(self.manifest["kind"], "release-evidence-manifest")
        self.assertEqual(self.manifest["schema"], 1)
        self.assertRegex(self.manifest["generated_utc"], r"^\d{4}-\d\d-\d\dT\d\d:")
        json.loads(EVIDENCE.render_json(self.manifest))

    def test_it_says_what_it_is(self) -> None:
        """The statement denies certification and the not-done list is there."""
        statement = self.manifest["statement"]
        self.assertIn("evidence of what was checked", statement)
        self.assertIn("not a certification", statement)
        joined = " ".join(self.manifest["not_done"])
        self.assertIn("test suite was not run", joined)
        self.assertIn("No network", joined)
        markdown = EVIDENCE.render_markdown(self.manifest)
        self.assertIn("not a certification", markdown)

    def test_versions_only_from_the_environment(self) -> None:
        """The environment block has four version fields and nothing personal."""
        environment = self.manifest["environment"]
        self.assertEqual(
            set(environment), {"python", "implementation", "platform", "machine"}
        )
        self.assertEqual(environment["python"], platform.python_version())
        text = EVIDENCE.render_json(self.manifest) + EVIDENCE.render_markdown(
            self.manifest
        )
        try:
            user = getpass.getuser()
        except (KeyError, OSError):
            user = ""
        for private in (user, platform.node(), str(ROOT)):
            if len(private) >= 5:
                self.assertIsNone(
                    re.search(r"(?<!\w)" + re.escape(private) + r"(?!\w)", text),
                    private,
                )

    def test_package_version(self) -> None:
        """The version equals the line in ``pyproject.toml`` read here."""
        import probstat

        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        found = re.search(r'^version = "([^"]+)"', pyproject, flags=re.MULTILINE)
        assert found is not None
        package = self.manifest["package"]
        self.assertEqual(package["pyproject"], found.group(1))
        self.assertEqual(package["imported"], probstat.__version__)
        self.assertTrue(package["consistent"])

    def test_counts_equal_an_independent_recount(self) -> None:
        """Equations, references, ADRs, tests, packages and public names."""
        counts = self.manifest["counts"]
        registry = (ROOT / "docs" / "equation-registry.md").read_text(encoding="utf-8")
        references = (ROOT / "docs" / "references.md").read_text(encoding="utf-8")
        self.assertEqual(
            counts["equations"],
            sum(1 for line in registry.splitlines() if line.startswith("### EQ-")),
        )
        self.assertEqual(
            counts["references"],
            sum(1 for line in references.splitlines() if line.startswith("## REF-")),
        )
        adr_files = [
            p for p in (ROOT / "docs" / "adr").iterdir() if re.match(r"ADR-\d+", p.name)
        ]
        self.assertEqual(counts["adrs"], len(adr_files))
        packages = [
            p
            for p in (ROOT / "src" / "probstat").iterdir()
            if p.is_dir() and (p / "__init__.py").is_file()
        ]
        self.assertEqual(counts["packages"], len(packages))
        total = 0
        for path in sorted((ROOT / "tests").glob("test_*.py")):
            inside_class = False
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("class "):
                    inside_class = True
                elif line.startswith(("def ", "async def ")):
                    inside_class = False
                elif inside_class and re.match(r"^    def test\w*\(", line):
                    total += 1
        self.assertEqual(counts["tests"], total)
        snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(counts["public_names"], snapshot["public_names"])
        self.assertEqual(set(counts), set(self.manifest["count_definitions"]))

    def test_counts_reuse_the_presentation_tool(self) -> None:
        """The deck floors are floors of the exact counts the manifest holds."""
        presentation = _load_tool("build_presentation_data")
        counts = self.manifest["counts"]
        # The test count (an AST scan of every test file) is the slow part and
        # is covered by the recount test; reuse the manifest's value here.
        with mock.patch.object(
            presentation, "count_tests", return_value=counts["tests"]
        ):
            floors = presentation.repository_counts(ROOT)
        for key, step in (("tests", 100), ("equations", 50), ("references", 50)):
            self.assertEqual(floors[f"{key}_floor"], step * (counts[key] // step))
        self.assertEqual(floors["adrs_floor"], 10 * (counts["adrs"] // 10))
        self.assertEqual(floors["packages"], counts["packages"])

    def test_stability_matrix(self) -> None:
        """Tables equal ``foundations.stability``; name counts sum to the total."""
        from probstat.foundations.stability import MODULE_STABILITY, PACKAGE_STABILITY

        stability = self.manifest["stability"]
        self.assertEqual(stability["packages"], dict(PACKAGE_STABILITY))
        self.assertEqual(stability["modules"], dict(MODULE_STABILITY))
        self.assertEqual(
            sum(stability["names"].values()), self.manifest["counts"]["public_names"]
        )
        self.assertEqual(
            set(stability["names"]) <= {"stable", "provisional", "experimental"}, True
        )

    def test_benchmark_digests_equal_hashlib(self) -> None:
        """Every JSON file of ``benchmarks/results`` appears with its digest."""
        files = sorted((ROOT / "benchmarks" / "results").glob("*.json"))
        records = self.manifest["benchmark_results"]
        self.assertEqual(
            [r["file"] for r in records],
            [f"benchmarks/results/{p.name}" for p in files],
        )
        self.assertGreaterEqual(len(records), 9)
        for path, record in zip(files, records, strict=True):
            with self.subTest(file=path.name):
                data = path.read_bytes()
                self.assertEqual(record["sha256"], hashlib.sha256(data).hexdigest())
                self.assertEqual(record["bytes"], len(data))
                lf = data.replace(b"\r\n", b"\n")
                self.assertEqual(record["sha256_lf"], hashlib.sha256(lf).hexdigest())

    def test_benchmark_environment_is_the_recorded_one(self) -> None:
        """The recorded Python and platform come from the file's own fields."""
        for record in self.manifest["benchmark_results"]:
            path = ROOT / record["file"]
            data = json.loads(path.read_text(encoding="utf-8"))
            for key in ("python", "platform"):
                holders = [
                    holder[key]
                    for holder in (data, data.get("meta"), data.get("environment"))
                    if isinstance(holder, dict) and key in holder
                ]
                with self.subTest(file=path.name, key=key):
                    if holders:
                        self.assertEqual(record["environment"][key], holders[0])
                    else:
                        self.assertNotIn(key, record["environment"])
            self.assertNotIn("thread_variables", record["environment"])

    def test_ledger_queue_is_in_the_manifest(self) -> None:
        """Q24 is listed with a status from the ledger."""
        items = {i["id"]: i["status"] for i in self.manifest["ledger_queue"]["items"]}
        self.assertIn("Q24", items)
        self.assertIn("Q00", items)
        self.assertEqual(items["Q00"], "verified")

    def test_test_log_summary_is_included(self) -> None:
        """The scratch log is summarised and digested."""
        logs = self.manifest["test_logs"]
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["label"], "unit")
        self.assertEqual(logs[0]["counts"], {"run": 7, "skipped": 1})
        self.assertEqual(
            logs[0]["sha256"],
            hashlib.sha256(b"Ran 7 tests in 0.5s\n\nOK (skipped=1)\n").hexdigest(),
        )

    @unittest.skipUnless(HAS_GIT, "needs a git checkout")
    def test_git_state(self) -> None:
        """The SHA is a full commit id and the baseline ``HEAD`` has no diff."""
        git = self.manifest["git"]
        self.assertRegex(git["sha"], r"^[0-9a-f]{40}$")
        self.assertEqual(git["baseline"]["sha"], git["sha"])
        self.assertEqual(git["baseline"]["diff"]["files"], 0)
        self.assertIsInstance(git["dirty_paths"], int)

    @unittest.skipUnless(HAS_GIT, "needs a git checkout")
    def test_unresolvable_baseline_is_reported_not_guessed(self) -> None:
        """A revision that does not exist gives no diff."""
        state = EVIDENCE.git_state(ROOT, "no-such-revision-0361")
        self.assertEqual(
            state["baseline"], {"requested": "no-such-revision-0361", "sha": None}
        )

    def test_outside_a_repository_the_sha_is_null(self) -> None:
        """A directory without git history gives ``None``, not an error."""
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(EVIDENCE, "_git", return_value=None):
                state = EVIDENCE.git_state(Path(directory), "HEAD")
        self.assertIsNone(state["sha"])
        self.assertIsNone(state["dirty_paths"])
        self.assertEqual(state["baseline"], {"requested": "HEAD", "sha": None})

    def test_command_line_writes_both_files(self) -> None:
        """``main`` writes ``manifest.json`` and ``manifest.md``."""
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "evidence"
            with mock.patch.object(
                EVIDENCE, "build_manifest", return_value=self.manifest
            ):
                with mock.patch("builtins.print"):
                    status = EVIDENCE.main(["--out-dir", str(out)])
            self.assertEqual(status, 0)
            written = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(written, json.loads(EVIDENCE.render_json(self.manifest)))
            markdown = (out / "manifest.md").read_text(encoding="utf-8")
            self.assertTrue(markdown.startswith("# Release evidence"))
            self.assertIn("## Ledger queue", markdown)


if __name__ == "__main__":
    unittest.main()
