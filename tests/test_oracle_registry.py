"""Oracle registry: consistency, detection of broken registrations, mutations.

``docs/oracle-registry.json`` is built by ``tools/generate_oracle_registry.py``
from hand-written metadata and from facts read in the repository. This module
checks that the stored registry is consistent with the repository and that the
checks themselves fail on the conditions they are meant to catch: an unknown
fixture ID used by a consumer, a registered fixture with no consumer, a
duplicate ID, a stored data file whose digest differs from the registry, and a
producer that imports ``probstat`` where the registry says it does not (found
by syntax tree, not by reading the registry text). It also runs the mutation
checks of ``tests/oracle_mutations.py``: three known scientific defects are
installed in memory and the matched existing tests must fail.

Expected digests are computed here with ``hashlib`` on small scratch files; no
expected value comes from the code under test.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import oracle_mutations as om

ROOT = Path(__file__).resolve().parents[1]


def _load_generator() -> Any:
    """Import ``tools/generate_oracle_registry.py`` by path.

    Returns:
        The module.

    References:
        No mathematical equation is evaluated.

    """
    path = ROOT / "tools" / "generate_oracle_registry.py"
    spec = importlib.util.spec_from_file_location("generate_oracle_registry", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("generate_oracle_registry", module)
    spec.loader.exec_module(module)
    return module


gen = _load_generator()
STORED = json.loads((ROOT / "docs" / "oracle-registry.json").read_text("utf-8"))


def _entry(identifier: str) -> dict[str, Any]:
    """Return a deep copy of one stored entry.

    Args:
        identifier: Fixture ID.

    Returns:
        The copy.

    References:
        No mathematical equation is evaluated.

    """
    for entry in STORED["entries"]:
        if entry["id"] == identifier:
            return copy.deepcopy(entry)
    raise KeyError(identifier)


class StoredRegistryTest(unittest.TestCase):
    """The stored registry matches the repository."""

    def test_the_stored_registry_has_no_problem(self) -> None:
        """Every check passes on the stored registry."""
        self.assertEqual(gen.validate(STORED, ROOT), [])

    def test_the_stored_registry_is_what_the_generator_builds(self) -> None:
        """The facts read from the repository equal the stored ones."""
        rebuilt = gen.build_registry(ROOT)
        stored = copy.deepcopy(STORED)
        stored.pop("mutation_checks")
        for entry in stored["entries"]:
            for record in entry["data_files"]:
                record.pop("history", None)
        changed = gen.diff_registries(stored, rebuilt)
        self.assertEqual(changed, [], "run " + gen.COMMAND)
        self.assertEqual(rebuilt, stored)

    def test_the_coverage_matrix_is_generated_from_the_registry(self) -> None:
        """The Markdown file equals the rendering of the stored registry."""
        text = (ROOT / "docs" / "oracle-coverage.md").read_text("utf-8")
        self.assertEqual(text.replace("\r\n", "\n"), gen.render_markdown(STORED))

    def test_fifteen_acceptance_fixtures_and_the_data_fixtures(self) -> None:
        """AF-01 to AF-15 and the nine stored-data fixtures are registered."""
        ids = [e["id"] for e in STORED["entries"]]
        self.assertEqual(ids[:15], [f"AF-{i:02d}" for i in range(1, 16)])
        self.assertEqual(
            ids[15:],
            [
                "TAIL-DIST-01",
                "TAIL-QUANT-01",
                "TAIL-DITHER-01",
                "BATCH-GAUSS-01",
                "RPARITY-01",
                "CALIB-SC-01",
                "CALIB-SEQ-01",
                "CALIB-TL-01",
                "CALIB-MM-01",
            ],
        )

    def test_every_fixture_has_a_known_type_and_a_digest_when_it_has_data(self) -> None:
        """Types come from the six of the taxonomy; data files carry digests."""
        for entry in STORED["entries"]:
            self.assertIn(entry["oracle_type"], gen.ORACLE_TYPES)
            for record in entry["data_files"]:
                self.assertEqual(len(record["sha256_lf"]), 64, entry["id"])

    def test_no_axis_is_claimed_without_a_tag(self) -> None:
        """Axes equal the ones derived from the tags; E0, E5 and E6 never appear."""
        for entry in STORED["entries"]:
            self.assertEqual(
                entry["evidence_axes"], gen.axis_labels(entry["oracle_types"])
            )
            for axis in entry["evidence_axes"]:
                self.assertIn(axis.rstrip("*"), {"E1", "E2", "E3", "E4"})
        statistical = {
            e["id"]: e["evidence_axes"]
            for e in STORED["entries"]
            if any(t["type"] == "statistical" for t in e["oracle_types"])
        }
        self.assertIn("E4", statistical["CALIB-SC-01"])
        for identifier in ("AF-02", "AF-14"):
            self.assertNotIn("E4", statistical[identifier])

    def test_the_command_line_check_agrees_with_the_test(self) -> None:
        """``main([])`` validates the stored registry and exits 0."""
        self.assertEqual(gen.main([]), 0)

    def test_no_fixture_claims_a_comparator_it_does_not_run(self) -> None:
        """Tag evidence matches the fixtures after the review fixes."""
        types = {
            e["id"]: {t["type"]: t for t in e["oracle_types"]}
            for e in STORED["entries"]
        }
        self.assertNotIn("external_library", types["AF-07"])
        self.assertTrue(types["AF-13"]["statistical"]["replicated"])
        self.assertIn("E4", _entry("AF-13")["evidence_axes"])
        evidence = types["AF-04"]["metamorphic"]["evidence"]
        self.assertEqual(evidence["function"], "test_af_04_dot_identity_is_minus_28")
        sc = _entry("CALIB-SC-01")["regenerate"]
        self.assertIn("--partition development --replicates 200", sc)


class DetectionTest(unittest.TestCase):
    """Each check fails on the broken registration it is meant to catch."""

    def test_duplicate_identifiers(self) -> None:
        """A repeated ID is reported."""
        entries = [_entry("AF-01"), _entry("AF-01")]
        self.assertEqual(
            gen.check_ids(entries), ["duplicate fixture ID AF-01"], entries[0]["id"]
        )

    def test_malformed_identifier(self) -> None:
        """An ID outside the pattern is reported."""
        entry = _entry("AF-01")
        entry["id"] = "af_1"
        self.assertEqual(len(gen.check_ids([entry])), 1)

    def test_unknown_identifier_used_by_a_consumer(self) -> None:
        """A consumer that names an unregistered AF ID is reported."""
        scan = copy.deepcopy(gen.consumer_scan(ROOT))
        scan["AF-99"] = {"used": {"tests/test_x.py": []}, "mentioned": ["tests/x.py"]}
        problems = gen.check_references(STORED["entries"], scan)
        self.assertEqual(len(problems), 1)
        self.assertIn("AF-99", problems[0])
        # The unmodified scan has none.
        self.assertEqual(
            gen.check_references(STORED["entries"], gen.consumer_scan(ROOT)), []
        )

    def test_removing_an_entry_makes_its_uses_unknown(self) -> None:
        """Dropping AF-07 from the registry leaves its test file unregistered."""
        entries = [e for e in STORED["entries"] if e["id"] != "AF-07"]
        problems = gen.check_references(entries, gen.consumer_scan(ROOT))
        self.assertEqual(len(problems), 1)
        self.assertIn("AF-07", problems[0])

    def test_registered_fixture_without_consumer(self) -> None:
        """An entry with no consumer, or with a consumer file gone, is reported."""
        entry = _entry("AF-09")
        entry["consumers"] = []
        self.assertIn("no consumer", gen.check_consumers(ROOT, entry)[0])
        entry = _entry("TAIL-DIST-01")
        entry["consumers"][0]["file"] = "tests/test_no_such_file.py"
        self.assertIn("missing", gen.check_consumers(ROOT, entry)[0])
        entry = _entry("TAIL-DIST-01")
        entry["consumers"][0]["token"] = "no_such_oracle_file.json"
        self.assertIn("no longer contains", gen.check_consumers(ROOT, entry)[0])

    def test_discovery_finds_a_consumer_for_every_acceptance_fixture(self) -> None:
        """A fixture ID found in no test file would be left without consumer."""
        scan = gen.consumer_scan(ROOT)
        for number in range(1, 16):
            identifier = f"AF-{number:02d}"
            used = scan[identifier]["used"]
            self.assertTrue(used, identifier)
            self.assertTrue(any(tests for tests in used.values()), identifier)

    def test_digest_difference_names_the_regeneration_command(self) -> None:
        """A changed data file is reported with the command that regenerates it."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()
            target = root / "data" / "oracle.json"
            target.write_bytes(b'{"a": 1}\r\n')
            record = {
                "path": "data/oracle.json",
                "sha256_lf": hashlib.sha256(b'{"a": 1}\n').hexdigest(),
            }
            command = "python tools/oracles/generate_example.py"
            # CRLF and LF checkouts of the same text agree.
            self.assertEqual(gen.check_data_file(root, "X-01", record, command), [])
            target.write_bytes(b'{"a": 2}\n')
            problems = gen.check_data_file(root, "X-01", record, command)
            self.assertEqual(len(problems), 1)
            self.assertIn(command, problems[0])
            self.assertIn(record["sha256_lf"], problems[0])
            target.unlink()
            self.assertIn(
                "missing", gen.check_data_file(root, "X-01", record, command)[0]
            )

    def test_stored_digests_equal_digests_of_the_files(self) -> None:
        """The digest of every registered file equals a fresh hashlib digest."""
        for entry in STORED["entries"]:
            for record in entry["data_files"]:
                data = (ROOT / record["path"]).read_bytes().replace(b"\r\n", b"\n")
                self.assertEqual(
                    record["sha256_lf"],
                    hashlib.sha256(data).hexdigest(),
                    record["path"],
                )

    def _producer_problems(self, source: str, declared: object) -> list[str]:
        """Check a scratch producer against a declared import status.

        Args:
            source: Python source of the scratch producer.
            declared: Value of ``imports_probstat`` in the entry.

        Returns:
            The problems reported.

        References:
            No mathematical equation is evaluated.

        """
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "producer.py").write_text(source, encoding="utf-8")
            entry = {
                "id": "X-01",
                "producer": {
                    "file": "producer.py",
                    "language": "python",
                    "imports_probstat": declared,
                },
            }
            return gen.check_producer(root, entry)

    def test_producer_import_of_probstat_is_found_by_syntax_tree(self) -> None:
        """Imports at any depth, relative imports and dynamic imports count."""
        clean = "import math\nfrom fractions import Fraction\n\nX = Fraction(1)\n"
        self.assertEqual(self._producer_problems(clean, False), [])
        variants = {
            "plain": "import probstat\n",
            "submodule": "import probstat.linalg as la\n",
            "from": "from probstat.linalg import cholesky\n",
            "nested": "def f():\n    from probstat import design\n    return design\n",
            "relative": "from . import sibling\n",
            "dynamic": "import importlib\nm = importlib.import_module('x')\n",
            "builtin": "m = __import__('x')\n",
            "string": "NAME = 'probstat.linalg'\n",
        }
        for label, source in variants.items():
            with self.subTest(variant=label):
                problems = self._producer_problems(source, False)
                self.assertEqual(len(problems), 1)
                self.assertIn("imports probstat", problems[0])
                # Declared true: consistent.
                self.assertEqual(self._producer_problems(source, True), [])
        # Declared true without any import is also an inconsistency.
        self.assertEqual(len(self._producer_problems(clean, True)), 1)
        # A mention in a comment is not an import.
        self.assertEqual(
            self._producer_problems("# uses probstat only in this comment\n", False), []
        )

    def test_real_independent_producers_do_not_import_probstat(self) -> None:
        """The producers the registry declares independent really are."""
        independent = [
            e["id"]
            for e in STORED["entries"]
            if e["producer"]["imports_probstat"] is False
        ]
        self.assertEqual(len(independent), 14)
        for identifier in independent:
            entry = _entry(identifier)
            self.assertEqual(gen.check_producer(ROOT, entry), [], identifier)
            self.assertFalse(
                gen.import_scan(ROOT / entry["producer"]["file"])["imports_probstat"]
            )

    def test_a_stale_tolerance_or_evidence_text_is_reported(self) -> None:
        """A tolerance or tag evidence that no longer occurs in its file is found."""
        entry = _entry("AF-03")
        entry["tolerances"][1]["token"] = "rtol=1e-3"
        self.assertEqual(len(gen.check_tolerances(ROOT, entry)), 1)
        entry = _entry("AF-01")
        entry["oracle_types"][2]["evidence"]["token"] = "test_no_such_test"
        self.assertEqual(len(gen.check_tags(ROOT, entry)), 1)
        entry = _entry("AF-14")
        entry["producer"]["uses_decimal"] = False
        entry["oracle_types"].append(
            {
                "type": "arbitrary_precision",
                "optional": False,
                "evidence": {"kind": "producer_uses_decimal"},
            }
        )
        self.assertEqual(len(gen.check_tags(ROOT, entry)), 1)

    def test_an_unaccounted_stored_file_is_reported(self) -> None:
        """A new JSON file under tests/data needs a registration or a reason."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("tests/data", "benchmarks/results"):
                (root / name).mkdir(parents=True)
            (root / "tests" / "data" / "new_oracles.json").write_text("{}", "utf-8")
            registry = {"entries": [], "unregistered_data_files": {}}
            problems = gen.check_unaccounted_files(root, registry)
            self.assertEqual(len(problems), 1)
            self.assertIn("new_oracles.json", problems[0])

    def test_changing_a_digest_needs_a_reason(self) -> None:
        """A refresh is refused without a reason and keeps the old digest with one."""
        new = copy.deepcopy(STORED)
        new.pop("mutation_checks")
        old = copy.deepcopy(STORED)
        record = old["entries"][15]["data_files"][0]
        record["sha256_lf"] = "0" * 64
        with self.assertRaises(SystemExit):
            gen.carry_history(new, old, None)
        changed = gen.carry_history(new, old, "reviewed refresh")
        self.assertEqual(changed, [record["path"]])
        kept = new["entries"][15]["data_files"][0]["history"]
        self.assertEqual(kept, [{"sha256_lf": "0" * 64, "reason": "reviewed refresh"}])


class MutationTest(unittest.TestCase):
    """Known scientific defects are caught by the matched existing tests."""

    def test_stored_report_lists_the_current_mutations(self) -> None:
        """The stored outcomes cover exactly the defined mutations."""
        self.assertEqual(
            [m["key"] for m in STORED["mutation_checks"]],
            [m.key for m in om.MUTATIONS],
        )
        defects = " ".join(m["defect"] for m in STORED["mutation_checks"])
        for phrase in ("log-determinant", "sign of an adjoint", "shared covariance"):
            self.assertIn(phrase, defects)

    def test_each_defect_is_caught_and_the_control_passes(self) -> None:
        """Without the defect the tests pass; with it the stored tests fail."""
        stored = {m["key"]: m for m in STORED["mutation_checks"]}
        for mutation in om.MUTATIONS:
            with self.subTest(mutation=mutation.key):
                control = om.run_suites(mutation.suites)
                self.assertEqual(control["failed"], [], "control run must pass")
                outcome = om.run_mutation(mutation)
                self.assertTrue(outcome["failed"], f"{mutation.key} was not caught")
                self.assertTrue(stored[mutation.key]["caught"])
                missing = [
                    t
                    for t in stored[mutation.key]["required_failing_tests"]
                    if t not in outcome["failed"]
                ]
                self.assertEqual(missing, [])

    def test_the_mutation_leaves_no_trace(self) -> None:
        """After a mutation the library behaves as before."""
        from probstat import linalg

        before = linalg.log_det_spd(((4.0, 1.0), (1.0, 3.0)))
        with om.omit_log_determinant():
            self.assertEqual(linalg.log_det_spd(((4.0, 1.0), (1.0, 3.0))), 0.0)
        self.assertEqual(linalg.log_det_spd(((4.0, 1.0), (1.0, 3.0))), before)
        self.assertGreater(before, 2.3)


class FollowUpDetectionTest(unittest.TestCase):
    """Missing files, local helper modules, scoped evidence and messages."""

    def _fake_root(self, folder: str) -> Path:
        """Create the directories a registry check expects, with no content.

        Args:
            folder: Existing scratch directory.

        Returns:
            The scratch root.

        References:
            No mathematical equation is evaluated.

        """
        root = Path(folder)
        for name in ("tests/data", "benchmarks/results", "docs/adr", "src/probstat"):
            (root / name).mkdir(parents=True)
        return root

    def test_deleted_files_are_reported_not_raised(self) -> None:
        """A missing consumer, tolerance, evidence or class file gives messages."""
        with tempfile.TemporaryDirectory() as folder:
            root = self._fake_root(folder)
            entry = _entry("AF-05")
            entry["consumers"] = [{"file": "tests/test_gone.py", "tests": []}]
            entry["producer"]["file"] = "tests/gone_oracles.py"
            registry = {
                "entries": [entry],
                "unregistered_data_files": {},
            }
            problems = gen.validate(registry, root, scan={})
            joined = "\n".join(problems)
            self.assertIn("tolerance file", joined)
            self.assertIn("is missing", joined)
            self.assertEqual(gen.class_source(root / "nope.py", "X"), "")
            self.assertEqual(gen.function_source(root / "nope.py", "f"), "")
            self.assertEqual(len(gen.check_tolerances(root, entry)), 2)
            self.assertTrue(gen.check_packages(root, entry))

    def _helper_problems(
        self, helper: str, producer: str, allowed: list[str] | None = None
    ) -> list[str]:
        """Check a scratch producer that imports a scratch helper.

        Args:
            helper: Source of ``tests/helper_x.py``.
            producer: Source of ``tests/producer.py``.
            allowed: Third-party modules the entry allows.

        Returns:
            The problems reported.

        References:
            No mathematical equation is evaluated.

        """
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tests").mkdir()
            (root / "tests" / "helper_x.py").write_text(helper, encoding="utf-8")
            (root / "tests" / "producer.py").write_text(producer, encoding="utf-8")
            entry = {
                "id": "X-01",
                "producer": {
                    "file": "tests/producer.py",
                    "language": "python",
                    "imports_probstat": False,
                    "allowed_third_party": allowed or [],
                },
            }
            return gen.check_producer(root, entry)

    def test_a_local_helper_that_imports_probstat_fails_the_producer(self) -> None:
        """The scan follows repository modules, directly and in two steps."""
        clean = "import math\n"
        self.assertEqual(self._helper_problems(clean, "import helper_x\n"), [])
        for producer in ("import helper_x\n", "from helper_x import thing\n"):
            problems = self._helper_problems("import probstat.linalg\n", producer)
            self.assertEqual(len(problems), 1, producer)
            self.assertIn("helper_x.py", problems[0])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tests").mkdir()
            (root / "tests" / "producer.py").write_text(
                "import helper_x\n", encoding="utf-8"
            )
            (root / "tests" / "helper_x.py").write_text(
                "import helper_y\n", encoding="utf-8"
            )
            (root / "tests" / "helper_y.py").write_text(
                "from probstat import design\n", encoding="utf-8"
            )
            scan = gen.transitive_scan(root, root / "tests" / "producer.py")
            self.assertTrue(scan["imports_probstat"])
            self.assertEqual(
                scan["local_modules"], ["tests/helper_x.py", "tests/helper_y.py"]
            )

    def test_third_party_imports_are_checked_against_the_allowed_list(self) -> None:
        """A producer that imports an unlisted library, even via a helper, fails."""
        problems = self._helper_problems("import numpy\n", "import helper_x\n")
        self.assertEqual(len(problems), 1)
        self.assertIn("numpy", problems[0])
        self.assertIn(gen.META, problems[0])
        self.assertEqual(
            self._helper_problems("import numpy\n", "import helper_x\n", ["numpy"]), []
        )
        # A local helper is not counted as a third-party module.
        scan = gen.transitive_scan(ROOT, ROOT / "tools" / "generate_oracle_registry.py")
        self.assertEqual(scan["third_party"], [])

    def test_evidence_is_matched_inside_the_named_function(self) -> None:
        """A token that occurs elsewhere in the file does not count."""
        entry = _entry("AF-05")
        tag = entry["oracle_types"][2]
        self.assertEqual(gen.check_tags(ROOT, entry), [])
        tag["evidence"]["function"] = "test_af_05_goals"
        self.assertEqual(len(gen.check_tags(ROOT, entry)), 1)
        tag["evidence"]["function"] = "test_no_such_function"
        self.assertEqual(len(gen.check_tags(ROOT, entry)), 1)

    def test_messages_say_what_to_edit_and_what_changed(self) -> None:
        """Unaccounted-file and unknown-ID messages name the table and command."""
        with tempfile.TemporaryDirectory() as folder:
            root = self._fake_root(folder)
            (root / "benchmarks" / "results" / "new_result.json").write_text(
                "{}", "utf-8"
            )
            registry = {"entries": [], "unregistered_data_files": {}}
            message = gen.check_unaccounted_files(root, registry)[0]
        for text in ("DATA_ENTRIES", "UNREGISTERED_DATA_FILES", gen.META, gen.COMMAND):
            self.assertIn(text, message)
        scan = {"AF-99": {"used": {}, "mentioned": ["tests/test_x.py"]}}
        message = gen.check_references(STORED["entries"], scan)[0]
        for text in ("ACCEPTANCE_ENTRIES", gen.META, gen.COMMAND):
            self.assertIn(text, message)
        stored = {k: v for k, v in STORED.items() if k != "mutation_checks"}
        fresh = copy.deepcopy(stored)
        fresh["entries"][4]["consumers"].append(
            {"file": "tests/test_new.py", "tests": []}
        )
        lines = gen.diff_registries(stored, fresh)
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("AF-05: consumers differ"))
        self.assertIn("tests/test_new.py", lines[0])


if __name__ == "__main__":
    unittest.main()
