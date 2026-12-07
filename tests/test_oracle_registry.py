"""Oracle registry: consistency, detection of broken registrations, mutations.

``docs/oracle-registry.json`` is built by ``tools/generate_oracle_registry.py``
from hand-written metadata and from facts read in the repository. This module
checks that the stored registry is consistent with the repository and that the
checks themselves fail on the conditions they are meant to catch: an unknown
fixture ID used by a consumer, a registered fixture with no consumer, a
duplicate ID, a stored data file whose digest differs from the registry, and a
producer that imports ``uncertis`` where the registry says it does not (found
by syntax tree, not by reading the registry text). It also runs the mutation
checks of ``tests/oracle_mutations.py``: three known scientific defects are
installed in memory and the matched existing tests must fail.

Expected digests are computed here with ``hashlib`` on small scratch files; no
expected value comes from the code under test.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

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
        for record in gen.data_records(stored):
            record.pop("history", None)
        changed = gen.diff_registries(stored, rebuilt)
        self.assertEqual(changed, [], "run " + gen.COMMAND)
        self.assertEqual(rebuilt, stored)

    def test_the_coverage_matrix_is_generated_from_the_registry(self) -> None:
        """The Markdown file equals the rendering of the stored registry."""
        text = (ROOT / "docs" / "oracle-coverage.md").read_text("utf-8")
        self.assertEqual(text.replace("\r\n", "\n"), gen.render_markdown(STORED))

    def test_fifteen_acceptance_fixtures_and_the_data_fixtures(self) -> None:
        """AF-01 to AF-15 and the twelve stored-data fixtures are registered."""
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
                "CALIB-AI-01",
                "QUAD-REF-01",
                "OPT-REF-01",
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

    def test_grades_follow_the_tags_and_statistics_have_none(self) -> None:
        """Grades equal the ones derived from the tags; the counts add up."""
        for entry in STORED["entries"]:
            self.assertEqual(
                entry["evidence_grades"], gen.grade_labels(entry["oracle_types"])
            )
        self.assertEqual(_entry("CALIB-SC-01")["evidence_grades"], [])
        self.assertEqual(_entry("AF-01")["evidence_grades"], ["A", "B", "D*"])
        self.assertEqual(_entry("RPARITY-01")["evidence_grades"], ["D"])
        counts = STORED["grade_counts"]
        self.assertEqual(counts, gen.grade_counts(STORED["entries"]))
        self.assertEqual(
            counts["with_A_B_or_C"]
            + counts["with_D_or_E_only"]
            + counts["without_accuracy_grade"],
            len(STORED["entries"]),
        )

    def test_a_tag_outside_the_taxonomy_gets_no_grade(self) -> None:
        """Negative control: an unknown or statistical tag yields no grade."""
        self.assertEqual(gen.grade_labels([{"type": "statistical"}]), [])
        self.assertEqual(
            gen.grade_labels(
                [
                    {"type": "external_library", "optional": True},
                    {"type": "metamorphic"},
                ]
            ),
            ["E", "D*"],
        )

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
            declared: Value of ``imports_uncertis`` in the entry.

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
                    "imports_uncertis": declared,
                },
            }
            return gen.check_producer(root, entry)

    def test_producer_import_of_uncertis_is_found_by_syntax_tree(self) -> None:
        """Imports at any depth, relative imports and dynamic imports count."""
        clean = "import math\nfrom fractions import Fraction\n\nX = Fraction(1)\n"
        self.assertEqual(self._producer_problems(clean, False), [])
        variants = {
            "plain": "import uncertis\n",
            "submodule": "import uncertis.numerics.linalg as la\n",
            "from": "from uncertis.numerics.linalg import cholesky\n",
            "nested": "def f():\n    from uncertis import design\n    return design\n",
            "relative": "from . import sibling\n",
            "dynamic": "import importlib\nm = importlib.import_module(name)\n",
            "builtin": "m = __import__(name)\n",
            "dynamic uncertis": "m = __import__('uncertis.numerics.linalg')\n",
            "relative name": "import importlib\nm = importlib.import_module('.x')\n",
            "string": "NAME = 'uncertis.numerics.linalg'\n",
        }
        for label, source in variants.items():
            with self.subTest(variant=label):
                problems = self._producer_problems(source, False)
                self.assertEqual(len(problems), 1)
                self.assertIn("imports uncertis", problems[0])
                # Declared true: consistent.
                self.assertEqual(self._producer_problems(source, True), [])
        # Declared true without any import is also an inconsistency.
        self.assertEqual(len(self._producer_problems(clean, True)), 1)
        # A mention in a comment is not an import.
        self.assertEqual(
            self._producer_problems("# uses uncertis only in this comment\n", False), []
        )

    def test_a_dynamic_import_of_a_literal_name_is_a_third_party_import(self) -> None:
        """``__import__("scipy")`` is read as that module, not as a hidden import."""
        source = "version = __import__('scipy').__version__\n"
        problems = self._producer_problems(source, False)
        self.assertEqual(len(problems), 1)
        self.assertIn("imports scipy", problems[0])
        self.assertNotIn("imports uncertis", problems[0])
        stdlib = "m = __import__('json')\n"
        self.assertEqual(self._producer_problems(stdlib, False), [])

    def test_real_independent_producers_do_not_import_uncertis(self) -> None:
        """The producers the registry declares independent really are."""
        independent = [
            e["id"]
            for e in STORED["entries"]
            if e["producer"]["imports_uncertis"] is False
        ]
        self.assertEqual(len(independent), 16)
        for identifier in independent:
            entry = _entry(identifier)
            self.assertEqual(gen.check_producer(ROOT, entry), [], identifier)
            self.assertFalse(
                gen.import_scan(ROOT / entry["producer"]["file"])["imports_uncertis"]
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

    def test_each_kind_of_measurement_reference_has_a_caught_mutation(self) -> None:
        """A published, a closed-form and a cross-route fixture each have one."""
        kinds = {e["id"]: e["reference_kind"] for e in SECTION["fixtures"]}
        stored = [m for m in STORED["mutation_checks"] if "fixture" in m]
        self.assertEqual(
            sorted(m["reference_kind"] for m in stored),
            ["closed_form", "cross_route", "published_example"],
        )
        for mutation in stored:
            self.assertEqual(kinds[mutation["fixture"]], mutation["reference_kind"])
            self.assertTrue(mutation["caught"], mutation["key"])
            self.assertEqual(mutation["control_failed"], [])
            self.assertTrue(
                any(
                    mutation["fixture"].lower().replace("-", "_") in test
                    for test in mutation["required_failing_tests"]
                ),
                mutation["key"],
            )

    def test_the_mutation_leaves_no_trace(self) -> None:
        """After a mutation the library behaves as before."""
        from uncertis.numerics import linalg

        before = linalg.log_det_spd(((4.0, 1.0), (1.0, 3.0)))
        with om.omit_log_determinant():
            self.assertEqual(linalg.log_det_spd(((4.0, 1.0), (1.0, 3.0))), 0.0)
        self.assertEqual(linalg.log_det_spd(((4.0, 1.0), (1.0, 3.0))), before)
        self.assertGreater(before, 2.3)

    def test_the_measurement_mutations_leave_no_trace(self) -> None:
        """The three fixture mutations change the result inside and not after."""
        from uncertis.measurement.comparison import reliability
        from uncertis.uq.gum import propagation as gum

        table = [[40.0, 9.0, 1.0], [6.0, 30.0, 4.0], [2.0, 5.0, 23.0]]

        def probe() -> tuple[float, float, float, float]:
            """Read the three quantities that the mutations change.

            Returns:
                Effective degrees of freedom, Type A standard uncertainty of
                the mean, linear and quadratic weighted kappa.

            References:
                No mathematical equation is evaluated.

            """
            return (
                gum.welch_satterthwaite([0.3, 0.4], [10.0, 20.0]).effective_dof,
                gum.type_a_evaluation([1.0, 2.0, 4.0, 7.0]).u_mean,
                reliability.cohen_kappa(table, weights="linear").kappa,
                reliability.cohen_kappa(table, weights="quadratic").kappa,
            )

        before = probe()
        sources = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                ROOT / "src" / "uncertis" / "uq" / "gum" / "propagation.py",
                ROOT
                / "src"
                / "uncertis"
                / "measurement"
                / "comparison"
                / "reliability.py",
            )
        }
        changed = {
            "double-welch-satterthwaite-dof": 0,
            "type-a-without-square-root": 1,
            "swap-weighted-kappa-scheme": 2,
        }
        for mutation in om.MUTATIONS:
            if mutation.key not in changed:
                continue
            with self.subTest(mutation=mutation.key):
                with mutation.apply():
                    inside = probe()
                self.assertNotEqual(
                    inside[changed[mutation.key]], before[changed[mutation.key]]
                )
                self.assertEqual(probe(), before)
        self.assertEqual(
            {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            sources,
        )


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
        for name in ("tests/data", "benchmarks/results", "docs/adr", "src/uncertis"):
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
                    "imports_uncertis": False,
                    "allowed_third_party": allowed or [],
                },
            }
            return gen.check_producer(root, entry)

    def test_a_local_helper_that_imports_uncertis_fails_the_producer(self) -> None:
        """The scan follows repository modules, directly and in two steps."""
        clean = "import math\n"
        self.assertEqual(self._helper_problems(clean, "import helper_x\n"), [])
        for producer in ("import helper_x\n", "from helper_x import thing\n"):
            problems = self._helper_problems(
                "import uncertis.numerics.linalg\n", producer
            )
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
                "from uncertis import design\n", encoding="utf-8"
            )
            scan = gen.transitive_scan(root, root / "tests" / "producer.py")
            self.assertTrue(scan["imports_uncertis"])
            self.assertEqual(
                scan["local_modules"], ["tests/helper_x.py", "tests/helper_y.py"]
            )

    def test_a_literal_dynamic_import_of_a_repository_module_is_followed(self) -> None:
        """``__import__("helper_x")`` reaches the module and what it imports."""
        helper = "import uncertis.numerics.linalg\n"
        for producer in (
            "m = __import__('helper_x')\n",
            "import importlib\nm = importlib.import_module('helper_x')\n",
        ):
            problems = self._helper_problems(helper, producer)
            self.assertEqual(len(problems), 1, producer)
            self.assertIn("helper_x.py", problems[0])
        self.assertEqual(
            self._helper_problems("import math\n", "m = __import__('helper_x')\n"), []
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


#: Evidence class of the catalogue to the kind of reference registered.
KIND_OF_CLASS = {
    "published_value_reproduced": "published_example",
    "analytic": "closed_form",
    "independent_numeric": "cross_route",
    "secondary_example": "secondary_example",
    "convention": "convention",
}
FX_ID = re.compile(r"FX-\d\d-[A-Z0-9]+(?:-[A-Z0-9]+)*")
CATALOGUE = (
    ROOT / "docs" / "research" / "measurement-roadmap" / "data" / "fixtures.json"
)
META = gen.metadata(ROOT)
SECTION = STORED["measurement_fixtures"]


def _fx_entry(identifier: str) -> dict[str, Any]:
    """Return a deep copy of one stored measurement fixture record.

    Args:
        identifier: Fixture ID.

    Returns:
        The copy.

    References:
        No mathematical equation is evaluated.

    """
    for entry in SECTION["fixtures"]:
        if entry["id"] == identifier:
            return copy.deepcopy(entry)
    raise KeyError(identifier)


def _test_names(path: Path) -> set[str]:
    """List the ``test_*`` functions and methods of a file by syntax tree.

    Args:
        path: Python file.

    Returns:
        Names as ``Class.method`` or ``function``.

    References:
        No mathematical equation is evaluated.

    """
    names: set[str] = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            names.update(
                f"{node.name}.{item.name}"
                for item in node.body
                if isinstance(item, ast.FunctionDef) and item.name.startswith("test_")
            )
    return names


class MeasurementFixtureTest(unittest.TestCase):
    """The ``FX-`` fixtures are registered with a reference kind and consumers."""

    catalogue: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        """Load the stored catalogue once.

        References:
            No mathematical equation is evaluated.

        """
        cls.catalogue = json.loads(CATALOGUE.read_text(encoding="utf-8"))

    def test_every_catalogue_fixture_is_registered_once_in_order(self) -> None:
        """The registry lists exactly the 128 catalogue fixtures."""
        ids = [f["id"] for f in self.catalogue["fixtures"]]
        self.assertEqual(len(ids), 128)
        self.assertEqual([e["id"] for e in SECTION["fixtures"]], ids)
        self.assertEqual(SECTION["catalogue"]["counts"]["fixtures"], 128)

    def test_reference_kinds_follow_the_catalogue_evidence_classes(self) -> None:
        """Counts by kind equal counts by evidence class, read from the catalogue."""
        by_class = collections.Counter(
            f["evidence"] for f in self.catalogue["fixtures"]
        )
        by_kind = collections.Counter(e["reference_kind"] for e in SECTION["fixtures"])
        self.assertEqual(
            by_kind,
            collections.Counter({KIND_OF_CLASS[k]: n for k, n in by_class.items()}),
        )
        self.assertEqual(
            dict(by_kind),
            {
                "published_example": 65,
                "closed_form": 52,
                "cross_route": 5,
                "secondary_example": 4,
                "convention": 2,
            },
        )
        for record, entry in zip(
            self.catalogue["fixtures"], SECTION["fixtures"], strict=True
        ):
            self.assertEqual(entry["reference_kind"], KIND_OF_CLASS[record["evidence"]])
            self.assertEqual(
                entry["printed_value_discrepancy"], "source_discrepancy" in record
            )

    def test_every_fx_identifier_in_the_tests_is_registered(self) -> None:
        """A new unregistered ``FX-`` identifier in a test fails this check."""
        found: dict[str, set[str]] = {}
        for path in sorted((ROOT / "tests").rglob("*.py")):
            if path.name == "test_oracle_registry.py":
                continue
            for identifier in FX_ID.findall(path.read_text(encoding="utf-8")):
                found.setdefault(identifier, set()).add(path.name)
        registered = {e["id"] for e in SECTION["fixtures"]}
        self.assertEqual(sorted(set(found) - registered), [])
        self.assertEqual(sorted(registered - set(found)), [])
        self.assertEqual(gen.fx_identifiers_in_tests(ROOT), found_by_path(found))

    def test_each_consumer_file_exists_and_each_listed_test_names_the_fixture(
        self,
    ) -> None:
        """Consumers are real files whose listed tests exist and name the ID."""
        names: dict[str, set[str]] = {}
        for entry in SECTION["fixtures"]:
            self.assertTrue(any(c["tests"] for c in entry["consumers"]), entry["id"])
            for consumer in entry["consumers"]:
                path = ROOT / consumer["file"]
                self.assertTrue(path.is_file(), consumer["file"])
                text = path.read_text(encoding="utf-8")
                self.assertIn(entry["id"], text)
                if consumer["file"] not in names:
                    names[consumer["file"]] = _test_names(path)
                self.assertLessEqual(set(consumer["tests"]), names[consumer["file"]])
                self.assertEqual(consumer["tests"], sorted(consumer["tests"]))

    def test_each_reference_kind_is_valid_and_published_ones_have_a_source(
        self,
    ) -> None:
        """Only a published example has a source; its key is a references entry."""
        references = (ROOT / "docs" / "references.md").read_text(encoding="utf-8")
        keys = set(re.findall(r"^## (REF-[A-Z0-9-]+)\s*$", references, re.MULTILINE))
        for entry in SECTION["fixtures"]:
            self.assertIn(entry["reference_kind"], set(KIND_OF_CLASS.values()))
            published = entry["reference_kind"] == "published_example"
            self.assertEqual(entry["source"] is not None, published, entry["id"])
            if published:
                self.assertIn(entry["source"]["key"], keys, entry["id"])
                self.assertTrue(entry["source"]["location"], entry["id"])

    def test_sources_of_chosen_published_fixtures(self) -> None:
        """Key, location and whether the entry names the location."""
        e2 = _fx_entry("FX-03-TN1900-E2")["source"]
        self.assertEqual(
            (e2["key"], e2["location"]), ("REF-POSSOLO-2015", "Example E2")
        )
        self.assertFalse(e2["location_named_in_reference_entry"])
        e21 = _fx_entry("FX-06-TN1900-E21")["source"]
        self.assertTrue(e21["location_named_in_reference_entry"])
        h1 = _fx_entry("FX-03-GUM-H1")["source"]
        self.assertEqual((h1["key"], h1["location"]), ("REF-JCGM-100-2008", "H.1"))
        longley = _fx_entry("FX-13-STRD-LONGLEY")
        self.assertFalse(longley["source"]["location_named_in_reference_entry"])
        norris = _fx_entry("FX-05-STRD-NORRIS")
        self.assertTrue(norris["source"]["location_named_in_reference_entry"])
        self.assertEqual([Path(p).name for p in norris["data_files"]], ["Norris.dat"])
        self.assertIsNone(_fx_entry("FX-03-TYPEB")["source"])

    def test_a_published_value_is_tied_to_a_stored_output_by_a_literal(self) -> None:
        """Chosen fixtures: the number a test writes is the stored output."""
        stored = {f["id"]: f for f in self.catalogue["fixtures"]}
        entry = _fx_entry("FX-03-GUM-H1")
        self.assertEqual(entry["consumers"][0]["value_link"], "literal_match")
        self.assertEqual(stored["FX-03-GUM-H1"]["outputs"]["u_d_nm"], 9.664)
        text = (ROOT / entry["consumers"][0]["file"]).read_text(encoding="utf-8")
        self.assertIn('"9.664"', text)
        self.assertIn("via assertStored", " ".join(entry["consumers"][0]["tolerances"]))
        link = {e["id"]: gen.best_value_link(e) for e in SECTION["fixtures"]}
        self.assertEqual(
            set(link.values()), {"stored_file", "literal_match", "no_literal_match"}
        )
        self.assertEqual(link["FX-03-IMPLICIT"], "no_literal_match")

    def test_the_catalogue_digests_equal_hashlib_digests(self) -> None:
        """File digests and per-fixture digests are recomputed here."""
        data = CATALOGUE.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(
            SECTION["catalogue"]["sha256_lf"], hashlib.sha256(data).hexdigest()
        )
        for record, entry in zip(
            self.catalogue["fixtures"], SECTION["fixtures"], strict=True
        ):
            text = json.dumps(record, sort_keys=True, separators=(",", ":"))
            self.assertEqual(
                entry["catalogue_digest"],
                hashlib.sha256(text.encode("ascii")).hexdigest(),
                entry["id"],
            )
        for item in SECTION["external_files"]:
            raw = (ROOT / item["path"]).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(item["sha256_lf"], hashlib.sha256(raw).hexdigest())

    def test_the_roadmap_table_agrees_with_the_registry(self) -> None:
        """The generated catalogue table lists the registered fixtures and counts."""
        text = (
            ROOT / "docs" / "research" / "measurement-roadmap" / "20_ORACLE_FIXTURES.md"
        ).read_text(encoding="utf-8")
        heading = re.search(r"Table 20\.1\. (\d+) of (\d+) fixtures pass", text)
        assert heading is not None
        self.assertEqual(heading.groups(), ("128", "128"))
        rows = re.findall(r"^\| (FX-[^ |]+) \|", text, re.MULTILINE)
        self.assertEqual(rows, [e["id"] for e in SECTION["fixtures"]])
        counts = re.search(r"Evidence classes: ([^\n]+?)\. Full inputs", text)
        assert counts is not None
        listed = {
            name: int(number)
            for number, name in re.findall(r"(\d+) (\w+)", counts.group(1))
        }
        by_kind = collections.Counter(e["reference_kind"] for e in SECTION["fixtures"])
        self.assertEqual(
            {KIND_OF_CLASS[name]: n for name, n in listed.items()}, dict(by_kind)
        )

    def test_the_producer_is_independent_of_uncertis(self) -> None:
        """The catalogue generator imports no ``uncertis`` (syntax tree)."""
        producer = SECTION["producer"]
        self.assertIs(producer["imports_uncertis"], False)
        self.assertEqual(
            producer["found_third_party_imports"], ["mpmath", "numpy", "scipy"]
        )
        self.assertEqual(
            gen.check_producer(ROOT, {"id": "FX-catalogue", "producer": producer}), []
        )
        tree = ast.parse((ROOT / producer["file"]).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual((node.module or "").split(".")[0], "uncertis")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name.split(".")[0], "uncertis")


def found_by_path(found: dict[str, set[str]]) -> dict[str, set[str]]:
    """Return ``found`` with each file name expanded to its repository path.

    Args:
        found: ``{id: {file name}}``.

    Returns:
        ``{id: {tests/...}}`` (names are unique within ``tests``).

    References:
        No mathematical equation is evaluated.

    """
    paths = {
        p.name: p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").rglob("*.py")
    }
    return {i: {paths[n] for n in names} for i, names in found.items()}


class MeasurementDetectionTest(unittest.TestCase):
    """Each measurement check fails on the broken registration it is meant to catch."""

    def _problems(self, entry: dict[str, Any]) -> list[str]:
        """Run the per-fixture check on a modified record.

        Args:
            entry: A record, possibly corrupted.

        Returns:
            The problems reported.

        References:
            No mathematical equation is evaluated.

        """
        problems: list[str] = gen.check_measurement_entry(
            ROOT, entry, META.MEASUREMENT, "published_example"
        )
        return problems

    def test_an_unregistered_identifier_in_a_test_is_reported(self) -> None:
        """A new ``FX-`` ID in a test file names the catalogue and the command."""
        registered = [e["id"] for e in SECTION["fixtures"]]
        # Built at run time so the catalogue check of the test files does not
        # read this invented identifier as a fixture mentioned by a test.
        invented = "FX-" + "99-NEW-CHECK"
        used = {invented: {"tests/test_x.py"}, registered[0]: {"tests/y.py"}}
        problems = gen.unregistered_fx_problems(used, registered, META.MEASUREMENT)
        self.assertEqual(len(problems), 1)
        for text in (
            invented,
            "tests/test_x.py",
            "fixtures.json",
            gen.COMMAND,
        ):
            self.assertIn(text, problems[0])

    def test_dropping_a_fixture_from_the_registry_is_reported(self) -> None:
        """A catalogue fixture that is not registered is found, and so is its use."""
        registry = copy.deepcopy(STORED)
        dropped = registry["measurement_fixtures"]["fixtures"].pop(5)["id"]
        problems = gen.check_measurement(ROOT, registry, META.MEASUREMENT)
        self.assertEqual(len(problems), 2, problems)
        self.assertTrue(all(dropped in p for p in problems))

    def test_a_published_example_needs_a_source_and_others_have_none(self) -> None:
        """The source rule holds in both directions."""
        entry = _fx_entry("FX-03-GUM-H1")
        entry["source"] = None
        self.assertEqual(len(self._problems(entry)), 1)
        entry = _fx_entry("FX-03-TYPEB")
        entry["source"] = _fx_entry("FX-03-GUM-H1")["source"]
        self.assertEqual(len(self._problems(entry)), 1)
        entry = _fx_entry("FX-03-TYPEB")
        entry["reference_kind"] = "recalled"
        self.assertEqual(len(self._problems(entry)), 1)

    def test_a_missing_reference_key_or_a_stale_location_text_is_reported(self) -> None:
        """The source key must be in references.md and the named text still there."""
        entry = _fx_entry("FX-06-TN1900-E21")
        entry["source"]["key"] = "REF-NO-SUCH-SOURCE"
        self.assertIn("not in docs/references.md", self._problems(entry)[0])
        entry = _fx_entry("FX-06-TN1900-E21")
        entry["source"]["named_token"] = "E99 (no such example"
        self.assertIn("no longer contains", self._problems(entry)[0])

    def test_a_fixture_no_test_names_is_reported(self) -> None:
        """Without a test that names it the fixture is reported."""
        entry = _fx_entry("FX-03-GUM-H1")
        entry["consumers"] = []
        self.assertIn("no test names", self._problems(entry)[0])
        entry = _fx_entry("FX-03-GUM-H1")
        entry["consumers"][0]["tests"] = []
        self.assertEqual(len(self._problems(entry)), 1)

    def test_a_missing_consumer_file_or_test_is_reported(self) -> None:
        """A deleted file and a deleted test are found, not raised."""
        entry = _fx_entry("FX-03-GUM-H1")
        entry["consumers"][0]["file"] = "tests/test_no_such_file.py"
        self.assertIn("is missing", self._problems(entry)[0])
        entry = _fx_entry("FX-03-GUM-H1")
        entry["consumers"][0]["tests"].append("Missing.test_gone")
        self.assertIn("has no test Missing.test_gone", self._problems(entry)[0])

    def test_a_stale_tolerance_is_reported(self) -> None:
        """A tolerance text that the tests no longer hold is found."""
        entry = _fx_entry("FX-03-GUM-H1")
        entry["consumers"][0]["tolerances"].append("delta=1e-99")
        self.assertIn("1e-99", self._problems(entry)[0])
        entry = _fx_entry("FX-03-GUM-H1")
        entry["consumers"][0]["tolerances"].append("via assertNowhere: not resolved")
        self.assertIn("assertNowhere", self._problems(entry)[0])

    def test_a_changed_catalogue_record_or_file_needs_a_reason(self) -> None:
        """A changed per-fixture digest or file digest is reported, and refused."""
        registry = copy.deepcopy(STORED)
        registry["measurement_fixtures"]["fixtures"][3]["catalogue_digest"] = "0" * 64
        registry["measurement_fixtures"]["external_files"][0]["sha256_lf"] = "1" * 64
        problems = gen.check_measurement(ROOT, registry, META.MEASUREMENT)
        self.assertEqual(len(problems), 2, problems)
        self.assertIn("--reason", problems[0])
        self.assertIn("Norris.dat", problems[1])
        old = copy.deepcopy(STORED)
        old["measurement_fixtures"]["catalogue"]["sha256_lf"] = "2" * 64
        new = copy.deepcopy(STORED)
        new.pop("mutation_checks")
        with self.assertRaises(SystemExit):
            gen.carry_history(new, old, None)
        changed = gen.carry_history(new, old, "regenerated")
        self.assertEqual(changed, [SECTION["catalogue"]["path"]])
        self.assertEqual(
            new["measurement_fixtures"]["catalogue"]["history"],
            [{"sha256_lf": "2" * 64, "reason": "regenerated"}],
        )

    def test_an_unregistered_external_data_file_is_reported(self) -> None:
        """A new file under the external data folder needs a registration."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            external = root / META.MEASUREMENT["external_directory"] / "strd"
            external.mkdir(parents=True)
            registered = SECTION["external_files"][0]["path"]
            (root / registered).write_bytes(b"data")
            (external / "New.dat").write_bytes(b"data")
            problems = gen.check_external_files(root, SECTION, META.MEASUREMENT)
        self.assertEqual(len(problems), 1)
        for text in ("New.dat", "external_files", gen.COMMAND):
            self.assertIn(text, problems[0])

    def test_a_producer_that_imports_uncertis_or_an_unlisted_module_fails(self) -> None:
        """The measurement producer gets the same import checks as the others."""
        producer = copy.deepcopy(SECTION["producer"])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "gen.py").write_text("import uncertis\nimport numpy\n", "utf-8")
            producer["file"] = "gen.py"
            problems = gen.check_producer(root, {"id": "FX", "producer": producer})
            self.assertIn("imports uncertis", problems[0])
            (root / "gen.py").write_text("import numpy\nimport pandas\n", "utf-8")
            problems = gen.check_producer(root, {"id": "FX", "producer": producer})
            self.assertIn("pandas", problems[0])

    def test_the_command_line_check_accepts_history_on_measurement_records(
        self,
    ) -> None:
        """A reasoned refresh keeps ``history`` on every data file record."""
        stored = copy.deepcopy(STORED)
        note = [{"sha256_lf": "2" * 64, "reason": "regenerated after a review"}]
        section = stored["measurement_fixtures"]
        section["catalogue"]["history"] = note
        for record in section["external_files"]:
            record["history"] = note
        stored["entries"][0]["data_files"][:1] = [
            {**r, "history": note} for r in stored["entries"][0]["data_files"][:1]
        ]
        self.assertGreater(len(gen.data_records(stored)), 14)
        with mock.patch.object(gen, "existing_registry", return_value=stored):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = gen.main([])
        self.assertEqual((code, output.getvalue()), (0, ""))

    def _tolerances(self, source: str, test: str) -> set[str]:
        """Read the tolerances of one test of a scratch module.

        Args:
            source: Python source of the module.
            test: Name of a test function in it.

        Returns:
            The tolerances that the generator records for the test.

        References:
            No mathematical equation is evaluated.

        """
        tree = gen.parse_text(source)
        helpers = gen.helper_definitions(gen.enclosing_chain(tree))
        profile = gen.profile_tests(tree, source, {test}, helpers)
        tolerances: set[str] = profile[test]["tolerances"]
        return tolerances

    def test_a_tolerance_passed_to_a_helper_is_recorded_as_passed(self) -> None:
        """A positional or keyword value replaces the default of the helper."""
        source = (
            "import math\nimport unittest\n\n\n"
            "class T(unittest.TestCase):\n"
            "    def assertRel(self, actual, expected, tol=1e-12):\n"
            "        self.assertTrue(math.isclose(actual, expected, rel_tol=tol))\n\n"
            "    def assertKw(self, a, b, *, extra=0.0):\n"
            "        self.assertLessEqual(abs(a - b), 1e-9 + extra)\n\n"
            "    def test_default(self):\n"
            "        self.assertRel(1.0, 1.0)\n\n"
            "    def test_positional(self):\n"
            "        self.assertRel(1.0, 1.0, 1e-3)\n\n"
            "    def test_keyword(self):\n"
            "        self.assertRel(1.0, 1.0, tol=1e-6)\n\n"
            "    def test_extra(self):\n"
            "        self.assertKw(1.0, 1.0, extra=1e-6)\n"
        )
        self.assertEqual(
            self._tolerances(source, "T.test_default"), {"via assertRel: tol=1e-12"}
        )
        self.assertEqual(
            self._tolerances(source, "T.test_positional"), {"via assertRel: tol=1e-3"}
        )
        self.assertEqual(
            self._tolerances(source, "T.test_keyword"),
            {"tol=1e-6", "via assertRel: tol=1e-6"},
        )
        self.assertEqual(
            self._tolerances(source, "T.test_extra"), {"via assertKw: extra=1e-6"}
        )

    def test_an_isclose_inside_a_helper_and_a_bound_are_read(self) -> None:
        """The helper's ``rel_tol`` and the limit of an order assertion are kept."""
        source = (
            "import math\nimport unittest\n\n\n"
            "class T(unittest.TestCase):\n"
            "    def assertRel(self, actual, expected):\n"
            "        self.assertTrue(\n"
            "            math.isclose(\n"
            "                actual, expected, rel_tol=1e-12, abs_tol=1e-300\n"
            "            )\n"
            "        )\n\n"
            "    def test_rel(self):\n"
            "        self.assertRel(1.0, 1.0)\n\n"
            "    def test_bound(self):\n"
            "        self.assertLessEqual(abs(1.0 - 1.0), 1e-18)\n"
        )
        self.assertEqual(
            self._tolerances(source, "T.test_rel"),
            {"via assertRel: abs_tol=1e-300, rel_tol=1e-12"},
        )
        self.assertEqual(self._tolerances(source, "T.test_bound"), {"bound<=1e-18"})

    def test_the_stored_tolerances_include_the_positional_overrides(self) -> None:
        """FX-03-TN1900-E4 passes 1e-3 to ``assertRel``; the record says so."""
        consumer = next(
            c
            for c in _fx_entry("FX-03-TN1900-E4")["consumers"]
            if c["file"] == "tests/test_uq_gum_examples.py"
        )
        self.assertIn("via assertRel: tol=1e-3", consumer["tolerances"])
        unresolved = [
            (e["id"], t)
            for e in SECTION["fixtures"]
            for c in e["consumers"]
            for t in c["tolerances"]
            if "not resolved" in t
        ]
        self.assertLessEqual(len(unresolved), 1, unresolved)

    def test_consumers_are_test_modules_and_the_structure_test_is_no_value_link(
        self,
    ) -> None:
        """No helper module is a consumer; a structure test links no stored value."""
        for entry in SECTION["fixtures"]:
            for consumer in entry["consumers"]:
                name = consumer["file"].rsplit("/", 1)[-1]
                self.assertTrue(name.startswith("test_"), consumer["file"])
                self.assertLessEqual(
                    set(consumer["named_in_body"]), set(consumer["tests"])
                )
                if consumer["file"] in gen.META_TEST_FILES:
                    self.assertNotEqual(consumer["value_link"], "stored_file")

    def test_the_difference_report_names_the_changed_fixture(self) -> None:
        """A changed record, a new fixture and a changed file are listed."""
        fresh = copy.deepcopy(SECTION)
        fresh["fixtures"][2]["consumers"][0]["tests"].append("X.test_new")
        fresh["fixtures"].pop()
        fresh["external_files"][1]["sha256_lf"] = "3" * 64
        lines = gen.diff_measurement(SECTION, fresh)
        self.assertEqual(
            lines,
            [
                "measurement data file "
                + SECTION["external_files"][1]["path"]
                + " differs",
                SECTION["fixtures"][2]["id"] + ": differs in consumers",
                SECTION["fixtures"][-1]["id"] + ": measurement fixture is gone",
            ],
        )
        self.assertEqual(gen.diff_measurement(SECTION, SECTION), [])


if __name__ == "__main__":
    unittest.main()
