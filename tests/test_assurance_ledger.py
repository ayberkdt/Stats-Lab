"""Finding ledger of the assurance programme: consistency and negative controls.

``docs/research/numerical-assurance-ledger.json`` lists every finding with its
decision record, severity, status and covering test files, and
``tools/assurance_ledger.py`` checks it and applies the release rule. This
module checks the stored ledger against the repository and then shows that the
checker fails where it must: on an unknown severity or status, a repeated
identifier, a missing decision record, a missing test file, a claimed repair
without a test, an unfinished finding without a note, and a record whose
Context section numbers a different count of findings than the ledger holds.
The release rule is exercised in both directions, and the test runner of the
tool is run on a scratch repository with one passing, one failing and one
uncollectable test file, so that the four outcomes stay distinct.

The negative controls work on scratch directories and on in-memory copies;
they never write to the repository.

References:
    [REF-PYTHON-UNITTEST]. No mathematical equation is evaluated.

"""

from __future__ import annotations

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _load_tool() -> Any:
    """Load ``tools/assurance_ledger.py`` by path.

    Returns:
        The imported module.

    References:
        [REF-PYTHON-UNITTEST]. No mathematical equation is evaluated.

    """
    path = ROOT / "tools" / "assurance_ledger.py"
    spec = importlib.util.spec_from_file_location("assurance_ledger", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _load_tool()

RECORD = """# ADR-9001: scratch record

## Context

1. **First finding (P1).** Text.
2. **Second finding (P2).** Text.

## Decision

1. **Not a finding.** Text.
"""


def _finding(**changes: Any) -> dict[str, Any]:
    """Return a consistent scratch finding with the given fields replaced.

    Args:
        **changes: Fields to replace.

    Returns:
        The finding.

    References:
        [REF-PYTHON-UNITTEST]. No mathematical equation is evaluated.

    """
    finding: dict[str, Any] = {
        "id": "ADR-9001.1",
        "record": "ADR-9001",
        "severity": "P1",
        "status": "fixed",
        "title": "First finding",
        "tests": ["tests/test_passes.py"],
        "note": "",
    }
    finding.update(changes)
    return finding


def _ledger(*findings: dict[str, Any]) -> dict[str, Any]:
    """Return a scratch ledger; with no argument, the consistent one.

    Args:
        *findings: Findings to hold in place of the two consistent ones.

    Returns:
        The ledger.

    References:
        [REF-PYTHON-UNITTEST]. No mathematical equation is evaluated.

    """
    held = list(findings) or [
        _finding(),
        _finding(id="ADR-9001.2", severity="P2", title="Second finding"),
    ]
    return {"schema": 1, "numbered_records": {"ADR-9001": 2}, "findings": held}


class ScratchRepository(unittest.TestCase):
    """Base class: a scratch repository with one record and three test files."""

    def setUp(self) -> None:
        """Create the scratch repository.

        References:
            [REF-PYTHON-UNITTEST]. No mathematical equation is evaluated.

        """
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.root = Path(self._directory.name)
        (self.root / "docs" / "adr").mkdir(parents=True)
        (self.root / "tests").mkdir()
        (self.root / "docs" / "adr" / "ADR-9001-scratch-record.md").write_text(
            RECORD, encoding="utf-8"
        )
        (self.root / "tests" / "test_passes.py").write_text(
            "def test_passes():\n    assert True\n", encoding="utf-8"
        )
        (self.root / "tests" / "test_fails.py").write_text(
            "def test_fails():\n    assert False\n", encoding="utf-8"
        )
        (self.root / "tests" / "test_broken.py").write_text(
            "def test_broken(:\n", encoding="utf-8"
        )

    def problems(self, ledger: dict[str, Any]) -> list[str]:
        """Return the checker's problems for a ledger in the scratch repository.

        Args:
            ledger: Ledger to check.

        Returns:
            The problems.

        References:
            [REF-PYTHON-UNITTEST]. No mathematical equation is evaluated.

        """
        return list(tool.check(ledger, self.root))

    def assert_one_problem(self, ledger: dict[str, Any], fragment: str) -> None:
        """Assert that the checker reports a problem that contains ``fragment``.

        Args:
            ledger: Ledger to check.
            fragment: Text the problem must contain.

        References:
            [REF-PYTHON-UNITTEST]. No mathematical equation is evaluated.

        """
        problems = self.problems(ledger)
        self.assertTrue(
            any(fragment in problem for problem in problems),
            f"no problem containing {fragment!r} in {problems}",
        )


class CheckerTests(ScratchRepository):
    """The checker accepts a consistent ledger and names each inconsistency."""

    def test_consistent_ledger_has_no_problem(self) -> None:
        """The scratch ledger is accepted as it stands."""
        self.assertEqual(self.problems(_ledger()), [])

    def test_numbered_items_are_counted_in_the_context_section_only(self) -> None:
        """Numbered items after the Decision heading are not findings."""
        path = self.root / "docs" / "adr" / "ADR-9001-scratch-record.md"
        self.assertEqual(tool.numbered_findings(path), 2)

    def test_wrong_schema(self) -> None:
        """A ledger of another schema is a problem."""
        ledger = _ledger()
        ledger["schema"] = 2
        self.assert_one_problem(ledger, "schema is 2")

    def test_empty_ledger(self) -> None:
        """A ledger without findings is a problem, not a pass."""
        ledger = _ledger()
        ledger["findings"] = []
        self.assert_one_problem(ledger, "no findings")

    def test_unknown_vocabulary(self) -> None:
        """A severity or status outside the vocabulary is named."""
        second = _finding(id="ADR-9001.2", severity="P2")
        self.assert_one_problem(
            _ledger(_finding(severity="critical"), second), "unknown severity"
        )
        self.assert_one_problem(
            _ledger(_finding(status="done"), second), "unknown status"
        )

    def test_extra_or_missing_field(self) -> None:
        """An entry must carry exactly the fields of the schema."""
        extra = _finding()
        extra["owner"] = "nobody"
        self.assert_one_problem(_ledger(extra), "exactly the fields")
        missing = _finding()
        del missing["note"]
        self.assert_one_problem(_ledger(missing), "exactly the fields")

    def test_repeated_identifier(self) -> None:
        """Two entries with one identifier are a problem."""
        self.assert_one_problem(_ledger(_finding(), _finding()), "used twice")

    def test_missing_decision_record(self) -> None:
        """A record without a file is a problem."""
        second = _finding(id="ADR-9001.2", severity="P2")
        self.assert_one_problem(
            _ledger(_finding(record="ADR-9002"), second),
            "no decision record file for ADR-9002",
        )
        self.assert_one_problem(
            _ledger(_finding(record="record 9001"), second), "is not ADR-NNNN"
        )

    def test_missing_test_file(self) -> None:
        """A covering test that does not exist is a problem."""
        second = _finding(id="ADR-9001.2", severity="P2")
        self.assert_one_problem(
            _ledger(_finding(tests=["tests/test_absent.py"]), second),
            "test file tests/test_absent.py does not exist",
        )

    def test_repair_without_test(self) -> None:
        """A finding that claims a repair or a report needs a covering test."""
        second = _finding(id="ADR-9001.2", severity="P2")
        for status in ("verified", "fixed", "declared", "partial"):
            with self.subTest(status=status):
                self.assert_one_problem(
                    _ledger(_finding(status=status, tests=[], note="rest"), second),
                    "without a covering test",
                )

    def test_unfinished_finding_without_note(self) -> None:
        """An unfinished finding must say what is left."""
        second = _finding(id="ADR-9001.2", severity="P2")
        for status in ("partial", "open", "deferred", "unreproduced"):
            with self.subTest(status=status):
                self.assert_one_problem(
                    _ledger(_finding(status=status, note=" "), second),
                    "needs a note",
                )

    def test_count_of_numbered_findings(self) -> None:
        """A finding dropped from the ledger or the record is noticed."""
        self.assert_one_problem(
            _ledger(_finding()), "1 ledger entries for 2 numbered findings"
        )
        ledger = _ledger()
        ledger["numbered_records"]["ADR-9001"] = 3
        self.assert_one_problem(ledger, "numbers 2 findings, the ledger expects 3")


class GateTests(ScratchRepository):
    """The release rule blocks on an unfinished critical finding only."""

    def test_open_or_partial_critical_finding_blocks(self) -> None:
        """P0 and P1 with status ``open`` or ``partial`` block."""
        for severity in ("P0", "P1"):
            for status in ("open", "partial"):
                with self.subTest(severity=severity, status=status):
                    ledger = _ledger(
                        _finding(severity=severity, status=status, note="rest"),
                        _finding(id="ADR-9001.2", severity="P2"),
                    )
                    self.assertEqual(self.problems(ledger), [])
                    self.assertEqual(tool.blockers(ledger), ["ADR-9001.1"])

    def test_finished_or_minor_finding_does_not_block(self) -> None:
        """A declared critical finding and an open minor one do not block."""
        ledger = _ledger(
            _finding(severity="P0", status="declared"),
            _finding(id="ADR-9001.2", severity="P2", status="open", note="rest"),
        )
        self.assertEqual(self.problems(ledger), [])
        self.assertEqual(tool.blockers(ledger), [])

    def test_summary_counts_every_finding_once(self) -> None:
        """The printed table adds up to the number of findings."""
        ledger = _ledger()
        rows = [line for line in tool.summary(ledger)[2:]]
        total = sum(int(row.strip("|").split("|")[-1]) for row in rows)
        self.assertEqual(total, len(ledger["findings"]))


class RunnerTests(ScratchRepository):
    """The runner keeps pass, failure, infrastructure error and not-run apart."""

    def test_exit_codes(self) -> None:
        """Only exit code 1 is a test failure."""
        self.assertEqual(tool.outcome_of(0), "PASS")
        self.assertEqual(tool.outcome_of(1), "FAIL")
        for code in (2, 3, 4, 5, -9):
            with self.subTest(code=code):
                self.assertEqual(tool.outcome_of(code), "INFRA_ERROR")

    def test_four_outcomes_on_a_scratch_repository(self) -> None:
        """Each finding gets the worst outcome of its files."""
        ledger = _ledger(
            _finding(id="passes"),
            _finding(id="fails", tests=["tests/test_passes.py", "tests/test_fails.py"]),
            _finding(
                id="broken", tests=["tests/test_fails.py", "tests/test_broken.py"]
            ),
            _finding(id="absent", tests=["tests/test_absent.py"]),
            _finding(id="none", severity="research", record=None, tests=[]),
        )
        report = tool.run(ledger, self.root)
        self.assertEqual(
            {name: entry["outcome"] for name, entry in report["files"].items()},
            {
                "tests/test_passes.py": "PASS",
                "tests/test_fails.py": "FAIL",
                "tests/test_broken.py": "INFRA_ERROR",
                "tests/test_absent.py": "INFRA_ERROR",
            },
        )
        self.assertEqual(
            report["findings"],
            {
                "passes": "PASS",
                "fails": "FAIL",
                "broken": "INFRA_ERROR",
                "absent": "INFRA_ERROR",
                "none": "NOT_RUN",
            },
        )


class StoredLedgerTests(unittest.TestCase):
    """The ledger of the repository is consistent with the repository."""

    ledger: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        """Read the stored ledger once.

        References:
            [REF-PYTHON-UNITTEST]. No mathematical equation is evaluated.

        """
        cls.ledger = tool.load(ROOT)

    def test_stored_ledger_is_consistent(self) -> None:
        """The checker finds no problem in the stored ledger."""
        self.assertEqual(tool.check(self.ledger, ROOT), [])

    def test_stored_ledger_is_canonical_json(self) -> None:
        """The file is the canonical serialisation of its content."""
        text = (ROOT / tool.LEDGER).read_text(encoding="utf-8").replace("\r\n", "\n")
        self.assertEqual(text, json.dumps(self.ledger, indent=1) + "\n")

    def test_every_wave_record_is_counted(self) -> None:
        """A record with numbered findings is listed under ``numbered_records``."""
        listed = set(self.ledger["numbered_records"])
        used = {f["record"] for f in self.ledger["findings"] if "." in f["id"]}
        self.assertEqual(used - listed, set())

    def test_an_injected_open_critical_finding_blocks(self) -> None:
        """The rule fires on the stored ledger when a P0 finding is opened."""
        altered = copy.deepcopy(self.ledger)
        before = tool.blockers(altered)
        target = next(f for f in altered["findings"] if f["id"] not in before)
        target["severity"], target["status"], target["note"] = "P0", "open", "x"
        self.assertEqual(
            tool.blockers(altered),
            sorted(
                [*before, target["id"]],
                key=[f["id"] for f in altered["findings"]].index,
            ),
        )

    def test_a_removed_test_file_is_a_problem(self) -> None:
        """The check fires on the stored ledger when a listed test is missing."""
        altered = copy.deepcopy(self.ledger)
        target = next(f for f in altered["findings"] if f["tests"])
        target["tests"] = [*target["tests"], "tests/test_no_such_file.py"]
        problems = tool.check(altered, ROOT)
        self.assertEqual(len(problems), 1)
        self.assertIn("tests/test_no_such_file.py does not exist", problems[0])


if __name__ == "__main__":
    unittest.main()
