"""Tests for the proof-to-code matrix of the Lean sources.

The checks need no Lean installation: they read the ``.lean`` files as text and
the Python sources through the syntax tree. The negative controls work on
in-memory copies of the metadata and never touch a file.

References:
    [REF-PYTHON-AST]. No mathematical equation is evaluated.

"""

from __future__ import annotations

import copy
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_builder():
    """Load ``tools/build_proof_matrix.py`` by path.

    Returns:
        The imported module.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    path = ROOT / "tools" / "build_proof_matrix.py"
    spec = importlib.util.spec_from_file_location("build_proof_matrix", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = _load_builder()


def _problems(records: list[dict]) -> list[str]:
    """Run every checker on the given records.

    Args:
        records: Metadata records, possibly altered.

    Returns:
        The error messages.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    errors, _ = builder.check_records(records, ROOT)
    return errors


class StoredMatrixTests(unittest.TestCase):
    """The stored files match the sources."""

    def test_stored_files_are_current(self) -> None:
        """Both stored files equal what the builder generates now.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        json_text, md_text, errors = builder.generate(ROOT)
        self.assertEqual(errors, [])
        self.assertEqual(builder.stored_differences(ROOT, json_text, md_text), [])

    def test_every_lean_file_is_listed(self) -> None:
        """Every Lean file under ``formal/StatsLabFormal`` has at least one row.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        import json

        stored = json.loads(builder.read_text(ROOT / builder.OUT_JSON))
        listed = {row["lean_file"] for row in stored["records"]}
        on_disk = {
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / "formal" / "StatsLabFormal").glob("*.lean")
        }
        self.assertTrue(on_disk)
        self.assertEqual(on_disk - listed, set())

    def test_no_row_has_tests_without_a_consumer(self) -> None:
        """A row without a consumer lists no test.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        for record in builder.load_records(ROOT):
            if record["consumer"] is None:
                self.assertEqual(record["tests"], [], record["theorem"])

    def test_no_forbidden_tokens_in_lean_sources(self) -> None:
        """No Lean source contains ``sorry`` or ``admit`` outside comments.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        _, facts = builder.check_records(builder.load_records(ROOT), ROOT)
        for path, info in facts.items():
            self.assertEqual(info["forbidden_tokens"], [], path)


class LeanScanTests(unittest.TestCase):
    """The Lean text scanner on small inputs."""

    def test_comments_hide_tokens_and_declarations(self) -> None:
        """Tokens and declarations inside comments are ignored.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        text = (
            "/- sorry /- nested -/ admit -/\n-- sorry\n"
            "namespace A\ntheorem t : True := trivial\nend A\n"
        )
        self.assertEqual(builder.forbidden_tokens(text), [])
        self.assertEqual(builder.declared_names(text), {"A.t"})
        self.assertEqual(
            builder.forbidden_tokens("theorem t : True := by sorry\n"), ["sorry"]
        )

    def test_nested_namespaces_qualify_names(self) -> None:
        """Nested namespaces and dotted names are qualified like Lean does.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        text = (
            "namespace A\nnamespace B\nlemma x : True := trivial\nend B\n"
            "theorem B.y : True := trivial\nend A\n"
        )
        self.assertEqual(builder.declared_names(text), {"A.B.x", "A.B.y"})


class NegativeControlTests(unittest.TestCase):
    """The checker reports each kind of broken record."""

    def setUp(self) -> None:
        """Copy the metadata and confirm that it passes unchanged.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        self.records = builder.load_records(ROOT)
        self.assertEqual(_problems(self.records), [])

    def _with_consumer(self) -> dict:
        """Return a copy of a record that has a consumer and a test.

        Returns:
            A deep copy of the first such record.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        for index, record in enumerate(self.records):
            if record["consumer"] is not None and record["tests"]:
                return index, copy.deepcopy(record)
        raise AssertionError("no record with a consumer and a test")

    def test_wrong_theorem_name(self) -> None:
        """A theorem name that the Lean file does not declare is reported.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        index, record = self._with_consumer()
        record["theorem"] = record["theorem"] + "_typo"
        self.records[index] = record
        errors = _problems(self.records)
        self.assertTrue(
            any("_typo" in e and "not declared" in e for e in errors), errors
        )

    def test_missing_consumer(self) -> None:
        """A consumer name that is not defined in its file is reported.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        index, record = self._with_consumer()
        record["consumer"]["name"] = "no_such_function"
        self.records[index] = record
        errors = _problems(self.records)
        self.assertTrue(any("no_such_function" in e for e in errors), errors)

    def test_missing_test(self) -> None:
        """A test name that is not defined in its file is reported.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        index, record = self._with_consumer()
        record["tests"][0]["name"] = "test_no_such_case"
        self.records[index] = record
        errors = _problems(self.records)
        self.assertTrue(any("test_no_such_case" in e for e in errors), errors)

    def test_changed_lean_hash(self) -> None:
        """A changed Lean file makes the stored matrix stale.

        References:
            [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

        """
        json_text, _, errors = builder.generate(ROOT)
        self.assertEqual(errors, [])
        import json

        current = json.loads(json_text)
        stored = copy.deepcopy(current)
        path = next(iter(stored["files"]))
        stored["files"][path]["sha256"] = "0" * 64
        messages = builder.stale_records(stored, current)
        self.assertTrue(
            any(path in m and "SHA-256 changed" in m for m in messages), messages
        )

    def test_vocabulary_violations(self) -> None:
        """A relation or gap outside the vocabulary is reported.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        bad = copy.deepcopy(self.records[0])
        bad["relation"] = "verified by Lean"
        self.assertTrue(any("relation" in e for e in builder.check_vocabulary(bad)))
        bad = copy.deepcopy(self.records[0])
        bad["gap"] = ["something else"]
        self.assertTrue(any("gap" in e for e in builder.check_vocabulary(bad)))

    def test_unknown_adr_and_equation(self) -> None:
        """An ADR without a file and an unregistered equation key are reported.

        References:
            [REF-PYTHON-AST]. No mathematical equation is evaluated.

        """
        record = copy.deepcopy(self.records[0])
        record["adr"] = [9999]
        record["equation"] = "EQ-NO-SUCH-KEY-999"
        errors = builder.check_references(
            record, builder.adr_numbers(ROOT), builder.equation_keys(ROOT)
        )
        self.assertEqual(len(errors), 2, errors)


if __name__ == "__main__":
    unittest.main()
