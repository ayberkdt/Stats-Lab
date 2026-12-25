"""The report on high-dimensional problems against the results that it describes."""

from __future__ import annotations

import importlib.util
import json
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "research" / "tensor-mathematics"


def load_script():
    """Load ``benchmarks/tensor_report.py`` by path."""
    path = ROOT / "benchmarks" / "tensor_report.py"
    spec = importlib.util.spec_from_file_location("tensor_report", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = load_script()


class ReportTests(unittest.TestCase):
    """The tables are generated, and the text agrees with the verdicts."""

    def test_the_tables_are_current(self) -> None:
        """Every table equals what the stored results give now."""
        text = script.REPORT.read_text(encoding="utf-8")
        self.assertEqual(script.filled(text), text)
        self.assertEqual(
            sorted(script.PLACE.findall(text)), sorted(script.TABLES), "a table is lost"
        )

    def test_a_changed_number_is_noticed(self) -> None:
        """A table that was edited by hand differs from the generated one."""
        text = script.REPORT.read_text(encoding="utf-8")
        wrong = text.replace("| Truncation | met |", "| Truncation | **missed** |")
        self.assertNotEqual(wrong, text)
        self.assertEqual(script.filled(wrong), text)

    def test_missed_targets_are_named(self) -> None:
        """No target that was missed is called met, here or in the audit."""
        classes = script.stored("targets")["classes"]
        report = script.targets()
        for found in classes.values():
            verdict = "met" if found["met"] else "**missed**"
            with self.subTest(found["title"]):
                self.assertIn(f"| {found['title']} | {verdict} |", report)
        self.assertEqual(len(classes), 14)
        self.assertTrue(all(found["share"] == 1.0 for found in classes.values()))

    def test_proved_intervals_contain_the_reference(self) -> None:
        """The stored bounds of mean, deviation and event against the references."""
        data = script.stored("uncertainty")
        seen = 0
        for problem, methods in data["results"].items():
            exact = data["references"][problem]
            for name in ("proof", "equation"):
                for line in methods.get(name, []):
                    with self.subTest(problem=problem, budget=line["budget"]):
                        own = exact.get("error_of_mean", 0.0) / exact["sd"]
                        self.assertLessEqual(
                            line["mean"], line["mean_bound"] + 4.0 * own + 1e-7
                        )
                        low, high = line["proved_chance"]
                        self.assertLessEqual(low, exact["chance"])
                        self.assertGreaterEqual(high, exact["chance"])
                        seen += 1
        self.assertGreater(seen, 15)

    def test_numbers_of_the_tables(self) -> None:
        """The rounding of errors, times and counts."""
        self.assertEqual(script.share(0.0123), "1.2 %")
        self.assertEqual(script.share(1e-7), "1e-5 %")
        self.assertEqual(script.share(None), "–")
        self.assertEqual(script.short(math.inf), "–")
        self.assertEqual(script.short(0.25), "0.25")
        self.assertEqual(script.short(1234.0), "1,234")
        self.assertEqual(script.seconds(0.01), "< 0.1")

    def test_results_are_plain_numbers(self) -> None:
        """The stored files are valid JSON without infinite values."""
        for path in sorted((ROOT / "benchmarks" / "results").glob("tensor_*.json")):
            with self.subTest(path.name):
                data = json.loads(
                    path.read_text(encoding="utf-8"), parse_constant=self.fail
                )
                self.assertRegex(data["schema"], r"^uncertis-tensor-[a-z]+/1$")


if __name__ == "__main__":
    unittest.main()
