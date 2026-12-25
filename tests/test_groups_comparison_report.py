"""The report with comparisons against the results that it describes."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    """Load ``benchmarks/groups_report.py`` by path."""
    path = ROOT / "benchmarks" / "groups_report.py"
    spec = importlib.util.spec_from_file_location("groups_report", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = load_script()


class ReportTests(unittest.TestCase):
    """The tables are generated, and the text agrees with the numbers."""

    def test_the_tables_are_current(self) -> None:
        """Every table equals what the stored results give now."""
        text = script.REPORT.read_text(encoding="utf-8")
        self.assertEqual(script.filled(text), text)
        self.assertEqual(sorted(script.PLACE.findall(text)), sorted(script.TABLES))

    def test_claims_of_the_new_methods(self) -> None:
        """What the summary says for the methods of this step."""
        filters = script.stored("filters")["no compass"]
        self.assertGreater(filters["usual"]["normalized_square"], 2.0)
        self.assertLess(filters["group"]["normalized_square"], 1.6)
        regions = script.stored("regions")["absorber"]
        self.assertEqual(regions["proved"]["regions"], 3)
        low, high = (regions["proved"][k] for k in ("low", "high"))
        sampled = regions["samples"]
        self.assertLess(low - 3.0 * sampled["deviation"], sampled["probability"])
        self.assertGreater(high + 3.0 * sampled["deviation"], sampled["probability"])
        for plane in script.stored("regions")["plane"]:
            self.assertTrue(plane["low"] <= plane["exact"] <= plane["high"])
        grids = script.stored("mixtures")["several grids"]
        self.assertGreater(grids["cells_for_one_grid"], 8.0 * grids["cells"])
        memory = script.stored("memory")["smooth"]
        self.assertLess(memory["collocation"][0]["error"], 1e-9)

    def test_claims_for_the_simpler_methods(self) -> None:
        """Where the summary says that the simpler method is as good or better."""
        filters = script.stored("filters")["compass"]
        self.assertAlmostEqual(
            filters["group"]["real_degrees"], filters["usual"]["real_degrees"], places=2
        )
        networks = script.stored("averaging")
        self.assertEqual(networks["0.1"]["local_search_missed"], 0)
        self.assertEqual(networks["0.4"]["local_search_missed"], 0)
        large = script.stored("predictions")["start 0.4"]
        self.assertGreater(
            large["degree 5, without products"]["radius"],
            large["degree 1, with products"]["radius"],
        )
        families = script.stored("families")["400 states"]
        self.assertLess(
            families["new reduction"]["seconds_each"],
            families["one space, any matrix"]["seconds_each"],
        )
        safety = script.stored("safety")["limit 3"]
        self.assertEqual(safety["barrier of degree 6"]["radius"], 0.0)
        self.assertGreater(safety["boxes up to time 6"]["radius"], 0.0)
        self.assertIn("refused", script.stored("memory")["switched"]["collocation"][0])
        self.assertIsInstance(script.stored("moments")["pendulum"], str)

    def test_bounds_are_not_below_errors(self) -> None:
        """No stored bound is smaller than the error next to it."""
        plate = script.stored("reduction")["plate"]
        for entry in (*plate["balanced"], *plate["waves"]):
            self.assertLessEqual(entry["error"], entry["bound"] * (1.0 + 1e-9))
        for entry in script.stored("actions").values():
            if "difference" in entry:
                self.assertLessEqual(entry["difference"], 1.1 * entry["bound"])


if __name__ == "__main__":
    unittest.main()
