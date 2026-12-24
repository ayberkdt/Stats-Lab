"""Tests of the random campaign against the tensor methods (ADR-0634, ADR-0636).

A small number of random problems runs with every part. Three negative controls make
sure that the campaign sees a bound that is too small.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

from uncertis.numerics.tensor import ModelError, TrainModel
from uncertis.numerics.verified import Interval

ROOT = Path(__file__).resolve().parents[1]
NEEDED = all(map(importlib.util.find_spec, ("numpy", "mpmath")))


def load():
    """Load the script as a module."""
    spec = importlib.util.spec_from_file_location(
        "tensor_campaign", ROOT / "tools" / "tensor_campaign.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # The dataclass of the script looks its module up by name.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(NEEDED, "needs NumPy and mpmath")
class CampaignTests(unittest.TestCase):
    """Random problems against references that do not use the methods."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the script once."""
        cls.tool = load()

    def test_no_bound_is_broken(self) -> None:
        """Every part compares many numbers and finds no violation."""
        for name, count, least in (
            ("expressions", 8, 100),
            ("statistics", 5, 25),
            ("moments", 3, 10),
            ("systems", 5, 25),
        ):
            with self.subTest(part=name):
                run, _ = self.tool.PARTS[name]
                tally = run(random.Random(f"test-{name}"), count)
                self.assertEqual(tally.violations, [])
                self.assertGreaterEqual(tally.checks, least)

    def test_an_error_that_is_too_small_is_noticed(self) -> None:
        """Negative control: the bound of a model is a thousand times smaller."""
        whole = ModelError.total.fget
        small = property(lambda error: 1e-3 * whole(error))
        with mock.patch.object(ModelError, "total", small):
            tally = self.tool.expressions(random.Random(2), 4)
        self.assertGreater(len(tally.violations), 5)

    def test_wrong_moments_are_noticed(self) -> None:
        """Negative control: all mean values are one per cent too large."""
        exact = TrainModel.value_moments

        def careless(model, *arguments, **options):
            """Return intervals that are moved."""
            law = exact(model, *arguments, **options)
            moved = tuple(Interval(1.01) * v for v in law.means)
            return dataclasses.replace(law, means=moved)

        with mock.patch.object(TrainModel, "value_moments", careless):
            tally = self.tool.moments(random.Random(4), 3)
        self.assertGreater(len(tally.violations), 2)

    def test_a_solution_that_claims_too_much_is_noticed(self) -> None:
        """Negative control: the error of a solution is a tenth of its bound."""
        solve = self.tool.solve_parametric_system

        def careless(*arguments, **options):
            """Return the solution with a smaller error."""
            found = solve(*arguments, **options)
            return dataclasses.replace(found, error=0.1 * found.error)

        with mock.patch.object(self.tool, "solve_parametric_system", careless):
            tally = self.tool.systems(random.Random(1), 5)
        self.assertGreater(len(tally.violations), 0)

    def test_exit_status(self) -> None:
        """A violation gives the status one."""

        def broken(rng, count):
            """Return a tally with one violation."""
            tally = self.tool.Tally()
            tally.compare(2.0, 1.0, "control")
            return tally

        with (
            mock.patch("builtins.print"),
            mock.patch.dict(self.tool.PARTS, {"systems": (broken, 1)}),
        ):
            self.assertEqual(self.tool.main(["--part", "systems"]), 1)


if __name__ == "__main__":
    unittest.main()
