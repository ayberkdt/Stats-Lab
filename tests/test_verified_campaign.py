"""Tests of the random campaign against the proofs (ADR-0619, ADR-0627).

A small number of random problems runs with every part. Two negative controls make
sure that the campaign sees an error: a sum that is rounded to the nearest double, and
a flow that forgets the beginning of an interval of durations.
"""

from __future__ import annotations

import importlib.util
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

from uncertis.numerics.verified import Interval, interval, ode

ROOT = Path(__file__).resolve().parents[1]


def _load():
    """Load the script as a module."""
    spec = importlib.util.spec_from_file_location(
        "verified_campaign", ROOT / "tools" / "verified_campaign.py"
    )
    module = importlib.util.module_from_spec(spec)
    # The dataclass of the script looks its module up by name.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class CampaignTests(unittest.TestCase):
    """Random problems against references that do not use the proofs."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the script once."""
        cls.tool = _load()

    def test_no_value_is_outside_of_an_enclosure(self) -> None:
        """Every part compares many values and finds no violation."""
        for name, count, least in (
            ("arithmetic", 400, 10_000),
            ("programs", 150, 2_000),
            ("functions", 12, 30),
            ("flows", 14, 100),
            ("probabilities", 3, 4),
        ):
            with self.subTest(part=name):
                run, _ = self.tool.PARTS[name]
                tally = run(random.Random(f"test-{name}"), count)
                self.assertEqual(tally.violations, [])
                self.assertGreaterEqual(tally.checks, least)

    def test_a_sum_to_nearest_is_noticed(self) -> None:
        """Negative control: the bounds of a sum are not rounded outward."""
        with mock.patch.object(interval, "_add_down", lambda a, b: a + b):
            tally = self.tool.arithmetic(random.Random(1), 200)
        self.assertGreater(len(tally.violations), 10)

    def test_a_lost_duration_is_noticed(self) -> None:
        """Negative control: a step may pass the first wanted duration."""

        def careless(integrator, span, count):
            """Advance as if only the last step mattered."""
            for _ in range(count):
                left = float(Fraction(span.hi) - integrator.elapsed)
                step = integrator.prepare(left)
                length = min(step.length, left)
                early = float(Fraction(span.lo) - integrator.elapsed)
                if length == left:
                    integrator.commit(
                        step, Interval(max(early, 0.0), left), Fraction(left)
                    )
                    return
                integrator.commit(step, Interval(length), Fraction(length))

        with mock.patch.object(ode, "_advance", careless):
            flow = ode.verified_flow(
                lambda t, x: (-x[0] * x[0] * x[0],), [1.0], Interval(0.01, 2.0)
            )
        # The solution is (1 + 2 t)^(-1/2), so the first wanted value is near one.
        tally = self.tool.Tally()
        tally.compare(flow.state[0], 1.02**-0.5, 1e-12, "first duration")
        self.assertEqual(len(tally.violations), 1)
        right = ode.verified_flow(
            lambda t, x: (-x[0] * x[0] * x[0],), [1.0], Interval(0.01, 2.0)
        )
        tally.compare(right.state[0], 1.02**-0.5, 0.0, "first duration")
        tally.compare(right.state[0], 5.0**-0.5, 0.0, "last duration")
        self.assertEqual(len(tally.violations), 1)

    def test_exit_status(self) -> None:
        """A violation gives the status one."""

        def broken(rng, count):
            """Return a tally with one violation."""
            tally = self.tool.Tally()
            tally.compare(Interval(0, 1), 2.0, 0.0, "control")
            return tally

        with mock.patch("builtins.print"):
            with mock.patch.dict(self.tool.PARTS, {"programs": (broken, 1)}):
                self.assertEqual(self.tool.main(["--part", "programs"]), 1)
            self.assertEqual(
                self.tool.main(["--part", "arithmetic", "--count", "5"]), 0
            )


if __name__ == "__main__":
    unittest.main()
