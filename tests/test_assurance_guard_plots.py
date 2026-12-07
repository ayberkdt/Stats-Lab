"""Plot routines must refuse or caption what they really draw.

Three boundary cases, checked through the returned figure's texts and artists,
never through pixels:

* ``plot_design_points`` must reject samples that are not two-dimensional with
  its own ``ValueError`` before it reads a second coordinate;
* ``plot_ak_mcs_classification(lowest=0)`` is a legal request (the docstring
  and the argument check admit ``lowest >= 0``) and draws no ring and no ring
  caption;
* ``plot_tail_analysis`` names the dots in its subtitle only when it draws
  them.

The expected counts are hand-derived from the inputs: the number of sample
points given, the number of rings requested.

References:
    [REF-MATPLOTLIB]. No equation is evaluated.

"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import unittest
from collections.abc import Callable, Mapping
from typing import Any

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
if not HAS_MATPLOTLIB:
    raise unittest.SkipTest("matplotlib is optional")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from uncertis.core.random_streams import resolve_stream  # noqa: E402
from uncertis.engineering.reliability import (  # noqa: E402
    ModelLimitState,
    ak_mcs,
    find_design_points,
)
from uncertis.stats.distributions import Normal  # noqa: E402
from uncertis.uq import QuantityOfInterest  # noqa: E402
from uncertis.uq.modeling import (  # noqa: E402
    JointInput,
    ProbabilisticModel,
    RandomInput,
)
from uncertis.visualization.reliability_plots import (  # noqa: E402
    plot_ak_mcs_classification,
    plot_design_points,
)
from uncertis.visualization.stage_plots import plot_tail_analysis  # noqa: E402
from uncertis.workflow import UQStudy  # noqa: E402


def standard_normal_state(function: Callable[[tuple[float, ...]], float]) -> Any:
    """Wrap ``G(u)`` on two standard normal inputs as a limit state."""
    inputs = JointInput.independent(
        *(RandomInput(name, Normal(0.0, 1.0)) for name in ("u1", "u2"))
    )

    def response(p: Mapping[str, float]) -> dict[str, float]:
        """Evaluate the limit state from named inputs."""
        return {"y": function((p["u1"], p["u2"]))}

    model = ProbabilisticModel(inputs, response, (QuantityOfInterest("y", "G"),))
    return ModelLimitState(model, "y", 0.0, "below")


def plane(u: tuple[float, ...]) -> float:
    """Return the linear limit state ``3 - u1`` (beta 3)."""
    return 3.0 - u[0]


def kinked(u: tuple[float, ...]) -> float:
    """Return a kinked limit state that needs one AK-MCS learning step."""
    return 2.0 - u[0] + 0.5 * abs(u[1])


def all_text(axes: Any) -> str:
    """Return every title and annotation string of the figure, lower-cased."""
    pieces = [axes.get_title(loc="left"), axes.get_title()]
    pieces += [t.get_text() for t in axes.texts]
    pieces += [t.get_text() for t in axes.figure.texts]
    return " ".join(" ".join(pieces).split()).lower()


class DesignPointSamplesDimension(unittest.TestCase):
    """Samples of the wrong dimension get the intended refusal."""

    @classmethod
    def setUpClass(cls) -> None:
        """Find the design point of a plane."""
        cls.points = find_design_points(standard_normal_state(plane), 1)

    def tearDown(self) -> None:
        """Close the figures of a test."""
        plt.close("all")

    def test_samples_of_other_dimension_are_refused_by_name(self) -> None:
        """One-, three- and mixed-dimensional samples all get the ValueError."""
        cases = {
            "one": [(0.5,), (0.25,)],
            "three": [(0.1, 0.2, 0.3), (0.0, 0.0, 0.0)],
            "mixed": [(0.1, 0.2), (0.3,)],
            "empty point": [(0.1, 0.2), ()],
        }
        for name, samples in cases.items():
            with self.subTest(case=name):
                with self.assertRaisesRegex(ValueError, "two-dimensional"):
                    plot_design_points(
                        self.points, samples=samples, failed=[True] * len(samples)
                    )

    def test_flag_count_mismatch_keeps_its_own_message(self) -> None:
        """Two-dimensional samples with too few flags are refused for the flags."""
        with self.assertRaisesRegex(ValueError, "one flag per sample"):
            plot_design_points(self.points, samples=[(0.1, 0.2)] * 3, failed=[True])

    def test_two_dimensional_samples_are_drawn(self) -> None:
        """Valid samples give one scatter of each class with the given counts."""
        samples = [(0.1, 0.2), (0.3, -0.4), (1.0, 1.0)]
        axes = plot_design_points(
            self.points, samples=samples, failed=[True, False, True]
        )
        counts = {
            c.get_label(): len(c.get_offsets())
            for c in axes.collections
            if c.get_label() in ("safe samples", "failed samples")
        }
        self.assertEqual(counts, {"safe samples": 1, "failed samples": 2})


class AkMcsLowestZero(unittest.TestCase):
    """``lowest=0`` rings nothing and says nothing about rings."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run a small AK-MCS study and rebuild its population."""
        cls.ak = ak_mcs(
            standard_normal_state(kinked),
            400,
            target_cov=1.0,
            compare_with_monte_carlo=True,
            seed=3,
        )
        generator = resolve_stream(3).child("ak-mcs", "population").generator()
        cls.population = [
            (generator.gauss(0.0, 1.0), generator.gauss(0.0, 1.0))
            for _ in range(cls.ak.population)
        ]

    def tearDown(self) -> None:
        """Close the figures of a test."""
        plt.close("all")

    @staticmethod
    def ring_sizes(axes: Any) -> list[int]:
        """Return the number of points of every ring collection."""
        return [
            len(c.get_offsets())
            for c in axes.collections
            if list(c.get_sizes()) == [70.0]
        ]

    def test_lowest_zero_draws_no_ring_and_no_caption(self) -> None:
        """With no ``U`` below the threshold, ``lowest=0`` rings no point."""
        axes = plot_ak_mcs_classification(
            self.ak, self.population, learning_threshold=1e-9, lowest=0
        )
        self.assertEqual(self.ring_sizes(axes), [])
        self.assertNotIn("rings:", all_text(axes))
        self.assertIn("dots:", all_text(axes))

    def test_lowest_counts_are_drawn_and_captioned(self) -> None:
        """For ``lowest`` of 1, 3 and 7 the rings and the caption agree."""
        for lowest in (1, 3, 7):
            with self.subTest(lowest=lowest):
                axes = plot_ak_mcs_classification(
                    self.ak, self.population, learning_threshold=1e-9, lowest=lowest
                )
                self.assertEqual(self.ring_sizes(axes), [lowest])
                self.assertIn(f"rings: {lowest} lowest u", all_text(axes))

    def test_negative_lowest_is_still_refused(self) -> None:
        """The check for a negative count is unchanged."""
        with self.assertRaisesRegex(ValueError, "lowest must be non-negative"):
            plot_ak_mcs_classification(self.ak, self.population, lowest=-1)


class TailAnalysisDotCaption(unittest.TestCase):
    """The subtitle names dots only when dots are drawn."""

    @classmethod
    def setUpClass(cls) -> None:
        """Fit the upper tail of a standard normal output."""
        model = ProbabilisticModel(
            JointInput.independent(RandomInput("x", Normal(0.0, 1.0))),
            lambda p: {"y": p["x"]},
            (QuantityOfInterest("y", "y"),),
            name="identity",
        )
        cls.upper = UQStudy(model, seed=5).extremes("y", tail="upper")
        cls.bare = dataclasses.replace(cls.upper, exceedances=())

    def tearDown(self) -> None:
        """Close the figures of a test."""
        plt.close("all")

    def subtitle(self, axes: Any) -> str:
        """Return the annotation text of the axes, lower-cased."""
        return " ".join(t.get_text() for t in axes.texts).lower()

    def test_no_dots_means_no_dots_clause(self) -> None:
        """Without exceedances and without finite levels no dots are announced."""
        for given in (None, {}, {10.0: math.nan}):
            with self.subTest(levels=given):
                axes = plot_tail_analysis(self.bare, empirical_levels=given)
                self.assertNotIn("dots:", self.subtitle(axes))
                self.assertFalse(self.subtitle(axes).rstrip().endswith("·"))

    def test_exceedances_are_announced_when_drawn(self) -> None:
        """With exceedances the clause names them."""
        axes = plot_tail_analysis(self.upper)
        self.assertTrue(self.subtitle(axes).endswith("dots: exceedances"))

    def test_empirical_levels_are_announced_when_drawn(self) -> None:
        """With finite empirical levels the clause names them."""
        axes = plot_tail_analysis(self.bare, empirical_levels={10.0: 1.28, 100.0: 2.33})
        self.assertTrue(self.subtitle(axes).endswith("dots: empirical"))


if __name__ == "__main__":
    unittest.main()
