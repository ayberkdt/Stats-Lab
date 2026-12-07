"""Boundary tests for the guard branches of ``visualization.reliability_plots``.

The figures are checked through what they contain: titles and notes, the
number of scatter collections and lines, and the data of the artists. The
geometric helpers are checked against hand-derived values (a line through the
origin along an axis meets a square of half-width ``e`` at ``(-e, 0)`` and
``(e, 0)``; a line ``x + y = 6`` misses the square of half-width 2 because
``x + y <= 4`` on it). Reliability results come from the library's own
design-point search and AK-MCS run on small two-dimensional limit states with
fixed seeds.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import unittest
from collections.abc import Callable, Mapping
from typing import Any

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


def _text(axes: Any) -> str:
    """Return every title and annotation string of the axes and its figure."""
    pieces = [axes.get_title(loc="left"), axes.get_title()]
    pieces += [t.get_text() for t in axes.texts]
    pieces += [t.get_text() for t in axes.figure.texts]
    return " ".join(" ".join(pieces).split())


def _state(function: Callable[[tuple[float, ...]], float]) -> Any:
    """Wrap ``G(u)`` on two independent standard normal inputs as a limit state."""
    from uncertis.engineering.reliability import ModelLimitState
    from uncertis.stats.distributions import Normal
    from uncertis.uq import QuantityOfInterest
    from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput

    names = ("u1", "u2")
    inputs = JointInput.independent(
        *(RandomInput(name, Normal(0.0, 1.0)) for name in names)
    )

    def response(p: Mapping[str, float]) -> dict[str, float]:
        """Evaluate the limit state from named inputs."""
        return {"y": function((p["u1"], p["u2"]))}

    model = ProbabilisticModel(inputs, response, (QuantityOfInterest("y", "G"),))
    return ModelLimitState(model, "y", 0.0, "below")


def _two_planes(u: tuple[float, ...]) -> float:
    """Return a series system of two planes at beta 3.0 and 3.2."""
    return min(3.0 - u[0], 3.2 - (-0.6 * u[0] + 0.8 * u[1]))


def _kinked(u: tuple[float, ...]) -> float:
    """Return a kinked limit state that needs one AK-MCS learning step."""
    return 2.0 - u[0] + 0.5 * abs(u[1])


def _grid(
    function: Callable[[tuple[float, ...]], float], extent: float, nodes: int
) -> tuple[list[float], list[float], list[list[float]]]:
    """Evaluate ``G`` on a square grid with ``values[i][j] = G(xs[j], ys[i])``."""
    axis = [-extent + 2.0 * extent * k / (nodes - 1) for k in range(nodes)]
    return axis, axis, [[function((x, y)) for x in axis] for y in axis]


class TangentClippingTests(unittest.TestCase):
    """Liang-Barsky clipping of a FORM tangent to the shown square."""

    def test_axis_parallel_line_through_the_square_is_clipped_at_the_frame(
        self,
    ) -> None:
        """The line y = 0 meets the square of half-width 2 at (-2,0) and (2,0)."""
        from uncertis.visualization.reliability_plots import _tangent_in_square

        ends = _tangent_in_square((0.0, 0.0), (1.0, 0.0), 2.0)
        self.assertEqual(ends, ((-2.0, 0.0), (2.0, 0.0)))

    def test_axis_parallel_line_outside_the_square_is_none(self) -> None:
        """The vertical line x = 3 never enters the square of half-width 2."""
        from uncertis.visualization.reliability_plots import _tangent_in_square

        self.assertIsNone(_tangent_in_square((3.0, 0.0), (0.0, 1.0), 2.0))

    def test_oblique_line_missing_the_square_is_none(self) -> None:
        """On x + y = 6 the square of half-width 2 (x + y <= 4) is missed."""
        from uncertis.visualization.reliability_plots import _tangent_in_square

        self.assertIsNone(_tangent_in_square((3.0, 3.0), (1.0, -1.0), 2.0))


class FreeAngleTests(unittest.TestCase):
    """The label angle farthest from every occupied angle."""

    def test_nothing_occupied_puts_the_label_on_top(self) -> None:
        """Without occupied angles the label sits at pi / 2."""
        from uncertis.visualization.reliability_plots import _free_angle

        self.assertEqual(_free_angle([]), math.pi / 2.0)

    def test_single_occupied_angle_is_answered_by_the_opposite_one(self) -> None:
        """The point farthest from angle 0 is pi (clearance pi)."""
        from uncertis.visualization.reliability_plots import _free_angle

        self.assertAlmostEqual(_free_angle([0.0]), math.pi, places=12)


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is optional")
class DesignPointGuardTests(unittest.TestCase):
    """Refusals and optional-argument paths of the design-point map."""

    @classmethod
    def setUpClass(cls) -> None:
        """Select a non-interactive backend and find the two design points."""
        import matplotlib

        matplotlib.use("Agg")
        from uncertis.engineering.reliability import (
            find_design_points,
            mixture_importance_sampling,
            multi_point_form,
        )

        state = _state(_two_planes)
        cls.points = find_design_points(state, 3)
        cls.combined = multi_point_form(cls.points)
        cls.mixture = mixture_importance_sampling(state, cls.points, 200, seed=7)

    def tearDown(self) -> None:
        """Close all figures created by a test."""
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_grid_needs_two_nodes_per_axis(self) -> None:
        """A one-node axis cannot carry a contour."""
        from uncertis.visualization.reliability_plots import plot_design_points

        with self.assertRaisesRegex(ValueError, "at least two nodes"):
            plot_design_points(
                self.points, limit_state_grid=([0.0], [0.0, 1.0], [[1.0], [-1.0]])
            )

    def test_grid_shape_must_match_the_axes(self) -> None:
        """Values must hold len(ys) rows of len(xs) entries."""
        from uncertis.visualization.reliability_plots import plot_design_points

        grid = ([0.0, 1.0], [0.0, 1.0], [[1.0, -1.0, 1.0], [1.0, -1.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "len\\(ys\\) rows"):
            plot_design_points(self.points, limit_state_grid=grid)

    def test_grid_values_must_be_finite(self) -> None:
        """A nan node is refused instead of being contoured around."""
        from uncertis.visualization.reliability_plots import plot_design_points

        grid = ([0.0, 1.0], [0.0, 1.0], [[1.0, math.nan], [-1.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "must be finite"):
            plot_design_points(self.points, limit_state_grid=grid)

    def test_design_points_must_be_two_dimensional(self) -> None:
        """A three-dimensional design point cannot be drawn on a plane."""
        from uncertis.visualization.reliability_plots import plot_design_points

        form = dataclasses.replace(self.points.forms[0], design_point_u=(1.0, 2.0, 3.0))
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            plot_design_points([form])

    def test_flags_must_match_samples_in_number(self) -> None:
        """Two samples with one flag cannot be coloured."""
        from uncertis.visualization.reliability_plots import plot_design_points

        with self.assertRaisesRegex(ValueError, "one flag per sample"):
            plot_design_points(
                self.points, samples=[(0.0, 0.0), (1.0, 1.0)], failed=[True]
            )

    def test_three_dimensional_samples_are_refused(self) -> None:
        """A sample with three coordinates is a ValueError naming the reason."""
        from uncertis.visualization.reliability_plots import plot_design_points

        with self.assertRaisesRegex(ValueError, "samples must be two-dimensional"):
            plot_design_points(self.points, samples=[(0.0, 0.0, 1.0)], failed=[True])

    def test_plain_map_has_no_grid_samples_or_estimates_beyond_form(self) -> None:
        """Without a grid, samples, combined or mixture only FORM is reported."""
        from uncertis.visualization.reliability_plots import plot_design_points

        axes = plot_design_points(self.points.forms[:1])
        text = _text(axes)
        self.assertIn("One design point at beta = 3.00", text)
        self.assertNotIn("G = 0", text)
        self.assertNotIn("importance samples", text)
        self.assertIn("one-point FORM", text)
        self.assertNotIn("multi-point FORM", text)
        self.assertNotIn("mixture IS", text)
        labels = [c.get_label() for c in axes.collections]
        self.assertNotIn("safe samples", labels)
        self.assertNotIn("failed samples", labels)

    def test_two_points_of_equal_beta_share_the_headline(self) -> None:
        """Two copies of one design point share beta = 3.00 in the title."""
        from uncertis.visualization.reliability_plots import plot_design_points

        first = self.points.forms[0]
        axes = plot_design_points([first, first])
        self.assertIn("2 design points share beta = 3.00", _text(axes))

    def test_tangent_missing_a_small_frame_is_not_drawn(self) -> None:
        """At beta 3 the tangent misses the square of half-width 1.

        The line count is the radius circle, the origin marker, and per point
        its radius and its design-point dot; the dashed tangent is absent.
        """
        from uncertis.visualization.reliability_plots import plot_design_points

        narrow = plot_design_points(self.points.forms[:1], extent=1.0)
        wide = plot_design_points(self.points.forms[:1], extent=6.0)
        self.assertEqual(len(wide.get_lines()) - len(narrow.get_lines()), 1)

    def test_all_failed_samples_make_a_single_scatter(self) -> None:
        """When every flag is true the safe collection is not drawn."""
        from uncertis.visualization.reliability_plots import plot_design_points

        axes = plot_design_points(
            self.points,
            samples=[(3.5, 0.0), (4.0, 1.0)],
            failed=[True, True],
            combined=self.combined,
            mixture=self.mixture,
        )
        scatters = [c for c in axes.collections if c.get_label() == "failed samples"]
        self.assertEqual(len(scatters), 1)
        self.assertFalse(any(c.get_label() == "safe samples" for c in axes.collections))
        text = _text(axes)
        self.assertIn("2 importance samples (colour: 2 failed)", text)
        self.assertIn("multi-point FORM", text)
        self.assertIn("mixture IS", text)


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is optional")
class AkMcsFigureGuardTests(unittest.TestCase):
    """Refusals and optional-argument paths of the AK-MCS figures."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run a small AK-MCS study of the kinked limit state."""
        import matplotlib

        matplotlib.use("Agg")
        from uncertis.core.random_streams import resolve_stream
        from uncertis.engineering.reliability import ak_mcs

        cls.ak = ak_mcs(
            _state(_kinked),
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
        """Close all figures created by a test."""
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_option_ranges_are_validated(self) -> None:
        """A negative ring count or fewer than two surrogate nodes is refused."""
        from uncertis.visualization.reliability_plots import plot_ak_mcs_classification

        with self.assertRaisesRegex(ValueError, "lowest must be non-negative"):
            plot_ak_mcs_classification(self.ak, self.population, lowest=-1)
        with self.assertRaisesRegex(ValueError, "surrogate_nodes >= 2"):
            plot_ak_mcs_classification(self.ak, self.population, surrogate_nodes=1)

    def test_three_dimensional_runs_are_refused(self) -> None:
        """Training points of dimension three cannot be drawn."""
        from uncertis.visualization.reliability_plots import plot_ak_mcs_classification

        run = dataclasses.replace(
            self.ak,
            training_points=tuple((*p, 0.0) for p in self.ak.training_points),
        )
        with self.assertRaisesRegex(ValueError, "two-dimensional AK-MCS"):
            plot_ak_mcs_classification(run, self.population)

    def test_three_dimensional_population_is_refused(self) -> None:
        """A population of the right size but three coordinates is refused."""
        from uncertis.visualization.reliability_plots import plot_ak_mcs_classification

        cube = [(*p, 0.0) for p in self.population]
        with self.assertRaisesRegex(ValueError, "two-dimensional populations"):
            plot_ak_mcs_classification(self.ak, cube)

    def test_ringing_the_lowest_points_when_none_is_below_the_threshold(self) -> None:
        """A tiny threshold leaves nothing below it; the ``lowest`` points ring."""
        from uncertis.visualization.reliability_plots import plot_ak_mcs_classification

        axes = plot_ak_mcs_classification(
            self.ak, self.population, learning_threshold=1.0e-9, lowest=5
        )
        text = _text(axes)
        self.assertIn("rings: 5 lowest U", text)
        ringed = [c for c in axes.collections if len(c.get_offsets()) == 5]
        self.assertEqual(len(ringed), 1)

    def test_ringing_every_point_below_a_large_threshold(self) -> None:
        """With threshold 1e9 every non-training point is ringed."""
        from uncertis.visualization.reliability_plots import plot_ak_mcs_classification

        axes = plot_ak_mcs_classification(
            self.ak, self.population, learning_threshold=1.0e9
        )
        self.assertIn("with U < 1e+09", _text(axes))

    def test_plain_classification_without_grid_or_reference(self) -> None:
        """No grid: no surrogate contour, no true-limit-state line in the legend."""
        from uncertis.visualization.reliability_plots import plot_ak_mcs_classification

        run = dataclasses.replace(self.ak, reference_probability=math.nan)
        axes = plot_ak_mcs_classification(run, self.population)
        text = _text(axes)
        self.assertNotIn("true G = 0", text)
        self.assertNotIn("differ from the true sign", text)
        self.assertNotIn("every predicted sign matches", text)
        self.assertNotIn("same-point MC", text)

    def test_reference_run_reports_matching_signs(self) -> None:
        """A reference run with no misclassified point says every sign matches."""
        from uncertis.visualization.reliability_plots import plot_ak_mcs_classification

        run = dataclasses.replace(self.ak, misclassified=0)
        axes = plot_ak_mcs_classification(run, self.population)
        text = _text(axes)
        self.assertIn("every predicted sign matches the true limit state", text)
        self.assertIn("same-point MC", text)

    def test_run_without_added_points_draws_only_initial_squares(self) -> None:
        """Dropping the added training points leaves one square collection."""
        from uncertis.visualization.reliability_plots import plot_ak_mcs_classification

        both = plot_ak_mcs_classification(self.ak, self.population)
        initial_only = dataclasses.replace(
            self.ak,
            training_points=self.ak.training_points[: self.ak.initial_size],
            added=0,
        )
        axes = plot_ak_mcs_classification(initial_only, self.population)
        self.assertEqual(len(both.collections) - len(axes.collections), 1)
        self.assertIn("0 added runs", _text(axes))

    def test_population_on_one_side_draws_one_class(self) -> None:
        """Points far on the safe side leave no failed-class scatter."""
        from uncertis.visualization.reliability_plots import plot_ak_mcs_classification

        safe = [(-3.0, 0.01 * k) for k in range(self.ak.population)]
        axes = plot_ak_mcs_classification(self.ak, safe)
        labels = [c.get_label() for c in axes.collections]
        self.assertIn("safe samples", labels)
        self.assertNotIn("failed samples", labels)
        self.assertIn("0 predicted failed", _text(axes))

    def test_surrogate_contour_is_skipped_without_a_sign_change(self) -> None:
        """Two coarse surrogate nodes on the safe side give no zero contour."""
        from uncertis.visualization.reliability_plots import plot_ak_mcs_classification

        grid = _grid(_kinked, 4.0, 21)
        full = plot_ak_mcs_classification(
            self.ak, self.population, limit_state_grid=grid
        )
        coarse = plot_ak_mcs_classification(
            self.ak, self.population, limit_state_grid=grid, surrogate_nodes=2
        )
        self.assertLess(len(coarse.collections), len(full.collections))

    def test_convergence_refuses_a_non_positive_threshold(self) -> None:
        """The stopping threshold of the convergence figure must be positive."""
        from uncertis.visualization.reliability_plots import plot_ak_mcs_convergence

        with self.assertRaisesRegex(ValueError, "learning_threshold must be positive"):
            plot_ak_mcs_convergence(self.ak, learning_threshold=0.0)

    def test_convergence_needs_two_records(self) -> None:
        """A single learning record cannot draw a curve."""
        from uncertis.visualization.reliability_plots import plot_ak_mcs_convergence

        run = dataclasses.replace(self.ak, history=self.ak.history[:1])
        with self.assertRaisesRegex(ValueError, "at least two learning records"):
            plot_ak_mcs_convergence(run)

    def test_convergence_title_reports_a_run_that_did_not_converge(self) -> None:
        """The title names the failure and quotes the run's own message."""
        from uncertis.visualization.reliability_plots import plot_ak_mcs_convergence

        run = dataclasses.replace(
            self.ak, converged=False, message="budget of 3 points used"
        )
        figure = plot_ak_mcs_convergence(run)
        text = _text(figure.axes[0])
        self.assertIn("did not converge", text)
        self.assertIn("budget of 3 points used", text)

    def test_convergence_without_a_finite_learning_value_draws_no_curve(self) -> None:
        """If no record has a finite positive min U the bottom panel has no data."""
        from uncertis.visualization.reliability_plots import plot_ak_mcs_convergence

        history = tuple(
            dataclasses.replace(h, min_learning=math.inf) for h in self.ak.history
        )
        run = dataclasses.replace(self.ak, history=history)
        full = plot_ak_mcs_convergence(self.ak)
        empty = plot_ak_mcs_convergence(run)
        self.assertEqual(
            len(full.axes[1].get_lines()) - len(empty.axes[1].get_lines()), 1
        )


if __name__ == "__main__":
    unittest.main()
