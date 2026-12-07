"""Boundary tests for the figures of ``visualization.foundation_plots``.

Each figure is checked through what it contains (titles, annotations, drawn
data, axis limits), never through pixels. Expected values come from closed
forms written in the docstring of each test: the densities
``x^(-1/2) exp(-x) / sqrt(pi)`` of Gamma(1/2, 1), ``exp(-x/2) / sqrt(2 pi x)``
of the chi-square law with one degree of freedom, ``1 / (pi sqrt(x (1-x)))``
of the arcsine law, ``k x^(k-1) exp(-x^k)`` of the Weibull law, the
Richardson limit ``1/3 + (2/3)(-1/2)^k`` of an alternating sequence, and
interval widths that are chosen, not computed.
"""

from __future__ import annotations

import importlib.util
import math
import unittest
from typing import Any

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


def _text(axes: Any) -> str:
    """Return the titles and annotations of the axes with whitespace collapsed."""
    pieces = [axes.get_title(loc="left"), axes.get_title()]
    pieces += [t.get_text() for t in axes.texts]
    return " ".join(" ".join(pieces).split())


class _FigureCase(unittest.TestCase):
    """Base class that selects a non-interactive backend and closes figures."""

    @classmethod
    def setUpClass(cls) -> None:
        """Select a non-interactive backend."""
        import matplotlib

        matplotlib.use("Agg")

    def tearDown(self) -> None:
        """Close all figures created by a test."""
        import matplotlib.pyplot as plt

        plt.close("all")


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is optional")
class ContinuousFunctionsInfiniteDensityTests(_FigureCase):
    """A density that is infinite at a window bound still gives a figure."""

    def _check(
        self,
        law: Any,
        lower: float,
        upper: float,
        closed_form: Any,
        unbounded_at: tuple[float, ...],
    ) -> None:
        """Draw the law and compare the density limit with a closed form.

        Args:
            law: Continuous law with an infinite density at some bound.
            lower: Lower bound of the window.
            upper: Upper bound of the window.
            closed_form: Density written out by hand.
            unbounded_at: Bounds at which the density is infinite.

        """
        from uncertis.visualization import foundation_plots as fp

        points = 401
        axes = fp.plot_continuous_functions(
            law, lower=lower, upper=upper, points=points
        )
        step = (upper - lower) / (points - 1)
        finite_xs = [
            lower + i * step
            for i in range(points)
            if lower + i * step not in unbounded_at
        ]
        expected_top = 1.12 * max(closed_form(x) for x in finite_xs)
        top = axes.get_ylim()[1]
        self.assertTrue(math.isfinite(top))
        self.assertAlmostEqual(top / expected_top, 1.0, delta=1e-9)
        for artist in axes.lines:
            for value in artist.get_ydata():
                self.assertTrue(math.isfinite(float(value)))
        subtitle = _text(axes)
        self.assertIn("infinite at", subtitle)
        for bound in unbounded_at:
            self.assertIn(f"x = {bound:g}", subtitle)

    def test_gamma_with_shape_one_half(self) -> None:
        """Gamma(1/2, 1) has density x^(-1/2) exp(-x) / sqrt(pi); infinite at 0."""
        from uncertis.stats.distributions import Gamma

        self._check(
            Gamma(0.5, 1.0),
            0.0,
            5.0,
            lambda x: x**-0.5 * math.exp(-x) / math.sqrt(math.pi),
            (0.0,),
        )

    def test_arcsine_law_is_infinite_at_both_bounds(self) -> None:
        """Beta(1/2, 1/2) has density 1 / (pi sqrt(x (1-x))); infinite at 0 and 1."""
        from uncertis.stats.distributions import Beta

        self._check(
            Beta(0.5, 0.5),
            0.0,
            1.0,
            lambda x: 1.0 / (math.pi * math.sqrt(x * (1.0 - x))),
            (0.0, 1.0),
        )

    def test_chi_square_with_one_degree_of_freedom(self) -> None:
        """Chi-square(1) has density exp(-x/2) / sqrt(2 pi x); infinite at 0."""
        from uncertis.stats.distributions import ChiSquare

        self._check(
            ChiSquare(1.0),
            0.0,
            5.0,
            lambda x: math.exp(-x / 2.0) / math.sqrt(2.0 * math.pi * x),
            (0.0,),
        )

    def test_weibull_with_shape_one_half(self) -> None:
        """Weibull(1/2, 1) has density (1/2) x^(-1/2) exp(-sqrt(x)); infinite at 0."""
        from uncertis.stats.distributions import Weibull

        self._check(
            Weibull(0.5, 1.0),
            0.0,
            3.0,
            lambda x: 0.5 * x**-0.5 * math.exp(-math.sqrt(x)),
            (0.0,),
        )

    def test_bounded_density_keeps_its_subtitle_and_limit(self) -> None:
        """Gamma(2, 1) has density x exp(-x); the figure makes no claim of infinity."""
        from uncertis.stats.distributions import Gamma
        from uncertis.visualization import foundation_plots as fp

        axes = fp.plot_continuous_functions(Gamma(2.0, 1.0), lower=0.0, upper=8.0)
        self.assertNotIn("infinite", _text(axes))
        self.assertIn("F(x) + S(x) = 1 everywhere", _text(axes))
        mode_density = math.exp(-1.0)
        self.assertGreater(axes.get_ylim()[1], mode_density)
        self.assertAlmostEqual(
            axes.get_ylim()[1] / (1.12 * mode_density), 1.0, delta=2e-3
        )

    def test_density_that_is_not_a_number_is_refused(self) -> None:
        """A density of NaN at a point is refused, naming the point, not drawn."""
        from uncertis.visualization import foundation_plots as fp

        class _Broken:
            """Law whose density is undefined for positive arguments."""

            def pdf(self, x: float) -> float:
                """Return NaN above zero."""
                return math.nan if x > 0.0 else 1.0

            def cdf(self, x: float) -> float:
                """Return a valid distribution function."""
                return min(max(x, 0.0), 1.0)

            def sf(self, x: float) -> float:
                """Return the matching survival function."""
                return 1.0 - self.cdf(x)

        with self.assertRaisesRegex(ValueError, r"density is not defined at x = 0.25"):
            fp.plot_continuous_functions(_Broken(), lower=0.0, upper=1.0, points=5)


if __name__ == "__main__":
    unittest.main()
