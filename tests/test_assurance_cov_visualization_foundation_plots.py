"""Boundary tests for the guard branches of ``visualization.foundation_plots``.

Each figure is checked through what it contains: bar heights and colours, the
data of the drawn lines, titles, and the number of artists. Expected values
are closed forms written in the docstring of each test: geometric and
negative-binomial masses from their formulas, the exponential density
``lambda exp(-lambda x)``, the characteristic function ``cos t`` of a fair
sign, the Kolmogorov-Smirnov distance of a three-point sample computed by
hand, and the Richardson value of the exact second-order sequence
``1 + 0.1 h^2``. Refusals are asserted by exception type and message fragment.
"""

from __future__ import annotations

import importlib.util
import math
import unittest
from typing import Any

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


def _hex(colour: Any) -> str:
    """Return an upper-case hex string for a Matplotlib colour."""
    from matplotlib.colors import to_hex

    return str(to_hex(colour)).upper()


def _text(axes: Any) -> str:
    """Return the titles and annotations of the axes with whitespace collapsed."""
    pieces = [axes.get_title(loc="left"), axes.get_title()]
    pieces += [t.get_text() for t in axes.texts]
    pieces += [t.get_text() for t in axes.figure.texts]
    return " ".join(" ".join(pieces).split())


def _heights(axes: Any) -> list[float]:
    """Return the heights of the bar rectangles of the axes."""
    return [patch.get_height() for patch in axes.patches]


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is optional")
class FoundationPlotTests(unittest.TestCase):
    """Guards and content of the foundational-object figures."""

    @classmethod
    def setUpClass(cls) -> None:
        """Select a non-interactive backend."""
        import matplotlib

        matplotlib.use("Agg")

    def tearDown(self) -> None:
        """Close all figures created by a test."""
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_integer_window_with_upper_below_lower_is_refused(self) -> None:
        """The window k = lower..upper must not be empty."""
        from uncertis.stats.distributions import Poisson
        from uncertis.visualization.foundation_plots import plot_integer_pmf

        with self.assertRaisesRegex(ValueError, "upper must not be below lower"):
            plot_integer_pmf(Poisson(3.0), lower=5, upper=4)

    def test_categorical_bars_follow_declaration_order(self) -> None:
        """Bars are the masses 0.5, 0.25, 0.25 in declaration order."""
        from uncertis.stats.distributions import Categorical
        from uncertis.visualization.foundation_plots import plot_categorical_pmf

        axes = plot_categorical_pmf(
            Categorical({"red": 0.5, "green": 0.25, "blue": 0.25})
        )
        self.assertEqual(_heights(axes), [0.5, 0.25, 0.25])
        labels = [t.get_text() for t in axes.get_xticklabels()]
        self.assertEqual(labels, ["red", "green", "blue"])
        self.assertIn("Categorical masses", _text(axes))

    def test_waiting_count_curves_match_the_closed_forms(self) -> None:
        """Zero-based masses: p (1-p)^k and C(k+r-1, k) p^r (1-p)^k.

        With p = 0.3 for the geometric law and r = 3, p = 0.4 for the negative
        binomial, the two drawn lines carry these values for k = 0..5. The
        relative tolerance 1e-12 covers the last-bit differences of ``pow``.
        """
        from uncertis.stats.distributions import Geometric, NegativeBinomial
        from uncertis.visualization.foundation_plots import plot_waiting_count_pmfs

        axes = plot_waiting_count_pmfs(
            Geometric(0.3), NegativeBinomial(3, 0.4), upper=5
        )
        first, second = axes.get_lines()[:2]
        self.assertEqual(list(first.get_xdata()), [0, 1, 2, 3, 4, 5])
        for k in range(6):
            geometric = 0.3 * 0.7**k
            negative = math.comb(k + 2, k) * 0.4**3 * 0.6**k
            self.assertAlmostEqual(first.get_ydata()[k] / geometric, 1.0, delta=1e-12)
            self.assertAlmostEqual(second.get_ydata()[k] / negative, 1.0, delta=1e-12)
        self.assertIn("Waiting for more successes", _text(axes))

    def test_continuous_functions_draw_density_cdf_and_survival(self) -> None:
        """Exponential(1.2): density 1.2 exp(-1.2 x), F + S = 1 on every node."""
        from uncertis.stats.distributions import Exponential
        from uncertis.visualization.foundation_plots import plot_continuous_functions

        density_axes = plot_continuous_functions(
            Exponential(1.2), lower=0.0, upper=4.0, points=5
        )
        density = density_axes.get_lines()[0]
        xs = list(density.get_xdata())
        self.assertEqual(xs, [0.0, 1.0, 2.0, 3.0, 4.0])
        for x, y in zip(xs, density.get_ydata(), strict=True):
            self.assertAlmostEqual(y / (1.2 * math.exp(-1.2 * x)), 1.0, delta=1e-12)
        lower = [a for a in density_axes.figure.axes if a is not density_axes][0]
        cdf, survival = lower.get_lines()[:2]
        for f, s in zip(cdf.get_ydata(), survival.get_ydata(), strict=True):
            self.assertAlmostEqual(f + s, 1.0, delta=1e-12)

    def test_continuous_functions_refusals(self) -> None:
        """A law without sf, an empty interval, and one point are refused."""
        from uncertis.stats.distributions import Exponential
        from uncertis.visualization.foundation_plots import plot_continuous_functions

        with self.assertRaisesRegex(TypeError, "survival function"):
            plot_continuous_functions(object(), lower=0.0, upper=1.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "upper must be greater than lower"):
            plot_continuous_functions(Exponential(1.0), lower=1.0, upper=1.0)
        with self.assertRaisesRegex(ValueError, "points must be at least two"):
            plot_continuous_functions(Exponential(1.0), lower=0.0, upper=1.0, points=1)

    def test_finite_measure_highlights_the_event(self) -> None:
        """Masses 0.1, 0.2, 0.3, 0.4 with A = {2, 3}: P(A) = 0.5.

        Bars of A use the observed colour and the others the rule colour.
        """
        from uncertis.stats.probability import (
            FiniteEvent,
            FiniteProbabilityMeasure,
            FiniteSampleSpace,
        )
        from uncertis.visualization import active_palette
        from uncertis.visualization.foundation_plots import plot_finite_measure

        space = FiniteSampleSpace((1, 2, 3, 4))
        measure = FiniteProbabilityMeasure(space, {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.4})
        axes = plot_finite_measure(measure, highlight=FiniteEvent(space, (2, 3)))
        palette = active_palette()
        colours = [_hex(p.get_facecolor()) for p in axes.patches]
        expected = [palette.rule, palette.observed, palette.observed, palette.rule]
        self.assertEqual(colours, [_hex(c) for c in expected])
        self.assertEqual(_heights(axes), [0.1, 0.2, 0.3, 0.4])
        self.assertIn("P(A) = 0.500", _text(axes))

    def test_finite_measure_without_highlight_is_titled_plainly(self) -> None:
        """No event: every bar is observed-coloured and the title says so."""
        from uncertis.stats.probability import (
            FiniteProbabilityMeasure,
            FiniteSampleSpace,
        )
        from uncertis.visualization import active_palette
        from uncertis.visualization.foundation_plots import plot_finite_measure

        space = FiniteSampleSpace(("a", "b"))
        axes = plot_finite_measure(
            FiniteProbabilityMeasure(space, {"a": 0.25, "b": 0.75})
        )
        colours = {_hex(p.get_facecolor()) for p in axes.patches}
        self.assertEqual(colours, {_hex(active_palette().observed)})
        self.assertIn("Finite probability measure", _text(axes))

    def _die(self) -> Any:
        """Return a measure of a fair four-sided die."""
        from uncertis.stats.probability import (
            FiniteProbabilityMeasure,
            FiniteSampleSpace,
        )

        return FiniteProbabilityMeasure(
            FiniteSampleSpace((1, 2, 3, 4)), {k: 0.25 for k in (1, 2, 3, 4)}
        )

    def test_induced_law_of_parity_has_equal_masses(self) -> None:
        """Parity of a fair four-sided die: P(0) = P(1) = 1/2."""
        from uncertis.stats.probability import FiniteRandomVariable
        from uncertis.visualization.foundation_plots import plot_random_variable_pmf

        parity = FiniteRandomVariable.from_function(
            self._die(), lambda k: k % 2, name="parity"
        )
        axes = plot_random_variable_pmf(parity)
        self.assertEqual(sorted(axes.get_xlim()), [-0.6, 1.6])
        self.assertIn("Induced law of parity", _text(axes))
        labels = [t.get_text() for t in axes.texts if t.get_text() == "0.500"]
        self.assertEqual(len(labels), 2)

    def test_joint_law_shows_every_cell_mass(self) -> None:
        """Parity and 'is above two' of a fair die: each of 4 cells has mass 0.25.

        Parity and the indicator are independent for outcomes 1..4, so the
        four printed cell values all equal 0.250.
        """
        from uncertis.stats.probability import FiniteRandomVariable
        from uncertis.visualization.foundation_plots import plot_joint_pmf

        measure = self._die()
        first = FiniteRandomVariable.from_function(
            measure, lambda k: k % 2, name="parity"
        )
        second = FiniteRandomVariable.from_function(
            measure, lambda k: k > 2, name="high"
        )
        axes = plot_joint_pmf(first.joint_with(second))
        cells = [t.get_text() for t in axes.texts if t.get_text().startswith("0.")]
        self.assertEqual(cells, ["0.250"] * 4)
        self.assertIn("Joint law of parity and high", _text(axes))

    def test_characteristic_function_of_a_fair_sign_is_cosine(self) -> None:
        """X = +/-1 with probability 1/2: phi(t) = cos t, so Im phi = 0.

        The real line carries cos t at the nodes and the title reports a
        symmetric variable.
        """
        from uncertis.stats.probability import (
            FiniteProbabilityMeasure,
            FiniteRandomVariable,
            FiniteSampleSpace,
        )
        from uncertis.visualization.foundation_plots import (
            plot_characteristic_function,
        )

        measure = FiniteProbabilityMeasure(FiniteSampleSpace((0, 1)), {0: 0.5, 1: 0.5})
        sign = FiniteRandomVariable(measure, {0: -1, 1: 1}, name="S")
        axes = plot_characteristic_function(sign, points=9)
        real = axes.get_lines()[0]
        for t, value in zip(real.get_xdata(), real.get_ydata(), strict=True):
            self.assertAlmostEqual(value, math.cos(t), delta=1e-12)
        self.assertIn("S is symmetric", _text(axes))

    def test_characteristic_function_of_an_asymmetric_law_reports_imaginary_part(
        self,
    ) -> None:
        """X in {0, 1} with P(1) = 0.7: phi = 0.3 + 0.7 e^{it}, |Im| peaks at 0.70."""
        from uncertis.stats.probability import (
            FiniteProbabilityMeasure,
            FiniteRandomVariable,
            FiniteSampleSpace,
        )
        from uncertis.visualization.foundation_plots import (
            plot_characteristic_function,
        )

        measure = FiniteProbabilityMeasure(FiniteSampleSpace((0, 1)), {0: 0.3, 1: 0.7})
        flag = FiniteRandomVariable(measure, {0: 0, 1: 1}, name="B")
        axes = plot_characteristic_function(flag, points=401)
        self.assertIn("B is not symmetric: |Im phi(t)| reaches 0.70", _text(axes))

    def test_characteristic_function_refusals(self) -> None:
        """An empty frequency interval and a single node are refused."""
        from uncertis.stats.probability import (
            FiniteProbabilityMeasure,
            FiniteRandomVariable,
            FiniteSampleSpace,
        )
        from uncertis.visualization.foundation_plots import (
            plot_characteristic_function,
        )

        measure = FiniteProbabilityMeasure(FiniteSampleSpace((0, 1)), {0: 0.5, 1: 0.5})
        flag = FiniteRandomVariable(measure, {0: 0, 1: 1})
        with self.assertRaisesRegex(ValueError, "t_max must be greater than t_min"):
            plot_characteristic_function(flag, t_min=1.0, t_max=1.0)
        with self.assertRaisesRegex(ValueError, "points must be at least two"):
            plot_characteristic_function(flag, points=1)

    def test_normal_density_reports_the_one_sigma_mass(self) -> None:
        """Within one sigma a normal law holds erf(1/sqrt 2) = 0.6827 of its mass."""
        from uncertis.stats.distributions import Normal
        from uncertis.visualization.foundation_plots import plot_normal_pdf

        axes = plot_normal_pdf(Normal(1.0, 2.0), standard_deviations=3.0, points=7)
        text = _text(axes)
        self.assertIn("68.3% of the mass lies within one sigma", text)
        self.assertIn("Normal density with mean 1 and sigma 2", text)
        peak = max(axes.get_lines()[0].get_ydata())
        self.assertAlmostEqual(peak * 2.0 * math.sqrt(2.0 * math.pi), 1.0, delta=1e-12)

    def test_normal_density_refusals(self) -> None:
        """A non-positive span and fewer than two nodes are refused."""
        from uncertis.stats.distributions import Normal
        from uncertis.visualization.foundation_plots import plot_normal_pdf

        with self.assertRaisesRegex(ValueError, "standard_deviations must be positive"):
            plot_normal_pdf(Normal(0.0, 1.0), standard_deviations=0.0)
        with self.assertRaisesRegex(ValueError, "points must be at least two"):
            plot_normal_pdf(Normal(0.0, 1.0), points=1)

    def test_fitted_cdf_reports_the_kolmogorov_distance(self) -> None:
        """Sample 0.1, 0.4, 0.8 against the unit-uniform cdf F(x) = x.

        Candidates |k/3 - x_k| and |(k+1)/3 - x_k| are 0.100, 0.233 (x = 0.1),
        0.067, 0.267 (x = 0.4), 0.133, 0.200 (x = 0.8); the largest is
        0.4 - 2/3 = -0.2667, so D = 0.267.
        """
        from uncertis.visualization.foundation_plots import plot_fitted_cdf

        class UnitUniform:
            """Uniform law on [0, 1] exposing only its cdf."""

            def cdf(self, x: float) -> float:
                """Return min(max(x, 0), 1)."""
                return min(max(x, 0.0), 1.0)

        axes = plot_fitted_cdf([0.8, 0.1, 0.4], UnitUniform(), points=11)
        self.assertIn("largest gap D = 0.267", _text(axes))
        self.assertIn("within D = 0.267 of the data", _text(axes))

    def test_fitted_cdf_refusals(self) -> None:
        """A law without cdf and fewer than two nodes are refused."""
        from uncertis.visualization.foundation_plots import plot_fitted_cdf

        with self.assertRaisesRegex(TypeError, "cdf"):
            plot_fitted_cdf([0.0, 1.0], object())  # type: ignore[arg-type]

        class UnitUniform:
            """Uniform law on [0, 1] exposing only its cdf."""

            def cdf(self, x: float) -> float:
                """Return min(max(x, 0), 1)."""
                return min(max(x, 0.0), 1.0)

        with self.assertRaisesRegex(ValueError, "points must be at least two"):
            plot_fitted_cdf([0.0, 1.0], UnitUniform(), points=1)

    def test_refinement_convergence_of_an_exact_second_order_sequence(self) -> None:
        """QoI(h) = 1 + 0.1 h^2 at h = 4, 2, 1 gives p = log2(1.2 / 0.3) = 2.

        The Richardson value is 1.1 + (1.1 - 1.4) / 3 = 1, so the three
        errors against it are 1.6, 0.4, 0.1 at relative steps 1, 1/2, 1/4.
        """
        from uncertis.visualization.foundation_plots import (
            plot_refinement_convergence,
        )

        axes = plot_refinement_convergence(2.6, 1.4, 1.1)
        data = axes.get_lines()[1]
        self.assertEqual(list(data.get_xdata()), [1.0, 0.5, 0.25])
        for got, want in zip(data.get_ydata(), (1.6, 0.4, 0.1), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)
        text = _text(axes)
        self.assertIn("observed order p = 2.00", text)
        self.assertIn("QoI* = 1", text)
        self.assertEqual(axes.get_xscale(), "log")
        self.assertEqual(axes.get_yscale(), "log")

    def _trace(self) -> Any:
        """Return running estimates of a deterministic cycle at four sizes."""
        from uncertis.uq.monte_carlo import convergence_trace

        values = [0.5 + 0.25 * math.sin(2.0 * math.pi * i / 7.0) for i in range(400)]
        return convergence_trace(values, (50, 100, 200, 400))

    def test_monte_carlo_convergence_without_reference(self) -> None:
        """With no reference there is one less line than with one."""
        from uncertis.visualization.foundation_plots import (
            plot_monte_carlo_convergence,
        )

        trace = self._trace()
        plain = plot_monte_carlo_convergence(trace)
        referenced = plot_monte_carlo_convergence(trace, reference=0.5)
        self.assertEqual(len(referenced.get_lines()) - len(plain.get_lines()), 1)
        self.assertEqual(plain.get_xscale(), "log")
        self.assertIn("grows 8x", _text(plain))

    def test_monte_carlo_convergence_refusals(self) -> None:
        """Empty, mistyped, and non-increasing traces are refused."""
        from uncertis.visualization.foundation_plots import (
            plot_monte_carlo_convergence,
        )

        trace = self._trace()
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            plot_monte_carlo_convergence([])
        with self.assertRaisesRegex(TypeError, r"estimates\[1\] must be"):
            plot_monte_carlo_convergence([trace[0], 3.0])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            plot_monte_carlo_convergence([trace[1], trace[0]])

    def _comparison(self, candidate: str, gain: float, baseline: str = "plain") -> Any:
        """Return an efficiency comparison with the given gain."""
        from uncertis.uq.monte_carlo import EfficiencyComparison

        return EfficiencyComparison(baseline, candidate, gain, 1.0, gain)

    def test_efficiency_comparison_orders_and_colours_by_gain(self) -> None:
        """Gains 4 and 0.5 are sorted ascending; the one below one is muted."""
        from uncertis.visualization import active_palette
        from uncertis.visualization.foundation_plots import plot_efficiency_comparison

        axes = plot_efficiency_comparison(
            [self._comparison("antithetic", 4.0), self._comparison("worse", 0.5)]
        )
        labels = [t.get_text() for t in axes.get_yticklabels()]
        self.assertEqual(labels, ["worse", "antithetic"])
        self.assertEqual(axes.get_xscale(), "log")
        self.assertIn("is 4x as efficient as plain", _text(axes))
        annotations = [t.get_text() for t in axes.texts]
        self.assertEqual(annotations[:2], ["x0.5", "x4"])
        colours = [_hex(c) for c in axes.collections[-1].get_facecolor()]
        self.assertEqual(
            colours, [_hex(active_palette().muted), _hex(active_palette().observed)]
        )

    def test_efficiency_comparison_refusals(self) -> None:
        """Empty input, a wrong type, mixed baselines, and an infinite gain."""
        from uncertis.visualization.foundation_plots import plot_efficiency_comparison

        with self.assertRaisesRegex(ValueError, "must not be empty"):
            plot_efficiency_comparison([])
        with self.assertRaisesRegex(TypeError, r"comparisons\[0\] must be"):
            plot_efficiency_comparison([(1.0, 2.0)])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "share one baseline"):
            plot_efficiency_comparison(
                [self._comparison("a", 2.0), self._comparison("b", 3.0, "other")]
            )
        from uncertis.uq.monte_carlo import EfficiencyComparison

        perfect = EfficiencyComparison("plain", "exact", 1.0, 0.0, math.inf)
        with self.assertRaisesRegex(ValueError, "gains must be finite"):
            plot_efficiency_comparison([perfect])


if __name__ == "__main__":
    unittest.main()
