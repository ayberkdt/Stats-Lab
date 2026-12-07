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


def _estimate(size: int, half_width: float, centre: float = 1.0) -> Any:
    """Return a Monte Carlo estimate whose interval has the given half-width."""
    from uncertis.stats.inference import ConfidenceInterval
    from uncertis.uq.monte_carlo import MonteCarloEstimate

    return MonteCarloEstimate(
        centre,
        1.0,
        half_width / 1.96,
        ConfidenceInterval(centre - half_width, centre + half_width, 0.95, "normal"),
        size,
        size,
    )


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is optional")
class MonteCarloConvergenceTitleTests(_FigureCase):
    """The title states what the interval width did between first and last N."""

    def _title(self, first: tuple[int, float], last: tuple[int, float]) -> str:
        """Return the title of the figure for two estimates."""
        from uncertis.visualization import foundation_plots as fp

        axes = fp.plot_monte_carlo_convergence([_estimate(*first), _estimate(*last)])
        return str(axes.get_title(loc="left"))

    def test_halved_width_narrows_by_two(self) -> None:
        """Half-widths 0.1 and 0.05 are a factor 0.1/0.05 = 2 narrower."""
        self.assertEqual(
            self._title((100, 0.1), (200, 0.05)),
            "The 95% interval narrows 2x as N grows 2x",
        )

    def test_quadrupled_width_widens_by_four(self) -> None:
        """Half-widths 0.1 and 0.4 are a factor 0.4/0.1 = 4 wider, not 'narrows 0x'."""
        title = self._title((100, 0.1), (200, 0.4))
        self.assertEqual(title, "The 95% interval widens 4x as N grows 2x")

    def test_fractional_ratios_keep_three_digits(self) -> None:
        """Half-widths 0.1 and 0.08 give 1.25; sizes 100 and 150 grow 1.5 times."""
        self.assertEqual(
            self._title((100, 0.1), (150, 0.08)),
            "The 95% interval narrows 1.25x as N grows 1.5x",
        )

    def test_equal_widths_are_unchanged(self) -> None:
        """Equal half-widths keep their width, whatever the sizes."""
        self.assertEqual(
            self._title((100, 0.1), (400, 0.1)),
            "The 95% interval keeps its width as N grows 4x",
        )

    def test_width_that_vanishes_is_stated_not_divided(self) -> None:
        """A last width of zero is named, with no 300-digit factor in the title."""
        title = self._title((100, 0.1), (200, 0.0))
        self.assertEqual(title, "The 95% interval shrinks to zero width as N grows 2x")
        self.assertLess(len(title), 80)

    def test_width_that_starts_at_zero_widens_from_zero(self) -> None:
        """A first width of zero and a positive last width is a widening."""
        self.assertEqual(
            self._title((100, 0.0), (200, 0.1)),
            "The 95% interval widens from zero width as N grows 2x",
        )

    def test_zero_widths_at_both_ends_are_stated(self) -> None:
        """Two zero widths give 'zero width', not 'narrows 0x'."""
        self.assertEqual(
            self._title((100, 0.0), (200, 0.0)),
            "The 95% interval has zero width at N = 100 and N = 200",
        )

    def test_factor_sweep_matches_the_ratio_of_half_widths(self) -> None:
        """For half-widths 0.2 / k the stated factor is k, and for 0.2 * k it widens."""
        for factor, text in ((1.5, "1.5"), (2.0, "2"), (10.0, "10"), (1000.0, "1000")):
            with self.subTest(factor=factor):
                narrow = self._title((100, 0.2), (200, 0.2 / factor))
                self.assertIn(f"narrows {text}x as", narrow)
                wide = self._title((100, 0.2), (200, 0.2 * factor))
                self.assertIn(f"widens {text}x as", wide)

    def test_factor_beyond_the_float_range_is_stated_as_a_bound(self) -> None:
        """Widths 2e300 and 1e-323 have a ratio above 1e308; the title says so."""
        from uncertis.visualization import foundation_plots as fp

        axes = fp.plot_monte_carlo_convergence(
            [_estimate(100, 1e300, 0.0), _estimate(200, 5e-324, 0.0)]
        )
        self.assertEqual(
            axes.get_title(loc="left"),
            "The 95% interval narrows by more than 1e308 as N grows 2x",
        )


class _ConstantCdf:
    """Model whose distribution function is the constant ``value`` above ``start``."""

    def __init__(self, value: float, start: float = -math.inf) -> None:
        """Store the constant and the point above which it applies."""
        self.value = value
        self.start = start

    def cdf(self, x: float) -> float:
        """Return the constant above ``start`` and zero elsewhere."""
        return self.value if x > self.start else 0.0


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is optional")
class FittedCdfModelValueTests(_FigureCase):
    """A model cdf that is not a probability is refused, not summarised."""

    def test_values_that_are_not_probabilities_are_refused(self) -> None:
        """NaN, infinities, 7 and -1 are not probabilities; the first point is named."""
        from uncertis.visualization import foundation_plots as fp

        for bad in (math.nan, math.inf, -math.inf, 7.0, -1.0, 1.001, -0.001):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(
                    ValueError, r"_ConstantCdf.*cdf\(1\).*not a probability"
                ):
                    fp.plot_fitted_cdf([3.0, 1.0, 2.0], _ConstantCdf(bad))

    def test_first_bad_point_is_found_on_the_model_curve(self) -> None:
        """A model that is valid on the sample but 7 above 3 is named at x = 3.1."""
        from uncertis.visualization import foundation_plots as fp

        with self.assertRaisesRegex(ValueError, r"cdf\(3.1\)"):
            fp.plot_fitted_cdf([1.0, 2.0, 3.0], _ConstantCdf(7.0, start=3.05), points=5)

    def test_bad_value_strictly_inside_the_curve_is_found(self) -> None:
        """A model that is 7 only near x = 2, away from sample and ends, is named."""
        from uncertis.visualization import foundation_plots as fp

        class _Bump:
            """Model that is a valid line except on the open interval (1.9, 2.1)."""

            def cdf(self, x: float) -> float:
                """Return 7 inside the bump and a probability elsewhere."""
                return 7.0 if 1.9 < x < 2.1 else min(max(x / 4.0, 0.0), 1.0)

        with self.assertRaisesRegex(ValueError, r"_Bump\.cdf\(2\) = 7\.0"):
            fp.plot_fitted_cdf([1.0, 3.0], _Bump(), points=5)

    def test_rounding_margin_is_one_part_in_a_billion(self) -> None:
        """A value 1e-12 above one is rounding and is accepted; 1e-6 above is not."""
        from uncertis.visualization import foundation_plots as fp

        fp.plot_fitted_cdf([1.0, 2.0], _ConstantCdf(1.0 + 1e-12))
        with self.assertRaises(ValueError):
            fp.plot_fitted_cdf([1.0, 2.0], _ConstantCdf(1.0 + 1e-6))

    def test_valid_model_still_reports_the_kolmogorov_distance(self) -> None:
        """Sample -1, 0, 1 against Normal(0, 1): D = 1/3 - Phi(-1) = 0.1747."""
        from uncertis.stats.distributions import Normal
        from uncertis.visualization import foundation_plots as fp

        axes = fp.plot_fitted_cdf([-1.0, 0.0, 1.0], Normal(0.0, 1.0))
        self.assertIn("The Normal fit stays within D = 0.175 of the data", _text(axes))


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is optional")
class RefinementConvergenceTests(_FigureCase):
    """The order claim needs a monotone triple and errors that a log axis can show."""

    def test_oscillating_triples_are_refused(self) -> None:
        """1/3 + (2/3)(-1/2)^k gives 1, 0, 1/2: differences -1 and 1/2 change sign."""
        from uncertis.visualization import foundation_plots as fp

        for scale in (1.0, -1.0, 1e-8, 1e150, 1e300):
            for triple in ((1.0, 0.0, 0.5), (0.0, 1.0, 0.5)):
                with self.subTest(scale=scale, triple=triple):
                    values = tuple(scale * v for v in triple)
                    with self.assertRaisesRegex(ValueError, "oscillates"):
                        fp.plot_refinement_convergence(*values)

    def test_monotone_triples_keep_their_claim(self) -> None:
        """Differences 0.3, 0.075 (ratio 4, r = 2) give p = 2 and the limit 1."""
        from uncertis.visualization import foundation_plots as fp

        for sign in (1.0, -1.0):
            with self.subTest(sign=sign):
                axes = fp.plot_refinement_convergence(
                    sign * 1.4, sign * 1.1, sign * 1.025
                )
                text = _text(axes)
                self.assertIn("Error falls with observed order p = 2.00", text)
                self.assertIn(f"QoI* = {sign:g}", text)

    def test_zero_error_is_not_put_on_a_logarithmic_axis(self) -> None:
        """Fine = medium + 2^-52 gives p = 51; the correction is far below 1 ulp."""
        from uncertis.visualization import foundation_plots as fp

        with self.assertRaisesRegex(ValueError, "zero to working precision"):
            fp.plot_refinement_convergence(1.0, 1.5, 1.5 + 2.0**-52)


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is optional")
class EfficiencyGainTests(_FigureCase):
    """A gain needs a position on a logarithmic axis: positive and finite."""

    @staticmethod
    def _comparison(label: str, gain: float) -> Any:
        """Return a comparison of candidate ``label`` against ``plain``."""
        from uncertis.uq.monte_carlo import EfficiencyComparison

        return EfficiencyComparison("plain", label, 1.0, 1.0, gain)

    def test_gains_without_a_logarithm_are_refused_by_entry(self) -> None:
        """Zero and infinite gains are refused and the entry is named."""
        from uncertis.visualization import foundation_plots as fp

        for gain in (0.0, math.inf):
            with self.subTest(gain=gain):
                with self.assertRaisesRegex(
                    ValueError, r"comparisons\[1\] \('dead'\).*finite and positive"
                ):
                    fp.plot_efficiency_comparison(
                        [self._comparison("ok", 2.0), self._comparison("dead", gain)]
                    )

    def test_subnormal_gain_is_drawn_without_warnings(self) -> None:
        """Positive subnormal gains have a logarithm; the title reads the data."""
        import warnings

        from uncertis.visualization import foundation_plots as fp

        for gain in (1e-310, 5e-324):
            with self.subTest(gain=gain):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    axes = fp.plot_efficiency_comparison(
                        [self._comparison("tiny", gain)]
                    )
                    axes.figure.canvas.draw()
                self.assertIn(f"Tiny is {gain:.3g}x as efficient", _text(axes))

    def test_ordinary_gains_still_give_the_best_candidate_title(self) -> None:
        """Gains 0.5 and 4 give 'B is 4x as efficient as plain'."""
        from uncertis.visualization import foundation_plots as fp

        axes = fp.plot_efficiency_comparison(
            [self._comparison("a", 0.5), self._comparison("b", 4.0)]
        )
        self.assertIn("B is 4x as efficient as plain", _text(axes))


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is optional")
class IntegerPmfWindowTests(_FigureCase):
    """Integer windows may be negative, and an empty window claims no peak."""

    def test_negative_window_of_a_discrete_uniform_law(self) -> None:
        """DiscreteUniform(-3, 3) has seven masses 1/7, so the axis tops at 1.15/7."""
        from uncertis.stats.distributions import DiscreteUniform
        from uncertis.visualization import foundation_plots as fp

        axes = fp.plot_integer_pmf(DiscreteUniform(-3, 3), lower=-3, upper=3)
        self.assertAlmostEqual(axes.get_ylim()[1] / (1.15 / 7.0), 1.0, delta=1e-12)
        self.assertEqual(axes.get_xlim(), (-3.6, 3.6))
        self.assertIn("Window k = -3..3", _text(axes))

    def test_window_that_straddles_zero_is_a_window(self) -> None:
        """Bounds -2 and 2 of the same law keep five equal masses of 1/7."""
        from uncertis.stats.distributions import DiscreteUniform
        from uncertis.visualization import foundation_plots as fp

        axes = fp.plot_integer_pmf(DiscreteUniform(-3, 3), lower=-2, upper=2)
        self.assertAlmostEqual(axes.get_ylim()[1] / (1.15 / 7.0), 1.0, delta=1e-12)
        self.assertIn("mass outside the window = 0.29", _text(axes))

    def test_bounds_that_are_not_integers_are_still_refused(self) -> None:
        """Floats and booleans stay a TypeError, and upper below lower a ValueError."""
        from uncertis.stats.distributions import DiscreteUniform
        from uncertis.visualization import foundation_plots as fp

        law = DiscreteUniform(-3, 3)
        for bad in (2.5, True, "1"):
            with self.subTest(lower=bad):
                with self.assertRaisesRegex(TypeError, "lower must be an integer"):
                    fp.plot_integer_pmf(law, lower=bad, upper=3)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "upper must be an integer"):
            fp.plot_integer_pmf(law, lower=-3, upper=1.5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "upper must not be below lower"):
            fp.plot_integer_pmf(law, lower=0, upper=-1)

    def test_window_with_no_representable_mass_claims_no_peak(self) -> None:
        """Poisson(1) masses e^-1 / k! are below 1e-300 for k >= 200 and underflow."""
        from uncertis.stats.distributions import Poisson
        from uncertis.visualization import foundation_plots as fp

        for lower in (200, 400, 800):
            with self.subTest(lower=lower):
                axes = fp.plot_integer_pmf(Poisson(1.0), lower=lower, upper=lower + 10)
                text = _text(axes)
                self.assertNotIn("peaks", text)
                self.assertIn("holds no representable mass", text)
                self.assertIn("mass outside the window = 1", text)

    def test_window_with_small_but_representable_mass_keeps_its_peak(self) -> None:
        """Poisson(1) at k = 150 has mass e^-1 / 150! of about 1e-263: representable."""
        from uncertis.stats.distributions import Poisson
        from uncertis.visualization import foundation_plots as fp

        axes = fp.plot_integer_pmf(Poisson(1.0), lower=150, upper=155)
        self.assertIn("Poisson mass peaks at k = 150", _text(axes))

    def test_ordinary_window_peaks_at_the_mode(self) -> None:
        """Poisson(4.5) masses e^-4.5 4.5^k / k! peak at k = 4 (0.190 against 0.171)."""
        from uncertis.stats.distributions import Poisson
        from uncertis.visualization import foundation_plots as fp

        axes = fp.plot_integer_pmf(Poisson(4.5), lower=0, upper=12)
        self.assertIn("Poisson mass peaks at k = 4", _text(axes))


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is optional")
class IntegerPmfTiedMaximumTests(_FigureCase):
    """A peak is named only when one count has the largest mass."""

    def test_flat_law_has_no_peak(self) -> None:
        """DiscreteUniform(-3, 3) has seven masses of 1/7: no count is a peak."""
        from uncertis.stats.distributions import DiscreteUniform
        from uncertis.visualization import foundation_plots as fp

        axes = fp.plot_integer_pmf(DiscreteUniform(-3, 3), lower=-3, upper=3)
        text = _text(axes)
        self.assertNotIn("peaks", text)
        self.assertIn("DiscreteUniform mass is the same at every k from -3 to 3", text)

    def test_two_equal_largest_masses_are_both_named(self) -> None:
        """Poisson(3): 3^2 / 2! = 3^3 / 3! = 4.5, so k = 2 and k = 3 tie."""
        from uncertis.stats.distributions import Poisson
        from uncertis.visualization import foundation_plots as fp

        law = Poisson(3.0)
        self.assertAlmostEqual(law.pmf(2) / law.pmf(3), 1.0, delta=1e-12)
        axes = fp.plot_integer_pmf(law, lower=0, upper=10)
        text = _text(axes)
        self.assertNotIn("peaks", text)
        self.assertIn("Poisson mass is largest at k = 2 and k = 3", text)

    def test_integer_rates_tie_at_the_rate_and_one_below(self) -> None:
        """For an integer rate m the masses at m - 1 and m are equal."""
        from uncertis.stats.distributions import Poisson
        from uncertis.visualization import foundation_plots as fp

        for rate in (1, 2, 5, 20):
            with self.subTest(rate=rate):
                axes = fp.plot_integer_pmf(
                    Poisson(float(rate)), lower=0, upper=3 * rate
                )
                self.assertIn(
                    f"Poisson mass is largest at k = {rate - 1} and k = {rate}",
                    _text(axes),
                )

    def test_run_of_equal_masses_inside_a_wider_window(self) -> None:
        """On -5..5 the uniform law on -3..3 has its seven equal masses inside."""
        from uncertis.stats.distributions import DiscreteUniform
        from uncertis.visualization import foundation_plots as fp

        axes = fp.plot_integer_pmf(DiscreteUniform(-3, 3), lower=-5, upper=5)
        text = _text(axes)
        self.assertNotIn("peaks", text)
        self.assertIn("DiscreteUniform mass is largest at every k from -3 to 3", text)

    def test_equal_masses_that_are_not_neighbours_are_counted(self) -> None:
        """Masses 0.3, 0.1, 0.3, 0.3 on 0..3: three largest values, not a run."""
        from uncertis.visualization import foundation_plots as fp

        class Table:
            """A mass function given by a table."""

            def pmf(self, k: int) -> float:
                """Return the tabulated mass."""
                return {0: 0.3, 1: 0.1, 2: 0.3, 3: 0.3}.get(k, 0.0)

        axes = fp.plot_integer_pmf(Table(), lower=0, upper=3)  # type: ignore[arg-type]
        text = _text(axes)
        self.assertNotIn("peaks", text)
        self.assertIn("Table mass is largest at 3 values of k between 0 and 3", text)

    def test_a_near_tie_outside_rounding_is_still_a_peak(self) -> None:
        """Masses 0.5 and 0.5 (1 - 1e-6) differ by far more than rounding."""
        from uncertis.visualization import foundation_plots as fp

        class Table:
            """A mass function given by a table."""

            def pmf(self, k: int) -> float:
                """Return the tabulated mass."""
                return {0: 0.5 * (1.0 - 1e-6), 1: 0.5}.get(k, 0.0)

        axes = fp.plot_integer_pmf(Table(), lower=0, upper=1)  # type: ignore[arg-type]
        self.assertIn("Table mass peaks at k = 1", _text(axes))

    def test_single_count_window_keeps_the_peak_wording(self) -> None:
        """A window of one count has one largest mass."""
        from uncertis.stats.distributions import Poisson
        from uncertis.visualization import foundation_plots as fp

        axes = fp.plot_integer_pmf(Poisson(4.5), lower=4, upper=4)
        self.assertIn("Poisson mass peaks at k = 4", _text(axes))

    def test_axis_is_not_called_a_count_below_zero(self) -> None:
        """A window with negative integers is labelled as values, not counts."""
        from uncertis.stats.distributions import DiscreteUniform, Poisson
        from uncertis.visualization import foundation_plots as fp

        axes = fp.plot_integer_pmf(DiscreteUniform(-3, 3), lower=-3, upper=3)
        self.assertEqual(axes.get_xlabel(), "Value k")
        axes = fp.plot_integer_pmf(Poisson(4.5), lower=0, upper=12)
        self.assertEqual(axes.get_xlabel(), "Count k")


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is optional")
class NormalPdfArgumentTests(_FigureCase):
    """Arguments of the normal density figure are refused by name."""

    def test_half_width_that_is_not_a_finite_positive_number(self) -> None:
        """NaN and infinity are not finite; zero and negatives are not positive."""
        from uncertis.stats.distributions import Normal
        from uncertis.visualization import foundation_plots as fp

        law = Normal(0.0, 1.0)
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(standard_deviations=bad):
                with self.assertRaisesRegex(
                    ValueError, "standard_deviations must be finite"
                ):
                    fp.plot_normal_pdf(law, standard_deviations=bad)
        for bad in (0.0, -1.0):
            with self.subTest(standard_deviations=bad):
                with self.assertRaisesRegex(ValueError, "must be positive"):
                    fp.plot_normal_pdf(law, standard_deviations=bad)
        with self.assertRaisesRegex(TypeError, "standard_deviations must be a real"):
            fp.plot_normal_pdf(law, standard_deviations="3")  # type: ignore[arg-type]

    def test_point_count_that_is_not_an_integer_of_at_least_two(self) -> None:
        """2.5 and True are a TypeError naming points; 1, 0 and -3 a ValueError."""
        from uncertis.stats.distributions import Normal
        from uncertis.visualization import foundation_plots as fp

        law = Normal(0.0, 1.0)
        for bad in (2.5, True, "5"):
            with self.subTest(points=bad):
                with self.assertRaisesRegex(TypeError, "points must be an integer"):
                    fp.plot_normal_pdf(law, points=bad)  # type: ignore[arg-type]
        for bad in (1, 0, -3):
            with self.subTest(points=bad):
                with self.assertRaisesRegex(ValueError, "points must be at least two"):
                    fp.plot_normal_pdf(law, points=bad)

    def test_valid_arguments_still_draw_the_requested_grid(self) -> None:
        """Integer half-widths and small grids draw `points` samples."""
        from uncertis.stats.distributions import Normal
        from uncertis.visualization import foundation_plots as fp

        for points in (2, 3, 401):
            for width in (0.5, 3, 4.0):
                with self.subTest(points=points, width=width):
                    axes = fp.plot_normal_pdf(
                        Normal(1.0, 2.0), standard_deviations=width, points=points
                    )
                    xs = axes.lines[0].get_xdata()
                    self.assertEqual(len(xs), points)
                    self.assertAlmostEqual(float(xs[0]), 1.0 - 2.0 * width, places=12)
                    self.assertAlmostEqual(float(xs[-1]), 1.0 + 2.0 * width, places=12)


if __name__ == "__main__":
    unittest.main()
