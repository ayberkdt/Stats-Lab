"""Boundary tests for the figures of ``uncertis.visualization.stage_plots``.

The figures are checked through what they contain (artist data, titles,
labels), never through pixels. The stage results come from small real studies;
where a branch needs a result that a study does not produce (a tail result
without stored exceedances, an AK-MCS history of one record), a real result is
copied with ``dataclasses.replace`` and the one field changed.

Expected values come from closed forms stated in each docstring: the standard
normal quantiles of the 1/1000-run level, the generalized Pareto return-level
formula, the failure probability ``1 - Phi(beta)`` of a linear limit state and
the moments of a log-normal prior.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import unittest
import warnings
from statistics import NormalDist
from types import SimpleNamespace

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
if not HAS_MATPLOTLIB:
    raise unittest.SkipTest("matplotlib is optional")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from uncertis.inverse import Experiment, NoiseModel  # noqa: E402
from uncertis.stats.distributions import (  # noqa: E402
    Cauchy,
    LogNormal,
    Normal,
    Uniform,
)
from uncertis.uq import QuantityOfInterest  # noqa: E402
from uncertis.uq.modeling import (  # noqa: E402
    JointInput,
    ProbabilisticModel,
    RandomInput,
)
from uncertis.visualization.stage_plots import (  # noqa: E402
    _free_angle,
    _lollipop_rows,
    plot_active_learning,
    plot_design_path,
    plot_design_points,
    plot_information_sensitivity,
    plot_posterior_marginals,
    plot_tail_analysis,
)
from uncertis.workflow import InformationSensitivity, UQStudy  # noqa: E402


def normal_identity_study() -> UQStudy:
    """Return the study ``y = x`` with ``x ~ N(0, 1)`` (seed 5)."""
    model = ProbabilisticModel(
        JointInput.independent(RandomInput("x", Normal(0.0, 1.0))),
        lambda p: {"y": p["x"]},
        (QuantityOfInterest("y", "y"),),
        name="identity",
    )
    return UQStudy(model, seed=5)


def texts(axes) -> list[str]:  # type: ignore[no-untyped-def]
    """Return the strings of every text artist of ``axes``."""
    return [t.get_text() for t in axes.texts]


def vertical_lines(axes, x: float) -> list:  # type: ignore[no-untyped-def]
    """Return the lines of ``axes`` that are vertical at abscissa ``x``."""
    return [
        line
        for line in axes.get_lines()
        if len(set(line.get_xdata())) == 1 and abs(line.get_xdata()[0] - x) < 1e-12
    ]


class TailPlotTests(unittest.TestCase):
    """``plot_tail_analysis`` for tails without a level and without exceedances."""

    @classmethod
    def setUpClass(cls) -> None:
        """Fit an upper and a lower tail of a standard normal output."""
        cls.study = normal_identity_study()
        cls.upper = cls.study.extremes("y", tail="upper")
        cls.lower = cls.study.extremes("y", tail="lower")
        cls.with_level = cls.study.extremes("y", tail="upper", level=3.0)

    def tearDown(self) -> None:
        """Close the figures of a test."""
        plt.close("all")

    def test_upper_tail_without_level_titles_the_longest_return_level(self) -> None:
        """The title quotes the 1000-run level and its interval around ``z_0.999``.

        For ``y ~ N(0, 1)`` the level exceeded once in 1000 runs is the 0.999
        quantile, 3.0902. The delta interval of the fit around it is checked
        to bracket this value; the title digits are those of the stored return
        level at three significant figures.
        """
        axes = plot_tail_analysis(self.upper)
        item = self.upper.return_levels[-1]
        self.assertEqual(item.return_period, 1000.0)
        self.assertEqual(
            axes.get_title(loc="left"),
            f"The 1000-run upper level of y is {item.level:.3g} "
            f"[{item.lower:.3g}, {item.upper:.3g}]",
        )
        self.assertLess(item.lower, NormalDist().inv_cdf(0.999))
        self.assertGreater(item.upper, NormalDist().inv_cdf(0.999))
        self.assertEqual(axes.get_yscale(), "log")
        self.assertTrue(any(t.startswith("P(y > x) per run") for t in texts(axes)))
        self.assertTrue(any(t.endswith("dots: exceedances") for t in texts(axes)))

    def test_fitted_curve_follows_the_pareto_return_level_formula(self) -> None:
        """Every point of the ``GPD fit`` line is ``u + sigma/xi ((T zeta)^xi - 1)``.

        With ``T = 1/p`` the probability coordinate, ``zeta`` the exceedance rate
        and ``(sigma, xi)`` the fitted generalized Pareto parameters
        (Coles 2001, eq. 4.12). The two sides use different code, so a relative
        tolerance of 1e-9 covers the rounding of the exponent only.
        """
        axes = plot_tail_analysis(self.upper)
        (curve,) = [ln for ln in axes.get_lines() if ln.get_label() == "GPD fit"]
        fit = self.upper.fit
        zeta, u = fit.rate.probability, fit.threshold
        sigma, xi = fit.gpd.sigma, fit.gpd.xi
        self.assertGreater(len(curve.get_xdata()), 10)
        for level, p in zip(curve.get_xdata(), curve.get_ydata(), strict=True):
            want = u + sigma / xi * ((zeta / p) ** xi - 1.0)
            self.assertAlmostEqual(level / want, 1.0, delta=1e-9)
        self.assertEqual(len(vertical_lines(axes, self.upper.threshold)), 1)

    def test_lower_tail_is_mirrored(self) -> None:
        """The lower tail is mirrored back to output units."""
        axes = plot_tail_analysis(self.lower)
        item = self.lower.return_levels[-1]
        title = axes.get_title(loc="left")
        self.assertTrue(title.startswith("The 1000-run lower level of y is"))
        self.assertLess(item.level, 0.0)
        self.assertEqual(
            title.split(" is ")[1],
            f"{item.level:.3g} [{item.lower:.3g}, {item.upper:.3g}]",
        )
        self.assertLess(item.lower, item.level)
        self.assertLess(item.level, item.upper)
        self.assertLess(self.lower.threshold, 0.0)
        (curve,) = [ln for ln in axes.get_lines() if ln.get_label() == "GPD fit"]
        fit = self.lower.fit
        self.assertAlmostEqual(fit.threshold, -self.lower.threshold, delta=1e-15)
        for level, p in zip(curve.get_xdata(), curve.get_ydata(), strict=True):
            oriented = fit.threshold + fit.gpd.sigma / fit.gpd.xi * (
                (fit.rate.probability / p) ** fit.gpd.xi - 1.0
            )
            self.assertAlmostEqual(level / -oriented, 1.0, delta=1e-9)
        self.assertTrue(any(t.startswith("P(y < x) per run") for t in texts(axes)))

    def test_return_periods_beyond_ten_runs_lengths_fall_back_to_the_last(self) -> None:
        """If no return period is within ten sample sizes, the last one is titled."""
        tail = self.study.extremes("y", tail="upper", return_periods=(1.0e5, 1.0e6))
        self.assertGreater(1.0e5, 10 * tail.sample_size)
        axes = plot_tail_analysis(tail)
        self.assertTrue(
            axes.get_title(loc="left").startswith("The 1e+06-run upper level of y")
        )

    def test_empirical_levels_stand_in_for_missing_exceedances(self) -> None:
        """Without stored exceedances the dots are the given empirical quantiles.

        The 10-run and 100-run levels of ``N(0, 1)`` are ``z_0.9 = 1.2816`` and
        ``z_0.99 = 2.3263``; their tail probabilities ``1/T`` are 0.1 and 0.01.
        A non-finite level is dropped.
        """
        bare = dataclasses.replace(self.upper, exceedances=())
        normal = NormalDist()
        levels = {10.0: normal.inv_cdf(0.9), 100.0: normal.inv_cdf(0.99), 1e3: math.nan}
        axes = plot_tail_analysis(bare, empirical_levels=levels)
        dots = [c for c in axes.collections if c.get_label() == "empirical"]
        self.assertEqual(len(dots), 1)
        offsets = [tuple(row) for row in dots[0].get_offsets()]
        self.assertEqual(len(offsets), 2)
        for (x, y), (t, level) in zip(offsets, list(levels.items())[:2], strict=True):
            self.assertAlmostEqual(x, level, delta=1e-12)
            self.assertAlmostEqual(y, 1.0 / t, delta=1e-15)
        self.assertTrue(any(t.endswith("dots: empirical") for t in texts(axes)))

    def test_no_empirical_levels_and_no_exceedances_draw_no_dots(self) -> None:
        """Without either source of dots the figure still draws the fitted tail."""
        bare = dataclasses.replace(self.upper, exceedances=())
        for given in (None, {}, {10.0: math.nan}):
            axes = plot_tail_analysis(bare, empirical_levels=given)
            self.assertEqual(
                [
                    c
                    for c in axes.collections
                    if c.get_label() in ("empirical", "observations")
                ],
                [],
            )
            self.assertEqual(
                len([c for c in axes.get_lines() if c.get_label() == "GPD fit"]), 1
            )

    def test_level_marks_need_a_positive_pot_probability_and_an_empirical_estimate(
        self,
    ) -> None:
        """The model dot needs ``pot > 0``; the Wilson whisker needs an estimate.

        Dropping the POT probability (or setting it to zero) removes the dot of
        the model at the level; dropping the empirical estimate removes the
        observed-hue whisker and dot and the title falls back to the return
        level sentence.
        """
        full = self.with_level
        assert full.empirical is not None and full.pot_probability is not None
        base = plot_tail_analysis(full)
        self.assertTrue(base.get_title(loc="left").startswith("POT puts P(y > 3)"))
        no_pot = plot_tail_analysis(dataclasses.replace(full, pot_probability=None))
        zero_pot = plot_tail_analysis(dataclasses.replace(full, pot_probability=0.0))
        no_empirical = plot_tail_analysis(dataclasses.replace(full, empirical=None))
        self.assertEqual(len(no_pot.collections), len(base.collections) - 1)
        self.assertEqual(len(zero_pot.collections), len(base.collections) - 1)
        self.assertEqual(len(no_empirical.collections), len(base.collections) - 2)
        for axes in (no_pot, zero_pot, no_empirical):
            self.assertEqual(len(vertical_lines(axes, 3.0)), 1)
        self.assertTrue(
            no_empirical.get_title(loc="left").startswith("The 1000-run upper level")
        )


class InformationPlotTests(unittest.TestCase):
    """``plot_information_sensitivity`` titles and the helper rows."""

    def tearDown(self) -> None:
        """Close the figures of a test."""
        plt.close("all")

    @staticmethod
    def record(names, values) -> InformationSensitivity:  # type: ignore[no-untyped-def]
        """Return a result of the given inputs and mutual information in nats."""
        return InformationSensitivity(
            "y", tuple(names), tuple(values), 3, 500, "nats", "test"
        )

    def test_title_has_no_ratio_without_a_positive_runner_up(self) -> None:
        """One input, or a runner-up of zero information, gives no ratio."""
        single = plot_information_sensitivity(self.record(("a",), (0.5,)))
        self.assertEqual(
            single.axes[0].get_title(loc="left"),
            "Input a shares the most information with y: 0.50 nats",
        )
        zero = plot_information_sensitivity(self.record(("a", "b"), (0.4, 0.0)))
        self.assertEqual(
            zero.axes[0].get_title(loc="left"),
            "Input a shares the most information with y: 0.40 nats",
        )
        ratio = plot_information_sensitivity(self.record(("a", "b"), (0.4, 0.2)))
        self.assertTrue(
            ratio.axes[0].get_title(loc="left").endswith(", 2.0x the next input")
        )

    def test_hidden_first_order_effect_is_named_with_a_clean_zero(self) -> None:
        """An input with high information and a near-zero first-order index is named.

        Inputs ``a`` and ``b`` carry 0.8 and 0.5 nats; ``a`` has ``S = -0.001``,
        which prints as ``0.00`` (never ``-0.00``), ``b`` has ``S = 0.4``. A
        first-order index of 0.01 is shown as is.
        """

        def sobol(first_a: float) -> SimpleNamespace:
            """Return Sobol indices for ``a`` and ``b``."""
            return SimpleNamespace(
                input_names=("a", "b"),
                first_order=(
                    SimpleNamespace(estimate=first_a),
                    SimpleNamespace(estimate=0.4),
                ),
                total_effect=(
                    SimpleNamespace(estimate=0.9),
                    SimpleNamespace(estimate=0.5),
                ),
            )

        result = self.record(("a", "b"), (0.8, 0.5))
        near_zero = plot_information_sensitivity(result, sobol=sobol(-0.001))
        self.assertEqual(
            near_zero.axes[0].get_title(loc="left"),
            "Input a has first-order S = 0.00 yet shares 0.80 nats with y",
        )
        small = plot_information_sensitivity(result, sobol=sobol(0.01))
        self.assertIn("first-order S = 0.01", small.axes[0].get_title(loc="left"))
        visible = plot_information_sensitivity(result, sobol=sobol(0.3))
        self.assertTrue(
            visible.axes[0].get_title(loc="left").startswith("Input a shares the most")
        )

    def test_lollipop_rows_without_labels_have_no_annotations(self) -> None:
        """The helper draws a segment and a dot per value; labels are optional."""
        figure, axes = plt.subplots()
        _lollipop_rows(axes, [0.2, 0.7], "#336699", labels=False)
        self.assertEqual(texts(axes), [])
        self.assertEqual(len(axes.collections), 2)
        segments = axes.collections[0].get_segments()
        self.assertEqual(
            [[tuple(p) for p in s] for s in segments],
            [[(0.0, 0.0), (0.2, 0.0)], [(0.0, 1.0), (0.7, 1.0)]],
        )
        figure2, axes2 = plt.subplots()
        _lollipop_rows(axes2, [0.2, 0.7], "#336699")
        self.assertEqual(texts(axes2), ["0.20", "0.70"])


class DesignPathTests(unittest.TestCase):
    """``plot_design_path``: empty selection and a re-estimate with an error bar."""

    @classmethod
    def setUpClass(cls) -> None:
        """Choose two of four measurement times for a decay law."""
        from uncertis.inverse import NoiseModel

        model = ProbabilisticModel(
            JointInput.independent(
                RandomInput("A", Uniform(2.0, 8.0)),
                RandomInput("k", Uniform(0.05, 1.0)),
            ),
            lambda p: {"y": p["A"] * math.exp(-p["k"] * p["t"])},
            (QuantityOfInterest("y", "amplitude"),),
            fixed={"t": 0.0},
            name="decay",
        )
        cls.design = UQStudy(model, seed=7).design(
            tuple({"t": t} for t in (0.5, 2.0, 4.0, 8.0)),
            2,
            noise=(NoiseModel("y", standard_deviation=0.05),),
            method="laplace",
        )

    def tearDown(self) -> None:
        """Close the figures of a test."""
        plt.close("all")

    def test_empty_selection_is_refused(self) -> None:
        """A design that selected nothing cannot be drawn."""
        empty = dataclasses.replace(
            self.design,
            selection=dataclasses.replace(self.design.selection, selected=()),
        )
        with self.assertRaisesRegex(ValueError, "selected no conditions"):
            plot_design_path(empty)

    def test_standard_error_of_the_reestimate_is_drawn_as_a_whisker(self) -> None:
        """The whisker spans ``value +- 2 SE`` at ``x = steps + 0.3``."""
        estimate = self.design.estimate
        self.assertGreater(estimate.standard_error, 0.0)
        axes = plot_design_path(self.design)
        steps = len(self.design.selection.selected)
        whiskers = [
            [tuple(p) for p in seg]
            for c in axes.collections
            if type(c).__name__ == "LineCollection"
            for seg in c.get_segments()
        ]
        low = estimate.value - 2.0 * estimate.standard_error
        high = estimate.value + 2.0 * estimate.standard_error
        self.assertIn([(steps + 0.3, low), (steps + 0.3, high)], whiskers)
        self.assertIn("(2 SE)", " ".join(texts(axes)))

    def test_zero_standard_error_draws_no_whisker(self) -> None:
        """A re-estimate with zero standard error has no whisker."""
        flat = dataclasses.replace(
            self.design,
            estimate=dataclasses.replace(self.design.estimate, standard_error=0.0),
        )
        axes = plot_design_path(flat)
        steps = len(flat.selection.selected)
        for c in axes.collections:
            if type(c).__name__ == "LineCollection":
                for seg in c.get_segments():
                    self.assertNotEqual(seg[0][0], steps + 0.3)


class DesignPointPlotTests(unittest.TestCase):
    """``plot_design_points`` for one point, two inputs and a mixture estimate."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run FORM on the linear limit state ``a + b >= 3``."""
        two = ProbabilisticModel(
            JointInput.independent(
                RandomInput("a", Normal(0.0, 1.0)), RandomInput("b", Normal(0.0, 1.0))
            ),
            lambda p: {"g": p["a"] + p["b"]},
            (QuantityOfInterest("g", "g"),),
            name="sum",
        )
        cls.points = UQStudy(two, seed=3).design_points(
            "g", 3.0, failure="above", max_points=1, importance_samples=500
        )
        one = ProbabilisticModel(
            JointInput.independent(RandomInput("a", Normal(0.0, 1.0))),
            lambda p: {"g": p["a"]},
            (QuantityOfInterest("g", "g"),),
            name="single",
        )
        cls.single = UQStudy(one, seed=3).design_points(
            "g", 3.0, failure="above", max_points=1, importance_samples=0
        )

    def tearDown(self) -> None:
        """Close the figures of a test."""
        plt.close("all")

    def test_single_point_title_quotes_the_form_probability(self) -> None:
        """One design point at ``beta = 3 / sqrt(2)`` and ``Pf = 1 - Phi(beta)``.

        ``a + b`` is ``N(0, 2)``, so ``beta = 2.1213`` and ``Pf = 0.01695``.
        """
        beta = 3.0 / math.sqrt(2.0)
        pf = 1.0 - NormalDist().cdf(beta)
        axes = plot_design_points(self.points)
        self.assertEqual(
            axes.get_title(loc="left"),
            f"One design point at beta = {beta:.2f}: FORM gives Pf = {pf:.2e}",
        )

    def test_mixture_estimate_is_added_to_the_subtitle_and_two_inputs_name_no_plane(
        self,
    ) -> None:
        """The subtitle quotes the mixture result; two inputs name no plane."""
        axes = plot_design_points(self.points)
        subtitle = " ".join(texts(axes))
        mixture = self.points.mixture
        assert mixture is not None
        self.assertIn(
            f"mixture IS {mixture.probability:.2e} "
            f"(c.o.v. {mixture.coefficient_of_variation:.2f})",
            subtitle,
        )
        self.assertNotIn("plane of", subtitle)

    def test_one_input_cannot_be_drawn_in_a_plane(self) -> None:
        """A one-dimensional analysis raises ``ValueError``."""
        with self.assertRaisesRegex(ValueError, "at least two inputs"):
            plot_design_points(self.single)

    def test_free_angle_is_the_compass_point_farthest_from_the_marks(self) -> None:
        """With no mark the angle is 45 degrees; else the one farthest away.

        With one mark at 45 degrees the farthest of the eight compass angles is
        225 degrees, half a turn away.
        """
        self.assertAlmostEqual(_free_angle([]), math.radians(45.0), delta=1e-15)
        self.assertAlmostEqual(
            _free_angle([math.radians(45.0)]), math.radians(225.0), delta=1e-15
        )


class ActiveLearningPlotTests(unittest.TestCase):
    """``plot_active_learning`` titles for unconverged and cross-checked runs."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run a short AK-MCS on ``|a + b| > 3``."""
        model = ProbabilisticModel(
            JointInput.independent(
                RandomInput("a", Normal(0.0, 1.0)), RandomInput("b", Normal(0.0, 1.0))
            ),
            lambda p: {"d": abs(p["a"] + p["b"])},
            (QuantityOfInterest("d", "d"),),
            name="band",
        )
        cls.result = UQStudy(model, seed=3).active_reliability(
            "d", 3.0, failure="above", population=1500, target_cov=0.6
        )

    def tearDown(self) -> None:
        """Close the figures of a test."""
        plt.close("all")

    def title(self, result) -> str:  # type: ignore[no-untyped-def]
        """Return the left title of the top panel of the figure of ``result``."""
        return plot_active_learning(result).axes[0].get_title(loc="left")

    def test_history_of_one_record_is_refused(self) -> None:
        """Two records are the least that make a curve."""
        short = dataclasses.replace(self.result, history=self.result.history[:1])
        with self.assertRaisesRegex(ValueError, "at least two records"):
            plot_active_learning(short)

    def test_stopping_rule_not_met_is_stated(self) -> None:
        """An unconverged run says it stopped without meeting its stopping rule."""
        result = dataclasses.replace(self.result, converged=False)
        self.assertEqual(
            self.title(result),
            f"AK-MCS stopped at Pf = {result.probability:.2e} after "
            f"{result.evaluations} runs without meeting its stopping rule",
        )

    def test_monte_carlo_reference_is_compared_with_the_estimate(self) -> None:
        """A finite reference either agrees to 1e-12 or its value is quoted."""
        same = dataclasses.replace(
            self.result, reference_probability=self.result.probability
        )
        self.assertTrue(
            self.title(same).endswith("; Monte Carlo on the same points agrees")
        )
        other = dataclasses.replace(self.result, reference_probability=0.04)
        self.assertTrue(
            self.title(other).endswith(
                "; Monte Carlo on the same points gives 4.00e-02"
            )
        )

    def test_population_growth_is_counted_in_the_subtitle(self) -> None:
        """Each record with a larger population than its predecessor counts once."""
        history = list(self.result.history)
        grown = [
            dataclasses.replace(h, population=h.population + i)
            for i, h in enumerate(history)
        ]
        result = dataclasses.replace(self.result, history=tuple(grown))
        figure = plot_active_learning(result)
        self.assertTrue(
            any(
                f"population enlarged {len(grown) - 1}x" in t
                for t in texts(figure.axes[0])
            )
        )


class PosteriorPlotTests(unittest.TestCase):
    """``plot_posterior_marginals`` titles against the prior spread."""

    @classmethod
    def setUpClass(cls) -> None:
        """Calibrate ``k`` of a decay law with precise and with very noisy data."""
        cls.model = ProbabilisticModel(
            JointInput.independent(RandomInput("k", LogNormal(math.log(0.5), 0.5))),
            lambda p: {"y": 4.0 * math.exp(-p["k"] * p["x"])},
            (QuantityOfInterest("y", "y"),),
            fixed={"x": 0.0},
            name="decay",
        )
        data = tuple(
            Experiment(
                {"y": 4.0 * math.exp(-0.4 * x) + 0.02 * math.sin(2.5 * x)}, {"x": x}
            )
            for x in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
        )
        cls.posteriors = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for sd in (0.03, 5.0):
                cls.posteriors[sd] = UQStudy(cls.model, seed=2).calibrate(
                    data,
                    (NoiseModel("y", standard_deviation=sd),),
                    draws=150,
                    warmup=150,
                    chains=2,
                )

    def tearDown(self) -> None:
        """Close the figures of a test."""
        plt.close("all")

    @staticmethod
    def prior_sd() -> float:
        """Return the standard deviation of ``LogNormal(log 0.5, 0.5)``.

        ``mean = exp(mu + s^2/2)`` and ``sd = mean sqrt(exp(s^2) - 1)``.
        """
        mean = math.exp(math.log(0.5) + 0.125)
        return mean * math.sqrt(math.exp(0.25) - 1.0)

    def pooled_sd(self, sd: float) -> float:
        """Return the sample standard deviation of the pooled draws of ``k``."""
        posterior = self.posteriors[sd]
        column = posterior.mcmc.index("k")
        values = [row[column] for row in posterior.mcmc.pooled()]
        mean = math.fsum(values) / len(values)
        return math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))

    def test_weak_data_barely_narrow_the_prior(self) -> None:
        """With noise sd 5 the posterior spread is at least 80 per cent of the prior's.

        The percentage in the title is the sample sd of the pooled draws over the
        closed-form log-normal prior sd.
        """
        ratio = self.pooled_sd(5.0) / self.prior_sd()
        self.assertGreaterEqual(ratio, 0.8)
        figure = plot_posterior_marginals(self.posteriors[5.0], prior=self.model.inputs)
        self.assertEqual(
            figure.axes[0].get_title(loc="left"),
            f"The data barely inform k: its posterior spread is {ratio:.0%} "
            "of the prior",
        )

    def test_informative_data_narrow_the_prior(self) -> None:
        """With noise sd 0.03 the title quotes the narrowed spread."""
        ratio = self.pooled_sd(0.03) / self.prior_sd()
        self.assertLess(ratio, 0.8)
        title = (
            plot_posterior_marginals(self.posteriors[0.03], prior=self.model.inputs)
            .axes[0]
            .get_title(loc="left")
        )
        self.assertTrue(
            title.startswith(f"The data narrow k to {ratio:.0%} of its prior spread")
        )

    def test_prior_without_a_finite_spread_gives_the_plain_title(self) -> None:
        """A Cauchy prior has no standard deviation, so no ratio is formed."""
        prior = JointInput.independent(RandomInput("k", Cauchy(0.5, 0.1)))
        self.assertTrue(math.isnan(prior.standard_deviations()[0]))
        figure = plot_posterior_marginals(self.posteriors[0.03], prior=prior)
        self.assertTrue(
            figure.axes[0]
            .get_title(loc="left")
            .startswith("The posterior mean of k is")
        )
        self.assertIn("grey line: prior density", " ".join(texts(figure.axes[0])))

    def test_prior_that_lacks_a_parameter_is_refused(self) -> None:
        """A prior over other names cannot supply the density of ``k``."""
        prior = JointInput.independent(RandomInput("zeta", Normal(0.0, 1.0)))
        with self.assertRaisesRegex(ValueError, "the prior lacks parameters"):
            plot_posterior_marginals(self.posteriors[0.03], prior=prior)


if __name__ == "__main__":
    unittest.main()
