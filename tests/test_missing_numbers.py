"""The older packages must not answer when a number is missing.

Before ADR-0673 most of the calls below gave an ordinary answer for a number that is
missing or infinite: a loop ended early, a limit was not applied, a group was split, a
seed was not reproducible. Every call is made once with good numbers. Then one number
after the other is replaced, and the call must refuse. Labels and budgets are numbers
here as well.

A call belongs in this table if NaN could slip through a comparison, a set or an unused
option. ``tools/missing_number_screen.py`` finds such calls in the whole test suite.

References:
    [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable
from typing import Any

from test_wrong_numbers import Trial, Trials, places, replaced

from uncertis import core, inverse, measurement, methodlab, numerics, uq, workflow
from uncertis.core._checks import (
    finite_entries,
    integer_seed,
    known_labels,
    known_number,
    open_level,
    seeded_generator,
)
from uncertis.core.random_streams import RandomStream, check_seed
from uncertis.dynamics import (
    control,
    find_equilibrium,
    find_symmetric_orbit,
    fold_coefficient,
    trace_curve,
)
from uncertis.engineering import reliability, risk
from uncertis.measurement import design
from uncertis.numerics import (
    derivative,
    gradient,
    hessian,
    hessian_vector_product,
    jacobian,
    jacobian_vector_product,
    linalg,
    optimize,
    reverse_gradient,
    reverse_hessian,
    reverse_jacobian,
    tensor,
    topology,
    uniform_gauss_rule,
    value_and_gradient,
    vector_jacobian_product,
)
from uncertis.numerics.optimize.constrained.filter_line_search import (
    FeasibilityFilter,
    FilterOptions,
)
from uncertis.numerics.optimize.polynomial import Polynomial
from uncertis.stats import (
    causal,
    descriptive,
    distributions,
    generative,
    inference,
    probability,
    timeseries,
)
from uncertis.uq import monte_carlo, sensitivity, surrogates
from uncertis.uq.sampling import sobol

GROUPS = [1, 1, 2, 2, 3, 3]
EFFECTS = [0.3, 0.1, 0.5, 0.7, 0.2, 0.4]
SPREADS = [0.1, 0.2, 0.1, 0.2, 0.1, 0.2]
EVEN = [[1.0, 0.3], [0.3, 1.0]]
CLOCK = [0.0, 1.0, 2.0, 3.0, 4.0]
NOISE = [[0.01 if i == j else 0.0 for j in range(5)] for i in range(5)]
LIMITS = risk.VectorSpec((-1.0, -1.0), (1.0, 1.0), 5.0, 1.0, 0.01)
PLAN = design.NormalSequentialPlan(0.0, 1.0, 1.0, 0.05, 0.05, 2.9, -2.9)
CODES = [[0, 0, 1], [3, 2, 3]]
CLAYTON = uq.modeling.PairCopula(uq.modeling.ClaytonCopula(2.0))
LINE = design.MeasurementAwareDesignProblem(
    ((0.0,), (1.0,), (2.0,)), lambda x: (1.0, x[0])
)
COIN = probability.FiniteRandomVariable(
    probability.FiniteProbabilityMeasure.uniform(
        probability.FiniteSampleSpace(("a", "b"))
    ),
    {"a": 1.0, "b": 2.0},
)
SPHERE = optimize.NonlinearProblem(2, lambda x: x[0] ** 2, lambda x: (2.0 * x[0], 0.0))


def _agree(labels: list[Any]) -> Any:
    """Return the agreement of two raters."""
    return measurement.gwet_ac1(labels, [1, 2, 1, 1, 2, 2])


def _gauge(parts: list[Any], operators: list[Any]) -> Any:
    """Return a gauge study with three parts and two operators."""
    values = [1.0, 1.1, 2.0, 2.2, 2.9, 3.1, 1.2, 0.9, 2.1, 1.9, 3.0, 3.2]
    return measurement.unbalanced_gauge_study(parts, operators, values)


#: Labels of groups, parts, raters, categories and outcomes.
LABELS: Trials = {
    "gwet_ac1": Trial(_agree, ([1, 2, 1, 2, 2, 1],)),
    "krippendorff_alpha": Trial(
        measurement.krippendorff_alpha, ([[1, 2, 3, 1], [1, 2, 3, 2]],)
    ),
    "group_effect_covariance": Trial(
        lambda g: measurement.group_effect_covariance(g, 0.5, 0.1, SPREADS), (GROUPS,)
    ),
    "correlated_consensus": Trial(
        lambda g: measurement.correlated_consensus(EFFECTS, SPREADS, groups=g, rho=0.5),
        (GROUPS,),
    ),
    "fit_group_correlation_consensus": Trial(
        lambda g: measurement.fit_group_correlation_consensus(EFFECTS, SPREADS, g),
        (GROUPS,),
    ),
    "three_level_fit": Trial(
        lambda g: measurement.three_level_fit(EFFECTS, SPREADS, g), (GROUPS,)
    ),
    "unbalanced_gauge_study": Trial(
        _gauge, ([1, 1, 2, 2, 3, 3] * 2, [1] * 6 + [2] * 6)
    ),
    "leakage_permutation_test": Trial(
        lambda g, t: measurement.leakage_permutation_test([2.0, 1.0, 3.0, 5.0], g, t),
        ([0, 1, 2, 3], [0, 1]),
    ),
    "fit_multinomial_logit": Trial(
        lambda y: inference.fit_multinomial_logit([[1.0, k] for k in range(8)], y),
        ([0, 1, 0, 2, 1, 2, 0, 1],),
    ),
    "fit_ordinal_logistic": Trial(
        lambda y: inference.fit_ordinal_logistic([[float(k)] for k in range(8)], y),
        ([0, 1, 0, 2, 1, 2, 0, 1],),
    ),
    "factorial_design": Trial(
        lambda f: inference.factorial_design({"material": f}), ([1, 1, 2, 2],)
    ),
    "DiscreteCausalModel": Trial(
        lambda d: causal.DiscreteCausalModel(
            {"a": d}, {"a": ()}, {"a": {(): (0.25, 0.75)}}
        ),
        ([0, 1],),
    ),
    "FiniteRandomVariable.pmf": Trial(COIN.pmf, (1.0,)),
}

#: Data whose missing entry was passed over.
DATA: Trials = {
    "cusum_peak": Trial(measurement.cusum_peak, ([2.0, 1.0, -0.5], 0.5)),
    "normal_sequential_decide": Trial(
        lambda x: design.normal_sequential_decide(PLAN, x), ([0.4, 0.6, 0.5],)
    ),
    "interpolate_with_covariance": Trial(
        lambda gap: measurement.interpolate_with_covariance(
            CLOCK, CLOCK, NOISE, [0.5], max_gap=gap
        ),
        (2.0,),
    ),
    "fit_clock_model": Trial(
        lambda c: measurement.fit_clock_model(
            CLOCK, [0.0, 1.1, 2.0, 3.1, 4.2], covariance=c
        ),
        (NOISE,),
    ),
    "effect_column": Trial(
        lambda rows: design.effect_column(rows, "A", "AB"), ([[-1.0, 1.0], [1.0, 1.0]],)
    ),
    "thin_chain": Trial(
        lambda c: measurement.thin_chain(c, 2, 2), ([[0.0], [1.0], [2.0], [3.0]],)
    ),
    "FirstOrderSensor.run": Trial(
        measurement.FirstOrderSensor(1.0, 0.1).run, ([1.0, 2.0, 3.0],)
    ),
    "ExposureOperator.apply": Trial(
        measurement.ExposureOperator(4, (0.5, 0.5), 2).apply, ([1.0, 2.0, 3.0, 4.0],)
    ),
    "probability_bounds": Trial(
        reliability.probability_bounds, ([-1.0, -0.1, 0.1, 1.0], [0.01] * 4)
    ),
    "select_learning_point": Trial(
        lambda m, v: reliability.select_learning_point("U", m, v),
        ([3.0, 0.1, 0.1, 2.0], [1.0, 1.0, 1.0, 0.5]),
    ),
    "score_function_estimator": Trial(
        lambda s: reliability.score_function_estimator([True, False, True], s),
        ([[2.0], [9.0], [4.0]],),
    ),
    "items_posterior": Trial(
        risk.items_posterior, ([1.0, 1.0], EVEN, EVEN, [1.2, 0.7])
    ),
    "normal_box_probability": Trial(
        lambda c: risk.normal_box_probability([0.0, 0.0], c, [-1.0, -1.0], [1.0, 1.5]),
        (EVEN,),
    ),
    "vector_best_retest": Trial(
        lambda s: risk.vector_best_retest([0.9, 0.2], [0.3, 0.3], s, LIMITS),
        ([0.2, 0.2],),
    ),
    "kernel_resolution": Trial(
        lambda k: inverse.kernel_resolution(k, 0.1, rows=[1]),
        ([[1.0, 0.2, 0.0], [0.2, 1.0, 0.2], [0.0, 0.2, 1.0]],),
    ),
    "pit_values": Trial(
        lambda r: inference.pit_values([1.5, 1.0], r),
        ([[0.0, 1.0], [1.0, 1.0], [2.0, 3.0]],),
    ),
    "polynomial_roots_on_unit": Trial(
        numerics.polynomial_roots_on_unit, ([-0.5, 1.0, 0.2],)
    ),
    "phi_action": Trial(
        lambda v: numerics.spectral.phi_action([[-1.0]], v), ([[0.0], [0.0]],)
    ),
    "nlp_kkt_residual": Trial(
        lambda lower, upper: optimize.nlp_kkt_residual(
            SPHERE, [0.0, 0.0], lower_multipliers=lower, upper_multipliers=upper
        ),
        ([0.0, 0.0], [0.0, 0.0]),
    ),
    "stein_polynomial_controls": Trial(
        lambda x, s: monte_carlo.stein_polynomial_controls(x, s, degree=1),
        ([1.0, 2.0], [3.0, 4.0]),
    ),
    "ExperimentCampaign": Trial(
        lambda t: workflow.ExperimentCampaign("d", objective={"target_u": t}, seed=1),
        (0.1,),
    ),
    "code_log_likelihood": Trial(
        lambda c, m: measurement.code_log_likelihood([1.0, 3.0], c, 1.0, 0.2, 0.01, m),
        (CODES, [0.3, 2.7]),
    ),
    "rounded_aging_log_likelihood": Trial(
        lambda start, rate: measurement.rounded_aging_log_likelihood(
            CLOCK[:3], [1.0] * 3, [1, 1, 2], 1.0, start, rate, 0.5
        ),
        (1.0, 0.3),
    ),
    "long_run_mean_uncertainty": Trial(
        lambda ar, ma, sd: measurement.long_run_mean_uncertainty(ar, ma, sd, 10),
        ([0.5], [0.1], 1.0),
    ),
    "deming_slope": Trial(
        lambda x, z, xz: measurement.deming_slope(x, z, xz, 1.0), (2.0, 2.1, 1.9)
    ),
    "normal_scores": Trial(reliability.normal_scores, ([1.0], [0.0], [2.0])),
    "failure_indicator_sobol": Trial(
        lambda s: reliability.failure_indicator_sobol(
            s, [True, False] * 10, bins=2, n_bootstrap=5, seed=1
        ),
        ([[float(k % 7), float(k % 3)] for k in range(20)],),
    ),
    "equicorrelated_all_conform_probability": Trial(
        lambda m, s: risk.equicorrelated_all_conform_probability(m, s, 0.3, upper=1.0),
        ([0.0, 0.1], [1.0, 1.0]),
    ),
    "poisson_zero_rao_blackwell": Trial(
        inference.poisson_zero_rao_blackwell, ([1.0, 0.0, 2.0],)
    ),
    "PairCopula.h_given_first": Trial(CLAYTON.h_given_first, (0.3, 0.6)),
    "PairCopula.h_inverse_given_second": Trial(
        CLAYTON.h_inverse_given_second, (0.3, 0.6)
    ),
    "quantics_laplacian": Trial(lambda h: tensor.quantics_laplacian(3, h), (0.1,)),
    "FeasibilityFilter.augment": Trial(
        lambda t, p: FeasibilityFilter(FilterOptions(), 1.0).augment(t, p), (0.5, 2.0)
    ),
    "fold_coefficient": Trial(
        lambda x, p: fold_coefficient(lambda s, r: [r - s[0] * s[0]], [x], p),
        (0.0, 0.0),
    ),
}

#: Budgets, orders and indexes, and options that another option switches off.
COUNTS: Trials = {
    "check_resolution": Trial(
        lambda n: design.check_resolution([(0, 1), (2, 3)], n, [(0, 1)]), (4,)
    ),
    "code_log_bin_mass": Trial(
        lambda k: design.code_log_bin_mass(3, 0.0, 1.0, 2.0, code_max=k), (3,)
    ),
    "all_conform_probability": Trial(
        lambda n: risk.all_conform_probability(
            risk.GaussianItems((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0))),
            upper=1.0,
            samples=n,
        ),
        (200,),
    ),
    "implicit_propagation": Trial(
        lambda n: uq.implicit_propagation(
            lambda y, x: [y[0] - x[0]], [0.0], [1.0], [[0.1]], max_iterations=n
        ),
        (20,),
    ),
    "inject_fault": Trial(
        lambda n: surrogates.inject_fault(
            [0.0] * 6, "spike", onset=2, size=3.0, scale=1.0, duration=n, seed=1
        ),
        (1,),
    ),
    "box_constraint_rows": Trial(
        lambda n: optimize.box_constraint_rows(None, None, n), (3,)
    ),
    "Polynomial.variable": Trial(lambda k: Polynomial.variable(3, k), (1,)),
    "train_decomposition": Trial(
        lambda r: tensor.train_decomposition([[1.0, 2.0], [3.0, 4.0]], max_rank=r), (2,)
    ),
    "bottleneck_distance": Trial(
        lambda k: topology.bottleneck_distance(
            topology.point_persistence([[0.0], [1.0]]),
            topology.point_persistence([[0.0], [2.0]]),
            k,
        ),
        (0,),
    ),
    "gaussian_moments_of_map": Trial(
        lambda n: numerics.gaussian_moments_of_map(
            numerics.taylor_expand(lambda x: [x[0] * x[0]], [0.0], 2),
            [[1.0]],
            max_moments=n,
        ),
        (50,),
    ),
}

COUNTS |= {
    "next_measurement_choice": Trial(
        lambda k: design.next_measurement_choice(LINE, EVEN, excluded=k), ([1],)
    ),
    "kruskal_wallis_test": Trial(
        lambda n: inference.kruskal_wallis_test([1.0, 2.0], [3.0, 4.0], max_exact=n),
        (100,),
    ),
    "asymptotic_overfit_probability": Trial(
        lambda n: measurement.asymptotic_overfit_probability("aic", 1, n), (50,)
    ),
    "least_squares": Trial(
        lambda n: optimize.least_squares(
            lambda x: [x[0] - 1.0], [0.0], max_iterations=n
        ),
        (50,),
    ),
    "integrate": Trial(
        lambda n: numerics.integrate(lambda x: x, 0.0, 1.0, limit=n), (50,)
    ),
    "minimize_nelder_mead": Trial(
        lambda n: optimize.minimize_nelder_mead(
            lambda x: x[0] ** 2, [1.0], max_evaluations=n
        ),
        (50,),
    ),
}

#: Tolerances and other positive numbers that only decide when a loop ends.
LIMITS_OF_LOOPS: Trials = {
    "cholesky_semidefinite": Trial(
        lambda t: linalg.cholesky_semidefinite(((1.0, 0.0), (0.0, 1.0)), tolerance=t),
        (1e-12,),
    ),
    "canonical_decomposition": Trial(
        lambda t: tensor.canonical_decomposition(
            [[1.0, 2.0], [2.0, 4.0]], 1, tolerance=t
        ),
        (1e-10,),
    ),
    "ScaleMixture order": Trial(
        lambda q: uq.ScalePrior("half-normal").log_density(q), (1.0,)
    ),
    "brent_root": Trial(
        lambda t: optimize.brent_root(lambda x: x - 0.3, 0.0, 1.0, tolerance=t),
        (1e-9,),
    ),
    "is_admissible": Trial(
        lambda t: core.is_admissible("ratio", [1.0, 2.0], [2.0, 4.0], rtol=t), (1e-12,)
    ),
    "find_equilibrium": Trial(
        lambda t: find_equilibrium(lambda x, p: [x[0] - p], [0.0], 1.0, tolerance=t),
        (1e-12,),
    ),
    "polynomial_roots": Trial(
        lambda t: timeseries.polynomial_roots([-2.0, 1.0, 1.0], tolerance=t), (1e-14,)
    ),
    "huber_location": Trial(
        lambda t: measurement.huber_location([1.0, 1.1, 0.9, 5.0], tolerance=t),
        (1e-12,),
    ),
    "random_walk_riccati": Trial(
        lambda t: measurement.random_walk_riccati(0.04, 1.0, tolerance=t), (1e-12,)
    ),
    "flag_repeated_inputs": Trial(
        lambda t: uq.flag_repeated_inputs([1.0, 1.0], [0.1, 0.1], relative_tolerance=t),
        (1e-12,),
    ),
    "symmetrize": Trial(
        lambda t: linalg.symmetrize([[1.0, 0.5], [0.4, 1.0]], relative_tolerance=t),
        (0.2,),
    ),
    "DenseCovariance": Trial(
        lambda t: linalg.DenseCovariance(
            [[1.0, 0.5], [0.4, 1.0]], symmetry_tolerance=t
        ),
        (0.2,),
    ),
    "symmetric_eigen": Trial(
        lambda t: linalg.symmetric_eigen(((2.0, 1.0), (1.0, 2.0)), tolerance=t),
        (1e-12,),
    ),
    "performance_measures": Trial(
        lambda pairs: methodlab.performance_measures(
            [1.0, 2.0, 3.0], 2.0, intervals=pairs
        ),
        ([(0.0, 2.0), (1.0, 3.0), (2.0, 4.0)],),
    ),
}

#: Points, times and thresholds. An infinite one has a meaning, a missing one has not.
POINTS: Trials = {
    "Interval.contains": Trial(uq.Interval(0.0, 1.0).contains, (0.5,)),
    "PBox.cdf_bounds": Trial(uq.PBox((0.0, 1.0), (0.5, 2.0)).cdf_bounds, (0.7,)),
    "LocationPrior.log_density": Trial(uq.LocationPrior().log_density, (0.0,)),
    "ConvexPolygon.contains": Trial(
        risk.ConvexPolygon(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))).contains, (0.2, 0.2)
    ),
    "Ellipse.contains": Trial(risk.Ellipse((0.0, 0.0), 2.0, 1.0).contains, (0.1, 0.1)),
    "stopping_satisfied": Trial(
        lambda v: reliability.stopping_satisfied("U", v), (2.5,)
    ),
    "PiecewiseLinearCdf": Trial(uq.PiecewiseLinearCdf([(0.0, 1.0, 1.0)]).cdf, (0.5,)),
    "code_log_likelihood": Trial(
        lambda offset, slope: measurement.code_log_likelihood(
            [1.0, 3.0], CODES, 1.0, offset, slope, [0.3, 2.7]
        ),
        (0.2, 0.01),
    ),
}


class MissingNumberTests(unittest.TestCase):
    """One number of a call is NaN or infinite."""

    def refuse(self, trials: Trials, *wrong: float) -> None:
        """Make every call once, then with one number after the other replaced."""
        for name, trial in trials.items():
            trial.call(*trial.numbers)
            found = list(places(trial.numbers))
            if len(found) > 6:
                found = [found[0], *random.Random(3).sample(found[1:-1], 4), found[-1]]
            for place in found:
                for number in wrong:
                    with (
                        self.subTest(name, place=place, number=number),
                        self.assertRaises((ValueError, TypeError)),
                    ):
                        trial.call(*replaced(trial.numbers, place, number))

    def test_labels(self) -> None:
        """A missing label opened a group of its own."""
        self.refuse(LABELS, math.nan)

    def test_data(self) -> None:
        """A missing reading, variance or covariance was passed over."""
        self.refuse(DATA, math.nan)
        finite = {k: v for k, v in DATA.items() if k != "interpolate_with_covariance"}
        self.refuse(finite, math.inf)

    def test_counts(self) -> None:
        """A budget or an index must be an integer, also if it is not used."""
        self.refuse(COUNTS, math.nan, math.inf, 1.5)

    def test_limits_of_loops(self) -> None:
        """A tolerance that is no number is never met, or always.

        ``DenseCovariance`` then took an unsymmetric matrix, and
        ``flag_repeated_inputs`` found no input that occurs twice.
        """
        self.refuse(LIMITS_OF_LOOPS, math.nan)

    def test_points(self) -> None:
        """A distribution function gave 0 or 1, and a region "outside"."""
        self.refuse(POINTS, math.nan)
        for name, trial in POINTS.items():
            with self.subTest(name):
                trial.call(*[math.inf] * len(trial.numbers))

    def test_state_that_a_symmetry_sets_to_zero(self) -> None:
        """The components that the reflection fixes are checked as well."""
        with self.assertRaisesRegex(ValueError, "state"):
            find_symmetric_orbit(
                None,  # type: ignore[arg-type]
                [0.8, math.nan],
                1.0,
                [1, -1],
                fixed=0,
            )


class GivenFunctionTests(unittest.TestCase):
    """A function of the caller returns NaN."""

    def test_simulated_laws(self) -> None:
        """A sample that is missing gave the probability and the distance zero."""

        def sampler(rng: random.Random) -> float:
            """Return a number that is missing now and then."""
            return math.nan if rng.random() < 0.01 else rng.random()

        with self.assertRaisesRegex(ValueError, "sum of samples"):
            monte_carlo.simulate_weak_law(
                sampler, 0.5, 0.1, [50], replications=20, seed=1
            )
        with self.assertRaisesRegex(ValueError, "sum of samples"):
            monte_carlo.simulate_clt_distance(
                sampler, 0.5, 0.3, 50, replications=20, seed=1
            )

    def test_failure_probability(self) -> None:
        """A limit state without a value was counted as safe."""
        with self.assertRaisesRegex(ValueError, "limit_state"):
            reliability.score_function_monte_carlo(
                lambda x: math.nan if x[0] > 1.0 else 1.0,
                [0.0],
                [1.0],
                samples=200,
                seed=1,
            )

    def test_monotone_functions(self) -> None:
        """A missing value was no violation of the order."""
        with self.assertRaisesRegex(ValueError, "f must be finite"):
            uq.monotonicity_violations(lambda x: math.nan, [(0.0, 1.0)], [1])
        box = uq.PBox((0.0, 1.0), (0.5, 2.0))
        with self.assertRaisesRegex(ValueError, "func must be finite"):
            uq.dependency_bounds(box, box, [1.0], lambda a, b: math.nan)

    def test_statistics_with_a_missing_value(self) -> None:
        """A statistic without a value was called complete."""
        family = [{0: p, 1: 1.0 - p} for p in (0.2, 0.5, 0.7)]
        self.assertTrue(probability.is_complete_statistic(family, lambda x: x))
        with self.assertRaisesRegex(ValueError, "NaN"):
            probability.is_complete_statistic(family, lambda x: math.nan)
        with self.assertRaisesRegex(ValueError, "log_likelihood"):
            inference.check_sufficiency(
                lambda t, s: math.nan if t > 1.0 else -t, sum, [1.0], [1.0], [0.5, 1.5]
            )

    def test_functions_along_a_curve(self) -> None:
        """A missing value of a test function was no change of sign."""

        def circle(u: Any) -> Any:
            """Return the equation of the unit circle and its Jacobian."""
            return [u[0] ** 2 + u[1] ** 2 - 1.0], [[2.0 * u[0], 2.0 * u[1]]]

        with self.assertRaisesRegex(ValueError, "top must be finite"):
            trace_curve(
                circle,
                [1.0, 0.0],
                direction=[0.0, 1.0],
                tests={"top": lambda p: math.nan if p.point[0] < 0.5 else 1.0},
            )

    def test_feedback_without_rates(self) -> None:
        """A missing rate was a step that is never taken."""
        good: dict[str, Any] = {
            "drift": lambda x, u: [u[0]],
            "running_cost": lambda x, u: x[0] ** 2 + u[0] ** 2,
            "controls": [[-1.0], [0.0], [1.0]],
            "axes": [(-1.0, 1.0, 11)],
            "discount": 1.0,
        }
        control.solve_hjb(**good)
        wrong: dict[str, Any] = {
            "drift": lambda x, u: [math.nan],
            "running_cost": lambda x, u: math.nan,
            "controls": [[-1.0], [math.nan]],
        }
        for name, value in wrong.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, name):
                control.solve_hjb(**{**good, name: value})
        with self.assertRaisesRegex(ValueError, "noise"):
            control.solve_hjb(**good, noise=lambda x: [math.nan])

    def test_simplex_without_a_value(self) -> None:
        """The simplex method stops when no vertex has a value, and says so."""
        found = optimize.minimize_nelder_mead(lambda x: math.nan, [1.0, 2.0, 3.0])
        self.assertFalse(found.converged)
        self.assertIn("finite value", found.message)
        self.assertLess(found.evaluations, 500)
        found = optimize.minimize_nelder_mead(
            lambda x: (x[0] - 3.0) ** 2 if x[0] > 1.05 else math.nan, [1.0]
        )
        self.assertTrue(found.converged)
        self.assertAlmostEqual(found.x[0], 3.0, places=4)
        # A function that fails after a few calls leaves vertices without a value.
        used: list[float] = []

        def failing(x: Any) -> float:
            """Return a sum of squares twice, then nothing."""
            used.append(x[0])
            return math.fsum(v * v for v in x) if len(used) <= 2 else math.nan

        found = optimize.minimize_nelder_mead(failing, [1.0, 2.0, 3.0])
        self.assertFalse(found.converged)
        self.assertEqual((found.x, found.value), ((1.0, 2.0, 3.0), 14.0))
        self.assertLess(found.evaluations, 1000)

    def test_langevin_steps(self) -> None:
        """A density without a value is not a point outside of the support."""

        def law(x: Any, value: float, slope: float) -> tuple[float, tuple[float, ...]]:
            """Return a normal law that is replaced above one half."""
            return (value, (slope,)) if x[0] > 0.5 else (-0.5 * x[0] ** 2, (-x[0],))

        def generated(value: float, slope: float) -> None:
            """Draw with the function of the generative models."""
            generative.sample_langevin(
                lambda x: 0.0,
                [0.0],
                n_samples=200,
                step_size=0.5,
                value_and_gradient=lambda x: law(x, value, slope),
            )

        def sampled(value: float, slope: float) -> None:
            """Draw with the function of the Markov chains."""
            inference.metropolis_adjusted_langevin(
                lambda x: law(x, value, slope)[0],
                [0.0],
                step_size=0.5,
                draws=200,
                gradient=lambda x: law(x, value, slope)[1],
                seed=1,
                check_convergence=False,
            )

        for run in (generated, sampled):
            run(-math.inf, math.nan)  # a point outside of the support has no gradient
            for value, slope in ((math.nan, 0.0), (0.0, math.nan)):
                with (
                    self.subTest(run.__name__, value=value),
                    self.assertRaisesRegex(ValueError, "density or its gradient"),
                ):
                    run(value, slope)

    def test_calibration_of_a_sampler(self) -> None:
        """Ranks of missing draws were zero, as if all draws lay on one side."""
        good: dict[str, Any] = {
            "prior_draw": lambda rng: rng.gauss(0.0, 1.0),
            "simulate": lambda theta, rng: theta + rng.gauss(0.0, 1.0),
            "posterior_draws": lambda y, rng, n: [
                rng.gauss(y / 2, 0.7) for _ in range(n)
            ],
        }
        measurement.simulation_based_calibration(
            **good, replications=20, draws=9, bins=5, seed=1
        )
        wrong: dict[str, Any] = {
            "prior_draw": lambda rng: math.nan,
            "posterior_draws": lambda y, rng, n: [math.nan] * n,
        }
        for name, value in wrong.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "NaN"):
                measurement.simulation_based_calibration(
                    **{**good, name: value}, replications=20, draws=9, bins=5, seed=1
                )

    def test_claims_about_procedures(self) -> None:
        """An interval or an estimate without a value supported a claim."""
        with self.assertRaisesRegex(ValueError, "NaN"):
            methodlab.check_coverage(
                "empty",
                lambda s: (math.nan, 1.0),
                0.5,
                nominal=0.9,
                replicates=9,
                seed=1,
            )
        found = methodlab.check_invariance(
            "none",
            lambda case: math.nan,
            lambda stream: 1.0,
            lambda case: case,
            lambda value: value,
            cases=5,
            seed=1,
        )
        self.assertEqual((found.violations, found.largest_discrepancy), (5, math.inf))
        for k in range(4):
            numbers: list[Any] = [0.1, 0.3, 0.2, 0.05]
            numbers[k] = math.nan
            with self.subTest(k), self.assertRaisesRegex(ValueError, "NaN"):
                methodlab.interval_verdict(*numbers)


class DerivativeTests(unittest.TestCase):
    """The derivatives of a value that is not finite are not zero."""

    @staticmethod
    def _found(value: float) -> dict[str, float]:
        """Return one derivative of a constant from every function."""

        def f(x: Any) -> float:
            """Return the constant."""
            return value

        def many(x: Any) -> list[float]:
            """Return the constant as a vector."""
            return [value]

        x = [1.0, 2.0]
        return {
            "derivative": derivative(f, 1.0),
            "gradient": gradient(f, x)[1],
            "jacobian": jacobian(many, x)[0][1],
            "hessian": hessian(f, x)[0][1],
            "reverse_gradient": reverse_gradient(f, x)[0],
            "reverse_jacobian": reverse_jacobian(many, x)[0][0],
            "reverse_hessian": reverse_hessian(f, x)[1][1],
            "hessian_vector_product": hessian_vector_product(f, x, x)[0],
            "vector_jacobian_product": vector_jacobian_product(many, x, [1.0])[0],
            "jacobian_vector_product": jacobian_vector_product(many, x, x).product[0],
        }

    def test_a_failed_function_has_no_stationary_point(self) -> None:
        """Functions that drop the value returned zeros."""
        for value in (math.nan, math.inf):
            for name, found in self._found(value).items():
                with self.subTest(name, value=value):
                    self.assertTrue(math.isnan(found))
        self.assertEqual(set(self._found(3.0).values()), {0.0})

    def test_a_part_that_does_not_depend_on_the_inputs(self) -> None:
        """The sum of a term with inputs and a missing one has no derivative."""
        for mode in (gradient, reverse_gradient):
            self.assertTrue(math.isnan(mode(lambda x: x[0] * 0.0 + math.nan, [1.0])[0]))

    def test_constants_still_have_the_derivative_zero(self) -> None:
        """Only a value that is not finite is changed."""
        self.assertEqual(derivative(lambda x: 3.0, 1.0), 0.0)
        self.assertEqual(value_and_gradient(lambda x: 3.0, [1.0]), (3.0, (0.0,)))
        self.assertEqual(reverse_hessian(lambda x: 3.0, [1.0]), ((0.0,),))

    def test_an_output_without_weight_does_not_matter(self) -> None:
        """A row of a Jacobian can be asked for although another output failed."""
        found = vector_jacobian_product(
            lambda x: [2.0 * x[0], math.nan], [1.0], [1.0, 0.0]
        )
        self.assertEqual(found, (2.0,))


class SeedTests(unittest.TestCase):
    """A seed that is no integer gave other numbers in every run."""

    CALLS: tuple[tuple[str, Callable[[Any], Any]], ...] = (
        (
            "median_of_means",
            lambda s: descriptive.median_of_means(list(range(40)), 4, seed=s),
        ),
        ("random_latin_square", lambda s: design.random_latin_square(4, seed=s)),
        (
            "joint_coverage",
            lambda s: measurement.joint_coverage(EVEN, 2.0, draws=100, seed=s),
        ),
        ("sobol", lambda s: sobol(4, 2, seed=s)),
        (
            "abc_tolerance_study",  # searched 2**62 integers for a number that is none
            lambda s: inverse.abc_tolerance_study(seeds=[s], draws=10),
        ),
        ("sample_ids", lambda s: optimize.sample_ids(4, s, 0, 0, 0)),
        (
            "complete_train",
            lambda s: tensor.complete_train(
                [(0, 0), (1, 1)], [1.0, 1.0], (2, 2), (1,), seed=s
            ),
        ),
        ("Geometric.sample", lambda s: distributions.Geometric(1.0).sample(3, seed=s)),
        ("EnergyModel", lambda s: generative.EnergyModel(2).initial_parameters(s)),
        (
            "localized_ensemble_kalman_update",
            lambda s: inverse.localized_ensemble_kalman_update(
                [[1.0], [2.0]],
                [[1.0], [2.0]],
                [1.5],
                linalg.DiagonalCovariance([1.0]),
                seed=s,
            ),
        ),
    )

    def test_seeds_are_integers(self) -> None:
        """NaN, other floats and texts are refused."""
        for name, call in self.CALLS:
            for seed in (math.nan, 1.5, "a"):
                with self.subTest(name, seed=seed), self.assertRaises(TypeError):
                    call(seed)

    def test_the_streams_of_integers_are_the_old_ones(self) -> None:
        """The shared function returns the generator of the standard library."""
        for seed in (0, 7, -3, 2**70):
            self.assertEqual(
                seeded_generator(seed).random(), random.Random(seed).random()
            )
        self.assertNotEqual(
            seeded_generator(None).random(), seeded_generator(None).random()
        )
        with self.assertRaises(TypeError):
            seeded_generator(True)


class SharedCheckTests(unittest.TestCase):
    """The helpers of :mod:`uncertis.core._checks` that this step added."""

    def test_labels(self) -> None:
        """Parts of a tuple count; texts, ``None`` and mixed kinds are labels."""
        known_labels(None, "groups")
        known_labels(["a", 1, None, (1, "b"), 2.5], "groups")
        for wrong in ([1, math.nan], [("a", math.nan)], {math.nan}):
            with self.assertRaisesRegex(ValueError, "groups must not hold NaN"):
                known_labels(wrong, "groups")

    def test_numbers_that_may_be_infinite(self) -> None:
        """Infinite numbers pass; NaN, flags and texts do not."""
        self.assertEqual(known_number(3, "x"), 3.0)
        self.assertEqual(known_number(-math.inf, "x"), -math.inf)
        with self.assertRaisesRegex(ValueError, "x must not be NaN"):
            known_number(math.nan, "x")
        for wrong in (True, "1", None):
            with self.assertRaises(TypeError):
                known_number(wrong, "x")

    def test_the_quick_answer_agrees_with_the_search(self) -> None:
        """Entries that cannot be compared quickly are searched one by one."""
        finite_entries([1.0, 2, 10**400], "x")
        finite_entries([1.0, "text", None], "x")
        with self.assertRaisesRegex(ValueError, "x must be finite"):
            finite_entries((1.0, "text", math.inf), "x")

    def test_levels_and_seeds(self) -> None:
        """A level has the name "level" unless another one is given."""
        self.assertEqual(open_level(0.95), 0.95)
        with self.assertRaisesRegex(ValueError, "level must lie strictly"):
            open_level(1.0)
        with self.assertRaisesRegex(ValueError, "power must lie strictly"):
            open_level(0.0, "power")
        self.assertEqual(integer_seed(5), 5)
        for seed in (None, 5, RandomStream(5)):
            check_seed(seed)
        for wrong in (math.nan, 5.0, True, "5"):
            with self.subTest(wrong), self.assertRaises(TypeError):
                check_seed(wrong)  # type: ignore[arg-type]


class IndexTests(unittest.TestCase):
    """An index outside of the range gave a constant or a zero."""

    def test_indexes(self) -> None:
        """The same places accepted a missing index."""
        self.assertEqual(Polynomial.variable(2, 1)([3.0, 4.0]), 4.0)
        with self.assertRaisesRegex(ValueError, "position"):
            Polynomial.variable(2, 2)
        rule = uniform_gauss_rule(4, 0.0, 1.0)
        train = tensor.fit_function_train(lambda x: x[0] + x[1], [rule] * 2)
        self.assertAlmostEqual(train.total_index([0]), 0.5, places=9)
        for wrong in ([2], [math.nan], [-1]):
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, "variables"):
                train.total_index(wrong)
        program = numerics.trace_program(lambda x: x[0] * x[1], 2)
        self.assertEqual(program.jacobian([1]).evaluate([2.0, 3.0]), (2.0,))
        for bad in (2, math.nan):
            with self.assertRaises((ValueError, TypeError)):
                program.jacobian([bad])  # type: ignore[list-item]


class InfiniteBoundTests(unittest.TestCase):
    """An infinite bound means no bound, but only on its own side."""

    def test_bounds_without_room(self) -> None:
        """A lower bound of infinity was read as no bound at all."""
        rows, _ = optimize.box_constraint_rows([-math.inf, 0.0], [math.inf, None], 2)
        self.assertEqual(rows, ((0.0, -1.0),))
        for lower, upper in (([math.inf], None), (None, [-math.inf])):
            with (
                self.subTest(lower=lower),
                self.assertRaisesRegex(ValueError, "bounds"),
            ):
                optimize.box_constraint_rows(lower, upper, 1)
            with (
                self.subTest(lower=lower),
                self.assertRaisesRegex(ValueError, "bounds"),
            ):
                optimize.NonlinearProblem(
                    1,
                    lambda x: x[0],
                    lambda x: (1.0,),
                    lower=lower or [-math.inf],
                    upper=upper or [math.inf],
                )

    def test_error_bounds(self) -> None:
        """An infinite smallest singular value gave an error bound of zero."""
        matrix = tensor.TensorMatrix.identity((2, 2))
        right = tensor.TensorTrain.from_array([[1.0, 2.0], [3.0, 5.0]])
        found = tensor.solve_tensor_system(matrix, right, tolerance=1e-8)
        self.assertLess(found.error_bound(1.0), 1e-6)
        with self.assertRaisesRegex(ValueError, "smallest"):
            found.error_bound(math.inf)
        tensor.certify_solution(matrix, right, right, 1.0)
        with self.assertRaisesRegex(ValueError, "smallest"):
            tensor.certify_solution(matrix, right, right, math.inf)


class ShapleyTests(unittest.TestCase):
    """An option of another method is checked too."""

    def test_permutations(self) -> None:
        """The exact method does not use them, but NaN is no number of them."""
        model = uq.modeling.ishigami_model()
        name = model.quantities[0].name
        sizes = {"outer_samples": 2, "inner_samples": 2, "variance_samples": 20}
        for wrong in (math.nan, 0, 2.5):
            options: dict[str, Any] = {**sizes, "permutations": wrong}
            with self.subTest(wrong), self.assertRaises((ValueError, TypeError)):
                sensitivity.shapley_effects(model, name, seed=1, **options)
        sensitivity.shapley_effects(model, name, seed=1, **sizes)


if __name__ == "__main__":
    unittest.main()
