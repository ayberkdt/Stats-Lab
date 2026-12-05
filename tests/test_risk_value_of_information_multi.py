"""Tests for multi-parameter partial EVPI, regression EVSI and the decision link.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name where one exists; analytic values are compared at relative
1e-12 (or the stated tolerance) with the formula recomputed here, stored
values within half a unit of their last digit. Simulations are independent
checks within four standard errors, with a fixed seed, never expected values.

References:
    [REF-HOWARD-1966], [REF-ADES-LU-CLAXTON-2004],
    [REF-STRONG-OAKLEY-BRENNAN-2014], [REF-JCGM-106-2012].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable
from statistics import NormalDist

from uncertis.engineering.risk import (
    DecisionProblem,
    ThreeActionSpec,
    conformity_decision_problem,
    conformity_retest_value,
    linear_gaussian_evsi,
    linear_gaussian_partial_evpi,
    multi_parameter_partial_evpi,
    normal_value_of_information,
    regression_evsi,
    regression_partial_evpi,
    three_action_decision,
)

N01 = NormalDist()


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place.

    References:
        [REF-HOWARD-1966]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def normal_positive_part(mean: float, sd: float) -> float:
    """Return ``E max(Y, 0)`` for ``Y ~ N(mean, sd^2)`` from the formula.

    Args:
        mean: Mean.
        sd: Non-negative standard deviation.

    Returns:
        ``mean Phi(mean/sd) + sd phi(mean/sd)``, ``max(mean, 0)`` if
        ``sd = 0``.

    References:
        [REF-HOWARD-1966]. No mathematical equation of the registry beyond
        EQ-MEAS-VOI-001 is evaluated.

    """
    if sd == 0.0:
        return max(mean, 0.0)
    z = mean / sd
    return mean * N01.cdf(z) + sd * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def simpson(f: Callable[[float], float], a: float, b: float, n: int) -> float:
    """Integrate ``f`` on ``[a, b]`` by the composite Simpson rule.

    Args:
        f: Callable of one float.
        a: Lower limit.
        b: Upper limit.
        n: Even number of intervals.

    Returns:
        The integral estimate.

    References:
        [REF-HOWARD-1966]. No mathematical equation of the registry is
        evaluated.

    """
    h = (b - a) / n
    total = f(a) + f(b)
    for i in range(1, n):
        total += (4 if i % 2 else 2) * f(a + i * h)
    return float(total * h / 3.0)


def normal_pdf(x: float, mean: float, sd: float) -> float:
    """Return the normal density.

    Args:
        x: Argument.
        mean: Mean.
        sd: Positive standard deviation.

    Returns:
        ``exp(-(x - mean)^2 / (2 sd^2)) / (sd sqrt(2 pi))``.

    References:
        [REF-JCGM-106-2012]. No mathematical equation of the registry is
        evaluated.

    """
    z = (x - mean) / sd
    return math.exp(-0.5 * z * z) / (sd * math.sqrt(2.0 * math.pi))


class ClosedFormTests(unittest.TestCase):
    """The linear-Gaussian closed forms against the fixtures."""

    def test_fx_14_evpi_evsi_stored_values(self) -> None:
        """FX-14-EVPI-EVSI: EVPI, EVSI and the preposterior sd."""
        evpi = linear_gaussian_partial_evpi([0.3], [1.0], [1.0], [0])
        evsi = linear_gaussian_evsi([0.3], [1.0], [1.0], [1.0], 0.5)
        self.assertLess(abs(evpi - 0.2667612421), half_unit("0.2667612421"))
        self.assertLess(abs(evsi - 0.1974780654), half_unit("0.1974780654"))
        self.assertLess(abs(1.0 / math.sqrt(1.5) - 0.8164965809), 0.5e-10)

    def test_fx_14_evsi_equals_scalar_function_at_1e12(self) -> None:
        """FX-14-EVPI-EVSI: one parameter reduces to EQ-MEAS-VOI-001."""
        scalar = normal_value_of_information(0.3, 1.0, 0.5)
        evpi = linear_gaussian_partial_evpi([0.3], [1.0], [1.0], [0])
        evsi = linear_gaussian_evsi([0.3], [1.0], [1.0], [1.0], 0.5)
        self.assertAlmostEqual(evpi / scalar.evpi, 1.0, delta=1e-12)
        self.assertAlmostEqual(evsi / scalar.evsi, 1.0, delta=1e-12)
        recomputed = normal_positive_part(0.3, 1.0 / math.sqrt(1.5)) - 0.3
        self.assertAlmostEqual(evsi / recomputed, 1.0, delta=1e-12)

    def test_fx_14_cal_vs_repeats_effective_noise(self) -> None:
        """FX-14-CAL-VS-REPEATS: EVSI at the two effective noise variances."""
        a = linear_gaussian_evsi([0.3], [1.0], [1.0], [1.0], 0.6)
        b = linear_gaussian_evsi([0.3], [1.0], [1.0], [1.0], 0.5 + 1.0 / 22.0)
        self.assertLess(abs(a - 0.1878311337), half_unit("0.1878311337"))
        self.assertLess(abs(b - 0.1929716729), half_unit("0.1929716729"))
        self.assertLess(abs((a - 10 * 0.002) - 0.1678311337), 1e-9)
        self.assertLess(abs((b - 0.010 - 2 * 0.002) - 0.1789716729), 1e-9)

    def test_partial_evpi_formula_for_three_parameters(self) -> None:
        """Subset variance ``sum a_i^2 v_i`` and the monotone ordering."""
        mu, var, a = [0.3, 0.1, -0.2], [1.0, 0.5, 2.0], [1.0, 0.5, 0.7]
        centre = sum(x * y for x, y in zip(a, mu, strict=True))
        got = linear_gaussian_partial_evpi(mu, var, a, [0, 2], offset=0.1)
        sd = math.sqrt(1.0 * 1.0 + 0.49 * 2.0)
        want = normal_positive_part(centre + 0.1, sd) - max(centre + 0.1, 0.0)
        self.assertAlmostEqual(got / want, 1.0, delta=1e-12)
        one = linear_gaussian_partial_evpi(mu, var, a, [0], offset=0.1)
        both = linear_gaussian_partial_evpi(mu, var, a, [0, 2], offset=0.1)
        full = linear_gaussian_partial_evpi(mu, var, a, [0, 1, 2], offset=0.1)
        self.assertLess(one, both)
        self.assertLess(both, full)
        self.assertEqual(linear_gaussian_partial_evpi(mu, var, a, []), 0.0)

    def test_evsi_limits_perfect_useless_and_ordering(self) -> None:
        """Perfect observation of the sum is the EVPI; a useless one is zero."""
        mu, var, a = [0.3, 0.1], [1.0, 0.5], [1.0, 1.0]
        full = linear_gaussian_partial_evpi(mu, var, a, [0, 1])
        perfect = linear_gaussian_evsi(mu, var, a, a, 0.0)
        self.assertAlmostEqual(perfect / full, 1.0, delta=1e-12)
        self.assertEqual(linear_gaussian_evsi(mu, var, a, a, math.inf), 0.0)
        noisy = linear_gaussian_evsi(mu, var, a, a, 0.8)
        partial = linear_gaussian_evsi(mu, var, a, [1.0, 0.0], 0.8)
        self.assertLess(noisy, perfect)
        self.assertGreater(noisy, 0.0)
        self.assertLess(partial, perfect)

    def test_refusals(self) -> None:
        """Bad inputs raise ValueError."""
        with self.assertRaises(ValueError):
            linear_gaussian_partial_evpi([0.0], [1.0, 1.0], [1.0], [0])
        with self.assertRaises(ValueError):
            linear_gaussian_partial_evpi([0.0], [-1.0], [1.0], [0])
        with self.assertRaises(ValueError):
            linear_gaussian_partial_evpi([0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [0, 0])
        with self.assertRaises(ValueError):
            linear_gaussian_partial_evpi([0.0], [1.0], [1.0], [1])
        with self.assertRaises(ValueError):
            linear_gaussian_evsi([0.0], [1.0], [1.0], [1.0, 1.0], 0.5)
        with self.assertRaises(ValueError):
            linear_gaussian_evsi([0.0], [1.0], [1.0], [1.0], -0.5)
        with self.assertRaises(ValueError):
            linear_gaussian_evsi([0.0], [0.0], [1.0], [1.0], 0.0)


def linear_sample(
    seed: int, size: int
) -> tuple[list[list[float]], list[float], list[list[float]]]:
    """Return three independent normal parameters and a net benefit sample.

    Args:
        seed: Generator seed.
        size: Sample size.

    Returns:
        The parameter columns (means 0.3, 0.1, -0.2, unit variances), an
        independent noise column, and ``[NB_accept, NB_reject]`` with
        ``NB_accept = th1 + 0.5 th2 + 0.7 th3 + noise``.

    References:
        [REF-STRONG-OAKLEY-BRENNAN-2014]. No mathematical equation is
        evaluated.

    """
    rng = random.Random(seed)
    th = [[rng.gauss(m, 1.0) for _ in range(size)] for m in (0.3, 0.1, -0.2)]
    noise = [rng.gauss(0.0, 1.0) for _ in range(size)]
    accept = [
        a + 0.5 * b + 0.7 * c + e
        for a, b, c, e in zip(th[0], th[1], th[2], noise, strict=True)
    ]
    return th, noise, [accept, [0.0] * size]


class MultiParameterEvpiTests(unittest.TestCase):
    """Partial EVPI by regression on several parameters."""

    def test_fx_14_linear_gaussian_two_of_three_parameters(self) -> None:
        """FX-14-EVPI-EVSI form: phi = (th1, th2) of a linear accept value."""
        th, _, nb = linear_sample(11, 1200)
        exact = linear_gaussian_partial_evpi(
            [0.3, 0.1, -0.2], [1.0, 1.0, 1.0], [1.0, 0.5, 0.7], [0, 1]
        )
        want = normal_positive_part(0.3 + 0.05 - 0.14, math.sqrt(1.25)) - 0.21
        self.assertAlmostEqual(exact / want, 1.0, delta=1e-12)
        quadratic = multi_parameter_partial_evpi(
            th[:2], nb, degree=2, bootstrap=40, seed=5
        )
        self.assertEqual(quadratic.n_terms, 6)
        self.assertEqual(quadratic.degree, 2)
        self.assertFalse(quadratic.degree_selected)
        self.assertGreater(quadratic.standard_error, 0.0)
        self.assertLess(abs(quadratic.value - exact), 4.0 * quadratic.standard_error)
        chosen = multi_parameter_partial_evpi(th[:2], nb, bootstrap=40, seed=5)
        self.assertTrue(chosen.degree_selected)
        self.assertEqual(chosen.degree, 1)
        self.assertEqual([p for p, _ in chosen.press_by_degree], [0, 1, 2, 3])
        self.assertLess(abs(chosen.value - exact), 4.0 * chosen.standard_error)
        self.assertEqual(chosen.kind, "partial-evpi")

    def test_value_orders_with_the_parameter_set(self) -> None:
        """More parameters learned: the partial EVPI does not fall."""
        th, _, nb = linear_sample(12, 1500)
        one = multi_parameter_partial_evpi(th[:1], nb, degree=1, bootstrap=0)
        two = multi_parameter_partial_evpi(th[:2], nb, degree=1, bootstrap=0)
        three = multi_parameter_partial_evpi(th, nb, degree=1, bootstrap=0)
        self.assertLess(one.value, two.value)
        self.assertLess(two.value, three.value)
        self.assertTrue(math.isnan(three.standard_error))
        self.assertGreater(three.r_squared[0], two.r_squared[0])

    def test_interaction_needs_the_cross_term(self) -> None:
        """NB = th1 th2 - c: the full quadratic basis is right, others are not."""
        mu1, v1, mu2, v2, c = 0.5, 1.0, 0.4, 0.64, 0.3

        def inner(t1: float) -> float:
            """Return ``E max(t1 th2 - c, 0)`` given ``th1 = t1``.

            References:
                [REF-STRONG-OAKLEY-BRENNAN-2014].

            """
            return normal_positive_part(t1 * mu2 - c, abs(t1) * math.sqrt(v2))

        outer = simpson(
            lambda t: inner(t) * normal_pdf(t, mu1, math.sqrt(v1)),
            mu1 - 9.0,
            mu1 + 9.0,
            6000,
        )
        exact = outer - max(mu1 * mu2 - c, 0.0)
        rng = random.Random(21)
        n = 1500
        t1 = [rng.gauss(mu1, math.sqrt(v1)) for _ in range(n)]
        t2 = [rng.gauss(mu2, math.sqrt(v2)) for _ in range(n)]
        noise = [rng.gauss(0.0, 0.5) for _ in range(n)]
        nb = [[a * b - c + e for a, b, e in zip(t1, t2, noise, strict=True)], [0.0] * n]
        full = multi_parameter_partial_evpi(
            [t1, t2], nb, degree=2, bootstrap=40, seed=2
        )
        self.assertEqual(full.n_terms, 6)
        self.assertLess(abs(full.value - exact), 4.0 * full.standard_error)
        additive = multi_parameter_partial_evpi(
            [t1, t2], nb, degree=2, interactions=False, bootstrap=0
        )
        linear = multi_parameter_partial_evpi([t1, t2], nb, degree=1, bootstrap=0)
        self.assertEqual(additive.n_terms, 5)
        self.assertGreater(abs(additive.value - exact), 0.05)
        self.assertGreater(abs(linear.value - exact), 0.05)
        chosen = multi_parameter_partial_evpi([t1, t2], nb, bootstrap=0)
        self.assertEqual(chosen.degree, 2)

    def test_one_parameter_equals_the_single_parameter_estimator(self) -> None:
        """K = 1 reproduces ``regression_partial_evpi`` at relative 1e-12."""
        th, _, nb = linear_sample(13, 900)
        single = regression_partial_evpi(th[0], nb, degree=2, bootstrap=0)
        multi = multi_parameter_partial_evpi(th[:1], nb, degree=2, bootstrap=0)
        self.assertAlmostEqual(multi.value / single.evpi, 1.0, delta=1e-12)
        picked = regression_partial_evpi(th[0], nb, max_degree=3, bootstrap=0)
        again = multi_parameter_partial_evpi(th[:1], nb, max_degree=3, bootstrap=0)
        self.assertEqual(again.degree, picked.degree)
        self.assertAlmostEqual(again.value / picked.evpi, 1.0, delta=1e-12)

    def test_dependent_regressors_drop_redundant_terms(self) -> None:
        """A column that copies another adds no basis function."""
        th, _, nb = linear_sample(14, 400)
        copy = [2.0 * v + 1.0 for v in th[0]]
        result = multi_parameter_partial_evpi([th[0], copy], nb, degree=2, bootstrap=0)
        self.assertEqual(result.n_terms, 3)

    def test_refusals(self) -> None:
        """Inconsistent or insufficient data raise ValueError."""
        th, _, nb = linear_sample(15, 60)
        with self.assertRaises(ValueError):
            multi_parameter_partial_evpi(th[0], nb)
        with self.assertRaises(ValueError):
            multi_parameter_partial_evpi([], nb)
        with self.assertRaises(ValueError):
            multi_parameter_partial_evpi([th[0], th[1][:-1]], nb)
        with self.assertRaises(ValueError):
            multi_parameter_partial_evpi([[1.0] * 60], nb)
        with self.assertRaises(ValueError):
            multi_parameter_partial_evpi(th, nb[:1])
        with self.assertRaises(ValueError):
            multi_parameter_partial_evpi(th, [nb[0], nb[1][:-1]])
        with self.assertRaises(ValueError):
            multi_parameter_partial_evpi(th, nb, degree=6)
        with self.assertRaises(ValueError):
            multi_parameter_partial_evpi(th, nb, degree=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            multi_parameter_partial_evpi(th, nb, bootstrap=-1)
        with self.assertRaises(ValueError):
            multi_parameter_partial_evpi(th, nb, press_tolerance=-1.0)
        with self.assertRaises(ValueError):
            multi_parameter_partial_evpi([[math.nan] * 60], nb)


class RegressionEvsiTests(unittest.TestCase):
    """EVSI by regression of the net benefit on a summary of simulated data."""

    def simulate(
        self, seed: int, size: int, observations: int
    ) -> tuple[list[float], list[list[float]]]:
        """Return the parameter and the observations of a conjugate model.

        Args:
            seed: Generator seed.
            size: Number of draws.
            observations: Observations per draw, each with variance 0.5.

        Returns:
            ``theta ~ N(0.3, 1)`` and the observation columns.

        References:
            [REF-ADES-LU-CLAXTON-2004]. No mathematical equation is
            evaluated.

        """
        rng = random.Random(seed)
        theta = [rng.gauss(0.3, 1.0) for _ in range(size)]
        data = [
            [t + rng.gauss(0.0, math.sqrt(0.5)) for t in theta]
            for _ in range(observations)
        ]
        return theta, data

    def test_fx_14_evpi_evsi_regression_on_the_observation(self) -> None:
        """FX-14-EVPI-EVSI: EVSI 0.1974780654 from NB on one observation."""
        theta, data = self.simulate(31, 1500, 1)
        result = regression_evsi(
            data, [theta, [0.0] * len(theta)], bootstrap=50, seed=4
        )
        self.assertEqual(result.kind, "evsi")
        self.assertGreater(result.standard_error, 0.0)
        self.assertLess(abs(result.value - 0.1974780654), 4.0 * result.standard_error)
        self.assertLess(result.value, 0.2667612421 + 4.0 * result.standard_error)
        self.assertEqual(result.best_decision_now, 0)
        fixed = regression_evsi(
            data, [theta, [0.0] * len(theta)], degree=1, bootstrap=50, seed=4
        )
        self.assertLess(abs(fixed.value - 0.1974780654), 4.0 * fixed.standard_error)
        self.assertEqual(fixed.n_terms, 2)

    def test_fx_14_two_observations_as_two_summaries(self) -> None:
        """Two raw observations as separate summaries: noise variance 0.25."""
        theta, data = self.simulate(32, 1500, 2)
        exact = linear_gaussian_evsi([0.3], [1.0], [1.0], [1.0], 0.25)
        single = linear_gaussian_evsi([0.3], [1.0], [1.0], [1.0], 0.5)
        self.assertGreater(exact, single)
        result = regression_evsi(
            data, [theta, [0.0] * len(theta)], degree=1, bootstrap=50, seed=4
        )
        self.assertEqual(result.n_terms, 3)
        self.assertEqual(result.n_regressors, 2)
        self.assertLess(abs(result.value - exact), 4.0 * result.standard_error)
        first_only = regression_evsi(
            data[:1], [theta, [0.0] * len(theta)], degree=1, bootstrap=50, seed=4
        )
        self.assertLess(abs(first_only.value - single), 4.0 * first_only.standard_error)

    def test_evsi_does_not_exceed_partial_evpi_estimate(self) -> None:
        """A summary of the data cannot be worth more than the parameter."""
        theta, data = self.simulate(33, 2000, 1)
        nb = [theta, [0.0] * len(theta)]
        evsi = regression_evsi(data, nb, degree=1, bootstrap=0)
        evpi = multi_parameter_partial_evpi([theta], nb, degree=1, bootstrap=0)
        self.assertLessEqual(evsi.value, evpi.value)

    def test_useless_summary_has_no_value(self) -> None:
        """A summary independent of the parameter gives about zero."""
        theta, _ = self.simulate(34, 2000, 1)
        rng = random.Random(77)
        junk = [rng.gauss(0.0, 1.0) for _ in theta]
        result = regression_evsi(
            [junk], [theta, [0.0] * len(theta)], bootstrap=0, max_degree=2
        )
        self.assertLess(result.value, 5e-3)
        self.assertGreaterEqual(result.value, 0.0)

    def test_refusals(self) -> None:
        """Inconsistent summaries raise ValueError."""
        theta, data = self.simulate(35, 50, 1)
        nb = [theta, [0.0] * 50]
        with self.assertRaises(ValueError):
            regression_evsi(data[0], nb)
        with self.assertRaises(ValueError):
            regression_evsi([[1.0] * 50], nb)
        with self.assertRaises(ValueError):
            regression_evsi(data, [theta])
        with self.assertRaises(ValueError):
            regression_evsi([data[0][:-1]], nb)


def classed_joint(
    m: float, s: float, r: float, limit: float, cuts: list[float]
) -> tuple[list[float], list[float]]:
    """Return ``P(q <= limit, y in class)`` and ``P(y in class)`` by Simpson.

    Args:
        m: Posterior mean.
        s: Posterior standard deviation.
        r: Retest noise variance.
        limit: The limit ``T``.
        cuts: Class boundaries.

    Returns:
        The joint and the marginal class probabilities, computed from the
        one-dimensional integral of the density times the noise
        probability, independent of the bivariate distribution function.

    References:
        [EQ-MEAS-VOI-013]. No mathematical equation of the registry is
        evaluated beyond the normal density.

    """
    sr = math.sqrt(r)
    bounds = [-math.inf, *cuts, math.inf]

    def class_prob(q: float, j: int) -> float:
        """Return ``P(y in class j | q)``.

        References:
            [EQ-MEAS-VOI-013].

        """
        lo = 0.0 if bounds[j] == -math.inf else N01.cdf((bounds[j] - q) / sr)
        hi = 1.0 if bounds[j + 1] == math.inf else N01.cdf((bounds[j + 1] - q) / sr)
        return hi - lo

    joint, whole = [], []
    top = min(limit, m + 9.0 * s)
    for j in range(len(bounds) - 1):
        joint.append(
            simpson(
                lambda q, j=j: normal_pdf(q, m, s) * class_prob(q, j),
                m - 9.0 * s,
                top,
                6000,
            )
        )
        whole.append(
            simpson(
                lambda q, j=j: normal_pdf(q, m, s) * class_prob(q, j),
                m - 9.0 * s,
                m + 9.0 * s,
                6000,
            )
        )
    return joint, whole


class ConformityLinkTests(unittest.TestCase):
    """A conformity decision evaluated through ``risk.DecisionProblem``."""

    def test_fx_14_specific_risk_state_probabilities(self) -> None:
        """FX-14-SPECIFIC-RISK: mean 505, sd 5, lower limit 500."""
        spec = ThreeActionSpec(500.0, 4.0, 1.0, 0.0, 1.0, side="lower")
        problem = conformity_decision_problem(505.0, 5.0, spec)
        self.assertIsInstance(problem, DecisionProblem)
        self.assertLess(
            abs(problem.probabilities[1] - 0.1586552539), half_unit("0.1586552539")
        )
        self.assertAlmostEqual(problem.probabilities[0], 1.0 - problem.probabilities[1])
        self.assertEqual(problem.decisions, ("accept", "reject"))
        self.assertFalse(problem.maximize)
        values = problem.expected_values()
        self.assertAlmostEqual(values["accept"], 4.0 * 0.1586552539, delta=4e-10)
        self.assertAlmostEqual(
            values["reject"], 1.0 * (1.0 - 0.1586552539), delta=4e-10
        )
        self.assertEqual(problem.optimal_decision(), "accept")

    def test_losses_equal_the_three_action_decision(self) -> None:
        """Accept and reject losses and the EVPI equal EQ-MEAS-VOI-009."""
        spec = ThreeActionSpec(10.0, 5.0, 1.0, 0.05, 0.5)
        for m, s in ((9.6, 0.8), (10.4, 0.3), (10.0, 1.2)):
            problem = conformity_decision_problem(m, s, spec)
            values = problem.expected_values()
            ref = three_action_decision(m, s, spec)
            self.assertAlmostEqual(values["accept"] / ref.loss_accept, 1.0, delta=1e-12)
            self.assertAlmostEqual(values["reject"] / ref.loss_reject, 1.0, delta=1e-12)
            perfect = three_action_decision(
                m, s, ThreeActionSpec(10.0, 5.0, 1.0, 0.0, 0.0)
            ).retest_information_value
            evpi = problem.expected_value_of_perfect_information()
            self.assertAlmostEqual(evpi / perfect, 1.0, delta=1e-12)
            self.assertAlmostEqual(
                evpi / min(ref.loss_accept, ref.loss_reject), 1.0, delta=1e-12
            )

    def test_deterministic_posterior_and_refusals(self) -> None:
        """Zero spread is deterministic; a negative spread is refused."""
        spec = ThreeActionSpec(10.0, 5.0, 1.0, 0.0, 0.5)
        at_limit = conformity_decision_problem(10.0, 0.0, spec)
        self.assertEqual(at_limit.probabilities, (1.0, 0.0))
        self.assertEqual(at_limit.optimal_decision(), "accept")
        with self.assertRaises(ValueError):
            conformity_decision_problem(10.0, -1.0, spec)
        with self.assertRaises(ValueError):
            conformity_retest_value(10.0, 0.0, spec, [10.0])
        with self.assertRaises(ValueError):
            conformity_retest_value(10.0, 1.0, spec, [])
        with self.assertRaises(ValueError):
            conformity_retest_value(10.0, 1.0, spec, [10.0, 9.0])
        for noise in (0.0, math.inf):
            bad = ThreeActionSpec(10.0, 5.0, 1.0, 0.0, noise)
            with self.assertRaises(ValueError):
                conformity_retest_value(10.0, 1.0, bad, [10.0])
        with self.assertRaises(ValueError):
            conformity_retest_value(30.0, 0.5, spec, [10.0])

    def test_classified_retest_equals_independent_quadrature(self) -> None:
        """Class likelihoods and EVSI from a one-dimensional Simpson rule."""
        m, s, r = 9.6, 0.8, 0.5
        cuts = [9.0, 9.8, 10.5]
        for side, limit in (("upper", 10.0), ("lower", 9.4)):
            spec = ThreeActionSpec(limit, 5.0, 1.0, 0.05, r, side=side)
            got = conformity_retest_value(m, s, spec, cuts)
            joint, whole = classed_joint(m, s, r, limit, cuts)
            below = joint
            above = [w - b for w, b in zip(whole, below, strict=True)]
            conf, non = (below, above) if side == "upper" else (above, below)
            p_non = sum(non)
            for j in range(4):
                self.assertAlmostEqual(
                    got.likelihoods[0][j], conf[j] / sum(conf), delta=1e-8
                )
                self.assertAlmostEqual(
                    got.likelihoods[1][j], non[j] / p_non, delta=1e-8
                )
            self.assertAlmostEqual(sum(got.likelihoods[0]), 1.0, delta=1e-12)
            self.assertAlmostEqual(sum(got.likelihoods[1]), 1.0, delta=1e-12)
            prior = min(5.0 * p_non, 1.0 * (1.0 - p_non))
            after = sum(min(5.0 * n, 1.0 * c) for c, n in zip(conf, non, strict=True))
            self.assertAlmostEqual(got.evsi, prior - after, delta=1e-8)
            self.assertAlmostEqual(got.net_value, got.evsi - 0.05, delta=1e-15)

    def test_value_bounds_and_refinement(self) -> None:
        """0 <= EVSI(classes) <= continuous retest <= EVPI; finer is not worse."""
        spec = ThreeActionSpec(10.0, 5.0, 1.0, 0.05, 0.5)
        m, s = 9.6, 0.8
        coarse = conformity_retest_value(m, s, spec, [9.8])
        finer = conformity_retest_value(m, s, spec, [9.0, 9.8, 10.5])
        grid = [m - 8.0 * s + 16.0 * s * i / 400.0 for i in range(401)]
        fine = conformity_retest_value(m, s, spec, grid)
        for value in (coarse, finer, fine):
            self.assertGreaterEqual(value.evsi, 0.0)
            self.assertLessEqual(value.evsi, value.continuous_evsi + 1e-12)
            self.assertLessEqual(value.continuous_evsi, value.evpi + 1e-12)
        self.assertLessEqual(coarse.evsi, finer.evsi + 1e-12)
        self.assertLessEqual(finer.evsi, fine.evsi + 1e-12)
        self.assertLess(abs(fine.evsi - fine.continuous_evsi), 1e-4)
        self.assertEqual(fine.action_now, "reject")
        self.assertEqual(coarse.analysis.outcomes, ("class0", "class1"))
        self.assertAlmostEqual(
            sum(coarse.analysis.outcome_probabilities.values()), 1.0, delta=1e-12
        )

    def test_far_cut_is_uninformative(self) -> None:
        """A single cut far in the tail leaves the decision unchanged."""
        spec = ThreeActionSpec(10.0, 5.0, 1.0, 0.0, 0.5)
        value = conformity_retest_value(9.6, 0.8, spec, [30.0])
        self.assertLess(value.evsi, 1e-12)


if __name__ == "__main__":
    unittest.main()
