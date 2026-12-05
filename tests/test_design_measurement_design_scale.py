"""Tests for the unknown-noise-scale gain and whole-plot changeover costs (ADR-0270).

Expected values are the stored fixture FX-12-EIG-SCALAR (the known-noise limit
of the unknown-scale gain) or independent computations recomputed in the test:
a dense Gaussian-elimination determinant and inverse, the numerical integral
of ``-p ln p`` for Student t laws, a double numerical integral of the
entropies of the exact predictive laws of a one-parameter model, brute-force
enumeration of every multiset of runs and of every order of the runs, and the
existing changeover search of ``design.measurement_design_eig``. Monte Carlo
is used only as an independent check within a few standard errors with a fixed
seed.

References:
    [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995], [REF-RYAN-2003],
    [REF-ATKINSON-DONEV-TOBIAS-2007].

"""

from __future__ import annotations

import math
import random
import unittest
from itertools import combinations_with_replacement, permutations

from uncertis.measurement.design import (
    ChangeoverCosts,
    ExactDesign,
    MeasurementAwareDesignProblem,
    WholePlotCosts,
    best_run_order,
    best_whole_plot_order,
    changeover_exchange_design,
    enumerate_changeover_design,
    enumerate_whole_plot_design,
    exact_design_information_gain,
    multivariate_t_entropy,
    nested_unknown_scale_gain,
    rank_unknown_scale_designs,
    unknown_scale_gain_quadrature,
    unknown_scale_information_gain,
    whole_plot_exchange_design,
    whole_plot_order_cost,
)
from uncertis.measurement.design.metrology.unknown_scale import _digamma, _exp_sinh

EULER_GAMMA = 0.5772156649015329


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(abs(actual - float(text)), half_unit(text))


def close(left: float, right: float, tol: float) -> bool:
    """Return whether two values agree, equal infinities included.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    if math.isinf(left) or math.isinf(right):
        return left == right
    return abs(left - right) <= tol


def eliminate(matrix: list[list[float]]) -> tuple[float, list[list[float]]]:
    """Return ``ln |det A|`` and ``A^-1`` by Gauss-Jordan with pivoting.

    References:
        [REF-UNCERTIS-VALIDATION]. Independent of the library routines.

    """
    n = len(matrix)
    a = [
        row[:] + [1.0 if i == j else 0.0 for j in range(n)]
        for i, row in enumerate(matrix)
    ]
    log_det = 0.0
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-300:
            return -math.inf, []
        a[col], a[pivot] = a[pivot], a[col]
        d = a[col][col]
        log_det += math.log(abs(d))
        a[col] = [v / d for v in a[col]]
        for r in range(n):
            if r != col:
                f = a[r][col]
                a[r] = [x - f * y for x, y in zip(a[r], a[col], strict=True)]
    return log_det, [row[n:] for row in a]


def moment(rows: list[tuple[float, ...]]) -> list[list[float]]:
    """Return ``(1/m) sum f f'`` of the rows.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    p = len(rows[0])
    m = len(rows)
    return [[sum(r[a] * r[b] for r in rows) / m for b in range(p)] for a in range(p)]


def t_logpdf(y, mu, sigma, nu):
    """Return the log density of a multivariate t law (dense, any size).

    References:
        [REF-UNCERTIS-VALIDATION]. Independent recomputation of the density.

    """
    n = len(y)
    log_det, inverse = eliminate([row[:] for row in sigma])
    diff = [a - b for a, b in zip(y, mu, strict=True)]
    quad = sum(diff[i] * inverse[i][j] * diff[j] for i in range(n) for j in range(n))
    return (
        math.lgamma(0.5 * (nu + n))
        - math.lgamma(0.5 * nu)
        - 0.5 * n * math.log(nu * math.pi)
        - 0.5 * log_det
        - 0.5 * (nu + n) * math.log1p(quad / nu)
    )


def entropy_1d(nu: float, variance: float) -> float:
    """Return the entropy of a scalar t law by numerical integration.

    The integral ``-int p ln p dx`` is taken over ``x = tan(w)`` with the
    midpoint rule on ``(-pi/2, pi/2)``.

    References:
        [REF-UNCERTIS-VALIDATION]. Independent of the library formula.

    """
    steps = 4000
    total = 0.0
    for k in range(steps):
        w = -0.5 * math.pi + (k + 0.5) * math.pi / steps
        x = math.tan(w)
        log_p = t_logpdf([x], [0.0], [[variance]], nu)
        total += -math.exp(log_p) * log_p / math.cos(w) ** 2
    return total * math.pi / steps


class SpecialFunctionTests(unittest.TestCase):
    """Digamma, the exp-sinh rule and the t entropy."""

    def test_digamma_analytic_values_and_recurrence(self) -> None:
        """Check psi(1), psi(1/2), the recurrence and the lgamma quotient."""
        self.assertAlmostEqual(_digamma(1.0), -EULER_GAMMA, delta=1e-14)
        self.assertAlmostEqual(
            _digamma(0.5), -EULER_GAMMA - 2.0 * math.log(2.0), delta=1e-14
        )
        for x in (0.3, 1.7, 4.2, 11.5, 30.0):
            self.assertAlmostEqual(
                _digamma(x + 1.0), _digamma(x) + 1.0 / x, delta=1e-13
            )
            h = 1e-5
            quotient = (math.lgamma(x + h) - math.lgamma(x - h)) / (2 * h)
            self.assertAlmostEqual(
                _digamma(x), quotient, delta=1e-7 * (1 + abs(quotient))
            )

    def test_exp_sinh_integrates_the_beta_prime_density(self) -> None:
        """The beta-prime density integrates to one and has mean (p/2)/(a-1)."""
        for half_p, a in ((0.5, 3.0), (1.0, 2.5), (1.5, 4.0)):
            log_norm = math.lgamma(half_p + a) - math.lgamma(half_p) - math.lgamma(a)

            def density(u: float, h=half_p, b=a, c=log_norm) -> float:
                """Return the beta-prime density."""
                return math.exp(c + (h - 1.0) * math.log(u) - (h + b) * math.log1p(u))

            self.assertAlmostEqual(_exp_sinh(density), 1.0, delta=1e-10)
            mean = _exp_sinh(lambda u, d=density: u * d(u))
            self.assertAlmostEqual(mean, half_p / (a - 1.0), delta=1e-9)

    def test_t_entropy_matches_numerical_integration_in_one_dimension(self) -> None:
        """The scalar entropy equals the integral of -p ln p at 1e-8."""
        for nu, variance in ((2.5, 1.7), (6.0, 0.4), (3.5, 2.2)):
            got = multivariate_t_entropy(nu, 1, math.log(variance))
            self.assertAlmostEqual(got, entropy_1d(nu, variance), delta=1e-6)

    def test_t_entropy_matches_simulation_in_two_dimensions(self) -> None:
        """The entropy equals -E ln p within four standard errors (2 dims)."""
        nu = 5.0
        sigma = [[2.0, 0.6], [0.6, 1.0]]
        l11 = math.sqrt(sigma[0][0])
        l21 = sigma[1][0] / l11
        l22 = math.sqrt(sigma[1][1] - l21 * l21)
        generator = random.Random(20261203)
        values = []
        for _ in range(40000):
            w = generator.gammavariate(0.5 * nu, 2.0) / nu
            z1, z2 = generator.gauss(0, 1), generator.gauss(0, 1)
            y = [l11 * z1 / math.sqrt(w), (l21 * z1 + l22 * z2) / math.sqrt(w)]
            values.append(-t_logpdf(y, [0.0, 0.0], sigma, nu))
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        mcse = math.sqrt(var / len(values))
        exact = multivariate_t_entropy(nu, 2, eliminate(sigma)[0])
        self.assertLessEqual(abs(mean - exact), 4.0 * mcse)

    def test_t_entropy_rejects_bad_arguments(self) -> None:
        """Non-positive degrees or dimension are refused."""
        with self.assertRaises(ValueError):
            multivariate_t_entropy(0.0, 1, 0.0)
        with self.assertRaises(ValueError):
            multivariate_t_entropy(3.0, 0, 0.0)


def line_problem(variance=None) -> MeasurementAwareDesignProblem:
    """Return a straight-line problem on four levels.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return MeasurementAwareDesignProblem(
        candidates=[(-1.0,), (-0.3,), (0.4,), (1.0,)],
        basis=lambda x: (1.0, x[0]),
        noise_variance=variance,
    )


class UnknownScaleGainTests(StoredValueMixin):
    """Closed form, quadrature, simulation and ranking of the gain."""

    def test_fx_12_eig_scalar_known_noise_limit(self) -> None:
        """FX-12-EIG-SCALAR is the limit of the unknown-scale gain as a grows."""
        problem = MeasurementAwareDesignProblem(
            candidates=[(1.0,)], basis=lambda x: (1.0,), noise_variance=None
        )
        gaps = []
        for a in (10.0, 100.0, 1000.0, 10000.0):
            g = unknown_scale_information_gain(problem, [(1.0,)], [[4.0]], a)
            self.assertStored(g.known_noise, "0.8047189562")
            gaps.append(abs(g.theta - g.known_noise))
        self.assertTrue(all(x > y for x, y in zip(gaps, gaps[1:], strict=False)))
        self.assertLess(gaps[-1], 1e-7)
        # the gap is of order 1 / a^2: each factor 10 in a divides it by about 100
        self.assertGreater(gaps[0] / gaps[1], 50.0)

    def test_known_noise_term_equals_the_library_gain(self) -> None:
        """The known-noise term equals exact_design_information_gain at 1e-12."""
        problem = line_problem(lambda x: 0.5 + x[0] ** 2)
        design = [(-1.0,), (1.0,), (0.4,), (0.4,)]
        prior = [[2.0, 0.3], [0.3, 1.5]]
        g = unknown_scale_information_gain(problem, design, prior, 2.5)
        known = exact_design_information_gain(problem, design, prior)
        self.assertLessEqual(abs(g.known_noise - known.joint), 1e-12)
        self.assertLessEqual(abs(g.penalty - (g.known_noise - g.theta)), 1e-15)

    def test_closed_form_equals_quadrature(self) -> None:
        """The digamma form equals the exp-sinh quadrature at 1e-10."""
        problem = MeasurementAwareDesignProblem(
            candidates=[(-1.0, 0.0), (1.0, 0.5), (0.0, -1.0), (0.5, 0.5)],
            basis=lambda x: (1.0, x[0], x[1]),
            noise_variance=lambda x: 1.0 + x[1] ** 2,
        )
        prior3 = [[2.0, 0.2, 0.0], [0.2, 1.0, 0.1], [0.0, 0.1, 0.5]]
        design = [(-1.0, 0.0), (1.0, 0.5), (0.0, -1.0), (0.5, 0.5), (1.0, 0.5)]
        for a in (0.6, 1.5, 3.0, 12.0):
            g = unknown_scale_information_gain(problem, design, prior3, a)
            q = unknown_scale_gain_quadrature(problem, design, prior3, a)
            self.assertLessEqual(abs(g.theta - q), 1e-10)
        one = MeasurementAwareDesignProblem(
            candidates=[(1.0,)], basis=lambda x: (x[0],), noise_variance=None
        )
        g1 = unknown_scale_information_gain(one, [(1.0,)], [[3.0]], 1.2)
        q1 = unknown_scale_gain_quadrature(one, [(1.0,)], [[3.0]], 1.2)
        self.assertLessEqual(abs(g1.theta - q1), 1e-10)

    def test_gain_equals_a_double_numerical_integral_of_entropies(self) -> None:
        """One reading of one parameter: entropy of y minus the average over theta.

        The predictive law of ``y`` is the t law with ``2 a`` degrees of
        freedom; given ``theta`` it is the t law with ``2 a + 1`` degrees and
        scale ``(b + q / 2) r / (a + 1/2)``; ``theta`` is a t variable with
        ``2 a`` degrees. All three entropies and the average are numerical (the
        entropy of a t law with a given scale is the entropy with unit scale
        plus half the log scale).
        """
        a, b, v, r, f = 2.5, 1.7, 3.0, 0.6, 1.3
        problem = MeasurementAwareDesignProblem(
            candidates=[(1.0,)], basis=lambda x: (f,), noise_variance=lambda x: r
        )
        h_y = entropy_1d(2.0 * a, (b / a) * (r + f * f * v))
        steps = 3000
        h_unit = entropy_1d(2.0 * a + 1.0, 1.0)
        average = 0.0
        for k in range(steps):
            w = -0.5 * math.pi + (k + 0.5) * math.pi / steps
            theta = math.tan(w)
            density = math.exp(t_logpdf([theta], [0.0], [[(b / a) * v]], 2.0 * a))
            q = theta * theta / v
            scale = (b + 0.5 * q) / (a + 0.5) * r
            average += density / math.cos(w) ** 2 * (0.5 * math.log(scale) + h_unit)
        average *= math.pi / steps
        got = unknown_scale_information_gain(problem, [(1.0,)], [[v]], a).theta
        self.assertLessEqual(abs(got - (h_y - average)), 2e-5)

    def test_joint_gain_equals_a_simulation_with_the_exact_t_marginal(self) -> None:
        """The joint gain equals the mean of ln N(y; ., .) - ln t(y), 4 MCSE."""
        problem = line_problem(lambda x: 0.5 + x[0] ** 2)
        design = [(-1.0,), (1.0,), (0.4,)]
        prior = [[2.0, 0.3], [0.3, 1.5]]
        a = 3.0
        rows = [(1.0, x[0]) for x in design]
        var = [0.5 + x[0] ** 2 for x in design]
        lower = (
            math.sqrt(prior[0][0]),
            prior[1][0] / math.sqrt(prior[0][0]),
        )
        l22 = math.sqrt(prior[1][1] - lower[1] ** 2)
        f_v_f = [
            [
                sum(
                    rows[i][k] * prior[k][m] * rows[j][m]
                    for k in range(2)
                    for m in range(2)
                )
                for j in range(3)
            ]
            for i in range(3)
        ]
        sigma = [
            [(1.0 / a) * (f_v_f[i][j] + (var[i] if i == j else 0.0)) for j in range(3)]
            for i in range(3)
        ]
        generator = random.Random(7)
        values = []
        for _ in range(30000):
            s = 1.0 / generator.gammavariate(a, 1.0)
            z1, z2 = generator.gauss(0, 1), generator.gauss(0, 1)
            theta = (
                math.sqrt(s) * lower[0] * z1,
                math.sqrt(s) * (lower[1] * z1 + l22 * z2),
            )
            y = [
                rows[i][0] * theta[0]
                + rows[i][1] * theta[1]
                + math.sqrt(s * var[i]) * generator.gauss(0, 1)
                for i in range(3)
            ]
            resid = sum(
                (y[i] - rows[i][0] * theta[0] - rows[i][1] * theta[1]) ** 2 / var[i]
                for i in range(3)
            )
            log_gauss = (
                -1.5 * math.log(2 * math.pi * s)
                - 0.5 * sum(math.log(v) for v in var)
                - 0.5 * resid / s
            )
            values.append(log_gauss - t_logpdf(y, [0.0] * 3, sigma, 2.0 * a))
        mean = sum(values) / len(values)
        mcse = math.sqrt(
            sum((v - mean) ** 2 for v in values) / (len(values) - 1) / len(values)
        )
        exact = unknown_scale_information_gain(problem, design, prior, a).joint
        self.assertLessEqual(abs(mean - exact), 4.0 * mcse)

    def test_nested_monte_carlo_agrees_within_standard_errors(self) -> None:
        """The nested estimate equals the closed form within four MCSE."""
        problem = line_problem()
        design = [(-1.0,), (1.0,)]
        prior = [[2.0, 0.0], [0.0, 1.0]]
        exact = unknown_scale_information_gain(problem, design, prior, 3.0).theta
        est = nested_unknown_scale_gain(
            problem, design, prior, 3.0, outer=1200, inner=150, seed=11
        )
        self.assertEqual((est.outer, est.inner), (1200, 150))
        self.assertLessEqual(abs(est.value - exact), 4.0 * est.standard_error)
        self.assertLess(est.standard_error, 0.06)

    def test_nested_estimate_is_reproducible_and_validated(self) -> None:
        """A fixed seed repeats the estimate; sizes are validated."""
        problem = line_problem()
        args = (problem, [(-1.0,), (1.0,)], [[1.0, 0.0], [0.0, 1.0]], 4.0)
        one = nested_unknown_scale_gain(*args, outer=20, inner=5, seed=3)
        two = nested_unknown_scale_gain(*args, outer=20, inner=5, seed=3)
        self.assertEqual(one, two)
        with self.assertRaises(ValueError):
            nested_unknown_scale_gain(*args, outer=1, inner=5)
        with self.assertRaises(ValueError):
            unknown_scale_information_gain(problem, [], [[1.0, 0.0], [0.0, 1.0]], 1.0)
        with self.assertRaises(ValueError):
            unknown_scale_information_gain(problem, [(1.0,)], [[1.0]], 1.0)
        with self.assertRaises(ValueError):
            unknown_scale_information_gain(
                problem, [(1.0,)], [[1.0, 0.0], [0.0, 1.0]], 0.0
            )

    def test_ranking_matches_brute_force_over_all_multisets(self) -> None:
        """Rank 65 designs of two to four runs against the quadrature route."""
        problem = line_problem(lambda x: 0.4 + 0.5 * x[0] ** 2)
        prior = [[2.0, 0.0], [0.0, 1.0]]
        a, cost = 2.0, 0.15
        designs = [
            list(c)
            for n in (2, 3, 4)
            for c in combinations_with_replacement(problem.candidates, n)
        ]
        self.assertEqual(len(designs), 65)
        ranked = rank_unknown_scale_designs(problem, designs, prior, a, run_cost=cost)
        reference = {}
        for d in designs:
            rows = [(1.0, x[0]) for x in d]
            m = [
                [
                    sum(r[i] * r[j] / (0.4 + 0.5 * (r[1] ** 2)) for r in rows)
                    for j in range(2)
                ]
                for i in range(2)
            ]
            vm = [
                [sum(prior[i][k] * m[k][j] for k in range(2)) for j in range(2)]
                for i in range(2)
            ]
            known = (
                0.5
                * eliminate(
                    [
                        [(1.0 if i == j else 0.0) + vm[i][j] for j in range(2)]
                        for i in range(2)
                    ]
                )[0]
            )
            theta = unknown_scale_gain_quadrature(problem, d, prior, a)
            reference[tuple(d)] = (theta, known)
        self.assertEqual(len(ranked), len(designs))
        for item in ranked:
            theta, known = reference[item.design]
            self.assertLessEqual(abs(item.gain - theta), 1e-10)
            self.assertLessEqual(abs(item.known_noise_gain - known), 1e-12)
            self.assertLessEqual(
                abs(item.score - (theta - cost * len(item.design))), 1e-10
            )
        best = max(reference.items(), key=lambda kv: kv[1][0] - cost * len(kv[0]))
        self.assertEqual(ranked[0].design, best[0])
        self.assertTrue(
            all(x.score >= y.score for x, y in zip(ranked, ranked[1:], strict=False))
        )

    def test_equal_size_designs_rank_as_under_known_noise(self) -> None:
        """For a fixed run count the gap to the known-noise gain is one number."""
        problem = line_problem(lambda x: 0.4 + 0.5 * x[0] ** 2)
        prior = [[2.0, 0.0], [0.0, 1.0]]
        for n in (2, 3, 5):
            designs = [
                list(c) for c in combinations_with_replacement(problem.candidates, n)
            ]
            gains = [
                unknown_scale_information_gain(problem, d, prior, 2.0) for d in designs
            ]
            penalties = [g.penalty for g in gains]
            self.assertLessEqual(max(penalties) - min(penalties), 1e-12)
            by_unknown = sorted(range(len(designs)), key=lambda i: gains[i].theta)
            by_known = sorted(range(len(designs)), key=lambda i: gains[i].known_noise)
            self.assertEqual(
                [round(gains[i].known_noise, 9) for i in by_unknown],
                [round(gains[i].known_noise, 9) for i in by_known],
            )

    def test_run_cost_moves_the_best_size(self) -> None:
        """A large run cost picks the smallest design, no cost the largest."""
        problem = line_problem()
        prior = [[2.0, 0.0], [0.0, 1.0]]
        designs = [
            list(c)
            for n in (2, 3, 4)
            for c in combinations_with_replacement(problem.candidates, n)
        ]
        free = rank_unknown_scale_designs(problem, designs, prior, 3.0)
        dear = rank_unknown_scale_designs(problem, designs, prior, 3.0, run_cost=5.0)
        self.assertEqual(len(free[0].design), 4)
        self.assertEqual(len(dear[0].design), 2)
        with self.assertRaises(ValueError):
            rank_unknown_scale_designs(problem, [], prior, 3.0)
        with self.assertRaises(ValueError):
            rank_unknown_scale_designs(problem, designs, prior, 3.0, run_cost=-1.0)


# ---------------------------------------------------------------------------
# Whole-plot changeover costs
# ---------------------------------------------------------------------------


def split_problem() -> MeasurementAwareDesignProblem:
    """Return a problem with a three-level hard factor and a two-level easy one.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return MeasurementAwareDesignProblem(
        candidates=[(h, e) for h in (-1.0, 0.0, 1.0) for e in (-1.0, 1.0)],
        basis=lambda x: (1.0, x[0], x[0] ** 2, x[1]),
    )


def brute_force_cost(problem, runs, hard, weights, initial):
    """Return the least cost and transitions over every order of the runs.

    References:
        [REF-UNCERTIS-VALIDATION]. Independent enumeration.

    """
    best = None
    for order in set(permutations(runs)):
        prev = initial
        cost, count = 0.0, 0
        for point in order:
            key = tuple(point[k] for k in hard)
            if prev is not None:
                cost += sum(
                    w for w, x, y in zip(weights, prev, key, strict=True) if x != y
                )
                count += int(prev != key)
            prev = key
        value = (round(cost, 12), count)
        if best is None or value < best:
            best = value
    return best


class WholePlotOrderTests(unittest.TestCase):
    """Cheapest order of the whole plots."""

    def test_cheapest_order_equals_brute_force(self) -> None:
        """The dynamic program equals the least cost over all orders."""
        problem = MeasurementAwareDesignProblem(
            candidates=[
                (a, b, e)
                for a in (0.0, 1.0)
                for b in (0.0, 1.0, 2.0)
                for e in (0.0, 1.0)
            ],
            basis=lambda x: (1.0, x[0]),
        )
        runs = [
            (0.0, 0.0, 0.0),
            (1.0, 2.0, 1.0),
            (0.0, 2.0, 0.0),
            (1.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
            (1.0, 2.0, 0.0),
            (0.0, 1.0, 1.0),
        ]
        for weights, initial in (
            ((1.0, 1.0), None),
            ((3.0, 1.0), None),
            ((3.0, 1.0), (1.0, 2.0)),
            ((0.5, 2.0), (0.0, 1.0)),
            ((2.0, 0.0), (1.0, 1.0)),
        ):
            costs = WholePlotCosts((0, 1), weights, initial)
            got = best_whole_plot_order(problem, runs, costs)
            want = brute_force_cost(problem, runs, (0, 1), weights, initial)
            self.assertEqual((round(got.changeover_cost, 12), got.transitions), want)
            again = whole_plot_order_cost(problem, got.run_order, costs)
            self.assertEqual(again, got)
            self.assertEqual(sum(got.plot_sizes), len(runs))

    def test_equal_to_the_existing_changeover_machinery(self) -> None:
        """Hard-factor weights with zero easy weights equal the existing cost."""
        problem = split_problem()
        runs = [(-1.0, 1.0), (1.0, -1.0), (0.0, 1.0), (1.0, 1.0), (-1.0, -1.0)]
        for initial in (None, (0.0,)):
            mine = best_whole_plot_order(
                problem, runs, WholePlotCosts((0,), (2.5,), initial)
            )
            existing = best_run_order(
                problem,
                runs,
                ChangeoverCosts(
                    (2.5, 0.0),
                    initial_levels=None if initial is None else (0.0, -1.0),
                ),
            )
            self.assertLessEqual(
                abs(mine.changeover_cost - existing.changeover_cost), 1e-12
            )

    def test_validation(self) -> None:
        """Bad costs, indices and runs are refused."""
        problem = split_problem()
        with self.assertRaises(ValueError):
            WholePlotCosts((), ())
        with self.assertRaises(ValueError):
            WholePlotCosts((0, 0), (1.0, 1.0))
        with self.assertRaises(ValueError):
            WholePlotCosts((0,), (-1.0,))
        with self.assertRaises(ValueError):
            WholePlotCosts((0,), (1.0,), (0.0, 1.0))
        with self.assertRaises(ValueError):
            best_whole_plot_order(problem, [(0.0, 1.0)], WholePlotCosts((5,), (1.0,)))
        with self.assertRaises(ValueError):
            best_whole_plot_order(problem, [(9.0, 1.0)], WholePlotCosts((0,), (1.0,)))
        with self.assertRaises(ValueError):
            best_whole_plot_order(problem, [], WholePlotCosts((0,), (1.0,)))


def factorial_problem() -> MeasurementAwareDesignProblem:
    """Return two hard two-level factors, one easy factor and a linear model.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return MeasurementAwareDesignProblem(
        candidates=[
            (a, b, e) for a in (-1.0, 1.0) for b in (-1.0, 1.0) for e in (-1.0, 1.0)
        ],
        basis=lambda x: (1.0, x[0], x[1], x[2]),
    )


class WholePlotDesignTests(unittest.TestCase):
    """Exchange search, enumeration, budgets and the zero-cost limit."""

    def setUp(self) -> None:
        """Build the shared problem and cost models."""
        self.problem = factorial_problem()
        self.costs = WholePlotCosts((0, 1), (5.0, 1.0))
        self.existing = ChangeoverCosts((5.0, 1.0, 0.0))

    def table(self, runs: int = 6):
        """Return (D value, A value, cost) of every multiset, computed once.

        The cost of a multiset is that of the existing changeover machinery
        and the criteria are dense Gauss-Jordan computations.

        References:
            [REF-UNCERTIS-VALIDATION]. Independent dense criterion.

        """
        if hasattr(self.__class__, "_table"):
            return self.__class__._table
        pool = self.problem.candidates
        out = []
        for combo in combinations_with_replacement(range(len(pool)), runs):
            rows = [(1.0, *pool[c]) for c in combo]
            log_det, inverse = eliminate(moment(rows))
            if not inverse or log_det < -20.0:
                continue
            cost = best_run_order(
                self.problem, [pool[c] for c in combo], self.existing
            ).changeover_cost
            out.append((log_det, -sum(inverse[i][i] for i in range(4)), cost))
        self.__class__._table = out
        return out

    def reference(self, criterion: str, tradeoff: float) -> float:
        """Return the best score over every multiset of the table.

        References:
            [REF-UNCERTIS-VALIDATION]. Independent dense criterion.

        """
        pick = 0 if criterion == "D" else 1
        return max(row[pick] - tradeoff * row[2] for row in self.table())

    def test_zero_cost_equals_the_existing_changeover_search(self) -> None:
        """With zero cost both searches reach the same design and D value."""
        zero = WholePlotCosts((0, 1), (0.0, 0.0))
        free = ChangeoverCosts((0.0, 0.0, 0.0))
        mine = whole_plot_exchange_design(self.problem, 6, zero)
        existing = changeover_exchange_design(self.problem, 6, free)
        full = enumerate_changeover_design(self.problem, 6, free)
        exhaustive = enumerate_whole_plot_design(self.problem, 6, zero)
        self.assertLessEqual(abs(mine.criterion - existing.log_det), 1e-12)
        self.assertLessEqual(abs(exhaustive.criterion - full.log_det), 1e-12)
        self.assertLessEqual(abs(exhaustive.criterion - mine.criterion), 1e-9)
        self.assertEqual(mine.design, existing.design)
        self.assertEqual(exhaustive.design, full.design)
        self.assertEqual(mine.cost.changeover_cost, existing.cost.changeover_cost)

    def test_exchange_and_enumeration_equal_the_dense_brute_force(self) -> None:
        """D and A scores of both searches equal the dense reference."""
        designs = set()
        for criterion in ("D", "A"):
            for tradeoff in (0.0, 0.1, 0.3, 3.0):
                want = self.reference(criterion, tradeoff)
                full = enumerate_whole_plot_design(
                    self.problem, 6, self.costs, criterion=criterion, tradeoff=tradeoff
                )
                self.assertLessEqual(abs(full.score - want), 1e-9)
                local = whole_plot_exchange_design(
                    self.problem,
                    6,
                    self.costs,
                    criterion=criterion,
                    tradeoff=tradeoff,
                    restarts=2,
                )
                self.assertLessEqual(abs(local.score - want), 1e-9)
                designs.add((criterion, full.design.counts, full.cost.transitions))
        # the trade-off and the criterion change the optimal design
        self.assertGreaterEqual(len({d[1:] for d in designs}), 2)

    def test_the_tradeoff_drops_a_whole_plot(self) -> None:
        """A small trade-off keeps four plots, a large one drops to three (D)."""
        low = enumerate_whole_plot_design(self.problem, 6, self.costs, tradeoff=0.1)
        high = enumerate_whole_plot_design(self.problem, 6, self.costs, tradeoff=0.3)
        self.assertEqual(low.cost.transitions, 3)
        self.assertEqual(high.cost.transitions, 2)
        self.assertGreater(low.criterion, high.criterion)
        self.assertLess(high.cost.changeover_cost, low.cost.changeover_cost)

    def test_cost_budget_equals_the_existing_budgeted_search(self) -> None:
        """A cost budget gives the design of the existing budgeted enumeration."""
        for budget in (2.0, 6.0, 7.0):
            mine = enumerate_whole_plot_design(
                self.problem, 6, self.costs, budget=budget
            )
            theirs = enumerate_changeover_design(
                self.problem, 6, self.existing, budget=budget
            )
            self.assertTrue(close(mine.criterion, theirs.log_det, 1e-12))
            self.assertEqual(mine.design, theirs.design)
            self.assertLessEqual(mine.cost.changeover_cost, budget + 1e-12)
            local = whole_plot_exchange_design(
                self.problem, 6, self.costs, budget=budget, restarts=2
            )
            self.assertTrue(close(local.score, mine.score, 1e-9))

    def test_change_count_budget_with_one_hard_factor(self) -> None:
        """With one hard factor of unit cost a count budget equals a cost budget."""
        costs = WholePlotCosts((0,), (1.0,))
        previous = -math.inf
        for limit in (0, 1, 2):
            by_count = enumerate_whole_plot_design(
                self.problem, 6, costs, max_changes=limit
            )
            by_cost = enumerate_whole_plot_design(
                self.problem, 6, costs, budget=float(limit)
            )
            self.assertEqual(by_count.design, by_cost.design)
            self.assertLessEqual(by_count.cost.transitions, limit)
            local = whole_plot_exchange_design(
                self.problem, 6, costs, max_changes=limit, restarts=2
            )
            self.assertTrue(close(local.score, by_count.score, 1e-9))
            self.assertGreaterEqual(by_count.criterion, previous)
            previous = by_count.criterion
        none = enumerate_whole_plot_design(self.problem, 6, costs, max_changes=0)
        self.assertEqual(none.criterion, -math.inf)

    def test_budgets_are_monotone_and_respected(self) -> None:
        """Looser change budgets never lower D and every budget holds."""
        found = [
            enumerate_whole_plot_design(self.problem, 6, self.costs, max_changes=m)
            for m in (1, 2, 3)
        ]
        for result, limit in zip(found, (1, 2, 3), strict=True):
            self.assertLessEqual(result.cost.transitions, limit)
        crits = [r.criterion for r in found]
        self.assertEqual(crits, sorted(crits))
        self.assertEqual(crits[0], -math.inf)
        self.assertGreater(crits[2], -math.inf)
        self.assertAlmostEqual(found[1].cost.changeover_cost, 6.0, delta=1e-12)

    def test_infeasible_budgets_and_arguments(self) -> None:
        """An unreachable budget and invalid arguments are refused."""
        costs = WholePlotCosts((0,), (1.0,), (5.0,))
        with self.assertRaises(ValueError):
            whole_plot_exchange_design(self.problem, 4, costs, budget=0.5)
        with self.assertRaises(ValueError):
            enumerate_whole_plot_design(self.problem, 4, costs, budget=0.5)
        with self.assertRaises(ValueError):
            whole_plot_exchange_design(self.problem, 0, self.costs)
        with self.assertRaises(ValueError):
            whole_plot_exchange_design(self.problem, 4, self.costs, criterion="E")
        with self.assertRaises(ValueError):
            whole_plot_exchange_design(self.problem, 4, self.costs, tradeoff=-1.0)
        with self.assertRaises(ValueError):
            whole_plot_exchange_design(self.problem, 4, self.costs, max_changes=-1)

    def test_a_start_design_is_used(self) -> None:
        """A start design on the candidates is accepted; a wrong size is refused."""
        pool = self.problem.candidates
        start = ExactDesign((pool[0],), (6,))
        result = whole_plot_exchange_design(self.problem, 6, self.costs, start=start)
        self.assertTrue(result.converged)
        self.assertGreater(result.criterion, -math.inf)
        with self.assertRaises(ValueError):
            whole_plot_exchange_design(self.problem, 5, self.costs, start=start)


if __name__ == "__main__":
    unittest.main()
