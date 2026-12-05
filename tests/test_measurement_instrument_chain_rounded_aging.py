"""Tests for the aging model fitted from readings rounded to a step.

No roadmap fixture carries these numbers (work package 04 asks for the
feature without values), so no test name has an ``FX-`` prefix. The oracles
are recomputed in the tests by routes that are independent of the code under
test:

- the cell probabilities against ``statistics.NormalDist`` differences and
  composite Simpson integration of the density, and a complete enumeration of
  the codes of a short record that must sum to one;
- the analytic score and Hessian against central differences of the
  log-likelihood (and of the score);
- the maximum against a three-dimensional likelihood grid, the standard errors
  against second differences of the log-likelihood;
- the unrounded fit against the normal equations solved by Gauss-Jordan
  elimination and against the Kalman filter of the aging model at zero process
  variance with a diffuse prior;
- the limit of a vanishing step against the midpoint expansion of the cell
  probability and a bound on the shift of a least-squares estimate that
  follows from the size of the rounding error;
- a seeded study of the bias and of the coverage of the Wald intervals.

References:
    [REF-JCGM-100-2008], [EQ-MEAS-INST-022].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence
from statistics import NormalDist

from uncertis.measurement import (
    AgingModel,
    StateProcess,
    aging_filter,
    fit_rounded_aging,
    least_squares_aging,
    quantize_readings,
    rounded_aging_derivatives,
    rounded_aging_log_likelihood,
    rounded_aging_study,
)

N = 40
TIMES = [0.5 * k for k in range(N)]
INPUTS = [1.0 + 0.37 * ((7 * k) % 11) for k in range(N)]
TRUTH = (2.0, -0.01, 0.3)
STEP = 1.0


def readings(seed: int = 1, truth: Sequence[float] = TRUTH) -> list[float]:
    """Return one simulated unrounded record of the aging model."""
    rng = random.Random(seed)
    return [
        x * (truth[0] + truth[1] * t) + truth[2] * rng.gauss(0.0, 1.0)
        for x, t in zip(INPUTS, TIMES, strict=True)
    ]


def gauss_jordan_solve(a: Sequence[Sequence[float]], b: Sequence[float]) -> list[float]:
    """Solve ``a x = b`` by Gauss-Jordan elimination with partial pivoting."""
    n = len(a)
    aug = [list(map(float, a[i])) + [float(b[i])] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(aug[r][c]))
        aug[c], aug[p] = aug[p], aug[c]
        aug[c] = [v / aug[c][c] for v in aug[c]]
        for r in range(n):
            if r != c:
                f = aug[r][c]
                aug[r] = [u - f * v for u, v in zip(aug[r], aug[c], strict=True)]
    return [row[n] for row in aug]


def invert(a: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the inverse of a small matrix column by column."""
    n = len(a)
    cols = [gauss_jordan_solve(a, [float(i == j) for i in range(n)]) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def normal_equations(ys: Sequence[float]) -> tuple[float, float, float]:
    """Return ``(s0, rate, sd)`` of the least-squares fit by the normal equations."""
    rows = [(x, x * t) for x, t in zip(INPUTS, TIMES, strict=True)]
    a = [[sum(r[i] * r[j] for r in rows) for j in range(2)] for i in range(2)]
    b = [sum(r[i] * y for r, y in zip(rows, ys, strict=True)) for i in range(2)]
    s0, rate = gauss_jordan_solve(a, b)
    rss = sum(
        (y - (r[0] * s0 + r[1] * rate)) ** 2 for r, y in zip(rows, ys, strict=True)
    )
    return s0, rate, math.sqrt(rss / len(ys))


def log_lik_by_cdf(
    codes: Sequence[int], step: float, s0: float, rate: float, sd: float
) -> float:
    """Return the log-likelihood from ``NormalDist`` cell differences."""
    total = 0.0
    for t, x, c in zip(TIMES, INPUTS, codes, strict=True):
        dist = NormalDist(x * (s0 + rate * t), sd)
        total += math.log(dist.cdf((c + 0.5) * step) - dist.cdf((c - 0.5) * step))
    return total


def second_difference(
    value: Callable[[Sequence[float]], float],
    point: Sequence[float],
    i: int,
    j: int,
    hi: float,
    hj: float,
) -> float:
    """Return the second difference of ``value`` in coordinates ``i`` and ``j``."""

    def at(a: int, b: int) -> float:
        """Return the value at a signed offset in the two coordinates."""
        p = list(point)
        p[i] += a * hi
        p[j] += b * hj
        return value(p)

    if i == j:
        return (at(1, 0) - 2 * value(point) + at(-1, 0)) / hi**2
    return (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / (4 * hi * hj)


def simpson(f: object, lo: float, hi: float, panels: int = 2000) -> float:
    """Return the composite Simpson integral of ``f`` over ``[lo, hi]``."""
    h = (hi - lo) / panels
    g = f  # type: ignore[assignment]
    total = g(lo) + g(hi)  # type: ignore[operator]
    for i in range(1, panels):
        total += (4.0 if i % 2 else 2.0) * g(lo + i * h)  # type: ignore[operator]
    return total * h / 3.0


class TestIntervalLikelihood(unittest.TestCase):
    """The interval likelihood, its score and its observed information."""

    def setUp(self) -> None:
        """Round one record to codes of the step."""
        self.y = readings()
        self.codes = quantize_readings([self.y], STEP)[0]

    def test_log_likelihood_equals_normal_distribution_differences(self) -> None:
        """Cell probabilities equal ``NormalDist`` differences at 1e-9 (relative).

        The difference of two distribution functions has an absolute error of
        1e-16, which is 1e-12 of a cell of probability 1e-4: the tolerance is
        that of the oracle, not of the code (Simpson check below).
        """
        for point in ((2.0, -0.01, 0.3), (1.9, -0.012, 0.45), (2.2, 0.0, 0.2)):
            got = rounded_aging_log_likelihood(TIMES, INPUTS, self.codes, STEP, *point)
            want = log_lik_by_cdf(self.codes, STEP, *point)
            self.assertLessEqual(abs(got - want), 1e-9 * abs(want))

    def test_cell_probability_equals_simpson_integration(self) -> None:
        """One cell equals the integral of the normal density over the cell."""
        s0, rate, sd = 2.1, -0.02, 0.35
        codes = list(self.codes)
        base = rounded_aging_log_likelihood(TIMES, INPUTS, codes, STEP, s0, rate, sd)
        for k in (0, 7, 23):
            shifted = list(codes)
            shifted[k] += 1
            other = rounded_aging_log_likelihood(
                TIMES, INPUTS, shifted, STEP, s0, rate, sd
            )
            mu = INPUTS[k] * (s0 + rate * TIMES[k])

            def density(v: float, mu: float = mu) -> float:
                """Return the normal density with the mean of reading k."""
                return math.exp(-0.5 * ((v - mu) / sd) ** 2) / (
                    sd * math.sqrt(2 * math.pi)
                )

            p0 = simpson(density, (codes[k] - 0.5) * STEP, (codes[k] + 0.5) * STEP)
            p1 = simpson(density, (shifted[k] - 0.5) * STEP, (shifted[k] + 0.5) * STEP)
            # the change of the log-likelihood is log(p1 / p0)
            self.assertLessEqual(abs((other - base) - math.log(p1 / p0)), 1e-9)

    def test_probabilities_of_all_codes_sum_to_one(self) -> None:
        """Enumerating the codes of a three-reading record gives total mass one."""
        times, inputs = [0.0, 1.0, 2.0], [0.4, 0.7, 1.0]
        step, point = 0.5, (1.0, 0.05, 0.3)
        codes = range(-6, 12)
        total = math.fsum(
            math.exp(rounded_aging_log_likelihood(times, inputs, c, step, *point))
            for c in itertools.product(codes, repeat=3)
        )
        self.assertLessEqual(abs(total - 1.0), 1e-12)

    def test_score_equals_central_differences(self) -> None:
        """The analytic score equals central differences of the log-likelihood."""
        for point in ((2.0, -0.01, 0.3), (1.8, 0.01, 0.5)):
            score, _ = rounded_aging_derivatives(
                TIMES, INPUTS, self.codes, STEP, *point
            )
            for i in range(3):
                h = 1e-6 * (1.0 + abs(point[i]))
                up, dn = list(point), list(point)
                up[i] += h
                dn[i] -= h
                fd = (
                    rounded_aging_log_likelihood(TIMES, INPUTS, self.codes, STEP, *up)
                    - rounded_aging_log_likelihood(TIMES, INPUTS, self.codes, STEP, *dn)
                ) / (2 * h)
                self.assertLessEqual(abs(score[i] - fd), 1e-6 * (1.0 + abs(fd)))

    def test_hessian_equals_differences_of_the_score_and_of_the_value(self) -> None:
        """The Hessian equals differences of the score and second differences."""
        point = (2.0, -0.01, 0.3)
        _, hess = rounded_aging_derivatives(TIMES, INPUTS, self.codes, STEP, *point)
        scale = max(abs(v) for row in hess for v in row)
        for i in range(3):
            h = 1e-6 * (1.0 + abs(point[i]))
            up, dn = list(point), list(point)
            up[i] += h
            dn[i] -= h
            s_up, _ = rounded_aging_derivatives(TIMES, INPUTS, self.codes, STEP, *up)
            s_dn, _ = rounded_aging_derivatives(TIMES, INPUTS, self.codes, STEP, *dn)
            for j in range(3):
                fd = (s_up[j] - s_dn[j]) / (2 * h)
                self.assertLessEqual(abs(hess[j][i] - fd), 1e-6 * scale)

        # second differences of the value, different route and different step
        def value(p: Sequence[float]) -> float:
            """Return the log-likelihood at ``p``."""
            return rounded_aging_log_likelihood(TIMES, INPUTS, self.codes, STEP, *p)

        for i in range(3):
            for j in range(i, 3):
                hi = 2e-4 * (1.0 + abs(point[i]))
                hj = 2e-4 * (1.0 + abs(point[j]))

                fd2 = second_difference(value, point, i, j, hi, hj)
                self.assertLessEqual(abs(hess[i][j] - fd2), 1e-4 * scale)

    def test_invalid_records_are_refused(self) -> None:
        """Short, mismatched, non-finite records and a bad step or sd are refused."""
        with self.assertRaises(ValueError):
            rounded_aging_log_likelihood(TIMES[:2], INPUTS[:2], [0, 1], 1.0, 1, 0, 1)
        with self.assertRaises(ValueError):
            rounded_aging_log_likelihood(TIMES, INPUTS[:-1], self.codes, 1.0, 1, 0, 1)
        with self.assertRaises(ValueError):
            rounded_aging_log_likelihood(TIMES, INPUTS, self.codes, 0.0, 1, 0, 1)
        with self.assertRaises(ValueError):
            rounded_aging_log_likelihood(TIMES, INPUTS, self.codes, 1.0, 1, 0, 0.0)
        with self.assertRaises(ValueError):
            rounded_aging_derivatives(TIMES, INPUTS, self.codes, 1.0, 1, 0, -1.0)
        with self.assertRaises(ValueError):
            least_squares_aging([1.0] * N, INPUTS, self.y)  # all times equal


class TestFit(unittest.TestCase):
    """The maximum, its standard errors and the fixed-noise fit."""

    @classmethod
    def setUpClass(cls) -> None:
        """Fit one rounded record."""
        cls.y = readings()
        cls.codes = quantize_readings([cls.y], STEP)[0]
        cls.fit = fit_rounded_aging(TIMES, INPUTS, cls.codes, STEP)

    def value(self, p: Sequence[float]) -> float:
        """Return the log-likelihood at ``p``."""
        return rounded_aging_log_likelihood(TIMES, INPUTS, self.codes, STEP, *p)

    def test_fit_converges_with_zero_score(self) -> None:
        """The fit converges, ends off the boundary, and its score is zero."""
        f = self.fit
        self.assertTrue(f.converged)
        self.assertEqual(f.boundary, "none")
        self.assertFalse(f.sd_fixed)
        score, _ = rounded_aging_derivatives(
            TIMES, INPUTS, self.codes, STEP, f.s0, f.rate, f.sd
        )
        _, hess = rounded_aging_derivatives(
            TIMES, INPUTS, self.codes, STEP, f.s0, f.rate, f.sd
        )
        for i in range(3):
            self.assertLessEqual(abs(score[i]), 1e-8 * abs(hess[i][i]) ** 0.5)
        self.assertLessEqual(
            abs(f.log_likelihood - self.value((f.s0, f.rate, f.sd))), 1e-12
        )

    def test_no_grid_point_beats_the_fit(self) -> None:
        """No point of a 7 x 7 x 7 grid of +-3 standard errors is higher."""
        f = self.fit
        axes = [
            [c + k * se for k in (-3, -2, -1, 0, 1, 2, 3)]
            for c, se in zip((f.s0, f.rate, f.sd), f.standard_errors, strict=True)
        ]
        best = max((self.value(p), p) for p in itertools.product(*axes))
        self.assertLessEqual(best[0], f.log_likelihood + 1e-12)
        self.assertEqual(best[1], (f.s0, f.rate, f.sd))
        # the fit is also higher than every one-dimensional move of 1e-4
        for i in range(3):
            for sign in (1, -1):
                p = [f.s0, f.rate, f.sd]
                p[i] += sign * 1e-4 * (1.0 + abs(p[i]))
                self.assertLess(self.value(p), f.log_likelihood)

    def test_standard_errors_equal_second_differences_of_the_value(self) -> None:
        """The covariance is the inverse of minus the second-difference Hessian."""
        f = self.fit
        point = (f.s0, f.rate, f.sd)
        info = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(i, 3):
                hi = 1e-3 * f.standard_errors[i]
                hj = 1e-3 * f.standard_errors[j]

                d2 = second_difference(self.value, point, i, j, hi, hj)
                info[i][j] = info[j][i] = -d2
        cov = invert(info)
        for i in range(3):
            self.assertLessEqual(
                abs(math.sqrt(cov[i][i]) - f.standard_errors[i]),
                1e-4 * f.standard_errors[i],
            )
        self.assertEqual(len(f.covariance), 3)

    def test_fixed_noise_fit(self) -> None:
        """With ``sd`` given the fit has two parameters and a two-by-two covariance."""
        for sd in (0.25, 0.5):
            f = fit_rounded_aging(TIMES, INPUTS, self.codes, STEP, sd=sd)
            self.assertTrue(f.converged)
            self.assertTrue(f.sd_fixed)
            self.assertEqual(f.sd, sd)
            self.assertEqual(len(f.standard_errors), 2)
            score, hess = rounded_aging_derivatives(
                TIMES, INPUTS, self.codes, STEP, f.s0, f.rate, sd
            )
            self.assertLessEqual(abs(score[0]), 1e-7)
            self.assertLessEqual(abs(score[1]), 1e-7)
            block = [[-hess[i][j] for j in range(2)] for i in range(2)]
            cov = invert(block)
            for i in range(2):
                self.assertLessEqual(
                    abs(f.covariance[i][i] - cov[i][i]), 1e-9 * cov[i][i]
                )
            # a grid in the two parameters
            for da, db in itertools.product((-2, -1, 0, 1, 2), repeat=2):
                p = (
                    f.s0 + da * f.standard_errors[0],
                    f.rate + db * f.standard_errors[1],
                    sd,
                )
                self.assertLessEqual(self.value(p), f.log_likelihood + 1e-12)

    def test_boundary_when_every_cell_contains_the_line(self) -> None:
        """Codes that lie on the line give a likelihood that grows as ``sd`` falls."""
        times = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        inputs = [1.0, 2.0, 1.5, 2.5, 1.0, 2.0]
        step = 4.0  # every reading of the line s0 = 0.3, r = 0 sits in cell 0
        codes = [0] * 6
        fit = fit_rounded_aging(times, inputs, codes, step)
        self.assertFalse(fit.converged)
        self.assertEqual(fit.boundary, "noise")
        self.assertEqual(fit.covariance, ())
        self.assertEqual(fit.standard_errors, ())
        self.assertGreater(fit.log_likelihood, -1e-10)

    def test_start_and_options_are_checked(self) -> None:
        """A start of the wrong length or a non-positive sd is refused."""
        with self.assertRaises(ValueError):
            fit_rounded_aging(TIMES, INPUTS, self.codes, STEP, start=(1.0, 0.0))
        with self.assertRaises(ValueError):
            fit_rounded_aging(TIMES, INPUTS, self.codes, STEP, sd=0.0)
        started = fit_rounded_aging(
            TIMES, INPUTS, self.codes, STEP, start=(1.5, 0.02, 0.6)
        )
        self.assertLessEqual(abs(started.s0 - self.fit.s0), 1e-8)
        self.assertLessEqual(abs(started.sd - self.fit.sd), 1e-8)


class TestUnroundedFit(unittest.TestCase):
    """The least-squares fit and its link to the stochastic aging model."""

    def test_least_squares_equals_the_normal_equations(self) -> None:
        """The closed form equals Gauss-Jordan on ``X'X`` at 1e-12 (relative)."""
        y = readings()
        fit = least_squares_aging(TIMES, INPUTS, y)
        s0, rate, sd = normal_equations(y)
        self.assertLessEqual(abs(fit.s0 - s0), 1e-12 * abs(s0))
        self.assertLessEqual(abs(fit.rate - rate), 1e-12 * abs(rate))
        self.assertLessEqual(abs(fit.sd - sd), 1e-12 * sd)
        rows = [(x, x * t) for x, t in zip(INPUTS, TIMES, strict=True)]
        xtx = [[sum(r[i] * r[j] for r in rows) for j in range(2)] for i in range(2)]
        inv = invert(xtx)
        for got, want in zip(
            fit.covariance, (inv[0][0], inv[0][1], inv[1][1]), strict=True
        ):
            self.assertLessEqual(abs(got - sd**2 * want), 1e-12 * sd**2 * abs(want))
        dist_ll = sum(
            math.log(NormalDist(x * (s0 + rate * t), sd).pdf(v))
            for t, x, v in zip(TIMES, INPUTS, y, strict=True)
        )
        self.assertLessEqual(abs(fit.log_likelihood - dist_ll), 1e-10)

    def test_least_squares_equals_the_filter_at_zero_process_variance(self) -> None:
        """The deterministic aging filter with a diffuse prior gives the same fit."""
        y = readings()
        fit = least_squares_aging(TIMES, INPUTS, y)
        model = AgingModel(StateProcess(0.0), StateProcess(0.0), fit.sd)
        res = aging_filter(TIMES, INPUTS, y, model, (0.0, 0.0), (1e10, 0.0, 1e10))
        last = TIMES[-1]
        s_last = fit.s0 + fit.rate * last
        v_last = (
            fit.covariance[0]
            + 2 * last * fit.covariance[1]
            + last**2 * fit.covariance[2]
        )
        self.assertLessEqual(abs(res.means[-1][0] - s_last), 1e-6 * abs(s_last))
        self.assertLessEqual(abs(res.means[-1][1] - fit.rate), 1e-6 * abs(fit.rate))
        self.assertLessEqual(abs(res.covariances[-1][0] - v_last), 1e-6 * v_last)

    def test_fit_tends_to_the_unrounded_fit_as_the_step_goes_to_zero(self) -> None:
        """Against ``h c`` the gap of ``(s0, r)`` is ``O(h^4)``, of ``sd`` ``O(h^2)``.

        At the least-squares point the score of ``(s0, r)`` of the ``h^2``
        term of the midpoint expansion is zero (normal equations), so their
        gap is of order ``h^4``; ``sd`` keeps the order ``h^2``.
        """
        y = readings()
        gaps = []
        for h in (0.4, 0.2, 0.1, 0.05, 0.025):
            codes = quantize_readings([y], h)[0]
            fit = fit_rounded_aging(TIMES, INPUTS, codes, h)
            ls = least_squares_aging(TIMES, INPUTS, [h * c for c in codes])
            gaps.append(
                (abs(fit.s0 - ls.s0), abs(fit.rate - ls.rate), abs(fit.sd - ls.sd))
            )
        for a, b in zip(gaps, gaps[1:], strict=False):
            self.assertGreater(a[0] / b[0], 8.0)
            self.assertGreater(a[1] / b[1], 8.0)
            self.assertGreater(a[2] / b[2], 3.5)
        self.assertLess(gaps[-1][0], 1e-7)
        self.assertLess(gaps[-1][2], 2e-4)

    def test_fit_stays_within_the_rounding_bound_of_the_unrounded_fit(self) -> None:
        """The gap to the unrounded fit is below the bound of a rounding of ``h/2``."""
        y = readings()
        raw = least_squares_aging(TIMES, INPUTS, y)
        rows = [(x, x * t) for x, t in zip(INPUTS, TIMES, strict=True)]
        xtx = [[sum(r[i] * r[j] for r in rows) for j in range(2)] for i in range(2)]
        inv = invert(xtx)
        # row i of (X'X)^-1 X' ; the shift of coordinate i is at most (h/2) times
        # the sum of the absolute entries of that row
        l1 = [
            sum(abs(sum(inv[i][j] * r[j] for j in range(2))) for r in rows)
            for i in range(2)
        ]
        previous = math.inf
        for h in (0.1, 0.01, 0.001, 0.0001):
            codes = quantize_readings([y], h)[0]
            fit = fit_rounded_aging(TIMES, INPUTS, codes, h)
            self.assertLessEqual(abs(fit.s0 - raw.s0), 0.5 * h * l1[0] + 1e-9)
            self.assertLessEqual(abs(fit.rate - raw.rate), 0.5 * h * l1[1] + 1e-9)
            self.assertLessEqual(abs(fit.sd - raw.sd), 0.5 * h + 1e-9)
            gap = abs(fit.sd - raw.sd)
            self.assertLess(gap, previous * 2.0 + 1e-12)
            previous = gap
        self.assertLess(previous, 1e-4)

    def test_log_likelihood_follows_the_midpoint_expansion(self) -> None:
        """``l - n log h`` less the ``h c`` density is ``h^2 sum(z^2-1)/(24 sd^2)``."""
        y = readings()
        s0, rate, sd = 2.0, -0.01, 0.3
        for h in (0.02, 0.01):
            codes = quantize_readings([y], h)[0]
            exact = rounded_aging_log_likelihood(TIMES, INPUTS, codes, h, s0, rate, sd)
            density = 0.0
            coefficient = 0.0
            for t, x, c in zip(TIMES, INPUTS, codes, strict=True):
                z = (h * c - x * (s0 + rate * t)) / sd
                density += -0.5 * z * z - math.log(sd * math.sqrt(2 * math.pi))
                coefficient += (z * z - 1.0) / (24.0 * sd**2)
            diff = exact - len(codes) * math.log(h) - density
            self.assertLessEqual(
                abs(diff - h * h * coefficient), 1e-2 * h * h * abs(coefficient)
            )


class TestStudy(unittest.TestCase):
    """The seeded bias and coverage study."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run the study once: 300 records of 40 readings, step 1, sd 0.3."""
        cls.study = rounded_aging_study(TIMES, INPUTS, TRUTH, STEP, 300, seed=5)
        cls.by_name = {s.name: s for s in cls.study.summaries}

    def test_study_is_reproducible(self) -> None:
        """The same seed gives the same study."""
        again = rounded_aging_study(TIMES, INPUTS, TRUTH, STEP, 20, seed=9)
        twice = rounded_aging_study(TIMES, INPUTS, TRUTH, STEP, 20, seed=9)
        self.assertEqual(again, twice)

    def test_naive_noise_estimate_is_inflated_by_the_rounding(self) -> None:
        """The naive ``sd`` is too large by about ``sqrt(sd^2 + h^2/12) - sd``."""
        naive, raw = self.by_name["naive"], self.by_name["unrounded"]
        self.assertEqual(naive.records, 300)
        excess = naive.bias[2] - raw.bias[2]
        classical = math.sqrt(TRUTH[2] ** 2 + STEP**2 / 12.0) - TRUTH[2]
        self.assertGreater(naive.bias[2], 20.0 * naive.bias_se[2])
        self.assertLessEqual(abs(excess - classical), 0.015)
        self.assertLess(naive.coverage[2], 0.35)

    def test_naive_gain_and_rate_are_biased_and_the_interval_fit_is_not(self) -> None:
        """The naive ``s0`` and rate bias exceed 3 SE; the interval fit's do not."""
        naive, interval = self.by_name["naive"], self.by_name["interval"]
        for i in (0, 1):
            self.assertGreater(abs(naive.bias[i]), 3.0 * naive.bias_se[i])
            self.assertLess(abs(interval.bias[i]), 3.0 * interval.bias_se[i])

    def test_interval_fit_noise_estimate_matches_the_unrounded_one(self) -> None:
        """The interval ``sd`` bias is that of the unrounded fit within 4 SE."""
        interval, raw = self.by_name["interval"], self.by_name["unrounded"]
        se = math.hypot(interval.bias_se[2], raw.bias_se[2])
        self.assertLessEqual(abs(interval.bias[2] - raw.bias[2]), 4.0 * se)
        self.assertEqual(self.study.failures, 0)
        self.assertEqual(interval.records, 300)

    def test_coverage_of_gain_and_rate(self) -> None:
        """Wald intervals of ``s0`` and rate cover within 3 SE of 0.9."""
        for name in ("unrounded", "interval"):
            s = self.by_name[name]
            for i in (0, 1):
                self.assertLessEqual(
                    abs(s.coverage[i] - self.study.level), 3.0 * s.coverage_se[i]
                )
        self.assertGreater(self.by_name["interval"].coverage[2], 0.75)

    def test_study_arguments_are_checked(self) -> None:
        """Invalid arguments raise ``ValueError``."""
        with self.assertRaises(ValueError):
            rounded_aging_study(TIMES, INPUTS, (2.0, 0.0, 0.0), 1.0, 5)
        with self.assertRaises(ValueError):
            rounded_aging_study(TIMES, INPUTS, TRUTH, 1.0, 1)
        with self.assertRaises(ValueError):
            rounded_aging_study(TIMES, INPUTS, TRUTH, 1.0, 5, level=1.5)


if __name__ == "__main__":
    unittest.main()
