"""Tests for the quasi-Monte Carlo, control-variate and importance-sampling studies.

Research direction R-C of the measurement roadmap (ADR-0229), experimental and
with no novelty claim. The roadmap has no fixture for these estimators, so
every expected number is an analytic value recomputed here without the code
under test (the Gaussian moments of ``exp(a z)``, the moments of the gain
integrand of a scalar design worked out by hand from ``E z^2 = 1``,
``E z^4 = 3``, the normal density ratio from ``NormalDist.pdf``), the
library's own closed-form gain, or a seeded Monte Carlo check within a few
standard errors. Measured error ratios are reported as measurements at the
stated budget and seeds, never as rates.

References:
    [EQ-MEAS-DES-036], [EQ-MEAS-DES-037], [EQ-MEAS-DES-038],
    [EQ-MEAS-DES-039], [EQ-MEAS-DES-040].

"""

from __future__ import annotations

import math
import statistics
import unittest
from statistics import NormalDist

from uncertis.core.random_streams import RandomStream
from uncertis.inverse.filtering.particle import effective_sample_size
from uncertis.measurement.design import (
    MeasurementAwareDesignProblem,
    control_variate_normal_mean,
    exact_design_information_gain,
    gain_integrand,
    importance_sampling_normal_mean,
    optimal_control_variate,
    plain_normal_mean,
    randomized_qmc_normal_mean,
    reduction_error_study,
)


class Checks(unittest.TestCase):
    """Assertions against a relative tolerance and a few standard errors."""

    def assertRel(self, actual: float, expected: float, rel: float = 1e-12) -> None:
        """Assert a relative agreement.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - expected),
            rel * max(1.0, abs(expected)),
            msg=f"{actual} vs {expected}",
        )

    def assertWithin(
        self, actual: float, expected: float, mcse: float, k: float = 4.0
    ) -> None:
        """Assert agreement within ``k`` Monte Carlo standard errors.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - expected), k * mcse, msg=f"{actual} vs {expected} ({mcse})"
        )


def exp_sum(a: float):  # type: ignore[no-untyped-def]
    """Return ``z -> exp(a * sum(z))``, whose normal mean is ``exp(a^2 d / 2)``.

    References:
        [EQ-MEAS-DES-036]. Evaluates the integrand ``exp(a sum z)``.

    """

    def function(z: tuple[float, ...]) -> float:
        """Return ``exp(a sum z)``.

        References:
            [EQ-MEAS-DES-036].

        """
        return math.exp(a * sum(z))

    return function


def scalar_gain(prior: float, noise: float):  # type: ignore[no-untyped-def]
    """Return the integrand of the scalar design ``y = theta + e``.

    References:
        [EQ-MEAS-DES-039].

    """
    return gain_integrand([[1.0]], [noise], [[prior]])


class GainIntegrandTests(Checks):
    """The exact-inner outer integrand of the gain."""

    def test_exact_equals_library_closed_form_with_offset(self) -> None:
        """ORACLE-GAIN-EXACT: the integrand's mean is the library closed form."""
        problem = MeasurementAwareDesignProblem(
            ((0.0,), (1.0,), (2.0,)),
            lambda x: (1.0, x[0]),
            lambda x: 0.5 + 0.1 * x[0],
        )
        runs = [(0.0,), (1.0,), (2.0,), (2.0,)]
        rows = [(1.0, x[0]) for x in runs]
        variances = [0.5 + 0.1 * x[0] for x in runs]
        prior = ((2.0, 0.3), (0.3, 1.0))
        for offset in (0.0, 0.3):
            integrand = gain_integrand(rows, variances, prior, offset_variance=offset)
            library = exact_design_information_gain(
                problem, runs, prior, offset_variance=offset
            ).physics_only
            self.assertRel(integrand.exact, library)
            self.assertEqual(integrand.dimension, 2 + 4)

    def test_scalar_exact_is_half_log_one_plus_ratio(self) -> None:
        """ORACLE-GAIN-SCALAR: ``E g = 0.5 ln(1 + s / r)`` for ``y = theta + e``."""
        integrand = scalar_gain(4.0, 0.5)
        self.assertRel(integrand.exact, 0.5 * math.log(1.0 + 4.0 / 0.5))

    def test_scalar_integrand_value_by_hand(self) -> None:
        """ORACLE-GAIN-POINT: ``g(z)`` at one point against the hand formula."""
        s, r = 4.0, 0.5
        z_theta, z_error = 0.3, -0.7
        y = math.sqrt(s) * z_theta + math.sqrt(r) * z_error
        expected = (
            0.5 * y * y / (s + r) - 0.5 * z_error**2 + 0.5 * math.log((s + r) / r)
        )
        integrand = scalar_gain(s, r)
        self.assertRel(integrand.function((z_theta, z_error)), expected)
        self.assertRel(
            integrand.controls[0]((z_theta, z_error)), 0.5 * (z_theta**2 - 1)
        )
        self.assertRel(
            integrand.controls[1]((z_theta, z_error)), 0.5 * (z_error**2 - 1)
        )

    def test_mean_is_exact_gain_within_mcse(self) -> None:
        """ORACLE-GAIN-MC: plain Monte Carlo of ``g`` covers the closed form."""
        integrand = scalar_gain(4.0, 0.5)
        estimate = plain_normal_mean(integrand.function, 2, 20000, seed=3)
        self.assertWithin(estimate.value, integrand.exact, estimate.standard_error)

    def test_scalar_variance_is_prior_share(self) -> None:
        """ORACLE-GAIN-VARIANCE: ``Var g = s / (s + r)`` by hand moments."""
        s, r = 4.0, 0.5
        integrand = scalar_gain(s, r)
        draws = _draws(7, 2, 40000)
        values = [integrand.function(z) for z in draws]
        variance = statistics.variance(values)
        c2 = s / (s + r)
        # Var of a sample variance: (m4 - var^2) / N with m4 the fourth moment.
        mean = statistics.fmean(values)
        m4 = statistics.fmean([(v - mean) ** 4 for v in values])
        mcse = math.sqrt((m4 - variance**2) / len(values))
        self.assertWithin(variance, c2, mcse)

    def test_invalid_arguments(self) -> None:
        """Shapes, variances and the offset are validated."""
        with self.assertRaises(ValueError):
            gain_integrand([[1.0]], [0.0], [[1.0]])
        with self.assertRaises(ValueError):
            gain_integrand([[1.0]], [1.0, 1.0], [[1.0]])
        with self.assertRaises(ValueError):
            gain_integrand([[1.0]], [1.0], [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            gain_integrand([[1.0]], [1.0], [[1.0]], offset_variance=-0.1)
        with self.assertRaises(ValueError):
            gain_integrand([[1.0]], [1.0], [[1.0]]).function((0.0,))


def _draws(seed: int, dimension: int, count: int) -> list[tuple[float, ...]]:
    """Return standard normal vectors from a stream, independent of the module.

    References:
        [EQ-MEAS-DES-036]. No mathematical equation is evaluated.

    """
    rng = RandomStream(seed).generator()
    return [tuple(rng.gauss(0.0, 1.0) for _ in range(dimension)) for _ in range(count)]


class RandomizedQmcTests(Checks):
    """Randomized quasi-Monte Carlo with an error estimate from replicates."""

    def test_exact_expectation_of_smooth_integrand(self) -> None:
        """ORACLE-EXP-SUM: ``E exp(a sum z) = exp(a^2 d / 2)`` within the SE."""
        a, d = 0.3, 3
        exact = math.exp(0.5 * a * a * d)
        for method, points in (("halton", 64), ("lattice", 61)):
            estimate = randomized_qmc_normal_mean(
                exp_sum(a), d, points, replicates=10, method=method, seed=11
            )
            self.assertEqual(estimate.evaluations, 10 * points)
            self.assertEqual(len(estimate.replicate_estimates), 10)
            self.assertWithin(estimate.value, exact, estimate.standard_error)

    def test_unbiased_and_error_estimate_calibrated_over_seeds(self) -> None:
        """ORACLE-QMC-CALIBRATION: mean over seeds is exact; ``s^2 / R`` is unbiased."""
        a, d = 0.3, 3
        exact = math.exp(0.5 * a * a * d)
        values: list[float] = []
        variances: list[float] = []
        for seed in range(40):
            estimate = randomized_qmc_normal_mean(
                exp_sum(a), d, 32, replicates=8, seed=seed
            )
            values.append(estimate.value)
            variances.append(estimate.standard_error**2)
        self.assertWithin(
            statistics.fmean(values),
            exact,
            statistics.stdev(values) / math.sqrt(len(values)),
        )
        # The mean reported variance estimates the variance of the estimate.
        observed = statistics.variance(values)
        reported = statistics.fmean(variances)
        mcse = math.hypot(
            observed * math.sqrt(2.0 / (len(values) - 1)),
            statistics.stdev(variances) / math.sqrt(len(variances)),
        )
        self.assertWithin(reported, observed, mcse)

    def test_smaller_error_than_plain_monte_carlo(self) -> None:
        """ORACLE-QMC-RATIO: RMSE ratio to plain Monte Carlo at 512 evaluations."""
        a, d = 0.3, 3
        exact = math.exp(0.5 * a * a * d)

        def plain(stream: RandomStream) -> tuple[float, float]:
            """Return plain Monte Carlo with 512 draws.

            References:
                [EQ-MEAS-DES-036].

            """
            e = plain_normal_mean(exp_sum(a), d, 512, seed=stream)
            return e.value, e.standard_error

        def halton(stream: RandomStream) -> tuple[float, float]:
            """Return 8 Halton replicates of 64 points.

            References:
                [EQ-MEAS-DES-036].

            """
            e = randomized_qmc_normal_mean(exp_sum(a), d, 64, replicates=8, seed=stream)
            return e.value, e.standard_error

        def lattice(stream: RandomStream) -> tuple[float, float]:
            """Return 8 shifted-lattice replicates of 61 points.

            References:
                [EQ-MEAS-DES-036].

            """
            e = randomized_qmc_normal_mean(
                exp_sum(a), d, 61, replicates=8, method="lattice", seed=stream
            )
            return e.value, e.standard_error

        study = reduction_error_study(
            {"mc": plain, "halton": halton, "lattice": lattice},
            exact,
            repetitions=100,
            seed=5,
        )
        self.assertLess(study.rmse_ratio("halton", "mc"), 0.6)
        self.assertLess(study.rmse_ratio("lattice", "mc"), 0.6)

    def test_invalid_arguments(self) -> None:
        """Counts, methods and callables are validated."""
        with self.assertRaises(ValueError):
            randomized_qmc_normal_mean(exp_sum(0.1), 2, 16, replicates=1)
        with self.assertRaises(ValueError):
            randomized_qmc_normal_mean(exp_sum(0.1), 2, 16, method="nope")
        with self.assertRaises(TypeError):
            randomized_qmc_normal_mean(1.0, 2, 16)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            randomized_qmc_normal_mean(exp_sum(0.1), 0, 16)


class ControlVariateTests(Checks):
    """The control-variate estimator and its closed-form variance."""

    def test_closed_form_variance_of_exponential_with_linear_control(self) -> None:
        """ORACLE-CV-EXP: ``Var(e^X - b X) = e^2 - 2 e`` at ``b = sqrt(e)``."""
        variance = math.e**2 - math.e
        result = optimal_control_variate(variance, (math.sqrt(math.e),), ((1.0,),))
        self.assertRel(result.coefficients[0], math.sqrt(math.e))
        self.assertRel(result.residual_variance, math.e**2 - 2.0 * math.e)
        self.assertRel(result.variance_ratio, (math.e**2 - 2.0 * math.e) / variance)

    def test_optimum_is_the_minimum_of_the_quadratic(self) -> None:
        """ORACLE-CV-BRUTE: a grid of coefficients never beats the closed form."""
        variance, cross, h = 2.0, 0.9, 1.3
        result = optimal_control_variate(variance, (cross,), ((h,),))
        best = min(
            variance - 2.0 * b * cross + b * b * h
            for b in (k / 100.0 for k in range(-300, 301))
        )
        self.assertLessEqual(result.residual_variance, best + 1e-15)
        self.assertLessEqual(best - result.residual_variance, h * 0.01**2)

    def test_scalar_gain_two_controls_closed_form(self) -> None:
        """ORACLE-CV-GAIN: residual variance ``s r / (s + r)^2`` from hand moments."""
        s, r = 4.0, 0.5
        c2 = s / (s + r)
        result = optimal_control_variate(
            c2, (0.5 * c2, -0.5 * c2), ((0.5, 0.0), (0.0, 0.5))
        )
        self.assertRel(result.residual_variance, s * r / (s + r) ** 2)
        self.assertRel(result.variance_ratio, r / (s + r))

    def test_estimator_variance_matches_closed_form(self) -> None:
        """ORACLE-CV-SIM: over seeds the error variance is ``(e^2 - 2e) / N``."""
        n, reps = 400, 300
        exact = math.sqrt(math.e)

        def function(z: tuple[float, ...]) -> float:
            """Return ``exp(z_0)``.

            References:
                [EQ-MEAS-DES-037].

            """
            return math.exp(z[0])

        errors: list[float] = []
        plain_errors: list[float] = []
        for seed in range(reps):
            result = control_variate_normal_mean(
                function, [lambda z: z[0]], [0.0], 1, n, seed=seed
            )
            errors.append(result.value - exact)
            plain_errors.append(result.plain_value - exact)
        cv_squares = [e * e for e in errors]
        target = (math.e**2 - 2.0 * math.e) / n
        self.assertWithin(
            statistics.fmean(cv_squares),
            target,
            statistics.stdev(cv_squares) / math.sqrt(reps),
        )
        plain_squares = [e * e for e in plain_errors]
        self.assertWithin(
            statistics.fmean(plain_squares),
            (math.e**2 - math.e) / n,
            statistics.stdev(plain_squares) / math.sqrt(reps),
        )

    def test_gain_estimator_variance_ratio_and_coverage(self) -> None:
        """ORACLE-CV-GAIN-SIM: variance ratio ``r / (s + r)`` and coverage."""
        s, r = 4.0, 0.5
        integrand = scalar_gain(s, r)
        n, reps = 400, 200
        errors: list[float] = []
        ratios: list[float] = []
        for seed in range(reps):
            result = control_variate_normal_mean(
                integrand.function,
                integrand.controls,
                integrand.control_means,
                2,
                n,
                seed=seed,
            )
            errors.append(result.value - integrand.exact)
            ratios.append(result.variance_ratio)
            self.assertEqual(len(result.coefficients), 2)
        squares = [e * e for e in errors]
        self.assertWithin(
            statistics.fmean(squares),
            s * r / (s + r) ** 2 / n,
            statistics.stdev(squares) / math.sqrt(reps),
        )
        self.assertWithin(
            statistics.fmean(ratios),
            r / (s + r),
            statistics.stdev(ratios) / math.sqrt(reps),
        )

    def test_exact_control_removes_the_error(self) -> None:
        """ORACLE-CV-EXACT: ``f = 2 h + 3`` is reproduced up to rounding."""
        result = control_variate_normal_mean(
            lambda z: 2.0 * z[0] + 3.0, [lambda z: z[0]], [0.0], 1, 50, seed=1
        )
        self.assertRel(result.value, 3.0, 1e-12)
        self.assertRel(result.coefficients[0], 2.0, 1e-12)
        self.assertLess(result.standard_error, 1e-12)

    def test_invalid_arguments(self) -> None:
        """Lengths, controls and the matrix are validated."""
        with self.assertRaises(ValueError):
            control_variate_normal_mean(lambda z: z[0], [], [], 1, 10)
        with self.assertRaises(ValueError):
            control_variate_normal_mean(
                lambda z: z[0], [lambda z: z[0]], [0.0, 0.0], 1, 10
            )
        with self.assertRaises(ValueError):
            control_variate_normal_mean(lambda z: z[0], [lambda z: z[0]], [0.0], 1, 2)
        with self.assertRaises(ValueError):
            control_variate_normal_mean(
                lambda z: z[0], [lambda z: 1.0], [1.0], 1, 10, seed=0
            )
        with self.assertRaises(ValueError):
            optimal_control_variate(0.0, (0.1,), ((1.0,),))
        with self.assertRaises(ValueError):
            optimal_control_variate(1.0, (2.0,), ((1.0,),))
        with self.assertRaises(ValueError):
            optimal_control_variate(1.0, (0.1, 0.2), ((1.0,),))


class ImportanceSamplingTests(Checks):
    """Plain and self-normalised importance sampling with the ESS."""

    def test_nominal_proposal_equals_plain_monte_carlo(self) -> None:
        """ORACLE-IS-NOMINAL: shift 0, scale 1 reproduces plain Monte Carlo."""
        function = exp_sum(0.3)
        plain = plain_normal_mean(function, 3, 500, seed=9)
        weighted = importance_sampling_normal_mean(function, 3, 500, seed=9)
        self.assertEqual(weighted.weights, (1.0,) * 500)
        self.assertRel(weighted.plain_value, plain.value)
        self.assertRel(weighted.value, plain.value)
        self.assertRel(weighted.plain_standard_error, plain.standard_error)
        self.assertEqual(weighted.effective_sample_size, 500.0)

    def test_weight_is_the_density_ratio(self) -> None:
        """ORACLE-IS-WEIGHT: ``w = phi(x) / q(x)`` against ``NormalDist.pdf``."""
        shift, scale = (0.3, -0.2), (1.2, 0.8)
        result = importance_sampling_normal_mean(
            lambda z: z[0], 2, 20, shift=shift, scale=scale, seed=4
        )
        standard = NormalDist()
        for e, w in zip(_draws(4, 2, 20), result.weights, strict=True):
            x = [m + s * v for m, s, v in zip(shift, scale, e, strict=True)]
            target = math.prod(standard.pdf(v) for v in x)
            proposal = math.prod(
                NormalDist(m, s).pdf(v) for m, s, v in zip(shift, scale, x, strict=True)
            )
            self.assertRel(w, target / proposal)

    def test_plain_form_unbiased_and_weights_average_one(self) -> None:
        """ORACLE-IS-UNBIASED: ``E f`` and ``E w = 1`` within the MCSE over seeds."""
        # f = z_0^2 + z_1 has expectation 1 under N(0, I).
        reps = 200
        plain: list[float] = []
        means: list[float] = []
        for seed in range(reps):
            result = importance_sampling_normal_mean(
                lambda z: z[0] ** 2 + z[1], 2, 500, shift=0.5, seed=seed
            )
            plain.append(result.plain_value)
            means.append(statistics.fmean(result.weights))
        self.assertWithin(
            statistics.fmean(plain), 1.0, statistics.stdev(plain) / math.sqrt(reps)
        )
        self.assertWithin(
            statistics.fmean(means), 1.0, statistics.stdev(means) / math.sqrt(reps)
        )

    def test_effective_sample_size_two_routes_and_second_moment(self) -> None:
        """ORACLE-IS-ESS: ESS against the filtering module; ``E w^2``."""
        reps, n = 200, 500
        second: list[float] = []
        for seed in range(reps):
            result = importance_sampling_normal_mean(
                lambda z: z[0], 2, n, shift=0.5, seed=seed
            )
            w = result.weights
            self.assertRel(
                result.effective_sample_size,
                sum(w) ** 2 / sum(v * v for v in w),
            )
            self.assertRel(result.effective_sample_size, effective_sample_size(w))
            self.assertLess(result.effective_sample_size, n)
            second.append(statistics.fmean([v * v for v in w]))
        self.assertWithin(
            statistics.fmean(second),
            math.exp(2 * 0.5**2),
            statistics.stdev(second) / math.sqrt(reps),
        )

    def test_self_normalised_value_and_standard_error(self) -> None:
        """ORACLE-IS-SELFNORM: close to the exact mean; SE matches the spread."""
        reps, n = 150, 1000
        errors: list[float] = []
        reported: list[float] = []
        for seed in range(reps):
            result = importance_sampling_normal_mean(
                lambda z: z[0] ** 2, 1, n, shift=0.7, scale=1.1, seed=seed
            )
            errors.append(result.value - 1.0)
            reported.append(result.standard_error**2)
        observed = statistics.fmean([e * e for e in errors])
        mcse = math.hypot(
            statistics.stdev([e * e for e in errors]) / math.sqrt(reps),
            statistics.stdev(reported) / math.sqrt(reps),
        )
        self.assertWithin(statistics.fmean(reported), observed, mcse)
        self.assertWithin(
            statistics.fmean(errors), 0.0, statistics.stdev(errors) / math.sqrt(reps)
        )

    def test_invalid_arguments(self) -> None:
        """Scales, lengths and counts are validated."""
        with self.assertRaises(ValueError):
            importance_sampling_normal_mean(lambda z: 1.0, 2, 10, scale=0.0)
        with self.assertRaises(ValueError):
            importance_sampling_normal_mean(lambda z: 1.0, 2, 10, shift=(0.0,))
        with self.assertRaises(ValueError):
            importance_sampling_normal_mean(lambda z: 1.0, 2, 1)
        with self.assertRaises(TypeError):
            importance_sampling_normal_mean(3.0, 2, 10)  # type: ignore[arg-type]


class ErrorStudyTests(Checks):
    """The error study over named estimators."""

    def test_rows_against_a_hand_computation(self) -> None:
        """ORACLE-STUDY-ROWS: bias, MCSE, RMSE and ratio from known errors."""
        errors = {"a": (0.1, -0.3, 0.2, 0.0), "b": (0.05, 0.05, -0.05, -0.05)}
        counters = {"a": 0, "b": 0}

        def make(name: str):  # type: ignore[no-untyped-def]
            """Return an estimator that replays the known errors.

            References:
                [EQ-MEAS-DES-040].

            """

            def estimator(stream: RandomStream) -> tuple[float, float]:
                """Return ``exact + error`` and a standard error of 0.2.

                References:
                    [EQ-MEAS-DES-040].

                """
                index = counters[name]
                counters[name] += 1
                return 10.0 + errors[name][index], 0.2

            return estimator

        study = reduction_error_study(
            {"a": make("a"), "b": make("b")}, 10.0, repetitions=4
        )
        a, b = study.row("a"), study.row("b")
        self.assertRel(a.bias, -0.0 / 4 + (0.1 - 0.3 + 0.2 + 0.0) / 4)
        self.assertRel(a.rmse, math.sqrt((0.01 + 0.09 + 0.04 + 0.0) / 4))
        self.assertRel(a.bias_mcse, statistics.stdev(errors["a"]) / 2.0)
        self.assertRel(b.rmse, 0.05)
        self.assertRel(a.mean_standard_error, 0.2)
        self.assertRel(study.rmse_ratio("a", "b"), a.rmse / 0.05)
        self.assertEqual(study.exact, 10.0)
        with self.assertRaises(KeyError):
            study.row("c")

    def test_independent_streams_per_estimator_and_repetition(self) -> None:
        """Each repetition of each estimator gets its own named stream."""
        seen: list[int] = []

        def estimator(stream: RandomStream) -> tuple[float, float]:
            """Record the stream seed and return a constant.

            References:
                [EQ-MEAS-DES-040].

            """
            seen.append(stream.seed)
            return 0.0, 1.0

        reduction_error_study(
            {"x": estimator, "y": estimator}, 0.0, repetitions=3, seed=2
        )
        self.assertEqual(len(set(seen)), 6)
        root = RandomStream(2)
        self.assertEqual(seen[0], root.child("estimator", "x", "repetition", 0).seed)

    def test_invalid_arguments(self) -> None:
        """An empty mapping and too few repetitions are refused."""
        with self.assertRaises(ValueError):
            reduction_error_study({}, 0.0)
        with self.assertRaises(ValueError):
            reduction_error_study({"x": lambda s: (0.0, 1.0)}, 0.0, repetitions=1)


if __name__ == "__main__":
    unittest.main()
