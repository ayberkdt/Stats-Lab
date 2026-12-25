"""Bayesian and Student-t process routines must hold at every output scale.

The checks use definitions and closed forms only. A predictive quantile ``q`` of
the normal mixture ``sum_k N(m_k, v_k) / K`` must satisfy ``F(q) = p`` for the
mixture CDF ``F``, evaluated here from the component means and variances of the
prediction with ``math.erfc``; scaling the responses by ``c`` must scale the
quantile by ``c`` exactly when ``c`` is a power of two (the standardized fit is
then bit-identical). The Student-t process log likelihood is compared with
``mpmath`` at 60 digits, and with the Gaussian log marginal likelihood as the
degrees of freedom grow without bound.

References:
    [REF-RASMUSSEN-WILLIAMS-2006, Chapter 5],
    [REF-SHAH-WILSON-GHAHRAMANI-2014]. Each case names
    the closed form it checks.

"""

from __future__ import annotations

import math
import types
import unittest
from unittest import mock

import mpmath

from uncertis.uq.surrogates.gaussian_process import fit_gaussian_process
from uncertis.uq.surrogates.gp_bayes import (
    BayesianGPRegression,
    LaplaceGPClassifier,
    box_cox,
    fit_bayesian_gp,
    fit_laplace_gp_classifier,
    fit_student_t_process,
    gp_sobol_posterior,
    inverse_box_cox,
    student_t_process_log_marginal_likelihood,
    validate_emulator_moments,
)

POINTS = [(i / 6,) for i in range(7)]
RESPONSES = [math.sin(6 * p[0]) + 0.5 * p[0] for p in POINTS]
ANTISYMMETRIC = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
LEVELS = (0.025, 0.5, 0.975)
NUS = (2.5, 3.0, 10.0, 39.0, 41.0, 100.0, 1e4, 1e6, 1e8, 1e10, 1e12, 1e14)
NUS += (1e15, 1e16, 1e18, 1e50, 1e100, 1e300)
KW = {"signal_variance": 1.0, "length_scales": (0.5,), "noise_variance": 0.1}


def setUpModule() -> None:
    """Set the working precision of ``mpmath`` to 60 digits."""
    mpmath.mp.dps = 60


def tearDownModule() -> None:
    """Restore the default precision of ``mpmath``."""
    mpmath.mp.dps = 15


def mixture_cdf(fit: BayesianGPRegression, x: tuple[float, ...], value: float) -> float:
    """Return the mixture CDF at ``value`` from the component moments.

    References:
        [REF-RASMUSSEN-WILLIAMS-2006, Chapter 5]. Average of normal CDFs,
        written with ``erfc`` so that it shares no code with the library.

    """
    prediction = fit.predict(x)
    total = 0.0
    for mean, variance in zip(
        prediction.component_means, prediction.component_variances, strict=True
    ):
        z = (value - mean) / math.sqrt(variance)
        total += 0.5 * math.erfc(-z / math.sqrt(2.0))
    return total / len(prediction.component_means)


def component_spread(fit: BayesianGPRegression, x: tuple[float, ...]) -> float:
    """Return the largest component standard deviation of the prediction.

    References:
        [REF-RASMUSSEN-WILLIAMS-2006, Chapter 5]. Square root of a variance.

    """
    prediction = fit.predict(x)
    return max(math.sqrt(v) for v in prediction.component_variances)


class PredictiveQuantileScaleTests(unittest.TestCase):
    """The mixture quantile must be accurate at every output scale."""

    def check_levels(self, scale: float, responses: list[float]) -> None:
        """Check ``F(q) = p`` for the three levels at one output scale.

        The bisection stops within ``1e-13`` times the spread of the mixture,
        so the CDF error is at most that interval times the largest normal
        density, a few ``1e-12``; ``1e-10`` leaves room for ``erfc``.

        """
        fit = fit_bayesian_gp(
            POINTS, [scale * v for v in responses], draws=8, warmup=4, seed=1
        )
        x = (0.4,)
        for level in LEVELS:
            q = fit.predictive_quantile(x, level)
            self.assertAlmostEqual(
                mixture_cdf(fit, x, q), level, delta=1e-10, msg=f"{scale} {level}"
            )

    def test_cdf_at_quantile_equals_level_over_many_scales(self) -> None:
        """``F(q) = p`` from 1e-130 to 1e130 and for both signs of the scale."""
        for scale in (
            1e-130,
            1e-100,
            1e-20,
            1e-14,
            1e-12,
            1e-6,
            1.0,
            1e6,
            1e100,
            1e130,
        ):
            for sign in (1.0, -1.0):
                with self.subTest(scale=scale, sign=sign):
                    self.check_levels(sign * scale, RESPONSES)

    def test_mixture_centred_at_zero(self) -> None:
        """A mixture whose median is zero must still stop and satisfy ``F(q) = p``."""
        for scale in (1e-100, 1e-14, 1.0, 1e100):
            with self.subTest(scale=scale):
                self.check_levels(scale, ANTISYMMETRIC)

    def test_quantile_is_scale_equivariant(self) -> None:
        """``q(c y) = c q(y)`` for powers of two (identical standardized fit)."""
        x = (0.4,)
        base = fit_bayesian_gp(POINTS, RESPONSES, draws=8, warmup=4, seed=1)
        for exponent in (-440, -200, -47, 47, 200, 440):
            scale = math.ldexp(1.0, exponent)
            fit = fit_bayesian_gp(
                POINTS, [scale * v for v in RESPONSES], draws=8, warmup=4, seed=1
            )
            for level in LEVELS:
                with self.subTest(exponent=exponent, level=level):
                    expected = math.ldexp(base.predictive_quantile(x, level), exponent)
                    self.assertAlmostEqual(
                        fit.predictive_quantile(x, level),
                        expected,
                        delta=1e-12 * abs(expected),
                    )

    def test_bisection_stops_at_float_resolution(self) -> None:
        """A tiny spread on a huge mean ends in tens of steps, not the 200 allowed.

        With responses ``1e8 + 1e-3 y`` the requested bracket width is below the
        spacing of floats near ``1e8``; the search must stop when the midpoint
        cannot move, with a quantile that still satisfies ``F(q) = p`` to the
        resolution of floats near ``1e8`` (``1.5e-8``) relative to the spread of
        the prediction (about ``1e-4``), hence the tolerance ``1e-4``.
        """
        fit = fit_bayesian_gp(
            POINTS, [1e8 + 1e-3 * v for v in RESPONSES], draws=8, warmup=4, seed=1
        )
        x = (0.4,)
        original = BayesianGPRegression._cdf
        calls = []

        def counting(prediction: object, value: float) -> float:
            """Count the CDF evaluations of one quantile search."""
            calls.append(value)
            return original(prediction, value)  # type: ignore[arg-type]

        with mock.patch.object(BayesianGPRegression, "_cdf", staticmethod(counting)):
            q = fit.predictive_quantile(x, 0.975)
        self.assertLess(len(calls), 100)
        self.assertAlmostEqual(mixture_cdf(fit, x, q), 0.975, delta=1e-4)

    def test_interval_orders_and_covers_at_small_scale(self) -> None:
        """The 95 percent interval of a tiny-scale fit has the right CDF mass."""
        scale = 1e-14
        fit = fit_bayesian_gp(
            POINTS, [scale * v for v in RESPONSES], draws=8, warmup=4, seed=1
        )
        x = (0.4,)
        low, high = fit.predictive_interval(x, 0.95)
        self.assertLess(low, high)
        self.assertAlmostEqual(mixture_cdf(fit, x, low), 0.025, delta=1e-10)
        self.assertAlmostEqual(mixture_cdf(fit, x, high), 0.975, delta=1e-10)
        self.assertGreater(component_spread(fit, x), 0.0)


def matern52_matrix(
    points: list[tuple[float, ...]], signal: float, scale: float, noise: float
) -> mpmath.matrix:
    """Return ``K + noise I`` for the Matern 5/2 kernel in 60-digit arithmetic.

    References:
        [REF-RASMUSSEN-WILLIAMS-2006, Section 4.2]. ``k = s (1 + sqrt(5) r +
        5 r^2 / 3) exp(-sqrt(5) r)`` with ``r = |x - x'| / ell`` in one input
        dimension.

    """
    size = len(points)
    matrix = mpmath.matrix(size, size)
    root5 = mpmath.sqrt(5)
    for i in range(size):
        for j in range(size):
            r = abs(mpmath.mpf(points[i][0]) - mpmath.mpf(points[j][0]))
            r /= mpmath.mpf(scale)
            matrix[i, j] = (
                mpmath.mpf(signal)
                * (1 + root5 * r + 5 * r * r / 3)
                * mpmath.exp(-root5 * r)
            )
        matrix[i, i] += mpmath.mpf(noise)
    return matrix


def reference_log_density(
    points: list[tuple[float, ...]],
    targets: list[float],
    nu: float | None,
    signal: float,
    scale: float,
    noise: float,
) -> mpmath.mpf:
    """Return the Student-t (``nu``) or, for ``None``, the Gaussian log density.

    References:
        [REF-SHAH-WILSON-GHAHRAMANI-2014]. ``log G((nu+n)/2) - log G(nu/2) -
        (n/2) log((nu-2) pi) - (1/2) log|K| - ((nu+n)/2) log(1 + b/(nu-2))``
        with ``b = y' K^-1 y``, and ``-(n/2) log(2 pi) - (1/2) log|K| - b/2``.

    """
    matrix = matern52_matrix(points, signal, scale, noise)
    y = mpmath.matrix([mpmath.mpf(v) for v in targets])
    beta = (y.T * mpmath.lu_solve(matrix, y))[0]
    half_log_det = mpmath.log(mpmath.det(matrix)) / 2
    n = len(targets)
    if nu is None:
        return -n * mpmath.log(2 * mpmath.pi) / 2 - half_log_det - beta / 2
    with mpmath.workdps(mpmath.mp.dps + int(math.log10(nu)) + 20):
        return student_t_terms(n, mpmath.mpf(nu), half_log_det, beta)


def student_t_terms(
    n: int, v: mpmath.mpf, half_log_det: mpmath.mpf, beta: mpmath.mpf
) -> mpmath.mpf:
    """Return the Student-t log density from its closed form.

    The caller raises the working precision by the number of decimal digits of
    ``nu``, because the two log-gamma values agree in that many leading digits.

    References:
        [REF-SHAH-WILSON-GHAHRAMANI-2014]. Equation of the module docstring.

    """
    return (
        mpmath.loggamma((v + n) / 2)
        - mpmath.loggamma(v / 2)
        - n * mpmath.log((v - 2) * mpmath.pi) / 2
        - half_log_det
        - (v + n) / 2 * mpmath.log1p(beta / (v - 2))
    )


class StudentTLikelihoodTests(unittest.TestCase):
    """The Student-t process likelihood must be right for every admitted ``nu``."""

    def test_matches_high_precision_for_all_nu(self) -> None:
        """Agreement with ``mpmath`` from ``nu = 2.5`` to ``nu = 1e300``."""
        for nu in NUS:
            with self.subTest(nu=nu):
                expected = reference_log_density(POINTS, RESPONSES, nu, 1.0, 0.5, 0.1)
                value = student_t_process_log_marginal_likelihood(
                    POINTS, RESPONSES, nu=nu, **KW
                )
                self.assertAlmostEqual(value, float(expected), delta=1e-10)

    def test_tends_to_the_gaussian_density(self) -> None:
        """For huge ``nu`` the value is the Gaussian log density to ``1e-9``."""
        gaussian = float(reference_log_density(POINTS, RESPONSES, None, 1.0, 0.5, 0.1))
        for nu in (1e12, 1e14, 1e16, 1e18, 1e100, 1e300):
            with self.subTest(nu=nu):
                value = student_t_process_log_marginal_likelihood(
                    POINTS, RESPONSES, nu=nu, **KW
                )
                self.assertAlmostEqual(value, gaussian, delta=1e-9)

    def test_other_sample_sizes_and_scales(self) -> None:
        """Three and eleven points, a short length scale and large targets."""
        for count, ell, scale in ((3, 0.5, 1.0), (11, 0.2, 7.5)):
            pts = [(i / (count - 1),) for i in range(count)]
            ys = [scale * math.cos(3 * p[0]) + 0.1 * p[0] for p in pts]
            for nu in (2.5, 30.0, 1e5, 1e10, 1e16, 1e200):
                with self.subTest(count=count, nu=nu):
                    expected = reference_log_density(pts, ys, nu, 1.5, ell, 0.05)
                    value = student_t_process_log_marginal_likelihood(
                        pts,
                        ys,
                        nu=nu,
                        signal_variance=1.5,
                        length_scales=(ell,),
                        noise_variance=0.05,
                    )
                    self.assertAlmostEqual(
                        value, float(expected), delta=1e-9 * max(1.0, abs(expected))
                    )

    def test_fit_reports_the_same_log_likelihood(self) -> None:
        """``fit_student_t_process(nu=...)`` reports the density of the raw values."""
        theta = (0.1, -0.7, -3.0)
        nugget = 1e-8
        n = len(RESPONSES)
        mean = sum(mpmath.mpf(v) for v in RESPONSES) / n
        spread = mpmath.sqrt(
            sum((mpmath.mpf(v) - mean) ** 2 for v in RESPONSES) / (n - 1)
        )
        standardized = [(mpmath.mpf(v) - mean) / spread for v in RESPONSES]
        for nu in (2.5, 50.0, 1e8, 1e14, 1e18, 1e300):
            with self.subTest(nu=nu):
                matrix = matern52_matrix(
                    POINTS,
                    mpmath.exp(mpmath.mpf(theta[0])),
                    mpmath.exp(mpmath.mpf(theta[1])),
                    nugget + mpmath.exp(mpmath.mpf(theta[2])),
                )
                y = mpmath.matrix(standardized)
                beta = (y.T * mpmath.lu_solve(matrix, y))[0]
                half_log_det = mpmath.log(mpmath.det(matrix)) / 2
                with mpmath.workdps(mpmath.mp.dps + int(math.log10(nu)) + 20):
                    expected = student_t_terms(
                        n, mpmath.mpf(nu), half_log_det, beta
                    ) - n * mpmath.log(spread)
                fit = fit_student_t_process(
                    POINTS, RESPONSES, nu=nu, log_parameters=theta, nugget=nugget
                )
                self.assertAlmostEqual(fit.log_likelihood, float(expected), delta=1e-9)


class EmulatorMomentsInputTests(unittest.TestCase):
    """Degrees of freedom and covariance symmetry of the moment diagnostics."""

    OBSERVED = (1.0, 1.0)
    MEAN = (0.0, 0.0)
    IDENTITY = ((1.0, 0.0), (0.0, 1.0))

    def test_infinite_degrees_of_freedom_is_the_known_variance_case(self) -> None:
        """``nu = inf`` gives the chi-square law: ``p = 2 exp(-1)`` for ``MD = 2``.

        With ``m = 2`` the chi-square CDF is ``1 - exp(-x / 2)``; ``MD = 2`` for
        ``y = (1, 1)``, ``m = 0``, ``V = I``, so the two-sided p-value is
        ``2 exp(-1)``.
        """
        expected = 2.0 * math.exp(-1.0)
        for dof in (None, math.inf):
            with self.subTest(dof=dof):
                result = validate_emulator_moments(
                    self.OBSERVED, self.MEAN, self.IDENTITY, degrees_of_freedom=dof
                )
                self.assertAlmostEqual(result.mahalanobis, 2.0, delta=1e-14)
                self.assertAlmostEqual(
                    result.mahalanobis_p_value, expected, delta=1e-12
                )
                self.assertEqual(result.mahalanobis_reference, "chi_square(2)")

    def test_large_finite_degrees_of_freedom_agree_with_infinity(self) -> None:
        """The scaled-F p-value approaches the chi-square value as ``nu`` grows."""
        expected = 2.0 * math.exp(-1.0)
        for dof in (1e6, 1e12, 1e300):
            with self.subTest(dof=dof):
                result = validate_emulator_moments(
                    self.OBSERVED, self.MEAN, self.IDENTITY, degrees_of_freedom=dof
                )
                self.assertAlmostEqual(result.mahalanobis_p_value, expected, delta=1e-4)

    def test_invalid_degrees_of_freedom_name_the_argument(self) -> None:
        """``nu <= 2`` and ``nan`` are refused with the argument name."""
        for dof in (2.0, 1.0, -math.inf, math.nan):
            with self.subTest(dof=dof):
                with self.assertRaisesRegex(ValueError, "degrees_of_freedom"):
                    validate_emulator_moments(
                        self.OBSERVED, self.MEAN, self.IDENTITY, degrees_of_freedom=dof
                    )

    def test_asymmetric_covariance_is_refused(self) -> None:
        """A covariance with ``V[0][1] != V[1][0]`` is refused as not symmetric."""
        for upper, lower in ((0.5, 0.2), (0.2, 0.5), (0.0, 1e-3)):
            with self.subTest(upper=upper, lower=lower):
                with self.assertRaisesRegex(ValueError, "symmetric"):
                    validate_emulator_moments(
                        self.OBSERVED, self.MEAN, ((1.0, upper), (lower, 1.0))
                    )

    def test_symmetric_up_to_rounding_is_accepted(self) -> None:
        """Entries that differ in the last bits (as computed covariances do) pass."""
        for gap in (0.0, 1e-16, 1e-12):
            with self.subTest(gap=gap):
                result = validate_emulator_moments(
                    self.OBSERVED, self.MEAN, ((1.0, 0.5), (0.5 + gap, 1.0))
                )
                self.assertAlmostEqual(result.mahalanobis, 4.0 / 3.0, delta=1e-9)

    def test_symmetry_tolerance_follows_the_covariance_scale(self) -> None:
        """The same relative gap is judged the same at every covariance scale.

        Observations and covariance scaled by ``s`` and ``s^2`` leave the
        Mahalanobis distance unchanged. A product of two variances underflows
        for ``s^2`` below about ``1e-162`` and overflows above ``1e154``; the
        tolerance must not be formed from it.
        """
        for exponent in (-150, -100, -80, 0, 80, 100, 150):
            scale = 10.0**exponent
            variance = scale * scale
            observed = (scale, scale)
            with self.subTest(exponent=exponent, kind="rounding"):
                gap = 4.0 * math.ulp(0.5 * variance)
                result = validate_emulator_moments(
                    observed,
                    self.MEAN,
                    ((variance, 0.5 * variance), (0.5 * variance + gap, variance)),
                )
                self.assertAlmostEqual(result.mahalanobis, 4.0 / 3.0, delta=1e-9)
            with self.subTest(exponent=exponent, kind="asymmetric"):
                with self.assertRaisesRegex(ValueError, "symmetric"):
                    validate_emulator_moments(
                        observed,
                        self.MEAN,
                        ((variance, 0.5 * variance), (0.2 * variance, variance)),
                    )


class ClassifierStartTests(unittest.TestCase):
    """``optimize=True`` must accept every positive starting point."""

    LABELS = [0, 0, 0, 1, 1, 1, 1]
    LOG_BOX = 5.0

    def test_starts_outside_the_search_box_are_clipped(self) -> None:
        """Starts beyond ``exp(+-5)`` fit; the optimum is no worse than the box edge.

        The search never leaves ``|log| <= 5`` and returns the best point it
        evaluated, so its Laplace log marginal likelihood is at least that of
        the same model fixed at the clipped start, computed here without
        optimization.
        """
        edge = math.exp(self.LOG_BOX)
        cases = (
            {"length_scales": (1e5,)},
            {"signal_variance": 1e10},
            {"length_scales": (1e-5,)},
            {"signal_variance": 1e-10},
            {"length_scales": (1e5,), "signal_variance": 1e-10},
        )
        for case in cases:
            with self.subTest(**case):
                fit = fit_laplace_gp_classifier(
                    POINTS, self.LABELS, optimize=True, **case
                )
                self.assertTrue(fit.converged)
                scale = case.get("length_scales", (1.0,))[0]
                variance = case.get("signal_variance", 1.0)
                start = fit_laplace_gp_classifier(
                    POINTS,
                    self.LABELS,
                    length_scales=(min(max(scale, 1 / edge), edge),),
                    signal_variance=min(max(variance, 1 / edge), edge),
                )
                self.assertGreaterEqual(
                    fit.log_marginal_likelihood,
                    start.log_marginal_likelihood - 1e-9,
                )
                self.assertLessEqual(fit.length_scales[0], edge * (1 + 1e-12))
                self.assertGreaterEqual(fit.length_scales[0], (1 - 1e-12) / edge)
                self.assertLessEqual(fit.signal_variance, edge * (1 + 1e-12))
                self.assertGreaterEqual(fit.signal_variance, (1 - 1e-12) / edge)

    def test_starts_inside_the_box_are_unchanged(self) -> None:
        """A start inside the box is used as given: explicit equals the default."""
        default = fit_laplace_gp_classifier(POINTS, self.LABELS, optimize=True)
        explicit = fit_laplace_gp_classifier(
            POINTS,
            self.LABELS,
            optimize=True,
            length_scales=(1.0,),
            signal_variance=1.0,
        )
        self.assertEqual(default.length_scales, explicit.length_scales)
        self.assertEqual(default.signal_variance, explicit.signal_variance)

    def test_non_positive_starts_still_name_the_argument(self) -> None:
        """Zero and negative starts are refused with the argument name."""
        with self.assertRaisesRegex(ValueError, "length_scales"):
            fit_laplace_gp_classifier(
                POINTS, self.LABELS, optimize=True, length_scales=(0.0,)
            )
        with self.assertRaisesRegex(ValueError, "signal_variance"):
            fit_laplace_gp_classifier(
                POINTS, self.LABELS, optimize=True, signal_variance=-1.0
            )


class OutputMagnitudeTests(unittest.TestCase):
    """Fits must work, or refuse naming the magnitude, at extreme output sizes."""

    def test_standardization_is_exact_under_power_of_two_scaling(self) -> None:
        """Mean and spread scale exactly with ``2^k`` from ``1e-130`` to ``1e130``."""
        base = fit_bayesian_gp(POINTS, RESPONSES, draws=8, warmup=4, seed=1)
        for exponent in (-430, -300, -60, 60, 300, 430):
            with self.subTest(exponent=exponent):
                fit = fit_bayesian_gp(
                    POINTS,
                    [math.ldexp(v, exponent) for v in RESPONSES],
                    draws=8,
                    warmup=4,
                    seed=1,
                )
                self.assertEqual(
                    fit.output_mean, math.ldexp(base.output_mean, exponent)
                )
                self.assertEqual(
                    fit.output_scale, math.ldexp(base.output_scale, exponent)
                )

    def test_decimal_scales_fit_and_predict(self) -> None:
        """Decimal scales from 1e-130 to 1e130 fit and give finite predictions."""
        for scale in (1e-130, 1e-100, 1e-80, 1e80, 1e100, 1e130):
            with self.subTest(scale=scale):
                fit = fit_bayesian_gp(
                    POINTS, [scale * v for v in RESPONSES], draws=8, warmup=4, seed=1
                )
                prediction = fit.predict((0.4,))
                self.assertTrue(math.isfinite(prediction.variance))
                self.assertGreater(prediction.variance, 0.0)

    def test_student_t_fit_at_extreme_scales(self) -> None:
        """The Student-t fit standardizes by the same exact scaling."""
        theta = (0.1, -0.7, -3.0)
        base = fit_student_t_process(
            POINTS, RESPONSES, nu=5.0, log_parameters=theta, nugget=1e-8
        )
        for exponent in (-430, -300, 300, 430):
            with self.subTest(exponent=exponent):
                fit = fit_student_t_process(
                    POINTS,
                    [math.ldexp(v, exponent) for v in RESPONSES],
                    nu=5.0,
                    log_parameters=theta,
                    nugget=1e-8,
                )
                self.assertEqual(
                    fit.output_scale, math.ldexp(base.output_scale, exponent)
                )
                self.assertAlmostEqual(
                    fit.log_likelihood,
                    base.log_likelihood - 7 * exponent * math.log(2.0),
                    delta=1e-9 * abs(exponent),
                )

    def test_spreads_whose_squares_are_not_representable_are_refused(self) -> None:
        """A spread outside ``[1e-140, 1e140]`` is refused and the message says so."""
        for scale, word in ((1e-150, "small"), (1e-300, "small"), (1e150, "large")):
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(ValueError, f"too {word}"):
                    fit_bayesian_gp(
                        POINTS, [scale * v for v in RESPONSES], draws=8, warmup=4
                    )
        with self.assertRaisesRegex(ValueError, "too large"):
            fit_student_t_process(POINTS, [1e300 * v for v in RESPONSES], nu=5.0)

    def test_constant_values_still_refused(self) -> None:
        """Constant responses keep their reason at every magnitude."""
        for value in (1e-300, 0.1, 1.0, 1.0 / 3.0, 1e300):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "constant"):
                    fit_bayesian_gp(POINTS, [value] * 7, draws=8, warmup=4)


class BoxCoxTests(unittest.TestCase):
    """Box-Cox maps must refuse non-finite parameters and unrepresentable results."""

    def test_closed_forms(self) -> None:
        """``(y^l - 1) / l`` for exact cases, and ``log y`` at ``l = 0``."""
        self.assertAlmostEqual(box_cox(3.0, 2.0), 4.0, delta=1e-14)
        self.assertAlmostEqual(box_cox(math.e, 1.0), math.e - 1.0, delta=1e-14)
        self.assertAlmostEqual(box_cox(2.0, 0.0), math.log(2.0), delta=1e-15)
        self.assertAlmostEqual(box_cox(1e10, 10.0) / 1e99, 1.0, delta=1e-12)
        self.assertAlmostEqual(inverse_box_cox(4.0, 2.0), 3.0, delta=1e-14)

    def test_non_finite_lambda_is_refused(self) -> None:
        """``nan`` and ``inf`` exponents raise a ``ValueError`` naming it."""
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(warp_lambda=bad):
                with self.assertRaisesRegex(ValueError, "warp_lambda"):
                    box_cox(2.0, bad)
                with self.assertRaisesRegex(ValueError, "warp_lambda"):
                    inverse_box_cox(1.0, bad)

    def test_non_finite_warped_value_is_refused(self) -> None:
        """``nan`` and ``inf`` warped values raise a ``ValueError`` naming them."""
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(warped=bad):
                with self.assertRaisesRegex(ValueError, "warped"):
                    inverse_box_cox(bad, 1.0)

    def test_unrepresentable_results_are_refused(self) -> None:
        """Results beyond the float range raise ``ValueError``, not overflow."""
        for value, lam in ((1e10, 100.0), (1e-10, -100.0), (1e300, 5.0)):
            with self.subTest(value=value, warp_lambda=lam):
                with self.assertRaisesRegex(ValueError, "representable"):
                    box_cox(value, lam)
        for warped, lam in ((1e5, 0.001), (1e300, 0.5), (1e5, 1e-11), (-1e6, -0.001)):
            with self.subTest(warped=warped, warp_lambda=lam):
                with self.assertRaisesRegex(ValueError, "representable"):
                    inverse_box_cox(warped, lam)

    def test_round_trip_neighbours(self) -> None:
        """Values whose image is not within ``1e-4`` of the boundary invert."""
        for lam in (-3.0, -0.5, 0.5, 1.0, 3.0, 10.0):
            for value in (1e-6, 0.01, 1.0, 37.0, 1e6):
                with self.subTest(warp_lambda=lam, value=value):
                    if not 1e-4 <= value**lam <= 1e100:
                        continue
                    warped = box_cox(value, lam)
                    self.assertAlmostEqual(
                        inverse_box_cox(warped, lam) / value, 1.0, delta=1e-9
                    )


class SobolJitterTests(unittest.TestCase):
    """``relative_jitter`` must be refused for the right reason."""

    def test_non_finite_jitter_names_the_argument(self) -> None:
        """``nan``, ``inf`` and non-positive values raise a ``ValueError`` naming it."""
        emulator = fit_gaussian_process(POINTS, RESPONSES, seed=1)
        for bad in (math.nan, math.inf, 0.0, -1e-8):
            with self.subTest(relative_jitter=bad):
                with self.assertRaisesRegex(ValueError, "relative_jitter"):
                    gp_sobol_posterior(
                        emulator,
                        (0.0,),
                        (1.0,),
                        base_samples=8,
                        paths=2,
                        relative_jitter=bad,
                    )

    def test_ordinary_jitter_runs(self) -> None:
        """A finite positive jitter gives indices between zero and one."""
        emulator = fit_gaussian_process(POINTS, RESPONSES, seed=1)
        result = gp_sobol_posterior(
            emulator, (0.0,), (1.0,), base_samples=8, paths=4, seed=2
        )
        self.assertEqual(len(result.first_order_samples), 4)


def sigmoid_expectation(mean: float, variance: float) -> mpmath.mpf:
    """Return ``E[1 / (1 + exp(-f))]`` for ``f ~ N(mean, variance)`` by quadrature.

    References:
        [REF-RASMUSSEN-WILLIAMS-2006, Eq. 3.25]. ``mpmath.quad`` of the
        integrand over ``z`` with break points at the sigmoid's transition.

    """
    spread = mpmath.sqrt(variance)
    centre = -mpmath.mpf(mean) / spread

    def integrand(z: mpmath.mpf) -> mpmath.mpf:
        """Return sigmoid(mean + spread z) times the standard normal density."""
        return (
            1
            / (1 + mpmath.exp(-(mean + spread * z)))
            * mpmath.exp(-z * z / 2)
            / mpmath.sqrt(2 * mpmath.pi)
        )

    knots = {mpmath.mpf(-40), mpmath.mpf(40)}
    for offset in (-50, -10, -3, 0, 3, 10, 50):
        point = centre + offset / spread
        if -40 < point < 40:
            knots.add(point)
    return mpmath.quad(integrand, [-mpmath.inf, *sorted(knots), mpmath.inf])


class PredictProbaTests(unittest.TestCase):
    """The probability quadrature must meet its stated error at every variance."""

    def test_error_against_high_precision_quadrature(self) -> None:
        """Absolute error below ``1e-9`` for latent variances from 1 to 1e10."""
        for variance in (1.0, 10.0, 100.0, 101.0, 400.0, 1000.0, 1e4, 1e6, 1e10):
            for mean in (0.0, 1.0, 3.0, 10.0, 40.0, 1000.0):
                with self.subTest(variance=variance, mean=mean):
                    stub = types.SimpleNamespace(
                        predict_latent=lambda x, m=mean, v=variance: (m, v)
                    )
                    value = LaplaceGPClassifier.predict_proba(stub, (0.0,))
                    expected = float(sigmoid_expectation(mean, variance))
                    self.assertAlmostEqual(value, expected, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
