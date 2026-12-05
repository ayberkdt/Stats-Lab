"""Tests for Box-Jenkins identification by prediction error.

No roadmap fixture prints a number for this structure, so every expected value
is one of four things: a hand recursion, an independent route (a simulator
written here, central finite differences, a scalar profile minimization by
golden section, a dense inverse of the information matrix), the output-error
fit of ``uncertis.measurement.dynamics.armax`` for the reduction ``nc = nd = 0``, or a
seeded simulation within Monte Carlo standard errors. Nothing here claims a
rate of convergence or a proof of consistency.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence

from uncertis.measurement import (
    BoxJenkinsFit,
    armax_fit,
    box_jenkins_fit,
    box_jenkins_prediction_errors,
    box_jenkins_sensitivities,
    output_error_fit,
    select_box_jenkins_order,
    select_output_error_order,
)
from uncertis.numerics.linalg import inverse_spd


def simulate_bj(
    b: Sequence[float],
    f: Sequence[float],
    c: Sequence[float],
    d: Sequence[float],
    u: Sequence[float],
    e: Sequence[float],
    delay: int = 1,
) -> list[float]:
    """Return a Box-Jenkins record generated from rest.

    The transfer-function output ``w`` and the noise ``v = (C / D) e`` are
    both run from zero states, which is written here independently of the
    module under test.

    Args:
        b: ``b_1 .. b_nb``.
        f: ``f_1 .. f_nf``.
        c: ``c_1 .. c_nc``.
        d: ``d_1 .. d_nd``.
        u: Input samples.
        e: Innovations.
        delay: Input delay.

    Returns:
        ``y = w + v``.

    References:
        [EQ-MEAS-SIG-140]. No mathematical equation is evaluated.

    """
    n = len(u)
    w = [0.0] * n
    v = [0.0] * n
    for t in range(n):
        acc = 0.0
        for j, coefficient in enumerate(b):
            if t - delay - j >= 0:
                acc += coefficient * u[t - delay - j]
        for i, coefficient in enumerate(f, start=1):
            if t - i >= 0:
                acc -= coefficient * w[t - i]
        w[t] = acc
        noise = e[t]
        for i, coefficient in enumerate(c, start=1):
            if t - i >= 0:
                noise += coefficient * e[t - i]
        for i, coefficient in enumerate(d, start=1):
            if t - i >= 0:
                noise -= coefficient * v[t - i]
        v[t] = noise
    return [w[t] + v[t] for t in range(n)]


def simulate_armax(
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
    u: Sequence[float],
    e: Sequence[float],
    delay: int = 1,
) -> list[float]:
    """Return an ARMAX record ``A y = q^-k B u + C e`` generated from rest.

    Args:
        a: ``a_1 .. a_na``.
        b: ``b_1 .. b_nb``.
        c: ``c_1 .. c_nc``.
        u: Input samples.
        e: Innovations.
        delay: Input delay.

    Returns:
        The output samples.

    References:
        [EQ-MEAS-SIG-050]. No mathematical equation is evaluated.

    """
    n = len(u)
    y = [0.0] * n
    for t in range(n):
        acc = e[t]
        for j, coefficient in enumerate(b):
            if t - delay - j >= 0:
                acc += coefficient * u[t - delay - j]
        for i, coefficient in enumerate(c, start=1):
            if t - i >= 0:
                acc += coefficient * e[t - i]
        for i, coefficient in enumerate(a, start=1):
            if t - i >= 0:
                acc -= coefficient * y[t - i]
        y[t] = acc
    return y


def draw(seed: int, n: int, noise: float) -> tuple[list[float], list[float]]:
    """Return a seeded Gaussian input and innovation sequence.

    Args:
        seed: Seed of the generator.
        n: Number of samples.
        noise: Standard deviation of the innovations.

    Returns:
        ``(u, e)``.

    References:
        [EQ-MEAS-SIG-140]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    u = [rng.gauss(0.0, 1.0) for _ in range(n)]
    e = [rng.gauss(0.0, noise) for _ in range(n)]
    return u, e


def golden_minimum(func: Callable[[float], float], low: float, high: float) -> float:
    """Return the minimizer of a unimodal function by golden-section search.

    Args:
        func: The function.
        low: Lower end of the bracket.
        high: Upper end of the bracket.

    Returns:
        The abscissa of the minimum, to about ``1e-10``.

    References:
        [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

    """
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    left, right = high - ratio * (high - low), low + ratio * (high - low)
    f_left, f_right = func(left), func(right)
    while high - low > 1e-11:
        if f_left < f_right:
            high, right, f_right = right, left, f_left
            left = high - ratio * (high - low)
            f_left = func(left)
        else:
            low, left, f_left = left, right, f_right
            right = low + ratio * (high - low)
            f_right = func(right)
    return 0.5 * (low + high)


def sse(errors: Sequence[float], discard: int = 0) -> float:
    """Return the sum of squares of the used prediction errors.

    Args:
        errors: Prediction errors.
        discard: Leading samples left out.

    Returns:
        ``sum e_t^2`` for ``t >= discard``.

    References:
        [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

    """
    return math.fsum(v * v for v in errors[discard:])


B0, F0, C0, D0 = [1.0, 0.5], [-0.7], [0.5], [-0.8]


class PredictionErrorTests(unittest.TestCase):
    """The recursion for the prediction error and its sensitivities."""

    def test_hand_recursion(self) -> None:
        """Prediction errors of a three-sample record equal a hand computation.

        With ``u = (1, 1, 1)``, ``y = (1, 2, 3)``, ``b = 0.5``, ``c = 0.1``,
        ``d = 0.2`` and delay 1: ``w = (0, .5, .5)``, ``v = (1, 1.5, 2.5)``,
        ``D v = (1, 1.7, 2.8)`` and ``e = (1, 1.6, 2.64)``.

        References:
            [EQ-MEAS-SIG-140]. No mathematical equation is evaluated.

        """
        e = box_jenkins_prediction_errors(
            [1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [0.5], [], [0.1], [0.2]
        )
        for got, want in zip(e, (1.0, 1.6, 2.64), strict=True):
            self.assertAlmostEqual(got, want, places=14)

    def test_true_parameters_return_the_innovations(self) -> None:
        """At the true parameters the errors equal the generating innovations.

        The record starts from rest, so with zero initial conditions the
        recursion inverts the simulator exactly up to rounding.

        References:
            [EQ-MEAS-SIG-140]. No mathematical equation is evaluated.

        """
        for delay in (0, 1, 3):
            u, e = draw(11 + delay, 300, 0.7)
            y = simulate_bj(B0, F0, C0, D0, u, e, delay)
            got = box_jenkins_prediction_errors(y, u, B0, F0, C0, D0, delay)
            self.assertLess(max(abs(g - w) for g, w in zip(got, e, strict=True)), 1e-12)

    def test_sensitivities_equal_central_differences(self) -> None:
        """The filtered Jacobian equals central differences of the errors.

        Orders ``(nb, nf, nc, nd) = (2, 2, 2, 2)`` at a stable, minimum-phase
        point away from the truth, step ``1e-6``.

        References:
            [EQ-MEAS-SIG-141]. No mathematical equation is evaluated.

        """
        u, e = draw(5, 120, 0.5)
        y = simulate_bj(B0, F0, C0, D0, u, e)
        theta = [0.9, 0.4, -0.5, 0.2, 0.3, -0.2, -0.6, 0.1]
        orders = (2, 2, 2, 2)
        bounds = (0, 2, 4, 6, 8)

        def errors(point: Sequence[float]) -> tuple[float, ...]:
            """Return the prediction errors at a parameter vector.

            Args:
                point: ``(b, f, c, d)``.

            Returns:
                The errors.

            References:
                [EQ-MEAS-SIG-140]. No mathematical equation is evaluated.

            """
            parts = [point[bounds[i] : bounds[i + 1]] for i in range(4)]
            return box_jenkins_prediction_errors(y, u, *parts)

        self.assertEqual(sum(orders), len(theta))
        jac = box_jenkins_sensitivities(
            y, u, theta[0:2], theta[2:4], theta[4:6], theta[6:8]
        )
        step = 1e-6
        scale = max(abs(v) for row in jac for v in row)
        worst = 0.0
        for m in range(len(theta)):
            hi = list(theta)
            lo = list(theta)
            hi[m] += step
            lo[m] -= step
            e_hi, e_lo = errors(hi), errors(lo)
            for t in range(len(y)):
                diff = (e_hi[t] - e_lo[t]) / (2.0 * step)
                worst = max(worst, abs(diff - jac[t][m]))
        self.assertLess(worst, 1e-6 * scale)

    def test_refusals_of_the_recursion(self) -> None:
        """A diverging ``C``, an empty ``b`` and a bad delay are refused.

        References:
            [EQ-MEAS-SIG-140]. No mathematical equation is evaluated.

        """
        y = [math.sin(0.3 * t) for t in range(400)]
        u = [math.cos(0.2 * t) for t in range(400)]
        with self.assertRaises(ValueError):
            box_jenkins_prediction_errors(y, u, [1.0], [], [-2.5], [])
        with self.assertRaises(ValueError):
            box_jenkins_prediction_errors(y, u, [], [], [], [])
        with self.assertRaises(ValueError):
            box_jenkins_prediction_errors(y, u[:-1], [1.0], [], [], [])
        for bad in (1.5, True, -1):
            with self.assertRaises(ValueError):
                box_jenkins_prediction_errors(y, u, [1.0], [], [], [], bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                box_jenkins_sensitivities(y, u, [1.0], [], [], [], bad)  # type: ignore[arg-type]


class FitTests(unittest.TestCase):
    """The Gauss-Newton fit, its start, covariance and reductions."""

    def test_reduces_to_output_error_default_start(self) -> None:
        """With ``nc = nd = 0`` the fit is the output-error fit.

        The default start is the output-error estimate itself, so the loop
        stops at once; the criterion, the estimate, the covariance and the
        residuals equal those of ``output_error_fit``.

        References:
            [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

        """
        u, e = draw(21, 250, 0.4)
        y = simulate_bj([1.0, 0.5], [-0.7], [], [], u, e)
        for discard in (0, 10):
            oe = output_error_fit(y, u, 2, 1, 1, discard=discard)
            bj = box_jenkins_fit(y, u, 2, 1, 0, 0, 1, discard=discard)
            for got, want in zip(bj.theta, oe.theta, strict=True):
                self.assertLess(abs(got - want), 1e-12)
            self.assertEqual(bj.start, oe.theta)
            self.assertEqual(len(bj.residuals), len(oe.residuals))
            self.assertLess(
                abs(bj.residual_variance - oe.residual_variance),
                1e-12 * oe.residual_variance,
            )

    def test_reduces_to_output_error_displaced_start(self) -> None:
        """From a displaced start the Gauss-Newton loop reaches the OE fit.

        The criterion and the sensitivities of the loop are then the ones
        under test; the estimate agrees with ``output_error_fit`` to 1e-8 and
        the covariance to a relative 1e-6.

        References:
            [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

        """
        u, e = draw(22, 250, 0.4)
        y = simulate_bj([1.0, 0.5], [-0.7], [], [], u, e)
        oe = output_error_fit(y, u, 2, 1, 1)
        bj = box_jenkins_fit(y, u, 2, 1, 0, 0, 1, initial=[0.6, 0.9, -0.3])
        self.assertGreater(bj.iterations, 1)
        for got, want in zip(bj.theta, oe.theta, strict=True):
            self.assertLess(abs(got - want), 1e-8)
        for i in range(3):
            for j in range(3):
                want = oe.covariance[i][j]
                self.assertLess(
                    abs(bj.covariance[i][j] - want), 1e-6 * abs(want) + 1e-14
                )
        self.assertEqual(bj.dof, oe.dof)

    def test_ar_noise_matches_scalar_profile(self) -> None:
        """A static gain with AR(1) noise equals a scalar profile minimization.

        For ``nb = 1``, ``nf = nc = 0``, ``nd = 1`` and delay 1 the error is
        ``e_t = Y_t - b U_t`` with ``Y_t = y_t + d y_(t-1)`` and ``U_t =
        u_(t-1) + d u_(t-2)``; for fixed ``d`` the best ``b`` is ``sum Y U /
        sum U U``, and the profile of the sum of squares is minimized over
        ``d`` by golden section, independently of Gauss-Newton.

        References:
            [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

        """
        u, e = draw(23, 300, 0.5)
        y = simulate_bj([1.5], [], [], [-0.6], u, e)
        n = len(y)

        def profile(d: float) -> float:
            """Return the sum of squares minimized over the gain.

            Args:
                d: The AR coefficient.

            Returns:
                ``sum Y^2 - (sum Y U)^2 / sum U^2``.

            References:
                [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

            """
            yy = [y[t] + (d * y[t - 1] if t >= 1 else 0.0) for t in range(n)]
            uu = [
                (u[t - 1] if t >= 1 else 0.0) + d * (u[t - 2] if t >= 2 else 0.0)
                for t in range(n)
            ]
            syu = math.fsum(a * b for a, b in zip(yy, uu, strict=True))
            suu = math.fsum(b * b for b in uu)
            return math.fsum(a * a for a in yy) - syu * syu / suu

        d_star = golden_minimum(profile, -0.95, 0.95)
        yy = [y[t] + (d_star * y[t - 1] if t >= 1 else 0.0) for t in range(n)]
        uu = [
            (u[t - 1] if t >= 1 else 0.0) + d_star * (u[t - 2] if t >= 2 else 0.0)
            for t in range(n)
        ]
        b_star = math.fsum(a * b for a, b in zip(yy, uu, strict=True)) / math.fsum(
            b * b for b in uu
        )
        fit = box_jenkins_fit(y, u, 1, 0, 0, 1, 1)
        self.assertLess(abs(fit.d[0] - d_star), 1e-6)
        self.assertLess(abs(fit.b[0] - b_star), 1e-6)
        self.assertLess(
            abs(sse(fit.residuals) - profile(d_star)), 1e-9 * profile(d_star)
        )

    def test_stationarity_of_the_fit_and_covariance(self) -> None:
        """The gradient vanishes at the fit and the covariance is dense.

        At the estimate ``J^T e = 0`` relative to ``||J|| ||e||``, the
        criterion is smaller than at every coordinate perturbation of size
        ``1e-3``, and the covariance equals ``s^2 (J^T J)^-1`` with ``J`` from
        ``box_jenkins_sensitivities`` (itself checked against central
        differences in ``test_sensitivities_equal_central_differences``) and a
        dense inverse.

        References:
            [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

        """
        u, e = draw(24, 300, 0.5)
        y = simulate_bj(B0, F0, C0, D0, u, e)
        fit = box_jenkins_fit(y, u, 2, 1, 1, 1)
        self.assertTrue(fit.f_stable and fit.d_stable and fit.minimum_phase)
        theta = list(fit.theta)
        parts = (fit.b, fit.f, fit.c, fit.d)
        jac = box_jenkins_sensitivities(y, u, *parts)
        errors = box_jenkins_prediction_errors(y, u, *parts)
        p = len(theta)
        grad = [
            math.fsum(jac[t][m] * errors[t] for t in range(len(y))) for m in range(p)
        ]
        norm = math.sqrt(sse(errors)) * math.sqrt(
            math.fsum(v * v for row in jac for v in row)
        )
        self.assertLess(max(abs(g) for g in grad) / norm, 1e-8)
        base = sse(errors)
        bounds = (0, 2, 3, 4, 5)

        def at(point: Sequence[float]) -> float:
            """Return the criterion at a parameter vector.

            Args:
                point: ``(b, f, c, d)``.

            Returns:
                The sum of squared prediction errors.

            References:
                [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

            """
            blocks = [point[bounds[i] : bounds[i + 1]] for i in range(4)]
            return sse(box_jenkins_prediction_errors(y, u, *blocks))

        for m in range(p):
            for sign in (-1.0, 1.0):
                moved = list(theta)
                moved[m] += sign * 1e-3
                self.assertGreater(at(moved), base)
        info = [
            [math.fsum(jac[t][i] * jac[t][j] for t in range(len(y))) for j in range(p)]
            for i in range(p)
        ]
        inverse = inverse_spd(info)
        for i in range(p):
            for j in range(p):
                want = fit.residual_variance * inverse[i][j]
                self.assertLess(
                    abs(fit.covariance[i][j] - want), 1e-8 * abs(want) + 1e-16
                )
        self.assertEqual(fit.dof, len(y) - p)
        self.assertEqual(len(fit.start), p)

    def test_armax_data_gives_f_and_d_near_a(self) -> None:
        """For ARMAX data the unconstrained BJ fit has ``F`` and ``D`` near ``A``.

        An ARMAX(2, 2, 1) record of 700 samples has ``F = D = A``; the BJ fit
        with ``nf = nd = 2`` and ``nc = 1`` recovers ``f`` and ``d`` within
        four standard errors of ``a``, and ``b`` and ``c`` of the truth. The
        ARMAX fit of the same record is computed for comparison.

        References:
            [EQ-MEAS-SIG-050], [EQ-MEAS-SIG-142]. No mathematical equation is
            evaluated.

        """
        a, b, c = [-1.2, 0.52], [0.8, 0.4], [0.5]
        u, e = draw(25, 700, 0.5)
        y = simulate_armax(a, b, c, u, e)
        fit = box_jenkins_fit(y, u, 2, 2, 1, 2)
        se = fit.standard_errors
        truth = b + a + c + a
        for got, want, err in zip(fit.theta, truth, se, strict=True):
            self.assertLess(abs(got - want), 4.0 * err)
        arm = armax_fit(y, u, 2, 2, 1)
        for got, want in zip(arm.a, a, strict=True):
            self.assertLess(abs(got - want), 0.1)

    def test_refusals(self) -> None:
        """Bad orders, unstable or non-minimum-phase starts and no excitation.

        References:
            [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

        """
        u, e = draw(26, 120, 0.5)
        y = simulate_bj(B0, F0, C0, D0, u, e)
        with self.assertRaises(ValueError):
            box_jenkins_fit(y, u, 0, 1, 1, 1)
        with self.assertRaises(ValueError):
            box_jenkins_fit(y, u, 1, -1, 1, 1)
        with self.assertRaises(ValueError):
            box_jenkins_fit(y, u[:-1], 1, 1, 1, 1)
        with self.assertRaises(ValueError):
            box_jenkins_fit(y[:5], u[:5], 2, 1, 1, 1)
        with self.assertRaises(ValueError):
            box_jenkins_fit(y, u, 1, 1, 1, 1, initial=[1.0, 0.5])
        # unstable F, unstable D, non-minimum-phase C in the start
        for start in (
            [1.0, -1.5, 0.3, -0.5],
            [1.0, -0.5, 0.3, -1.5],
            [1.0, -0.5, 1.7, -0.5],
        ):
            with self.assertRaises(ValueError):
                box_jenkins_fit(y, u, 1, 1, 1, 1, initial=start)
        with self.assertRaises(ValueError):
            box_jenkins_fit(y, [0.0] * len(y), 1, 1, 1, 1)
        with self.assertRaises(ValueError):
            box_jenkins_fit(y, u, 1, 1, 1, 1, max_iter=1)

    def test_iterates_stay_admissible(self) -> None:
        """Every reported fit has ``F`` and ``D`` stable and ``C`` minimum phase.

        References:
            [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

        """
        for seed in (31, 32, 33):
            u, e = draw(seed, 160, 0.6)
            y = simulate_bj([1.0], [-0.8], [0.7], [-0.7], u, e)
            fit = box_jenkins_fit(y, u, 1, 1, 1, 1)
            self.assertIsInstance(fit, BoxJenkinsFit)
            self.assertTrue(fit.f_stable and fit.d_stable and fit.minimum_phase)
            self.assertLessEqual(fit.last_change, 1e-10)

    def test_stability_boundary_is_not_a_converged_fit(self) -> None:
        """A step cut to nothing by the admissibility test is refused.

        Record: seed 23, 200 samples of ``b = 1``, ``f = -0.7`` with white
        innovations of standard deviation 0.5, fitted with ``(nb, nf, nc, nd) =
        (1, 1, 2, 1)`` and ``tolerance = 1e-8``. A stopping rule on the halved
        step returned this as a fit after 19 iterations with a root of ``D`` at
        modulus ``0.9999999996``, a relative score ``||J^T e|| / (||J|| ||e||)``
        of 0.119 and a covariance; the full Gauss-Newton step is 0.894. The fit
        must now be refused and the message must name the stability boundary;
        a well-posed fit of the same record (``nc = nd = 0``) still converges
        with a last step at most the tolerance.

        References:
            [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

        """
        u, e = draw(23, 200, 0.5)
        y = simulate_bj([1.0], [-0.7], [], [], u, e)
        with self.assertRaises(ValueError) as caught:
            box_jenkins_fit(y, u, 1, 1, 2, 1, tolerance=1e-8)
        self.assertIn("stability boundary", str(caught.exception))
        good = box_jenkins_fit(y, u, 1, 1, 0, 0, tolerance=1e-8)
        self.assertLessEqual(good.last_change, 1e-8)


class CoverageAndSelectionTests(unittest.TestCase):
    """Seeded Wald coverage and order selection."""

    def test_wald_coverage_and_standard_errors(self) -> None:
        """Intervals cover near 95 % and the reported errors match the spread.

        50 seeded records of 150 samples of ``b = 1``, ``f = -0.7``, ``c =
        0.5``, ``d = -0.6`` with innovations of standard deviation 0.5; no fit
        may be refused. One-sided check: the coverage of each parameter is
        within four Monte Carlo errors ``sqrt(0.95 * 0.05 / 50)`` of 0.95.
        Two-sided check: the standard deviation of the 50 estimates divided by
        the root mean square of the 50 reported standard errors lies in ``[0.6,
        1.4]``; the standard deviation of 50 Gaussian estimates has a relative
        error of about ``1 / sqrt(2 * 49) = 0.10``, so the band is four such
        errors wide, and a covariance that is too large or too small by a
        factor of 1.5 or more fails (a factor of 2 in the standard error,
        such as an omitted ``s^2`` of 0.25, gives a ratio near 2 or 0.5).

        References:
            [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

        """
        b, f, c, d = [1.0], [-0.7], [0.5], [-0.6]
        truth = b + f + c + d
        records = 50
        hits = [0] * 4
        estimates: list[list[float]] = [[] for _ in range(4)]
        errors: list[list[float]] = [[] for _ in range(4)]
        for rep in range(records):
            u, e = draw(1000 + rep, 150, 0.5)
            y = simulate_bj(b, f, c, d, u, e)
            fit = box_jenkins_fit(y, u, 1, 1, 1, 1, tolerance=1e-7)
            for j, (low, high) in enumerate(fit.intervals(0.95)):
                hits[j] += low <= truth[j] <= high
                estimates[j].append(fit.theta[j])
                errors[j].append(fit.standard_errors[j])
        mcse = math.sqrt(0.95 * 0.05 / records)
        for count in hits:
            self.assertLess(abs(count / records - 0.95), 4.0 * mcse)
        for est, err in zip(estimates, errors, strict=True):
            mean = math.fsum(est) / records
            spread = math.sqrt(math.fsum((x - mean) ** 2 for x in est) / (records - 1))
            rms = math.sqrt(math.fsum(x * x for x in err) / records)
            self.assertGreater(spread / rms, 0.6)
            self.assertLess(spread / rms, 1.4)

    def test_ma_noise_matches_scalar_profile(self) -> None:
        """A static gain with MA(1) noise equals a scalar profile over ``c``.

        For ``nb = 1``, ``nf = nd = 0``, ``nc = 1`` and delay 1 the error
        satisfies ``e_t = Y_t - b U_t`` with ``Y = y / (1 + c q^-1)`` and ``U =
        u_(t-1) / (1 + c q^-1)`` filtered here by a direct recursion; for fixed
        ``c`` the best ``b`` is ``sum Y U / sum U U`` and the profile of the sum
        of squares is minimized over ``c`` by golden section, independently of
        Gauss-Newton and of the module's sensitivities.

        References:
            [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

        """
        u, e = draw(27, 300, 0.5)
        y = simulate_bj([1.5], [], [0.5], [], u, e)
        n = len(y)
        lagged = [u[t - 1] if t >= 1 else 0.0 for t in range(n)]

        def inverse(series: Sequence[float], c: float) -> list[float]:
            """Return ``series / (1 + c q^-1)`` from a zero state.

            Args:
                series: The input series.
                c: The MA coefficient.

            Returns:
                The recursive filter output.

            References:
                [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

            """
            out: list[float] = []
            for t, value in enumerate(series):
                out.append(value - (c * out[t - 1] if t >= 1 else 0.0))
            return out

        def parts(c: float) -> tuple[float, float, float]:
            """Return ``sum Y^2``, ``sum Y U`` and ``sum U^2`` at ``c``.

            Args:
                c: The MA coefficient.

            Returns:
                The three sums.

            References:
                [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

            """
            yy, uu = inverse(y, c), inverse(lagged, c)
            return (
                math.fsum(a * a for a in yy),
                math.fsum(a * b for a, b in zip(yy, uu, strict=True)),
                math.fsum(b * b for b in uu),
            )

        def profile(c: float) -> float:
            """Return the sum of squares minimized over the gain.

            Args:
                c: The MA coefficient.

            Returns:
                ``sum Y^2 - (sum Y U)^2 / sum U^2``.

            References:
                [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

            """
            syy, syu, suu = parts(c)
            return syy - syu * syu / suu

        c_star = golden_minimum(profile, -0.95, 0.95)
        _, syu, suu = parts(c_star)
        fit = box_jenkins_fit(y, u, 1, 0, 1, 0, 1)
        self.assertLess(abs(fit.c[0] - c_star), 1e-6)
        self.assertLess(abs(fit.b[0] - syu / suu), 1e-6)
        self.assertLess(
            abs(sse(fit.residuals) - profile(c_star)), 1e-9 * profile(c_star)
        )

    def test_order_selection_on_a_grid_above_the_truth(self) -> None:
        """BIC selects the generating orders on a grid that extends above them.

        Orders ``(nb, nc, nd, nf) = (2, 1, 1, 1)`` of 300 samples; the grid is
        ``nb`` in 2..3, ``nc`` and ``nd`` in 0..1 and ``nf = 1``, so ``nb`` has
        a candidate above the truth (``nc``, ``nd`` and ``nf`` end at their true
        values). BIC must select the generating orders, and AIC and AICc must
        not select a model with any order below the generating one. This is one
        record, not a selection rate.

        References:
            [EQ-MEAS-SIG-143]. No mathematical equation is evaluated.

        """
        u, e = draw(41, 300, 0.5)
        y = simulate_bj(B0, F0, C0, D0, u, e)
        sel = select_box_jenkins_order(y, u, 3, 1, 1, 1, nb_min=2, nf_min=1)
        self.assertEqual(len(sel.candidates) + len(sel.failures), 8)
        self.assertEqual(sel.failures, ())
        self.assertEqual(sel.selected("bic"), (2, 1, 1, 1))
        for name in ("aic", "aicc"):
            chosen = sel.selected(name)
            self.assertTrue(
                all(g >= w for g, w in zip(chosen, (2, 1, 1, 1), strict=True))
            )
        self.assertEqual(sel.n_rows, 300)
        with self.assertRaises(ValueError):
            sel.selected("hqic")

    def test_criteria_reduce_to_output_error_selection(self) -> None:
        """For ``nc = nd = 0`` the criteria equal those of the OE selection.

        The same record, grid ``nb`` in 1..2 and ``nf`` in 0..2, and the same
        common sample: the three criteria and the selected orders agree.

        References:
            [EQ-MEAS-SIG-143]. No mathematical equation is evaluated.

        """
        u, e = draw(42, 200, 0.4)
        y = simulate_bj([1.0, 0.5], [-0.7], [], [], u, e)
        bj = select_box_jenkins_order(y, u, 2, 0, 0, 2, discard=5)
        oe = select_output_error_order(y, u, 2, 2, discard=5)
        self.assertEqual(len(bj.candidates), len(oe.candidates))
        for left, right in zip(bj.candidates, oe.candidates, strict=True):
            self.assertEqual((left.orders[0], left.orders[3]), right.orders)
            for name in ("aic", "aicc", "bic"):
                got, want = getattr(left.criteria, name), getattr(right.criteria, name)
                self.assertLess(abs(got - want), 1e-8 * abs(want))
        for name in ("aic", "aicc", "bic"):
            self.assertEqual(
                (bj.selected(name)[0], bj.selected(name)[3]), oe.selected(name)
            )

    def test_selection_validation(self) -> None:
        """Bad bounds, resolution and discard are refused.

        References:
            [EQ-MEAS-SIG-143]. No mathematical equation is evaluated.

        """
        u, e = draw(43, 80, 0.5)
        y = simulate_bj(B0, F0, C0, D0, u, e)
        with self.assertRaises(ValueError):
            select_box_jenkins_order(y, u, 2, 1, 1, 1, nb_min=0)
        with self.assertRaises(ValueError):
            select_box_jenkins_order(y, u, 2, 1, 1, 1, resolution=-1.0)
        with self.assertRaises(ValueError):
            select_box_jenkins_order(y, u, 2, 1, 1, 1, discard=80)
        with self.assertRaises(ValueError):
            select_box_jenkins_order(y, u, 1, 1, 1, 0, nf_min=1)


if __name__ == "__main__":
    unittest.main()
