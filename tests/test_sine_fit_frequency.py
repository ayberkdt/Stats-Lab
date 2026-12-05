"""Tests for the four-parameter sine fit and an AR(1) clock error.

No roadmap fixture prints values for these methods, so no ``FX-`` identifier
is used. Every expected number is a formula recomputed here by a different
route (exact signals, a Gauss-Jordan elimination coded in this file, dense
central differences of the fit of exactly shifted samples, closed forms of a
constant delay and of a linear drift of the instants, and the existing
known-frequency module) or a seeded simulation compared only within a few
Monte Carlo standard errors.

References:
    [EQ-MEAS-SIG-093], [EQ-MEAS-SIG-120], [EQ-MEAS-SIG-121],
    [EQ-MEAS-SIG-122], [EQ-MEAS-SIG-123].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    Sinusoid,
    ar1_covariance,
    fit_sine_unknown_frequency,
    sine_fit,
    sine_fit_ar1_clock_effect,
    sine_fit_frequency_covariance,
    sine_fit_frequency_jacobian,
    sine_fit_timing_effect,
)

N = 40
DT = 0.01
TIMES = tuple(n * DT for n in range(N))
W = 2.0 * math.pi * 3.3 / (N * DT)
AMP = 1.2
PHASE = 0.4
OFFSET = 0.5
P = AMP * math.cos(PHASE)
Q = AMP * math.sin(PHASE)


def model(
    times: tuple[float, ...], c: float, p: float, q: float, w: float
) -> list[float]:
    """Return ``c + p sin(w t) + q cos(w t)`` at the times.

    Args:
        times: Instants.
        c: Offset.
        p: Sine coefficient.
        q: Cosine coefficient.
        w: Angular frequency.

    Returns:
        The samples.

    References:
        [EQ-MEAS-SIG-120]. No mathematical equation is evaluated.

    """
    return [c + p * math.sin(w * t) + q * math.cos(w * t) for t in times]


def solve_dense(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Solve ``A X = B`` by Gauss-Jordan elimination with partial pivoting.

    Args:
        a: Square matrix.
        b: Right-hand sides as columns of a matrix.

    Returns:
        ``X``.

    References:
        [EQ-MEAS-SIG-121]. No mathematical equation is evaluated.

    """
    n = len(a)
    m = [list(a[i]) + list(b[i]) for i in range(n)]
    for k in range(n):
        piv = max(range(k, n), key=lambda i: abs(m[i][k]))
        m[k], m[piv] = m[piv], m[k]
        d = m[k][k]
        m[k] = [v / d for v in m[k]]
        for i in range(n):
            if i != k:
                f = m[i][k]
                m[i] = [x - f * y for x, y in zip(m[i], m[k], strict=True)]
    return [row[n:] for row in m]


def identity(n: int) -> list[list[float]]:
    """Return the identity matrix.

    Args:
        n: Size.

    Returns:
        The matrix as lists.

    References:
        [EQ-MEAS-SIG-121]. No mathematical equation is evaluated.

    """
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def fd_jacobian(
    times: tuple[float, ...], p: float, q: float, w: float
) -> list[list[float]]:
    """Return the central-difference Jacobian of the model in ``(c, p, q, w)``.

    Args:
        times: Instants.
        p: Sine coefficient.
        q: Cosine coefficient.
        w: Angular frequency.

    Returns:
        The ``N x 4`` matrix.

    References:
        [EQ-MEAS-SIG-120]. No mathematical equation is evaluated.

    """
    base = [0.0, p, q, w]
    cols = []
    for k in range(4):
        h = 1e-6 * max(1.0, abs(base[k]))
        up = list(base)
        dn = list(base)
        up[k] += h
        dn[k] -= h
        fu = model(times, *up)
        fd = model(times, *dn)
        cols.append([(a - b) / (2 * h) for a, b in zip(fu, fd, strict=True)])
    return [[cols[k][i] for k in range(4)] for i in range(len(times))]


def shifted(times: tuple[float, ...], shifts: list[float]) -> list[float]:
    """Return the true signal sampled at ``t + shift``.

    Args:
        times: Nominal instants.
        shifts: One shift per instant.

    Returns:
        ``OFFSET`` is not included: ``A sin(W (t + e) + PHASE)``.

    References:
        [EQ-MEAS-SIG-122]. No mathematical equation is evaluated.

    """
    return [
        AMP * math.sin(W * (t + e) + PHASE) for t, e in zip(times, shifts, strict=True)
    ]


def max_rel(a: list[list[float]] | tuple[tuple[float, ...], ...], b: object) -> float:
    """Return the largest absolute difference over the largest entry of ``b``.

    Args:
        a: First matrix.
        b: Second matrix.

    Returns:
        The scaled maximum difference.

    References:
        [EQ-MEAS-SIG-122]. No mathematical equation is evaluated.

    """
    bb = [list(r) for r in b]  # type: ignore[attr-defined]
    scale = max(abs(v) for r in bb for v in r)
    diff = max(
        abs(x - y)
        for ra, rb in zip(a, bb, strict=True)
        for x, y in zip(ra, rb, strict=True)
    )
    return diff / scale


class FourParameterFitTests(unittest.TestCase):
    """Fit, Jacobian and covariance of the four-parameter sine fit."""

    def test_exact_recovery_from_noise_free_record(self) -> None:
        """A noise-free record is recovered to rounding from starts 3 and 8 % off.

        References:
            [EQ-MEAS-SIG-120]. No mathematical equation is evaluated.

        """
        y = model(TIMES, OFFSET, P, Q, W)
        for factor in (1.03, 0.92, 1.0):
            fit = fit_sine_unknown_frequency(TIMES, y, W * factor)
            self.assertTrue(fit.converged)
            self.assertAlmostEqual(fit.omega / W, 1.0, delta=1e-13)
            self.assertAlmostEqual(fit.offset, OFFSET, delta=1e-12)
            self.assertAlmostEqual(fit.sine, P, delta=1e-12)
            self.assertAlmostEqual(fit.cosine, Q, delta=1e-12)
            self.assertAlmostEqual(fit.amplitude, AMP, delta=1e-12)
            self.assertAlmostEqual(fit.phase, PHASE, delta=1e-12)
            self.assertLess(fit.residual_sum_squares, 1e-22)
            self.assertLessEqual(fit.iterations, 12)

    def test_irregular_times_recovered(self) -> None:
        """Irregular sampling instants are recovered as exactly as regular ones.

        References:
            [EQ-MEAS-SIG-120]. No mathematical equation is evaluated.

        """
        rng = random.Random(5)
        times = tuple(sorted(rng.uniform(0.0, N * DT) for _ in range(30)))
        y = model(times, -0.2, 0.7, -0.3, W)
        fit = fit_sine_unknown_frequency(times, y, W * 1.04)
        self.assertAlmostEqual(fit.omega / W, 1.0, delta=1e-12)
        self.assertAlmostEqual(fit.sine, 0.7, delta=1e-11)
        self.assertAlmostEqual(fit.cosine, -0.3, delta=1e-11)

    def test_equals_three_parameter_fit_at_the_fitted_frequency(self) -> None:
        """The coefficients equal the linear fit at the fitted frequency.

        References:
            [EQ-MEAS-SIG-120]. No mathematical equation is evaluated.

        """
        rng = random.Random(11)
        y = [v + rng.gauss(0.0, 0.2) for v in model(TIMES, OFFSET, P, Q, W)]
        fit = fit_sine_unknown_frequency(TIMES, y, W * 1.02)
        self.assertTrue(fit.converged)
        lin = sine_fit(TIMES, y, [fit.omega])
        for a, b in zip(
            (fit.offset, fit.sine, fit.cosine), lin.coefficients, strict=True
        ):
            self.assertAlmostEqual(a, b, delta=1e-10)
        jac = sine_fit_frequency_jacobian(TIMES, fit.sine, fit.cosine, fit.omega)
        resid = [
            v - m
            for v, m in zip(
                y,
                model(TIMES, fit.offset, fit.sine, fit.cosine, fit.omega),
                strict=True,
            )
        ]
        for k in range(4):
            grad = sum(jac[i][k] * resid[i] for i in range(N))
            norm = math.sqrt(
                sum(jac[i][k] ** 2 for i in range(N)) * fit.residual_sum_squares
            )
            self.assertLess(abs(grad) / norm, 1e-9)
        self.assertAlmostEqual(
            fit.residual_variance * (N - 4), fit.residual_sum_squares, delta=1e-12
        )

    def test_known_frequency_start_gives_three_parameter_result(self) -> None:
        """For a noise-free record at the known frequency the two fits coincide.

        References:
            [EQ-MEAS-SIG-120]. No mathematical equation is evaluated.

        """
        y = model(TIMES, OFFSET, P, Q, W)
        lin = sine_fit(TIMES, y, [W])
        fit = fit_sine_unknown_frequency(TIMES, y, W)
        self.assertEqual(fit.start_omega, W)
        self.assertAlmostEqual(fit.start_amplitude, lin.amplitudes[0], delta=1e-13)
        for a, b in zip(
            (fit.offset, fit.sine, fit.cosine), lin.coefficients, strict=True
        ):
            self.assertAlmostEqual(a, b, delta=1e-12)

    def test_jacobian_equals_central_differences(self) -> None:
        """The analytic Jacobian equals dense central differences.

        References:
            [EQ-MEAS-SIG-120]. No mathematical equation is evaluated.

        """
        jac = sine_fit_frequency_jacobian(TIMES, P, Q, W)
        self.assertLess(max_rel(jac, fd_jacobian(TIMES, P, Q, W)), 1e-7)

    def test_covariance_equals_dense_inverse_and_schur_complement(self) -> None:
        """The covariance equals a dense inverse and the Schur complement.

        References:
            [EQ-MEAS-SIG-121]. No mathematical equation is evaluated.

        """
        sd = 0.15
        unc = sine_fit_frequency_covariance(TIMES, P, Q, W, sd)
        jac = fd_jacobian(TIMES, P, Q, W)
        normal = [
            [sum(jac[n][i] * jac[n][j] for n in range(N)) for j in range(4)]
            for i in range(4)
        ]
        inv = solve_dense(normal, identity(4))
        cov = [[sd * sd * v for v in row] for row in inv]
        self.assertLess(max_rel(cov, unc.covariance), 1e-6)
        self.assertLess(
            max_rel([[v / sd**2 for v in row] for row in normal], unc.information), 1e-6
        )
        # Schur complement: the inverse of the leading block of the covariance
        # is the information of (c, p, q) with the frequency profiled out.
        a = [row[:3] for row in normal[:3]]
        b = [normal[i][3] for i in range(3)]
        d = normal[3][3]
        schur = [[a[i][j] - b[i] * b[j] / d for j in range(3)] for i in range(3)]
        lead = [[unc.covariance[i][j] for j in range(3)] for i in range(3)]
        prod = [
            [sum(lead[i][k] * schur[k][j] for k in range(3)) / sd**2 for j in range(3)]
            for i in range(3)
        ]
        self.assertLess(max_rel(prod, identity(3)), 1e-9)
        # The known-frequency block is s^2 (X'X)^-1.
        x_inv = solve_dense(a, identity(3))
        known = [[sd * sd * v for v in row] for row in x_inv]
        self.assertLess(max_rel(known, unc.covariance_known_frequency), 1e-6)
        for i in range(3):
            self.assertGreaterEqual(unc.inflation[i], 1.0)
            self.assertAlmostEqual(
                unc.inflation[i],
                unc.covariance[i][i] / unc.covariance_known_frequency[i][i],
                delta=1e-12,
            )
        for i in range(4):
            self.assertAlmostEqual(
                unc.standard_deviations[i], math.sqrt(unc.covariance[i][i]), delta=1e-15
            )

    def test_polar_covariance_equals_finite_difference_delta_method(self) -> None:
        """The covariance of ``(R, phi, w)`` equals ``G C G'`` with a numerical ``G``.

        References:
            [EQ-MEAS-SIG-121]. No mathematical equation is evaluated.

        """
        unc = sine_fit_frequency_covariance(TIMES, P, Q, W, 0.1)

        def polar(c: float, p: float, q: float, w: float) -> list[float]:
            """Return ``(R, phi, w)``.

            Args:
                c: Offset (unused).
                p: Sine coefficient.
                q: Cosine coefficient.
                w: Frequency.

            Returns:
                The polar triple.

            References:
                [EQ-MEAS-SIG-121]. No mathematical equation is evaluated.

            """
            return [math.hypot(p, q), math.atan2(q, p), w]

        base = [0.0, P, Q, W]
        g = [[0.0] * 4 for _ in range(3)]
        for k in range(4):
            h = 1e-6 * max(1.0, abs(base[k]))
            up = list(base)
            dn = list(base)
            up[k] += h
            dn[k] -= h
            fu = polar(*up)
            fd = polar(*dn)
            for r in range(3):
                g[r][k] = (fu[r] - fd[r]) / (2 * h)
        cov = unc.covariance
        gc = [
            [sum(g[r][k] * cov[k][j] for k in range(4)) for j in range(4)]
            for r in range(3)
        ]
        gcg = [
            [sum(gc[r][k] * g[s][k] for k in range(4)) for s in range(3)]
            for r in range(3)
        ]
        self.assertLess(max_rel(gcg, unc.covariance_polar), 1e-6)
        self.assertAlmostEqual(unc.amplitude_phase_omega[0], AMP, delta=1e-13)
        self.assertAlmostEqual(unc.amplitude_phase_omega[1], PHASE, delta=1e-13)

    def test_seeded_noise_matches_fisher_covariance(self) -> None:
        """Seeded replications: mean, variance ratios and coverage of ``w`` within MCSE.

        References:
            [EQ-MEAS-SIG-120], [EQ-MEAS-SIG-121]. No mathematical equation is evaluated.

        """
        sd = 0.2
        reps = 800
        unc = sine_fit_frequency_covariance(TIMES, P, Q, W, sd)
        truth = (OFFSET, P, Q, W)
        clean = model(TIMES, *truth)
        rng = random.Random(20261203)
        est: list[list[float]] = []
        cover = 0
        s2 = []
        for _ in range(reps):
            y = [v + rng.gauss(0.0, sd) for v in clean]
            fit = fit_sine_unknown_frequency(TIMES, y, W * 1.02)
            est.append([fit.offset, fit.sine, fit.cosine, fit.omega])
            s2.append(fit.residual_variance)
            if abs(fit.omega - W) <= 1.96 * unc.standard_deviations[3]:
                cover += 1
        for k in range(4):
            col = [e[k] for e in est]
            mean = sum(col) / reps
            var = sum((v - mean) ** 2 for v in col) / (reps - 1)
            se_mean = math.sqrt(unc.covariance[k][k] / reps)
            self.assertLess(abs(mean - truth[k]), 4.0 * se_mean, msg=f"mean {k}")
            ratio = var / unc.covariance[k][k]
            self.assertLess(
                abs(ratio - 1.0), 4.0 * math.sqrt(2.0 / (reps - 1)), msg=f"var {k}"
            )
        mcse = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(cover / reps - 0.95), 4.0 * mcse)
        mean_s2 = sum(s2) / reps
        self.assertLess(
            abs(mean_s2 / sd**2 - 1.0), 4.0 * math.sqrt(2.0 / ((N - 4) * reps))
        )

    def test_validation(self) -> None:
        """Invalid inputs are refused with ``ValueError``.

        References:
            [EQ-MEAS-SIG-120]. No mathematical equation is evaluated.

        """
        y = model(TIMES, OFFSET, P, Q, W)
        with self.assertRaises(ValueError):
            fit_sine_unknown_frequency(TIMES, y, 0.0)
        with self.assertRaises(ValueError):
            fit_sine_unknown_frequency(TIMES[:4], y[:4], W)
        with self.assertRaises(ValueError):
            fit_sine_unknown_frequency(TIMES, y[:-1], W)
        with self.assertRaises(ValueError):
            fit_sine_unknown_frequency(TIMES, y, W, max_iterations=0)
        with self.assertRaises(ValueError):
            sine_fit_frequency_covariance(TIMES, 0.0, 0.0, W, 0.1)
        with self.assertRaises(ValueError):
            sine_fit_frequency_covariance(TIMES, P, Q, W, -0.1)


class ClockErrorTests(unittest.TestCase):
    """AR(1) clock error through the three- and four-parameter fits."""

    def test_ar1_covariance_entries(self) -> None:
        """The matrix is ``s^2 rho^|i-j|``, the identity for ``rho = 0``.

        References:
            [EQ-MEAS-SIG-122]. No mathematical equation is evaluated.

        """
        cov = ar1_covariance(5, 0.3, 0.6)
        for i in range(5):
            for j in range(5):
                self.assertAlmostEqual(cov[i][j], 0.09 * 0.6 ** abs(i - j), delta=1e-15)
        cov0 = ar1_covariance(4, 2.0, 0.0)
        self.assertEqual(cov0[1][1], 4.0)
        self.assertEqual(cov0[1][2], 0.0)
        with self.assertRaises(ValueError):
            ar1_covariance(3, 1.0, 1.5)
        with self.assertRaises(ValueError):
            ar1_covariance(3, -1.0, 0.5)
        with self.assertRaises(ValueError):
            ar1_covariance(0, 1.0, 0.5)

    def test_white_and_common_limits_equal_existing_known_frequency_module(
        self,
    ) -> None:
        """At ``rho = 0`` and ``rho = 1`` the earlier result is reproduced.

        References:
            [EQ-MEAS-SIG-093], [EQ-MEAS-SIG-122]. No mathematical equation is evaluated.

        """
        sd = 0.002
        comp = [Sinusoid(AMP, W, PHASE)]
        for rho, kind in ((0.0, "independent"), (1.0, "common")):
            mine = sine_fit_ar1_clock_effect(
                TIMES, W, AMP, PHASE, sd, rho, frequency_known=True
            )
            old = sine_fit_timing_effect(TIMES, comp, sd, correlation=kind)
            self.assertLess(
                max_rel(mine.covariance_timing, old.covariance_theta), 1e-12
            )
            self.assertLess(
                max_rel(mine.covariance_polar_timing, old.covariance_polar), 1e-12
            )
            self.assertAlmostEqual(mine.polar[0], old.amplitudes[0], delta=1e-14)
            self.assertAlmostEqual(mine.polar[1], old.phases[0], delta=1e-14)

    def test_constant_delay_shifts_phase_only(self) -> None:
        """At ``rho = 1`` only the phase moves, with variance ``w^2 s^2``.

        A constant delay ``d`` turns ``A sin(w t + phi)`` into
        ``A sin(w t + phi + w d)``,
        so the exact fit moves by ``w d`` in phase and by nothing else.

        References:
            [EQ-MEAS-SIG-123]. No mathematical equation is evaluated.

        """
        sd = 0.003
        for known in (True, False):
            eff = sine_fit_ar1_clock_effect(
                TIMES, W, AMP, PHASE, sd, 1.0, frequency_known=known
            )
            pol = eff.covariance_polar_timing
            scale = (W * sd) ** 2
            self.assertLess(abs(pol[0][0]), 1e-12 * scale)
            self.assertAlmostEqual(pol[1][1] / scale, 1.0, delta=1e-12)
            if not known:
                self.assertLess(abs(pol[2][2]), 1e-12 * scale)
                self.assertLess(abs(pol[1][2]), 1e-12 * scale)
        # exact fit of a delayed record
        d = 0.0017
        y = [OFFSET + v for v in shifted(TIMES, [d] * N)]
        fit = fit_sine_unknown_frequency(TIMES, y, W * 1.03)
        self.assertAlmostEqual(fit.omega / W, 1.0, delta=1e-13)
        self.assertAlmostEqual(fit.amplitude, AMP, delta=1e-12)
        self.assertAlmostEqual(fit.phase - PHASE, W * d, delta=1e-12)
        # the linear map of a unit delay is the exact phase response to first order
        eff = sine_fit_ar1_clock_effect(TIMES, W, AMP, PHASE, sd, 1.0)
        shift = [
            sum(eff.gain[k][n] * eff.derivative[n] for n in range(N)) for k in range(4)
        ]
        self.assertAlmostEqual(shift[3], 0.0, delta=1e-10)
        self.assertAlmostEqual(shift[1], -W * Q, delta=1e-10)
        self.assertAlmostEqual(shift[2], W * P, delta=1e-10)

    def test_linear_drift_rescales_frequency(self) -> None:
        """A drift ``d_n = r t_n`` multiplies the frequency by ``1 + r`` exactly.

        References:
            [EQ-MEAS-SIG-123]. No mathematical equation is evaluated.

        """
        r = 0.004
        y = [OFFSET + v for v in shifted(TIMES, [r * t for t in TIMES])]
        fit = fit_sine_unknown_frequency(TIMES, y, W * 1.01)
        self.assertAlmostEqual(fit.omega / (W * (1.0 + r)), 1.0, delta=1e-13)
        self.assertAlmostEqual(fit.amplitude, AMP, delta=1e-12)
        self.assertAlmostEqual(fit.phase, PHASE, delta=1e-11)
        eff = sine_fit_ar1_clock_effect(TIMES, W, AMP, PHASE, 0.001, 0.5)
        lin = sum(eff.gain[3][n] * eff.derivative[n] * TIMES[n] for n in range(N))
        self.assertAlmostEqual(lin / W, 1.0, delta=1e-10)
        for k in (1, 2):
            val = sum(eff.gain[k][n] * eff.derivative[n] * TIMES[n] for n in range(N))
            self.assertAlmostEqual(val, 0.0, delta=1e-10)

    def test_linear_map_equals_dense_finite_differences_of_exact_fits(self) -> None:
        """``L D`` equals the central-difference Jacobian of the fit of shifted samples.

        References:
            [EQ-MEAS-SIG-122]. No mathematical equation is evaluated.

        """
        h = 1e-6
        for known in (True, False):
            eff = sine_fit_ar1_clock_effect(
                TIMES, W, AMP, PHASE, 0.001, 0.7, frequency_known=known
            )
            m = len(eff.gain)
            cols = []
            for n in range(N):
                est = []
                for sign in (1.0, -1.0):
                    e = [0.0] * N
                    e[n] = sign * h
                    y = [OFFSET + v for v in shifted(TIMES, e)]
                    if known:
                        f = sine_fit(TIMES, y, [W]).coefficients
                        est.append(list(f))
                    else:
                        g = fit_sine_unknown_frequency(TIMES, y, W)
                        est.append([g.offset, g.sine, g.cosine, g.omega])
                cols.append(
                    [(a - b) / (2 * h) for a, b in zip(est[0], est[1], strict=True)]
                )
            jac = [[cols[n][k] for n in range(N)] for k in range(m)]
            analytic = [
                [eff.gain[k][n] * eff.derivative[n] for n in range(N)] for k in range(m)
            ]
            self.assertLess(max_rel(analytic, jac), 5e-5, msg=f"known={known}")
            # the covariance is built from the same map
            cov_d = ar1_covariance(N, 0.001, 0.7)
            ld = [
                [sum(jac[k][i] * cov_d[i][j] for i in range(N)) for j in range(N)]
                for k in range(m)
            ]
            cov = [
                [sum(ld[k][j] * jac[s][j] for j in range(N)) for s in range(m)]
                for k in range(m)
            ]
            self.assertLess(max_rel(cov, eff.covariance_timing), 1e-4)

    def test_rho_zero_covariance_is_diagonal_form(self) -> None:
        """At ``rho = 0`` the covariance is ``s^2 L D^2 L'``, noise adds ``s^2 L L'``.

        References:
            [EQ-MEAS-SIG-122]. No mathematical equation is evaluated.

        """
        sd = 0.002
        noise = 0.05
        eff = sine_fit_ar1_clock_effect(TIMES, W, AMP, PHASE, sd, 0.0, noise_sd=noise)
        m = len(eff.gain)
        for i in range(m):
            for j in range(m):
                t = sd**2 * sum(
                    eff.gain[i][n] * eff.derivative[n] ** 2 * eff.gain[j][n]
                    for n in range(N)
                )
                z = noise**2 * sum(eff.gain[i][n] * eff.gain[j][n] for n in range(N))
                self.assertAlmostEqual(eff.covariance_timing[i][j], t, delta=1e-15)
                self.assertAlmostEqual(eff.covariance_noise[i][j], z, delta=1e-15)
                self.assertAlmostEqual(eff.covariance[i][j], t + z, delta=1e-15)
        # L L' is the inverse information, J' J of the design
        jac = fd_jacobian(TIMES, P, Q, W)
        normal = [
            [sum(jac[n][i] * jac[n][j] for n in range(N)) for j in range(4)]
            for i in range(4)
        ]
        inv = solve_dense(normal, identity(4))
        scaled = [[noise**2 * v for v in row] for row in inv]
        self.assertLess(max_rel(scaled, eff.covariance_noise), 1e-6)

    def test_seeded_simulation_of_ar1_instants(self) -> None:
        """Seeded AR(1) instants: variances of both fits within Monte Carlo error.

        References:
            [EQ-MEAS-SIG-122]. No mathematical equation is evaluated.

        """
        sd = 2.0e-4
        rho = 0.8
        noise = 0.01
        reps = 1200
        eff3 = sine_fit_ar1_clock_effect(
            TIMES, W, AMP, PHASE, sd, rho, frequency_known=True, noise_sd=noise
        )
        eff4 = sine_fit_ar1_clock_effect(TIMES, W, AMP, PHASE, sd, rho, noise_sd=noise)
        rng = random.Random(77)
        s_inn = math.sqrt(1.0 - rho * rho)
        est3: list[list[float]] = []
        est4: list[list[float]] = []
        for _ in range(reps):
            d = [rng.gauss(0.0, sd)]
            for _ in range(N - 1):
                d.append(rho * d[-1] + s_inn * rng.gauss(0.0, sd))
            y = [OFFSET + v + rng.gauss(0.0, noise) for v in shifted(TIMES, d)]
            est3.append(list(sine_fit(TIMES, y, [W]).coefficients))
            g = fit_sine_unknown_frequency(TIMES, y, W)
            est4.append([g.offset, g.sine, g.cosine, g.omega])
        tol = 4.0 * math.sqrt(2.0 / (reps - 1))
        for est, eff, truth in (
            (est3, eff3, (OFFSET, P, Q)),
            (est4, eff4, (OFFSET, P, Q, W)),
        ):
            m = len(truth)
            means = [sum(e[k] for e in est) / reps for k in range(m)]
            for k in range(m):
                var = sum((e[k] - means[k]) ** 2 for e in est) / (reps - 1)
                self.assertLess(
                    abs(var / eff.covariance[k][k] - 1.0), tol, msg=f"{m} {k}"
                )
                se = math.sqrt(eff.covariance[k][k] / reps)
                self.assertLess(abs(means[k] - truth[k]), 4.0 * se)
            # one correlation, to within 4 / sqrt(reps)
            cov01 = sum((e[1] - means[1]) * (e[2] - means[2]) for e in est) / (reps - 1)
            corr = cov01 / math.sqrt(
                sum((e[1] - means[1]) ** 2 for e in est)
                / (reps - 1)
                * sum((e[2] - means[2]) ** 2 for e in est)
                / (reps - 1)
            )
            pred = eff.covariance[1][2] / math.sqrt(
                eff.covariance[1][1] * eff.covariance[2][2]
            )
            self.assertLess(abs(corr - pred), 4.0 / math.sqrt(reps))
        # the unknown frequency costs precision in the timing part too
        self.assertGreater(eff4.covariance_timing[1][1], 0.0)

    def test_validation(self) -> None:
        """Invalid inputs are refused with ``ValueError``.

        References:
            [EQ-MEAS-SIG-122]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            sine_fit_ar1_clock_effect(TIMES, W, 0.0, PHASE, 0.001, 0.5)
        with self.assertRaises(ValueError):
            sine_fit_ar1_clock_effect(TIMES, -W, AMP, PHASE, 0.001, 0.5)
        with self.assertRaises(ValueError):
            sine_fit_ar1_clock_effect(TIMES, W, AMP, PHASE, 0.001, 1.2)
        with self.assertRaises(ValueError):
            sine_fit_ar1_clock_effect(TIMES, W, AMP, PHASE, 0.001, 0.5, noise_sd=-1.0)
        with self.assertRaises(ValueError):
            sine_fit_ar1_clock_effect(TIMES[:3], W, AMP, PHASE, 0.001, 0.5)


if __name__ == "__main__":
    unittest.main()
