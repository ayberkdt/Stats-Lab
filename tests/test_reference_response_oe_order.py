"""Tests for the response against an uncertain reference and OE order selection.

No roadmap fixture prints values for these methods, so no ``FX-`` identifier
is used. Every expected number is a formula recomputed here by a different
route (hand cases with closed forms, complex arithmetic and dense central
differences for the polar chain, the known-reference division formula, a
recursion coded in this file for the output-error simulation, closed
chi-square tails for one and two degrees of freedom) or a seeded simulation
compared only within a few Monte Carlo standard errors.

References:
    [EQ-MEAS-SIG-093], [EQ-MEAS-SIG-130], [EQ-MEAS-SIG-131],
    [EQ-MEAS-SIG-132], [EQ-MEAS-SIG-133], [EQ-MEAS-SIG-134].

"""

from __future__ import annotations

import cmath
import math
import random
import unittest

from uncertis.measurement import (
    asymptotic_overfit_probability,
    known_reference_response,
    output_error_criteria,
    reference_response,
    select_output_error_order,
    selection_frequencies,
    sine_fit,
    sine_fit_gain,
    sine_reference_response,
)
from uncertis.numerics.linalg import cholesky

N = 64
DT = 0.01
TIMES = tuple(n * DT for n in range(N))
W = 2.0 * math.pi * 4.3 / (N * DT)

ZY = complex(0.9, 0.4)
ZR = complex(1.1, -0.3)
COV4 = (
    (0.010, 0.002, 0.003, 0.001),
    (0.002, 0.020, 0.000, 0.002),
    (0.003, 0.000, 0.015, -0.002),
    (0.001, 0.002, -0.002, 0.012),
)
CAL = (1.05, 0.2)
CAL_COV = ((0.0004, 0.0001), (0.0001, 0.0009))
THETA = (0.9, 0.4, 1.1, -0.3, 1.05, 0.2)


def polar_map(theta: tuple[float, ...]) -> tuple[float, float]:
    """Return ``(|H|, arg H)`` of ``H = g e^(i gamma) z_y / z_r`` by complex arithmetic.

    Args:
        theta: ``(p_y, q_y, p_r, q_r, g, gamma)``.

    Returns:
        Magnitude and unwrapped phase ``gamma + arg z_y - arg z_r``.

    References:
        [EQ-MEAS-SIG-130]. No mathematical equation is evaluated.

    """
    py, qy, pr, qr, g, gamma = theta
    zy, zr = complex(py, qy), complex(pr, qr)
    return (
        abs(g * zy / zr),
        gamma + cmath.phase(zy) - cmath.phase(zr),
    )


def central_jacobian(theta: tuple[float, ...], h: float) -> list[list[float]]:
    """Return the central-difference Jacobian of :func:`polar_map`.

    Args:
        theta: Parameter vector.
        h: Step.

    Returns:
        The ``2 x 6`` Jacobian.

    References:
        [EQ-MEAS-SIG-130]. No mathematical equation is evaluated.

    """
    rows = [[0.0] * 6 for _ in range(2)]
    for j in range(6):
        up, down = list(theta), list(theta)
        up[j] += h
        down[j] -= h
        fu, fd = polar_map(tuple(up)), polar_map(tuple(down))
        for k in range(2):
            rows[k][j] = (fu[k] - fd[k]) / (2.0 * h)
    return rows


def central_hessian(theta: tuple[float, ...], k: int, h: float) -> list[list[float]]:
    """Return the second-difference Hessian of output ``k`` of :func:`polar_map`.

    Args:
        theta: Parameter vector.
        k: ``0`` for the magnitude, ``1`` for the phase.
        h: Step.

    Returns:
        The ``6 x 6`` Hessian.

    References:
        [EQ-MEAS-SIG-131]. No mathematical equation is evaluated.

    """
    out = [[0.0] * 6 for _ in range(6)]
    for i in range(6):
        for j in range(6):

            def value(di: float, dj: float, i: int = i, j: int = j) -> float:
                """Return output ``k`` at a shifted parameter vector.

                Args:
                    di: Shift of parameter ``i``.
                    dj: Shift of parameter ``j``.
                    i: First index.
                    j: Second index.

                Returns:
                    The output value.

                References:
                    [EQ-MEAS-SIG-131]. No mathematical equation is evaluated.

                """
                t = list(theta)
                t[i] += di
                t[j] += dj
                return polar_map(tuple(t))[k]

            out[i][j] = (value(h, h) - value(h, -h) - value(-h, h) + value(-h, -h)) / (
                4.0 * h * h
            )
    return out


def block_covariance(
    cov4: tuple[tuple[float, ...], ...], cal: tuple[tuple[float, float], ...]
) -> list[list[float]]:
    """Return the ``6 x 6`` block-diagonal covariance of the parameters.

    Args:
        cov4: Covariance of the four coefficients.
        cal: Covariance of ``(g, gamma)``.

    Returns:
        The block matrix.

    References:
        [EQ-MEAS-SIG-130]. No mathematical equation is evaluated.

    """
    sigma = [[0.0] * 6 for _ in range(6)]
    for i in range(4):
        for j in range(4):
            sigma[i][j] = cov4[i][j]
    for i in range(2):
        for j in range(2):
            sigma[4 + i][4 + j] = cal[i][j]
    return sigma


def quad(jac_row: list[float], sigma: list[list[float]], other: list[float]) -> float:
    """Return ``a' S b`` for two vectors.

    Args:
        jac_row: Vector ``a``.
        sigma: Matrix ``S``.
        other: Vector ``b``.

    Returns:
        The bilinear form.

    References:
        [EQ-MEAS-SIG-130]. No mathematical equation is evaluated.

    """
    return math.fsum(
        jac_row[i] * sigma[i][j] * other[j] for i in range(6) for j in range(6)
    )


class ReferenceResponseAnalytic(unittest.TestCase):
    """Closed forms and dense differences of the ratio of two amplitudes."""

    def test_hand_case_variance_and_calibration_share(self) -> None:
        """A real ratio ``2 / 1`` with isotropic errors has a closed variance."""
        s2 = 0.0004
        cov = tuple(tuple(s2 if i == j else 0.0 for j in range(4)) for i in range(4))
        result = reference_response(
            complex(2.0, 0.0),
            complex(1.0, 0.0),
            cov,
            calibration_covariance=((0.01, 0.0), (0.0, 0.0025)),
        )
        # dM/dp_y = 1, dM/dp_r = -2 (q parts vanish); dPhi/dq_y = 1/2, dPhi/dq_r = -1
        self.assertAlmostEqual(result.gain, 2.0, delta=2e-12)
        self.assertAlmostEqual(result.phase, 0.0, delta=1e-12)
        fit = result.covariance_fit
        self.assertAlmostEqual(fit[0][0], 5.0 * s2, delta=1e-12 * 5.0 * s2)
        self.assertAlmostEqual(fit[1][1], 1.25 * s2, delta=1e-12 * 1.25 * s2)
        self.assertAlmostEqual(fit[0][1], 0.0, delta=1e-18)
        cal = result.covariance_calibration
        self.assertAlmostEqual(cal[0][0], (2.0 / 1.0) ** 2 * 0.01, delta=1e-14)
        self.assertAlmostEqual(cal[1][1], 0.0025, delta=1e-16)
        total = result.covariance
        self.assertAlmostEqual(total[0][0], fit[0][0] + cal[0][0], delta=1e-15)
        # a correlated pair of real parts shrinks the variance of the ratio
        rho = 0.6
        cov_rho = [list(row) for row in cov]
        cov_rho[0][2] = cov_rho[2][0] = rho * s2
        shrunk = reference_response(complex(2.0, 0.0), complex(1.0, 0.0), cov_rho)
        expected = s2 * (1.0 + 4.0 - 4.0 * rho)
        self.assertAlmostEqual(
            shrunk.covariance[0][0], expected, delta=1e-12 * expected
        )

    def test_hand_case_second_order_bias(self) -> None:
        """The bias of ``2 / 1`` is ``1.25 s^2``, less ``rho s^2`` when correlated."""
        s2 = 0.0004
        cov = [[s2 if i == j else 0.0 for j in range(4)] for i in range(4)]
        result = reference_response(complex(2.0, 0.0), complex(1.0, 0.0), cov)
        self.assertAlmostEqual(result.bias_gain, 1.25 * s2, delta=1e-12 * s2)
        rho = 0.6
        cov[0][2] = cov[2][0] = rho * s2
        correlated = reference_response(complex(2.0, 0.0), complex(1.0, 0.0), cov)
        self.assertAlmostEqual(
            correlated.bias_gain, (1.25 - rho) * s2, delta=1e-12 * s2
        )
        # a gain-only uncertainty has no second order effect on the magnitude
        gain_only = reference_response(
            complex(2.0, 0.0),
            complex(1.0, 0.0),
            [[0.0] * 4 for _ in range(4)],
            calibration_covariance=((0.01, 0.0), (0.0, 0.0)),
        )
        self.assertEqual(gain_only.bias_gain, 0.0)

    def test_jacobian_and_hessians_against_dense_differences(self) -> None:
        """The analytic Jacobian and Hessians equal central differences."""
        result = reference_response(
            ZY, ZR, COV4, calibration=CAL, calibration_covariance=CAL_COV
        )
        jac = central_jacobian(THETA, 1e-5)
        err_j = max(
            abs(jac[k][j] - result.jacobian[k][j]) for k in range(2) for j in range(6)
        )
        self.assertLess(err_j, 1e-9)
        err_h = 0.0
        for k, hess in enumerate((result.hessian_gain, result.hessian_phase)):
            dense = central_hessian(THETA, k, 1e-4)
            err_h = max(
                err_h,
                max(abs(dense[i][j] - hess[i][j]) for i in range(6) for j in range(6)),
            )
        self.assertLess(err_h, 1e-6)
        sigma = block_covariance(COV4, CAL_COV)
        for a in range(2):
            for b in range(2):
                value = quad(jac[a], sigma, jac[b])
                self.assertAlmostEqual(
                    result.covariance[a][b], value, delta=1e-8 * abs(value) + 1e-12
                )

    def test_known_reference_limit_at_zero_reference_uncertainty(self) -> None:
        """Zero reference and calibration uncertainty give the division formula."""
        cov_y = ((0.010, 0.002), (0.002, 0.020))
        full = [[0.0] * 4 for _ in range(4)]
        for i in range(2):
            for j in range(2):
                full[i][j] = cov_y[i][j]
        general = reference_response(ZY, ZR, full)
        known = known_reference_response(ZY, cov_y, ZR)
        self.assertAlmostEqual(abs(general.response - known.response), 0.0, delta=1e-15)
        self.assertAlmostEqual(general.gain, known.gain, delta=1e-12 * known.gain)
        self.assertAlmostEqual(general.phase, known.phase, delta=1e-12)
        for a in range(2):
            for b in range(2):
                self.assertAlmostEqual(
                    general.covariance[a][b],
                    known.covariance[a][b],
                    delta=1e-12 * abs(known.covariance[a][b]),
                )
        self.assertAlmostEqual(
            general.bias_gain, known.bias_gain, delta=1e-12 * abs(known.bias_gain)
        )
        # a nominal calibration G acts as the reference amplitude z_r / G
        g, gamma = 1.05, 0.2
        calibrated = reference_response(ZY, ZR, full, calibration=(g, gamma))
        scaled = known_reference_response(ZY, cov_y, ZR / (g * cmath.exp(1j * gamma)))
        self.assertAlmostEqual(calibrated.gain, scaled.gain, delta=1e-12 * scaled.gain)
        self.assertAlmostEqual(calibrated.phase, scaled.phase, delta=1e-12)
        for a in range(2):
            for b in range(2):
                self.assertAlmostEqual(
                    calibrated.covariance[a][b],
                    scaled.covariance[a][b],
                    delta=1e-12 * abs(scaled.covariance[a][b]),
                )

    def test_reference_uncertainty_adds_to_the_known_reference_result(self) -> None:
        """An uncertain reference never has a smaller gain variance here."""
        cov_y = ((0.010, 0.002), (0.002, 0.020))
        known = known_reference_response(ZY, cov_y, ZR)
        full = reference_response(ZY, ZR, COV4)
        # with independent fits the reference noise only adds variance
        indep = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            indep[i][i] = COV4[i][i]
        indep[0][1] = indep[1][0] = COV4[0][1]
        indep[2][3] = indep[3][2] = COV4[2][3]
        added = reference_response(ZY, ZR, indep)
        self.assertGreater(added.covariance[0][0], known.covariance[0][0])
        self.assertGreater(added.covariance[1][1], known.covariance[1][1])
        self.assertNotEqual(full.covariance[0][0], added.covariance[0][0])

    def test_input_errors_are_refused(self) -> None:
        """Invalid amplitudes, calibrations and covariances raise ValueError."""
        zero = [[0.0] * 4 for _ in range(4)]
        with self.assertRaises(ValueError):
            reference_response(0j, ZR, zero)
        with self.assertRaises(ValueError):
            reference_response(ZY, complex(math.inf, 0.0), zero)
        with self.assertRaises(ValueError):
            reference_response(ZY, ZR, zero, calibration=(0.0, 0.1))
        with self.assertRaises(ValueError):
            reference_response(ZY, ZR, [[0.0] * 3 for _ in range(3)])
        asymmetric = [list(r) for r in COV4]
        asymmetric[0][1] = 0.5
        with self.assertRaises(ValueError):
            reference_response(ZY, ZR, asymmetric)
        with self.assertRaises(ValueError):
            known_reference_response(ZY, ((1.0, 0.0), (0.0, 1.0)), 0j)


class ReferenceResponseSimulation(unittest.TestCase):
    """Seeded simulation of the bias and covariance of the ratio."""

    def simulate_ratio(self, scale: float, seed: int) -> dict[str, float]:
        """Sample the six parameters and return the moments of ``(M, Phi)``.

        Args:
            scale: Factor on every standard deviation of the error.
            seed: Seed of the generator.

        Returns:
            Predicted and sampled bias, variances, correlation and Monte Carlo
            standard errors.

        References:
            [EQ-MEAS-SIG-130], [EQ-MEAS-SIG-131]. No mathematical equation is
            evaluated.

        """
        zy, zr = complex(2.0, 0.3), complex(1.0, 0.1)
        s2 = (0.08 * scale) ** 2
        cov = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            cov[i][i] = s2
        cov[0][2] = cov[2][0] = 0.5 * s2
        cov[1][3] = cov[3][1] = -0.3 * s2
        cal = (
            (0.0009 * scale**2, 0.0002 * scale**2),
            (0.0002 * scale**2, 0.0016 * scale**2),
        )
        calibration = (1.1, 0.3)
        result = reference_response(
            zy, zr, cov, calibration=calibration, calibration_covariance=cal
        )
        sigma = block_covariance(tuple(tuple(r) for r in cov), cal)
        lower = cholesky(tuple(tuple(r) for r in sigma))
        centre = (zy.real, zy.imag, zr.real, zr.imag, *calibration)
        rng = random.Random(seed)
        reps = 40000
        gains, phases = [], []
        for _ in range(reps):
            z = [rng.gauss(0.0, 1.0) for _ in range(6)]
            theta = tuple(
                centre[i] + math.fsum(lower[i][j] * z[j] for j in range(6))
                for i in range(6)
            )
            m, p = polar_map(theta)
            gains.append(m)
            phases.append(p)
        mean_m = math.fsum(gains) / reps
        mean_p = math.fsum(phases) / reps
        base_m, base_p = polar_map(centre)
        var_m = math.fsum((v - mean_m) ** 2 for v in gains) / (reps - 1)
        var_p = math.fsum((v - mean_p) ** 2 for v in phases) / (reps - 1)
        cov_mp = math.fsum(
            (a - mean_m) * (b - mean_p) for a, b in zip(gains, phases, strict=True)
        ) / (reps - 1)
        return {
            "reps": float(reps),
            "bias_m_error": (mean_m - base_m) - result.bias_gain,
            "bias_p_error": (mean_p - base_p) - result.bias_phase,
            "bias_m": result.bias_gain,
            "mcse_m": math.sqrt(var_m / reps),
            "mcse_p": math.sqrt(var_p / reps),
            "var_m_ratio": var_m / result.covariance[0][0],
            "var_p_ratio": var_p / result.covariance[1][1],
            "corr_error": cov_mp / math.sqrt(var_m * var_p) - result.correlation,
        }

    def test_bias_of_the_ratio_from_sampled_coefficients(self) -> None:
        """The second-order bias equals the sampled bias within 4 standard errors."""
        out = self.simulate_ratio(1.0, 20261203)
        self.assertLess(abs(out["bias_m_error"]), 4.0 * out["mcse_m"])
        self.assertLess(abs(out["bias_p_error"]), 4.0 * out["mcse_p"])
        # the bias is resolved: dropping it would be a clear mistake
        self.assertGreater(abs(out["bias_m"]), 5.0 * out["mcse_m"])
        # the first-order variance is only a leading term at this error size
        self.assertLess(abs(out["var_m_ratio"] - 1.0), 0.08)

    def test_covariance_of_the_ratio_from_sampled_coefficients(self) -> None:
        """At half the error the first-order covariance and correlation hold."""
        out = self.simulate_ratio(0.5, 20261204)
        tol = 4.0 * math.sqrt(2.0 / (out["reps"] - 1))
        self.assertLess(abs(out["var_m_ratio"] - 1.0), tol)
        self.assertLess(abs(out["var_p_ratio"] - 1.0), tol)
        self.assertLess(abs(out["corr_error"]), 4.0 / math.sqrt(out["reps"]))

    def test_two_sine_records_with_correlated_noise(self) -> None:
        """Sine fits of two noisy records follow the covariance of the response."""
        s_y, s_r, rho = 0.2, 0.15, 0.6
        a_y, ph_y = 1.5, 0.4
        a_r, ph_r = 1.0, -0.2
        cal = (1.04, 0.1)
        cal_cov = ((0.0004, 0.0), (0.0, 0.0001))
        true_y = [a_y * math.sin(W * t + ph_y) + 0.3 for t in TIMES]
        true_r = [a_r * math.sin(W * t + ph_r) - 0.1 for t in TIMES]
        rng = random.Random(77)
        reps = 600
        responses = []
        coefficients = []
        reference_result = None
        for _ in range(reps):
            e1 = [rng.gauss(0.0, 1.0) for _ in TIMES]
            e2 = [rng.gauss(0.0, 1.0) for _ in TIMES]
            y = [v + s_y * a for v, a in zip(true_y, e1, strict=True)]
            r = [
                v + s_r * (rho * a + math.sqrt(1.0 - rho * rho) * b)
                for v, a, b in zip(true_r, e1, e2, strict=True)
            ]
            out = sine_reference_response(
                TIMES,
                y,
                r,
                W,
                noise_device=s_y,
                noise_reference=s_r,
                noise_correlation=rho,
                calibration=cal,
                calibration_covariance=cal_cov,
            )
            reference_result = out.result
            coefficients.append(
                (
                    out.device_fit.coefficients[1],
                    out.device_fit.coefficients[2],
                    out.reference_fit.coefficients[1],
                    out.reference_fit.coefficients[2],
                )
            )
            gain_cal = rng.gauss(cal[0], math.sqrt(cal_cov[0][0]))
            phase_cal = rng.gauss(cal[1], math.sqrt(cal_cov[1][1]))
            zy = complex(*coefficients[-1][:2])
            zr = complex(*coefficients[-1][2:])
            h = gain_cal * zy / zr * cmath.exp(1j * phase_cal)
            responses.append((abs(h), cmath.phase(h)))
        assert reference_result is not None
        # covariance of the four coefficients: the same matrix in every record
        mean = [math.fsum(c[i] for c in coefficients) / reps for i in range(4)]
        tol = 4.0 * math.sqrt(2.0 / (reps - 1))
        gain_matrix = sine_fit_gain(TIMES, (W,))
        block = [
            [
                math.fsum(
                    gain_matrix[1 + i][n] * gain_matrix[1 + j][n] for n in range(N)
                )
                for j in range(2)
            ]
            for i in range(2)
        ]
        for i in range(4):
            sample = math.fsum((c[i] - mean[i]) ** 2 for c in coefficients) / (reps - 1)
            scale = (s_y, s_y, s_r, s_r)[i] ** 2 * block[i % 2][i % 2]
            self.assertLess(abs(sample / scale - 1.0), tol)
        cross = math.fsum((c[0] - mean[0]) * (c[2] - mean[2]) for c in coefficients) / (
            reps - 1
        )
        expected_cross = rho * s_y * s_r * block[0][0]
        corr = cross / math.sqrt(s_y**2 * block[0][0] * s_r**2 * block[0][0])
        self.assertLess(
            abs(corr - expected_cross / (s_y * s_r * block[0][0])),
            4.0 / math.sqrt(reps),
        )
        # covariance of the response against the first-order formula
        mm = math.fsum(m for m, _ in responses) / reps
        mp = math.fsum(p for _, p in responses) / reps
        var_m = math.fsum((m - mm) ** 2 for m, _ in responses) / (reps - 1)
        var_p = math.fsum((p - mp) ** 2 for _, p in responses) / (reps - 1)
        self.assertLess(abs(var_m / reference_result.covariance[0][0] - 1.0), tol)
        self.assertLess(abs(var_p / reference_result.covariance[1][1] - 1.0), tol)
        mcse = math.sqrt(var_m / reps)
        truth = cal[0] * a_y / a_r
        self.assertLess(abs(mm - truth - reference_result.bias_gain), 4.0 * mcse)

    def test_noise_free_records_recover_the_response(self) -> None:
        """Noise-free sines return the exact response at relative 1e-12."""
        a_y, ph_y, a_r, ph_r = 1.7, 0.5, 1.2, -0.3
        g, gamma = 0.97, 0.15
        y = [a_y * math.sin(W * t + ph_y) + 0.2 for t in TIMES]
        r = [a_r * math.sin(W * t + ph_r) for t in TIMES]
        out = sine_reference_response(
            TIMES,
            y,
            r,
            W,
            noise_device=0.0,
            noise_reference=0.0,
            calibration=(g, gamma),
        )
        self.assertAlmostEqual(out.result.gain, g * a_y / a_r, delta=1e-12)
        self.assertAlmostEqual(out.result.phase, gamma + ph_y - ph_r, delta=1e-12)
        self.assertEqual(out.result.covariance[0][0], 0.0)
        fit = sine_fit(TIMES, y, (W,))
        self.assertAlmostEqual(
            abs(complex(fit.coefficients[1], fit.coefficients[2])), a_y, delta=1e-12
        )

    def test_estimated_noise_matches_the_given_noise(self) -> None:
        """Estimated standard deviations and correlation feed the same matrix."""
        rng = random.Random(5)
        s_y, s_r, rho = 0.2, 0.1, 0.7
        e1 = [rng.gauss(0.0, 1.0) for _ in TIMES]
        e2 = [rng.gauss(0.0, 1.0) for _ in TIMES]
        y = [
            1.4 * math.sin(W * t + 0.2) + s_y * a
            for t, a in zip(TIMES, e1, strict=True)
        ]
        r = [
            1.0 * math.sin(W * t - 0.1) + s_r * (rho * a + math.sqrt(1 - rho * rho) * b)
            for t, a, b in zip(TIMES, e1, e2, strict=True)
        ]
        est = sine_reference_response(TIMES, y, r, W, noise_correlation=None)
        self.assertEqual(est.dof, N - 3)
        self.assertLess(
            abs(est.noise_device / s_y - 1.0), 4.0 / math.sqrt(2.0 * est.dof)
        )
        self.assertLess(
            abs(est.noise_reference / s_r - 1.0), 4.0 / math.sqrt(2.0 * est.dof)
        )
        self.assertLess(abs(est.noise_correlation - rho), 4.0 / math.sqrt(N))
        given = sine_reference_response(
            TIMES,
            y,
            r,
            W,
            noise_device=est.noise_device,
            noise_reference=est.noise_reference,
            noise_correlation=est.noise_correlation,
        )
        for a in range(2):
            for b in range(2):
                self.assertAlmostEqual(
                    est.result.covariance[a][b],
                    given.result.covariance[a][b],
                    delta=1e-15,
                )

    def test_record_errors_are_refused(self) -> None:
        """Mismatched lengths, a bad correlation or too few samples raise."""
        y = [math.sin(W * t) for t in TIMES]
        with self.assertRaises(ValueError):
            sine_reference_response(TIMES, y, y[:-1], W)
        with self.assertRaises(ValueError):
            sine_reference_response(TIMES, y, y, W, noise_correlation=1.5)
        with self.assertRaises(ValueError):
            sine_reference_response(TIMES, y, y, W, noise_device=-1.0)
        with self.assertRaises(ValueError):
            sine_reference_response(TIMES[:3], y[:3], y[:3], W)


def oe_simulate(
    u: list[float], b: tuple[float, ...], f: tuple[float, ...], delay: int = 1
) -> list[float]:
    """Return ``w = q^-k B / F u`` from rest by a recursion coded here.

    Args:
        u: Input samples.
        b: ``b_1 .. b_nb``.
        f: ``f_1 .. f_nf``.
        delay: Input delay.

    Returns:
        The simulated output.

    References:
        [EQ-MEAS-SIG-052]. No mathematical equation is evaluated.

    """
    w: list[float] = []
    for t in range(len(u)):
        acc = 0.0
        for j, bj in enumerate(b):
            if t - delay - j >= 0:
                acc += bj * u[t - delay - j]
        for i, fi in enumerate(f, start=1):
            if t - i >= 0:
                acc -= fi * w[t - i]
        w.append(acc)
    return w


class OutputErrorCriteria(unittest.TestCase):
    """The information criteria against their definitions."""

    def test_criteria_equal_their_definitions(self) -> None:
        """AIC, AICc and BIC equal the formulas recomputed from the sum of squares."""
        rss, n, p = 3.7, 120, 5
        c = output_error_criteria(rss, n, p)
        base = n * math.log(rss / n)
        k = p + 1
        self.assertAlmostEqual(c.aic, base + 2 * p, delta=1e-12 * abs(c.aic))
        self.assertAlmostEqual(c.bic, base + p * math.log(n), delta=1e-12 * abs(c.bic))
        hurvich_tsai = base + 2.0 * k * n / (n - k - 1.0) - 2.0
        self.assertAlmostEqual(c.aicc, hurvich_tsai, delta=1e-12 * abs(c.aicc))
        self.assertAlmostEqual(
            c.aicc - c.aic, 2.0 * k * (k + 1) / (n - k - 1), delta=1e-12
        )
        self.assertFalse(c.floored)

    def test_floor_replaces_a_tiny_sum_of_squares(self) -> None:
        """A sum of squares below the floor is replaced by it, and zero is refused."""
        low = output_error_criteria(1e-30, 100, 4, rss_floor=1e-12)
        self.assertTrue(low.floored)
        self.assertEqual(low.rss, 1e-12)
        same = output_error_criteria(1e-20, 100, 4, rss_floor=1e-12)
        self.assertEqual(same.aic - low.aic, 0.0)
        with self.assertRaises(ValueError):
            output_error_criteria(0.0, 100, 4)
        with self.assertRaises(ValueError):
            output_error_criteria(1.0, 6, 4)
        with self.assertRaises(ValueError):
            output_error_criteria(-1.0, 100, 4)

    def test_selection_uses_the_fit_residuals_on_a_common_sample(self) -> None:
        """Candidate criteria equal those of an independent simulation's residuals."""
        rng = random.Random(11)
        u = [rng.gauss(0.0, 1.0) for _ in range(100)]
        y = [a + rng.gauss(0.0, 0.3) for a in oe_simulate(u, (0.5, 0.3), (-0.7,))]
        sel = select_output_error_order(y, u, 3, 2, discard=2)
        self.assertEqual(sel.n_rows, 98)
        for cand in sel.candidates:
            nb, nf = cand.orders
            w = oe_simulate(u, cand.fit.b, cand.fit.f)
            rss = math.fsum((y[t] - w[t]) ** 2 for t in range(2, 100))
            self.assertAlmostEqual(cand.criteria.rss, rss, delta=1e-10 * rss)
            expected = output_error_criteria(rss, 98, nb + nf)
            self.assertAlmostEqual(cand.criteria.aicc, expected.aicc, delta=1e-9)
            self.assertEqual(cand.criteria.n, 98)
        self.assertEqual(sel.selected("bic"), sel.best_bic.orders)
        with self.assertRaises(ValueError):
            sel.selected("fpe")

    def test_noise_free_records_recover_the_order(self) -> None:
        """Exact records of known orders are recovered by all three criteria."""
        rng = random.Random(3)
        u = [rng.gauss(0.0, 1.0) for _ in range(100)]
        systems = [
            ((0.5, 0.3), (-0.7,)),
            ((0.8,), (-0.6, 0.2)),
            ((0.5, 0.3, -0.2), (-0.7,)),
        ]
        for b, f in systems:
            y = oe_simulate(u, b, f)
            sel = select_output_error_order(y, u, 3, 2)
            truth = (len(b), len(f))
            for criterion in ("aic", "aicc", "bic"):
                self.assertEqual(sel.selected(criterion), truth)
            best = sel.best_bic.fit
            self.assertLess(
                max(abs(x - z) for x, z in zip(best.b + best.f, b + f, strict=True)),
                1e-7,
            )
            self.assertTrue(sel.best_bic.criteria.floored)
            failed = {orders for orders, _ in sel.failures}
            self.assertNotIn(truth, failed)
            self.assertEqual(len({c.criteria.n for c in sel.candidates}), 1)

    def test_input_errors_are_refused(self) -> None:
        """Invalid grids, series and floors raise ValueError."""
        u = [math.sin(0.3 * t) for t in range(40)]
        y = oe_simulate(u, (0.5,), (-0.5,))
        with self.assertRaises(ValueError):
            select_output_error_order(y, u[:-1], 2, 1)
        with self.assertRaises(ValueError):
            select_output_error_order(y, u, 2, 1, nb_min=0)
        with self.assertRaises(ValueError):
            select_output_error_order(y, u, 1, 1, nb_min=2)
        with self.assertRaises(ValueError):
            select_output_error_order(y, u, 2, 1, resolution=-1.0)
        with self.assertRaises(ValueError):
            select_output_error_order(y, u, 2, 1, discard=40)


class SelectionRates(unittest.TestCase):
    """Closed chi-square tails and a seeded study of the selection frequencies."""

    def test_asymptotic_overfit_probability_closed_forms(self) -> None:
        """The tails equal erfc for one degree and exp for two degrees at 1e-12."""
        self.assertAlmostEqual(
            asymptotic_overfit_probability("aic", 1, 100),
            math.erfc(math.sqrt(1.0)),
            delta=1e-12,
        )
        self.assertAlmostEqual(
            asymptotic_overfit_probability("bic", 1, 100),
            math.erfc(math.sqrt(0.5 * math.log(100.0))),
            delta=1e-12,
        )
        self.assertAlmostEqual(
            asymptotic_overfit_probability("aic", 2, 50), math.exp(-2.0), delta=1e-12
        )
        self.assertAlmostEqual(
            asymptotic_overfit_probability("bic", 2, 50),
            math.exp(-math.log(50.0)),
            delta=1e-12,
        )
        with self.assertRaises(ValueError):
            asymptotic_overfit_probability("fpe", 1, 100)
        with self.assertRaises(ValueError):
            asymptotic_overfit_probability("aic", 0, 100)

    def test_selection_frequencies_report_counts_and_mcse(self) -> None:
        """Counts, frequencies and standard errors follow the binomial formulas."""
        rows = selection_frequencies([(2, 1)] * 6 + [(3, 1)] * 3 + [(2, 2)])
        self.assertEqual(rows[0].orders, (2, 1))
        self.assertEqual(rows[0].count, 6)
        self.assertAlmostEqual(rows[0].frequency, 0.6, delta=1e-15)
        self.assertAlmostEqual(rows[0].mcse, math.sqrt(0.6 * 0.4 / 10), delta=1e-15)
        self.assertEqual([r.count for r in rows], [6, 3, 1])
        self.assertEqual(math.fsum(r.frequency for r in rows), 1.0)
        with self.assertRaises(ValueError):
            selection_frequencies([])

    def test_seeded_pairwise_overfit_rates(self) -> None:
        """Seeded records follow the asymptotic AIC and BIC overfit rates."""
        n, reps = 100, 40
        rng = random.Random(20261203)
        hits = {"aic": 0, "bic": 0, "aicc": 0}
        chosen: list[tuple[int, int]] = []
        trials = 0
        for _ in range(reps):
            u = [rng.gauss(0.0, 1.0) for _ in range(n)]
            y = [a + rng.gauss(0.0, 0.4) for a in oe_simulate(u, (0.5, 0.3), (-0.7,))]
            sel = select_output_error_order(y, u, 3, 1, nb_min=2, nf_min=1)
            chosen.append(sel.selected("bic"))
            pair = {c.orders: c.criteria for c in sel.candidates}
            if (2, 1) in pair and (3, 1) in pair:
                trials += 1
                for name in hits:
                    if getattr(pair[3, 1], name) < getattr(pair[2, 1], name):
                        hits[name] += 1
                # BIC prefers the larger model only if AIC does (ln 100 > 2)
                if pair[3, 1].bic < pair[2, 1].bic:
                    self.assertLess(pair[3, 1].aic, pair[2, 1].aic)
        self.assertGreaterEqual(trials, reps - 2)
        for name in ("aic", "bic"):
            expected = asymptotic_overfit_probability(name, 1, n)
            mcse = math.sqrt(expected * (1.0 - expected) / trials)
            freq = hits[name] / trials
            self.assertLess(abs(freq - expected), 3.5 * mcse, (name, freq))
        self.assertLessEqual(hits["aicc"], hits["aic"])
        rows = selection_frequencies(chosen)
        self.assertEqual(sum(r.count for r in rows), reps)
        self.assertEqual(rows[0].orders, (2, 1))


if __name__ == "__main__":
    unittest.main()
