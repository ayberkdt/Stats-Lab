"""Tests for the three-mass chain, Rayleigh damping and the discrepancy fit.

The only roadmap fixture that states numbers for this area is
``FX-16-LAB-BASELINES`` (the two-mass chain); the three-mass chain must
reduce to it in the rigid limits and the tests use its stored values. Every
other oracle is named without the ``FX-`` prefix: the closed form of the
uniform chain, finite differences, a dense Gaussian posterior built from the
joint precision matrix of parameters and discrepancies, and seeded
simulation within the Monte Carlo standard error. Stored values are compared
within half a unit of their last digit, analytic values at relative 1e-12.

References:
    [EQ-MEAS-LAB-120], [EQ-MEAS-LAB-121], [EQ-MEAS-LAB-122],
    [EQ-MEAS-LAB-123], [EQ-MEAS-LAB-124], [EQ-MEAS-LAB-125],
    [REF-JCGM-100-2008], [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import json
import math
import random
import unittest
from pathlib import Path
from typing import Any

from uncertis.measurement import (
    ThreeDofChain,
    TwoDofChain,
    calibrate_chain_modal,
    rayleigh_coefficients,
    rayleigh_damping_ratios,
)
from uncertis.numerics.linalg import inverse_spd

FIXTURES = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "research"
    / "measurement-roadmap"
    / "data"
    / "fixtures.json"
)
_ALL: dict[str, dict[str, Any]] = {
    f["id"]: f for f in json.loads(FIXTURES.read_text(encoding="utf-8"))["fixtures"]
}

MASSES = (1.0, 0.8, 0.6)
NOMINAL = (1.0, 0.9, 0.7)
TRUTH = (0.93, 1.07, 1.02)


def fixture(fixture_id: str) -> dict[str, Any]:
    """Return one fixture record by its ID.

    Args:
        fixture_id: Identifier such as ``"FX-16-LAB-BASELINES"``.

    Returns:
        The fixture dictionary.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return _ALL[fixture_id]


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return 0.5 * 10.0 ** -(len(text.split(".")[1]) if "." in text else 0)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, stored: float) -> None:
        """Assert ``actual`` equals the stored number to its last digit.

        Args:
            actual: Computed value.
            stored: Stored value (a float parsed from the fixture).

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - stored), half_unit(repr(stored)), msg=f"{actual} vs {stored}"
        )


def chain_from(theta: tuple[float, float, float]) -> ThreeDofChain:
    """Return the test chain with the stiffnesses scaled by ``theta``.

    References:
        [EQ-MEAS-LAB-120]. No mathematical equation is evaluated.

    """
    k = tuple(n * t for n, t in zip(NOMINAL, theta, strict=True))
    return ThreeDofChain(*MASSES, *k)


def omega_of(values: tuple[float, ...]) -> tuple[float, float, float]:
    """Return the frequencies of the chain with parameters ``k1..k3, m1..m3``.

    References:
        [EQ-MEAS-LAB-120]. No mathematical equation is evaluated.

    """
    k1, k2, k3, m1, m2, m3 = values
    w = ThreeDofChain(m1, m2, m3, k1, k2, k3).modes().omega
    return w


def finite_difference_jacobian(values: tuple[float, ...]) -> list[list[float]]:
    """Return the central-difference Jacobian of the three frequencies.

    Args:
        values: ``(k1, k2, k3, m1, m2, m3)``.

    Returns:
        A ``3 x 6`` list; the step is ``1e-6`` of each parameter.

    References:
        [EQ-MEAS-LAB-121]. No mathematical equation is evaluated.

    """
    jac = [[0.0] * 6 for _ in range(3)]
    for i in range(6):
        h = 1e-6 * values[i]
        up = list(values)
        dn = list(values)
        up[i] += h
        dn[i] -= h
        wu, wd = omega_of(tuple(up)), omega_of(tuple(dn))
        for j in range(3):
            jac[j][i] = (wu[j] - wd[j]) / (2.0 * h)
    return jac


class ThreeDofModesTests(unittest.TestCase):
    """Eigenproblem of the fixed-free three-mass chain."""

    def test_uniform_chain_closed_form(self) -> None:
        """Uniform chain: lambda_j = 4 sin^2((2j-1) pi / 14) at rel 1e-12."""
        modes = ThreeDofChain().modes()
        for j, lam in enumerate(modes.eigenvalues, start=1):
            want = 4.0 * math.sin((2 * j - 1) * math.pi / 14.0) ** 2
            self.assertLess(abs(lam - want) / want, 1e-12)
        for w, lam in zip(modes.omega, modes.eigenvalues, strict=True):
            self.assertLess(abs(w * w - lam) / lam, 1e-12)

    def test_residual_orthonormality_and_sign(self) -> None:
        """K phi = lambda M phi, phi_i^T M phi_j = delta_ij, largest > 0."""
        chain = chain_from(TRUTH)
        modes = chain.modes()
        k = chain.stiffness_matrix()
        for i, (lam, a) in enumerate(zip(modes.eigenvalues, modes.shapes, strict=True)):
            for row in range(3):
                lhs = sum(k[row][c] * a[c] for c in range(3))
                self.assertAlmostEqual(lhs, lam * MASSES[row] * a[row], delta=1e-12)
            for j, b in enumerate(modes.shapes):
                dot = sum(m * x * y for m, x, y in zip(MASSES, a, b, strict=True))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, delta=1e-12)
            self.assertGreater(max(a, key=abs), 0.0)
        self.assertTrue(modes.omega[0] < modes.omega[1] < modes.omega[2])

    def test_characteristic_polynomial_vanishes(self) -> None:
        """det(K - lambda M) = 0 at every computed eigenvalue (cofactor form)."""
        chain = chain_from(TRUTH)
        k1, k2, k3 = chain.k1, chain.k2, chain.k3
        for lam in chain.modes().eigenvalues:
            a = k1 + k2 - lam * chain.m1
            b = k2 + k3 - lam * chain.m2
            c = k3 - lam * chain.m3
            det = a * (b * c - k3 * k3) - k2 * k2 * c
            self.assertAlmostEqual(det, 0.0, delta=1e-12)

    def test_invalid_parameters(self) -> None:
        """Non-positive masses or stiffnesses are refused."""
        with self.assertRaises(ValueError):
            ThreeDofChain(m3=0.0)
        with self.assertRaises(ValueError):
            ThreeDofChain(k2=-1.0)


class RigidLimitTests(StoredValueMixin):
    """The two rigid limits give the two-mass chain."""

    def test_fx_16_lab_baselines_massless_third_mass(self) -> None:
        """FX-16-LAB-BASELINES: m3 -> 0 gives the stored two-mass values."""
        out = fixture("FX-16-LAB-BASELINES")["outputs"]
        chain = ThreeDofChain(1.0, 1.0, 1e-7, 1.0, 1.0, 1.0)
        modes = chain.modes()
        # the limit error is of order m3 = 1e-7, far above the stored digits
        for got, want in zip(modes.eigenvalues[:2], out["eigenvalues"], strict=True):
            self.assertLess(abs(got - want) / want, 1e-6)
        for got, want in zip(modes.omega[:2], out["omega"], strict=True):
            self.assertLess(abs(got - want) / want, 1e-6)
        u = chain.omega_uncertainty((0.01, 0.01, 0.0))
        for got, want in zip(u[:2], out["u_omega_first_order"], strict=True):
            self.assertStored(got, want)

    def test_fx_16_lab_baselines_rigid_third_spring(self) -> None:
        """FX-16-LAB-BASELINES: k3 -> infinity with m3 -> 0 gives the fixture."""
        out = fixture("FX-16-LAB-BASELINES")["outputs"]
        chain = ThreeDofChain(1.0, 1.0, 1e-6, 1.0, 1.0, 1e3)
        for got, want in zip(chain.modes().omega[:2], out["omega"], strict=True):
            self.assertLess(abs(got - want) / want, 2e-6)

    def test_massless_limit_error_is_first_order_in_m3(self) -> None:
        """Error against TwoDofChain falls by 10 when m3 falls by 10."""
        two = TwoDofChain(1.0, 1.3, 2.0, 0.9).modes().omega
        errors = []
        for m3 in (1e-3, 1e-4, 1e-5):
            w = ThreeDofChain(1.0, 1.3, m3, 2.0, 0.9, 1.0).modes().omega
            errors.append(max(abs(a / b - 1.0) for a, b in zip(w, two, strict=False)))
        self.assertLess(errors[0], 2e-3)
        for slow, fast in zip(errors, errors[1:], strict=False):
            self.assertAlmostEqual(slow / fast, 10.0, delta=0.2)

    def test_rigid_spring_error_is_first_order_in_inverse_k3(self) -> None:
        """k3 -> infinity at fixed m3 gives TwoDofChain(m1, m2 + m3, k1, k2)."""
        target = ThreeDofChain(1.0, 1.3, 0.4, 2.0, 0.9, 1.0).two_mass_limit()
        self.assertEqual(target.m1, 1.0)
        self.assertAlmostEqual(target.m2, 1.7, delta=1e-15)
        want = target.modes().omega
        errors = []
        for k3 in (1e2, 1e3, 1e4):
            w = ThreeDofChain(1.0, 1.3, 0.4, 2.0, 0.9, k3).modes().omega
            errors.append(max(abs(a / b - 1.0) for a, b in zip(w, want, strict=False)))
        for slow, fast in zip(errors, errors[1:], strict=False):
            self.assertAlmostEqual(slow / fast, 10.0, delta=0.2)
        self.assertLess(errors[-1], 2e-5)


class FrequencyUncertaintyTests(unittest.TestCase):
    """First-order uncertainty of the frequencies."""

    def test_gradient_against_dense_finite_differences(self) -> None:
        """Jacobian of omega in (k, m) equals central differences at rel 1e-6."""
        chain = chain_from(TRUTH)
        values = (chain.k1, chain.k2, chain.k3, chain.m1, chain.m2, chain.m3)
        fd = finite_difference_jacobian(values)
        jac = chain.omega_jacobian()
        for j in range(3):
            scale = max(abs(v) for v in jac[j])
            for i in range(6):
                self.assertAlmostEqual(jac[j][i], fd[j][i], delta=1e-6 * scale)
        modes = chain.modes()
        grad = chain.eigenvalue_gradient()
        for j in range(3):
            for i in range(6):
                self.assertLess(
                    abs(jac[j][i] - grad[j][i] / (2.0 * modes.omega[j])), 1e-14
                )

    def test_homogeneity_identities(self) -> None:
        """Scaling all k and all m: sum_i k_i dl/dk_i = l and sum m_i dl/dm_i = -l."""
        chain = chain_from(TRUTH)
        values = (chain.k1, chain.k2, chain.k3, chain.m1, chain.m2, chain.m3)
        modes = chain.modes()
        for lam, row in zip(
            modes.eigenvalues, chain.eigenvalue_gradient(), strict=True
        ):
            self.assertLess(abs(sum(values[i] * row[i] for i in range(3)) - lam), 1e-12)
            self.assertLess(
                abs(sum(values[i] * row[i] for i in range(3, 6)) + lam), 1e-12
            )

    def test_covariance_with_correlated_parameters_against_dense(self) -> None:
        """J C J^T from finite differences equals omega_covariance at rel 1e-6."""
        chain = chain_from(TRUTH)
        values = (chain.k1, chain.k2, chain.k3, chain.m1, chain.m2, chain.m3)
        sds = [0.01 * v for v in values]
        cov = [
            [
                sds[i] * sds[j] * (1.0 if i == j else 0.3 / (1 + abs(i - j)))
                for j in range(6)
            ]
            for i in range(6)
        ]
        got = chain.omega_covariance(tuple(tuple(r) for r in cov))
        fd = finite_difference_jacobian(values)
        for a in range(3):
            for b in range(3):
                want = sum(
                    fd[a][i] * cov[i][j] * fd[b][j] for i in range(6) for j in range(6)
                )
                self.assertLess(
                    abs(got[a][b] - want), 1e-6 * abs(got[a][a] + got[b][b])
                )

    def test_first_order_against_seeded_simulation(self) -> None:
        """u(omega) from the Jacobian agrees with a seeded simulation of 6000."""
        chain = chain_from(TRUTH)
        u = chain.omega_uncertainty(0.01, 0.01)
        values = (chain.k1, chain.k2, chain.k3, chain.m1, chain.m2, chain.m3)
        rng = random.Random(2616)
        n = 6000
        draws: list[list[float]] = [[], [], []]
        for _ in range(n):
            sample = tuple(v * (1.0 + rng.gauss(0.0, 0.01)) for v in values)
            for j, w in enumerate(omega_of(sample)):
                draws[j].append(w)
        mcse = 1.0 / math.sqrt(2.0 * (n - 1))
        for j in range(3):
            mean = sum(draws[j]) / n
            sd = math.sqrt(sum((v - mean) ** 2 for v in draws[j]) / (n - 1))
            self.assertLess(abs(sd / u[j] - 1.0), 4.0 * mcse + 0.003)

    def test_covariance_input_checks(self) -> None:
        """A wrong shape, an asymmetric matrix or a negative variance is refused."""
        chain = ThreeDofChain()
        eye = tuple(tuple(1.0 if i == j else 0.0 for j in range(6)) for i in range(6))
        self.assertEqual(len(chain.omega_covariance(eye)), 3)
        with self.assertRaises(ValueError):
            chain.omega_covariance(eye[:5])
        skew = tuple(
            tuple(0.2 if (i, j) == (0, 1) else eye[i][j] for j in range(6))
            for i in range(6)
        )
        with self.assertRaises(ValueError):
            chain.omega_covariance(skew)
        with self.assertRaises(ValueError):
            chain.omega_uncertainty((0.01, 0.01))
        with self.assertRaises(ValueError):
            chain.omega_uncertainty(-0.01)


class RayleighTests(unittest.TestCase):
    """Proportional damping of the chain."""

    def test_modal_ratios_against_dense_projection(self) -> None:
        """phi^T (alpha M + beta K) phi = diag(2 zeta omega), off-diagonals 0."""
        chain = chain_from(TRUTH)
        modes = chain.modes()
        alpha, beta = 0.013, 0.021
        m, k = chain.mass_matrix(), chain.stiffness_matrix()
        zeta = chain.rayleigh_damping_ratios(alpha, beta)
        for i, a in enumerate(modes.shapes):
            for j, b in enumerate(modes.shapes):
                value = sum(
                    a[r] * (alpha * m[r][c] + beta * k[r][c]) * b[c]
                    for r in range(3)
                    for c in range(3)
                )
                if i == j:
                    want = 2.0 * zeta[i] * modes.omega[i]
                    self.assertLess(abs(value - want), 1e-12)
                else:
                    self.assertAlmostEqual(value, 0.0, delta=1e-12)
            formula = alpha / (2 * modes.omega[i]) + beta * modes.omega[i] / 2
            self.assertLess(abs(zeta[i] - formula), 1e-15)

    def test_two_prescribed_ratios_are_recovered(self) -> None:
        """alpha, beta from two modes reproduce both ratios and predict the third."""
        w = chain_from(TRUTH).modes().omega
        alpha, beta = rayleigh_coefficients(w[0], 0.02, w[2], 0.03)
        zeta = rayleigh_damping_ratios(w, alpha, beta)
        self.assertLess(abs(zeta[0] - 0.02), 1e-14)
        self.assertLess(abs(zeta[2] - 0.03), 1e-14)
        # the middle ratio from the closed form of the two coefficients
        mid = alpha / (2 * w[1]) + beta * w[1] / 2
        self.assertLess(abs(zeta[1] - mid), 1e-15)
        self.assertGreater(zeta[1], 0.0)
        self.assertLess(zeta[1], 0.03)

    def test_coefficient_checks(self) -> None:
        """Equal or non-positive frequencies and negative coefficients refuse."""
        with self.assertRaises(ValueError):
            rayleigh_coefficients(1.0, 0.02, 1.0, 0.03)
        with self.assertRaises(ValueError):
            rayleigh_coefficients(-1.0, 0.02, 2.0, 0.03)
        with self.assertRaises(ValueError):
            rayleigh_damping_ratios((1.0, 2.0), 0.1, 0.1)
        with self.assertRaises(ValueError):
            rayleigh_damping_ratios((1.0, 2.0, 3.0), -0.1, 0.1)


def model(
    p: tuple[float, ...], fit_rayleigh: bool, ray: tuple[float, float]
) -> list[float]:
    """Return the data vector of the test model, written independently.

    Args:
        p: Stiffness scalings and, if ``fit_rayleigh``, ``alpha`` and ``beta``.
        fit_rayleigh: Whether ``p`` carries the damping coefficients.
        ray: Fixed ``(alpha, beta)`` when they are not in ``p``.

    Returns:
        Three frequencies then three damping ratios.

    References:
        [EQ-MEAS-LAB-124]. No mathematical equation is evaluated.

    """
    chain = chain_from((p[0], p[1], p[2]))
    omega = chain.modes().omega
    alpha, beta = (p[3], p[4]) if fit_rayleigh else ray
    return [*omega, *(alpha / (2 * w) + beta * w / 2 for w in omega)]


def data_for(
    ray: tuple[float, float],
) -> tuple[list[float], list[float]]:
    """Return noiseless frequencies and ratios of the truth with fixed offsets.

    References:
        [EQ-MEAS-LAB-124]. No mathematical equation is evaluated.

    """
    exact = model(TRUTH, False, ray)
    return exact[:3], exact[3:]


class CalibrationTests(unittest.TestCase):
    """Calibration with an additive discrepancy per datum."""

    ray = (0.0128, 0.0289)

    def test_noiseless_data_recover_the_truth(self) -> None:
        """Exact data give the truth to 1e-9, with and without fitted damping."""
        w, z = data_for(self.ray)
        fit = calibrate_chain_modal(
            MASSES, NOMINAL, w, z, omega_sd=0.005, zeta_sd=0.002, rayleigh=self.ray
        )
        self.assertTrue(fit.converged)
        for got, want in zip(fit.parameters, TRUTH, strict=True):
            self.assertLess(abs(got - want), 1e-9)
        fit5 = calibrate_chain_modal(
            MASSES,
            NOMINAL,
            w,
            z,
            omega_sd=0.005,
            zeta_sd=0.002,
            rayleigh=(0.01, 0.01),
            fit_rayleigh=True,
            omega_discrepancy_sd=0.003,
            zeta_discrepancy_sd=0.001,
        )
        self.assertEqual(fit5.names[3:], ("alpha", "beta"))
        for got, want in zip(fit5.parameters, (*TRUTH, *self.ray), strict=True):
            self.assertLess(abs(got - want), 1e-8)
        self.assertLess(max(abs(v) for v in fit5.discrepancy_mean), 1e-9)

    def test_dense_gaussian_posterior(self) -> None:
        """The posterior equals the joint Gaussian of parameters and discrepancies."""
        w, z = data_for(self.ray)
        offsets = (0.011, -0.007, 0.009, 0.0021, -0.0017, 0.0012)
        y = [a + b for a, b in zip([*w, *z], offsets, strict=True)]
        sd_r = (0.005, 0.006, 0.007, 0.002, 0.0025, 0.003)
        sd_d = (0.01, 0.008, 0.012, 0.003, 0.002, 0.004)
        prior = 0.2
        fit = calibrate_chain_modal(
            MASSES,
            NOMINAL,
            y[:3],
            y[3:],
            omega_sd=sd_r[:3],
            zeta_sd=sd_r[3:],
            rayleigh=self.ray,
            omega_discrepancy_sd=sd_d[:3],
            zeta_discrepancy_sd=sd_d[3:],
            prior_sd=prior,
        )
        self.assertTrue(fit.converged)
        p = fit.parameters
        # dense Jacobian of the independently written model
        jac = [[0.0] * 3 for _ in range(6)]
        for i in range(3):
            up, dn = list(p), list(p)
            up[i] += 1e-6
            dn[i] -= 1e-6
            mu, md = (
                model(tuple(up), False, self.ray),
                model(tuple(dn), False, self.ray),
            )
            for r in range(6):
                jac[r][i] = (mu[r] - md[r]) / 2e-6
        resid = [a - b for a, b in zip(y, model(p, False, self.ray), strict=True)]
        for got, want in zip(fit.residuals, resid, strict=True):
            self.assertLess(abs(got - want), 1e-12)
        size = 9
        prec = [[0.0] * size for _ in range(size)]
        rhs = [0.0] * size
        for a in range(3):
            for b in range(3):
                prec[a][b] = sum(jac[r][a] * jac[r][b] / sd_r[r] ** 2 for r in range(6))
            prec[a][a] += 1.0 / prior**2
            rhs[a] = sum(jac[r][a] * resid[r] / sd_r[r] ** 2 for r in range(6))
            rhs[a] += (1.0 - p[a]) / prior**2
        for r in range(6):
            for a in range(3):
                prec[3 + r][a] = prec[a][3 + r] = jac[r][a] / sd_r[r] ** 2
            prec[3 + r][3 + r] = 1.0 / sd_r[r] ** 2 + 1.0 / sd_d[r] ** 2
            rhs[3 + r] = resid[r] / sd_r[r] ** 2
        cov = inverse_spd(tuple(tuple(row) for row in prec))
        mean = [sum(cov[i][j] * rhs[j] for j in range(size)) for i in range(size)]
        for a in range(3):
            # the mode is the mean: no further shift in the linearised problem
            self.assertLess(abs(mean[a]), 1e-6 * fit.sd[a])
            for b in range(3):
                self.assertLess(abs(fit.covariance[a][b] - cov[a][b]), 1e-6 * cov[a][a])
        for r in range(6):
            self.assertLess(abs(fit.discrepancy_mean[r] - mean[3 + r]), 1e-6 * sd_d[r])
            self.assertLess(
                abs(fit.discrepancy_sd[r] - math.sqrt(cov[3 + r][3 + r])),
                1e-6 * sd_d[r],
            )

    def test_vanishing_discrepancy_is_the_plain_fit(self) -> None:
        """The posterior changes by O(tau^2) and is the plain fit at tau = 0."""
        w, z = data_for(self.ray)
        y = [
            a + b
            for a, b in zip(
                [*w, *z], (0.01, -0.008, 0.006, 0.002, -0.002, 0.001), strict=True
            )
        ]
        base = calibrate_chain_modal(
            MASSES, NOMINAL, y[:3], y[3:], omega_sd=0.005, zeta_sd=0.002,
            rayleigh=self.ray,
        )  # fmt: skip
        gaps = []
        sd_gaps = []
        for scale in (1e-2, 1e-3):
            fit = calibrate_chain_modal(
                MASSES, NOMINAL, y[:3], y[3:], omega_sd=0.005, zeta_sd=0.002,
                rayleigh=self.ray,
                omega_discrepancy_sd=(scale * 0.005, scale * 0.002, scale * 0.01),
                zeta_discrepancy_sd=(0.0, scale * 0.003, scale * 0.001),
            )  # fmt: skip
            gaps.append(
                max(
                    abs(a - b)
                    for a, b in zip(fit.parameters, base.parameters, strict=True)
                )
            )
            sd_gaps.append(
                max(abs(a - b) for a, b in zip(fit.sd, base.sd, strict=True))
            )
            self.assertLess(
                max(abs(v) for v in fit.discrepancy_mean), 1e-3 * scale * 100
            )
        self.assertAlmostEqual(gaps[0] / gaps[1], 100.0, delta=2.0)
        self.assertAlmostEqual(sd_gaps[0] / sd_gaps[1], 100.0, delta=2.0)
        tiny = calibrate_chain_modal(
            MASSES, NOMINAL, y[:3], y[3:], omega_sd=0.005, zeta_sd=0.002,
            rayleigh=self.ray,
            omega_discrepancy_sd=1e-9, zeta_discrepancy_sd=1e-9,
        )  # fmt: skip
        for a, b in zip(tiny.parameters, base.parameters, strict=True):
            self.assertLess(abs(a - b), 1e-12)
        self.assertEqual(max(base.discrepancy_sd), 0.0)

    def test_discrepancy_widens_the_posterior(self) -> None:
        """A larger scale gives larger standard deviations of the stiffnesses."""
        w, z = data_for(self.ray)
        sds = []
        for scale in (0.0, 0.005, 0.02):
            fit = calibrate_chain_modal(
                MASSES, NOMINAL, w, z, omega_sd=0.005, zeta_sd=0.002,
                rayleigh=self.ray,
                omega_discrepancy_sd=scale, zeta_discrepancy_sd=scale / 5,
            )  # fmt: skip
            sds.append(fit.sd)
        for slow, fast in zip(sds, sds[1:], strict=False):
            for a, b in zip(slow, fast, strict=True):
                self.assertLess(a, b)

    def test_seeded_coverage_with_and_without_the_discrepancy(self) -> None:
        """95 % intervals cover at 0.95 +- 3 MCSE with the scale, below without."""
        w, z = data_for(self.ray)
        n = 300
        rng = random.Random(3401)
        hits = [0, 0, 0]
        plain = [0, 0, 0]
        for _ in range(n):
            y = [w[j] + rng.gauss(0, 0.005) + rng.gauss(0, 0.01) for j in range(3)] + [
                z[j] + rng.gauss(0, 0.002) + rng.gauss(0, 0.003) for j in range(3)
            ]
            with_scale = calibrate_chain_modal(
                MASSES, NOMINAL, y[:3], y[3:], omega_sd=0.005, zeta_sd=0.002,
                rayleigh=self.ray,
                omega_discrepancy_sd=0.01, zeta_discrepancy_sd=0.003,
            )  # fmt: skip
            without = calibrate_chain_modal(
                MASSES, NOMINAL, y[:3], y[3:], omega_sd=0.005, zeta_sd=0.002,
                rayleigh=self.ray,
            )  # fmt: skip
            for i in range(3):
                hits[i] += (
                    abs(with_scale.parameters[i] - TRUTH[i]) < 1.96 * with_scale.sd[i]
                )
                plain[i] += abs(without.parameters[i] - TRUTH[i]) < 1.96 * without.sd[i]
        mcse = math.sqrt(0.95 * 0.05 / n)
        for i in range(3):
            self.assertLess(abs(hits[i] / n - 0.95), 3.0 * mcse)
            self.assertLess(plain[i] / n, 0.85)

    def test_input_checks(self) -> None:
        """Bad lengths, signs, scales and unidentified parameters are refused."""
        w, z = data_for(self.ray)
        kw = {"omega_sd": 0.005, "zeta_sd": 0.002}
        with self.assertRaises(ValueError):
            calibrate_chain_modal(MASSES[:2], NOMINAL, w, z, **kw)
        with self.assertRaises(ValueError):
            calibrate_chain_modal(MASSES, NOMINAL, w, z, omega_sd=0.0, zeta_sd=0.002)
        with self.assertRaises(ValueError):
            calibrate_chain_modal(
                MASSES, NOMINAL, w, z, omega_discrepancy_sd=-0.1, **kw
            )
        with self.assertRaises(ValueError):
            calibrate_chain_modal(MASSES, NOMINAL, w, z, rayleigh=(-1.0, 0.0), **kw)
        with self.assertRaises(ValueError):
            calibrate_chain_modal(MASSES, NOMINAL, w, z, prior_sd=0.0, **kw)
        # five parameters from six data are identified
        fit = calibrate_chain_modal(
            MASSES, NOMINAL, w, z, rayleigh=self.ray, fit_rayleigh=True, **kw
        )
        self.assertEqual(len(fit.parameters), 5)


if __name__ == "__main__":
    unittest.main()
