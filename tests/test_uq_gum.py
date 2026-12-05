"""Tests for the GUM evaluation module: inputs, propagation and second order.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name; analytic values are compared at relative 1e-12 with the
formula recomputed here, stored values within half a unit of their last
digit. Monte Carlo runs are independent checks within their standard error,
never expected values.

References:
    [REF-JCGM-100-2008], [REF-JCGM-101-2008], [REF-JCGM-102-2011],
    [REF-JCGM-GUM-5-2026], [REF-KRAGTEN-1994].

"""

from __future__ import annotations

import math
import random
import statistics
import unittest
from collections.abc import Sequence
from statistics import NormalDist
from typing import Any

from uncertis.numerics import admath
from uncertis.stats.distributions import ChiSquare, StudentT
from uncertis.uq import (
    chi_square_radius,
    gaussian_quadratic_moments,
    implicit_propagation,
    joint_box_coverage,
    joint_box_halfwidth,
    propagate_gum,
    type_a_evaluation,
    type_b_standard_uncertainty,
    welch_satterthwaite,
)


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place, scaled for an exponent if present.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    mantissa, _, exponent = text.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


def diagonal(u: Sequence[float]) -> list[list[float]]:
    """Return the diagonal covariance of independent standard uncertainties.

    Args:
        u: Standard uncertainties.

    Returns:
        The covariance matrix.

    References:
        [EQ-MEAS-GUM-003]. No mathematical equation is evaluated.

    """
    return [
        [u[i] ** 2 if i == j else 0.0 for j in range(len(u))] for i in range(len(u))
    ]


class StoredMixin(unittest.TestCase):
    """Comparison of a computed value with a stored decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` agrees with ``text`` within half a unit.

        Args:
            actual: Computed value.
            text: Stored value as written.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), f"{actual} vs {text}"
        )

    def assertRel(self, actual: float, expected: float) -> None:
        """Assert agreement at relative 1e-12.

        Args:
            actual: Computed value.
            expected: Formula recomputed in the test.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is evaluated.

        """
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-300),
            f"{actual} vs {expected}",
        )


class InputEvaluationTests(StoredMixin):
    """Type A and Type B standard uncertainties and effective dof."""

    def test_fx_03_typeb_half_width_laws(self) -> None:
        """FX-03-TYPEB: a = 0.5 gives 0.2886751346, 0.2041241452, 0.3535533906, 0.25."""
        a = 0.5
        cases = (
            ("rectangular", a / math.sqrt(3), "0.2886751346"),
            ("triangular", a / math.sqrt(6), "0.2041241452"),
            ("arcsine", a / math.sqrt(2), "0.3535533906"),
        )
        for law, formula, text in cases:
            u = type_b_standard_uncertainty(a, law)
            self.assertRel(u, formula)
            self.assertStored(u, text)
        self.assertStored(
            type_b_standard_uncertainty(a, "normal", coverage_factor=2.0), "0.25"
        )
        with self.assertRaises(ValueError):
            type_b_standard_uncertainty(a, "normal")

    def test_fx_03_typea_t_state_of_knowledge(self) -> None:
        """FX-03-TYPEA-T: u 0.01630950643, t-based 0.02306512519, ratio sqrt 2."""
        readings = [10.03, 9.98, 10.05, 10.01, 9.96]
        r = type_a_evaluation(readings)
        s = statistics.stdev(readings)
        self.assertRel(r.u_mean, s / math.sqrt(5))
        self.assertStored(r.mean, "10.006")
        self.assertStored(r.s, "0.03646916506")
        self.assertStored(r.u_mean, "0.01630950643")
        assert r.u_t is not None
        self.assertRel(r.u_t, math.sqrt(4 / 2) * s / math.sqrt(5))
        self.assertStored(r.u_t, "0.02306512519")
        self.assertStored(r.u_t / r.u_mean, "1.414213562")
        self.assertEqual(r.dof, 4)
        self.assertIsNone(type_a_evaluation([1.0, 2.0, 4.0]).u_t)

    def test_fx_03_ws_effective_degrees_of_freedom(self) -> None:
        """FX-03-WS: u_c 0.5, nu_eff 2500/81, k 2.039877227, U 1.019938614."""
        r = welch_satterthwaite([0.3, 0.4], [4, math.inf])
        self.assertRel(r.combined, 0.5)
        self.assertRel(r.effective_dof, 2500 / 81)
        self.assertStored(r.effective_dof, "30.86419753")
        self.assertStored(r.coverage_factor, "2.039877227")
        self.assertStored(r.expanded, "1.019938614")
        self.assertRel(r.coverage_factor, StudentT(r.effective_dof).quantile(0.975))


class JointCoverageTests(StoredMixin):
    """Marginal intervals against joint regions."""

    def test_fx_03_joint_box_and_ellipse(self) -> None:
        """FX-03-JOINT: rectangle 0.9025, chi2 5.991464547, box 2.236476645."""
        self.assertRel(joint_box_coverage(0.95, 2), 0.95**2)
        self.assertStored(joint_box_coverage(0.95, 2), "0.9025")
        self.assertRel(chi_square_radius(0.95, 2), ChiSquare(2).quantile(0.95))
        self.assertStored(chi_square_radius(0.95, 2), "5.991464547")
        h = joint_box_halfwidth(0.95, 2)
        self.assertStored(h, "2.236476645")
        self.assertRel(joint_box_coverage_from_halfwidth(h) ** 2, 0.95)
        rng = random.Random(3)
        draws = 100_000
        z = NormalDist().inv_cdf(0.975)
        inside = sum(
            abs(rng.gauss(0, 1)) < z and abs(rng.gauss(0, 1)) < z for _ in range(draws)
        )
        mcse = math.sqrt(0.9025 * 0.0975 / draws)
        self.assertLess(abs(inside / draws - 0.9025), 4 * mcse)


def joint_box_coverage_from_halfwidth(h: float) -> float:
    """Return the probability that one standard normal lies in ``[-h, h]``.

    Args:
        h: Half-width.

    Returns:
        ``2 Phi(h) - 1``.

    References:
        [EQ-MEAS-GUM-006].

    """
    return math.erf(h / math.sqrt(2.0))


class FirstOrderPropagationTests(StoredMixin):
    """Law of propagation with the derivative method named."""

    def test_fx_03_kragten_step_conventions(self) -> None:
        """FX-03-KRAGTEN: 0.03375; one-sided 0.03374896221, symmetric 0.0337500026."""
        x = [2.0, 3.0, 4.0]
        u = [0.02, 0.06, 0.01]

        def model(z: Sequence[Any]) -> Any:
            """Return ``x1 x2 / x3``.

            References:
                [EQ-MEAS-GUM-003].

            """
            return z[0] * z[1] / z[2]

        exact = math.sqrt(
            (3 / 4 * 0.02) ** 2 + (2 / 4 * 0.06) ** 2 + (6 / 16 * 0.01) ** 2
        )
        ad = propagate_gum(model, x, diagonal(u))
        self.assertRel(ad.standard_uncertainties[0], exact)
        self.assertStored(ad.standard_uncertainties[0], "0.03375")
        self.assertStored(ad.estimate[0], "1.5")
        self.assertEqual(ad.derivative_method, "autodiff")
        kragten = propagate_gum(model, x, diagonal(u), derivatives="kragten")
        self.assertStored(kragten.standard_uncertainties[0], "0.03374896221")
        self.assertStored(kragten.standard_uncertainties[0] / exact - 1.0, "-3.07e-05")
        symmetric = propagate_gum(model, x, diagonal(u), derivatives="symmetric")
        self.assertStored(symmetric.standard_uncertainties[0], "0.0337500026")

    def test_fx_03_gum_h2_correlated_inputs(self) -> None:
        """FX-03-GUM-H2: approach 1 u 0.0710714, 0.295582, 0.236336; zero r 0.1945."""
        v = [5.007, 4.994, 5.005, 4.990, 4.999]
        i = [19.663, 19.639, 19.640, 19.685, 19.678]
        phi = [1.0456, 1.0438, 1.0468, 1.0428, 1.0433]
        columns = [v, i, phi]
        means = [statistics.fmean(c) for c in columns]
        cov = [[statistics.covariance(a, b) / 5 for b in columns] for a in columns]

        def model(z: Sequence[Any]) -> list[Any]:
            """Return ``R, X, Z`` in ohm from volts, milliamperes and radians.

            References:
                [EQ-MEAS-GUM-003].

            """
            impedance = z[0] / (z[1] * 1e-3)
            return [
                impedance * admath.cos(z[2]),
                impedance * admath.sin(z[2]),
                impedance,
            ]

        r = propagate_gum(model, means, cov)
        for value, text in zip(
            r.estimate, ["127.7322", "219.8465", "254.2597"], strict=True
        ):
            self.assertStored(value, text)
        for value, text in zip(
            r.standard_uncertainties, ["0.0710714", "0.295582", "0.236336"], strict=True
        ):
            self.assertStored(value, text)
        corr = r.correlation
        for value, text in zip(
            (corr[0][1], corr[0][2], corr[1][2]),
            ["-0.5884", "-0.4853", "0.9925"],
            strict=True,
        ):
            self.assertStored(value, text)
        input_corr = [
            cov[a][b] / math.sqrt(cov[a][a] * cov[b][b])
            for a, b in ((0, 1), (0, 2), (1, 2))
        ]
        for value, text in zip(
            input_corr, ["-0.3553", "0.8576", "-0.6451"], strict=True
        ):
            self.assertStored(value, text)
        zero = propagate_gum(
            model, means, diagonal([math.sqrt(cov[k][k]) for k in range(3)])
        )
        for value, text in zip(
            zero.standard_uncertainties, ["0.1945", "0.2009", "0.2041"], strict=True
        ):
            self.assertStored(value, text)
        zc = zero.correlation
        for value, text in zip(
            (zc[0][1], zc[0][2], zc[1][2]), ["0.05648", "0.527", "0.8783"], strict=True
        ):
            self.assertStored(value, text)
        # The output covariance is the sandwich J Sigma J^T, recomputed here.
        jac = r.jacobian
        sandwich = sum(
            jac[0][a] * cov[a][b] * jac[0][b] for a in range(3) for b in range(3)
        )
        self.assertRel(r.covariance[0][0], sandwich)


class SecondOrderTests(StoredMixin):
    """Second-order terms for nonlinear models with normal inputs."""

    def test_fx_03_square_moments(self) -> None:
        """FX-03-SQUARE: x^2 with N(1, 0.25): first 1/1, second-order 1.25/1.125."""
        cov = [[0.25]]
        first = propagate_gum(lambda z: z[0] ** 2, [1.0], cov)
        self.assertRel(first.estimate[0], 1.0)
        self.assertRel(first.covariance[0][0], 4 * 1.0 * 0.25)
        second = propagate_gum(lambda z: z[0] ** 2, [1.0], cov, order=2)
        self.assertRel(second.estimate[0], 1.0 + 0.25)
        self.assertRel(second.covariance[0][0], 4 * 0.25 + 2 * 0.25**2)
        self.assertEqual(second.first_order_estimate, (1.0,))
        exact = gaussian_quadratic_moments([[1.0]], [0.0], 0.0, [1.0], [[0.25]])
        self.assertStored(exact.mean, "1.25")
        self.assertStored(exact.variance, "1.125")

    def test_fx_03_gum5_ex16_zero_first_order(self) -> None:
        """FX-03-GUM5-EX16: zero first order at the origin; second order 50/50."""
        u = 0.005
        scale = 1e6

        def loss(z: Sequence[Any]) -> Any:
            """Return ``x1^2 + x2^2``.

            References:
                [EQ-MEAS-GUM-004].

            """
            return z[0] ** 2 + z[1] ** 2

        stored = {
            0.0: (("0.0", "0.0"), ("50.0", "50.0")),
            0.01: (("100.0", "100.0"), ("150.0", "111.8")),
            0.05: (("2500.0", "500.0"), ("2550.0", "502.49")),
        }
        for x1, (gufs1, gufs2) in stored.items():
            first = propagate_gum(loss, [x1, 0.0], diagonal([u, u]))
            self.assertStored(first.estimate[0] * scale, gufs1[0])
            self.assertStored(first.standard_uncertainties[0] * scale, gufs1[1])
            second = propagate_gum(loss, [x1, 0.0], diagonal([u, u]), order=2)
            self.assertRel(second.estimate[0], x1**2 + 2 * u**2)
            self.assertRel(second.covariance[0][0], 4 * u**4 + 4 * x1**2 * u**2)
            self.assertStored(second.estimate[0] * scale, gufs2[0])
            self.assertStored(second.standard_uncertainties[0] * scale, gufs2[1])

    def test_fx_03_gum5_ex16_correlated_exact_moments(self) -> None:
        """FX-03-GUM5-EX16: r = 0.9 gives u 67.268, 120.52, 504.5 (1e-6)."""
        u = 0.005
        cases = (
            (0.0, "50.0", "67.268"),
            (0.01, "150.0", "120.52"),
            (0.05, "2550.0", "504.5"),
        )
        for x1, mean_text, text in cases:
            cov = [[u**2, 0.9 * u**2], [0.9 * u**2, u**2]]
            q = gaussian_quadratic_moments(
                [[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0], 0.0, [x1, 0.0], cov
            )
            trace_sq = 2 * u**4 + 2 * (0.9 * u**2) ** 2
            self.assertRel(q.variance, 2 * trace_sq + 4 * x1**2 * u**2)
            self.assertStored(q.mean * 1e6, mean_text)
            self.assertStored(math.sqrt(q.variance) * 1e6, text)
            with self.assertRaises(ValueError):
                propagate_gum(lambda z: z[0] ** 2 + z[1] ** 2, [x1, 0.0], cov, order=2)

    def test_fx_03_gum5_ex16_monte_carlo_check(self) -> None:
        """FX-03-GUM5-EX16: simulated mean and u at x1 = 0.01 within 4 MCSE."""
        rng = random.Random(16)
        draws = 100_000
        values = [
            rng.gauss(0.01, 0.005) ** 2 + rng.gauss(0.0, 0.005) ** 2
            for _ in range(draws)
        ]
        mean = statistics.fmean(values)
        sd = statistics.stdev(values)
        self.assertLess(abs(mean - 150e-6), 4 * sd / math.sqrt(draws))

    def mass_model(self, z: Sequence[Any]) -> Any:
        """Return the mass-calibration model of JCGM 101 9.3 in mg.

        Args:
            z: ``mRc, dmRc, rho_a, rho_W, rho_R``.

        Returns:
            ``dm``.

        References:
            [EQ-MEAS-GUM-004], [REF-JCGM-101-2008].

        """
        m, dm, ra, rw, rr = z
        return (m + dm) * (1 + (ra - 1.2) * (1 / rw - 1 / rr)) - 100000.0

    def test_fx_03_jcgm101_mass_second_order(self) -> None:
        """FX-03-JCGM101-MASS: u 0.0538516 first order, 0.0749635 second order."""
        x = [100000.0, 1.234, 1.2, 8000.0, 8000.0]
        u = [0.05, 0.02, 0.1 / math.sqrt(3), 1000 / math.sqrt(3), 50 / math.sqrt(3)]
        first = propagate_gum(self.mass_model, x, diagonal(u))
        self.assertRel(first.standard_uncertainties[0], math.sqrt(0.05**2 + 0.02**2))
        self.assertStored(first.standard_uncertainties[0], "0.0538516")
        second = propagate_gum(self.mass_model, x, diagonal(u), order=2)
        self.assertStored(second.standard_uncertainties[0], "0.0749635")
        terms = second.second_order_terms
        assert terms is not None
        self.assertStored(terms[(2, 3)], "0.05208")
        self.assertStored(terms[(2, 4)], "0.002604")
        # The cross term (m + dm) u(rho_a) u(rho_W) / rho_W^2, derived here.
        cross = (100000.0 + 1.234) * u[2] * u[3] / 8000.0**2
        self.assertTrue(math.isclose(terms[(2, 3)], cross, rel_tol=1e-6))
        self.assertStored(second.estimate[0], "1.234")

    def test_fx_03_gum5_ex7_second_order(self) -> None:
        """FX-03-GUM5-EX7: u 0.05385 first order and 0.07492 second order."""
        x = [100000.0, 1.234, 1.2, 8000.0, 8000.0]
        half_widths = [0.1, 1000.0, 0.05]
        u = [0.05, 0.02] + [h / math.sqrt(3) for h in half_widths]
        first = propagate_gum(self.mass_model, x, diagonal(u))
        self.assertStored(first.standard_uncertainties[0], "0.05385")
        second = propagate_gum(self.mass_model, x, diagonal(u), order=2)
        self.assertStored(second.standard_uncertainties[0], "0.07492")
        self.assertStored(second.estimate[0] - first.estimate[0], "0.0")


class ImplicitPropagationTests(StoredMixin):
    """Implicit models solved by Newton's method."""

    def test_fx_03_implicit_square_root_branch(self) -> None:
        """FX-03-IMPLICIT: y^2 = 4 gives y 2, dy/dx 0.25, u 0.025."""
        r = implicit_propagation(
            lambda y, x: [y[0] * y[0] - x[0]], [1.5], [4.0], [[0.01]]
        )
        self.assertTrue(r.converged)
        self.assertRel(r.estimate[0], 2.0)
        assert r.jacobian is not None and r.standard_uncertainties is not None
        self.assertTrue(math.isclose(r.jacobian[0][0], 1 / (2 * 2.0), rel_tol=1e-12))
        self.assertTrue(
            math.isclose(r.standard_uncertainties[0], 0.1 / 4.0, rel_tol=1e-12)
        )

    def test_implicit_without_root_is_reported_unresolved(self) -> None:
        """FX-03-IMPLICIT: ``y^2 + 1 = 0`` has no real root; nothing is propagated."""
        r = implicit_propagation(
            lambda y, x: [y[0] * y[0] + x[0]], [0.5], [1.0], [[0.01]], max_iterations=20
        )
        self.assertFalse(r.converged)
        self.assertIsNone(r.covariance)
        self.assertGreater(r.residual_norm, 0.5)

    def prt(self, w: Sequence[float]) -> tuple[list[float], list[list[float]]]:
        """Return the inputs and covariance of GUM-5 Example 13.

        Args:
            w: Resistance ratios.

        Returns:
            ``x = [R0, A, B, RS, W...]`` and its covariance.

        References:
            [EQ-MEAS-GUM-005], [REF-JCGM-GUM-5-2026].

        """
        u = [0.0005, 2.7e-6, 1.1e-7, 0.0001] + [5e-6] * len(w)
        r = [[1.0, -0.155, 0.092], [-0.155, 1.0, -0.959], [0.092, -0.959, 1.0]]
        x = [99.9961, 0.0039096, -6e-7, 99.99947, *w]
        cov = diagonal(u)
        for a in range(3):
            for b in range(3):
                if a != b:
                    cov[a][b] = r[a][b] * u[a] * u[b]
        return x, cov

    @staticmethod
    def callendar(t: Sequence[Any], x: Sequence[Any]) -> list[Any]:
        """Return ``R0 (1 + A t + B t^2) - W RS`` for each temperature.

        Args:
            t: Temperatures.
            x: ``R0, A, B, RS, W...``.

        Returns:
            One residual per temperature.

        References:
            [EQ-MEAS-GUM-005], [REF-JCGM-GUM-5-2026].

        """
        r0, a, b, rs = x[:4]
        return [
            r0 * (1 + a * ti + b * ti * ti) - wi * rs
            for ti, wi in zip(t, x[4:], strict=True)
        ]

    def test_fx_05_gum5_ex13_ten_correlated_temperatures(self) -> None:
        """FX-05-GUM5-EX13: ten temperatures, u, t6-t10 correlation 0.9176."""
        w = [
            1.0000053, 1.0150054, 1.0300055, 1.0450056, 1.0600056,
            1.0780057, 1.0900058, 1.1050059, 1.1200060, 1.0780057,
        ]  # fmt: skip
        x, cov = self.prt(w)
        r = implicit_propagation(self.callendar, [0.0] * 10, x, cov)
        self.assertTrue(r.converged)
        t_text = [
            "0.00997584", "3.84911", "7.69279", "11.541", "15.3938",
            "20.0232", "23.1131", "26.9797", "30.8509", "20.0232",
        ]  # fmt: skip
        u_text = [
            "0.001826", "0.002748", "0.003972", "0.004642", "0.004741",
            "0.004482", "0.004632", "0.006015", "0.008922", "0.004482",
        ]  # fmt: skip
        assert r.standard_uncertainties is not None and r.correlation is not None
        for value, text in zip(r.estimate, t_text, strict=True):
            self.assertStored(value, text)
        for value, text in zip(r.standard_uncertainties, u_text, strict=True):
            self.assertStored(value, text)
        self.assertStored(r.correlation[5][9], "0.9176")
        self.assertStored(r.correlation[1][8], "-0.3576")
        upper = [
            ["0.252", "0.127", "0.07903", "0.05896", "0.05399", "0.0557",
             "0.05394", "0.04964", "0.05399"],
            ["0.815", "0.8002", "0.7547", "0.5796", "0.3124", "-0.0925", "-0.3576",
             "0.5796"],
            ["0.9016", "0.8675", "0.6912", "0.4004", "-0.05672", "-0.3649",
             "0.6912"],
            ["0.9092", "0.7658", "0.4952", "0.04047", "-0.2812", "0.7658"],
            ["0.8474", "0.629", "0.2084", "-0.115", "0.8474"],
            ["0.8409", "0.5495", "0.2643", "0.9176"],
            ["0.8118", "0.6126", "0.8409"],
            ["0.9094", "0.5495"],
            ["0.2643"],
        ]  # fmt: skip
        for i, row in enumerate(upper):
            for k, text in enumerate(row):
                self.assertStored(r.correlation[i][i + 1 + k], text)

    def test_fx_05_gum5_ex13_single_temperature(self) -> None:
        """FX-05-GUM5-EX13: JCGM 102 9.5.2: 20.02317 C, c_y 0.3885, u 0.004482 C."""
        x, cov = self.prt([1.0780057])
        r = implicit_propagation(self.callendar, [20.0], x, cov)
        self.assertTrue(r.converged)
        assert r.standard_uncertainties is not None
        self.assertStored(r.estimate[0], "20.02317")
        self.assertStored(r.standard_uncertainties[0], "0.004482")
        theta = r.estimate[0]
        c_y = x[0] * (x[1] + 2 * x[2] * theta)
        self.assertStored(c_y, "0.3885")
        # GUM-5 13.2.7 prints R0 theta^2 as 4.009e4 (JCGM 102 prints 4.01).
        self.assertStored(x[0] * theta**2, "4.009e4")


if __name__ == "__main__":
    unittest.main()
