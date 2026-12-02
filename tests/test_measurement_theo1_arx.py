"""Tests for the Theo1 deviation and ARX identification.

Theo1: NIST SP 1065 prints no worked Theo1 value (its Theo1 values appear
only in a plot), so the tests use a series computed by hand, the printed
term counts of Figure 14, the printed statement that Theo1 has the Allan
variance of white frequency noise as its expected value (the fixture
FX-10-ALLAN-WHITE gives that variance as ``sigma^2 / m``), and a seeded
Monte Carlo check within a few Monte Carlo standard errors. ARX: no roadmap
fixture exists, so the tests use a noiseless simulated system, the normal
equations solved independently, and the coverage of the parameter intervals
by seeded simulation.

References:
    [EQ-MEAS-SIG-028], [EQ-MEAS-SIG-029], [EQ-MEAS-SIG-030],
    [EQ-MEAS-SIG-031], [REF-RILEY-2008].

"""

from __future__ import annotations

import cmath
import math
import random
import unittest

from probstat.linalg import inverse_spd, matmul, solve_spd, transpose
from probstat.measurement import (
    ArxFit,
    arx_denominator_stable,
    arx_fit,
    arx_regression,
    theo1_estimate,
    theo1_from_frequency,
    theo1_tau,
)

REL = 1e-12


def close(
    test: unittest.TestCase, actual: float, expected: float, rel: float = REL
) -> None:
    """Assert equality at the given relative tolerance."""
    test.assertAlmostEqual(actual / expected, 1.0, delta=rel)


class Theo1Tests(unittest.TestCase):
    """Theo1 as printed in SP 1065 Section 5.2.15 (pp. 29 to 30)."""

    def test_fx_10_theo1_hand_series_m2(self) -> None:
        """``m = 2``: Theo1 is the mean squared second difference over 0.75 m^2."""
        x = [0.0, 1.0, 3.0, 2.0, 5.0]
        # second differences 1, -3, 4; sum of squares 26; 0.75 * 3 * 4 = 9.
        close(self, theo1_estimate(x, 1.0, 2).variance, 26.0 / 9.0)

    def test_fx_10_theo1_hand_series_m4(self) -> None:
        """``m = 4``: spans 2 and 1 each carry their weight 1 / span."""
        x = [0.0, 1.0, 3.0, 2.0, 5.0]
        # i = 1: delta 0 (span 2): (0 - 3) + (5 - 3) = -1 -> 1 / 2;
        # delta 1 (span 1): (0 - 1) + (5 - 2) = 2 -> 4; (0.5 + 4) / (0.75 * 16).
        estimate = theo1_estimate(x, 1.0, 4)
        close(self, estimate.variance, 4.5 / 12.0)
        close(self, estimate.deviation, math.sqrt(0.375))

    def test_fx_10_theo1_scaling_with_tau0(self) -> None:
        """Doubling the interval with the same phase values divides by 4."""
        x = [0.0, 1.0, 3.0, 2.0, 5.0]
        close(
            self,
            theo1_estimate(x, 2.0, 4).variance,
            theo1_estimate(x, 1.0, 4).variance / 4.0,
        )

    def test_fx_10_theo1_figure14_term_count(self) -> None:
        """Figure 14: ``N = 11``, ``m = 10`` has one outer sum of 5 terms."""
        x = [math.sin(0.7 * k) for k in range(11)]
        estimate = theo1_estimate(x, 1.0, 10)
        self.assertEqual(estimate.n_terms, 5)
        self.assertTrue(estimate.within_printed_range)
        close(self, estimate.tau, 7.5)
        self.assertFalse(theo1_estimate(x, 1.0, 4).within_printed_range)

    def test_fx_10_theo1_linear_phase_invariance(self) -> None:
        """A constant frequency offset (linear phase) changes nothing."""
        rng = random.Random(11)
        x = [rng.gauss(0.0, 1.0) for _ in range(40)]
        shifted = [v + 3.0 * k + 5.0 for k, v in enumerate(x)]
        close(
            self,
            theo1_estimate(shifted, 1.0, 10).variance,
            theo1_estimate(x, 1.0, 10).variance,
            rel=1e-9,
        )

    def test_fx_10_allan_white_theo1_expectation_exact(self) -> None:
        """White FM: ``E Theo1 = sigma^2 / (0.75 m)``, the Allan variance.

        Theo1 is a quadratic form ``y^T Q y`` of the frequency values, so for
        unit-variance white noise ``E = tr Q``, the sum of its values at the
        unit vectors. FX-10-ALLAN-WHITE gives the Allan variance of white
        frequency noise as ``sigma^2 / m'`` at ``m' = 0.75 m``.
        """
        n_freq = 45
        for m in (2, 4, 8, 12, 20):
            trace = 0.0
            for k in range(n_freq):
                unit = [0.0] * n_freq
                unit[k] = 1.0
                trace += theo1_from_frequency(unit, 1.0, m).variance
            close(self, trace, 1.0 / (0.75 * m))

    def test_fx_10_allan_white_theo1_monte_carlo(self) -> None:
        """Seeded white-noise mean of Theo1 within 4 Monte Carlo errors."""
        rng = random.Random(20261202)
        m, n_freq, reps = 10, 120, 300
        values = [
            theo1_from_frequency(
                [rng.gauss(0.0, 1.0) for _ in range(n_freq)], 1.0, m
            ).variance
            for _ in range(reps)
        ]
        mean = sum(values) / reps
        var = sum((v - mean) ** 2 for v in values) / (reps - 1)
        mcse = math.sqrt(var / reps)
        self.assertLess(abs(mean - 1.0 / (0.75 * m)), 4.0 * mcse)

    def test_theo1_from_frequency_matches_phase(self) -> None:
        """The frequency entry point accumulates ``x_(k+1) = x_k + tau0 y_k``."""
        y = [0.3, -0.1, 0.4, 0.2, -0.5, 0.1]
        x = [0.0]
        for v in y:
            x.append(x[-1] + 2.0 * v)
        close(
            self,
            theo1_from_frequency(y, 2.0, 4).variance,
            theo1_estimate(x, 2.0, 4).variance,
        )

    def test_theo1_refuses_invalid_input(self) -> None:
        """Odd or oversized ``m`` and a non-positive interval are refused."""
        x = [0.0, 1.0, 3.0, 2.0, 5.0]
        with self.assertRaises(ValueError):
            theo1_estimate(x, 1.0, 3)
        with self.assertRaises(ValueError):
            theo1_estimate(x, 1.0, 6)
        with self.assertRaises(ValueError):
            theo1_estimate(x, 0.0, 2)
        with self.assertRaises(ValueError):
            theo1_tau(0, 1.0)
        close(self, theo1_tau(10, 2.0), 15.0)


def simulate(
    a: tuple[float, ...],
    b: tuple[float, ...],
    u: list[float],
    delay: int,
    noise: list[float] | None = None,
) -> list[float]:
    """Simulate ``y_t = -sum a_j y_(t-j) + sum b_j u_(t-delay-j+1) + e_t``."""
    y: list[float] = []
    for t in range(len(u)):
        value = 0.0 if noise is None else noise[t]
        for j, aj in enumerate(a, start=1):
            if t - j >= 0:
                value -= aj * y[t - j]
        for j, bj in enumerate(b):
            if t - delay - j >= 0:
                value += bj * u[t - delay - j]
        y.append(value)
    return y


class ArxTests(unittest.TestCase):
    """ARX least squares, covariance, rank and stability checks."""

    def test_arx_regression_hand_rows(self) -> None:
        """Rows are ``(-y_(t-1), u_(t-1), u_(t-2))`` from ``t = 2``."""
        phi, target = arx_regression(
            [1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0], 1, 2, 1
        )
        self.assertEqual(
            phi,
            ((-2.0, 20.0, 10.0), (-3.0, 30.0, 20.0), (-4.0, 40.0, 30.0)),
        )
        self.assertEqual(target, (3.0, 4.0, 5.0))

    def test_noiseless_exact_recovery(self) -> None:
        """A noiseless ARX(2, 2) with delay 1 is recovered to 1e-12."""
        rng = random.Random(7)
        a, b = (-1.5, 0.7), (1.0, 0.5)
        u = [rng.gauss(0.0, 1.0) for _ in range(120)]
        y = simulate(a, b, u, 1)
        fit = arx_fit(y, u, 2, 2, 1)
        self.assertIsInstance(fit, ArxFit)
        for est, true in zip(fit.theta, a + b, strict=True):
            self.assertAlmostEqual(est, true, delta=1e-12)
        self.assertLess(fit.residual_variance, 1e-24)
        self.assertTrue(fit.stable)
        self.assertEqual(fit.dof, fit.n_rows - 4)

    def test_noiseless_unstable_denominator_flagged(self) -> None:
        """An unstable true denominator is recovered and flagged unstable."""
        rng = random.Random(3)
        a, b = (-1.1,), (1.0,)
        u = [rng.gauss(0.0, 1.0) for _ in range(40)]
        y = simulate(a, b, u, 1)
        fit = arx_fit(y, u, 1, 1, 1)
        self.assertAlmostEqual(fit.a[0], -1.1, delta=1e-10)
        self.assertFalse(fit.stable)

    def test_noisy_fit_matches_normal_equations(self) -> None:
        """Estimate and covariance equal the normal-equation solution."""
        rng = random.Random(21)
        u = [rng.gauss(0.0, 1.0) for _ in range(80)]
        e = [rng.gauss(0.0, 0.3) for _ in range(80)]
        y = simulate((-0.7, 0.1), (0.5, 0.2), u, 1, e)
        fit = arx_fit(y, u, 2, 2, 1)
        phi, target = arx_regression(y, u, 2, 2, 1)
        gram = matmul(transpose(phi), phi)
        rhs = tuple(
            sum(phi[i][j] * target[i] for i in range(len(phi))) for j in range(4)
        )
        theta = solve_spd(gram, rhs)
        for est, ref in zip(fit.theta, theta, strict=True):
            self.assertAlmostEqual(est, ref, delta=1e-8)
        resid = [
            target[i] - sum(phi[i][j] * theta[j] for j in range(4))
            for i in range(len(phi))
        ]
        s2 = sum(r * r for r in resid) / (len(phi) - 4)
        close(self, fit.residual_variance, s2, rel=1e-8)
        cov = inverse_spd(gram)
        for i in range(4):
            for j in range(4):
                self.assertAlmostEqual(
                    fit.covariance[i][j],
                    s2 * cov[i][j],
                    delta=1e-8 * s2 * abs(cov[i][i]),
                )
        self.assertEqual(fit.names, ("a1", "a2", "b1", "b2"))

    def test_rank_deficient_regressor_refused(self) -> None:
        """A constant input makes ``b1`` and ``b2`` columns identical."""
        rng = random.Random(5)
        u = [1.0] * 60
        y = [rng.gauss(0.0, 1.0) for _ in range(60)]
        with self.assertRaises(ValueError) as caught:
            arx_fit(y, u, 1, 2, 1)
        self.assertIn("do not excite", str(caught.exception))
        self.assertIn("b2", str(caught.exception))

    def test_short_record_refused(self) -> None:
        """No residual degree of freedom, or no row at all, is refused."""
        rng = random.Random(6)
        u = [rng.gauss(0.0, 1.0) for _ in range(4)]
        y = [rng.gauss(0.0, 1.0) for _ in range(4)]
        with self.assertRaises(ValueError):
            arx_fit(y, u, 2, 2, 1)
        with self.assertRaises(ValueError):
            arx_regression(y, u, 5, 2, 1)
        with self.assertRaises(ValueError):
            arx_regression(y, u[:3], 1, 1, 1)
        with self.assertRaises(ValueError):
            arx_regression(y, u, 1, 0, 1)

    def test_denominator_stability_against_roots(self) -> None:
        """Schur-Cohn agrees with the roots of ``z^2 + a1 z + a2``."""
        self.assertTrue(arx_denominator_stable(()))
        self.assertTrue(arx_denominator_stable((-0.5,)))
        self.assertFalse(arx_denominator_stable((-1.1,)))
        self.assertFalse(arx_denominator_stable((-1.5, 0.5)))  # root at 1
        rng = random.Random(99)
        checked = 0
        for _ in range(400):
            a1, a2 = rng.uniform(-2.5, 2.5), rng.uniform(-1.5, 1.5)
            disc = cmath.sqrt(a1 * a1 - 4.0 * a2)
            radius = max(abs((-a1 + disc) / 2.0), abs((-a1 - disc) / 2.0))
            if abs(radius - 1.0) < 1e-9:
                continue
            checked += 1
            self.assertEqual(arx_denominator_stable((a1, a2)), radius < 1.0)
        self.assertGreater(checked, 350)

    def test_parameter_interval_coverage(self) -> None:
        """Seeded coverage of 95 % intervals of ARX(1, 1) is near nominal."""
        rng = random.Random(20261203)
        a_true, b_true, sigma = -0.7, 0.5, 0.3
        n, reps = 300, 500
        hits = [0, 0]
        for _ in range(reps):
            u = [rng.gauss(0.0, 1.0) for _ in range(n)]
            e = [rng.gauss(0.0, sigma) for _ in range(n)]
            fit = arx_fit(simulate((a_true,), (b_true,), u, 1, e), u, 1, 1, 1)
            for k, truth in enumerate((a_true, b_true)):
                lo, hi = fit.intervals(0.95)[k]
                hits[k] += lo <= truth <= hi
        mcse = math.sqrt(0.95 * 0.05 / reps)
        for count in hits:
            self.assertLess(abs(count / reps - 0.95), 3.0 * mcse + 0.01)

    def test_interval_level_validated(self) -> None:
        """A level outside ``(0, 1)`` is refused and the interval brackets theta."""
        rng = random.Random(8)
        u = [rng.gauss(0.0, 1.0) for _ in range(50)]
        e = [rng.gauss(0.0, 0.2) for _ in range(50)]
        fit = arx_fit(simulate((-0.5,), (1.0,), u, 1, e), u, 1, 1, 1)
        with self.assertRaises(ValueError):
            fit.intervals(1.0)
        for (lo, hi), est in zip(fit.intervals(0.9), fit.theta, strict=True):
            self.assertLess(lo, est)
            self.assertGreater(hi, est)


if __name__ == "__main__":
    unittest.main()
