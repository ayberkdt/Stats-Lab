"""Tests for filter covariance, dynamic calibration and deconvolution.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``, data in
``docs/research/measurement-roadmap/data/fixtures.json``) with its ID in the
test name, or from an analytic formula recomputed here without the code under
test; stored values are compared within half a unit of their last digit.
Monte Carlo is only an independent check within a few Monte Carlo standard
errors, with a fixed seed.

References:
    [EQ-MEAS-SIG-021], [EQ-MEAS-SIG-022], [EQ-MEAS-SIG-023],
    [EQ-MEAS-SIG-024], [EQ-MEAS-SIG-025].

"""

from __future__ import annotations

import cmath
import json
import math
import random
import unittest
from pathlib import Path

from uncertis.measurement import (
    SecondOrderSensor,
    calibrate_second_order_frequency,
    calibrate_second_order_step,
    convolution_matrix,
    deconvolution_penalty,
    filter_matrix,
    fir_filter_covariance,
    first_order_exact_inverse,
    iir_filter_covariance,
    tikhonov_deconvolution,
)
from uncertis.numerics.linalg import solve_spd

FIXTURES = (
    Path(__file__).parents[1]
    / "docs"
    / "research"
    / "measurement-roadmap"
    / "data"
    / "fixtures.json"
)


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )

    def assertRel(self, actual: float, expected: float, rel: float = 1e-12) -> None:
        """Assert a relative match with a floor for values near zero.

        Args:
            actual: Computed value.
            expected: Recomputed value.
            rel: Relative tolerance.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - expected),
            rel * max(abs(expected), 1e-300) + 1e-300,
            msg=f"{actual} vs {expected}",
        )


def fixture(identifier: str) -> dict[str, object]:
    """Return one fixture record by its identifier.

    Args:
        identifier: Fixture ID such as ``FX-10-TN1900-E20``.

    Returns:
        The fixture dictionary.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    data = json.loads(FIXTURES.read_text(encoding="utf-8"))
    return next(f for f in data["fixtures"] if f["id"] == identifier)


def spd(size: int, seed: int, scale: float = 0.05) -> list[list[float]]:
    """Return a seeded symmetric positive definite matrix ``A A' + c I``.

    Args:
        size: Dimension.
        seed: Random seed.
        scale: Diagonal loading.

    Returns:
        The matrix as nested lists.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    a = [[rng.uniform(-0.3, 0.3) for _ in range(size)] for _ in range(size)]
    return [
        [
            sum(a[i][k] * a[j][k] for k in range(size)) + (scale if i == j else 0.0)
            for j in range(size)
        ]
        for i in range(size)
    ]


def run_difference_equation(
    b: tuple[float, ...], a: tuple[float, ...], x: list[float]
) -> list[float]:
    """Run ``y_n = sum b_k x_(n-k) - sum a_j y_(n-j)`` with zero prehistory.

    Args:
        b: Numerator taps.
        a: Denominator tail ``(a_1, ...)``.
        x: Input samples.

    Returns:
        The output samples.

    References:
        [EQ-MEAS-SIG-022]. Direct difference equation, no state space.

    """
    y: list[float] = []
    for n in range(len(x)):
        v = sum(b[k] * x[n - k] for k in range(len(b)) if n - k >= 0)
        v -= sum(a[j] * y[n - 1 - j] for j in range(len(a)) if n - 1 - j >= 0)
        y.append(v)
    return y


def quad(
    left: list[list[float]], cov: list[list[float]], right: list[list[float]]
) -> list[list[float]]:
    """Return ``left cov right'`` by explicit loops.

    Args:
        left: ``p`` by ``q`` matrix.
        cov: ``q`` by ``q`` matrix.
        right: ``r`` by ``q`` matrix.

    Returns:
        The ``p`` by ``r`` product.

    References:
        [EQ-MEAS-SIG-021]. Explicit triple sums.

    """
    q = len(cov)
    return [
        [
            sum(
                left[i][k] * cov[k][ell] * right[j][ell]
                for k in range(q)
                for ell in range(q)
            )
            for j in range(len(right))
        ]
        for i in range(len(left))
    ]


def cholesky_lower(m: list[list[float]]) -> list[list[float]]:
    """Return the lower Cholesky factor by the textbook recursion.

    Args:
        m: Symmetric positive definite matrix.

    Returns:
        ``L`` with ``L L' = m``.

    References:
        [EQ-MEAS-SIG-021]. Used only to draw correlated test noise.

    """
    n = len(m)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(low[i][k] * low[j][k] for k in range(j))
            low[i][j] = math.sqrt(m[i][i] - s) if i == j else (m[i][j] - s) / low[j][j]
    return low


class FilterCovarianceTests(StoredValueMixin):
    """FIR and IIR output covariance against dense and explicit forms."""

    def test_fir_matches_dense_matrix_product(self) -> None:
        """``Y = B X`` covariance equals the explicit triple sum (rel 1e-12)."""
        n, taps = 9, (0.5, -0.3, 0.2, 0.1)
        rng = random.Random(3)
        x = [rng.gauss(0, 1) for _ in range(n)]
        sx = spd(n, 11)
        res = fir_filter_covariance(taps, x, sx)
        dense = [
            [taps[i - j] if 0 <= i - j < len(taps) else 0.0 for j in range(n)]
            for i in range(n)
        ]
        expected = quad(dense, sx, dense)
        for i in range(n):
            self.assertRel(
                res.output[i], sum(dense[i][j] * x[j] for j in range(n)), 1e-13
            )
            for j in range(n):
                self.assertRel(res.covariance[i][j], expected[i][j], 1e-12)
        self.assertEqual(res.start_index, 0)
        self.assertTrue(res.stable)

    def test_fir_coefficient_term_and_valid_mode(self) -> None:
        """The tap-uncertainty term is ``J S_b J'`` with ``J[n][k] = x_(n-k)``."""
        n, taps = 8, (0.4, 0.3, -0.2)
        rng = random.Random(4)
        x = [rng.gauss(0, 1) for _ in range(n)]
        sx, sb = spd(n, 5), spd(3, 6)
        res = fir_filter_covariance(
            taps, x, sx, coefficient_covariance=sb, mode="valid"
        )
        self.assertEqual(res.start_index, 2)
        rows = range(2, n)
        jac = [[x[t - k] for k in range(3)] for t in rows]
        dense = [
            [taps[t - j] if 0 <= t - j < 3 else 0.0 for j in range(n)] for t in rows
        ]
        a, b = quad(dense, sx, dense), quad(jac, sb, jac)
        for i in range(n - 2):
            for j in range(n - 2):
                self.assertRel(res.input_covariance[i][j], a[i][j], 1e-12)
                self.assertRel(res.coefficient_covariance[i][j], b[i][j], 1e-12)
                self.assertRel(res.covariance[i][j], a[i][j] + b[i][j], 1e-12)

    def test_fir_joint_monte_carlo(self) -> None:
        """Joint draws of signal and taps agree with the linearization (MCSE)."""
        n, taps = 7, (0.6, -0.25, 0.15)
        x0 = [math.cos(0.7 * i) for i in range(n)]
        sx = [[0.01 * 0.5 ** abs(i - j) for j in range(n)] for i in range(n)]
        sb = [[(1e-4 if i == j else 2e-5) for j in range(3)] for i in range(3)]
        res = fir_filter_covariance(taps, x0, sx, coefficient_covariance=sb)
        lx, lb = cholesky_lower(sx), cholesky_lower(sb)
        rng = random.Random(21)
        draws = 4000
        samples = []
        for _ in range(draws):
            zx = [rng.gauss(0, 1) for _ in range(n)]
            zb = [rng.gauss(0, 1) for _ in range(3)]
            x = [x0[i] + sum(lx[i][k] * zx[k] for k in range(i + 1)) for i in range(n)]
            b = [
                taps[i] + sum(lb[i][k] * zb[k] for k in range(i + 1)) for i in range(3)
            ]
            samples.append(
                [sum(b[k] * x[t - k] for k in range(3) if t >= k) for t in range(n)]
            )
        for t in (2, 4, 6):
            mean = sum(s[t] for s in samples) / draws
            var = sum((s[t] - mean) ** 2 for s in samples) / (draws - 1)
            mcse = var * math.sqrt(2.0 / (draws - 1))
            self.assertLess(abs(var - res.covariance[t][t]), 4.0 * mcse + 1e-6)

    def test_fx_10_zoh_first_order_iir_step_and_noise(self) -> None:
        """FX-10-ZOH-FIRST-ORDER as an IIR filter: step and white-noise variance."""
        out = fixture("FX-10-ZOH-FIRST-ORDER")["outputs"]
        assert isinstance(out, dict)
        tau, dt, sigma = 0.5, 0.1, 0.02
        a = math.exp(-dt / tau)
        b = 1.0 - a
        self.assertStored(a, str(out["a"]))
        n = 10
        cov = [[sigma * sigma if i == j else 0.0 for j in range(n)] for i in range(n)]
        res = iir_filter_covariance((b,), (1.0, -a), [1.0] * n, cov)
        self.assertStored(res.output[n - 1], str(out["z_10"]))
        self.assertRel(res.output[n - 1], 1.0 - math.exp(-n * dt / tau), 1e-12)
        self.assertStored(res.output[n - 1], str(out["continuous_at_1s"]))
        for t in range(n):
            expected = sigma**2 * b**2 * sum(a ** (2 * k) for k in range(t + 1))
            self.assertRel(res.covariance[t][t], expected, 1e-12)
        self.assertTrue(res.stable)
        self.assertRel(res.poles[0].real, a, 1e-15)

    def test_iir_matches_impulse_response_matrix(self) -> None:
        """Second-order recursion equals ``H S H'`` of the explicit impulse matrix."""
        n, num, tail = 12, (0.5, 0.2, -0.1), (-0.9, 0.3)
        x = [math.sin(0.5 * i) for i in range(n)]
        sx = [[0.04 * 0.6 ** abs(i - j) for j in range(n)] for i in range(n)]
        res = iir_filter_covariance(num, (1.0, *tail), x, sx)
        h = run_difference_equation(num, tail, [1.0] + [0.0] * (n - 1))
        dense = [[h[i - j] if i >= j else 0.0 for j in range(n)] for i in range(n)]
        expected = quad(dense, sx, dense)
        direct = run_difference_equation(num, tail, x)
        for i in range(n):
            self.assertRel(res.output[i], direct[i], 1e-12)
            for j in range(n):
                self.assertLessEqual(abs(res.filter_matrix[i][j] - dense[i][j]), 1e-14)
                self.assertRel(res.covariance[i][j], expected[i][j], 1e-11)
        self.assertEqual(len(res.poles), 2)
        self.assertTrue(res.stable)
        same = filter_matrix(num, (1.0, *tail), n)
        self.assertEqual(same, res.filter_matrix)

    def test_iir_coefficient_jacobian_and_covariance(self) -> None:
        """The tangent recursion equals central differences; term is ``J S J'``."""
        n, num, tail = 10, (0.5, 0.2), (-0.7,)
        x = [math.cos(0.4 * i) + 0.1 * i for i in range(n)]
        sx = spd(n, 8)
        s0 = (0.25,)
        theta = [*num, *tail]
        stheta = spd(3, 9, 0.02)
        res = iir_filter_covariance(
            num, (1.0, *tail), x, sx, coefficient_covariance=stheta, initial_state=s0
        )

        def output(th: list[float]) -> tuple[float, ...]:
            """Return the filter output for coefficients ``th``.

            References:
                [EQ-MEAS-SIG-022]. No mathematical equation is evaluated.

            """
            r = iir_filter_covariance(
                tuple(th[:2]), (1.0, th[2]), x, sx, initial_state=s0
            )
            return r.output

        jac = res.coefficient_jacobian
        for p in range(3):
            step = 1e-6
            hi, lo = list(theta), list(theta)
            hi[p] += step
            lo[p] -= step
            up, dn = output(hi), output(lo)
            for t in range(n):
                self.assertLess(
                    abs((up[t] - dn[t]) / (2 * step) - jac[t][p]),
                    1e-7 * (1 + abs(jac[t][p])),
                )
        expected = quad([list(r) for r in jac], stheta, [list(r) for r in jac])
        for i in range(n):
            for j in range(n):
                self.assertRel(res.coefficient_covariance[i][j], expected[i][j], 1e-12)

    def test_iir_initial_state_covariance(self) -> None:
        """The initial-state part is ``Phi P0 Phi'`` with ``Phi`` from unit states."""
        n, num, tail = 8, (0.4, 0.1, 0.05), (-0.6, 0.2)
        sx = spd(n, 12)
        x = [0.0] * n
        p0 = [[0.02, 0.005], [0.005, 0.03]]
        res = iir_filter_covariance(
            num, (1.0, *tail), x, sx, initial_state_covariance=p0
        )
        base = iir_filter_covariance(num, (1.0, *tail), x, sx).output
        cols = []
        for k in range(2):
            s0 = [0.0, 0.0]
            s0[k] = 1.0
            shifted = iir_filter_covariance(num, (1.0, *tail), x, sx, initial_state=s0)
            cols.append([a - b for a, b in zip(shifted.output, base, strict=True)])
        phi = [[cols[0][t], cols[1][t]] for t in range(n)]
        expected = quad(phi, p0, phi)
        for i in range(n):
            for j in range(n):
                self.assertRel(res.initial_covariance[i][j], expected[i][j], 1e-12)

    def test_iir_joint_monte_carlo_first_order(self) -> None:
        """Uncertain pole and gain: linearization within MCSE of a joint simulation."""
        n, b0, a1 = 8, 0.2, -0.8
        x0 = [1.0 + 0.1 * i for i in range(n)]
        sx = [[0.0004 * 0.4 ** abs(i - j) for j in range(n)] for i in range(n)]
        sth = [[1e-5, 2e-6], [2e-6, 4e-5]]
        res = iir_filter_covariance(
            (b0,), (1.0, a1), x0, sx, coefficient_covariance=sth
        )
        lx, lt = cholesky_lower(sx), cholesky_lower(sth)
        rng = random.Random(77)
        draws = 4000
        series = []
        for _ in range(draws):
            zx = [rng.gauss(0, 1) for _ in range(n)]
            zt = [rng.gauss(0, 1) for _ in range(2)]
            x = [x0[i] + sum(lx[i][k] * zx[k] for k in range(i + 1)) for i in range(n)]
            b = b0 + lt[0][0] * zt[0]
            a = a1 + lt[1][0] * zt[0] + lt[1][1] * zt[1]
            series.append(run_difference_equation((b,), (a,), x))
        for t in (3, 5, 7):
            mean = sum(s[t] for s in series) / draws
            var = sum((s[t] - mean) ** 2 for s in series) / (draws - 1)
            mcse = var * math.sqrt(2.0 / (draws - 1))
            self.assertLess(abs(var - res.covariance[t][t]), 4.0 * mcse + 2e-6)

    def test_iir_flags_unstable_filter_without_changing_it(self) -> None:
        """Poles outside the unit circle are flagged, never stabilized."""
        x = [1.0] * 6
        cov = [[1e-4 if i == j else 0.0 for j in range(6)] for i in range(6)]
        res = iir_filter_covariance((1.0,), (1.0, -1.2), x, cov)
        self.assertFalse(res.stable)
        self.assertRel(res.poles[0].real, 1.2, 1e-15)
        expected = run_difference_equation((1.0,), (-1.2,), x)
        self.assertRel(res.output[5], expected[5], 1e-12)

    def test_filter_input_validation(self) -> None:
        """Bad denominators, shapes and sizes are refused."""
        cov = [[1.0, 0.0], [0.0, 1.0]]
        with self.assertRaises(ValueError):
            iir_filter_covariance((1.0,), (2.0, -0.5), [1.0, 2.0], cov)
        with self.assertRaises(ValueError):
            iir_filter_covariance((1.0,), (1.0, 0.1, 0.1, 0.1), [1.0, 2.0], cov)
        with self.assertRaises(ValueError):
            iir_filter_covariance((1.0, 2.0, 3.0), (1.0, 0.5), [1.0, 2.0], cov)
        with self.assertRaises(ValueError):
            iir_filter_covariance((1.0,), (1.0,), [1.0, 2.0], cov)
        with self.assertRaises(ValueError):
            fir_filter_covariance((1.0, 1.0), [1.0, 2.0], [[1.0]])
        with self.assertRaises(ValueError):
            fir_filter_covariance((1.0,), [1.0, 2.0], cov, max_samples=1)
        with self.assertRaises(ValueError):
            fir_filter_covariance((1.0,), [1.0, 2.0], cov, mode="full")
        with self.assertRaises(ValueError):
            fir_filter_covariance((1.0,), [1.0, 2.0], [[1.0, 0.5], [0.0, 1.0]])

    def test_fx_10_tn1900_e20_filter_covariance_of_the_mean(self) -> None:
        """FX-10-TN1900-E20: the GLS mean as an FIR filter reproduces mu and u(mu)."""
        fx = fixture("FX-10-TN1900-E20")
        out = fx["outputs"]
        inp = fx["inputs"]
        assert isinstance(out, dict) and isinstance(inp, dict)
        x = [float(v) for v in inp["readings_degC_minus_50"]]
        n = len(x)
        phi, t1, t2 = float(out["phi"]), float(out["theta1"]), float(out["theta2"])
        psi = [1.0, phi + t1]
        psi.append(phi * psi[1] + t2)
        while len(psi) < 800:
            psi.append(phi * psi[-1])
        rho = [
            [
                sum(psi[j] * psi[j + abs(i - k)] for j in range(len(psi) - abs(i - k)))
                for k in range(n)
            ]
            for i in range(n)
        ]
        w = list(solve_spd(tuple(map(tuple, rho)), (1.0,) * n))
        total = sum(w)
        w = [v / total for v in w]
        mu = sum(a * b for a, b in zip(w, x, strict=True))
        r = [v - mu for v in x]
        sr = solve_spd(tuple(map(tuple, rho)), tuple(r))
        sigma = math.sqrt(sum(a * b for a, b in zip(r, sr, strict=True)) / n)
        cov = [[sigma * sigma * rho[i][j] for j in range(n)] for i in range(n)]
        res = fir_filter_covariance(w, x, cov, mode="valid")
        self.assertEqual(len(res.output), 1)
        self.assertStored(50.0 + res.output[0], str(out["mu"]))
        u_gls = math.sqrt(res.covariance[0][0])
        self.assertRel(u_gls, sigma / math.sqrt(total), 1e-9)
        self.assertStored(u_gls, str(out["u_mu"]))
        mean = sum(x) / n
        naive = math.sqrt(sum((v - mean) ** 2 for v in x) / (n - 1) / n)
        self.assertStored(naive, str(out["u_naive"]))
        self.assertStored(u_gls / naive, str(out["ratio"]))
        # The plain mean has u of the same order: variance 1' S 1 / n^2.
        plain = fir_filter_covariance([1.0 / n] * n, x, cov, mode="valid")
        expected = sum(cov[i][j] for i in range(n) for j in range(n)) / n**2
        self.assertRel(plain.covariance[0][0], expected, 1e-12)
        self.assertGreaterEqual(plain.covariance[0][0], res.covariance[0][0])


class DynamicCalibrationTests(StoredValueMixin):
    """Second-order calibration from step and sinusoidal data."""

    sensor = SecondOrderSensor(2.0 * math.pi * 5.0, 0.35, 2.0)
    times = tuple(0.005 * i for i in range(1, 121))
    level = 0.5

    def step_data(self) -> list[float]:
        """Return the noise-free step response samples.

        References:
            [EQ-MEAS-SIG-015]. Analytic step response.

        """
        return [self.sensor.step_response(t, self.level) for t in self.times]

    def jacobian(self, kind: str) -> list[list[float]]:
        """Return a central-difference Jacobian of the whitened-free model.

        Args:
            kind: ``"step"`` or ``"frequency"``.

        Returns:
            Rows of ``d model / d (omega_n, zeta, K)`` at the true sensor.

        References:
            [EQ-MEAS-SIG-023]. Independent finite differences.

        """
        base = (self.sensor.omega_n, self.sensor.zeta, self.sensor.gain)

        def model(p: tuple[float, float, float]) -> list[float]:
            """Return the model vector at parameters ``p``.

            References:
                [EQ-MEAS-SIG-015]. No mathematical equation is evaluated.

            """
            s = SecondOrderSensor(*p)
            if kind == "step":
                return [s.step_response(t, self.level) for t in self.times]
            hs = [s.frequency_response(f) for f in FREQS]
            return [abs(h) for h in hs] + [cmath.phase(h) for h in hs]

        cols = []
        for i in range(3):
            step = 1e-6 * base[i]
            hi, lo = list(base), list(base)
            hi[i] += step
            lo[i] -= step
            up, dn = model((hi[0], hi[1], hi[2])), model((lo[0], lo[1], lo[2]))
            cols.append([(u - d) / (2 * step) for u, d in zip(up, dn, strict=True)])
        return [[cols[j][r] for j in range(3)] for r in range(len(cols[0]))]

    def test_step_recovers_noise_free_parameters_exactly(self) -> None:
        """Noise-free step data give the parameters to 1e-8 (both starts)."""
        z = self.step_data()
        for start in (None, (30.0, 0.5, 1.5)):
            fit = calibrate_second_order_step(
                self.times, z, level=self.level, sigma=1e-3, start=start
            )
            self.assertTrue(fit.converged)
            self.assertRel(fit.omega_n, self.sensor.omega_n, 1e-8)
            self.assertRel(fit.zeta, self.sensor.zeta, 1e-8)
            self.assertRel(fit.gain, self.sensor.gain, 1e-8)
        self.assertEqual(fit.degrees_of_freedom, len(z) - 3)
        self.assertFalse(fit.sigma_estimated)
        self.assertEqual(fit.kind, "step")
        self.assertEqual(fit.sensor.zeta, fit.zeta)

    def test_step_covariance_matches_independent_jacobian(self) -> None:
        """Covariance equals ``sigma^2 (J'J)^-1`` with a finite-difference ``J``."""
        sigma = 0.01
        fit = calibrate_second_order_step(
            self.times, self.step_data(), level=self.level, sigma=sigma
        )
        jac = self.jacobian("step")
        gram = [[sum(r[i] * r[j] for r in jac) for j in range(3)] for i in range(3)]
        inv = [list(row) for row in cov_inverse(gram)]
        for i in range(3):
            for j in range(3):
                self.assertRel(fit.covariance[i][j], sigma**2 * inv[i][j], 1e-5)
        corr = fit.correlation
        self.assertAlmostEqual(corr[0][0], 1.0, places=12)
        self.assertLess(abs(corr[0][1]), 1.0)

    def test_step_seeded_noise_and_monte_carlo_covariance(self) -> None:
        """Estimates lie within standard errors; covariance matches a Monte Carlo."""
        sigma = 0.01
        z0 = self.step_data()
        rng = random.Random(5)
        truth = (self.sensor.omega_n, self.sensor.zeta, self.sensor.gain)
        first = calibrate_second_order_step(
            self.times,
            [v + rng.gauss(0, sigma) for v in z0],
            level=self.level,
            sigma=sigma,
        )
        est = (first.omega_n, first.zeta, first.gain)
        for e, t, u in zip(est, truth, first.standard_uncertainties, strict=True):
            self.assertLess(abs(e - t), 4.0 * u)
        reps = 100
        fits = []
        for _ in range(reps):
            fit = calibrate_second_order_step(
                self.times,
                [v + rng.gauss(0, sigma) for v in z0],
                level=self.level,
                sigma=sigma,
                start=truth,
            )
            self.assertTrue(fit.converged)
            fits.append((fit.omega_n, fit.zeta, fit.gain))
        for i in range(3):
            col = [f[i] for f in fits]
            mean = sum(col) / reps
            var = sum((v - mean) ** 2 for v in col) / (reps - 1)
            mcse = var * math.sqrt(2.0 / (reps - 1))
            self.assertLess(abs(var - first.covariance[i][i]), 4.0 * mcse)
            self.assertLess(abs(mean - truth[i]), 4.0 * math.sqrt(var / reps))

    def test_step_estimated_sigma_and_full_covariance(self) -> None:
        """Estimated noise level is near the truth; a diagonal covariance works."""
        sigma = 0.01
        rng = random.Random(9)
        z = [v + rng.gauss(0, sigma) for v in self.step_data()]
        est = calibrate_second_order_step(self.times, z, level=self.level)
        self.assertTrue(est.sigma_estimated)
        dof = est.degrees_of_freedom
        self.assertLess(abs(est.sigma / sigma - 1.0), 4.0 * math.sqrt(0.5 / dof))
        m = len(z)
        diag = [[sigma**2 if i == j else 0.0 for j in range(m)] for i in range(m)]
        a = calibrate_second_order_step(self.times, z, level=self.level, sigma=sigma)
        b = calibrate_second_order_step(
            self.times, z, level=self.level, covariance=diag
        )
        self.assertRel(a.omega_n, b.omega_n, 1e-9)
        for i in range(3):
            self.assertRel(a.covariance[i][i], b.covariance[i][i], 1e-8)
        with self.assertRaises(ValueError):
            calibrate_second_order_step(
                self.times, z, sigma=0.1, covariance=diag, level=self.level
            )

    def test_frequency_recovers_and_matches_jacobian(self) -> None:
        """Noise-free gain and phase give the parameters; covariance from ``J``."""
        gains = [abs(self.sensor.frequency_response(f)) for f in FREQS]
        phases = [cmath.phase(self.sensor.frequency_response(f)) for f in FREQS]
        fit = calibrate_second_order_frequency(
            FREQS, gains, phases, sigma_gain=0.01, sigma_phase=0.02
        )
        self.assertTrue(fit.converged)
        self.assertRel(fit.omega_n, self.sensor.omega_n, 1e-9)
        self.assertRel(fit.zeta, self.sensor.zeta, 1e-9)
        self.assertRel(fit.gain, self.sensor.gain, 1e-9)
        jac = self.jacobian("frequency")
        count = len(FREQS)
        scale = [0.01] * count + [0.02] * count
        gram = [
            [
                sum(r[i] * r[j] / s**2 for r, s in zip(jac, scale, strict=True))
                for j in range(3)
            ]
            for i in range(3)
        ]
        inv = cov_inverse(gram)
        for i in range(3):
            for j in range(3):
                self.assertRel(fit.covariance[i][j], inv[i][j], 1e-5)
        self.assertEqual(fit.degrees_of_freedom, 2 * count - 3)
        self.assertEqual(fit.kind, "frequency")

    def test_frequency_seeded_noise_and_phase_wrap(self) -> None:
        """Noisy data lie within standard errors; a ``2 pi`` offset changes nothing."""
        rng = random.Random(14)
        sg, sp = 0.02, 0.01
        gains = [
            abs(self.sensor.frequency_response(f)) + rng.gauss(0, sg) for f in FREQS
        ]
        phases = [
            cmath.phase(self.sensor.frequency_response(f)) + rng.gauss(0, sp)
            for f in FREQS
        ]
        fit = calibrate_second_order_frequency(
            FREQS, gains, phases, sigma_gain=sg, sigma_phase=sp
        )
        truth = (self.sensor.omega_n, self.sensor.zeta, self.sensor.gain)
        for e, t, u in zip(
            (fit.omega_n, fit.zeta, fit.gain),
            truth,
            fit.standard_uncertainties,
            strict=True,
        ):
            self.assertLess(abs(e - t), 4.0 * u)
        wrapped = [p + 2.0 * math.pi * (i % 2) for i, p in enumerate(phases)]
        other = calibrate_second_order_frequency(
            FREQS, gains, wrapped, sigma_gain=sg, sigma_phase=sp
        )
        self.assertRel(other.omega_n, fit.omega_n, 1e-7)
        self.assertRel(other.zeta, fit.zeta, 1e-7)

    def test_calibration_input_validation(self) -> None:
        """Short records, bad starts and bad frequencies are refused."""
        with self.assertRaises(ValueError):
            calibrate_second_order_step([0.1, 0.2, 0.3], [0.1, 0.2, 0.3])
        with self.assertRaises(ValueError):
            calibrate_second_order_step(
                self.times, self.step_data(), start=(-1.0, 0.5, 1.0)
            )
        with self.assertRaises(ValueError):
            calibrate_second_order_frequency(
                [1.0], [1.0], [0.0], sigma_gain=0.1, sigma_phase=0.1
            )


FREQS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0)


def cov_inverse(m: list[list[float]]) -> list[list[float]]:
    """Return the inverse of a small symmetric matrix by Gauss-Jordan elimination.

    Args:
        m: Square matrix.

    Returns:
        ``m^-1``.

    References:
        [EQ-MEAS-SIG-023]. Independent of the library inverse.

    """
    n = len(m)
    a = [list(m[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(a[r][c]))
        a[c], a[piv] = a[piv], a[c]
        d = a[c][c]
        a[c] = [v / d for v in a[c]]
        for r in range(n):
            if r != c:
                f = a[r][c]
                a[r] = [v - f * w for v, w in zip(a[r], a[c], strict=True)]
    return [row[n:] for row in a]


class DeconvolutionTests(StoredValueMixin):
    """Tikhonov deconvolution of known first- and second-order sensors."""

    tau, dt, sigma = 0.5, 0.1, 0.01
    size = 24

    def operator(self) -> list[list[float]]:
        """Return the first-order sensor operator ``y_n = a y_(n-1) + b x_n``.

        References:
            [EQ-MEAS-SIG-025], [EQ-MEAS-SIG-004].

        """
        a = math.exp(-self.dt / self.tau)
        b = 1.0 - a
        return [
            [b * a ** (i - j) if i >= j else 0.0 for j in range(self.size)]
            for i in range(self.size)
        ]

    def truth(self) -> list[float]:
        """Return a boxcar input of height one.

        References:
            [EQ-MEAS-SIG-024]. No mathematical equation is evaluated.

        """
        return [1.0 if 8 <= i < 16 else 0.0 for i in range(self.size)]

    def forward(self, x: list[float]) -> list[float]:
        """Return the noise-free sensor output of ``x``.

        Args:
            x: Input samples.

        Returns:
            ``H x`` from the difference equation.

        References:
            [EQ-MEAS-SIG-025].

        """
        a = math.exp(-self.dt / self.tau)
        y, prev = [], 0.0
        for v in x:
            prev = a * prev + (1.0 - a) * v
            y.append(prev)
        return y

    def test_fx_10_zoh_first_order_unregularized_inverse_is_the_difference_equation(
        self,
    ) -> None:
        """FX-10-ZOH-FIRST-ORDER: lambda = 0 gives ``x_n = (y_n - a y_(n-1)) / b``."""
        out = fixture("FX-10-ZOH-FIRST-ORDER")["outputs"]
        assert isinstance(out, dict)
        a = math.exp(-self.dt / self.tau)
        b = 1.0 - a
        self.assertStored(a, str(out["a"]))
        x = self.truth()
        rng = random.Random(2)
        y = [v + rng.gauss(0, self.sigma) for v in self.forward(x)]
        res = tikhonov_deconvolution(
            self.operator(), y, sigma=self.sigma, regularization=0.0
        )
        for n in range(self.size):
            expected = (y[n] - (a * y[n - 1] if n else 0.0)) / b
            self.assertRel(res.estimate[n], expected, 1e-9)
        for n in range(self.size):
            var = self.sigma**2 * (1.0 + (a * a if n else 0.0)) / b**2
            self.assertRel(res.covariance[n][n], var, 1e-8)
            if n:
                self.assertRel(
                    res.covariance[n][n - 1], -a * self.sigma**2 / b**2, 1e-8
                )
        self.assertEqual(res.method, "fixed")
        self.assertAlmostEqual(res.effective_dof, float(self.size), places=8)
        for bias in res.bias_estimate:
            self.assertLess(abs(bias), 1e-8)
        exact, unc = first_order_exact_inverse(y, self.tau, self.dt, sigma=self.sigma)
        assert unc is not None
        for n in range(self.size):
            self.assertRel(exact[n], (y[n] - (a * y[n - 1] if n else 0.0)) / b, 1e-13)
            self.assertRel(
                unc[n], self.sigma * math.sqrt(1.0 + (a * a if n else 0.0)) / b, 1e-13
            )
        step = self.forward([1.0] * 10)
        self.assertStored(step[9], str(out["z_10"]))

    def test_noise_free_case_and_bias_identity(self) -> None:
        """Noise-free: lambda = 0 is exact; else ``x_hat - x = (R - I) x``."""
        x = self.truth()
        y = self.forward(x)
        exact = tikhonov_deconvolution(
            self.operator(), y, sigma=self.sigma, regularization=0.0
        )
        for e, t in zip(exact.estimate, x, strict=True):
            self.assertLess(abs(e - t), 1e-9)
        res = tikhonov_deconvolution(
            self.operator(), y, sigma=self.sigma, regularization=3.0
        )
        bias = res.bias_at(x)
        for e, t, b in zip(res.estimate, x, bias, strict=True):
            self.assertLess(abs((e - t) - b), 1e-9)
        self.assertGreater(max(abs(b) for b in bias), 1e-3)
        self.assertLess(res.effective_dof, float(self.size))
        self.assertNotIn("normal_equations_inaccurate", res.flags)
        with self.assertRaises(ValueError):
            res.bias_at([0.0])

    def test_fixed_lambda_monte_carlo_covariance_and_bias(self) -> None:
        """Sample covariance and mean agree with ``G S G'`` and ``R x``."""
        x = self.truth()
        y0 = self.forward(x)
        res = tikhonov_deconvolution(
            self.operator(), y0, sigma=self.sigma, regularization=2.0
        )
        gain = res.gain_matrix
        rng = random.Random(31)
        reps = 500
        est = []
        for _ in range(reps):
            y = [v + rng.gauss(0, self.sigma) for v in y0]
            est.append(
                [sum(g * v for g, v in zip(row, y, strict=True)) for row in gain]
            )
        rx = [sum(r * v for r, v in zip(row, x, strict=True)) for row in res.resolution]
        for i in (3, 10, 12, 20):
            col = [e[i] for e in est]
            mean = sum(col) / reps
            var = sum((v - mean) ** 2 for v in col) / (reps - 1)
            self.assertLess(
                abs(var - res.covariance[i][i]),
                4.0 * res.covariance[i][i] * math.sqrt(2.0 / (reps - 1)),
            )
            self.assertLess(abs(mean - rx[i]), 4.0 * math.sqrt(var / reps))

    def test_discrepancy_principle_hits_the_target_and_beats_the_inverse(self) -> None:
        """The residual equals ``sqrt(m)`` whitened; noise amplification drops."""
        x = self.truth()
        rng = random.Random(2)
        y = [v + rng.gauss(0, self.sigma) for v in self.forward(x)]
        res = tikhonov_deconvolution(self.operator(), y, sigma=self.sigma)
        target = math.sqrt(self.size)
        self.assertEqual(res.method, "discrepancy_principle")
        assert res.discrepancy_target is not None
        self.assertRel(res.discrepancy_target, target, 1e-12)
        self.assertRel(res.residual_norm, target, 1e-6)
        self.assertGreater(res.regularization, 0.0)
        naive = tikhonov_deconvolution(
            self.operator(), y, sigma=self.sigma, regularization=0.0
        )
        self.assertLess(
            max(res.standard_uncertainties), max(naive.standard_uncertainties)
        )
        # Variance falls and a bias appears: the trade is reported, not hidden.
        var = sum(res.covariance[i][i] for i in range(self.size))
        var_naive = sum(naive.covariance[i][i] for i in range(self.size))
        self.assertLess(var, var_naive)
        self.assertGreater(sum(v * v for v in res.bias_at(x)), 0.0)
        self.assertEqual(res.flags, ())
        tight = tikhonov_deconvolution(
            self.operator(), y, sigma=self.sigma, safety_factor=1.5
        )
        self.assertGreater(tight.regularization, res.regularization)

    def test_generalized_cross_validation_and_difference_penalty(self) -> None:
        """GCV and a first-difference penalty return consistent, bounded estimates."""
        x = self.truth()
        rng = random.Random(8)
        y = [v + rng.gauss(0, self.sigma) for v in self.forward(x)]
        gcv = tikhonov_deconvolution(
            self.operator(), y, sigma=self.sigma, method="generalized_cross_validation"
        )
        self.assertEqual(gcv.method, "generalized_cross_validation")
        self.assertGreater(gcv.regularization, 0.0)
        smooth = tikhonov_deconvolution(
            self.operator(),
            y,
            sigma=self.sigma,
            penalty="first_difference",
            points=20,
        )
        self.assertEqual(smooth.penalty, "first_difference")
        self.assertRel(smooth.residual_norm, math.sqrt(self.size), 1e-6)
        for e in smooth.estimate:
            self.assertLess(abs(e - 0.5), 1.5)
        pen = deconvolution_penalty("second_difference", 5)
        assert pen is not None
        self.assertEqual(pen[0], (1.0, -2.0, 1.0, 0.0, 0.0))
        self.assertIsNone(deconvolution_penalty("identity", 5))
        with self.assertRaises(ValueError):
            deconvolution_penalty("third", 5)

    def test_full_covariance_whitening(self) -> None:
        """A scaled-identity covariance reproduces the ``sigma`` result."""
        x = self.truth()
        y = self.forward(x)
        m = self.size
        cov = [[self.sigma**2 if i == j else 0.0 for j in range(m)] for i in range(m)]
        a = tikhonov_deconvolution(
            self.operator(), y, sigma=self.sigma, regularization=1.5
        )
        b = tikhonov_deconvolution(
            self.operator(), y, covariance=cov, regularization=1.5
        )
        for i in range(m):
            self.assertLess(abs(a.estimate[i] - b.estimate[i]), 1e-9)
            self.assertRel(a.covariance[i][i], b.covariance[i][i], 1e-9)

    def test_second_order_sensor_deconvolution(self) -> None:
        """An underdamped sensor: noise-free exact inverse, regularized with noise."""
        sensor = SecondOrderSensor(2.0 * math.pi * 3.0, 0.4, 1.0)
        n, dt = 30, 0.02
        zoh = sensor.zoh(dt)
        impulse = zoh.run([1.0] + [0.0] * (n - 1))[1:]
        op = convolution_matrix(impulse, n)
        x = [math.exp(-0.5 * ((i - 12) / 3.0) ** 2) for i in range(n)]
        y = [sum(op[i][j] * x[j] for j in range(n)) for i in range(n)]
        direct = zoh.run(x)[1:]
        for a, b in zip(y, direct, strict=True):
            self.assertRel(a, b, 1e-9) if abs(b) > 1e-6 else None
        exact = tikhonov_deconvolution(op, y, sigma=1e-3, regularization=0.0)
        for e, t in zip(exact.estimate, x, strict=True):
            self.assertLess(abs(e - t), 1e-7)
        rng = random.Random(6)
        yn = [v + rng.gauss(0, 1e-3) for v in y]
        reg = tikhonov_deconvolution(op, yn, sigma=1e-3)
        naive = tikhonov_deconvolution(op, yn, sigma=1e-3, regularization=0.0)
        self.assertEqual(reg.method, "discrepancy_principle")
        self.assertLess(
            max(reg.standard_uncertainties), max(naive.standard_uncertainties)
        )
        self.assertLess(
            sum((e - t) ** 2 for e, t in zip(reg.estimate, x, strict=True)),
            sum((e - t) ** 2 for e, t in zip(naive.estimate, x, strict=True)),
        )
        self.assertEqual(filter_matrix((1.0,), (1.0,), 3), convolution_matrix([1.0], 3))

    def test_pure_noise_has_no_discrepancy_solution(self) -> None:
        """Data indistinguishable from noise: the discrepancy principle refuses."""
        tiny = [1e-4 * math.sin(i) for i in range(self.size)]
        with self.assertRaises(ValueError):
            tikhonov_deconvolution(self.operator(), tiny, sigma=self.sigma)

    def test_deconvolution_input_validation(self) -> None:
        """Noise specification, shapes, options and the memory guard are checked."""
        op, y = self.operator(), self.forward(self.truth())
        with self.assertRaises(ValueError):
            tikhonov_deconvolution(op, y)
        with self.assertRaises(ValueError):
            tikhonov_deconvolution(op, y, sigma=0.1, covariance=[[1.0]])
        with self.assertRaises(ValueError):
            tikhonov_deconvolution(op, y[:-1], sigma=0.1)
        with self.assertRaises(ValueError):
            tikhonov_deconvolution(op, y, sigma=0.1, method="l_curve")
        with self.assertRaises(ValueError):
            tikhonov_deconvolution(op, y, sigma=0.1, regularization=-1.0)
        with self.assertRaises(ValueError):
            tikhonov_deconvolution(op, y, sigma=0.1, max_samples=5)


if __name__ == "__main__":
    unittest.main()
