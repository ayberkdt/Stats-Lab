"""Tests for the least-squares design of an FIR deconvolution filter.

No roadmap fixture prints a number for this design, so every expected value is
one of: an analytic identity (the inverse of an all-pole sensor is the FIR
filter of its denominator), an exact rational solve of the normal equations
written here from the real stacked form, the weighted residual evaluated
directly, central differences of the redesign, the time-domain filtering of
exact steady-state sinusoids against the frequency-domain gain, or a seeded
simulation within Monte Carlo standard errors. Nothing here claims a rate or a
coverage beyond what an assertion states. The design is derived in the module
and is not attributed to any publication.
"""

from __future__ import annotations

import cmath
import math
import random
import unittest
from collections.abc import Callable, Sequence
from dataclasses import replace
from fractions import Fraction

from uncertis.measurement import (
    SecondOrderSensor,
    SensorResponse,
    aligned_reference,
    butterworth_lowpass,
    design_deconvolution_filter,
    filter_coefficient_uncertainty,
    frequency_grid,
    input_error_budget,
    rational_sensor_response,
    second_order_sensor_response,
)
from uncertis.numerics.linalg import cholesky


def rational_response(
    b: Sequence[float], a: Sequence[float], grid: Sequence[float]
) -> list[complex]:
    """Return ``B / A`` on the grid by plain polynomial evaluation.

    Written here independently of the module under test.

    Args:
        b: Numerator coefficients.
        a: Monic denominator coefficients.
        grid: Frequencies in radians per sample.

    Returns:
        The response values.

    References:
        [EQ-MEAS-SIG-161]. No mathematical equation is evaluated.

    """
    out: list[complex] = []
    for w in grid:
        z = cmath.exp(-1j * w)
        num = sum(c * z**m for m, c in enumerate(b))
        den = sum(c * z**m for m, c in enumerate(a))
        out.append(num / den)
    return out


def exact_solve(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Solve a small linear system exactly by Gaussian elimination.

    Args:
        matrix: Square matrix of fractions.
        rhs: Right-hand side.

    Returns:
        The exact solution of the system with the given entries.

    References:
        [EQ-MEAS-SIG-160]. No mathematical equation is evaluated.

    """
    n = len(rhs)
    aug = [[*row, rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col] / aug[col][col]
                aug[r] = [x - factor * y for x, y in zip(aug[r], aug[col], strict=True)]
    return [aug[i][n] / aug[i][i] for i in range(n)]


def direct_residual(
    taps: Sequence[float],
    grid: Sequence[float],
    weights: Sequence[float],
    target: Sequence[complex],
) -> float:
    """Return ``sum q |G - D|^2`` from the taps by direct evaluation.

    Args:
        taps: Filter taps.
        grid: Frequencies.
        weights: Weights.
        target: Target values.

    Returns:
        The weighted squared distance.

    References:
        [EQ-MEAS-SIG-160]. No mathematical equation is evaluated.

    """
    total = 0.0
    for w, q, d in zip(grid, weights, target, strict=True):
        g = sum(c * cmath.exp(-1j * w * k) for k, c in enumerate(taps))
        total += q * abs(g - d) ** 2
    return total


class TestExactInverse(unittest.TestCase):
    """The design recovers an inverse that is itself an FIR filter."""

    def test_all_pole_sensor_inverse_is_its_denominator(self) -> None:
        """Order 6 recovers ``(1, -0.6, 0.25)`` at delay 0 to 1e-12.

        A design that mis-signs the phase or the delay would return a
        different tap vector or a positive residual.
        """
        grid = frequency_grid(64)
        a = (1.0, -0.6, 0.25)
        h = rational_response((1.0,), a, grid)
        design = design_deconvolution_filter(grid, h, 6, 0)
        expected = (*a, 0.0, 0.0, 0.0, 0.0)
        for got, want in zip(design.coefficients, expected, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)
        self.assertLess(design.weighted_residual, 1e-24)

    def test_delay_shifts_the_taps(self) -> None:
        """A delay of 3 shifts the exact inverse by three taps.

        The target is ``e^{-3jw} A``; its exact FIR representation has the
        taps of ``A`` starting at index 3 (the 1e-12 bound would catch an
        off-by-one shift).
        """
        grid = frequency_grid(64)
        a = (1.0, -0.6, 0.25)
        h = rational_response((1.0,), a, grid)
        design = design_deconvolution_filter(grid, h, 8, 3)
        expected = (0.0, 0.0, 0.0, *a, 0.0, 0.0, 0.0)
        for got, want in zip(design.coefficients, expected, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)

    def test_module_response_equals_sampled_response(self) -> None:
        """The coefficient route and the sampled-response route agree.

        ``rational_sensor_response`` and the test's own polynomial evaluation
        give the same ``H`` to 1e-14, so the designs coincide.
        """
        grid = frequency_grid(40)
        b, a = (0.8, 0.3), (1.0, -0.5, 0.2)
        sensor = rational_sensor_response(b, a, grid)
        own = rational_response(b, a, grid)
        for x, y in zip(sensor.response, own, strict=True):
            self.assertLess(abs(x - y), 1e-14)
        first = design_deconvolution_filter(grid, sensor.response, 8, 2)
        second = design_deconvolution_filter(grid, own, 8, 2)
        for x, y in zip(first.coefficients, second.coefficients, strict=True):
            self.assertAlmostEqual(x, y, delta=1e-13)

    def test_too_short_filter_leaves_a_residual(self) -> None:
        """Order 1 cannot hold a three-tap inverse and the residual is positive.

        The relative residual is above 1e-3, so a design that ignored the
        order limit (returning the exact inverse) would fail.
        """
        grid = frequency_grid(64)
        h = rational_response((1.0,), (1.0, -0.6, 0.25), grid)
        design = design_deconvolution_filter(grid, h, 1, 0)
        self.assertGreater(design.relative_residual, 1e-3)
        self.assertLess(design.relative_residual, 1.0)


class TestNormalEquations(unittest.TestCase):
    """The taps solve the weighted least-squares problem."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build a design with weights, a fractional delay and a low-pass."""
        rng = random.Random(7)
        cls.grid = tuple(sorted(rng.uniform(0.02, 3.1) for _ in range(30)))
        cls.weights = tuple(rng.uniform(0.5, 2.0) for _ in range(30))
        cls.b = (0.9, 0.4, -0.1)
        cls.a = (1.0, -0.7, 0.3)
        cls.h = rational_response(cls.b, cls.a, cls.grid)
        cls.lowpass = butterworth_lowpass(cls.grid, 1.5, 3)
        cls.order = 7
        cls.delay = 2.5
        cls.design = design_deconvolution_filter(
            cls.grid,
            cls.h,
            cls.order,
            cls.delay,
            weights=cls.weights,
            lowpass=cls.lowpass,
        )

    def test_taps_equal_exact_rational_normal_equations(self) -> None:
        """Taps equal an exact solve of the real stacked normal equations.

        The matrix is built from ``cos cos + sin sin`` and the right-hand
        side from ``cos Re D - sin Im D`` on the stacked real and imaginary
        rows, a different expression from the module's ``cos(w (k - l))``.
        A wrong weight, sign or delay changes the taps far above 1e-12.
        """
        cls = type(self)
        target = [
            lp * cmath.exp(-1j * w * cls.delay) / h
            for w, h, lp in zip(cls.grid, cls.h, cls.lowpass, strict=True)
        ]
        taps = cls.order + 1
        mat = [[Fraction(0)] * taps for _ in range(taps)]
        rhs = [Fraction(0)] * taps
        for w, q, d in zip(cls.grid, cls.weights, target, strict=True):
            c = [Fraction(math.cos(w * k)) for k in range(taps)]
            s = [Fraction(math.sin(w * k)) for k in range(taps)]
            for k in range(taps):
                rhs[k] += Fraction(q) * (
                    c[k] * Fraction(d.real) - s[k] * Fraction(d.imag)
                )
                for m in range(taps):
                    mat[k][m] += Fraction(q) * (c[k] * c[m] + s[k] * s[m])
        exact = exact_solve(mat, rhs)
        for got, want in zip(cls.design.coefficients, exact, strict=True):
            self.assertAlmostEqual(got, float(want), delta=1e-12)

    def test_normal_equation_minimum_equals_direct_residual(self) -> None:
        """``sum q |D|^2 - r' g`` equals ``sum q |G - D|^2`` evaluated directly.

        The two come from different formulas (a quadratic form against a sum
        of complex moduli); a wrong ``r`` or ``M`` separates them.
        """
        design = type(self).design
        direct = direct_residual(
            design.coefficients, design.frequencies, design.weights, design.target
        )
        self.assertGreater(direct, 1e-6)
        self.assertLess(abs(design.weighted_residual - direct), 1e-14 * direct)
        scale = design.target_energy
        self.assertLess(abs(design.normal_equation_minimum - direct), 1e-12 * scale)

    def test_achieved_response_is_the_transform_of_the_taps(self) -> None:
        """The stored response is ``sum g_k e^{-jwk}`` on the grid at 1e-15."""
        design = type(self).design
        for w, got in zip(design.frequencies, design.response, strict=True):
            want = sum(
                g * cmath.exp(-1j * w * k) for k, g in enumerate(design.coefficients)
            )
            self.assertLess(abs(got - want), 1e-15)

    def test_residual_is_a_minimum_with_quadratic_growth(self) -> None:
        """Moving one tap by ``e`` raises the residual by ``e^2 M_kk``.

        The linear term vanishes at the solution, so the increase equals
        ``e^2 sum q`` for every tap and either sign (relative 1e-5); a
        non-optimal solution would show a linear term.
        """
        design = type(self).design
        base = direct_residual(
            design.coefficients, design.frequencies, design.weights, design.target
        )
        eps = 1e-3
        for k in range(len(design.coefficients)):
            for sign in (1.0, -1.0):
                taps = list(design.coefficients)
                taps[k] += sign * eps
                moved = direct_residual(
                    taps, design.frequencies, design.weights, design.target
                )
                want = eps * eps * design.normal_matrix[k][k]
                self.assertLess(abs((moved - base) - want), 1e-5 * want)


class SecondOrderChain:
    """A sampled second-order sensor with its design, shared by tests."""

    rate = 1000.0

    def __init__(self) -> None:
        """Design the filter for the mass-spring-damper of the tests."""
        self.sensor = SecondOrderSensor(2 * math.pi * 100.0, 0.25, 1.5)
        self.grid = frequency_grid(100)
        self.response = second_order_sensor_response(self.sensor, self.grid, self.rate)
        self.lowpass = butterworth_lowpass(
            self.grid, 2 * math.pi * 130.0 / self.rate, 4
        )
        self.design = design_deconvolution_filter(
            self.grid, self.response.response, 24, 12, lowpass=self.lowpass
        )

    def record(
        self,
        hz: Sequence[float],
        amps: Sequence[float],
        phases: Sequence[float],
        n: int,
    ) -> tuple[list[float], list[float]]:
        """Return the input and the exact steady-state sensor output.

        Args:
            hz: Frequencies in hertz.
            amps: Amplitudes.
            phases: Phases in radians.
            n: Number of samples.

        Returns:
            ``(x, y)`` with ``y`` the response of the sensor to sinusoids that
            started at minus infinity, from the sensor's analytic response.

        References:
            [EQ-MEAS-SIG-015]. No mathematical equation is evaluated.

        """
        x = []
        y = []
        for t in range(n):
            xs = ys = 0.0
            for f, a, p in zip(hz, amps, phases, strict=True):
                arg = 2 * math.pi * f * t / self.rate + p
                h = self.sensor.frequency_response(f)
                xs += a * math.sin(arg)
                ys += a * abs(h) * math.sin(arg + cmath.phase(h))
            x.append(xs)
            y.append(ys)
        return x, y


def diagonal(n: int, variance: float) -> list[list[float]]:
    """Return ``variance`` times the identity of size ``n``.

    Args:
        n: Size.
        variance: Diagonal value.

    Returns:
        The matrix as nested lists.

    References:
        [EQ-MEAS-SIG-162]. No mathematical equation is evaluated.

    """
    return [[variance if i == j else 0.0 for j in range(n)] for i in range(n)]


class TestSecondOrderInputEstimate(unittest.TestCase):
    """Estimated input of a known signal through a second-order sensor."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build the chain, an in-band and an out-of-band record."""
        cls.chain = SecondOrderChain()
        cls.n = 100
        cls.sigma = 0.01
        cls.inband = ((15.0, 45.0, 90.0), (1.0, 0.5, 0.3), (0.1, 0.7, 1.3))
        cls.wide = (
            (15.0, 45.0, 90.0, 200.0),
            (1.0, 0.5, 0.3, 0.4),
            (0.1, 0.7, 1.3, 2.0),
        )

    def budget(self, spec: tuple[Sequence[float], ...]):  # type: ignore[no-untyped-def]
        """Return the budget of a sinusoid record with the white noise level."""
        chain = type(self).chain
        x, y = chain.record(spec[0], spec[1], spec[2], type(self).n)
        ref = aligned_reference(chain.design, x)
        cov = diagonal(type(self).n, type(self).sigma ** 2)
        return input_error_budget(chain.design, y, ref, cov), x, y, ref

    def predicted_bias(self, spec: tuple[Sequence[float], ...], index: int) -> float:
        """Return the frequency-domain bias at output ``index`` of the record.

        ``Im[a e^{j(wn + p)} (G H - e^{-jwd})]`` summed over the sinusoids,
        with ``G`` the transform of the taps at ``w`` computed here from the
        taps.
        """
        chain = type(self).chain
        n = chain.design.order + index
        total = 0.0
        for f, a, p in zip(spec[0], spec[1], spec[2], strict=True):
            w = 2 * math.pi * f / chain.rate
            g = sum(
                c * cmath.exp(-1j * w * k)
                for k, c in enumerate(chain.design.coefficients)
            )
            h = chain.sensor.frequency_response(f)
            err = g * h - cmath.exp(-1j * w * chain.design.delay)
            total += (a * cmath.exp(1j * (w * n + p)) * err).imag
        return total

    def test_bias_equals_frequency_domain_gain_error(self) -> None:
        """Time-domain bias equals ``Im[a e^{j(wn+p)} (G H - e^{-jwd})]``.

        The left side filters exact steady-state samples and subtracts the
        delayed truth, the right side uses only the transfer functions; they
        agree to 1e-12 at every valid output of both records, which would not
        hold for a wrong alignment of the reference or a wrong delay.
        """
        for spec in (type(self).inband, type(self).wide):
            result = self.budget(spec)[0]
            for index in range(len(result.bias)):
                self.assertAlmostEqual(
                    result.bias[index], self.predicted_bias(spec, index), delta=1e-12
                )

    def test_in_band_bias_is_the_passband_droop(self) -> None:
        """The in-band rms bias is the Butterworth droop of the 90 Hz component.

        The 90 Hz sinusoid of amplitude 0.3 is attenuated by
        ``L = 1 / sqrt(1 + (90 / 130)^8)``, so its error has rms
        ``0.3 (1 - L) / sqrt 2 = 0.005385``; the measured rms bias of the
        record (0.0053848) agrees within 0.5 %, and the relative residual of
        the fit is 3.6e-5, so the fit contributes nothing visible.
        """
        chain = type(self).chain
        loss = 1.0 - 1.0 / math.sqrt(1.0 + (90.0 / 130.0) ** 8)
        predicted = 0.3 * loss / math.sqrt(2.0)
        got = self.budget(type(self).inband)[0].rms_bias
        self.assertLess(abs(got / predicted - 1.0), 5e-3)
        self.assertLess(chain.design.relative_residual, 1e-4)

    def test_noise_variance_is_sigma_squared_times_noise_gain(self) -> None:
        """White noise gives ``sigma^2 sum g^2`` at every valid output (1e-12)."""
        chain = type(self).chain
        result = self.budget(type(self).inband)[0]
        want = type(self).sigma ** 2 * chain.design.noise_gain
        for v in result.noise_variance:
            self.assertLess(abs(v - want), 1e-12 * want)

    def test_budget_parts_add_up(self) -> None:
        """``rms_error^2`` equals the sum of the four squared parts (1e-12)."""
        chain = type(self).chain
        x, y = chain.record(*type(self).inband, type(self).n)
        cov_taps = [
            [1e-6 if i == j else 0.0 for j in range(len(chain.design.coefficients))]
            for i in range(len(chain.design.coefficients))
        ]
        result = input_error_budget(
            chain.design,
            y,
            aligned_reference(chain.design, x),
            diagonal(type(self).n, type(self).sigma ** 2),
            coefficient_covariance=cov_taps,
        )
        total = (
            result.rms_bias**2
            + result.rms_noise**2
            + result.rms_coefficient**2
            + result.rms_cross**2
        )
        self.assertLess(abs(result.rms_error**2 - total), 1e-12 * total)
        self.assertGreater(result.rms_coefficient, 0.0)
        # white noise: the product term is sigma^2 trace(S_g) at every output
        want = type(self).sigma ** 2 * 1e-6 * len(chain.design.coefficients)
        for v in result.cross_variance:
            self.assertLess(abs(v - want), 1e-12 * want)

    def test_cross_variance_equals_the_explicit_double_sum(self) -> None:
        """The tap-by-noise term equals ``sum_kl Sg_kl Sy_(n-k,n-l)`` (1e-12).

        With a non-white banded noise covariance and a full tap covariance the
        term differs from ``sigma^2 trace``; a transposed or shifted window
        would miss the explicit sum written here with its own loops.
        """
        chain = type(self).chain
        n = 40
        order = chain.design.order
        rng = random.Random(5)
        sy = [
            [(0.5 ** abs(i - j)) * 1e-4 if abs(i - j) < 4 else 0.0 for j in range(n)]
            for i in range(n)
        ]
        a = [[rng.gauss(0.0, 1e-2) for _ in range(order + 1)] for _ in range(4)]
        sg = [
            [sum(a[r][i] * a[r][j] for r in range(4)) for j in range(order + 1)]
            for i in range(order + 1)
        ]
        y = [math.sin(0.3 * i) for i in range(n)]
        out = input_error_budget(
            chain.design, y, [0.0] * (n - order), sy, coefficient_covariance=sg
        )
        for m, got in enumerate(out.cross_variance):
            t = order + m
            want = math.fsum(
                sg[k][j] * sy[t - k][t - j]
                for k in range(order + 1)
                for j in range(order + 1)
            )
            self.assertLess(abs(got - want), 1e-12 * abs(want))
        self.assertGreater(max(out.cross_variance), 0.0)

    def test_bias_and_noise_split_for_the_two_records(self) -> None:
        """In band the bias is below the noise-limited scale, out of band above.

        The in-band record (sinusoids at 15, 45 and 90 Hz, below the 130 Hz
        cutoff) has an rms bias under 2 times the rms noise; adding a 200 Hz
        sinusoid, which the low-pass removes, makes the rms bias more than 20
        times the rms noise. Both numbers are measured values of this design
        (rms bias 0.00538 and 0.2348, rms noise 0.003343).
        """
        inband = self.budget(type(self).inband)[0]
        wide = self.budget(type(self).wide)[0]
        self.assertLess(inband.rms_bias, 2.0 * inband.rms_noise)
        self.assertGreater(wide.rms_bias, 20.0 * wide.rms_noise)
        self.assertAlmostEqual(inband.rms_noise, wide.rms_noise, delta=1e-15)

    def test_seeded_noise_reproduces_the_budget(self) -> None:
        """Simulated mean squared error matches the budget within 4 MCSE.

        500 seeded noise records are filtered; the per-record mean of
        ``(estimate - reference)^2`` has mean within 4 Monte Carlo standard
        errors of ``rms_error^2`` (bias plus noise part). Measured
        z = -0.9 (500 records); a noise variance 1.5 times too large would give
        z = -24 and miss the window.
        """
        chain = type(self).chain
        n, sigma = type(self).n, type(self).sigma
        x, y = chain.record(*type(self).inband, n)
        ref = aligned_reference(chain.design, x)
        budget = input_error_budget(chain.design, y, ref, diagonal(n, sigma**2))
        rng = random.Random(2026)
        taps = chain.design.coefficients
        order = chain.design.order
        means = []
        for _ in range(500):
            noisy = [v + rng.gauss(0.0, sigma) for v in y]
            total = 0.0
            for m, r in enumerate(ref):
                est = math.fsum(
                    taps[k] * noisy[order + m - k] for k in range(order + 1)
                )
                total += (est - r) ** 2
            means.append(total / len(ref))
        mean = math.fsum(means) / len(means)
        var = math.fsum((v - mean) ** 2 for v in means) / (len(means) - 1)
        mcse = math.sqrt(var / len(means))
        self.assertLess(abs(mean - budget.rms_error**2), 4.0 * mcse)
        self.assertGreater(budget.rms_noise**2, 0.2 * budget.rms_error**2)


class TestCoefficientUncertainty(unittest.TestCase):
    """First-order propagation of the sensor parameters to the taps."""

    @staticmethod
    def central_jacobian(
        build: Callable[[Sequence[float]], Sequence[float]],
        theta: Sequence[float],
        step: float,
    ) -> list[list[float]]:
        """Return central-difference derivatives of ``build`` per parameter.

        Args:
            build: Map from parameters to taps.
            theta: Parameter point.
            step: Relative step.

        Returns:
            Rows per tap, columns per parameter.

        References:
            [EQ-MEAS-SIG-161]. No mathematical equation is evaluated.

        """
        cols = []
        for j, t in enumerate(theta):
            h = step * max(abs(t), 1.0)
            up = list(theta)
            dn = list(theta)
            up[j] += h
            dn[j] -= h
            a, b = build(up), build(dn)
            cols.append([(x - y) / (2 * h) for x, y in zip(a, b, strict=True)])
        return [[cols[j][k] for j in range(len(theta))] for k in range(len(cols[0]))]

    def test_log_derivatives_equal_central_differences(self) -> None:
        """``dlnH/dtheta`` equals central differences of ``ln H`` at 1e-7.

        Checked for a rational sensor (four parameters) and for the
        second-order sensor (three), each on five frequencies; a sign or a
        factor error in any formula would exceed the bound.
        """
        grid = frequency_grid(5)
        b, a = (0.8, 0.3), (1.0, -0.5, 0.2)
        sensor = rational_sensor_response(b, a, grid)
        theta = (*b, *a[1:])

        def rational_log(p: Sequence[float], i: int) -> complex:
            h = rational_response((p[0], p[1]), (1.0, p[2], p[3]), grid)[i]
            return cmath.log(h)

        for i in range(5):
            for j in range(4):
                step = 1e-6
                up, dn = list(theta), list(theta)
                up[j] += step
                dn[j] -= step
                fd = (rational_log(up, i) - rational_log(dn, i)) / (2 * step)
                self.assertLess(abs(fd - sensor.log_derivatives[i][j]), 1e-7)
        rate = 1000.0
        theta2 = (2 * math.pi * 100.0, 0.25, 1.5)
        sec = second_order_sensor_response(SecondOrderSensor(*theta2), grid, rate)

        def second_log(p: Sequence[float], i: int) -> complex:
            f = grid[i] * rate / (2 * math.pi)
            return cmath.log(SecondOrderSensor(*p).frequency_response(f))

        for i in range(5):
            for j in range(3):
                step = 1e-6 * max(abs(theta2[j]), 1.0)
                up, dn = list(theta2), list(theta2)
                up[j] += step
                dn[j] -= step
                fd = (second_log(up, i) - second_log(dn, i)) / (2 * step)
                self.assertLess(
                    abs(fd - sec.log_derivatives[i][j]), 1e-7 * max(1.0, abs(fd))
                )

    def test_rational_jacobian_equals_central_differences_of_the_redesign(
        self,
    ) -> None:
        """``dg/dtheta`` equals central differences of the redesign (1e-6).

        Relative to the largest entry of the Jacobian, for the four parameters
        ``(b0, b1, a1, a2)`` with a low-pass and a delay.
        """
        grid = frequency_grid(60)
        lp = butterworth_lowpass(grid, 1.2, 4)
        theta = (0.8, 0.3, -0.5, 0.2)

        def taps(p: Sequence[float]) -> Sequence[float]:
            h = rational_response((p[0], p[1]), (1.0, p[2], p[3]), grid)
            return design_deconvolution_filter(grid, h, 10, 4, lowpass=lp).coefficients

        sensor = rational_sensor_response((0.8, 0.3), (1.0, -0.5, 0.2), grid)
        design = design_deconvolution_filter(grid, sensor.response, 10, 4, lowpass=lp)
        cov = [[1e-6 if i == j else 0.0 for j in range(4)] for i in range(4)]
        unc = filter_coefficient_uncertainty(design, sensor, cov)
        fd = self.central_jacobian(taps, theta, 1e-6)
        scale = max(abs(v) for row in fd for v in row)
        for row_a, row_f in zip(unc.jacobian, fd, strict=True):
            for x, y in zip(row_a, row_f, strict=True):
                self.assertLess(abs(x - y), 1e-6 * scale)

    def test_second_order_jacobian_equals_central_differences_of_the_redesign(
        self,
    ) -> None:
        """``dg/dtheta`` of a second-order sensor equals the redesign differences.

        Parameters ``(omega_n, zeta, gain)``, 60 midpoints, order 10, delay 4,
        a Butterworth low-pass, relative step 1e-6, agreement within 1e-6 of the
        largest entry. A sign error inside one block of parameters changes a
        column by its full size and would fail this bound.
        """
        rate = 1000.0
        grid = frequency_grid(60)
        lp = butterworth_lowpass(grid, 2 * math.pi * 130.0 / rate, 4)
        theta = (2 * math.pi * 100.0, 0.25, 1.5)

        def taps(p: Sequence[float]) -> Sequence[float]:
            r = second_order_sensor_response(SecondOrderSensor(*p), grid, rate)
            return design_deconvolution_filter(
                grid, r.response, 10, 4, lowpass=lp
            ).coefficients

        sensor = second_order_sensor_response(SecondOrderSensor(*theta), grid, rate)
        design = design_deconvolution_filter(grid, sensor.response, 10, 4, lowpass=lp)
        cov = [[1e-6 if i == j else 0.0 for j in range(3)] for i in range(3)]
        unc = filter_coefficient_uncertainty(design, sensor, cov)
        fd = self.central_jacobian(taps, theta, 1e-6)
        scale = max(abs(v) for row in fd for v in row)
        for row_a, row_f in zip(unc.jacobian, fd, strict=True):
            for x, y in zip(row_a, row_f, strict=True):
                self.assertLess(abs(x - y), 1e-6 * scale)

    def monte_carlo(
        self,
        theta: Sequence[float],
        cov: list[list[float]],
        build: Callable[[Sequence[float]], Sequence[float]],
        draws: int,
        seed: int,
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Return the sample covariance of the taps and its Monte Carlo error.

        Args:
            theta: Parameter mean.
            cov: Parameter covariance.
            build: Map from parameters to taps.
            draws: Number of redesigns.
            seed: Seed.

        Returns:
            ``(sample covariance, standard error of each entry)``, the latter
            from ``sqrt((v_i v_j + c_ij^2) / (n - 1))``.

        References:
            [EQ-MEAS-SIG-161]. No mathematical equation is evaluated.

        """
        rng = random.Random(seed)
        lower = cholesky(tuple(tuple(r) for r in cov))
        p = len(theta)
        samples = []
        for _ in range(draws):
            z = [rng.gauss(0.0, 1.0) for _ in range(p)]
            point = [
                theta[i] + math.fsum(lower[i][j] * z[j] for j in range(p))
                for i in range(p)
            ]
            samples.append(list(build(point)))
        size = len(samples[0])
        means = [math.fsum(s[k] for s in samples) / draws for k in range(size)]
        sample_cov = [
            [
                math.fsum((s[i] - means[i]) * (s[j] - means[j]) for s in samples)
                / (draws - 1)
                for j in range(size)
            ]
            for i in range(size)
        ]
        err = [
            [
                math.sqrt(
                    (sample_cov[i][i] * sample_cov[j][j] + sample_cov[i][j] ** 2)
                    / (draws - 1)
                )
                for j in range(size)
            ]
            for i in range(size)
        ]
        return sample_cov, err

    def test_rational_covariance_matches_seeded_redesigns(self) -> None:
        """The linearized tap covariance equals a seeded Monte Carlo of redesigns.

        700 draws of ``(b0, b1, a1, a2)`` with 1e-3 standard deviations and
        a correlation of 0.6 between ``a1`` and ``a2`` and between ``b0`` and
        ``b1`` are redesigned; every one of the 121 entries of the 11 by 11
        sample covariance is within 4 Monte Carlo standard errors of the
        linearized one. The same window rejects a covariance computed without
        the denominator parameters (checked below).
        """
        grid = frequency_grid(60)
        lp = butterworth_lowpass(grid, 1.2, 4)
        theta = (0.8, 0.3, -0.5, 0.2)
        sd = 1e-3
        cov = [
            [sd**2, 0.6 * sd**2, 0.0, 0.0],
            [0.6 * sd**2, sd**2, 0.0, 0.0],
            [0.0, 0.0, sd**2, 0.6 * sd**2],
            [0.0, 0.0, 0.6 * sd**2, sd**2],
        ]

        def taps(p: Sequence[float]) -> Sequence[float]:
            h = rational_response((p[0], p[1]), (1.0, p[2], p[3]), grid)
            return design_deconvolution_filter(grid, h, 10, 4, lowpass=lp).coefficients

        sensor = rational_sensor_response((0.8, 0.3), (1.0, -0.5, 0.2), grid)
        design = design_deconvolution_filter(grid, sensor.response, 10, 4, lowpass=lp)
        unc = filter_coefficient_uncertainty(design, sensor, cov)
        sample, err = self.monte_carlo(theta, cov, taps, 700, 31)
        size = len(sample)
        for i in range(size):
            for j in range(size):
                self.assertLess(
                    abs(sample[i][j] - unc.covariance[i][j]), 4.0 * err[i][j]
                )
        # power: the numerator-only covariance is outside the same window
        partial = filter_coefficient_uncertainty(
            design,
            replace(
                sensor,
                log_derivatives=tuple(
                    row[:2] + (0j, 0j) for row in sensor.log_derivatives
                ),
            ),
            cov,
        )
        misses = sum(
            abs(sample[i][i] - partial.covariance[i][i]) > 4.0 * err[i][i]
            for i in range(size)
        )
        self.assertGreaterEqual(misses, 6)

    def test_second_order_covariance_matches_seeded_redesigns(self) -> None:
        """The same check for ``(omega_n, zeta, gain)`` of a second-order sensor.

        300 draws with relative standard deviations 0.2 %, 0.5 % and 0.3 %
        (uncorrelated) on a 21-tap design; each of the 441 entries is within
        4 Monte Carlo standard errors of the linearized covariance.
        """
        rate = 1000.0
        grid = frequency_grid(80)
        lp = butterworth_lowpass(grid, 2 * math.pi * 130.0 / rate, 4)
        theta = (2 * math.pi * 100.0, 0.25, 1.5)
        cov = [
            [(0.002 * theta[0]) ** 2, 0.0, 0.0],
            [0.0, (0.005 * theta[1]) ** 2, 0.0],
            [0.0, 0.0, (0.003 * theta[2]) ** 2],
        ]

        def taps(p: Sequence[float]) -> Sequence[float]:
            r = second_order_sensor_response(SecondOrderSensor(*p), grid, rate)
            return design_deconvolution_filter(
                grid, r.response, 20, 10, lowpass=lp
            ).coefficients

        sensor = second_order_sensor_response(SecondOrderSensor(*theta), grid, rate)
        design = design_deconvolution_filter(grid, sensor.response, 20, 10, lowpass=lp)
        unc = filter_coefficient_uncertainty(design, sensor, cov)
        sample, err = self.monte_carlo(theta, cov, taps, 300, 5)
        size = len(sample)
        for i in range(size):
            for j in range(size):
                self.assertLess(
                    abs(sample[i][j] - unc.covariance[i][j]), 4.0 * err[i][j]
                )
        self.assertEqual(len(unc.standard_uncertainties), size)

    def test_coefficient_part_of_the_budget_matches_the_explicit_sum(self) -> None:
        """The coefficient variance equals ``sum_kl y_{n-k} y_{n-l} Cov(g)_kl``.

        The explicit double sum over the taps of the record reproduces
        ``coefficient_variance`` of the budget at 1e-10 relative, using the
        propagated tap covariance of the second-order sensor.
        """
        chain = SecondOrderChain()
        theta = (chain.sensor.omega_n, chain.sensor.zeta, chain.sensor.gain)
        cov = [
            [(0.002 * theta[0]) ** 2, 0.0, 0.0],
            [0.0, (0.005 * theta[1]) ** 2, 0.0],
            [0.0, 0.0, (0.003 * theta[2]) ** 2],
        ]
        unc = filter_coefficient_uncertainty(chain.design, chain.response, cov)
        n = 100
        x, y = chain.record((15.0, 45.0, 90.0), (1.0, 0.5, 0.3), (0.1, 0.7, 1.3), n)
        budget = input_error_budget(
            chain.design,
            y,
            aligned_reference(chain.design, x),
            diagonal(n, 1e-4),
            coefficient_covariance=unc.covariance,
        )
        order = chain.design.order
        for m, got in enumerate(budget.coefficient_variance):
            t = order + m
            want = math.fsum(
                y[t - k] * y[t - j] * unc.covariance[k][j]
                for k in range(order + 1)
                for j in range(order + 1)
            )
            self.assertLess(abs(got - want), 1e-10 * want)

    def test_whole_chain_matches_simulation(self) -> None:
        """Parameter draws plus data noise reproduce the full budget.

        150 draws of the sensor parameters (0.5 %, 1 % and 0.5 % relative
        standard deviations) are redesigned and applied to a noisy record of
        the true sensor; the per-draw mean squared error against the delayed
        truth has mean within 4 Monte Carlo standard errors of
        ``rms_error^2`` of the budget that includes the coefficient part. The
        coefficient part is larger than the noise part here; measured z = 0.7
        (150 draws) with the coefficient part and z = 10.7 without it, so
        omitting it would miss the window.
        """
        chain = SecondOrderChain()
        theta = (chain.sensor.omega_n, chain.sensor.zeta, chain.sensor.gain)
        rel = (0.005, 0.01, 0.005)
        cov = [
            [(rel[i] * theta[i]) ** 2 if i == j else 0.0 for j in range(3)]
            for i in range(3)
        ]
        unc = filter_coefficient_uncertainty(chain.design, chain.response, cov)
        n, sigma = 100, 0.01
        x, y = chain.record((15.0, 45.0, 90.0), (1.0, 0.5, 0.3), (0.1, 0.7, 1.3), n)
        ref = aligned_reference(chain.design, x)
        budget = input_error_budget(
            chain.design,
            y,
            ref,
            diagonal(n, sigma**2),
            coefficient_covariance=unc.covariance,
        )
        self.assertGreater(budget.rms_coefficient, budget.rms_noise)
        rng = random.Random(77)
        order = chain.design.order
        means = []
        for _ in range(150):
            p = [theta[i] * (1.0 + rel[i] * rng.gauss(0.0, 1.0)) for i in range(3)]
            resp = second_order_sensor_response(
                SecondOrderSensor(*p), chain.grid, chain.rate
            )
            taps = design_deconvolution_filter(
                chain.grid, resp.response, order, 12, lowpass=chain.lowpass
            ).coefficients
            noisy = [v + rng.gauss(0.0, sigma) for v in y]
            total = 0.0
            for m, r in enumerate(ref):
                est = math.fsum(
                    taps[k] * noisy[order + m - k] for k in range(order + 1)
                )
                total += (est - r) ** 2
            means.append(total / len(ref))
        mean = math.fsum(means) / len(means)
        var = math.fsum((v - mean) ** 2 for v in means) / (len(means) - 1)
        mcse = math.sqrt(var / len(means))
        self.assertLess(abs(mean - budget.rms_error**2), 4.0 * mcse)


class TestIllPosedInverse(unittest.TestCase):
    """A zero of the sensor on or near the unit circle."""

    def test_zero_near_the_circle_needs_the_lowpass(self) -> None:
        """Without a low-pass the fit fails as the zero nears the circle.

        The sensor is ``B / (1 - 0.3 z^-1)`` with ``B`` having a zero pair at
        radius ``r`` and angle 2.2 rad, order 24, delay 12, 120 grid points.
        Without a low-pass the relative residual is below 1e-6 at ``r = 0.5``,
        above 0.03 at 0.9 and above 0.5 at 0.99 (measured 8.5e-9, 0.060 and
        0.76); with a Butterworth cutoff of 0.8 rad (exponent 8) it stays
        below 0.01 at every radius (measured 0.0015 to 0.0018). The largest
        target modulus without the low-pass grows by more than 25 times from
        r = 0.5 to 0.999 (measured 2.05 to 61.1) and stays below 0.5 with it
        (measured at most 0.47).
        """
        grid = frequency_grid(120)
        lp = butterworth_lowpass(grid, 0.8, 8)
        w0 = 2.2
        plain: list[float] = []
        shaped: list[float] = []
        capped: list[float] = []
        peak: list[float] = []
        for r in (0.5, 0.9, 0.99, 0.999):
            b = (1.0, -2 * r * math.cos(w0), r * r)
            h = rational_sensor_response(b, (1.0, -0.3), grid).response
            free = design_deconvolution_filter(grid, h, 24, 12)
            cut = design_deconvolution_filter(grid, h, 24, 12, lowpass=lp)
            plain.append(free.relative_residual)
            shaped.append(cut.relative_residual)
            peak.append(max(abs(v) for v in free.target))
            capped.append(max(abs(v) for v in cut.target))
        self.assertLess(plain[0], 1e-6)
        self.assertGreater(plain[1], 0.03)
        self.assertGreater(plain[2], 0.5)
        self.assertTrue(all(x < 0.01 for x in shaped))
        self.assertGreater(peak[3], 25.0 * peak[0])
        self.assertTrue(all(x < 0.5 for x in capped))

    def test_noise_gain_and_residual_depend_on_the_grid(self) -> None:
        """The EQ-MEAS-SIG-163 numbers, on 120 and on 1200 midpoints.

        Same sensor as above. On 120 midpoints the noise gain without a
        low-pass is 5.994, 11.28 and 7.256 at ``r = 0.9, 0.99, 0.999`` (not
        monotone, the grid does not resolve the peak) and on 1200 midpoints
        5.994, 13.22 and 16.10 (rising); the relative residual at 0.999 is
        0.891 and 0.973; with the low-pass (cutoff 0.8, exponent 8) the noise
        gain is 0.0205, 0.01708 and 0.01677 on both grids. The noise
        gains without a low-pass are within 1e-3 relative of the number printed
        here, the relative residuals within 1e-2 and the low-pass noise gains
        within 2e-2; a change of the
        design would move them. A zero exactly on the circle at an angle
        between grid points (``r = 1``) is accepted and gives a residual
        above 0.8.
        """
        w0 = 2.2
        want = {
            120: ((5.994, 11.28, 7.256), (0.0596, 0.760, 0.891)),
            1200: ((5.994, 13.22, 16.10), (0.0596, 0.764, 0.973)),
        }
        for count, (gains, residuals) in want.items():
            grid = frequency_grid(count)
            lp = butterworth_lowpass(grid, 0.8, 8)
            for idx, r in enumerate((0.9, 0.99, 0.999)):
                b = (1.0, -2 * r * math.cos(w0), r * r)
                h = rational_sensor_response(b, (1.0, -0.3), grid).response
                free = design_deconvolution_filter(grid, h, 24, 12)
                cut = design_deconvolution_filter(grid, h, 24, 12, lowpass=lp)
                self.assertLess(abs(free.noise_gain / gains[idx] - 1.0), 1e-3)
                self.assertLess(
                    abs(free.relative_residual / residuals[idx] - 1.0), 1e-2
                )
                self.assertLess(
                    abs(cut.noise_gain / (0.0205, 0.01708, 0.01677)[idx] - 1.0), 2e-2
                )
        grid = frequency_grid(120)
        h = rational_sensor_response((1.0, -2 * math.cos(w0), 1.0), (1.0, -0.3), grid)
        circle = design_deconvolution_filter(grid, h.response, 24, 12)
        self.assertGreater(circle.relative_residual, 0.8)

    def test_fractional_delay_cannot_follow_a_real_response_near_pi(self) -> None:
        """A half-integer delay leaves a residual an integer delay does not.

        Exactly invertible all-pole sensor, 64 midpoints, order 16, no
        low-pass: relative residual below 1e-24 at ``d = 3``, 0.0376 at 3.25
        and 0.0725 at 3.5 (each within 1 %); a Butterworth low-pass of cutoff
        2.0 and exponent 8 brings ``d = 3.5`` down to 0.0021.
        """
        grid = frequency_grid(64)
        h = rational_response((1.0,), (1.0, -0.6, 0.25), grid)
        residual = {
            d: design_deconvolution_filter(grid, h, 16, d).relative_residual
            for d in (3.0, 3.25, 3.5)
        }
        self.assertLess(residual[3.0], 1e-24)
        self.assertLess(abs(residual[3.25] / 0.0376 - 1.0), 1e-2)
        self.assertLess(abs(residual[3.5] / 0.0725 - 1.0), 1e-2)
        lp = butterworth_lowpass(grid, 2.0, 8)
        shaped = design_deconvolution_filter(grid, h, 16, 3.5, lowpass=lp)
        self.assertLess(shaped.relative_residual, 0.003)

    def test_zero_on_a_grid_point_is_refused(self) -> None:
        """A zero of the sensor exactly on a grid frequency raises ``ValueError``.

        Three routes: the coefficient route (numerator vanishes), a sampled
        response with an exact zero where the low-pass is one, and the same
        sampled response where the low-pass is zero, which is accepted with a
        zero target there.
        """
        grid = frequency_grid(32)
        w0 = grid[10]
        with self.assertRaises(ValueError):
            rational_sensor_response((1.0, -2.0 * math.cos(w0), 1.0), (1.0,), grid)
        sampled = [complex(1.0 + 0.1 * i, 0.2) for i in range(32)]
        sampled[10] = 0j
        with self.assertRaises(ValueError):
            design_deconvolution_filter(grid, sampled, 6, 3)
        low = [1.0] * 32
        low[10] = 0.0
        design = design_deconvolution_filter(grid, sampled, 6, 3, lowpass=low)
        self.assertEqual(design.target[10], 0j)

    def test_singular_normal_matrix_is_refused_by_one_rule(self) -> None:
        """Too few distinct frequencies for the order raise ``ValueError``.

        Three grid points cannot determine 11 taps, and a grid of one repeated
        frequency is singular too; both go through the same pivot rule.
        """
        h3 = [1.0 + 0j] * 3
        with self.assertRaises(ValueError):
            design_deconvolution_filter((0.3, 0.9, 1.5), h3, 10, 0)
        with self.assertRaises(ValueError):
            design_deconvolution_filter((0.7,) * 8, [1.0 + 0j] * 8, 2, 0)
        with self.assertRaises(ValueError):
            filter_coefficient_uncertainty(
                _singular_design(),
                SensorResponse(
                    (0.3, 0.9, 1.5, 2.1), (1.0 + 0j,) * 4, ((1j,),) * 4, ("p",)
                ),
                [[1.0]],
            )


def _singular_design():  # type: ignore[no-untyped-def]
    """Return a design whose normal matrix is singular (for the refusal test).

    References:
        [EQ-MEAS-SIG-160]. No mathematical equation is evaluated.

    """
    good = design_deconvolution_filter((0.3, 0.9, 1.5, 2.1), [1.0 + 0j] * 4, 2, 0)
    singular = tuple(tuple(1.0 for _ in range(3)) for _ in range(3))
    return replace(good, normal_matrix=singular)


class TestValidation(unittest.TestCase):
    """Refusals of invalid arguments."""

    def test_invalid_arguments(self) -> None:
        """Every invalid input raises ``ValueError`` before any solve."""
        grid = frequency_grid(10)
        h = [1.0 + 0j] * 10
        bad: list[Callable[[], object]] = [
            lambda: design_deconvolution_filter(grid, h[:5], 3),
            lambda: design_deconvolution_filter(grid, h, -1),
            lambda: design_deconvolution_filter(grid, h, 3, -1.0),
            lambda: design_deconvolution_filter(grid, h, 3, weights=[1.0] * 9),
            lambda: design_deconvolution_filter(grid, h, 3, weights=[0.0] * 10),
            lambda: design_deconvolution_filter(grid, h, 3, lowpass=[-1.0] * 10),
            lambda: design_deconvolution_filter((4.0,) * 10, h, 3),
            lambda: design_deconvolution_filter(grid, [0j] * 10, 3),
            lambda: frequency_grid(0),
            lambda: butterworth_lowpass(grid, 0.0, 2),
            lambda: butterworth_lowpass(grid, 1.0, 0),
            lambda: rational_sensor_response((1.0,), (2.0, 1.0), grid),
            lambda: second_order_sensor_response(
                SecondOrderSensor(100.0, 0.5, 0.0), grid, 1000.0
            ),
            lambda: second_order_sensor_response(
                SecondOrderSensor(100.0, 0.5, 1.0), grid, 0.0
            ),
        ]
        for call in bad:
            with self.assertRaises(ValueError):
                call()

    def test_non_finite_and_indefinite_inputs(self) -> None:
        """Nan and infinity, an indefinite covariance and a foreign grid.

        A nan response, an infinite response and a nan log-derivative raise
        ``ValueError`` with messages that say "finite"; an infinite value is not
        reported as a vanishing response. The covariance
        ``[[1, 2, 0], [2, 1, 0], [0, 0, 1]]`` (eigenvalue -1) is refused, a
        singular positive semi-definite covariance (eigenvalue 0) is accepted, a
        negative tap variance is not clamped away, and log-derivatives on
        another grid of the same length are refused.
        """
        grid = frequency_grid(10)
        for bad in (
            complex(math.nan, 0.0),
            complex(math.inf, 0.0),
            complex(0.0, -math.inf),
        ):
            with self.assertRaises(ValueError) as caught:
                design_deconvolution_filter(grid, [bad] + [1.0 + 0j] * 9, 3, 1)
            self.assertIn("finite", str(caught.exception))
        grid20 = frequency_grid(20)
        sensor = rational_sensor_response((1.0, 0.2), (1.0, -0.4), grid20)
        design = design_deconvolution_filter(grid20, sensor.response, 4, 2)
        rows = list(sensor.log_derivatives)
        rows[3] = (complex(math.nan, 0.0),) * 3
        with self.assertRaises(ValueError) as caught:
            filter_coefficient_uncertainty(
                design, replace(sensor, log_derivatives=tuple(rows)), diagonal(3, 1.0)
            )
        self.assertIn("finite", str(caught.exception))
        indefinite = [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        with self.assertRaises(ValueError) as caught:
            filter_coefficient_uncertainty(design, sensor, indefinite)
        self.assertIn("semi-definite", str(caught.exception))
        semi = [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        ok = filter_coefficient_uncertainty(design, sensor, semi)
        self.assertEqual(len(ok.standard_uncertainties), 5)
        broken = replace(ok, covariance=((-1.0, 0.0), (0.0, 1.0)))
        with self.assertRaises(ValueError):
            _ = broken.standard_uncertainties
        moved = replace(sensor, frequencies=tuple(0.1 * (i + 1) for i in range(20)))
        with self.assertRaises(ValueError):
            filter_coefficient_uncertainty(design, moved, diagonal(3, 1.0))

    def test_order_and_count_must_be_integers(self) -> None:
        """``order`` and ``count`` of 2.5 or ``True`` raise ``ValueError``."""
        grid = frequency_grid(10)
        h = [1.0 + 0j] * 10
        for bad in (2.5, True):
            with self.assertRaises(ValueError):
                design_deconvolution_filter(grid, h, bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                frequency_grid(bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                butterworth_lowpass(grid, 1.0, bad)  # type: ignore[arg-type]

    def test_uncertainty_and_budget_shape_errors(self) -> None:
        """Shape and symmetry errors of the propagation and the budget."""
        grid = frequency_grid(20)
        sensor = rational_sensor_response((1.0, 0.2), (1.0, -0.4), grid)
        design = design_deconvolution_filter(grid, sensor.response, 4, 2)
        logs = sensor
        with self.assertRaises(ValueError):
            filter_coefficient_uncertainty(
                design,
                replace(sensor, log_derivatives=sensor.log_derivatives[:3]),
                [[1.0] * 3] * 3,
            )
        with self.assertRaises(ValueError):
            filter_coefficient_uncertainty(design, logs, [[1.0]])
        with self.assertRaises(ValueError):
            filter_coefficient_uncertainty(
                design, logs, [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            )
        with self.assertRaises(ValueError):
            filter_coefficient_uncertainty(
                design, logs, [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            )
        with self.assertRaises(ValueError):
            aligned_reference(
                design_deconvolution_filter(grid, sensor.response, 4, 2.5), [0.0] * 9
            )
        with self.assertRaises(ValueError):
            aligned_reference(
                design_deconvolution_filter(grid, sensor.response, 4, 6), [0.0] * 9
            )
        with self.assertRaises(ValueError):
            aligned_reference(design, [0.0] * 4)
        with self.assertRaises(ValueError):
            input_error_budget(design, [0.0] * 9, [0.0] * 3, diagonal(9, 1.0))


if __name__ == "__main__":
    unittest.main()
