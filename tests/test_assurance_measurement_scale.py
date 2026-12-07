"""Scale and cancellation behaviour of four measurement routines.

* degrees of equivalence when one laboratory dominates the consensus,
* the norm, normalization and inverse of a quaternion at any representable scale,
* the classical design criteria under a change of parameter units and row scale,
* the Welch spectrum of records at extreme amplitude.

References are exact: ``fractions.Fraction`` arithmetic on the float inputs,
the 2 by 2 eigenvalue formula in 80-digit ``decimal`` arithmetic, and the closed
form of the periodogram of a pure cosine on a bin frequency.
"""

from __future__ import annotations

import math
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

from uncertis.measurement.design.optimal.linear import linear_design_criteria
from uncertis.measurement.frames.rotations import Quaternion
from uncertis.measurement.quality_control.interlaboratory import (
    consensus_value,
    degrees_of_equivalence,
)
from uncertis.measurement.signal.signal import welch_psd


def _fraction_sqrt_digits(value: Fraction) -> Decimal:
    """Return ``sqrt(value)`` of a positive Fraction in 80-digit arithmetic."""
    with localcontext() as ctx:
        ctx.prec = 80
        return (Decimal(value.numerator) / Decimal(value.denominator)).sqrt()


def _relative(observed: float, exact: Decimal) -> float:
    """Return ``|observed - exact| / |exact|``."""
    with localcontext() as ctx:
        ctx.prec = 80
        return float(abs(Decimal(observed) - exact) / abs(exact))


# --------------------------------------------------------------------- X1


def _exact_doe_variance(u: list[float], tau2: float, index: int) -> Fraction:
    """Return ``v_i (1 - w_i)`` with ``w`` the normalized inverse-variance weights."""
    v = [Fraction(a) ** 2 + Fraction(tau2) for a in u]
    inverse = [1 / a for a in v]
    others = sum(inverse) - inverse[index]
    return v[index] * others / sum(inverse)


class DegreesOfEquivalenceDominantLab(unittest.TestCase):
    """The deviation of a dominant laboratory keeps its uncertainty."""

    def _check(self, x: list[float], u: list[float], method: str) -> None:
        """Compare every standard uncertainty with the exact value."""
        fit = consensus_value(x, u, method=method)  # type: ignore[arg-type]
        doe = degrees_of_equivalence(fit)
        for i, item in enumerate(doe):
            exact = _exact_doe_variance(u, fit.tau2, i)
            observed = Fraction(item.standard_uncertainty) ** 2
            self.assertLessEqual(
                float(abs(observed - exact) / exact), 2.5e-12, (u[0], i)
            )
            self.assertTrue(math.isfinite(item.ratio))

    def test_fixed_effect_dominant_laboratory(self) -> None:
        """Consistent results with one laboratory 1e-150 times as uncertain."""
        for exponent in (0, 1, 3, 5, 6, 7, 8, 9, 12, 20, 50, 100, 150):
            u1 = 10.0 ** (-exponent)
            with self.subTest(u1=u1):
                self._check([10.0] * 4, [u1, 1.0, 1.0, 1.0], "FE")

    def test_random_effect_dominant_laboratory(self) -> None:
        """Inconsistent results give a positive tau and the same accuracy."""
        for exponent in (0, 3, 7, 8, 12, 50, 150):
            u1 = 10.0 ** (-exponent)
            with self.subTest(u1=u1):
                x = [10.0, 10.5, 9.4, 10.2]
                u = [u1, 0.1, 0.2, 0.1]
                fit = consensus_value(x, u, method="DL")
                self.assertGreater(fit.tau2, 0.0)
                self._check(x, u, "DL")

    def test_maximum_likelihood_uses_the_observed_information(self) -> None:
        """With ML and a positive tau the uncertainty of the mean is the observed one.

        The deviation variance is ``v_i - 2 w_i v_i + u(mu)^2`` with the
        reported ``u(mu)``, which differs from ``1 / sum(1 / v_j)`` here by
        1.3%; it is evaluated in exact rational arithmetic.
        """
        x = [10.0, 10.5, 9.4, 10.2]
        u = [0.2, 0.1, 0.2, 0.1]
        fit = consensus_value(x, u, method="ML")
        self.assertGreater(fit.tau2, 0.0)
        v = [Fraction(a) ** 2 + Fraction(fit.tau2) for a in u]
        total = sum(1 / a for a in v)
        self.assertGreater(abs(Fraction(fit.u_mu) ** 2 - 1 / total) * total, 0.005)
        for i, item in enumerate(degrees_of_equivalence(fit)):
            exact = v[i] - 2 / total + Fraction(fit.u_mu) ** 2
            observed = Fraction(item.standard_uncertainty) ** 2
            with self.subTest(index=i):
                self.assertLessEqual(float(abs(observed - exact) / exact), 2.5e-12)

    def test_unrepresentable_uncertainty_is_refused(self) -> None:
        """A deviation whose uncertainty is not a positive double is refused."""
        fit = consensus_value([10.0] * 4, [1e-160, 1.0, 1.0, 1.0], method="FE")
        with self.assertRaisesRegex(ValueError, "not representable"):
            degrees_of_equivalence(fit)

    def test_scale_invariance(self) -> None:
        """Scaling values and uncertainties scales every uncertainty."""
        base_x = [10.0, 10.5, 9.4, 10.2]
        base_u = [1e-3, 0.1, 0.2, 0.1]
        reference = degrees_of_equivalence(consensus_value(base_x, base_u))
        for scale in (1e-150, 1e150):
            with self.subTest(scale=scale):
                x = [v * scale for v in base_x]
                u = [v * scale for v in base_u]
                doe = degrees_of_equivalence(consensus_value(x, u))
                for a, b in zip(doe, reference, strict=True):
                    self.assertAlmostEqual(
                        a.standard_uncertainty / scale / b.standard_uncertainty,
                        1.0,
                        places=10,
                    )

    def test_large_offset(self) -> None:
        """An offset of 1e12 on the values keeps the uncertainties and the mean."""
        offset = 1e12
        x = [offset + v for v in (0.0, 0.5, -0.6, 0.2)]
        u = [1e-6, 0.1, 0.2, 0.1]
        fit = consensus_value(x, u, method="DL")
        doe = degrees_of_equivalence(fit)
        for i, item in enumerate(doe):
            exact = _exact_doe_variance(u, fit.tau2, i)
            self.assertLessEqual(
                float(abs(Fraction(item.standard_uncertainty) ** 2 - exact) / exact),
                2.5e-12,
            )
            self.assertEqual(item.deviation, x[i] - fit.mu)
        weights = [1 / (Fraction(a) ** 2 + Fraction(fit.tau2)) for a in u]
        mean = sum(w * Fraction(v) for w, v in zip(weights, x, strict=True)) / sum(
            weights
        )
        self.assertLessEqual(abs(float(Fraction(fit.mu) - mean)), 4 * math.ulp(offset))


# --------------------------------------------------------------------- X2


class QuaternionScale(unittest.TestCase):
    """Normalization and inverse do not depend on the scale of the input."""

    _SCALES = (
        1e-320,
        1e-300,
        1e-200,
        1e-160,
        1e-155,
        1e-100,
        1.0,
        1e100,
        1e150,
        1e155,
        1e200,
        1e300,
    )

    def test_normalized_direction(self) -> None:
        """The direction of (s, 2s, 2s, 4s) is (1, 2, 2, 4) / 5 at every scale."""
        expected = (0.2, 0.4, 0.4, 0.8)
        for s in self._SCALES:
            with self.subTest(s=s):
                q = Quaternion(s, 2 * s, 2 * s, 4 * s).normalized()
                for got, want in zip((q.w, q.x, q.y, q.z), expected, strict=True):
                    self.assertLessEqual(abs(got - want), 4 * math.ulp(want))

    def test_norm(self) -> None:
        """The norm of (s, 2s, 2s, 4s) is 5 s where that is representable."""
        for s in (1e-300, 1e-200, 1e-160, 1.0, 1e150, 1e155, 1e300):
            with self.subTest(s=s):
                got = Quaternion(s, 2 * s, 2 * s, 4 * s).norm()
                self.assertLessEqual(abs(got - 5 * s), 2 * math.ulp(5 * s))

    def test_norm_not_representable(self) -> None:
        """A norm above the double range is refused with a message."""
        with self.assertRaises(ValueError) as caught:
            Quaternion(1.5e308, 1.5e308, 1.5e308, 1.5e308).norm()
        self.assertIn("norm", str(caught.exception))

    def test_zero_is_refused(self) -> None:
        """Only the exactly zero quaternion has no direction or inverse."""
        with self.assertRaises(ValueError):
            Quaternion(0.0, 0.0, 0.0, 0.0).normalized()
        with self.assertRaises(ValueError):
            Quaternion(0.0, 0.0, 0.0, 0.0).inverse()

    def test_inverse(self) -> None:
        """``q* / |q|^2`` is exact at scales where the result is representable."""
        for s in (1e-200, 1e-160, 1e-100, 1.0, 1e100, 1e150, 1e155, 1e200):
            with self.subTest(s=s):
                comps = (s, 2 * s, 2 * s, 4 * s)
                q = Quaternion(*comps).inverse()
                n2 = sum(Fraction(c) ** 2 for c in comps)
                exact = (
                    Fraction(comps[0]) / n2,
                    -Fraction(comps[1]) / n2,
                    -Fraction(comps[2]) / n2,
                    -Fraction(comps[3]) / n2,
                )
                for got, want in zip((q.w, q.x, q.y, q.z), exact, strict=True):
                    ratio = Fraction(got) / want
                    self.assertLessEqual(abs(float(ratio) - 1.0), 4 * 2.0**-52)

    def test_inverse_not_representable(self) -> None:
        """An inverse above the double range is refused, not infinite."""
        with self.assertRaises(ValueError):
            Quaternion(1e-320, 0.0, 0.0, 0.0).inverse()

    def test_axis_angle_tiny_axis(self) -> None:
        """A tiny axis still defines the rotation axis."""
        q = Quaternion.from_axis_angle((1e-200, 0.0, 0.0), math.pi)
        self.assertLessEqual(abs(q.x - 1.0), 1e-15)
        q = Quaternion.from_axis_angle((0.0, 3e-310, 4e-310), math.pi)
        self.assertLessEqual(abs(q.y - 0.6), 1e-15)
        self.assertLessEqual(abs(q.z - 0.8), 1e-15)

    def test_rotation_vector_tiny(self) -> None:
        """A tiny rotation vector gives the matching small rotation."""
        q = Quaternion.from_rotation_vector((1e-200, 0.0, 0.0))
        self.assertEqual(q.w, 1.0)
        self.assertLessEqual(abs(q.x / 5e-201 - 1.0), 1e-15)


# --------------------------------------------------------------------- X3


def _exact_fisher(
    rows: list[list[float]], variances: list[float]
) -> list[list[Fraction]]:
    """Return ``A' R^-1 A`` exactly for independent noise."""
    n = len(rows[0])
    return [
        [
            sum(
                Fraction(r[i]) * Fraction(r[j]) / Fraction(v)
                for r, v in zip(rows, variances, strict=True)
            )
            for j in range(n)
        ]
        for i in range(n)
    ]


def _exact_criteria_2x2(f: list[list[Fraction]]) -> tuple[Decimal, Decimal, Decimal]:
    """Return ``(trace F^-1, log det F, lambda_min)`` of a 2 by 2 Fisher matrix."""
    det = f[0][0] * f[1][1] - f[0][1] ** 2
    trace = f[0][0] + f[1][1]
    a_value = trace / det
    with localcontext() as ctx:
        ctx.prec = 80
        dec = lambda q: Decimal(q.numerator) / Decimal(q.denominator)  # noqa: E731
        d = dec(det)
        t = dec(trace)
        root = (t * t - 4 * d).sqrt()
        e_value = 2 * d / (t + root)
        log_det = Decimal(det.numerator).ln() - Decimal(det.denominator).ln()
        return dec(a_value), log_det, e_value


class DesignCriteriaUnits(unittest.TestCase):
    """The classical criteria are unit free and survive extreme row scales."""

    _X = (0.0, 1.0, 2.0, 3.0)

    def _compare(self, rows: list[list[float]], variances: list[float]) -> None:
        """Compare A, D and E with the exact values."""
        c = linear_design_criteria(rows, variances, list(range(len(rows))))
        a_ex, d_ex, e_ex = _exact_criteria_2x2(_exact_fisher(rows, variances))
        self.assertFalse(c.rank_deficient)
        self.assertEqual(c.rank, 2)
        self.assertLessEqual(_relative(c.a_optimal, a_ex), 1e-10)
        self.assertLessEqual(
            abs(c.d_optimal - float(d_ex)), 1e-10 * max(1.0, abs(float(d_ex)))
        )
        self.assertLessEqual(_relative(c.e_information_eigenvalue, e_ex), 1e-10)
        self.assertLessEqual(_relative(c.max_covariance_eigenvalue, 1 / e_ex), 1e-10)

    def test_column_scales(self) -> None:
        """A change of parameter unit does not change the verdict."""
        for s in (1.0, 1e-3, 1e-6, 1e-9, 1e-12):
            with self.subTest(s=s):
                rows = [[1.0, x * s] for x in self._X]
                self._compare(rows, [1.0] * 4)

    def test_row_scales(self) -> None:
        """Rows scaled by 1e-150 ... 1e150 give the exact criteria."""
        for r in (1e-150, 1e-100, 1e-10, 1.0, 1e10, 1e100, 1e150):
            with self.subTest(r=r):
                rows = [[r, r * x] for x in self._X]
                self._compare(rows, [1.0] * 4)

    def test_row_and_column_scales_together(self) -> None:
        """Both scalings at once."""
        for r in (1e-100, 1e150):
            for s in (1e-6, 1e-12):
                with self.subTest(r=r, s=s):
                    rows = [[r, r * x * s] for x in self._X]
                    self._compare(rows, [0.5, 1.0, 2.0, 0.25])

    def test_identical_rows_are_flagged(self) -> None:
        """A design that cannot separate the parameters stays rank deficient."""
        for r in (1.0, 1e-6, 1e-150, 1e150):
            with self.subTest(r=r):
                c = linear_design_criteria([[r, 2.0 * r]], [1.0], [0, 0, 0])
                self.assertTrue(c.rank_deficient)
                self.assertEqual(c.rank, 1)
                self.assertEqual(c.a_optimal, math.inf)
                self.assertEqual(c.d_optimal, -math.inf)

    def test_information_matrix_is_reported_in_original_units(self) -> None:
        """The reported Fisher matrix is ``A' R^-1 A`` at any row scale."""
        for r in (1e-150, 1e150):
            rows = [[r, r * x] for x in self._X]
            c = linear_design_criteria(rows, [1.0] * 4, [0, 1, 2, 3])
            exact = _exact_fisher(rows, [1.0] * 4)
            for i in range(2):
                for j in range(2):
                    self.assertLessEqual(
                        abs(
                            float(Fraction(c.information_matrix[i][j]) / exact[i][j])
                            - 1.0
                        ),
                        1e-14,
                    )

    def test_column_scales_far_below_rounding(self) -> None:
        """Columns that differ by 1e16 to 1e20 keep the smallest eigenvalue.

        The rotations stop on the cosine of the angle between two columns; a
        test relative to the larger column would stop at the first sweep.
        """
        for s in (1e-16, 1e-18, 1e-20):
            with self.subTest(s=s):
                rows = [[1.0, x * s] for x in self._X]
                self._compare(rows, [1.0] * 4)

    def test_underflowing_entry_is_refused(self) -> None:
        """Rows of size 1e-170 make the information matrix underflow: refused."""
        rows = [[1e-170, 1e-170 * x] for x in self._X]
        with self.assertRaises(ValueError) as caught:
            linear_design_criteria(rows, [1.0] * 4, [0, 1, 2, 3])
        self.assertIn("underflows", str(caught.exception))

    def test_unrepresentable_criterion_is_refused(self) -> None:
        """A trace that exceeds the double range is a ValueError, not inf."""
        for r, s in ((1e-160, 1.0), (1e-150, 1e-6)):
            with self.subTest(r=r, s=s):
                rows = [[r, r * x * s] for x in self._X]
                with self.assertRaises(ValueError) as caught:
                    linear_design_criteria(rows, [1.0] * 4, [0, 1, 2, 3])
                self.assertIn("exceeds", str(caught.exception))


# --------------------------------------------------------------------- X4


def _cosine_record(
    amplitude: float, length: int = 64, bin_index: int = 4
) -> list[float]:
    """Return ``A cos(2 pi k j / L)``."""
    return [
        amplitude * math.cos(2.0 * math.pi * bin_index * j / length)
        for j in range(length)
    ]


class WelchScale(unittest.TestCase):
    """The spectrum of an extreme-amplitude record is exact or refused."""

    def test_cosine_bin_power(self) -> None:
        """The bin of a cosine has density ``A^2 L / (2 fs)`` at every scale."""
        length, fs = 64, 1000.0
        for amplitude in (1e-150, 1e-100, 1.0, 1e100, 1e150, 1e154):
            with self.subTest(a=amplitude):
                r = welch_psd(_cosine_record(amplitude), fs)
                exact = Fraction(amplitude) ** 2 * length / (2 * Fraction(fs))
                self.assertLessEqual(
                    abs(float(Fraction(r.density[4]) / exact) - 1.0), 1e-12
                )

    def test_power_of_two_scaling_is_exact(self) -> None:
        """Scaling the record by ``2^k`` scales every bin by ``2^(2k)`` exactly."""
        base = _cosine_record(1.0)
        base = [v + 0.1 * math.sin(7.0 * j) for j, v in enumerate(base)]
        reference = welch_psd(base, 1000.0).density
        for k in (-500, -400, 400, 510):
            scaled = [math.ldexp(v, k) for v in base]
            got = welch_psd(scaled, 1000.0).density
            for a, b in zip(got, reference, strict=True):
                self.assertEqual(a, math.ldexp(b, 2 * k))

    def test_unrepresentable_bins_are_refused(self) -> None:
        """Bins that overflow or fall below the normal range are a ValueError."""
        for amplitude in (1e-160, 1e156, 1e160):
            with self.subTest(a=amplitude):
                with self.assertRaises(ValueError) as caught:
                    welch_psd(_cosine_record(amplitude), 1000.0)
                self.assertIn("density", str(caught.exception))

    def test_zero_bins_stay_zero(self) -> None:
        """A record of zeros has an exactly zero spectrum."""
        r = welch_psd([0.0] * 16, 10.0)
        self.assertTrue(all(v == 0.0 for v in r.density))


if __name__ == "__main__":
    unittest.main()
