"""Guards of the instrument models: rotation axes and distinct reading codes.

The rotation about an axis of any finite magnitude is the rotation about its
direction, so the checks are independent of the magnitude: ``R R' = I``,
``det R = 1`` and ``R a = a`` hold for axes from ``1e-300`` to ``1e300``, and
the matrix equals the closed form of the rotation about a coordinate axis
(``[[c, -s, 0], [s, c, 0], [0, 0, 1]]`` for ``z``), which is derived by hand
and does not use the routine.

The count of distinct codes is checked on readings built as
``offset + k * step`` for known integers ``k``: the number of distinct ``k`` is
the expected count whatever ``offset`` is.
"""

from __future__ import annotations

import math
import unittest
from unittest import mock

from uncertis.measurement.signal import instruments
from uncertis.measurement.signal.instruments import (
    AffineResponse,
    Backlash,
    ExposureOperator,
    GaussianQuantizedChain,
    PolynomialResponse,
    Quantizer,
    affine_observation_covariance,
    resolution_assessment,
    rotation_matrix,
)

Matrix = tuple[tuple[float, ...], ...]


def _matvec(
    m: tuple[tuple[float, ...], ...], v: tuple[float, ...]
) -> tuple[float, ...]:
    """Return ``m v`` for a 3 by 3 matrix.

    Args:
        m: Matrix rows.
        v: Vector.

    Returns:
        The product.

    """
    return tuple(math.fsum(a * b for a, b in zip(row, v, strict=True)) for row in m)


def _det(m: Matrix) -> float:
    """Return the determinant of a 3 by 3 matrix by cofactor expansion.

    Args:
        m: Matrix rows.

    Returns:
        The determinant.

    """
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


class RotationMatrixMagnitudeTests(unittest.TestCase):
    """The rotation depends on the direction of the axis only."""

    DIRECTIONS = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (1.0, 2.0, 3.0), (-0.3, 0.4, 0.5))
    MAGNITUDES = (1e-300, 1e-200, 1e-100, 1.0, 1e100, 1e155, 1e200, 1e300)

    def test_rotation_properties_over_magnitudes(self) -> None:
        """Orthogonality, unit determinant and a fixed axis hold at every magnitude."""
        for direction in self.DIRECTIONS:
            norm = math.sqrt(math.fsum(a * a for a in direction))
            unit = tuple(a / norm for a in direction)
            for mag in self.MAGNITUDES:
                for angle in (1.0, 2.5, -0.7):
                    with self.subTest(direction=direction, mag=mag, angle=angle):
                        r = rotation_matrix(tuple(a * mag for a in direction), angle)
                        for i in range(3):
                            for j in range(3):
                                dot = math.fsum(r[i][k] * r[j][k] for k in range(3))
                                self.assertAlmostEqual(dot, float(i == j), delta=1e-14)
                        self.assertAlmostEqual(_det(r), 1.0, delta=1e-14)
                        for got, want in zip(_matvec(r, unit), unit, strict=True):
                            self.assertAlmostEqual(got, want, delta=1e-14)

    def test_matches_closed_form_about_the_z_axis(self) -> None:
        """The matrix is ``[[c, -s, 0], [s, c, 0], [0, 0, 1]]`` for a ``z`` axis."""
        for mag in self.MAGNITUDES:
            for angle in (1.0, 2.5, -0.7):
                with self.subTest(mag=mag, angle=angle):
                    r = rotation_matrix((0.0, 0.0, mag), angle)
                    c, s = math.cos(angle), math.sin(angle)
                    want = ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
                    for row, wrow in zip(r, want, strict=True):
                        for got, w in zip(row, wrow, strict=True):
                            self.assertAlmostEqual(got, w, delta=1e-15)

    def test_magnitude_does_not_change_the_matrix(self) -> None:
        """An axis scaled by any finite factor gives the matrix of its direction."""
        base = rotation_matrix((1.0, 2.0, 3.0), 1.3)
        for mag in self.MAGNITUDES:
            with self.subTest(mag=mag):
                r = rotation_matrix((1.0 * mag, 2.0 * mag, 3.0 * mag), 1.3)
                for row, brow in zip(r, base, strict=True):
                    for got, w in zip(row, brow, strict=True):
                        self.assertAlmostEqual(got, w, delta=1e-14)

    def test_non_finite_input_is_refused(self) -> None:
        """A NaN or infinite axis component or angle is refused by name."""
        nan, inf = math.nan, math.inf
        for axis in ((nan, 0.0, 1.0), (inf, 0.0, 0.0), (0.0, -inf, 1.0)):
            with self.subTest(axis=axis):
                with self.assertRaisesRegex(ValueError, "axis"):
                    rotation_matrix(axis, 1.0)
        for angle in (nan, inf, -inf):
            with self.subTest(angle=angle):
                with self.assertRaisesRegex(ValueError, "angle"):
                    rotation_matrix((0.0, 0.0, 1.0), angle)

    def test_zero_axis_and_wrong_length_are_refused(self) -> None:
        """The zero axis and an axis of the wrong length are still refused."""
        with self.assertRaisesRegex(ValueError, "non-zero"):
            rotation_matrix((0.0, 0.0, 0.0), 1.0)
        with self.assertRaisesRegex(ValueError, "three"):
            rotation_matrix((1.0, 0.0), 1.0)


class DistinctCodesTests(unittest.TestCase):
    """Readings one step apart are different codes whatever the grid offset."""

    def test_distinct_codes_follow_the_integer_codes(self) -> None:
        """``offset + k step`` has as many codes as distinct ``k`` at every offset."""
        codes = [0, 1, 2, 2, 5, 5, 5, -3]
        for step in (1.0, 0.25, 1e-3, 40.0):
            for offset in (0.0, 0.5, -0.5, 0.25, 0.3, 123.5, -7.75):
                with self.subTest(step=step, offset=offset):
                    readings = [offset * step + k * step for k in codes]
                    got = resolution_assessment(readings, step)
                    self.assertEqual(got.distinct_codes, len(set(codes)))
                    self.assertTrue(got.spans_codes)

    def test_half_integer_readings_are_three_codes(self) -> None:
        """``0.5, 1.5, 2.5`` with step 1 are three codes, not two."""
        got = resolution_assessment([0.5, 1.5, 2.5], 1.0)
        self.assertEqual(got.distinct_codes, 3)
        self.assertTrue(got.spans_codes)

    def test_readings_of_an_offset_quantizer(self) -> None:
        """Readings of ``Quantizer(1, offset=0.5)`` at codes 0, 1, 2 are three codes."""
        quantizer = Quantizer(1.0, offset=0.5)
        readings = [quantizer.value(k) for k in (0, 1, 2)]
        self.assertEqual(resolution_assessment(readings, 1.0).distinct_codes, 3)

    def test_repeated_readings_are_one_code(self) -> None:
        """Equal readings, and readings within rounding of each other, are one code."""
        got = resolution_assessment([1.5, 1.5, 1.5 + 1e-12, 1.5 - 1e-12], 1.0)
        self.assertEqual(got.distinct_codes, 1)
        self.assertFalse(got.spans_codes)
        self.assertIsNone(got.u_mean)

    def test_order_of_readings_does_not_matter(self) -> None:
        """Permuting the readings leaves the count unchanged."""
        readings = [2.5, 0.5, 1.5, 0.5, 2.5]
        self.assertEqual(resolution_assessment(readings, 1.0).distinct_codes, 3)
        self.assertEqual(resolution_assessment(readings[::-1], 1.0).distinct_codes, 3)

    def test_huge_readings_with_a_small_step(self) -> None:
        """Readings of 1e300 with a step of 1e-10 neither overflow nor merge."""
        got = resolution_assessment([1e300, 1e300, 2e300], 1e-10)
        self.assertEqual(got.distinct_codes, 2)
        self.assertFalse(got.spans_codes)
        self.assertAlmostEqual(got.mean / (4e300 / 3.0), 1.0, delta=1e-15)

    def test_spread_that_cannot_be_represented_is_refused(self) -> None:
        """A standard deviation above the largest float is refused by magnitude."""
        with self.assertRaisesRegex(ValueError, "magnitude"):
            resolution_assessment([-1.7e308, 1.7e308], 1.0, min_codes=2)

    def test_large_representable_spread_is_reported(self) -> None:
        """Readings of 1e200 give the standard deviation of the closed form."""
        got = resolution_assessment([-1e200, 0.0, 1e200], 1.0)
        self.assertEqual(got.distinct_codes, 3)
        self.assertAlmostEqual(got.u_mean / (1e200 / math.sqrt(3.0)), 1.0, delta=1e-14)


class QuantizerEdgeTests(unittest.TestCase):
    """The code of a value agrees with the edges the quantizer reports."""

    def test_codes_agree_with_edges_at_every_edge(self) -> None:
        """Just below, at and just above each lower edge, ``x`` lies in its edges."""
        for step in (1.0, 0.1, 0.3, 7.0, 1e-3):
            for offset in (0.0, 0.5, -3.3, 1e3):
                quantizer = Quantizer(step, offset=offset)
                for k in range(-5, 6):
                    edge = quantizer.edges(k)[0]
                    for x in (
                        math.nextafter(edge, -math.inf),
                        edge,
                        math.nextafter(edge, math.inf),
                    ):
                        with self.subTest(step=step, offset=offset, k=k, x=x):
                            lo, hi = quantizer.edges(quantizer.quantize(x).code)
                            self.assertTrue(lo <= x < hi)

    def test_value_just_below_a_half(self) -> None:
        """``0.49999999999999994`` with step 1 is code 0: ``edges(1)`` excludes it."""
        quantizer = Quantizer(1.0)
        self.assertGreater(quantizer.edges(1)[0], 0.49999999999999994)
        self.assertEqual(quantizer.quantize(0.49999999999999994).code, 0)
        self.assertEqual(quantizer.quantize(0.5).code, 1)

    def test_central_values_keep_their_codes(self) -> None:
        """The value of each code and the points a quarter step away keep that code."""
        quantizer = Quantizer(0.3, offset=-1.1)
        for k in range(-20, 21):
            for shift in (-0.25, 0.0, 0.25):
                with self.subTest(k=k, shift=shift):
                    x = quantizer.value(k) + shift * 0.3
                    self.assertEqual(quantizer.quantize(x).code, k)

    def test_huge_value_saturates_a_clipped_quantizer(self) -> None:
        """``1e300`` over a step of ``1e-10`` is the end code, not an overflow."""
        quantizer = Quantizer(1e-10, code_min=0, code_max=100)
        high = quantizer.quantize(1e300)
        self.assertEqual((high.code, high.status), (100, "high_saturated"))
        low = quantizer.quantize(-1e300)
        self.assertEqual((low.code, low.status), (0, "low_saturated"))

    def test_huge_value_of_an_unclipped_side_is_refused(self) -> None:
        """A code that does not exist as a number is refused naming the value."""
        with self.assertRaisesRegex(ValueError, "analog"):
            Quantizer(1e-10).quantize(1e300)
        with self.assertRaisesRegex(ValueError, "analog"):
            Quantizer(1e-10, code_max=5).quantize(-1e300)
        self.assertEqual(Quantizer(1e-10, code_max=5).quantize(1e300).code, 5)

    def test_large_representable_code_is_exact(self) -> None:
        """``1e15`` over a step of 1 has code ``10**15``."""
        self.assertEqual(Quantizer(1.0).quantize(1e15).code, 10**15)


class QuantizerProbabilityGuardTests(unittest.TestCase):
    """The code probabilities sum to one or the call is refused."""

    def test_step_below_the_resolution_of_mu_is_refused(self) -> None:
        """At ``mu = 1e300`` a step of 1 is below the spacing of floats: refused."""
        quantizer = Quantizer(1.0)
        with self.assertRaisesRegex(ValueError, "resolution"):
            quantizer.code_probabilities(1e300, 1.0)
        with self.assertRaisesRegex(ValueError, "resolution"):
            quantizer.log_likelihood([quantizer.quantize(1e300).code], 1e300, 1.0)

    def test_resolved_probabilities_sum_to_one(self) -> None:
        """Away from the float limit the probabilities sum to one."""
        for mu, sigma, step in ((0.3, 1.0, 1.0), (1e6, 2.0, 0.5), (-1e9, 3.0, 1.0)):
            with self.subTest(mu=mu):
                probs = Quantizer(step).code_probabilities(mu, sigma)
                self.assertAlmostEqual(math.fsum(probs.values()), 1.0, delta=1e-12)

    def test_huge_support_is_refused_without_enumeration(self) -> None:
        """``sigma = 1e12`` with step 1 would need 7.8e13 codes: refused by name."""
        with self.assertRaisesRegex(ValueError, "codes"):
            Quantizer(1.0).code_probabilities(0.0, 1e12)
        with self.assertRaisesRegex(ValueError, "codes"):
            Quantizer(1.0).reading_moments(0.0, 1e12)

    def test_support_limit_applies_to_the_count_of_codes(self) -> None:
        """A support above the limit is refused and one at the limit is computed.

        The limit is lowered to 100 codes so that both sides are cheap: with
        ``sigma = 1`` and step 1 the support is about 80 codes, with
        ``sigma = 4`` about 320.
        """
        quantizer = Quantizer(1.0)
        with mock.patch.object(instruments, "_MAX_CODES", 100):
            self.assertEqual(
                round(math.fsum(quantizer.code_probabilities(0.0, 1.0).values()), 12),
                1.0,
            )
            with self.assertRaisesRegex(ValueError, "codes"):
                quantizer.code_probabilities(0.0, 4.0)

    def test_unrepresentable_support_is_refused(self) -> None:
        """``sigma = 1e308`` makes the support infinite: refused when unclipped."""
        with self.assertRaisesRegex(ValueError, "support"):
            Quantizer(1.0).code_probabilities(0.0, 1e308)

    def test_clipped_quantizer_has_a_finite_support(self) -> None:
        """A clipped quantizer keeps working for any ``sigma``, saturating both ends."""
        quantizer = Quantizer(1.0, code_min=-5, code_max=5)
        for sigma in (1e3, 1e12, 1e308):
            with self.subTest(sigma=sigma):
                probs = quantizer.code_probabilities(0.0, sigma)
                self.assertEqual(sorted(probs), list(range(-5, 6)))
                self.assertAlmostEqual(math.fsum(probs.values()), 1.0, delta=1e-12)
                self.assertAlmostEqual(
                    probs[-5], 0.5, delta=1e-2 if sigma == 1e3 else 1e-9
                )

    def test_wide_but_allowed_support_sums_to_one(self) -> None:
        """A support of about 300 codes is computed and sums to one."""
        probs = Quantizer(1.0).code_probabilities(0.0, 4.0)
        self.assertGreater(len(probs), 300)
        self.assertAlmostEqual(math.fsum(probs.values()), 1.0, delta=1e-12)


class LatentFitBoundsTests(unittest.TestCase):
    """``fit_latent`` refuses bounds that do not delimit a search interval."""

    CHAIN = GaussianQuantizedChain(AffineResponse(1.0), 1.0, Quantizer(1.0))

    def test_reversed_or_non_finite_bounds_are_refused(self) -> None:
        """Reversed, infinite and NaN bounds are refused by the name ``bounds``."""
        for bounds in (
            (5.0, -5.0),
            (-math.inf, math.inf),
            (0.0, math.inf),
            (math.nan, 1.0),
            (-1.0, math.nan),
        ):
            with self.subTest(bounds=bounds):
                with self.assertRaisesRegex(ValueError, "bounds"):
                    self.CHAIN.fit_latent([-1, 1], bounds)

    def test_wrong_length_bounds_are_refused(self) -> None:
        """A bounds tuple that is not a pair is refused by name."""
        with self.assertRaisesRegex(ValueError, "bounds"):
            self.CHAIN.fit_latent([-1, 1], (1.0,))  # type: ignore[arg-type]

    def test_symmetric_codes_give_the_symmetric_estimate(self) -> None:
        """Codes ``-1, 1`` are symmetric about zero, so the maximum is at zero."""
        for bounds in ((-5.0, 5.0), (-3.0, 7.0), (-0.5, 0.5)):
            with self.subTest(bounds=bounds):
                fit = self.CHAIN.fit_latent([-1, 1], bounds)
                self.assertAlmostEqual(fit.estimate, 0.0, delta=1e-6)

    def test_asymmetric_codes_give_a_stationary_estimate(self) -> None:
        """The log-likelihood at the estimate is not lower at a nearby point."""
        codes = [0, 0, 1, 0, 1, 1, 1]
        fit = self.CHAIN.fit_latent(codes, (-5.0, 5.0))
        for delta in (-1e-3, 1e-3):
            self.assertGreaterEqual(
                fit.log_likelihood,
                self.CHAIN.log_likelihood(codes, fit.estimate + delta),
            )
        self.assertGreater(fit.estimate, 0.0)
        self.assertLess(fit.estimate, 1.0)


class PolynomialInverseGuardTests(unittest.TestCase):
    """``PolynomialResponse.inverse`` names the true reason when it cannot invert."""

    def test_roots_of_a_parabola(self) -> None:
        """``1 + 2 q + q^2 / 2 = 3.5`` has the root ``-2 + sqrt(9) = 1``."""
        response = PolynomialResponse((1.0, 2.0, 0.5), (0.0, 5.0))
        self.assertAlmostEqual(response.inverse(3.5), 1.0, delta=1e-12)

    def test_invalid_grid_is_refused(self) -> None:
        """A grid that is not a positive integer is refused by name."""
        response = PolynomialResponse((0.0, 1.0), (0.0, 1.0))
        for grid in (0, -1, 2.5, True):
            with self.subTest(grid=grid):
                with self.assertRaisesRegex(ValueError, "grid"):
                    response.inverse(0.5, grid=grid)  # type: ignore[arg-type]
        self.assertAlmostEqual(response.inverse(0.5, grid=1), 0.5, delta=1e-12)

    def test_degenerate_range_is_refused(self) -> None:
        """An empty, reversed or non-finite calibrated range is refused by name."""
        for rng in ((0.5, 0.5), (2.0, 1.0), (0.0, math.inf), (math.nan, 1.0)):
            with self.subTest(valid_range=rng):
                response = PolynomialResponse((0.0, 1.0), rng)
                with self.assertRaisesRegex(ValueError, "valid_range"):
                    response.inverse(0.5)

    def test_constant_response_is_refused(self) -> None:
        """No coefficients, or only a constant, cannot be inverted."""
        for coefficients in ((), (3.0,), (3.0, 0.0, 0.0)):
            with self.subTest(coefficients=coefficients):
                response = PolynomialResponse(coefficients, (0.0, 1.0))
                with self.assertRaisesRegex(ValueError, "constant"):
                    response.inverse(3.0)

    def test_non_finite_coefficients_are_refused(self) -> None:
        """A NaN coefficient is refused by name."""
        response = PolynomialResponse((0.0, math.nan), (0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "coefficients"):
            response.inverse(0.5)


class InstrumentInputGuardTests(unittest.TestCase):
    """Non-finite and non-integer arguments are refused where they are given."""

    def test_exposure_operator_weights_must_be_finite(self) -> None:
        """NaN and infinite weights are refused."""
        for weights in ((math.nan,), (0.5, math.nan, 0.5), (math.inf, -math.inf)):
            with self.subTest(weights=weights):
                with self.assertRaisesRegex(ValueError, "weights"):
                    ExposureOperator(10, weights, 1)

    def test_exposure_operator_sizes_must_be_integers(self) -> None:
        """Float, boolean and string sizes are refused by name."""
        for field, kwargs in (
            ("n_input", {"n_input": 10.0, "weights": (1.0,), "stride": 1}),
            ("stride", {"n_input": 10, "weights": (1.0,), "stride": 1.5}),
            ("delay", {"n_input": 10, "weights": (1.0,), "stride": 1, "delay": 1.0}),
            ("n_input", {"n_input": True, "weights": (1.0,), "stride": 1}),
        ):
            with self.subTest(field=field, kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, field):
                    ExposureOperator(**kwargs)  # type: ignore[arg-type]

    def test_exposure_operator_still_averages(self) -> None:
        """Integer sizes and finite weights give the window means."""
        op = ExposureOperator(6, (0.5, 0.5), 2)
        self.assertEqual(op.apply([1.0, 3.0, 5.0, 7.0, 9.0, 11.0]), (2.0, 6.0, 10.0))

    def test_affine_covariance_closed_form(self) -> None:
        """``G Sigma G + var_b 1 1' + diag(var_e)`` for two sensors, by hand."""
        got = affine_observation_covariance(
            (1.0, 2.0), ((1.0, 0.5), (0.5, 2.0)), 0.1, (0.01, 0.02)
        )
        want = ((1.11, 1.1), (1.1, 8.12))
        for row, wrow in zip(got, want, strict=True):
            for a, b in zip(row, wrow, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-12)

    def test_affine_covariance_refuses_bad_arguments(self) -> None:
        """NaN variances, NaN gains and an asymmetric covariance are refused by name."""
        cov = ((1.0, 0.5), (0.5, 2.0))
        cases = (
            ("noise_variances", ((1.0, 2.0), cov, 0.1, (math.nan, 0.02))),
            ("noise_variances", ((1.0, 2.0), cov, 0.1, (0.01, math.inf))),
            ("gains", ((math.nan, 2.0), cov, 0.1, (0.01, 0.02))),
            (
                "input_covariance",
                ((1.0, 2.0), ((1.0, 0.5), (0.9, 2.0)), 0.1, (0.01, 0.02)),
            ),
            (
                "input_covariance",
                ((1.0, 2.0), ((1.0, math.nan), (math.nan, 2.0)), 0.1, (0.01, 0.02)),
            ),
        )
        for name, args in cases:
            with self.subTest(name=name, args=args):
                with self.assertRaisesRegex(ValueError, name):
                    affine_observation_covariance(*args)

    def test_backlash_refuses_non_finite_values(self) -> None:
        """A NaN or infinite width and a NaN input are refused."""
        for width in (math.nan, math.inf):
            with self.subTest(width=width):
                with self.assertRaisesRegex(ValueError, "width"):
                    Backlash(width, 0.0).run([1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "inputs"):
            Backlash(1.0, 0.0).run([1.0, math.nan])

    def test_backlash_closed_form(self) -> None:
        """With width 2 the output is ``max(x - 1, min(x + 1, y))``, by hand."""
        self.assertEqual(
            Backlash(2.0, 0.0).run([0.5, 3.0, 2.0, 1.0, 5.0]), (0.0, 2.0, 2.0, 2.0, 4.0)
        )

    def test_simulate_refuses_bad_arguments(self) -> None:
        """A bad ``noise_sd`` and a negative or non-integer ``n`` are refused."""
        import random

        base = GaussianQuantizedChain(AffineResponse(1.0), 1.0, Quantizer(1.0))
        with self.assertRaisesRegex(ValueError, "noise_sd"):
            GaussianQuantizedChain(AffineResponse(1.0), -1.0, Quantizer(1.0)).simulate(
                0.0, 3, random.Random(1)
            )
        with self.assertRaisesRegex(ValueError, "noise_sd"):
            GaussianQuantizedChain(
                AffineResponse(1.0), math.nan, Quantizer(1.0)
            ).simulate(0.0, 3, random.Random(1))
        for n in (-1, 2.5, True):
            with self.subTest(n=n):
                with self.assertRaisesRegex(ValueError, "n must"):
                    base.simulate(0.0, n, random.Random(1))  # type: ignore[arg-type]
        self.assertEqual(len(base.simulate(0.0, 4, random.Random(1))), 4)
        self.assertEqual(base.simulate(0.0, 0, random.Random(1)), ())


if __name__ == "__main__":
    unittest.main()
