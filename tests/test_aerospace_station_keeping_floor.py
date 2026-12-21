"""Tests for the least fuel that holds an unstable point.

References:
    [EQ-AERO-SKFLOOR-001], [EQ-AERO-SKFLOOR-002], [EQ-AERO-SKFLOOR-003].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.engineering.aerospace import (
    least_correction_rate,
    scheduled_correction_rate,
    unstable_deviation_error,
)


def reflected(edge: float, steps: int = 4000) -> float:
    """Return the cost of reflection at ``edge`` for unit rates by quadrature."""
    h = 2.0 * edge / steps
    total = 0.0
    for i in range(steps):
        x = -edge + (i + 0.5) * h
        total += math.exp(x * x - edge * edge) * h
    return 1.0 / total


class DeviationErrorTests(unittest.TestCase):
    """The steady error against filters that are run."""

    def test_filter_with_frequent_velocity_measurements(self) -> None:
        """A two-state filter along one unstable axis settles at the law."""
        k, sigma, step = 1.3, 0.4, 0.002
        c, s = math.cosh(k * step), math.sinh(k * step)
        a, b, d = 1e4, 0.0, 1e4  # position, mixed and velocity terms
        for _ in range(6000):
            a, b, d = (
                c * c * a + 2.0 * c * s / k * b + s * s / k**2 * d,
                k * c * s * a + (c * c + s * s) * b + c * s / k * d,
                k**2 * s * s * a + 2.0 * k * c * s * b + c * c * d,
            )
            gain = 1.0 / (d + sigma**2)
            a, b, d = a - b * b * gain, b * sigma**2 * gain, d * sigma**2 * gain
        law = unstable_deviation_error(k, velocity_noise=sigma * math.sqrt(step))
        self.assertAlmostEqual(math.sqrt(a) / law.deviation, 1.0, delta=0.003)
        self.assertAlmostEqual(
            law.deviation, sigma * math.sqrt(2.0 * step / k), delta=1e-15
        )

    def test_all_noises_satisfy_the_variance_equation(self) -> None:
        """The error integrates the variance equation to rest."""
        k, rp, rv, push = 0.7, 0.5, 0.2, 0.9
        variance, step = 3.0, 1e-3
        information = 1.0 / rp**2 + (k / rv) ** 2
        for _ in range(20000):
            variance += step * (
                2.0 * k * variance + push**2 - information * variance**2
            )
        law = unstable_deviation_error(
            k, position_noise=rp, velocity_noise=rv, disturbance=push
        )
        self.assertAlmostEqual(law.deviation, math.sqrt(variance), places=10)
        self.assertAlmostEqual(
            law.intensity, math.sqrt(2.0 * k * variance + push**2), places=10
        )

    def test_velocity_counts_as_position_over_the_growth_rate(self) -> None:
        """Both sensors give the same knowledge if the noises differ by the rate."""
        by_position = unstable_deviation_error(2.5, position_noise=0.3)
        by_velocity = unstable_deviation_error(2.5, velocity_noise=0.75)
        self.assertAlmostEqual(by_position.deviation, by_velocity.deviation, places=14)
        self.assertAlmostEqual(by_position.intensity, by_velocity.intensity, places=14)

    def test_invalid_input_is_refused(self) -> None:
        """Missing sensors and values outside the range are refused."""
        with self.assertRaisesRegex(ValueError, "is needed"):
            unstable_deviation_error(1.0)
        for rate, noise, push in (
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, -1.0),
            (math.inf, 1.0, 0.0),
            (1.0, math.nan, 0.0),
            (1.0, 1e-320, 0.0),
        ):
            with self.subTest(rate=rate, noise=noise), self.assertRaises(ValueError):
                unstable_deviation_error(rate, position_noise=noise, disturbance=push)


class CorrectionRateTests(unittest.TestCase):
    """The least fuel against quadrature, search and simulation."""

    def test_band_cost_by_quadrature(self) -> None:
        """The cost of a band is the stationary density at its edges."""
        for edge in (0.1, 0.6, 1.0, 2.0, 3.0):
            with self.subTest(edge=edge):
                rate = least_correction_rate(1.0, 1.0, response=1.0, band=edge).rate
                self.assertAlmostEqual(rate / reflected(edge), 1.0, delta=1e-5)

    def test_no_band_beats_the_best_one(self) -> None:
        """A scan of the band finds the same minimum in other units."""
        rate, walk, response = 0.3, 1.7, 0.4
        best = least_correction_rate(rate, walk, response=response)
        scan = [
            least_correction_rate(
                rate, walk, response=response, band=best.band * (0.05 + 0.01 * i)
            )
            for i in range(400)
        ]
        lowest = min(scan, key=lambda c: c.rate)
        self.assertAlmostEqual(lowest.band / best.band, 1.0, delta=0.011)
        self.assertAlmostEqual(lowest.rate / best.rate, 1.0, places=12)
        self.assertAlmostEqual(best.rate, rate * best.band / response, places=12)

    def test_narrow_and_wide_bands(self) -> None:
        """The two limits of the cost, on both sides of the change of method."""
        narrow = least_correction_rate(1.0, 1.0, response=1.0, band=1e-3).rate
        self.assertAlmostEqual(narrow * 2e-3, 1.0, delta=1e-5)
        wide = least_correction_rate(1.0, 1.0, response=1.0, band=1e6).rate
        self.assertAlmostEqual(wide / 1e6, 1.0, delta=1e-10)
        widest = least_correction_rate(1.0, 1.0, response=1.0, band=1e308).rate
        self.assertAlmostEqual(widest / 1e308, 1.0, delta=1e-10)
        below, above = (
            least_correction_rate(1.0, 1.0, response=1.0, band=6.0 + d).rate
            for d in (-1e-9, 1e-9)
        )
        self.assertAlmostEqual(below, above, delta=1e-8)

    def test_other_rules_need_more(self) -> None:
        """Simulated rules, also asymmetric and proportional ones, stay above."""
        rng = random.Random(608)
        step, count, root = 0.01, 200000, 0.1
        least = least_correction_rate(1.0, 1.0, response=1.0)
        edge = least.band

        def band(z: float) -> float:
            """Push back to the best edge."""
            return max(-edge, min(edge, z))

        def zero(z: float) -> float:
            """Push to zero at the best edge."""
            return z if abs(z) < edge else 0.0

        def lopsided(z: float) -> float:
            """Push back to edges at different distances."""
            return max(-0.4, min(1.4, z))

        def proportional(z: float) -> float:
            """Remove a fixed share at every step."""
            return z * (1.0 - 3.0 * step)

        cost = {}
        for rule in (band, zero, lopsided, proportional):
            z = total = 0.0
            for _ in range(count):
                z += z * step + root * rng.gauss(0.0, 1.0)
                goal = rule(z)
                total += abs(goal - z)
                z = goal
            cost[rule.__name__] = total / (count * step)
        # Steps of finite length make the band wider in effect by about 0.06.
        self.assertAlmostEqual(cost["band"], least.rate, delta=0.06)
        for name in ("zero", "lopsided", "proportional"):
            self.assertGreater(cost[name], 1.1 * least.rate)

    def test_invalid_rates_are_refused(self) -> None:
        """Values that are not finite and positive are refused."""
        for rate, walk, response, band in (
            (0.0, 1.0, 1.0, None),
            (1.0, 0.0, 1.0, None),
            (1.0, 1.0, 0.0, None),
            (1.0, 1.0, 1.0, 0.0),
            (1.0, math.nan, 1.0, None),
            (1.0, 1.0, 1e-320, None),
        ):
            with self.subTest(rate=rate, walk=walk), self.assertRaises(ValueError):
                least_correction_rate(rate, walk, response=response, band=band)


class ScheduleTests(unittest.TestCase):
    """Corrections to zero at equal intervals."""

    def test_simulated_schedule(self) -> None:
        """The mean size of simulated corrections agrees with the rate."""
        rng = random.Random(609)
        rate, walk, response, time = 0.5, 2.0, 0.25, 1.5
        steps, count = 50, 4000
        grow = math.exp(rate * time / steps)
        spread = walk * math.sqrt((grow * grow - 1.0) / (2.0 * rate))
        total = 0.0
        for _ in range(count):
            z = 0.0
            for _ in range(steps):
                z = grow * z + spread * rng.gauss(0.0, 1.0)
            total += abs(z) / response
        law = scheduled_correction_rate(rate, walk, response=response, interval=time)
        self.assertAlmostEqual(total / (count * time) / law.rate, 1.0, delta=0.05)

    def test_best_interval(self) -> None:
        """A scan of the interval finds the same minimum."""
        best = scheduled_correction_rate(0.2, 1.0, response=1.0)
        scan = [
            scheduled_correction_rate(
                0.2, 1.0, response=1.0, interval=best.interval * (0.05 + 0.01 * i)
            )
            for i in range(300)
        ]
        lowest = min(scan, key=lambda c: c.rate)
        self.assertAlmostEqual(lowest.interval / best.interval, 1.0, delta=0.011)
        self.assertAlmostEqual(lowest.rate / best.rate, 1.0, places=12)
        ratio = best.rate / least_correction_rate(0.2, 1.0, response=1.0).rate
        self.assertAlmostEqual(ratio, 1.517, delta=5e-4)

    def test_invalid_intervals_are_refused(self) -> None:
        """Intervals outside the range are refused."""
        for interval in (0.0, -1.0, 351.0, math.inf):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                scheduled_correction_rate(1.0, 1.0, response=1.0, interval=interval)


if __name__ == "__main__":
    unittest.main()
