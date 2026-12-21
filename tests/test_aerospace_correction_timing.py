"""Tests for the interval of least orbit-correction cost.

Expected values come from independent routes: a Monte Carlo simulation of the
unstable coordinate written in this file, a grid search over the interval, a
fixed-point iteration for the closed form and the iterated variance of an
optimal filter.

References:
    [EQ-AERO-CORR-001], [EQ-AERO-CORR-002], [EQ-AERO-CORR-003].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.engineering.aerospace import (
    CorrectionNoise,
    correction_rate,
    filtered_correction_rate,
    optimal_correction_interval,
)


def simulate(u: float, noise: CorrectionNoise, paths: int, steps: int) -> float:
    """Return the root-mean-square correction for a unit growth rate."""
    rng = random.Random(11)
    growth = math.exp(u)
    forcing = math.sqrt(noise.process_density * (growth**2 - 1.0) / 2.0)
    total, count = 0.0, 0
    for _ in range(paths):
        x = 0.0
        for step in range(steps):
            x = growth * x + forcing * rng.gauss(0.0, 1.0)
            command = -(x + noise.navigation_std * rng.gauss(0.0, 1.0))
            x += command * (1.0 + noise.execution_error * rng.gauss(0.0, 1.0))
            x += noise.execution_std * rng.gauss(0.0, 1.0)
            if step >= 5:
                total += command * command
                count += 1
    return math.sqrt(total / count)


class CorrectionRateTests(unittest.TestCase):
    """The steady cost against simulation."""

    def test_matches_simulation(self) -> None:
        """The formula and 80 000 simulated manoeuvres agree within 2 %."""
        cases = (
            (0.8, CorrectionNoise(1.0)),
            (1.2, CorrectionNoise(1.0, 2.0, 0.5)),
            (1.0, CorrectionNoise(0.0, 1.0)),
            (0.9, CorrectionNoise(1.0, 0.0, 0.0, 0.1)),
        )
        for u, noise in cases:
            simulated = simulate(u, noise, 2000, 45) / u
            self.assertAlmostEqual(
                correction_rate(u, 1.0, noise) / simulated, 1.0, delta=0.02
            )

    def test_unbounded_when_execution_error_wins(self) -> None:
        """The cost is infinite once ``h e^u`` reaches one."""
        noise = CorrectionNoise(1.0, execution_error=0.2)
        limit = -math.log(0.2)
        self.assertTrue(math.isfinite(correction_rate(0.99 * limit, 1.0, noise)))
        self.assertEqual(correction_rate(1.01 * limit, 1.0, noise), math.inf)

    def test_time_and_amplitude_units_scale_out(self) -> None:
        """Rescaling time and the coordinate rescales the rate exactly."""
        base = correction_rate(1.3, 1.0, CorrectionNoise(1.0, 0.7, 0.2, 0.05))
        day, unit = 23.0, 1e-3
        scaled = CorrectionNoise(unit, 0.7 * unit**2 / day, 0.2 * unit, 0.05)
        self.assertAlmostEqual(
            correction_rate(1.3 * day, 1.0 / day, scaled) / (base * unit / day),
            1.0,
            places=12,
        )

    def test_invalid_input_is_refused(self) -> None:
        """Non-positive times and rates and invalid noise raise ``ValueError``."""
        noise = CorrectionNoise(1.0)
        with self.assertRaises(ValueError):
            correction_rate(0.0, 1.0, noise)
        with self.assertRaises(ValueError):
            correction_rate(1.0, -1.0, noise)
        with self.assertRaises(ValueError):
            optimal_correction_interval(0.0, noise)
        with self.assertRaises(ValueError):
            CorrectionNoise(-1.0)
        with self.assertRaises(ValueError):
            CorrectionNoise(0.0)
        with self.assertRaises(ValueError):
            CorrectionNoise(1.0, execution_error=1.0)


class OptimalIntervalTests(unittest.TestCase):
    """The best interval, its window and the one-e-folding rule."""

    def test_matches_grid_search(self) -> None:
        """No interval on a fine grid costs less."""
        for noise in (
            CorrectionNoise(1.0),
            CorrectionNoise(0.0, 1.0),
            CorrectionNoise(1.0, 3.0, 0.3, 0.05),
            CorrectionNoise(1.0, execution_error=0.4),
            CorrectionNoise(0.0, 1.0, execution_error=0.9),
        ):
            best = optimal_correction_interval(1.0, noise)
            grid = [k * 1e-3 for k in range(1, 3000)]
            values = [correction_rate(u, 1.0, noise) for u in grid]
            self.assertLessEqual(best.rate, min(values) * (1.0 + 1e-12))
            self.assertAlmostEqual(
                best.efolds, grid[values.index(min(values))], delta=2e-3
            )

    def test_navigation_noise_alone_is_a_fixed_point(self) -> None:
        """``u = 1 + e^(-2u)``, whatever the noise level and the growth rate."""
        u = 1.0
        for _ in range(200):
            u = 1.0 + math.exp(-2.0 * u)
        for sigma, rate in ((1.0, 1.0), (1e-6, 1.0 / 23.0), (50.0, 3.0)):
            best = optimal_correction_interval(rate, CorrectionNoise(sigma))
            self.assertAlmostEqual(best.efolds, u, places=12)
            self.assertAlmostEqual(best.interval * rate, u, places=12)

    def test_window_and_two_percent_rule(self) -> None:
        """Random additive mixtures stay in the window and within 2 %."""
        rng = random.Random(3)
        for _ in range(500):
            levels = [10.0 ** rng.uniform(-3.0, 3.0) for _ in range(3)]
            best = optimal_correction_interval(1.0, CorrectionNoise(*levels))
            self.assertGreaterEqual(best.efolds, 0.79)
            self.assertLessEqual(best.efolds, 1.11)
            self.assertGreaterEqual(best.one_efold_excess, -1e-12)
            self.assertLessEqual(best.one_efold_excess, 0.02)

    def test_extreme_scales_give_the_limit_or_a_value_error(self) -> None:
        """Long intervals stay accurate; levels out of range are refused."""
        rate = correction_rate(400.0, 1.0, CorrectionNoise(1.0))
        self.assertAlmostEqual(math.log(rate), 400.0 - math.log(400.0), places=10)
        self.assertEqual(correction_rate(800.0, 1.0, CorrectionNoise(1.0)), math.inf)
        self.assertEqual(filtered_correction_rate(1000.0, 1.0, 1.0), math.inf)
        self.assertEqual(filtered_correction_rate(1000.0, 1.0, 0.0), 0.0)
        for level in (1e200, 1e-200):
            noise = CorrectionNoise(level)
            with self.assertRaises(ValueError):
                correction_rate(1.0, 1.0, noise)
            with self.assertRaises(ValueError):
                optimal_correction_interval(1.0, noise)

    def test_nearly_useless_manoeuvres_keep_a_stationary_interval(self) -> None:
        """Close to ``h = 1`` the best interval is two thirds of the stable range.

        With ``u`` and the range ``c`` small the squared cost is proportional
        to ``1 / (u^2 (c - u))``, least at ``u = 2 c / 3``, for fixed noise.
        """
        noise = CorrectionNoise(0.0, 0.0, 1.0, 1.0 - 1e-9)
        best = optimal_correction_interval(1.0, noise)
        limit = -math.log(noise.execution_error)
        self.assertAlmostEqual(best.efolds / limit, 2.0 / 3.0, places=7)

    def test_no_random_schedule_beats_the_floor(self) -> None:
        """Any gaps in accumulated growth cost at least the best rate."""
        rng = random.Random(6)
        floor = optimal_correction_interval(1.0, CorrectionNoise(1.0)).rate
        for _ in range(500):
            gaps = [rng.uniform(0.05, 4.0) for _ in range(rng.randint(1, 12))]
            total = math.fsum(math.sqrt(math.exp(2.0 * u) + 1.0) for u in gaps)
            self.assertGreaterEqual(total, floor * math.fsum(gaps) * (1.0 - 1e-12))

    def test_execution_error_only_shortens(self) -> None:
        """The best interval decreases with the proportional error."""
        for density in (0.0, 1.0, 100.0):
            previous = math.inf
            for error in (0.0, 0.02, 0.1, 0.3, 0.6, 0.95):
                noise = CorrectionNoise(1.0, density, execution_error=error)
                best = optimal_correction_interval(1.0, noise).efolds
                self.assertLess(best, previous)
                previous = best

    def test_one_efold_excess_is_infinite_past_the_limit(self) -> None:
        """With a 40 % error one e-folding time is not a stable interval."""
        noise = CorrectionNoise(1.0, execution_error=0.4)
        self.assertEqual(
            optimal_correction_interval(1.0, noise).one_efold_excess, math.inf
        )


class FilteredRateTests(unittest.TestCase):
    """The filtered cost against the iterated filter variance."""

    def test_matches_iterated_filter_variance(self) -> None:
        """Iterate the variance; the correction is what the fix removes."""
        for u in (0.1, 0.7, 1.6):
            growth2, posterior, prior = math.exp(2.0 * u), 1.0, 1.0
            for _ in range(500):
                prior = growth2 * posterior
                posterior = prior / (prior + 1.0)
            self.assertAlmostEqual(
                filtered_correction_rate(u, 1.0, 1.0),
                math.sqrt(prior - posterior) / u,
                places=10,
            )

    def test_floor_and_monotone(self) -> None:
        """The rate increases with the interval and stays above ``2 s L``."""
        previous = 2.0 * 0.5 * 3.0
        for time in (1e-4, 0.01, 0.1, 0.5, 1.0):
            value = filtered_correction_rate(time, 3.0, 0.5)
            self.assertGreater(value, previous)
            previous = value

    def test_invalid_input_is_refused(self) -> None:
        """A zero interval or a negative deviation raises ``ValueError``."""
        with self.assertRaises(ValueError):
            filtered_correction_rate(0.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            filtered_correction_rate(1.0, 1.0, -1.0)


if __name__ == "__main__":
    unittest.main()
