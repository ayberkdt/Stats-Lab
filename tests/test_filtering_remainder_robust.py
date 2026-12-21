"""Tests for measurement updates that allow a nonlinear remainder.

Expected values come from independent routes: a grid search over the gain of
the worst-case error, adversarial ensembles built in this file, the ordinary
Kalman update when there is no remainder, and simulated range measurements.

References:
    [EQ-FILT-REM-001], [EQ-FILT-REM-002], [EQ-FILT-REM-003].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.inverse.filtering import (
    gaussian_remainder_bound,
    remainder_robust_gain,
    remainder_robust_update,
)


def worst_case(q: float, noise: float, b: float, g: float) -> float:
    """Return the largest mean-square error for the gain ``g``."""
    spread = abs(1.0 - g) * math.sqrt(q) + abs(g) * math.sqrt(b)
    return spread * spread + g * g * noise


def range_ensemble(
    cross: float, noise: float, count: int
) -> list[tuple[float, float, float]]:
    """Return (radial error, cross-range error, innovation) at range 1000."""
    rng = random.Random(5)
    out = []
    for _ in range(count):
        radial, side = rng.gauss(0.0, 1.0), rng.gauss(0.0, cross)
        value = math.hypot(1000.0 + radial, side) - 1000.0
        out.append((radial, side, value + math.sqrt(noise) * rng.gauss(0.0, 1.0)))
    return out


class GainTests(unittest.TestCase):
    """The scalar law."""

    def test_no_gain_on_a_grid_is_better(self) -> None:
        """The gain attains the grid minimum of the worst case."""
        rng = random.Random(2)
        for _ in range(100):
            q, noise = 10 ** rng.uniform(-2, 2), 10 ** rng.uniform(-3, 2)
            b = q * rng.uniform(0.0, 1.4) ** 2
            choice = remainder_robust_gain(q, noise, b)
            attained = worst_case(q, noise, b, choice.gain)
            best = min(worst_case(q, noise, b, -1.0 + 0.002 * i) for i in range(2001))
            self.assertLessEqual(attained, best * (1.0 + 1e-12))
            self.assertAlmostEqual(choice.guaranteed_variance / attained, 1.0, places=9)

    def test_extreme_noise_returns_the_prior(self) -> None:
        """A useless sensor leaves the prior variance, without overflow."""
        choice = remainder_robust_gain(1e-300, 1e300, 0.0)
        self.assertEqual(choice.guaranteed_variance, 1e-300)
        self.assertEqual(choice.gain, 0.0)

    def test_threshold_does_not_depend_on_noise(self) -> None:
        """Just below the prior variance it helps, at it nothing does."""
        for noise in (0.0, 1e-3, 1.0, 1e3):
            below = remainder_robust_gain(2.0, noise, 1.9)
            self.assertTrue(below.usable)
            self.assertLess(below.guaranteed_variance, 2.0)
            at = remainder_robust_gain(2.0, noise, 2.0)
            self.assertFalse(at.usable)
            self.assertEqual((at.gain, at.guaranteed_variance), (0.0, 2.0))

    def test_without_remainder_it_is_the_kalman_gain(self) -> None:
        """For ``b = 0`` the gain is ``q / (q + R)``."""
        choice = remainder_robust_gain(3.0, 1.5, 0.0)
        self.assertAlmostEqual(choice.gain, 2.0 / 3.0, places=14)
        self.assertAlmostEqual(choice.guaranteed_variance, 1.0, places=14)

    def test_equivalent_to_an_inflated_noise(self) -> None:
        """The guaranteed error is a Kalman one with noise ``R / (1 - c)^2``."""
        q, noise, b = 4.0, 6.0, 1.0
        inflated = noise / (1.0 - math.sqrt(b / q)) ** 2
        self.assertAlmostEqual(
            remainder_robust_gain(q, noise, b).guaranteed_variance,
            q * inflated / (q + inflated),
            places=12,
        )

    def test_invalid_levels_are_refused(self) -> None:
        """A zero prior or a negative level raises ``ValueError``."""
        for levels in ((0.0, 1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, -1.0)):
            with self.assertRaises(ValueError):
                remainder_robust_gain(*levels)


class UpdateTests(unittest.TestCase):
    """The state update and its covariance bound."""

    def test_range_measurement_keeps_the_bound_where_the_ekf_fails(self) -> None:
        """At 1000 range and 20 or 50 cross-range deviation the EKF is wrong."""
        noise = 0.01
        for cross in (20.0, 50.0):
            covariance = ((1.0, 0.0), (0.0, cross * cross))
            b = gaussian_remainder_bound(1.0 / 990.0, ((cross * cross,),))
            ensemble = range_ensemble(cross, noise, 20000)
            true = [0.0, 0.0]
            bound = 0.0
            for radial, _, value in ensemble:
                update = remainder_robust_update(
                    (0.0, 0.0), covariance, (1.0, 0.0), value, noise, b
                )
                bound = update.covariance[0][0]
                true[0] += (radial - update.mean[0]) ** 2
                true[1] += (radial - value / (1.0 + noise)) ** 2
            claimed = noise / (1.0 + noise)
            self.assertLess(true[0] / len(ensemble), 1.03 * bound)
            self.assertLessEqual(true[0] / len(ensemble), 1.03)
            self.assertGreater(true[1] / len(ensemble), 10.0 * claimed)
        # At 50 the ordinary update is worse than no measurement at all.
        self.assertGreater(true[1] / len(ensemble), 2.0)
        self.assertFalse(update.usable)

    def test_bound_holds_in_every_direction_for_adversarial_remainders(self) -> None:
        """Remainders linear in the error, of the allowed size, stay bounded."""
        rng = random.Random(9)
        for _ in range(300):
            n = rng.choice((1, 2, 3))
            a = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)]
            p = [
                [sum(a[i][k] * a[j][k] for k in range(n)) for j in range(n)]
                for i in range(n)
            ]
            h = [rng.gauss(0, 1) for _ in range(n)]
            q = sum(h[i] * p[i][j] * h[j] for i in range(n) for j in range(n))
            b, noise = q * rng.uniform(0.0, 0.95) / n, rng.uniform(0.01, 2.0)
            update = remainder_robust_update([0.0] * n, p, h, 0.0, noise, b)
            self.assertTrue(update.usable)
            for _ in range(10):
                c = [rng.gauss(0, 1) for _ in range(n)]
                size = sum(c[i] * p[i][j] * c[j] for i in range(n) for j in range(n))
                c = [value * math.sqrt(b / size) for value in c]
                # error = (I - K (h + c)) e - K v
                m = [
                    [(i == j) - update.gain[i] * (h[j] + c[j]) for j in range(n)]
                    for i in range(n)
                ]
                d = [rng.gauss(0, 1) for _ in range(n)]
                t = [sum(d[i] * m[i][j] for i in range(n)) for j in range(n)]
                true = sum(t[i] * p[i][j] * t[j] for i in range(n) for j in range(n))
                true += noise * sum(d[i] * update.gain[i] for i in range(n)) ** 2
                bound = sum(
                    d[i] * update.covariance[i][j] * d[j]
                    for i in range(n)
                    for j in range(n)
                )
                self.assertLessEqual(true, bound * (1.0 + 1e-9) + 1e-12)

    def test_one_state_gives_the_scalar_law(self) -> None:
        """With one state the update is the minimax gain and its error."""
        rng = random.Random(4)
        for _ in range(200):
            q, noise = 10 ** rng.uniform(-2, 2), 10 ** rng.uniform(-3, 2)
            b, h = q * rng.uniform(0.01, 1.2) ** 2, rng.choice((-2.0, 0.5))
            choice = remainder_robust_gain(q, noise, b)
            update = remainder_robust_update(
                (0.0,), ((q / h**2,),), (h,), 1.0, noise, b
            )
            self.assertEqual(update.usable, choice.usable)
            self.assertAlmostEqual(update.gain[0] * h, choice.gain, places=6)
            self.assertAlmostEqual(
                update.covariance[0][0] * h**2 / choice.guaranteed_variance,
                1.0,
                places=9,
            )

    def test_no_split_on_a_grid_has_a_smaller_determinant(self) -> None:
        """The split minimises the determinant and never exceeds the prior one."""
        p, h = ((4.0, 1.0), (1.0, 9.0)), (1.0, 0.5)
        q, prior = 7.25, 35.0
        for noise in (0.01, 1.0, 100.0):
            for b in (1e-6, 0.1, 1.0, 3.5):
                update = remainder_robust_update((0.0, 0.0), p, h, 0.0, noise, b)
                (a, c), (_, d) = update.covariance
                grid = []
                for i in range(1, 1000):
                    x = i / 1000
                    r = b / x + noise
                    grid.append(prior * r / ((1 - x) * q + (1 - x) ** 2 * r))
                self.assertLessEqual(a * d - c * c, min(grid) * (1.0 + 1e-9))
                self.assertLess(a * d - c * c, prior)
            refused = remainder_robust_update((0.0, 0.0), p, h, 0.0, noise, 3.7)
            self.assertFalse(refused.usable)

    def test_without_remainder_it_is_the_kalman_update(self) -> None:
        """For ``b = 0`` the textbook update comes back."""
        update = remainder_robust_update(
            (1.0, 2.0), ((2.0, 1.0), (1.0, 3.0)), (1.0, 0.0), 0.5, 2.0, 0.0
        )
        for value, expected in zip(update.mean, (1.25, 2.125), strict=True):
            self.assertAlmostEqual(value, expected, places=14)
        for row, reference in zip(
            update.covariance, ((1.0, 0.5), (0.5, 2.75)), strict=True
        ):
            for value, expected in zip(row, reference, strict=True):
                self.assertAlmostEqual(value, expected, places=14)

    def test_gaussian_bound_matches_simulation_of_a_sphere(self) -> None:
        """For ``r = L |e|^2 / 2`` the bound is the exact mean square."""
        rng = random.Random(1)
        total, count = 0.0, 60000
        for _ in range(count):
            e2 = rng.gauss(0, 1) ** 2 + 4.0 * rng.gauss(0, 1) ** 2
            total += (0.5 * 0.3 * e2) ** 2
        self.assertAlmostEqual(
            gaussian_remainder_bound(0.3, ((1.0, 0.0), (0.0, 4.0))) / (total / count),
            1.0,
            delta=0.05,
        )

    def test_invalid_input_is_refused(self) -> None:
        """Mismatched shapes, asymmetry and blind directions are refused."""
        good = ((1.0, 0.0), (0.0, 1.0))
        with self.assertRaises(ValueError):
            remainder_robust_update((0.0,), good, (1.0, 0.0), 0.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            remainder_robust_update((0.0, 0.0), good, (1.0,), 0.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            remainder_robust_update((0.0, 0.0), good, (0.0, 0.0), 0.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            remainder_robust_update(
                (0.0, 0.0), ((1.0, 1.0), (0.0, 1.0)), (1.0, 0.0), 0.0, 1.0, 0.0
            )
        with self.assertRaises(ValueError):
            gaussian_remainder_bound(-1.0, good)


if __name__ == "__main__":
    unittest.main()
