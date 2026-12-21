"""Tests for the time of a collision-avoidance decision.

References:
    [EQ-AERO-AVOID-001], [EQ-AERO-AVOID-002], [EQ-AERO-AVOID-003],
    [EQ-AERO-AVOID-004].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.engineering.aerospace import (
    PredictionError,
    avoidance_correction,
    avoidance_decision_time,
    avoidance_policy,
    avoidance_residual_risk,
)

CASES = (
    (PredictionError(1.0, 1.0), 3.0, 0.0),
    (PredictionError(0.2, 1.0), 3.0, 2.0),
    (PredictionError(1.0, 0.0, 1.0), 3.0, 1.0),
    (PredictionError(1.0, 1.0, 0.3, 4), 2.0, 1.0),
    (PredictionError(0.0, 0.5, 0.1), 4.0, 0.3),
)


class DecisionTimeTests(unittest.TestCase):
    """The best time against searches and closed forms."""

    def test_no_time_on_a_grid_costs_less(self) -> None:
        """The minimum over a fine grid of times is at the returned time."""
        for error, sigmas, margin in CASES:
            best = avoidance_decision_time(error, sigmas, margin)
            grid = [best.time_left * 1.002**k for k in range(-2000, 2001)]
            costs = [avoidance_correction(t, error, sigmas, margin) for t in grid]
            self.assertGreaterEqual(min(costs), best.correction * (1.0 - 1e-12))
            self.assertEqual(costs.index(min(costs)), 2000)

    def test_closed_forms(self) -> None:
        """Drift alone gives ``a / b``; forcing alone ``(a^2 / 2 c)^(1/3)``."""
        for fixed, rate in ((1.0, 1.0), (50.0, 300.0), (1e-9, 1e12)):
            best = avoidance_decision_time(PredictionError(fixed, rate), 3.0)
            self.assertAlmostEqual(best.time_left * rate / fixed, 1.0, places=12)
        best = avoidance_decision_time(PredictionError(2.0, 0.0, 0.5), 1.0)
        self.assertAlmostEqual(best.time_left, 4.0 ** (1.0 / 3.0), places=12)

    def test_required_distance_grows_like_the_square_root(self) -> None:
        """At the best time the logarithmic slope of the distance is 1/2."""
        for error, sigmas, margin in CASES:
            t = avoidance_decision_time(error, sigmas, margin).time_left
            high = sigmas * error.std(t * 1.0001) + margin
            low = sigmas * error.std(t / 1.0001) + margin
            slope = math.log(high / low) / (2.0 * math.log(1.0001))
            self.assertAlmostEqual(slope, 0.5, places=7)

    def test_wrong_time_costs_the_stated_factor(self) -> None:
        """For drift alone, acting at ``y`` times the best time."""
        error = PredictionError(1.0, 2.0)
        best = avoidance_decision_time(error, 3.0)
        for y in (0.25, 0.5, 2.0, 3.0):
            cost = avoidance_correction(y * best.time_left, error, 3.0)
            self.assertAlmostEqual(cost / best.correction, 0.5 * (y + 1.0 / y), 12)

    def test_residual_risk_does_not_depend_on_the_time(self) -> None:
        """Without a margin every time leaves the same share of the risk."""
        error, sigmas, body = PredictionError(1.0, 0.7, 0.2), 3.0, 1e-3
        expected = 2.0 * (
            sigmas * math.exp(-0.5 * sigmas**2) / math.sqrt(2.0 * math.pi)
            + 0.5 * math.erfc(sigmas / math.sqrt(2.0))
        )
        for t in (0.3, 1.0, 4.0):
            std = error.std(t)
            distance = sigmas * std

            def hit(x: float, std: float = std) -> float:
                """Return the collision probability for a predicted miss."""
                scale = 1.0 / (std * math.sqrt(2.0))
                return 0.5 * (
                    math.erf((x + body) * scale) - math.erf((x - body) * scale)
                )

            step = 0.001 * std
            beyond = step * math.fsum(
                hit(distance + (i + 0.5) * step) for i in range(6000)
            )
            left = (2.0 * distance * hit(distance) + 2.0 * beyond) / (2.0 * body)
            self.assertAlmostEqual(left / expected, 1.0, places=5)

    def test_displacement_rate_does_not_move_the_time(self) -> None:
        """The rate only divides the cost."""
        error = PredictionError(1.0, 1.0, 0.2)
        one = avoidance_decision_time(error, 3.0, 1.0)
        two = avoidance_decision_time(error, 3.0, 1.0, displacement_rate=6.0)
        self.assertEqual(one.time_left, two.time_left)
        self.assertAlmostEqual(one.correction, 2.0 * two.correction, places=12)

    def test_invalid_input_is_refused(self) -> None:
        """Levels, exponents and the case without a best time."""
        with self.assertRaises(ValueError):
            avoidance_decision_time(PredictionError(0.0, 1.0), 3.0)
        with self.assertRaises(ValueError):
            avoidance_decision_time(PredictionError(1.0, 1.0), 0.0)
        with self.assertRaises(ValueError):
            avoidance_decision_time(PredictionError(1.0, 1.0), 3.0, -1.0)
        with self.assertRaises(TypeError):
            PredictionError(1.0, 1.0, 0.0, 2.5)  # type: ignore[arg-type]
        for levels in ((1.0, 0.0), (-1.0, 1.0), (1.0, 1.0, 0.0, 1)):
            with self.assertRaises(ValueError):
                PredictionError(*levels)
        with self.assertRaises(ValueError):
            PredictionError(1.0, 1.0, 1.0, 16).std(1e200)
        for error in (PredictionError(1e300, 1e-10), PredictionError(1e-300, 1e300)):
            with self.assertRaises(ValueError):
                avoidance_decision_time(error, 3.0)


class ExpectedCorrectionTests(unittest.TestCase):
    """The expected manoeuvre against independent computations."""

    def test_monte_carlo_of_a_uniform_miss_distance(self) -> None:
        """The mean shortfall over a wide uniform prior gives the formula."""
        rng = random.Random(5)
        error, sigmas, margin, t = PredictionError(1.0, 0.5, 0.1), 3.0, 2.0, 2.0
        distance = sigmas * error.std(t) + margin
        half_width = 1.5 * distance
        n = 200_000
        total = math.fsum(
            max(distance - abs(rng.uniform(-half_width, half_width)), 0.0)
            for _ in range(n)
        )
        simulated = total / n / (3.0 * t)
        formula = avoidance_correction(t, error, sigmas, margin) / (2.0 * half_width)
        self.assertLess(abs(simulated / formula - 1.0), 0.01)

    def test_displacement_rate_of_a_circular_orbit(self) -> None:
        """Relative orbit equations move the crossing by ``3 t dv``.

        A tangential impulse gives ``y = (4 sin(n t) / n - 3 t) dv``, checked
        here against an integration of the relative motion. At whole and half
        revolutions the factor is exactly three.
        """
        n, dv, steps = 1.3, 1.0, 4000
        for half_turns in (2, 3, 6):
            t = half_turns * math.pi / n
            h = t / steps
            state = [0.0, 0.0, 0.0, dv]

            def slope(s: list[float]) -> list[float]:
                return [
                    s[2],
                    s[3],
                    3.0 * n * n * s[0] + 2.0 * n * s[3],
                    -2.0 * n * s[2],
                ]

            for _ in range(steps):
                k1 = slope(state)
                k2 = slope([a + 0.5 * h * b for a, b in zip(state, k1, strict=True)])
                k3 = slope([a + 0.5 * h * b for a, b in zip(state, k2, strict=True)])
                k4 = slope([a + h * b for a, b in zip(state, k3, strict=True)])
                state = [
                    a + h / 6.0 * (p + 2.0 * q + 2.0 * r + s)
                    for a, p, q, r, s in zip(state, k1, k2, k3, k4, strict=True)
                ]
            self.assertAlmostEqual(-state[1] / (t * dv), 3.0, places=8)


def schedule(best: float, count: int = 24) -> list[float]:
    """Return times from six to a tenth of the best single time."""
    return [6.0 * best * (0.1 / 6.0) ** (k / (count - 1)) for k in range(count)]


class PolicyTests(unittest.TestCase):
    """Repeated decisions against a simulation and special cases."""

    def test_simulated_policy_has_the_stated_cost(self) -> None:
        """Simulated encounters cost the stated amount and end up safe."""
        rng = random.Random(7)
        for error, sigmas, margin in CASES[:3]:
            single = avoidance_decision_time(error, sigmas, margin)
            times = schedule(single.time_left)
            policy = avoidance_policy(times, error, sigmas, margin)
            stds = [error.std(t) for t in times]
            steps = [
                math.sqrt(a * a - b * b) for a, b in zip(stds, stds[1:], strict=False)
            ] + [0.0]
            required = sigmas * stds[-1] + margin
            wide = required + 5.0 * math.sqrt(stds[0] ** 2 - stds[-1] ** 2)
            total, squares, count = 0.0, 0.0, 60_000
            for _ in range(count):
                x, spent = rng.uniform(0.0, wide), 0.0
                for t, low, high, step in zip(
                    times, policy.lower, policy.upper, steps, strict=True
                ):
                    if low <= abs(x) < high:
                        spent += (high - abs(x)) / (3.0 * t)
                        x = math.copysign(high, x)
                    if step > 0.0:
                        x += rng.gauss(0.0, step)
                self.assertGreaterEqual(abs(x), required * (1.0 - 1e-12))
                total += spent
                squares += spent * spent
            mean = total / count
            noise = math.sqrt((squares / count - mean * mean) / count)
            stated = policy.correction / (2.0 * wide)
            self.assertLess(abs(mean - stated), 4.0 * noise + 0.003 * stated)
            self.assertLess(policy.correction, 0.95 * single.correction)

    def test_repeated_decisions_can_cost_more_than_one(self) -> None:
        """Answering every later prediction is not always cheaper."""
        error, sigmas, margin = CASES[3]
        single = avoidance_decision_time(error, sigmas, margin)
        policy = avoidance_policy(schedule(single.time_left), error, sigmas, margin)
        self.assertGreater(policy.correction, 1.05 * single.correction)

    def test_sparse_schedules_match_direct_integration(self) -> None:
        """Two far-apart times agree with a fine numerical integration."""
        for error, times in (
            (PredictionError(0.1, 1.0), (4.0, 0.12)),
            (PredictionError(1.0, 0.0, 1.0, 4), (5.0, 0.7)),
            (PredictionError(1.0, 1.0), (1.05, 1.0)),
        ):
            early, late = times
            policy = avoidance_policy(times, error, 3.0)
            required = 3.0 * error.std(late)
            spread = math.sqrt(error.std(early) ** 2 - error.std(late) ** 2)
            root = spread * math.sqrt(2.0 * math.pi)
            fine = required / 400.0
            nodes = [(k + 0.5) * fine - required for k in range(800)]

            def wait(
                x: float,
                nodes: list[float] = nodes,
                spread: float = spread,
                scale: float = fine / root / late,
                required: float = required,
            ) -> float:
                return scale * math.fsum(
                    (required - abs(z)) * math.exp(-0.5 * ((z - x) / spread) ** 2)
                    for z in nodes
                )

            step = (required + 6.0 * spread) / 500.0
            cost = [wait((i + 0.5) * step) for i in range(501)]
            for i in range(499, -1, -1):
                cost[i] = min(cost[i], cost[i + 1] + step / early)
            expected = 2.0 * step * math.fsum(cost[:500]) / 3.0
            self.assertAlmostEqual(policy.correction / expected, 1.0, delta=2e-3)

    def test_stated_cost_is_stable_under_refinement(self) -> None:
        """Doubling the grid changes the cost by less than 0.2 percent."""
        for error, sigmas, margin in CASES[:3]:
            for times in (schedule(1.0, 9), [3.94, 0.686, 0.119]):
                coarse = avoidance_policy(times, error, sigmas, margin, grid=200)
                fine = avoidance_policy(times, error, sigmas, margin, grid=400)
                ratio = coarse.correction / fine.correction
                self.assertAlmostEqual(ratio, 1.0, delta=2e-3)

    def test_one_time_is_the_single_decision(self) -> None:
        """With one decision the cost is the closed form."""
        for error, sigmas, margin in CASES:
            policy = avoidance_policy([1.7], error, sigmas, margin)
            single = avoidance_correction(1.7, error, sigmas, margin)
            self.assertAlmostEqual(policy.correction / single, 1.0, places=5)

    def test_near_a_direct_hit_it_waits_early(self) -> None:
        """Some early lower threshold is positive; the last one is zero."""
        error, sigmas, margin = CASES[0]
        policy = avoidance_policy(schedule(1.0), error, sigmas, margin)
        waits = [
            low > 0.1 * high
            for low, high in zip(policy.lower, policy.upper, strict=True)
        ]
        self.assertTrue(any(waits[: len(waits) // 2]))
        self.assertEqual(policy.lower[-1], 0.0)
        self.assertAlmostEqual(policy.upper[-1], sigmas * error.std(0.1), places=12)

    def test_more_decisions_never_cost_more(self) -> None:
        """Adding decision times lowers the cost, within the grid error."""
        error, sigmas, margin = CASES[1]
        times = schedule(0.75, 25)
        few = avoidance_policy(times[::4], error, sigmas, margin).correction
        many = avoidance_policy(times, error, sigmas, margin).correction
        self.assertLess(many, few)

    def test_equal_errors_at_two_times(self) -> None:
        """Without new information the earlier, cheaper time is used."""
        error = PredictionError(1.0, 1e-20)
        policy = avoidance_policy([2.0, 1.0], error, 3.0)
        single = avoidance_correction(2.0, error, 3.0)
        self.assertAlmostEqual(policy.correction / single, 1.0, places=5)

    def test_invalid_schedule_is_refused(self) -> None:
        """The times must decrease and the grid must be usable."""
        error = PredictionError(1.0, 1.0)
        for times in ([], [1.0, 1.0], [1.0, 2.0], [1.0, 0.0]):
            with self.assertRaises(ValueError):
                avoidance_policy(times, error, 3.0)
        with self.assertRaises(ValueError):
            avoidance_policy([1.0], error, 3.0, grid=10)


class ResidualRiskTests(unittest.TestCase):
    """The fraction of the collision probability left by one decision."""

    def test_normal_law(self) -> None:
        """Three sigmas leave ``2 (3 phi(3) + Phi(-3))``."""
        density = math.exp(-4.5) / math.sqrt(2.0 * math.pi)
        expected = 2.0 * (3.0 * density + 0.5 * math.erfc(3.0 / math.sqrt(2.0)))
        self.assertAlmostEqual(avoidance_residual_risk(3.0), expected, places=14)

    def test_cauchy_law(self) -> None:
        """One degree of freedom has a closed form, also with a scale."""
        for n in (0.5, 3.0, 40.0):
            expected = 2.0 / math.pi * (n / (1.0 + n * n) + math.atan(1.0 / n))
            for scale in (1.0, 0.58):
                value = avoidance_residual_risk(n * scale, freedom=1.0, scale=scale)
                self.assertAlmostEqual(value, expected, places=12)

    def test_simulated_heavy_tails(self) -> None:
        """Hits of a small body counted over uniform misses, at two times."""
        rng = random.Random(12)
        n, scale, body = 2.0, 0.7, 0.1
        for deviation in (1.0, 2.5):
            width, count, hits = 30.0 * deviation, 300_000, 0
            for _ in range(count):
                miss = rng.uniform(-width, width)
                error = rng.gauss(0.0, 1.0) / math.sqrt(rng.expovariate(1.0))
                seen = miss + scale * deviation * error
                if abs(seen) < n * deviation:
                    miss += math.copysign(n * deviation, seen) - seen
                hits += abs(miss) < body * deviation
            left = hits * 30.0 / body / count
            expected = avoidance_residual_risk(n, freedom=2.0, scale=scale)
            self.assertAlmostEqual(left / expected, 1.0, delta=0.2)

    def test_invalid_input_is_refused(self) -> None:
        """Arguments must be positive and finite."""
        for call in (
            lambda: avoidance_residual_risk(0.0),
            lambda: avoidance_residual_risk(3.0, freedom=0.0),
            lambda: avoidance_residual_risk(3.0, scale=-1.0),
            lambda: avoidance_residual_risk(math.inf),
        ):
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
