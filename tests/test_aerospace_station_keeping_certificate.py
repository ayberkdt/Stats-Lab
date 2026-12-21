"""Tests for the checked bounds of station-keeping fuel.

References:
    [EQ-AERO-SKCERT-001], [EQ-AERO-SKCERT-002].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.engineering.aerospace import (
    certified_fuel_ceiling,
    certified_fuel_floor,
    enclose_scaled_orbit,
    finite_time_fuel_floor,
    orbit_correction_bounds,
)

EDGE = 0.9241388730045918


def dawson(x: float) -> float:
    """Return the Dawson function by its series."""
    term, total = x, x
    for k in range(1, 80):
        term *= x * x / k
        total += term / (2 * k + 1)
    return math.exp(-x * x) * total


def constant_proposal(pieces: int, factor: float, last: float = 1.5):
    """Return knots and the slope ``2 b D(x)``, one beyond the edge, times a factor."""

    def slope(x: float) -> float:
        return factor * (1.0 if x >= EDGE else 2.0 * EDGE * dawson(x))

    inner = [EDGE * i / pieces for i in range(pieces + 1)]
    knots = [*inner, *(EDGE + (last - EDGE) * i / 4 for i in range(1, 5))]
    row = [0.0]
    for a, b in zip(knots, knots[1:], strict=False):
        # The middle coefficient that gives the value halfway.
        middle = 2.0 * slope(0.5 * (a + b)) - 0.5 * (slope(a) + slope(b))
        row += [middle, slope(b)]
    return knots, row


class EnclosureTests(unittest.TestCase):
    """The scaled orbit against known cases."""

    def test_constant_coefficients(self) -> None:
        """The clock runs with the growth and the price is ``sqrt(s^2 / l) / c``."""
        orbit = enclose_scaled_orbit([2.0, 1.0], [0.5] * 2, [3.0] * 2, [0.7] * 2)
        price = 3.0 / math.sqrt(0.5) / 0.7
        self.assertEqual(len(orbit.widths), 16)
        for (a, b), (c, d) in zip(orbit.widths, orbit.prices, strict=True):
            self.assertLessEqual(a, b)
            self.assertLess(b - a, 1e-12)
            self.assertLessEqual(c, price)
            self.assertLessEqual(price, d)
            self.assertLess(d - c, 0.1 * price)
        self.assertAlmostEqual(sum(w[0] for w in orbit.widths), 1.5, places=12)
        self.assertEqual(set(orbit.drift) | set(orbit.noise), {(1.0, 1.0)})

    def test_part_without_noise_takes_no_time(self) -> None:
        """The clock stands still where nothing new is learned."""
        orbit = enclose_scaled_orbit(
            [1.0, 1.0], [0.5, 0.5], [1.0, 0.0], [1.0, 1.0], steps=2
        )
        self.assertEqual(orbit.widths[2:], ((0.0, 0.0), (0.0, 0.0)))
        self.assertAlmostEqual(sum(w[0] for w in orbit.widths), 1.0, places=12)

    def test_price_waits_over_a_part_without_response(self) -> None:
        """Without a response the price is that of the next chance."""
        orbit = enclose_scaled_orbit(
            [1.0, 1.0], [0.5, 0.5], [1.0, 1.0], [0.0, 2.0], steps=1
        )
        # Before the wait the same velocity change moves the deviation less.
        size = math.sqrt(1.0 / 0.5)
        self.assertLessEqual(orbit.prices[0][0], size / 2.0)
        self.assertGreaterEqual(orbit.prices[0][1], size / 2.0 * math.exp(0.5) - 1e-9)

    def test_wider_coefficients_give_wider_enclosures(self) -> None:
        """An enclosure for intervals contains the one for the middle."""
        args = ([1.0, 0.5, 0.7], [0.3, -0.1, 0.6], [1.0, 2.0, 0.5], [1.0, 0.2, 0.7])
        exact = enclose_scaled_orbit(*args)
        wide = enclose_scaled_orbit(
            args[0],
            *([(v - 0.01, v + 0.01) for v in part] for part in args[1:]),
        )
        for a, b in zip(exact.prices, wide.prices, strict=True):
            self.assertLessEqual(b[0], a[0])
            self.assertLessEqual(a[1], b[1])
        for part in (wide.drift, wide.noise):
            for low, high in part:
                self.assertLess(low, 1.0)
                self.assertGreater(high, 1.0)

    def test_arguments_outside_the_range(self) -> None:
        """Each case has no valid scaled form."""
        one = [1.0]
        for args in (
            ([], [], [], []),
            (one, one, one, [1.0, 1.0]),
            ([0.0], one, one, one),
            (one, [0.0], one, one),
            (one, [-0.1], one, one),
            (one, [(-0.1, 0.5)], one, one),
            (one, one, [0.0], one),
            (one, one, one, [0.0]),
            (one, one, [-1.0], one),
            (one, one, one, [(2.0, 1.0)]),
            (one, one, one, [math.nan]),
            (one, [400.0], one, one),
            (one, one, [1e200], one),
            (one, one, one, [1e-200]),
            ([1.0, 1.0], [(0.4, 0.6), 1.0], [0.0, 1.0], [1.0, 1.0]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                enclose_scaled_orbit(*args)
        with self.assertRaises(ValueError):
            enclose_scaled_orbit(one, one, one, one, steps=0)


class CertificateTests(unittest.TestCase):
    """The checks accept good proposals and refuse bad ones."""

    def setUp(self) -> None:
        """Use a constant orbit, whose least fuel is known."""
        self.orbit = enclose_scaled_orbit([1.0], [1.0], [1.0], [1.0], steps=40)
        low = min(p[0] for p in self.orbit.prices)
        high = max(p[1] for p in self.orbit.prices)
        self.low, self.high = low * (1 - 1e-12), high * (1 + 1e-12)

    def test_bounds_enclose_the_known_least_fuel(self) -> None:
        """The two bounds hold the value of ADR-0608 and are close to it."""
        knots, row = constant_proposal(24, self.low * (1 - 2e-3))
        floor = certified_fuel_floor(self.orbit, [0], knots, [row, row])
        knots, row = constant_proposal(24, self.high)
        ceiling = certified_fuel_ceiling(self.orbit, [0], knots, [row, row], [24])
        self.assertLess(floor, EDGE)
        self.assertGreater(ceiling, EDGE)
        self.assertGreater(floor, 0.96 * EDGE)
        self.assertLess(ceiling, 1.04 * EDGE)

    def test_no_accepted_floor_exceeds_the_least_fuel(self) -> None:
        """Crude proposals give lower floors, never a wrong one."""
        for pieces in (1, 2, 3, 5, 8):
            for scale in (0.3, 0.7, 0.95):
                knots, row = constant_proposal(pieces, scale * self.low)
                try:
                    floor = certified_fuel_floor(self.orbit, [0], knots, [row, row])
                except ValueError:
                    continue
                self.assertLess(floor, EDGE)

    def test_slope_above_the_price_is_refused(self) -> None:
        """A slope that exceeds the price by a millionth fails."""
        knots, row = constant_proposal(24, self.high * (1 + 1e-6))
        with self.assertRaisesRegex(ValueError, "exceeds the price"):
            certified_fuel_floor(self.orbit, [0], knots, [row, row])

    def test_a_falling_tail_is_refused(self) -> None:
        """Beyond the last knot the gain must not fall without end."""
        knots, row = constant_proposal(24, 0.9 * self.low)
        row = [*row[:-1], -0.1]
        with self.assertRaisesRegex(ValueError, "beyond the last knot"):
            certified_fuel_floor(self.orbit, [0], knots, [row, row])

    def test_a_peak_between_two_times_is_seen(self) -> None:
        """The middle coefficient in time counts."""
        knots, row = constant_proposal(24, 0.9 * self.low)
        peak = [1.3 * v for v in row]
        with self.assertRaisesRegex(ValueError, "exceeds the price"):
            certified_fuel_floor(self.orbit, [0], knots, [row, peak])

    def test_edge_below_the_price_is_refused(self) -> None:
        """A rule whose corrections do not pay for themselves has no ceiling here."""
        knots, row = constant_proposal(24, self.low * (1 - 1e-3))
        with self.assertRaisesRegex(ValueError, "edge of the band"):
            certified_fuel_ceiling(self.orbit, [0], knots, [row, row], [24])

    def test_shrinking_band_needs_the_price_at_the_jump(self) -> None:
        """At a jump the slope must reach the price all the way."""
        knots, row = constant_proposal(24, self.high)
        rows = [row] * 4
        good = certified_fuel_ceiling(self.orbit, [0, 20], knots, rows, [26, 24])
        self.assertGreater(good, EDGE)
        bad = list(row)
        bad[2 * 25] = 0.5 * self.low
        with self.assertRaisesRegex(ValueError, "band shrinks"):
            certified_fuel_ceiling(
                self.orbit, [0, 20], knots, [row, row, bad, row], [26, 24]
            )

    def test_mutated_proposals_never_beat_the_known_value(self) -> None:
        """Random changes of an accepted proposal are refused or still true."""
        rng = random.Random(4)
        knots, row = constant_proposal(8, 0.97 * self.low)
        accepted = 0
        for _ in range(60):
            rows = [[v + rng.gauss(0.0, 0.01) for v in row] for _ in range(4)]
            for r in rows:
                r[0] = 0.0
            try:
                value = certified_fuel_floor(self.orbit, [0, 17], knots, rows)
            except ValueError:
                continue
            accepted += 1
            self.assertLess(value, EDGE)
        self.assertGreater(accepted, 5)

    def test_shapes(self) -> None:
        """Proposals of the wrong shape are refused."""
        knots, row = constant_proposal(3, 0.9 * self.low)
        for starts, x, rows in (
            ([], knots, [row, row]),
            ([1], knots, [row, row]),
            ([0, 0], knots, [row] * 4),
            ([0, 40], knots, [row] * 4),
            ([True], knots, [row, row]),
            ([0], knots, [row]),
            ([0], knots[:-1], [row, row]),
            ([0], knots[::-1], [row, row]),
            ([0], knots, [[0.1, *row[1:]], row]),
        ):
            with self.subTest(starts=starts), self.assertRaises(ValueError):
                certified_fuel_floor(self.orbit, starts, x, rows)
        for band in ([], [0], [len(knots)], [True]):
            with self.subTest(band=band), self.assertRaises(ValueError):
                certified_fuel_ceiling(self.orbit, [0], knots, [row, row], band)

    def test_agrees_with_the_quick_bounds(self) -> None:
        """The checked floor for steps of the response stays below the quick ceiling."""
        response = [1.0, 1.2, 1.0, 0.8]
        args = ([0.5] * 4, [1.0] * 4, [1.0] * 4, response)
        orbit = enclose_scaled_orbit(*args, steps=8)
        low = min(p[0] for p in orbit.prices) * (1 - 1e-3)
        knots, row = constant_proposal(12, low)
        floor = certified_fuel_floor(orbit, [0], knots, [row, row])
        self.assertLess(floor, orbit_correction_bounds(*args).ceiling)


class FiniteTimeTests(unittest.TestCase):
    """The floor for a mission of finite length."""

    def test_value(self) -> None:
        """The floor is the rate times the duration less the price of the rest."""
        orbit = enclose_scaled_orbit([1.0], [1.0], [1.0], [1.0], steps=4)
        floor = finite_time_fuel_floor(orbit, 0.92, revolutions=5, deviation=0.5)
        self.assertAlmostEqual(floor, 0.92 * 5 - 0.5 * orbit.prices[0][1], places=12)

    def test_simulated_missions_stay_above(self) -> None:
        """Reflection at the best edge over five growth times uses more in the mean."""
        rng, dt, ships = random.Random(3), 0.01, 1000
        grow, noise = math.exp(dt), math.sqrt(math.expm1(2.0 * dt) / 2.0)
        edge = EDGE - 0.5826 * math.sqrt(dt)
        used = left = 0.0
        for _ in range(ships):
            x = 0.0
            for _ in range(500):
                x = grow * x + noise * rng.gauss(0.0, 1.0)
                if abs(x) > edge:
                    used += abs(x) - edge
                    x = math.copysign(edge, x)
            left += abs(x)
        orbit = enclose_scaled_orbit([1.0], [1.0], [1.0], [1.0], steps=4)
        floor = finite_time_fuel_floor(
            orbit, 0.92, revolutions=5, deviation=left / ships
        )
        self.assertGreater(used / ships, floor)
        self.assertLess(used / ships, floor + 0.5)

    def test_short_missions_have_no_floor(self) -> None:
        """The bound is zero, not negative."""
        orbit = enclose_scaled_orbit([1.0], [1.0], [1.0], [1.0])
        self.assertEqual(
            finite_time_fuel_floor(orbit, 0.9, revolutions=1, deviation=5.0), 0.0
        )

    def test_arguments(self) -> None:
        """Invalid numbers are refused."""
        orbit = enclose_scaled_orbit([1.0], [1.0], [1.0], [1.0])
        for floor, revs, left in ((-1.0, 1, 0.0), (1.0, 0, 0.0), (1.0, 1, -1.0)):
            with self.assertRaises(ValueError):
                finite_time_fuel_floor(orbit, floor, revolutions=revs, deviation=left)


if __name__ == "__main__":
    unittest.main()
