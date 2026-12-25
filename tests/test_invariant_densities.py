"""Tests of proved invariant densities of expanding maps."""

from __future__ import annotations

import cmath
import math
import random
import unittest
from fractions import Fraction
from typing import Any

from uncertis.dynamics.operators import ExpandingMap, invariant_density
from uncertis.dynamics.operators._transfer import memory_of, ulam_matrix
from uncertis.numerics import admath
from uncertis.numerics.verified import Interval

HALF = Fraction(1, 2)


def doubling() -> ExpandingMap:
    """Return ``2 x mod 1``."""
    return ExpandingMap.folded(lambda x: 2 * x)


def tent() -> ExpandingMap:
    """Return the map with the slopes two and minus two."""
    return ExpandingMap([(0, HALF, lambda x: 2 * x), (HALF, 1, lambda x: 2 - 2 * x)])


def bent() -> ExpandingMap:
    """Return ``2 x + x (1 - x)/2 mod 1``, the example of Lanford."""
    return ExpandingMap.folded(lambda x: 2 * x + x * (1 - x) / 2)


def golden() -> ExpandingMap:
    """Return ``b x mod 1`` for the golden mean ``b``."""
    b: Any = (1 + admath.sqrt(Interval(5.0))) / 2  # type: ignore[arg-type]
    return ExpandingMap([(0, 1 / b, lambda x: b * x), (1 / b, 1, lambda x: b * x - 1)])


def random_pieces(
    rng: random.Random,
) -> tuple[list[Fraction], list[tuple[int, int, int]]]:
    """Return points and, for each piece, the points at the ends of its image."""
    while True:
        count = rng.randint(3, 5)
        cuts = sorted(rng.sample(range(1, 16), count - 1))
        edges = [Fraction(0), *(Fraction(c, 16) for c in cuts), Fraction(1)]
        images = []
        for left, right in zip(edges, edges[1:], strict=False):
            low = rng.randint(0, count - 1)
            high = rng.randint(low + 1, count)
            if (edges[high] - edges[low]) / (right - left) < Fraction(3, 2):
                break
            images.append((low, high, rng.choice((-1, 1))))
        else:
            return edges, images


def solved(rows: list[list[Fraction]]) -> list[Fraction] | None:
    """Return the solution of a system with one row too many, or nothing."""
    width = len(rows[0]) - 1
    for k in range(width):
        pivot = next((r for r in range(k, len(rows)) if rows[r][k] != 0), None)
        if pivot is None:
            return None
        rows[k], rows[pivot] = rows[pivot], rows[k]
        rows[k] = [v / rows[k][k] for v in rows[k]]
        for r in range(len(rows)):
            if r != k and rows[r][k] != 0:
                factor = rows[r][k]
                rows[r] = [
                    a - factor * b for a, b in zip(rows[r], rows[k], strict=True)
                ]
    return [rows[k][width] for k in range(width)]


def exact_statistics(
    edges: list[Fraction], images: list[tuple[int, int, int]]
) -> tuple[list[Fraction], Fraction, Fraction] | None:
    """Return the density, the mean of ``x`` and the variance of its time averages.

    The transfer operator maps functions ``a + b x`` on the pieces to such functions.
    """
    n = len(images)
    # Column i: image of 1 and of x on piece i, as (constant, factor) on piece j.
    moves = [[Fraction(0)] * (2 * n) for _ in range(2 * n)]
    for i, (low, high, sign) in enumerate(images):
        slope = sign * (edges[high] - edges[low]) / (edges[i + 1] - edges[i])
        start = edges[low] if sign > 0 else edges[high]
        shift = edges[i] - start / slope
        for j in range(low, high):
            moves[2 * j][2 * i] += 1 / abs(slope)
            moves[2 * j][2 * i + 1] += shift / abs(slope)
            moves[2 * j + 1][2 * i + 1] += 1 / (slope * abs(slope))

    def moment(power: int, j: int) -> Fraction:
        """Return the integral of a power over a piece."""
        return (edges[j + 1] ** (power + 1) - edges[j] ** (power + 1)) / (power + 1)

    whole = [v for j in range(n) for v in (moment(0, j), moment(1, j))]
    still = [
        [moves[r][c] - (r == c) for c in range(2 * n)] + [Fraction(0)]
        for r in range(2 * n)
    ]
    density = solved([*still, [*whole, Fraction(1)]])
    if density is None or min(density[::2]) <= 0:
        return None
    heights = density[::2]
    mean = sum((h * moment(1, j) for j, h in enumerate(heights)), Fraction(0))
    # (1 - L) w = (x - mean) f with the integral zero.
    for j, h in enumerate(heights):
        still[2 * j][-1], still[2 * j + 1][-1] = mean * h, -h
    later = solved([*still, [*whole, Fraction(0)]])
    if later is None:
        return None
    total = sum(
        (
            later[2 * j] * (moment(1, j) - mean * moment(0, j))
            + later[2 * j + 1] * (moment(2, j) - mean * moment(1, j))
            for j in range(n)
        ),
        Fraction(0),
    )
    square = sum((h * moment(2, j) for j, h in enumerate(heights)), Fraction(0))
    return heights, mean, 2 * total - (square - mean * mean)


class MapTests(unittest.TestCase):
    """Branches, slopes and the variation of densities."""

    def test_slopes(self) -> None:
        """Bounds of the slopes are close to the exact ones."""
        found = bent()
        self.assertTrue(found.covering)
        self.assertEqual(len(found.branches), 2)
        self.assertLessEqual(found.expansion, 1.5)
        self.assertGreater(found.expansion, 1.499)
        # |T''|/T'^2 = 1/(5/2 - x)^2 is largest at one.
        self.assertGreaterEqual(found.distortion, 4.0 / 9.0)
        self.assertLess(found.distortion, 0.46)
        self.assertAlmostEqual(found(0.2), 0.48)
        self.assertAlmostEqual(found(0.9), 0.845)
        self.assertEqual(doubling()(1.0), 1.0)
        with self.assertRaises(ValueError):
            found(1.5)

    def test_variation(self) -> None:
        """``Var(L^k f) <= kappa Var(f) + B |f|_1`` for random step functions."""
        rng = random.Random(5)
        b = (1.0 + math.sqrt(5.0)) / 2.0
        for steps in (1, 2, 3, 5):
            kappa, rest = golden().variation_constants(steps)
            for _ in range(20):
                count = rng.randint(1, 9)
                edges = sorted([0.0, 1.0, *(rng.random() for _ in range(count - 1))])
                heights = [rng.random() ** 3 for _ in range(count)]

                def value(
                    x: float, e: list[float] = edges, h: list[float] = heights
                ) -> float:
                    """Return the step function."""
                    k = sum(x > v for v in e[1:-1])
                    return h[k]

                def moved(y: float, k: int) -> float:
                    """Return ``L^k f`` from all preimages."""
                    if k == 0:
                        return value(y)
                    total = moved(y / b, k - 1) / b
                    if y < b - 1.0:
                        total += moved((y + 1.0) / b, k - 1) / b
                    return total

                line = [moved((i + 0.5) / 700.0, steps) for i in range(700)]
                variation = math.fsum(
                    abs(p - q) for p, q in zip(line, line[1:], strict=False)
                )
                first = math.fsum(
                    abs(p - q) for p, q in zip(heights, heights[1:], strict=False)
                )
                size = math.fsum(
                    h * (q - p)
                    for h, p, q in zip(heights, edges, edges[1:], strict=False)
                )
                self.assertLessEqual(
                    variation, kappa.hi * first + rest.hi * size + 1e-9
                )
        self.assertLess(golden().variation_constants(8)[0].hi, 0.2)

    def test_matrix(self) -> None:
        """Shares for a piecewise linear map are exact up to the stated error."""
        # Three branches with slopes 3, 3/2 and -4.
        third, two = Fraction(1, 3), Fraction(3, 4)
        system = ExpandingMap(
            [
                (0, third, lambda x: 3 * x),
                (third, two, lambda x: Fraction(3, 2) * (x - third) + Fraction(1, 8)),
                (two, 1, lambda x: 4 - 4 * x),
            ]
        )
        self.assertFalse(system.covering)
        n = 48
        found = ulam_matrix(system, n)
        parts = [
            (Fraction(0), third, Fraction(3), Fraction(0)),
            (third, two, Fraction(3, 2), Fraction(1, 8) - third * Fraction(3, 2)),
            (two, Fraction(1), Fraction(-4), Fraction(4)),
        ]
        rows = [[Fraction(0)] * n for _ in range(n)]
        for left, right, slope, shift in parts:
            for i in range(n):
                low, high = max(left, Fraction(i, n)), min(right, Fraction(i + 1, n))
                if low >= high:
                    continue
                for j in range(n):
                    ends = sorted(
                        ((Fraction(j + e, n) - shift) / slope) for e in (0, 1)
                    )
                    width = min(high, ends[1]) - max(low, ends[0])
                    if width > 0:
                        rows[i][j] += width * n
        for i in range(n):
            self.assertEqual(sum(rows[i]), 1)
        computed = [[0.0] * n for _ in range(n)]
        for j, column in enumerate(found.columns):
            for i, share in column:
                computed[i][j] = share
        worst = max(
            sum(abs(Fraction(a) - b) for a, b in zip(p, q, strict=True))
            for p, q in zip(computed, rows, strict=True)
        )
        self.assertLess(worst, found.error)
        self.assertLess(found.error, 1e-11)

    def test_refusals(self) -> None:
        """Maps that do not expand or do not fit."""
        with self.assertRaises(ValueError):
            ExpandingMap.folded(lambda x: x + x * x)  # slope one at zero
        with self.assertRaises(ValueError):
            ExpandingMap.folded(lambda x: 2 - 2 * x)
        with self.assertRaises(ValueError):
            ExpandingMap([(0, 0.5, lambda x: 3 * x), (0.5, 1, lambda x: 2 * x - 1)])
        with self.assertRaises(ValueError):
            ExpandingMap([(0, 0.4, lambda x: 2 * x), (0.5, 1, lambda x: 2 * x - 1)])
        with self.assertRaises(ValueError):
            ExpandingMap([(0, 1, lambda x: 4 * x * (1 - x))])
        with self.assertRaises(ValueError):
            ExpandingMap([])
        with self.assertRaises(ValueError):
            ExpandingMap([(0, 1, lambda x: 2 * x)], domain=(1.0, 0.0))
        with self.assertRaises(ValueError):
            invariant_density(golden(), degree=-1)
        with self.assertRaises(ValueError):
            invariant_density(golden(), degree=0, cells=4)
        with self.assertRaises(ValueError):
            doubling().variation_constants(0)

    def test_no_mixing(self) -> None:
        """Two halves that are exchanged have an eigenvalue minus one."""
        quarter, three = Fraction(1, 4), Fraction(3, 4)
        system = ExpandingMap(
            [
                (0, quarter, lambda x: HALF + 2 * x),
                (quarter, HALF, lambda x: Fraction(3, 2) - 2 * x),
                (HALF, three, lambda x: 2 * x - 1),
                (three, 1, lambda x: 2 - 2 * x),
            ]
        )
        with self.assertRaises(ArithmeticError):
            invariant_density(system, cells=64)


class DensityTests(unittest.TestCase):
    """Enclosures contain known answers."""

    def test_uniform_densities(self) -> None:
        """Doubling, tent and a skew tent keep the length."""
        skew = ExpandingMap(
            [(0, 0.375, lambda x: x / 0.375), (0.375, 1, lambda x: (1 - x) / 0.625)]
        )
        entropy = -0.375 * math.log(0.375) - 0.625 * math.log(0.625)
        for system, exponent in (
            (doubling(), math.log(2.0)),
            (tent(), math.log(2.0)),
            (skew, entropy),
        ):
            for degree in (None, 0):
                found = invariant_density(system, degree=degree, cells=512)
                self.assertLess(found.error, 1e-8)
                self.assertTrue(found.lyapunov_exponent().contains(exponent))
                self.assertTrue(found.mean(lambda x: x * x).contains(Fraction(1, 3)))
                self.assertTrue(found.probability(0.1, 0.35).contains(0.25))
                self.assertTrue(found(0.3).contains(1.0))

    def test_smooth_map(self) -> None:
        """Numbers from collocation with 45 digits in another program.

        ``(1 - L) f = 0`` at 36 Chebyshev points with mpmath; 24 points agree in 20
        digits.
        """
        found = invariant_density(bent())
        self.assertLess(found.error, 1e-12)
        self.assertLess(found.mixing_factor, 0.5)
        for value, exact in (
            (found.lyapunov_exponent(), 0.6576617800065976775415824),
            (found.mean(lambda x: x), 0.5485917931748677756719926),
            (found.probability(0, HALF), 0.4278157399964451441015409),
            (found(0.25), 0.8511327833393804200029259),
        ):
            self.assertTrue(value.contains(exact), (value, exact))
            self.assertLess(value.width, 1e-11)
        coarse = invariant_density(bent(), degree=0)
        self.assertLess(coarse.error, 5e-3)
        self.assertTrue(coarse.lyapunov_exponent().contains(0.6576617800065976775))
        self.assertLess(coarse.lyapunov_exponent().width, 1e-2)
        self.assertTrue(coarse.probability(0, HALF).contains(0.42781573999644514))

    def test_circle_map(self) -> None:
        """A conjugate of squaring on the circle has the density of Poisson."""
        point = 0.1

        def lift(x: Any) -> Any:
            """Return the angle of the conjugate map, in turns."""
            t = math.tau * x
            u = t + 2 * admath.atan(point * admath.sin(t) / (1 - point * admath.cos(t)))
            v = 2 * u
            y = v - 2 * admath.atan(point * admath.sin(v) / (1 + point * admath.cos(v)))
            return y / math.tau

        found = invariant_density(ExpandingMap.folded(lift))
        self.assertLess(found.error, 1e-9)
        for x in (0.0, 0.1, 0.45, 0.93):
            exact = (1 - point**2) / abs(cmath.exp(1j * math.tau * x) - point) ** 2
            self.assertTrue(found(x).contains(exact))
        self.assertTrue(found.lyapunov_exponent().contains(math.log(2.0)))

    def test_density_with_a_jump(self) -> None:
        """The density of Parry for the golden mean, on pieces and on equal cells."""
        high, low = (5 + 3 * math.sqrt(5)) / 10, (5 + math.sqrt(5)) / 10
        cut = (math.sqrt(5) - 1) / 2
        for degree, error in ((None, 1e-8), (0, 1e-2)):
            found = invariant_density(golden(), degree=degree)
            self.assertLess(found.error, error)
            for value, exact in (
                (found.probability(0, HALF), 0.5 * high),
                (found.probability(0.7, 1), 0.3 * low),
                (found.mean(lambda x: x), 0.5 * (high * cut**2 + low * (1 - cut**2))),
                (found.lyapunov_exponent(), math.log((1 + math.sqrt(5)) / 2)),
            ):
                self.assertTrue(value.contains(exact), (degree, value, exact))
                self.assertLess(value.width, 2.0 * error)
            self.assertTrue(found(0.3).contains(high))
        with self.assertRaises(ValueError):
            found(-0.1)
        with self.assertRaises(ValueError):
            found.probability(0.6, 0.4)

    def test_piecewise_linear_maps(self) -> None:
        """Maps between pieces have densities that solve a system in fractions."""
        rng = random.Random(12)
        done = 0
        while done < 6:
            edges, images = random_pieces(rng)
            exact = exact_statistics(edges, images)
            if exact is None:
                continue
            branches = []
            for left, right, (low, high, sign) in zip(
                edges, edges[1:], images, strict=False
            ):
                slope = sign * (edges[high] - edges[low]) / (right - left)
                start = edges[low] if sign > 0 else edges[high]
                branches.append(
                    (left, right, lambda x, s=slope, a=left, c=start: s * (x - a) + c)
                )
            try:
                found = invariant_density(ExpandingMap(branches))
            except ArithmeticError:
                # Not every such map mixes.
                continue
            done += 1
            density, mean, variance = exact
            for left, right, height in zip(edges, edges[1:], density, strict=False):
                self.assertTrue(
                    found.probability(left, right).contains(height * (right - left))
                )
            self.assertTrue(found.mean(lambda x: x).contains(mean))
            value = found.time_average_variance(lambda x: x)
            self.assertTrue(value.contains(variance), (value, float(variance)))
            self.assertLess(value.width, 1e-2)

    def test_other_domain(self) -> None:
        """A map of ``[-1, 1]``."""
        system = ExpandingMap(
            [(-1, 0, lambda x: 1 + 2 * x), (0, 1, lambda x: 1 - 2 * x)],
            domain=(-1.0, 1.0),
        )
        for degree in (None, 0):
            found = invariant_density(system, degree=degree, cells=256)
            self.assertTrue(found(0.25).contains(0.5))
            self.assertTrue(found.mean(lambda x: x * x).contains(Fraction(1, 3)))
            self.assertTrue(found.probability(-1, 0).contains(0.5))


class MemoryTests(unittest.TestCase):
    """The bound of the inverse against exact sums of spikes."""

    def test_spikes_of_the_doubling_map(self) -> None:
        """Two narrow spikes stay for many steps; all of them count."""
        rng, depth = random.Random(4), 12
        n, memory = 2**depth, memory_of(doubling())
        for _ in range(5):
            term = [0.0] * n
            a, b = rng.sample(range(n), 2)
            term[a], term[b] = float(n), -float(n)
            total = list(term)
            for _ in range(depth):
                term = [0.5 * (term[k // 2] + term[(k + n) // 2]) for k in range(n)]
                total = [x + y for x, y in zip(total, term, strict=True)]
            self.assertLess(max(map(abs, term)), 1e-9)
            size = math.fsum(map(abs, total)) / n
            change = math.fsum(
                abs(x - y) for x, y in zip(total, total[1:], strict=False)
            )
            bounds = memory.inverse(Interval(2.0), Interval(4.0 * n))
            self.assertGreater(size, 12.0)
            self.assertLessEqual(size, bounds[0].hi)
            self.assertLessEqual(change, bounds[1].hi)
            self.assertLess(bounds[0].hi, 10.0 * size)


class TimeAverageTests(unittest.TestCase):
    """The variance of means over long orbits."""

    def test_known_variances(self) -> None:
        """Doubling: covariances ``2^-k/12``; tent: none."""
        for degree, width in ((None, 1e-10), (0, 0.06)):
            found = invariant_density(doubling(), degree=degree, cells=1024)
            value = found.time_average_variance(lambda x: x)
            self.assertTrue(value.contains(Fraction(1, 4)))
            self.assertLess(value.width, width)
        found = invariant_density(tent())
        value = found.time_average_variance(lambda x: x)
        self.assertTrue(value.contains(Fraction(1, 12)))
        # cos(2 pi x) + cos(4 pi x) has the variance one and the next covariance 1/2.
        value = found.time_average_variance(
            lambda x: admath.cos(math.tau * x) + admath.cos(2 * math.tau * x)
        )
        self.assertTrue(value.contains(2.0))
        self.assertLess(value.width, 1e-8)

    def test_smooth_map(self) -> None:
        """The number of the other program."""
        value = invariant_density(bent()).time_average_variance(lambda x: x)
        self.assertTrue(value.contains(0.2930013875522788704664866))
        self.assertLess(value.width, 1e-9)


if __name__ == "__main__":
    unittest.main()
