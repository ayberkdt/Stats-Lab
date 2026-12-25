"""Tests of sets that are left rarely and of sets that a flow carries along."""

from __future__ import annotations

import itertools
import math
import random
import unittest

from uncertis.dynamics.operators import box_transitions, coherent_sets, metastable_sets
from uncertis.stats.processes import MarkovChain

Rows = list[list[float]]


def normalized(rows: Rows) -> Rows:
    """Return rows that add to one."""
    found = []
    for row in rows:
        total = math.fsum(row)
        fresh = [v / total for v in row]
        fresh[-1] += 1.0 - math.fsum(fresh)
        found.append(fresh)
    return found


def blocks(rng: random.Random, sizes: list[int], leak: float) -> tuple[Rows, list[int]]:
    """Return a shuffled chain whose blocks are left rarely, and the blocks."""
    labels = [k for k, s in enumerate(sizes) for _ in range(s)]
    rows = [
        [(1.0 if a == b else leak) * rng.uniform(0.2, 1.0) for b in labels]
        for a in labels
    ]
    order = list(range(len(labels)))
    rng.shuffle(order)
    mixed = [[rows[i][j] for j in order] for i in order]
    return normalized(mixed), [labels[i] for i in order]


def kept(rows: Rows, law: list[float], labels: tuple[int, ...], count: int) -> float:
    """Return the sum of the probabilities to stay."""
    total = 0.0
    for k in range(count):
        members = [i for i, v in enumerate(labels) if v == k]
        mass = math.fsum(law[i] for i in members)
        total += math.fsum(law[i] * rows[i][j] for i in members for j in members) / mass
    return total


class MetastableTests(unittest.TestCase):
    """Divisions of a chain."""

    def test_blocks_are_found(self) -> None:
        """Hidden blocks come back, close to the bound for all divisions."""
        rng = random.Random(2)
        for sizes in ([6, 9], [8, 12, 9], [12, 8, 10, 9]):
            rows, blocks_ = blocks(rng, sizes, 0.02)
            found = metastable_sets(rows, len(sizes))
            pairs = set(zip(found.labels, blocks_, strict=True))
            self.assertEqual(len(pairs), len(sizes))
            self.assertLessEqual(found.total, found.bound)
            self.assertLess(found.bound - found.total, 0.02)
            self.assertAlmostEqual(math.fsum(found.masses), 1.0)
            for row in found.memberships:
                self.assertAlmostEqual(math.fsum(row), 1.0, delta=1e-9)
            law = list(MarkovChain(tuple(map(tuple, rows))).stationary_distribution())
            self.assertAlmostEqual(
                found.total, kept(rows, law, found.labels, len(sizes)), delta=1e-10
            )

    def test_all_divisions_of_small_chains(self) -> None:
        """The bound holds for every division, also without reversibility."""
        rng = random.Random(3)
        reached = 0
        for _ in range(25):
            n = 7
            rows = normalized([[rng.random() ** 4 for _ in range(n)] for _ in range(n)])
            law = list(MarkovChain(tuple(map(tuple, rows))).stationary_distribution())
            for count in (2, 3):
                found = metastable_sets(rows, count, stationary=law)
                best = max(
                    kept(rows, law, labels, count)
                    for labels in itertools.product(range(count), repeat=n)
                    if len(set(labels)) == count
                )
                self.assertLessEqual(best, found.bound + 1e-12)
                self.assertLessEqual(found.total, best + 1e-12)
                reached += found.total > best - 1e-9
        self.assertGreaterEqual(reached, 40)

    def test_bound_is_reached_without_memory(self) -> None:
        """If a chain forgets its place inside a set, no division is better.

        The states have very different probabilities, and the bound still equals what
        stays: ``1 + (1 - leak)``.
        """
        law = [0.6, 0.1, 0.02, 0.2, 0.05, 0.03]
        labels, leak = [0, 0, 0, 1, 1, 1], 0.05
        masses = [math.fsum(law[:3]), math.fsum(law[3:])]
        rows = normalized(
            [
                [
                    ((1.0 - leak) / masses[a] if a == b else 0.0) * p + leak * p
                    for b, p in zip(labels, law, strict=True)
                ]
                for a in labels
            ]
        )
        found = metastable_sets(rows, 2, stationary=law)
        self.assertAlmostEqual(found.total, 2.0 - leak, delta=1e-12)
        self.assertAlmostEqual(found.bound, 2.0 - leak, delta=1e-12)

    def test_refusals(self) -> None:
        """Matrices that are no chains, and chains without one stationary law."""
        with self.assertRaises(ValueError):
            metastable_sets([[0.5, 0.4], [0.5, 0.5]], 2)
        with self.assertRaises(ValueError):
            metastable_sets([[1.5, -0.5], [0.5, 0.5]], 2)
        with self.assertRaises(ValueError):
            metastable_sets([[0.5, 0.5]], 2)
        with self.assertRaises(ValueError):
            metastable_sets([[1.0, 0.0], [0.0, 1.0]], 2)
        with self.assertRaises(ValueError):
            metastable_sets([[1.0, 0.0], [0.5, 0.5]], 2)
        with self.assertRaises(ValueError):
            metastable_sets([[0.5, 0.5], [0.5, 0.5]], 3)
        with self.assertRaises(ValueError):
            metastable_sets([[0.5, 0.5], [0.5, 0.5]], 2, stationary=[0.7, 0.7])
        with self.assertRaises(ValueError):
            metastable_sets([[0.5, 0.5], [0.5, 0.5]], 1)
        with self.assertRaises(ValueError):
            metastable_sets([], 2)


class CoherentTests(unittest.TestCase):
    """Pairs of divisions for a time span."""

    def test_pairs_are_found(self) -> None:
        """Two groups that a shuffled map sends to two others."""
        rng = random.Random(4)
        n, width = 18, 24
        order = list(range(width))
        rng.shuffle(order)
        rows = normalized(
            [
                [
                    (1.0 if (i < 7) == (order[j] < 10) else 0.03)
                    * rng.uniform(0.3, 1.0)
                    for j in range(width)
                ]
                for i in range(n)
            ]
        )
        found = coherent_sets(rows)
        first = found.before[0]
        self.assertEqual([v == first for v in found.before], [i < 7 for i in range(n)])
        self.assertEqual([v == first for v in found.after], [k < 10 for k in order])
        self.assertLessEqual(found.total, found.bound)
        self.assertLess(found.bound - found.total, 0.02)
        self.assertAlmostEqual(found.singular_values[0], 1.0, delta=1e-10)

    def test_all_divisions_of_small_maps(self) -> None:
        """The bound holds for every pair of divisions with any masses."""
        rng = random.Random(5)
        for _ in range(12):
            n, width = 4, 5
            rows = normalized(
                [[rng.random() ** 3 for _ in range(width)] for _ in range(n)]
            )
            masses = normalized([[rng.uniform(0.2, 1.0) for _ in range(n)]])[0]
            found = coherent_sets(rows, masses=masses)
            best = 0.0
            for before in itertools.product((0, 1), repeat=n):
                for after in itertools.product((0, 1), repeat=width):
                    if len(set(before)) < 2 or len(set(after)) < 2:
                        continue
                    total = 0.0
                    for k in (0, 1):
                        p = math.fsum(
                            m for m, v in zip(masses, before, strict=True) if v == k
                        )
                        q = cross = 0.0
                        for i in range(n):
                            for j in range(width):
                                if after[j] == k:
                                    q += masses[i] * rows[i][j]
                                    cross += masses[i] * rows[i][j] * (before[i] == k)
                        total += cross / math.sqrt(p * q)
                    best = max(best, total)
            self.assertLessEqual(best, found.bound + 1e-12)
            self.assertLessEqual(found.total, best + 1e-12)
            self.assertGreater(found.total, 0.95 * best)

    def test_unreached_boxes(self) -> None:
        """A box that nothing reaches does not matter."""
        rows = [[0.9, 0.1, 0.0], [0.1, 0.9, 0.0], [0.8, 0.2, 0.0]]
        found = coherent_sets(rows)
        self.assertEqual(found.before[0], found.before[2])
        self.assertNotEqual(found.before[0], found.before[1])
        self.assertEqual(found.after[2], 0)
        with self.assertRaises(ValueError):
            coherent_sets(rows, 3)
        with self.assertRaises(ValueError):
            coherent_sets(rows, masses=[1.0, 0.0, 0.0])


class BoxTests(unittest.TestCase):
    """Shares from samples."""

    def test_cat_map(self) -> None:
        """Shares agree with areas, and boxes are numbered as stated."""
        found = box_transitions(
            lambda x: ((2.0 * x[0] + x[1]) % 1.0, (x[0] + x[1]) % 1.0),
            (0.0, 0.0),
            (1.0, 1.0),
            (4, 5),
            samples=400,
            seed=3,
        )
        self.assertEqual(found.lost, 0.0)
        self.assertEqual(len(found.matrix), 20)
        self.assertEqual(found.center(6), (0.375, 0.3))
        for row in found.matrix:
            self.assertAlmostEqual(math.fsum(row), 1.0)
        # Column sums are the areas of the images: every point has one preimage.
        for j in range(20):
            total = math.fsum(row[j] for row in found.matrix)
            error = math.sqrt(
                math.fsum(found.standard_error(i, j) ** 2 for i in range(20))
            )
            self.assertLess(abs(total - 1.0), 5.0 * error)

    def test_points_that_leave(self) -> None:
        """They are counted, and a box that is left by all is refused."""
        found = box_transitions(
            lambda x: (1.5 * x[0],), (0.0,), (1.0,), (2,), samples=2000
        )
        self.assertAlmostEqual(found.lost, 1.0 / 3.0, delta=0.02)
        with self.assertRaises(ValueError):
            box_transitions(lambda x: (x[0] + 0.5,), (0.0,), (1.0,), (2,), samples=10)
        with self.assertRaises(ValueError):
            box_transitions(lambda x: x, (0.0,), (0.0,), (2,))


if __name__ == "__main__":
    unittest.main()
