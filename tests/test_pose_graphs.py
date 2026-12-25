"""Tests of networks of attitudes and poses."""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence

from uncertis.inverse.pose_graphs import (
    GroupLink,
    RelativePose,
    adjust_poses,
    synchronize,
)
from uncertis.numerics import Dual
from uncertis.numerics.lie import SE2, SE3, SO3, GroupElement, Translations
from uncertis.numerics.linalg import (
    Matrix,
    cholesky,
    identity,
    inverse_spd,
    matmul,
    matvec,
    quadratic_form,
    scale_matrix,
    transpose,
)
from uncertis.stats.directional import GroupNormal, MatrixFisher


def attitude(x: GroupElement) -> GroupElement:
    """Return the rotation of an element."""
    return SO3.element(x.data[:4])


def random_network(
    rng: random.Random, count: int, extra: int, angle: float, place: float = math.inf
) -> tuple[list[GroupElement], list[RelativePose]]:
    """Return true poses and measurements on a chain with some more links."""
    group = SO3 if place == math.inf else SE3
    truth = [group.identity()]
    for _ in range(count - 1):
        truth.append(group.random(rng.getrandbits(40), 3.0))
    pairs = [(i, i + 1) for i in range(count - 1)]
    pairs += [
        (int(a), int(b)) for a, b in (rng.sample(range(count), 2) for _ in range(extra))
    ]
    found = []
    for a, b in pairs:
        seen = truth[a].between(truth[b])
        turn = attitude(seen).plus([rng.gauss(0.0, angle) for _ in range(3)])
        if group == SO3:
            found.append(RelativePose(a, b, turn, angle))
        else:
            shifted = [c + rng.gauss(0.0, place) for c in seen.data[4:]]
            pose = GroupElement(SE3, (*turn.data, *shifted))
            found.append(RelativePose(a, b, pose, angle, place))
    return truth, found


def chordal_cost(
    turns: Sequence[GroupElement], measurements: Sequence[RelativePose]
) -> float:
    """Return the cost of rotations, ``4 (1 - cos t) / (2 s^2)`` for every link."""
    total = 0.0
    for m in measurements:
        gap = SO3.angle(turns[m.first] @ attitude(m.measured), turns[m.second])
        total += 2.0 * (1.0 - math.cos(gap)) / m.angle_deviation**2
    return total


def one_node_at_a_time(
    turns: list[GroupElement], measurements: Sequence[RelativePose]
) -> float:
    """Improve rotations until nothing changes; return the cost."""
    value = chordal_cost(turns, measurements)
    for _ in range(3000):
        for i in range(len(turns)):
            pull = [[0.0] * 3 for _ in range(3)]
            for m in measurements:
                if i not in (m.first, m.second):
                    continue
                q = attitude(m.measured)
                other = (
                    turns[m.first] @ q
                    if m.second == i
                    else turns[m.second] @ q.inverse()
                )
                for row, new in zip(pull, SO3.rotation(other), strict=True):
                    for k, v in enumerate(new):
                        row[k] += v / m.angle_deviation**2
            size = max(abs(v) for row in pull for v in row)
            turns[i] = MatrixFisher([[v / size for v in row] for row in pull]).mode
        new_value = chordal_cost(turns, measurements)
        if value - new_value <= 1e-13 * (1.0 + value):
            return new_value
        value = new_value
    return value


class SynchronizationTests(unittest.TestCase):
    """Best poses with a proof."""

    def test_measurements_without_errors(self) -> None:
        """The true poses come back."""
        rng = random.Random(1)
        for place in (math.inf, 0.1):
            truth, exact = random_network(rng, 7, 4, 1e-9, 1e-9 if place < 9 else place)
            links = [
                RelativePose(m.first, m.second, m.measured, 0.01, place) for m in exact
            ]
            found = synchronize(links)
            self.assertLess(found.cost, 1e-9)
            self.assertGreaterEqual(found.lower_bound, 0.0)
            self.assertTrue(found.is_optimal())
            self.assertLess(found.radius, 1e-3)
            for a, b in zip(found.elements, truth, strict=True):
                self.assertLess(max(map(abs, a.minus(b))), 1e-6)

    def test_no_search_is_better_than_the_bound(self) -> None:
        """Many starts for problems with small and very large errors."""
        rng = random.Random(2)
        proved = 0
        for number in range(24):
            angle = (0.1, 0.4, 0.9, 1.6)[number % 4]
            _, links = random_network(rng, 4 + number % 3, 3, angle)
            found = synchronize(links)
            turns = [attitude(x) for x in found.elements]
            self.assertAlmostEqual(
                found.cost, chordal_cost(turns, links), delta=1e-7 * (1 + found.cost)
            )
            self.assertLessEqual(found.lower_bound, found.cost)
            for _ in range(6):
                other = [SO3.random(rng.getrandbits(40)) for _ in turns]
                value = one_node_at_a_time(other, links)
                self.assertGreater(value, found.lower_bound - 1e-9)
                if found.is_optimal():
                    self.assertGreater(value, found.cost - 0.01)
                if value < found.cost + 1e-9 and found.radius < math.inf:
                    move = turns[0] @ other[0].inverse()
                    for a, b in zip(turns, other, strict=True):
                        self.assertLess(
                            SO3.angle(a, move @ b), 2.0 * found.radius + 1e-5
                        )
            proved += found.is_optimal()
        self.assertGreater(proved, 11)

    def test_poses(self) -> None:
        """Positions enter the proof, and the cost has a chi-square law."""
        rng = random.Random(3)
        total = 0.0
        for _ in range(12):
            truth, links = random_network(rng, 6, 5, 0.05, 0.1)
            found = synchronize(links)
            self.assertTrue(found.is_optimal())
            self.assertEqual(found.degrees_of_freedom, 30)
            self.assertEqual(found.dimension, 3)
            total += found.cost / 12.0
            for a, b in zip(found.elements, truth, strict=True):
                self.assertLess(SO3.angle(attitude(a), attitude(b)), 0.4)
            # The cost from its definition.
            direct = chordal_cost([attitude(x) for x in found.elements], links)
            for m in links:
                a, b = found.elements[m.first], found.elements[m.second]
                rest = [
                    p - q
                    for p, q in zip(
                        a.between(b).data[4:], m.measured.data[4:], strict=True
                    )
                ]
                direct += math.fsum(v * v for v in rest) / m.position_deviation**2
            self.assertAlmostEqual(found.cost, direct, delta=1e-7 * direct)
        self.assertLess(abs(total - 30.0), 4.0 * math.sqrt(60.0 / 12.0))

    def test_large_errors_are_not_called_optimal(self) -> None:
        """Directions of measurement that are nearly random leave a gap."""
        rng = random.Random(5)
        gaps = []
        for _ in range(8):
            _, links = random_network(rng, 7, 9, 2.5)
            found = synchronize(links)
            gaps.append(found.gap)
            if found.gap > 0.01:
                self.assertFalse(found.is_optimal())
                self.assertGreater(found.dimension, 3)
        self.assertGreater(max(gaps), 0.01)

    def test_wrong_input_is_refused(self) -> None:
        """Nodes, deviations and networks in parts."""
        one = SO3.identity()
        with self.assertRaises(ValueError):
            RelativePose(1, 1, one, 0.1)
        with self.assertRaises(ValueError):
            RelativePose(0, 1, SE2.identity(), 0.1)
        with self.assertRaises(ValueError):
            RelativePose(0, 1, one, 0.0)
        with self.assertRaises(ValueError):
            RelativePose(0, 1, one, 0.1, 0.1)
        with self.assertRaises(ValueError):
            RelativePose(0, 1, SE3.identity(), 0.1, 0.0)
        with self.assertRaises(ValueError):
            synchronize([])
        with self.assertRaises(ValueError):
            synchronize([RelativePose(0, 1, one, 0.1), RelativePose(2, 3, one, 0.1)])
        pose = SE3.identity()
        with self.assertRaises(ValueError):
            synchronize(
                [RelativePose(0, 1, pose, 0.1, 0.1), RelativePose(1, 2, pose, 0.1)]
            )


def random_links(
    rng: random.Random, truth: Sequence[GroupElement], extra: int, size: float
) -> list[GroupLink]:
    """Return links with random full covariances."""
    count, n = len(truth), truth[0].group.dimension
    pairs = [(i, i + 1) for i in range(count - 1)]
    pairs += [
        (int(a), int(b)) for a, b in (rng.sample(range(count), 2) for _ in range(extra))
    ]
    links = []
    for a, b in pairs:
        root = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
        covariance: Matrix = tuple(
            tuple(
                size**2
                * (
                    math.fsum(p * q for p, q in zip(r, s, strict=True)) / n
                    + (0.3 if i == j else 0.0)
                )
                for j, s in enumerate(root)
            )
            for i, r in enumerate(root)
        )
        law = GroupNormal(truth[a].between(truth[b]), covariance)
        seen = law.sample(1, rng.getrandbits(40))[0]
        links.append(GroupLink(a, b, GroupNormal(seen, covariance)))
    return links


class AdjustmentTests(unittest.TestCase):
    """Networks with full covariances."""

    def test_vectors_against_the_exact_formulas(self) -> None:
        """For vectors the problem is linear."""
        rng = random.Random(6)
        space = Translations(2)
        truth = [space.exp((rng.gauss(0, 3), rng.gauss(0, 3))) for _ in range(5)]
        links = random_links(rng, truth, 3, 0.5)
        priors = {
            0: GroupNormal(truth[0], ((0.1, 0.02), (0.02, 0.2))),
            3: GroupNormal(truth[3], ((0.3, 0.0), (0.0, 0.1))),
        }
        rows: list[list[float]] = []
        values: list[float] = []
        laws = [(k.first, k.second, k.law) for k in links]
        laws += [(-1, i, law) for i, law in priors.items()]
        for first, second, law in laws:
            root = cholesky(inverse_spd(law.covariance))
            for c in range(2):
                row = [0.0] * 10
                for i in range(2):
                    row[2 * second + i] += root[i][c]
                    if first >= 0:
                        row[2 * first + i] -= root[i][c]
                rows.append(row)
                values.append(math.fsum(root[i][c] * law.mean.data[i] for i in (0, 1)))
        a = tuple(map(tuple, rows))
        covariance = inverse_spd(matmul(transpose(a), a))
        best = matvec(matmul(covariance, transpose(a)), tuple(values))
        found = adjust_poses(links, priors=priors)
        self.assertTrue(found.converged)
        self.assertEqual(found.degrees_of_freedom, 2 * (7 + 2 - 5))
        rest = [v - w for v, w in zip(matvec(a, best), values, strict=True)]
        self.assertAlmostEqual(
            found.statistic, math.fsum(v * v for v in rest), delta=1e-11
        )
        for node, x in enumerate(found.elements):
            law = found.law(node)
            for i in range(2):
                self.assertAlmostEqual(x.data[i], best[2 * node + i], delta=1e-12)
                for j in range(2):
                    self.assertAlmostEqual(
                        law.covariance[i][j],
                        covariance[2 * node + i][2 * node + j],
                        delta=1e-13,
                    )
        # Covariance of a difference.
        both = found.relative(1, 4).covariance
        for i in range(2):
            for j in range(2):
                direct = (
                    covariance[2 + i][2 + j]
                    + covariance[8 + i][8 + j]
                    - covariance[2 + i][8 + j]
                    - covariance[8 + i][2 + j]
                )
                self.assertAlmostEqual(both[i][j], direct, delta=1e-13)

    def test_poses_against_a_dense_solution(self) -> None:
        """Gauss and Newton with dual numbers for all poses at once."""
        rng = random.Random(7)
        truth = [SE3.identity()] + [SE3.random(i, 2.0) for i in range(4)]
        links = random_links(rng, truth, 3, 0.2)
        found = adjust_poses(links)
        self.assertTrue(found.converged)
        units = identity(24)
        moved = [found.elements[0]] + [
            x.plus([Dual(0.0, units[6 * k + i]) for i in range(6)])
            for k, x in enumerate(found.elements[1:])
        ]
        rests = []
        for link in links:
            root = cholesky(inverse_spd(link.law.covariance))
            error = moved[link.first].between(moved[link.second]).minus(link.law.mean)
            rests += [sum(root[k][c] * error[k] for k in range(6)) for c in range(6)]
        slope = tuple(tuple(v.tangent) for v in rests)
        force = matvec(transpose(slope), tuple(v.value for v in rests))
        self.assertLess(max(map(abs, force)), 1e-7)
        product = matmul(transpose(slope), slope)
        covariance = inverse_spd(
            tuple(
                tuple(0.5 * (product[i][j] + product[j][i]) for j in range(24))
                for i in range(24)
            )
        )
        for k in range(4):
            law = found.law(k + 1)
            for i in range(6):
                for j in range(6):
                    self.assertAlmostEqual(
                        law.covariance[i][j],
                        covariance[6 * k + i][6 * k + j],
                        delta=1e-11,
                    )
        self.assertAlmostEqual(
            found.statistic, math.fsum(v.value**2 for v in rests), delta=1e-9
        )
        self.assertEqual(found.law(0).covariance, ((0.0,) * 6,) * 6)

    def test_statistics_of_many_networks(self) -> None:
        """Normalized errors, p-values and relative laws."""
        rng = random.Random(8)
        single, pair, share = 0.0, 0.0, 0.0
        runs = 60
        for number in range(runs):
            truth = [SE2.identity()]
            for _ in range(6):
                truth.append(truth[-1].plus((0.4, 1.0, 0.0)))
            found = adjust_poses(random_links(rng, truth, 4, 0.03))
            law = found.law(6)
            rest = tuple(truth[6].minus(law.mean))
            single += quadratic_form(inverse_spd(law.covariance), rest) / runs
            law = found.relative(5, 2)
            rest = tuple(truth[5].between(truth[2]).minus(law.mean))
            pair += quadratic_form(inverse_spd(law.covariance), rest) / runs
            share += found.p_value / runs
            self.assertTrue(found.converged, number)
        # Mean 3 and standard deviation (6/60)^(1/2).
        self.assertLess(abs(single - 3.0), 4.0 * math.sqrt(6.0 / runs))
        self.assertLess(abs(pair - 3.0), 4.0 * math.sqrt(6.0 / runs))
        self.assertLess(abs(share - 0.5), 4.0 * math.sqrt(1.0 / 12.0 / runs))

    def test_wrong_links(self) -> None:
        """Two wrong links among 59 lose their weight."""
        rng = random.Random(9)
        truth = [SE3.identity()]
        for _ in range(39):
            truth.append(truth[-1].plus((0.1, 0.02, 0.3, 1.0, 0.0, 0.0)))
        links = random_links(rng, truth, 20, 0.05)
        for bad in (45, 50):
            links[bad] = GroupLink(
                links[bad].first,
                links[bad].second,
                GroupNormal(SE3.random(bad, 5.0), links[bad].law.covariance),
            )
        usual = adjust_poses(links, max_iterations=30)
        self.assertLess(usual.p_value, 1e-9)
        found = adjust_poses(links, outliers=3.0)
        self.assertTrue(found.converged)
        for k, weight in enumerate(found.weights):
            if k in (45, 50):
                self.assertLess(weight, 1e-2)
            else:
                self.assertGreater(weight, 0.2)
        good = [link for k, link in enumerate(links) if k not in (45, 50)]
        clean = adjust_poses(good)
        self.assertGreater(clean.p_value, 1e-3)
        for a, b in zip(found.elements, clean.elements, strict=True):
            self.assertLess(SO3.angle(attitude(a), attitude(b)), 0.05)

    def test_starts_and_wrong_input(self) -> None:
        """Starts given by the user, trees, and arguments that do not fit."""
        rng = random.Random(10)
        truth = [SE2.identity(), SE2.exp((0.3, 1.0, 0.0)), SE2.exp((1.0, 1.0, 2.0))]
        links = random_links(rng, truth, 1, 0.01)
        first = adjust_poses(links)
        second = adjust_poses(links, start=truth)
        for a, b in zip(first.elements, second.elements, strict=True):
            self.assertLess(max(map(abs, a.minus(b))), 1e-9)
        law = links[0].law
        with self.assertRaises(ValueError):
            GroupLink(2, 2, law)
        with self.assertRaises(ValueError):
            adjust_poses([])
        with self.assertRaises(ValueError):
            adjust_poses(links, start=truth[:2])
        with self.assertRaises(ValueError):
            adjust_poses(links, start=[SE3.identity()] * 3)
        with self.assertRaises(ValueError):
            adjust_poses(links, outliers=0.0)
        with self.assertRaises(ValueError):
            adjust_poses(links, priors={7: law})
        with self.assertRaises(ValueError):
            adjust_poses(
                links,
                priors={0: GroupNormal(SO3.identity(), scale_matrix(identity(3), 1))},
            )
        with self.assertRaises(ValueError):
            adjust_poses([GroupLink(0, 1, law), GroupLink(2, 3, law)])
        with self.assertRaises(ValueError):
            first.law(3)
        with self.assertRaises(ValueError):
            first.relative(1, 1)


if __name__ == "__main__":
    unittest.main()
