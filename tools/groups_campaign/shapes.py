"""Random sets with known shape, diagrams, regions of events and modes of samples.

References:
    [EQ-TOP-CELL-003], [EQ-TOP-PERS-001], [EQ-TOP-PERS-002], [EQ-TOP-PERS-003],
    [EQ-CERT-REGION-001], [EQ-STAT-MODES-001], [EQ-STAT-MODES-002].

"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from tools.groups_campaign._tally import Tally
from uncertis.numerics import admath
from uncertis.numerics.topology import (
    PersistenceDiagram,
    bottleneck_distance,
    grid_persistence,
    point_persistence,
    set_shape,
)
from uncertis.stats.descriptive import count_modes
from uncertis.stats.distributions import Normal
from uncertis.uq.propagation import certify_regions

Shape = Callable[[Sequence[Any]], Any]
Numbers = tuple[int, ...]


def _ball(outer: float, inner: float = 0.0) -> Shape:
    """Return a ball, or a shell if there is an inner radius.

    References:
        [EQ-TOP-CELL-003]. A level function that is negative inside.

    """

    def level(x: Sequence[Any]) -> Any:
        """Return the level function."""
        square = sum(v * v for v in x)
        if inner == 0.0:
            return square - outer**2
        middle = 0.5 * (outer**2 + inner**2)
        half = 0.5 * (outer**2 - inner**2)
        return (square - middle) ** 2 - half**2

    return level


def _ring(radius: float, outer: float, inner: float = 0.0) -> Shape:
    """Return a solid ring, or a hollow one if there is an inner radius.

    References:
        [EQ-TOP-CELL-003]. A level function that is negative inside.

    """

    def level(x: Sequence[Any]) -> Any:
        """Return the level function."""
        across = admath.sqrt(x[0] ** 2 + x[1] ** 2 + 1e-6) - radius
        square = across**2 + x[2] ** 2
        if inner == 0.0:
            return square - outer**2
        middle = 0.5 * (outer**2 + inner**2)
        half = 0.5 * (outer**2 - inner**2)
        return (square - middle) ** 2 - half**2

    return level


def _kind(rng: random.Random, dimension: int) -> tuple[list[Shape], Numbers]:
    """Return level functions around zero with a size of at most 0.8.

    References:
        [EQ-TOP-CELL-003]. Known numbers of parts, tunnels and cavities.

    """
    scale = rng.uniform(0.75, 1.0)
    if dimension == 2:
        choice = rng.choice(("disc", "ring", "ring with disc"))
        if choice == "disc":
            return [_ball(0.6 * scale)], (1, 0)
        ring = _ball(0.8 * scale, 0.5 * scale)
        if choice == "ring":
            return [ring], (1, 1)
        return [ring, _ball(0.25 * scale)], (2, 1)
    choice = rng.choice(("ball", "shell", "shell with ball", "ring", "hollow ring"))
    if choice == "ball":
        return [_ball(0.6 * scale)], (1, 0, 0)
    if choice == "shell":
        return [_ball(0.8 * scale, 0.5 * scale)], (1, 0, 1)
    if choice == "shell with ball":
        return [_ball(0.8 * scale, 0.5 * scale), _ball(0.25 * scale)], (2, 0, 1)
    if choice == "ring":
        return [_ring(0.55 * scale, 0.22 * scale)], (1, 1, 0)
    return [_ring(0.5 * scale, 0.3 * scale, 0.12 * scale)], (1, 2, 1)


def _set(rng: random.Random, dimension: int) -> tuple[Shape, Numbers, float]:
    """Return a bent and turned union of shapes, its numbers and the size of the box.

    References:
        [EQ-TOP-CELL-003]. A smooth change of coordinates keeps the numbers.

    """
    places = [
        tuple(1.0 * v for v in p) for p in itertools.product((-1, 1), repeat=dimension)
    ]
    rng.shuffle(places)
    count = rng.randint(1, 3 if dimension == 2 else 2)
    pieces: list[tuple[Shape, tuple[float, ...]]] = []
    total = [0] * dimension
    for place in places[:count]:
        shapes, numbers = _kind(rng, dimension)
        shift = tuple(v + rng.uniform(-0.1, 0.1) for v in place)
        pieces += [(shape, shift) for shape in shapes]
        total = [a + b for a, b in zip(total, numbers, strict=True)]
    q, _ = np.linalg.qr(
        np.array([[rng.gauss(0.0, 1.0) for _ in range(dimension)] for _ in total])
    )
    turn = [[float(v) for v in row] for row in q]
    bend = [rng.uniform(-0.25, 0.25) for _ in range(dimension)]
    phase = [rng.uniform(0.0, 6.0) for _ in range(dimension)]

    def level(x: Sequence[Any]) -> Any:
        """Return the product of all level functions in bent coordinates."""
        moved = [
            sum(a * v for a, v in zip(row, x, strict=True))
            + b * admath.sin(x[(k + 1) % dimension] + c)
            for k, (row, b, c) in enumerate(zip(turn, bend, phase, strict=True))
        ]
        value: Any = 1.0
        for shape, shift in pieces:
            value = value * shape([v - s for v, s in zip(moved, shift, strict=True)])
        return value

    # Everything lies within 1.1 sqrt(d) + 0.8 of zero, and bending moves by 0.25.
    return level, tuple(total), math.sqrt(dimension) * 1.35 + 0.85


def topology(rng: random.Random, count: int) -> Tally:
    """Numbers of parts, tunnels and cavities of bent unions of known shapes.

    References:
        [EQ-TOP-CELL-003].

    """
    tally = Tally()
    for k in range(count):
        dimension = 2 + k % 2
        level, numbers, size = _set(rng, dimension)
        box = [(-size, size * 1.01)] * dimension
        found = set_shape(level, box, max_cells=100_000)
        name = f"{dimension} variables"
        tally.outcomes[f"{name}: sets"] += 1
        if found.numbers is None:
            tally.outcomes[f"{name}: undecided"] += 1
            tally.expect(len(found.parts) <= numbers[0], f"lower bound {k} {numbers}")
            continue
        tally.outcomes[f"{name}: decided"] += 1
        tally.expect(found.numbers == numbers, f"numbers {k} {found.numbers} {numbers}")
        tally.note(f"cells, {name}", found.evaluated)
    return tally


def _pairs(diagram: PersistenceDiagram, dimension: int) -> list[tuple[float, float]]:
    """Return the sorted pairs of one dimension.

    References:
        [EQ-TOP-PERS-001]. No equation is evaluated.

    """
    return sorted(
        (f.birth, f.death) for f in diagram.features if f.dimension == dimension
    )


def features(rng: random.Random, count: int) -> Tally:
    """Diagrams and their distances against the library GUDHI, if it is installed.

    References:
        [EQ-TOP-PERS-001], [EQ-TOP-PERS-002], [EQ-TOP-PERS-003].

    """
    tally = Tally()
    try:
        import gudhi
    except ImportError:
        tally.outcomes["skipped, gudhi is not installed"] += 1
        return tally
    normal = np.random.default_rng(rng.randrange(2**32))
    for k in range(count):
        if k % 2 == 0:
            d = 1 + k // 2 % 3
            shape = [rng.randint(3, (60, 16, 7)[d - 1]) for _ in range(d)]
            values = normal.random(shape)
            other = gudhi.CubicalComplex(vertices=values)
            other.persistence(homology_coeff_field=2, min_persistence=0.0)
            mine = grid_persistence(values.tolist())
            top, kind = d, "grids"
        else:
            points = normal.normal(size=(rng.randint(5, 40), 3))
            top = 2 if len(points) > 25 else 3
            tree = gudhi.RipsComplex(points=points).create_simplex_tree(
                max_dimension=top
            )
            tree.persistence(homology_coeff_field=2, min_persistence=0.0)
            other, kind = tree, "points"
            mine = point_persistence(points.tolist(), dimension=top - 1)
        tally.outcomes[kind] += 1
        for j in range(top):
            reference = sorted(
                (float(b), float(e))
                for b, e in other.persistence_intervals_in_dimension(j)
                if b != e
            )
            own = _pairs(mine, j)
            same = len(own) == len(reference) and all(
                math.isclose(a, c, rel_tol=1e-9, abs_tol=1e-12)
                and (b == d or math.isclose(b, d, rel_tol=1e-9))
                for (a, b), (c, d) in zip(own, reference, strict=True)
            )
            tally.expect(same, f"pairs of {kind} {k} {j} {len(own)} {len(reference)}")
            if kind == "grids" and d == 2:
                near = grid_persistence((values + 0.1 * normal.random(shape)).tolist())
                finite = [
                    [p for p in _pairs(v, j) if math.isfinite(p[1])]
                    for v in (mine, near)
                ]
                distance = gudhi.bottleneck_distance(*map(np.array, finite))
                ends = [
                    [p[0] for p in _pairs(v, j) if not math.isfinite(p[1])]
                    for v in (mine, near)
                ]
                for a, b in zip(*ends, strict=True):
                    distance = max(distance, abs(a - b))
                tally.expect(
                    abs(bottleneck_distance(mine, near, j) - distance) < 1e-9,
                    f"distance of diagrams {k} {j}",
                )
    return tally


def regions(rng: random.Random, count: int) -> Tally:
    """Separate regions of events with a closed form.

    References:
        [EQ-CERT-REGION-001].

    """
    tally = Tally()
    normal = Normal(0.0, 1.0)
    for k in range(count):
        if k % 2 == 0:
            d = rng.randint(2, 3)
            a = [rng.gauss(0.0, 1.0) for _ in range(d)]
            low, high = sorted(rng.uniform(0.5, 3.0) for _ in range(2))

            def model(x: Any, a: Any = a, c: float = low, b: float = high) -> Any:
                """Return the product of the distances to two planes."""
                y = sum(v * w for v, w in zip(a, x, strict=True))
                return (y + c * math.hypot(*a)) * (b * math.hypot(*a) - y)

            exact = [0.5 * math.erfc(v / math.sqrt(2.0)) for v in (low, high)]
            expected = 2
        else:
            d = 2
            low, high = sorted(rng.uniform(0.3, 2.5) for _ in range(2))
            if high - low < 0.2:
                high += 0.2

            def model(x: Any, c: float = low, b: float = high) -> Any:
                """Return a level function of a ring and of all far points."""
                r = x[0] ** 2 + x[1] ** 2
                return (r - c * c) * (r - b * b) * (3.5**2 - r)

            exact = [
                math.exp(-0.5 * low**2) - math.exp(-0.5 * high**2),
                math.exp(-0.5 * 3.5**2),
            ]
            expected = 2
        found = certify_regions(model, [normal] * d, gap=0.2, outside=1e-7)
        tally.outcomes["complete" if found.complete else "not complete"] += 1
        tally.expect(len(found) <= expected, f"number {k} {len(found)}")
        if found.complete:
            tally.expect(len(found) == expected, f"proved number {k} {len(found)}")
            for r, p in zip(found.regions, sorted(exact, reverse=True), strict=True):
                inside = r.lower <= p <= r.upper + found.outside
                tally.expect(inside, f"probability {k} {r.lower} {p} {r.upper}")
        bottom, top = found.probability
        tally.expect(bottom <= sum(exact) <= top, f"sum {k} {bottom} {top}")
    return tally


#: Laws with one mode.
ONE_MODE: dict[str, Callable[[random.Random], float]] = {
    "uniform": lambda r: r.random(),
    "normal": lambda r: r.gauss(0.0, 1.0),
    "exponential": lambda r: r.expovariate(1.0),
    "triangular": lambda r: r.random() + r.random(),
    "Student, 3": lambda r: (
        r.gauss(0.0, 1.0) / math.sqrt(r.gammavariate(1.5, 2.0) / 3.0)
    ),
}


def modes(rng: random.Random, count: int) -> Tally:
    """Count false second modes of laws with one mode, and second modes that exist.

    References:
        [EQ-STAT-MODES-001], [EQ-STAT-MODES-002].

    """
    tally = Tally()
    # 99 % range of a binomial law with the share 5 %.
    weights = [
        math.comb(count, j) * 0.05**j * 0.95 ** (count - j) for j in range(count + 1)
    ]
    total, last = 0.0, 0
    while total < 0.995:
        total += weights[last]
        last += 1
    for name, law in ONE_MODE.items():
        by_test = by_band = 0
        for k in range(count):
            size = (50, 200)[k % 2]
            found = count_modes(
                [law(rng) for _ in range(size)], replicates=399, seed=k, distances=1
            )
            by_test += found.p_value <= 0.05
            by_band += found.at_least > 1
        tally.outcomes[f"{name}: second mode by the test"] = by_test
        tally.outcomes[f"{name}: second mode by the band"] = by_band
        tally.expect(by_test < last, f"test: {name} {by_test} > {last - 1}")
        tally.expect(by_band < last, f"band: {name} {by_band} > {last - 1}")
    for size in (100, 400, 1600):
        by_test = by_band = 0
        for k in range(count // 4):
            sample = [rng.gauss(rng.choice((-2.0, 2.0)), 1.0) for _ in range(size)]
            found = count_modes(sample, replicates=199, seed=k, distances=1)
            by_test += found.p_value <= 0.05
            by_band += found.at_least > 1
        name = f"two groups, 4 deviations apart, {size} values"
        tally.outcomes[f"{name}: by the test, of {count // 4}"] = by_test
        tally.outcomes[f"{name}: by the band, of {count // 4}"] = by_band
    return tally
