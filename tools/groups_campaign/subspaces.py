"""Subspaces, spaces between parameters, and models for all parameters.

References:
    [EQ-OPT-GRASS-001], [EQ-OPT-GRASS-002], [EQ-REDUCE-PARAM-001],
    [EQ-REDUCE-PARAM-002].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from typing import Any

import mpmath as mp
import numpy as np

from tools.groups_campaign._tally import Tally
from uncertis.dynamics.reduction import (
    LinearSystem,
    SpaceFamily,
    balanced_truncation,
    reduce_family,
)
from uncertis.numerics.optimize import Grassmann

FREQUENCIES = [0.0, *(10.0**e for e in np.linspace(-2.0, 4.0, 60))]


def _ways(rng: random.Random, tally: Tally) -> None:
    """Compare exponential, logarithm and distance with 50 digits.

    References:
        [EQ-OPT-GRASS-001], [EQ-OPT-GRASS-002].

    """
    n = rng.randint(2, 8)
    p = rng.randint(1, n - 1)
    space = Grassmann(n, p)
    x = space.spanned([[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(p)])
    size = 10.0 ** rng.uniform(-10.0, 0.17)
    v = space.project_tangent(x, [rng.gauss(0.0, 1.0) for _ in range(n * p)])
    top = float(np.linalg.norm(np.array(v).reshape(n, p), 2))
    v = tuple(size * a / top for a in v)
    a, b = (mp.matrix(np.array(w).reshape(n, p).tolist()) for w in (x, v))
    a = a * mp.inverse(mp.cholesky(a.T * a)).T
    b = b - a * (a.T * b)
    u, s, w = mp.svd_r(b, full_matrices=False)
    cosine, sine = (mp.diag([f(t) for t in s]) for f in (mp.cos, mp.sin))
    end = a * w.T * cosine * w + u * sine * w
    y = space.exponential(x, v)
    found = mp.matrix(np.array(y).reshape(n, p).tolist())
    miss = float(max(abs(t) for t in end - found))
    tally.expect(miss <= 1e-12, f"exponential {n} {p} {size} {miss}")
    tally.note("error of the exponential", miss)
    m = a.T * found
    u, s, w = mp.svd_r((found - a * m) * mp.inverse(m), full_matrices=False)
    way = u * mp.diag([mp.atan(t) for t in s]) * w
    back = mp.matrix(np.array(space.logarithm(x, y)).reshape(n, p).tolist())
    miss = float(max(abs(t) for t in way - back))
    tally.expect(miss <= 1e-12, f"logarithm {n} {p} {size} {miss}")
    tally.note("error of the logarithm", miss)
    exact = float(mp.sqrt(sum(mp.atan(t) ** 2 for t in s)))
    miss = abs(space.distance(x, y) - exact)
    tally.expect(miss <= 1e-12, f"distance {n} {p} {size} {miss}")


def _rod(
    shares: Callable[[float], float], convection: float, n: int = 36
) -> LinearSystem:
    """Return a rod with heat from the left and two sensors.

    References:
        [EQ-REDUCE-SYS-001].

    """
    parts = [shares((i + 0.5) / (n + 1)) for i in range(n + 1)]
    a = np.zeros((n, n))
    for i in range(n):
        a[i, i] -= convection
        for j, k in ((i - 1, parts[i]), (i + 1, parts[i + 1])):
            a[i, i] -= k * n**2
            if 0 <= j < n:
                a[i, j] += k * n**2
    inputs = [[float(n) * (i == 0)] for i in range(n)]
    outputs = [
        [float(j == n // 2) for j in range(n)],
        [float(j == n - 3) for j in range(n)],
    ]
    return LinearSystem(a.tolist(), inputs, outputs)


def _layer(p: Any) -> LinearSystem:
    """Return a rod with a layer of another conductivity."""
    return _rod(lambda x: 10.0**p if 1 / 3 < x < 2 / 3 else 1.0, 0.5)


def _position(p: Any) -> LinearSystem:
    """Return a rod whose smooth weak spot has a position."""
    return _rod(lambda x: 1.0 - 0.8 * math.exp(-(((x - p) / 0.12) ** 2)), 0.5)


def _two(p: Any) -> LinearSystem:
    """Return a rod with a layer and with a loss of heat along its side."""
    return _rod(lambda x: 10.0 ** p[0] if 1 / 3 < x < 2 / 3 else 1.0, 10.0 ** p[1])


def _response(system: LinearSystem) -> np.ndarray:
    """Return the transfer function on all frequencies."""
    a, b, c = (np.array(m) for m in (system.state, system.inputs, system.outputs))
    one = np.eye(len(a))
    return np.array([c @ np.linalg.solve(1j * w * one - a, b) for w in FREQUENCIES])


def _distance(model: LinearSystem, full: np.ndarray) -> float:
    """Return the largest error of a transfer function over all frequencies."""
    return float(max(np.linalg.norm(m, 2) for m in _response(model) - full))


def _between(
    tally: Tally,
    name: str,
    build: Callable[[Any], LinearSystem],
    nodes: list[Any],
    places: list[Any],
) -> None:
    """Count how often an interpolated model beats the nearest given one.

    References:
        [EQ-REDUCE-PARAM-001].

    """
    given = [balanced_truncation(build(p), order=4) for p in nodes]
    lifts, tests = [m.lift for m in given], [m.restriction for m in given]
    families = {
        "with tests": SpaceFamily(nodes, lifts, tests),
        "one space": SpaceFamily(nodes, lifts),
    }
    name = f"{name}, {len(nodes)} given"
    won = dict.fromkeys(families, 0)
    refused = dict.fromkeys(families, 0)
    for p in places:
        system = build(p)
        full = _response(system)
        near = min(
            range(len(nodes)),
            key=lambda k: math.dist(
                families["one space"].parameters[k], p if isinstance(p, tuple) else (p,)
            ),
        )
        nearest = _distance(given[near].model, full)
        tally.note(f"{name}: error of the nearest model", nearest)
        for kind, family in families.items():
            try:
                error = _distance(family.model(system, p), full)
            except ValueError:
                refused[kind] += 1
                continue
            won[kind] += error < nearest
            tally.note(f"{name}: error {kind}", error)
    for kind in families:
        tally.outcomes[f"{name}, {kind}: better than the nearest model"] = won[kind]
        tally.outcomes[f"{name}, {kind}: refused"] = refused[kind]


def subspaces(rng: random.Random, count: int) -> Tally:
    """Check ways between spaces, interpolated models and families with a bound.

    References:
        [EQ-OPT-GRASS-002], [EQ-REDUCE-PARAM-001], [EQ-REDUCE-PARAM-002].

    """
    tally = Tally()
    with mp.workdps(50):
        for _ in range(4 * count):
            _ways(rng, tally)

    def line(a: float, b: float, n: int) -> list[float]:
        """Return evenly spaced values."""
        return [float(v) for v in np.linspace(a, b, n)]

    def grid(n: int) -> list[tuple[float, float]]:
        """Return pairs of evenly spaced values."""
        return [(a, b) for a in line(-1.0, 1.0, n) for b in line(-1.0, 1.0, n)]

    problems: list[tuple[str, Callable[[Any], LinearSystem], list[Any], Any]] = [
        ("layer", _layer, [line(-1.0, 1.0, 5)], lambda: rng.uniform(-1.0, 1.0)),
        (
            "position",
            _position,
            [line(0.2, 0.8, 5), line(0.2, 0.8, 9)],
            lambda: rng.uniform(0.2, 0.8),
        ),
        (
            "two",
            _two,
            [grid(3), grid(5)],
            lambda: tuple(rng.uniform(-1.0, 1.0) for _ in range(2)),
        ),
    ]
    for name, build, choices, draw in problems:
        places = [draw() for _ in range(count)]
        for nodes in choices:
            _between(tally, name, build, nodes, places)
        whole = reduce_family(build, choices[0], 1e-4)
        tally.expect(whole.converged, f"family {name} {whole.bound}")
        for p in places:
            model = whole.at(p, tolerance=1e-3)
            true = _distance(model.model, _response(build(p)))
            tally.expect(true <= model.error, f"bound {name} {p} {true} {model.error}")
            tally.note(f"bound over error, {name}", model.error / max(true, 1e-300))
    return tally
