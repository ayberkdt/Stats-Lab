"""Plans of ``steer`` against an independent integration.

References:
    [EQ-CTRL-STEER-001], [EQ-CTRL-STEER-002].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any

from scipy.integrate import solve_ivp

from tools.groups_campaign._tally import Tally
from uncertis.dynamics.control import ControlAffineSystem, steer
from uncertis.numerics import admath

Fields = Callable[[Any, Any], list[list[Any]]]


def _vehicle(x: Any, m: Any) -> list[list[Any]]:
    """Return speed and turning rate of a vehicle."""
    return [[m.cos(x[2]), m.sin(x[2]), 0.0], [0.0, 0.0, 1.0]]


def _car(x: Any, m: Any) -> list[list[Any]]:
    """Return speed of a car and rate of its wheel."""
    return [[m.cos(x[2]), m.sin(x[2]), m.tan(x[3]), 0.0], [0.0, 0.0, 0.0, 1.0]]


def _trailer(x: Any, m: Any) -> list[list[Any]]:
    """Return speed and turning rate of a vehicle with a trailer."""
    return [
        [m.cos(x[2]), m.sin(x[2]), 0.0, m.sin(x[2] - x[3])],
        [0.0, 0.0, 1.0, 0.0],
    ]


def _area(x: Any, m: Any) -> list[list[Any]]:
    """Return motions in a plane with twice the enclosed area as third state."""
    return [[1.0, 0.0, -x[1]], [0.0, 1.0, x[0]]]


def _chain(x: Any, m: Any) -> list[list[Any]]:
    """Return the chain with five states, which needs brackets of four fields."""
    return [[1.0, 0.0, x[1], x[2], x[3]], [0.0, 1.0, 0.0, 0.0, 0.0]]


def _satellite(x: Any, m: Any) -> list[list[Any]]:
    """Return an attitude with rates about two axes, in Rodrigues parameters."""
    size = x[0] * x[0] + x[1] * x[1] + x[2] * x[2]

    def turned(w: Sequence[float]) -> list[Any]:
        """Return the rates of the parameters."""
        along = x[0] * w[0] + x[1] * w[1] + x[2] * w[2]
        cross = [
            x[1] * w[2] - x[2] * w[1],
            x[2] * w[0] - x[0] * w[2],
            x[0] * w[1] - x[1] * w[0],
        ]
        return [
            0.25 * ((1.0 - size) * a + 2.0 * b + 2.0 * along * c)
            for a, b, c in zip(w, cross, x, strict=True)
        ]

    return [turned((1.0, 0.0, 0.0)), turned((0.0, 1.0, 0.0))]


#: Fields, number of states, half width of the random states, number of waves.
SYSTEMS: dict[str, tuple[Fields, int, float, int]] = {
    "vehicle": (_vehicle, 3, 1.0, 2),
    "car": (_car, 4, 1.0, 2),
    "trailer": (_trailer, 4, 1.0, 2),
    "area": (_area, 3, 1.0, 2),
    "chain": (_chain, 5, 1.0, 3),
    "satellite": (_satellite, 3, 0.5, 2),
}


def steering(rng: random.Random, count: int) -> Tally:
    """Check the end points of plans between random states.

    References:
        [EQ-CTRL-STEER-001], [EQ-CTRL-STEER-002].

    """
    tally = Tally()
    for name, (fields, n, size, waves) in SYSTEMS.items():
        system = ControlAffineSystem(
            n,
            tuple(
                lambda x, k=k, fields=fields: [
                    v + 0.0 * x[0] for v in fields(x, admath)[k]
                ]
                for k in range(2)
            ),
        )
        reached = 0
        for k in range(count):
            start, goal = (
                [rng.uniform(-size, size) for _ in range(n)] for _ in range(2)
            )
            plan = steer(system, start, goal, waves=waves, seed=k, effort_steps=5)
            tally.note(f"integrations, {name}", plan.evaluations)
            if not plan.reached:
                tally.outcomes[f"{name}: reported as not reached"] += 1
                continue
            reached += 1

            def rate(
                t: float, x: Any, plan: Any = plan, fields: Fields = fields
            ) -> list[float]:
                """Return the rates in plain floats, with waves written out."""
                u = [
                    w[0]
                    + sum(
                        w[2 * j - 1] * math.cos(2.0 * math.pi * j * t)
                        + w[2 * j] * math.sin(2.0 * math.pi * j * t)
                        for j in range(1, len(w) // 2 + 1)
                    )
                    for w in plan.waves
                ]
                a, b = fields(x, math)
                return [u[0] * p + u[1] * q for p, q in zip(a, b, strict=True)]

            end = solve_ivp(
                rate, (0.0, 1.0), start, method="DOP853", rtol=1e-13, atol=1e-13
            ).y[:, -1]
            miss = max(abs(a - b) for a, b in zip(end, goal, strict=True))
            tally.expect(miss <= 1e-9, f"{name} {k} {miss}")
            tally.note(f"distance, {name}", miss)
        tally.outcomes[f"{name}: reached"] = reached
        tally.expect(
            reached >= 0.95 * count, f"target of 95 %, {name} {reached} of {count}"
        )
    return tally
