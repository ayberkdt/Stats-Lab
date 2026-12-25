"""Tubes of lifted models and plans with a guarantee against simulations.

References:
    [EQ-OPER-LIFT-001], [EQ-OPER-LIFT-002], [EQ-OPER-LIFT-003].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from tools.groups_campaign._tally import Tally
from uncertis.dynamics.control import ControlAffineSystem
from uncertis.dynamics.operators import (
    LiftedController,
    LiftedPredictor,
    lifted_predictor,
)
from uncertis.numerics import admath

Rates = Callable[[float, Any, Sequence[float]], list[float]]
Pair = tuple[float, float]


def _one_torque(size: int) -> tuple[Callable[[Any], list[Any]], ...]:
    """Return an input that acts on the last state.

    References:
        [EQ-OPER-LIFT-001].

    """
    return (lambda x: [float(k == size - 1) + 0.0 * x[0] for k in range(size)],)


#: Name, system, the same rates in plain floats, region, size of inputs, degrees.
CASES: list[
    tuple[str, ControlAffineSystem, Rates, list[Pair], list[float], tuple[int, ...]]
] = [
    (
        "pendulum",
        ControlAffineSystem(
            2,
            _one_torque(2),
            drift=lambda x: [x[1], -1.0 * admath.sin(x[0]) - 0.3 * x[1]],
        ),
        lambda t, x, u: [x[1], -math.sin(x[0]) - 0.3 * x[1] + u[0]],
        [(-1.0, 1.0), (-1.0, 1.0)],
        [0.5],
        (1, 3, 5),
    ),
    (
        "two wells",
        ControlAffineSystem(
            2,
            _one_torque(2),
            drift=lambda x: [x[1], x[0] - x[0] ** 3 - 0.2 * x[1]],
        ),
        lambda t, x, u: [x[1], x[0] - x[0] ** 3 - 0.2 * x[1] + u[0]],
        [(-1.3, 1.3), (-1.0, 1.0)],
        [0.4],
        (1, 3, 5),
    ),
    (
        "self-excited oscillator",
        ControlAffineSystem(
            2,
            _one_torque(2),
            drift=lambda x: [x[1], 0.5 * (1.0 - x[0] ** 2) * x[1] - x[0]],
        ),
        lambda t, x, u: [x[1], 0.5 * (1.0 - x[0] ** 2) * x[1] - x[0] + u[0]],
        [(-1.2, 1.2), (-1.2, 1.2)],
        [0.5],
        (1, 3, 5),
    ),
    (
        "two tanks",
        ControlAffineSystem(
            2,
            (lambda x: [1.0 + 0.0 * x[0], 0.0 * x[0]],),
            drift=lambda x: [
                0.4 - 0.5 * admath.sqrt(x[0]),
                0.5 * admath.sqrt(x[0]) - 0.4 * admath.sqrt(x[1]),
            ],
        ),
        lambda t, x, u: [
            0.4 - 0.5 * math.sqrt(x[0]) + u[0],
            0.5 * math.sqrt(x[0]) - 0.4 * math.sqrt(x[1]),
        ],
        [(0.4, 1.6), (0.4, 1.6)],
        [0.3],
        (1, 3, 5),
    ),
    (
        "spinning body",
        ControlAffineSystem(
            3,
            tuple(
                lambda x, i=i: [float(i == k) + 0.0 * x[0] for k in range(3)]
                for i in range(3)
            ),
            drift=lambda x: [
                -0.5 * x[1] * x[2],
                0.8 * x[2] * x[0],
                -0.4 * x[0] * x[1],
            ],
        ),
        lambda t, x, u: [
            -0.5 * x[1] * x[2] + u[0],
            0.8 * x[2] * x[0] + u[1],
            -0.4 * x[0] * x[1] + u[2],
        ],
        [(-1.0, 1.0)] * 3,
        [0.2] * 3,
        (1, 2, 3),
    ),
]


def _moved(
    rates: Rates, start: Any, inputs: Sequence[float], force: Any, step: float
) -> Any:
    """Return the states during a step at 41 times.

    References:
        [EQ-OPER-LIFT-002]. A Runge-Kutta method of order eight.

    """
    found = solve_ivp(
        lambda t, x: np.asarray(rates(t, x, inputs)) + force,
        (0.0, step),
        start,
        method="DOP853",
        rtol=1e-12,
        atol=1e-13,
        t_eval=np.linspace(0.0, step, 41),
    )
    return found.y.T


def predictions(rng: random.Random, count: int) -> Tally:
    """Compare tubes and closed loops with simulations.

    References:
        [EQ-OPER-LIFT-002], [EQ-OPER-LIFT-003].

    """
    tally = Tally()
    draw = np.random.default_rng(rng.getrandbits(64))
    models: dict[tuple[str, int], LiftedPredictor] = {}
    for trial in range(count):
        name, system, rates, region, sizes, degrees = CASES[trial % len(CASES)]
        degree = degrees[(trial // len(CASES)) % len(degrees)]
        if (name, degree) not in models:
            models[name, degree] = lifted_predictor(system, region, degree)
        model = models[name, degree]
        steps, step = int(draw.integers(10, 31)), float(draw.uniform(0.02, 0.08))
        plan = [[float(draw.uniform(-u, u)) for u in sizes] for _ in range(steps)]
        middle = [0.5 * (a + b) for a, b in region]
        half = [0.5 * (b - a) for a, b in region]
        start = [
            m + 0.5 * h * draw.uniform(-1, 1) for m, h in zip(middle, half, strict=True)
        ]
        doubt = [float(draw.choice([0.0, 0.01])) * h for h in half]
        push = [float(draw.choice([0.0, 0.02])) * h for h in half]
        tube = model.tube(start, plan, step, start_error=doubt, force=push)
        x = np.array(start) + 0.999 * np.array(doubt) * draw.choice([-1, 1], len(half))
        for k in range(tube.valid):
            force = 0.999 * np.array(push) * draw.choice([-1, 1], len(half))
            path = _moved(rates, x, plan[k], force, step)
            x = path[-1]
            tally.expect(tube.contains(k + 1, x), f"{name} {degree} step {k}")
            tally.expect(
                bool(
                    np.all(path >= np.array(tube.lower[k + 1]) - 1e-11)
                    and np.all(path <= np.array(tube.upper[k + 1]) + 1e-11)
                ),
                f"{name} {degree} during step {k}",
            )
        if tube.valid == steps and not any(doubt) and not any(push):
            error = float(np.max(np.abs(x - np.array(tube.states[-1]))))
            if error > 1e-12:
                tally.note(
                    f"radius / error, degree {degree}", max(tube.radii[-1]) / error
                )
        tally.outcomes[
            "whole tube valid" if tube.valid == steps else "left the region"
        ] += 1
    for trial in range(count // 3):
        _closed_loop(draw, trial, models, tally)
    return tally


def _closed_loop(draw: Any, trial: int, models: Any, tally: Tally) -> None:
    """Run a controller for fifteen steps and check the limits at all times.

    References:
        [EQ-OPER-LIFT-003].

    """
    name, _, rates, region, sizes, _ = CASES[trial % 3]
    model = models[name, 3]
    half = [0.5 * (b - a) for a, b in region]
    limits = [(-h * draw.uniform(0.3, 0.7), h * draw.uniform(0.3, 0.7)) for h in half]
    push = np.array([0.0, float(draw.choice([0.0, 0.05]))])
    control = LiftedController(
        model,
        step=0.1,
        horizon=8,
        state_weights=(10.0, 1.0),
        input_weights=(0.05,),
        limits=limits,
        effort=[(-2.0 * u, 2.0 * u) for u in sizes],
        target=(float(draw.uniform(-0.8, 0.8)), 0.0),
        force=push.tolist(),
        rounds=5,
    )
    x = np.array([float(draw.uniform(0.6 * a, 0.6 * b)) for a, b in limits])
    promised = 0
    for k in range(15):
        try:
            action = control.act(x.tolist())
        except ValueError:
            tally.outcomes["left the region of the model"] += 1
            break
        promised = action.guaranteed
        force = push * draw.choice([-1, 1], 2)
        path = _moved(rates, x, action.inputs, force, 0.1)
        x = path[-1]
        if promised:
            worst = max(
                max(a - path[:, i].min(), path[:, i].max() - b)
                for i, (a, b) in enumerate(limits)
            )
            tally.expect(worst <= 1e-11, f"loop {trial} step {k}: {worst:.1e}")
            tally.note("distance to the nearest limit", max(-worst, 0.0))
        tally.outcomes[
            "step with a guarantee" if promised else "step without a guarantee"
        ] += 1
