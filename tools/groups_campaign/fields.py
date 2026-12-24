"""Diffusion equations with noise in space and time.

References:
    [EQ-SPDE-MODE-001], [EQ-SPDE-TAIL-001], [EQ-SPDE-LIK-001], [EQ-SPDE-EXP-001].

"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import scipy.stats

from tools.groups_campaign._tally import Tally
from uncertis.dynamics.stochastic import (
    FieldNoise,
    StochasticField,
    simulate_reaction,
)

Array = Any
LONG = {1: 40_000, 2: 700, 3: 90}


def _random(draw: Any, sides: int, *, smooth: float = 0.0) -> StochasticField:
    """Return a random field that has values at points.

    References:
        [EQ-SPDE-MODE-001].

    """
    least = max(0.5 * sides - 0.75, 0.0)
    smoothness = least + float(draw.choice([0.0, draw.uniform(0.0, 2.0)])) + smooth
    noise = FieldNoise(
        float(draw.uniform(0.1, 1.0)), float(draw.uniform(0.05, 1.0)), smoothness
    )
    return StochasticField(
        tuple(draw.uniform(0.5, 3.0, sides).tolist()),
        float(10.0 ** draw.uniform(-2.0, 0.5)),
        noise,
        float(draw.uniform(0.01, 1.0)),
        str(draw.choice(["zero", "insulated", "periodic"])),
    )


def _long_sum(field: StochasticField, first: Any, second: Any, lag: float) -> float:
    """Return a covariance from a very long sum over all waves.

    References:
        [EQ-SPDE-MODE-001].

    """
    count = LONG[len(field.lengths)]
    lines, squares = [], []
    for x, y, size in zip(first, second, field.lengths, strict=True):
        if field.boundary == "zero":
            w = math.pi / size * np.arange(1, count + 1)
            lines.append(2.0 / size * np.sin(w * x) * np.sin(w * y))
        elif field.boundary == "insulated":
            w = math.pi / size * np.arange(count)
            lines.append(2.0 / size * np.cos(w * x) * np.cos(w * y))
            lines[-1][0] = 1.0 / size
        else:
            w = 2.0 * math.pi / size * np.arange(count)
            lines.append(2.0 / size * np.cos(w * (x - y)))
            lines[-1][0] = 1.0 / size
        squares.append(w**2)
    m, shape = squares[0], lines[0]
    for square, line in zip(squares[1:], lines[1:], strict=True):
        m = m[..., None] + square
        shape = shape[..., None] * line
    rate = field.conductivity * m + field.decay
    power = (1.0 + field.noise.length**2 * m) ** -field.noise.smoothness
    noise = field.noise.strength**2 * power
    return float(np.sum(noise / (2.0 * rate) * np.exp(-rate * lag) * shape))


def fields(rng: random.Random, count: int) -> Tally:
    """Compare covariances, likelihoods and orders of schemes with references.

    References:
        [EQ-SPDE-MODE-001], [EQ-SPDE-TAIL-001], [EQ-SPDE-LIK-001], [EQ-SPDE-EXP-001].

    """
    tally = Tally()
    draw = np.random.default_rng(rng.getrandbits(64))
    for trial in range(count):
        sides = 1 + trial % 3
        field = _random(draw, sides)
        points = [
            tuple((draw.uniform(0.0, 1.0, sides) * field.lengths).tolist())
            for _ in range(2)
        ]
        lag = float(draw.choice([0.0, draw.uniform(0.0, 0.5)]))
        found = field.covariance(*points, lag=lag, modes=(41, 21, 9)[sides - 1])
        exact = _long_sum(field, *points, lag)
        error = abs(found.value - exact)
        tally.expect(error <= found.neglected, f"field {trial}: {error}")
        same = field.covariance(points[0], points[0], modes=(41, 21, 9)[sides - 1])
        exact = _long_sum(field, points[0], points[0], 0.0)
        rest = exact - same.value
        tally.expect(rest <= same.neglected, f"variance {trial}: {rest}")
        if rest > 0.0:
            tally.note(
                "bound of the omitted variance / variance", same.neglected / rest
            )
    for trial in range(count // 2):
        field = _random(draw, 1, smooth=1.0)
        places = [(float(v) * field.lengths[0],) for v in draw.uniform(0.05, 0.95, 3)]
        times = np.cumsum(draw.uniform(0.01, 0.6, 12)).tolist()
        deviation = float(10.0 ** draw.uniform(-2.0, -0.5))
        cover = np.array(
            [
                [
                    field.covariance(p, q, lag=abs(s - t), modes=301).value
                    for t in times
                    for q in places
                ]
                for s in times
                for p in places
            ]
        )
        law = scipy.stats.multivariate_normal(
            np.zeros(len(cover)), cover + deviation**2 * np.eye(len(cover))
        )
        values = law.rvs(random_state=draw)
        found = field.log_likelihood(
            places, times, values.reshape(12, 3).tolist(), deviation, modes=61
        )
        error = abs(found.value - float(law.logpdf(values)))
        room = 1e-7 + 40.0 * found.unresolved
        tally.expect(error <= room, f"likelihood {trial}: {error:.1e} > {room:.1e}")
        tally.note("error of a likelihood", error)
    for trial in range(max(count // 10, 1)):
        field = _random(draw, 1)
        a, b = draw.uniform(-1.0, 1.0, 2)

        def reaction(u: Array, a: float = a, b: float = b) -> Array:
            """Return a reaction that is bounded from above.

            References:
                [EQ-SPDE-EXP-001].

            """
            return a * u + b * u**2 / (1.0 + u**2) - 0.3 * u**3

        errors = [
            simulate_reaction(
                field, reaction, 1.0, steps=n, modes=31, paths=400, seed=trial
            ).step_error
            for n in (32, 128)
        ]
        order = math.log(errors[0] / errors[1]) / math.log(4.0)
        tally.expect(order >= 0.85, f"reaction {trial}: order {order:.2f}")
        tally.note("order in time with additive noise", order)
    return tally
