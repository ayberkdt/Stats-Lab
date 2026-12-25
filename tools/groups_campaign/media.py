"""Bounds of effective properties against closed forms and a simulation.

References:
    [EQ-PDE-PERIOD-001], [EQ-PDE-PERIOD-002], [EQ-PDE-PERIOD-004].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.integrate import quad
from scipy.special import i0

from tools.groups_campaign._tally import Tally
from uncertis.numerics import admath
from uncertis.numerics.pde import EffectiveProperty, effective_property

TWO_PI = 2.0 * math.pi


def _inside(
    tally: Tally,
    result: EffectiveProperty,
    direction: list[float],
    exact: float,
    k: str,
) -> None:
    """Count whether the exact value lies between the bounds.

    References:
        [EQ-PDE-PERIOD-001].

    """
    low, high = result.along(direction)
    room = 1e-12 * exact
    tally.expect(
        low <= exact + room and high >= exact - room, f"{k} {low} {exact} {high}"
    )
    tally.note(f"gap, {k.split()[0]}", (high - low) / exact)


def _layers(rng: random.Random, tally: Tally, k: int) -> None:
    """Compare a picture of layers in one to three directions.

    References:
        [EQ-PDE-PERIOD-001]. Harmonic and arithmetic mean.

    """
    d = 1 + k % 3
    values = [math.exp(rng.uniform(-2.0, 2.0)) for _ in range(rng.randint(2, 5))]
    across, along = 1.0 / float(np.mean(1.0 / np.array(values))), float(np.mean(values))
    axis = rng.randrange(d)
    shape = [1 if j != axis else len(values) for j in range(d)]
    picture = np.array(values).reshape(shape).tolist()
    result = effective_property(picture, rng.randint(1, 3) if d < 3 else 1)
    for j in range(d):
        unit = [float(i == j) for i in range(d)]
        _inside(tally, result, unit, across if j == axis else along, "layers")


def _slanted(rng: random.Random, tally: Tally) -> None:
    """Compare smooth layers that are not parallel to a side.

    References:
        [EQ-PDE-PERIOD-002]. Means over one variable.

    """
    waves = rng.choice(((1, 1), (1, 2), (2, 1), (1, -1)))
    size = rng.uniform(0.3, 1.2)
    tilt = rng.uniform(0.0, 0.4)

    def level(t: Any, m: Any = admath) -> Any:
        """Return the coefficient as a function of the phase."""
        return m.exp(size * (m.sin(t) + tilt * m.cos(2.0 * t)))

    result = effective_property(
        lambda x: level(TWO_PI * (waves[0] * x[0] + waves[1] * x[1])), 32
    )
    mean = quad(lambda t: level(t, math), 0.0, TWO_PI, epsabs=1e-13)[0] / TWO_PI
    inverse = (
        quad(lambda t: 1.0 / level(t, math), 0.0, TWO_PI, epsabs=1e-13)[0] / TWO_PI
    )
    normal = [float(v) for v in waves]
    _inside(tally, result, normal, 1.0 / inverse, "slanted across")
    _inside(tally, result, [normal[1], -normal[0]], mean, "slanted along")


def _products(rng: random.Random, tally: Tally) -> None:
    """Compare products of functions of one variable.

    References:
        [EQ-PDE-PERIOD-002]. Harmonic mean in one variable times mean in the other.

    """
    a, b = rng.uniform(0.2, 1.2), rng.uniform(0.2, 1.2)
    result = effective_property(
        lambda x: admath.exp(
            a * admath.cos(TWO_PI * x[0]) + b * admath.sin(TWO_PI * x[1])
        ),
        32,
    )
    _inside(tally, result, [1.0, 0.0], float(i0(b) / i0(a)), "products")
    _inside(tally, result, [0.0, 1.0], float(i0(a) / i0(b)), "products")


def _turned(rng: random.Random, tally: Tally) -> None:
    """Compare a random picture with its reciprocal.

    References:
        [EQ-PDE-PERIOD-001]. In the plane ``A(1/a) = R A(a)^(-1) R'``.

    """
    shape = (rng.randint(2, 6), rng.randint(2, 6))
    values = np.exp(
        np.array(
            [[rng.gauss(0.0, 1.0) for _ in range(shape[1])] for _ in range(shape[0])]
        )
    )
    one = effective_property(values.tolist(), 2)
    two = effective_property((1.0 / values).tolist(), 2)
    turn = np.array([[0.0, 1.0], [-1.0, 0.0]])
    below = turn @ np.linalg.inv(np.array(two.upper)) @ turn.T
    above = turn @ np.linalg.inv(np.array(two.lower)) @ turn.T
    for name, big, small in (
        ("upper over turned lower", np.array(one.upper), below),
        ("turned upper over lower", above, np.array(one.lower)),
        ("order", np.array(one.upper), np.array(one.lower)),
    ):
        least = float(np.linalg.eigvalsh(big - small)[0])
        tally.expect(least > -1e-12, f"quarter turn, {name} {least}")


def _smooth(tally: Tally) -> None:
    """Measure the gap for smooth media with contrast 10 on 128 cells per direction.

    References:
        [EQ-PDE-PERIOD-002]. The target is one percent.

    """
    half = 0.5 * math.log(10.0)
    media: dict[str, Any] = {
        "egg box": lambda x: admath.exp(
            half * admath.sin(TWO_PI * x[0]) * admath.sin(TWO_PI * x[1])
        ),
        "slanted": lambda x: admath.exp(half * admath.sin(TWO_PI * (x[0] + x[1]))),
        "two waves": lambda x: admath.exp(
            0.5 * half * (admath.sin(TWO_PI * x[0]) + admath.cos(TWO_PI * x[1]))
        ),
    }
    for name, medium in media.items():
        result = effective_property(medium, 128)
        tally.expect(result.gap <= 0.01, f"target for the gap, {name} {result.gap}")
        tally.note("gap on 128 cells", result.gap)
        if name == "egg box":
            _inside(tally, result, [1.0, 0.0], 1.0, "egg-box")


def _spreading(rng: random.Random, tally: Tally, k: int) -> None:
    """Compare the spreading of simulated particles in a potential.

    References:
        [EQ-PDE-PERIOD-004].

    """
    height = (0.8, 1.5, 2.0)[k % 3]

    def factor(x: Sequence[Any]) -> Any:
        """Return ``exp(-V)`` for a potential that couples both variables."""
        waves = admath.cos(TWO_PI * x[0]) * admath.cos(TWO_PI * x[1])
        return admath.exp(-height * waves)

    low, high = effective_property(factor, 40).per_mean().along([1.0, 0.0])
    normal = np.random.default_rng(rng.randrange(2**32))
    particles, step, steps = 20_000, 1e-4, 12_000
    x = normal.random((2, particles))
    size = math.sqrt(2.0 * step)
    early = None
    for n in range(steps):
        c, s = np.cos(TWO_PI * x), np.sin(TWO_PI * x)
        force = height * TWO_PI * np.stack([s[0] * c[1], c[0] * s[1]])
        x += force * step + size * normal.standard_normal((2, particles))
        if n + 1 == steps // 4:
            early = x.copy()
    assert early is not None
    spread = (x - early).var(axis=1).mean() / (2.0 * step * (steps - steps // 4))
    room = 4.0 * spread / math.sqrt(particles) + 0.01
    tally.expect(
        low - room <= spread <= high + room, f"spreading {height} {low} {spread} {high}"
    )
    tally.note("simulated over calculated diffusion", spread / (0.5 * (low + high)))


def media(rng: random.Random, count: int) -> Tally:
    """Compare bounds of random media with closed forms.

    References:
        [EQ-PDE-PERIOD-001], [EQ-PDE-PERIOD-002], [EQ-PDE-PERIOD-004].

    """
    tally = Tally()
    for k in range(count):
        kind = k % 5
        if kind == 0:
            _layers(rng, tally, k // 5)
        elif kind == 1:
            _slanted(rng, tally)
        elif kind == 2:
            contrast = math.exp(rng.uniform(0.5, 4.0))
            board = [[1.0, contrast], [contrast, 1.0]]
            result = effective_property(board, 12)
            _inside(tally, result, [1.0, 0.0], math.sqrt(contrast), "checkerboards")
        elif kind == 3:
            _products(rng, tally)
        else:
            _turned(rng, tally)
    for k in range(3):
        _spreading(rng, tally, k)
    _smooth(tally)
    return tally
