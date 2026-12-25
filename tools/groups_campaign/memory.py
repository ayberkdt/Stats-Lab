"""Function of Mittag-Leffler, equations with memory, and memory as states.

References:
    [EQ-FRAC-ML-001], [EQ-FRAC-IVP-001], [EQ-REDUCE-MEM-001].

"""

from __future__ import annotations

import cmath
import math
import random
from typing import Any

import mpmath as mp
import numpy as np

from tools.groups_campaign._tally import Tally
from uncertis.dynamics.reduction import (
    LinearSystem,
    balanced_truncation,
    memory_states,
    with_memory,
)
from uncertis.numerics.fractional import mittag_leffler, solve_fractional


def _reference(z: complex, a: float, b: float) -> complex:
    """Return the function by its power series or its series for large arguments.

    References:
        [EQ-FRAC-ML-001]. At least 45 digits, more where the series has a cancellation.

    """
    big = float(abs(z)) ** (1.0 / a) if math.log(abs(z)) / a < 700.0 else math.inf
    if big < 400.0:
        with mp.workdps(int(big * 0.87) + 45):
            total, power, k = mp.mpf(0), mp.mpf(1), 0
            while True:
                term = power * mp.rgamma(mp.mpf(a) * k + mp.mpf(b))
                total += term
                if k * a > big + 5.0 and abs(term) < mp.mpf(10) ** -45 * abs(total):
                    return complex(total)
                power *= mp.mpmathify(z)
                k += 1
    with mp.workdps(45):
        x, order, second = mp.mpmathify(z), mp.mpf(a), mp.mpf(b)
        total = mp.mpf(0)
        for turn in (-1, 0, 1):
            angle = (mp.arg(x) + 2 * mp.pi * turn) / order
            if -mp.pi < angle <= mp.pi:
                p = abs(x) ** (1 / order) * mp.expj(angle)
                total += p ** (1 - second) * mp.exp(p) / order
        last, k = mp.inf, 1
        while k < 5000:
            term = -(x**-k) * mp.rgamma(second - order * k)
            if term and k * a > 10.0 and abs(term) > last:
                break
            total += term
            last = abs(term) or last
            if last < mp.mpf(10) ** -40 * abs(total):
                break
            k += 1
        return complex(total)


def _function(rng: random.Random, tally: Tally) -> None:
    """Compare one value with its reference.

    References:
        [EQ-FRAC-ML-001].

    """
    whole = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 1.0, 1.001, 1.5, 1.95, 2.0]
    a = rng.choice(whole) if rng.random() < 0.5 else rng.uniform(0.02, 2.0)
    b = rng.choice(
        [1.0, a, a + 1.0, 2.0, rng.uniform(0.05, 3.0), rng.uniform(3.0, 12.0)]
    )
    size, way = 10.0 ** rng.uniform(-6.0, 6.0), rng.randrange(3)
    angle = rng.uniform(-math.pi, math.pi)
    z = complex([-size, size * cmath.exp(1j * angle), min(size, 10.0)][way])
    turn = abs(cmath.phase(z)) / a
    root = math.log(abs(z)) / a
    if turn < math.pi and (
        root > 25.0 or math.exp(root) * abs(math.cos(turn)) > 600.0 > 0.0
    ):
        return
    known = _reference(z, a, b)
    found = complex(mittag_leffler(z, a, b))
    if abs(known) < 1e-290:
        return
    # A result near a zero, or one that turns fast, loses digits with its argument.
    slip = abs(_reference(z * (1.0 + 2.0**-52), a, b) - known) / abs(known)
    miss = abs(found - known) / abs(known)
    tally.note("relative error of the function", miss)
    tally.outcomes["values"] += 1
    tally.outcomes["values above 1e-12"] += miss > 1e-12
    tally.expect(
        miss <= 1e-12 + 32.0 * slip, f"function {a} {b} {z} {miss:.1e} {slip:.1e}"
    )


def _solution(rng: random.Random, tally: Tally) -> None:
    """Compare one solution with a known form.

    References:
        [EQ-FRAC-IVP-001], [EQ-FRAC-ML-001].

    """
    a = rng.uniform(0.1, 1.0)
    kind = rng.randrange(4)
    if kind == 0:
        # A linear system with two complex rates of growth, mixed.
        rate, turn = -rng.uniform(0.2, 3.0), rng.uniform(0.0, 3.0)
        mix = np.array([[1.0, rng.uniform(-0.7, 0.7)], [rng.uniform(-0.7, 0.7), 1.0]])
        matrix = mix @ np.array([[rate, -turn], [turn, rate]]) @ np.linalg.inv(mix)
        rows = matrix.tolist()
        solved = solve_fractional(
            lambda t, x: [r[0] * x[0] + r[1] * x[1] for r in rows], a, [1.0, 0.5], 3.0
        )
        start = np.linalg.solve(mix, [1.0, 0.5])

        def exact(t: float) -> Any:
            """Return the solution by the function of a complex number."""
            value = complex(mittag_leffler(complex(rate, turn) * t**a, a))
            value *= complex(start[0], start[1])
            return mix @ np.array([value.real, value.imag])

    elif kind == 1:
        # The equation of Diethelm, Ford and Freed. It contains the root of ``t^a``, for
        # which the first piece is not made, so less accuracy is asked for.
        g = math.gamma
        solved = solve_fractional(
            lambda t, x: [
                g(9.0) / g(9.0 - a) * t ** (8.0 - a)
                - 3.0 * g(5.0 + a / 2.0) / g(5.0 - a / 2.0) * t ** (4.0 - a / 2.0)
                + 2.25 * g(a + 1.0)
                + (1.5 * t ** (a / 2.0) - t**4) ** 3
                - abs(x[0]) ** 1.5
            ],
            a,
            [0.0],
            1.0,
            tolerance=1e-8,
        )

        def exact(t: float) -> Any:
            """Return the known solution."""
            return [t**8 - 3.0 * t ** (4.0 + a / 2.0) + 2.25 * t**a]

    elif kind == 2:
        # A load that is applied and taken away.
        on = rng.uniform(0.2, 1.5)
        off = on + rng.uniform(0.2, 1.5)
        solved = solve_fractional(
            lambda t, x: [float(on <= t < off) - x[0]],
            a,
            [1.0],
            4.0,
            switches=[on, off],
        )

        def exact(t: float) -> Any:
            """Return the sum of three relaxations."""
            total = mittag_leffler(-(t**a), a)
            for since, sign in ((t - on, 1.0), (t - off, -1.0)):
                if since > 0.0:
                    z = -(since**a)
                    total -= sign * z * mittag_leffler(z, a, 1.0 + a)
            return [total]

    else:
        # A chain: the second component is an integral of the first one.
        b = rng.uniform(0.2, 1.0)
        solved = solve_fractional(
            lambda t, x: [-2.0 * x[0], x[0]], [a, b], [1.0, 0.0], 4.0
        )

        def exact(t: float) -> Any:
            """Return the relaxation and its integral of another order."""
            z = -2.0 * t**a
            return [mittag_leffler(z, a), t**b * mittag_leffler(z, a, 1.0 + b)]

    worst = max(
        abs(p - q)
        for k in range(1, 41)
        for p, q in zip(
            solved(k * solved.duration / 40.0),
            exact(k * solved.duration / 40.0),
            strict=True,
        )
    )
    tally.note("error of a solution", worst)
    tally.note("estimate over error", solved.error / max(worst, 1e-300))
    tally.outcomes["estimates below the error"] += solved.error < worst
    tally.expect(worst <= 1e-8, f"solution {kind} {a} {worst:.1e}")


def _states(rng: random.Random, tally: Tally) -> None:
    """Check the bound of the memory and of a system with it.

    References:
        [EQ-REDUCE-MEM-001], [EQ-REDUCE-MEM-002].

    """
    order, goal = rng.uniform(0.01, 0.99), 10.0 ** rng.uniform(-9.5, -1.1)
    low = 10.0 ** rng.uniform(-6.0, 3.0)
    high = low * 10.0 ** rng.uniform(0.2, 9.0)
    memory = memory_states(order, (low, high), goal)
    s = 1j * np.geomspace(low, high, 2000)
    found = memory.direct + sum(
        w / (s + r) for w, r in zip(memory.weights, memory.rates, strict=True)
    )
    worst = float(np.max(np.abs(found * s**order - 1.0)))
    tally.expect(worst <= memory.error, f"memory {order} {goal} {worst} {memory.error}")
    tally.expect(memory.error <= goal, f"memory goal {order} {goal} {memory.error}")
    tally.note("bound over error of the memory", memory.error / worst)

    # A mass on a spring with memory, and its small model.
    a, damping = rng.uniform(0.1, 0.9), rng.uniform(0.2, 2.0)
    base = LinearSystem([[0.0, 1.0], [-1.0, 0.0]], [[0.0], [1.0]], [[1.0, 0.0]])
    memory = memory_states(1.0 - a, (1e-4, 1e4), 1e-6)
    full = with_memory(base, memory, [[0.0], [-damping]], [[0.0, 1.0]])
    small = balanced_truncation(full, tolerance=1e-3)
    s = 1j * np.geomspace(1e-4, 1e4, 1000)
    exact = 1.0 / (s * s + damping * s**a + 1.0)
    values = np.array([small.model.transfer(complex(v))[0][0] for v in s])
    loop = np.abs(damping * s**a * exact)
    allowed = small.error + np.abs(exact) * memory.error * loop / (
        1.0 - memory.error * loop
    )
    tally.expect(
        bool(np.all(np.abs(values - exact) <= allowed)), f"system {a} {damping}"
    )
    tally.note("states of the small model", small.order)


def memory(rng: random.Random, count: int) -> Tally:
    """Check the function, the solver and the states of memories.

    References:
        [EQ-FRAC-ML-001], [EQ-FRAC-IVP-002], [EQ-REDUCE-MEM-001].

    """
    tally = Tally()
    for _ in range(20 * count):
        _function(rng, tally)
    for _ in range(count):
        _solution(rng, tally)
        _states(rng, tally)
    return tally
