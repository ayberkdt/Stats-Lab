"""Safe regions and least times against exact answers, and controllers in simulations.

References:
    [EQ-REACH-KEEP-001], [EQ-REACH-TIME-001].

"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from scipy.integrate import solve_ivp

from tools.groups_campaign._tally import Tally
from uncertis.dynamics.reachability import (
    SafeRegion,
    Verdict,
    arrival_times,
    safe_region,
)
from uncertis.numerics import admath

State = Sequence[float]
RUNS = 10
DECISIONS = 40


@dataclass
class Problem:
    """A system with limits and a formula for the exact region.

    References:
        [EQ-REACH-KEEP-001]. No equation is evaluated.

    """

    field: Callable[[Any, Any, Any], Sequence[Any]]
    limits: list[tuple[float, float]]
    inputs: list[Any]
    period: float
    inside: Callable[[State], bool]
    forces: list[float] | None = None
    wraps: tuple[int, ...] = ()
    cells: int = 64

    def solved(self, cells: int | None = None) -> SafeRegion:
        """Return the answer of the library."""
        return safe_region(
            lambda x, u: self.field(x, u, admath),
            self.limits,
            self.inputs,
            self.period,
            forces=self.forces,
            wraps=self.wraps,
            cells=cells or self.cells,
        )


def _stops(x: State, brake: float, wall: float) -> bool:
    """Return whether a cart can stop before one of two walls."""
    way = x[1] * abs(x[1]) / (2.0 * brake)
    return x[0] + way <= wall if x[1] > 0.0 else x[0] + way >= -wall


def cart(rng: random.Random) -> Problem:
    """Return a cart between two walls, half of the time with an unknown push."""
    wall, brake = rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.0)
    push = rng.choice([0.0, rng.uniform(0.1, 0.5) * brake])
    fast = rng.uniform(0.7, 1.3) * math.sqrt(2.0 * brake * wall)
    return Problem(
        lambda x, u, m: (x[1], u),
        [(-wall, wall), (-fast, fast)],
        [-brake, 0.0, brake],
        rng.uniform(0.05, 0.12) * fast / brake,
        lambda x: _stops(x, brake - push, wall),
        forces=[0.0, push] if push else None,
    )


def car(rng: random.Random) -> Problem:
    """Return a car beside two walls that can only turn slowly."""
    wall = rng.uniform(0.5, 2.0)
    speed, turn = rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.0)
    circle = speed / turn

    def inside(x: State) -> bool:
        """Return whether one of two turns ends before the wall."""
        room = wall - circle * (1.0 - abs(math.cos(x[1])))
        return x[0] <= room if x[1] > 0.0 else x[0] >= -room

    return Problem(
        lambda x, u, m: (speed * m.sin(x[1]), u),
        [(-wall, wall), (-math.pi, math.pi)],
        [-turn, turn],
        rng.uniform(0.1, 0.25) / turn,
        inside,
        wraps=(1,),
    )


def top(rng: random.Random) -> Problem:
    """Return a pendulum near its highest point with a weak motor and pushes."""
    rate, wide = rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.0)
    torque = rng.uniform(0.3, 0.9) * rate**2 * wide
    push = rng.choice([0.0, rng.uniform(0.1, 0.3) * torque])
    fast = rng.uniform(0.7, 1.5) * rate * wide
    return Problem(
        lambda x, u, m: (x[1], rate**2 * x[0] + u),
        [(-wide, wide), (-fast, fast)],
        [-torque, torque],
        rng.uniform(0.05, 0.15) / rate,
        lambda x: abs(rate * x[0] + x[1]) <= (torque - push) / rate,
        forces=[0.0, push] if push else None,
    )


def stock(rng: random.Random) -> Problem:
    """Return a stock with interest and a withdrawal that can change slowly."""
    interest, full = rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.0)
    even = interest * full
    change = rng.uniform(0.2, 0.6) * even * interest
    scale = change / interest

    def inside(x: State) -> bool:
        """Return whether the stock can be kept between empty and full."""
        value, out = interest * x[0], x[1]
        low = out - scale + scale * math.exp(-out / scale)
        high = out + scale - scale * math.exp((out - even) / scale)
        return low <= value <= (high if out < even else even)

    return Problem(
        lambda x, u, m: (interest * x[0] - x[1], u),
        [(0.0, full), (0.0, rng.uniform(1.2, 1.6) * even)],
        [-change, 0.0, change],
        rng.uniform(0.05, 0.15) / interest,
        inside,
    )


def fading(rng: random.Random) -> Problem:
    """Return a cart whose brake is an unknown constant, used as a third state."""
    wall, brake = rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.0)
    fast = math.sqrt(2.0 * brake * wall)
    return Problem(
        lambda x, u, m: (x[1], u * x[2], 0.0 * x[0]),
        [(-wall, wall), (-fast, fast), (0.5 * brake, 1.5 * brake)],
        [-1.0, 1.0],
        rng.uniform(0.08, 0.15) * fast / brake,
        lambda x: _stops(x, x[2], wall),
        cells=16,
    )


def basin(rng: random.Random) -> Problem:
    """Return a stock that dies out below a threshold and explodes above it."""
    edge, rate = rng.uniform(0.5, 1.5), rng.uniform(0.5, 2.0)
    return Problem(
        lambda x, u, m: (rate * x[0] * ((x[0] / edge) ** 2 - 1.0),),
        [(-2.0 * edge, 2.0 * edge)],
        [None],
        0.1 / rate,
        lambda x: abs(x[0]) <= edge,
        cells=256,
    )


SYSTEMS = {
    "cart": cart,
    "car": car,
    "top": top,
    "stock": stock,
    "fading": fading,
    "basin": basin,
}


def _corners(box: Sequence[tuple[float, float]]) -> list[tuple[float, ...]]:
    """Return points close to all corners of a box, and its middle."""
    share = 1e-9
    sides = [(a + share * (b - a), b - share * (b - a)) for a, b in box]
    return [*itertools.product(*sides), tuple(0.5 * (a + b) for a, b in box)]


def _wrong(region: SafeRegion, inside: Callable[[State], bool]) -> int:
    """Return the number of cells whose answer differs from the exact one."""
    wrong = sum(
        not all(map(inside, _corners(box))) for box in region.boxes(Verdict.SAFE)
    )
    return wrong + sum(
        any(map(inside, _corners(box))) for box in region.boxes(Verdict.UNSAFE)
    )


def _moved(
    problem: Problem, x: State, u: Any, time: float, force: State
) -> list[list[float]]:
    """Return the states of an independent integration at eleven times."""
    found = solve_ivp(
        lambda _, y: [
            a + b for a, b in zip(problem.field(y, u, math), force, strict=True)
        ],
        (0.0, time),
        list(x),
        method="DOP853",
        rtol=1e-11,
        atol=1e-12,
        t_eval=[0.1 * k * time for k in range(11)],
    )
    return [list(map(float, column)) for column in found.y.T]


def _driven(problem: Problem, region: SafeRegion, rng: random.Random) -> float | None:
    """Return by how much random allowed inputs and forces broke a limit.

    ``None`` if there was a safe state without an allowed input.
    """
    while True:
        state = [rng.uniform(a, b) for a, b in problem.limits]
        if region.verdict(state) is Verdict.SAFE:
            break
    worst = -math.inf
    sizes = problem.forces or [0.0] * len(state)
    for _ in range(DECISIONS):
        choices = region.allowed(state)
        if not choices:
            return None
        choice = rng.choice(choices)
        for _ in range(round(choice.duration / problem.period)):
            force = [rng.choice([-w, w, rng.uniform(-w, w)]) for w in sizes]
            way = _moved(problem, state, choice.value, problem.period, force)
            for point in way:
                for k, (x, (a, b)) in enumerate(
                    zip(point, problem.limits, strict=True)
                ):
                    if k not in problem.wraps:
                        worst = max(worst, (a - x) / (b - a), (x - b) / (b - a))
            state = way[-1]
    return worst


def keeping(rng: random.Random, count: int) -> Tally:
    """Check all cells of random problems, and controllers with random forces.

    References:
        [EQ-REACH-KEEP-001].

    """
    tally = Tally()
    for name, make in SYSTEMS.items():
        for k in range(count):
            problem = make(rng)
            region = problem.solved()
            cells = region.safe + region.lost + region.undecided
            wrong = _wrong(region, problem.inside)
            tally.expect(not wrong, f"{name} {k}: {wrong} wrong cells")
            tally.outcomes[f"{name}: cells with an answer"] += region.safe + region.lost
            tally.note(f"undecided share, {name}", region.undecided / cells)
            if not region.safe:
                tally.outcomes[f"{name}: nothing proved safe"] += 1
                continue
            for _ in range(RUNS):
                worst = _driven(problem, region, rng)
                tally.outcomes["runs with random forces"] += 1
                tally.expect(worst is not None, f"{name} {k}: no input")
                if worst is not None:
                    tally.expect(worst <= 1e-9, f"{name} {k}: limit broken, {worst}")
    return tally


def sharpness(rng: random.Random, count: int) -> Tally:
    """Measure the share of cells without an answer on fine grids.

    References:
        [EQ-REACH-KEEP-001].

    """
    tally = Tally()
    for name, make in SYSTEMS.items():
        for k in range(count):
            problem = make(rng)
            many = 64 if len(problem.limits) == 3 else 512
            region = problem.solved(many)
            share = region.undecided / many ** len(problem.limits)
            wrong = _wrong(region, problem.inside)
            tally.expect(not wrong, f"{name} {k}: {wrong} wrong cells")
            limit = 0.2 if len(problem.limits) == 3 else 0.05
            tally.expect(share <= limit, f"{name} {k}: target {limit}, open {share}")
            tally.note(f"undecided share, {name}", share)
    return tally


def _between(a: State, b: State, force: float) -> tuple[float, float, float]:
    """Return time, first speed change and direction of the fastest way of a cart."""
    best = (math.inf, 0.0, 0.0)
    for s in (1.0, -1.0):
        square = s * force * (b[0] - a[0]) + 0.5 * (a[1] ** 2 + b[1] ** 2)
        if square < 0.0:
            continue
        for speed in (math.sqrt(square), -math.sqrt(square)):
            first, second = s * (speed - a[1]) / force, s * (speed - b[1]) / force
            if min(first, second) >= -1e-12:
                best = min(best, (first + second, first, s))
    return best


def arrivals(rng: random.Random, count: int) -> Tally:
    """Check both bounds of the least time, and follow the inputs to the target.

    References:
        [EQ-REACH-TIME-001].

    """
    tally = Tally()
    for k in range(count):
        wall, force = rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.0)
        fast = math.sqrt(2.0 * wall * force)
        cart_limits = [(-wall, wall), (-fast, fast)]
        # The target is a box of a fifth of the limits somewhere in the middle.
        target = [
            (0.4 * b * c - 0.1 * b, 0.4 * b * c + 0.1 * b)
            for (_, b), c in zip(
                cart_limits, (rng.uniform(-1, 1), rng.uniform(-0.5, 0.5)), strict=True
            )
        ]
        times = arrival_times(
            lambda x, u: (x[1], u),
            cart_limits,
            target,
            [-force, 0.0, force],
            0.06 * fast / force,
        )
        edge = [
            point
            for j in range(201)
            for share in [j / 200.0]
            for point in (
                (target[0][0] + share * (target[0][1] - target[0][0]), target[1][0]),
                (target[0][0] + share * (target[0][1] - target[0][0]), target[1][1]),
                (target[0][0], target[1][0] + share * (target[1][1] - target[1][0])),
                (target[0][1], target[1][0] + share * (target[1][1] - target[1][0])),
            )
        ]
        for _ in range(25):
            state = [rng.uniform(a, b) for a, b in cart_limits]
            low, high = times.bounds(state)
            if all(a <= x <= b for x, (a, b) in zip(state, target, strict=True)):
                tally.expect((low, high) == (0.0, 0.0), f"cart {k}: in the target")
                continue
            exact, first, side = min(_between(state, b, force) for b in edge)
            tally.expect(low <= high, f"cart {k}: order")
            tally.expect(high >= exact * (1.0 - 1e-4), f"cart {k}: high {high} {exact}")
            # The farthest points of the way decide whether the walls matter.
            turn = -state[1] * side / force
            reach = [
                state[0],
                state[0] + first * (state[1] + 0.5 * side * force * first),
            ]
            if 0.0 < turn < first:
                reach.append(state[0] + 0.5 * state[1] * turn)
            peak = state[1] + side * force * first
            if max(map(abs, reach)) < 0.98 * wall and abs(peak) < 0.98 * fast:
                tally.expect(low <= exact, f"cart {k}: low {low} {exact}")
                if high < math.inf and exact > 0.0:
                    tally.note("gap of a cart over the time", (high - low) / exact)
        speed = (rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5))
        goal = [(c - 0.1, c + 0.1) for c in (rng.uniform(-0.8, 0.8) for _ in range(2))]
        boat = Problem(
            lambda x, u, m, w=speed: (u[0] + w[0] + 0.0 * x[0], u[1] + w[1]),
            [(-1.0, 1.0), (-1.0, 1.0)],
            [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)],
            0.1,
            lambda x: True,
        )
        times = arrival_times(
            lambda x, u, p=boat: p.field(x, u, admath),
            boat.limits,
            goal,
            boat.inputs,
            boat.period,
        )
        for _ in range(25):
            state = [rng.uniform(-1.0, 1.0) for _ in range(2)]
            low, high = times.bounds(state)
            exact = _across(state, goal, speed)
            tally.expect(low <= exact * (1.0 + 1e-12), f"boat {k}: low {low} {exact}")
            tally.expect(
                high >= exact * (1.0 - 1e-12), f"boat {k}: high {high} {exact}"
            )
            if high == math.inf:
                tally.outcomes["boat: no way found"] += 1
                continue
            if exact > 0.0:
                tally.note("gap of a boat over the time", (high - low) / exact)
            spent = 0.0
            while (choice := times.next_input(state)) is not None and spent < 50.0:
                state = _moved(boat, state, choice.value, choice.duration, (0.0, 0.0))[
                    -1
                ]
                spent += choice.duration
            tally.expect(spent <= high * (1.0 + 1e-9), f"boat {k}: {spent} over {high}")
            tally.expect(
                all(
                    a - 1e-9 <= x <= b + 1e-9
                    for x, (a, b) in zip(state, goal, strict=True)
                ),
                f"boat {k}: not in the target",
            )
    return tally


def _across(state: State, goal: Sequence[tuple[float, float]], speed: State) -> float:
    """Return the least time of a boat that moves along one axis at a time.

    Mixtures of the four directions have a sum of speeds of at most one.
    """

    def missing(time: float) -> float:
        """Return the way that is left after drifting, less the way that is possible."""
        total = 0.0
        for x, (a, b), w in zip(state, goal, speed, strict=True):
            place = x + w * time
            total += max(a - place, place - b, 0.0)
        return total - time

    if missing(0.0) <= 0.0:
        return 0.0
    low, high = 0.0, 1.0
    while missing(high) > 0.0:
        low, high = high, 2.0 * high
        if high > 1e3:
            return math.inf
    for _ in range(80):
        middle = 0.5 * (low + high)
        if missing(middle) > 0.0:
            low = middle
        else:
            high = middle
    return high
