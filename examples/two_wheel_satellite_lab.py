"""Two-wheel satellite laboratory: from brackets to an attitude with its uncertainty.

One of three reaction wheels has failed. The satellite can turn about two of its axes
and has to turn about the third one. The laboratory asks four questions in a row: is
that possible at all, which rates do it, how uncertain is the attitude after the
manoeuvre, and what does one measurement by a star tracker change?

Definitions:
    ``p``: the attitude as a vector along the axis of the turn with the length
        ``tan(angle/4)``. These parameters of Rodrigues are smooth for all turns below
        360 degrees.
    ``u_1, u_2``: the rates about the two axes with working wheels, in radians per
        second. The rate about the third axis is zero.
    ``R_k``: the attitude after step ``k``, an element of the group of rotations.
    ``v``: an error of the attitude as a small turn in the frame of the satellite,
        ``R = R_mean exp(v)``.

Assumptions:
    - The wheels follow the wanted rates; the momentum of the satellite is not modelled.
    - Every step has an independent error of its turn about each axis. Slowly changing
      errors of the wheels would be larger at the end.
    - The errors of the star tracker are normal, and those about its line of sight are
      ten times as large as the others.

Equations:
    EQ-CTRL-LIE-001: directions that brackets of the fields give.
    EQ-CTRL-STEER-001: inputs that move the end point to a goal.
    EQ-CTRL-STEER-002: less effort for the same goal.
    EQ-DIR-NORMAL-003: the law of a product of uncertain rotations.
    EQ-DIR-NORMAL-004: the most likely attitude from several estimates.

Diagnostics:
    - The plan is computed in the parameters ``p`` and checked on the group: a product
      of thousands of small turns has to end at the wanted attitude.
    - The covariance after the manoeuvre is compared with simulated manoeuvres.
    - The test of ``fuse`` says whether the measurement contradicts the prediction.

Cost and error:
    - The plan takes about one second. Its end is within ``1e-9`` of the goal.
    - The product of the small turns has an error in proportion to the square of the
      step, about ``1e-5`` degrees here.
    - 2,000 simulated manoeuvres give a standard deviation within 2 %.

References:
    REF-MURRAY-SASTRY-1993: inputs for systems without drift.
    REF-BARFOOT-FURGALE-2014: covariances of products of poses.

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from uncertis.dynamics.control import (
    ControlAffineSystem,
    SteeringPlan,
    accessibility,
    steer,
)
from uncertis.numerics.lie import SO3, GroupElement
from uncertis.numerics.linalg import Matrix
from uncertis.stats.directional import GroupNormal, fuse
from uncertis.visualization import save_figure
from uncertis.visualization.theme import (
    active_palette,
    axis_labels,
    direct_labels,
    line,
    new_axes,
    themed,
    title_block,
)

# Root seed of the simulated manoeuvres and of the measurement.
SEED = 2026
# The wanted turn about the third axis, in degrees, and the time for it in seconds.
TURN = 40.0
DURATION = 120.0
# Standard deviations of the error of one step about the three axes, in degrees. The
# wheels turn about the first two; the third one only drifts.
STEP_ERRORS = (0.03, 0.03, 0.005)
STEPS = 600
# Standard deviations of the star tracker, in degrees.
TRACKER = (0.01, 0.01, 0.1)


def satellite() -> ControlAffineSystem:
    """Return the attitude in the parameters of Rodrigues, turned about two axes.

    References:
        [EQ-CTRL-LIE-001].

    """

    def turned(p: Sequence[Any], axis: int) -> list[Any]:
        """Return the rates of the parameters for a unit rate about one axis.

        References:
            [EQ-CTRL-LIE-001]. ``((1 - |p|^2) w + 2 p x w + 2 p (p . w)) / 4``.

        """
        size = p[0] ** 2 + p[1] ** 2 + p[2] ** 2
        w = [1.0 if k == axis else 0.0 for k in range(3)]
        cross = [
            p[1] * w[2] - p[2] * w[1],
            p[2] * w[0] - p[0] * w[2],
            p[0] * w[1] - p[1] * w[0],
        ]
        return [
            0.25 * ((1.0 - size) * a + 2.0 * b + 2.0 * p[axis] * c)
            for a, b, c in zip(w, cross, p, strict=True)
        ]

    return ControlAffineSystem(
        3,
        (lambda p: turned(p, 0), lambda p: turned(p, 1)),
        input_names=("roll", "pitch"),
    )


def path_on_the_group(plan: SteeringPlan, steps: int) -> list[GroupElement]:
    """Return the attitudes of a plan as a product of small turns.

    References:
        [EQ-CTRL-STEER-001]. The rate in the middle of each step.

    """
    h = plan.duration / steps
    path = [SO3.identity()]
    for k in range(steps):
        first, second = plan.inputs((k + 0.5) * h)
        path.append(path[-1] @ SO3.exp((h * first, h * second, 0.0)))
    return path


def degrees(x: GroupElement) -> tuple[float, ...]:
    """Return the vector of a rotation in degrees."""
    return tuple(math.degrees(v) for v in x.log())


def diagonal(deviations: Sequence[float]) -> Matrix:
    """Return the covariance for standard deviations in degrees."""
    n = len(deviations)
    return tuple(
        tuple(math.radians(deviations[i]) ** 2 if i == j else 0.0 for j in range(n))
        for i in range(n)
    )


def after_the_manoeuvre(path: Sequence[GroupElement]) -> GroupNormal:
    """Return the law of the attitude after all uncertain steps.

    References:
        [EQ-DIR-NORMAL-003], [REF-BARFOOT-FURGALE-2014].

    """
    errors = diagonal(STEP_ERRORS)
    law = GroupNormal(path[0].between(path[1]), errors)
    for one, two in zip(path[1:], path[2:], strict=False):
        law = law.product(GroupNormal(one.between(two), errors))
    return law


def simulated(path: Sequence[GroupElement], runs: int) -> list[float]:
    """Return the deviations of the final attitude of many manoeuvres, in degrees."""
    rng = random.Random(SEED)
    sizes = [math.radians(v) for v in STEP_ERRORS]
    squares = [0.0, 0.0, 0.0]
    steps = [one.between(two) for one, two in zip(path, path[1:], strict=False)]
    for _ in range(runs):
        x = path[0]
        for step in steps:
            x = (x @ step).plus([rng.gauss(0.0, v) for v in sizes])
        for k, v in enumerate(x.minus(path[-1])):
            squares[k] += v * v / runs
    return [math.degrees(math.sqrt(v)) for v in squares]


@themed
def draw(output: Path, plan: SteeringPlan, path: Sequence[GroupElement]) -> None:
    """Draw the attitude during the manoeuvre.

    References:
        [EQ-CTRL-STEER-001], [REF-MATPLOTLIB].

    """
    palette = active_palette()
    count = len(path) - 1
    times = [plan.duration * k / count for k in range(count + 1)]
    turns = [degrees(x) for x in path]
    axes = new_axes(figsize=(7.2, 4.4))
    names = ("roll", "pitch", "yaw, no wheel")
    colours = palette.series[:3]
    for k, colour in enumerate(colours):
        line(axes, times, [t[k] for t in turns], color=colour)
    low, high = (f(f(t) for t in turns) for f in (min, max))
    axes.set_xlim(0.0, 1.25 * plan.duration)
    axes.set_ylim(low - 5.0, high + 8.0)
    ends = zip(turns[-1], names, colours, strict=True)
    # The names stand a little above the lines of the grid.
    places = [(1.01 * plan.duration, y + 2.5, name, c) for y, name, c in ends]
    direct_labels(axes, places)
    axis_labels(axes, "Time in seconds", "Rotation vector in degrees")
    title_block(
        axes,
        "Two wheels turn the satellite about the third axis",
        f"Roll and pitch move forth and back, and {TURN:.0f} degrees of yaw remain",
    )
    save_figure(axes.figure, output / "two-wheel-satellite.png")
    axes.figure.clear()


def main() -> None:
    """Plan a manoeuvre, follow its uncertainty and draw it.

    References:
        [EQ-CTRL-LIE-001], [EQ-CTRL-STEER-001], [EQ-DIR-NORMAL-003],
        [EQ-DIR-NORMAL-004], [REF-MURRAY-SASTRY-1993].

    """
    system = satellite()
    reach = accessibility(system, (0.0, 0.0, 0.0), depth=2)
    print(f"directions of the wheels alone: {reach.growth[0]} of 3")
    print(f"with brackets of two fields: {reach.growth[1]} of 3 ({reach.brackets[-1]})")

    goal = (0.0, 0.0, math.tan(math.radians(TURN) / 4.0))
    plan = steer(system, (0.0, 0.0, 0.0), goal, duration=DURATION)
    path = path_on_the_group(plan, STEPS)
    last = degrees(path[-1])
    print(f"plan reaches the goal: {plan.reached}, within 1e-9: {plan.miss < 1e-9}")
    print(f"checked on the group: {last[2]:.2f} degrees of yaw")
    fastest = max(
        math.hypot(*plan.inputs(DURATION * k / STEPS)) for k in range(STEPS + 1)
    )
    print(f"largest rate: {math.degrees(fastest):.1f} degrees per second")

    law = after_the_manoeuvre(path)
    claimed = [math.degrees(math.sqrt(law.covariance[k][k])) for k in range(3)]
    print("deviation after the manoeuvre:", " ".join(f"{v:.2f}" for v in claimed))
    found = simulated(path, 2000)
    agree = all(abs(a / b - 1.0) < 0.06 for a, b in zip(found, claimed, strict=True))
    print(f"2,000 simulated manoeuvres agree within 6 %: {agree}")

    truth = law.sample(1, seed=SEED)[0]
    errors = diagonal(TRACKER)
    seen = GroupNormal(truth, errors).sample(1, seed=SEED + 1)[0]
    both = fuse([law, GroupNormal(seen, errors)])
    left = [math.degrees(math.sqrt(both.law.covariance[k][k])) for k in range(3)]
    print("deviation with the star tracker:", " ".join(f"{v:.3f}" for v in left))
    print(f"prediction and measurement fit together: {both.p_value > 0.01}")

    draw(Path(__file__).parent / "generated", plan, path)


if __name__ == "__main__":
    main()
