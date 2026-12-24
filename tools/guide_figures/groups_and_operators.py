"""Figures of the guides on groups and operators (ADR-0637 and later).

- ``lie-groups``: the rate of a turn between measured attitudes, from turns with a
  constant velocity and from the smooth curve.

References:
    [REF-UNCERTIS-REPORTING], [REF-MATPLOTLIB].

"""

from __future__ import annotations

import math
from typing import Any

from matplotlib import ticker

from uncertis.numerics.lie import SO3, GroupElement, interpolating_spline
from uncertis.visualization import theme

from . import GuideFigure
from .applied_mathematics import SIZE

# -- Lie groups -----------------------------------------------------------------


def _attitude(t: float) -> GroupElement:
    """Return the attitude of a satellite that turns and nods.

    References:
        [EQ-LIE-GROUP-001].

    """
    return SO3.exp((0.0, 0.0, 0.4 * t)) @ SO3.exp((0.5 * math.sin(0.6 * t), 0.0, 0.0))


def _rates() -> tuple[Any, dict[str, str]]:
    """Draw the rate about the first axis of the body from three descriptions.

    References:
        [EQ-LIE-CURVE-003].

    """
    times = [2.0 * k for k in range(9)]
    seen = [_attitude(t) for t in times]
    curve = interpolating_spline(times, seen)
    grid = [16.0 * k / 400 for k in range(401)]
    truth = [0.3 * math.cos(0.6 * t) for t in grid]
    smooth = [curve.at(t).velocity[0] for t in grid]
    inner = [i for i, t in enumerate(grid) if 2.0 <= t <= 14.0]
    worst = max(abs(smooth[i] - truth[i]) for i in inner)
    steps_x: list[float] = []
    steps_y: list[float] = []
    for a, b, s, t in zip(seen[:-1], seen[1:], times[:-1], times[1:], strict=True):
        rate = b.minus(a)[0] / (t - s)
        steps_x += [s, t]
        steps_y += [rate, rate]
    jump = max(
        abs(b - a) for a, b in zip(steps_y[1:-1:2], steps_y[2::2], strict=True)
    )
    degrees = 180.0 / math.pi
    facts = {"worst": f"{worst * degrees:.1f}", "jump": f"{jump * degrees:.0f}"}
    axes = theme.new_axes(figsize=SIZE)
    axes.set_xlim(0.0, 20.0)
    axes.set_ylim(-20.0, 20.0)
    colour, calm = theme.role_colour("model"), theme.role_colour("context")
    mark = theme.role_colour("observed")
    theme.line(axes, grid, [degrees * v for v in truth], color=calm, width=3.0)
    theme.line(axes, steps_x, [degrees * v for v in steps_y], color=mark)
    theme.line(axes, grid, [degrees * v for v in smooth], color=colour)
    theme.direct_labels(
        axes,
        [
            (16.0, -9.5, "constant velocity\nbetween neighbours", mark),
            (16.0, -15.4, "true rate", calm),
            (16.0, -18.2, "smooth curve", colour),
        ],
    )
    axes.xaxis.set_major_locator(ticker.FixedLocator([0, 4, 8, 12, 16]))
    axes.yaxis.set_major_locator(ticker.FixedLocator([-20, -10, 0, 10, 20]))
    theme.axis_labels(
        axes, "Time, seconds", "Rate about the first body axis, degrees per second"
    )
    theme.title_block(
        axes,
        "A smooth curve through attitudes has the rate within "
        f"{facts['worst']}° per second",
        "One attitude every two seconds · between the second and the last but one "
        "measurement",
    )
    return axes.figure, facts


FIGURES: list[GuideFigure] = [
    GuideFigure(
        name="rates-between-attitudes",
        guide="lie-groups",
        alt=(
            "Rate of a satellite about its first axis against time: the true rate, "
            "steps from turns with constant velocity between measured attitudes, and "
            "the rate of a smooth curve through them"
        ),
        draw=_rates,
    ),
]
