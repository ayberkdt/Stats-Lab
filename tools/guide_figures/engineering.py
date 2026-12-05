"""Figure of the engineering-infrastructure guide.

The figure runs the event-time example of the guide (ADR-0345): the decay
``x' = -theta x``, ``x(0) = 1``, ``theta = 2`` and the event ``x = 1/2``, whose
exact event time is ``ln 2 / theta`` with derivative ``-ln 2 / theta^2``. For
twenty step sizes it plots the error of ``dt*/dtheta`` against that exact
value, for the default ``event_derivative="locator"`` (the exact derivative of
the computed time) and for ``"flow"``. The facts are the fitted log-log
slopes and the step range that the caption quotes.

References:
    [REF-UNCERTIS-REPORTING], [REF-MATPLOTLIB], [EQ-NUM-ODE-005].

"""

from __future__ import annotations

import functools
import math
from typing import Any

from matplotlib import ticker

from uncertis.numerics import rk4_event_sensitivity
from uncertis.visualization import theme

from . import GuideFigure

STEPS = tuple(0.2 * (0.01 / 0.2) ** (i / 19) for i in range(20))
EXACT = -math.log(2.0) / 4.0


def _decay(t: float, x: Any, theta: Any) -> list[Any]:
    """Return the right-hand side ``-theta x`` of the decay.

    References:
        [EQ-NUM-ODE-004].

    """
    return [-theta[0] * x[0]]


def _hit(t: float, x: Any, theta: Any) -> Any:
    """Return the event function ``x - 1/2``.

    References:
        [EQ-NUM-ODE-005].

    """
    return x[0] - 0.5


def _slope(steps: list[float], errors: list[float]) -> float:
    """Return the least-squares slope of ``log error`` against ``log h``.

    References:
        [REF-UNCERTIS-REPORTING]. No other equation is evaluated.

    """
    xs = [math.log(h) for h in steps]
    ys = [math.log(e) for e in errors]
    mx = math.fsum(xs) / len(xs)
    my = math.fsum(ys) / len(ys)
    num = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    den = math.fsum((x - mx) ** 2 for x in xs)
    return num / den


@functools.cache
def _example() -> dict[str, Any]:
    """Run both event-derivative modes over the step grid.

    References:
        [EQ-NUM-ODE-005].

    """
    errors: dict[str, list[float]] = {"locator": [], "flow": []}
    for h in STEPS:
        for mode in errors:
            result = rk4_event_sensitivity(
                _decay, _hit, [2.0], [1.0], step=h, event_derivative=mode
            )
            errors[mode].append(abs(result.time_sensitivity[0] - EXACT))
    return {
        "errors": errors,
        "slopes": {
            mode: _slope(list(STEPS), values) for mode, values in errors.items()
        },
    }


def _event_derivative_orders() -> tuple[Any, dict[str, str]]:
    """Draw the error of both event derivatives against the step size.

    References:
        [EQ-NUM-ODE-005], [REF-UNCERTIS-REPORTING].

    """
    example = _example()
    slopes = example["slopes"]
    facts = {
        "locator": f"{slopes['locator']:.1f}",
        "flow": f"{slopes['flow']:.1f}",
        "count": f"{len(STEPS)}",
        "smallest": f"{min(STEPS):.2f}",
        "largest": f"{max(STEPS):.1f}",
    }
    axes = theme.new_axes(figsize=(7.2, 4.4))
    colours = {
        "locator": theme.role_colour("model"),
        "flow": theme.role_colour("observed"),
    }
    labels = {
        "locator": f"locator (default), slope {facts['locator']}",
        "flow": f"flow, slope {facts['flow']}",
    }
    for mode in ("locator", "flow"):
        values = example["errors"][mode]
        theme.line(axes, list(STEPS), values, color=colours[mode])
        theme.points(axes, list(STEPS), values, color=colours[mode], size=22.0)
        axes.annotate(
            labels[mode],
            xy=(STEPS[0], values[0]),
            xytext=(8.0, 0.0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=theme.ANNOTATION_SIZE,
            color=colours[mode],
        )
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(0.008, 0.6)
    axes.set_ylim(3e-10, 5e-4)
    x_ticks = [0.01, 0.02, 0.05, 0.1, 0.2]
    axes.xaxis.set_major_locator(ticker.FixedLocator(x_ticks))
    axes.xaxis.set_major_formatter(ticker.FixedFormatter([f"{t:g}" for t in x_ticks]))
    axes.xaxis.set_minor_locator(ticker.NullLocator())
    y_ticks = [10.0**k for k in range(-9, -3)]
    axes.yaxis.set_major_locator(ticker.FixedLocator(y_ticks))
    axes.yaxis.set_major_formatter(
        ticker.FixedFormatter([f"$10^{{{k}}}$" for k in range(-9, -3)])
    )
    axes.yaxis.set_minor_locator(ticker.NullLocator())
    theme.axis_labels(axes, "Step size h", "Error of dt*/dtheta")
    theme.title_block(
        axes,
        "The default event derivative is exact for the computed time;\n"
        "against the exact flow it converges one order slower",
        f"Decay x' = -theta x, event x = 1/2 · {facts['count']} step sizes · "
        "error against -ln 2 / 4",
    )
    return axes.figure, facts


FIGURES = [
    GuideFigure(
        name="engineering-event-derivative-orders",
        guide="engineering-infrastructure",
        alt=(
            "Error of the event-time derivative against the step size on "
            "logarithmic axes for the locator and flow modes of the RK4 event "
            "sensitivity, with a fitted slope for each"
        ),
        draw=_event_derivative_orders,
    ),
]
