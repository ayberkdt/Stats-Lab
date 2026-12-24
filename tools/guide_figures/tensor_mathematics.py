"""Figures of the guides on tensor calculus and tensor computing (ADR-0629 to ADR-0636).

- ``tensor-calculus``: geodesics of a torus that leave one point;
- ``tensor-computing``: the proved error of a function train and the largest one found,
  and the error of three methods against the runs of a model.

References:
    [REF-UNCERTIS-REPORTING], [REF-MATPLOTLIB].

"""

from __future__ import annotations

import functools
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from matplotlib import ticker

from uncertis.numerics import admath
from uncertis.numerics.geometry import Chart, GeodesicFlow, Metric, tensor
from uncertis.numerics.tensor import train_model
from uncertis.visualization import theme

from . import GuideFigure
from .applied_mathematics import SIZE, _log_axis

# -- tensor calculus ------------------------------------------------------------


@functools.cache
def _fan() -> tuple[list[list[tuple[float, float]]], float]:
    """Return geodesics of a torus from one point and where neighbours meet.

    References:
        [EQ-GEO-GEODESIC-001].

    """
    centre = 2.0
    torus = Metric(
        Chart("torus", ("u", "v")),
        lambda x: [[(centre + admath.cos(x[1])) ** 2, 0.0], [0.0, 1.0]],
    )
    flow, rim = GeodesicFlow(torus), centre + 1.0

    def curve(angle: float, length: float) -> Any:
        """Return the geodesic with an angle to the outer equator."""
        velocity = [math.cos(angle) / rim, math.sin(angle)]
        return flow.geodesic(tensor(torus.chart, (0.0, 0.0), "u", velocity), length)

    paths = []
    for degrees in range(-80, 81, 10):
        found = curve(math.radians(degrees), 9.0)
        paths.append(
            [
                (rim * u, math.degrees(v))
                for u, v in (found.at(0.05 * k) for k in range(181))
            ]
        )
    # A direction that differs very little from the equator returns to it.
    near = curve(1e-3, 7.0)
    low, high = 3.0, 7.0
    for _ in range(50):
        middle = 0.5 * (low + high)
        if near.at(middle)[1] > 0.0:
            low = middle
        else:
            high = middle
    return paths, low


def _geodesics() -> tuple[Any, dict[str, str]]:
    """Draw the geodesics in the coordinates of the torus.

    References:
        [EQ-GEO-GEODESIC-001].

    """
    paths, first = _fan()
    facts = {"first": f"{first:.2f}"}
    axes = theme.new_axes(figsize=SIZE)
    axes.set_xlim(0.0, 11.4)
    axes.set_ylim(-200.0, 200.0)
    colour, calm = theme.role_colour("model"), theme.role_colour("context")
    mark = theme.role_colour("observed")
    theme.band(axes, [0.0, 9.0], [-90.0, -90.0], [90.0, 90.0], color=calm)
    for path in paths:
        x, y = zip(*(place for place in path if place[0] <= 9.0), strict=True)
        theme.line(axes, x, y, color=colour, width=theme.PATH_WIDTH)
    theme.points(axes, [first], [0.0], color=mark)
    axes.annotate(
        "neighbours meet",
        xy=(first, -4.0),
        xytext=(first, -138.0),
        fontsize=theme.ANNOTATION_SIZE,
        fontweight="bold",
        color=mark,
        ha="center",
        va="center",
        zorder=6.0,
        arrowprops={"arrowstyle": "-", "color": mark, "linewidth": 0.8},
    )
    theme.direct_labels(
        axes,
        [
            (9.0, 135.0, "inner side,\nnegative curvature", calm),
            (9.0, 0.0, "outer side,\npositive curvature", calm),
        ],
    )
    axes.xaxis.set_major_locator(ticker.FixedLocator([0, 3, 6, 9]))
    axes.yaxis.set_major_locator(ticker.FixedLocator([-180, -90, 0, 90, 180]))
    theme.axis_labels(
        axes,
        "Way along the outer equator, tube radii",
        "Angle around the tube, degrees",
    )
    theme.title_block(
        axes,
        f"Neighbouring geodesics of a torus meet after {facts['first']} tube radii",
        "Seventeen directions from one point of the outer equator · centre line with "
        "twice the radius of the tube",
    )
    return axes.figure, facts


# -- tensor computing -------------------------------------------------------------

# The weight of a wing and the ranges of its ten inputs.
_RANGES = (
    (150.0, 200.0),
    (220.0, 300.0),
    (6.0, 10.0),
    (-10.0, 10.0),
    (16.0, 45.0),
    (0.5, 1.0),
    (0.08, 0.18),
    (2.5, 6.0),
    (1700.0, 2500.0),
    (0.025, 0.08),
)


def _wing(x: Sequence[Any]) -> Any:
    """Return the weight of a wing in pounds.

    References:
        [EQ-TEN-ENC-001]. No equation is evaluated.

    """
    area, fuel, aspect, sweep, q, taper, thick, load, gross, paint = x
    cosine = admath.cos(sweep * (math.pi / 180.0))
    return (
        0.036
        * area**0.758
        * fuel**0.0035
        * (aspect / cosine**2) ** 0.6
        * q**0.006
        * taper**0.04
        * (100.0 * thick / cosine) ** -0.3
        * (load * gross) ** 0.49
        + area * paint
    )


@functools.cache
def _errors() -> list[tuple[float, float, float]]:
    """Return tolerances with the proved and the largest observed error.

    References:
        [EQ-TEN-ENC-001].

    """
    rng = random.Random(0)
    points = [
        [
            rng.choice((-1.0, 1.0)) if rng.random() < 0.3 else rng.uniform(-1.0, 1.0)
            for _ in _RANGES
        ]
        for _ in range(1000)
    ]
    exact = [
        float(
            _wing(
                [
                    a + (b - a) * (s + 1.0) / 2.0
                    for (a, b), s in zip(_RANGES, point, strict=True)
                ]
            )
        )
        for point in points
    ]
    rows = []
    for k in range(3, 12):
        model = train_model(_wing, _RANGES, tolerance=10.0**-k, max_rank=32)
        values, _ = model.values(points)
        seen = max(abs(a - b) for a, b in zip(values, exact, strict=True))
        rows.append((10.0**-k, model.error.total, seen))
    return rows


def _proved_errors() -> tuple[Any, dict[str, str]]:
    """Draw both errors against the tolerance.

    References:
        [EQ-TEN-ENC-001].

    """
    rows = _errors()
    ratios = [bound / seen for _, bound, seen in rows]
    if min(ratios) < 1.0:
        raise RuntimeError("an observed error is above its bound")
    facts = {
        "least": f"{math.floor(10 * min(ratios)) / 10:.1f}",
        "most": f"{math.ceil(10 * max(ratios)) / 10:.1f}",
    }
    axes = theme.new_axes(figsize=SIZE)
    axes.set_xscale("log")
    axes.set_yscale("log")
    proved, seen = theme.role_colour("model"), theme.role_colour("observed")
    x = [r[0] for r in rows]
    theme.line(axes, x, [r[1] for r in rows], color=proved)
    theme.line(axes, x, [r[2] for r in rows], color=seen)
    theme.points(axes, x, [r[2] for r in rows], color=seen)
    axes.set_xlim(2e-3, 1.2e-14)
    axes.set_ylim(1e-10, 10.0)
    _log_axis(axes.xaxis, -11, -3, 2)
    _log_axis(axes.yaxis, -10, 0, 2)
    theme.direct_labels(
        axes,
        [
            (x[-1], rows[-1][1], "proved bound", proved),
            (x[-1], rows[-1][2], "largest of 1,000 points", seen),
        ],
    )
    theme.axis_labels(axes, "Tolerance of one operation", "Error, pounds")
    theme.title_block(
        axes,
        f"The proof costs a factor of {facts['least']} to {facts['most']}",
        "Weight of a wing as a function of ten inputs · values between 125 and 518 "
        "pounds",
    )
    return axes.figure, facts


# Error against the runs of a model, for functions of different ranks.

_STORED = Path(__file__).resolve().parents[2] / "benchmarks" / "results"
_WAVES = (1, 2, 4, 8, 16)


@functools.cache
def _errors_and_runs() -> dict[str, list[tuple[float, float]]]:
    """Return runs with errors of the standard deviation from the stored benchmark.

    For the points the errors are geometric means over the five functions, because
    they do not depend on the rank. For the train the best fit of every function
    counts, in the order of the ranks.

    References:
        [EQ-TEN-TT-001].

    """
    path = _STORED / "tensor_uncertainty.json"
    results = json.loads(path.read_text(encoding="utf-8"))["results"]
    best = [
        min(results[f"waves-{m}"]["train"], key=lambda row: row["sd"]) for m in _WAVES
    ]
    found = {"train": [(row["runs"], row["sd"]) for row in best]}
    for method in ("sobol-points", "monte-carlo"):
        rows = zip(*(results[f"waves-{m}"][method] for m in _WAVES), strict=True)
        found[method] = [
            (
                same[0]["runs"],
                math.exp(math.fsum(math.log(r["sd"]) for r in same) / len(same)),
            )
            for same in rows
        ]
    return found


def _runs_for(rows: Sequence[tuple[float, float]], goal: float) -> float:
    """Return the runs for an error, on straight lines between logarithms.

    References:
        [EQ-TEN-TT-001].

    """
    for (a, high), (b, low) in zip(rows, rows[1:], strict=False):
        if high > goal >= low:
            share = math.log(high / goal) / math.log(high / low)
            return a * (b / a) ** share
    raise ValueError("the error is outside of the table")


def _error_against_runs() -> tuple[Any, dict[str, str]]:
    """Draw the errors of three methods against the runs.

    References:
        [EQ-TEN-TT-001].

    """
    found = _errors_and_runs()
    train = found["train"]
    cheap = _runs_for(found["sobol-points"], 0.01)
    facts = {
        "small_rank": f"{train[0][0]:,.0f}",
        "large_rank": f"{train[-1][0]:,.0f}",
        "points": f"{round(cheap, -2):,.0f}",
    }
    axes = theme.new_axes(figsize=SIZE)
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(1e2, 6e5)
    axes.set_ylim(1e-11, 3e-1)
    items = []
    for method, role, text in (
        ("monte-carlo", "context", "random points"),
        ("sobol-points", "observed", "Sobol points"),
    ):
        colour = theme.role_colour(role)
        x, y = zip(*found[method], strict=True)
        theme.line(axes, x, y, color=colour)
        items.append((x[-1], y[-1], text, colour))
    colour = theme.role_colour("model")
    x, y = zip(*train, strict=True)
    theme.points(axes, x, y, color=colour)
    for m, (runs, error) in zip(_WAVES, train, strict=True):
        name = f"function train, rank {2 * m}" if m == 1 else f"rank {2 * m}"
        # The last label would stand on a line of the grid.
        lift = 7.0 if m == _WAVES[-1] else 0.0
        axes.annotate(
            name, (runs, error), xytext=(8.0, lift),
            textcoords="offset points", ha="left", va="center",
            fontsize=theme.ANNOTATION_SIZE, fontweight="bold", color=colour,
        )  # fmt: skip
    _log_axis(axes.xaxis, 2, 5, 1)
    _log_axis(axes.yaxis, -10, -2, 2)
    theme.direct_labels(axes, items)
    theme.axis_labels(axes, "Runs of the model", "Relative error")
    theme.title_block(
        axes,
        "The rank decides whether a train is worth it",
        "Error of the standard deviation · sums of waves in twelve variables",
    )
    return axes.figure, facts


FIGURES = [
    GuideFigure(
        name="geodesics-on-a-torus",
        guide="tensor-calculus",
        alt=(
            "Geodesics that leave one point of the outer equator of a torus in "
            "seventeen directions, in the angle around the tube against the way along "
            "the equator"
        ),
        draw=_geodesics,
    ),
    GuideFigure(
        name="train-model-errors",
        guide="tensor-computing",
        alt=(
            "Proved bound of the error of a function train and the largest error at a "
            "thousand points against the tolerance, on logarithmic axes"
        ),
        draw=_proved_errors,
    ),
    GuideFigure(
        name="error-against-runs",
        guide="tensor-computing",
        alt=(
            "Error of the standard deviation against the runs of a model, on "
            "logarithmic axes: lines for random and Sobol points, and one dot for each "
            "of five function trains with ranks from 2 to 32"
        ),
        draw=_error_against_runs,
    ),
]
