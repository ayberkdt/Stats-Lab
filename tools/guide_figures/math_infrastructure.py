"""Figure of the mathematical-infrastructure guide.

The figure runs the restarted GMRES of the guide (ADR-0384) on one fixed
nonsymmetric system: the central-difference matrix of ``-u'' + Pe u'`` on 100
interior points with ``Pe = 1`` (scaled by ``h^2``), stored as a sparse matrix,
and the right-hand side of ones. For the restart lengths 5, 10 and 20 and for
the full length 100 it plots the relative residual of every inner step against
the number of operator products, counting the products with ``A`` exactly as
``GMRESResult.counts`` does (one for the starting residual, one per inner
step and one true residual per cycle). The facts are those counts at the
tolerance ``1e-8``.

References:
    [REF-UNCERTIS-REPORTING], [REF-MATPLOTLIB], [EQ-LINALG-GMRES-001].

"""

from __future__ import annotations

import functools
import math
from typing import Any

from matplotlib import ticker

from uncertis.numerics.linalg import from_triplets, gmres
from uncertis.visualization import theme

from . import GuideFigure

SIZE = 100
PECLET = 1.0
TOLERANCE = 1e-8
RESTARTS = (5, 10, 20, 100)
ROLES = {5: "context", 10: "series-3", 20: "model", 100: "observed"}
# Offset in points of the label below the end of each curve; the three
# restarted runs end just under the tolerance line.
OFFSETS = {5: (10.0, -40.0), 10: (10.0, -22.0), 20: (10.0, -14.0), 100: (10.0, 0.0)}


def _matrix() -> Any:
    """Return the sparse matrix of ``-u'' + Pe u'`` scaled by ``h^2``.

    References:
        [EQ-LINALG-GMRES-001]. The matrix is the one of the GMRES tests.

    """
    lower, diagonal, upper = -(1.0 + PECLET / 2.0), 2.0, -(1.0 - PECLET / 2.0)
    triplets = []
    for i in range(SIZE):
        triplets.append((i, i, diagonal))
        if i > 0:
            triplets.append((i, i - 1, lower))
        if i < SIZE - 1:
            triplets.append((i, i + 1, upper))
    return from_triplets((SIZE, SIZE), triplets)


@functools.cache
def _runs() -> dict[int, dict[str, Any]]:
    """Run GMRES for every restart length and place the steps on the product axis.

    References:
        [EQ-LINALG-GMRES-001].

    """
    matrix = _matrix()
    data = [1.0] * SIZE
    norm = math.sqrt(float(SIZE))
    runs: dict[int, dict[str, Any]] = {}
    for restart in RESTARTS:
        result = gmres(
            matrix,
            data,
            tolerance=TOLERANCE,
            restart=restart,
            max_iterations=5000,
        )
        if result.status != "converged":
            raise RuntimeError(f"restart {restart}: status {result.status}")
        steps = len(result.residual_history) - 1
        # Product count after inner step j (1-based) of cycle c (0-based): the
        # starting residual, j inner steps and c true residuals of finished cycles.
        products = [1] + [1 + j + (j - 1) // restart for j in range(1, steps + 1)]
        runs[restart] = {
            "products": products,
            "relative": [value / norm for value in result.residual_history],
            "total": result.counts.forward,
        }
    return runs


def _restart_counts() -> tuple[Any, dict[str, str]]:
    """Draw the residual history against the operator products.

    References:
        [EQ-LINALG-GMRES-001], [REF-UNCERTIS-REPORTING].

    """
    runs = _runs()
    facts = {f"restart_{restart}": f"{runs[restart]['total']}" for restart in RESTARTS}
    facts["size"] = f"{SIZE}"
    axes = theme.new_axes(figsize=(7.2, 4.4))
    for restart in RESTARTS:
        run = runs[restart]
        colour = theme.role_colour(ROLES[restart])
        theme.line(axes, run["products"], run["relative"], color=colour)
        end = (run["products"][-1], run["relative"][-1])
        theme.points(axes, [end[0]], [end[1]], color=colour, size=26.0)
        name = "full (100)" if restart == SIZE else f"restart {restart}"
        axes.annotate(
            name,
            xy=end,
            xytext=OFFSETS[restart],
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=theme.ANNOTATION_SIZE,
            fontweight="bold",
            color=colour,
            arrowprops={"arrowstyle": "-", "color": colour, "linewidth": 0.8},
        )
    axes.set_yscale("log")
    axes.set_xlim(0.0, 360.0)
    axes.set_ylim(3e-16, 3.0)
    axes.xaxis.set_major_locator(ticker.FixedLocator([0, 100, 200, 300]))
    y_ticks = [10.0**k for k in range(-15, 1, 5)]
    axes.yaxis.set_major_locator(ticker.FixedLocator(y_ticks))
    axes.yaxis.set_major_formatter(
        ticker.FixedFormatter([f"$10^{{{k}}}$" for k in range(-15, 1, 5)])
    )
    axes.yaxis.set_minor_locator(ticker.NullLocator())
    theme.reference_line(axes, y=TOLERANCE, label="tolerance 1e-8")
    theme.axis_labels(axes, "Operator products", "Relative residual")
    theme.title_block(
        axes,
        "Every restart length needs more operator products than the full basis,\n"
        "which drops only at its last step",
        f"GMRES on a nonsymmetric convection-diffusion matrix of order {SIZE} · "
        "relative residual of every inner step",
    )
    return axes.figure, facts


FIGURES = [
    GuideFigure(
        name="math-infrastructure-gmres-restart",
        guide="mathematical-infrastructure",
        alt=(
            "Relative residual of restarted GMRES against operator products on a "
            "logarithmic axis, for restart lengths 5, 10, 20 and the full length "
            "on one nonsymmetric convection-diffusion matrix"
        ),
        draw=_restart_counts,
    ),
]
