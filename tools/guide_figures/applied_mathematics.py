"""Figures of the applied-mathematics guides (ADR-0619 to ADR-0627).

One figure per guide, each computed with the functions that the guide explains:

- ``verified-numerics``: the excess width of three enclosures of one function;
- ``nonlinear-dynamics``: the oscillations born at a Hopf point;
- ``geometric-integration``: the energy error over a thousand revolutions;
- ``optimal-control``: a speed limit that holds with a given probability;
- ``certified-optimization``: a proved region of attraction;
- ``tensor-trains``: model runs for two to twenty inputs;
- ``stochastic-dynamics``: escape times from one linear system each;
- ``approximation-and-pde``: refinement for one wanted number;
- ``certified-propagation``: the boxes behind proved bounds of a probability.

References:
    [REF-UNCERTIS-REPORTING], [REF-MATPLOTLIB].

"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from statistics import NormalDist
from typing import Any

from matplotlib import patches, ticker

from uncertis.dynamics import (
    continue_equilibria,
    continue_periodic_orbits,
    orbit_from_hopf,
    region_of_attraction,
)
from uncertis.dynamics.control import (
    ChanceConstraint,
    LinearStochasticSystem,
    steer_distribution,
)
from uncertis.dynamics.geometric import HamiltonianSystem, integrate_symplectic
from uncertis.dynamics.stochastic import (
    DiffusionGrid,
    DiffusionProcess,
    simulate_paths,
)
from uncertis.numerics import TaylorFlow, admath, integrate_fixed_step
from uncertis.numerics.pde import (
    Goal,
    WeakForm,
    evaluate_goal,
    rectangle_mesh,
    solve_for_goal,
    solve_weak_form,
)
from uncertis.numerics.verified import (
    AffineForm,
    Interval,
    evaluate_enclosure,
    taylor_model,
)
from uncertis.stats.distributions import LogNormal, Normal
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
from uncertis.uq.propagation import certified
from uncertis.uq.surrogates import fit_tensor_train
from uncertis.visualization import theme

from . import GuideFigure

SIZE = (7.2, 4.4)


def _powers(value: float, side: int = 0) -> str:
    """Return a number as a power of ten with a rounded factor.

    A proved bound is rounded to its safe side: ``-1`` rounds down and ``1`` up.

    References:
        [REF-UNCERTIS-REPORTING]. No equation is evaluated.

    """
    mantissa, exponent = f"{value:.1e}".split("e")
    if side and side * (float(f"{mantissa}e{exponent}") - value) < 0.0:
        mantissa = f"{float(mantissa) + 0.1 * side:.1f}"
    return f"{mantissa}e{int(exponent)}"


def _log_axis(axis: Any, low: int, high: int, step: int = 1) -> None:
    """Label a logarithmic axis at whole powers of ten.

    References:
        [REF-MATPLOTLIB].

    """
    marks = range(low, high + 1, step)
    axis.set_major_locator(ticker.FixedLocator([10.0**k for k in marks]))
    axis.set_major_formatter(ticker.FixedFormatter([f"$10^{{{k}}}$" for k in marks]))
    axis.set_minor_locator(ticker.NullLocator())


# -- verified numerics --------------------------------------------------------


@functools.cache
def _excess() -> dict[str, list[tuple[float, float]]]:
    """Enclose one monotone function on boxes of falling radius.

    References:
        [EQ-VER-INT-001], [EQ-VER-AFF-001], [EQ-VER-TM-001].

    """

    def f(x: Sequence[Any]) -> Any:
        """Return ``(1 - 5 x + x^3/3) exp(-x^2)``.

        References:
            [REF-UNCERTIS-REPORTING]. The function of the guide.

        """
        return (1 - 5 * x[0] + x[0] ** 3 / 3) * admath.exp(-x[0] * x[0])

    found: dict[str, list[tuple[float, float]]] = {"interval": [], "affine": []}
    found["model"] = []
    for k in range(13):
        radius = 10.0 ** (-3 + k / 5) if k < 12 else 10.0**-0.6
        box = [(0.3 - radius, 0.3 + radius)]
        # The function falls on [0, 0.6], so its ends give the true range.
        width = f([0.3 - radius]) - f([0.3 + radius])
        side = Interval(*box[0])
        for name, enclosure in (
            ("interval", evaluate_enclosure(f, box)),
            ("affine", f([AffineForm.from_interval(side)]).to_interval()),
            ("model", taylor_model(f, box, 4).tight_bound()),
        ):
            found[name].append((radius, enclosure.width / width - 1.0))
    return found


def _enclosures() -> tuple[Any, dict[str, str]]:
    """Draw the relative excess width against the radius of the box.

    References:
        [EQ-VER-INT-001], [EQ-VER-AFF-001], [EQ-VER-TM-001].

    """
    data = _excess()
    at = {name: dict(rows)[0.01] for name, rows in data.items()}
    facts = {
        "interval": f"{at['interval']:.2f}",
        "affine": f"{at['affine']:.4f}",
        "model": _powers(at["model"]),
    }
    axes = theme.new_axes(figsize=SIZE)
    axes.set_xscale("log")
    axes.set_yscale("log")
    names = {
        "interval": ("intervals", "context"),
        "affine": ("affine forms", "observed"),
        "model": ("Taylor models, order 4", "model"),
    }
    labels = []
    for name, (text, role) in names.items():
        colour = theme.role_colour(role)
        x, y = zip(*data[name], strict=True)
        theme.line(axes, x, y, color=colour)
        theme.points(axes, [0.01], [at[name]], color=colour, size=28.0)
        labels.append((x[-1], y[-1], text, colour))
    axes.set_xlim(8e-4, 4.0)
    axes.set_ylim(1e-13, 10.0)
    _log_axis(axes.xaxis, -3, -1)
    _log_axis(axes.yaxis, -12, 0, 3)
    theme.direct_labels(axes, labels)
    theme.axis_labels(axes, "Radius of the box", "Excess width over the true range")
    theme.title_block(
        axes,
        "Intervals always lose a sixth, Taylor models almost nothing",
        "Enclosures of (1 − 5x + x³/3)·exp(−x²) around 0.3 · relative excess width",
    )
    return axes.figure, facts


# -- nonlinear dynamics -------------------------------------------------------


@functools.cache
def _oscillations() -> dict[str, Any]:
    """Follow the equilibrium of the Brusselator and the orbits from its Hopf point.

    References:
        [EQ-DYN-EQ-001], [EQ-DYN-ORB-001].

    """

    def field(x: Sequence[Any], b: Any) -> tuple[Any, Any]:
        """Return the Brusselator with ``a = 1.5``.

        References:
            [REF-UNCERTIS-REPORTING]. The system of the guide.

        """
        rate = x[0] * x[0] * x[1]
        return (1.5 - (b + 1) * x[0] + rate, b * x[0] - rate)

    branch = continue_equilibria(field, [1.5, 1.5], 2.25, parameter_range=(2.25, 4.8))
    birth = branch.bifurcations[0]
    flow = TaylorFlow(lambda t, x, p: field(x, p[0]), 2, parameters=1)
    family = continue_periodic_orbits(
        flow, orbit_from_hopf(flow, birth, 0.05), parameter_range=(3.0, 4.8)
    )
    rows = [(birth.equilibrium.parameter, 1.5, 1.5, 2 * math.pi / birth.frequency)]
    for orbit in family.orbits:
        run = flow.integrate(orbit.state, orbit.period, parameters=orbit.parameters)
        values = [run(orbit.period * k / 400)[0] for k in range(401)]
        rows.append((orbit.parameters[0], min(values), max(values), orbit.period))
    return {
        "branch": [(e.parameter, e.state[0], e.stable) for e in branch.equilibria],
        "birth": birth,
        "rows": rows,
        "stable": all(o.stable for o in family.orbits),
    }


def _hopf_family() -> tuple[Any, dict[str, str]]:
    """Draw the equilibrium and the range of the oscillations against ``b``.

    References:
        [EQ-DYN-EQ-001], [EQ-DYN-ORB-001].

    """
    data = _oscillations()
    if not data["stable"]:
        raise RuntimeError("an orbit of the family is unstable")
    birth = data["birth"].equilibrium.parameter
    rows = data["rows"]
    lower = min(rows, key=lambda r: abs(r[0] - 4.0))
    # Interpolate the range at b = 4 between its two neighbours.
    k = next(i for i, r in enumerate(rows) if r[0] > 4.0)
    share = (4.0 - rows[k - 1][0]) / (rows[k][0] - rows[k - 1][0])
    lower = tuple(
        a + share * (b - a) for a, b in zip(rows[k - 1], rows[k], strict=True)
    )
    facts = {
        "birth": f"{birth:.2f}",
        "low": f"{lower[1]:.1f}",
        "high": f"{lower[2]:.1f}",
    }
    axes = theme.new_axes(figsize=SIZE)
    calm, orbit = theme.role_colour("context"), theme.role_colour("model")
    x = [r[0] for r in rows]
    theme.band(axes, x, [r[1] for r in rows], [r[2] for r in rows], color=orbit)
    theme.line(axes, x, [r[1] for r in rows], color=orbit)
    theme.line(axes, x, [r[2] for r in rows], color=orbit)
    theme.line(axes, [2.25, birth], [1.5, 1.5], color=theme.role_colour("observed"))
    theme.line(axes, [birth, 4.8], [1.5, 1.5], color=calm, dashes=theme.REFERENCE)
    theme.points(axes, [birth], [1.5], color=orbit, size=44.0)
    axes.set_xlim(2.25, 4.8)
    axes.set_ylim(0.0, 6.4)
    size = theme.ANNOTATION_SIZE
    for text, place, colour in (
        ("stable rest", (2.72, 1.72), theme.role_colour("observed")),
        ("unstable rest", (4.02, 1.72), calm),
        ("largest value of the oscillation", (2.95, 4.2), orbit),
        ("smallest value", (4.25, 0.12), orbit),
    ):
        axes.annotate(text, xy=place, fontsize=size, fontweight="bold", color=colour)
    theme.axis_labels(axes, "Parameter b", "Concentration x")
    theme.title_block(
        axes,
        f"The reaction starts to oscillate at b = {facts['birth']}",
        "Brusselator with a = 1.5 · equilibrium and family of periodic orbits "
        "by continuation",
    )
    return axes.figure, facts


# -- geometric integration ----------------------------------------------------

REVOLUTIONS = 1000


@functools.cache
def _energy() -> dict[str, list[tuple[float, float]]]:
    """Run a Kepler orbit with three methods and equal numbers of forces.

    References:
        [EQ-GEO-SYM-001], [EQ-NUM-ODE-001].

    """
    kepler = HamiltonianSystem(
        lambda q, p: (p[0] ** 2 + p[1] ** 2) / 2 - 1 / admath.hypot(q[0], q[1]), 2
    )
    q, p = [0.7, 0.0], [0.0, math.sqrt(1.3 / 0.7)]
    period = 2 * math.pi

    def energy(state: Sequence[float]) -> float:
        """Return the energy of a state.

        References:
            [EQ-GEO-SYM-001]. The Hamiltonian of the guide.

        """
        x, y, u, v = state
        return (u * u + v * v) / 2 - 1 / math.hypot(x, y)

    start = energy((*q, *p))

    def grouped(states: Sequence[Sequence[float]], per: int) -> list[tuple[float, Any]]:
        """Return the largest error of each revolution, thinned for the drawing.

        References:
            [REF-UNCERTIS-REPORTING]. No equation is evaluated.

        """
        errors = [abs(energy(s) / start - 1.0) for s in states]
        rows = []
        for k in sorted({round(10 ** (j / 12)) for j in range(37)}):
            part = errors[(k - 1) * per : k * per + 1]
            rows.append((float(k), max(part)))
        return rows

    found = {}
    # Five forces per step of suzuki4, one of verlet and four of rk4.
    for name, steps in (("verlet", 400), ("suzuki4", 80)):
        run = integrate_symplectic(
            kepler,
            q,
            p,
            step=period / steps,
            count=steps * REVOLUTIONS,
            method=name,
        )
        states = [(*a, *b) for a, b in zip(run.coordinates, run.momenta, strict=True)]
        found[name] = grouped(states, steps)

    def force(t: float, s: Sequence[float]) -> list[float]:
        """Return the derivative of the state.

        References:
            [EQ-NUM-ODE-001]. The equations of motion.

        """
        cube = math.hypot(s[0], s[1]) ** 3
        return [s[2], s[3], -s[0] / cube, -s[1] / cube]

    classic = integrate_fixed_step(
        force, 0.0, [*q, *p], step=period / 100, steps=100 * REVOLUTIONS
    )
    found["rk4"] = grouped(classic.states, 100)
    return found


def _energy_errors() -> tuple[Any, dict[str, str]]:
    """Draw the relative energy error against the revolutions.

    References:
        [EQ-GEO-SYM-001], [EQ-NUM-ODE-001].

    """
    data = _energy()
    facts = {
        "rk4": _powers(data["rk4"][-1][1]),
        "suzuki4": _powers(data["suzuki4"][-1][1]),
        "ratio": f"{data['rk4'][-1][1] / data['rk4'][0][1]:.0f}",
    }
    axes = theme.new_axes(figsize=SIZE)
    axes.set_xscale("log")
    axes.set_yscale("log")
    labels = []
    for name, text, role in (
        ("rk4", "Runge-Kutta, order 4", "context"),
        ("verlet", "Verlet, order 2", "observed"),
        ("suzuki4", "Suzuki, order 4", "model"),
    ):
        colour = theme.role_colour(role)
        x, y = zip(*data[name], strict=True)
        theme.line(axes, x, y, color=colour)
        labels.append((x[-1], y[-1], text, colour))
    axes.set_xlim(1.0, 2.2e4)
    axes.set_ylim(1e-7, 1e-2)
    _log_axis(axes.xaxis, 0, 3)
    _log_axis(axes.yaxis, -7, -2)
    theme.direct_labels(axes, labels)
    theme.axis_labels(axes, "Revolutions", "Relative energy error")
    theme.title_block(
        axes,
        "The energy error of a symplectic method does not grow",
        "Kepler orbit, eccentricity 0.3 · 400 forces per revolution for every method "
        "· largest error of a revolution",
    )
    return axes.figure, facts


# -- optimal control ----------------------------------------------------------

LIMIT = 0.45


@functools.cache
def _plans() -> tuple[Any, Any]:
    """Plan the motion of the guide without and with the speed limit.

    References:
        [EQ-CTL-STO-001], [EQ-CTL-STO-003].

    """
    stages = 8
    system = LinearStochasticSystem(
        transitions=[[[1.0, 0.2], [0.0, 1.0]]] * stages,
        controls=[[[0.02], [0.2]]] * stages,
        noises=[[[0.0], [0.1]]] * stages,
        mean=[1.0, 0.0],
        covariance=[[0.01, 0.0], [0.0, 0.02]],
    )
    speed = [ChanceConstraint(k, [0.0, -1.0], LIMIT) for k in range(1, stages + 1)]
    state_cost, control_cost = [[1.0, 0.0], [0.0, 0.1]], [[0.1]]
    free = steer_distribution(system, state_cost=state_cost, control_cost=control_cost)
    safe = steer_distribution(
        system,
        state_cost=state_cost,
        control_cost=control_cost,
        constraints=speed,
        risk=0.05,
    )
    return free, safe


def _speed_limit() -> tuple[Any, dict[str, str]]:
    """Draw the speed of both plans with the range of 99 per cent of the motions.

    References:
        [EQ-CTL-STO-001], [EQ-CTL-STO-003].

    """
    free, safe = _plans()
    normal = NormalDist()

    def broken(plan: Any) -> float:
        """Return the largest probability of a single stage above the limit.

        References:
            [EQ-CTL-STO-003]. One normal probability per stage.

        """
        return max(
            normal.cdf((-LIMIT - m[1]) / math.sqrt(c[1][1]))
            for m, c in zip(plan.means[1:], plan.covariances[1:], strict=True)
        )

    facts = {
        "free_cost": f"{free.cost:.2f}",
        "safe_cost": f"{safe.cost:.2f}",
        "free_risk": f"{100 * broken(free):.0f}",
        "safe_risk": f"{100 * safe.joint_risk:.0f}",
    }
    axes = theme.new_axes(figsize=SIZE)
    x = [0.2 * k for k in range(9)]
    factor = normal.inv_cdf(0.995)
    labels = []
    for plan, text, role in (
        (free, "without a limit", "context"),
        (safe, "with the limit", "model"),
    ):
        colour = theme.role_colour(role)
        mean = [-m[1] for m in plan.means]
        reach = [factor * math.sqrt(c[1][1]) for c in plan.covariances]
        theme.band(
            axes,
            x,
            [a - b for a, b in zip(mean, reach, strict=True)],
            [a + b for a, b in zip(mean, reach, strict=True)],
            color=colour,
        )
        theme.line(axes, x, mean, color=colour)
        labels.append((x[-1], mean[-1], text, colour))
    axes.set_xlim(0.0, 2.05)
    axes.set_ylim(-0.5, 1.3)
    theme.reference_line(axes, y=LIMIT, label="speed limit 0.45")
    axes.xaxis.set_major_locator(ticker.FixedLocator([0.0, 0.4, 0.8, 1.2, 1.6]))
    theme.direct_labels(axes, labels)
    theme.axis_labels(axes, "Time", "Speed toward the target")
    theme.title_block(
        axes,
        f"A total risk of {facts['safe_risk']} % keeps the mean speed "
        "far below the limit",
        "Planned mean speed (lines) and the range of 99 % of the random motions "
        "(bands)",
    )
    return axes.figure, facts


# -- certified optimization ---------------------------------------------------


@functools.cache
def _basin() -> dict[str, Any]:
    """Prove a region of attraction and compute the true boundary.

    References:
        [EQ-DYN-STAB-002].

    """

    def oscillator(x: Sequence[Any]) -> list[Any]:
        """Return the Van der Pol oscillator in backward time.

        References:
            [REF-UNCERTIS-REPORTING]. The system of the guide.

        """
        return [-x[1], x[0] + (x[0] * x[0] - 1) * x[1]]

    region = region_of_attraction(oscillator, 2)
    if not region.verify():
        raise RuntimeError("the proof does not hold")
    # The boundary is the limit cycle, which attracts in backward time.
    back = TaylorFlow(lambda t, x: [-v for v in oscillator(x)], 2)
    start = back.integrate([2.0, 0.0], 60.0).final
    period = 6.6632868593
    run = back.integrate(start, period)
    cycle = [run(period * k / 720) for k in range(721)]
    paths = []
    forward = TaylorFlow(lambda t, x: oscillator(x), 2)
    for k in range(0, 720, 60):
        first = [0.97 * v for v in cycle[k]]
        path = forward.integrate(first, 14.0)
        paths.append([path(14.0 * j / 280) for j in range(281)])
    # The level set of a quadratic function, by its value on every ray.
    edge = []
    for k in range(361):
        c, s = math.cos(math.radians(k)), math.sin(math.radians(k))
        value = float(region.certificate.function([c, s]))
        r = math.sqrt(float(region.level) / value)
        edge.append((r * c, r * s))
    return {"region": region, "cycle": cycle, "paths": paths, "edge": edge}


def _area(points: Sequence[Sequence[float]]) -> float:
    """Return the area of a closed polygon.

    References:
        [REF-UNCERTIS-REPORTING]. The formula of the trapezoids.

    """
    return 0.5 * abs(
        math.fsum(
            a[0] * b[1] - a[1] * b[0]
            for a, b in zip(points, [*points[1:], points[0]], strict=True)
        )
    )


def _attraction() -> tuple[Any, dict[str, str]]:
    """Draw the proved region inside the true one with some solutions.

    References:
        [EQ-DYN-STAB-002].

    """
    data = _basin()
    facts = {
        # Rounded down, because nothing is proved above the level.
        "level": f"{math.floor(1000 * data['region'].level) / 1000:.3f}",
        "share": f"{100 * _area(data['edge']) / _area(data['cycle']):.0f}",
    }
    axes = theme.new_axes(figsize=(7.2, 4.8))
    calm = theme.role_colour("context")
    proved, true = theme.role_colour("observed"), theme.role_colour("model")
    for path in data["paths"]:
        x, y = zip(*path, strict=True)
        theme.line(axes, x, y, color=calm, width=theme.PATH_WIDTH)
    x, y = zip(*data["cycle"], strict=True)
    theme.line(axes, x, y, color=true)
    x, y = zip(*data["edge"], strict=True)
    axes.fill(x, y, color=proved, alpha=theme.BAND_ALPHA, linewidth=0.0, zorder=1.5)
    theme.line(axes, x, y, color=proved)
    axes.set_aspect("equal")
    axes.set_xlim(-4.6, 5.4)
    axes.set_ylim(-3.1, 3.1)
    size = theme.ANNOTATION_SIZE
    axes.annotate(
        "proved region",
        xy=(1.05, 1.55),
        xytext=(2.6, 2.55),
        fontsize=size,
        fontweight="bold",
        color=proved,
        va="center",
        arrowprops={"arrowstyle": "-", "color": proved, "linewidth": 0.8},
    )
    axes.annotate(
        "true boundary\n(unstable cycle)",
        xy=(1.98, -0.45),
        xytext=(2.6, -1.2),
        fontsize=size,
        fontweight="bold",
        color=true,
        va="center",
        arrowprops={"arrowstyle": "-", "color": true, "linewidth": 0.8},
    )
    theme.axis_labels(axes, "Position", "Velocity")
    theme.title_block(
        axes,
        f"A quadratic function proves {facts['share']} % of the region of attraction",
        "Van der Pol oscillator in backward time · thin lines are solutions that "
        "end at the origin",
    )
    return axes.figure, facts


# -- tensor trains ------------------------------------------------------------


@functools.cache
def _train_runs() -> list[tuple[int, int, float]]:
    """Fit springs in series for a growing number of random stiffnesses.

    References:
        [EQ-TEN-CROSS-001].

    """
    rows = []
    for count in (2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20):
        names = [f"k{i}" for i in range(count)]
        springs = ProbabilisticModel(
            JointInput.independent(
                *(
                    RandomInput(name, LogNormal(0.0, 0.1 + 0.01 * i))
                    for i, name in enumerate(names)
                )
            ),
            lambda x: {"stiffness": 1 / sum(1 / v for v in x.values())},
            (QuantityOfInterest("stiffness", "stiffness of a chain", "N/m"),),
        )
        surrogate = fit_tensor_train(springs, nodes=5, tolerance=1e-6)
        if not surrogate.function.converged:
            raise RuntimeError(f"no train for {count} inputs")
        rows.append((count, springs.evaluations, surrogate.mean))
    return rows


def _train_cost() -> tuple[Any, dict[str, str]]:
    """Draw the runs of the model against the number of inputs.

    References:
        [EQ-TEN-CROSS-001].

    """
    rows = _train_runs()
    last = rows[-1]
    facts = {"runs": f"{last[1]:,}", "table": _powers(5.0 ** last[0])}
    axes = theme.new_axes(figsize=SIZE)
    axes.set_yscale("log")
    full, train = theme.role_colour("context"), theme.role_colour("model")
    x = [r[0] for r in rows]
    theme.line(axes, x, [5.0**n for n in x], color=full, dashes=theme.PROJECTED)
    theme.line(axes, x, [float(r[1]) for r in rows], color=train)
    theme.points(axes, x, [float(r[1]) for r in rows], color=train)
    axes.set_xlim(2.0, 26.0)
    axes.set_ylim(1.0, 1e15)
    axes.xaxis.set_major_locator(ticker.FixedLocator([2, 5, 10, 15, 20]))
    _log_axis(axes.yaxis, 0, 15, 3)
    theme.direct_labels(
        axes,
        [
            (20.0, 5.0**20, "full table", full),
            (20.0, float(last[1]), "tensor train", train),
        ],
    )
    theme.axis_labels(axes, "Number of random inputs", "Runs of the model")
    theme.title_block(
        axes,
        f"Twenty inputs need {facts['runs']} runs, not {facts['table']}",
        "Stiffness of springs in series · five nodes per input, tolerance 1e-6",
    )
    return axes.figure, facts


# -- stochastic dynamics ------------------------------------------------------


@functools.cache
def _escapes() -> dict[str, list[tuple[float, float]]]:
    """Compute the mean time to leave a well for several intensities of the noise.

    References:
        [EQ-SDE-GRID-001], [EQ-SDE-GRID-003].

    """
    found: dict[str, list[tuple[float, float]]] = {
        "grid": [],
        "formula": [],
        "runs": [],
    }
    for k in range(2, 21):
        noise = 1.0 / k
        device = _device(noise)
        grid = DiffusionGrid(device, [(-2.6, 2.6, 520)])
        times = grid.mean_exit_time(lambda x: x[0] > 1)
        rest = min(range(520), key=lambda i: abs(grid.centers[i][0] + 1))
        found["grid"].append((float(k), float(times[rest])))
        formula = 2 * math.pi / math.sqrt(32) * math.exp(1 / noise)
        found["formula"].append((float(k), formula))
        if k <= 5:
            found["runs"].append((float(k), _first_passage(device, 400, 20_000 + k)))
    return found


def _device(noise: float) -> DiffusionProcess:
    """Return the bistable device of the guide.

    References:
        [EQ-SDE-VEC-001]. The potential is ``(x^2 - 1)^2``.

    """
    size = math.sqrt(2 * noise)
    return DiffusionProcess(
        lambda t, x: [-4 * x[0] * (x[0] * x[0] - 1)], lambda t, x: [[size]], 1
    )


def _first_passage(device: Any, count: int, seed: int) -> float:
    """Return the mean first time at which simulated paths pass one.

    References:
        [EQ-SDE-VEC-002]. The paths are run in pieces until all have passed.

    """
    import numpy

    step, piece = 2e-3, 1000
    states = numpy.full((count, 1), -1.0)
    waiting = numpy.arange(count)
    passed = numpy.zeros(count)
    elapsed = 0.0
    while waiting.size:
        paths = simulate_paths(
            device,
            states[waiting],
            piece * step,
            steps=piece,
            scheme="euler",
            seed=seed,
        )
        seed += 1000
        track = numpy.asarray(paths.states)[:, :, 0]
        beyond = track > 1.0
        done = beyond.any(axis=0)
        first = beyond.argmax(axis=0)
        passed[waiting[done]] = elapsed + first[done] * step
        states[waiting] = track[-1][:, None]
        waiting = waiting[~done]
        elapsed += piece * step
    return float(passed.mean())


def _escape_times() -> tuple[Any, dict[str, str]]:
    """Draw the mean escape time against the height of the barrier.

    References:
        [EQ-SDE-GRID-003].

    """
    data = _escapes()
    facts = {
        "last": _powers(data["grid"][-1][1]),
        "formula": f"{100 * (1 - data['formula'][-1][1] / data['grid'][-1][1]):.0f}",
        "first": f"{100 * (1 - data['formula'][0][1] / data['grid'][0][1]):.0f}",
    }
    axes = theme.new_axes(figsize=SIZE)
    axes.set_yscale("log")
    solved, seen = theme.role_colour("model"), theme.role_colour("observed")
    calm = theme.role_colour("context")
    x, y = zip(*data["formula"], strict=True)
    theme.line(axes, x, y, color=calm, dashes=theme.REFERENCE)
    x, y = zip(*data["grid"], strict=True)
    theme.line(axes, x, y, color=solved)
    x, y = zip(*data["runs"], strict=True)
    theme.points(axes, x, y, color=seen, size=42.0)
    axes.set_xlim(1.5, 21.0)
    axes.set_ylim(1.0, 1e10)
    axes.xaxis.set_major_locator(ticker.FixedLocator([2, 5, 10, 15, 20]))
    _log_axis(axes.yaxis, 0, 10, 2)
    size = theme.ANNOTATION_SIZE
    for text, xy, place, colour in (
        ("one linear system", (14.0, data["grid"][12][1]), (8.6, 3e7), solved),
        ("formula of Kramers", (12.0, data["formula"][10][1]), (13.4, 1e4), calm),
        ("simulation", (5.0, data["runs"][3][1]), (6.4, 18.0), seen),
    ):
        axes.annotate(
            text,
            xy=xy,
            xytext=place,
            fontsize=size,
            fontweight="bold",
            color=colour,
            va="center",
            arrowprops={"arrowstyle": "-", "color": colour, "linewidth": 0.8},
        )
    theme.axis_labels(
        axes, "Height of the barrier over the noise", "Mean time until the switch"
    )
    theme.title_block(
        axes,
        "A linear system gives the escape time where no simulation arrives",
        "Bistable device · mean time from one rest to the other",
    )
    return axes.figure, facts


# -- partial differential equations -------------------------------------------


@functools.cache
def _refinements() -> dict[str, Any]:
    """Refine an L-shaped wall for its heat flow and uniformly.

    References:
        [EQ-PDE-DWR-001].

    """

    def wall(cells: int) -> Any:
        """Return the L-shaped wall with ``cells`` per side of the square.

        References:
            [REF-UNCERTIS-REPORTING]. The domain of the guide.

        """
        return rectangle_mesh((0, 0), (3, 3), (cells, cells)).without(
            lambda x: x[0] > 1 and x[1] > 1
        )

    conduction = WeakForm(
        flux=lambda x, u, g: g, fixed={"left": 0.0, "bottom": 0.0, "cut": 1.0}
    )
    goal = Goal(through={"cut": 1.0})
    flow = solve_for_goal(conduction, wall(6), goal, tolerance=0.0005)
    even = []
    for cells in (6, 12, 24, 48):
        solution = solve_weak_form(conduction, wall(cells))
        value = evaluate_goal(solution, conduction, goal)
        even.append((len(solution.values), value))
    steps = [(s.unknowns, s.value, s.estimate) for s in flow.history]
    return {"value": flow.value, "error": flow.error, "steps": steps, "even": even}


def _goal_refinement() -> tuple[Any, dict[str, str]]:
    """Draw the error of the heat flow against the unknowns.

    References:
        [EQ-PDE-DWR-001].

    """
    data = _refinements()
    true = data["value"]
    facts = {"value": f"{true:.4f}"}
    axes = theme.new_axes(figsize=SIZE)
    axes.set_xscale("log")
    axes.set_yscale("log")
    calm, goal = theme.role_colour("context"), theme.role_colour("model")
    seen = theme.role_colour("observed")
    n, error = zip(*((a, abs(v - true)) for a, v in data["even"]), strict=True)
    theme.line(axes, n, error, color=calm)
    theme.points(axes, n, error, color=calm)
    facts["even"] = f"{n[-1]:,}"
    rows = [s for s in data["steps"] if abs(s[1] - true) > 4 * data["error"]]
    theme.line(axes, [s[0] for s in rows], [abs(s[1] - true) for s in rows], color=goal)
    theme.points(axes, [s[0] for s in rows], [abs(s[2]) for s in rows], color=seen)
    same = next(s for s in data["steps"] if abs(s[1] - true) <= error[-1])
    facts["goal"] = f"{same[0]:,}"
    axes.set_xlim(25.0, 3.2e3)
    axes.set_ylim(1e-3, 0.3)
    _log_axis(axes.xaxis, 2, 3)
    _log_axis(axes.yaxis, -3, -1)
    size = theme.ANNOTATION_SIZE
    for text, xy, place, colour in (
        ("uniform meshes", (n[2], error[2]), (560.0, 0.075), calm),
        (
            "meshes refined for the heat flow",
            (rows[4][0], abs(rows[4][1] - true)),
            (30.0, 0.0024),
            goal,
        ),
        ("estimate of the program", (rows[1][0], abs(rows[1][2])), (130.0, 0.17), seen),
    ):
        axes.annotate(
            text,
            xy=xy,
            xytext=place,
            fontsize=size,
            fontweight="bold",
            color=colour,
            va="center",
            arrowprops={"arrowstyle": "-", "color": colour, "linewidth": 0.8},
        )
    theme.axis_labels(axes, "Unknowns", "Error of the heat flow")
    theme.title_block(
        axes,
        f"Refined for the heat flow, {facts['goal']} unknowns do the work of "
        f"{facts['even']}",
        "Heat flow through an L-shaped wall · error against the finest result",
    )
    return axes.figure, facts


# -- certified propagation ----------------------------------------------------


class _Recorder(certified._Certifier):
    """The certifier of the library, which also keeps every box it examines.

    References:
        [EQ-CERT-PROB-001].

    """

    __slots__ = ("seen",)

    def __init__(self, *arguments: Any) -> None:
        """Prepare an empty record.

        References:
            [EQ-CERT-PROB-001]. No equation is evaluated.

        """
        super().__init__(*arguments)
        self.seen: dict[Any, Any] = {}

    def examined(self, part: Any, threshold: float) -> Any:
        """Return the examined part and keep it.

        References:
            [EQ-CERT-PROB-001].

        """
        found = super().examined(part, threshold)
        self.seen[found.box] = found
        return found


def _margin(u: Sequence[Any]) -> Any:
    """Return the limit state of the guide.

    References:
        [REF-UNCERTIS-REPORTING]. The event is a value below zero.

    """
    return 4 - (u[0] + u[1]) / math.sqrt(2) + 0.1 * (u[0] - u[1]) ** 2


@functools.cache
def _paving() -> dict[str, Any]:
    """Bound the failure probability and keep the boxes that were not divided.

    References:
        [EQ-CERT-PROB-001], [EQ-CERT-PROB-002].

    """
    tolerance = 1e-6
    recorder = _Recorder(_margin, [Normal(0.0, 1.0)] * 2, 5, tolerance / 40.0, 5000)
    bounds = certified._probability(recorder, 0.0, tolerance, 50_000)

    def divided(box: Any) -> bool:
        """Tell whether a half of the box was examined too.

        References:
            [REF-UNCERTIS-REPORTING]. No equation is evaluated.

        """
        for axis, (low, high) in enumerate(box):
            half = (*box[:axis], (low, 0.5 * (low + high)), *box[axis + 1 :])
            if half in recorder.seen:
                return True
        return False

    parts = [p for b, p in recorder.seen.items() if not divided(b)]
    return {"bounds": bounds, "parts": parts}


def _boxes() -> tuple[Any, dict[str, str]]:
    """Draw the boxes with the limit and the plane of the first order.

    References:
        [EQ-CERT-PROB-001], [EQ-CERT-PROB-002].

    """
    data = _paving()
    bounds = data["bounds"]
    first = NormalDist().cdf(-4.0)
    facts = {
        "boxes": f"{len(data['parts'])}",
        "lower": _powers(bounds.lower, -1),
        "upper": _powers(bounds.upper, 1),
        "first": _powers(first),
    }
    if not bounds.lower <= bounds.upper < first:
        raise RuntimeError("the plane of the first order is not refuted")
    axes = theme.new_axes(figsize=(7.2, 5.0))
    calm = theme.role_colour("context")
    limit, plane = theme.role_colour("model"), theme.role_colour("reference")
    open_box = theme.role_colour("observed")
    top = max(p.loose for p in data["parts"])
    for part in data["parts"]:
        (a, b), (c, d) = part.box
        # A decided box keeps an open probability of the size of rounding errors.
        if part.loose > 1e-6 * top:
            axes.fill(
                [a, b, b, a],
                [c, c, d, d],
                color=open_box,
                alpha=0.35,
                linewidth=0.0,
                zorder=1.0,
            )
        axes.add_patch(
            patches.Rectangle(
                (a, c),
                b - a,
                d - c,
                facecolor="none",
                edgecolor=calm,
                linewidth=0.5,
                zorder=1.2,
            )
        )
    # On the limit (u + v)/sqrt(2) = 4 + 0.1 w^2 with w = u - v.
    curve = []
    for k in range(-200, 201):
        w = 0.04 * k
        total = math.sqrt(2) * (4.0 + 0.1 * w * w)
        curve.append((0.5 * (total + w), 0.5 * (total - w)))
    x, y = zip(*curve, strict=True)
    theme.line(axes, x, y, color=limit)
    reach = math.sqrt(2) * 4.0
    theme.line(axes, [0.0, reach], [reach, 0.0], color=plane, dashes=theme.FITTED)
    axes.set_aspect("equal")
    axes.set_xlim(-1.0, 6.0)
    axes.set_ylim(-1.0, 6.0)
    size = theme.ANNOTATION_SIZE
    canvas = theme.active_palette().canvas
    for text, place, colour in (
        ("failure", (4.55, 4.75), limit),
        ("limit", (2.05, 5.7), limit),
        ("plane of the\nfirst order", (-0.85, 4.35), plane),
    ):
        axes.annotate(
            text,
            xy=place,
            fontsize=size,
            fontweight="bold",
            color=colour,
            zorder=6.0,
            bbox={"facecolor": canvas, "edgecolor": "none", "pad": 1.5},
        )
    theme.axis_labels(axes, "First standard variable", "Second standard variable")
    theme.title_block(
        axes,
        f"{facts['boxes']} boxes prove that the first-order result is wrong",
        "Boxes that were not divided further · shaded boxes are not decided",
    )
    return axes.figure, facts


FIGURES = [
    GuideFigure(
        name="verified-excess-width",
        guide="verified-numerics",
        alt=(
            "Relative excess width of interval, affine and Taylor model enclosures "
            "of one function against the radius of the box, on logarithmic axes"
        ),
        draw=_enclosures,
    ),
    GuideFigure(
        name="dynamics-hopf-family",
        guide="nonlinear-dynamics",
        alt=(
            "Equilibrium of the Brusselator and the smallest and largest values of "
            "its periodic orbits against the parameter b"
        ),
        draw=_hopf_family,
    ),
    GuideFigure(
        name="geometric-energy-error",
        guide="geometric-integration",
        alt=(
            "Relative energy error of a Runge-Kutta, a Verlet and a fourth-order "
            "symplectic method over a thousand revolutions of a Kepler orbit, on "
            "logarithmic axes"
        ),
        draw=_energy_errors,
    ),
    GuideFigure(
        name="control-speed-limit",
        guide="optimal-control",
        alt=(
            "Planned mean speed with the range of 99 per cent of the random motions "
            "against time, without and with a speed limit"
        ),
        draw=_speed_limit,
    ),
    GuideFigure(
        name="certified-attraction-region",
        guide="certified-optimization",
        alt=(
            "Proved region of attraction inside the unstable limit cycle of the Van "
            "der Pol oscillator in backward time, with solutions that end at the "
            "origin"
        ),
        draw=_attraction,
    ),
    GuideFigure(
        name="tensor-train-runs",
        guide="tensor-trains",
        alt=(
            "Runs of the model for a full table and for a tensor train against the "
            "number of random inputs, on a logarithmic axis"
        ),
        draw=_train_cost,
    ),
    GuideFigure(
        name="stochastic-escape-times",
        guide="stochastic-dynamics",
        alt=(
            "Mean escape time of a bistable device against the height of the barrier "
            "over the noise, from a linear system, a formula and simulations"
        ),
        draw=_escape_times,
    ),
    GuideFigure(
        name="pde-goal-refinement",
        guide="approximation-and-pde",
        alt=(
            "Error of the heat flow through an L-shaped wall against the number of "
            "unknowns, for uniform meshes and for meshes refined for the heat flow, "
            "with the error estimate"
        ),
        draw=_goal_refinement,
    ),
    GuideFigure(
        name="certified-boxes",
        guide="certified-propagation",
        alt=(
            "Boxes of two standard normal variables around a curved limit of "
            "failure, with the plane of the first-order method"
        ),
        draw=_boxes,
    ),
]
