"""Figures of the guides on groups and operators (ADR-0637 and later).

- ``lie-groups``: the rate of a turn between measured attitudes, from turns with a
  constant velocity and from the smooth curve.
- ``uncertainty-on-groups``: positions of a vehicle after 100 uncertain steps, with the
  ellipse of their covariance and the region of the normal law on the poses; the
  heading of a vehicle that maps landmarks, as claimed by two filters and as it is.
- ``nonlinear-control-structure``: states that random inputs reach, for a system in
  which one bracket pushes in one direction and for one in which it does not; the path
  of a car that moves sideways.
- ``matrix-functions``: the norm of ``exp(t A)`` for two matrices with the same
  eigenvalues, with the upper bound for all times.
- ``koopman-and-transfer-operators``: the residuals of all eigenvalues of a matrix from
  data, for a system whose eigenvalues are known; the radius of the tube around a
  prediction for four lifted models of a swinging arm.
- ``large-linear-systems``: errors of small models of a plate against their number of
  states, for balanced states and for sine waves.
- ``integral-equations``: when a drifting sensor first leaves its limits, for a fixed
  limit and for one that tightens, with simulated sensors.
- ``fields-with-noise``: a boom with noise and with a force that does not change.
- ``conserved-quantities``: an orbit after 40 revolutions of a simulation that keeps the
  energy.
- ``safe-sets``: a docking in the plane of range and speed, with the line that no
  solution crosses.
- ``effective-properties``: conductivity across fibres against their share, between
  calculated bounds, simple bounds and by Maxwell's rule.
- ``memory-and-fractional-derivatives``: how much vibration rubber mounts let through,
  against a damper with the same loss at the resonance.
- ``shape-of-sets``: the three regions of speed ratio and damping in which a machine
  with an absorber moves too much, as cells that prove them.

References:
    [REF-UNCERTIS-REPORTING], [REF-MATPLOTLIB].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from fractions import Fraction
from operator import mul
from typing import Any

from matplotlib import ticker

from uncertis.dynamics import BarrierCertificate, find_barrier
from uncertis.dynamics.control import ControlAffineSystem, steer
from uncertis.dynamics.geometric import HamiltonianSystem, integrate_symplectic
from uncertis.dynamics.operators import koopman_operator, lifted_predictor
from uncertis.dynamics.reachability import Verdict, safe_region
from uncertis.dynamics.reduction import (
    LinearSystem,
    balanced_truncation,
    memory_states,
    project,
    with_memory,
)
from uncertis.dynamics.stochastic import FieldNoise, StochasticField
from uncertis.inverse.filtering import GroupModel, GroupSensor, group_kalman_filter
from uncertis.numerics import admath
from uncertis.numerics.lie import (
    SE2,
    SO3,
    DirectProduct,
    GroupElement,
    PlanarMotions,
    Translations,
    interpolating_spline,
)
from uncertis.numerics.linalg import (
    Matrix,
    add,
    inverse_spd,
    matmul,
    quadratic_form,
    sparse_poisson_2d,
    symmetric_eigen,
    transpose,
)
from uncertis.numerics.pde import effective_property
from uncertis.numerics.spectral import transient_growth
from uncertis.stats.directional import GroupNormal
from uncertis.stats.distributions import LogNormal, Normal
from uncertis.stats.processes import BrownianMotion, first_passage
from uncertis.uq.propagation import certify_regions
from uncertis.visualization import theme

from . import GuideFigure
from .applied_mathematics import SIZE, _log_axis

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
    jump = max(abs(b - a) for a, b in zip(steps_y[1:-1:2], steps_y[2::2], strict=True))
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


# -- Uncertain poses --------------------------------------------------------------


def _bent_cloud() -> tuple[Any, dict[str, str]]:
    """Draw positions after 100 uncertain steps and two regions of 90 percent.

    References:
        [EQ-DIR-NORMAL-001], [EQ-DIR-NORMAL-002].

    """
    spread = ((0.03**2, 0.0, 0.0), (0.0, 0.12**2, 0.0), (0.0, 0.0, 0.12**2))
    step = GroupNormal(SE2.exp((0.0, 1.0, 0.0)), spread)
    law = step
    for _ in range(99):
        law = law.product(step)
    rng = random.Random(11)
    ends = []
    for _ in range(1200):
        pose = SE2.identity()
        for _ in range(100):
            errors = (rng.gauss(0.0, s) for s in (0.03, 0.12, 0.12))
            pose = pose @ step.mean.plus(tuple(errors))
        ends.append(tuple(pose.act((0.0, 0.0))))
    # The density of the position is the integral of that of the pose over the heading.
    xs = [60.0 + 45.0 * i / 90 for i in range(91)]
    ys = [-66.0 + 132.0 * j / 88 for j in range(89)]
    turns = [-1.4 + 2.8 * k / 40 for k in range(41)]
    inverse = inverse_spd(law.covariance)
    back = law.mean.inverse()
    table = []
    for y in ys:
        row = []
        for x in xs:
            total = 0.0
            for turn in turns:
                pose = GroupElement(SE2, (math.cos(turn), math.sin(turn), x, y))
                v = (back @ pose).log()
                size = quadratic_form(inverse, tuple(v))
                if size < 40.0:
                    volume = SE2.jacobian_determinant(v)
                    total += math.exp(-0.5 * size) / volume
            row.append(total)
        table.append(row)
    ranked = sorted((v for row in table for v in row), reverse=True)
    whole, part, level = math.fsum(ranked), 0.0, 0.0
    for value in ranked:
        part += value
        if part >= 0.9 * whole:
            level = value
            break

    def inside(p: tuple[float, ...]) -> bool:
        """Return whether a position is in the region of the law on the poses.

        References:
            [EQ-DIR-NORMAL-001].

        """
        i = min(max(round((p[0] - xs[0]) / (xs[1] - xs[0])), 0), len(xs) - 1)
        j = min(max(round((p[1] - ys[0]) / (ys[1] - ys[0])), 0), len(ys) - 1)
        return table[j][i] >= level

    n = len(ends)
    mean = [math.fsum(p[k] for p in ends) / n for k in range(2)]
    moment = tuple(
        tuple(
            math.fsum((p[a] - mean[a]) * (p[b] - mean[b]) for p in ends) / n
            for b in range(2)
        )
        for a in range(2)
    )
    tight = inverse_spd(moment)
    size = -2.0 * math.log(0.1)
    major, minor = math.sqrt(moment[1][1] * size), math.sqrt(moment[0][0] * size)
    ellipse = [
        (mean[0] + minor * math.cos(a), mean[1] + major * math.sin(a))
        for a in (2.0 * math.pi * k / 200 for k in range(201))
    ]
    in_ellipse = sum(
        1
        for p in ends
        if quadratic_form(tight, (p[0] - mean[0], p[1] - mean[1])) <= size
    )
    facts = {
        "bent": f"{100.0 * sum(map(inside, ends)) / n:.0f}",
        "ellipse": f"{100.0 * in_ellipse / n:.0f}",
    }
    axes = theme.new_axes(figsize=SIZE)
    calm, colour = theme.role_colour("context"), theme.role_colour("model")
    mark = theme.role_colour("observed")
    axes.set_xlim(74.0, 112.0)
    axes.set_ylim(-60.0, 60.0)
    theme.points(axes, *zip(*ends, strict=True), color=calm, size=9.0, alpha=0.55)
    axes.contour(xs, ys, table, levels=[level], colors=[colour], linewidths=2.2)
    theme.line(axes, *map(list, zip(*ellipse, strict=True)), color=mark)
    theme.direct_labels(
        axes,
        [
            (102.5, -26.0, "ellipse of\nmean and\ncovariance", mark),
            (76.0, 20.0, "normal law\non the poses", colour),
        ],
    )
    axes.xaxis.set_major_locator(ticker.FixedLocator([80, 90, 100, 110]))
    theme.axis_labels(axes, "Distance ahead, metres", "Distance to the side, metres")
    theme.title_block(
        axes,
        "Uncertain headings bend the cloud of positions; a law on the poses bends too",
        "End of 100 steps of one metre with errors of 1.7° and 12 cm in each · regions "
        "of 90 percent",
    )
    return axes.figure, facts


_MARKS = ((3.0, 6.0), (-3.0, 6.0), (-3.0, 0.0), (3.0, 0.0))
_START_ERRORS = (math.radians(5.0), 0.3, 0.3)
_STEP_ERRORS = (math.radians(1.0), 0.03, 0.03)
_CAMERA_ERROR = 0.1


def _diagonal(values: Sequence[float]) -> Matrix:
    """Return a diagonal matrix.

    References:
        [EQ-FILT-GROUP-001].

    """
    return tuple(
        tuple(v if i == j else 0.0 for j in range(len(values)))
        for i, v in enumerate(values)
    )


def _camera(x: GroupElement) -> list[Any]:
    """Return the positions of the landmarks as seen from the vehicle.

    References:
        [EQ-FILT-GROUP-002].

    """
    c, s, east, north, *rest = x.data
    seen: list[Any] = []
    for k in range(len(_MARKS)):
        a, b = rest[2 * k] - east, rest[2 * k + 1] - north
        seen += [c * a + s * b, c * b - s * a]
    return seen


def _mapping_models() -> tuple[GroupModel, GroupModel]:
    """Return the vehicle with its landmarks on the group and in usual coordinates.

    References:
        [EQ-FILT-GROUP-001], [EQ-FILT-GROUP-002].

    """
    count = len(_MARKS)
    group = PlanarMotions(1 + count)
    plain = DirectProduct(SE2, Translations(2 * count))
    start = (1.0, 0.0, 0.0, 0.0, *(c for mark in _MARKS for c in mark))
    own = _diagonal((0.0, 0.0, 0.0, *(_CAMERA_ERROR**2,) * (2 * count)))
    process = _diagonal((*(v * v for v in _STEP_ERRORS), *(0.0,) * (2 * count)))
    noise = _diagonal((_CAMERA_ERROR**2,) * (2 * count))
    models = []
    for space, frame in ((group, "base"), (plain, "body")):
        # A common error of the start moves the vehicle and all landmarks.
        rows = [[1.0, 0.0, 0.0]]
        for k, (a, b) in enumerate(((0.0, 0.0), *_MARKS)):
            turn = (-b, a) if frame == "body" and k else (0.0, 0.0)
            rows += [[turn[0], 1.0, 0.0], [turn[1], 0.0, 1.0]]
        common = tuple(map(tuple, rows))
        spread = _diagonal([v * v for v in _START_ERRORS])
        covariance = add(matmul(matmul(common, spread), transpose(common)), own)
        mean = GroupElement(space, start)
        law = GroupNormal(mean, covariance)
        if frame == "base":
            back = mean.inverse().adjoint()
            law = GroupNormal(mean, matmul(matmul(back, covariance), transpose(back)))
        sensor = GroupSensor(_camera, noise, frame)
        models.append(GroupModel(law, _drive, process, {"camera": sensor}))
    return models[0], models[1]


def _drive(state: GroupElement, step: GroupElement) -> GroupElement:
    """Return the state after a step of the vehicle.

    References:
        [EQ-FILT-GROUP-001].

    """
    return state @ GroupElement(state.group, step.data)


def _invented_heading() -> tuple[Any, dict[str, str]]:
    """Draw the uncertainty of the heading that two filters claim, and the real error.

    References:
        [EQ-FILT-GROUP-002].

    """
    right, usual = _mapping_models()
    steps, runs = 60, 60
    size = right.group.dimension
    move = GroupElement(
        right.group,
        (*SE2.exp((math.radians(12.0), 0.6, 0.0)).data, *(0.0,) * (size - 3)),
    )
    claimed = {"right": [0.0] * (steps + 1), "usual": [0.0] * (steps + 1)}
    errors = {"right": [0.0] * (steps + 1), "usual": [0.0] * (steps + 1)}
    for seed in range(runs):
        rng = random.Random(seed)
        truth = [right.initial.sample(1, seed)[0]]
        seen = []
        for _ in range(steps):
            slip = (*(rng.gauss(0.0, s) for s in _STEP_ERRORS), *(0.0,) * (size - 3))
            truth.append((truth[-1] @ move).plus(slip))
            seen.append(
                {
                    "camera": tuple(
                        v + rng.gauss(0.0, _CAMERA_ERROR) for v in _camera(truth[-1])
                    )
                }
            )
        for name, model in (("right", right), ("usual", usual)):
            found = group_kalman_filter(model, seen, [move] * steps, iterations=1)
            laws = found.filtered
            for k, (law, x) in enumerate(zip(laws, truth, strict=True)):
                claimed[name][k] += law.covariance[0][0] / runs
                gap = SE2.element(law.mean.data[:4]).between(SE2.element(x.data[:4]))
                errors[name][k] += gap.log()[0] ** 2 / runs
    curves = {
        (kind, name): [math.degrees(math.sqrt(v)) for v in values]
        for kind, group in (("claimed", claimed), ("real", errors))
        for name, values in group.items()
    }
    facts = {
        "right": f"{curves['claimed', 'right'][-1]:.1f}",
        "usual": f"{curves['claimed', 'usual'][-1]:.1f}",
        "real": f"{curves['real', 'usual'][-1]:.1f}",
    }
    axes = theme.new_axes(figsize=SIZE)
    grid = list(range(steps + 1))
    calm, colour = theme.role_colour("context"), theme.role_colour("model")
    mark = theme.role_colour("observed")
    axes.set_xlim(0.0, 78.0)
    axes.set_ylim(0.0, 8.0)
    theme.line(axes, grid, curves["real", "usual"], color=calm, width=3.0)
    theme.line(axes, grid, curves["claimed", "usual"], color=mark)
    theme.line(axes, grid, curves["claimed", "right"], color=colour)
    theme.direct_labels(
        axes,
        [
            (
                61.0,
                curves["real", "usual"][-1] + 0.7,
                "real error of\nthe usual filter",
                calm,
            ),
            (
                61.0,
                curves["claimed", "right"][-1] - 0.5,
                "claimed by the\nfilter on the group",
                colour,
            ),
            (
                61.0,
                curves["claimed", "usual"][-1],
                "claimed by\nthe usual filter",
                mark,
            ),
        ],
    )
    axes.xaxis.set_major_locator(ticker.FixedLocator([0, 20, 40, 60]))
    axes.yaxis.set_major_locator(ticker.FixedLocator([0, 2, 4, 6, 8]))
    theme.axis_labels(axes, "Step", "Standard deviation of the heading, degrees")
    theme.title_block(
        axes,
        "The usual filter believes that it learns the heading; nothing measures it",
        f"Vehicle on a circle among four unknown landmarks · {runs} simulated runs",
    )
    return axes.figure, facts


# -- Structure of control systems ---------------------------------------------------


def _one_sided() -> tuple[Any, dict[str, str]]:
    """Draw states that random inputs reach in one second for two systems.

    References:
        [EQ-CTRL-LIE-002].

    """
    rng = random.Random(3)
    count, pieces = 500, 6
    found: dict[int, list[tuple[float, float]]] = {2: [], 3: []}
    for power, ends in found.items():
        for _ in range(count):
            x = y = 0.0
            for _ in range(pieces):
                u = rng.uniform(-1.0, 1.0)
                h = 1.0 / pieces
                # The exact integral of (x + u t)^power.
                if abs(u) > 1e-9:
                    end = x + u * h
                    y += (end ** (power + 1) - x ** (power + 1)) / (u * (power + 1))
                else:
                    y += x**power * h
                x += u * h
            ends.append((x, y))
    below = min(y for _, y in found[2])
    facts = {"share": f"{100.0 * sum(y < 0.0 for _, y in found[3]) / count:.0f}"}
    if below < -1e-15:
        raise AssertionError("a square pushed downwards")
    axes = theme.new_axes(figsize=SIZE)
    first, second = theme.role_colour("model"), theme.role_colour("observed")
    axes.set_xlim(-0.8, 0.8)
    axes.set_ylim(-0.09, 0.2)
    theme.points(axes, *zip(*found[2], strict=True), color=first, size=16.0, alpha=0.7)
    theme.points(axes, *zip(*found[3], strict=True), color=second, size=16.0, alpha=0.7)
    theme.direct_labels(
        axes,
        [
            (-0.25, 0.105, "y' = x²", first),
            (0.32, -0.045, "y' = x³", second),
        ],
    )
    axes.xaxis.set_major_locator(ticker.FixedLocator([-0.5, 0.0, 0.5]))
    axes.yaxis.set_major_locator(ticker.FixedLocator([-0.05, 0.0, 0.05, 0.1, 0.15]))
    theme.axis_labels(axes, "x after one second", "y after one second")
    theme.title_block(
        axes,
        "A square pushes upwards for every input, a cube pushes both ways",
        f"x' = u with |u| ≤ 1, start at the origin · {count} random inputs for each "
        "system",
    )
    return axes.figure, facts


# -- Functions of matrices ---------------------------------------------------------


def _same_eigenvalues() -> tuple[Any, dict[str, str]]:
    """Draw the norm of ``exp(t A)`` for a chain of states and for single states.

    References:
        [EQ-SPEC-PSEUDO-004].

    """
    count, gain = 8, 1.8
    chain = [
        [-1.0 if i == j else gain if j == i + 1 else 0.0 for j in range(count)]
        for i in range(count)
    ]
    found = transient_growth(chain)
    times = [0.1 * k for k in range(221)]
    values = []
    for t in times:
        # The exponential of a chain is known; its norm comes from the largest
        # eigenvalue of a symmetric matrix.
        row = [math.exp(-t) * (gain * t) ** k / math.factorial(k) for k in range(count)]
        full = [
            [row[j - i] if j >= i else 0.0 for j in range(count)] for i in range(count)
        ]
        square = matmul(transpose(tuple(map(tuple, full))), tuple(map(tuple, full)))
        values.append(math.sqrt(max(symmetric_eigen(square)[0])))
    peak = found.lower
    facts = {
        "peak": f"{peak:.1f}",
        "time": f"{float(found.point.real):.1f}",
        "gap": f"{100.0 * (found.upper / found.lower - 1.0):.1f}",
    }
    axes = theme.new_axes(figsize=SIZE)
    colour, calm = theme.role_colour("model"), theme.role_colour("context")
    axes.set_xlim(0.0, 22.0)
    axes.set_ylim(0.0, 15.0)
    theme.line(axes, times, [math.exp(-t) for t in times], color=calm, width=2.6)
    theme.line(axes, times, values, color=colour)
    theme.reference_line(axes, y=found.upper, color=theme.role_colour("observed"))
    theme.direct_labels(
        axes,
        [
            (10.0, 7.7, "chain of eight states", colour),
            (1.7, 1.0, "states without coupling", calm),
            (12.0, 13.7, "upper bound for all times", theme.role_colour("observed")),
        ],
    )
    axes.xaxis.set_major_locator(ticker.FixedLocator([0, 5, 10, 15, 20]))
    axes.yaxis.set_major_locator(ticker.FixedLocator([0, 5, 10]))
    theme.axis_labels(axes, "Time", "Largest growth of a state")
    theme.title_block(
        axes,
        f"Same eigenvalues, but one system grows {facts['peak']}-fold before it decays",
        "Norm of exp(t A) for two matrices whose eigenvalues are all equal to -1",
    )
    return axes.figure, facts


# -- Operators of dynamics ------------------------------------------------------------


def _false_eigenvalues() -> tuple[Any, dict[str, str]]:
    """Draw residuals of the eigenvalues of a matrix from data.

    References:
        [EQ-OPER-RES-001].

    """
    draw = random.Random(1)
    states = [(draw.uniform(-1.0, 1.0), draw.uniform(-1.0, 1.0)) for _ in range(600)]
    centers = [
        (-0.6, -0.5),
        (0.6, -0.5),
        (0.0, 0.0),
        (-0.6, 0.5),
        (0.6, 0.5),
        (0.1, -0.8),
    ]
    powers = [(i, j) for i in range(5) for j in range(3) if i + 2 * j <= 4]
    exact = sorted(0.9**i * 0.5**j for i, j in powers)
    operator = koopman_operator(
        lambda s: (
            [s[0] ** i * s[1] ** j for i, j in powers]
            + [math.exp(-6.0 * ((s[0] - a) ** 2 + (s[1] - b) ** 2)) for a, b in centers]
        ),
        states,
        lambda s: (0.9 * s[0], 0.5 * s[1] + 0.3 * s[0] ** 2),
    )
    own, foreign = [], []
    for mode in operator.modes():
        near = min(abs(mode.value - v) for v in exact)
        (own if near < 1e-9 else foreign).append((mode.value.real, mode.residual))
    facts = {
        "own": str(len(own)),
        "all": str(len(own) + len(foreign)),
        "least": f"{min(r for _, r in foreign):.3f}",
        "largest": f"{max(r for _, r in foreign):.2f}",
    }
    axes = theme.new_axes(figsize=SIZE)
    good, bad = theme.role_colour("model"), theme.role_colour("observed")
    axes.set_yscale("log")
    axes.set_xlim(-0.15, 1.08)
    axes.set_ylim(1e-17, 3.0)
    axes.grid(False)
    for value in exact:
        axes.axvline(
            value,
            color=theme.role_colour("context"),
            linewidth=0.8,
            alpha=0.35,
            zorder=0,
        )
    for part, colour in ((own, good), (foreign, bad)):
        theme.points(
            axes, [x for x, _ in part], [r for _, r in part], color=colour, size=70.0
        )
    theme.direct_labels(
        axes,
        [
            (-0.14, 6e-16, "belong to the system", good),
            (-0.14, 2e-3, "belong only to the matrix", bad),
        ],
    )
    _log_axis(axes.yaxis, -15, 0, 5)
    axes.xaxis.set_major_locator(ticker.FixedLocator([0.0, 0.25, 0.5, 0.75, 1.0]))
    theme.axis_labels(axes, "Eigenvalue of the matrix (real part)", "Residual")
    theme.title_block(
        axes,
        f"{facts['own']} of {facts['all']} eigenvalues belong to the system, and the "
        "residual shows which",
        "Matrix from 600 pairs of states; grey lines mark the known eigenvalues",
    )
    return axes.figure, facts


def _plate(m: int) -> LinearSystem:
    """Return the plate of the guide: a heater, and a sensor in another corner.

    References:
        [REF-UNCERTIS-REPORTING].

    """
    h = 1.0 / (m + 1)

    def patch(left: float, right: float) -> list[float]:
        """Return one for the nodes in a square on the diagonal, zero elsewhere.

        References:
            [REF-UNCERTIS-REPORTING].

        """
        inside = [float(left <= (i + 1) * h <= right) for i in range(m)]
        return [a * b for a in inside for b in inside]

    spot = patch(0.6, 0.9)
    return LinearSystem(
        sparse_poisson_2d(m).scale(-0.0432 / h**2),
        [[v] for v in patch(0.1, 0.3)],
        [[v / math.fsum(spot) for v in spot]],
    )


def _few_states() -> tuple[Any, dict[str, str]]:
    """Draw errors of small models of a plate with 900 temperatures.

    References:
        [EQ-REDUCE-BT-001], [EQ-REDUCE-PROJ-001], [REF-UNCERTIS-REPORTING].

    """
    m = 30
    system = _plate(m)
    grid = [0.0, *(10.0 ** (0.25 * k) for k in range(-4, 13))]
    exact = [system.transfer(1j * w)[0][0] for w in grid]

    def measured(model: LinearSystem) -> float:
        """Return the largest error at some frequencies.

        References:
            [REF-UNCERTIS-REPORTING].

        """
        return max(
            abs(model.transfer(1j * w)[0][0] - g)
            for w, g in zip(grid, exact, strict=True)
        )

    balanced, waves = [], []
    for order in range(1, 7):
        found = balanced_truncation(system, order=order)
        balanced.append((order, found.error, measured(found.model)))
    for reach in (2, 8, 13, 25, 50, 80):
        space = [
            [
                math.sin(math.pi * k * i / (m + 1))
                * math.sin(math.pi * n * j / (m + 1))
                for i in range(1, m + 1)
                for j in range(1, m + 1)
            ]
            for k in range(1, 9)
            for n in range(1, 9)
            if k * k + n * n <= reach
        ]
        part = project(system, space)
        assert part.gain_error is not None
        waves.append((part.model.size, part.gain_error, measured(part.model)))
    facts = {
        "nodes": str(m * m),
        "balanced": f"{balanced[4][1] * 1e7:.0f}",
        "waves": f"{waves[-1][1] * 1e4:.0f}",
        "count": str(waves[-1][0]),
    }
    axes = theme.new_axes(figsize=SIZE)
    good, bad = theme.role_colour("model"), theme.role_colour("observed")
    axes.set_yscale("log")
    axes.set_xscale("log")
    axes.set_xlim(0.8, 100.0)
    axes.set_ylim(3e-9, 1.0)
    for part_, colour in ((balanced, good), (waves, bad)):
        axes.plot(
            [k for k, _, _ in part_],
            [e for _, e, _ in part_],
            color=colour,
            linewidth=2.0,
        )
        theme.points(
            axes,
            [k for k, _, _ in part_],
            [e for _, _, e in part_],
            color=colour,
            size=55.0,
        )
    theme.direct_labels(
        axes, [(1.0, 1e-7, "balanced states", good), (12.0, 2e-2, "sine waves", bad)]
    )
    _log_axis(axes.yaxis, -8, 0, 2)
    axes.xaxis.set_major_locator(ticker.FixedLocator([1, 2, 5, 10, 20, 50]))
    axes.xaxis.set_major_formatter(ticker.FormatStrFormatter("%d"))
    axes.xaxis.set_minor_locator(ticker.NullLocator())
    theme.axis_labels(axes, "Number of states", "Error of the transfer function")
    theme.title_block(
        axes,
        "Five balanced states do more than 54 sine waves",
        f"Plate with {facts['nodes']} temperatures. Lines: bound for every frequency; "
        "points: largest error at 18 frequencies",
    )
    return axes.figure, facts


# -- Integral equations ----------------------------------------------------------


def _passages(
    limit: Callable[[float], float], paths: int, end: float, seed: int
) -> list[float]:
    """Return when simulated sensors first reach a limit.

    Between two times a path may reach the limit and return. The probability of this is
    known for a limit that is a line on the step.

    References:
        [EQ-PROC-PASSAGE-001], [REF-UNCERTIS-REPORTING].

    """
    rng = random.Random(seed)
    count, sigma = 200, 0.3
    step = end / count
    levels = [limit(k * step) for k in range(count + 1)]
    found = []
    for _ in range(paths):
        x = 0.0
        for k in range(count):
            fresh = x + rng.gauss(0.0, sigma * math.sqrt(step))
            before, after = levels[k] - x, levels[k + 1] - fresh
            if after <= 0.0 or rng.random() < math.exp(
                -2.0 * before * after / (sigma * sigma * step)
            ):
                found.append((k + 0.5) * step)
                break
            x = fresh
    return found


def _limit_that_tightens() -> tuple[Any, dict[str, str]]:
    """Draw the density of the time at which a drifting sensor leaves its limits.

    References:
        [EQ-PROC-PASSAGE-001], [REF-UNCERTIS-REPORTING].

    """
    end, paths = 10.0, 20_000
    drift = BrownianMotion(0.0, 0.3)

    def falling(t: Any) -> Any:
        """Return the limit that tightens from 1 to 0.5.

        References:
            [REF-UNCERTIS-REPORTING].

        """
        return 0.5 + 0.5 * admath.exp(-t / 3.0)

    cases: list[tuple[str, Any, str]] = [
        ("tighter limit", falling, theme.role_colour("observed")),
        ("fixed limit", lambda t: 1.0 + 0.0 * t, theme.role_colour("model")),
    ]
    axes = theme.new_axes(figsize=SIZE)
    facts = {"paths": f"{paths:,}"}
    grid = [0.02 * k for k in range(1, 501)]
    width = 0.5
    for seed, (name, limit, colour) in enumerate(cases):
        law = first_passage(drift, limit, 0.0, end)
        axes.plot(grid, [law.density(t) for t in grid], color=colour, linewidth=2.0)
        times = _passages(lambda t, f=limit: float(f(t)), paths, end, seed)
        bins = [0] * round(end / width)
        for t in times:
            bins[min(int(t / width), len(bins) - 1)] += 1
        theme.points(
            axes,
            [(k + 0.5) * width for k in range(len(bins))],
            [n / (paths * width) for n in bins],
            color=colour,
            size=30.0,
        )
        key = name.split()[0]
        facts[key] = f"{100.0 * law.cdf(5.0):.0f}"
        facts[key + "_end"] = f"{100.0 * law.cdf(end):.0f}"
    axes.set_xlim(0.0, end)
    axes.set_ylim(0.0, 0.11)
    theme.direct_labels(
        axes,
        [
            (4.6, 0.079, "limit tightens from 1 to 0.5", cases[0][2]),
            (5.0, 0.026, "limit stays at 1", cases[1][2]),
        ],
    )
    theme.axis_labels(axes, "Time in years", "Density per year")
    theme.title_block(
        axes,
        "A limit that tightens is reached much earlier",
        f"Drifting sensor. Lines: integral equation; points: {facts['paths']} "
        "simulated sensors in half-year bins",
    )
    return axes.figure, facts


# -- Safe sets -------------------------------------------------------------------


def _docking_barrier() -> BarrierCertificate:
    """Return the function of the guide that proves a soft docking.

    References:
        [EQ-DYN-BARRIER-001], [REF-UNCERTIS-REPORTING].

    """

    def docking(z: Sequence[Any]) -> tuple[Any, ...]:
        """Return the rates of range and speed.

        References:
            [REF-UNCERTIS-REPORTING].

        """
        r, v, w = z
        return (v, -Fraction(4, 10000) * r - Fraction(4, 100) * v + w)

    return find_barrier(
        docking,
        2,
        start=[lambda x: 100 - (x[0] - 100) ** 2 - 2500 * x[1] ** 2],
        unsafe=[lambda x: -x[0], lambda x: -x[1] - Fraction(1, 10)],
        region=[
            lambda z: 150**2 - z[0] ** 2 - 2500 * z[1] ** 2,
            lambda z: Fraction(1, 10**8) - z[2] ** 2,
        ],
        unknowns=1,
        contained=True,
    )


def _soft_docking() -> tuple[Any, dict[str, str]]:
    """Draw range and speed of a docking with the line that no solution crosses.

    References:
        [EQ-DYN-BARRIER-001], [REF-UNCERTIS-REPORTING].

    """
    barrier = _docking_barrier()
    # The largest contact speed on the line itself.
    low, high = -0.3, 0.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        if barrier([0.0, middle]) > 0.0:
            low = middle
        else:
            high = middle
    paths, runs = [], 12
    fastest = 0.0
    for k in range(runs):
        angle = 2.0 * math.pi * k / runs
        x = [100.0 + 10.0 * math.cos(angle), 0.2 * math.sin(angle)]
        push = 1e-4 if k % 2 else -1e-4
        path = [tuple(x)]
        for _ in range(600):
            fastest = min(fastest, x[1])
            rate = [x[1], -4e-4 * x[0] - 0.04 * x[1] + push]
            x = [v + 0.5 * r for v, r in zip(x, rate, strict=True)]
            path.append(tuple(x))
        paths.append(path)
    axes = theme.new_axes(figsize=SIZE)
    good, bad = theme.role_colour("observed"), theme.role_colour("model")
    for path in paths:
        axes.plot(
            [r for r, _ in path],
            [v for _, v in path],
            color=good,
            linewidth=1.0,
            alpha=0.8,
        )
    turns = [2.0 * math.pi * k / 100 for k in range(101)]
    axes.fill(
        [100.0 + 10.0 * math.cos(t) for t in turns],
        [0.2 * math.sin(t) for t in turns],
        color=good,
        alpha=0.25,
        linewidth=0.0,
    )
    axes.fill([-20.0, 0.0, 0.0, -20.0], [-1.6, -1.6, -0.1, -0.1], color=bad, alpha=0.3)
    ranges = [-20.0 + 0.7 * k for k in range(201)]
    speeds = [-1.6 + 0.012 * k for k in range(201)]
    values = [[barrier([r, v]) for r in ranges] for v in speeds]
    axes.contour(ranges, speeds, values, levels=[0.0], colors=[bad], linewidths=2.0)
    axes.set_xlim(-20.0, 120.0)
    axes.set_ylim(-1.6, 0.6)
    theme.direct_labels(
        axes,
        [
            (84.0, 0.32, "start", good),
            (-17.0, -1.45, "too fast", bad),
            (22.0, -1.25, "no solution crosses this line", bad),
        ],
    )
    theme.axis_labels(axes, "Range in metres", "Speed in metres per second")
    theme.title_block(
        axes,
        "A line that proves a soft docking",
        f"Thin lines: {runs} solutions with the largest acceleration of either sign",
    )
    facts = {
        "runs": str(runs),
        "contact": f"{-1000.0 * high:.0f}",
        "fastest": f"{-fastest:.2f}",
    }
    return axes.figure, facts


def _pole(x: Any, torque: Any) -> tuple[Any, Any]:
    """Return the rates of a pole that stands on a hinge with a weak motor.

    References:
        [REF-UNCERTIS-REPORTING].

    """
    return x[1], admath.sin(x[0]) + torque


def _still_to_be_saved() -> tuple[Any, dict[str, str]]:
    """Draw from where a pole can be kept upright, and two motions.

    References:
        [EQ-REACH-KEEP-001], [REF-UNCERTIS-REPORTING].

    """
    inputs = [-0.6, 0.0, 0.6]
    region = safe_region(
        _pole,
        [(-1.0, 1.0), (-1.2, 1.2)],
        inputs,
        0.1,
        forces=[0.0, 0.05],
        cells=128,
    )
    rng = random.Random(7)
    paths, changed = [], 0
    for guarded in (False, True):
        state = [0.0, 0.0]
        path = [tuple(state)]
        for _ in range(600):
            torque, parts = rng.choice(inputs), 1
            if guarded:
                choices = region.allowed(state)
                if (torque, 0.1) not in [(c.value, c.duration) for c in choices]:
                    torque = choices[0].value
                    parts = round(choices[0].duration / 0.1)
                    changed += 1
            for _ in range(parts):
                gust = rng.uniform(-0.05, 0.05)
                for _ in range(20):
                    rate = math.sin(state[0]) + torque + gust
                    state = [state[0] + 0.005 * state[1], state[1] + 0.005 * rate]
                    path.append(tuple(state))
            if abs(state[0]) > 1.0 or abs(state[1]) > 1.2:
                break
        paths.append(path)
    axes = theme.new_axes(figsize=SIZE)
    good, bad = theme.role_colour("observed"), theme.role_colour("model")
    for verdict, colour, alpha in (
        (Verdict.SAFE, good, 0.25),
        (Verdict.UNSAFE, bad, 0.2),
        (Verdict.UNDECIDED, theme.role_colour("context"), 0.8),
    ):
        # Neighbours above each other are drawn as one bar.
        bars: list[list[float]] = []
        for (left, right), (low, high) in region.boxes(verdict):
            if bars and bars[-1][0] == left and abs(bars[-1][3] - low) < 1e-9:
                bars[-1][3] = high
            else:
                bars.append([left, right, low, high])
        axes.bar(
            [bar[0] for bar in bars],
            [bar[3] - bar[2] for bar in bars],
            width=[bar[1] - bar[0] for bar in bars],
            bottom=[bar[2] for bar in bars],
            align="edge",
            color=colour,
            alpha=alpha,
            linewidth=0.0,
        )
    lost, kept = paths
    axes.plot([a for a, _ in lost], [r for _, r in lost], color=bad, linewidth=1.8)
    axes.plot([a for a, _ in kept], [r for _, r in kept], color=good, linewidth=0.8)
    axes.set_xlim(-1.0, 1.0)
    axes.set_ylim(-1.2, 1.2)
    theme.direct_labels(
        axes,
        [
            (0.42, 0.95, "falls, whatever is done", bad),
            (-0.96, 0.95, "can be saved", good),
        ],
    )
    theme.axis_labels(axes, "Angle in radians", "Rate in radians per second")
    share = [100.0 * v / 4.8 for v in region.volume]
    theme.title_block(
        axes,
        "From where a falling pole can still be saved",
        "Lines: random commands, without and with a guard that changes unsafe ones",
    )
    facts = {
        "low": f"{share[0]:.0f}",
        "high": f"{share[1]:.0f}",
        "changed": str(changed),
        "seconds": f"{0.005 * (len(lost) - 1):.1f}",
    }
    return axes.figure, facts


# -- Fields with noise -----------------------------------------------------------


def _rough_and_smooth() -> tuple[Any, dict[str, str]]:
    """Draw outcomes for noise and for a constant random force of the same size.

    References:
        [EQ-SPDE-MODE-001], [REF-UNCERTIS-REPORTING].

    """
    count, length, runs = 700, 2.0, 3
    boom = StochasticField((length,), 0.7, FieldNoise(0.3))
    waves = [math.pi * (k + 1) / length for k in range(count)]
    middle = 0.5 * length
    wanted = boom.covariance((middle,), (middle,), modes=count).value
    # The size of the force that gives the same variance in the middle.
    raw = math.fsum((math.sin(w * middle) / w**2) ** 2 for w in waves)
    size = math.sqrt(wanted / raw)
    places = [length * k / 500 for k in range(501)]
    shapes = [[math.sin(w * x) for w in waves] for x in places]
    rng = random.Random(12)
    axes = theme.new_axes(figsize=SIZE)
    colours = {
        "noise": theme.role_colour("model"),
        "force": theme.role_colour("observed"),
    }
    for kind, colour in colours.items():
        for _ in range(runs):
            parts = [
                rng.gauss(
                    0.0, 0.3 / math.sqrt(1.4) / w if kind == "noise" else size / w**2
                )
                for w in waves
            ]
            line = [math.fsum(map(mul, row, parts)) for row in shapes]
            axes.plot(
                places,
                line,
                color=colour,
                linewidth=1.0 if kind == "noise" else 2.2,
                alpha=0.75 if kind == "noise" else 0.95,
            )
    near = 0.01 * length
    change = {
        "noise": 2.0
        * (wanted - boom.covariance((middle,), (middle + near,), modes=2000).value),
        "force": math.fsum(
            (size * (math.sin(w * middle) - math.sin(w * (middle + near))) / w**2) ** 2
            for w in waves
        ),
    }
    axes.set_xlim(0.0, length)
    axes.set_ylim(-0.4, 0.27)
    theme.direct_labels(
        axes,
        [
            (0.06, 0.225, "noise that acts anew at every moment", colours["noise"]),
            (0.06, 0.19, "unknown force that stays constant", colours["force"]),
        ],
    )
    theme.axis_labels(axes, "Position along the boom in metres", "Deviation in kelvins")
    theme.title_block(
        axes,
        "The same variance, two kinds of randomness",
        f"{runs} outcomes each after a long time, equal variance in the middle",
    )
    facts = {
        "runs": str(runs),
        "rough": f"{100.0 * math.sqrt(change['noise'] / wanted):.0f}",
        "smooth": f"{100.0 * math.sqrt(change['force'] / wanted):.0f}",
    }
    return axes.figure, facts


# -- Lifted models with inputs ---------------------------------------------------


def _sharp_tubes() -> tuple[Any, dict[str, str]]:
    """Draw the radius of proved tubes against time for four lifted models.

    References:
        [EQ-OPER-LIFT-002], [REF-UNCERTIS-REPORTING].

    """
    arm = ControlAffineSystem(
        2,
        (lambda x: [0 * x[0], 1 + 0 * x[0]],),
        drift=lambda x: [x[1], -1 * admath.sin(x[0]) - 0.3 * x[1]],
    )
    rng = random.Random(1)
    torques = [(rng.uniform(-0.3, 0.3),) for _ in range(60)]
    kinds = (
        (1, True, "linearization, 3 functions", "context"),
        (5, False, "21 functions without products", "model"),
        (3, True, "10 functions with products", "reference"),
        (5, True, "21 functions with products", "observed"),
    )
    axes = theme.new_axes(figsize=SIZE)
    ends = {}
    for degree, products, _, role in kinds:
        model = lifted_predictor(arm, [(-1, 1), (-1, 1)], degree, products=products)
        tube = model.tube((0.4, 0.0), torques, 0.05)
        assert tube.valid == len(torques)
        axes.plot(
            tube.times[1:],
            [r[0] for r in tube.radii[1:]],
            color=theme.role_colour(role),
        )
        ends[degree, products] = tube.radii[-1][0]
    axes.set_yscale("log")
    axes.set_xlim(0.0, 3.0)
    axes.set_ylim(1e-7, 1.0)
    places = ((0.3, 0.05), (1.55, 0.33), (1.17, 1.35e-3), (1.35, 1.1e-5))
    theme.direct_labels(
        axes,
        [
            (x, y, label, theme.role_colour(role))
            for (x, y), (_, _, label, role) in zip(places, kinds, strict=True)
        ],
    )
    theme.axis_labels(axes, "Time in seconds", "Proved radius in radians")
    theme.title_block(
        axes,
        "Products of input and functions make the proof sharp",
        f"Angle of a swinging arm under {len(torques)} random torques",
    )
    facts = {
        "torques": str(len(torques)),
        "linear": f"{ends[1, True]:.2f}",
        "without": f"{ends[5, False]:.2f}",
        "with": f"{ends[5, True]:.3f}",
    }
    return axes.figure, facts


# -- What a system keeps ---------------------------------------------------------


def _turned_orbit() -> tuple[Any, dict[str, str]]:
    """Draw a true orbit and a late revolution of a simulation that keeps the energy.

    References:
        [EQ-SYM-CON-001], [REF-UNCERTIS-REPORTING].

    """
    revolutions, steps = 40, 100
    system = HamiltonianSystem(
        lambda q, p: (
            (p[0] ** 2 + p[1] ** 2) / 2 - 1 / admath.sqrt(q[0] ** 2 + q[1] ** 2)
        ),
        2,
    )
    path = integrate_symplectic(
        system,
        (0.5, 0.0),
        (0.0, math.sqrt(3.0)),
        step=math.tau / steps,
        count=revolutions * steps,
        method="verlet",
    )
    last = path.coordinates[-steps - 4 :]

    def axis(place: int) -> float:
        (x, y), (u, v) = path.coordinates[place], path.momenta[place]
        turn, r = x * v - y * u, math.hypot(x, y)
        return math.atan2(-u * turn - y / r, v * turn - x / r)

    angles = [math.tau * k / 300 for k in range(301)]
    true = [(math.cos(t) - 0.5, math.sqrt(0.75) * math.sin(t)) for t in angles]
    axes = theme.new_axes(figsize=SIZE)
    good, bad = theme.role_colour("observed"), theme.role_colour("model")
    for line, colour in ((true, good), (last, bad)):
        axes.plot([x for x, _ in line], [y for _, y in line], color=colour)
    axes.plot([0.0], [0.0], marker="o", color=theme.role_colour("reference"))
    axes.set_aspect("equal")
    axes.set_xlim(-2.4, 2.4)
    axes.set_ylim(-1.1, 1.35)
    theme.direct_labels(
        axes,
        [
            (-2.25, -0.72, "true orbit", good),
            (0.62, 0.62, "simulation, revolution 40", bad),
            (-0.52, -0.14, "center", theme.role_colour("reference")),
        ],
    )
    theme.axis_labels(axes, "Position x", "Position y")
    theme.title_block(
        axes,
        "The energy is right, the orbit is not",
        f"{steps} steps for each revolution with a method that keeps the energy",
    )
    turned = math.degrees(axis(-1) - axis(0))
    facts = {
        "revolution": str(revolutions),
        "steps": str(steps),
        "energy": f"{100.0 * abs(path.energies[-1] / path.energies[0] - 1.0):.1f}",
        "turned": f"{abs(turned):.0f}",
    }
    return axes.figure, facts


def _three_regions() -> tuple[Any, dict[str, str]]:
    """Draw the cells of three separate regions of an event.

    References:
        [EQ-CERT-REGION-001], [REF-UNCERTIS-REPORTING].

    """
    tuned = 1.0 / 1.05

    def margin(x: Sequence[Any]) -> Any:
        """Return the margin of the machine with an absorber."""
        speed, damping = x
        s, c = speed**2, (2.0 * damping * speed) ** 2
        above = c + (s - tuned**2) ** 2
        below = c * (s * 1.05 - 1.0) ** 2
        below = below + (0.05 * tuned**2 * s - (s - 1.0) * (s - tuned**2)) ** 2
        return 81.0 * below - above

    laws = [Normal(1.0, 0.05), LogNormal(math.log(0.1), 0.4)]
    found = certify_regions(margin, laws, outside=1e-6, gap=0.05)
    axes = theme.new_axes(figsize=SIZE)
    colours = [theme.role_colour(r) for r in ("model", "observed", "reference")]
    for region, colour in zip(found.regions, colours, strict=True):
        for (sides, tops), inside in region.cells:
            low, high = max(tops[0], 0.02), min(tops[1], 0.6)
            if high <= low:
                continue
            axes.fill(
                [sides[0], sides[1], sides[1], sides[0]],
                [low, low, high, high],
                color=colour,
                alpha=0.75 if inside else 0.25,
                linewidth=0.0,
            )
    rng = random.Random(2)
    count = 300
    axes.plot(
        [rng.gauss(1.0, 0.05) for _ in range(count)],
        [0.1 * math.exp(rng.gauss(0.0, 0.4)) for _ in range(count)],
        linestyle="none",
        marker=".",
        markersize=3.0,
        color=theme.role_colour("context"),
        alpha=0.7,
    )
    axes.set_yscale("log")
    axes.set_xlim(0.8, 1.2)
    axes.set_ylim(0.02, 0.6)
    axes.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5])
    axes.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes.yaxis.set_minor_formatter(ticker.NullFormatter())
    texts = [f"{100.0 * r.lower:.1f} %" for r in found.regions]
    theme.direct_labels(
        axes,
        [
            (1.035, 0.36, f"locked absorber, {texts[0]}", colours[0]),
            (1.1, 0.064, f"upper resonance, {texts[1]}", colours[1]),
            (0.803, 0.064, "lower resonance, 0.04 %", colours[2]),
        ],
    )
    theme.axis_labels(axes, "Speed over resonance", "Damping of the absorber")
    theme.title_block(
        axes,
        "Three regions, and a proof that there is no fourth",
        f"Cells that prove them, and {count} machines at random",
    )
    facts = {
        "regions": str(len(found)),
        "machines": str(count),
        "first": f"{100.0 * found.regions[0].lower:.1f}",
        "second": f"{100.0 * found.regions[1].lower:.1f}",
        "third": f"{100.0 * found.regions[2].lower:.2f}",
    }
    return axes.figure, facts


def _mixing_rules() -> tuple[Any, dict[str, str]]:
    """Draw the conductivity across fibres and what mixing rules give for it.

    References:
        [EQ-PDE-PERIOD-001], [REF-UNCERTIS-REPORTING].

    """
    fibre, pixels = 20.0, 64
    factor = (fibre - 1.0) / (fibre + 1.0)
    centers = [(k + 0.5) / pixels - 0.5 for k in range(pixels)]
    rows = []
    for share in (0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.74):
        radius = math.sqrt(share / math.pi)
        picture = [
            [fibre if math.hypot(x, y) < radius else 1.0 for y in centers]
            for x in centers
        ]
        real = sum(v > 1.0 for row in picture for v in row) / pixels**2
        found = effective_property(picture)
        low, high = found.along([1.0, 0.0])
        rule = (1.0 + real * factor) / (1.0 - real * factor)
        rows.append((real, found.harmonic[0], found.mean[1], low, high, rule))
    axes = theme.new_axes(figsize=SIZE)
    shares = [100.0 * r[0] for r in rows]
    simple, model, reference = (
        theme.role_colour(r) for r in ("context", "model", "observed")
    )
    axes.fill_between(
        shares,
        [r[1] for r in rows],
        [r[2] for r in rows],
        color=simple,
        alpha=0.18,
        linewidth=0.0,
    )
    axes.fill_between(
        shares, [r[3] for r in rows], [r[4] for r in rows], color=model, linewidth=1.6
    )
    axes.plot(
        shares, [r[5] for r in rows], color=reference, linestyle="--", linewidth=1.8
    )
    axes.set_xlim(0.0, 75.0)
    axes.set_ylim(0.0, 12.0)
    theme.direct_labels(
        axes,
        [
            (41.0, 7.6, "between harmonic and arithmetic mean", simple),
            (47.0, 4.6, "calculated bounds", model),
            (60.0, 2.75, "Maxwell's rule", reference),
        ],
    )
    theme.axis_labels(axes, "Share of fibres in percent", "Conductivity over the resin")
    theme.title_block(
        axes,
        "Mixing rules leave a wide field, two calculations close it",
        "Heat across fibres that conduct 20 times as well as the resin",
    )
    third, last = (min(rows, key=lambda r: abs(r[0] - v)) for v in (0.3, 0.7))
    facts = {
        "contrast": f"{fibre:.0f}",
        "gap": f"{math.ceil(100.0 * max((r[4] - r[3]) / r[4] for r in rows)):d}",
        "small": f"{100.0 * (1.0 - third[5] / (0.5 * (third[3] + third[4]))):.0f}",
        "large": f"{100.0 * (1.0 - last[5] / (0.5 * (last[3] + last[4]))):.0f}",
    }
    return axes.figure, facts


def _rubber() -> tuple[Any, dict[str, str]]:
    """Draw what rubber mounts and a damper let through.

    References:
        [EQ-REDUCE-MEM-001], [EQ-REDUCE-MEM-002], [REF-UNCERTIS-REPORTING].

    """
    order, loss, turn = 0.3, 0.35, 2.0 * math.pi * 20.0
    k = turn**2
    c = loss * k / turn**order
    base = LinearSystem([[0.0, 1.0], [-k, 0.0]], [[0.0], [-1.0]], [[1.0, 0.0]])
    memory = memory_states(1.0 - order, (1.0, 1e5), 1e-4)
    full = with_memory(base, memory, [[0.0], [-c]], [[0.0, 1.0]])
    rubber = LinearSystem(full.state, full.inputs, [full.state[1]])
    # The damper and the spring that give the same force at the resonance.
    stiff = k + c * turn**order * math.cos(0.5 * math.pi * order)
    drag = c * turn ** (order - 1.0) * math.sin(0.5 * math.pi * order)
    plain = [[0.0, 1.0], [-stiff, -drag]]
    damper = LinearSystem(plain, [[0.0], [-1.0]], [plain[1]])
    places = [5.0 * 10.0 ** (0.005 * j) for j in range(522)]
    curves = [
        [abs(system.transfer(2j * math.pi * f)[0][0]) for f in places]
        for system in (rubber, damper)
    ]
    axes = theme.new_axes(figsize=SIZE)
    colours = [theme.role_colour(r) for r in ("model", "observed")]
    for curve, colour, style in zip(curves, colours, ("-", "--"), strict=True):
        axes.plot(places, curve, color=colour, linestyle=style, linewidth=2.0)
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(5.0, 2000.0)
    axes.set_ylim(1e-4, 20.0)
    axes.xaxis.set_major_locator(ticker.FixedLocator([5, 20, 100, 500, 2000]))
    axes.xaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    axes.xaxis.set_minor_formatter(ticker.NullFormatter())
    theme.direct_labels(
        axes,
        [(150.0, 0.006, "rubber", colours[0]), (560.0, 0.022, "damper", colours[1])],
    )
    theme.axis_labels(axes, "Frequency in Hz", "Vibration that gets through")
    theme.title_block(
        axes,
        "Rubber stays soft where a damper becomes hard",
        "Instrument on mounts with the same loss at the resonance",
    )
    far = [
        abs(system.transfer(2j * math.pi * 1000.0)[0][0]) for system in (rubber, damper)
    ]
    facts = {
        "order": f"{order:.1f}",
        "resonance": f"{turn / (2.0 * math.pi):.0f}",
        "ratio": f"{far[1] / far[0]:.1f}",
    }
    return axes.figure, facts


def _parking() -> tuple[Any, dict[str, str]]:
    """Draw the path of a car that moves one length sideways.

    References:
        [EQ-CTRL-STEER-001], [REF-UNCERTIS-REPORTING].

    """
    car = ControlAffineSystem(
        4,
        (
            lambda x: (admath.cos(x[2]), admath.sin(x[2]), admath.tan(x[3]), 0),
            lambda x: (0, 0, 0, 1),
        ),
    )
    duration = 10.0
    plan = steer(
        car, (0, 0, 0, 0), (0, 1, 0, 0), duration=duration, waves=3, typical=(1.0, 0.1)
    )
    path = plan.trajectory()
    count = 400
    states = [path(duration * k / count) for k in range(count + 1)]
    speeds = [plan.inputs(duration * k / count)[0] for k in range(count + 1)]
    turns = [k for k in range(count) if speeds[k] * speeds[k + 1] < 0.0]
    axes = theme.new_axes(figsize=SIZE)
    line, body = theme.role_colour("model"), theme.role_colour("observed")
    marks = sorted({0, *turns, count, *range(0, count + 1, 40)})
    for k in marks:
        x, y, heading, _ = states[k]
        c, d = math.cos(heading), math.sin(heading)
        # The reference point is the middle of the rear axle; length one.
        side = (-0.2, 1.1, 1.1, -0.2, -0.2)
        corners = list(zip(side, (-0.22, -0.22, 0.22, 0.22, -0.22), strict=True))
        ends = k in (0, count)
        axes.plot(
            [x + c * a - d * b for a, b in corners],
            [y + d * a + c * b for a, b in corners],
            color=body if ends else theme.role_colour("context"),
            linewidth=2.0 if ends else 0.8,
            alpha=1.0 if ends else 0.55,
        )
    along, across = ([v[k] for v in states] for k in (0, 1))
    axes.plot(along, across, color=line, linewidth=2.0)
    axes.set_aspect("equal", adjustable="datalim")
    theme.direct_labels(
        axes,
        [
            (states[0][0] - 0.15, -0.55, "start", body),
            (states[-1][0] - 0.15, 1.42, "goal", body),
            (2.4, 0.72, "path of the rear axle", line),
        ],
    )
    theme.axis_labels(
        axes, "Along the street, in car lengths", "Across, in car lengths"
    )
    theme.title_block(
        axes,
        "A motion that no input has",
        "Path that moves a car sideways by one length, with straight wheels at the end",
    )
    angle = max(abs(v[3]) for v in states)
    facts = {
        "seconds": f"{duration:.0f}",
        "changes": str(len(turns)),
        "angle": f"{math.degrees(angle):.0f}",
    }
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
    GuideFigure(
        name="bent-cloud",
        guide="uncertainty-on-groups",
        alt=(
            "Crescent-shaped cloud of 1,200 positions after 100 uncertain steps, with "
            "an upright ellipse that reaches beyond its outer edge and a bent region "
            "that follows it"
        ),
        draw=_bent_cloud,
    ),
    GuideFigure(
        name="invented-heading",
        guide="uncertainty-on-groups",
        alt=(
            "Uncertainty of a heading against the number of steps: the usual filter "
            "claims a falling value, the filter on the group a constant one, and the "
            "real error stays near the constant one"
        ),
        draw=_invented_heading,
    ),
    GuideFigure(
        name="one-sided-brackets",
        guide="nonlinear-control-structure",
        alt=(
            "States after one second for 500 random inputs of two systems: with a "
            "square all of them are above the start, with a cube they lie on both sides"
        ),
        draw=_one_sided,
    ),
    GuideFigure(
        name="same-eigenvalues",
        guide="matrix-functions",
        alt=(
            "Norm of the exponential against time for two matrices with the same "
            "eigenvalues: one falls from one, the other rises far above it before it "
            "decays, below an upper bound for all times"
        ),
        draw=_same_eigenvalues,
    ),
    GuideFigure(
        name="false-eigenvalues",
        guide="koopman-and-transfer-operators",
        alt=(
            "Residual against the value for fifteen eigenvalues of a matrix: nine at "
            "the level of rounding lie on known eigenvalues, six with residuals from "
            "0.005 to 0.14 lie elsewhere"
        ),
        draw=_false_eigenvalues,
    ),
    GuideFigure(
        name="few-balanced-states",
        guide="large-linear-systems",
        alt=(
            "Error of small models of a plate against their number of states: for "
            "balanced states bound and error fall together, for sine waves the bound "
            "falls slowly and lies far above the error"
        ),
        draw=_few_states,
    ),
    GuideFigure(
        name="limit-that-tightens",
        guide="integral-equations",
        alt=(
            "Density of the time at which a drifting sensor leaves its limits: for a "
            "limit that tightens its peak is about twice as high as for a fixed one, "
            "and simulated sensors lie near both curves"
        ),
        draw=_limit_that_tightens,
    ),
    GuideFigure(
        name="soft-docking",
        guide="safe-sets",
        alt=(
            "Speed against range for a docking: solutions run from the start at 100 m "
            "to rest at zero, a line surrounds them, and the region of fast contacts "
            "lies beyond this line"
        ),
        draw=_soft_docking,
    ),
    GuideFigure(
        name="still-to-be-saved",
        guide="regions-of-safety",
        alt=(
            "Rate against angle of a pole: a slanted band of states that can be saved, "
            "states beyond it that fall, a thin undecided strip between them, one path "
            "that leaves the band and one that stays inside"
        ),
        draw=_still_to_be_saved,
    ),
    GuideFigure(
        name="rough-and-smooth",
        guide="fields-with-noise",
        alt=(
            "Temperature along a boom: with noise in time the outcomes are jagged, "
            "with a random force that stays constant they are smooth arcs of the same "
            "size"
        ),
        draw=_rough_and_smooth,
    ),
    GuideFigure(
        name="energy-is-not-enough",
        guide="conserved-quantities",
        alt=(
            "Two ellipses with the same size and shape around one center; the computed "
            "one is turned against the true one"
        ),
        draw=_turned_orbit,
    ),
    GuideFigure(
        name="products-make-it-sharp",
        guide="koopman-and-transfer-operators",
        alt=(
            "Radius of the proved tube against time for four models of a swinging arm: "
            "without products more functions are no better than a linearization, with "
            "products the radius falls"
        ),
        draw=_sharp_tubes,
    ),
    GuideFigure(
        name="three-regions",
        guide="shape-of-sets",
        alt=(
            "Speed ratio against absorber damping with three separate coloured "
            "regions: one at high damping, two narrow ones at low damping, and random "
            "machines around the middle"
        ),
        draw=_three_regions,
    ),
    GuideFigure(
        name="mixing-rules",
        guide="effective-properties",
        alt=(
            "Conductivity across fibres against their share: the band of the mean "
            "values is wide, the calculated bounds form one narrow curve, and "
            "Maxwell's rule follows it only for small shares"
        ),
        draw=_mixing_rules,
    ),
    GuideFigure(
        name="rubber-isolates",
        guide="memory-and-fractional-derivatives",
        alt=(
            "Vibration that passes the mounts against the frequency: both curves have "
            "one peak at the resonance, and far above it the curve of the damper falls "
            "more slowly than that of the rubber"
        ),
        draw=_rubber,
    ),
    GuideFigure(
        name="parking-by-brackets",
        guide="nonlinear-control-structure",
        alt=(
            "Path of a car that moves one length sideways: it swings forward, back "
            "behind its start and forward again, and ends beside the start with the "
            "same heading"
        ),
        draw=_parking,
    ),
]
