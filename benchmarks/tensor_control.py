"""Compare feedback laws for systems with two, four and six states.

Usage (from the repository root)::

    python benchmarks/tensor_control.py             # some minutes
    python benchmarks/tensor_control.py --only two-states

Systems, with the same quadratic cost of states and control for all methods and without
limits of the control:

* ``two-states``: an oscillator of van der Pol, which is not stable at rest;
* ``noisy``: the same with noise and a discount rate; costs are mean values over the
  same random numbers for every method;
* ``four-states``, ``six-states``: two and three masses in double wells, coupled by
  springs, with a force on every mass. Rest in the middle is not stable. For four states
  one degree is tried in a larger box too, where the iteration does not settle.

Methods: the linear regulator for the equation at rest, the grid solution ``solve_hjb``
(two states only), and ``solve_tensor_feedback`` with several degrees. The cost of a
closed loop is measured by integrating the equations with a Runge-Kutta method written
here. For systems without noise the smallest cost is that of an optimized trajectory,
whose solver is written here too, or that of the best closed loop if it is smaller.

If a closed loop leaves the box of a method, the linear regulator takes over there. Such
starts are counted, and so are closed loops that grow without limit. The grid solution
needs a little noise, which the other methods and the closed loops do not have.

Results go to ``benchmarks/results/tensor_control.json``. NumPy is needed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "tensor_control.json"
try:
    import uncertis  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.dynamics.control import (  # noqa: E402
    solve_continuous_riccati,
    solve_hjb,
    solve_tensor_feedback,
)
from uncertis.numerics.linalg import use_backend  # noqa: E402

Numbers = dict[str, Any]
Law = Callable[[Sequence[float]], Sequence[float]]
CONTROL_WEIGHT = 0.5


@dataclass(frozen=True)
class System:
    """Equations ``x' = f(x) + G u`` with a cost ``|x|^2 + w |u|^2``."""

    title: str
    states: int
    controls: int
    drift: Callable[[Sequence[Any]], list[Any]]
    slope: list[list[float]]
    reach: float
    degrees: tuple[int, ...]
    # Degrees that are tried in a box of 1.5 times the size as well.
    wide: tuple[int, ...] = ()
    noise: float = 0.0
    discount: float = 0.0

    @property
    def actuators(self) -> list[list[float]]:
        """Return ``G``: every control acts on one velocity."""
        table = [[0.0] * self.controls for _ in range(self.states)]
        for j in range(self.controls):
            table[2 * j + 1][j] = 1.0
        return table


def van_der_pol(x: Sequence[Any]) -> list[Any]:
    """Return the drift of the oscillator."""
    return [x[1], -x[0] + (1.0 - x[0] * x[0]) * x[1]]


def wells(x: Sequence[Any]) -> list[Any]:
    """Return the drift of masses in double wells with springs between them."""
    n = len(x) // 2
    found = []
    for i in range(n):
        q, v = x[2 * i], x[2 * i + 1]
        force = q - q * q * q - 0.2 * v
        if i:
            force = force - 0.5 * (q - x[2 * i - 2])
        if i < n - 1:
            force = force - 0.5 * (q - x[2 * i + 2])
        found += [v, force]
    return found


def wells_slope(n: int) -> list[list[float]]:
    """Return the derivatives of the drift at rest in the middle."""
    table = np.zeros((2 * n, 2 * n))
    for i in range(n):
        table[2 * i, 2 * i + 1] = 1.0
        table[2 * i + 1, 2 * i] = 1.0
        table[2 * i + 1, 2 * i + 1] = -0.2
        for j in (i - 1, i + 1):
            if 0 <= j < n:
                table[2 * i + 1, 2 * i] -= 0.5
                table[2 * i + 1, 2 * j] += 0.5
    return table.tolist()


SYSTEMS: dict[str, System] = {
    "two-states": System(
        "Oscillator of van der Pol",
        2,
        1,
        van_der_pol,
        [[0.0, 1.0], [-1.0, 1.0]],
        2.0,
        (2, 4, 8, 12),
    ),
    "noisy": System(
        "Oscillator of van der Pol with noise",
        2,
        1,
        van_der_pol,
        [[0.0, 1.0], [-1.0, 1.0]],
        2.0,
        (4, 8),
        noise=0.3,
        discount=0.2,
    ),
    "four-states": System(
        "Two masses in double wells", 4, 2, wells, wells_slope(2), 1.0, (2, 4, 6), (4,)
    ),
    "six-states": System(
        "Three masses in double wells", 6, 3, wells, wells_slope(3), 1.0, (2, 3)
    ),
}


class Guarded:
    """A law with the linear regulator outside of its box, and a note of its use."""

    def __init__(self, reach: float, law: Law, other: Law) -> None:
        """Store both laws and the size of the box."""
        self.reach = reach if law is not other else math.inf
        self.law, self.other, self.left = law, other, False

    def __call__(self, x: Sequence[float]) -> Sequence[float]:
        """Return the control."""
        if max(map(abs, x)) <= self.reach:
            return self.law(x)
        self.left = True
        return self.other(x)


def rolled_out(
    system: System, law: Law, start: Sequence[float], normal: np.ndarray | None
) -> float:
    """Return the cost of a closed loop over 25 units of time."""
    step, count = 0.02, 1250
    push = np.array(system.actuators)
    x, cost = np.array(start, dtype=float), 0.0

    def rate(x: np.ndarray, t: float) -> tuple[np.ndarray, float]:
        """Return the change of the state and of the cost."""
        u = np.asarray(law(x.tolist()), dtype=float)
        fade = math.exp(-system.discount * t)
        paid = float(x @ x + CONTROL_WEIGHT * (u @ u))
        return np.array(system.drift(x.tolist())) + push @ u, fade * paid

    for k in range(count):
        t = k * step
        if normal is None:
            a, p = rate(x, t)
            b, q = rate(x + 0.5 * step * a, t + 0.5 * step)
            c, r = rate(x + 0.5 * step * b, t + 0.5 * step)
            d, s = rate(x + step * c, t + step)
            x = x + step / 6.0 * (a + 2.0 * b + 2.0 * c + d)
            cost += step / 6.0 * (p + 2.0 * q + 2.0 * r + s)
        else:
            # Heun's scheme; the noise does not depend on the state.
            kick = system.noise * math.sqrt(step) * normal[k]
            a, p = rate(x, t)
            b, q = rate(x + step * a + kick, t + step)
            x = x + 0.5 * step * (a + b) + kick
            cost += 0.5 * step * (p + q)
        if not np.abs(x).max() < 1e3:
            return math.inf
    return cost


def smallest_cost(system: System, start: Sequence[float], laws: list[Law]) -> float:
    """Return the cost of an optimized trajectory without feedback.

    The control is constant on 250 pieces over 5 units of time, and the regulator counts
    the rest. Gradients come from the adjoint equation, and a method of conjugate
    gradients starts from the best closed loop. It is written here so that it shares no
    code with the methods that are compared.
    """
    pieces, inner = 250, 2
    step = 5.0 / (pieces * inner)
    push = np.array(system.actuators)

    def slope(x: np.ndarray) -> np.ndarray:
        """Return the derivatives of the drift from central differences."""
        rows = []
        for k in range(system.states):
            h = np.zeros(system.states)
            h[k] = 1e-5
            high = np.array(system.drift((x + h).tolist()))
            rows.append((high - np.array(system.drift((x - h).tolist()))) / 2e-5)
        return np.array(rows).T

    def cost_and_slope(u: np.ndarray) -> tuple[float, np.ndarray]:
        """Return the cost with the end cost of the regulator, and its gradient."""
        xs = [np.array(start, dtype=float)]
        total = 0.0
        mids = []
        for k in range(pieces * inner):
            push_ = push @ u[k // inner]
            x = xs[-1]
            a = np.array(system.drift(x.tolist())) + push_
            mid = x + 0.5 * step * a
            b = np.array(system.drift(mid.tolist())) + push_
            mids.append(mid)
            total += step * float(
                mid @ mid + CONTROL_WEIGHT * u[k // inner] @ u[k // inner]
            )
            xs.append(x + step * b)
        end = xs[-1]
        total += float(end @ tail @ end)
        back = 2.0 * tail @ end
        gradient = np.zeros_like(u)
        for k in reversed(range(pieces * inner)):
            jacobian = slope(mids[k])
            first = slope(xs[k])
            inside = step * (jacobian.T @ back) + 2.0 * step * mids[k]
            gradient[k // inner] += (
                step * push.T @ back
                + 2.0 * step * CONTROL_WEIGHT * u[k // inner]
                + 0.5 * step * push.T @ inside
            )
            back = back + inside + 0.5 * step * first.T @ inside
        return total, gradient

    found = solve_continuous_riccati(
        system.slope,
        system.actuators,
        np.eye(system.states).tolist(),
        (CONTROL_WEIGHT * np.eye(system.controls)).tolist(),
    )
    tail = np.array(found.cost)
    best = math.inf
    for law in laws:
        x, u = np.array(start, dtype=float), []
        for k in range(pieces * inner):
            v = np.asarray(law(x.tolist()), dtype=float)
            if k % inner == 0:
                u.append(v)
            x = x + step * (np.array(system.drift(x.tolist())) + push @ u[-1])
        if not np.isfinite(x).all() or np.abs(x).max() > 1e2:
            continue
        controls = np.array(u)
        value, gradient = cost_and_slope(controls)
        direction, size = -gradient, 1.0
        for _ in range(60):
            while size > 1e-10:
                trial = controls + size * direction
                other = cost_and_slope(trial)[0]
                if other < value + 1e-4 * size * float((gradient * direction).sum()):
                    break
                size *= 0.4
            if size <= 1e-10:
                break
            controls = controls + size * direction
            previous = gradient
            value, gradient = cost_and_slope(controls)
            turn = max(
                0.0,
                float((gradient * (gradient - previous)).sum() / (previous**2).sum()),
            )
            direction = -gradient + turn * direction
            if float((direction * gradient).sum()) >= 0.0:
                direction = -gradient
            size = min(4.0 * size, 10.0)
        best = min(best, value)
    return best


def linear_law(system: System) -> Law:
    """Return the regulator for the equation at rest."""
    # A discount r moves all eigenvalues by r / 2.
    slope = np.array(system.slope) - 0.5 * system.discount * np.eye(system.states)
    found = solve_continuous_riccati(
        slope.tolist(),
        system.actuators,
        np.eye(system.states).tolist(),
        (CONTROL_WEIGHT * np.eye(system.controls)).tolist(),
    )
    gain = np.array(system.actuators).T @ np.array(found.cost) / CONTROL_WEIGHT
    rows = gain.tolist()
    return lambda x: [
        -math.fsum(a * v for a, v in zip(row, x, strict=True)) for row in rows
    ]


def laws_of(system: System) -> dict[str, tuple[Law, Numbers]]:
    """Return all feedback laws with what their calculation says."""
    linear = linear_law(system)
    found: dict[str, tuple[Law, Numbers]] = {"linear": (linear, {"seconds": 0.0})}
    if system.states == 2:
        levels = [[0.2 * k] for k in range(-40, 41)]
        reach = 1.5 * system.reach
        for points in (41, 61):
            start = time.perf_counter()
            grid = solve_hjb(
                lambda x, u: [
                    a + sum(g * v for g, v in zip(row, u, strict=True))
                    for a, row in zip(system.drift(x), system.actuators, strict=True)
                ],
                lambda x, u: (
                    sum(v * v for v in x) + CONTROL_WEIGHT * sum(v * v for v in u)
                ),
                levels,
                [(-reach, reach, points)] * 2,
                # Without noise some control holds a state for ever, and the cost of the
                # first policies is infinite.
                noise=lambda x: [system.noise or 0.1] * 2,
                discount=system.discount,
                target=(
                    None
                    if system.noise
                    else (
                        lambda x, h=2 * reach / (points - 1): max(map(abs, x)) < 0.6 * h
                    )
                ),
            )
            seconds = time.perf_counter() - start
            found[f"grid {points}"] = (
                grid.control,
                {"seconds": seconds, "iterations": grid.iterations},
            )
    cases = [(degree, 1.0) for degree in system.degrees]
    for degree, factor in (*cases, *((degree, 1.5) for degree in system.wide)):
        reach, start = factor * system.reach, time.perf_counter()
        with use_backend("numpy"):
            result = solve_tensor_feedback(
                system.drift,
                lambda x: system.actuators,
                lambda x: sum(v * v for v in x),
                [CONTROL_WEIGHT] * system.controls,
                [(-reach, reach)] * system.states,
                start=linear,
                noise=[system.noise] * system.states if system.noise else None,
                discount=system.discount,
                degree=degree,
            )
        name = f"train {degree}" + (", larger box" if factor > 1.0 else "")
        found[name] = (
            result.control,
            {
                "reach": reach,
                "seconds": time.perf_counter() - start,
                "converged": result.converged,
                "reason": result.reason,
                "residual": result.residual,
                "iterations": result.iterations,
                "largest_rank": max(result.values.ranks),
            },
        )
    return found


def compared(key: str, starts: int) -> Numbers:
    """Return the costs of all laws for the same starts and random numbers."""
    system = SYSTEMS[key]
    laws = laws_of(system)
    rng = np.random.default_rng(21)
    points = rng.uniform(-0.9, 0.9, (starts, system.states)) * system.reach
    costs: dict[str, list[float]] = {name: [] for name in laws}
    left = {name: 0 for name in laws}
    best: list[float] = []
    for start in points:
        normal = [None]
        if system.noise:
            normal = [rng.normal(size=(1250, system.states)) for _ in range(10)]
        for name, (law, report) in laws.items():
            reach = report.get("reach", system.reach)
            guarded = Guarded(reach, law, laws["linear"][0])
            values = [rolled_out(system, guarded, start, z) for z in normal]
            costs[name].append(sum(values) / len(values))
            left[name] += guarded.left
        if not system.noise:
            chosen = sorted(laws, key=lambda name: costs[name][-1])[:1]
            found = smallest_cost(system, start, [laws[n][0] for n in chosen])
            # A closed loop is a trajectory too: its cost bounds the smallest one.
            best.append(min(found, *(costs[name][-1] for name in laws)))
    result: Numbers = {"title": system.title, "states": system.states, "laws": {}}
    reference = best or costs[min(costs, key=lambda n: sum(costs[n]))]
    for name, (_, report) in laws.items():
        ratios = [a / b for a, b in zip(costs[name], reference, strict=True)]
        finite = sorted(r for r in ratios if math.isfinite(r))
        result["laws"][name] = {
            **report,
            "grew_without_limit": len(ratios) - len(finite),
            "starts_that_left_the_box": left[name],
            "mean_cost_over_best": sum(finite) / len(finite) if finite else None,
            "largest_cost_over_best": finite[-1] if finite else None,
        }
        line = result["laws"][name]
        print(
            f"{key} {name}: mean {line['mean_cost_over_best']} "
            f"largest {line['largest_cost_over_best']} "
            f"lost {line['grew_without_limit']}, "
            f"left the box {left[name]} of {starts}, {report}",
            flush=True,
        )
    result["reference"] = (
        "optimized trajectories" if best else "the law with the smallest mean cost"
    )
    return result


def plain(value: Any) -> Any:
    """Return numbers that JSON can hold."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, float | np.floating):
        return float(f"{float(value):.6g}")
    return value


def main(argv: list[str]) -> int:
    """Run the systems and write the JSON file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=list(SYSTEMS), default=None)
    parser.add_argument("--starts", type=int, default=12)
    parser.add_argument("--json", type=Path, default=RESULTS)
    options = parser.parse_args(argv)
    stored: Numbers = {}
    if options.json.is_file():
        stored = json.loads(options.json.read_text(encoding="utf-8"))
    systems = dict(stored.get("systems", {}))
    for key in options.only or SYSTEMS:
        systems[key] = plain(compared(key, options.starts))
        result = {
            "schema": "uncertis-tensor-control/1",
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "machine": platform.machine(),
                "cores": os.cpu_count(),
                "threads": os.environ.get("OPENBLAS_NUM_THREADS", "not set"),
            },
            "starts": options.starts,
            "systems": systems,
        }
        options.json.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(result, indent=1) + "\n"
        options.json.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
