"""Hold the libration points and a halo orbit with velocity measurements alone.

Usage (from the repository root; NumPy and SciPy required, about a minute)::

    PYTHONPATH=src python benchmarks/velocity_targeting.py [--output PATH]

The model is the circular restricted three-body problem of the Earth and the
Moon. At each libration point the two coasts are equal and have the least position
error at the stops on a grid up to 26 days. The orbit is the southern halo orbit
about L2 with a period of 6.57 days, with one cycle per orbit; the times of the stop and
of the throw are those of a grid of 32 times with the least of the largest
position error along the orbit. Three things are reported: the return
from a start 1000 km away without errors, the hold over many cycles with random
errors of the measured velocity in the full equations, and the share of 200
random symmetric errors of the force Jacobian for which the hold at a libration
point stays stable (see ``benchmarks/velocity_hold.py`` for the errors).

References:
    [EQ-AERO-VTARGET-001], [EQ-AERO-VTARGET-002].

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq

from uncertis.engineering.aerospace import (
    velocity_hold_limit,
    velocity_only_correction,
    velocity_only_hold_error,
)

MOON = 0.01215
LENGTH = 384400.0  # km
DAY = 27.321661 / (2.0 * np.pi)  # days per unit of time
SPEED = LENGTH * 1000.0 / (DAY * 86400.0)  # m/s per unit of velocity
SPIN = np.array([0.0, 0.0, 1.0])
TURN = np.array([[0.0, 2.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
WARM_UP = 2  # cycles before errors and impulses are counted
BODIES = ((1.0 - MOON, -MOON), (MOON, 1.0 - MOON))


def gravity(r: np.ndarray) -> np.ndarray:
    """Return the attraction at positions with components in the last axis."""
    total = np.zeros_like(r)
    for mass, x in BODIES:
        d = r - np.array([x, 0.0, 0.0])
        total -= mass * d / np.linalg.norm(d, axis=-1, keepdims=True) ** 3
    return total


def gradient(r: np.ndarray) -> np.ndarray:
    """Return the Jacobian of :func:`gravity`."""
    total = np.zeros((3, 3))
    for mass, x in BODIES:
        d = r - np.array([x, 0.0, 0.0])
        size = np.linalg.norm(d)
        total += mass * (3.0 * np.outer(d, d) / size**5 - np.eye(3) / size**3)
    return total


def coast(state: np.ndarray, time: float) -> np.ndarray:
    """Return states (rows of position and velocity) after a coast."""
    shape = state.shape

    def rate(_t: float, y: np.ndarray) -> np.ndarray:
        """Return the derivative of all states."""
        s = y.reshape(-1, 6)
        r, v = s[:, :3], s[:, 3:]
        force = gravity(r) + r * np.array([1.0, 1.0, 0.0]) + v @ TURN.T
        return np.hstack([v, force]).ravel()

    end = solve_ivp(rate, (0.0, time), state.ravel(), rtol=1e-10, atol=1e-12)
    return end.y[:, -1].reshape(shape)


def transition(state: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the state after a coast and the transition matrix."""

    def rate(_t: float, y: np.ndarray) -> np.ndarray:
        """Return the derivative of the state and the matrix."""
        r, v, phi = y[:3], y[3:6], y[6:].reshape(6, 6)
        flat = np.diag([1.0, 1.0, 0.0])
        lower = (gradient(r) + flat) @ phi[:3] + TURN @ phi[3:]
        force = gravity(r) + flat @ r + TURN @ v
        return np.concatenate([v, force, phi[3:].ravel(), lower.ravel()])

    start = np.concatenate([state, np.eye(6).ravel()])
    end = solve_ivp(rate, (0.0, time), start, rtol=1e-10, atol=1e-12).y[:, -1]
    return end[:6], end[6:].reshape(6, 6)


def halo() -> tuple[np.ndarray, float]:
    """Return the start at the far point and the period of the halo orbit."""

    def crossing(_t: float, y: np.ndarray) -> float:
        """Return the distance from the plane of symmetry."""
        return float(y[1])

    crossing.terminal = True  # type: ignore[attr-defined]
    crossing.direction = 1.0  # type: ignore[attr-defined]

    def field(_t: float, y: np.ndarray) -> np.ndarray:
        """Return the derivative of one state."""
        force = gravity(y[:3]) + y[:3] * np.array([1.0, 1.0, 0.0]) + TURN @ y[3:]
        return np.concatenate([y[3:], force])

    state = np.array([1.0220, 0.0, -0.1821, 0.0, -0.1033, 0.0])
    for _ in range(20):
        half = solve_ivp(field, (0, 4), state, rtol=1e-11, atol=1e-13, events=crossing)
        end, phi = transition(state, half.t[-1])
        if max(abs(end[3]), abs(end[5])) < 1e-10:
            break
        slope = field(0.0, end)
        jacobian = np.array(
            [
                [phi[r, c] - slope[r] * phi[1, c] / end[4] for c in (2, 4)]
                for r in (3, 5)
            ]
        )
        state[[2, 4]] -= np.linalg.solve(jacobian, end[[3, 5]])
    return state, 2.0 * float(half.t[-1])


def spread(rule: object) -> float:
    """Return the root-mean-square position error per velocity error."""
    parts = np.linalg.norm(rule.throw_error), np.linalg.norm(rule.stop_error)
    return float(np.hypot(*parts))


def hold(
    nodes: list[np.ndarray], rule: object, times: list[float], cycles: int, error: float
) -> tuple[np.ndarray, float]:
    """Return position deviations after each cycle and the mean impulse per cycle.

    ``nodes`` are the reference states at the starts of the two coasts. Without an
    error one spacecraft starts 1000 km away, otherwise 60 start on the path.
    """
    rng = np.random.default_rng(5)
    count = 60 if error else 1
    offset = np.zeros((count, 6))
    if not error:
        offset[0, :3] = 1000.0 / LENGTH * np.array([0.6, -0.5, 0.39**0.5])
    sizes, spent = [], 0.0
    for cycle in range(cycles):
        for leg in (0, 1):
            offset = coast(nodes[leg] + offset, times[leg]) - nodes[1 - leg]
            seen = offset[:, 3:] + error * rng.normal(size=(count, 3))
            throw = np.array(rule.throw)
            change = (seen @ throw.T if leg == 0 else 0.0 * seen) - seen
            offset[:, 3:] += change
            if cycle >= WARM_UP:
                spent += float(np.linalg.norm(change, axis=1).mean())
        sizes.append(np.linalg.norm(offset[:, :3], axis=1) * LENGTH)
    return np.array(sizes), spent * SPEED / max(cycles - WARM_UP, 1)


def report(
    nodes: list[np.ndarray],
    rule: object,
    times: list[float],
    errors: tuple[float, ...],
) -> dict[str, object]:
    """Return the noise-free return and the hold with errors in cm/s."""
    back, _ = hold(nodes, rule, times, 4, 0.0)
    out: dict[str, object] = {
        "coasts_days": [round(t * DAY, 2) for t in times],
        "largest_entry_of_the_throw": round(float(np.abs(rule.throw).max()), 2),
        "km_after_each_cycle_from_1000_km": [round(float(b), 3) for b in back[:, 0]],
        "predicted_rms_km_per_cm_per_s": round(
            spread(rule) * LENGTH / SPEED / 100.0, 2
        ),
    }
    held = {}
    for error in errors:
        sizes, spent = hold(nodes, rule, times, 12, error / 100.0 / SPEED)
        held[f"{error:g} cm/s"] = {
            "rms_km": round(float(np.sqrt((sizes[WARM_UP:] ** 2).mean())), 2),
            "m_per_s_per_year": round(spent * 365.25 / (sum(times) * DAY), 1),
        }
    out["hold_with_random_errors"] = held
    return out


def point_rules(point: np.ndarray, errors: tuple[float, ...]) -> dict[str, object]:
    """Report the rule at a libration point."""
    h = gradient(point) + np.diag([1.0, 1.0, 0.0])
    generator = np.block([[np.zeros((3, 3)), np.eye(3)], [h, TURN]])

    def rule(time: float) -> object:
        """Return the rule with two equal coasts."""
        phi = expm(generator * time)
        return velocity_only_correction(phi, phi)

    times = np.linspace(0.05, 6.0, 500)
    time = float(min(times, key=lambda t: spread(rule(t))))
    best = rule(time)
    state = np.concatenate([point, np.zeros(3)])
    out = {
        "limit_of_a_constant_velocity_gain": round(
            velocity_hold_limit(gradient(point), SPIN), 3
        )
    }
    out |= report([state, state], best, [time, time], errors)
    rng, top = np.random.default_rng(0), np.linalg.norm(h, 2)
    throw = np.zeros((6, 6))
    throw[:3, :3], throw[3:, 3:] = np.eye(3), np.array(best.throw)
    stop = np.diag([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    stable = {}
    for error in (0.001, 0.01, 0.03):
        count = 0
        for _ in range(200):
            raw = rng.normal(size=(3, 3))
            wrong = generator.copy()
            wrong[3:, :3] += error * top * (raw + raw.T) / 2.0
            phi = expm(wrong * time)
            count += np.abs(np.linalg.eigvals(stop @ phi @ throw @ phi)).max() < 1.0
        stable[str(error)] = count / 200
    out["share_stable_by_field_error"] = stable
    return out


def largest_error(rule: object, legs: list[np.ndarray], throw: int) -> float:
    """Return the largest root-mean-square position error along a cycle.

    ``legs`` are transition matrices between grid times from the stop on, and
    the throw is made after ``throw`` of them.
    """
    turn = np.eye(6)
    turn[3:, 3:] = rule.throw
    kick = turn[3:, 3:] - np.eye(3)
    spreads = np.array(rule.throw_error), np.array(rule.stop_error)
    now = np.eye(6)
    now[:3, :3] = sum(part @ part.T for part in spreads)
    worst = float(np.trace(now[:3, :3]))
    for i, leg in enumerate(legs):
        if i == throw:
            now = turn @ now @ turn.T
            now[3:, 3:] += kick @ kick.T
        now = leg @ now @ leg.T
        worst = max(worst, float(np.trace(now[:3, :3])))
    return worst**0.5


def orbit_rules(errors: tuple[float, ...]) -> dict[str, object]:
    """Report the rule along the halo orbit."""
    state, period = halo()
    grid = 32
    nodes, flows, steps, now = [state], [np.eye(6)], [], state
    for _ in range(2 * grid):
        now, phi = transition(now, period / grid)
        nodes.append(now)
        flows.append(phi @ flows[-1])
        steps.append(phi)
    best = None
    for stop in range(grid):
        for throw in range(stop + 1, stop + grid):
            first = flows[throw] @ np.linalg.inv(flows[stop])
            second = flows[stop + grid] @ np.linalg.inv(flows[throw])
            try:
                rule = velocity_only_correction(first, second)
            except ValueError:
                continue
            size = largest_error(rule, steps[stop : stop + grid], throw - stop)
            if best is None or size < best[0]:
                best = size, rule, stop, throw
    size, rule, stop, throw = best
    times = [(throw - stop) * period / grid, (stop + grid - throw) * period / grid]
    out: dict[str, object] = {
        "period_days": round(period * DAY, 3),
        "stop_days_after_the_far_point": round(stop * period / grid * DAY, 2),
        "largest_rms_km_along_the_orbit_per_cm_per_s": round(
            size * LENGTH / SPEED / 100.0, 2
        ),
    }
    return out | report([nodes[stop], nodes[throw]], rule, times, errors)


def main() -> None:
    """Run all cases and print or store the summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()

    def balance(x: float) -> float:
        """Return the net force on the line through both bodies."""
        return x + float(gravity(np.array([x, 0.0, 0.0]))[0])

    points = {
        "L1": np.array([brentq(balance, 0.7, 0.95), 0.0, 0.0]),
        "L2": np.array([brentq(balance, 1.05, 1.3), 0.0, 0.0]),
        "L3": np.array([brentq(balance, -1.3, -0.7), 0.0, 0.0]),
        "L4": np.array([0.5 - MOON, 0.75**0.5, 0.0]),
    }
    summary: dict[str, object] = {
        "one_axis_best_error_times_rate": round(
            velocity_only_hold_error(1.0, 1.0).position_deviation, 6
        )
    }
    for name, point in points.items():
        errors = (1.0, 10.0) if name in ("L1", "L2") else (0.1, 1.0)
        summary[name] = point_rules(point, errors)
    summary["halo_orbit_about_L2"] = orbit_rules((0.1, 1.0, 10.0))
    text = json.dumps(summary, indent=2)
    print(text)
    if options.output is not None:
        options.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
