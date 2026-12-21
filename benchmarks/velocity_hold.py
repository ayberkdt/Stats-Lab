"""Exercise velocity feedback at random points and at the libration points.

Usage (from the repository root; NumPy and SciPy required, under a minute)::

    PYTHONPATH=src python benchmarks/velocity_hold.py [--output PATH]

The first part asks for a random share of the fastest rate in 600 random vacuum
fields, with a position gain where one is needed, and compares it with the
eigenvalues of the closed loop. The second part holds the libration points of
the Earth and the Moon at 0.4 of the fastest rate. It integrates the full
circular restricted three-body problem from starts at several distances, in
units of the Earth-Moon distance, and counts how many of 200 random symmetric
errors of the force Jacobian leave the closed loop stable. The entries of the
errors have a standard deviation (off the diagonal ``1/sqrt(2)`` of it) given
as a share of the largest eigenvalue of ``H``.

The last part repeats the return to L4 for several rates. It reports the
velocity change spent by the feedback, the loss of the slowest rate for errors of
the force Jacobian of a given norm, and a flight with the tide of the Sun, on a
circular orbit in the plane of the Moon, which the feedback does not know.

References:
    [EQ-AERO-VHOLD-001], [EQ-AERO-VHOLD-002].

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from uncertis.engineering.aerospace import (
    one_axis_position_gain,
    velocity_hold_feedback,
    velocity_hold_limit,
)

MOON = 0.01215
SPIN = np.array([0.0, 0.0, 1.0])
# Square of the ratio of the sidereal month to the year.
SUN = (27.321661 / 365.25636) ** 2
BODIES = ((1.0 - MOON, -MOON), (MOON, 1.0 - MOON))


def effective(g: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Return the Jacobian with the centrifugal term."""
    return g + (w @ w) * np.eye(3) - np.outer(w, w)


def slowest(h: np.ndarray, w: np.ndarray, k: np.ndarray, c: np.ndarray) -> float:
    """Return the decay rate of the slowest mode of the closed loop."""
    cross = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    matrix = np.block([[np.zeros((3, 3)), np.eye(3)], [h - k, -c - 2.0 * cross]])
    return -float(np.linalg.eigvals(matrix).real.max())


def gravity(r: np.ndarray) -> np.ndarray:
    """Return the attraction of the Earth and the Moon."""
    total = np.zeros(3)
    for mass, x in BODIES:
        d = r - np.array([x, 0.0, 0.0])
        total -= mass * d / np.linalg.norm(d) ** 3
    return total


def gradient(r: np.ndarray) -> np.ndarray:
    """Return the Jacobian of :func:`gravity`."""
    total = np.zeros((3, 3))
    for mass, x in BODIES:
        d = r - np.array([x, 0.0, 0.0])
        size = np.linalg.norm(d)
        total += mass * (3.0 * np.outer(d, d) / size**5 - np.eye(3) / size**3)
    return total


def random_fields(count: int) -> dict[str, float | int]:
    """Return how well the requested rate is met."""
    rng = np.random.default_rng(3)
    helped, worst = 0, 0.0
    for _ in range(count):
        raw = rng.normal(size=(3, 3))
        g = raw + raw.T
        g -= np.trace(g) / 3.0 * np.eye(3)
        w, k = rng.normal(size=3), np.zeros((3, 3))
        limit = velocity_hold_limit(g, w)
        if limit == 0.0:
            helped += 1
            k = np.array(one_axis_position_gain(g, w, 0.5))
            limit = velocity_hold_limit(g, w, k)
        rate = rng.uniform(0.2, 0.8) * limit
        c = np.array(velocity_hold_feedback(g, w, rate, k).velocity)
        worst = max(worst, abs(slowest(effective(g, w), w, k, c) / rate - 1.0))
    return {
        "fields": count,
        "with_a_position_gain": helped,
        "largest_relative_error_of_the_rate": float(f"{worst:.1e}"),
    }


def libration_point(point: np.ndarray) -> dict[str, object]:
    """Hold one libration point and test the hold."""
    g, k = gradient(point), np.zeros((3, 3))
    h = effective(g, SPIN)
    alone = velocity_hold_limit(g, SPIN)
    if alone == 0.0:
        k = np.array(one_axis_position_gain(g, SPIN, 2.0))
    limit = velocity_hold_limit(g, SPIN, k)
    c = np.array(velocity_hold_feedback(g, SPIN, 0.4 * limit, k).velocity)

    def rate(_t: float, y: np.ndarray) -> np.ndarray:
        """Return the derivative in the rotating frame."""
        r, v = point + y[:3], y[3:]
        force = gravity(r) + np.array([r[0], r[1], 0.0]) - 2.0 * np.cross(SPIN, v)
        return np.concatenate([v, force - k @ y[:3] - c @ v])

    starts = {}
    for distance in (1e-3, 1e-2, 3e-2):
        start = np.concatenate(
            [distance * np.array([0.6, -0.5, 0.39**0.5]), np.zeros(3)]
        )
        flight = solve_ivp(rate, (0.0, 60.0), start, rtol=1e-9, atol=1e-12)
        sizes = np.linalg.norm(flight.y[:3], axis=0)
        starts[str(distance)] = {
            "largest_over_start": round(float(sizes.max() / distance), 2),
            "returned": bool(sizes[-1] < 1e-3 * distance),
        }
    rng = np.random.default_rng(0)
    top = np.linalg.norm(h, 2)
    stable = {}
    for error in (0.001, 0.01, 0.03):
        count = 0
        for _ in range(200):
            raw = rng.normal(size=(3, 3))
            count += slowest(h + error * top * (raw + raw.T) / 2.0, SPIN, k, c) > 0.0
        stable[str(error)] = count / 200
    return {
        "eigenvalues_of_h": np.linalg.eigvalsh(h).round(3).tolist(),
        "limit_without_position_gain": round(alone, 3),
        "position_gain_along_the_track": round(float(k[1, 1]), 3),
        "norm_of_the_velocity_gain": round(float(np.linalg.norm(c, 2)), 2),
        "starts": starts,
        "share_stable_by_field_error": stable,
    }


def sun_gradient(angle: float) -> np.ndarray:
    """Return the tidal Jacobian of the Sun at an angle to the Earth-Moon line."""
    s = np.array([np.cos(angle), np.sin(angle), 0.0])
    return SUN * (3.0 * np.outer(s, s) - np.eye(3))


def triangular_limits() -> dict[str, object]:
    """Return sensitivity, velocity change and the effect of the Sun at L4."""
    point = np.array([0.5 - MOON, 0.75**0.5, 0.0])
    g = gradient(point)
    h, limit = effective(g, SPIN), velocity_hold_limit(g, SPIN)
    top, none = np.linalg.norm(h, 2), np.zeros((3, 3))
    unit = 384400e3 / (27.321661 * 86400.0 / (2.0 * np.pi))
    begin = 0.01 * np.array([0.6, -0.5, 0.39**0.5])
    rates: dict[str, object] = {}
    for share in (1.0, 0.9, 0.7, 0.4, 0.2):
        c = np.array(velocity_hold_feedback(g, SPIN, share * limit).velocity)
        rng, losses = np.random.default_rng(0), {}
        for error in (1e-6, 1e-4, 1e-3):
            values = []
            for _ in range(200):
                raw = rng.normal(size=(3, 3))
                raw = (raw + raw.T) / np.linalg.norm(raw + raw.T, 2)
                rate = slowest(h + error * top * raw, SPIN, none, c)
                values.append(1.0 - rate / (share * limit))
            losses[str(error)] = round(float(np.median(values)), 4)

        def motion(t: float, y: np.ndarray, sun: bool, c: np.ndarray = c) -> np.ndarray:
            """Return the derivative and the size of the feedback."""
            r, v = point + y[:3], y[3:6]
            force = gravity(r) + np.array([r[0], r[1], 0.0]) - 2.0 * np.cross(SPIN, v)
            if sun:
                force = force + sun_gradient(-(1.0 - SUN**0.5) * t) @ r
            push = -c @ v
            return np.concatenate([v, force + push, [np.linalg.norm(push)]])

        start = np.concatenate([begin, np.zeros(4)])
        flight = solve_ivp(motion, (0, 80), start, args=(False,), rtol=1e-9, atol=1e-13)
        sizes = np.linalg.norm(flight.y[:3], axis=0)
        driven = solve_ivp(motion, (0, 300), start, args=(True,), rtol=1e-8, atol=1e-11)
        late = driven.t > 150.0
        reach = np.linalg.norm(driven.y[:3, late], axis=0).max()
        spent = driven.y[6, -1] - driven.y[6, late][0]
        spell = (driven.t[-1] - driven.t[late][0]) / (2.0 * np.pi)
        rates[str(share)] = {
            "median_relative_loss_of_the_rate_by_field_error": losses,
            "largest_over_start": round(float(sizes.max() / 0.01), 2),
            "velocity_change_of_the_return_m_per_s": round(
                float(flight.y[6, -1] * unit), 1
            ),
            "with_the_sun_largest_distance_km": round(float(reach * 384400.0)),
            "with_the_sun_velocity_change_m_per_s_per_month": round(
                float(spent * unit / spell), 1
            ),
        }
    middle = [
        np.linalg.eigvalsh(h + sun_gradient(a))[1] for a in np.linspace(0, np.pi, 721)
    ]
    return {
        "smallest_eigenvalue": round(float(np.linalg.eigvalsh(h)[1]), 5),
        "range_with_the_gradient_of_the_sun": [
            round(float(min(middle)), 5),
            round(float(max(middle)), 5),
        ],
        "by_share_of_the_fastest_rate": rates,
    }


def main() -> None:
    """Run both parts and print or store the summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()

    def balance(x: float) -> float:
        """Return the net force on the line through both bodies."""
        return x + float(gravity(np.array([x, 0.0, 0.0]))[0])

    points = {
        "L1": np.array([brentq(balance, 0.7, 0.95), 0.0, 0.0]),
        "L2": np.array([brentq(balance, 1.05, 1.3), 0.0, 0.0]),
        "L4": np.array([0.5 - MOON, 0.75**0.5, 0.0]),
    }
    summary = {"random_fields": random_fields(600)} | {
        name: libration_point(point) for name, point in points.items()
    }
    summary["L4_limits"] = triangular_limits()
    text = json.dumps(summary, indent=2)
    print(text)
    if options.output is not None:
        options.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
