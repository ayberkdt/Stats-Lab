r"""Published yearly fuels of the 9:2 near-Moon orbit against the growing mode alone.

Nothing is fitted. A push or an error of position is worth its projection on the
growing mode, in units of a burn at the next burn place (``price``). If the deviation
at a burn is a normal number of standard deviation ``s`` that does not depend on the
last one, burning all of it costs ``sqrt(2/pi) s`` a turn. The least fuel for the same
noise is ``C s / sqrt(lambda^2 - 1)`` with ``C`` of ``station_keeping_one_line``.

``halokeeping``: Monte Carlo and linear results of the independent package
HaloKeeping.jl (H. Alshammari, github.com/OrbitAR7/HaloKeeping.jl, file
``results/summary.md`` at commits 9e6b38c, 7c8830e and a42bd63, December 2026). Its
orbit has the same period and perilune (6.5624 days, 3249.3 km). Its burn is computed
from the true state and the ship is then moved by the navigation error; one sigma a
third of the sizes, for each axis; desaturations at the phases 0.48, 0.50, 0.52 and
0.98 of the turn. ``by_burn_phase``: navigation error of 1 km and 1 cm/s only, with the
burn at eleven places of the turn.

``desaturations``: arXiv 2502.05013v2 (Shimane, Ho, Di Cairano, Weiss), Tables III and
IV: one, two or three desaturations a turn near the true anomalies 0, then 330 and 0,
then 330, 0 and 30 degrees (the order of the cases is read from the layout of Table I).
From the first two costs and the prices of the pushes follows the third, if the squares
of the fuels add.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_published_checks.py \
        --output FILE

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from station_keeping_one_line import best_cut
from station_keeping_radio_year import TURNS_PER_YEAR, orbit

HALO = {
    "navigation 1 km and 1 cm/s, crossing": 0.3548,
    "navigation 1 km and 1 cm/s, best tuned linear rule": 0.312,
    "position 1.5 km": 0.2267,
    "velocity 0.8 cm/s": 0.2538,
    "four desaturations 1 cm/s": 0.7542,
    "gateway, all errors, crossing": 0.8324,
    "gateway, all errors, best tuned linear rule": 0.732,
}
# Navigation errors of 1 km and 1 cm/s only, crossing rule, burn at this phase after
# apolune ("x-axis crossing against tuned LQ by burn phase", linear).
BY_PHASE = {
    0.0: 0.3548,
    0.1: 0.3529,
    0.2: 0.3522,
    0.3: 0.3557,
    0.4: 0.3962,
    0.45: 0.5765,
    0.55: 0.5653,
    0.6: 0.3997,
    0.7: 0.3671,
    0.8: 0.3610,
    0.9: 0.3575,
}
SHIMANE = {"SKMPC": (109.96, 153.48, 186.83), "XAC": (111.94, 135.76, 155.29)}


def flow(mu: float, y: np.ndarray) -> np.ndarray:
    """Return the rates of the state and of its transition matrix."""
    x, v = y[:3], y[3:6]
    earth, moon = x + [mu, 0, 0], x - [1 - mu, 0, 0]
    far, near = np.linalg.norm(earth), np.linalg.norm(moon)
    a, b = (1 - mu) / far**3, mu / near**3
    pull = -a * earth - b * moon + [x[0] + 2 * v[1], x[1] - 2 * v[0], 0]
    jac = np.zeros((6, 6))
    jac[:3, 3:] = np.eye(3)
    jac[3:, :3] = (
        np.diag([1.0, 1.0, 0.0])
        - (a + b) * np.eye(3)
        + 3 * a * np.outer(earth, earth) / far**2
        + 3 * b * np.outer(moon, moon) / near**2
    )
    jac[3, 4], jac[4, 3] = 2, -2
    return np.concatenate([v, pull, (jac @ y[6:].reshape(6, 6)).ravel()])


def prices() -> dict:
    """Return the size of the growing row along the orbit, finely around perilune."""
    o = orbit()
    unit = o["day"] * 86400
    length = o["n"] * o["dt"] / unit
    times = np.linspace(0, length, 8001)
    start = np.concatenate([o["states"][0], np.eye(6).ravel()])
    y = solve_ivp(
        lambda _, s: flow(o["mu"], s),
        (0, length),
        start,
        method="DOP853",
        rtol=1e-11,
        atol=1e-12,
        t_eval=times,
    ).y
    first = o["rows"][0]
    row = np.array([first @ np.linalg.inv(p.reshape(6, 6)) for p in y[6:].T])
    moon = y[:3].T - [1 - o["mu"], 0, 0]
    distance = np.linalg.norm(moon, axis=1)
    low = int(np.argmin(distance))
    normal = np.cross(moon[low], y[3:6, low] + np.cross([0, 0, 1], moon[low]))
    one = moon[low] / distance[low]
    two = np.cross(normal / np.linalg.norm(normal), one)
    return {
        "phase": times / length,
        "anomaly": np.degrees(np.arctan2(moon @ two, moon @ one)) % 360,
        # Relative to a velocity change at the start of the turn (apolune).
        "speed": np.linalg.norm(row[:, 3:], axis=1) / np.linalg.norm(first[3:]),
        "place_over_speed": np.linalg.norm(row[:, :3], axis=1)
        / np.linalg.norm(row[:, 3:], axis=1),
        "perilune_km": float(distance[low] * o["length"]),
        "closure": float(np.linalg.norm(y[:6, -1] - o["states"][0])),
    }


def by_phase(p: dict, phase: float) -> float:
    """Return the yearly cost of 1 km and 1 cm/s if each turn burns at this phase."""
    o = orbit()
    ratio = np.interp(phase, p["phase"], p["place_over_speed"])
    per_km = ratio * o["speed"] / o["length"] * 100
    size = abs(o["grow"]) * np.hypot(1, per_km) / 3
    return (2 / np.pi) ** 0.5 * size * TURNS_PER_YEAR / 100


def halokeeping(p: dict) -> dict:
    """Compare with HaloKeeping.jl: burns at apolune, sizes 3 sigma per axis."""
    o = orbit()
    grow = abs(o["grow"])
    # A year in units of a burn each turn: cm/s a turn to m/s a year.
    year = TURNS_PER_YEAR / 100
    first = o["rows"][0]
    ratio = np.linalg.norm(first[:3]) / np.linalg.norm(first[3:])
    per_km = ratio * o["speed"] / o["length"] * 100
    push = np.interp([0.48, 0.50, 0.52, 0.98], p["phase"], p["speed"]) * grow
    zero = (2 / np.pi) ** 0.5
    least = best_cut(np.log(grow))[0] / np.sqrt(grow**2 - 1)
    # Standard deviations at the next burn, cm/s.
    position = grow * 1.5 / 3 * per_km
    velocity = grow * 0.8 / 3
    kicks = np.linalg.norm(push) / 3
    low = grow * np.hypot(1, per_km) / 3
    total = np.sqrt(position**2 + velocity**2 + kicks**2)
    predicted = {
        "navigation 1 km and 1 cm/s, crossing": zero * low,
        "navigation 1 km and 1 cm/s, best tuned linear rule": least * low,
        "position 1.5 km": zero * position,
        "velocity 0.8 cm/s": zero * velocity,
        "four desaturations 1 cm/s": zero * kicks,
        "gateway, all errors, crossing": zero * total,
        "gateway, all errors, best tuned linear rule": least * total,
    }
    out = {}
    for name, value in predicted.items():
        kind = "floor" if "tuned" in name else "burn to zero"
        out[name] = {
            "published": HALO[name],
            kind: float(value * year),
            "published_over_this": float(HALO[name] / (value * year)),
        }
    return {
        "push_prices_at_the_next_burn": [float(v) for v in push],
        "position_price_cm_s_per_km": float(per_km),
        "cases": out,
        "by_burn_phase": [
            {
                "phase": phase,
                "published": value,
                "burn to zero": float(cost),
                "published_over_this": float(value / cost),
            }
            for phase, value in BY_PHASE.items()
            for cost in [by_phase(p, phase)]
        ],
    }


def desaturations(p: dict) -> dict:
    """Predict the cost with three desaturations from those with one and two."""
    squares = {}
    for angle in (330, 0, 30):
        at = int(np.argmin(np.abs((p["anomaly"] - angle + 180) % 360 - 180)))
        squares[angle] = float(p["speed"][at] ** 2)
    ratio = squares[30] / squares[330]
    out = {"square_of_price_30_over_330": ratio}
    for name, (one, two, three) in SHIMANE.items():
        guess = (two**2 + ratio * (two**2 - one**2)) ** 0.5
        out[name] = {
            "published_cm_s": [one, two, three],
            "third_predicted": float(guess),
            "predicted_over_published": float(guess / three),
        }
    return out


def main() -> None:
    """Run both comparisons and store them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    p = prices()
    result = {
        "perilune_km": p["perilune_km"],
        "closure": p["closure"],
        "growth": orbit()["grow"],
        "halokeeping": halokeeping(p),
        "desaturations": desaturations(p),
    }
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
