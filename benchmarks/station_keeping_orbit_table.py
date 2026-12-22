r"""Predict the published yearly fuels of six near-Moon orbits from the growing mode.

Table 4 of Guzzetti, Zimovan, Howell and Davis (AAS 17-395) gives the mean yearly fuel
of the crossing targeter for six orbits with a perilune radius of 2100 to 6500 km, for a
quiet and for a noisy ship (500 runs of 50 turns in an ephemeris model). The errors are
those of its Section on error models and Tables 1 and 2: orbit determination 1 km and
1 cm/s (three sigma), a burn error of 0.03 cm/s; for the noisy ship also pushes of
fixed size in a random direction, 0.0835 cm/s every 10 minutes, 0.0020 every 70 minutes,
0.0698 every 3.2 hours and 0.188 every 3 hours.

Here each orbit is computed in the restricted three-body problem. A push at any time is
worth its projection on the growing mode, in units of the burn at the next apolune
(``price``). All of the asked burn is made at each apolune, so the yearly fuel is
``sqrt(2/pi) s`` a turn with the standard deviation ``s`` of the asked burn. Nothing is
fitted. *Assumptions:* an error has a normal size in a random direction, and the
velocity error is given in the frame that does not turn; both were taken over from the
replay of AAS 18-388. The frame agrees with the paper, whose states are in J2000. Its
equation 14 reads like an error for each axis, which would raise the quiet ship by
``sqrt(3)``, far above the table and with the least fuel above it too.

The error of the orbit enters once a turn: by steps 5 to 8 of the algorithm in the paper
the burn is computed from the true state, then the error is added to the state. Were it
an error of knowledge, new at each burn, the quiet ship would need
``sqrt(growth**2 + 1) / growth`` times as much (``new_fix``).

``above_smallest`` leaves out burns below 0.15 cm/s, as the paper does. Left out here:
errors of the pressure of sunlight, the share of the burn error that grows with the
burn, and the ephemeris.

``least`` is the least fuel for the same errors by ``station_keeping_one_line``.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_orbit_table.py \
        --output FILE

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from station_keeping_one_line import best_cut
from station_keeping_radio_year import motion, orbit
from station_keeping_trigger import mean_fuel

# Perilune radius in km: published yearly fuel in m/s, quiet and noisy.
PUBLISHED = {
    3200: (0.19, 1.26),
    2100: (0.13, 1.10),
    4500: (0.21, 1.41),
    5000: (0.22, 1.45),
    5960: (0.22, 1.54),
    6500: (0.22, 1.56),
}
# Size in cm/s and hours between two pushes of the noisy ship.
PUSHES = ((0.083480, 1 / 6), (0.0020043, 70 / 60), (0.069751, 3.2), (0.18840, 3.0))
ACCURACY = {"method": "DOP853", "rtol": 1e-12, "atol": 1e-13}
AXIS = 3**-0.5  # one axis of a vector in a random direction
POINTS = 2000
SMALLEST = 0.15  # cm/s


def rates(_: float, s: np.ndarray) -> np.ndarray:
    """Return the rates of a state and of its transition matrix."""
    mu = orbit()["mu"]
    flow = motion(s[:6][:, None])[:, 0]
    far = s[:3] + [mu, 0, 0]
    near = s[:3] - [1 - mu, 0, 0]
    a, b = np.linalg.norm(far), np.linalg.norm(near)
    gradient = np.diag([1.0, 1.0, 0.0])
    gradient -= ((1 - mu) / a**3 + mu / b**3) * np.eye(3)
    gradient += 3 * (1 - mu) / a**5 * np.outer(far, far)
    gradient += 3 * mu / b**5 * np.outer(near, near)
    whole = np.zeros((6, 6))
    whole[:3, 3:] = np.eye(3)
    whole[3:, :3] = gradient
    whole[3, 4], whole[4, 3] = 2, -2
    return np.r_[flow, (whole @ s[6:].reshape(6, 6)).ravel()]


def half_turn(s: np.ndarray) -> tuple[float, np.ndarray]:
    """Fly from perilune to the crossing of ``y = 0`` near apolune."""

    def crossing(_: float, q: np.ndarray) -> float:
        return q[1]

    crossing.terminal = True
    begin = np.r_[s, np.eye(6).ravel()]
    away = solve_ivp(rates, (0, 0.05), begin, **ACCURACY).y[:, -1]
    rest = solve_ivp(rates, (0.05, 3), away, events=crossing, **ACCURACY)
    return rest.t[-1], rest.y[:, -1]


def close(guess: np.ndarray, low: float) -> tuple[np.ndarray, float]:
    """Return ``x, z, v_y`` at perilune and the period for a perilune radius."""
    mu = orbit()["mu"]
    p = guess.copy()
    for _ in range(30):
        time, end = half_turn(np.array([p[0], 0, p[1], 0, p[2], 0]))
        flow = rates(0, end)[:6]
        phi = end[6:].reshape(6, 6)[:, [0, 2, 4]]
        # The slopes at the crossing, whose time moves as well.
        slope = phi - np.outer(flow, phi[1]) / flow[1]
        r = np.hypot(p[0] - 1 + mu, p[1])
        miss = np.array([end[3], end[5], r - low])
        turn = np.array([(p[0] - 1 + mu) / r, p[1] / r, 0])
        move = np.linalg.solve(np.array([slope[3], slope[5], turn]), -miss)
        p += move * min(1.0, 0.02 / np.abs(move).max())
        if np.abs(miss).max() < 1e-11:
            return p, 2 * time
    raise RuntimeError("the orbit did not close")


def reference() -> np.ndarray:
    """Return ``x, z, v_y`` at perilune of the 9:2 orbit."""
    o = orbit()

    def crossing(_: float, q: np.ndarray) -> float:
        return q[1]

    begin = np.r_[o["states"][0], np.eye(6).ravel()]
    found = solve_ivp(rates, (0, 2), begin, events=crossing, **ACCURACY).y_events[0]
    moon = np.array([1 - o["mu"], 0, 0])
    near = [q for q in found if np.linalg.norm(q[:3] - moon) * o["length"] < 5000][0]
    return near[[0, 2, 4]]


def prices(p: np.ndarray, period: float) -> dict:
    """Return the multiplier, the price of a kilometre and the mean squared price.

    ``row`` at a time gives the growing coordinate of a deviation at that time. The
    turn runs from apolune to apolune.
    """
    o = orbit()
    w = np.linspace(0, 1, POINTS + 1)
    # Close together near perilune.
    t = period * (w - 0.95 * np.sin(2 * np.pi * w) / (2 * np.pi))
    begin = np.r_[p[0], 0, p[1], 0, p[2], 0, np.eye(6).ravel()]
    flown = solve_ivp(rates, (0, period), begin, t_eval=t, **ACCURACY).y
    maps = flown[6:].T.reshape(-1, 6, 6)
    values, vectors = np.linalg.eig(maps[-1].T)
    i = np.argmax(np.abs(values))
    grow, first = float(values[i].real), vectors[:, i].real
    rows = np.array([np.linalg.solve(m.T, first) for m in maps])
    half = POINTS // 2
    unit = np.linalg.norm(rows[half, 3:])
    size = np.linalg.norm(rows[:, 3:], axis=1) / unit
    place = rows[half, :3] + [-rows[half, 4], rows[half, 3], 0]
    # From one apolune over perilune to the next one, in units of the burn there.
    price = np.r_[size[half:-1] * abs(grow), size[: half + 1]]
    hours = np.r_[t[half:-1], t[: half + 1] + period] * o["day"] * 24
    return {
        "multiplier": grow,
        "place": float(np.linalg.norm(place) / unit * o["cm_s"] / o["length"]),
        "squared": float(np.trapezoid(price**2, hours)),
        "hours": float(period * o["day"] * 24),
    }


def predict(p: dict) -> dict:
    """Return the yearly fuels in m/s for the quiet and the noisy ship."""
    grow = abs(p["multiplier"])
    fix = np.hypot(p["place"] / 3, 1 / 3) * AXIS
    quiet = grow * np.hypot(fix, 0.03 * AXIS)
    noise = sum((size * AXIS) ** 2 / gap for size, gap in PUSHES) * p["squared"]
    turns = 365.25 * 24 / p["hours"]
    least = best_cut(np.log(grow))[0] / np.sqrt(grow**2 - 1)
    out = {}
    for name, s in (("quiet", quiet), ("noisy", np.hypot(quiet, noise**0.5))):
        sigma = s / np.sqrt(grow**2 - 1)
        b = SMALLEST / sigma
        above = mean_fuel(grow, lambda a, b=b: np.where(a > b, a, 0.0), b) * sigma
        out[name] = {
            "burn_all": float((2 / np.pi) ** 0.5 * s * turns / 100),
            "above_smallest": float(above * turns / 100),
            "new_fix": float((2 / np.pi) ** 0.5 * np.hypot(s, fix) * turns / 100),
            "least": float(least * s * turns / 100),
        }
    return out


def main() -> None:
    """Compute the six orbits and compare with the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    o = orbit()
    known = reference()
    start = np.hypot(known[0] - 1 + o["mu"], known[1]) * o["length"]
    out = []
    for radius, published in PUBLISHED.items():
        p = known
        steps = max(2, int(abs(radius - start) / 100) + 1)
        for low in np.linspace(start, radius, steps)[1:]:
            p, period = close(p, low / o["length"])
        price = prices(p, period)
        found = predict(price)
        row = {
            "perilune_km": radius,
            "period_days": price["hours"] / 24,
            "multiplier": price["multiplier"],
            "place_price_cm_s_per_km": price["place"],
        }
        for name, value in zip(("quiet", "noisy"), published, strict=True):
            row[name] = {
                "published": value,
                **found[name],
                "predicted_over_published": found[name]["burn_all"] / value,
                "above_smallest_over_published": found[name]["above_smallest"] / value,
            }
        out.append(row)
        print(json.dumps(row), flush=True)
    if args.output:
        text = json.dumps({"orbits": out}, indent=1) + "\n"
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
