r"""The turned burn against the newest published phase control of the 9:2 orbit.

Sanaga, Park, Girard and Howell (AAS 26-789, 2026) fly 192 ships for 400 turns with the
present scheme of the Gateway studies (one burn, crossing velocity and a share of the
time error) and with their own (two burns planned, one made, a tuned share of the null
space). Here the same errors, number of turns and measures are used: the total fuel and
the mean over the ships of the largest error of the perilune time.

Errors, three sigma: navigation 1.5 km and 0.8 cm/s, pushes of 1 cm/s at the true
anomalies 340, 350 and 10 degrees, burn 1.5 %, 1 degree and 1.42 mm/s. No burn below
3 cm/s. The reading of the errors is that of ``station_keeping_smallest_burn_flight``,
from which the rules come too: ``study`` is the present scheme, ``turned`` the shortened
burn with the numbers of ``station_keeping_phase``. ``either`` is ``turned`` with one
more occasion to burn: the sideways part alone reaches the smallest burn.
``tolerant`` is ``study`` with the tolerance of the published targeter: it stops as soon
as the time at the seventh perilune is within 15 minutes of the weighted aim, so nothing
is done about the phase until the time error there is 15 / 0.3 = 50 minutes.

Left out: the error of insertion and the model: the study flies in a quasi-periodic
four-body model, this file in the three-body problem.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_two_burn_flight.py \
        --output benchmarks/results/station_keeping_two_burn_flight.json

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from station_keeping_phase import jacobi, period_response
from station_keeping_radio_year import apolune, orbit, target, to
from station_keeping_shortened_flight import forward
from station_keeping_smallest_burn_flight import (
    AXIS,
    EARLY,
    EARLY_LOOK,
    LATE,
    cut_at,
    turned_burn,
)

TURNS = 400
SHIPS = 48
SEEDS = (1, 2, 3, 4)
SMALLEST = 3.0  # cm/s
AHEAD = 6.2  # turns from the burn to the perilune whose time is aimed at
TOLERANCE = 0.25  # hours, of that time
# ``cut_at`` has a push before the burn, which this study does not have.
SETTING = {"place": 1.5, "speed": 0.8, "push": 1.0, "fixed": 0.142}
ANOMALIES = (10.0, 20.0)  # degrees from perilune, 350 and 340 lie before it
# Hours after perilune, rule, control of the phase (W or N), published fuel in m/s and
# largest time error in minutes (Table 2 there; the best two-burn rule beside it).
CASES = (
    (LATE, "study", 0.3),
    (LATE, "turned", 6.0),
    (LATE, "turned", 4.0),
    (LATE, "turned", 3.0),
    (EARLY, "study", 0.3),
    (EARLY, "turned", 6.0),
    (EARLY, "turned", 4.0),
    (EARLY, "turned", 3.0),
    (LATE, "either", 8.0),
    (LATE, "either", 6.0),
    (LATE, "either", 4.0),
    (EARLY, "either", 8.0),
    (EARLY, "either", 6.0),
    (EARLY, "either", 4.0),
    (LATE, "tolerant", 0.3),
)
PUBLISHED = {
    "present scheme, 200 degrees": [8.72, 51.22],
    "two burns, 200 degrees, sixth perilune": [8.59, 19.87],
    "two burns, 200 degrees, seventh perilune": [8.77, 22.12],
    "two burns, 200 degrees, fifth perilune, 2 minutes": [9.64, 10.42],
}


def hours_to(degrees: float) -> float:
    """Return the hours from perilune to a true anomaly, seen from the Moon."""
    o = orbit()
    peri = to(apolune(), "peri", 1)[0]
    moon = np.array([1 - o["mu"], 0, 0])[:, None]
    first = (peri[:3] - moon)[:, 0]
    low, high = 0.0, 1.0
    for _ in range(40):
        mid = (low + high) / 2
        z = forward(peri, mid / (o["day"] * 24))
        # The frame turns by a hundredth of a degree in this time.
        now = (z[:3] - moon)[:, 0]
        c = first @ now / np.linalg.norm(first) / np.linalg.norm(now)
        low, high = (mid, high) if np.degrees(np.arccos(c)) < degrees else (low, mid)
    return low


def fly(job: tuple[int, int]) -> dict:
    """Fly one case with one seed and return fuel and time errors of all ships."""
    index, seed = job
    return fly_case(*CASES[index], seed)


def fly_case(
    hours: float,
    rule: str,
    control: float,
    seed: int,
    *,
    smallest: float = SMALLEST,
    turns: int = TURNS,
    near_push: float = 1.0,
    last_push: float = 0.0,
) -> dict:
    """Fly one rule, with other settings than those of the study if they are given.

    ``near_push`` is the size of the pushes at perilune, ``last_push`` that of one more
    push right before the burn, which the ground does not know of; both three sigma in
    cm/s.
    """
    o = orbit()
    cm_s, length, day = o["cm_s"], o["length"], o["day"] * 24
    peri = to(apolune(), "peri", 1)[0]
    whole = to(peri, "peri", 1)[1][0]
    reference = jacobi(peri)[0]
    near, far = (hours_to(a) / day for a in ANOMALIES)
    look, wait = EARLY_LOOK / day, hours / day
    slope = period_response(forward(peri, wait), wait)[1]
    cut, m = cut_at(hours, SETTING) / cm_s, smallest / cm_s
    rng = np.random.default_rng(seed)

    def error(size: float) -> np.ndarray:
        """Return vectors of a normal size in a random direction."""
        way = rng.standard_normal((3, SHIPS))
        return size * rng.standard_normal(SHIPS) * way / np.linalg.norm(way, axis=0)

    z = np.repeat(peri, SHIPS, 1)
    push = near_push / 3 / cm_s
    passed, phase = np.zeros(SHIPS), np.zeros(SHIPS)
    fuel, worst, idle = np.zeros(SHIPS), np.zeros(SHIPS), np.zeros(SHIPS)
    for turn in range(turns):
        z = forward(z, near)
        z[3:] += error(push)
        z = forward(z, wait - near)
        off = error(SETTING["place"] / 3 / length)
        known = z.copy()
        known[:3] += off
        known[3:] += error(SETTING["speed"] / 3 / cm_s)
        known[3:] -= np.array([-off[1], off[0], 0 * off[0]])
        if last_push:
            z[3:] += error(last_push / 3 / cm_s)

        asked = target(known, 6)[0]
        a = np.linalg.norm(asked, axis=0)
        way = asked / a
        side = known[3:] - (known[3:] * way).sum(0) * way
        along = np.linalg.norm(side, axis=0)
        side /= along
        go, effect, room = turned_burn(a, m, cut)
        study = rule in ("study", "tolerant")
        if study:
            effect = a
        after = known.copy()
        after[3:] += way * effect
        period = (jacobi(after) - reference) * slope
        if study:
            wanted = -control * (period + phase / AHEAD)
            if rule == "tolerant":
                wanted = wanted * (np.abs(wanted) * AHEAD > TOLERANCE)
        else:
            wanted = -(2**0.5 / control) * period - phase / control**2
        amount = wanted / slope / (-2 * along)
        if rule == "either":
            late = ~go & (np.abs(amount) >= m)
            effect = np.where(late, np.maximum(a - cut, 0), effect)
            room = np.where(late, 0, room)
            go = go | late
        burn = way * effect + side * amount
        if study:
            go = np.linalg.norm(burn, axis=0) >= m
        else:
            third = np.cross(way.T, side.T).T
            rest = np.sqrt(np.maximum(room**2 - amount**2, 0))
            burn += third * rest * (1 if turn % 2 else -1)
        burn = burn * go
        size = np.linalg.norm(burn, axis=0)
        fuel += size
        idle += ~go
        z[3:] += burn * (1 + 0.005 * rng.standard_normal(SHIPS))
        z[3:] += size * rng.standard_normal((3, SHIPS)) * np.pi / 540 * AXIS
        z[3:] += go * error(SETTING["fixed"] / 3 / cm_s)

        z = forward(z, whole - wait - look)
        left = to(z, "peri", 1)[1] - far
        z = forward(z, left)
        z[3:] += error(push)
        z = forward(z, far - near)
        z[3:] += error(push)
        z, took = to(z, "peri", 1)
        passed += whole - look + left + far - near + took
        phase = (passed - (turn + 1) * whole) * day
        worst = np.maximum(worst, np.abs(phase))
    return {
        "fuel": fuel * o["speed"],
        "worst": worst * 60,
        "idle": idle / turns,
        "lost": ~np.isfinite(z).all(0),
    }


def main() -> None:
    """Fly all cases and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", help="fly one rule and keep the stored others")
    args = parser.parse_args()
    out, chosen = [], range(len(CASES))
    if args.only:
        stored = json.loads(args.output.read_text(encoding="utf-8"))["cases"]
        out = [row for row in stored if row["rule"] != args.only]
        chosen = [i for i in chosen if CASES[i][1] == args.only]
    with ProcessPoolExecutor(args.workers) as pool:
        flown = pool.map(fly, [(i, s) for i in chosen for s in SEEDS])
        for hours, rule, control in (CASES[i] for i in chosen):
            runs = [next(flown) for _ in SEEDS]
            keep = ~np.concatenate([r["lost"] for r in runs])
            fuel, worst, idle = (
                np.concatenate([r[k] for r in runs])[keep]
                for k in ("fuel", "worst", "idle")
            )
            row = {
                "hours_after_perilune": hours,
                "rule": rule,
                "phase_control": control,
                "fuel_m_s": float(fuel.mean()),
                "standard_error": float(fuel.std() / fuel.size**0.5),
                "largest_time_error_min": float(worst.mean()),
                "turns_without_burn": float(idle.mean()),
                "lost": int((~keep).sum()),
            }
            out.append(row)
            print(json.dumps(row), flush=True)
    if args.output:
        text = json.dumps(
            {
                "ships": SHIPS * len(SEEDS),
                "turns": TURNS,
                "published_fuel_m_s_and_largest_time_error_min": PUBLISHED,
                "cases": out,
            },
            indent=1,
        )
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
