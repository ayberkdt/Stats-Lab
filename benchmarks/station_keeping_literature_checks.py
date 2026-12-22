r"""Published numbers found on 22 December 2026 against the model of this folder.

Nothing is fitted. Each source is a test of something else:

``orbit``: arXiv 2504.12470 gives the multipliers of its 9:2 orbit, Shrivastava and
Oguri (arXiv 2610.12906, Table 1) the start of theirs, with multipliers computed here.
The authors choose slightly different members of the family.

``ground``: Shimane, Ho, Di Cairano and Weiss (arXiv 2502.05013v2), burns at the true
anomaly 200 degrees with one, two or three pushes a turn. Its Table I has all errors,
Table II the errors of the filter before the burn for each axis, Tables III and IV the
yearly fuel. The size of a push is a normal number in a random direction there. So the
level of the fuel can be predicted, not only its ratios as in
``station_keeping_published_checks``. The sunlight error is taken as constant over a
turn; its direction is averaged over the month.

``optical``: Shimane, Berntorp, Di Cairano and Weiss (arXiv 2512.01182v4), burns at
apolune by the crossing targeter. Tables 6 and 7 draw a navigation error of 5 km (three
sigma) at each burn. The speed error is 3 cm/s in the text and in the captions, 5 cm/s
in Table 5, and it is not said if a size belongs to an axis or to the vector. All
readings are listed, each with the cost of burning everything, ``sqrt(2/pi) s`` a turn,
and with the least fuel. A reading under which a published rule needs less than the
least fuel cannot hold together with the floor. Table 8 flies with a filter whose errors
before the burn are given for each axis (Figure 16), so nothing is left to read there
but their correlation. The area of the ship is not given; ``with_sunlight`` adds the
error of the pressure of sunlight for the ship of ``ground``.

``edge``: the rule of cases 1C of the same paper, which burns only to the edge of the
tolerance on the speed at the 7th perilune (0.9 of 10, 20 and 30 m/s), flown here in the
three-body problem for both readings that are left, 96 ships, 60 turns, and by the line
model of one growing coordinate. Each burn sees a new fix, independent of the last.

``loiter``: Davis and others (IAC-24-C1.7.10, NTRS 20250009009), Case 1: burn at the
true anomaly 200 degrees, five pushes at perilune and one before the burn, time aimed at
with a tolerance of 15 minutes, 100 ships, 56 turns. Figure 9 has the yearly fuel and
the number of burns left out against the smallest burn, Figure 8 the fuel against the
place of the burn. The points were read from the page as an image, to about 0.02 m/s and
0.5 burns. Flown here in the three-body problem with
``station_keeping_two_burn_flight``, rule ``tolerant``. The study does not give the
places of the five pushes; here the three of that file carry the variance of five. The
speed error is read as there.

Left out: other bodies, the time between the last data and the burn; sunlight too in the
flights.

Usage::

    PYTHONPATH="src;benchmarks" python \\
        benchmarks/station_keeping_literature_checks.py \\
        --output benchmarks/results/station_keeping_literature_checks.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from station_keeping_one_line import best_cut
from station_keeping_published_checks import flow, prices
from station_keeping_radio_year import (
    SYNODIC_MONTH,
    TURNS_PER_YEAR,
    apolune,
    orbit,
    target,
    to,
)
from station_keeping_smallest_burn_flight import APOLUNE, EARLY, LATE
from station_keeping_two_burn_flight import fly_case

AXIS = 3**-0.5
HORIZON = 7
# Mass ratio, start (x, z, v_y) and period of arXiv 2610.12906, and its multipliers.
START = {
    "mu": 1.215058e-2,
    "x": 1.021337,
    "z": -0.181621,
    "speed": -0.101760,
    "period": 1.502088,
}
MULTIPLIERS = (-2.1783, -0.4591)  # arXiv 2504.12470, start not given there
# arXiv 2502.05013: pushes at these anomalies; errors of the filter, three sigma, km and
# cm/s in the turning frame; yearly fuel in m/s with predictive and crossing control.
GROUND = (
    ((0,), (0.924, 1.068, 0.635), (0.213, 0.700, 0.101), 1.0996, 1.1194),
    ((330, 0), (1.041, 1.311, 0.677), (0.222, 0.927, 0.119), 1.5348, 1.3576),
    ((330, 0, 30), (1.128, 1.492, 0.711), (0.228, 1.086, 0.133), 1.8683, 1.5529),
)
# Pressure of sunlight at one astronomical unit times reflection and area over mass,
# m/s^2, and the relative error (one sigma) of the product.
SUNLIGHT = 4.56e-6 * 2 * 315 / 17900
SUN_ERROR = float(np.hypot(0.30, 0.15) / 3)
EDGE = {0: 0.838773, 10: 1.055514, 20: 1.498774, 30: 1.941635}  # m/s: m/s a year
EDGE_TURNS = 60
EDGE_SHIPS = 96
# Yearly fuel in m/s: Table 6, cases 1A and 1B with a trigger of 10 m/s; Table 7, 2A.
OPTICAL = {"1A": 0.838773, "1B": 0.828235, "2A": 0.774864}
# Table 8 and Figure 16 (one sigma, km and cm/s, axes of the frame J2000).
PIPELINE = {"1B": 0.521766, "2A": 0.479092}
FILTER = ((1.265, 1.15, 0.67), (0.31, 0.385, 0.655))
# Smallest burn in cm/s: yearly fuel in m/s and burns left out of 56 (Case 1).
FIGURE_9 = {
    0: (1.33, 0.6),
    1: (1.24, 19.0),
    2: (1.29, 28.9),
    3: (1.43, 32.9),
    5: (1.70, 36.2),
    8: (2.07, 40.6),
    10: (2.35, 42.3),
    15: (3.02, 43.6),
}
# True anomaly: hours after perilune and yearly fuel (Figure 8, smallest burn 3 cm/s).
FIGURE_8 = {160: (EARLY, 1.05), 180: (APOLUNE, 1.72), 200: (LATE, 1.41)}
SHIPS_SEEDS = (1, 2)  # 48 ships each
TURNS = 56


def orbit_check() -> dict:
    """Return the multipliers from the published start and those of our orbit."""
    s = START
    begin = np.r_[s["x"], 0, s["z"], 0, s["speed"], 0, np.eye(6).ravel()]
    end = solve_ivp(
        lambda _, y: flow(s["mu"], y),
        (0, s["period"]),
        begin,
        method="DOP853",
        rtol=1e-12,
        atol=1e-13,
    ).y[:, -1]
    values = np.linalg.eigvals(end[6:].reshape(6, 6))
    real = sorted(v.real for v in values if abs(v.imag) < 1e-6 and v.real < 0)
    o = orbit()
    return {
        "published_2504_12470": MULTIPLIERS,
        "from_the_start_of_2610_12906": [float(v) for v in real],
        "gap_after_one_turn": float(np.linalg.norm(end[:6] - begin[:6])),
        "period_published": s["period"],
        "orbit_here": float(o["grow"]),
        "period_here": float(o["n"] * o["dt"] / 86400 / o["day"]),
    }


def spreads() -> tuple[np.ndarray, np.ndarray, float]:
    """Return the prices of place and speed errors at apolune and the growth.

    Prices in cm/s of the next asked burn for a kilometre and for a cm/s, along the
    axes of the frame that turns; the speed error is one of the frame that does not.
    """
    o = orbit()
    row = o["rows"][0]
    unit = np.linalg.norm(row[3:])
    still = row[:3] + [-row[4], row[3], 0]
    grow = abs(o["grow"])
    turning = row[:3] / unit * o["cm_s"] / o["length"] * grow
    return (
        np.array([turning, still / unit * o["cm_s"] / o["length"] * grow]),
        row[3:] / unit * grow,
        grow,
    )


def sunlight(step: int) -> float:
    """Return the spread in cm/s of the asked burn from the error of the sunlight.

    The burn is made at ``step`` of the turn; the pressure is off by a constant share
    from the burn before to this one. Root mean square over the direction of the Sun.
    """
    o = orbit()
    n, grow = o["n"], o["grow"]
    k = np.arange(step, step + n)
    rows = o["rows"][k % n, 3:] * (grow ** -(k // n).astype(float))[:, None]
    turn = 2 * np.pi / SYNODIC_MONTH * o["dt"] * np.arange(n)
    parts = [(rows[:, 0] * np.cos(turn)).sum(), (rows[:, 0] * np.sin(turn)).sum()]
    parts += [(rows[:, 1] * np.cos(turn)).sum(), (rows[:, 1] * np.sin(turn)).sum()]
    # Sun along (cos(a - turn), sin(a - turn)), mean over a.
    first = parts[0] - parts[3]
    second = parts[1] + parts[2]
    size = np.hypot(first, second) * 2**-0.5
    here = np.linalg.norm(o["rows"][step, 3:]) / abs(grow)
    return float(size * o["dt"] * SUNLIGHT * SUN_ERROR * 100 / here)


def ground() -> list[dict]:
    """Return the predicted level of the fuel for one, two and three pushes a turn."""
    o, p = orbit(), prices()
    n, grow = o["n"], abs(o["grow"])
    step = int(round(o["perilune"] + 0.5 + LATE * 3600 / o["dt"]))
    # A push at phase f after apolune, in units of a burn at the next burn place.
    here = np.linalg.norm(o["rows"][step % n, 3:])
    here *= grow ** (-(step // n)) / np.linalg.norm(o["rows"][0, 3:])
    row = o["rows"][step % n]
    row = row / np.linalg.norm(row[3:])
    km = row[:3] * o["cm_s"] / o["length"]
    out = []
    for angles, place, speed, predictive, crossing in GROUND:
        at = [np.argmin(np.abs((p["anomaly"] - a + 180) % 360 - 180)) for a in angles]
        pushes = AXIS / 3 * np.linalg.norm(p["speed"][at]) / here
        known = np.r_[km * place, row[3:] * speed] * np.sqrt(grow**2 - 1) / 3
        burn = grow * AXIS * 0.142 / 3
        sun = sunlight(step % n)
        parts = {
            "pushes": float(pushes),
            "filter": float(np.linalg.norm(known)),
            "filter, all parts add": float(np.abs(known).sum()),
            "sunlight": sun,
        }
        s = np.linalg.norm([pushes, parts["filter"], burn, sun])
        most = np.linalg.norm([pushes, parts["filter, all parts add"], burn, sun])
        whole, least = yearly(float(s), grow)
        out.append(
            {
                "pushes_at": angles,
                "spread_cm_s": parts,
                "burn_everything": whole,
                "burn_everything_at_most": yearly(float(most), grow)[0],
                "least": least,
                "published_predictive": predictive,
                "published_crossing": crossing,
                "crossing_over_burn_everything": crossing / whole,
            }
        )
    return out


def yearly(s: float, grow: float) -> tuple[float, float]:
    """Return the yearly fuel in m/s of burning everything and the least."""
    year = TURNS_PER_YEAR / 100
    least = best_cut(np.log(grow))[0] / np.sqrt(grow**2 - 1)
    return float((2 / np.pi) ** 0.5 * s * year), float(least * s * year)


def fresh_fixes(sigma: float, push: float, grow: float) -> tuple[float, float]:
    """Return the yearly fuel in m/s if each burn sees a new, independent fix.

    ``sigma`` is the error of the fix in the asked burn, ``push`` the disturbance of a
    turn. Burning all of the raw fix pays for the fix before and for this one. The least
    fuel belongs to the best filter, whose estimate moves less than a raw fix.
    """
    ahead = 1.0
    for _ in range(500):
        after = ahead * sigma**2 / (ahead + sigma**2)
        ahead = grow**2 * after + push**2
    after = ahead * sigma**2 / (ahead + sigma**2)
    whole = yearly(float(np.sqrt((grow**2 + 1) * sigma**2 + push**2)), grow)[0]
    return whole, yearly(float(np.sqrt(ahead - after)), grow)[1]


def optical() -> dict:
    """Return all readings of the drawn errors and the flight with the filter."""
    place, speed, grow = spreads()
    sun = sunlight(0)
    out = []
    for frame, price in zip(("turning", "not turning"), place, strict=True):
        for size in (3.0, 5.0):
            for reading, share in (("vector", AXIS), ("axis", 1.0)):
                s = share / 3 * np.hypot(5 * np.linalg.norm(price) / grow, size)
                whole, least = fresh_fixes(s, 0.0, grow)
                lit = fresh_fixes(s, sun, grow)
                out.append(
                    {
                        "frame_of_the_speed_error": frame,
                        "speed_error_cm_s": size,
                        "size_of": reading,
                        "burn_everything": whole,
                        "least": least,
                        "with_sunlight": lit,
                        "lowest_published_over_least": min(OPTICAL.values()) / least,
                    }
                )
    # The filter works in the frame that does not turn. Only the direction of the
    # Moon in it is unknown here, so the two axes of the plane are averaged.
    km, cm = (np.array(v) for v in FILTER)
    km = np.array([np.hypot(*km[:2]) * 2**-0.5] * 2 + [km[2]])
    cm = np.array([np.hypot(*cm[:2]) * 2**-0.5] * 2 + [cm[2]])
    # The estimate moves by the part of the old error that the new fixes remove.
    parts = np.r_[place[1] * km, speed * cm] * np.sqrt(1 - grow**-2.0)
    cases = {
        "independent": np.linalg.norm(parts),
        "at most (all parts add)": np.abs(parts).sum(),
    }
    return {
        "drawn": {"published": OPTICAL, "readings": out},
        "with_a_filter": {
            "published": PIPELINE,
            **{
                name: dict(
                    zip(("burn_everything", "least"), yearly(s, grow), strict=True)
                )
                for name, s in cases.items()
            },
        },
    }


def edge_cuts() -> dict:
    """Return the cut in cm/s that belongs to the edge of each tolerance."""
    o = orbit()
    start = apolune()
    e = 1e-7
    moved = np.repeat(start, 4, 1)
    moved[3:, 1:] += e * np.eye(3)
    vx = to(moved, "peri", HORIZON)[0][3]
    gain = float(np.linalg.norm(vx[1:] - vx[0]) / e)  # m/s for each m/s of the burn
    return {
        "m_s_at_perilune_for_1_cm_s": gain / 100,
        "cuts": {t: 0.9 * t / gain * 100 for t in EDGE},
        "check_v_x_of_the_orbit_m_s": float(vx[0] * o["speed"]),
    }


def reading_errors(rng: np.random.Generator, frame: str, ships: int) -> np.ndarray:
    """Return errors of place and speed, without units, of a random direction each."""
    o = orbit()

    def error(size: float) -> np.ndarray:
        way = rng.standard_normal((3, ships))
        size = size * rng.standard_normal(ships)
        return size * way / np.linalg.norm(way, axis=0)

    off = error(5 / 3 / o["length"])
    speed = error(1 / o["cm_s"])
    if frame == "not turning":
        speed = speed - np.array([-off[1], off[0], 0 * off[0]])
    return np.concatenate([off, speed])


def turn(z: np.ndarray) -> np.ndarray:
    """Fly from one apolune to the next.

    The perilune comes first on purpose: a ship with a small outward speed at the start
    is still before its apolune, and the search for an apolune alone would end there
    without a turn.
    """
    return to(to(z, "peri", 1)[0], "apo", 1)[0]


def edge_flight(job: tuple[str, float]) -> list[float]:
    """Fly one cut for one reading of the speed error; the noise is the same for all."""
    frame, cut = job
    o = orbit()
    rng = np.random.default_rng(1)
    z = np.repeat(apolune(), EDGE_SHIPS, 1)
    fuel = np.zeros(EDGE_SHIPS)
    for _ in range(EDGE_TURNS):
        asked = target(z + reading_errors(rng, frame, EDGE_SHIPS), HORIZON)[0]
        size = np.linalg.norm(asked, axis=0)
        burn = asked * np.maximum(1 - cut / o["cm_s"] / size, 0)
        size = np.linalg.norm(burn, axis=0)
        fuel += size
        z[3:] += burn * (1 + 0.01 * rng.standard_normal(EDGE_SHIPS))
        z[3:] += size * rng.standard_normal((3, EDGE_SHIPS)) * np.pi / 360 * AXIS
        z = turn(z)
    return (fuel * o["speed"] * TURNS_PER_YEAR / EDGE_TURNS).tolist()


def edge_line(frame: str, cut: float, ships: int = 20_000) -> float:
    """Return the yearly fuel in m/s of the same rule for one growing coordinate."""
    o = orbit()
    grow, row = o["grow"], o["rows"][0] / np.linalg.norm(o["rows"][0, 3:])
    rng = np.random.default_rng(2)
    x = np.zeros(ships)
    fuel = 0.0
    for _ in range(EDGE_TURNS):
        asked = x + row @ reading_errors(rng, frame, ships) * o["cm_s"]
        burn = np.sign(asked) * np.maximum(np.abs(asked) - cut, 0)
        fuel += float(np.abs(burn).mean())
        x = grow * (x - burn)
    return fuel * TURNS_PER_YEAR / EDGE_TURNS / 100


def edge(workers: int) -> dict:
    """Return the fuel of burns to the edge of a tolerance, flown and by the line."""
    place, _, grow = spreads()
    known = edge_cuts()
    frames = ("turning", "not turning")
    jobs = [(f, known["cuts"][t]) for f in frames for t in EDGE]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for (frame, cut), y in zip(jobs, pool.map(edge_flight, jobs), strict=True):
            tolerance = list(EDGE)[len(rows) % len(EDGE)]
            size = np.linalg.norm(place[frames.index(frame)]) / grow
            sigma = AXIS / 3 * float(np.hypot(5 * size, 3))
            row = {
                "frame_of_the_speed_error": frame,
                "tolerance_m_s": tolerance,
                "cut_cm_s": cut,
                "line": edge_line(frame, cut),
                "least": fresh_fixes(sigma, 0.0, grow)[1],
                "flown": float(np.mean(y)),
                "standard_error": float(np.std(y) / len(y) ** 0.5),
                "published": EDGE[tolerance],
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    return {**known, "cases": rows}


def fly(job: tuple[float, float, int]) -> dict:
    """Fly Case 1 of the loiter study with one place, smallest burn and seed."""
    hours, smallest, seed = job
    return fly_case(
        hours,
        "tolerant",
        0.3,
        seed,
        smallest=smallest,
        turns=TURNS,
        near_push=(5 / 3) ** 0.5,
        last_push=1.0,
    )


def loiter(workers: int) -> dict:
    """Return the flown fuels and shares of idle turns beside the published ones."""
    cases = [(200, LATE, float(m), *v) for m, v in FIGURE_9.items()]
    cases += [(a, h, 3.0, fuel, None) for a, (h, fuel) in FIGURE_8.items() if a != 200]
    jobs = [(h, m, seed) for _, h, m, *_ in cases for seed in SHIPS_SEEDS]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        flown = pool.map(fly, jobs)
        for angle, _, m, fuel, idle in cases:
            runs = [next(flown) for _ in SHIPS_SEEDS]
            mine = np.concatenate([r["fuel"] for r in runs]) * TURNS_PER_YEAR / TURNS
            rest = np.concatenate([r["idle"] for r in runs])
            row = {
                "true_anomaly": angle,
                "smallest_burn_cm_s": m,
                "published_m_s_year": fuel,
                "flown_m_s_year": float(mine.mean()),
                "standard_error": float(mine.std() / mine.size**0.5),
                "published_over_flown": float(fuel / mine.mean()),
                "published_left_out": None if idle is None else idle / TURNS,
                "flown_left_out": float(rest.mean()),
                "largest_time_error_min": float(
                    np.concatenate([r["worst"] for r in runs]).mean()
                ),
                "lost": int(sum(r["lost"].sum() for r in runs)),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    return {"ships": 48 * len(SHIPS_SEEDS), "turns": TURNS, "cases": rows}


def main() -> None:
    """Run the three comparisons and store them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", choices=["computed", "edge", "loiter"])
    args = parser.parse_args()
    result = {}
    if args.only in (None, "computed"):
        result = {"orbit": orbit_check(), "ground": ground(), "optical": optical()}
        print(json.dumps(result, indent=1), flush=True)
    if args.only in (None, "edge"):
        result["edge"] = edge(args.workers)
    if args.only in (None, "loiter"):
        result["loiter"] = loiter(args.workers)
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
