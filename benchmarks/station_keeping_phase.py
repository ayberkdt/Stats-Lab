r"""Holding the phase on the 9:2 near-Moon orbit with a sideways part of the burn.

The orbit is that of ``station_keeping_radio_year``, in the restricted three-body
problem. The errors are the Gateway set of ``station_keeping_shortened_flight``:
navigation 1.5 km and 0.8 cm/s, four desaturations of 1 cm/s a turn (3.15 h before
perilune, at it, 3.15 h after, and at the burn), execution 1.5 %, 1 degree and
1.42 mm/s, all three sigma and for each axis. The burn is computed from the state and
the ship is then moved by the navigation error.

One burn a turn is made a given number of hours after the crossing near perilune. It
has two parts. The first is the burn of the crossing targeter, shortened by the cut.
The second is at right angles to the first, along the rest of the direction of the
speed. It changes the energy and so the period. Two numbers steer it: ``phi``, the
error in hours of the last perilune passage against the timetable, and ``p``, the error
of the period in hours a turn, from the Jacobi constant after the first part times
``dT/dJ``. The wanted change of the period is ``-(sqrt(2) / N) p - phi / N^2``, where
``N`` is a number of turns. ``N = 0`` means no control of the phase. The rule
``always`` gives the sideways part in every turn, ``only`` in the turns in which the
asked burn is larger than the cut. All rules of one hour and seed fly on the same noise.

The fuel of the growing part alone is counted before the smallest burn is applied.

Left out: errors of sunlight and of insertion, errors of the measured time of perilune,
the last desaturation is given at the burn and not 3.15 h before it, other bodies and
the ephemeris.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_phase.py \
        --output benchmarks/results/station_keeping_phase.json

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from station_keeping_one_line import best_cut
from station_keeping_radio_year import (
    FLOWN,
    TURNS_PER_YEAR,
    apolune,
    orbit,
    target,
    to,
)
from station_keeping_shortened_flight import SMALLEST, forward

HOURS = (16, 26, 44, 78)  # of the burn after perilune
SEEDS = (1, 2)
SHIPS = 30
# Turns N of the control of the phase and the turns with a sideways part.
RULES = (
    (0, "always"),
    (20, "always"),
    (10, "always"),
    (5, "always"),
    (20, "only"),
    (10, "only"),
    (5, "only"),
)
TRIAL = 0.3  # cm/s, sideways burn that measures dT/dJ
TRIAL_TURNS = 8


def jacobi(z: np.ndarray) -> np.ndarray:
    """Return the Jacobi constants of states, one column each."""
    mu = orbit()["mu"]
    x, y, height = z[:3]
    far = np.sqrt((x + mu) ** 2 + y * y + height * height)
    near = np.sqrt((x - 1 + mu) ** 2 + y * y + height * height)
    pull = 2 * (1 - mu) / far + 2 * mu / near
    return x * x + y * y + pull - (z[3:] ** 2).sum(0)


def cut_of_burn(hours: float) -> tuple[float, float, float]:
    """Return the cut in cm/s, the law and the fuel for burning all in m/s a year.

    The forecast error of the asked burn is expressed at the next burn.
    """
    o = orbit()
    n, cm_s, grow = o["n"], o["cm_s"], abs(o["grow"])
    peri = o["perilune"]
    step = int(round(peri + hours * 3600 / o["dt"]))
    speed_price = np.linalg.norm(o["rows"][:, 3:], axis=1)

    def price(k: int) -> float:
        """Return the price of a push at step ``k``, counted from the first turn."""
        return speed_price[k % n] * grow ** (-(k // n))

    place = np.linalg.norm(o["rows"][step % n][:3]) / speed_price[step % n]
    parts = [grow * 0.5 * place * cm_s / o["length"]]
    parts += [grow * 0.8 / 3, grow * 0.142 / 3]
    parts += [price(k) / price(step) / 3 for k in (peri - 3, peri, peri + 3)]
    parts += [1 / 3]
    sigma = np.linalg.norm(parts)
    factor, band = best_cut(np.log(grow))
    size = sigma / np.sqrt(grow**2 - 1)
    year = TURNS_PER_YEAR / 100
    cut = band * size / cm_s
    law = factor * size * year
    burn_all = (2 / np.pi) ** 0.5 * sigma * year
    return float(cut), float(law), float(burn_all)


def period_response(start: np.ndarray, wait: float) -> tuple[float, float]:
    """Return the period change a turn per cm/s sideways, in hours, and ``dT/dJ``.

    Two ships leave the burn place with opposite sideways burns, fly without noise
    under the whole burn of the targeter, and their passage times are compared.
    ``wait`` is the time from perilune to the burn.
    """
    o = orbit()
    hours = o["day"] * 24
    way = target(start, 6)[1][:, 0]
    speed = start[3:, 0]
    side = speed - (speed @ way) * way
    side /= np.linalg.norm(side)
    z = np.repeat(start, 2, 1)
    size = TRIAL / o["cm_s"]
    z[3:, 0] += side * size
    z[3:, 1] -= side * size
    change = jacobi(z) - jacobi(start)
    passed = np.zeros(2)
    lead = []
    for _ in range(TRIAL_TURNS):
        z[3:] += target(z, 6)[0]
        z, took = to(z, "peri", 1)
        passed += took
        lead.append((passed[0] - passed[1]) * hours / 2)
        z = forward(z, wait)
    # The first turn is left out of the slope.
    slope = (lead[-1] - lead[0]) / (TRIAL_TURNS - 1)
    return float(slope / TRIAL), float(slope / change[0])


def fly(job: tuple[int, int]) -> dict:
    """Fly all rules of one burn hour and seed and return the numbers of all ships."""
    burn_hours, seed = job
    o = orbit()
    cm_s, length = o["cm_s"], o["length"]
    hours = o["day"] * 24  # hours in the unit of time
    cut, law, burn_all = cut_of_burn(burn_hours)
    at_perilune = to(apolune(), "peri", 1)[0]
    whole = to(at_perilune, "peri", 1)[1][0]
    gap = 0.02 * whole
    wait = burn_hours / hours
    start = forward(at_perilune, wait)
    response, dt_dj = period_response(start, wait)
    reference = jacobi(start)[0]

    count = len(RULES)
    rule = np.repeat(np.arange(count), SHIPS)
    turns_n = np.array([n for n, _ in RULES])[rule]
    only = np.array([kind == "only" for _, kind in RULES])[rule]
    rng = np.random.default_rng(seed)
    z = np.repeat(start, count * SHIPS, 1)
    passed = np.zeros(count * SHIPS)
    fuel = np.zeros(count * SHIPS)
    growing = np.zeros(count * SHIPS)
    idle = np.zeros(count * SHIPS)
    phase = np.zeros(count * SHIPS)
    phases = []

    def noise(size: float) -> np.ndarray:
        """Return the same normal vectors for all rules."""
        return size * np.tile(rng.standard_normal((3, SHIPS)), (1, count))

    def push() -> None:
        z[3:] += noise(1 / 3 / cm_s)

    for turn in range(FLOWN):
        asked = target(z, 6)[0]
        size = np.linalg.norm(asked, axis=0)
        way = asked / np.maximum(size, 1e-30)
        main = asked * (np.maximum(size - cut, 0) / np.maximum(size, 1e-30))

        speed = z[3:]
        side = speed - (speed * way).sum(0) * way
        along = np.linalg.norm(side, axis=0)
        side /= along
        after = z.copy()
        after[3:] += main
        period = (jacobi(after) - reference) * dt_dj  # hours a turn
        wanted = np.where(
            turns_n > 0,
            -(2**0.5 / np.maximum(turns_n, 1)) * period
            - phase / np.maximum(turns_n, 1) ** 2,
            0.0,
        )
        # A sideways burn s changes the Jacobi constant by -2 (speed . side) s.
        amount = wanted / dt_dj / (-2 * along)
        amount = np.where(only & (size <= cut), 0.0, amount)

        burn = main + side * amount
        size = np.linalg.norm(burn, axis=0)
        burn = np.where(size * cm_s > SMALLEST, burn, 0.0)
        size = np.linalg.norm(burn, axis=0)
        fuel += size
        growing += np.linalg.norm(main, axis=0)
        idle += size == 0
        z[3:] += burn * (1 + noise(0.005)[0])
        z[3:] += (size > 0) * noise(0.142 / 3 / cm_s) + size * noise(np.pi / 540)
        z[:3] += noise(0.5 / length)
        z[3:] += noise(0.8 / 3 / cm_s)

        z = forward(z, whole - wait - gap)
        push()
        z, took = to(z, "peri", 1)
        passed += whole - gap + took
        phase = (passed - (turn + 1) * whole) * hours
        push()
        z = forward(z, gap)
        push()
        z = forward(z, wait - gap)
        push()
        phases.append(phase.copy())

    year = o["speed"] * TURNS_PER_YEAR / FLOWN
    ships = {
        "fuel": fuel * year,
        "growing": growing * year,
        "idle": idle,
        "phases": np.array(phases),
        "kept": np.isfinite(fuel) & np.isfinite(growing) & np.isfinite(z).all(0),
    }
    return {
        "burn_hours": burn_hours,
        "seed": seed,
        "speed_at_burn_m_s": float(np.linalg.norm(start[3:, 0]) * o["speed"]),
        "period_change_h_per_turn_per_cm_s": response,
        "dt_dj_h_per_turn": dt_dj,
        "law_m_s_year": law,
        "burn_all_m_s_year": burn_all,
        "rules": [
            {key: value[..., rule == i] for key, value in ships.items()}
            for i in range(count)
        ],
    }


def numbers(ships: list[dict]) -> dict:
    """Return the numbers of one rule over the ships of one or more runs."""
    kept = np.concatenate([s["kept"] for s in ships])
    fuel = np.concatenate([s["fuel"] for s in ships])[kept]
    growing = np.concatenate([s["growing"] for s in ships])[kept]
    idle = np.concatenate([s["idle"] for s in ships])[kept]
    phases = np.concatenate([s["phases"] for s in ships], axis=1)[:, kept]
    return {
        "fuel_m_s_year": float(fuel.mean()),
        "standard_error": float(fuel.std() / fuel.size**0.5),
        "growing_part_m_s_year": float(growing.mean()),
        "phase_rms_second_half_h": float(np.sqrt((phases[FLOWN // 2 :] ** 2).mean())),
        "largest_phase_error_h": float(np.abs(phases).max()),
        "turns_without_burn": float(idle.mean()),
        "lost": int((~kept).sum()),
    }


def hour_numbers(runs: list[dict]) -> dict:
    """Return the numbers of one burn hour, pooled and for each seed."""
    shared = (
        "burn_hours",
        "speed_at_burn_m_s",
        "period_change_h_per_turn_per_cm_s",
        "dt_dj_h_per_turn",
        "law_m_s_year",
        "burn_all_m_s_year",
    )
    out = {key: runs[0][key] for key in shared}
    out["rules"] = []
    for i, (turns_n, kind) in enumerate(RULES):
        row = {"turns_n": turns_n, "sideways": kind}
        row.update(numbers([run["rules"][i] for run in runs]))
        row["seeds"] = {str(run["seed"]): numbers([run["rules"][i]]) for run in runs}
        out["rules"].append(row)
    return out


def main() -> None:
    """Fly all burn hours and seeds and store the numbers of each rule."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    jobs = [(hours, seed) for hours in HOURS for seed in SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        flown = list(pool.map(fly, jobs))
    result = {
        "ships_of_each_seed": SHIPS,
        "seeds": list(SEEDS),
        "turns": FLOWN,
        "hours": [
            hour_numbers([run for run in flown if run["burn_hours"] == hours])
            for hours in HOURS
        ],
    }
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
