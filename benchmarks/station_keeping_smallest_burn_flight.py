r"""Published phase control on the 9:2 near-Moon orbit against a turned smallest burn.

The orbit is that of ``station_keeping_radio_year``, in the restricted three-body
problem. Every ship makes at most one burn a turn, a fixed time after perilune.

Rule ``study`` follows Davis, Khoury and Howell (NTRS 20200000733) and Davis et al.
(NTRS 20220010495): the burn aims at the crossing velocity and at a share ``W`` of the
error of the perilune time ``H`` turns ahead, and is left out if it is smaller than
``m``. Rule ``turned`` takes the asked burn ``a`` of the crossing targeter and the cut
``t`` of ``station_keeping_one_line``. If ``a >= t + m / 2`` it takes away ``a`` for
``a <= m`` and ``max(a - t, m)`` above. The burn has at least the size ``m``. What is
left of it is turned at right angles: first along the speed, for the phase by the
numbers of ``station_keeping_phase`` with ``N`` turns, then along the third direction,
which changes neither the growing part nor the energy.

Settings, all errors three sigma, a normal size in a random direction, the velocity
error in the frame that does not turn (the reading of
``station_keeping_published_replay``, not changed here): ``2020`` navigation 1 km and 1
cm/s, ``2022`` 1.5 km and 0.8 cm/s; both have pushes of 1 cm/s at the true anomalies
330, 0 and 30 degrees and one before the burn, and burn errors of 1.5 %, 1 degree and
1.42 mm/s. ``apolune`` is the row for 3200 km and 6.5 turns of Muralidharan and Howell
(AAS 20-642): 1 km and 1 cm/s, a burn error of 0.03 cm/s, no pushes.

Left out: the tolerances of the targets, sunlight, other bodies, the ephemeris, and
the error of the measured perilune time.

Usage::

    PYTHONPATH="src;benchmarks" python \
        benchmarks/station_keeping_smallest_burn_flight.py \
        --output benchmarks/results/station_keeping_smallest_burn_flight.json

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from station_keeping_one_line import best_cut
from station_keeping_phase import jacobi, period_response
from station_keeping_radio_year import TURNS_PER_YEAR, apolune, orbit, target, to
from station_keeping_shortened_flight import forward

GAP = 0.292  # hours from perilune to the true anomaly of 30 degrees
AXIS = 3**-0.5
EARLY_LOOK = 3.0  # hours before the mean passage at which the search for it begins
TURNS = 112
SHIPS = 60
SEEDS = (1, 2)
SETTINGS = {
    "2020": {"place": 1.0, "speed": 1.0, "push": 1.0, "fixed": 0.142},
    "2022": {"place": 1.5, "speed": 0.8, "push": 1.0, "fixed": 0.142},
    "apolune": {"place": 1.0, "speed": 1.0, "push": 0.0, "fixed": 0.03},
}
# Hours after perilune of the true anomalies 160, 180 and 200 degrees.
EARLY, APOLUNE, LATE = 26.4, 78.7, 131.1
# name, setting, hours of the burns in turn, rule, smallest burn, control of the phase
# (shares W in turn, or the number N), turns H, published fuel in m/s a year.
CASES = (
    ("2020 no phase", "2020", (APOLUNE,), "study", 3.0, (0.0,), 6.5, 0.87),
    ("2020 phase", "2020", (APOLUNE, EARLY), "study", 3.0, (0.0, 0.3), 6.5, 0.98),
    ("2022 phase", "2022", (LATE,), "study", 3.0, (0.3,), 6.2, 1.25),
    ("apolune no phase", "apolune", (APOLUNE,), "study", 0.0, (0.0,), 6.5, 0.16),
    ("apolune phase", "apolune", (APOLUNE,), "study", 0.0, (1.0,), 6.5, 0.31),
    ("2022 early, study", "2022", (EARLY,), "study", 3.0, (0.3,), 6.2, None),
    ("2022 late, turned", "2022", (LATE,), "turned", 3.0, 4.0, None, None),
    ("2022 early, turned", "2022", (EARLY,), "turned", 3.0, 5.0, None, None),
    ("2022 late, study, 1", "2022", (LATE,), "study", 1.0, (0.3,), 6.2, None),
    ("2022 early, study, 1", "2022", (EARLY,), "study", 1.0, (0.3,), 6.2, None),
    ("2022 late, turned, 1", "2022", (LATE,), "turned", 1.0, 4.0, None, None),
    ("2022 early, turned, 1", "2022", (EARLY,), "turned", 1.0, 5.0, None, None),
    ("2020 early, turned", "2020", (EARLY,), "turned", 3.0, 5.0, None, None),
)


def cut_at(hours: float, setting: dict) -> float:
    """Return the cut in cm/s for a burn the given hours after perilune."""
    o = orbit()
    n, grow, rows = o["n"], abs(o["grow"]), o["rows"]
    size = np.linalg.norm(rows[:, 3:], axis=1)
    # The passage lies in the middle between two steps.
    step = int(round(o["perilune"] + 0.5 + hours * 3600 / o["dt"]))
    row = rows[step % n]
    place = np.linalg.norm(row[:3] + [-row[4], row[3], 0]) / size[step % n]
    place *= o["cm_s"] / o["length"]
    here = size[step % n] * grow ** (-(step // n))
    near = [size[o["perilune"] + i] / here for i in (0, 1, 1)]
    parts = [
        grow * place * setting["place"] / 3,
        grow * setting["speed"] / 3,
        grow * setting["fixed"] / 3,
        setting["push"] / 3,
        *(setting["push"] / 3 * p for p in near),
    ]
    spread = np.linalg.norm(parts) * AXIS
    return float(best_cut(np.log(grow))[1] * spread / np.sqrt(grow**2 - 1))


def turned_burn(
    a: np.ndarray, m: float, cut: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return if there is a burn, what it takes away and what is left of ``m``."""
    go = a >= cut + m / 2
    effect = np.where(a <= m, a, np.maximum(a - cut, m))
    return go, effect, np.sqrt(np.maximum(m * m - effect * effect, 0))


def fly(job: tuple[int, int]) -> dict:
    """Fly one case with one seed and return the numbers of all ships."""
    index, seed = job
    _, name, hours, rule, smallest, phase_rule, ahead, _ = CASES[index]
    setting = SETTINGS[name]
    o = orbit()
    cm_s, length, day = o["cm_s"], o["length"], o["day"] * 24
    peri = to(apolune(), "peri", 1)[0]
    whole = to(peri, "peri", 1)[1][0]
    reference = jacobi(peri)[0]
    gap, look = GAP / day, EARLY_LOOK / day
    waits = [h / day for h in hours]
    slopes = [period_response(forward(peri, w), w)[1] for w in waits]
    cuts = [cut_at(h, setting) / cm_s for h in hours]
    m = smallest / cm_s
    rng = np.random.default_rng(seed)

    def error(size: float) -> np.ndarray:
        """Return vectors of a normal size in a random direction."""
        way = rng.standard_normal((3, SHIPS))
        return size * rng.standard_normal(SHIPS) * way / np.linalg.norm(way, axis=0)

    z = np.repeat(peri, SHIPS, 1)
    push = setting["push"] / 3 / cm_s
    passed, phase = np.zeros(SHIPS), np.zeros(SHIPS)
    fuel, idle, phases = np.zeros(SHIPS), np.zeros(SHIPS), []
    for turn in range(TURNS):
        i = turn % len(hours)
        z = forward(z, gap)
        z[3:] += error(push)
        z = forward(z, waits[i] - gap)
        z[3:] += error(push)
        # What the ground believes.
        off = error(setting["place"] / 3 / length)
        known = z.copy()
        known[:3] += off
        known[3:] += error(setting["speed"] / 3 / cm_s)
        known[3:] -= np.array([-off[1], off[0], 0 * off[0]])

        asked = target(known, 6)[0]
        a = np.linalg.norm(asked, axis=0)
        way = asked / a
        speed = known[3:]
        side = speed - (speed * way).sum(0) * way
        along = np.linalg.norm(side, axis=0)
        side /= along
        go, effect, room = turned_burn(a, m, cuts[i])
        if rule == "study":
            effect = a
        after = known.copy()
        after[3:] += way * effect
        period = (jacobi(after) - reference) * slopes[i]
        if rule == "study":
            wanted = -phase_rule[i] * (period + phase / ahead)
        else:
            wanted = -(2**0.5 / phase_rule) * period - phase / phase_rule**2
        amount = wanted / slopes[i] / (-2 * along)
        burn = way * effect + side * amount
        if rule == "study":
            go = np.linalg.norm(burn, axis=0) >= m
        else:
            third = np.cross(way.T, side.T).T
            rest = np.sqrt(np.maximum(room**2 - amount**2, 0))
            burn += third * rest * (1 if turn % 2 else -1)
        burn = burn * go
        size = np.linalg.norm(burn, axis=0)
        fuel += size
        idle += ~go
        if setting["push"]:
            z[3:] += burn * 0.005 * rng.standard_normal(SHIPS)
            z[3:] += size * rng.standard_normal((3, SHIPS)) * np.pi / 540 * AXIS
        z[3:] += burn + go * error(setting["fixed"] / 3 / cm_s)

        # A period may be shorter than the mean one by more than ``gap``.
        z = forward(z, whole - waits[i] - look)
        left = to(z, "peri", 1)[1] - gap
        z = forward(z, left)
        z[3:] += error(push)
        z, took = to(z, "peri", 1)
        passed += whole - look + left + took
        phase = (passed - (turn + 1) * whole) * day
        phases.append(phase.copy())
        z[3:] += error(push)
    return {
        "fuel": fuel * o["speed"] * TURNS_PER_YEAR / TURNS,
        "idle": idle / TURNS,
        "phases": np.array(phases),
        "lost": ~np.isfinite(z).all(0),
        "cuts": [c * cm_s for c in cuts],
    }


def numbers(runs: list[dict]) -> dict:
    """Return the numbers of one case over all seeds."""
    keep = ~np.concatenate([r["lost"] for r in runs])
    fuel = np.concatenate([r["fuel"] for r in runs])[keep]
    phases = np.concatenate([r["phases"] for r in runs], 1)[:, keep]
    return {
        "cuts_cm_s": runs[0]["cuts"],
        "fuel_m_s_year": float(fuel.mean()),
        "standard_error": float(fuel.std() / fuel.size**0.5),
        "least_and_largest": [float(fuel.min()), float(fuel.max())],
        "turns_without_burn": float(np.concatenate([r["idle"] for r in runs]).mean()),
        "phase_rms_second_half_h": float(np.sqrt((phases[TURNS // 2 :] ** 2).mean())),
        "largest_phase_error_h": float(np.abs(phases).max()),
        "lost": int((~keep).sum()),
    }


def main() -> None:
    """Fly all cases and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    jobs = [(i, seed) for i in range(len(CASES)) for seed in SEEDS]
    out = []
    with ProcessPoolExecutor(args.workers) as pool:
        flown = pool.map(fly, jobs)
        for name, setting, hours, rule, smallest, control, _, known in CASES:
            row = {
                "case": name,
                "setting": setting,
                "burn_hours": list(hours),
                "rule": rule,
                "smallest_cm_s": smallest,
                "phase_control": control,
                "published_m_s_year": known,
                **numbers([next(flown) for _ in SEEDS]),
            }
            out.append(row)
            print(json.dumps(row), flush=True)
    if args.output:
        text = json.dumps(
            {"ships": SHIPS, "seeds": SEEDS, "turns": TURNS, "cases": out}, indent=1
        )
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
