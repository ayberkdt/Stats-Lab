r"""Fly the published Gateway study AAS 18-388 again, with errors in two frames.

The errors are those of its Table 2 for the uncrewed Gateway, all three sigma with a
normal size in a random direction: insertion 20 km and 20 cm/s, a new and independent
navigation error of 10 km and 10 cm/s at each burn, one desaturation of 3 cm/s a turn,
execution 1.42 mm/s and 1.5 %. Its Table 3 reports 1.95 m/s for 56 burns with a smallest
burn of 0.15 cm/s (1.6 skipped), and 1.84 m/s with one of 3 cm/s (25.7 skipped). Left
out: errors of sunlight and of the attitude. The model is the three-body problem, the
study used an ephemeris.

The study does not say in which frame the velocity error is given. An error ``dr`` of
the place and an independent error of the velocity mean different states in a turning
frame and in one that does not turn, as the two velocities differ by ``w x r``. So the
price of a kilometre differs: ``place_price``. Both readings are flown.

Four rules on the same noise: ``any`` and ``3 cm/s`` burn all of the asked burn above
the smallest burn, from the last fix alone; ``blended`` uses the earlier fixes as well
and burns all; ``shortened`` burns the blended value less the cut.

The part ``published`` of ``station_keeping_radio_year`` flies the turning frame only.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_published_replay.py \
        --output FILE

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from station_keeping_one_line import best_cut
from station_keeping_radio_year import FLOWN, TURNS_PER_YEAR, apolune, orbit, target, to

RULES = ("any", "3 cm/s", "blended", "shortened")
FRAMES = ("turning", "not turning")
PUBLISHED = {"any": (1.95, 1.6), "3 cm/s": (1.84, 25.7)}
SHIPS = 60
SEEDS = (1, 2)
SMALLEST = 0.15  # cm/s
FIX = (10 / 3, 10 / 3)  # km, cm/s
PUSH = 1.0  # cm/s


def place_price(frame: str) -> float:
    """Return the burn in cm/s that undoes one kilometre in the worst direction."""
    o = orbit()
    row = o["rows"][0] / np.linalg.norm(o["rows"][0][3:])
    place = row[:3].copy()
    if frame == "not turning":
        # The turning velocity is the other one less ``w x r``.
        place += [-row[4], row[3], 0.0]
    return float(np.linalg.norm(place) * o["cm_s"] / o["length"])


def least(frame: str) -> tuple[float, float, float]:
    """Return variance of a fix, the fuel of the law and the cut in forecast errors."""
    grow = abs(orbit()["grow"])
    fix = (FIX[0] ** 2 * place_price(frame) ** 2 + FIX[1] ** 2) / 3
    push, left = PUSH**2 / 3, fix
    for _ in range(200):
        ahead = grow**2 * left + push
        left = ahead * fix / (ahead + fix)
    cost, cut = best_cut(np.log(grow))
    size = np.sqrt(left + push / (grow**2 - 1))
    return fix, float(cost * size * TURNS_PER_YEAR / 100), cut


def fly(job: tuple[str, int]) -> list[list[list[float]]]:
    """Return yearly fuel in m/s and skipped burns of all ships for each rule."""
    frame, seed = job
    o = orbit()
    cm_s, grow = o["cm_s"], abs(o["grow"])
    fix, _, cut = least(frame)
    push = PUSH**2 / 3
    rng = np.random.default_rng(seed)
    rule = np.repeat(np.arange(4), SHIPS)

    def noise(size: float) -> np.ndarray:
        """Return vectors of normal size in a random direction, equal for all rules."""
        v = rng.standard_normal((3, SHIPS))
        v *= size * rng.standard_normal(SHIPS) / np.linalg.norm(v, axis=0)
        return np.tile(v, (1, 4))

    def state(km: float, speed: float) -> np.ndarray:
        """Return an error of the state in the turning frame."""
        e = np.vstack([noise(km / o["length"]), noise(speed / cm_s)])
        if frame == "not turning":
            e[3] += e[1]
            e[4] -= e[0]
        return e

    z = np.repeat(apolune(), 4 * SHIPS, 1) + state(20 / 3, 20 / 3)
    fuel, skipped = np.zeros(4 * SHIPS), np.zeros(4 * SHIPS)
    guess, var = np.zeros(4 * SHIPS), np.full(4, 1e3 * fix)
    for _ in range(FLOWN):
        burn = target(z + state(*FIX), 6)[0]
        size = np.linalg.norm(burn, axis=0) * cm_s
        way = burn * cm_s / np.maximum(size, 1e-30)
        # The growing direction hardly moves; fix its sign.
        sign = np.sign(way[0])
        way, seen = way * sign, -size * sign
        gain = var / (var + fix)
        guess += gain[rule] * (seen - guess)
        var = (1 - gain) * var
        ahead = cut * np.sqrt(var + push / (grow**2 - 1))
        plan = np.where(rule < 2, seen, guess)
        shorten = np.where(rule == 3, ahead[rule], 0.0)
        plan = -np.sign(plan) * np.maximum(np.abs(plan) - shorten, 0.0)
        floor = np.where(rule == 1, 3.0, SMALLEST)
        plan = np.where(np.abs(plan) < floor, 0.0, plan)
        spent = np.abs(plan)
        fuel += spent
        skipped += spent == 0
        z[3:] += way * plan / cm_s
        z[3:] += (spent > 0) * noise(0.142 / 3 / cm_s) + noise(0.005) * spent / cm_s
        guess = -grow * (guess + plan)
        wrong = [(0.005**2 * np.mean(spent[rule == i] ** 2)) for i in range(4)]
        var = grow**2 * (var + (np.array(wrong) + (0.142 / 3) ** 2) / 3) + push
        # By way of perilune: a ship just short of apolune would find it at once.
        z = to(to(z, "peri", 1)[0], "apo", 1)[0]
        z[3:] += noise(PUSH / cm_s)
    fuel *= TURNS_PER_YEAR / FLOWN / 100
    fuel[~np.isfinite(z[0])] = np.nan
    return [[fuel[rule == i].tolist(), skipped[rule == i].tolist()] for i in range(4)]


def main() -> None:
    """Fly both frames and store the mean fuels beside the published ones."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(frame, seed) for frame in FRAMES for seed in SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        flown = list(pool.map(fly, jobs))
    result = {"ships": SHIPS * len(SEEDS), "turns": FLOWN, "frames": {}}
    for frame in FRAMES:
        rules = {}
        for i, name in enumerate(RULES):
            runs = [f[i] for f, job in zip(flown, jobs, strict=True) if job[0] == frame]
            y = np.concatenate([r[0] for r in runs])
            kept = y[np.isfinite(y)]
            rules[name] = {
                "mean_m_s_year": float(kept.mean()),
                "standard_error": float(kept.std() / kept.size**0.5),
                "skipped": float(np.mean([r[1] for r in runs])),
                "lost": int(y.size - kept.size),
            }
            if name in PUBLISHED:
                rules[name]["published"] = PUBLISHED[name]
        result["frames"][frame] = {
            "place_price_cm_s_per_km": place_price(frame),
            "law_least_m_s_year": least(frame)[1],
            "rules": rules,
        }
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
