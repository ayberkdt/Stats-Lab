"""How far the numbers of the station-keeping study depend on their grids.

Six tables: the time between fixes with the same information per hour and with the same
error per fix; the tolerance of the integration against the enclosed values; the cells
of the value function; the steps of the integration in the ephemeris model; the effect
of the part across on the coordinates that neither grow nor fade; and the choice of its
size and direction. The knots of the proved bounds are in the record of
``station_keeping_verified_orbit``.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_convergence.py \
        --kernel de440s.bsp --output FILE

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import station_keeping_bounds as study
import station_keeping_ephemeris as sky
import station_keeping_fair as fair
from station_keeping_hours import POSITION, PUSH, VELOCITY, build, hourly, least_fuel
from station_keeping_periodic_impulses import NAMES, allowed, checked, solve

HALO = "Earth-Moon L2 halo"
# From station_keeping_verified_orbit: the enclosed multiplier.
GROW = 1194.36351613069163916


def centre(name: str) -> dict:
    """Return how strongly a part across acts on the four neutral coordinates.

    They are measured in units of the noise of one revolution. The numbers are for one
    chance per day and 1 m/s at a right angle to the best direction of the growing mode:
    the least effect over all states if the best chance is used, and in the mean of all.
    """
    o = hourly(name)
    length, speed, _ = o["scale"]
    d = np.diag([length] * 3 + [speed] * 3)
    steps, jumps = d @ o["steps"] @ np.linalg.inv(d), d @ o["jumps"] @ d
    back = [np.eye(6)]
    for a in steps:
        back.append(back[-1] @ np.linalg.inv(a))
    whole = np.linalg.inv(back[-1])
    keep = np.eye(6)
    left = {}
    for side, m in (("left", whole.T), ("right", whole)):
        w, v = np.linalg.eig(m)
        left[side] = [v[:, f(np.abs(w))].real for f in (np.argmax, np.argmin)]
    for p, r in zip(left["left"], left["right"], strict=True):
        keep = keep - np.outer(r, p) / (p @ r)
    grow = left["left"][0]
    maps = []
    for k in np.flatnonzero(allowed(o, 24)):
        aim = grow @ back[k][:, 3:]
        aim /= np.linalg.norm(aim)
        maps.append(keep @ back[k][:, 3:] @ (np.eye(3) - np.outer(aim, aim)))
    noise = sum(
        keep @ back[k + 1] @ jumps[k] @ back[k + 1].T @ keep.T for k in range(o["n"])
    )
    base = np.linalg.svd(sum(a @ a.T for a in maps))[0][:, :4]
    unit = np.linalg.inv(np.linalg.cholesky(base.T @ noise @ base)) @ base.T
    z = np.random.default_rng(0).standard_normal((4000, 4))
    z /= np.linalg.norm(z, axis=1)[:, None]
    size = np.array([np.linalg.norm(z @ unit @ a, axis=1) for a in maps])
    return {
        "orbit": name,
        "least_at_the_best_chance": float(size.max(0).min()),
        "least_in_the_mean": float(size.mean(0).min()),
    }


def across(job: tuple[float, float]) -> dict:
    """Fly the impulse rule with a share and a direction of the part across."""
    fair.DIRECTION, share = job
    row = fair.fly((HALO, 24, 1.0, "impulse rule and side part", share, 60, 1))
    kept = ("fuel_m_s_year", "rms_km", "rms_km_last_part")
    return {"weight": job[0], "share": share, **{k: row[k] for k in kept}}


def main() -> None:
    """Compute the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kernel")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out: dict = {"fixes": [], "cells": [], "ephemeris": []}
    ratio, *scale = study.MOON
    start, period = study.closed(HALO)
    for hours in (0.5, 1.0, 2.0, 4.0):
        row = {"hours_between_fixes": hours}
        for name, share in (("same_information", hours**-0.5), ("same_error", 1.0)):
            errors = (POSITION * share, VELOCITY * share, PUSH)
            row[name] = least_fuel(build(ratio, scale, start, period, hours, errors))[
                "fuel"
            ]
        out["fixes"].append(row)
    o = hourly(HALO)
    out["multiplier"] = {
        "float": o["grow"],
        "enclosed": GROW,
        "ratio_less_one": o["grow"] / GROW - 1,
    }
    out["knots"] = {k: least_fuel(o, k)["fuel"] for k in (80, 160, 320)}
    act = allowed(o, 24)
    for cells in (80, 160, 320):
        for small in (1.0, 10.0):
            law = solve(o, act, small * 1e-3, 0.0, cells)
            low = checked(o, law)["floor"]
            out["cells"].append(
                {
                    "cells": cells,
                    "smallest_mm_s": small,
                    "floor": low,
                    "recursion": law["fuel"],
                }
            )
    out["centre"] = [centre(name) for name in NAMES]
    with ProcessPoolExecutor(4) as pool:
        jobs = [(w, s) for w in (1.0, 1e2, 1e4, 1e6) for s in (0.0, 0.2, 0.4, 0.8)]
        out["across"] = list(pool.map(across, jobs))
    if args.kernel:
        ref = sky.reference(args.kernel, 3)
        z = ref["states"][:1]
        fine = sky.go(ref["sky"], 0.0, z, 86400.0, 24 * 48)
        for parts in (1, 3, 6, 12):
            end = sky.go(ref["sky"], 0.0, z, 86400.0, 24 * parts)
            gap = np.linalg.norm((end - fine)[0, :3])
            out["ephemeris"].append(
                {"steps_per_hour": parts, "error_after_a_day_km": float(gap)}
            )
    print(json.dumps(out, indent=1))
    if args.output:
        args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
