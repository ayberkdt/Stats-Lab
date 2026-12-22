r"""One line for the least fuel along the Earth-Moon L2 family.

The least fuels are those of ``station_keeping_family.json``, found there by the full
recursion with a fix and a chance to burn every hour. Here the same orbits are built
again and the line ``K * (e-folds a year) * sigma`` is formed, ``sigma`` being the
forecast error right after a fix, in units of a burn at the cheapest place still to
come. Two means are stored: over the information clock, in which each fix counts by the
e-folds it takes from the variance, and over the time.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_family_line.py \
        --output benchmarks/results/station_keeping_family_line.json

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import station_keeping_bounds as study
from station_keeping_family import family
from station_keeping_hours import best_effect, build, left_noise
from station_keeping_one_line import K

STORED = Path(__file__).parent / "results" / "station_keeping_family.json"


def line(job: tuple) -> dict:
    """Return the line and its parts for one orbit."""
    q, period, row = job
    ratio, *scale = study.MOON
    start = np.array([q[0], 0.0, q[1], 0.0, q[2], 0.0])
    o = build(ratio, tuple(scale), start, period)
    grow = abs(o["grow"])
    before = left_noise(o)
    after = before - o["variance"]
    price = 1 / best_effect(o)
    price = np.r_[price[1:], price[0] * grow]  # a burn comes after the fix
    clock = 0.5 * np.log(before / after)  # adds up to ln(grow) in one revolution
    sigma = np.sqrt(after) * price
    floor = row["floor_m_s_year"]
    year = K * o["year"]
    return {
        "place": row["place"],
        "period_days": row["period_days"],
        "multiplier": float(o["grow"]),
        "e_folds_a_year": float(np.log(grow) * o["revolutions"]),
        "sigma_cm_s": float(sigma.mean() * o["scale"][1] * 100),
        "clock_over_ln_growth": float(clock.sum() / np.log(grow)),
        "floor_m_s_year": floor,
        "line_over_floor": float(year * (clock @ sigma) / floor),
        "line_over_floor_mean_in_time": float(
            year * np.log(grow) * sigma.mean() / floor
        ),
    }


def main() -> None:
    """Compute the line for all stored orbits with one growing mode."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    stored = json.loads(STORED.read_text(encoding="utf-8"))
    orbits = family()
    rows = [r for r in stored if r["growing_modes"] == 1 and r.get("floor_m_s_year")]
    jobs = [(*orbits[r["place"]], r) for r in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        found = list(pool.map(line, jobs))
    ratios = [r["line_over_floor"] for r in found]
    out = {"orbits": len(found), "least": min(ratios), "largest": max(ratios)}
    for row in found:
        print(json.dumps(row), flush=True)
    print(json.dumps(out))
    if args.output:
        text = json.dumps(out | {"rows": found}, indent=1)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
