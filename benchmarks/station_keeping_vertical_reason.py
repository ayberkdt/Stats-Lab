r"""Why the shortened burn does not help on the vertical orbits.

The rule of the study is derived for one growing coordinate. ``multipliers`` are those
of one revolution for the eight orbits of ``station_keeping_vertical``: seven have two
growing parts, L1 1113 has one and four that neither grow nor fall. ``linear`` flies the
errors of that study through the linear maps of two orbits (no other force, no
nonlinearity), 62 revolutions: the regulator, the regulator with the part along the
fastest growing direction shortened by the rule, and only that part, whole or shortened.
The other parts are then free: a second growing part runs away within three
revolutions, the others walk at random.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_vertical_reason.py \
        --output benchmarks/results/station_keeping_vertical_reason.json

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from station_keeping_rule import OVERSHOOT, reach
from station_keeping_vertical import (
    CM_S,
    DAY,
    LENGTH,
    ORBITS,
    PLACE,
    SPEED,
    chances,
    gains,
    orbit,
)

SHIPS, TURNS = 400, 62
EXAMPLES = (1, 3)  # L1 1036 and L1 1113
LOST = 20000.0  # km


def multipliers(job: tuple[int, int, float]) -> dict:
    """Return the sizes of the multipliers of one revolution, the largest first."""
    point, number, days = job
    whole = np.eye(6)
    for m in chances(orbit(point, days), 8, 1.0)["maps"]:
        whole = m @ whole
    size = np.sort(np.abs(np.linalg.eigvals(whole)))[::-1]
    return {"point": point, "number": number, "sizes": size.tolist()}


def linear(p: dict, n: int, days: float, rule: str) -> dict:
    """Return fuel and deviation of one rule in the linear model."""
    gain = gains(p["maps"])
    rng = np.random.default_rng(1)
    z, fuel = np.zeros((6, SHIPS)), np.zeros(SHIPS)
    held, far = TURNS, 0.0
    for turn in range(TURNS):
        for k in range(n):
            seen = z.copy()
            seen[:3] += PLACE / LENGTH * rng.standard_normal((3, SHIPS))
            seen[3:] += SPEED / CM_S * rng.standard_normal((3, SHIPS))
            asked, way = -(p["rows"][k] @ seen), p["ways"][k]
            place = max(reach() - OVERSHOOT * np.sqrt(np.log(p["growth"][k])), 0)
            size = np.maximum(np.abs(asked) - place * p["sigma"][k], 0)
            short = np.sign(asked) * size
            burn = -gain[k] @ seen
            if rule == "regulator, growing part shortened":
                burn += way[:, None] * (short - way @ burn)
            elif rule == "growing part only, whole":
                burn = way[:, None] * asked
            elif rule == "growing part only, shortened":
                burn = way[:, None] * short
            fuel += np.linalg.norm(burn, axis=0)
            z[3:] += burn
            z = p["maps"][k] @ z
        far = float(np.sqrt((z[:3] ** 2).sum(0).mean()) * LENGTH)
        if far > LOST:
            held = min(held, turn)
        if far > 1e9:
            break
    ran_away = far > 1e9
    yearly = float(np.median(fuel) * CM_S / 100 / (TURNS * days / 365.25))
    return {
        "chances": n,
        "rule": rule,
        "revolutions_within_20000_km_rms": held,
        "fuel_m_s_year": None if ran_away else yearly,
        "deviation_km_rms_at_the_end": None if ran_away else far,
    }


def main() -> None:
    """Compute both parts and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        sizes = list(pool.map(multipliers, [o[:3] for o in ORBITS]))
    flown = []
    for example, n in ((e, n) for e in EXAMPLES for n in (2, 8)):
        point, number, days = ORBITS[example][:3]
        start = orbit(point, days)
        p = chances(start, n, 1.0)
        flown += [
            {"number": number} | linear(p, n, start[3] * DAY, rule)
            for rule in (
                "regulator",
                "regulator, growing part shortened",
                "growing part only, whole",
                "growing part only, shortened",
            )
        ]
    out = {"multipliers": sizes, "linear": flown}
    print(json.dumps(out, indent=1))
    if args.output:
        args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
