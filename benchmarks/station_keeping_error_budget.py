r"""Which error costs how much fuel on the near-Moon orbit, and when to push and burn.

Linear model of ``station_keeping_radio_year`` with one burn chance a turn unless
said otherwise. Four parts.

``shares``: the elasticity ``d ln(fuel) / d ln(size)`` of each source of error, by
central differences. At a fixed place of the burn the squared fuel is a sum of
variances, so the elasticities add to one, and a source cut to the size ``a`` leaves
``fuel * sqrt(1 - (1 - a^2) share)`` to first order in the change of the filter. The
prediction for halves is stored next to the full recomputation.

``pushes``: the fuel if the three desaturations near perilune are moved together.

``cutoff``: the fuel against the hour of the burn if the last pass of eight hours ends
some hours before the burn.

``chances``: the fuel with one to five burn chances a turn and one to three passes.

The sizes of the errors are those of ``station_keeping_radio_year``. Whether the wheels
can hold their momentum until a later desaturation is not treated.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_error_budget.py \
        --output FILE

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from station_keeping_radio_year import (
    PASS,
    TURNS,
    filtered,
    model,
    orbit,
    recursion,
    schedule,
)

DESATURATION = 3.33e-3 / 3**0.5  # m/s for each axis
EXECUTION = 0.47e-3 / 3**0.5
# Burn chances and starts of the passes in hours from perilune.
PLANS = (
    ((-78,), (-86,)),
    ((26,), (18,)),
    ((26,), (18, -86)),
    ((26,), (18, -86, -18)),
    ((-78,), (18, -18, -86)),
    ((26, -78), (18, -86)),
    ((26, -78), (18,)),
    ((-10, 26), (-18, 18)),
    ((-10, 14), (-18, 6)),
    ((26, -78, -10), (18, -86, -18)),
    ((26, 60, -78, -40, -10), (18, -86, -18)),
)
SOURCES = ("perilune", "last", "burn", "sun", "range_rate", "ranging", "bias")
STEP = 1.1


def fuel(
    burn: int,
    pushes: tuple[int, ...],
    last: int,
    passes: list[int],
    size: dict[str, float] | None = None,
) -> float:
    """Return the yearly fuel in m/s.

    ``burn``, ``pushes`` (desaturations near perilune), ``last`` (the desaturation tied
    to the burn) and ``passes`` (starts) are hourly steps counted from apolune; ``size``
    multiplies the sources of error.
    """
    size = dict.fromkeys(SOURCES, 1.0) | (size or {})
    o = orbit()
    m = model(
        sun_spread=0.3 * size["sun"],
        range_rate=1e-3 / 60**0.5 * size["range_rate"],
        ranging=1 / 12**0.5 * size["ranging"],
        bias=7.5 * size["bias"],
        execution=0.0,
        when=(),
    )
    in_turn = np.arange(o["n"] * TURNS) % o["n"]
    axes = [3, 4, 5]
    kicks = [(j, DESATURATION * size["perilune"]) for j in pushes]
    kicks += [(last, DESATURATION * size["last"]), (burn, EXECUTION * size["burn"])]
    for step, kick in kicks:
        at = np.flatnonzero(in_turn == step % o["n"])[:, None]
        m["Q"][at, axes, axes] += (kick / o["speed"]) ** 2
    starts = [s % o["n"] for s in passes]
    added = filtered(m, np.array([schedule(starts)]))["added"][0]
    return float(recursion(added, in_turn == burn % o["n"]))


def share_case(name: str) -> dict:
    """Return the shares of one plan and the test with halved sources."""
    o = orbit()
    low, n = o["perilune"], o["n"]
    near = (low - 3, low, low + 3)
    plans = {
        "apolune, last push after the burn": (0, near, 0, [n - 8]),
        "apolune, last push before the pass": (0, near, -9, [n - 8]),
        "26 h after perilune, last push before the pass": (
            low + 26,
            near,
            low + 17,
            [low + 18],
        ),
        "apolune, continuous, last push after the burn": (
            0,
            near,
            0,
            list(range(0, n, PASS)),
        ),
    }
    plan = plans[name]
    base = fuel(*plan)
    shares, halves = {}, {}
    for source in SOURCES:
        up, down = fuel(*plan, {source: STEP}), fuel(*plan, {source: 1 / STEP})
        shares[source] = float(np.log(up / down) / (2 * np.log(STEP)))
        if shares[source] > 0.02:
            halves[source] = {
                "recomputed": fuel(*plan, {source: 0.5}),
                "predicted": base * (1 - 0.75 * shares[source]) ** 0.5,
            }
    return {
        "plan": name,
        "fuel_m_s_year": base,
        "shares": shares,
        "sum_of_shares": sum(shares.values()),
        "halved": halves,
    }


def push_case(hours: tuple[int, ...]) -> dict:
    """Return the fuel with the pushes at ``hours`` from perilune, burn at apolune."""
    o = orbit()
    pushes = tuple(o["perilune"] + h for h in hours)
    return {
        "hours_from_perilune": list(hours),
        "fuel_m_s_year": fuel(0, pushes, -9, [o["n"] - 8]),
    }


def cutoff_case(case: tuple[int, int]) -> dict:
    """Return the fuel if a burn at ``hour`` uses data until ``cut`` hours before."""
    cut, hour = case
    low = orbit()["perilune"]
    burn = low + hour
    start = burn - cut - PASS
    return {
        "cutoff_h": cut,
        "burn_hours_after_perilune": hour,
        "fuel_m_s_year": fuel(burn, (low - 3, low, low + 3), start - 1, [start]),
    }


def chances_case(plan: tuple[tuple[int, ...], tuple[int, ...]]) -> dict:
    """Return the fuel with burn chances and passes at hours from perilune.

    Every chance has its own burn error; the last desaturation is 9 h before the first.
    """
    burns, passes = plan
    o = orbit()
    n, low = o["n"], o["perilune"]
    chance = [(low + h) % n for h in burns]
    m = model(execution=0.0, when=(low - 3, low, low + 3, chance[0] - 9))
    in_turn = np.arange(n * TURNS) % n
    axes = [3, 4, 5]
    for step in chance:
        at = np.flatnonzero(in_turn == step)[:, None]
        m["Q"][at, axes, axes] += (EXECUTION / o["speed"]) ** 2
    starts = [(low + h) % n for h in passes]
    added = filtered(m, np.array([schedule(starts)]))["added"][0]
    return {
        "burns_hours_after_perilune": list(burns),
        "passes_begin": list(passes),
        "fuel_m_s_year": float(recursion(added, np.isin(in_turn, chance))),
    }


def main() -> None:
    """Compute the four parts and store them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    names = (
        "apolune, last push after the burn",
        "apolune, last push before the pass",
        "26 h after perilune, last push before the pass",
        "apolune, continuous, last push after the burn",
    )
    groups = ((-3, 0, 3), (0, 3, 6), (3, 6, 9), (6, 9, 12), (12, 24, 36), ())
    hours = (14, 20, 26, 32, 36, 40, 44, 48, 54, 62, 70, 78, 90, 110)
    grid = [(cut, hour) for cut in (0, 6, 12, 24) for hour in hours]
    with ProcessPoolExecutor(args.workers) as pool:
        result = {
            "shares": list(pool.map(share_case, names)),
            "pushes": list(pool.map(push_case, groups)),
            "cutoff": list(pool.map(cutoff_case, grid)),
            "chances": list(pool.map(chances_case, PLANS)),
        }
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
