r"""The setting ``N`` of the phase control from the error that may be left.

``station_keeping_phase`` asks each turn for the change ``-(sqrt(2)/N) p - phi / N^2``
of the period. If ``sigma_p`` is the unforeseen change of the period in one turn, a loop
with this damping leaves for large ``N``

* the phase error ``sigma_p N^(3/2) / 8^(1/4)`` (rms), so for an allowed error ``e``
  **``N = (1.68 e / sigma_p)^(2/3)``**;
* a sideways part that changes the period by ``sqrt(3 / (2 sqrt(2) N)) sigma_p`` (rms).

``sigma_p`` needs no flight: a push ``w`` at the speed ``v`` changes the Jacobi constant
by ``-2 v . w`` and the period by ``dT/dJ`` times that; an error of the position
enters through the gradient of the constant.

The numbers are set against the flights stored in ``station_keeping_phase.json``. Next
to the line stands a simulation of the growing part and the phase as one coordinate
each,
with the pushes in their true order; it also gives the extra fuel. Nothing is fitted.

Not covered: a smallest burn that leaves many turns without a burn. The flights of
``station_keeping_two_burn_flight`` (58 % of the turns idle) have larger errors.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_phase_setting.py \
        --output benchmarks/results/station_keeping_phase_setting.json

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from station_keeping_phase import cut_of_burn, jacobi
from station_keeping_radio_year import FLOWN, TURNS_PER_YEAR, apolune, orbit, to
from station_keeping_shortened_flight import forward

FLIGHTS = Path(__file__).parent / "results" / "station_keeping_phase.json"
SHIPS = 20000


def setting(allowed: float, sigma_p: float) -> float:
    """Return the number of turns ``N`` for an allowed phase error (rms, same unit)."""
    return float((8**0.25 * allowed / sigma_p) ** (2 / 3))


def gradient(z: np.ndarray) -> np.ndarray:
    """Return the gradient of the Jacobi constant at one state."""
    step = 1e-6
    out = np.zeros(6)
    for i in range(6):
        e = np.zeros((6, 1))
        e[i] = step
        out[i] = (jacobi(z + e) - jacobi(z - e))[0] / (2 * step)
    return out


def unforeseen(hours: float, dt_dj: float) -> tuple[float, float]:
    """Return the changes of the period in hours, rms, before and at the burn.

    First the three pushes near perilune, then the errors that act with the burn: the
    push there, the error of the state and of the burn. The sizes are those of the
    flights, one sigma for each axis.
    """
    o = orbit()
    cm_s = o["cm_s"]
    peri = to(apolune(), "peri", 1)[0]
    whole = to(peri, "peri", 1)[1][0]
    gap = 0.02 * whole
    places = [forward(peri, whole - gap), peri, forward(peri, gap)]
    early = sum(np.sum(gradient(z)[3:] ** 2) for z in places) / (3 * cm_s) ** 2
    g = gradient(forward(peri, hours / (o["day"] * 24)))
    place, speed = np.sum(g[:3] ** 2), np.sum(g[3:] ** 2)
    late = place * (0.5 / o["length"]) ** 2
    late += speed * (1 + 0.8**2 + 0.142**2) / (3 * cm_s) ** 2
    return float(abs(dt_dj) * np.sqrt(early)), float(abs(dt_dj) * np.sqrt(late))


def later(hours: float, dt_dj: float) -> list[dict]:
    """Return ``sigma_p`` if the three pushes come later, burn at ``hours``."""
    o = orbit()
    peri = to(apolune(), "peri", 1)[0]
    early, late = unforeseen(hours, dt_dj)
    now = np.hypot(early, late)
    rows = [{"pushes_h": [-3.15, 0, 3.15], "sigma_p_h": float(now), "over_now": 1.0}]
    for pushes in ((0, 3, 6), (3, 6, 9), (6, 9, 12)):
        places = [forward(peri, t / (o["day"] * 24)) for t in pushes]
        size = np.sqrt(sum(np.sum(gradient(z)[3:] ** 2) for z in places))
        sigma = float(np.hypot(abs(dt_dj) * size / (3 * o["cm_s"]), late))
        rows.append(
            {
                "pushes_h": list(pushes),
                "sigma_p_h": sigma,
                "over_now": float(sigma / now),
            }
        )
    return rows


def simulate(hour: dict, turns_n: int, only: bool, errors: tuple) -> tuple:
    """Return the phase error (rms, second half) and the extra fuel in m/s a year."""
    o = orbit()
    early, late = errors
    cut, _, burn_all = cut_of_burn(hour["burn_hours"])
    cut *= o["cm_s"]
    size = burn_all * 100 / TURNS_PER_YEAR * np.sqrt(np.pi / 2)
    grow = abs(o["grow"])
    response = abs(hour["period_change_h_per_turn_per_cm_s"])
    rng = np.random.default_rng(1)
    asked, phase, period = np.zeros((3, SHIPS))
    fuel, squares = 0.0, []
    for turn in range(FLOWN):
        asked = grow * asked + size * rng.standard_normal(SHIPS)
        main = np.maximum(np.abs(asked) - cut, 0)
        asked -= np.sign(asked) * main
        change = 2**0.5 / turns_n * period + phase / turns_n**2
        if only:
            change = np.where(main > 0, change, 0)
        fuel += float((np.hypot(main, change / response) - main).mean())
        period += late * rng.standard_normal(SHIPS) - change
        phase = phase + period
        period = period + early * rng.standard_normal(SHIPS)
        if turn >= FLOWN // 2:
            squares.append(float((phase**2).mean()))
    return np.sqrt(np.mean(squares)), fuel * TURNS_PER_YEAR / FLOWN / 100


def main() -> None:
    """Compare line, simulation and stored flights."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows, moved = [], []
    for hour in json.loads(FLIGHTS.read_text(encoding="utf-8"))["hours"]:
        if hour["burn_hours"] == 26:
            moved = later(26, hour["dt_dj_h_per_turn"])
        errors = unforeseen(hour["burn_hours"], hour["dt_dj_h_per_turn"])
        sigma_p = float(np.hypot(*errors))
        free = hour["rules"][0]["fuel_m_s_year"]
        for rule in hour["rules"]:
            n = rule["turns_n"]
            if not n:
                continue
            phase, extra = simulate(hour, n, rule["sideways"] == "only", errors)
            rows.append(
                {
                    "burn_hours": hour["burn_hours"],
                    "sideways": rule["sideways"],
                    "N": n,
                    "sigma_p_h": sigma_p,
                    "phase_h": {
                        "flown": rule["phase_rms_second_half_h"],
                        "line": sigma_p * n**1.5 / 8**0.25,
                        "simulated": float(phase),
                    },
                    "extra_fuel_m_s_year": {
                        "flown": rule["fuel_m_s_year"] - free,
                        "simulated": extra,
                    },
                    "N_from_the_flown_error": setting(
                        rule["phase_rms_second_half_h"], sigma_p
                    ),
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    chosen = [r for r in rows if r["sideways"] == "only"]
    line = [r["phase_h"]["line"] / r["phase_h"]["flown"] for r in chosen]
    out = {
        "line_over_flown_sideways_in_burning_turns": [min(line), max(line)],
        "simulated_over_flown_phase": [
            f(r["phase_h"]["simulated"] / r["phase_h"]["flown"] for r in rows)
            for f in (min, max)
        ],
        "simulated_over_flown_extra_fuel": [
            f(
                r["extra_fuel_m_s_year"]["simulated"]
                / r["extra_fuel_m_s_year"]["flown"]
                for r in rows
            )
            for f in (min, max)
        ],
    }
    out["burn_26_h_pushes_moved"] = moved
    print(json.dumps(out, indent=1))
    if args.output:
        text = json.dumps(out | {"rows": rows}, indent=1)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
