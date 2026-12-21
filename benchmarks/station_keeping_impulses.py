"""Check the rule for large impulses and rate operational limits along orbits.

1. A dynamic programme over all rules on a grid, in which every state can jump to every
   other one, against ``limited_correction_rate``.
2. Corrections at regular times only: the best rule that cuts the deviation to a band,
   and corrections to zero.
3. The price of a smallest impulse for the orbits of ``station_keeping_bounds``, with
   constant coefficients of the same mean price. This is an estimate, not a bound.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import station_keeping_bounds as study
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from uncertis.engineering.aerospace import limited_correction_rate


def programme(job: tuple[float, float, int]) -> float:
    """Return the least mean cost on a grid by relative value iteration."""
    smallest, fixed, n = job
    x = np.linspace(-3.2, 3.2, n)
    dx = x[1] - x[0]
    up = 0.5 / dx**2 + np.maximum(x, 0.0) / dx
    down = 0.5 / dx**2 + np.maximum(-x, 0.0) / dx
    pace = (up + down).max()
    up, down = up / pace, down / pace
    up[-1] = down[0] = 0.0
    stay = 1.0 - up - down
    price = np.abs(x[:, None] - x[None])
    price[price < smallest - 1e-9] = np.inf
    price = price + fixed
    np.fill_diagonal(price, np.inf)
    f, near, rate = 0.5 * np.abs(x), np.abs(x) < 0.5, 0.0
    for i in range(8 * n * n):
        g = stay * f
        g[:-1] += up[:-1] * f[1:]
        g[1:] += down[1:] * f[:-1]
        jump = (price + g[None]).min(1)
        g = np.minimum(g, jump)
        g[0], g[-1] = jump[0], jump[-1]
        change = g - f
        rate = change[n // 2]
        if i > 2000 and np.ptp(change[near]) < 1e-10:
            break
        f = g - g[n // 2]
    return float(rate * pace)


def regular(gap: float) -> dict:
    """Return the cost of the two rules with one chance each ``gap`` growth times."""
    spread = np.sqrt(np.expm1(2.0 * gap) / 2.0)

    def cost(edge: float) -> float:
        n = 240
        e = np.linspace(-edge, edge, n + 1)
        mean = np.exp(gap) * np.r_[-edge, (e[1:] + e[:-1]) / 2.0, edge]
        below = norm.cdf((e[None] - mean[:, None]) / spread)
        move = np.column_stack(
            [below[:, 0], np.diff(below, axis=1), 1.0 - below[:, -1]]
        )
        a = np.r_[move.T - np.eye(n + 2), np.ones((1, n + 2))]
        share = np.linalg.lstsq(a, np.r_[np.zeros(n + 2), 1.0], rcond=None)[0]
        z = (edge - mean) / spread
        return float(2.0 * share @ (spread * (norm.pdf(z) - z * norm.sf(z))) / gap)

    best = minimize_scalar(cost, bounds=(1e-3, 1.2), method="bounded")
    return {
        "growth_times_between_chances": gap,
        "band": float(best.x),
        "cost": float(best.fun),
        "cost_to_zero": float(spread * np.sqrt(2.0 / np.pi) / gap),
    }


def orbit_case(name: str) -> dict:
    """Return the price of smallest impulses of 1 to 30 mm/s along one orbit."""
    o = study.study(name)
    _, speed, day = o["scale"]
    s = study.knowledge(o, *study.SENSOR)[0]
    c = np.linalg.norm(o["free"], axis=1)
    price = float((s / c * o["d"]).sum() / o["period"])
    rows = []
    for size in (0.0, 1e-3, 3e-3, 1e-2, 3e-2):
        rule = limited_correction_rate(
            o["rate"], price, response=1.0, smallest=size / speed
        )
        rows.append(
            {
                "smallest_mm_s": 1e3 * size,
                "fuel_m_s_year": rule.cost * speed * study.YEAR / day,
                "corrections_per_year": rule.frequency * study.YEAR / day
                if size
                else None,
            }
        )
    return {
        "orbit": name,
        "growth_time_days": day / o["rate"],
        "unit_mm_s": price / np.sqrt(o["rate"]) * speed * 1e3,
        "limits": rows,
    }


def main() -> None:
    """Run all parts and print or store the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    output = parser.parse_args().output
    cases = [(0.0, 0.1), (0.0, 0.3), (0.0, 1.0), (0.4, 0.0), (0.8, 0.0)]
    with ProcessPoolExecutor(5) as pool:
        fine = [pool.submit(programme, (*c, 161)) for c in cases]
        coarse = [pool.submit(programme, (*c, 81)) for c in cases]
        orbits = [pool.submit(orbit_case, name) for name in study.ORBITS]
        gaps = [
            pool.submit(regular, v)
            for v in (0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0)
        ]
        result = {
            "programme": [
                {
                    "smallest": m,
                    "fixed_cost": k,
                    "step_0.08": a.result(),
                    "step_0.04": b.result(),
                    "extrapolated": 2.0 * b.result() - a.result(),
                    "formula": limited_correction_rate(
                        1.0, 1.0, response=1.0, smallest=m, fixed_cost=k
                    ).cost,
                }
                for (m, k), a, b in zip(cases, coarse, fine, strict=True)
            ],
            "regular_times": [g.result() for g in gaps],
            "orbits": [g.result() for g in orbits],
        }
    text = json.dumps(result, indent=1)
    if output:
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
