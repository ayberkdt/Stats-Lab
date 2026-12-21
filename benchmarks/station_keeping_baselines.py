"""Compare rules of station keeping by fuel and accuracy with all six coordinates.

The model is linear about the orbit, with the filter of ``station_keeping_bounds``. All
rules see the same random numbers. Free parameters are swept with one seed and the
chosen settings flown again with another. No ship is dropped.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import station_keeping_bounds as study
from scipy.optimize import linprog

from uncertis.engineering.aerospace import (
    least_correction_rate,
    orbit_correction_bounds,
)

NAMES = ("Earth-Moon L2 halo", "Earth-Moon L1 halo", study.NEAR)
SPLIT = (4, 8)


@lru_cache(maxsize=2)
def model(name: str) -> dict:
    """Return the orbit, the random steps of the estimate and the filter variance."""
    o = study.study(name)
    s, gains, var, noise, kick = study.knowledge(o, *study.SENSOR)
    n = len(s)
    roots, places = np.zeros((n, 6, 6)), np.zeros(n)
    across = np.zeros(n)
    for k in range(n):
        a, d, j = o["steps"][k], o["d"][k], (k + 1) % n
        var = a @ var @ a.T
        var[3:, 3:] += np.eye(3) * kick * d
        g = gains[j]
        spread = g @ (var + np.diag(noise / d)) @ g.T
        w, v = np.linalg.eigh(0.5 * (spread + spread.T))
        roots[j] = (v * np.sqrt(np.maximum(w, 0.0))) @ v.T
        left = np.eye(6) - g
        var = left @ var @ left.T + g @ np.diag(noise / d) @ g.T
        along = o["state"][j, 3:] / np.linalg.norm(o["state"][j, 3:])
        places[j] = np.trace(var[:3, :3])
        across[j] = places[j] - along @ var[:3, :3] @ along
    return {**o, "s": s, "roots": roots, "error": places, "error_across": across}


def when(o: dict, split: int | None) -> np.ndarray:
    """Return where corrections are allowed; everywhere for ``None``."""
    n = len(o["d"])
    if split is None:
        return np.ones(n, bool)
    act = np.zeros(n, bool)
    act[np.searchsorted(o["t"], np.arange(split) * o["period"] / split)] = True
    return act


def riccati(o: dict, act: np.ndarray, weight: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the gains and the cost matrices of the periodic quadratic problem."""
    n = len(o["d"])
    cost, gain = np.eye(6), np.zeros((n, 3, 6))
    all_costs = np.zeros((n, 6, 6))
    for _ in range(60):
        for k in range(n - 1, -1, -1):
            a = o["steps"][k]
            cost = a.T @ cost @ a
            cost[:3, :3] += np.eye(3) * o["d"][k]
            all_costs[k] = cost
            if act[k]:
                gain[k] = np.linalg.solve(cost[3:, 3:] + weight * np.eye(3), cost[3:])
                cost = cost - cost[:, 3:] @ gain[k]
            cost = 0.5 * (cost + cost.T)
    return gain, all_costs


def target(o: dict, act: np.ndarray, weight: float) -> np.ndarray:
    """Return the gains that weigh a correction against two later position errors."""
    n = len(o["d"])
    gain = np.zeros((n, 3, 6))
    for k in np.flatnonzero(act):
        phi, time, j = np.eye(6), 0.0, k
        left, right = weight * np.eye(3), np.zeros((3, 6))
        for goal in (0.35 * o["period"], 0.7 * o["period"]):
            while time < goal:
                phi, time = o["steps"][j] @ phi, time + o["d"][j]
                j = (j + 1) % n
            left += phi[:3, 3:].T @ phi[:3, 3:]
            right += phi[:3, 3:].T @ phi[:3]
        gain[k] = np.linalg.solve(left, right)
    return gain


def fly(job: tuple) -> dict:
    """Fly one rule for a year; see ``jobs`` for the settings."""
    name, rule, split, value, ships, seed = job
    o = model(name)
    length, speed, day = o["scale"]
    n, act = len(o["d"]), when(o, split)
    gain = plan = None
    aim = o["free"]
    c2 = (aim**2).sum(1)
    if rule in ("band", "side", "constant band"):
        c = np.sqrt(c2)
        law = orbit_correction_bounds(
            o["d"].tolist(), [o["rate"]] * n, o["s"].tolist(), c.tolist()
        )
        edge = np.array(law.band)
        if split is None:
            act = ~np.array(law.wait)
        if rule == "constant band":
            mean = np.sqrt((o["s"] ** 2 * o["d"]).sum() / o["period"])
            edge = edge * 0 + least_correction_rate(o["rate"], mean, response=1.0).band
            act = when(o, split)
        if rule == "band":
            edge = edge * value
        if rule == "side":
            # Between rare corrections the best band is close to none.
            edge = edge if split is None else edge * 0
            plan = riccati(o, np.ones(n, bool), 1e3)[1]
    elif rule == "cancel":
        edge = np.zeros(n)
    elif rule == "quadratic":
        gain = riccati(o, act, value)[0]
    elif rule == "target":
        gain = target(o, act, value)
    elif rule == "look ahead":
        ahead = horizon(o, act, value / length)
    else:
        raise ValueError(rule)
    rng = np.random.default_rng(seed)
    revs = max(12, int(np.ceil(study.YEAR / (o["period"] * day))))
    x = np.zeros((ships, 6))
    fuel = np.zeros((revs, ships))
    rms, across, count = np.zeros((revs, ships)), np.zeros((revs, ships)), 0
    along = o["state"][:, 3:] / np.linalg.norm(o["state"][:, 3:], axis=1, keepdims=True)
    for rev in range(revs):
        for k in range(n):
            noise = rng.standard_normal((ships, 6))
            if act[k]:
                if gain is not None:
                    u = -x @ gain[k].T
                elif rule == "look ahead":
                    u = np.array([ahead[k](row) for row in x])
                else:
                    m = x @ o["p"][k]
                    u = np.outer((np.clip(m, -edge[k], edge[k]) - m) / c2[k], aim[k])
                    if plan is not None:
                        u = add_side(x, u, aim[k], plan[k], value)
                used = np.linalg.norm(u, axis=1)
                fuel[rev] += used
                count += int((used > 1e-12).sum())
                x[:, 3:] += u
            r = x[:, :3]
            far = (r**2).sum(1)
            rms[rev] += (far + o["error"][k]) * o["d"][k]
            across[rev] += (far - (r @ along[k]) ** 2 + o["error_across"][k]) * o["d"][
                k
            ]
            x = x @ o["steps"][k].T + noise @ o["roots"][(k + 1) % n]
    unit = speed * study.YEAR / day / o["period"]
    first = revs // 4
    cost = fuel[first:].mean(0) * unit

    def size_km(v: np.ndarray) -> float:
        return float(np.sqrt(v.mean() / o["period"]) * length)

    return {
        "orbit": name,
        "rule": rule,
        "times_per_revolution": split,
        "value": value,
        "ships": ships,
        "seed": seed,
        "fuel_m_s_year": float(cost.mean()),
        "standard_error": float(cost.std(ddof=1) / np.sqrt(ships)),
        "p95": float(np.quantile(cost, 0.95)),
        "p99": float(np.quantile(cost, 0.99)),
        "corrections_per_year": count / ships / (revs * o["period"] * day) * study.YEAR,
        "rms_km": size_km(rms[first:]),
        "rms_km_last_revolution": size_km(rms[-1]),
        "rms_km_across_the_orbit": size_km(across[first:]),
        "largest_revolution_rms_km": float(np.sqrt(rms.max() / o["period"]) * length),
        "fuel_of_ships": cost.tolist() if ships <= 100 else None,
    }


def full(job: tuple[str, str, float, float]) -> dict:
    """Fly a rule in the full equations, with errors of the engine if asked.

    ``value`` is the share of the part across or the weight of the quadratic rule.
    ``fault`` is the relative error of size and direction of each correction.
    """
    name, rule, value, fault = job
    o = model(name)
    every = np.ones(len(o["d"]), bool)
    gain, plan = riccati(o, every, value if rule == "quadratic" else 1e3)
    rng = np.random.default_rng(11)

    def change(x: np.ndarray, k: int, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if rule == "quadratic":
            u = -x @ gain[k].T
        elif rule == "side":
            u = add_side(x, u, o["free"][k], plan[k], value)
        size = np.linalg.norm(u, axis=1, keepdims=True)
        return u, u + fault * size * rng.standard_normal(u.shape)

    kind = "free, all times" if rule == "quadratic" else "free"
    out = study.flight((name, kind, 1.0), change)
    return {**out, "rule": rule, "value": value, "fault": fault}


def add_side(
    x: np.ndarray, u: np.ndarray, aim: np.ndarray, plan: np.ndarray, share: float
) -> np.ndarray:
    """Add a part across the correction; it leaves the growing mode alone."""
    side = -(x @ plan[:, 3:])
    side -= np.outer(side @ aim / (aim @ aim), aim)
    size = np.linalg.norm(side, axis=1, keepdims=True)
    # No farther than the least of the cost in this direction.
    bend = np.einsum("ij,jk,ik->i", side, plan[3:, 3:], side)
    limit = size[:, 0] ** 3 / np.maximum(bend, 1e-300)
    push = np.minimum(share * np.linalg.norm(u, axis=1), limit)
    return u + side / np.maximum(size, 1e-300) * push[:, None]


def horizon(o: dict, act: np.ndarray, limit: float) -> dict:
    """Return, for each time of correction, a look-ahead rule of least fuel.

    It minimises the sum of the absolute components of the corrections over one
    revolution and a half while each position coordinate stays within ``limit`` halfway
    to and at each time of correction. Breaking the limit has a high price, so that a
    solution always exists.
    """
    n = len(act)
    stops = np.flatnonzero(act)
    count = 3 * len(stops) // 2
    out = {}
    for first in range(len(stops)):
        maps = [np.eye(6)]
        starts, watch = [], []
        j = int(stops[first])
        for i in range(count):
            starts.append(len(maps) - 1)
            end = int(stops[(first + i + 1) % len(stops)])
            steps = (end - j) % n or n
            for q in range(steps):
                maps.append(o["steps"][(j + q) % n] @ maps[-1])
                if q + 1 in (steps // 2, steps):
                    watch.append(len(maps) - 1)
            j = end
        rows_x, rows_u = [], []
        for w in watch:
            rows_x.append(maps[w][:3])
            row = np.zeros((3, 3 * count))
            for i, a in enumerate(starts):
                if a < w:
                    row[:, 3 * i : 3 * i + 3] = np.linalg.solve(maps[a].T, maps[w].T).T[
                        :3, 3:
                    ]
            rows_u.append(row)
        ax, au = np.vstack(rows_x) / limit, np.vstack(rows_u) / limit
        m = len(ax)
        # Scaled velocity changes keep the numbers near one.
        unit = 1.0 / np.abs(au).max()
        matrix = np.block(
            [[au * unit, -au * unit, -np.eye(m)], [-au * unit, au * unit, -np.eye(m)]]
        )
        price = np.r_[np.ones(6 * count), np.full(m, 1e3)]

        def solve(
            x: np.ndarray,
            ax: np.ndarray = ax,
            a: np.ndarray = matrix,
            u: float = unit,
            cost: np.ndarray = price,
        ) -> np.ndarray:
            b = ax @ x
            if np.abs(b).max() <= 1.0:
                return np.zeros(3)
            r = linprog(cost, A_ub=a, b_ub=np.r_[1.0 - b, 1.0 + b], method="highs-ds")
            if r.status:
                raise RuntimeError(r.message)
            return (r.x[:3] - r.x[3 * count : 3 * count + 3]) * u

        out[int(stops[first])] = solve
    return out


def jobs(seed: int, ships: int) -> list[tuple]:
    """Return all settings.

    ``value`` is the factor of the band, the largest share of the part across, the
    weight of the squared correction, or the limit in km.
    """
    out = []
    for name in NAMES:
        out += [(name, "band", None, v, ships, seed) for v in (1.0, 0.5, 0.25)]
        out += [(name, "side", None, v, ships, seed) for v in (0.2, 0.4, 0.8, 1.6, 3.2)]
        out += [(name, "constant band", None, 1.0, ships, seed)]
        out += [(name, "cancel", None, 0.0, ships, seed)]
        out += [(name, "quadratic", None, 10.0**e, ships, seed) for e in range(-3, 4)]
        for split in SPLIT:
            out += [(name, r, split, 1.0, ships, seed) for r in ("band", "cancel")]
            out += [(name, "side", split, v, ships, seed) for v in (0.2, 0.8, 1.6)]
            out += [
                (name, r, split, 10.0**e, ships, seed)
                for r in ("quadratic", "target")
                for e in range(-3, 3)
            ]
    return out


def main() -> None:
    """Run the sweep, the second seed and the look-ahead rule."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick", action="store_true", help="only a first look")
    args = parser.parse_args()
    ships = 50 if args.quick else 200
    with ProcessPoolExecutor(5) as pool:
        # Neighbouring jobs share an orbit, which each process then builds once.
        sweep = list(pool.map(fly, jobs(1, ships), chunksize=9))
        result = {"sweep": sweep}
        if not args.quick:
            result["holdout"] = list(pool.map(fly, jobs(2, ships), chunksize=9))
            ahead = [
                (name, "look ahead", 8, v, 20, 2)
                for name in NAMES[:2]
                for v in (5.0, 10.0, 20.0)
            ]
            same = [
                (name, rule, 8, v, 20, 2)
                for name in NAMES[:2]
                for rule, v in (("band", 1.0), ("side", 0.2), ("side", 0.8))
            ]
            result["look_ahead"] = list(pool.map(fly, ahead + same))
            flights = [
                (name, rule, value, fault)
                for name in NAMES[:2]
                for rule, value, fault in (
                    ("band", 0.0, 0.0),
                    ("side", 0.4, 0.0),
                    ("side", 0.4, 0.03),
                    ("quadratic", 1e2, 0.0),
                )
            ]
            result["full_equations"] = list(pool.map(full, flights))
    text = json.dumps(result, indent=1)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    for part, rows in result.items():
        for r in rows:
            print(
                part,
                *(
                    r[k] if not isinstance(r[k], float) else round(r[k], 3)
                    for k in list(r)[:-1]
                ),
                sep=" | ",
            )


if __name__ == "__main__":
    main()
