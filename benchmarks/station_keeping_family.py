"""Follow the Earth-Moon L2 halo family to the near-rectilinear orbits.

For each orbit: period, distance of closest approach to the Moon, multipliers, effect of
a correction along the orbit, the least fuel of the growing mode, and its two factors,
the growth and the noise. The model of the navigation is that of
``station_keeping_hours``. The floor speaks of one real growing mode. For an orbit
without one it says nothing, and the table then has no floor.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_family.py \
        --output FILE

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import station_keeping_bounds as study
from station_keeping_hours import best_effect, build, least_fuel
from station_keeping_periodic_impulses import allowed

MOON_RADIUS = 1737.4
LEVELS = (1.0, 3.0, 10.0)


def half(
    ratio: float, x: float, z: float, vy: float
) -> tuple[np.ndarray, float, np.ndarray]:
    """Return the state and the matrix at the next crossing of the plane y = 0."""

    def crossing(t: float, y: np.ndarray) -> float:
        return y[1] if t > 0.05 else np.sign(vy)

    crossing.terminal = True  # type: ignore[attr-defined]
    start = np.r_[[x, 0.0, z, 0.0, vy, 0.0], np.eye(6).ravel()]
    run = study.fly(ratio, start, 6.0, events=crossing)
    end = run.y_events[0][0]
    return end[:6], float(run.t_events[0][0]), end[6:].reshape(6, 6)


def correct(ratio: float, q: np.ndarray, along: np.ndarray, near: np.ndarray) -> tuple:
    """Return the orbit on the plane through ``near`` across the direction ``along``."""
    for _ in range(12):
        end, time, phi = half(ratio, *q)
        rate = study.motion(ratio, end)
        put = phi[:, [0, 2, 4]]
        slope = put[[3, 5]] - np.outer(rate[[3, 5]], put[1]) / rate[1]
        miss = np.r_[end[[3, 5]], along @ (q - near)]
        step = np.linalg.solve(np.vstack([slope, along]), miss)
        q = q - step
        if np.abs(step).max() < 1e-12:
            break
    else:
        raise RuntimeError("no orbit")
    return q, 2.0 * time, slope


def family(count: int = 400, step: float = 0.004) -> list[tuple[np.ndarray, float]]:
    """Return starts ``(x, z, vy)`` and periods along the family."""
    ratio = study.MOON[0]
    state, _ = study.closed("Earth-Moon L2 halo")
    q = np.array([state[0], state[2], state[4]])
    along = np.array([0.0, 1.0, 0.0])
    q, period, slope = correct(ratio, q, along, q)
    out = [(q, period)]
    for _ in range(count):
        way = np.cross(slope[0], slope[1])
        way /= np.linalg.norm(way)
        along = way if way @ along > 0.0 else -way
        guess = q + step * along
        q, period, slope = correct(ratio, guess, along, guess)
        out.append((q, period))
        start = np.array([q[0], 0.0, q[1], 0.0, q[2], 0.0])
        if closest(ratio, start, period) < MOON_RADIUS:
            break
    return out


def closest(ratio: float, start: np.ndarray, period: float) -> float:
    """Return the least distance to the centre of the Moon in km."""
    run = study.fly(ratio, start, period / 2.0, t_eval=np.linspace(0, period / 2, 2000))
    return float(
        np.linalg.norm(run.y[:3].T - [1.0 - ratio, 0.0, 0.0], axis=1).min()
        * study.MOON[1]
    )


def quadratic(o: dict, every: int, levels: tuple[float, ...]) -> list[float | None]:
    """Return the fuel of the linear quadratic rule at given RMS errors in km.

    All six coordinates count, corrections are possible every ``every`` fixes and have
    no smallest size. The covariance is followed exactly; the mean size of a normal
    vector comes from a fixed sample. The errors include that of the navigation.
    """
    length, speed, _ = o["scale"]
    d = np.diag([length] * 3 + [speed * 100.0] * 3)
    steps = d @ o["steps"] @ np.linalg.inv(d)
    jumps, after = d @ o["jumps"] @ d, d @ o["after"] @ d
    known = np.trace(after[:, :3, :3], axis1=1, axis2=2).mean()
    act, n = allowed(o, every), len(steps)
    turns = max(6, int(np.ceil(120.0 / (n * o["hours"] / 24.0))))
    sample = np.random.default_rng(0).standard_normal((4000, 3))

    def run(weight: float) -> tuple[float, float]:
        cost, gain = np.eye(6), np.zeros((n, 3, 6))
        for _ in range(turns):
            for k in range(n - 1, -1, -1):
                cost = steps[k].T @ cost @ steps[k]
                cost[:3, :3] += np.eye(3)
                if act[k]:
                    gain[k] = np.linalg.solve(
                        cost[3:, 3:] + weight * np.eye(3), cost[3:]
                    )
                    cost = cost - cost[:, 3:] @ gain[k]
                cost = 0.5 * (cost + cost.T)
        var = jumps[-1]
        for turn in range(turns):
            far = fuel = 0.0
            for k in range(n):
                if act[k]:
                    if turn == turns - 1:
                        w, v = np.linalg.eigh(gain[k] @ var @ gain[k].T)
                        fuel += np.linalg.norm(
                            sample * np.sqrt(np.maximum(w, 0.0)), axis=1
                        ).mean()
                    keep = np.eye(6)
                    keep[3:] -= gain[k]
                    var = keep @ var @ keep.T
                far += np.trace(var[:3, :3]) / n
                var = steps[k] @ var @ steps[k].T + jumps[k]
        year = study.YEAR * 24.0 / (n * o["hours"])
        return float(np.sqrt(far + known)), fuel * 0.01 * year

    rows = [run(w) for w in np.logspace(-4.0, 6.0, 21)]
    errors, fuels = np.log(np.array(rows).T)
    return [
        float(np.exp(np.interp(np.log(v), errors, fuels)))
        if errors[0] <= np.log(v) <= errors[-1]
        else None
        for v in levels
    ]


def member(job: tuple) -> dict:
    """Return the table row of one orbit."""
    q, period, place = job
    ratio, *scale = study.MOON
    start = np.array([q[0], 0.0, q[1], 0.0, q[2], 0.0])
    o = build(ratio, tuple(scale), start, period)
    w = o["multipliers"]
    size = np.abs(w)
    effect = o["effect"] * np.exp(np.log(size[0]) / o["n"] * np.arange(o["n"]))
    speed = np.linalg.norm(o["states"][:, 3:], axis=1)
    along = np.abs(np.einsum("ki,ki->k", o["rows"][:-1, 3:], o["states"][:, 3:]))
    out = {
        "place": place,
        "period_days": period * scale[2],
        "closest_km": closest(ratio, start, period),
        "multipliers_real": w.real.tolist(),
        "multipliers_imag": w.imag.tolist(),
        "doubling_time_days": float(np.log(2.0) * period * scale[2] / np.log(size[0]))
        if size[0] > 1.0001
        else None,
        "effect_largest_over_least": float(effect.max() / effect.min()),
        "best_place_share_of_period": float(effect.argmax() / o["n"]),
        "cosine_with_velocity_at_best": float(
            (along / speed / o["effect"])[int(effect.argmax())]
        ),
        "navigation_error_km_mean_and_largest": [
            float(
                np.sqrt(np.trace(o["after"][:, :3, :3], axis1=1, axis2=2).mean())
                * scale[0]
            ),
            float(
                np.sqrt(np.trace(o["after"][:, :3, :3], axis1=1, axis2=2).max())
                * scale[0]
            ),
        ],
    }
    place_now = o["states"][int(effect.argmax()), :3] - [1.0 - ratio, 0.0, 0.0]
    out["distance_at_best_km"] = float(np.linalg.norm(place_now) * scale[0])
    out["quadratic_rule_m_s_year"] = {
        f"every {e} h": dict(
            zip(map(str, LEVELS), quadratic(o, e, LEVELS), strict=True)
        )
        for e in (1, 24)
    }
    growing = int((size > 1.001).sum())
    out["growing_modes"] = growing
    if growing == 1 and o["real"]:
        law = least_fuel(o, turns=max(3, int(np.ceil(6.0 / np.log(size[0])))))
        out["floor_m_s_year"] = law["fuel"]
        # The estimate in m/s: what a correction at the best place would need to cancel
        # one standard deviation of a revolution's innovations.
        out["innovation_m_s_per_revolution"] = float(
            np.sqrt(o["variance"].sum()) / best_effect(o)[0] * scale[1]
        )
        out["revolutions_per_year"] = study.YEAR / (period * scale[2])
    return out


def main() -> None:
    """Run the family."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--members", type=int, default=36)
    args = parser.parse_args()
    orbits = family()
    pick = np.unique(np.linspace(0, len(orbits) - 1, args.members).round().astype(int))
    jobs = [(*orbits[i], int(i)) for i in pick]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(member, jobs))
    if args.output:
        args.output.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    for r in rows:
        print(
            r["place"],
            round(r["period_days"], 2),
            round(r["closest_km"]),
            r["growing_modes"],
            np.round(np.hypot(r["multipliers_real"], r["multipliers_imag"]), 3)[:3],
            np.round(r["multipliers_real"][:3], 3),
            r.get("floor_m_s_year"),
            r["quadratic_rule_m_s_year"],
            round(r["distance_at_best_km"]),
            round(r["effect_largest_over_least"], 1),
        )


if __name__ == "__main__":
    main()
