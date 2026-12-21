r"""Compare rules of station keeping under the same physical conditions.

All rules see the same hourly fixes, may correct at the same times, have the same
smallest impulse and the same errors of the engine, and are asked for the same accuracy.
The model is linear about the orbit, with the true deviation and its estimate apart; the
filter knows the commanded corrections only.

Each rule has one free number. It is swept with one set of random numbers. For each
wanted accuracy the number is read off that sweep, and the rule is flown again with
other random numbers. Only the second flight is reported as the result.

Usage, with the files that ``station_keeping_frontier.py --every 24 --save`` has kept::

    TRAINED_RULES=DIR PYTHONPATH="src;benchmarks" \
        python benchmarks/station_keeping_fair.py --output FILE

"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import station_keeping_bounds as study
from station_keeping_hours import hourly
from station_keeping_periodic_impulses import allowed, solve

# One standard deviation: a part that does not depend on the size in m/s, one that is
# proportional to it, and the angle. A third of the 3-sigma values of arXiv 2603.09183.
FAULT = (0.001 / 3.0, 0.005, np.radians(0.5) / 3.0)
LEVELS = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
SWEEP = {
    "linear quadratic": np.logspace(-3.5, 7.0, 15),
    "target point": np.logspace(-3.0, 4.0, 13),
    "look ahead": np.logspace(-8.0, -3.0, 11),
    "impulse rule and side part": np.r_[0.0, np.logspace(-1.5, 1.0, 10)],
    "cancel and side part": np.r_[0.0, np.logspace(-1.5, 1.0, 10)],
    "band and side part": np.r_[0.0, np.logspace(-1.5, 1.0, 10)],
    "cancel, spaced": np.array([1.0, 2.0, 3.0, 4.0]),
    "impulse rule, priced side part": np.logspace(-7.0, -2.0, 11),
    "impulse rule, timed side part": np.array([1.0, 2.0, 4.0, 7.0, 14.0]),
    "trained rule": np.arange(8.0),
}
# The weight of the quadratic cost from which the part across takes its direction.
DIRECTION = 1e4
# Their numbers are not swept further between two values.
WHOLE = ("trained rule", "cancel, spaced", "impulse rule, timed side part")


@lru_cache(maxsize=2)
def setting(name: str, every: int, smallest: float) -> dict:
    """Return the model in km and m/s with the parts that all rules share."""
    o = hourly(name)
    length, speed, _ = o["scale"]
    d = np.diag([length] * 3 + [speed] * 3)
    back = np.linalg.inv(d)
    steps = d @ o["steps"] @ back
    noise = d @ o["noise"] @ d
    after = d @ o["after"] @ d
    act = allowed(o, every)
    law = solve(o, act, smallest * 1e-3, 0.0)
    return {
        "o": o,
        "name": name,
        "every": every,
        "steps": steps,
        "act": act,
        "law": law,
        "noise": noise,
        "kick": d @ o["kick"] @ d,
        "after": after,
        "gain": after @ np.linalg.inv(noise),
        "rows": o["rows"][:-1] @ back,
        "smallest": smallest * 1e-3,
    }


def riccati(m: dict, weight: float) -> tuple[np.ndarray, np.ndarray]:
    """Return gains and value functions of the periodic quadratic problem.

    The cost is the squared error in km^2 per hour and ``weight`` times the squared
    correction in cm/s.
    """
    n = len(m["steps"])
    cost, gain, value = np.eye(6), np.zeros((n, 3, 6)), np.zeros((n, 6, 6))
    for _ in range(25):
        for k in range(n - 1, -1, -1):
            a = m["steps"][k]
            cost = a.T @ cost @ a
            cost[:3, :3] += np.eye(3)
            value[k] = cost
            if m["act"][k]:
                gain[k] = np.linalg.solve(
                    cost[3:, 3:] + weight * 1e4 * np.eye(3), cost[3:]
                )
                cost = cost - cost[:, 3:] @ gain[k]
            cost = 0.5 * (cost + cost.T)
    return gain, value


def target(m: dict, weight: float) -> np.ndarray:
    """Return gains that weigh a correction against the errors at two later times."""
    n = len(m["steps"])
    gain = np.zeros((n, 3, 6))
    goals = (round(0.35 * n), round(0.7 * n))
    for k in np.flatnonzero(m["act"]):
        phi = np.eye(6)
        left, right = weight * 1e4 * np.eye(3), np.zeros((3, 6))
        for h in range(goals[1]):
            phi = m["steps"][(k + h) % n] @ phi
            if h + 1 in goals:
                left += phi[:3, 3:].T @ phi[:3, 3:]
                right += phi[:3, 3:].T @ phi[:3]
        gain[k] = np.linalg.solve(left, right)
    return gain


class Ahead:
    """Look ahead over many corrections with the cost ``|u| + price |r|^2``.

    Beyond the horizon the value function of the quadratic problem counts. The programme
    is convex; the alternating direction method with a fixed penalty solves it.
    """

    PENALTY = 1000.0

    def __init__(self, m: dict, price: float, count: int = 10) -> None:
        """Prepare the matrices for each time of correction."""
        n = len(m["steps"])
        self.plans = {}
        # The weight at which a correction of 3 mm/s has the same marginal cost.
        value = riccati(m, 1.0 / (2.0 * 0.003 * price * 1e4))[1]
        chances = np.flatnonzero(m["act"])
        for i, first in enumerate(chances):
            hess, line = np.zeros((3 * count, 3 * count)), np.zeros((3 * count, 6))
            free, push = np.eye(6), np.zeros((6, 3 * count))
            k = int(first)
            for c in range(count):
                stop = int(chances[(i + c + 1) % len(chances)])
                push[3:, 3 * c : 3 * c + 3] += np.eye(3)
                for _ in range((stop - k) % n or n):
                    hess += push[:3].T @ push[:3]
                    line += push[:3].T @ free[:3]
                    free, push = m["steps"][k] @ free, m["steps"][k] @ push
                    k = (k + 1) % n
            hess += push.T @ value[k] @ push
            line += push.T @ value[k] @ free
            back = np.linalg.inv(2.0 * price * hess + self.PENALTY * np.eye(3 * count))
            self.plans[int(first)] = (back, 2.0 * price * line)
        self.count = count

    def __call__(self, k: int, x: np.ndarray) -> np.ndarray:
        """Return the first correction for each row of ``x``."""
        back, line = self.plans[k]
        b, w = x @ line.T, self.PENALTY
        z = np.zeros((len(x), 3 * self.count))
        y = np.zeros_like(z)
        for turn in range(80):
            u = 1.6 * ((w * z - y - b) @ back) - 0.6 * z + y / w
            v = u.reshape(len(x), -1, 3)
            size = np.linalg.norm(v, axis=2, keepdims=True)
            new = v * np.maximum(1.0 - 1.0 / (w * np.maximum(size, 1e-300)), 0.0)
            new = new.reshape(z.shape)
            y = w * (u - new)
            moved, z = np.abs(new - z).max(), new
            if moved < 1e-6 and turn > 10:
                break
        return z[:, :3]


class Trained:
    """The rule of ``station_keeping_frontier`` with kept coefficients.

    ``value`` is the place of the price of the error in its list. Nothing between two
    prices is flown.
    """

    def __init__(self, orbit: str, every: int, value: float) -> None:
        """Load the coefficients that belong to the orbit."""
        import station_keeping_frontier as frontier
        import torch

        torch.set_num_threads(1)
        model = frontier.scaled(orbit, every)
        unit = model["year"] * frontier.UNIT
        self.rule = frontier.Rule(model, [p / unit for p in frontier.PRICES], "cpu")
        name = f"{orbit.replace(' ', '_').replace(',', '')}_{every}.pt"
        kept = torch.load(Path(os.environ["TRAINED_RULES"]) / name, weights_only=True)
        self.rule.side.load_state_dict(kept)
        self.level, self.torch = int(value), torch

    def __call__(self, k: int, x: np.ndarray) -> np.ndarray:
        """Return the corrections in m/s."""
        torch, levels = self.torch, len(self.rule.price)
        z = torch.tensor(x, dtype=torch.float32)
        z[:, 3:] *= 100.0
        with torch.no_grad():
            u = self.rule.correction(k, z.expand(levels, *z.shape))[self.level]
        return u.numpy().astype(float) * 0.01


def rule(name: str, value: float, m: dict):
    """Return a function of the time and the estimate that gives the correction."""
    n, act = len(m["steps"]), m["act"]
    aim = m["rows"][:, 3:]
    c2 = (aim**2).sum(1)
    if name in ("linear quadratic", "target point"):
        gain = riccati(m, value)[0] if name[0] == "l" else target(m, value)
        return lambda k, x: -x @ gain[k].T
    if name == "look ahead":
        return Ahead(m, value)
    if name == "trained rule":
        return Trained(m["name"], m["every"], value)
    # The direction across comes from a rule that also corrects little. With a small
    # weight here the position error is several times larger for the same fuel.
    plan = riccati(m, DIRECTION)[1]
    law = m["law"]
    chances = np.flatnonzero(act)
    if name == "cancel, spaced":
        act = np.zeros(n, bool)
        act[chances[:: int(value)]] = True
    wide = None
    if name.startswith("band"):
        # The best edge if a correction may have any size: that of least_fuel.
        wide = solve(m["o"], m["act"], 0.0, 0.0)

    timed = set() if "timed" not in name else set(chances[:: int(value)].tolist())

    def across(k: int, x: np.ndarray, spent: np.ndarray) -> np.ndarray:
        """Return the best step that the growing mode does not feel.

        With a price it is made as far as the drop of the quadratic cost pays for the
        fuel that it adds to ``spent``; at a set time it is made in full.
        """
        basis = np.linalg.svd(aim[k][None])[2][1:]
        bend = basis @ plan[k][3:, 3:] @ basis.T
        slope = -(x @ plan[k][:, 3:]) @ basis.T
        step = np.linalg.solve(bend, slope.T).T
        if "timed" in name:
            return step @ basis
        drop, size = (slope * step).sum(1), np.linalg.norm(step, axis=1)
        share = np.linspace(0.0, 1.0, 21)[:, None]
        worth = value * drop * share * (1.0 - share / 2.0)
        best = np.argmax(worth - np.hypot(spent, share * size) + spent, axis=0)
        return share[best] * step @ basis

    def move(k: int, x: np.ndarray) -> np.ndarray:
        if not act[k]:
            return np.zeros((len(x), 3))
        along = x @ m["rows"][k]
        size = np.abs(along)
        if name.startswith("impulse") or wide is not None:
            use = wide or law
            place = use["x"][k]
            i = np.minimum(np.searchsorted(place, size), len(place) - 1)
            go = use["go"][k][i]
            goal = np.where(go, np.interp(size, place, use["aim"][k]), size)
        else:
            goal = np.zeros(len(x))
        u = np.outer((np.sign(along) * goal - along) / c2[k], aim[k])
        if "priced" in name or "timed" in name:
            if "priced" in name or k in timed:
                u = u + across(k, x, np.linalg.norm(u, axis=1))
        elif value > 0.0 and "side" in name:
            side = -(x @ plan[k][:, 3:])
            side -= np.outer(side @ aim[k] / c2[k], aim[k])
            length = np.linalg.norm(side, axis=1, keepdims=True)
            bend = np.einsum("ij,jk,ik->i", side, plan[k][3:, 3:], side)
            most = length[:, 0] ** 3 / np.maximum(bend, 1e-300)
            push = np.minimum(value * np.linalg.norm(u, axis=1), most)
            u = u + side / np.maximum(length, 1e-300) * push[:, None]
        return u

    return move


def fly(job: tuple) -> dict:
    """Fly one rule for two years."""
    orbit, every, smallest, name, value, ships, seed = job
    m = setting(orbit, every, smallest)
    n, day = len(m["steps"]), m["o"]["scale"][2]
    move = rule(name, value, m)
    rng = np.random.default_rng(seed)
    years = 2.0
    revs = int(np.ceil(years * m["o"]["revolutions"]))
    first = revs // 4
    root = np.linalg.cholesky(m["after"][-1])
    true = rng.standard_normal((ships, 6)) @ root.T
    seen = np.zeros((ships, 6))
    fuel, square, late = np.zeros(ships), np.zeros(ships), np.zeros(ships)
    peak, count = np.zeros(ships), 0
    kick, fix = np.sqrt(np.diag(m["kick"])[3]), np.sqrt(np.diag(m["noise"]))
    for rev in range(revs):
        for k in range(n):
            faults = rng.standard_normal((ships, 7))
            if m["act"][k]:
                u = move(k, seen)
                size = np.linalg.norm(u, axis=1)
                u[size < m["smallest"]] = 0.0
                size = np.linalg.norm(u, axis=1)
                made = u * (1.0 + FAULT[1] * faults[:, :1])
                on = (size > 0.0)[:, None]
                made += on * FAULT[0] * faults[:, 1:4]
                made += np.cross(u, FAULT[2] * faults[:, 4:7])
                seen[:, 3:] += u
                true[:, 3:] += made
                if rev >= first:
                    fuel += np.linalg.norm(made, axis=1)
                    count += int(on.sum())
            far = (true[:, :3] ** 2).sum(1)
            if rev >= first:
                square += far
                peak = np.maximum(peak, far)
            if rev >= revs - max(1, revs // 8):
                late += far
            true, seen = true @ m["steps"][k].T, seen @ m["steps"][k].T
            true[:, 3:] += kick * rng.standard_normal((ships, 3))
            look = true + fix * rng.standard_normal((ships, 6))
            seen += (look - seen) @ m["gain"][k].T
    counted = (revs - first) * m["o"]["period"] * day / study.YEAR
    fuel /= counted
    rms = np.sqrt(square.mean() / ((revs - first) * n))
    worst = np.sqrt(peak)
    return {
        "orbit": orbit,
        "hours_between_chances": n * m["o"]["hours"] / int(m["act"].sum()),
        "smallest_mm_s": smallest,
        "rule": name,
        "value": float(value),
        "seed": seed,
        "ships": ships,
        "fuel_m_s_year": float(fuel.mean()),
        "standard_error": float(fuel.std(ddof=1) / np.sqrt(ships)),
        "p95": float(np.quantile(fuel, 0.95)),
        "p99": float(np.quantile(fuel, 0.99)),
        "corrections_per_year": count / ships / counted,
        "rms_km": float(rms),
        "rms_km_last_part": float(np.sqrt(late.mean() / (max(1, revs // 8) * n))),
        "largest_error_km_median": float(np.median(worst)),
        "farther_than_100_km": int((worst > 100.0).sum()),
        "each": fuel.tolist(),
    }


def wanted(rows: list[dict], level: float) -> float | None:
    """Return the free number at which a rule reaches an accuracy at the least fuel."""
    rows = sorted(rows, key=lambda r: r["value"])
    best, fuel = None, np.inf
    for a, b in zip(rows, rows[1:], strict=False):
        ra, rb = np.log(a["rms_km"] / level), np.log(b["rms_km"] / level)
        if ra * rb > 0.0 or a["rule"] in WHOLE:
            continue
        t = ra / (ra - rb) if ra != rb else 0.0
        cost = a["fuel_m_s_year"] * (1.0 - t) + b["fuel_m_s_year"] * t
        if cost < fuel:
            fuel = cost
            va, vb = a["value"], b["value"]
            best = va * (1 - t) + vb * t if va == 0.0 else float(va * (vb / va) ** t)
    # A rule that is more accurate than asked may be used as it is.
    for r in rows:
        if r["rms_km"] <= level and r["fuel_m_s_year"] < fuel:
            best, fuel = r["value"], r["fuel_m_s_year"]
    return best


SETTINGS = (
    ("Earth-Moon L2 halo", 24, 1.0),
    ("Earth-Moon L1 halo", 24, 1.0),
    ("Earth-Moon L2, near the Moon", 24, 1.0),
    ("Earth-Moon L2 halo", 24, 10.0),
)


def ends(count: int, q: float) -> tuple[int, int]:
    """Return the ranks whose values enclose a quantile with 95 % confidence."""
    from scipy.stats import binom

    low, high = binom.ppf([0.025, 0.975], count, q)
    return max(int(low) - 1, 0), min(int(high), count - 1)


def main() -> None:
    """Sweep, choose and fly again."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--settings", type=int, nargs="*", default=[0, 1, 2, 3])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--rules", nargs="*", default=list(SWEEP))
    parser.add_argument(
        "--ships", type=int, default=1000, help="ships of the second flight"
    )
    parser.add_argument(
        "--sweep", type=Path, help="a record whose sweeps are used again"
    )
    args = parser.parse_args()
    out = {"sweep": [], "result": []}
    if args.sweep:
        kept = json.loads(args.sweep.read_text(encoding="utf-8"))["sweep"]
        out["sweep"] = [r for r in kept if r["rule"] not in args.rules]
    with ProcessPoolExecutor(args.workers) as pool:
        for i in args.settings:
            case = SETTINGS[i]
            jobs = [(*case, r, v, 100, 1) for r in args.rules for v in SWEEP[r]]
            for row in pool.map(fly, jobs):
                row.pop("each")
                out["sweep"].append(row)
            sweep = [
                r
                for r in out["sweep"]
                if (r["orbit"], r["smallest_mm_s"]) == (case[0], case[2])
            ]
            again = {}
            for r in SWEEP:
                for level in LEVELS:
                    v = wanted([s for s in sweep if s["rule"] == r], level)
                    if v is not None:
                        again[level, r] = (*case, r, v, args.ships, 2)
            jobs = list(dict.fromkeys(again.values()))
            flown = dict(zip(jobs, pool.map(fly, jobs), strict=True))
            for (level, _), job in sorted(again.items()):
                row = {k: v for k, v in flown[job].items() if k != "each"}
                each = np.array(flown[job]["each"])
                rank = np.sort(each)
                for q in (0.95, 0.99):
                    low, high = ends(len(each), q)
                    row[f"p{round(100 * q)}_interval"] = [
                        float(rank[low]),
                        float(rank[high]),
                    ]
                # The same random numbers for all rules, so differences are paired.
                base = again.get((level, "linear quadratic"))
                if base:
                    gap = each - np.array(flown[base]["each"])
                    half = 1.96 * gap.std(ddof=1) / np.sqrt(len(gap))
                    row["less_linear_quadratic"] = [float(gap.mean()), float(half)]
                out["result"].append({"wanted_rms_km": level, **row})
                print(
                    case[0],
                    case[2],
                    level,
                    row["rule"],
                    f"{row['value']:.3g}",
                    round(row["fuel_m_s_year"], 3),
                    round(row["rms_km"], 2),
                    round(row["corrections_per_year"]),
                    flush=True,
                )
            if args.output:
                args.output.write_text(
                    json.dumps(out, indent=1) + "\n", encoding="utf-8"
                )


if __name__ == "__main__":
    main()
