r"""The one-line rule on the Earth-Moon L2 halo in the DE440 ephemeris model.

The trajectory, the filter and the rows of the growing mode are those of
``station_keeping_ephemeris``. A burn chance comes every ``--chance`` hours. The rows
are scaled so that a burn along its best direction has the effect one, and ``x`` is
the e-folds of the mode to the next chance. With ``sigma`` the forecast error at a
chance, the sum of all later innovations in the scale of that chance, the predicted
fuel is the sum of ``C(x) sigma`` of ``station_keeping_one_line``. Three numbers stand
side by side:

* this prediction;
* the least fuel of the linear problem by the recursion along the trajectory;
* ships in the full equations with the cut ``t(x) sigma``, and with the burn to zero,
  on the same noise. With ``--side`` above zero they also burn along the direction
  of least later fuel, at most this multiple of the burn of the rule.

The ships have errors of the fixes, a random acceleration and an execution error of
1 % of the burn, but no fixed execution error and no error of reflectivity, unlike
the flights of ``station_keeping_ephemeris``. The first and last 30 days are left out,
so the default of ``--revs 9`` (133 days) counts only the 73 days between them.

Usage::

    PYTHONPATH="src;benchmarks" python \
        benchmarks/station_keeping_one_line_ephemeris.py --kernel de440s.bsp \
        --output FILE

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import station_keeping_ephemeris as model
from station_keeping_one_line import best_cut


def predict(law: dict, chance: int) -> dict:
    """Return the forecast errors, costs and cuts at the chances."""
    rows, level = law["rows"], law["level"]
    n = len(rows) - 1
    var = np.array([rows[k + 1] @ law["jumps"][k] @ rows[k + 1] for k in range(n)])
    later = np.zeros(n + 1)
    for k in range(n - 1, -1, -1):
        later[k] = (later[k + 1] + var[k]) * np.exp(2 * (level[k + 1] - level[k]))
    act = np.arange(n) % chance == 0
    at = np.flatnonzero(act)
    x = np.append(level[at[1:]], level[n]) - level[at]
    if x.mean() < 0:
        x = -x
    grid = np.linspace(max(0.005, x.min() * 0.98), x.max() * 1.02, 40)
    found = [best_cut(v) for v in grid]
    cost = np.interp(x, grid, [c for c, _ in found])
    cut = np.interp(x, grid, [t for _, t in found])
    sigma = np.sqrt(later[at])
    cuts = np.zeros(n)
    cuts[at] = cut * sigma
    return {"act": act, "at": at, "x": x, "sigma": sigma, "cost": cost, "cut": cuts}


def fly(
    ref: dict, law: dict, rule: dict, ships: int, side: float, seed: int
) -> list[dict]:
    """Fly ``ships`` with the shortened burn and as many with the burn to zero."""
    n, a = len(ref["steps"]), ref["steps"]
    act, rows = rule["act"], law["rows"]
    rng = np.random.default_rng(seed)
    # Cost of the later squared distances if corrections are almost free of weight.
    cost = np.eye(6)
    value = np.zeros((n, 6, 6))
    for k in range(n - 1, -1, -1):
        cost = a[k].T @ cost @ a[k]
        cost[:3, :3] += np.eye(3)
        value[k] = cost
        if act[k]:
            gain = np.linalg.solve(cost[3:, 3:] + 1e14 * np.eye(3), cost[3:])
            cost = cost - cost[:, 3:] @ gain
        cost = 0.5 * (cost + cost.T)
    count = 2 * ships
    start = rng.standard_normal((ships, 6)) @ np.linalg.cholesky(law["after"][-1]).T
    true = np.vstack([start, start])
    seen = np.zeros((count, 6))
    zero = np.arange(count) >= ships
    fuel, square = np.zeros(count), np.zeros(count)
    lost = np.zeros(count, bool)
    fix = np.r_[np.ones(3) * model.POSITION, np.ones(3) * model.VELOCITY * 1e-3]
    first, last = 24 * 30, n - 24 * 30
    for k in range(n):
        if act[k]:
            p = rows[k]
            m = seen @ p
            size = np.maximum(np.abs(m) - np.where(zero, 0, rule["cut"][k]), 0)
            u = np.outer(-np.sign(m) * size, p[3:])
            if side:
                s = -(seen @ value[k][:, 3:])
                s -= np.outer(s @ p[3:], p[3:])
                length = np.linalg.norm(s, axis=1, keepdims=True)
                stiff = np.einsum("ij,jk,ik->i", s, value[k][3:, 3:], s)
                push = np.minimum(
                    side * np.linalg.norm(u, axis=1),
                    length[:, 0] ** 3 / np.maximum(stiff, 1e-300),
                )
                u += s / np.maximum(length, 1e-300) * push[:, None]
            u[lost] = 0
            miss = np.tile(rng.standard_normal((ships, 1)), (2, 1))
            seen[:, 3:] += u
            true[:, 3:] += u * (1 + 0.01 * miss)
            if first <= k < last:
                fuel += np.linalg.norm(u, axis=1)
        x = ref["states"][k]
        z = model.go(ref["sky"], k * 3600.0, np.vstack([x + true, x]), 3600.0, 3, 1.0)
        true = z[:-1] - z[-1]
        kick = model.PUSH * 3.6 * rng.standard_normal((ships, 3))
        true[:, 3:] += np.tile(kick, (2, 1))
        lost |= np.linalg.norm(true[:, :3], axis=1) > 5000
        true[lost] = seen[lost] = 0
        seen = seen @ a[k].T
        look = true + fix * np.tile(rng.standard_normal((ships, 6)), (2, 1))
        seen += (look - seen) @ law["gains"][k].T
        square += (true[:, :3] ** 2).sum(1)
    years = (last - first) / 24 / 365.25
    out = []
    for name, group in (("shortened", ~zero), ("to zero", zero)):
        f = fuel[group & ~lost] / years * 1e3
        out.append(
            {
                "rule": name,
                "fuel_m_s_year": float(f.mean()),
                "standard_error": float(f.std() / len(f) ** 0.5),
                "lost": int(lost[group].sum()),
                "ships": ships,
                "rms_km": float(np.sqrt(square[group].mean() / n)),
            }
        )
    return out


def main() -> None:
    """Build the trajectory, predict, recurse, fly and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--chance", type=int, default=24)
    parser.add_argument("--ships", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--side", type=float, default=0.1)
    parser.add_argument("--revs", type=int, default=9)
    args = parser.parse_args()
    ref = model.reference(args.kernel, args.revs)
    law = model.linear(ref)
    rule = predict(law, args.chance)
    n = len(ref["steps"])
    inside = (rule["at"] >= 24 * 30) & (rule["at"] < n - 24 * 30)
    years = (n - 48 * 30) / 24 / 365.25
    predicted = (rule["cost"] * rule["sigma"])[inside].sum() / years * 1e3
    recursion = model.least(ref, law, args.chance, 1e-6)["fuel"]
    case = {
        "chance_hours": args.chance,
        "seed": args.seed,
        "revs": args.revs,
        "days": ref["days"],
        "side": args.side,
        "e_folds_per_chance": [float(rule["x"].min()), float(rule["x"].max())],
        "mean_sigma_cm_s": float(rule["sigma"][inside].mean() * 1e5),
        "one_line_m_s_year": float(predicted),
        "recursion_m_s_year": float(recursion),
    }
    print(json.dumps(case), flush=True)
    case["flights"] = fly(ref, law, rule, args.ships, args.side, args.seed)
    for flight in case["flights"]:
        flight["over_one_line"] = flight["fuel_m_s_year"] / case["one_line_m_s_year"]
    print(json.dumps(case["flights"], indent=1))
    if args.output:
        # One file holds one case for each chance, side part, seed and length.
        cases = []
        if args.output.exists():
            cases = json.loads(args.output.read_text(encoding="utf-8"))
        key = ("chance_hours", "side", "seed", "revs")
        cases = [c for c in cases if any(c[k] != case[k] for k in key)] + [case]
        args.output.write_text(json.dumps(cases, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
