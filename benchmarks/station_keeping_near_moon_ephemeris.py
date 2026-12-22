r"""The shortened burn on the 9:2 orbit near the Moon in an ephemeris model.

The Moon-centred equations are those of ``station_keeping_ephemeris``: point masses
for the Moon, the Earth, the Sun and Jupiter from DE440s, the oblateness of the Moon
and the pressure of sunlight. The reference orbit is found by multiple shooting from
the orbit of the three-body problem, with eight arcs a turn over 65 turns.

Computed:

* the reference: range of perilune and apolune, the last gap, and the growth of the
  unstable mode from one apolune to the next;
* the price, at the next burn, of a push at the three desaturations of a turn;
* the fuel of the one-line law, the least and for burns to zero, and by a linear
  simulation the factor for a ship that starts on the reference;
* the fuel of ships in the full equations over 55 turns, one burn at each apolune,
  which keeps ``vx`` of the turning frame at the 7th perilune that of the reference.

Errors, three sigma for each axis unless said otherwise: navigation 1.5 km and
0.8 cm/s, four desaturations of 1 cm/s a turn (3.15 h before perilune, at it, 3.15 h
after, and at the burn), execution 0.5 % (one sigma), 1 degree and 1.42 mm/s. Burns
below 0.15 cm/s are not made. The burn is computed from the true state and the ship is
then moved by the navigation error.

Four rules fly on the same noise: ``zero`` burns all of the asked burn, ``shortened``
burns ``|M| - t sigma`` with the cut computed beforehand from the prices of the errors,
``partial`` burns 0.8 of it, and ``threshold`` burns all of it if it is larger than the
best threshold for the growth of the turn, from ``station_keeping_trigger.json``.

Left out: errors of sunlight and of insertion, a navigation filter, and errors of the
model of the forces.

Usage::

    PYTHONPATH="src;benchmarks" python \
        benchmarks/station_keeping_near_moon_ephemeris.py \
        --kernel de440s.bsp --output FILE

"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.integrate._ivp import dop853_coefficients as dop
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from station_keeping_ephemeris import EPOCH, MOON, Sky, pull
from station_keeping_one_line import K, best_cut
from station_keeping_radio_year import orbit, radius, step_size
from station_keeping_radio_year import step as three_body_step

DAY = 86400.0
PERIOD = 6.5622470386 * DAY  # one turn of the 9:2 orbit
TURNS = 65  # turns of the reference
ARCS = 8  # arcs of the shooting in one turn
FLOWN = 55
HORIZON = 7  # the targeted perilune after the burn
GAP = 0.02 * PERIOD  # 3.15 h between a desaturation and perilune
STAGES = 12
TABLEAU, WEIGHTS = dop.A[:STAGES, :STAGES], dop.B
NODES = dop.C[:STAGES]
STEP = 0.25 / np.sqrt(MOON)
LONGEST = 5 * 3600.0
RULES = ("zero", "shortened", "partial", "threshold")
TRIGGERS = Path(__file__).parent / "results" / "station_keeping_trigger.json"
PART = 0.8
PASSES = {3: 1, HORIZON: 4}  # passes of the targeter for each horizon
SMALLEST = 0.15  # cm/s
SHIPS = 40
SEEDS = (1, 2, 3)


# Motion ------------------------------------------------------------------------------


def motion(sky: Sky, t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the rates of states, one row each."""
    return np.hstack([y[:, 3:6], pull(sky, t, y[:, :3], 1.0)])


def variation(sky: Sky, t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the rates of states with their transition matrices.

    The gradient of the full acceleration is taken by central differences, 50 m to
    each side.
    """
    n = len(y)
    shifts = [s * 0.05 * np.eye(3)[j] for s in (1, -1) for j in range(3)]
    places = np.vstack([y[:, :3] + d for d in shifts])
    times = np.tile(np.broadcast_to(t, (n,)), 6)
    found = pull(sky, times, places, 1.0).reshape(2, 3, n, 3)
    gradient = np.moveaxis((found[0] - found[1]) / 0.1, 0, 2)
    phi = y[:, 6:].reshape(-1, 6, 6)
    rate = np.concatenate([phi[:, 3:], gradient @ phi[:, :3]], 1)
    return np.hstack([motion(sky, t, y), rate.reshape(-1, 36)])


def rk8(rates: Callable, sky: Sky, t, y: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Return the states after the times ``h``, a Runge-Kutta step of order eight."""
    k = np.empty((STAGES,) + y.shape)
    k[0] = rates(sky, t, y)
    for s in range(1, STAGES):
        inside = y + h[:, None] * np.tensordot(TABLEAU[s, :s], k[:s], 1)
        k[s] = rates(sky, t + NODES[s] * h, inside)
    return y + h[:, None] * np.tensordot(WEIGHTS, k, 1)


def paces(y: np.ndarray) -> np.ndarray:
    """Return the time step of each row."""
    return np.minimum(STEP * np.linalg.norm(y[:, :3], axis=1) ** 1.5, LONGEST)


def advance(sky: Sky, t, y: np.ndarray, span, rates: Callable = motion) -> np.ndarray:
    """Return each row carried forward by its own time ``span``, not negative."""
    y = y.copy()
    left = np.broadcast_to(np.asarray(span, float), (len(y),)).copy()
    t = np.broadcast_to(np.asarray(t, float), (len(y),)).copy()
    live = np.flatnonzero(left > 1e-6)
    while live.size:
        h = np.minimum(paces(y[live]), left[live])
        y[live] = rk8(rates, sky, t[live], y[live], h)
        t[live] += h
        left[live] -= h
        live = live[left[live] > 1e-6]
    return y


def closing(y: np.ndarray) -> np.ndarray:
    """Return ``r . v``, which changes sign at an apse."""
    return (y[:, :3] * y[:, 3:6]).sum(1)


def apse(
    sky: Sky, t, y: np.ndarray, kind: str, count: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Fly to the ``count``-th perilune or apolune; return times and states.

    ``kind`` is ``peri`` or ``apo``. A row that leaves the region is returned as NaN.
    """
    y = y.copy()
    m = len(y)
    t = np.broadcast_to(np.asarray(t, float), (m,)).copy()
    left = np.full(m, count)
    live = np.arange(m)
    sign = 1.0 if kind == "peri" else -1.0
    for _ in range(4000):
        w, now = y[live], t[live]
        h = paces(w)
        new = rk8(motion, sky, now, w, h)
        r = np.linalg.norm(new[:, :3], axis=1)
        before, after = closing(w) * sign, closing(new) * sign
        near = r < 25000 if kind == "peri" else r > 40000
        hit = (before < 0) & (after >= 0) & near
        bad = (r > 150000) | (r < 1750) | ~np.isfinite(r)
        left[live[hit]] -= 1
        done = hit & (left[live] == 0)
        if done.any():
            q, start, most = w[done], now[done], h[done]
            part = most * before[done] / (before[done] - after[done])
            for _ in range(5):
                p = rk8(motion, sky, start, q, part)
                a = pull(sky, start + part, p[:, :3], 1.0)
                slope = (p[:, 3:6] ** 2).sum(1) + (p[:, :3] * a).sum(1)
                part = np.clip(part - closing(p) / slope, 0, most)
            i = live[done]
            y[i] = rk8(motion, sky, start, q, part)
            t[i] = start + part
        y[live[bad & ~done]] = np.nan
        keep = ~(done | bad)
        j = live[keep]
        y[j] = new[keep]
        t[j] = now[keep] + h[keep]
        live = j
        if live.size == 0:
            break
    return t, y


def along_line(sky: Sky, t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return ``vx``, the velocity along the Earth-Moon line in the turning frame."""
    e = -sky(t)[0]
    v = -sky.rate(t)[:, :3]
    far = np.linalg.norm(e, axis=1)[:, None]
    w = np.cross(e, v) / far**2
    return ((y[:, 3:6] - np.cross(w, y[:, :3])) * e / far).sum(1)


# Reference ---------------------------------------------------------------------------


def phases() -> np.ndarray:
    """Return states of the three-body orbit at the middles of the arcs of a turn."""
    o = orbit()
    period = o["n"] * o["dt"] / (o["day"] * DAY)
    out = np.empty((ARCS, 6))
    for i in range(ARCS):
        goal = (i + 0.5) / ARCS * period
        w, done = o["states"][0][:, None].copy(), 0.0
        while goal - done > 1e-13:
            h = min(float(step_size(radius(w))[0] * 0.5), goal - done)
            w = three_body_step(w, h)
            done += h
        out[i] = w[:, 0]
    return out


def first_guess(sky: Sky, t: np.ndarray) -> np.ndarray:
    """Put the three-body orbit into the true and breathing frame of the Moon."""
    o = orbit()
    mu, length, day = o["mu"], o["length"], o["day"]
    table = phases()
    y = np.zeros((len(t), 6))
    for i, s in enumerate(t):
        r = -sky(s)[0]
        v = -sky.rate(s)[:3]
        far = np.linalg.norm(r)
        turn = np.cross(r, v)
        side = np.cross(turn, r)
        e = np.array(
            [r / far, side / np.linalg.norm(side), turn / np.linalg.norm(turn)]
        )
        w = turn / np.linalg.norm(turn) / (day * DAY)
        q = table[i % ARCS]
        place = (q[:3] - [1 - mu, 0, 0]) * length
        drift = q[3:] * length / (day * DAY)
        y[i, :3] = place @ e
        y[i, 3:] = drift @ e + np.cross(w, y[i, :3])
    return y


def shoot(sky: Sky, turns: int) -> dict:
    """Return the nodes of the reference and the transition matrices of the arcs."""
    n = turns * ARCS
    t = (np.arange(n + 1) + 0.5) * PERIOD / ARCS
    y = first_guess(sky, t)
    begin = y.copy()
    unit = np.array([1e2] * 3 + [1e-3] * 3)
    limit = np.array([1e3] * 3 + [0.05] * 3)
    for passes in range(60):
        start = np.hstack([y[:-1], np.tile(np.eye(6).ravel(), (n, 1))])
        end = advance(sky, t[:-1], start, PERIOD / ARCS, variation)
        maps = end[:, 6:].reshape(-1, 6, 6)
        gap = ((end[:, :6] - y[1:]) / unit).ravel()
        worst = float(np.abs(gap).max())
        print("shooting", passes, "gap", worst, flush=True)
        if worst < 1e-8:
            break
        a = lil_matrix((6 * n, 6 * (n + 1)))
        for i in range(n):
            a[6 * i : 6 * i + 6, 6 * i : 6 * i + 6] = maps[i] * unit / unit[:, None]
            a[6 * i : 6 * i + 6, 6 * i + 6 : 6 * i + 12] = -np.eye(6)
        a = a.tocsr()
        # The least change of all nodes that closes the gaps.
        move = (a.T @ spsolve((a @ a.T).tocsc(), -gap)).reshape(-1, 6) * unit
        y = y + move * min(1.0, 3.0 / np.abs(move / limit).max())
    moved = float(np.linalg.norm((y - begin)[:, :3], axis=1).max())
    return {"t": t, "y": y, "maps": maps, "gap": worst, "moved_km": moved}


def apses(sky: Sky, ref: dict) -> None:
    """Add perilunes and apolunes, each found from the node before it."""
    t, y = ref["t"], ref["y"]
    ends = advance(sky, t[:-1], y[:-1], np.diff(t))
    first, last = closing(y[:-1]), closing(ends)
    low, high = [], []
    for i in range(len(t) - 1):
        if first[i] < 0 <= last[i]:
            s, z = apse(sky, t[i], y[i : i + 1], "peri")
            low.append(np.r_[s, z[0]])
        if first[i] > 0 >= last[i]:
            s, z = apse(sky, t[i], y[i : i + 1], "apo")
            high.append(np.r_[s, z[0], i])
    ref["low"], ref["high"] = np.array(low), np.array(high)


def growing_rows(ref: dict) -> None:
    """Add the row of the growing mode at each node and its logarithmic size."""
    n = len(ref["t"])
    p = np.ones(6) * np.r_[[1e-5] * 3, [1.0] * 3]
    rows, level = np.zeros((n, 6)), np.zeros(n)
    rows[-1] = p / np.linalg.norm(p[3:])
    for i in range(n - 2, -1, -1):
        q = rows[i + 1] @ ref["maps"][i]
        size = np.linalg.norm(q[3:])
        rows[i], level[i] = q / size, level[i + 1] + np.log(size)
    ref["rows"], ref["level"] = rows, level


def row_at(sky: Sky, ref: dict, t: float, z: np.ndarray, node: int) -> tuple:
    """Carry the row of node ``node + 1`` back to the state ``z`` at time ``t``."""
    start = np.hstack([z, np.eye(6).ravel()])[None]
    end = advance(sky, t, start, ref["t"][node + 1] - t, variation)
    q = ref["rows"][node + 1] @ end[0, 6:].reshape(6, 6)
    size = np.linalg.norm(q[3:])
    return q / size, ref["level"][node + 1] + np.log(size)


def perilune_after(ref: dict, turn: int) -> int:
    """Return the number of the first perilune after the burn of ``turn``."""
    return int(np.searchsorted(ref["low"][:, 0], ref["high"][turn, 0]))


def prices(sky: Sky, ref: dict, flown: int) -> dict:
    """Return the growth of each turn and the prices of the errors.

    The price of a push is its effect on the next burn in units of its own size, for
    pushes 3.15 h before perilune, at it and 3.15 h after. The price of the position
    is the burn in cm/s for an error of 1 km at the burn.
    """
    t, y, low = ref["t"], ref["y"], ref["low"]
    found = [
        row_at(sky, ref, a[0], a[1:7], int(a[7])) for a in ref["high"][: flown + 2]
    ]
    rows = np.array([r for r, _ in found])
    level = np.array([v for _, v in found])
    pushes = []
    for k in range(flown + 1):
        peri = low[perilune_after(ref, k)]
        row = []
        for offset in (-GAP, 0.0, GAP):
            s = peri[0] + offset
            node = int(np.searchsorted(t, s) - 1)
            if offset >= 0:
                z = advance(sky, peri[0], peri[None, 1:7], offset)[0]
            else:
                z = advance(sky, t[node], y[node : node + 1], s - t[node])[0]
            row.append(np.exp(row_at(sky, ref, s, z, node)[1] - level[k + 1]))
        pushes.append(row)
    return {
        "x": level[:-1] - level[1:],
        "pushes": np.array(pushes),
        "position": np.linalg.norm(rows[:, :3], axis=1) * 1e5,
    }


# The law -----------------------------------------------------------------------------


def thresholds(x: np.ndarray) -> np.ndarray:
    """Return the best threshold in units of ``sigma`` for ``x`` e-folds a turn."""
    rows = json.loads(TRIGGERS.read_text(encoding="utf-8"))["trigger"]
    rows = [r for r in rows if not r["smallest_over_spread"]]
    known = np.log([r["growth"] for r in rows])
    return np.interp(x, known, [r["best_trigger"] for r in rows])


def law(price: dict, flown: int) -> dict:
    """Return the cuts in cm/s and the fuel of the one-line law in cm/s.

    The variance added in turn ``k`` is that of the navigation, the four
    desaturations and the smallest burn error, in units of the burn of turn ``k + 1``.
    """
    x = price["x"][: flown + 1]
    a = np.exp(x)
    navigation = (0.5 * price["position"][: flown + 1]) ** 2 + (0.8 / 3) ** 2
    s2 = (
        a**2 * (navigation + (0.142 / 3) ** 2)
        + (price["pushes"] ** 2).sum(1) / 9
        + 1 / 9
    )
    h = np.zeros(flown + 2)
    h[-1] = s2[-1] / (a[-1] ** 2 - 1)
    for k in range(flown, -1, -1):
        h[k] = (h[k + 1] + s2[k]) / a[k] ** 2
    found = np.array([best_cut(v) for v in x])
    sigma = np.sqrt(h[: flown + 1])
    # ``best_cut`` returns the fuel per chance and the cut in units of sigma.
    return {
        "a": a,
        "s2": s2,
        "cut": found[:, 1] * sigma,
        "threshold": thresholds(x) * sigma,
        "least": found[:, 0] * sigma,
        "to_zero": (2 / np.pi) ** 0.5 * np.sqrt(s2[: flown - 1]),
    }


def start_factor(plan: dict, flown: int, ships: int = 200_000, seed: int = 1) -> dict:
    """Return the fuel of ``flown`` linear burns from zero against a settled start.

    The deviation ``M`` in units of the burn follows ``M' = a (M - u) + sqrt(s2) Z``
    with the growth of each turn. The settled start has 20 turns before, with the
    numbers of the first turn.
    """
    rng = np.random.default_rng(seed)
    a, s, cut = plan["a"], np.sqrt(plan["s2"]), plan["cut"]
    out = {}
    for name, warm in (("zero", 0), ("settled", 20)):
        m, fuel = np.zeros(ships), np.zeros(ships)
        for turn in range(-warm, flown):
            k = max(turn, 0)
            u = np.sign(m) * np.maximum(np.abs(m) - cut[k], 0)
            if turn >= 0:
                fuel += np.abs(u)
            m = a[k] * (m - u) + s[k] * rng.standard_normal(ships)
        out[name] = float(fuel.mean())
    return {
        "factor": out["zero"] / out["settled"],
        "settled_over_law": out["settled"] / float(plan["least"][:flown].sum()),
        "zero_over_law": out["zero"] / float(plan["least"][:flown].sum()),
    }


# Flights -----------------------------------------------------------------------------


def target(sky: Sky, t: np.ndarray, z: np.ndarray, goals: dict) -> tuple:
    """Return the burns in km/s and the mean size of the gradient of ``vx``.

    The burn is the least one that gives ``vx`` of ``goals[H]`` at the ``H``-th
    perilune. One Newton pass for ``H = 3`` gives the start; up to four passes follow
    for ``H = 7``. The gradient is taken by forward differences in the first pass of a
    horizon and then kept, so the later passes fly each ship once.
    """
    ships = len(z)
    u = np.zeros((ships, 3))
    eps = 1e-6
    for horizon, goal in goals.items():
        for number in range(PASSES[horizon]):
            shifts = [np.zeros((ships, 3))]
            if number == 0:
                shifts += [np.tile(eps * np.eye(3)[j], (ships, 1)) for j in range(3)]
            start = np.vstack([z + np.hstack([0 * u, u + d]) for d in shifts])
            ts, ys = apse(sky, np.tile(t, len(shifts)), start, "peri", horizon)
            v = along_line(sky, ts, ys).reshape(len(shifts), ships) - goal
            if number == 0:
                gradient = ((v[1:] - v[0]) / eps).T
                square = (gradient * gradient).sum(1)
            new = gradient * (((gradient * u).sum(1) - v[0]) / square)[:, None]
            change = new - u
            size = np.linalg.norm(change, axis=1)
            change *= np.minimum(1, 2e-3 / np.maximum(size, 1e-30))[:, None]
            change[~np.isfinite(change)] = 0
            u = u + change
            if np.nanmax(size) < 2e-8:
                break
    return u, float(np.nanmean(np.sqrt(square)))


def fly(job: tuple) -> dict:
    """Fly the ships of one seed, all rules on the same noise."""
    kernel, ref, cuts, least, seed, ships, flown = job
    begun = time.time()
    sky = Sky(kernel, TURNS * PERIOD / DAY + 30, EPOCH)
    low, high = ref["low"], ref["high"]
    wanted = along_line(sky, low[:, 0], low[:, 1:7])
    rng = np.random.default_rng(seed)
    count = len(RULES) * ships
    rule = np.repeat(np.arange(len(RULES)), ships)
    z = np.repeat(high[0:1, 1:7], count, 0)
    t = np.full(count, high[0, 0])
    fuel, skipped = np.zeros(count), np.zeros(count)
    slopes = []

    def noise(size: float, width: int = 3) -> np.ndarray:
        """Return the same normal numbers for all rules."""
        return np.tile(size * rng.standard_normal((ships, width)), (len(RULES), 1))

    for k in range(flown):
        first = perilune_after(ref, k)
        goals = {h: wanted[first + h - 1] for h in (3, HORIZON)}
        burn, slope = target(sky, t, z, goals)
        slopes.append(slope * 1e3 / 1e5)
        size = np.linalg.norm(burn, axis=1) * 1e5
        short = np.maximum(size - cuts[k], 0) / np.maximum(size, 1e-30)
        factor = np.choose(
            rule, [np.ones(count), short, np.full(count, PART), size > least[k]]
        )
        burn = burn * factor[:, None]
        burn[np.linalg.norm(burn, axis=1) < SMALLEST * 1e-5] = 0
        burn[~np.isfinite(burn)] = 0
        made = np.linalg.norm(burn, axis=1)
        fuel += made
        skipped += made == 0
        scaled = burn * (1 + 0.005 * noise(1.0, 1))
        z[:, 3:] += scaled + made[:, None] * noise(np.pi / 540)
        z[:, 3:] += (made > 0)[:, None] * noise(0.142e-5 / 3)
        z[:, :3] += noise(0.5)
        z[:, 3:] += noise(0.8e-5 / 3)
        to_perilune = low[first, 0] - high[k, 0]
        for wait in (to_perilune - GAP, GAP, GAP):
            z = advance(sky, t, z, wait)
            t = t + wait
            z[:, 3:] += noise(1e-5 / 3)
        t, z = apse(sky, t, z, "apo")
        z[:, 3:] += noise(1e-5 / 3)
    years = (high[flown, 0] - high[0, 0]) / DAY / 365.25
    yearly = fuel * 1e3 / years
    kept = np.isfinite(yearly) & np.isfinite(z[:, 0])
    split = partial(np.split, indices_or_sections=len(RULES))
    result = {
        "seed": seed,
        "yearly": split(yearly),
        "skipped": split(skipped),
        "kept": split(kept),
        "vx_m_s_per_burn_cm_s": float(np.mean(slopes)),
        "phase_hours": float(np.nanstd(t - high[flown, 0]) / 3600),
        "seconds": time.time() - begun,
    }
    print(
        "seed",
        seed,
        *(
            f"{name} {y[ok].mean():.4f}"
            for name, y, ok in zip(RULES, result["yearly"], result["kept"], strict=True)
        ),
        f"[{result['seconds']:.0f} s]",
        flush=True,
    )
    return result


def summary(flights: list[dict], index: int) -> dict:
    """Return the numbers of one rule over all seeds."""
    y = np.concatenate([f["yearly"][index] for f in flights])
    ok = np.concatenate([f["kept"][index] for f in flights])
    skipped = np.concatenate([f["skipped"][index] for f in flights])
    return {
        "mean_m_s_year": float(y[ok].mean()),
        "standard_error": float(y[ok].std() / ok.sum() ** 0.5),
        "p99": float(np.quantile(y[ok], 0.99)),
        "skipped_burns": float(skipped[ok].mean()),
        "lost": int((~ok).sum()),
        "mean_by_seed": {
            str(f["seed"]): float(f["yearly"][index][f["kept"][index]].mean())
            for f in flights
        },
    }


def main() -> None:
    """Build the reference, price the errors, fly the rules and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--turns", type=int, default=TURNS)
    parser.add_argument("--flown", type=int, default=FLOWN)
    parser.add_argument("--ships", type=int, default=SHIPS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.turns > TURNS or args.turns < args.flown + HORIZON + 2:
        parser.error(f"need flown + {HORIZON + 2} <= turns <= {TURNS}")
    begun = time.time()
    sky = Sky(args.kernel, TURNS * PERIOD / DAY + 30, EPOCH)
    ref = shoot(sky, args.turns)
    apses(sky, ref)
    growing_rows(ref)
    flown = args.flown
    price = prices(sky, ref, flown)
    plan = law(price, flown)
    high = ref["high"]
    years = (high[flown, 0] - high[0, 0]) / DAY / 365.25
    least = float(plan["least"][:flown].sum()) / 100 / years
    start = start_factor(plan, flown)
    x = price["x"][:flown]
    low_range = np.linalg.norm(ref["low"][:, 1:4], axis=1)
    high_range = np.linalg.norm(high[:, 1:4], axis=1)
    result = {
        "turns_of_the_reference": args.turns,
        "turns_flown": flown,
        "perilune_range_km": [float(low_range.min()), float(low_range.max())],
        "apolune_range_km": [float(high_range.min()), float(high_range.max())],
        "final_gap": ref["gap"],
        "largest_move_from_the_three_body_orbit_km": ref["moved_km"],
        "e_folds_per_turn": {
            "least": float(x.min()),
            "mean": float(x.mean()),
            "largest": float(x.max()),
        },
        "push_prices_at_the_next_burn": price["pushes"].mean(0).tolist(),
        "position_price_cm_s_per_km": float(price["position"][:flown].mean()),
        "K": K,
        "mean_cut_cm_s": float(plan["cut"].mean()),
        "law_least_settled_m_s_year": least,
        "law_least_start_at_zero_m_s_year": least * start["factor"],
        "law_to_zero_start_at_zero_m_s_year": float(plan["to_zero"].sum())
        / 100
        / years,
        "start_factor": start,
    }
    print(json.dumps(result, indent=1), flush=True)
    print(f"reference and law {time.time() - begun:.0f} s", flush=True)
    small = {"low": ref["low"], "high": high}
    jobs = [
        (args.kernel, small, plan["cut"], plan["threshold"], seed, args.ships, flown)
        for seed in args.seeds
    ]
    with ProcessPoolExecutor(min(args.workers, len(jobs))) as pool:
        flights = list(pool.map(fly, jobs))
    result["ships"] = args.ships * len(args.seeds)
    result["seeds"] = args.seeds
    result["vx_m_s_per_burn_cm_s"] = float(
        np.mean([f["vx_m_s_per_burn_cm_s"] for f in flights])
    )
    result["phase_at_the_end_hours"] = float(
        np.mean([f["phase_hours"] for f in flights])
    )
    result["rules"] = {name: summary(flights, i) for i, name in enumerate(RULES)}
    print(json.dumps(result["rules"], indent=1))
    print(f"total {time.time() - begun:.0f} s", flush=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
