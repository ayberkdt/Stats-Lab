r"""Radio tracking and one-year flights on the 9:2 near-Moon orbit.

The orbit is "Earth-Moon L2, near the Moon" of ``station_keeping_bounds``, in the
restricted three-body problem. Three parts.

``schedules``: a linearised filter of range and range-rate from the three stations of
the Deep Space Network on the rotating Earth (Goldstone, Madrid, Canberra; at each
hour the one that sees the ship highest, a new range bias at each change), one-hour
steps, nine turns that repeat. The state holds the six
deviations, a slowly changing scale of the pressure of sunlight and a range bias that
is new at every pass. Each tracking schedule gets the least fuel of the growing mode.
With ``--search`` all schedules of three passes of eight hours a turn are added (969,
several minutes).

``flights``: one year in the full equations. A burn at each apolune aims at ``v_x = 0``
at the sixth crossing of ``y = 0`` near the Moon, the crossing targeter of AAS 18-388
in outline; one pass of eight hours ends at that apolune. Rules: ``zero`` burns all of
it, ``skip`` burns only above 0.5 cm/s, ``cov`` burns ``|M| - t sigma`` with ``sigma``
from the covariance of the filter, ``seen`` takes ``sigma`` from the changes of the
asked burn that have been observed. Each ship runs a fixed-gain filter whose
measurements are **linear in the deviation from the reference**, not true range and
range-rate; there is no time between the last measurement and the burn.

``published``: the test of AAS 18-388 Table 2, without a filter of measurements:
independent random errors of each fix of 10 km and 10 cm/s, desaturation 3 cm/s and
execution 1.42 mm/s + 1.5 %, all three sigma. The paper reports 1.95 m/s a year with
1.6 of 56 burns skipped below 0.15 cm/s and 1.84 with 25.7 skipped below 3 cm/s. Its
errors of the pressure of sunlight, of attitude and of insertion are left out here.

Sizes of the errors: D. C. Davis et al., AAS 18-388 (NTRS 20180006800), Table 2, and
C. P. Newman, J. R. Hollister, D. C. Davis, AAS 24-151 (NTRS 20240000552), Tables 5
and 6 (range 1 m and bias 7.5 m, range-rate 0.1 mm/s, desaturation 3.33 mm/s,
execution 0.47 mm/s and 0.5 %, reflecting area 30 %, one sigma). Assumed here and not
from these sources: the acceleration of sunlight 3.93e-8 m/s^2, the correlation time of
30 days, the coordinates of the stations, and the noise of one hour (range 1 m over
the root of 12, range-rate 1 mm/s over the root of 60).

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_radio_year.py \
        --part flights --output FILE

``--part`` is ``schedules``, ``flights``, ``published`` or ``all``. An existing output
file keeps the parts that are not run.

"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate._ivp import dop853_coefficients as dop
from station_keeping_hours import hourly, least_fuel
from station_keeping_one_line import K, best_cut

ORBIT = "Earth-Moon L2, near the Moon"
TURNS = 9  # turns after which the tracking schedule repeats
TURNS_PER_YEAR = 55.66
FLOWN = 56  # turns of one flight
PASS = 8  # longest pass with one range bias, in steps of one hour
# North latitude and east longitude in degrees: Goldstone, Madrid, Canberra.
STATIONS = ((35.4, 243.1), (40.4, 355.8), (-35.4, 149.0))
SIDEREAL_DAY = 86164.1
SYNODIC_MONTH = 29.530588 * 86400
SIDEREAL_MONTH = 27.321661 * 86400
STAGES = 12
TABLEAU, WEIGHTS = dop.A[:STAGES, :STAGES], dop.B


@lru_cache(maxsize=1)
def orbit() -> dict:
    """Return the hourly model of the orbit and a few numbers derived from it."""
    o = hourly(ORBIT)
    mu = float(o["ratio"])
    moon = np.array([1.0 - mu, 0.0, 0.0])
    distance = np.linalg.norm(o["states"][:, :3] - moon, axis=1)
    length, speed, day = o["scale"]
    return {
        "mu": mu,
        "length": length,
        "speed": speed,
        "day": day,
        "cm_s": speed * 100,
        "n": len(o["steps"]),
        "steps": o["steps"],
        "states": o["states"],
        "rows": o["rows"],
        "grow": float(o["grow"]),
        "dt": float(o["hours"]) * 3600,
        "perilune": int(np.argmin(distance)),
        "distance": distance,
    }


# Tracking ----------------------------------------------------------------------------


def model(
    sun_push: float = 3.93e-8,
    sun_spread: float = 0.3,
    range_rate: float = 1e-3 / 60**0.5,
    ranging: float = 1 / 12**0.5,
    bias: float = 7.5,
    desaturation: float = 3.33e-3 / 3**0.5,
    execution: float = 0.47e-3 / 3**0.5,
    when: tuple[int, ...] | None = None,
) -> dict:
    """Return matrices, noise, measurements and prices of all steps of ``TURNS`` turns.

    Push of the sunlight in m/s^2, measurement errors of one hour in m and m/s, errors
    of desaturation and execution in m/s per axis; ``when`` are the steps of a turn
    with a desaturation.
    """
    o = orbit()
    n, mu, dt = o["n"], o["mu"], o["dt"]
    length, speed = o["length"], o["speed"]
    total = n * TURNS
    a = np.zeros((n, 8, 8))
    a[:, :6, :6] = o["steps"]
    a[:, 6, 6] = np.exp(-dt / 86400 / 30)
    a[:, 7, 7] = 1.0
    a = np.tile(a, (TURNS, 1, 1))
    t = np.arange(total) * dt
    angle = -(2 * np.pi / SYNODIC_MONTH) * t
    sun = np.stack([-np.cos(angle), -np.sin(angle), 0 * angle], 1) * sun_push
    for k in range(total):
        a[k, :3, 6] = sun[k] * dt * dt / 2 / (length * 1e3)
        a[k, 3:6, 6] = sun[k] * dt / speed
    q = np.zeros((total, 8, 8))
    q[:, 6, 6] = sun_spread**2 * (1 - np.exp(-2 * dt / 86400 / 30))
    axes = [3, 4, 5]
    in_turn = np.arange(total) % n
    perilune = o["perilune"]
    if when is None:
        when = (perilune - 3, perilune, perilune + 3, 0)
    for step, size in [(j, desaturation) for j in when] + [(0, execution)]:
        q[np.flatnonzero(in_turn == step % n)[:, None], axes, axes] += (
            size / speed
        ) ** 2
    # Stations on the rotating Earth, whose axis leans 23.4 degrees.
    states = np.tile(o["states"], (TURNS, 1))
    after = np.roll(states, -1, 0)
    times = t + dt
    earth = np.array([-mu, 0, 0])
    spin, lean = 2 * np.pi / SIDEREAL_DAY, 0.4091
    turn_moon = -(2 * np.pi / SIDEREAL_MONTH) * times
    cos, sin = np.cos(turn_moon), np.sin(turn_moon)
    tilt = np.array(
        [
            [1, 0, 0],
            [0, np.cos(lean), -np.sin(lean)],
            [0, np.sin(lean), np.cos(lean)],
        ]
    )

    def turning(w: np.ndarray) -> np.ndarray:
        return np.stack(
            [cos * w[:, 0] - sin * w[:, 1], sin * w[:, 0] + cos * w[:, 1], w[:, 2]], 1
        )

    radius = 6378.0
    pole = np.array([0, 0, 2 * np.pi / SIDEREAL_MONTH])
    measures, elevation = [], []
    for latitude, longitude in np.radians(STATIONS):
        h = spin * times + longitude
        up = np.stack(
            [
                np.cos(latitude) * np.cos(h),
                np.cos(latitude) * np.sin(h),
                np.full(total, np.sin(latitude)),
            ],
            1,
        )
        rate_up = np.stack([-np.sin(h), np.cos(h), 0 * h], 1) * np.cos(latitude) * spin
        s = turning(up @ tilt.T)
        ds = turning(rate_up @ tilt.T) - np.cross(pole, s)
        d = (after[:, :3] - earth) * length - s * radius
        v = after[:, 3:] * speed / 1e3 - ds * radius
        r = np.linalg.norm(d, axis=1)
        line = d / r[:, None]
        across = (v - (v * line).sum(1)[:, None] * line) / r[:, None]
        h2 = np.zeros((total, 2, 8))
        h2[:, 0, :3] = line * length * 1e3 / ranging
        h2[:, 0, 7] = bias / ranging
        h2[:, 1, :3] = across * length * 1e3 / range_rate
        h2[:, 1, 3:6] = line * speed / range_rate
        measures.append(h2)
        elevation.append((line * s).sum(1))
    # The price of the growing mode carried back through all turns.
    price = np.zeros((total + 1, 8))
    price[total] = np.r_[o["rows"][0] / o["grow"] ** TURNS, 0, 0]
    for _ in range(2):
        for k in range(total - 1, -1, -1):
            price[k] = a[k].T @ price[k + 1]
            price[k, 7] = 0
        price[total, 6] = price[0, 6] / o["grow"] ** TURNS
    return {
        "A": a,
        "Q": q,
        "H": np.array(measures),
        "elevation": np.array(elevation),
        "price": price,
    }


def schedule(starts: list[int], length: int = PASS) -> np.ndarray:
    """Return the tracked steps if a pass begins at each of ``starts`` every turn."""
    n = orbit()["n"]
    on = np.zeros(n * TURNS, bool)
    for turn in range(TURNS):
        for start in starts:
            on[(turn * n + start + np.arange(length)) % (n * TURNS)] = True
    return on


def filtered(m: dict, on: np.ndarray, turns: int = 2) -> dict:
    """Run the periodic filter for several schedules, one row of ``on`` each.

    Returns the variance that each fix adds to the price of the growing mode, the
    velocity error in cm/s, the variance of the price after each step, the gains and
    the station of each step.
    """
    o = orbit()
    total = o["n"] * TURNS
    count = len(on)
    start = [(10 / o["length"]) ** 2] * 3 + [(0.1 / o["speed"]) ** 2] * 3 + [0.09, 1.0]
    p = np.tile(np.diag(start), (count, 1, 1))
    added, error = np.zeros((count, total)), np.zeros((count, total))
    spread = np.zeros((count, total))
    gains = np.zeros((count, total, 8, 2))
    # At every step the station that sees the ship highest.
    station = np.tile(np.argmax(m["elevation"], 0), (count, 1))
    new = on & (~np.roll(on, 1, 1) | (station != np.roll(station, 1, 1)))
    for s in range(count):
        length = 0
        for k in range(total):
            length = length + 1 if on[s, k] else 0
            if on[s, k] and (length - 1) % PASS == 0:
                new[s, k] = True
    for _ in range(turns):
        for k in range(total):
            p = m["A"][k] @ p @ m["A"][k].T + m["Q"][k]
            b = new[:, k]
            p[b, 7, :] = 0
            p[b, :, 7] = 0
            p[b, 7, 7] = 1.0
            i = np.flatnonzero(on[:, k])
            if i.size:
                h = m["H"][station[i, k], k]
                before = p[i]
                ph = before @ h.transpose(0, 2, 1)
                innovation = h @ ph + np.eye(2)
                gain = np.linalg.solve(innovation, ph.transpose(0, 2, 1))
                gain = gain.transpose(0, 2, 1)
                gains[i, k] = gain
                d = ph @ gain.transpose(0, 2, 1)
                price = m["price"][k + 1]
                added[:, k] = 0
                added[i, k] = np.einsum("i,sij,j->s", price, d, price)
                p[i] = before - d
                p = 0.5 * (p + p.transpose(0, 2, 1))
            else:
                added[:, k] = 0
            trace = np.trace(p[:, 3:6, 3:6], axis1=1, axis2=2)
            error[:, k] = np.sqrt(trace) * o["cm_s"]
            price = m["price"][k + 1]
            spread[:, k] = np.einsum("i,sij,j->s", price, p, price)
    return {
        "added": added,
        "speed_error": error,
        "spread": spread,
        "gains": gains,
        "station": station,
        "new": new,
    }


def sight(m: dict, on: np.ndarray) -> dict:
    """Return how high the ship stands over the chosen station in the tracked hours."""
    angle = np.degrees(np.arcsin(m["elevation"].max(0)[on]))
    return {
        "lowest_elevation_deg": float(angle.min()),
        "share_of_hours_below_10_deg": float((angle < 10).mean()),
    }


def recursion(added: np.ndarray, allowed: np.ndarray | None = None, knots: int = 48):
    """Return the least fuel in m/s per year if only the fixes add information.

    Steps without a fix are merged, with the cheapest burn among them.
    """
    o = orbit()
    n, total, grow = o["n"], o["n"] * TURNS, abs(o["grow"])
    effect = np.tile(np.linalg.norm(o["rows"][:-1, 3:], axis=1), TURNS)
    effect = effect * np.repeat(grow ** -np.arange(TURNS, dtype=float), n)
    if allowed is not None:
        effect = np.where(allowed, effect, 0.0)
    fixes = np.flatnonzero(added > added.max() * 1e-14)
    first = np.r_[0, fixes[:-1] + 1]
    best = np.array(
        [effect[x : y + 1].max() for x, y in zip(first, fixes, strict=True)]
    )
    rest = effect[fixes[-1] + 1 :].max() * grow**TURNS if fixes[-1] + 1 < total else 0
    best[0] = max(best[0], rest)
    merged = {
        "n": len(fixes),
        "grow": grow**TURNS,
        "variance": added[fixes],
        "effect": np.maximum(best, 1e-300),
        "year": o["speed"] * 365.25 * 86400 / (o["dt"] * total),
    }
    return least_fuel(merged, knots=knots, turns=2)["fuel"]


def apolune_only() -> np.ndarray:
    """Return the steps at the start of each turn."""
    n = orbit()["n"]
    out = np.zeros(n * TURNS, bool)
    out[::n] = True
    return out


def evaluate(m: dict, named: dict[str, np.ndarray]) -> list[dict]:
    """Return the errors and least fuels of named schedules."""
    o = orbit()
    n, grow = o["n"], abs(o["grow"])
    f = filtered(m, np.array(list(named.values())))
    base = np.linalg.norm(o["rows"][0, 3:])
    out = []
    for i, name in enumerate(named):
        ahead = f["spread"][i, n - 1 :: n] * grow ** (2 * np.arange(1, TURNS + 1))
        out.append(
            {
                "schedule": name,
                "speed_error_at_apolune_cm_s": float(f["speed_error"][i, ::n].mean()),
                "forecast_error_at_apolune_cm_s": float(
                    np.sqrt(ahead).mean() / base * o["cm_s"]
                ),
                "least_fuel_any_time": recursion(f["added"][i]),
                "least_fuel_apolune_only": recursion(f["added"][i], apolune_only()),
                **sight(m, named[name]),
            }
        )
    return out


def named_schedules() -> dict[str, np.ndarray]:
    """Return schedules of one to several passes a turn."""
    n, peri = orbit()["n"], orbit()["perilune"]
    passes = {
        "3 even": [0, 52, 104],
        "3 even shifted": [26, 78, 130],
        "around perilune": [peri - 12, peri - 4, peri + 4],
        "right after perilune": [peri + 4, peri + 12, peri + 20],
        "before apolune": [n - 24, n - 16, n - 8],
        "after apolune": [0, 8, 16],
        "peri, +1d, before apo": [peri - 4, peri + 24, n - 8],
        "continuous": list(range(0, n, 8)),
        "one 8 h pass before apolune": [n - 8],
    }
    out = {name: schedule(starts) for name, starts in passes.items()}
    out["4 h before apolune"] = schedule([n - 4], 4)
    out["4 h at +2 h"] = schedule([2], 4)
    out["2 h before apolune"] = schedule([n - 2], 2)
    every = np.zeros(n * TURNS, bool)
    for turn in range(0, TURNS, 3):
        every[(turn * n + n - 8 + np.arange(8)) % (n * TURNS)] = True
    out["8 h before apo every 3 turns"] = every
    return out


def sensitivities() -> dict:
    """Return three schedules with one error changed."""
    n = orbit()["n"]
    named = {
        "3 even": schedule([0, 52, 104]),
        "one before apolune": schedule([n - 8]),
        "continuous": schedule(list(range(0, n, 8))),
    }
    cases = {
        "no desaturation, no execution error": {"desaturation": 0, "execution": 0},
        "no solar error": {"sun_spread": 1e-6},
        "10x worse radio": {
            "range_rate": 1e-2 / 60**0.5,
            "ranging": 10 / 12**0.5,
            "bias": 75.0,
        },
        "desaturation 1 cm/s": {"desaturation": 0.01 / 3**0.5},
        "solar push x3": {"sun_push": 1.18e-7},
    }
    return {label: evaluate(model(**kw), named) for label, kw in cases.items()}


def slots(chunk: tuple[int, int]) -> list[tuple]:
    """Return fuels and errors of every ``chunk[1]``-th schedule of three passes."""
    part, parts = chunk
    o = orbit()
    n, grow = o["n"], abs(o["grow"])
    m = model()
    chosen = list(itertools.combinations(range(19), 3))[part::parts]
    out = []
    for at in range(0, len(chosen), 60):
        block = chosen[at : at + 60]
        f = filtered(m, np.array([schedule([8 * x for x in b]) for b in block]))
        for i, b in enumerate(block):
            ahead = f["spread"][i, n - 1 :: n] * grow ** (2 * np.arange(1, TURNS + 1))
            out.append(
                (
                    b,
                    recursion(f["added"][i], None, 32),
                    recursion(f["added"][i], apolune_only(), 32),
                    f["speed_error"][i, ::n].mean(),
                    np.sqrt(ahead).mean(),
                )
            )
    return out


def search(workers: int) -> dict:
    """Return statistics of all schedules of three passes of eight hours a turn."""
    with ProcessPoolExecutor(workers) as pool:
        found = sum(pool.map(slots, [(i, 4) for i in range(4)]), [])
    found.sort(key=lambda row: row[1])
    f = np.array([row[1:] for row in found])

    def ranks(x: np.ndarray) -> np.ndarray:
        return np.argsort(np.argsort(x))

    return {
        "schedules": len(found),
        "any_time_min_median_max": np.quantile(f[:, 0], [0, 0.5, 1]).tolist(),
        "apolune_only_min_median_p95_max": np.quantile(
            f[:, 1], [0, 0.5, 0.95, 1]
        ).tolist(),
        "best_slots": [list(row[0]) for row in found[:3]],
        "worst_slots": [list(row[0]) for row in found[-2:]],
        "rank_correlation_with_speed_error": float(
            np.corrcoef(ranks(f[:, 1]), ranks(f[:, 2]))[0, 1]
        ),
        "rank_correlation_with_forecast_error": float(
            np.corrcoef(ranks(f[:, 1]), ranks(f[:, 3]))[0, 1]
        ),
    }


# Flight in the full equations --------------------------------------------------------


def motion(z: np.ndarray, push: np.ndarray | None = None) -> np.ndarray:
    """Return the rates of states in the turning frame, one column each."""
    mu = orbit()["mu"]
    x, y, zz = z[0], z[1], z[2]
    r1 = ((x + mu) ** 2 + y * y + zz * zz) ** -1.5 * (1 - mu)
    r2 = ((x - 1 + mu) ** 2 + y * y + zz * zz) ** -1.5 * mu
    out = np.empty_like(z)
    out[:3] = z[3:]
    out[3] = x + 2 * z[4] - (x + mu) * r1 - (x - 1 + mu) * r2
    out[4] = y - 2 * z[3] - y * (r1 + r2)
    out[5] = -zz * (r1 + r2)
    if push is not None:
        out[3:] += push
    return out


def step(z: np.ndarray, h, push: np.ndarray | None = None) -> np.ndarray:
    """Return the states after the time ``h``, a Runge-Kutta step of order eight."""
    k = np.empty((STAGES,) + z.shape)
    k[0] = motion(z, push)
    for s in range(1, STAGES):
        k[s] = motion(z + h * np.tensordot(TABLEAU[s, :s], k[:s], 1), push)
    return z + h * np.tensordot(WEIGHTS, k, 1)


def radius(z: np.ndarray) -> np.ndarray:
    """Return the distances to the Moon."""
    mu = orbit()["mu"]
    return np.sqrt((z[0] - 1 + mu) ** 2 + z[1] ** 2 + z[2] ** 2)


def step_size(r: np.ndarray) -> np.ndarray:
    """Return the time step at the distance ``r`` from the Moon."""
    return 0.30 / np.sqrt(orbit()["mu"]) * r**1.5


def to(z: np.ndarray, kind: str, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Fly to the ``count``-th crossing and return states and times.

    ``kind`` is ``peri``, a crossing of ``y = 0`` within 0.06 of the Moon, or ``apo``,
    an apolune. A state that leaves the region is returned as NaN.
    """
    mu = orbit()["mu"]
    z = z.copy()
    m = z.shape[1]
    left = np.full(m, count)
    took = np.zeros(m)
    live = np.arange(m)
    out = z.copy()

    def event(q: np.ndarray) -> np.ndarray:
        if kind == "peri":
            return q[1]
        return (q[0] - 1 + mu) * q[3] + q[1] * q[4] + q[2] * q[5]

    w, t = z, np.zeros(m)
    for _ in range(2000):
        r = radius(w)
        h = step_size(r)
        n = step(w, h)
        near = r < 0.06 if kind == "peri" else (event(w) > 0) & (r > 0.12)
        hit = (event(w) * event(n) < 0) & near
        lost = (radius(n) > 0.45) | (radius(n) < 0.0046)
        left[live[hit]] -= 1
        done = hit & (left[live] == 0)
        if done.any():
            q = w[:, done].copy()
            high = h[done]
            low = np.zeros(done.sum())
            start = event(q)
            part = high * start / (start - event(n[:, done]))
            for _ in range(5):
                p = step(q, part)
                value = event(p)
                slope = (event(p + 1e-7 * motion(p)) - value) / 1e-7
                part = np.clip(part - value / slope, low, high)
            i = live[done]
            out[:, i] = step(q, part)
            took[i] = t[done] + part
        bad = lost & ~done
        i = live[bad]
        out[:, i] = np.nan
        took[i] = np.nan
        keep = ~(done | bad)
        w, t, live = n[:, keep], (t + h)[keep], live[keep]
        if live.size == 0:
            break
    return out, took


def target(z: np.ndarray, turns: int = 6, tol: float = 2e-9) -> tuple:
    """Return the least burn giving ``v_x = 0`` at the crossing and its direction.

    The horizon is first two crossings and then ``turns``, by Newton steps with slopes
    from differences.
    """
    m = z.shape[1]
    u = np.zeros((3, m))
    e = 1e-7
    for horizon in [2, turns] if turns > 2 else [turns]:
        for _ in range(3):
            base = np.zeros((3, m))
            w = np.concatenate(
                [z + np.r_[base, u]]
                + [z + np.r_[base, u + e * np.eye(3)[:, [i]]] for i in range(3)],
                1,
            )
            vx = to(w, "peri", horizon)[0][3].reshape(4, m)
            g, f = (vx[1:] - vx[0]) / e, vx[0]
            least = g * (((g * u).sum(0) - f) / (g * g).sum(0))
            move = least - u
            big = np.linalg.norm(move, axis=0)
            move *= np.minimum(1, 2e-3 / np.maximum(big, 1e-30))
            move[~np.isfinite(move)] = 0.0
            u = u + move
            if np.nanmax(big) < tol:
                break
    return u, g / np.linalg.norm(g, axis=0)


def apolune() -> np.ndarray:
    """Return the state at the first apolune of the reference."""
    return to(orbit()["states"][0][:, None], "apo", 1)[0]


def check_orbit(ships: int = 200, seed: int = 0) -> dict:
    """Return closure of the orbit and the targeter against the linear forecast."""
    o = orbit()
    a0 = apolune()
    one, period = to(a0, "apo", 1)
    rng = np.random.default_rng(seed)
    errors = np.r_[
        rng.standard_normal((3, ships)) * 3 / o["length"],
        rng.standard_normal((3, ships)) * 0.03 / o["speed"],
    ]
    z = np.repeat(a0, ships, 1) + errors
    u, d = target(z)
    row = o["rows"][0]
    linear = row[:3] @ (z - a0)[:3] + row[3:] @ (z - a0)[3:]
    linear /= np.linalg.norm(row[3:])
    along = (u * d).sum(0)
    return {
        "closure_km": float(np.linalg.norm((one - a0)[:3]) * o["length"]),
        "period_days": float(period[0] * o["day"]),
        "mean_burn_cm_s": float(np.nanmean(np.linalg.norm(u, axis=0)) * o["cm_s"]),
        "correlation_with_linear_forecast": float(np.corrcoef(linear, along)[0, 1]),
        "slope_on_linear_forecast": float(np.polyfit(linear, along, 1)[0]),
    }


def forecast_errors(added: np.ndarray) -> np.ndarray:
    """Return the forecast error of the burn at the start of each turn."""
    o = orbit()
    n, grow = o["n"], abs(o["grow"])
    weighted = added * np.repeat(grow ** (2 * np.arange(TURNS)), n)
    turn = np.add.reduceat(weighted, np.arange(0, n * TURNS, n))
    left, acc = np.zeros(TURNS), 0.0
    for _ in range(12):
        for r in range(TURNS - 1, -1, -1):
            acc = turn[r] + acc / grow**2
            left[r] = acc
    return np.sqrt(left) / np.linalg.norm(o["rows"][0, 3:])


def fly(job: tuple) -> dict:
    """Fly ``ships`` for one year with one rule and one pass before each apolune."""
    rule, scale, seed, ships = job
    o = orbit()
    n, mu, speed, day = o["n"], o["mu"], o["speed"], o["day"]
    grow, lam, cm_s = abs(o["grow"]), o["grow"], o["cm_s"]
    length = o["length"]
    steps_per_turn = o["dt"] / 86400 / day
    rng = np.random.default_rng(seed)
    desaturation, execution = 3.33e-3 * scale, 0.47e-3
    peri = o["perilune"]
    when = (peri - 3, peri, peri + 3, n - 9)
    m = model(when=when, desaturation=desaturation / 3**0.5)
    on = schedule([n - 8])[None]
    f = filtered(m, on)
    gains, station = f["gains"][0], f["station"][0]
    new = f["new"][0]
    sigma = forecast_errors(f["added"][0])
    factor, cut = best_cut(np.log(grow))
    linear_law = factor * sigma.mean() * speed * TURNS_PER_YEAR
    a0 = apolune()
    z = np.repeat(a0, ships, 1) + np.vstack(
        [
            rng.standard_normal((3, ships)) / length,
            rng.standard_normal((3, ships)) * 0.003 / speed,
        ]
    )
    est = np.repeat(a0, ships, 1)
    # True and estimated scale of the sunlight, true and estimated range bias.
    sun_true = rng.standard_normal(ships) * 0.3
    sun_seen = np.zeros(ships)
    bias, bias_seen = np.zeros(ships), np.zeros(ships)
    fuel = np.zeros(ships)
    skipped = 0.0
    alive = np.ones(ships, bool)
    errors, used = [], []
    before = changes = None
    keep = np.exp(-o["dt"] / 86400 / 30)
    reference = np.minimum(o["distance"], np.roll(o["distance"], -1))
    parts = np.maximum(1, np.ceil(steps_per_turn / step_size(reference))).astype(int)
    base = np.linalg.norm(o["rows"][0, 3:])
    for turn in range(FLOWN):
        r = turn % TURNS
        first = r * n
        u, d = target(est)
        d = d * np.sign(d[0])
        correction = m["price"][first][6] * grow**r * np.sign(lam) ** r / base
        seen = -(u * d).sum(0)
        side = np.sign(np.mean(d.T @ o["rows"][0][3:]))
        deviation = seen + side * correction * sun_seen
        if before is not None:
            jump = (deviation - lam * before) ** 2
            # The first value is the mean over all ships.
            if changes is None:
                changes = jump * 0 + np.mean(jump)
            else:
                changes = 0.92 * changes + 0.08 * jump
        if rule == "zero":
            b = -deviation
        elif rule == "skip":
            b = np.where(np.abs(deviation) * cm_s > 0.5, -deviation, 0)
        else:
            from_cov = rule == "cov" or changes is None
            spread = sigma[r] if from_cov else np.sqrt(changes / (grow**2 - 1.0))
            used.append(np.mean(spread) * cm_s)
            b = -np.sign(deviation) * np.maximum(np.abs(deviation) - cut * spread, 0)
        b = np.where(np.isfinite(b) & (np.abs(b) * cm_s > 0.03), b, 0.0)
        before = deviation + b
        fuel += np.abs(b)
        skipped += (b == 0).mean()
        est[3:] += d * b
        made = d * b * (1 + rng.standard_normal(ships) * 0.005)
        noise = rng.standard_normal((3, ships)) * execution / 3**0.5 / speed
        z[3:] += made + np.where(b != 0, noise, 0)
        for k in range(n):
            at = first + k
            # The push of the sunlight of scale one in units of the turning frame.
            sun = m["A"][at][3:6, 6] * speed / o["dt"] * (day * 86400) / speed
            both = np.concatenate([z, est], 1)
            push = sun[:, None] * np.r_[sun_true, sun_seen]
            for _ in range(parts[k]):
                both = step(both, steps_per_turn / parts[k], push)
            z, est = both[:, :ships], both[:, ships:]
            sun_true = sun_true * keep + rng.standard_normal(ships) * 0.3 * np.sqrt(
                1 - keep**2
            )
            sun_seen = sun_seen * keep
            if k in when:
                kick = rng.standard_normal((3, ships))
                z[3:] += kick * desaturation / 3**0.5 / speed
            if on[0, at]:
                if new[at]:
                    bias = rng.standard_normal(ships)
                    bias_seen = np.zeros(ships)
                chosen = station[at]
                h = m["H"][chosen, at]
                miss = np.vstack([z - est, (sun_true - sun_seen) * 0, bias - bias_seen])
                measured = h @ miss + rng.standard_normal((2, ships))
                update = gains[at] @ measured
                est = est + update[:6]
                sun_seen = sun_seen + update[6]
                bias_seen = bias_seen + update[7]
        shifted = z - est + np.array([1 - mu, 0, 0, 0, 0, 0])[:, None]
        bad = ~np.isfinite(z[0]) | (radius(z) > 0.4) | (radius(shifted) * length > 2000)
        alive &= ~bad
        z[:, bad] = a0
        est[:, bad] = a0
        # Both move to the apolune of the estimate.
        shift = np.zeros(ships)
        for _ in range(4):
            p = step(est, shift)
            value = radial(p)
            shift -= value / ((radial(p + 1e-7 * motion(p)) - value) / 1e-7)
        shift = np.clip(shift, -0.05, 0.05)
        est = step(est, shift)
        z = step(z, shift)
        errors.append(np.sqrt(((z - est)[3:] ** 2).sum(0).mean()) * cm_s)
    yearly = fuel[alive] * speed * TURNS_PER_YEAR / FLOWN
    return {
        "rule": rule,
        "desaturation_factor": scale,
        "seed": seed,
        "ships": ships,
        "fuel_m_s_year": float(yearly.mean()),
        "standard_error": float(yearly.std() / max(1, alive.sum()) ** 0.5),
        "p05_p95": [float(np.quantile(yearly, q)) for q in (0.05, 0.95)],
        "linear_law_m_s_year": float(linear_law),
        "turns_without_burn": float(skipped),
        "lost": int((~alive).sum()),
        "speed_error_cm_s": float(np.mean(errors[5:])),
        "speed_error_of_the_filter_cm_s": float(f["speed_error"][0][n - 1 :: n].mean()),
        "sigma_forecast_cm_s": float(sigma.mean() * cm_s),
        "sigma_used_cm_s": float(np.mean(used[8:])) if used else None,
        **sight(m, on[0]),
    }


def radial(q: np.ndarray) -> np.ndarray:
    """Return ``r . v`` about the Moon, which vanishes at an apolune."""
    mu = orbit()["mu"]
    return (q[0] - 1 + mu) * q[3] + q[1] * q[4] + q[2] * q[5]


# The published test ------------------------------------------------------------------


def published(job: tuple) -> dict:
    """Fly one rule with independent random errors of each fix.

    ``raw`` rules burn the whole burn above ``threshold`` cm/s; ``zero`` and ``short``
    first filter the deviation and cut it to zero or to the best cut.
    """
    rule, threshold, seed, ships = job
    o = orbit()
    speed, length, cm_s, grow = o["speed"], o["length"], o["cm_s"], abs(o["grow"])
    rng = np.random.default_rng(seed)
    cut = best_cut(np.log(grow))[1]

    def random(size: float) -> np.ndarray:
        """Return vectors of normal length and random direction."""
        v = rng.standard_normal((3, ships))
        return v / np.linalg.norm(v, axis=0) * rng.standard_normal(ships) * size

    z = np.repeat(apolune(), ships, 1)
    z[:3] += random(20 / 3 / length)
    z[3:] += random(0.2 / 3 / speed)
    row = o["rows"][0] / np.linalg.norm(o["rows"][0][3:])
    seen_error = np.sqrt(
        ((row[:3] * 10 / 3 / length) ** 2).sum() / 3 + ((0.1 / 3 / speed) ** 2) / 3
    )
    desaturation = 0.01 / speed
    q = desaturation**2 / 3
    fixed, share = 0.00142 / 3 / speed, 0.005
    variance = 1e3 * seen_error**2
    estimate, fuel = np.zeros(ships), np.zeros(ships)
    skipped = 0.0
    nearest, periods = [], None
    alive = np.ones(ships, bool)
    for _ in range(FLOWN):
        error = np.vstack([random(10 / 3 / length), random(0.1 / 3 / speed)])
        u, d = target(z + error)
        sign = np.sign(d[0])
        d = d * sign
        seen = -(u * d).sum(0)
        if rule == "raw":
            b = np.where(np.abs(seen) > threshold / cm_s, -seen, 0.0)
        else:
            gain = variance / (variance + seen_error**2)
            estimate = estimate + gain * (seen - estimate)
            posterior = (1 - gain) * variance
            h = posterior + q / (grow * grow - 1)
            band = cut * np.sqrt(h) if rule == "short" else 0.0
            b = -np.sign(estimate) * np.maximum(np.abs(estimate) - band, 0)
            b = np.where(np.abs(b) * cm_s < 0.15, 0, b)
            estimate = -grow * (estimate + b)
            posterior = posterior + share**2 * np.mean(b * b) / 3 + fixed**2 / 3
            variance = grow * grow * posterior + q
        b = np.where(np.isfinite(b), b, 0)
        made = d * b
        fuel += np.abs(b)
        skipped += (b == 0).mean()
        wrong = random(fixed) + random(share) * np.abs(b)
        z[3:] += made + np.where(b != 0, wrong, 0)
        at_moon, first = to(z, "peri", 1)
        nearest.append(np.nanmean(radius(at_moon)) * length)
        # These draws have no effect; they keep the sequence of random numbers.
        random(desaturation)
        z, second = to(at_moon, "apo", 1)
        z[3:] += random(desaturation)
        periods = (first + second) * o["day"]
        alive &= np.isfinite(z[0])
    yearly = fuel[alive] * speed * TURNS_PER_YEAR / FLOWN
    return {
        "rule": rule,
        "threshold_cm_s": threshold if rule == "raw" else 0.15,
        "seed": seed,
        "ships": ships,
        "fuel_m_s_year": float(yearly.mean()),
        "standard_error": float(yearly.std() / alive.sum() ** 0.5),
        "p05_p95": [float(np.quantile(yearly, v)) for v in (0.05, 0.95)],
        "skipped_of_56": float(skipped),
        "lost": int(ships - alive.sum()),
        "perilune_radius_km": [float(min(nearest)), float(max(nearest))],
        "last_period_days": float(np.nanmean(periods)),
    }


def main() -> None:
    """Run the chosen parts and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--part", default="all", choices=("all", "schedules", "flights", "published")
    )
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    result: dict = {}
    if args.output and args.output.exists():
        result = json.loads(args.output.read_text(encoding="utf-8"))
    parts = ("schedules", "flights", "published")
    wanted = parts if args.part == "all" else (args.part,)
    result["K"] = K
    if "schedules" in wanted:
        result["schedules"] = evaluate(model(), named_schedules())
        result["sensitivities"] = sensitivities()
        if args.search:
            result["search"] = search(args.workers)
        print(json.dumps(result["schedules"], indent=1), flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        if "flights" in wanted:
            result["orbit_check"] = check_orbit()
            jobs = [(r, 1.0, args.seed, 30) for r in ("zero", "skip", "cov", "seen")]
            jobs += [(r, 3.0, args.seed, 30) for r in ("zero", "cov")]
            result["flights"] = list(pool.map(fly, jobs))
            print(json.dumps(result["flights"], indent=1), flush=True)
        if "published" in wanted:
            jobs = [("raw", 0.15, args.seed, 60), ("raw", 3.0, args.seed, 60)]
            jobs += [("short", 0.0, args.seed, 60), ("zero", 0.0, args.seed, 60)]
            result["published"] = list(pool.map(published, jobs))
            print(json.dumps(result["published"], indent=1), flush=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
