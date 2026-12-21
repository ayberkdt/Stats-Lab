r"""Hold the Earth-Moon L2 halo in an ephemeris model and compare the fuel.

The Moon-centred equations have point masses for the Moon, the Earth, the Sun and
Jupiter from DE440s, the oblateness of the Moon and the pressure of sunlight. Multiple
shooting turns the halo of the three-body problem into a trajectory of this model, which
is close to periodic but not periodic. So the periodic floor does not apply. Two numbers
stand beside it:

* the least fuel of the linear problem along this trajectory, from the same recursion
with coefficients that never repeat. Local and linear, not a proof; * the fuel of ships
in the full equations, with navigation, engine and model errors. Empirical.

A difference between two models of the forces is not noise. Here the reference belongs
to the model in which the ships fly. The one model error, a wrong reflectivity, is a
constant bias of each ship, unknown to its filter.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_ephemeris.py \
        --kernel de440s.bsp --output FILE

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import station_keeping_bounds as study
from jplephem.spk import SPK
from scipy.interpolate import CubicSpline
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from station_keeping_fair import FAULT
from station_keeping_hours import POSITION, PUSH, VELOCITY
from station_keeping_periodic_impulses import solve

# km^3/s^2, from gm_de440.tpc.
EARTH, MOON, SUN = 398600.435507, 4902.800118, 132712440041.279394
JUPITER = 126712764.1
RADIUS, J2 = 1738.0, 2.0321e-4
# The pole of the Moon in the frame of the ephemeris, right ascension 269.9949 and
# declination 66.5392 degrees.
POLE = np.array(
    [
        np.cos(np.radians(66.5392)) * np.cos(np.radians(269.9949)),
        np.cos(np.radians(66.5392)) * np.sin(np.radians(269.9949)),
        np.sin(np.radians(66.5392)),
    ]
)
# Pressure at one astronomical unit in N/m^2, reflectivity, m^2/kg.
LIGHT, REFLECT, AREA = 4.56e-6, 1.3, 0.01
AU = 149597870.7
EPOCH = 2461041.5  # 1 January 2026
DAY = 86400.0


class Sky:
    """Places of the Earth, the Sun and Jupiter from the Moon, by cubic splines."""

    def __init__(self, kernel: str, days: float, epoch: float) -> None:
        """Read the ephemeris every half hour."""
        t = np.arange(-1.0, days + 1.0, 1.0 / 48.0)
        with SPK.open(kernel) as spk:
            both = spk[0, 3].compute(epoch + t)
            moon = both + spk[3, 301].compute(epoch + t)
            earth = both + spk[3, 399].compute(epoch + t)
            places = [
                earth,
                spk[0, 10].compute(epoch + t),
                spk[0, 5].compute(epoch + t),
            ]
        self.curve = CubicSpline(t * DAY, np.hstack([(p - moon).T for p in places]))
        self.rate = self.curve.derivative()

    def __call__(self, t: float | np.ndarray) -> np.ndarray:
        """Return the three places; for many times one row each."""
        return np.moveaxis(self.curve(t).reshape(*np.shape(t), 3, 3), -2, 0)


def pull(
    sky: Sky, t: float | np.ndarray, r: np.ndarray, light: np.ndarray | float
) -> np.ndarray:
    """Return the acceleration of each row; ``light`` scales the reflectivity."""
    q = (r * r).sum(1, keepdims=True)
    d = np.sqrt(q)
    out = -MOON * r / d**3
    up = (r @ POLE)[:, None]
    out += (
        1.5
        * J2
        * MOON
        * RADIUS**2
        / d**5
        * ((5.0 * up**2 / q - 1.0) * r - 2 * up * POLE)
    )
    for mass, place in zip((EARTH, SUN, JUPITER), sky(t), strict=True):
        s = place - r
        far = np.linalg.norm(s, axis=1, keepdims=True)
        out += mass * (
            s / far**3 - place / np.linalg.norm(place, axis=-1, keepdims=True) ** 3
        )
        if mass == SUN:
            force = LIGHT * REFLECT * AREA * 1e-3 * (AU / far) ** 2
            out -= force * np.reshape(light, (-1, 1)) * s / far
    return out


def bend(sky: Sky, t: float | np.ndarray, r: np.ndarray) -> np.ndarray:
    """Return the gradient of the acceleration for each row, without light and J2."""
    out = np.zeros((len(r), 3, 3))
    for mass, place in zip((MOON, EARTH, SUN), (np.zeros(3), *sky(t)[:2]), strict=True):
        s = r - place
        d = np.linalg.norm(s, axis=1)[:, None, None]
        out += mass * (3.0 * s[:, :, None] * s[:, None, :] / d**5 - np.eye(3) / d**3)
    return out


def go(sky: Sky, t, z: np.ndarray, h: float, parts: int, light=1.0) -> np.ndarray:
    """Return the states after the time ``h`` by the classical Runge-Kutta method."""
    h /= parts

    def rate(s: float, y: np.ndarray) -> np.ndarray:
        return np.hstack([y[:, 3:], pull(sky, s, y[:, :3], light)])

    for i in range(parts):
        s = t + i * h
        a = rate(s, z)
        b = rate(s + h / 2, z + h / 2 * a)
        c = rate(s + h / 2, z + h / 2 * b)
        z = z + h / 6 * (a + 2 * b + 2 * c + rate(s + h, z + h * c))
    return z


def go_many(sky: Sky, t: np.ndarray, y: np.ndarray, h: float, parts: int) -> tuple:
    """Return end states and matrices for arcs that start at different times."""
    phi = np.broadcast_to(np.eye(6), (len(y), 6, 6))
    s = h / parts

    def system(u: np.ndarray, w: np.ndarray) -> np.ndarray:
        a = np.zeros((len(w), 6, 6))
        a[:, :3, 3:], a[:, 3:, :3] = np.eye(3), bend(sky, u, w[:, :3])
        return a

    for i in range(parts):
        u = t + i * s
        half, end = go(sky, u, y, s / 2, 1), go(sky, u, y, s, 1)
        a, b, c = system(u, y), system(u + s / 2, half), system(u + s, end)
        k1 = a @ phi
        k2 = b @ (phi + s / 2 * k1)
        k3 = b @ (phi + s / 2 * k2)
        phi = phi + s / 6 * (k1 + 2 * k2 + 2 * k3 + c @ (phi + s * k3))
        y = end
    return y, phi


@lru_cache(maxsize=1)
def reference(kernel: str, revs: int, epoch: float = EPOCH) -> dict:
    """Return the trajectory at each hour with the hourly transition matrices."""
    ratio, length, speed, day = study.MOON
    start, period = study.closed("Earth-Moon L2 halo")
    days = revs * period * day
    sky = Sky(kernel, days, epoch)
    hours = int(days * 24.0)
    arc = 24
    count = hours // arc
    # The halo in the turning frame, put into the true and breathing frame of the Moon.
    t = np.arange(count + 1) * arc / 24.0
    one = study.fly(ratio, start, period, dense_output=True).sol
    y = one((t / day) % period).T
    z = np.zeros((count + 1, 6))
    for i, s in enumerate(t * DAY):
        r = -sky(s)[0]
        v = -sky.rate(s)[:3]
        far = np.linalg.norm(r)
        pace = r @ v / far
        turn = np.cross(r, v)
        e = np.array(
            [
                r / far,
                np.cross(turn, r) / np.linalg.norm(np.cross(turn, r)),
                turn / np.linalg.norm(turn),
            ]
        )
        w = turn / far**2
        place = (y[i, :3] - [1.0 - ratio, 0.0, 0.0]) * far
        drift = y[i, 3:] * far / (day * DAY) + pace / far * place
        z[i, :3] = place @ e
        z[i, 3:] = drift @ e + np.cross(w, z[i, :3])
    begin = z.copy()
    miss = []
    unit = np.array([1e3] * 3 + [1e-2] * 3)
    for _ in range(12):
        end, maps = go_many(sky, t[:-1] * DAY, z[:-1], arc * 3600.0, arc)
        gap = ((end - z[1:]) / unit).ravel()
        miss.append(
            float(np.abs(gap * np.tile(unit, count)).reshape(-1, 6)[:, :3].max())
        )
        if miss[-1] < 1e-7:
            break
        a = lil_matrix((6 * count, 6 * (count + 1)))
        for i in range(count):
            a[6 * i : 6 * i + 6, 6 * i : 6 * i + 6] = maps[i] * unit / unit[:, None]
            a[6 * i : 6 * i + 6, 6 * i + 6 : 6 * i + 12] = -np.eye(6)
        a = a.tocsr()
        # The least change of all nodes that closes the gaps.
        move = a.T @ spsolve((a @ a.T).tocsc(), -gap)
        z = z + move.reshape(-1, 6) * unit
    states, steps, x = [], [], z[:-1]
    for k in range(arc):
        states.append(x)
        x, m = go_many(sky, (t[:-1] * 24.0 + k) * 3600.0, x, 3600.0, 3)
        steps.append(m)
    states = np.swapaxes(states, 0, 1).reshape(-1, 6)
    steps = np.swapaxes(steps, 0, 1).reshape(-1, 6, 6)
    return {
        "sky": sky,
        "states": states,
        "steps": steps,
        "miss_km": miss,
        "moved_km": float(np.linalg.norm((z - begin)[:, :3], axis=1).max()),
        "days": count * arc / 24.0,
    }


def linear(ref: dict) -> dict:
    """Return the filter and the scalar problem along the trajectory."""
    a = ref["steps"]
    n = len(a)
    noise = np.diag([POSITION**2] * 3 + [(VELOCITY * 1e-3) ** 2] * 3)
    kick = np.diag([0.0] * 3 + [(PUSH * 3.6) ** 2] * 3)
    var = noise.copy()
    gains, jumps, after = [], [], []
    for turn in range(2):
        for k in range(n if turn else 24 * 30):
            prior = a[k] @ var @ a[k].T + kick
            gain = np.linalg.solve(prior + noise, prior).T
            left = np.eye(6) - gain
            var = left @ prior @ left.T + gain @ noise @ gain.T
            if turn:
                gains.append(gain)
                jumps.append(prior - var)
                after.append(var)
    # Carried back from the end, any price turns into that of the growing mode.
    p = np.ones(6) * np.r_[np.ones(3) * 1e-5, np.ones(3)]
    rows, sizes = np.zeros((n + 1, 6)), np.zeros(n + 1)
    rows[n] = p / np.linalg.norm(p[3:])
    for k in range(n - 1, -1, -1):
        p = rows[k + 1] @ a[k]
        size = np.linalg.norm(p[3:])
        rows[k], sizes[k] = p / size, np.log(size)
    # In this scale a correction always has the effect one.
    level = np.r_[0.0, np.cumsum(-sizes[:n])]
    return {
        "gains": np.array(gains),
        "jumps": np.array(jumps),
        "after": np.array(after),
        "rows": rows,
        "level": level,
    }


def least(ref: dict, law: dict, chance: int, smallest: float) -> dict:
    """Return the least fuel of the linear problem away from both ends, in m/s per year.

    The recursion needs a period. The whole trajectory is taken as one, which joins its
    end to its start; the first and the last 30 days are left out of the mean.
    """
    n = len(ref["steps"])
    rows, level = law["rows"], law["level"]
    grow = float(np.exp(-level[n]))
    # Read the price in the scale of the start: it falls as the mode grows.
    scale = np.exp(level[:n])
    var = np.array([rows[k + 1] @ law["jumps"][k] @ rows[k + 1] for k in range(n)])
    o = {
        "n": n,
        "grow": grow,
        "effect": scale,
        "variance": var * np.exp(2 * level[1:]),
        "scale": (1.0, 1.0, 1.0),
        "year": 1.0,
    }
    act = np.arange(n) % chance == 0
    # In km/s; ``solve`` takes m/s and divides by the unit of velocity.
    found = solve(o, act, smallest * 1e-6, 0.0, turns=1 if grow > 1e8 else 2)
    inside = slice(24 * 30, n - 24 * 30)
    hours = inside.stop - inside.start
    return {
        "act": act,
        "law": found,
        "scale": scale,
        "fuel": float(found["rate"][inside].sum()) * 1e3 * study.YEAR * 24.0 / hours,
    }


def fly(job: tuple) -> dict:
    """Fly ships in the full equations."""
    kernel, revs, rule, value, chance, smallest, ships, seed = job
    ref = reference(kernel, revs)
    law = linear(ref)
    best = least(ref, law, chance, smallest)
    n, a = len(ref["steps"]), ref["steps"]
    rng = np.random.default_rng(seed)
    act = best["act"]
    gain, value_of = np.zeros((n, 3, 6)), np.zeros((n, 6, 6))
    cost = np.eye(6)
    weight = value if rule == "linear quadratic" else 1e4
    for k in range(n - 1, -1, -1):
        cost = a[k].T @ cost @ a[k]
        cost[:3, :3] += np.eye(3)
        value_of[k] = cost
        if act[k]:
            gain[k] = np.linalg.solve(
                cost[3:, 3:] + weight * 1e10 * np.eye(3), cost[3:]
            )
            cost = cost - cost[:, 3:] @ gain[k]
        cost = 0.5 * (cost + cost.T)
    true = rng.standard_normal((ships, 6)) @ np.linalg.cholesky(law["after"][-1]).T
    seen = np.zeros((ships, 6))
    light = np.r_[1.0 + 0.1 * rng.standard_normal(ships), 1.0]
    fuel, square, count = np.zeros(ships), np.zeros(ships), 0
    first, last = 24 * 30, n - 24 * 30
    fix = np.r_[np.ones(3) * POSITION, np.ones(3) * VELOCITY * 1e-3]
    lost = np.zeros(ships, bool)
    for k in range(n):
        faults = rng.standard_normal((ships, 7))
        if act[k]:
            if rule == "linear quadratic":
                u = -seen @ gain[k].T
            else:
                p, s = law["rows"][k], best["scale"][k]
                along = seen @ p
                size = np.abs(along) * s
                place = best["law"]["x"][k]
                i = np.minimum(np.searchsorted(place, size), len(place) - 1)
                now = best["law"]["go"][k][i]
                goal = np.where(
                    now, np.interp(size, place, best["law"]["aim"][k]), size
                )
                u = np.outer(np.sign(along) * goal / s - along, p[3:])
                side = -(seen @ value_of[k][:, 3:])
                side -= np.outer(side @ p[3:], p[3:])
                length = np.linalg.norm(side, axis=1, keepdims=True)
                stiff = np.einsum("ij,jk,ik->i", side, value_of[k][3:, 3:], side)
                push = np.minimum(
                    value * np.linalg.norm(u, axis=1),
                    length[:, 0] ** 3 / np.maximum(stiff, 1e-300),
                )
                u += side / np.maximum(length, 1e-300) * push[:, None]
            u[lost] = 0.0
            u[np.linalg.norm(u, axis=1) < smallest * 1e-6] = 0.0
            on = np.linalg.norm(u, axis=1, keepdims=True) > 0.0
            made = u * (1.0 + FAULT[1] * faults[:, :1]) + np.cross(
                u, FAULT[2] * faults[:, 4:]
            )
            made += on * FAULT[0] * 1e-3 * faults[:, 1:4]
            seen[:, 3:] += u
            true[:, 3:] += made
            if first <= k < last:
                fuel += np.linalg.norm(made, axis=1)
                count += int(on.sum())
        if first <= k < last:
            square += (true[:, :3] ** 2).sum(1)
        x = ref["states"][k]
        z = go(ref["sky"], k * 3600.0, np.vstack([x + true, x]), 3600.0, 3, light)
        true = z[:-1] - z[-1]
        true[:, 3:] += PUSH * 3.6 * rng.standard_normal((ships, 3))
        lost |= np.linalg.norm(true[:, :3], axis=1) > 5000.0
        true[lost] = seen[lost] = 0.0
        seen = seen @ a[k].T
        look = true + fix * rng.standard_normal((ships, 6))
        seen += (look - seen) @ law["gains"][k].T
    years = (last - first) / 24.0 / study.YEAR
    fuel = fuel / years * 1e3
    return {
        "rule": rule,
        "value": value,
        "ships": ships,
        "seed": seed,
        "smallest_mm_s": smallest,
        "hours_between_chances": chance,
        "lost": int(lost.sum()),
        "fuel_m_s_year": float(fuel[~lost].mean()) if (~lost).any() else None,
        "standard_error": float(
            fuel[~lost].std(ddof=1) / np.sqrt(max(1, (~lost).sum()))
        ),
        "p95": float(np.quantile(fuel[~lost], 0.95)),
        "rms_km": float(np.sqrt(square[~lost].mean() / (last - first))),
        "corrections_per_year": count / ships / years,
        "local_linear_least_m_s_year": best["fuel"],
    }


def main() -> None:
    """Build the trajectory, fly the rules and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--revs", type=int, default=27)
    parser.add_argument("--ships", type=int, default=100)
    parser.add_argument(
        "--epochs", action="store_true", help="only the linear part, at five epochs"
    )
    args = parser.parse_args()
    if args.epochs:
        rows = []
        for after in (0.0, 97.0, 194.0, 1461.0, 3000.0):
            ref = reference(args.kernel, args.revs, EPOCH + after)
            law = linear(ref)
            rows.append(
                {
                    "days_after_2026": after,
                    "gap_km": ref["miss_km"][-1],
                    "largest_move_km": ref["moved_km"],
                    "hourly": least(ref, law, 1, 0.0)["fuel"],
                    "daily": least(ref, law, 24, 1.0)["fuel"],
                }
            )
            print(rows[-1], flush=True)
        if args.output:
            args.output.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
        return
    ref = reference(args.kernel, args.revs)
    law = linear(ref)
    jumps = np.einsum("ki,kij,kj->k", law["rows"][1:], law["jumps"], law["rows"][1:])
    result = {
        "days": ref["days"],
        "gap_km_by_turn": ref["miss_km"],
        "largest_move_from_the_halo_km": ref["moved_km"],
        "mean_growth_per_day": float(-law["level"][-1] / ref["days"]),
        "innovation_mm_s_per_root_day": float(np.sqrt(jumps.mean() * 24.0) * 1e6),
        "least": {
            f"{c} h, {s} mm/s": least(ref, law, c, s)["fuel"]
            for c, s in ((1, 0.0), (24, 0.0), (24, 1.0), (24, 10.0))
        },
    }
    print(json.dumps(result, indent=1), flush=True)
    jobs = [
        (args.kernel, args.revs, r, v, 24, 1.0, args.ships, 5)
        for r, v in (
            ("impulse rule and side part", 0.4),
            ("impulse rule and side part", 0.8),
            ("linear quadratic", 1e4),
            ("linear quadratic", 1e6),
        )
    ]
    with ProcessPoolExecutor(2) as pool:
        result["flights"] = list(pool.map(fly, jobs))
    print(json.dumps(result["flights"], indent=1))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
