r"""Vertical orbits in an ephemeris model with two, four and eight chances a revolution.

``station_keeping_vertical`` flies published vertical orbits in the three-body
problem. This file repeats a part of it in the model of ``station_keeping_ephemeris``:
point masses for the Moon, the Earth, the Sun and Jupiter from DE440s, the oblateness of
the Moon and sunlight. The reference is found by multiple shooting from the three-body
orbit in the frame that turns and breathes with the Moon; it needs no fuel inside the
model. All ships have the area and reflectivity of the reference, so errors of sunlight
are left out here too, as are attitude errors.

``heights`` compares the largest distance from the plane of the Moon in each revolution,
in units of the distance of the Moon, with that of the three-body orbit: smallest and
largest ratio, above and below the plane.

The errors are those of the study (10 km and 10 cm/s, three sigma for each component,
independent from chance to chance; burns 3 % and 0.03 cm/s, three sigma). The control
is a linear quadratic regulator along the reference with the weight of
``station_keeping_vertical``. With ``same information`` the errors of a fix are larger
by ``sqrt(n / 2)``.

Usage::

    PYTHONPATH="src;benchmarks" python \
        benchmarks/station_keeping_vertical_ephemeris.py \
        --kernel de440s.bsp --output FILE

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from station_keeping_ephemeris import EPOCH, Sky
from station_keeping_near_moon_ephemeris import advance, variation
from station_keeping_vertical import (
    MU,
    ORBITS,
    SECONDS,
    WEIGHT,
    orbit,
    rate,
)

DAY = 86400.0
ARCS = 16  # arcs of the shooting in one revolution
YEARS = 2.0
MARGIN = 5  # revolutions after the flight, for the gains
SHIPS = 60
PLACE, SPEED = 10.0 / 3, 1e-4 / 3  # km and km/s, one sigma
FLIGHTS = ((2, False), (4, False), (8, False), (4, True), (8, True))


def first_guess(sky: Sky, start: np.ndarray, turns: int) -> tuple:
    """Return times and states of the three-body orbit in the frame of the Moon."""
    period = start[3] * SECONDS
    t = np.arange(turns * ARCS + 1) * period / ARCS
    q = solve_ivp(
        lambda _, s: rate(s),
        (0, start[3]),
        np.r_[start[0], 0, 0, 0, start[1], start[2]],
        method="DOP853",
        rtol=1e-11,
        atol=1e-12,
        t_eval=np.arange(ARCS) * start[3] / ARCS,
    ).y.T
    y = np.zeros((len(t), 6))
    for i, s in enumerate(t):
        r, v = -sky(s)[0], -sky.rate(s)[:3]
        far = np.linalg.norm(r)
        turn = np.cross(r, v)
        spin = turn / far**2
        side = np.cross(turn, r)
        axes = np.array(
            [r / far, side / np.linalg.norm(side), turn / np.linalg.norm(turn)]
        )
        z = q[i % ARCS]
        place = (z[:3] - [1 - MU, 0, 0]) @ axes * far
        drift = z[3:] @ axes * far * np.linalg.norm(spin)
        y[i, :3] = place
        y[i, 3:] = drift + np.cross(spin, place) + place * (r @ v) / far**2
    return t, y


def shoot(sky: Sky, start: np.ndarray, turns: int) -> dict:
    """Return the reference, its matrices and how far it lies from the first guess."""
    t, y = first_guess(sky, start, turns)
    n, begin = len(t) - 1, y.copy()
    unit = np.array([1e2] * 3 + [1e-3] * 3)
    limit = np.array([3e3] * 3 + [0.03] * 3)
    passes, worst = 0, np.inf
    while passes < 80:
        rows = np.hstack([y[:-1], np.tile(np.eye(6).ravel(), (n, 1))])
        end = advance(sky, t[:-1], rows, np.diff(t), variation)
        maps = end[:, 6:].reshape(-1, 6, 6)
        gap = ((end[:, :6] - y[1:]) / unit).ravel()
        worst = float(np.abs(gap).max())
        if worst < 1e-7:
            break
        a = lil_matrix((6 * n, 6 * (n + 1)))
        for i in range(n):
            a[6 * i : 6 * i + 6, 6 * i : 6 * i + 6] = maps[i] * unit / unit[:, None]
            a[6 * i : 6 * i + 6, 6 * i + 6 : 6 * i + 12] = -np.eye(6)
        a = a.tocsr()
        # The least change of all nodes that closes the gaps.
        move = (a.T @ spsolve((a @ a.T).tocsc(), -gap)).reshape(-1, 6) * unit
        y = y + move * min(1.0, 1.0 / np.abs(move / limit).max())
        passes += 1
    moved = np.linalg.norm((y - begin)[:, :3], axis=1)
    earth = sky(t)[0]
    turn = np.cross(earth, sky.rate(t)[:, :3])
    up = (y[:, :3] * turn).sum(1) / np.linalg.norm(turn, axis=1)
    up = (up / np.linalg.norm(earth, axis=1))[:-1].reshape(-1, ARCS)
    peak = solve_ivp(
        lambda _, s: rate(s),
        (0, start[3] / 4),
        np.r_[start[0], 0, 0, 0, start[1], start[2]],
        rtol=1e-9,
        atol=1e-10,
    ).y[2, -1]
    high = np.r_[up.max(1), -up.min(1)] / abs(peak)
    return {
        "t": t,
        "y": y,
        "maps": maps,
        "gap_km": worst * 100,
        "passes": passes,
        "moved_km": [float(np.median(moved)), float(moved.max())],
        "heights": [float(high.min()), float(high.max())],
    }


def gains(maps: list[np.ndarray]) -> list[np.ndarray]:
    """Return the gains of the regulator along the reference, from its end back."""
    # The weight has the units of the three-body problem.
    state = np.diag([WEIGHT / SECONDS**2] * 3 + [0.0] * 3)
    act = np.r_[np.zeros((3, 3)), np.eye(3)]
    cost = np.diag([1 / SECONDS**2] * 3 + [1.0] * 3)
    out = []
    for m in reversed(maps):
        c = m.T @ cost @ m
        g = np.linalg.solve(np.eye(3) + act.T @ c @ act, act.T @ c)
        left = np.eye(6) - act @ g
        cost = left.T @ c @ left + g.T @ g + state
        cost = (cost + cost.T) / 2
        out.append(g)
    return out[::-1]


def fly(job: tuple) -> dict:
    """Fly one reference with one schedule."""
    kernel, ref, n, same, turns = job
    t, y, maps = ref["t"], ref["y"], ref["maps"]
    sky = Sky(kernel, t[-1] / DAY + 1, EPOCH)
    skip = ARCS // n
    # Two chances lie at the largest heights, as in the study.
    nodes = np.arange(ARCS // 4 if n == 2 else 0, len(maps) - skip + 1, skip)
    steps = [
        np.linalg.multi_dot(maps[i : i + skip][::-1]) if skip > 1 else maps[i]
        for i in nodes
    ]
    gain = gains(steps)
    scale = np.sqrt(n / 2) if same else 1.0
    rng = np.random.default_rng(1)
    z = np.repeat(y[nodes[0]][None], SHIPS, 0)
    fuel, far = np.zeros(SHIPS), np.zeros(SHIPS)
    for k in range(turns * n):
        i = nodes[k]
        off = z - y[i]
        far = np.maximum(far, np.linalg.norm(off[:, :3], axis=1))
        off[:, :3] += PLACE * scale * rng.standard_normal((SHIPS, 3))
        off[:, 3:] += SPEED * scale * rng.standard_normal((SHIPS, 3))
        burn = -off @ gain[k].T
        fuel += np.linalg.norm(burn, axis=1)
        z[:, 3:] += burn * (1 + 0.01 * rng.standard_normal((SHIPS, 1)))
        z[:, 3:] += 1e-7 / 3**0.5 * rng.standard_normal((SHIPS, 3))
        z = advance(sky, t[i], z, t[i + skip] - t[i])
    year = turns * ARCS * (t[1] - t[0]) / DAY / 365.25
    return {
        "chances": n,
        "same_information": same,
        "m_s_year": float(np.median(fuel) * 1000 / year),
        "standard_error": float(fuel.std() * 1000 / year / SHIPS**0.5),
        "largest_deviation_km": float(np.median(far)),
        "lost": int((~(far < 20000)).sum()),
    }


def reference(job: tuple) -> dict:
    """Return the reference of one published orbit."""
    kernel, row, turns = job
    sky = Sky(kernel, (turns + 1) * row[2], EPOCH)
    return shoot(sky, orbit(row[0], row[2]), turns)


def main() -> None:
    """Find the references, fly all schedules and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    out = []
    flown = [int(YEARS * 365.25 / o[2]) for o in ORBITS]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            (args.kernel, o, k + MARGIN) for o, k in zip(ORBITS, flown, strict=True)
        ]
        for row, turns, ref in zip(
            ORBITS, flown, pool.map(reference, jobs), strict=True
        ):
            found = {
                "point": row[0],
                "number": row[1],
                "published_m_s_year": row[4],
                "gap_km": ref["gap_km"],
                "passes": ref["passes"],
                "moved_km": ref["moved_km"],
                "heights": ref["heights"],
                "revolutions": turns,
            }
            found["flights"] = (
                list(pool.map(fly, [(args.kernel, ref, *f, turns) for f in FLIGHTS]))
                if ref["gap_km"] < 1e-3
                else []
            )
            out.append(found)
            print(json.dumps(found), flush=True)
    if args.output:
        text = json.dumps({"ships": SHIPS, "years": YEARS, "orbits": out}, indent=1)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
