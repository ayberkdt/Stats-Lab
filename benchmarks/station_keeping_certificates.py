"""Find certificates of the least fuel along orbits and have them checked.

A linear programme with SciPy proposes a lower and an upper bound. Neither the
programme nor the obstacle problem behind the band is trusted: the numbers reported are
those that ``certified_fuel_floor`` and ``certified_fuel_ceiling`` return.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import station_keeping_bounds as study
from scipy.linalg import solve_banded
from scipy.optimize import linprog

from uncertis.engineering.aerospace import (
    ScaledOrbit,
    certified_fuel_ceiling,
    certified_fuel_floor,
    enclose_scaled_orbit,
    orbit_correction_bounds,
)

ORDER = (((1, 2.0), (0, -2.0)), ((2, 1.0), (0, -1.0)), ((2, 2.0), (1, -2.0)))


def pieces(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Return Bernstein coefficients of the value and of ``q' / 2 + x q``.

    Rows belong to the four coefficients of each piece, columns to the slope.
    """
    n = 2 * len(x) - 1
    value, gain, total = [], [], np.zeros(n)
    for i, h in enumerate(np.diff(x)):
        a, m, b = np.eye(n)[2 * i : 2 * i + 3]
        value += [total, total + h * a / 3, total + h * (a + m) / 3]
        total = total + h * (a + m + b) / 3
        value.append(total)
        u, v = (m - a) / h, (b - m) / h
        gain += [
            u + x[i] * a,
            (2 * u + v) / 3 + (2 * x[i] * m + x[i + 1] * a) / 3,
            (u + 2 * v) / 3 + (x[i] * b + 2 * x[i + 1] * m) / 3,
            v + x[i + 1] * b,
        ]
    return np.array(value), np.array(gain), n


def propose(
    width: np.ndarray,
    price: np.ndarray,
    x: np.ndarray,
    band: np.ndarray | None = None,
    margin: float = 1e-6,
) -> np.ndarray | None:
    """Return slopes for the lower bound, or for the upper one if ``band`` is given.

    ``price`` holds a line for each cell, below the true price or above it. ``margin``
    covers the solver and the spread of the growth rate.
    """
    k, sign = len(width), 1.0 if band is None else -1.0
    value, gain, n = pieces(x)
    size, last = 2 * k * n, np.eye(n)[-1:]
    blocks, tails, row = [], [], 0

    def put(matrix: np.ndarray, column: int, factor: float) -> None:
        i, j = np.nonzero(matrix)
        blocks.append((i + row, j + column * n, factor * matrix[i, j]))

    for j in range(k):
        rows = (2 * j, 2 * j + 1, (2 * j + 2) % (2 * k))
        count = len(gain) if band is None else 4 * int(band[j])
        for at, change in zip(rows, ORDER, strict=True):
            put(gain[:count], at, -sign)
            for col, w in change:
                put(value[:count], rows[col], -sign * w / width[j])
            blocks.append(
                (np.arange(count) + row, np.full(count, size + j), np.full(count, sign))
            )
            row += count
            if band is None:
                put(x[-1] * last, at, -1.0)
                for col, w in change:
                    put(value[-1:], rows[col], -w / width[j])
                blocks.append(([row], [size + j], [1.0]))
                row += 1
                put(last, at, -1.0)
                for col, w in change:
                    put(last, rows[col], -w / width[j])
                tails.append(row)
                row += 1
    i, j, v = (np.concatenate([b[a] for b in blocks]) for a in range(3))
    limit = np.empty(2 * k)
    limit[1::2] = price.mean(1)
    top = 20.0 * price.max()
    if band is None:
        limit[0::2] = np.minimum(price[:, 0], np.roll(price[:, 1], 1))
        # A small margin for the rounding of the slopes.
        high = np.repeat(limit[:, None] * (1.0 - 1e-7), n, 1)
        low = -high
    else:
        low, high = np.full((2 * k, n), -top), np.full((2 * k, n), top)
        price = price * (1.0 + 1e-7)
        for c in range(k):
            edge, before = 2 * band[c], 2 * band[c - 1]
            ends = (price[c, 0], price[c].mean(), price[c, 1])
            for r, p in zip(
                (2 * c, 2 * c + 1, (2 * c + 2) % (2 * k)), ends, strict=True
            ):
                low[r, edge] = max(low[r, edge], p)
            if before > edge:
                cut = slice(edge, before + 1)
                low[2 * c, cut] = np.maximum(low[2 * c, cut], price[c, 0])
    low[:, 0] = high[:, 0] = 0.0
    bounds = np.r_[
        np.c_[low.ravel(), high.ravel()], np.tile([-50 * top, 50 * top], (k, 1))
    ]
    # The gain may not fall beyond the last knot; a margin covers the solver.
    right = np.zeros(row)
    right[tails] = -margin
    out = linprog(
        np.r_[np.zeros(size), -sign * width],
        A_ub=sp.csr_matrix((v, (i, j)), shape=(row, size + k)),
        b_ub=right,
        bounds=bounds,
        method="highs-ipm",
    )
    return out.x[:size].reshape(2 * k, n) if out.status == 0 else None


def line(width: np.ndarray, price: np.ndarray, sign: int) -> tuple[float, float]:
    """Return the ends of a line below a step function, or above it for ``sign`` 1."""
    t = np.r_[0.0, np.cumsum(width)] / width.sum()
    slope = 0.0 if len(price) == 1 else np.polyfit((t[1:] + t[:-1]) / 2, price, 1)[0]
    rest = np.r_[price - slope * t[:-1], price - slope * t[1:]]
    c = rest.min() if sign < 0 else rest.max()
    return c, c + slope


def contact(
    width: np.ndarray, price: np.ndarray, cells: int = 250
) -> tuple[float, np.ndarray]:
    """Return the least cost on the clock and the best band, both approximate."""
    x = np.linspace(0.0, 2.0, cells + 1)
    h, q = x[1], np.minimum(x, 1.0) * price[0]
    edge, mean, period = np.zeros(len(width)), 0.0, width.sum()
    for _ in range(max(3, int(np.ceil(12.0 / period)))):
        total = 0.0
        for k in range(len(width) - 1, -1, -1):
            dt = width[k]
            if dt > 1e-14:
                a = np.zeros((3, cells + 1))
                a[0, 2:] = -dt * (0.5 / h**2 + x[1:-1] / (2 * h))
                a[1, 1:-1] = 1.0 - dt * (1.0 - 1.0 / h**2)
                a[2, :-2] = -dt * (0.5 / h**2 - x[1:-1] / (2 * h))
                a[1, 0] = a[1, -1] = 1.0
                right = q.copy()
                right[0], right[-1] = 0.0, price[k]
                q = solve_banded((1, 1), a, right)
            q = np.minimum(q, price[k])
            edge[k] = x[np.argmax(q >= price[k] * (1.0 - 1e-12))]
            total += dt * (4.0 * q[1] - q[2]) / (4.0 * h)
        mean = total / period
    return float(mean), edge


def certify(orbit: ScaledOrbit, cells: int, knots: int) -> dict:
    """Return the two certified bounds and the approximate least fuel."""
    width = np.array(orbit.widths).mean(1)
    price = np.array(orbit.prices)
    unit = price.max()
    clock = np.r_[0.0, np.cumsum(width)]
    # Cells of the proposal are short where the price moves fast.
    middle = price.mean(1)
    weight = width / clock[-1] + np.abs(np.diff(np.r_[middle, middle[0]])) / max(
        np.abs(np.diff(np.r_[middle, middle[0]])).sum(), 1e-300
    )
    place = np.r_[0.0, np.cumsum(weight)] / weight.sum()
    starts = np.unique(np.searchsorted(place, np.arange(cells) / cells))
    starts = starts[starts < len(width)]
    ends = np.r_[starts[1:], len(width)]
    keep = [0]
    for a, b in zip(starts[1:], ends[1:], strict=True):
        if width[a:b].sum() > 1e-6 and width[keep[-1] : a].sum() > 1e-6:
            keep.append(int(a))
    starts, ends = np.array(keep), np.r_[keep[1:], len(width)]
    x = np.linspace(0.0, 1.5, knots + 1)
    wide = np.array([width[a:b].sum() for a, b in zip(starts, ends, strict=True)])
    under, over = (
        np.array(
            [
                line(width[a:b] + 1e-300, price[a:b, side] / unit, sign)
                for a, b in zip(starts, ends, strict=True)
            ]
        )
        for side, sign in ((0, -1), (1, 1))
    )
    least, edge = contact(width, middle / unit)
    band = np.array(
        [
            np.abs(x - np.median(edge[a:b])).argmin()
            for a, b in zip(starts, ends, strict=True)
        ]
    ).clip(1, knots)
    # Short numbers make the exact check fast.
    x = np.round(x * 2**20) / 2**20
    loose = 1e-6 + 1.1 * float(1.0 - min(v[0] for v in orbit.drift))
    lower = propose(wide, under, x, margin=loose)
    upper = propose(wide, over, x, band)
    begin = [int(v) for v in starts]
    out = {"least": least * unit * clock[-1] / orbit.period[0]}
    out["floor"] = (
        certified_fuel_floor(orbit, begin, x.tolist(), (lower * unit).tolist())
        if lower is not None
        else 0.0
    )
    out["ceiling"] = (
        certified_fuel_ceiling(
            orbit, begin, x.tolist(), (upper * unit).tolist(), [int(v) for v in band]
        )
        if upper is not None
        else float("inf")
    )
    out["gap"] = out["ceiling"] / out["floor"] - 1.0 if out["floor"] > 0 else None
    return out


def ripple_case(period: float) -> dict:
    """Return certificates for a response that swings by one half around one.

    The response is known to lie between its ends in each part, so the result holds for
    the smooth function and not only for steps.
    """
    n = 1200
    t = np.linspace(0.0, period, n + 1)
    value = 1.0 + 0.5 * np.cos(2.0 * np.pi * t / period)
    ends = [
        (float(min(a, b)) * (1 - 1e-15), float(max(a, b)) * (1 + 1e-15))
        for a, b in zip(value[:-1], value[1:], strict=True)
    ]
    d = [period / n] * n
    orbit = enclose_scaled_orbit(d, [1.0] * n, [1.0] * n, ends, steps=1)
    old = orbit_correction_bounds(d, [1.0] * n, [1.0] * n, [sum(v) / 2 for v in ends])
    return {
        "period_efolds": period,
        "quick_floor": old.floor,
        "quick_ceiling": old.ceiling,
        **certify(orbit, 40, 24),
    }


def orbit_case(job: tuple[str, str, float]) -> dict:
    """Return certificates for an orbit; ``spread`` widens all coefficients."""
    name, kind, spread = job
    o = study.study(name)
    _, speed, day = o["scale"]
    s = study.knowledge(o, *study.SENSOR)[0]
    c = np.linalg.norm(o[kind], axis=1)
    n = len(s)
    growth = [o["rate"]] * n
    unit = speed * study.YEAR / day
    d = o["d"].tolist()

    def around(v: np.ndarray, part: float) -> list:
        if part == 0.0:
            return v.tolist()
        return [(float(a) * (1 - part), float(a) * (1 + part)) for a in v]

    orbit = enclose_scaled_orbit(
        d,
        around(np.array(growth), spread),
        around(s, spread),
        around(c, spread),
        steps=4,
    )
    old = orbit_correction_bounds(d, growth, s.tolist(), c.tolist())
    out = certify(orbit, 44, 25)
    for key in ("least", "floor", "ceiling"):
        out[key] *= unit
    return {
        "orbit": name,
        "corrections": kind,
        "spread": spread,
        "quick_floor": old.floor * unit,
        "quick_ceiling": old.ceiling * unit,
        **out,
    }


def main() -> None:
    """Run all cases and print or store the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    output = parser.parse_args().output
    jobs = [(n, k, 0.0) for n in study.ORBITS for k in ("free", "neutral")]
    jobs += [("Earth-Moon L2 halo", "neutral", v) for v in (1e-6, 1e-4, 1e-3)]
    with ProcessPoolExecutor(5) as pool:
        orbits = [pool.submit(orbit_case, j) for j in jobs]
        scaled = [pool.submit(ripple_case, p) for p in (0.25, 0.5, 1.0, 2.0, 6.0, 12.0)]
        result = {
            "scaled": [f.result() for f in scaled],
            "orbits": [f.result() for f in orbits],
        }
    text = json.dumps(result, indent=1)
    if output:
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
