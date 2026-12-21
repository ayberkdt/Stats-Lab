"""One model of station keeping with physical times, shared by all comparisons.

Every orbit is divided into intervals of close to one hour. A fix of the navigation
comes at the end of each interval, always with the same errors of position and velocity.
So the rules on different orbits have the same measurements per day, which the grids
with 300 steps per revolution of the older benchmarks did not have.

``hourly`` returns the orbit, the periodic filter and the innovations. The estimate
``x`` of the deviation follows ``x -> A x + e`` with ``e`` normal and independent, and a
correction adds ``(0, u)``. In the coordinate ``m = p x`` of the growing mode, which is
constant between fixes, the problem is one-dimensional.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import station_keeping_bounds as study
from scipy.special import erf

# Errors of one fix per axis in km and m/s, and the acceleration noise in m/s^2, a new
# value every hour.
POSITION, VELOCITY, PUSH = 1.0, 0.01, 1e-7


def arcs(ratio: float, start: np.ndarray, period: float, count: int) -> dict:
    """Return states and transition matrices on an even grid of times."""
    run = study.fly(
        ratio,
        np.r_[start, np.eye(6).ravel()],
        period,
        t_eval=np.linspace(0.0, period, count + 1),
    )
    y = run.y.T
    phi = y[:, 6:].reshape(-1, 6, 6)
    return {"states": y[:-1, :6], "phi": phi}


def filtered(steps: np.ndarray, noise: np.ndarray, kick: np.ndarray) -> dict:
    """Return the periodic covariance after each fix and that of the innovations.

    Entry ``k`` belongs to the fix at the end of step ``k``.
    """
    n = len(steps)
    var = noise.copy()
    after, jumps = np.zeros((n, 6, 6)), np.zeros((n, 6, 6))
    for _ in range(8):
        for k in range(n):
            prior = steps[k] @ var @ steps[k].T + kick
            gain = np.linalg.solve(prior + noise, prior).T
            left = np.eye(6) - gain
            var = left @ prior @ left.T + gain @ noise @ gain.T
            var = 0.5 * (var + var.T)
            after[k] = var
            jumps[k] = 0.5 * ((prior - var) + (prior - var).T)
    return {"after": after, "jumps": jumps}


def build(
    ratio: float,
    scale: tuple[float, float, float],
    start: np.ndarray,
    period: float,
    hours: float = 1.0,
    errors: tuple[float, float, float] = (POSITION, VELOCITY, PUSH),
) -> dict:
    """Return the model for one periodic orbit."""
    length, speed, day = scale
    n = max(8, round(period * day * 24.0 / hours))
    grid = arcs(ratio, start, period, n)
    phi = grid["phi"]
    steps = np.array([phi[k + 1] @ np.linalg.inv(phi[k]) for k in range(n)])
    noise = np.diag([(errors[0] / length) ** 2] * 3 + [(errors[1] / speed) ** 2] * 3)
    real = period * day * 24.0 / n
    # The acceleration keeps its value for one hour, so the spectral density is fixed.
    kick = np.diag([0.0] * 3 + [(errors[2] * 3600.0 / speed) ** 2 * real] * 3)
    values, left = np.linalg.eig(phi[-1].T)
    order = np.argsort(-np.abs(values))
    k = order[0]
    grow = float(values[k].real)
    p = left[:, k].real
    p = p / np.linalg.norm(p[3:])
    # Row k is the price of the state at the start of step k, in the scale of step 0.
    rows = np.array([np.linalg.solve(a.T, p) for a in phi])
    out = {
        "ratio": ratio,
        "scale": scale,
        "period": period,
        "n": n,
        "hours": real,
        "states": grid["states"],
        "steps": steps,
        "noise": noise,
        "kick": kick,
        "multipliers": values[order],
        "real": bool(abs(values[k].imag) < 1e-9),
        "grow": grow,
        "rows": rows,
        "year": speed * study.YEAR / (period * day),
        "revolutions": study.YEAR / (period * day),
        **filtered(steps, noise, kick),
    }
    # The fix at the end of step k comes before interval k + 1.
    out["variance"] = np.einsum("ki,kij,kj->k", rows[1:], out["jumps"], rows[1:])
    out["effect"] = np.linalg.norm(rows[:-1, 3:], axis=1)
    return out


@lru_cache(maxsize=4)
def hourly(name: str, hours: float = 1.0) -> dict:
    """Return the model of an orbit of ``station_keeping_bounds``."""
    (ratio, *scale), *_ = study.ORBITS[name]
    start, period = study.closed(name)
    return build(ratio, tuple(scale), start, period, hours)


def best_effect(o: dict, allowed: np.ndarray | None = None) -> np.ndarray:
    """Return the largest effect of a correction from each time on."""
    effect = o["effect"] if allowed is None else np.where(allowed, o["effect"], 0.0)
    out, last = np.empty(o["n"]), 0.0
    for _ in range(2):
        last /= abs(o["grow"])
        for k in range(o["n"] - 1, -1, -1):
            last = max(last, effect[k])
            out[k] = last
    return out


def left_noise(o: dict) -> np.ndarray:
    """Return the variance of all later innovations at each time."""
    v = o["variance"]
    return np.cumsum(v[::-1])[::-1] + v.sum() / (o["grow"] ** 2 - 1.0)


def mean_size(u: np.ndarray, var: float) -> np.ndarray:
    """Return the mean of ``|u + e|`` for a Gaussian ``e``."""
    s = np.sqrt(var)
    return u * erf(u / (s * np.sqrt(2.0))) + s * np.sqrt(2.0 / np.pi) * np.exp(
        -(u**2) / (2.0 * var)
    )


def least_fuel(o: dict, knots: int = 160, turns: int = 3) -> dict:
    """Return the least fuel if corrections are free at all times, in m/s per year.

    The recursion is that of ``station_keeping_verified_orbit`` in plain floating point.
    """
    n, grow = o["n"], abs(o["grow"])
    reach = 1.8 * np.sqrt(2.0 * left_noise(o))
    price = 1.0 / best_effect(o)
    place = np.arange(knots + 1) / knots
    slopes = np.minimum(place * 1.8, 1.0) * price[:, None]
    fuel, band = 0.0, np.zeros(n)
    for _ in range(turns):
        fuel = 0.0
        for k in range(n - 1, -1, -1):
            j = (k + 1) % n
            c = grow if j == 0 else 1.0
            x, q = place * reach[j] / c, slopes[j] * c
            size = np.diff(np.r_[np.diff(q) / x[1], 0.0])
            nodes = np.r_[-x[:0:-1], x[1:]]
            bend = np.r_[-size[::-1], size]
            u = (place * reach[k])[:, None] - nodes[None]
            q = 0.5 * mean_size(u, o["variance"][k]) @ bend
            # The mean cost of one fix is the rise of the mean of F at zero.
            z, var = nodes, o["variance"][k]
            s = np.sqrt(var)
            both = (z**2 + var) * erf(-z / (s * np.sqrt(2.0))) - z * s * np.sqrt(
                2.0 / np.pi
            ) * np.exp(-(z**2) / (2.0 * var))
            fuel += float((both + z * np.abs(z)) @ bend) / 4.0
            q[0] = 0.0
            q = np.maximum.accumulate(np.minimum(q, price[k]))
            top = np.flatnonzero(q >= price[k])
            band[k] = place[top[0]] * reach[k] if len(top) else np.inf
            slopes[k] = q
    return {"fuel": fuel * o["year"], "band": band, "slopes": slopes, "reach": reach}


if __name__ == "__main__":
    for orbit in study.ORBITS:
        m = hourly(orbit)
        print(orbit, m["n"], round(m["hours"], 4), m["grow"], least_fuel(m)["fuel"])
