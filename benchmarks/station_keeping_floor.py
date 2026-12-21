"""Station keeping at a libration point against the least possible fuel.

Usage (from the repository root; NumPy and SciPy required, about a minute)::

    PYTHONPATH=src python benchmarks/station_keeping_floor.py [--output PATH]

The spacecraft measures only its velocity in the rotating frame, once an hour, with
the error of 0.15 m/s on each axis that a star direction error of 0.1 mas gives
[REF-CHRISTIAN-2019]. A Kalman filter estimates the deviation from L1 or L2 of the
Earth and the Moon; the motion follows the full circular restricted three-body
problem. The impulses are free of errors and use three rules: a band, a band with
impulses tilted against the estimated oscillation, and corrections to zero at the best
interval. The first fifth of the time is not counted.

Three more parts need no simulation of an orbit. The first allows corrections only at
equal intervals and finds the best band for them from the stationary distribution
on a grid. The second is a dynamic programme on a grid over all rules that see the
deviation and the time; it also lets the effect of an impulse change periodically.
The third compares growth rates at the points of the Sun and the Earth
with published practice.

References:
    [EQ-AERO-SKFLOOR-001], [EQ-AERO-SKFLOOR-002], [EQ-AERO-SKFLOOR-003],
    [REF-CHRISTIAN-2019], [REF-BROWN-PETERSEN-2014].

"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.stats import norm

from uncertis.engineering.aerospace import (
    least_correction_rate,
    scheduled_correction_rate,
    unstable_deviation_error,
)

MOON = 0.01215
EARTH = 3.0404e-6  # Earth and Moon over the whole mass with the Sun
LENGTH = 384400.0  # km
DAY = 27.321661 / (2.0 * np.pi)  # days per unit of time
SPEED = LENGTH * 1000.0 / (DAY * 86400.0)  # m/s per unit of velocity
YEAR = 365.25  # days
TURN = np.array([[0.0, 2.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
SIGMA = 0.15  # m/s
HOURS = 1.0
RUNS = 60


def pull(state: np.ndarray, mass: float) -> np.ndarray:
    """Return gravity and centrifugal acceleration at rows of positions."""
    total = np.zeros_like(state)
    for m, x in ((1.0 - mass, -mass), (mass, 1.0 - mass)):
        d = state - np.array([x, 0.0, 0.0])
        total -= m * d / np.linalg.norm(d, axis=1, keepdims=True) ** 3
    total[:, :2] += state[:, :2]
    return total


def point(mass: float, inner: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return a collinear point beside the small body and its linear motion."""
    span = (mass / 3.0) ** (1.0 / 3.0)
    side = -1.0 if inner else 1.0
    x = brentq(
        lambda s: pull(np.array([[s, 0.0, 0.0]]), mass)[0, 0],
        *sorted((1.0 - mass + side * 0.7 * span, 1.0 - mass + side * 1.4 * span)),
        xtol=1e-15,
    )
    c = (1.0 - mass) / abs(x + mass) ** 3 + mass / abs(x + mass - 1.0) ** 3
    h = np.diag([1.0 + 2.0 * c, 1.0 - c, -c])
    return np.array([x, 0.0, 0.0]), np.block([[np.zeros((3, 3)), np.eye(3)], [h, TURN]])


def modes(a: np.ndarray) -> tuple[float, np.ndarray, list[np.ndarray]]:
    """Return the growth rate and the left eigenvectors of growth and oscillation."""
    values, right = np.linalg.eig(a)
    grow = int(np.argmax(values.real))
    direction = right[:, grow].real
    direction = direction / np.linalg.norm(direction[:3])
    lefts, left = np.linalg.eig(a.T)
    row = left[:, int(np.argmax(lefts.real))].real
    waves = [left[:, i] for i in range(6) if lefts[i].imag > 1e-6]
    return (
        float(values[grow].real),
        row / (row @ direction),
        [w / np.linalg.norm(w[3:]) for w in waves],
    )


def fly(
    inner: bool, *, scale: float = 1.0, tilt: float = 0.0, scheduled: bool = False
) -> dict[str, float]:
    """Return fuel and errors of one rule over one year."""
    home, a = point(MOON, inner)
    rate, row, waves = modes(a)
    response = float(np.linalg.norm(row[3:]))
    push = row[3:] / response
    step = HOURS / 24.0 / DAY
    sigma = SIGMA / SPEED
    known = unstable_deviation_error(rate, velocity_noise=sigma * math.sqrt(step))
    best = least_correction_rate(rate, known.intensity, response=response)
    band = scale * best.band
    plan = scheduled_correction_rate(rate, known.intensity, response=response)
    every = round(plan.interval / step)
    move = expm(a * step)
    see = np.hstack([np.zeros((3, 3)), np.eye(3)])
    rng = np.random.default_rng(608)
    cover = np.eye(6) * (50.0 * best.band) ** 2
    state, guess = np.zeros((RUNS, 6)), np.zeros((RUNS, 6))

    def flow(y: np.ndarray) -> np.ndarray:
        """Return the derivative of deviations."""
        force = pull(home + y[:, :3], MOON) + y[:, 3:] @ TURN.T
        return np.hstack([y[:, 3:], force])

    count = round(YEAR * 24.0 / HOURS)
    start = count // 5
    fuel, error, far, last = np.zeros(RUNS), 0.0, 0.0, 0.0
    for n in range(count):
        k1 = flow(state)
        k2 = flow(state + 0.5 * step * k1)
        k3 = flow(state + 0.5 * step * k2)
        k4 = flow(state + step * k3)
        state = state + step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        guess = guess @ move.T
        cover = move @ cover @ move.T
        gain = cover @ see.T @ np.linalg.inv(see @ cover @ see.T + sigma**2 * np.eye(3))
        cover = (np.eye(6) - gain @ see) @ cover
        cover = 0.5 * (cover + cover.T)
        seen = state[:, 3:] + sigma * rng.standard_normal((RUNS, 3))
        guess = guess + (seen - guess[:, 3:]) @ gain.T
        size = guess @ row
        if scheduled:
            goal = np.zeros(RUNS) if (n + 1) % every == 0 else size
        else:
            goal = np.clip(size, -band, band)
        impulse = ((goal - size) / response)[:, None] * push
        if tilt > 0.0:
            # Direction in which an impulse increases the oscillation most.
            swing = sum(((guess @ w.conj())[:, None] * w[3:]).real for w in waves)
            swing = swing - np.outer(swing @ push, push)
            swing /= np.linalg.norm(swing, axis=1, keepdims=True) + 1e-300
            impulse -= tilt * np.linalg.norm(impulse, axis=1)[:, None] * swing
        state[:, 3:] += impulse
        guess[:, 3:] += impulse
        if n >= start:
            fuel += np.linalg.norm(impulse, axis=1)
            error += float(np.mean(np.sum((state - guess)[:, :3] ** 2, axis=1)))
            square = float(np.mean(np.sum(state[:, :3] ** 2, axis=1)))
            far += square
            if n >= count - start:
                last += square
    counted = count - start
    yearly = fuel * SPEED * count / counted
    per_year = SPEED * YEAR / DAY
    law = plan.rate if scheduled else None
    return {
        "fuel_m_s_per_year": round(float(yearly.mean()), 3),
        "fuel_standard_error": round(float(yearly.std(ddof=1)) / math.sqrt(RUNS), 3),
        "least_m_s_per_year": round(best.rate * per_year, 3),
        **({"law_of_schedule": round(law * per_year, 3)} if law is not None else {}),
        "band_km": round(band * LENGTH, 3),
        "position_error_km": round(math.sqrt(error / counted) * LENGTH, 3),
        "position_error_law_km": round(known.deviation * LENGTH, 3),
        "distance_km": round(math.sqrt(far / counted) * LENGTH, 1),
        "distance_last_fifth_km": round(math.sqrt(last / start) * LENGTH, 1),
    }


def sparse(angle: float, edge: float, cells: int = 401) -> float:
    """Return the cost of corrections to a band edge at one interval.

    Growth rate, intensity and response are one.
    """
    x = np.linspace(-edge, edge, cells)
    middle = 0.5 * (x[1:] + x[:-1])
    limits = np.concatenate([[-np.inf], middle, [np.inf]])
    spread = math.sqrt(math.expm1(2.0 * angle) / 2.0)
    mean = math.exp(angle) * x
    chance = np.diff(norm.cdf((limits[None] - mean[:, None]) / spread), axis=1)
    system = chance.T - np.eye(cells)
    system[-1] = 1.0
    share = np.linalg.solve(system, np.eye(cells)[-1])
    cost = np.zeros(cells)
    for distance in (edge - mean, edge + mean):
        z = distance / spread
        cost += spread * norm.pdf(z) - distance * norm.sf(z)
    return float(share @ cost) / angle


def intervals() -> list[dict[str, float]]:
    """Return the best band and its cost for corrections at equal intervals."""
    rows = []
    for angle in (0.05, 0.2, 0.5, 0.797, 0.9, 1.5):
        edges = np.linspace(0.02, 1.0, 50)
        costs = [sparse(angle, float(e)) for e in edges]
        i = int(np.argmin(costs))
        zero = scheduled_correction_rate(1.0, 1.0, response=1.0, interval=angle).rate
        rows.append(
            {
                "interval_times_growth": angle,
                "best_band": round(float(edges[i]), 2),
                "best_rate": round(costs[i], 3),
                "rate_to_zero": round(zero, 3),
            }
        )
    return rows


def programme(period: float, swing: float, cells: int = 121) -> float:
    """Return the least cost over all rules for the response ``1 + swing cos``.

    Growth rate and intensity are one. The cost function runs backwards in time; a
    correction is worth its price where the slope would exceed ``1 / response``.
    """
    x = np.linspace(-3.0, 3.0, cells)
    h = float(x[1] - x[0])
    count = math.ceil(period / (0.45 * h * h))
    step = period / count
    price = 1.0 / (1.0 + swing * np.cos(2.0 * np.pi * np.arange(count) / count))
    value = np.zeros(cells)
    gain = 0.0
    for _ in range(math.ceil(12.0 / period)):
        before = value[cells // 2]
        for p in price[::-1]:
            curve = np.zeros(cells)
            curve[1:-1] = (value[2:] - 2.0 * value[1:-1] + value[:-2]) / h**2
            value = value + step * (0.5 * curve + x * np.gradient(value, h))
            value[0], value[-1] = value[1] + h * p, value[-2] + h * p
            ramp = (x - x[0]) * p
            for _ in range(2):  # corrections to the left, then to the right
                value = (np.minimum.accumulate(value - ramp) + ramp)[::-1]
        gain = float(value[cells // 2] - before) / period
    return gain


def programmes() -> list[dict[str, float]]:
    """Return least costs for constant and periodic responses."""
    return [
        {
            "period_times_growth": period,
            "swing": swing,
            "least_rate": round(programme(period, swing), 3),
            "bound_with_largest_response": round(
                least_correction_rate(1.0, 1.0, response=1.0 + swing).rate, 3
            ),
        }
        for period, swing in ((0.5, 0.0), (0.5, 0.5), (2.0, 0.5), (6.0, 0.5))
    ]


def practice() -> dict[str, dict[str, float]]:
    """Return doubling times and best intervals at the points of Sun and Earth."""
    rows = {}
    for name, inner in (("SEL1", True), ("SEL2", False)):
        rate = modes(point(EARTH, inner)[1])[0] * 2.0 * math.pi / YEAR
        plan = scheduled_correction_rate(rate, 1.0, response=1.0)
        rows[name] = {
            "doubling_days": round(math.log(2.0) / rate, 2),
            "best_interval_days": round(plan.interval, 2),
        }
    return rows


def main() -> None:
    """Run the study and write the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/station_keeping_floor.json"),
    )
    path = parser.parse_args().output
    record = {
        "measurement": {"velocity_error_m_s": SIGMA, "hours": HOURS, "runs": RUNS},
        "earth_moon": {
            name: {
                "best_band": fly(inner),
                "band_times_0.4": fly(inner, scale=0.4),
                "band_times_2": fly(inner, scale=2.0),
                "tilt_0.1": fly(inner, tilt=0.1),
                "tilt_0.3": fly(inner, tilt=0.3),
                "to_zero_on_schedule": fly(inner, scheduled=True),
            }
            for name, inner in (("L1", True), ("L2", False))
        },
        "corrections_at_intervals": intervals(),
        "dynamic_programme": programmes(),
        "sun_earth": practice(),
    }
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
