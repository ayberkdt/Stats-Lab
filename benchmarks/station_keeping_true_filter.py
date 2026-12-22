r"""One year with a true extended filter in every ship, on the 9:2 near-Moon orbit.

The orbit is that of ``station_keeping_radio_year``, in the restricted three-body
problem. Every ship carries its own covariance along its own estimate (six deviations,
the scale of the pressure of sunlight, the range bias), with slopes of the flight from
differences. Range and range-rate are computed from the true state and from the
estimate, not linearised. One pass of eight hours a turn goes to the station that sees
the estimated ship highest at the ship's own clock. One burn a turn is made a given
number of hours after the estimated apolune, from the estimate alone. Desaturations are
given at the ends of the hourly steps that begin 3 hours before perilune, at it and
3 hours after, and at the start of the pass. A job may move the three by some hours.

Three rules: ``zero`` burns the whole asked burn, ``trigger`` burns all of it if it is
larger than ``TRIGGER`` times ``sigma``, the best such threshold for this growth from
``station_keeping_trigger``, and ``cov`` burns ``|M| - t sigma``. Here
``sigma`` is the forecast error of the linear filter along the reference, the same for
all ships, and ``t`` is the best cut of ``station_keeping_one_line``. The law is the
least fuel that goes with ``sigma``.

Sizes of the errors are those of ``station_keeping_radio_year``. Left out: light time,
averaging of the measurements over the hour, errors of the media and of the places of
the stations, hiding of the ship by the Moon, a least elevation, errors of attitude and
of insertion, other bodies, and the ephemeris.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_true_filter.py \
        --output FILE

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from station_keeping_one_line import best_cut
from station_keeping_radio_year import (
    FLOWN,
    PASS,
    SIDEREAL_DAY,
    SIDEREAL_MONTH,
    STATIONS,
    SYNODIC_MONTH,
    TURNS,
    TURNS_PER_YEAR,
    apolune,
    filtered,
    model,
    motion,
    orbit,
    radial,
    radius,
    schedule,
    step,
    step_size,
    target,
)

SHIPS = 30
# Rule, step of the burn after apolune, first step of the pass, seed.
JOBS = (
    # rule, step of the burn, start of the pass, seed, steps the pushes are moved
    ("cov", 0, 149, 1, 0),
    ("cov", 0, 149, 2, 0),
    ("zero", 0, 149, 1, 0),
    ("cov", 104, 96, 1, 0),
    ("cov", 104, 96, 2, 0),
    ("cov", 104, 72, 1, 0),
    ("cov", 122, 90, 1, 0),
    ("cov", 0, 149, 1, 9),
    ("cov", 104, 96, 1, 9),
    ("cov", 104, 96, 2, 9),
    ("zero", 104, 96, 1, 9),
    ("zero", 0, 149, 2, 0),
    ("trigger", 0, 149, 1, 0),
    ("trigger", 0, 149, 2, 0),
    ("trigger", 104, 96, 1, 9),
)
EARTH_RADIUS = 6378.0  # km
LEAN = 0.4091  # lean of the axis of the Earth
SUN_PUSH = 3.93e-8  # m/s^2
SUN_SPREAD = 0.09  # variance of the scale of the sunlight
RANGE_NOISE = 1 / 12**0.5  # m, one hour
RATE_NOISE = 1e-3 / 60**0.5  # m/s, one hour
BIAS = 7.5  # m
DESATURATION = 3.33e-3 / 3**0.5  # m/s per axis
EXECUTION = 0.47e-3 / 3**0.5  # m/s per axis
SHARE = 0.005  # error of a burn relative to its size
SMALLEST = 0.03  # cm/s
TRIGGER = 1.11  # sigma
SLOPE_STEP = 1e-7


def stations(j: int, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the direction of station ``j`` and its rate at the times ``t``."""
    latitude, longitude = np.radians(STATIONS).T
    spin = 2 * np.pi / SIDEREAL_DAY
    month = 2 * np.pi / SIDEREAL_MONTH
    tilt = np.array(
        [
            [1, 0, 0],
            [0, np.cos(LEAN), -np.sin(LEAN)],
            [0, np.sin(LEAN), np.cos(LEAN)],
        ]
    )
    h = spin * t + longitude[j]
    cos, sin = np.cos(-month * t), np.sin(-month * t)
    up = np.stack(
        [
            np.cos(latitude[j]) * np.cos(h),
            np.cos(latitude[j]) * np.sin(h),
            np.sin(latitude[j]) + 0 * h,
        ]
    )
    rate = np.stack([-np.sin(h), np.cos(h), 0 * h]) * np.cos(latitude[j]) * spin

    def turning(w: np.ndarray) -> np.ndarray:
        return np.stack(
            [cos * w[0] - sin * w[1], sin * w[0] + cos * w[1], w[2]],
        )

    place = turning(tilt @ up)
    moving = turning(tilt @ rate) - np.stack(
        [-month * place[1], month * place[0], 0 * place[0]]
    )
    return place, moving


def measure(z: np.ndarray, j: int, t: np.ndarray) -> tuple:
    """Return range, rate, line of sight, its turn and the sine of the elevation.

    Range is in m, range-rate in m/s, the turn of the line in 1/s.
    """
    o = orbit()
    place, moving = stations(j, t)
    earth = np.array([-o["mu"], 0, 0])[:, None]
    d = (z[:3] - earth) * o["length"] - place * EARTH_RADIUS
    v = z[3:] * o["speed"] / 1e3 - moving * EARTH_RADIUS
    r = np.sqrt((d * d).sum(0))
    line = d / r
    rate = (line * v).sum(0)
    return r * 1e3, rate * 1e3, line, (v - rate * line) / r, (line * place).sum(0)


def sunlight(t: np.ndarray) -> np.ndarray:
    """Return the acceleration of sunlight of scale one in units of the frame."""
    o = orbit()
    angle = -(2 * np.pi / SYNODIC_MONTH) * t
    way = np.stack([-np.cos(angle), -np.sin(angle), 0 * angle])
    return way * SUN_PUSH / o["speed"] * (o["day"] * 86400)


def carry(
    truth: np.ndarray,
    seen: np.ndarray,
    cov: np.ndarray,
    sun_true: np.ndarray,
    sun_seen: np.ndarray,
    t: np.ndarray,
    h: np.ndarray | float,
    parts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carry truth, estimate and covariance over the time ``h`` in ``parts`` steps.

    The push of the sunlight is that at the time ``t``. No noise is added.
    """
    ships = truth.shape[1]
    moved = [seen + SLOPE_STEP * np.eye(6)[:, [i]] for i in range(6)]
    w = np.concatenate([truth, seen, *moved, seen], 1)
    scales = [sun_true, sun_seen] + [sun_seen] * 6 + [sun_seen + 1e-1]
    push = np.tile(sunlight(t), (1, 9)) * np.concatenate(scales)
    size = np.tile(np.broadcast_to(h, (ships,)), 9) / parts
    for _ in range(parts):
        w = step(w, size, push)
    w = w.reshape(6, 9, ships)
    slope = np.zeros((ships, 8, 8))
    slope[:, :6, :6] = ((w[:, 2:8] - w[:, [1]]) / SLOPE_STEP).transpose(2, 0, 1)
    slope[:, :6, 6] = ((w[:, 8] - w[:, 1]) / 1e-1).T
    slope[:, 6, 6] = 1
    slope[:, 7, 7] = 1
    return w[:, 0], w[:, 1], slope @ cov @ slope.transpose(0, 2, 1)


def forecast(bst: int, start: int, when: tuple[int, ...]) -> tuple:
    """Return the forecast errors of the burns of each turn and the price of states.

    The filter is linear along the reference and repeats after ``TURNS`` turns.
    """
    o = orbit()
    n, grow = o["n"], abs(o["grow"])
    linear = model(when=when)
    added = filtered(linear, schedule([start])[None])["added"][0]
    price = linear["price"]
    later = grow ** (-2 * TURNS)
    out = []
    for r in range(TURNS):
        first = r * n + bst
        total = added[first:].sum() + added.sum() * later / (1 - later)
        out.append(np.sqrt(total) / np.linalg.norm(price[first][3:6]))
    return np.array(out), price


def fly(job: tuple[str, int, int, int, int, int, int]) -> dict:
    """Fly all ships of one job and return its numbers."""
    rule, bst, start, seed, moved, ships, turns = job
    o = orbit()
    n, mu, speed, length = o["n"], o["mu"], o["speed"], o["length"]
    cm_s, dt = o["cm_s"], o["dt"]
    unit = o["day"] * 86400  # seconds in the unit of time
    peri = o["perilune"]
    pushes = tuple(peri + moved + h for h in (-3, 0, 3))
    when = (*pushes, (start - 1) % n)
    desaturation, execution = DESATURATION / speed, EXECUTION / speed
    sigma, price = forecast(bst, start, when)
    factor, cut = best_cut(np.log(abs(o["grow"])))
    law = factor * sigma.mean() * speed * TURNS_PER_YEAR
    keep = np.exp(-dt / 86400 / 30)
    sun_noise = SUN_SPREAD * (1 - keep**2)
    reference = np.minimum(o["distance"], np.roll(o["distance"], -1))
    parts = np.maximum(1, np.ceil(dt / 86400 / o["day"] / step_size(reference)))
    parts = parts.astype(int)
    rng = np.random.default_rng(seed)

    a0 = apolune()
    truth = np.repeat(a0, ships, 1)
    seen = truth.copy()
    truth = truth + np.vstack(
        [
            rng.standard_normal((3, ships)) / length,
            rng.standard_normal((3, ships)) * 0.003 / speed,
        ]
    )
    first_cov = [1 / length**2] * 3 + [(0.003 / speed) ** 2] * 3 + [SUN_SPREAD]
    cov = np.tile(np.diag(first_cov + [1.0]), (ships, 1, 1))
    sun_true = rng.standard_normal(ships) * 0.3
    sun_seen = np.zeros(ships)
    bias, bias_seen = np.zeros(ships), np.zeros(ships)
    clock = np.zeros(ships)
    last = np.full(ships, -1)
    fuel = np.zeros(ships)
    skipped = 0.0
    alive = np.ones(ships, bool)
    speed_errors, nees, nis, low = [], [], [], []
    speeds = [3, 4, 5]
    # A burn later than apolune needs one more turn to finish the year.
    for turn in range(turns + (bst > 0)):
        r = turn % TURNS
        for k in range(n):
            if k == bst and turn < turns:
                asked, way = target(seen)
                p = price[r * n + bst]
                way = way * np.sign(p[3:6] @ way)
                deviation = -(asked * way).sum(0)
                deviation = deviation + p[6] / np.linalg.norm(p[3:6]) * sun_seen
                miss = truth - seen
                square = (miss[3:6] ** 2).sum(0)
                speed_errors.append(np.sqrt(np.nanmean(square)) * cm_s)
                band = cut * sigma[r] * (rule != "zero")
                size = np.maximum(abs(deviation) - band, 0)
                if rule == "trigger":
                    size = abs(deviation) * (abs(deviation) > TRIGGER * sigma[r])
                burn = -np.sign(deviation) * size
                made = np.isfinite(burn) & (abs(burn) * cm_s > SMALLEST)
                burn = np.where(made, burn, 0.0)
                fuel += abs(burn)
                skipped += (burn == 0).mean()
                seen[3:] += way * burn
                given = way * burn * (1 + SHARE * rng.standard_normal(ships))
                wrong = (burn != 0) * rng.standard_normal((3, ships)) * execution
                truth[3:] += given + wrong
                done = (burn != 0)[:, None, None]
                cov[:, 3:6, 3:6] += done * np.eye(3) * execution**2 + (SHARE * burn)[
                    :, None, None
                ] ** 2 * np.einsum("im,jm->mij", way, way)
            truth, seen, cov = carry(
                truth,
                seen,
                cov,
                sun_true,
                sun_seen,
                clock + dt / 2,
                dt / unit,
                parts[k],
            )
            clock = clock + dt
            shock = rng.standard_normal(ships) * np.sqrt(sun_noise)
            sun_true = sun_true * keep + shock
            sun_seen = sun_seen * keep
            cov[:, 6, :] *= keep
            cov[:, :, 6] *= keep
            cov[:, 6, 6] += sun_noise
            if k in when:
                truth[3:] += rng.standard_normal((3, ships)) * desaturation
                cov[:, speeds, speeds] += desaturation**2
            if (k - start) % n >= PASS:
                continue
            height = np.array([measure(seen, j, clock)[4] for j in range(3)])
            chosen = np.argmax(np.nan_to_num(height, nan=-9), 0)
            new = (chosen != last) | (k == start)
            last = chosen
            low.append(np.nanmin(height.max(0)))
            bias = np.where(new, rng.standard_normal(ships) * BIAS, bias)
            bias_seen = np.where(new, 0, bias_seen)
            cov[new, 7, :] = 0
            cov[new, :, 7] = 0
            cov[new, 7, 7] = BIAS**2
            y = np.zeros((2, ships))
            slope = np.zeros((ships, 2, 8))
            for q in range(3):
                i = chosen == q
                if not i.any():
                    continue
                far, fast, *_ = measure(truth[:, i], q, clock[i])
                guess, rate, line, across, _ = measure(seen[:, i], q, clock[i])
                y[0, i] = far - guess + (bias - bias_seen)[i]
                y[1, i] = fast - rate
                slope[i, 0, :3] = (line * length * 1e3).T
                slope[i, 0, 7] = 1
                slope[i, 1, :3] = (across * length * 1e3).T
                slope[i, 1, 3:6] = (line * speed).T
            noise = rng.standard_normal((2, ships))
            y += noise * np.array([[RANGE_NOISE], [RATE_NOISE]])
            y /= np.array([[RANGE_NOISE], [RATE_NOISE]])
            slope /= np.array([RANGE_NOISE, RATE_NOISE])[None, :, None]
            cov = 0.5 * (cov + cov.transpose(0, 2, 1))
            cross = cov @ slope.transpose(0, 2, 1)
            total = slope @ cross + np.eye(2)
            fine = np.isfinite(total).all((1, 2))
            total[~fine] = np.eye(2)
            cross[~fine] = 0
            gain = np.linalg.solve(total, cross.transpose(0, 2, 1))
            gain = gain.transpose(0, 2, 1)
            left = np.eye(8) - gain @ slope
            cov = left @ cov @ left.transpose(0, 2, 1)
            cov = cov + gain @ gain.transpose(0, 2, 1)
            update = (gain @ y.T[:, :, None])[:, :, 0].T
            whitened = np.linalg.solve(total, y.T[:, :, None])[:, :, 0]
            nis.append(np.nanmedian((y.T * whitened).sum(1)))
            seen = seen + update[:6]
            sun_seen = sun_seen + update[6]
            bias_seen = bias_seen + update[7]
        centre = np.zeros(6)
        centre[0] = 1 - mu
        apart = radius(truth - seen + centre[:, None]) * length
        bad = ~np.isfinite(truth[0]) | ~np.isfinite(seen[0])
        bad = bad | (radius(truth) > 0.4) | (apart > 2000)
        alive &= ~bad
        truth[:, bad] = a0
        seen[:, bad] = a0
        cov[bad] = np.diag(first_cov + [BIAS**2])
        if alive.any():
            miss = np.vstack([truth - seen, sun_true - sun_seen])[:, alive]
            inverse = np.linalg.inv(cov[alive][:, :7, :7])
            squares = np.einsum("im,mij,jm->m", miss, inverse, miss)
            nees.append(np.median(squares))
        # Both move to the apolune of the estimate.
        shift = np.zeros(ships)
        for _ in range(4):
            p = step(seen, shift)
            value = radial(p)
            shift -= value / ((radial(p + 1e-7 * motion(p)) - value) / 1e-7)
        shift = np.clip(np.nan_to_num(shift), -0.05, 0.05)
        truth, seen, cov = carry(truth, seen, cov, sun_true, sun_seen, clock, shift, 1)
        clock = clock + shift * unit

    yearly = fuel[alive] * speed * TURNS_PER_YEAR / turns
    hours = dt / 3600
    return {
        "rule": rule,
        "burn_step_after_apolune": bst,
        "pass_start_step": start,
        "pushes_moved_steps": moved,
        "seed": seed,
        "ships": ships,
        "burn_hours_after_perilune": float((bst - peri) % n * hours),
        "hours_from_last_data_to_burn": float((bst - start - PASS) % n * hours),
        "law_m_s_year": float(law),
        "fuel_m_s_year": float(yearly.mean()) if alive.any() else None,
        "standard_error": float(yearly.std() / max(1, alive.sum()) ** 0.5),
        "turns_without_burn": float(skipped),
        "lost": int((~alive).sum()),
        # The first three burns are left out as the filter settles.
        "speed_error_at_burn_cm_s": float(np.mean(speed_errors[3:])),
        "forecast_error_cm_s": float(sigma.mean() * cm_s),
        "median_nees_of_7": float(np.mean(nees[3:])),
        "median_nis_of_2": float(np.mean(nis[20:])),
        "lowest_elevation_deg": float(np.degrees(np.arcsin(np.min(low)))),
    }


def main() -> None:
    """Fly all jobs and store their numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--ships", type=int, default=SHIPS)
    parser.add_argument("--turns", type=int, default=FLOWN)
    args = parser.parse_args()
    jobs = [(*job, args.ships, args.turns) for job in JOBS]
    with ProcessPoolExecutor(args.workers) as pool:
        flown = list(pool.map(fly, jobs))
    result = {
        "turns": args.turns,
        "expected_median_nees_of_7": 6.35,
        "expected_median_nis_of_2": 1.39,
        "jobs": flown,
    }
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
