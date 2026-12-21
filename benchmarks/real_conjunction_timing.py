"""Test the avoidance timing results on real conjunction messages.

Usage (from the repository root; NumPy and SciPy required, about two minutes)::

    PYTHONPATH=src python benchmarks/real_conjunction_timing.py ZIP [--output PATH]

``ZIP`` is ``Collision Avoidance Challenge - Dataset.zip`` of the European Space
Agency (doi 10.5281/zenodo.4463683, CC BY 4.0, 221 MB, MD5
``d19dc8875229f2f6893253c38adddc87``). It holds conjunction messages received
from 2015 to 2019. The archive is not part of this repository.

For each event with messages at least from 72 to 8.5 hours before closest
approach, the relative position and the combined covariance of the two objects
are projected on the encounter plane and there on the direction of the track of
the protected satellite. The newest message at 72, 64, ..., 8 hours gives the
prediction and its reported standard deviation. The script reports

* how the reported standard deviation grows with the time left;
* how the cost ``s^2 / t`` of a decision at 24 hours compares with the best of
  the nine times, known only in hindsight;
* the changes of the prediction up to the last message, divided by the reported
  standard deviation, and the Student t law that fits them;
* a replay of six decision rules on the recorded changes.

In the replay the true miss distance is uniform and the recorded change of the
prediction is kept. After the last message a normal error of the last reported
size remains. Each rule is scaled so that the same fraction of the collision
probability of a small body is left on average. The scaling is repeated in every
bootstrap sample of events. The thresholds of the adaptive rule come from a
population curve fitted to the events with even number; the replay uses events
with odd number.

The replay is repeated without the events in which one step of the prediction
exceeds six reported deviations. Such steps may be manoeuvres of the satellite
or new orbit solutions; the messages do not say which.

Limits: the messages are those that reached the agency for a few satellites in low
orbit, the truth after the last message is unknown, and covariances may already
have been corrected by the provider.

References:
    [EQ-AERO-AVOID-001], [EQ-AERO-AVOID-002], [EQ-AERO-AVOID-003],
    [REF-ESA-CDM-2021].

"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import zipfile
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import optimize, stats

from uncertis.engineering.aerospace import (
    PredictionError,
    avoidance_decision_time,
    avoidance_policy,
)

MD5 = "d19dc8875229f2f6893253c38adddc87"
MEMBER = "Collision Avoidance Challenge - Dataset/kelvins_competition_data/"
GRID = np.arange(72.0, 7.0, -8.0)
RULES = ("24h", "16h", "8h", "local", "always_restore", "adaptive")
SIGMAS = np.geomspace(1.2, 40.0, 26)
RESIDUALS = (0.05, 0.02, 0.01)
EVENTS = 1500
RESAMPLES = 400
JUMP = 6.0
SIZES = [f"{who}_sigma_{axis}" for who in "tc" for axis in "rtn"]
CORRELATIONS = [f"{who}_{pair}" for who in "tc" for pair in ("ct_r", "cn_r", "cn_t")]
VECTORS = [
    f"relative_{kind}_{axis}" for kind in ("position", "velocity") for axis in "rtn"
]
COLUMNS = ["event_id", "time_to_tca", "t_j2k_sma", *VECTORS, *SIZES, *CORRELATIONS]


def read_messages(path: Path) -> np.ndarray:
    """Return the needed columns of all complete training messages."""
    if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != MD5:
        raise ValueError("the archive is not the published version")
    with zipfile.ZipFile(path) as outer:
        inner = zipfile.ZipFile(io.BytesIO(outer.read(MEMBER + "train_data.zip")))
    rows = []
    with inner, inner.open("train_data.csv") as raw:
        reader = csv.reader(io.TextIOWrapper(raw, "utf-8"))
        header = next(reader)
        index = [header.index(name) for name in COLUMNS]
        for row in reader:
            values = [row[i] for i in index]
            if all(values):
                rows.append([float(value) for value in values])
    return np.array(rows)


def covariance(size: np.ndarray, correlation: np.ndarray) -> np.ndarray:
    """Return covariance matrices from deviations and correlations."""
    result = np.einsum("ni,nj->nij", size, size)
    for column, (i, j) in enumerate(((1, 0), (2, 0), (2, 1))):
        result[:, i, j] *= correlation[:, column]
        result[:, j, i] *= correlation[:, column]
    return result


def histories(data: np.ndarray) -> dict[str, np.ndarray]:
    """Return predictions along the track and their deviations on the grid."""
    keep = (data[:, 9:15] < 1e6).all(axis=1) & (data[:, 2] < 9000) & (data[:, 1] > 0)
    data = data[keep]
    position, velocity = data[:, 3:6], data[:, 6:9]
    # Axes of the other object: radial axis shared, track along its velocity.
    speed = np.sqrt(3.986004418e14 / (data[:, 2] * 1e3))
    track = velocity.copy()
    track[:, 1] += speed
    track[:, 0] = 0.0
    track /= np.linalg.norm(track, axis=1)[:, None]
    radial = np.zeros_like(track)
    radial[:, 0] = 1.0
    turn = np.stack([radial, track, np.cross(radial, track)], axis=2)
    total = covariance(data[:, 9:12], data[:, 15:18]) + turn @ covariance(
        data[:, 12:15], data[:, 18:21]
    ) @ turn.transpose(0, 2, 1)
    along = velocity / np.linalg.norm(velocity, axis=1)[:, None]
    axis = -along[:, 1:2] * along
    axis[:, 1] += 1.0
    share = np.linalg.norm(axis, axis=1)
    use = share > 0.2
    axis = axis[use] / share[use, None]
    miss = (position[use] * axis).sum(axis=1)
    deviation = np.sqrt(np.einsum("ni,nij,nj->n", axis, total[use], axis))
    event, hours = data[use, 0], 24.0 * data[use, 1]
    order = np.lexsort((-hours, event))
    event, hours, miss, deviation = (a[order] for a in (event, hours, miss, deviation))
    names = ("id", "x", "s", "xl", "sl", "jump", "part")
    out: dict[str, list[object]] = {k: [] for k in names}
    starts = np.flatnonzero(np.r_[True, event[1:] != event[:-1]])
    for i, j in zip(starts, np.r_[starts[1:], len(event)], strict=True):
        t = hours[i:j]
        if t[0] < 72.0 or t[-1] > 8.5 or j - i < 6:
            continue
        pick = [i + np.flatnonzero(t >= g - 0.5)[-1] for g in GRID]
        steps = np.abs(np.diff(miss[i:j]))
        out["jump"].append(float((steps / deviation[i : j - 1]).max()))
        out["part"].append(float(steps.max() / max(steps.sum(), 1e-300)))
        out["id"].append(event[i])
        out["x"].append(miss[pick])
        out["s"].append(deviation[pick])
        out["xl"].append(miss[j - 1])
        out["sl"].append(deviation[j - 1])
    return {k: np.array(v) for k, v in out.items()}


class Replay:
    """Decision rules on recorded prediction changes."""

    def __init__(self, data: dict[str, np.ndarray], shape: np.ndarray) -> None:
        """Store the events and the population curve."""
        self.data = data
        table = np.stack([np.ones(9), GRID**2, GRID**3], 1) / shape[:, None] ** 2
        scale = table.max(axis=0)
        a, b, c = optimize.nnls(table / scale, np.ones(9))[0] / scale
        self.model = PredictionError(math.sqrt(a), math.sqrt(b), c, 3)
        self.curve = np.array([self.model.std(t) for t in GRID])
        self.thresholds: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def rule(self, name: str, event: int, k: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the lower and upper thresholds of a rule for one event."""
        s, zero = self.data["s"][event], np.zeros(9)
        if name == "always_restore":
            return zero, k * s
        if name == "adaptive":
            if k not in self.thresholds:
                policy = avoidance_policy(GRID.tolist(), self.model, k, grid=100)
                self.thresholds[k] = (
                    np.array(policy.lower) / self.curve,
                    np.array(policy.upper) / self.curve,
                )
            lower, upper = self.thresholds[k]
            return lower * s, upper * s
        if name == "local":
            # First time at which the last three reports show a slope below 1/2.
            slope = np.log(s[:-2] / s[2:]) / np.log(GRID[:-2] / GRID[2:])
            late = np.flatnonzero(slope <= 0.5)
            j = int(late[0]) + 2 if len(late) else 8
        else:
            j = int(np.flatnonzero(GRID == float(name[:-1]))[0])
        upper = zero.copy()
        upper[j] = k * s[j]
        return zero, upper

    def run(self, name: str, event: int, k: float) -> tuple[float, float]:
        """Return the expected manoeuvre and the fraction of the risk left."""
        change = self.data["x"][event] - self.data["xl"][event]
        last = self.data["sl"][event]
        lower, upper = self.rule(name, event, k)
        width = 1.02 * max(upper.max() + np.abs(change).max(), 6.0 * last)
        miss = np.linspace(-width, width, 1601)
        step, shift, cost = miss[1] - miss[0], np.zeros(1601), 0.0
        for j in range(9):
            seen = miss + change[j] + shift
            size = np.abs(seen)
            act = (size >= lower[j]) & (size < upper[j])
            move = np.where(act, upper[j] - size, 0.0)
            shift += np.where(seen < 0.0, -move, move)
            cost += float(move.sum()) * step / (3.0 * GRID[j])
        final = np.exp(-0.5 * ((miss + shift) / last) ** 2)
        return cost, float(final.sum()) * step / (last * math.sqrt(2.0 * math.pi))


_STATE: dict[str, object] = {}


def start(data: dict[str, np.ndarray], shape: np.ndarray, events: np.ndarray) -> None:
    """Prepare one worker process."""
    _STATE["replay"], _STATE["events"] = Replay(data, shape), events


def job(task: tuple[str, float]) -> np.ndarray:
    """Replay one rule at one scale on all events."""
    replay, events = _STATE["replay"], _STATE["events"]
    assert isinstance(replay, Replay) and isinstance(events, np.ndarray)
    return np.array([replay.run(task[0], int(event), task[1]) for event in events])


def tuned(
    table: np.ndarray, sample: np.ndarray, residual: float
) -> tuple[float, np.ndarray] | None:
    """Return the scale that leaves ``residual`` on average, and the costs."""
    left = np.log(table[:, sample, 1].mean(axis=1) + 1e-300)
    goal = math.log(residual)
    crossing = np.flatnonzero((left[:-1] > goal) & (left[1:] <= goal))
    if len(crossing) == 0:
        return None
    i = crossing[-1]
    w = (left[i] - goal) / (left[i] - left[i + 1])
    logs = (1 - w) * np.log(table[i, sample, 0]) + w * np.log(table[i + 1, sample, 0])
    return float(SIGMAS[i] ** (1 - w) * SIGMAS[i + 1] ** w), np.exp(logs)


def compare(tables: dict[str, np.ndarray]) -> Iterator[tuple[str, dict[str, object]]]:
    """Yield cost ratios to a decision at 24 hours at equal mean residual risk."""
    count = tables["24h"].shape[1]
    rng = np.random.default_rng(1)
    samples = [rng.integers(0, count, count) for _ in range(RESAMPLES)]
    for residual in RESIDUALS:
        base = [tuned(tables["24h"], sample, residual) for sample in samples]
        whole = tuned(tables["24h"], np.arange(count), residual)
        block: dict[str, object] = {}
        for rule in RULES:
            result = tuned(tables[rule], np.arange(count), residual)
            if result is None or whole is None:
                block[rule] = "residual risk not reached"
                continue
            draws = []
            for sample, reference in zip(samples, base, strict=True):
                other = tuned(tables[rule], sample, residual)
                if other is not None and reference is not None:
                    ratio = other[1] / reference[1]
                    draws.append(
                        (
                            math.exp(np.log(ratio).mean()),
                            other[1].sum() / reference[1].sum(),
                        )
                    )
            ends = np.quantile(np.array(draws), (0.025, 0.975), axis=0)
            ratio = result[1] / whole[1]
            values = (
                math.exp(np.log(ratio).mean()),
                result[1].sum() / whole[1].sum(),
            )
            block[rule] = {
                "sigmas": round(result[0], 2),
                "share_dearer": round(float((ratio > 1.0).mean()), 3),
                "resamples_used": len(draws),
            } | {
                name: [round(float(v), 3) for v in (values[i], *ends[:, i])]
                for i, name in enumerate(("geometric_mean_ratio", "total_ratio"))
            }
        yield f"residual_{residual}", block


def quantiles(values: np.ndarray, levels: tuple[float, ...]) -> list[float]:
    """Return rounded quantiles."""
    return [round(float(q), 3) for q in np.quantile(values, levels)]


def main() -> None:
    """Read the messages, summarise them and replay the rules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    data = histories(read_messages(options.archive))
    s, logs = data["s"], np.log(data["s"])
    price = s**2 / GRID
    slope = (logs[:, :-2] - logs[:, 2:]) / np.log(GRID[:-2] / GRID[2:])
    summary: dict[str, object] = {
        "events": len(s),
        "hours": GRID.tolist(),
        "median_deviation_m": quantiles_by_column(s),
        "median_slope_at_64_to_16_h": quantiles_by_column(slope),
        "slope_72_to_8_h_quantiles_25_50_75": quantiles(
            (logs[:, 0] - logs[:, 8]) / math.log(9.0), (0.25, 0.5, 0.75)
        ),
        "geometric_mean_price_relative_to_24_h": [
            round(float(v), 3)
            for v in np.exp(np.log(price / price[:, [6]]).mean(axis=0))
        ],
        "share_with_least_price_at": [
            round(float(v), 3)
            for v in np.bincount(price.argmin(axis=1), minlength=9) / len(s)
        ],
        "price_at_24_h_over_least_price_quantiles_25_50_75_90": quantiles(
            price[:, 6] / price.min(axis=1), (0.25, 0.5, 0.75, 0.9)
        ),
    }
    laws: dict[str, object] = {}
    for column in (3, 6, 8):
        fall = s[:, column] ** 2 - data["sl"] ** 2
        use = (fall > 0.1 * s[:, column] ** 2) & (s[:, column] <= 1e4)
        z = (data["x"][:, column] - data["xl"])[use] / np.sqrt(fall[use])
        z = z[z != 0.0]

        def loss(p: np.ndarray, z: np.ndarray = z) -> float:
            """Return the negative log likelihood of a Student t law."""
            return -float(stats.t.logpdf(z, math.exp(p[0]), 0, math.exp(p[1])).sum())

        fit = optimize.minimize(loss, [1.0, 0.0], method="Nelder-Mead")
        laws[f"{GRID[column]:.0f}h"] = {
            "events": len(z),
            "size_quantiles_50_68_95_99": quantiles(abs(z), (0.5, 0.6827, 0.95, 0.99)),
            "student_t_freedom": round(math.exp(fit.x[0]), 2),
            "student_t_scale": round(math.exp(fit.x[1]), 2),
        }
    summary["change_to_last_message_over_reported_deviation"] = laws
    late = np.abs(data["x"][:, 6] - data["xl"]) / s[:, 6]
    summary["changes_after_24_h_beyond_6_deviations"] = {
        "events": int((late > 6.0).sum()),
        "share_with_70_percent_of_the_path_in_one_step": round(
            float((data["part"][late > 6.0] >= 0.7).mean()), 3
        ),
        "the_same_share_among_the_others": round(
            float((data["part"][late <= 6.0] >= 0.7).mean()), 3
        ),
    }
    even = data["id"] % 2 == 0
    shape = np.exp(np.median(logs[even] - logs[even][:, [6]], axis=0))
    test = np.flatnonzero(~even & (s[:, 0] <= 1e4))
    curve = Replay(data, shape).model
    summary["best_time_of_the_population_curve_h"] = round(
        avoidance_decision_time(curve, 3.0).time_left, 1
    )
    chosen = np.random.default_rng(0).permutation(test)[:EVENTS]
    tasks = [(rule, float(k)) for rule in RULES for k in SIGMAS]
    workers = max(1, min(6, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(
        workers, initializer=start, initargs=(data, shape, chosen)
    ) as pool:
        parts = list(pool.map(job, tasks))
    size = len(SIGMAS)
    tables = {
        rule: np.array(parts[i * size : (i + 1) * size]) for i, rule in enumerate(RULES)
    }
    summary["replayed_events"] = len(chosen)
    summary["ratio_to_a_decision_at_24_h_with_95_percent_interval"] = dict(
        compare(tables)
    )
    calm = data["jump"][chosen] <= JUMP
    summary["replayed_events_without_a_step_beyond_6_deviations"] = int(calm.sum())
    summary["the_same_ratios_without_those_events"] = dict(
        compare({rule: table[:, calm] for rule, table in tables.items()})
    )
    text = json.dumps(summary, indent=2)
    print(text)
    if options.output is not None:
        options.output.write_text(text + "\n", encoding="utf-8")


def quantiles_by_column(values: np.ndarray) -> list[float]:
    """Return the rounded median of each column."""
    return [round(float(v), 3) for v in np.median(values, axis=0)]


if __name__ == "__main__":
    main()
