"""Compare ways to propagate the errors of a flight to the Moon with nine inputs.

Usage (from the repository root)::

    python benchmarks/tensor_orbit.py             # about an hour
    python benchmarks/tensor_orbit.py --only mild

A spacecraft starts near the libration point L1 of the Earth-Moon system, in the
circular restricted three-body problem. Uncertain are its position (three inputs), its
velocity (three), and the size and two angles of a first manoeuvre. The quantity is the
radius of the periselene of the orbit about the Moon at a fixed time of the approach;
below 1,937 km the flight is lost. Two cases differ in the flight and in the size of the
errors:

* ``mild``: errors of 3 km, 0.2 m/s and a manoeuvre of 20 m/s;
* ``strong``: errors of 5 km, 0.3 m/s and a manoeuvre of 30 m/s on a flight of 10.5 days
  that is much more sensitive. The radius has a lower limit, and its law is far from
  normal.

Methods: the linear covariance, the polynomial of second degree of the flow (state
transition tensors), sparse polynomial chaos, function trains, Monte Carlo and
scrambled Sobol points. The reference are four million flights with NumPy. All methods
use the same integrator with the same steps; the error of the steps is reported apart.

Results go to ``benchmarks/results/tensor_orbit.json``. NumPy is needed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "tensor_orbit.json"
try:
    import uncertis  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.numerics import admath  # noqa: E402
from uncertis.numerics.differential_algebra import (  # noqa: E402
    MonomialBasis,
    TruncatedSeries,
)
from uncertis.numerics.linalg import use_backend  # noqa: E402
from uncertis.numerics.quadrature.gauss import normal_gauss_rule  # noqa: E402
from uncertis.numerics.tensor import fit_function_train  # noqa: E402
from uncertis.stats.distributions import Normal  # noqa: E402
from uncertis.uq import QuantityOfInterest  # noqa: E402
from uncertis.uq.modeling import (  # noqa: E402
    JointInput,
    ProbabilisticModel,
    RandomInput,
)
from uncertis.uq.propagation import make_design  # noqa: E402
from uncertis.uq.surrogates import fit_sparse_polynomial_chaos  # noqa: E402

Numbers = dict[str, Any]

MU = 0.01215058560962404
KM = 384400.0
SPEED = 1.02454  # km/s
LIMIT = 1937.0  # km, 200 km above the mean surface
AHEAD, ACROSS, UP = (0.6, 0.8, 0.0), (-0.8, 0.6, 0.0), (0.0, 0.0, 1.0)
STEPS = 400


@dataclass(frozen=True)
class Flight:
    """A nominal flight and the standard deviations of its errors."""

    title: str
    start: tuple[float, ...]
    duration: float
    position: float
    velocity: float
    manoeuvre: float
    size: float = 0.01
    angle: float = 0.01


FLIGHTS = {
    "mild": Flight(
        "Flight of 12.5 days with small errors",
        (0.83988, -0.04358, 0.00687, 0.18199, -0.0129, 0.0),
        2.886,
        3.0,
        2e-4,
        20e-3,
    ),
    "strong": Flight(
        "Sensitive flight of 10.5 days",
        (0.82955, -0.0021, 0.00936, -0.02592, 0.14004, 0.0),
        2.413,
        5.0,
        3e-4,
        30e-3,
    ),
}


def rate(s: Sequence[Any], root: Callable[[Any], Any]) -> list[Any]:
    """Return the equations of motion in the rotating frame."""
    x, y, z, u, v, w = s
    first, second = x + MU, x - 1.0 + MU
    rest = y * y + z * z
    a, b = first * first + rest, second * second + rest
    a, b = (1.0 - MU) / (a * root(a)), MU / (b * root(b))
    both = a + b
    return [
        u,
        v,
        w,
        2.0 * v + x - a * first - b * second,
        -2.0 * u + y - both * y,
        -(both * z),
    ]


def periselene(
    flight: Flight, q: Sequence[Any], root: Any, sine: Any, cosine: Any, steps: int
) -> Any:
    """Return the radius of the periselene in kilometres for nine standard inputs."""
    s = [v + 0.0 * q[0] for v in flight.start]
    for k in range(3):
        s[k] = s[k] + flight.position / KM * q[k]
        s[3 + k] = s[3 + k] + flight.velocity / SPEED * q[3 + k]
    size = flight.manoeuvre / SPEED * (1.0 + flight.size * q[6])
    first, second = flight.angle * q[7], flight.angle * q[8]
    flat = size * cosine(second)
    parts = (flat * cosine(first), flat * sine(first), size * sine(second))
    for k in range(3):
        # The nominal start contains the manoeuvre without errors.
        s[3 + k] = s[3 + k] - flight.manoeuvre / SPEED * AHEAD[k]
        for part, direction in zip(parts, (AHEAD, ACROSS, UP), strict=True):
            if direction[k]:
                s[3 + k] = s[3 + k] + part * direction[k]
    h = flight.duration / steps
    for _ in range(steps):
        a = rate(s, root)
        b = rate([v + 0.5 * h * p for v, p in zip(s, a, strict=True)], root)
        c = rate([v + 0.5 * h * p for v, p in zip(s, b, strict=True)], root)
        d = rate([v + h * p for v, p in zip(s, c, strict=True)], root)
        s = [
            v + h / 6.0 * (p + 2.0 * (r + t) + e)
            for v, p, r, t, e in zip(s, a, b, c, d, strict=True)
        ]
    x, y, z, u, v, w = s
    x = x - 1.0 + MU
    # Velocity in a frame that does not rotate.
    u, v = u - y, v + x
    r = root(x * x + y * y + z * z)
    h1, h2, h3 = y * w - z * v, z * u - x * w, x * v - y * u
    e1 = (v * h3 - w * h2) / MU - x / r
    e2 = (w * h1 - u * h3) / MU - y / r
    e3 = (u * h2 - v * h1) / MU - z / r
    square = h1 * h1 + h2 * h2 + h3 * h3
    return KM / MU * square / (1.0 + root(e1 * e1 + e2 * e2 + e3 * e3))


def one(flight: Flight, q: Sequence[float], steps: int = STEPS) -> float:
    """Return the quantity for one flight with plain numbers."""
    return periselene(flight, q, math.sqrt, math.sin, math.cos, steps)


def many(flight: Flight, q: np.ndarray, steps: int = STEPS) -> np.ndarray:
    """Return the quantity for rows of inputs."""
    return periselene(flight, list(q.T), np.sqrt, np.sin, np.cos, steps)


def statistics(r: np.ndarray) -> Numbers:
    """Return mean, deviation, quantile and the probability of the loss."""
    return {
        "mean": float(r.mean()),
        "sd": float(r.std()),
        "quantile": float(np.quantile(r, 0.01)),
        "loss": float((r < LIMIT).mean()),
    }


def reference(flight: Flight, samples: int) -> tuple[Numbers, np.ndarray, np.ndarray]:
    """Return statistics of many flights, and a part of them for the surrogates."""
    rng = np.random.default_rng(1969)
    values, points = [], []
    for _ in range(samples // 200_000):
        q = rng.normal(size=(200_000, 9))
        values.append(many(flight, q))
        if len(points) < 5:
            points.append(q)
    r = np.concatenate(values)
    found = statistics(r)
    found["samples"] = len(r)
    found["error_of_loss"] = math.sqrt(found["loss"] / len(r))
    found["skewness"] = float(((r - r.mean()) ** 3).mean() / r.std() ** 3)
    some = points[0][:1000]
    fine = many(flight, some, 4 * STEPS)
    found["largest_error_of_the_steps"] = float(np.abs(fine - values[0][:1000]).max())
    return found, np.concatenate(points), r[: 200_000 * len(points)]


def model_of(flight: Flight) -> ProbabilisticModel:
    """Return the flight as a model of the library."""
    names = [f"q{k}" for k in range(9)]
    return ProbabilisticModel(
        JointInput(tuple(RandomInput(name, Normal(0.0, 1.0)) for name in names)),
        lambda p: {"radius": one(flight, [p[name] for name in names])},
        (QuantityOfInterest("radius", "radius of the periselene", "km"),),
    )


Method = Callable[[Flight, Any, int], tuple[Any, int, Numbers]]


def by_design(design: str) -> Method:
    """Return a method that flies the points of a design."""

    def run(flight: Flight, budget: int, seed: int) -> tuple[Any, int, Numbers]:
        """Return the statistics of a sample."""
        model = model_of(flight)
        points = model.inputs.sample_design(make_design(design, budget, 9, seed=seed))
        r = np.array(model.evaluate_many(points)["radius"])
        return statistics(r), model.evaluations, {}

    return run


def by_flow(flight: Flight, degree: int, seed: int) -> tuple[Any, int, Numbers]:
    """Return the Taylor polynomial of the quantity, from one flight with series."""
    del seed
    basis = MonomialBasis(9, degree)
    q = [TruncatedSeries.variable(basis, k) for k in range(9)]
    found = periselene(flight, q, admath.sqrt, admath.sin, admath.cos, STEPS)
    terms = [(a, float(c)) for a, c in found.coefficients().items() if c]

    def surrogate(x: np.ndarray) -> np.ndarray:
        """Return the polynomial."""
        total = np.zeros(len(x))
        for powers, c in terms:
            part = np.full(len(x), c)
            for k, p in enumerate(powers):
                for _ in range(p):
                    part *= x[:, k]
            total += part
        return total

    return surrogate, 1, {"terms": len(terms)}


def by_chaos(flight: Flight, budget: int, seed: int) -> tuple[Any, int, Numbers]:
    """Fit a sparse polynomial chaos expansion."""
    model = model_of(flight)
    fit = fit_sparse_polynomial_chaos(
        model, size=budget, degrees=range(1, 6), q_norms=(0.5, 0.75, 1.0), seed=seed
    )

    def surrogate(x: np.ndarray) -> np.ndarray:
        """Return the expansion."""
        top = max(map(max, fit.indices))
        waves = [np.ones_like(x), x]
        for k in range(1, top):
            waves.append(x * waves[k] - k * waves[k - 1])
        total = np.zeros(len(x))
        for row, weight in zip(fit.indices, fit.coefficients, strict=True):
            part = np.full(len(x), weight)
            for j, k in enumerate(row):
                if k:
                    part *= waves[k][:, j] / math.sqrt(math.factorial(k))
            total += part
        return total

    return (
        surrogate,
        model.evaluations,
        {"own_error": math.sqrt(max(0.0, fit.loo_error))},
    )


def by_train(flight: Flight, budget: float, seed: int) -> tuple[Any, int, Numbers]:
    """Fit a function train at Gauss points of the normal law."""
    with use_backend("numpy"):
        fit = fit_function_train(
            lambda q: one(flight, q),
            [normal_gauss_rule(7)] * 9,
            tolerance=budget,
            seed=seed,
        )
    cores = [np.array(core) for core in fit.train.cores]
    nodes, factors = (
        [np.array(x) for x in fit.nodes],
        [np.array(f) for f in fit._factors],
    )

    def surrogate(x: np.ndarray) -> np.ndarray:
        """Return the train."""
        found = []
        for part in np.array_split(x, 20):
            state = np.ones((len(part), 1))
            for k, core in enumerate(cores):
                gaps = part[:, k, None] - nodes[k]
                gaps[gaps == 0.0] = 1e-300
                shares = factors[k] / gaps
                shares /= shares.sum(axis=1, keepdims=True)
                state = np.einsum("pa,pi,iab->pb", state, shares, core, optimize=True)
            found.append(state[:, 0])
        return np.concatenate(found)

    report = {
        "largest_rank": max(fit.train.ranks),
        "converged": fit.converged,
        "first_indices": [fit.closed_index([k]) for k in range(9)],
        "total_indices": [fit.total_index([k]) for k in range(9)],
    }
    return surrogate, fit.evaluations, report


METHODS: dict[str, tuple[str, Method, list[Any], int]] = {
    "linear": ("Linear covariance", by_flow, [1], 1),
    "second": ("Flow of second degree", by_flow, [2], 1),
    "chaos": ("Sparse polynomial chaos", by_chaos, [200, 400, 800], 2),
    "train": ("Function train", by_train, [0.1, 0.03, 0.01, 3e-3], 2),
    "monte-carlo": ("Monte Carlo", by_design("mc"), [1000, 4000, 16000], 5),
    "sobol-points": (
        "Scrambled Sobol points",
        by_design("sobol"),
        [1024, 4096, 16384],
        5,
    ),
}


def compared(flight: Flight, samples: int) -> Numbers:
    """Run all methods for one flight."""
    start = time.perf_counter()
    exact, points, truth = reference(flight, samples)
    print(f"reference {exact}, {time.perf_counter() - start:.0f} s", flush=True)
    own = statistics(truth)
    result: Numbers = {"title": flight.title, "reference": exact, "methods": {}}
    for name, (_, run, budgets, repeats) in METHODS.items():
        table = []
        for budget in budgets:
            rows = []
            for seed in range(repeats):
                start = time.perf_counter()
                found, runs, report = run(flight, budget, seed)
                seconds = time.perf_counter() - start
                row: Numbers = {"seconds": seconds, "runs": runs, **report}
                if callable(found):
                    # Common random numbers: the same points for surrogate and model.
                    guess = found(points)
                    gap = float(np.sqrt(((guess - truth) ** 2).mean()))
                    row["error_at_points"] = gap / exact["sd"]
                    values, base = statistics(guess), own
                else:
                    values, base = found, exact
                for key in ("mean", "sd", "quantile"):
                    row[key] = (values[key] - base[key]) / exact["sd"]
                row["loss"] = (values["loss"] - base["loss"]) / exact["loss"]
                row["value_of_loss"] = values["loss"]
                rows.append(row)
            line: Numbers = {"budget": budget, "repeats": repeats}
            for key in ("mean", "sd", "quantile", "loss", "error_at_points"):
                if key in rows[0]:
                    square = math.fsum(row[key] ** 2 for row in rows) / repeats
                    line[key] = math.sqrt(square)
            for key in ("seconds", "runs", "largest_rank", "terms", "own_error"):
                if key in rows[0]:
                    line[key] = math.fsum(row[key] for row in rows) / repeats
            for key in ("value_of_loss", "converged", "first_indices", "total_indices"):
                if key in rows[0]:
                    line[key] = rows[0][key]
            table.append(line)
            print(
                f"{name} {budget}: runs {line['runs']:.0f} mean {line['mean']:.1e} "
                f"sd {line['sd']:.1e} quantile {line['quantile']:.1e} "
                f"loss {line['loss']:.1e} {line['seconds']:.0f} s",
                flush=True,
            )
        result["methods"][name] = table
    return result


def plain(value: Any) -> Any:
    """Return numbers that JSON can hold."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if isinstance(value, float | np.floating):
        return float(f"{float(value):.6g}")
    return value


def main(argv: list[str]) -> int:
    """Run the flights and write the JSON file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=list(FLIGHTS), default=None)
    parser.add_argument("--samples", type=int, default=4_000_000)
    parser.add_argument("--json", type=Path, default=RESULTS)
    options = parser.parse_args(argv)
    stored: Numbers = {}
    if options.json.is_file():
        stored = json.loads(options.json.read_text(encoding="utf-8"))
    flights = dict(stored.get("flights", {}))
    for key in options.only or FLIGHTS:
        print(key, flush=True)
        flights[key] = plain(compared(FLIGHTS[key], options.samples))
        result = {
            "schema": "uncertis-tensor-orbit/1",
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "machine": platform.machine(),
                "cores": os.cpu_count(),
                "threads": os.environ.get("OPENBLAS_NUM_THREADS", "not set"),
            },
            "methods": {k: m[0] for k, m in METHODS.items()},
            "flights": flights,
        }
        options.json.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(result, indent=1) + "\n"
        options.json.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
