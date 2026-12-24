"""Compare posterior methods on the conductivities of a wall with four layers.

Usage (from the repository root)::

    python benchmarks/tensor_inverse.py                     # about an hour
    python benchmarks/tensor_inverse.py --cases 4 --repeats 20

A wall of four layers has the temperatures 20 and 0 degrees at its faces. Measured are
the temperatures at the three inner interfaces and the heat flow. Unknown are the
logarithms of the four conductivities. The temperatures depend on ratios only, so that
one direction is known from the weak measurement of the flow and from the prior. The
posterior is curved along this direction.

Methods: the normal approximation at the largest density (Laplace), adaptive
Metropolis with four chains, tempered sequential Monte Carlo, and the tensor train
posterior with importance weights.

Three parts:

* ``accuracy``: mean values, covariances, quantiles and evidence against sums of NumPy
  over a grid with 57^4 points, for several random data sets;
* ``calibration``: how often 90 % intervals contain the true parameters, over many data
  sets drawn from the prior;
* ``wrong_model``: the same if the data come from a wall with another resistance at
  the second interface, of which the model knows nothing.

Results go to ``benchmarks/results/tensor_inverse.json``. NumPy is needed.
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
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "tensor_inverse.json"
try:
    import uncertis  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.inverse import tensor_posterior  # noqa: E402
from uncertis.inverse.sampling.laplace import (  # noqa: E402
    NonlinearBayesProblem,
    laplace_approximation,
)
from uncertis.inverse.sampling.reference_samplers import (  # noqa: E402
    tempered_smc_from_target,
)
from uncertis.inverse.sampling.targets import (  # noqa: E402
    WhitenedGaussianPriorTarget,
)
from uncertis.numerics.linalg import DiagonalCovariance, use_backend  # noqa: E402
from uncertis.stats.distributions import Normal  # noqa: E402
from uncertis.stats.inference import adaptive_metropolis  # noqa: E402
from uncertis.uq.modeling import JointInput, RandomInput  # noqa: E402

Numbers = dict[str, Any]

# Resistances of the layers in m^2 K/W for the nominal conductivities.
LAYERS = (0.030, 0.050, 0.040, 0.035)
NOISE = (0.3, 0.3, 0.3, 12.0)
SPREAD = 0.5
D = len(LAYERS)
LEVELS = (0.05, 0.5, 0.95)


class Wall:
    """The forward model with its derivatives, and a counter of runs."""

    input_dimension = D
    output_dimension = D

    def __init__(self) -> None:
        """Start the counter."""
        self.runs = 0

    def value(self, x: Sequence[float]) -> tuple[float, ...]:
        """Return three temperatures and the heat flow."""
        self.runs += 1
        parts = [r * math.exp(-v) for r, v in zip(LAYERS, x, strict=True)]
        total = sum(parts)
        found, behind = [], 0.0
        for part in parts[:-1]:
            behind += part
            found.append(20.0 * (1.0 - behind / total))
        return (*found, 20.0 / total)

    def jacobian(self, x: Sequence[float]) -> np.ndarray:
        """Return the matrix of derivatives."""
        parts = np.array(LAYERS) * np.exp(-np.asarray(x, dtype=float))
        total = parts.sum()
        rows = []
        for j in range(D - 1):
            behind = parts[: j + 1].sum()
            inside = np.where(np.arange(D) <= j, parts, 0.0)
            rows.append(20.0 * (inside / total - behind * parts / total**2))
        rows.append(20.0 * parts / total**2)
        return np.array(rows)

    def jvp(self, x: Sequence[float], v: Sequence[float]) -> tuple[float, ...]:
        """Return a directional derivative."""
        return tuple((self.jacobian(x) @ np.asarray(v, dtype=float)).tolist())

    def vjp(self, x: Sequence[float], w: Sequence[float]) -> tuple[float, ...]:
        """Return a gradient."""
        return tuple((self.jacobian(x).T @ np.asarray(w, dtype=float)).tolist())


def many(x: np.ndarray, extra: float = 0.0) -> np.ndarray:
    """Return the outputs for rows of parameters, with a resistance at interface 2."""
    parts = np.array(LAYERS) * np.exp(-x)
    total = parts.sum(axis=-1) + extra
    behind = np.cumsum(parts, axis=-1)
    second = behind[..., 1] + 0.5 * extra
    return np.stack(
        [
            20.0 * (1.0 - behind[..., 0] / total),
            20.0 * (1.0 - second / total),
            20.0 * (1.0 - (behind[..., 2] + extra) / total),
            20.0 / total,
        ],
        axis=-1,
    )


def data_set(rng: np.random.Generator, extra: float = 0.0) -> tuple[Any, list[float]]:
    """Return parameters from the prior and data that belong to them."""
    x = SPREAD * rng.normal(size=D)
    return x, (many(x, extra) + np.array(NOISE) * rng.normal(size=D)).tolist()


def log_likelihood(wall: Wall, data: Sequence[float]) -> Callable[[Any], float]:
    """Return the logarithm of the likelihood as a function."""
    constant = -sum(math.log(s * math.sqrt(2 * math.pi)) for s in NOISE)

    def value(x: Sequence[float]) -> float:
        """Return it for one set of parameters."""
        gaps = zip(wall.value(x), data, NOISE, strict=True)
        return constant - 0.5 * sum(((a - b) / s) ** 2 for a, b, s in gaps)

    return value


def weighted(points: np.ndarray, weights: np.ndarray) -> Numbers:
    """Return mean, covariance and quantiles of weighted points."""
    weights = weights / weights.sum()
    mean = weights @ points
    gaps = points - mean
    quantiles = []
    for k in range(points.shape[1]):
        order = np.argsort(points[:, k])
        # The middle of every step of the distribution function.
        steps = np.cumsum(weights[order]) - 0.5 * weights[order]
        quantiles.append(np.interp(LEVELS, steps, points[order, k]).tolist())
    return {
        "mean": mean,
        "covariance": (gaps * weights[:, None]).T @ gaps,
        "quantiles": np.array(quantiles),
    }


def grid_reference(data: Sequence[float]) -> Numbers:
    """Return the posterior from sums over a grid that fits its shape."""
    wall = Wall()
    x = np.zeros(D)
    weights = 1.0 / np.array(NOISE) ** 2
    for _ in range(200):
        jacobian = wall.jacobian(x)
        gap = np.array(data) - many(x)
        hessian = (jacobian.T * weights) @ jacobian + np.eye(D) / SPREAD**2
        step = np.linalg.solve(hessian, (jacobian.T * weights) @ gap - x / SPREAD**2)
        x = x + step / max(1.0, 2.0 * float(np.abs(step).max()))
    values, vectors = np.linalg.eigh(np.linalg.inv(hessian))
    axis = np.linspace(-7.0, 7.0, 57)
    rest = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    rest = rest.reshape(-1, 3)
    scale = 1.3 * np.sqrt(values)
    step = float(np.prod(scale)) * (axis[1] - axis[0]) ** D
    tables, points = [], []
    for first in axis:
        z = np.hstack([np.full((len(rest), 1), first), rest])
        p = x + (z * scale) @ vectors.T
        gaps = (many(p) - np.array(data)) / np.array(NOISE)
        log_density = (
            -0.5 * (gaps**2).sum(axis=1) - 0.5 * (p**2).sum(axis=1) / SPREAD**2
        )
        density = np.exp(log_density)
        keep = density > 1e-14 * max(1e-300, float(density.max()))
        tables.append(density[keep])
        points.append(p[keep])
    density = np.concatenate(tables)
    keep = density > 1e-10 * density.max()
    found = weighted(np.concatenate(points)[keep], density[keep])
    constant = -sum(math.log(s * math.sqrt(2 * math.pi)) for s in NOISE)
    constant -= D * math.log(SPREAD * math.sqrt(2 * math.pi))
    found["evidence"] = math.log(float(density.sum()) * step) + constant
    return found


def by_laplace(data: Sequence[float], seed: int) -> Numbers:
    """Return the normal law at the largest density."""
    del seed
    wall = Wall()
    problem = NonlinearBayesProblem(
        wall,
        data,
        noise=DiagonalCovariance([s * s for s in NOISE]),
        prior_factor=DiagonalCovariance([SPREAD**2] * D),
    )
    found = laplace_approximation(problem, threshold=1e-10, lis_method="lanczos")
    x = np.array(found.map_estimate.physical)
    # The covariance follows from the eigenpairs in prior coordinates.
    vectors = np.array(found.eigenvectors)
    values = np.array(found.eigenvalues)
    inner = np.eye(D) - (vectors.T * (values / (1.0 + values))) @ vectors
    cover = SPREAD**2 * inner
    sizes = np.sqrt(np.diag(cover))
    quantiles = x[:, None] + sizes[:, None] * np.array([-1.6448536, 0.0, 1.6448536])
    return {
        "mean": x,
        "covariance": cover,
        "quantiles": quantiles,
        "evidence": found.log_evidence,
        "runs": wall.runs,
    }


def by_chains(data: Sequence[float], seed: int) -> Numbers:
    """Run adaptive Metropolis from four random starts."""
    wall = Wall()
    likelihood = log_likelihood(wall, data)
    rng = np.random.default_rng(seed)
    result = adaptive_metropolis(
        lambda x: likelihood(x) - 0.5 * sum(v * v for v in x) / SPREAD**2,
        (0.5 * SPREAD * rng.normal(size=(4, D))).tolist(),
        draws=2500,
        warmup=2500,
        chains=4,
        seed=seed,
        check_convergence=False,
    )
    points = np.array([x for chain in result.chains for x in chain.samples])
    return {**weighted(points, np.ones(len(points))), "runs": wall.runs}


def by_particles(data: Sequence[float], seed: int) -> Numbers:
    """Run tempered sequential Monte Carlo with 1,000 particles."""
    wall = Wall()
    target = WhitenedGaussianPriorTarget(
        wall,
        data,
        noise=DiagonalCovariance([s * s for s in NOISE]),
        prior_factor=DiagonalCovariance([SPREAD**2] * D),
    )
    result = tempered_smc_from_target(target, particles=1000, seed=seed)
    points = np.array(result.samples)
    return {
        **weighted(points, np.ones(len(points))),
        "evidence": result.log_evidence,
        "runs": wall.runs,
    }


PRIOR = JointInput(tuple(RandomInput(f"x{k}", Normal(0.0, SPREAD)) for k in range(D)))


def by_train(data: Sequence[float], seed: int) -> Numbers:
    """Approximate the density by a squared train and correct it with weights."""
    wall = Wall()
    likelihood = log_likelihood(wall, data)
    with use_backend("numpy"):
        found = tensor_posterior(likelihood, PRIOR, tolerance=0.1, seed=seed)
        draws = found.sample(2000, seed=seed)
    unit = [lambda x, k=k: x[k] for k in range(D)]
    return {
        "mean": np.array([draws.expectation(f).estimate for f in unit]),
        "covariance": np.array(draws.covariance()),
        "quantiles": np.array(
            [[draws.quantile(f, p)[0] for p in LEVELS] for f in unit]
        ),
        "evidence": draws.log_evidence,
        "runs": wall.runs,
        "effective_size": draws.effective_size,
        "converged": found.converged,
    }


METHODS: dict[str, tuple[str, Callable[[Sequence[float], int], Numbers]]] = {
    "laplace": ("Normal approximation", by_laplace),
    "chains": ("Adaptive Metropolis", by_chains),
    "particles": ("Tempered sequential Monte Carlo", by_particles),
    "train": ("Tensor train with weights", by_train),
}


def accuracy(cases: int) -> Numbers:
    """Compare all methods with sums over a grid."""
    rows: dict[str, list[Numbers]] = {name: [] for name in METHODS}
    rng = np.random.default_rng(11)
    for case in range(cases):
        _, data = data_set(rng)
        exact = grid_reference(data)
        sizes = np.sqrt(np.diag(exact["covariance"]))
        for name, (_, run) in METHODS.items():
            start = time.perf_counter()
            found = run(data, case)
            seconds = time.perf_counter() - start
            gap = found["covariance"] / np.outer(sizes, sizes)
            gap = gap - exact["covariance"] / np.outer(sizes, sizes)
            row = {
                "mean": float(np.abs((found["mean"] - exact["mean"]) / sizes).max()),
                "covariance": float(np.abs(gap).max()),
                "quantiles": float(
                    np.abs(
                        (found["quantiles"] - exact["quantiles"]) / sizes[:, None]
                    ).max()
                ),
                "runs": found["runs"],
                "seconds": seconds,
            }
            if "evidence" in found:
                row["evidence"] = abs(found["evidence"] - exact["evidence"])
            for extra in ("effective_size", "converged"):
                if extra in found:
                    row[extra] = found[extra]
            rows[name].append(row)
        print(f"accuracy, case {case + 1} of {cases}", flush=True)
    result = {}
    for name, table in rows.items():
        line: Numbers = {}
        for key in ("mean", "covariance", "quantiles", "evidence"):
            values = [row[key] for row in table if key in row]
            if values:
                line[key] = math.sqrt(math.fsum(v * v for v in values) / len(values))
                line[f"largest_{key}"] = max(values)
        for key in ("runs", "seconds", "effective_size"):
            values = [row[key] for row in table if key in row]
            if values:
                line[key] = math.fsum(values) / len(values)
        if "converged" in table[0]:
            line["not_converged"] = sum(not row["converged"] for row in table)
        result[name] = line
    return result


def coverage(repeats: int, extra: float) -> Numbers:
    """Count how often 90 % intervals contain the true parameters."""
    inside = {name: 0 for name in METHODS}
    failed = {name: 0 for name in METHODS}
    rng = np.random.default_rng(12)
    for case in range(repeats):
        x, data = data_set(rng, extra)
        for name, (_, run) in METHODS.items():
            try:
                found = run(data, case)
            except (ArithmeticError, ValueError):
                failed[name] += 1
                continue
            low, high = found["quantiles"][:, 0], found["quantiles"][:, 2]
            inside[name] += int(((low <= x) & (x <= high)).sum())
        if (case + 1) % 20 == 0:
            print(f"coverage, data set {case + 1} of {repeats}", flush=True)
    return {
        name: {
            "coverage": inside[name] / max(1, (repeats - failed[name]) * D),
            "failed": failed[name],
        }
        for name in METHODS
    }


def plain(value: Any) -> Any:
    """Return numbers that JSON can hold."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, float | np.floating):
        return float(f"{float(value):.5g}")
    return value


def main(argv: list[str]) -> int:
    """Run the three parts and write the JSON file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--json", type=Path, default=RESULTS)
    options = parser.parse_args(argv)
    result = {
        "schema": "uncertis-tensor-inverse/1",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "cores": os.cpu_count(),
            "threads": os.environ.get("OPENBLAS_NUM_THREADS", "not set"),
        },
        "methods": {k: title for k, (title, _) in METHODS.items()},
        "cases": options.cases,
        "repeats": options.repeats,
        "accuracy": accuracy(options.cases),
        "calibration": coverage(options.repeats, 0.0),
        "wrong_model": coverage(options.repeats, 0.02),
    }
    options.json.parent.mkdir(parents=True, exist_ok=True)
    options.json.write_text(
        json.dumps(plain(result), indent=1) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
