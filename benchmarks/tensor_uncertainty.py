"""Compare ways to propagate uncertainty through models with 10 to 24 inputs.

Usage (from the repository root)::

    python benchmarks/tensor_uncertainty.py                 # everything, some hours
    python benchmarks/tensor_uncertainty.py --only wing     # one problem
    python benchmarks/tensor_uncertainty.py --references    # compute the references

Problems, all with independent uniform inputs:

* ``wing``: weight of a wing, ten inputs, a sum of two products;
* ``wall``: heat flow through ten layers, twenty inputs, the inverse of a sum;
* ``network``: resistance between two corners of a grid of 24 conductors; every
  conductor interacts with every other one;
* ``waves-m``: a sum of ``m`` cosines with random directions in twelve variables. All
  members of this family are equally smooth, and the rank of a tensor train is ``2 m``.
  They show what the rank alone does to every method.

Methods: Monte Carlo, scrambled Sobol points, sparse polynomial chaos, Smolyak grids,
Gaussian processes, function trains, bounds with a proof for a formula
(``certify_response``) and for a linear system (``solve_parametric_system``). Every one
runs with several budgets. Reported are the errors of mean, standard deviation,
99 % quantile, the probability of an event with a chance near 0.01, and Sobol indices,
with the number of model runs, the time and the peak memory.

References do not use the library: closed forms with Gauss rules of NumPy where they
exist, otherwise ten million random points of NumPy. Their own error is stored.
Surrogates are compared with the model at common random points, which are not counted
as runs.

Results go to ``benchmarks/results/tensor_uncertainty.json``. NumPy is needed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "tensor_uncertainty.json"
try:
    import uncertis  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.numerics import admath  # noqa: E402
from uncertis.numerics.linalg import use_backend  # noqa: E402
from uncertis.numerics.quadrature.gauss import uniform_gauss_rule  # noqa: E402
from uncertis.numerics.tensor import (  # noqa: E402
    ParametricSystem,
    fit_function_train,
    solve_parametric_system,
)
from uncertis.stats.distributions import Uniform  # noqa: E402
from uncertis.uq import QuantityOfInterest  # noqa: E402
from uncertis.uq.modeling import (  # noqa: E402
    JointInput,
    ProbabilisticModel,
    RandomInput,
)
from uncertis.uq.propagation import (  # noqa: E402
    ErrorPart,
    certify_response,
    make_design,
    response_from_coefficients,
)
from uncertis.uq.sensitivity import sobol_analysis  # noqa: E402
from uncertis.uq.sparse_grid.posteriors import (  # noqa: E402
    UniformPosterior,
    sparse_grid_rule,
)
from uncertis.uq.surrogates import (  # noqa: E402
    fit_gaussian_process_to_model,
    fit_sparse_polynomial_chaos,
)

Numbers = dict[str, Any]
Ranges = list[tuple[float, float]]


@dataclass(frozen=True)
class Problem:
    """A model with its inputs.

    ``many`` evaluates columns of NumPy arrays. ``formula`` takes numbers of any kind
    and a module with the functions, or is ``None``.
    """

    title: str
    ranges: Ranges
    many: Callable[[Sequence[Any]], Any]
    single: Callable[[Sequence[float]], float]
    formula: Callable[[Sequence[Any], Any], Any] | None
    exact: Callable[[], Numbers] | None
    samples: int = 10_000_000


# Problems.

WING: Ranges = [
    (150, 200),
    (220, 300),
    (6, 10),
    (-10, 10),
    (16, 45),
    (0.5, 1),
    (0.08, 0.18),
    (2.5, 6),
    (1700, 2500),
    (0.025, 0.08),
]


def wing(x: Sequence[Any], m: Any) -> Any:
    """Return the weight of a wing."""
    area, fuel, aspect, sweep, q, taper, thick, load, gross, paint = x
    cosine = m.cos(sweep * (math.pi / 180))
    return (
        0.036
        * area**0.758
        * fuel**0.0035
        * (aspect / cosine**2) ** 0.6
        * q**0.006
        * taper**0.04
        * (100 * thick / cosine) ** -0.3
        * (load * gross) ** 0.49
        + area * paint
    )


def separable_moments(
    ranges: Ranges, terms: list[list[Callable[[np.ndarray], np.ndarray]]]
) -> Numbers:
    """Return mean, deviation and Sobol indices of a sum of products of functions."""
    x, w = np.polynomial.legendre.leggauss(60)
    w = 0.5 * w
    means, grams = [], []
    for k, (low, high) in enumerate(ranges):
        nodes = 0.5 * (low + high) + 0.5 * (high - low) * x
        rows = np.array([term[k](nodes) * np.ones_like(nodes) for term in terms])
        means.append(rows @ w)
        grams.append((rows * w) @ rows.T)

    def closed(group: set[int]) -> float:
        """Return the mean square of the part that depends on a group only."""
        total = np.ones((len(terms), len(terms)), dtype=complex)
        for k in range(len(ranges)):
            total = total * (grams[k] if k in group else np.outer(means[k], means[k]))
        return float(total.sum().real)

    everything = set(range(len(ranges)))
    mean = float(np.prod(means, axis=0).sum().real)
    variance = closed(everything) - mean**2
    return {
        "mean": mean,
        "sd": math.sqrt(variance),
        "first": [(closed({k}) - mean**2) / variance for k in everything],
        "total": [
            1.0 - (closed(everything - {k}) - mean**2) / variance for k in everything
        ],
    }


def wing_moments() -> Numbers:
    """Return the exact moments of the weight, a sum of two products."""
    first = [
        lambda a: 0.036 * 100**-0.3 * a**0.758,
        lambda f: f**0.0035,
        lambda a: a**0.6,
        lambda s: np.cos(s * math.pi / 180) ** -0.9,
        lambda q: q**0.006,
        lambda t: t**0.04,
        lambda t: t**-0.3,
        lambda n: n**0.49,
        lambda g: g**0.49,
        lambda p: 1.0 + 0.0 * p,
    ]
    one = first[-1]
    second = [lambda a: a, *([one] * 8), lambda p: p]
    return separable_moments(WING, [first, second])


# Thickness in metres and conductivity in W/(m K) of ten layers.
LAYERS = [
    (0.012, 0.80),
    (0.020, 0.35),
    (0.015, 1.10),
    (0.030, 0.25),
    (0.010, 0.60),
    (0.025, 0.45),
    (0.018, 0.90),
    (0.022, 0.30),
    (0.014, 0.70),
    (0.028, 0.50),
]
WALL: Ranges = [
    r for d, k in LAYERS for r in ((0.85 * d, 1.15 * d), (0.7 * k, 1.3 * k))
]


def wall(x: Sequence[Any], m: Any) -> Any:
    """Return the heat flow through a wall for a difference of 20 K."""
    del m
    total = x[0] / x[1]
    for d, k in zip(x[2::2], x[3::2], strict=True):
        total = total + d / k
    return 20.0 / total


def wall_moments() -> Numbers:
    """Return the exact moments from ``1 / s = integral of exp(-t s)``."""
    x, w = np.polynomial.legendre.leggauss(40)
    w = 0.5 * w
    smallest = sum(a / b for (a, _), (_, b) in zip(WALL[::2], WALL[1::2], strict=True))
    # t = v / (1 - v) / smallest turns the integral into one over (0, 1).
    v, c = np.polynomial.legendre.leggauss(80)
    v, c = 0.5 * (v + 1.0), 0.5 * c
    t = v / (1.0 - v) / smallest
    c = c / (1.0 - v) ** 2 / smallest
    parts = []
    for thick, lead in zip(WALL[::2], WALL[1::2], strict=True):
        d = 0.5 * sum(thick) + 0.5 * (thick[1] - thick[0]) * x
        k = 0.5 * sum(lead) + 0.5 * (lead[1] - lead[0]) * x
        table = np.exp(-t[:, None, None] * d[None, :, None] / k[None, None, :])
        over_k, over_d = table @ w, np.einsum("tdk,d->tk", table, w)
        parts.append(
            {
                "none": np.outer(over_k @ w, over_k @ w),
                "d": (over_k * w) @ over_k.T,
                "k": (over_d * w) @ over_d.T,
                "both": np.einsum("tdk,d,k,sdk->ts", table, w, w, table, optimize=True),
            }
        )
    outer = np.outer(c, c)

    def closed(group: set[int]) -> float:
        """Return the mean square of the part that depends on a group only."""
        total = outer.copy()
        for layer, part in enumerate(parts):
            inside = (2 * layer in group, 2 * layer + 1 in group)
            name = {(0, 0): "none", (1, 0): "d", (0, 1): "k", (1, 1): "both"}
            total *= part[name[int(inside[0]), int(inside[1])]]
        return 400.0 * float(total.sum())

    everything = set(range(20))
    square = closed(set())
    variance = closed(everything) - square
    return {
        "mean": math.sqrt(square),
        "sd": math.sqrt(variance),
        "first": [(closed({k}) - square) / variance for k in range(20)],
        "total": [
            1.0 - (closed(everything - {k}) - square) / variance for k in range(20)
        ],
    }


SIDE = 4


def grid_links() -> list[tuple[int, int]]:
    """Return the links of a square grid of nodes, from one corner to the other."""
    links = []
    for i in range(SIDE):
        for j in range(SIDE):
            here = i * SIDE + j
            if j + 1 < SIDE:
                links.append((2 * (i + j) + 1, i, here, here + 1))
            if i + 1 < SIDE:
                links.append((2 * (i + j) + 1, i, here, here + SIDE))
    return [(a, b) for _, _, a, b in sorted(links)]


LINKS = grid_links()
NODES = SIDE * SIDE - 1


def network_many(x: Sequence[Any]) -> np.ndarray:
    """Return the resistances for columns of conductances."""
    count = len(np.atleast_1d(x[0]))
    table = np.zeros((count, NODES + 1, NODES + 1))
    for g, (a, b) in zip(x, LINKS, strict=True):
        table[:, a, a] += g
        table[:, b, b] += g
        table[:, a, b] -= g
        table[:, b, a] -= g
    side = np.zeros((count, NODES, 1))
    side[:, 0, 0] = 1.0
    return np.linalg.solve(table[:, :NODES, :NODES], side)[:, 0, 0]


def network_single(x: Sequence[float]) -> float:
    """Return the resistance for one set of conductances."""
    return float(network_many([np.array([v]) for v in x])[0])


def network_system() -> ParametricSystem:
    """Return the same network as a linear system with uncertain parameters."""
    parts = []
    for a, b in LINKS:
        row = [float(k == a) - float(k == b) for k in range(NODES)]
        parts.append([[u * v for v in row] for u in row])
    nothing = [[0.0] * NODES for _ in range(NODES)]
    return ParametricSystem(
        [nothing, *parts],
        [1.0] + [0.0] * (NODES - 1),
        [(0.5, 1.5)] * len(LINKS),
    )


def waves(count: int) -> Problem:
    """Return a sum of cosines with random directions in twelve variables."""
    rng = np.random.default_rng(100)
    directions = rng.normal(size=(count, 12))
    directions *= 2.0 / np.linalg.norm(directions, axis=1, keepdims=True)
    shifts = rng.uniform(0.0, 2.0 * math.pi, count)
    size = math.sqrt(2.0 / count)
    lines = directions.tolist()

    def formula(x: Sequence[Any], m: Any) -> Any:
        """Return the sum for one point or for columns of points."""
        total: Any = 0.0
        for line, shift in zip(lines, shifts.tolist(), strict=True):
            angle: Any = shift
            for a, v in zip(line, x, strict=True):
                angle = angle + a * v
            total = total + m.cos(angle)
        return size * total

    def exact() -> Numbers:
        """Return the moments from products of complex waves."""
        terms = []
        for line, shift in zip(lines, shifts, strict=True):
            for sign in (1.0, -1.0):
                factor = 0.5 * size * np.exp(1j * sign * shift)
                term = [lambda x, a=sign * a: np.exp(1j * a * x) for a in line]
                first = term[0]
                term[0] = lambda x, f=first, c=factor: c * f(x)
                terms.append(term)
        return separable_moments([(-1.0, 1.0)] * 12, terms)

    return Problem(
        title=f"{count} waves in 12 variables",
        ranges=[(-1.0, 1.0)] * 12,
        many=lambda x: formula(x, np),
        single=lambda x: formula(x, math),
        formula=formula,
        exact=exact,
    )


PROBLEMS: dict[str, Problem] = {
    "wing": Problem(
        "Weight of a wing, 10 inputs",
        WING,
        lambda x: wing(x, np),
        lambda x: wing(x, math),
        wing,
        wing_moments,
    ),
    "wall": Problem(
        "Heat flow through ten layers, 20 inputs",
        WALL,
        lambda x: wall(x, np),
        lambda x: wall(x, math),
        wall,
        wall_moments,
    ),
    "network": Problem(
        "Grid of conductors, 24 inputs",
        [(0.5, 1.5)] * len(LINKS),
        network_many,
        network_single,
        None,
        None,
        samples=4_000_000,
    ),
    **{f"waves-{m}": waves(m) for m in (1, 2, 4, 8, 16)},
}


def drawn(problem: Problem, rng: np.random.Generator, count: int) -> list[np.ndarray]:
    """Return columns of random inputs."""
    return [rng.uniform(a, b, count) for a, b in problem.ranges]


def reference(problem: Problem) -> Numbers:
    """Return the reference values and how accurate they are."""
    rng = np.random.default_rng(12345)
    chunk = 200_000 if problem.formula is None else 1_000_000
    values, controls = [], []
    low = np.array([a for a, _ in problem.ranges])
    size = np.array([b - a for a, b in problem.ranges])
    for _ in range(problem.samples // chunk):
        x = drawn(problem, rng, chunk)
        values.append(problem.many(x))
        if problem.exact is None:
            u = 2.0 * (np.array(x).T - low) / size - 1.0
            controls.append(np.hstack([u, u * u - 1.0 / 3.0]))
    y = np.concatenate(values)
    count = len(y)
    found: Numbers = {}
    if problem.exact is not None:
        found = problem.exact()
        found["moments"] = "closed form"
    else:
        # Mean values with linear and quadratic functions as control variates.
        table = np.hstack([np.ones((count, 1)), np.concatenate(controls)])
        gram = table.T @ table
        weights = np.linalg.solve(gram, table.T @ y)
        rest = y - table @ weights
        mean = float(weights[0])
        square = (y - mean) ** 2
        fit = np.linalg.solve(gram, table.T @ square)
        noise = square - table @ fit
        found = {
            "mean": mean,
            "sd": math.sqrt(float(fit[0])),
            "moments": f"{count} random points with control variates",
            "error_of_mean": float(rest.std()) / math.sqrt(count),
            "error_of_sd": float(noise.std())
            / math.sqrt(count)
            / (2.0 * math.sqrt(float(fit[0]))),
        }
        first, total = pick_and_freeze(problem, 300_000)
        found.update(first=first, total=total)
    quantile = float(np.quantile(y, 0.99))
    # An event with a round threshold and a probability near one percent.
    digits = 2 - math.floor(math.log10(abs(found["sd"])))
    level = round(quantile, digits)
    chance = float((y > level).mean())
    window = float(((y > quantile - 0.02 * found["sd"]) & (y <= quantile)).mean())
    density = window / (0.02 * found["sd"])
    found.update(
        quantile=quantile,
        error_of_quantile=math.sqrt(0.0099 / count) / density,
        level=level,
        chance=chance,
        error_of_chance=math.sqrt(chance / count),
        samples=count,
    )
    return found


def pick_and_freeze(problem: Problem, count: int) -> tuple[list[float], list[float]]:
    """Return Sobol indices from random points, for a model without a closed form."""
    rng = np.random.default_rng(777)
    d = len(problem.ranges)
    a, b = drawn(problem, rng, count), drawn(problem, rng, count)
    fa, fb = problem.many(a), problem.many(b)
    mean = 0.5 * (fa.mean() + fb.mean())
    variance = 0.5 * (fa.var() + fb.var())
    first, total = [], []
    for k in range(d):
        mixed = problem.many([*a[:k], b[k], *a[k + 1 :]])
        first.append(float(((fb - mean) * (mixed - fa)).mean() / variance))
        total.append(float(0.5 * ((fa - mixed) ** 2).mean() / variance))
    return first, total


# Methods. Every one returns estimates, the number of runs, and maybe a surrogate.


def as_model(problem: Problem) -> ProbabilisticModel:
    """Return the problem as a model of the library, which counts its runs."""
    names = [f"x{k}" for k in range(len(problem.ranges))]
    return ProbabilisticModel(
        JointInput(
            tuple(
                RandomInput(name, Uniform(float(a), float(b)))
                for name, (a, b) in zip(names, problem.ranges, strict=True)
            )
        ),
        lambda p: {"y": problem.single([p[name] for name in names])},
        (QuantityOfInterest("y", "response", "1"),),
    )


def by_sampling(design: str) -> Callable[[Problem, Any, int], Numbers]:
    """Return the method that evaluates the model at points of a design."""

    def run(problem: Problem, budget: int, seed: int) -> Numbers:
        """Return statistics of a sample, and indices from a second one."""
        model = as_model(problem)
        points = make_design(design, budget, len(problem.ranges), seed=seed)
        inputs = model.inputs.sample_design(points)
        y = np.array(model.evaluate_many(inputs)["y"])
        found: Numbers = {
            "mean": float(y.mean()),
            "sd": float(y.std(ddof=1)),
            "quantile": float(np.quantile(y, 0.99)),
            "above": lambda level: float((y > level).mean()),
            "runs": model.evaluations,
        }
        rows = budget // (len(problem.ranges) + 2)
        if design == "sobol":
            rows = 2 ** int(math.log2(max(rows, 1)))
        if rows >= 16:
            indices = sobol_analysis(model, "y", rows, design=design, seed=seed)
            found["first"] = [v.estimate for v in indices.first_order]
            found["total"] = [v.estimate for v in indices.total_effect]
        return found

    return run


def by_chaos(problem: Problem, budget: int, seed: int) -> Numbers:
    """Fit a sparse polynomial chaos expansion."""
    model = as_model(problem)
    d = len(problem.ranges)
    largest = 5 if d <= 12 else 3
    fit = fit_sparse_polynomial_chaos(
        model,
        size=budget,
        degrees=range(1, largest + 1),
        q_norms=(0.5, 0.75, 1.0) if d <= 12 else (0.5, 0.75),
        basis="legendre",
        seed=seed,
    )
    indices = np.array(fit.indices)
    weights = np.array(fit.coefficients)

    def many(u: np.ndarray) -> np.ndarray:
        """Return the expansion at points between -1 and 1."""
        top = int(indices.max(initial=0))
        waves_ = [np.ones_like(u), u]
        for k in range(1, top):
            waves_.append(((2 * k + 1) * u * waves_[k] - k * waves_[k - 1]) / (k + 1))
        total = np.zeros(len(u))
        for row, weight in zip(indices, weights, strict=True):
            part = np.full(len(u), weight)
            for j in np.nonzero(row)[0]:
                part *= math.sqrt(2 * row[j] + 1) * waves_[row[j]][:, j]
            total += part
        return total

    sobol = fit.sobol_indices()
    return {
        "mean": fit.mean,
        "sd": math.sqrt(fit.variance),
        "surrogate": many,
        "first": [sobol.first_order[n] for n in sobol.names],
        "total": [sobol.total_order[n] for n in sobol.names],
        "runs": model.evaluations,
        "own_error": math.sqrt(max(fit.loo_error, 0.0)),
    }


def by_sparse_grid(problem: Problem, budget: int, seed: int) -> Numbers:
    """Integrate the model and its square with a Smolyak rule of a level."""
    del seed
    inputs = [UniformPosterior(float(a), float(b)) for a, b in problem.ranges]
    rule = sparse_grid_rule(inputs, budget)
    y = np.array([problem.single(p) for p in rule.nodes])
    w = np.array(rule.weights)
    mean = float(w @ y)
    variance = float(w @ (y - mean) ** 2)
    found: Numbers = {"mean": mean, "runs": len(y)}
    if variance > 0.0:
        found["sd"] = math.sqrt(variance)
    return found


def by_process(problem: Problem, budget: int, seed: int) -> Numbers:
    """Fit a Gaussian process with one length per input."""
    model = as_model(problem)
    with use_backend("numpy"):
        fit = fit_gaussian_process_to_model(
            model, size=budget, seed=seed, kernel="squared_exponential", restarts=1
        )
    points = np.array(fit.points)
    lengths = np.array(fit.hyperparameters.length_scales)
    signal = fit.hyperparameters.signal_variance
    y = np.array(fit.values)
    gaps = (points[:, None, :] - points[None, :, :]) / lengths
    gram = signal * np.exp(-0.5 * (gaps**2).sum(axis=2))
    nugget = fit.nugget * fit.output_scale**2
    weights = np.linalg.solve(gram + nugget * np.eye(len(y)), y - fit.output_mean)
    low = np.array([a for a, _ in problem.ranges])
    size = np.array([b - a for a, b in problem.ranges])

    def many(u: np.ndarray) -> np.ndarray:
        """Return the mean of the process at points between -1 and 1."""
        x = (low + 0.5 * size * (u + 1.0)) / lengths
        z = points / lengths
        square = (x**2).sum(axis=1)[:, None] + (z**2).sum(axis=1) - 2.0 * x @ z.T
        return fit.output_mean + signal * np.exp(-0.5 * square) @ weights

    return {"surrogate": many, "sampled": True, "runs": model.evaluations}


def by_train(problem: Problem, budget: float, seed: int) -> Numbers:
    """Fit a function train with a tolerance."""
    nodes = 6 if len(problem.ranges) > 12 else 8
    rules = [uniform_gauss_rule(nodes, a, b) for a, b in problem.ranges]
    with use_backend("numpy"):
        fit = fit_function_train(problem.single, rules, tolerance=budget, seed=seed)
    cores = [np.array(core) for core in fit.train.cores]
    points = [np.array(x) for x in fit.nodes]
    factors = [np.array(f) for f in fit._factors]
    low = np.array([a for a, _ in problem.ranges])
    size = np.array([b - a for a, b in problem.ranges])

    def many(u: np.ndarray) -> np.ndarray:
        """Return the train at points between -1 and 1."""
        x = low + 0.5 * size * (u + 1.0)
        state = np.ones((len(u), 1))
        for k, core in enumerate(cores):
            gaps = x[:, k, None] - points[k]
            gaps[gaps == 0.0] = 1e-300
            parts = factors[k] / gaps
            parts /= parts.sum(axis=1, keepdims=True)
            state = np.einsum("pa,pi,iab->pb", state, parts, core, optimize=True)
        return state[:, 0]

    d = len(problem.ranges)
    return {
        "mean": fit.mean,
        "sd": math.sqrt(max(fit.variance, 0.0)),
        "first": [fit.closed_index([k]) for k in range(d)],
        "total": [fit.total_index([k]) for k in range(d)],
        "surrogate": many,
        "runs": fit.evaluations,
        "largest_rank": max(fit.train.ranks),
        "converged": fit.converged,
    }


def bounded(name: str, value: Any, found: Numbers) -> None:
    """Store the middle of proved bounds and their half width."""
    found[name] = value.middle
    found[f"{name}_bound"] = 0.5 * value.width


def by_proof(problem: Problem, budget: float, seed: int) -> Numbers:
    """Bound the statistics of a formula, without a run of the model."""
    del seed
    if problem.formula is None:
        raise ValueError("no formula")
    formula = problem.formula
    with use_backend("numpy"):
        response = certify_response(
            lambda x: formula(x, admath),
            [Uniform(float(a), float(b)) for a, b in problem.ranges],
            tolerance=budget,
        )
        found: Numbers = {"runs": 0, "converged": response.converged}
        bounded("mean", response.mean(), found)
        bounded("sd", response.standard_deviation(), found)
        try:
            indices = response.sensitivity_indices()
        except ArithmeticError:
            # The bound of the error is larger than the standard deviation.
            pass
        else:
            found["first"] = [a.middle for a, _ in indices]
            found["total"] = [b.middle for _, b in indices]
        found["largest_rank"] = max(response.model.ranks)
        found["event"] = lambda level: response.probability_above(level, count=8)
    return found


def by_equation(problem: Problem, budget: float, seed: int) -> Numbers:
    """Solve the linear system for all parameters at once, without a run."""
    if problem.formula is not None:
        raise ValueError("no linear system")
    system = network_system()
    with use_backend("numpy"):
        solution = solve_parametric_system(system, tolerance=budget, seed=seed)
        value = solution.quantity(system.right)
    cores = [np.array(core) for core in value.coefficients.cores]

    def many(u: np.ndarray) -> np.ndarray:
        """Return the quantity at points between -1 and 1."""
        state = np.ones((len(u), 1))
        for k, core in enumerate(cores):
            waves_ = [np.ones(len(u)), u[:, k]]
            for j in range(1, len(core) - 1):
                waves_.append(
                    ((2 * j + 1) * u[:, k] * waves_[j] - j * waves_[j - 1]) / (j + 1)
                )
            table = np.array(
                [math.sqrt(2 * j + 1) * v for j, v in enumerate(waves_[: len(core)])]
            )
            state = np.einsum("pa,ip,iab->pb", state, table, core, optimize=True)
        return state[:, 0]

    # Indices are sums of squared coefficients.
    trains = value.coefficients
    variance = value.standard_deviation**2
    first, total = [], []
    for k in range(len(cores)):
        for group, store in (({k}, first), (set(range(len(cores))) - {k}, total)):
            state = np.ones((1, 1))
            for j, core in enumerate(cores):
                used = core if j in group else core[:1]
                state = np.einsum("ab,iac,ibd->cd", state, used, used, optimize=True)
            share = (float(state[0, 0]) - (value.mean - 0.0) ** 2) / variance
            store.append(share if store is first else 1.0 - share)
    response = response_from_coefficients(
        trains, mean_square_error=ErrorPart("equation", value.error, "bounded")
    )
    return {
        "event": lambda level: response.probability_above(level, scatter=1e-3),
        "mean": value.mean,
        "mean_bound": value.mean_error,
        "sd": value.standard_deviation,
        "sd_bound": value.error,
        "first": first,
        "total": total,
        "surrogate": many,
        "runs": 0,
        "largest_rank": max(trains.ranks),
        "converged": solution.converged,
    }


@dataclass(frozen=True)
class Method:
    """A method with its budgets for every problem and the number of repetitions."""

    title: str
    run: Callable[[Problem, Any, int], Numbers]
    budgets: Callable[[str], list[Any]]
    repeats: int


def chaos_budgets(key: str) -> list[int]:
    """Return numbers of runs for the polynomial chaos."""
    return (
        [100, 200, 400, 800] if key in ("wing",) or "waves" in key else [150, 300, 600]
    )


# Numbers of points, dense enough to see how many are needed for an accuracy.
POINTS = [2**k for k in range(7, 17)]
METHODS: dict[str, Method] = {
    "monte-carlo": Method("Monte Carlo", by_sampling("mc"), lambda key: POINTS, 10),
    "sobol-points": Method(
        "Scrambled Sobol points", by_sampling("sobol"), lambda key: POINTS, 10
    ),
    "chaos": Method("Sparse polynomial chaos", by_chaos, chaos_budgets, 2),
    "sparse-grid": Method(
        "Smolyak grid",
        by_sparse_grid,
        lambda key: [1, 2, 3, 4] if key == "wing" else [],
        1,
    ),
    "process": Method("Gaussian process", by_process, lambda key: [60, 120, 240], 2),
    "train": Method(
        "Function train",
        by_train,
        lambda key: (
            [0.1, 0.01, 1e-3] if key == "network" else [0.1, 1e-2, 1e-3, 1e-4, 1e-6]
        ),
        3,
    ),
    "proof": Method(
        "Proved bounds of a formula",
        by_proof,
        lambda key: [] if key == "network" else [1e-2, 1e-4, 1e-6],
        1,
    ),
    "equation": Method(
        "Bounds from an equation",
        by_equation,
        lambda key: [0.1, 0.03, 0.01] if key == "network" else [],
        1,
    ),
}


def measured(
    problem: Problem, exact: Numbers, method: Method, budget: Any, seed: int
) -> Numbers:
    """Run one method once and return its errors."""
    start = time.perf_counter()
    found = method.run(problem, budget, seed)
    seconds = time.perf_counter() - start
    row: Numbers = {"seconds": seconds, "runs": found["runs"]}
    sd = exact["sd"]
    if "surrogate" in found:
        # The same random points for the surrogate and for the model.
        rng = np.random.default_rng(4321)
        count = 200_000 if problem.formula is None else 1_000_000
        u = rng.uniform(-1.0, 1.0, (count, len(problem.ranges)))
        low = np.array([a for a, _ in problem.ranges])
        size = np.array([b - a for a, b in problem.ranges])
        true = np.concatenate(
            [
                problem.many(list((low + 0.5 * size * (part + 1.0)).T))
                for part in np.array_split(u, 10)
            ]
        )
        guess = np.concatenate([found["surrogate"](p) for p in np.array_split(u, 20)])
        row["error_at_points"] = float(np.sqrt(((guess - true) ** 2).mean()) / sd)
        gap = np.quantile(guess, 0.99) - np.quantile(true, 0.99)
        row["quantile"] = float(gap / sd)
        level = exact["level"]
        chance = float((guess > level).mean() - (true > level).mean())
        row["chance"] = chance / exact["chance"]
        if found.get("sampled"):
            found["mean"] = exact["mean"] + float(guess.mean() - true.mean())
            found["sd"] = sd + float(guess.std() - true.std())
    else:
        if "quantile" in found:
            row["quantile"] = (found["quantile"] - exact["quantile"]) / sd
        if "above" in found:
            row["chance"] = found["above"](exact["level"]) / exact["chance"] - 1.0
    row["mean"] = (found["mean"] - exact["mean"]) / sd
    if "sd" in found:
        row["sd"] = found["sd"] / sd - 1.0
    for name in ("first", "total"):
        if name in found:
            gaps = [a - b for a, b in zip(found[name], exact[name], strict=True)]
            row[name] = max(map(abs, gaps))
    if "event" in found:
        with use_backend("numpy"):
            start = time.perf_counter()
            event = found["event"](exact["level"])
            row["seconds_of_the_event"] = time.perf_counter() - start
        row["proved_chance"] = [event.lower, event.upper]
        # The budget names the degree of the polynomials that was reached.
        row["degree"] = int(event.budget.parts[0].name.split()[-1])
    for name in ("mean_bound", "sd_bound"):
        if name in found:
            row[name] = found[name] / sd
    for name in ("largest_rank", "converged", "own_error"):
        if name in found:
            row[name] = found[name]
    return row


def summary(rows: list[Numbers]) -> Numbers:
    """Return roots of mean squares of errors and means of costs."""
    result: Numbers = {"repeats": len(rows)}
    errors = ("mean", "sd", "quantile", "chance", "first", "total", "error_at_points")
    for name in errors:
        values = [row[name] for row in rows if name in row]
        if values:
            square = math.fsum(v * v for v in values) / len(values)
            result[name] = math.sqrt(square)
    for name in ("seconds", "runs", "largest_rank", "own_error"):
        values = [row[name] for row in rows if name in row]
        if values:
            result[name] = math.fsum(values) / len(values)
    bounds = ("mean_bound", "sd_bound", "proved_chance", "degree")
    for name in (*bounds, "seconds_of_the_event"):
        if name in rows[0]:
            result[name] = rows[0][name]
    if "converged" in rows[0]:
        result["converged"] = all(row["converged"] for row in rows)
    return result


def plain(value: Any) -> Any:
    """Return numbers that JSON can hold, with six digits."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return float(f"{float(value):.9g}")
    return value


def main(argv: list[str]) -> int:
    """Run the comparison and write the JSON file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=list(PROBLEMS), default=None)
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=None)
    parser.add_argument("--references", action="store_true")
    parser.add_argument("--memory", action="store_true", help="measure peak memory")
    parser.add_argument("--json", type=Path, default=RESULTS)
    options = parser.parse_args(argv)
    stored: Numbers = {"references": {}, "results": {}}
    if options.json.is_file():
        stored = json.loads(options.json.read_text(encoding="utf-8"))
    for key in options.only or PROBLEMS:
        problem = PROBLEMS[key]
        if options.references or key not in stored["references"]:
            start = time.perf_counter()
            stored["references"][key] = plain(reference(problem))
            print(f"{key}: reference {time.perf_counter() - start:.0f} s", flush=True)
        exact = stored["references"][key]
        results = stored["results"].setdefault(key, {})
        for name in options.methods or METHODS:
            method = METHODS[name]
            budgets = method.budgets(key)
            if options.memory:
                if not budgets:
                    continue
                budget = budgets[len(budgets) // 2]
                tracemalloc.start()
                method.run(problem, budget, 0)
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                for row in results.get(name, []):
                    if row["budget"] == budget:
                        row["peak_megabytes"] = round(peak / 1e6, 1)
                print(f"{key} {name} {budget}: {peak / 1e6:.1f} MB", flush=True)
                continue
            table = []
            for budget in budgets:
                rows = [
                    measured(problem, exact, method, budget, seed)
                    for seed in range(method.repeats)
                ]
                line = {"budget": budget, **summary(rows)}
                table.append(plain(line))
                print(
                    f"{key} {name} {budget}: runs {line['runs']:.0f} "
                    f"mean {line['mean']:.1e} sd {line.get('sd', math.nan):.1e} "
                    f"quantile {line.get('quantile', math.nan):.1e} "
                    f"chance {line.get('chance', math.nan):.1e} "
                    f"first {line.get('first', math.nan):.1e} {line['seconds']:.1f} s",
                    flush=True,
                )
            results[name] = table
        stored = {
            "schema": "uncertis-tensor-uncertainty/1",
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "machine": platform.machine(),
                "cores": os.cpu_count(),
                "threads": os.environ.get("OPENBLAS_NUM_THREADS", "not set"),
            },
            "problems": {
                k: {"title": p.title, "inputs": len(p.ranges)}
                for k, p in PROBLEMS.items()
            },
            "methods": {k: m.title for k, m in METHODS.items()},
            "references": stored["references"],
            "results": stored["results"],
        }
        options.json.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(stored, indent=1) + "\n"
        options.json.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
