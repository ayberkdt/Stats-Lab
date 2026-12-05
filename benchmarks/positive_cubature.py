"""Benchmark of the positive Gaussian cubature rules (ADR-0394).

Usage (from the repository root)::

    python benchmarks/positive_cubature.py              # d = 6, 9, 12, 20
    python benchmarks/positive_cubature.py --smoke      # d = 6 only, no file
    python benchmarks/positive_cubature.py --output PATH

For every dimension ``d`` in 6, 9, 12, 20 and degree 5, 7, 9 the script builds
the rules that integrate every polynomial of that degree for ``N(0, I_d)``:

* ``positive``: ``uncertis.measurement.positive_gaussian_rule`` (degrees 5, 7);
* ``stroud``: Stroud 5-3 with the whole cube (``2^d + 2d`` points), the
  smallest positive rule closed under signs and permutations (Lean,
  ``min_card_eq``); degree 5, built only while ``2^d <= 2^13``;
* ``symmetric``: the library's fully symmetric rules (``fifth_degree_rule``,
  ``seventh_degree_rule``, ``ninth_degree_rule`` for ``d <= 6``);
* ``smolyak``: the Smolyak combination of Gauss-Hermite rules of level
  ``(degree - 1) / 2``, the formula of ``uncertis.uq.sparse_grid_rule``
  (re-implemented here with NumPy because the library caps it at ten inputs;
  the node counts agree with the library for ``d <= 10``, checked below);
* ``monte_carlo`` and ``sobol``: plain Monte Carlo and scrambled Sobol points
  mapped through the normal quantile, with as many points as the positive
  rule (the equal-budget comparison), root-mean-square error over 40
  seeded replicates.

Measured per rule: the number of points; the smallest weight; ``sum |w|``
(one for a positive rule); ``sqrt(sum w^2)``, the standard deviation of the
estimate when every evaluation carries independent unit noise; the relative
error on seven integrands with closed-form expectations; for 200 random
smooth maps ``R^d -> R^3`` whether the propagated covariance has a negative
eigenvalue; the construction time and the peak memory of the construction
(``tracemalloc``); and the time of one vectorized evaluation. The
integrands, with ``u = (1, ..., 1) / sqrt(d)``:

1. ``exp(0.5 u.x)``, exact ``exp(0.125)``;
2. ``cos(u.x + 0.3)``, exact ``cos(0.3) exp(-0.5)``;
3. ``exp(-|x|^2 / d)``, exact ``(1 + 2 / d)^(-d / 2)`` (non-negative,
   peaked at the mean);
4. ``prod_i cos(x_i / sqrt(d))``, exact ``exp(-1 / 2)``;
5. ``exp(-x'Ax / 2)`` with ``A = B B' / d``, ``B`` a seeded standard normal
   matrix, exact ``det(I + A)^(-1/2)``;
6. ``|u.x|``, exact ``sqrt(2 / pi)`` (not smooth);
7. ``(u.x)^(degree + 1)``, exact ``degree!!`` (one degree above exactness).

Nothing here is part of ``benchmarks/run.py``; timings describe one machine
and one run.

References:
    [EQ-MEAS-FUS-152], [EQ-MEAS-FUS-153], [EQ-MEAS-FUS-154], [EQ-MEAS-GUM-084].
    No source was read for the benchmark design.

"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import platform
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uncertis.measurement import (  # noqa: E402
    fifth_degree_rule,
    ninth_degree_rule,
    positive_gaussian_rule,
    seventh_degree_rule,
)
from uncertis.measurement.estimation import (  # noqa: E402
    cubature_ninth_degree,
    positive_cubature,
)
from uncertis.uq import NormalPosterior, sparse_grid_rule  # noqa: E402

DIMENSIONS = (6, 9, 12, 20)
DEGREES = (5, 7, 9)
REPLICATES = 40
MAPS = 200
# Cache clearing for cold construction times of the cached library builders.
RESET = {
    7: seventh_degree_rule.cache_clear,
    9: cubature_ninth_degree._stored_rule.cache_clear,
}


def smolyak(d: int, level: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the merged Smolyak Gauss-Hermite rule of ``sparse_grid_rule``."""
    gh = {}
    for k in range(1, level + 2):
        x, w = np.polynomial.hermite_e.hermegauss(k)
        gh[k] = (x, w / w.sum())
    q = level + d
    merged: dict[tuple[float, ...], float] = {}

    def compositions(total: int, parts: int):
        if parts == 1:
            if total >= 1:
                yield (total,)
            return
        for first in range(1, total - parts + 2):
            for rest in compositions(total - first, parts - 1):
                yield (first, *rest)

    for size in range(max(d, q - d + 1), q + 1):
        coefficient = (-1) ** (q - size) * math.comb(d - 1, q - size)
        for k in compositions(size, d):
            pts = [((), float(coefficient))]
            for kj in k:
                xs, ws = gh[kj]
                pts = [
                    ((*p, round(float(x), 13)), w * float(u))
                    for p, w in pts
                    for x, u in zip(xs, ws, strict=True)
                ]
            for p, w in pts:
                merged[p] = merged.get(p, 0.0) + w
    keys = [k for k, w in merged.items() if abs(w) > 1e-15]
    return np.array(keys), np.array([merged[k] for k in keys])


def stroud(d: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Stroud 5-3 with the whole cube."""
    r1, r2 = math.sqrt((d + 2) / 2), math.sqrt((d + 2) / (d - 2))
    axis = np.vstack([r1 * np.eye(d), -r1 * np.eye(d)])
    cube = r2 * (1.0 - 2.0 * np.array(list(itertools.product((0, 1), repeat=d))))
    w = np.concatenate(
        [
            np.full(2 * d, 4 / (d + 2) ** 2),
            np.full(2**d, (d - 2) ** 2 / (2**d * (d + 2) ** 2)),
        ]
    )
    return np.vstack([axis, cube]), w


def integrands(d: int, degree: int):
    """Return ``(name, f, exact)`` for the seven integrands."""
    u = np.ones(d) / math.sqrt(d)
    b = np.random.default_rng(11).standard_normal((d, d))
    a = b @ b.T / d
    return [
        ("exp", lambda x: np.exp(0.5 * x @ u), math.exp(0.125)),
        ("cos", lambda x: np.cos(x @ u + 0.3), math.cos(0.3) * math.exp(-0.5)),
        ("bump", lambda x: np.exp(-(x * x).sum(1) / d), (1 + 2 / d) ** (-d / 2)),
        (
            "prodcos",
            lambda x: np.prod(np.cos(x / math.sqrt(d)), axis=1),
            math.exp(-0.5),
        ),
        (
            "quadexp",
            lambda x: np.exp(-0.5 * np.einsum("ij,jk,ik->i", x, a, x)),
            float(np.linalg.det(np.eye(d) + a)) ** -0.5,
        ),
        ("abs", lambda x: np.abs(x @ u), math.sqrt(2 / math.pi)),
        (
            "poly+1",
            lambda x: (x @ u) ** (degree + 1),
            float(math.prod(range(degree, 0, -2))),
        ),
    ]


def psd_failures(x: np.ndarray, w: np.ndarray, d: int) -> int:
    """Count random maps whose propagated covariance has a negative eigenvalue."""
    rng = np.random.default_rng(5)
    fails = 0
    for _ in range(MAPS):
        a = rng.standard_normal((3, d)) / math.sqrt(d)
        c = rng.standard_normal((3, d)) / math.sqrt(d)
        y = np.sin(x @ a.T) + 0.3 * (x @ c.T) ** 2
        mu = w @ y
        cov = (y - mu).T @ (w[:, None] * (y - mu))
        if np.linalg.eigvalsh(cov).min() < -1e-12 * max(1.0, abs(cov).max()):
            fails += 1
    return fails


def describe(
    name: str,
    x: np.ndarray,
    w: np.ndarray,
    d: int,
    degree: int,
    build_s: float,
    peak: int,
) -> dict:
    """Return the measurements of one deterministic rule."""
    for _, f, _ in integrands(d, degree):  # warm-up, not timed
        float(w @ f(x))
    t = time.perf_counter()
    errors = {}
    for label, f, exact in integrands(d, degree):
        errors[label] = abs(float(w @ f(x)) - exact) / abs(exact)
    eval_s = (time.perf_counter() - t) / 7
    return {
        "method": name,
        "d": d,
        "degree": degree,
        "points": len(w),
        "min_weight": float(w.min()),
        "weight_l1": float(np.abs(w).sum()),
        "noise_gain": float(math.sqrt((w * w).sum())),
        "errors": errors,
        "psd_failures": psd_failures(x, w, d),
        "maps": MAPS,
        "build_seconds": build_s,
        "build_peak_bytes": peak,
        "node_bytes": int(x.nbytes + w.nbytes),
        "eval_seconds": eval_s,
        "max_radius": float(np.linalg.norm(x, axis=1).max()),
    }


def sampled(name: str, n: int, d: int, degree: int) -> dict:
    """Return the RMS errors of Monte Carlo or scrambled Sobol with ``n`` points."""
    from scipy.stats import norm, qmc

    sq = {label: 0.0 for label, _, _ in integrands(d, degree)}
    for rep in range(REPLICATES):
        if name == "monte_carlo":
            x = np.random.default_rng(1000 + rep).standard_normal((n, d))
        else:
            u = qmc.Sobol(d, scramble=True, seed=2000 + rep).random(n)
            x = norm.ppf(np.clip(u, 1e-15, 1 - 1e-15))
        w = np.full(n, 1.0 / n)
        for label, f, exact in integrands(d, degree):
            sq[label] += ((float(w @ f(x)) - exact) / exact) ** 2
    return {
        "method": name,
        "d": d,
        "degree": degree,
        "points": n,
        "errors": {k: math.sqrt(v / REPLICATES) for k, v in sq.items()},
        "min_weight": 1.0 / n,
        "weight_l1": 1.0,
        "noise_gain": 1 / math.sqrt(n),
    }


def timed(build, *args, reset=None):
    """Return ``(result, seconds, peak bytes)`` of a construction.

    The time and the memory come from two separate cold runs (``reset`` clears
    the builder's cache before each), because ``tracemalloc`` slows pure-Python
    code several-fold.
    """
    if reset is not None:
        reset()
    t = time.perf_counter()
    out = build(*args)
    seconds = time.perf_counter() - t
    if reset is not None:
        reset()
    tracemalloc.start()
    build(*args)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return out, seconds, peak


def run(dimensions, degrees) -> list[dict]:
    """Run every case."""
    records = []
    for d in dimensions:
        for degree in degrees:
            n_pos = None
            if degree in (5, 7):
                rule, s, peak = timed(
                    positive_gaussian_rule,
                    d,
                    degree,
                    reset=positive_cubature._rule.cache_clear,
                )
                x, w = np.array(rule.points), np.array(rule.weights)
                records.append(describe("positive", x, w, d, degree, s, peak))
                n_pos = len(w)
            if degree == 5 and d <= 13:
                (x, w), s, peak = timed(stroud, d)
                records.append(describe("stroud", x, w, d, degree, s, peak))
            builder = {
                5: fifth_degree_rule,
                7: seventh_degree_rule,
                9: ninth_degree_rule,
            }[degree]
            if degree < 9 or d <= 6:
                rule, s, peak = timed(builder, d, reset=RESET.get(degree))
                records.append(
                    describe(
                        "symmetric",
                        np.array(rule.points),
                        np.array(rule.weights),
                        d,
                        degree,
                        s,
                        peak,
                    )
                )
            level = (degree - 1) // 2
            if not (d == 20 and degree == 9):
                (x, w), s, peak = timed(smolyak, d, level)
                if d <= 10:
                    lib = sparse_grid_rule([NormalPosterior(0.0, 1.0)] * d, level)
                    assert len(lib.nodes) == len(w), (d, level, len(lib.nodes), len(w))
                records.append(describe("smolyak", x, w, d, degree, s, peak))
            if n_pos is not None:
                records.append(sampled("monte_carlo", n_pos, d, degree))
                records.append(sampled("sobol", n_pos, d, degree))
            print(f"d={d} degree={degree} done", flush=True)
    return records


def main(argv: list[str]) -> int:
    """Parse arguments, run, print a summary and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmarks/results/positive_cubature.json",
    )
    args = parser.parse_args(argv)
    records = run((6,) if args.smoke else DIMENSIONS, (5, 7) if args.smoke else DEGREES)
    for r in records:
        errs = " ".join(f"{k}={v:.1e}" for k, v in r["errors"].items())
        print(
            f"{r['method']:>11} d={r['d']:>2} p={r['degree']} n={r['points']:>7} "
            f"minw={r['min_weight']:+.2e} l1={r['weight_l1']:.3g} "
            f"psd_fail={r.get('psd_failures', '-')} {errs}"
        )
    if not args.smoke:
        payload = {
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
            },
            "records": records,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
