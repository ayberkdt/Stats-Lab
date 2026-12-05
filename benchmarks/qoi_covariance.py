"""Posterior covariance of a few quantities of interest, larger run (ADR-0362).

Usage (from the repository root)::

    python benchmarks/qoi_covariance.py                      # n = 1000, 2000, 4000
    python benchmarks/qoi_covariance.py --sizes 1000 --sensors 40

Problem. A signal of length ``n`` has a Brownian-motion prior
(``x = P z``, ``P`` the running sum scaled by ``1/sqrt(n)``, so
``C0[i, j] = min(i, j)/n``). The data are ``m`` point readings of a Gaussian
blur of the signal (width 4 grid points, 19 taps, zero boundary) with
independent noise of standard deviation 0.02. ``q = 4`` quantities are
requested: the mean of 51 grid points around three locations and the mean of
the whole signal. Both operators are written out in this file; no ``n x n``
object is created by the routes under test.

Per size the script records, measured on this machine:

* the exact route (one CG solve per quantity): wall time, iterations, the true
  relative residuals, the operator applications and the peak of the Python
  allocations under ``tracemalloc`` next to the size of one ``n x n`` array of
  floats (``8 n^2`` bytes);
* a reference from the data-space formula ``C0 - C0 A' S^-1 A C0`` (``m``
  applications and an ``m x m`` solve in plain lists), and the largest
  difference from the CG result;
* the low-rank route at several ranks: smallest retained eigenvalue, the
  largest eigenpair residual, the excess of each low-rank variance over the
  exact one and the derived bound of that excess.

Nothing here is part of ``benchmarks/run.py``. Timings are of one run and
describe this machine only; floats are stored as numbers and no digest of
them is taken.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis import inverse  # noqa: E402
from uncertis.numerics import linalg  # noqa: E402

SCHEMA = "qoi_covariance/1"
NOISE_SD = 0.02
RANKS = (8, 16, 24, 40)


def build_problem(n: int, m: int) -> tuple[Any, Any, Any]:
    """Return ``(A, P, noise)`` of the blurred point readings problem."""
    kernel = [math.exp(-0.5 * (k / 4.0) ** 2) for k in range(-9, 10)]
    total = sum(kernel)
    kernel = [k / total for k in kernel]
    step = n // m
    indices = [step // 2 + step * j for j in range(m)]

    def forward(x: Any) -> list[float]:
        """Return the blurred values at the sample points."""
        return [
            math.fsum(kernel[k] * x[i - k + 9] for k in range(19) if 0 <= i - k + 9 < n)
            for i in indices
        ]

    def transpose(y: Any) -> list[float]:
        """Return ``A'y``."""
        out = [0.0] * n
        for i, value in zip(indices, y, strict=True):
            for k in range(19):
                j = i - k + 9
                if 0 <= j < n:
                    out[j] += kernel[k] * value
        return out

    scale = 1.0 / math.sqrt(n)

    def cumulative(v: Any) -> list[float]:
        """Return the scaled running sum."""
        running = 0.0
        out = []
        for x in v:
            running += x
            out.append(scale * running)
        return out

    def reverse_cumulative(v: Any) -> list[float]:
        """Return the transpose of the scaled running sum."""
        running = 0.0
        out = []
        for x in reversed(v):
            running += x
            out.append(scale * running)
        return out[::-1]

    a = linalg.CallbackOperator((m, n), forward, transpose)
    p = linalg.CallbackOperator((n, n), cumulative, reverse_cumulative)
    noise = linalg.DiagonalCovariance([NOISE_SD**2] * m)
    return a, p, noise


def quantities(n: int) -> list[list[float]]:
    """Return the four QoI rows."""
    rows = [
        [1.0 / 51 if abs(j - i) <= 25 else 0.0 for j in range(n)]
        for i in (n // 10, n // 2, 9 * n // 10)
    ]
    rows.append([1.0 / n] * n)
    return rows


def data_space_reference(
    a: Any, p: Any, g: list[list[float]], m: int
) -> list[list[float]]:
    """Return ``G (C0 - C0 A' S^-1 A C0) G'`` by the data-space formula."""

    def c0(v: Any) -> Any:
        """Return ``P P' v``."""
        return p.matvec(p.rmatvec(v))

    s = []
    for j in range(m):
        e = [0.0] * m
        e[j] = 1.0
        s.append(list(a.matvec(c0(a.rmatvec(e)))))
    for i in range(m):
        s[i][i] += NOISE_SD**2
    ac0g = [a.matvec(c0(row)) for row in g]
    prior = [
        [math.fsum(x * y for x, y in zip(gi, c0(gj), strict=True)) for gj in g]
        for gi in g
    ]
    solved = []
    for rhs in ac0g:
        aug = [list(s[i]) + [rhs[i]] for i in range(m)]
        for col in range(m):
            pivot = max(range(col, m), key=lambda r: abs(aug[r][col]))
            aug[col], aug[pivot] = aug[pivot], aug[col]
            for r in range(col + 1, m):
                f = aug[r][col] / aug[col][col]
                aug[r] = [x - f * y for x, y in zip(aug[r], aug[col], strict=True)]
        x = [0.0] * m
        for r in range(m - 1, -1, -1):
            x[r] = (aug[r][m] - sum(aug[r][c] * x[c] for c in range(r + 1, m))) / aug[
                r
            ][r]
        solved.append(x)
    q = len(g)
    return [
        [
            prior[i][j]
            - math.fsum(u * v for u, v in zip(ac0g[i], solved[j], strict=True))
            for j in range(q)
        ]
        for i in range(q)
    ]


def run_size(n: int, m: int) -> dict[str, Any]:
    """Return the record of one problem size."""
    a, p, noise = build_problem(n, m)
    g = quantities(n)
    started = time.perf_counter()
    exact = inverse.qoi_posterior_covariance(
        a, noise=noise, prior_factor=p, qoi=g, tolerance=1e-10
    )
    wall = time.perf_counter() - started
    tracemalloc.start()
    inverse.qoi_posterior_covariance(
        a, noise=noise, prior_factor=p, qoi=g, tolerance=1e-10
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    reference = data_space_reference(a, p, g, m)
    difference = max(
        abs(x - y)
        for rx, ry in zip(exact.latent_covariance, reference, strict=True)
        for x, y in zip(rx, ry, strict=True)
    )
    low_records = []
    for rank in RANKS:
        if rank > m:
            continue
        started = time.perf_counter()
        post = inverse.low_rank_posterior(
            a,
            (0.0,) * m,
            noise=noise,
            prior_factor=p,
            rank=rank,
            method="lanczos",
            oversampling=30,
        )
        low = inverse.qoi_low_rank_covariance(post, qoi=g)
        seconds = time.perf_counter() - started
        excess = [
            low.latent_covariance[i][i] - exact.latent_covariance[i][i]
            for i in range(4)
        ]
        low_records.append(
            {
                "rank": low.rank,
                "seconds": seconds,
                "eigensolver_counts": [post.counts.forward, post.counts.transpose],
                "smallest_retained_eigenvalue": low.smallest_retained_eigenvalue,
                "max_residual_norm": low.max_residual_norm,
                "variance_excess": excess,
                "variance_excess_bound": list(low.variance_error_bound),
                "bound_holds": all(
                    -1e-8 <= e <= b + 1e-8
                    for e, b in zip(excess, low.variance_error_bound, strict=True)
                ),
            }
        )
    return {
        "n": n,
        "sensors": m,
        "quantities": 4,
        "exact_wall_seconds": wall,
        "iterations": list(exact.iterations),
        "max_true_relative_residual": max(exact.relative_residuals),
        "precision_applications": exact.precision_applications,
        "forward_counts": [
            exact.forward_counts.forward,
            exact.forward_counts.transpose,
        ],
        "factor_counts": [exact.factor_counts.forward, exact.factor_counts.transpose],
        "tracemalloc_peak_bytes": peak,
        "one_dense_n_by_n_float_array_bytes": 8 * n * n,
        "latent_variances": [exact.latent_covariance[i][i] for i in range(4)],
        "prior_variances": [exact.prior_covariance[i][i] for i in range(4)],
        "max_difference_from_data_space_reference": difference,
        "low_rank": low_records,
    }


def main(argv: list[str]) -> int:
    """Run the benchmark and write the JSON record."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 2000, 4000])
    parser.add_argument("--sensors", type=int, default=40)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "qoi_covariance.json",
    )
    arguments = parser.parse_args(argv)
    record = {
        "schema": SCHEMA,
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "noise_standard_deviation": NOISE_SD,
        "records": [run_size(n, arguments.sensors) for n in arguments.sizes],
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
