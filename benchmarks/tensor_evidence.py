"""Prove the evidence and a posterior mean for a model with three parameters.

Usage (from the repository root)::

    python benchmarks/tensor_evidence.py             # some minutes

The model is a decay ``y(t) = a exp(-k t) + c`` with uniform priors. Twelve measurements
have independent normal errors of a known size. The likelihood is a product of twelve
factors, one per measurement, and becomes a train with a proved error
(``certify_response``). Its mean value over the prior is the evidence; the quotient of
two such mean values is a posterior mean. Both have an interval that is proved.

The reference is a Gauss rule with 60 points per parameter in NumPy. The experiment
belongs to ``docs/research/tensor-mathematics/RESEARCH_OPPORTUNITIES.md``, section 5. It
shows where the method ends as well: accurate measurements make the likelihood small in
most of the box, and an error that is uniform over the box is then too large.

Results go to ``benchmarks/results/tensor_evidence.json``. NumPy is needed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "tensor_evidence.json"
try:
    import uncertis  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.numerics import admath  # noqa: E402
from uncertis.numerics.linalg import use_backend  # noqa: E402
from uncertis.stats.distributions import Uniform  # noqa: E402
from uncertis.uq.propagation import certify_response  # noqa: E402

Numbers = dict[str, Any]

RANGES = [(0.5, 1.5), (0.3, 1.5), (-0.2, 0.2)]
TIMES = [0.25 * i for i in range(1, 13)]
CASES = ((0.4, 1e-6), (0.2, 1e-6), (0.1, 1e-6), (0.05, 1e-6))


def likelihood(noise: float) -> Callable[[Sequence[Any], Callable[[Any], Any]], Any]:
    """Return the likelihood for measurements with errors of a given size."""
    rng = random.Random(3)
    a, k, c = (low + 0.45 * (high - low) for low, high in RANGES)
    data = [a * math.exp(-t * k) + c + rng.gauss(0.0, noise) for t in TIMES]

    def value(x: Sequence[Any], exp: Callable[[Any], Any]) -> Any:
        """Return the product of the factors of all measurements."""
        product: Any = 1.0
        for t, y in zip(TIMES, data, strict=True):
            miss = (x[0] * exp(-t * x[1]) + x[2] - y) * (1.0 / noise)
            product = exp(-0.5 * miss**2) * product
        return product

    return value


def reference(function: Callable[..., Any]) -> tuple[float, float]:
    """Return evidence and posterior mean of the rate from a Gauss rule."""
    nodes, weights = np.polynomial.legendre.leggauss(60)
    axes = [low + (high - low) * (nodes + 1.0) / 2.0 for low, high in RANGES]
    x = np.meshgrid(*axes, indexing="ij")
    w = np.einsum("i,j,k->ijk", *(weights / 2.0,) * 3)
    table = w * function(x, np.exp)
    return float(table.sum()), float((table * x[1]).sum() / table.sum())


def one_case(noise: float, tolerance: float) -> Numbers:
    """Return the proved intervals for one size of the errors, or why there are none."""
    function = likelihood(noise)
    evidence, mean = reference(function)
    result: Numbers = {
        "noise": noise,
        "tolerance": tolerance,
        "evidence": evidence,
        "posterior_mean": mean,
    }
    laws = [Uniform(low, high) for low, high in RANGES]
    start = time.perf_counter()
    try:
        whole = certify_response(
            lambda x: function(x, admath.exp), laws, tolerance=tolerance
        )
        first = certify_response(
            lambda x: x[1] * function(x, admath.exp), laws, tolerance=tolerance
        )
    except ArithmeticError as reason:
        result["reason"] = str(reason)
        result["seconds"] = time.perf_counter() - start
        return result
    z, m = whole.mean(), first.mean()
    result["evidence_bounds"] = [z.lower, z.upper]
    result["seconds"] = time.perf_counter() - start
    result["largest_rank"] = max(whole.model.ranks)
    result["converged"] = whole.converged and first.converged
    if z.lower > 0.0 and m.lower > 0.0:
        result["posterior_mean_bounds"] = [m.lower / z.upper, m.upper / z.lower]
    inside = z.lower <= evidence <= z.upper
    result["reference_inside"] = bool(inside)
    return result


def main(argv: list[str]) -> int:
    """Run all cases and write the JSON file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, default=RESULTS)
    options = parser.parse_args(argv)
    rows = []
    with use_backend("numpy"):
        for noise, tolerance in CASES:
            rows.append(one_case(noise, tolerance))
            print(rows[-1], flush=True)
    result = {
        "schema": "uncertis-tensor-evidence/1",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "cores": os.cpu_count(),
            "threads": os.environ.get("OPENBLAS_NUM_THREADS", "not set"),
        },
        "cases": rows,
    }
    options.json.parent.mkdir(parents=True, exist_ok=True)
    options.json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
