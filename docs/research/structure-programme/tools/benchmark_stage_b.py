"""Measure the three comparisons of stage B and write them to a JSON file.

Usage::

    PYTHONPATH=src python docs/research/structure-programme/tools/benchmark_stage_b.py \
        [--output benchmark-stage-b.json] [--load "text describing the machine load"]

A. Propagation of displaced initial states: direct integration of every
   sample against one polynomial flow map and its evaluation per sample.
   Reported: construction time of the map, time per sample of both routes,
   the number of samples at which the map pays, and the largest difference
   between the two routes at several displacement radii.
B. Derivatives of a banded residual: dense forward-mode Jacobian, compressed
   sparse Jacobian, and the least-squares solve by the dense, the matrix-free
   and the sparse route. Reported: tangents, wall time, iterations and the
   agreement of the solutions. Both Jacobian routes evaluate the residual
   once: the dense one with as many tangents as unknowns, the compressed one
   with one tangent per color.
C. Gaussian process likelihood on a line: dense Cholesky, Kalman filter and
   semiseparable factorization. Reported: wall time, peak traced memory and
   the differences between the values.

Counts (sweeps, iterations, coefficients) are properties of the algorithms.
Wall times are properties of one machine at one moment: each is the smallest
of a few repetitions with ``time.perf_counter``, the interpreter is pure
Python, and the load of the machine has to be stated next to them. No
conclusion should be drawn from a time without the count next to it.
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
import tracemalloc
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

from uncertis.numerics import admath, integrate_fixed_step, jacobian
from uncertis.numerics.differential_algebra import flow_expansion
from uncertis.numerics.linalg import cholesky, cholesky_solve
from uncertis.numerics.optimize import (
    SparseJacobianProvider,
    derivative_product_callbacks,
    least_squares,
    operator_least_squares,
    sparse_least_squares,
)
from uncertis.uq.surrogates import (
    matern_kernel,
    semiseparable_gp_log_likelihood,
    state_space_gp_log_likelihood,
)


def best_time(task: Callable[[], object], repeats: int) -> float:
    """Return the smallest wall time of ``repeats`` runs of ``task``."""
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        task()
        best = min(best, time.perf_counter() - start)
    return best


def peak_memory(task: Callable[[], object]) -> int:
    """Return the peak of traced allocations of one run of ``task``, in bytes."""
    tracemalloc.start()
    try:
        task()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


# -- A: direct integration against a polynomial flow map ---------------------


def duffing(t: Any, y: Any) -> tuple[Any, Any]:
    """Return the right-hand side of a damped, forced Duffing oscillator."""
    return (
        y[1],
        -0.2 * y[1] - y[0] - 0.5 * y[0] * y[0] * y[0] + 0.3 * admath.cos(1.2 * t),
    )


def benchmark_a(repeats: int) -> dict[str, Any]:
    """Compare direct integration with one flow map evaluated per sample."""
    start, step, steps = [0.8, 0.1], 0.05, 80
    rng = random.Random(1)
    directions = []
    for _ in range(200):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        directions.append((math.cos(angle), math.sin(angle)))

    def direct(displacement: tuple[float, float]) -> tuple[float, ...]:
        """Integrate one displaced initial state."""
        state = [start[0] + displacement[0], start[1] + displacement[1]]
        return tuple(
            integrate_fixed_step(
                duffing, 0.0, state, step=step, steps=steps
            ).final_state
        )

    sample = [(0.05 * c, 0.05 * s) for c, s in directions]
    direct_time = best_time(lambda: [direct(d) for d in sample], repeats) / len(sample)
    rows = []
    for order in (1, 2, 3, 4, 6):
        build = best_time(
            lambda order=order: flow_expansion(
                duffing, start, order=order, step=step, steps=steps
            ),
            repeats,
        )
        expansion = flow_expansion(duffing, start, order=order, step=step, steps=steps)
        evaluate = best_time(
            lambda expansion=expansion: [expansion.propagate(d) for d in sample],
            repeats,
        ) / len(sample)
        errors = {}
        for radius in (0.01, 0.05, 0.2, 0.5):
            worst = 0.0
            for c, s in directions:
                d = (radius * c, radius * s)
                exact = direct(d)
                image = expansion.propagate(d)
                worst = max(
                    worst,
                    max(abs(image[i] - exact[i]) for i in range(len(exact))),
                )
            errors[str(radius)] = worst
        saving = direct_time - evaluate
        rows.append(
            {
                "order": order,
                "coefficients_per_component": expansion.coefficient_count,
                "rhs_evaluations": expansion.rhs_evaluations,
                "construction_seconds": build,
                "seconds_per_sample_map": evaluate,
                "samples_to_amortize": (
                    math.ceil(build / saving) if saving > 0 else None
                ),
                "largest_difference_by_radius": errors,
            }
        )
    return {
        "problem": "Duffing oscillator, 2 states, RK4, 80 steps of 0.05",
        "samples_timed": len(sample),
        "seconds_per_sample_direct": direct_time,
        "rhs_evaluations_per_direct_sample": 4 * steps,
        "by_order": rows,
        "note": (
            "the difference is between the map and the same integrator, so it "
            "is the truncation of the polynomial, not the error of the "
            "integrator"
        ),
    }


# -- B: dense, sparse and matrix-free derivatives ---------------------------


def make_residual(size: int) -> Callable[[Any], list[Any]]:
    """Return a banded nonlinear residual with ``size`` unknowns."""
    data = [math.sin(0.3 * i) for i in range(size)]

    def residual(x: Any) -> list[Any]:
        """Return a discrete nonlinear boundary-value residual."""
        out = []
        for i in range(size):
            left = x[i - 1] if i > 0 else 0.0
            right = x[i + 1] if i < size - 1 else 0.0
            out.append(3.0 * x[i] - left - right + 0.2 * admath.sin(x[i]) - data[i])
        return out

    return residual


def jacobian_row(size: int, repeats: int) -> dict[str, Any]:
    """Measure the dense and the compressed Jacobian for one size."""
    residual = make_residual(size)
    start = [0.1 * ((7 * i) % 5) for i in range(size)]
    dense_time = best_time(lambda: jacobian(residual, start), repeats)
    provider = SparseJacobianProvider(residual)
    first = time.perf_counter()
    record = provider.evaluate(start)
    first_time = time.perf_counter() - first
    colors = record.forward_directions + record.reverse_sweeps
    shifted = [value + 0.01 for value in start]

    def later() -> None:
        """Assemble at two alternating points with the pattern known."""
        provider.evaluate(shifted)
        provider.evaluate(start)

    sparse_time = best_time(later, repeats) / 2.0
    dense_rows = jacobian(residual, start)
    sparse_rows = provider.dense(start)
    difference = max(
        abs(a - b)
        for row_a, row_b in zip(dense_rows, sparse_rows, strict=True)
        for a, b in zip(row_a, row_b, strict=True)
    )
    return {
        "unknowns": size,
        "dense_tangents": size,
        "dense_seconds": dense_time,
        "sparse_tangents": colors,
        "sparse_seconds_pattern_known": sparse_time,
        "sparse_seconds_first_point_with_detection": first_time,
        "largest_entry_difference": difference,
        "stored_entries": record.matrix.nnz,
    }


def least_squares_row(size: int, repeats: int) -> dict[str, Any]:
    """Measure the three least-squares routes for one size."""
    residual = make_residual(size)
    start = [0.1 * ((7 * i) % 5) for i in range(size)]
    sparse_run = sparse_least_squares(residual, start)
    sparse_solve = best_time(lambda: sparse_least_squares(residual, start), repeats)
    callbacks = derivative_product_callbacks(residual)
    free_run = operator_least_squares(*callbacks, start)
    free_solve = best_time(lambda: operator_least_squares(*callbacks, start), repeats)
    calls = [0]

    def dense_jacobian(x: Any) -> Any:
        """Return the dense forward-mode Jacobian and count the call."""
        calls[0] += 1
        return jacobian(residual, list(x))

    def plain(x: Any) -> list[float]:
        """Return the residual as floats."""
        return [float(v) for v in residual(x)]

    dense_run = least_squares(plain, start, jacobian=dense_jacobian)
    dense_calls = calls[0]
    dense_solve = best_time(
        lambda: least_squares(plain, start, jacobian=dense_jacobian), repeats
    )
    return {
        "unknowns": size,
        "sparse": {
            "converged": sparse_run.converged,
            "iterations": sparse_run.solver.iterations,
            "jacobians": sparse_run.jacobian_evaluations,
            "derivative_sweeps": sparse_run.derivative_sweeps,
            "products_with_the_stored_matrix": sparse_run.products,
            "seconds": sparse_solve,
        },
        "matrix_free": {
            "converged": free_run.converged,
            "iterations": free_run.iterations,
            "derivative_sweeps": free_run.jvp_products + free_run.vjp_products,
            "seconds": free_solve,
        },
        "dense": {
            "converged": dense_run.converged,
            "iterations": dense_run.iterations,
            "jacobians": dense_calls,
            "tangents": dense_calls * size,
            "seconds": dense_solve,
        },
        "largest_solution_difference_sparse_matrix_free": max(
            abs(a - b) for a, b in zip(sparse_run.x, free_run.x, strict=True)
        ),
        "largest_solution_difference_sparse_dense": max(
            abs(a - b) for a, b in zip(sparse_run.x, dense_run.x, strict=True)
        ),
    }


def benchmark_b(repeats: int) -> dict[str, Any]:
    """Compare the cost of derivatives and of the least-squares routes."""
    return {
        "problem": "tridiagonal nonlinear residual, square, unique solution",
        "jacobian_by_size": [
            jacobian_row(size, repeats) for size in (30, 60, 120, 240, 480, 960)
        ],
        "least_squares_by_size": [
            least_squares_row(size, repeats) for size in (30, 60, 120)
        ],
        "note": (
            "both Jacobian routes evaluate the residual once: the dense forward "
            "mode with as many tangents as there are unknowns, the compressed "
            "route with one tangent per color. The three least-squares solvers "
            "differ in how the step is solved; iteration counts are reported, "
            "not equated"
        ),
    }


# -- C: Gaussian process likelihood on a line -------------------------------


def dense_log_likelihood(
    times: list[float], values: list[float], parameters: list[float], noise: float
) -> float:
    """Return the Gaussian log density by a dense Cholesky factorization."""
    kernel = matern_kernel(Fraction(3, 2))
    size = len(times)
    matrix = tuple(
        tuple(
            float(kernel.covariance(parameters, times[i] - times[j]))
            + (noise if i == j else 0.0)
            for j in range(size)
        )
        for i in range(size)
    )
    factor = cholesky(matrix)
    solution = cholesky_solve(factor, tuple(values))
    quadratic = math.fsum(v * s for v, s in zip(values, solution, strict=True))
    log_determinant = 2.0 * math.fsum(math.log(factor[i][i]) for i in range(size))
    return -0.5 * (quadratic + log_determinant + size * math.log(2.0 * math.pi))


def process_row(
    size: int, repeats: int, dense_sizes: tuple[int, ...]
) -> dict[str, Any]:
    """Measure the three likelihood routes for one number of observations."""
    kernel = matern_kernel(Fraction(3, 2))
    parameters, noise = [1.3, 0.7], 0.05
    rng = random.Random(size)
    times = sorted(rng.uniform(0.0, 0.05 * size) for _ in range(size))
    values = [math.sin(t) + rng.gauss(0.0, 0.3) for t in times]

    def filter_route() -> float:
        """Evaluate the likelihood by the Kalman filter."""
        return state_space_gp_log_likelihood(kernel, times, values, parameters, noise)

    def matrix_route() -> float:
        """Evaluate the likelihood by the semiseparable factorization."""
        return semiseparable_gp_log_likelihood(kernel, times, values, parameters, noise)

    row: dict[str, Any] = {
        "observations": size,
        "filter": {
            "value": filter_route(),
            "seconds": best_time(filter_route, repeats),
            "peak_bytes": peak_memory(filter_route),
        },
        "semiseparable": {
            "value": matrix_route(),
            "seconds": best_time(matrix_route, repeats),
            "peak_bytes": peak_memory(matrix_route),
        },
    }
    row["difference_filter_semiseparable"] = abs(
        row["filter"]["value"] - row["semiseparable"]["value"]
    )
    if size in dense_sizes:

        def dense_route() -> float:
            """Evaluate the likelihood by a dense factorization."""
            return dense_log_likelihood(times, values, parameters, noise)

        value = dense_route()
        row["dense"] = {
            "value": value,
            "seconds": best_time(dense_route, 1),
            "peak_bytes": peak_memory(dense_route),
        }
        row["difference_filter_dense"] = abs(row["filter"]["value"] - value)
        row["difference_semiseparable_dense"] = abs(
            row["semiseparable"]["value"] - value
        )
    else:
        row["dense"] = "NOT_RUN: cubic cost in pure Python"
    return row


def benchmark_c(repeats: int, dense_sizes: tuple[int, ...]) -> dict[str, Any]:
    """Compare the dense, the filter and the semiseparable likelihood."""
    rows = [
        process_row(size, repeats, dense_sizes) for size in (100, 200, 400, 1000, 4000)
    ]
    return {
        "problem": "Matern 3/2, irregular times, noise variance 0.05",
        "state_dimension": 2,
        "by_size": rows,
        "note": (
            "peak_bytes is the peak of Python allocations traced by tracemalloc "
            "during one evaluation, measured in a separate run from the timing"
        ),
    }


def main() -> int:
    """Run the three comparisons and write the JSON record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="benchmark-stage-b.json")
    parser.add_argument("--load", default="not stated")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--dense-sizes", type=int, nargs="*", default=[100, 200, 400])
    arguments = parser.parse_args()
    record = {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "machine_load": arguments.load,
        "timer": "time.perf_counter, smallest of the repetitions",
        "repeats": arguments.repeats,
        "A_flow_map": benchmark_a(arguments.repeats),
        "B_sparse_derivatives": benchmark_b(arguments.repeats),
        "C_gaussian_process": benchmark_c(
            arguments.repeats, tuple(arguments.dense_sizes)
        ),
    }
    Path(arguments.output).write_text(json.dumps(record, indent=2) + "\n", "utf-8")
    print(f"wrote {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
