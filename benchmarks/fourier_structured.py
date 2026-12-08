"""Benchmark P-FOURIER-B: transforms, convolutions and structured operators.

Usage (from the repository root)::

    python benchmarks/fourier_structured.py            # every group
    python benchmarks/fourier_structured.py --smoke    # small sizes, 3 repeats
    python benchmarks/fourier_structured.py --groups convolution pcg

What is measured, for the pure-Python backend unless a row says otherwise:

* ``transform``: one forward transform by the planned kernel and by the
  defining sum, with the round-trip error of each;
* ``convolution``: the direct sum against one transform and against the two
  block methods, for equal lengths and for a long record with a short
  kernel; the route that ``"auto"`` plans; the largest difference between
  the routes relative to the product of the Euclidean norms;
* ``autocorrelation``: every lag and the first fifty lags, by both routes;
* ``toeplitz_product``: the product of a symmetric Toeplitz operator by the
  direct sum and by the stored transform, the one-off cost of building the
  operator, and the peak memory of the operator against the dense matrix;
* ``pcg``: conjugate gradients on three symmetric positive definite Toeplitz
  systems, plain and with Strang's and T. Chan's circulant preconditioners:
  iterations, operator products, transforms, construction time, wall time,
  the true residual, and the Levinson recursion as the direct alternative;
* ``circulant_likelihood``: a Gaussian log-density with a circulant
  covariance against the dense Cholesky factor;
* ``end_to_end``: three consumers at lengths that are not powers of two, by
  the present route and by the previous one, which is reproduced by forcing
  the defining sum.

Every timing is the median of ``--repeats`` measured runs (at least 7; 3 for
a call slower than two seconds) after one warm-up run, each run long enough
to exceed ``--min-run`` seconds; the quartiles and the minimum are kept next
to it. The interpreter is single-threaded and no thread pool is used. The
load of the machine is not controlled: a fixed busy loop is timed before,
between and after the groups, and its spread is stored as a measure of the
noise of the timings.

Application benchmarks that need work of a later stage are listed under
``not_run`` with the reason; nothing is reported for them.

Raw results and the environment go to JSON (default
``benchmarks/results/fourier_structured.json``). Nothing here is part of
``benchmarks/run.py``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.measurement.dynamics.deconvolution_regularized import (  # noqa: E402
    wiener_deconvolution,
)
from uncertis.measurement.inference.structured_covariance import (  # noqa: E402
    SymmetricToeplitz,
)
from uncertis.measurement.signal import signal as signal_module  # noqa: E402
from uncertis.numerics.linalg import (  # noqa: E402
    CountingOperator,
    DenseCovariance,
    conjugate_gradient,
)
from uncertis.numerics.transforms import (  # noqa: E402
    CirculantCovariance,
    ToeplitzOperator,
    autocorrelation,
    chan_circulant,
    convolve,
    correlation_method,
    fft,
    ifft,
    plan_convolution,
    plan_fft,
    strang_circulant,
)

SCHEMA = "fourier_structured/1"
MIN_REPEATS = 7
SLOW_CALL = 2.0
GROUPS = (
    "transform",
    "convolution",
    "autocorrelation",
    "toeplitz_product",
    "pcg",
    "circulant_likelihood",
    "end_to_end",
)

NOT_RUN = (
    {
        "benchmark": "effective sample size of long chains by transforms",
        "status": "NOT_RUN",
        "reason": "the chain diagnostics do not call the transform package "
        "yet; that integration belongs to a later stage",
    },
    {
        "benchmark": "Whittle likelihood and spectral estimators end to end",
        "status": "NOT_RUN",
        "reason": "no Whittle likelihood exists in the library; later stage",
    },
    {
        "benchmark": "stationary random fields by circulant embedding",
        "status": "NOT_RUN",
        "reason": "needs multidimensional transforms and the embedding of a "
        "Toeplitz covariance; later stage",
    },
    {
        "benchmark": "multidimensional and nonuniform transforms",
        "status": "NOT_RUN",
        "reason": "not implemented",
    },
    {
        "benchmark": "comparison with FFTW, SciPy or a GPU backend",
        "status": "NOT_RUN",
        "reason": "none of them is a dependency or installed for this run; "
        "NumPy is compared where it is installed",
    },
)


def parse_arguments(argv: list[str]) -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--groups", nargs="+", default=list(GROUPS), choices=GROUPS)
    parser.add_argument("--repeats", type=int, default=MIN_REPEATS)
    parser.add_argument("--min-run", type=float, default=0.02)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument(
        "--json", default=str(ROOT / "benchmarks/results/fourier_structured.json")
    )
    return parser.parse_args(argv)


def reals(n: int, seed: int) -> list[float]:
    """Return ``n`` reals in ``(-1, 1)`` from a seeded generator."""
    rng = random.Random(seed)
    return [rng.uniform(-1.0, 1.0) for _ in range(n)]


def norm(values: Any) -> float:
    """Return the Euclidean norm."""
    return math.sqrt(math.fsum(abs(value) ** 2 for value in values))


def busy_loop() -> float:
    """Return the time of a fixed interpreter loop, a probe of the load."""
    start = time.perf_counter()
    total = 0.0
    for k in range(400000):
        total += k * 0.5
    return time.perf_counter() - start


def cpu_load() -> float | None:
    """Return the processor load in percent, where the system reports it."""
    if platform.system() != "Windows":
        try:
            return 100.0 * os.getloadavg()[0] / (os.cpu_count() or 1)
        except (AttributeError, OSError):
            return None
    command = (
        "(Get-CimInstance Win32_Processor | "
        "Measure-Object -Property LoadPercentage -Average).Average"
    )
    try:
        done = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return float(done.stdout.strip().replace(",", "."))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def environment() -> dict[str, Any]:
    """Return what a reader needs to place the timings."""
    has_numpy = importlib.util.find_spec("numpy") is not None
    version = None
    if has_numpy:
        import numpy

        version = numpy.__version__
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "threads": 1,
        "threads_note": "pure Python, one interpreter thread, no thread pool",
        "numpy": version,
        "timer": "time.perf_counter",
        "backend": "python",
    }


def measure(task: Callable[[], object], repeats: int, min_run: float) -> dict[str, Any]:
    """Return robust statistics of the time of one call of ``task``.

    One warm-up call fixes the number of calls per run so that a run lasts
    at least ``min_run`` seconds; a call slower than ``SLOW_CALL`` seconds
    is measured three times.
    """
    start = time.perf_counter()
    task()
    first = time.perf_counter() - start
    number = max(1, math.ceil(min_run / max(first, 1e-9)))
    runs = 3 if first > SLOW_CALL else max(repeats, 3)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        for _ in range(number):
            task()
        times.append((time.perf_counter() - start) / number)
    times.sort()
    quartiles = statistics.quantiles(times, n=4) if len(times) >= 4 else None
    return {
        "median_s": statistics.median(times),
        "min_s": times[0],
        "q1_s": quartiles[0] if quartiles else times[0],
        "q3_s": quartiles[2] if quartiles else times[-1],
        "warmup_s": first,
        "runs": runs,
        "calls_per_run": number,
    }


def slope(sizes: list[int], times: list[float]) -> float | None:
    """Return the least-squares slope of ``log time`` on ``log size``."""
    if len(sizes) < 3:
        return None
    xs = [math.log(size) for size in sizes]
    ys = [math.log(value) for value in times]
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    top = math.fsum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    bottom = math.fsum((x - mean_x) ** 2 for x in xs)
    return top / bottom


def crossover(rows: list[dict[str, Any]], slow: str, fast: str) -> int | None:
    """Return the first size from which ``fast`` stays quicker than ``slow``."""
    found = None
    for row in rows:
        if slow not in row or fast not in row:
            continue
        if row[fast]["median_s"] < row[slow]["median_s"]:
            found = row["n"] if found is None else found
        else:
            found = None
    return found


def group_transform(options: argparse.Namespace) -> dict[str, Any]:
    """Time one transform by the planned kernel and by the defining sum."""
    sizes = [64, 100, 256] if options.smoke else [256, 997, 1000, 1024, 4096, 5000]
    rows = []
    for n in sizes:
        x = [complex(a, b) for a, b in zip(reals(n, n), reals(n, n + 1), strict=True)]
        row: dict[str, Any] = {"n": n, "planned_method": plan_fft(n).method}
        row["auto"] = measure(lambda x=x: fft(x), options.repeats, options.min_run)
        back = ifft(fft(x))
        row["auto_round_trip_error"] = max(
            abs(a - b) for a, b in zip(back, x, strict=True)
        )
        if n <= 1024:
            row["direct"] = measure(
                lambda x=x: fft(x, method="direct"), options.repeats, options.min_run
            )
            back = ifft(fft(x, method="direct"), method="direct")
            row["direct_round_trip_error"] = max(
                abs(a - b) for a, b in zip(back, x, strict=True)
            )
            row["speedup"] = row["direct"]["median_s"] / row["auto"]["median_s"]
        rows.append(row)
    return {"rows": rows}


def group_convolution(options: argparse.Namespace) -> dict[str, Any]:
    """Time the routes of a convolution and find where they cross."""
    equal = [8, 16, 32, 64] if options.smoke else [16, 32, 48, 64, 96, 128, 256, 1024]
    equal_rows = []
    for n in equal:
        a, b = reals(n, n), reals(n, n + 1)
        row: dict[str, Any] = {"n": n, "auto_plan": plan_convolution(n, n).method}
        results = {}
        for method in ("direct", "fft"):
            row[method] = measure(
                lambda a=a, b=b, method=method: convolve(a, b, method=method),
                options.repeats,
                options.min_run,
            )
            results[method] = convolve(a, b, method=method)
        gap = max(abs(p - q) for p, q in zip(*results.values(), strict=True))
        row["route_difference_over_norms"] = gap / (norm(a) * norm(b))
        row["model_work"] = {
            method: plan_convolution(n, n, method=method).work
            for method in ("direct", "fft")
        }
        equal_rows.append(row)
    long = 2000 if options.smoke else 20000
    kernels = [4, 16] if options.smoke else [4, 8, 16, 32, 64, 256]
    long_rows = []
    a = reals(long, 1)
    for n in kernels:
        b = reals(n, n)
        plan = plan_convolution(long, n)
        row = {
            "n": n,
            "long": long,
            "auto_plan": plan.method,
            "auto_transform_length": plan.transform_length,
            "auto_block": plan.block,
        }
        results = {}
        for method in ("direct", "fft", "overlap_add", "overlap_save"):
            row[method] = measure(
                lambda b=b, method=method: convolve(a, b, method=method),
                options.repeats,
                options.min_run,
            )
            results[method] = convolve(a, b, method=method)
        gap = max(
            abs(p - q)
            for other in ("fft", "overlap_add", "overlap_save")
            for p, q in zip(results["direct"], results[other], strict=True)
        )
        row["route_difference_over_norms"] = gap / (norm(a) * norm(b))
        long_rows.append(row)
    return {
        "equal_lengths": equal_rows,
        "equal_lengths_crossover_measured": crossover(equal_rows, "direct", "fft"),
        "equal_lengths_crossover_planned": next(
            (row["n"] for row in equal_rows if row["auto_plan"] != "direct"), None
        ),
        "long_with_kernel": long_rows,
        "long_with_kernel_crossover_measured": crossover(
            long_rows, "direct", "overlap_add"
        ),
        "long_with_kernel_crossover_planned": next(
            (row["n"] for row in long_rows if row["auto_plan"] != "direct"), None
        ),
    }


def group_autocorrelation(options: argparse.Namespace) -> dict[str, Any]:
    """Time an autocorrelation at every lag and at the first fifty lags."""
    sizes = [128, 256] if options.smoke else [256, 1000, 4096, 16384]
    rows = []
    for n in sizes:
        x = reals(n, n)
        row: dict[str, Any] = {
            "n": n,
            "planned_all_lags": correlation_method(n),
            "planned_50_lags": correlation_method(n, max_lag=50),
        }
        row["fft_all_lags"] = measure(
            lambda x=x: autocorrelation(x, method="fft"),
            options.repeats,
            options.min_run,
        )
        row["fft_50_lags"] = measure(
            lambda x=x: autocorrelation(x, max_lag=50, method="fft"),
            options.repeats,
            options.min_run,
        )
        row["direct_50_lags"] = measure(
            lambda x=x: autocorrelation(x, max_lag=50, method="direct"),
            options.repeats,
            options.min_run,
        )
        if n <= 4096:
            row["direct_all_lags"] = measure(
                lambda x=x: autocorrelation(x, method="direct"),
                options.repeats,
                options.min_run,
            )
            fast = autocorrelation(x, method="fft")
            slow = autocorrelation(x, method="direct")
            gap = max(abs(p - q) for p, q in zip(fast, slow, strict=True))
            row["route_difference_over_energy"] = gap / slow[0]
        rows.append(row)
    return {"rows": rows}


def peak_memory(task: Callable[[], object]) -> int:
    """Return the peak of traced allocations during one call, in bytes."""
    tracemalloc.start()
    try:
        kept = task()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    del kept
    return peak


def group_toeplitz_product(options: argparse.Namespace) -> dict[str, Any]:
    """Time a Toeplitz product by both routes and trace its memory."""
    sizes = [16, 32, 64, 128] if options.smoke else [16, 32, 64, 128, 256, 1024, 4096]
    rows = []
    for n in sizes:
        t = [0.9**j for j in range(n)]
        x = reals(n, n)
        row: dict[str, Any] = {"n": n, "auto_method": ToeplitzOperator(t).method}
        products = {}
        for method in ("direct", "fft"):
            operator = ToeplitzOperator(t, method=method)
            row[method] = measure(
                lambda operator=operator, x=x: operator.matvec(x),
                options.repeats,
                options.min_run,
            )
            row[method + "_build"] = measure(
                lambda method=method, t=t: ToeplitzOperator(t, method=method),
                options.repeats,
                options.min_run,
            )
            products[method] = operator.matvec(x)
            if method == "fft":
                row["transform_length"] = operator.transform_length
        gap = max(abs(p - q) for p, q in zip(*products.values(), strict=True))
        row["route_difference_over_norms"] = gap / (norm(t) * norm(x))
        if n <= 1024:
            row["operator_peak_bytes"] = peak_memory(
                lambda t=t, x=x: ToeplitzOperator(t, method="fft").matvec(x)
            )
            row["dense_peak_bytes"] = peak_memory(
                lambda t=t: SymmetricToeplitz(t).to_dense()
            )
        rows.append(row)
    large = [row for row in rows if row["n"] >= 128]
    return {
        "rows": rows,
        "crossover_measured": crossover(rows, "direct", "fft"),
        "crossover_planned": next(
            (row["n"] for row in rows if row["auto_method"] == "fft"), None
        ),
        "exponent_direct": slope(
            [row["n"] for row in large], [row["direct"]["median_s"] for row in large]
        ),
        "exponent_fft": slope(
            [row["n"] for row in large], [row["fft"]["median_s"] for row in large]
        ),
    }


def toeplitz_column(kind: str, n: int) -> list[float]:
    """Return the first column of a symmetric positive definite matrix."""
    if kind == "power":
        return [2.0] + [(1.0 + j) ** -1.5 for j in range(1, n)]
    if kind == "geometric":
        return [0.9**j for j in range(n)]
    return [math.exp(-((j / 4.0) ** 2)) + (0.05 if j == 0 else 0.0) for j in range(n)]


def group_pcg(options: argparse.Namespace) -> dict[str, Any]:
    """Run conjugate gradients with and without circulant preconditioners."""
    sizes = [64, 256] if options.smoke else [256, 1024, 4096]
    rows = []
    for kind in ("power", "geometric", "gaussian"):
        for n in sizes:
            column = toeplitz_column(kind, n)
            rhs = reals(n, n)
            plain = ToeplitzOperator(column)
            reference = None
            row: dict[str, Any] = {"kind": kind, "n": n, "product": plain.method}
            if n <= 1024:
                start = time.perf_counter()
                reference = SymmetricToeplitz(column).solve(rhs)
                row["levinson_s"] = time.perf_counter() - start
            for name, build in (
                ("none", None),
                ("strang", strang_circulant),
                ("chan", chan_circulant),
            ):
                start = time.perf_counter()
                inverse = None if build is None else build(plain).inverse()
                construction = time.perf_counter() - start
                operator = CountingOperator(plain)
                counted = None if inverse is None else CountingOperator(inverse)
                start = time.perf_counter()
                result = conjugate_gradient(
                    operator,
                    rhs,
                    tolerance=1e-10,
                    preconditioner=counted,
                    verify_residual=True,
                    max_iterations=4 * n,
                )
                seconds = time.perf_counter() - start
                applications = 0 if counted is None else counted.counts.forward
                per_product = 2 if plain.method == "fft" else 0
                entry = {
                    "converged": result.converged,
                    "iterations": result.iterations,
                    "operator_products": operator.counts.forward,
                    "preconditioner_applications": applications,
                    "transforms": per_product * operator.counts.forward
                    + 2 * applications,
                    "construction_s": construction,
                    "solve_s": seconds,
                    "true_relative_residual": result.true_residual_norm / norm(rhs),
                    "residual_history": [
                        float(value) for value in result.residual_history
                    ],
                }
                if reference is not None:
                    gap = max(
                        abs(p - q)
                        for p, q in zip(result.solution, reference, strict=True)
                    )
                    entry["difference_from_levinson"] = gap / max(
                        abs(value) for value in reference
                    )
                row[name] = entry
            rows.append(row)
    return {"rows": rows, "tolerance": 1e-10}


def log_density(covariance: Any, residual: list[float]) -> float:
    """Return the Gaussian log-density of a residual."""
    n = len(residual)
    return -0.5 * (
        covariance.quadratic_form(residual)
        + covariance.log_det()
        + n * math.log(2.0 * math.pi)
    )


def group_circulant_likelihood(options: argparse.Namespace) -> dict[str, Any]:
    """Time a Gaussian log-density by the circulant and the dense factor."""
    sizes = [16, 64] if options.smoke else [64, 256, 1024, 4096]
    rows = []
    for n in sizes:
        ratio = 0.7
        column = [(ratio**j + ratio ** (n - j)) / (1.0 - ratio**n) for j in range(n)]
        residual = reals(n, n)
        row: dict[str, Any] = {"n": n}
        row["circulant_build"] = measure(
            lambda column=column: CirculantCovariance(column),
            options.repeats,
            options.min_run,
        )
        fast = CirculantCovariance(column)
        row["circulant_log_density"] = measure(
            lambda fast=fast, residual=residual: log_density(fast, residual),
            options.repeats,
            options.min_run,
        )
        if n <= 256:
            dense = [[column[(i - j) % n] for j in range(n)] for i in range(n)]
            row["dense_build"] = measure(
                lambda dense=dense: DenseCovariance(dense),
                options.repeats,
                options.min_run,
            )
            slow = DenseCovariance(dense)
            row["dense_log_density"] = measure(
                lambda slow=slow, residual=residual: log_density(slow, residual),
                options.repeats,
                options.min_run,
            )
            row["log_density_difference"] = abs(
                log_density(fast, residual) - log_density(slow, residual)
            )
        rows.append(row)
    return {"rows": rows}


def previous_selector(n: int, method: str) -> str:
    """Return what the ``"auto"`` selector meant before: the defining sum."""
    if method not in ("auto", "direct", "fft"):
        raise ValueError("method must be 'auto', 'direct' or 'fft'")
    power = n & (n - 1) == 0
    if method == "fft" and not power:
        raise ValueError("the radix-2 FFT needs a power-of-two length")
    return "radix2" if method == "fft" or (method == "auto" and power) else "direct"


def group_end_to_end(options: argparse.Namespace) -> dict[str, Any]:
    """Time three consumers by the present and by the previous route."""
    n = 250 if options.smoke else 1000
    x = [math.sin(0.37 * k) + 0.3 * value for k, value in enumerate(reals(n, 3))]
    response = [math.exp(-0.2 * k) for k in range(n)]
    order = 500 if options.smoke else 2000
    column = [0.9**j for j in range(order)]
    vector = reals(order, 5)
    covariance = SymmetricToeplitz(column)
    covariance.apply(vector)
    previous = ToeplitzOperator(column, method="direct")
    tasks: dict[str, Callable[[], object]] = {
        "welch_psd": lambda: signal_module.welch_psd(x, 100.0),
        "wiener_deconvolution": lambda: wiener_deconvolution(response, x, 1.0, 0.01),
    }
    rows = []
    present = signal_module._transform_method
    for name, task in tasks.items():
        row: dict[str, Any] = {"consumer": name, "n": n}
        row["present"] = measure(task, options.repeats, options.min_run)
        signal_module._transform_method = previous_selector
        try:
            row["previous"] = measure(task, options.repeats, options.min_run)
        finally:
            signal_module._transform_method = present
        row["speedup"] = row["previous"]["median_s"] / row["present"]["median_s"]
        rows.append(row)
    row = {"consumer": "SymmetricToeplitz.apply", "n": order}
    row["present"] = measure(
        lambda: covariance.apply(vector), options.repeats, options.min_run
    )
    row["previous"] = measure(
        lambda: previous.matvec(vector), options.repeats, options.min_run
    )
    row["speedup"] = row["previous"]["median_s"] / row["present"]["median_s"]
    rows.append(row)
    return {
        "rows": rows,
        "previous_route": "the defining sum, forced through the selector of "
        "measurement.signal and through ToeplitzOperator(method='direct')",
    }


RUNNERS: dict[str, Callable[[argparse.Namespace], dict[str, Any]]] = {
    "transform": group_transform,
    "convolution": group_convolution,
    "autocorrelation": group_autocorrelation,
    "toeplitz_product": group_toeplitz_product,
    "pcg": group_pcg,
    "circulant_likelihood": group_circulant_likelihood,
    "end_to_end": group_end_to_end,
}


def main(argv: list[str]) -> int:
    """Run the selected groups and write the JSON file."""
    options = parse_arguments(argv)
    if options.repeats < MIN_REPEATS and not options.smoke:
        raise SystemExit(f"--repeats must be at least {MIN_REPEATS}")
    if options.smoke:
        options.repeats = 3
    random.seed(options.seed)
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "smoke": options.smoke,
        "environment": environment(),
        "load": {"cpu_percent": [cpu_load()], "busy_loop_s": [busy_loop()]},
        "groups": {},
        "not_run": list(NOT_RUN),
    }
    started = time.perf_counter()
    for name in options.groups:
        print(f"[{name}]", flush=True)
        begin = time.perf_counter()
        result["groups"][name] = RUNNERS[name](options)
        result["groups"][name]["seconds"] = time.perf_counter() - begin
        result["load"]["busy_loop_s"].append(busy_loop())
        result["load"]["cpu_percent"].append(cpu_load())
    probes = result["load"]["busy_loop_s"]
    result["load"]["busy_loop_spread"] = max(probes) / min(probes)
    result["seconds"] = time.perf_counter() - started
    path = Path(options.json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path} in {result['seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
