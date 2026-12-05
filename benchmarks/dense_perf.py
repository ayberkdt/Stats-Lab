"""Fixed-accuracy benchmark P-DENSE for the dense backends (ADR-0348).

Usage (from the repository root)::

    python benchmarks/dense_perf.py                  # sizes 32, 128, 512, 2048
    python benchmarks/dense_perf.py --threads 1      # pin BLAS threads
    python benchmarks/dense_perf.py --sizes 32 128 --smoke

For every case (``n``, number of right-hand sides ``k``, backend) the script
times, after one warm-up call and ``--repeats`` (at least 7) measured calls in
randomly shuffled order,

* ``factor``: ``backend.factorize(A)`` through the public tuple API (input
  validation, conversion, the kernel and the tuple view of the factor);
* ``solve_loop``: ``k`` calls of ``factor.solve`` on a prepared factor;
* ``solve_many``: one call of ``factor.solve_many`` on the same factor.

The end-to-end figures ``e2e_loop`` and ``e2e_many`` are the paired sums
``factor + solve_*`` of the measured repeats, not separate measurements. For
the NumPy backend the factorization is also split into conversion
(``numpy.asarray`` of the tuple matrix), the LAPACK kernel and the remainder.

Accuracy is recorded next to every time: the system ``A x = b`` is
manufactured from a known ``x`` so that ``b = A x`` is exact in binary64
(entries of ``A`` are multiples of ``2^-12`` and of ``x`` multiples of
``2^-8``, so every product and partial sum is a multiple of ``2^-20`` below
``2^23``), the reference error is ``||x_hat - x||_inf / ||x||_inf``, and the
residual is the normwise backward error of
:func:`uncertis.numerics.linalg.scaled_residual` (infinity norm) on up to three columns.

Raw timings and the environment go to JSON (default
``benchmarks/results/dense_perf.json``). The pure-Python backend is not run
above ``--python-max-n`` (default 512). Nothing here is part of
``benchmarks/run.py``.
"""

from __future__ import annotations

import argparse
import hashlib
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
from array import array
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "dense_perf/1"
MIN_REPEATS = 7
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def parse_arguments(argv: list[str]) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 128, 512, 2048])
    parser.add_argument("--rhs", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--repeats", type=int, default=MIN_REPEATS)
    parser.add_argument("--backends", nargs="+", default=["python", "numpy"])
    parser.add_argument("--python-max-n", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="set the BLAS/OpenMP thread variables before NumPy is imported",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="allow fewer than 7 repeats (the output is marked as smoke only)",
    )
    parser.add_argument(
        "--json", default=str(ROOT / "benchmarks/results/dense_perf.json")
    )
    return parser.parse_args(argv)


def percentile(sorted_values: list[float], fraction: float) -> float:
    """Linear-interpolation percentile of an ascending list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    weight = position - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def describe(times: list[float]) -> dict[str, Any]:
    """Raw repeats with median and the 10th and 90th percentiles."""
    ordered = sorted(times)
    return {
        "times_s": times,
        "median_s": statistics.median(ordered),
        "p10_s": percentile(ordered, 0.10),
        "p90_s": percentile(ordered, 0.90),
    }


def bootstrap_ratio(
    numerator: list[float], denominator: list[float], seed: int, draws: int = 2000
) -> dict[str, float]:
    """Ratio of medians with a 95% percentile bootstrap interval."""
    rng = random.Random(seed)
    ratios = []
    for _ in range(draws):
        top = statistics.median(rng.choices(numerator, k=len(numerator)))
        bottom = statistics.median(rng.choices(denominator, k=len(denominator)))
        ratios.append(top / bottom)
    ratios.sort()
    return {
        "ratio": statistics.median(numerator) / statistics.median(denominator),
        "low": percentile(ratios, 0.025),
        "high": percentile(ratios, 0.975),
    }


def build_system(
    size: int, columns: int, seed: int, has_numpy: bool
) -> tuple[Any, list[tuple[float, ...]], list[tuple[float, ...]], str]:
    """Return ``A``, the exact right-hand sides, the true solutions and a digest.

    ``A`` is symmetric, strictly diagonally dominant (hence positive
    definite), with off-diagonal entries ``j / 4096`` for integers
    ``|j| <= 2048``; the true solutions have entries ``m / 256`` for integers
    ``|m| <= 256``. Every product is a multiple of ``2^-20`` and every partial
    sum stays below ``2^23``, so ``b = A x`` is exact however it is summed.
    """
    rng = random.Random(seed + size)
    rows = [[0.0] * size for _ in range(size)]
    for i in range(size):
        row = rows[i]
        for j in range(i):
            value = (rng.getrandbits(12) - 2048) / 4096.0
            row[j] = value
            rows[j][i] = value
        row[i] = size / 2.0 + 1.0 + rng.getrandbits(12) / 4096.0
    matrix = tuple(tuple(row) for row in rows)
    solutions = [
        tuple((rng.getrandbits(9) - 256) / 256.0 for _ in range(size))
        for _ in range(columns)
    ]
    if has_numpy:
        import numpy as np

        right = (np.asarray(matrix) @ np.asarray(solutions).T).T.tolist()
        rhs = [tuple(column) for column in right]
    else:
        rhs = [
            tuple(
                math.fsum(a * x for a, x in zip(row, solution, strict=True))
                for row in matrix
            )
            for solution in solutions
        ]
    digest = hashlib.sha256()
    for row in matrix:
        digest.update(array("d", row).tobytes())
    for column in rhs:
        digest.update(array("d", column).tobytes())
    return matrix, rhs, solutions, digest.hexdigest()


MEASURED_SOURCES = (
    "src/uncertis/numerics/linalg/dense.py",
    "src/uncertis/numerics/linalg/backend.py",
    "benchmarks/dense_perf.py",
)


def source_digests() -> dict[str, str]:
    """SHA-256 of the measured sources, line endings normalized to LF.

    This ties the timings to the code that produced them even when the
    working tree is not clean or the run precedes the commit.
    """
    digests = {}
    for relative in MEASURED_SOURCES:
        data = (ROOT / relative).read_bytes().replace(b"\r\n", b"\n")
        digests[relative] = hashlib.sha256(data).hexdigest()
    return digests


def environment(has_numpy: bool, threads: int | None) -> dict[str, Any]:
    """Hardware, software and thread settings of this run."""
    info: dict[str, Any] = {
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "thread_variables": {name: os.environ.get(name) for name in THREAD_VARIABLES},
        "threads_requested": threads,
        "gc": "collected before each group, enabled during timing",
        "timer": "time.perf_counter",
    }
    try:
        info["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        info["git_dirty"] = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        info["git_commit"] = None
    info["source_sha256"] = source_digests()
    if has_numpy:
        import numpy as np

        info["numpy"] = np.__version__
        try:
            config = np.show_config(mode="dicts")
            blas = config.get("Build Dependencies", {}).get("blas", {})
            info["numpy_blas"] = {
                key: blas.get(key)
                for key in ("name", "version", "openblas configuration")
            }
        except (TypeError, AttributeError):
            info["numpy_blas"] = None
        info["numpy_threadpool_note"] = (
            "thread counts are those of the BLAS library; pin them with --threads"
        )
    return info


def time_once(task: Callable[[], object]) -> float:
    """Wall time of one call in seconds."""
    start = time.perf_counter()
    task()
    return time.perf_counter() - start


def run_group(
    backend_name: str,
    backend: Any,
    matrix: Any,
    rhs: list[tuple[float, ...]],
    truth: list[tuple[float, ...]],
    columns_list: list[int],
    digest: str,
    repeats: int,
    seed: int,
    has_numpy: bool,
) -> list[dict[str, Any]]:
    """Time one (backend, n) group for every right-hand-side count."""
    import gc

    from uncertis.numerics.linalg import scaled_residual

    size = len(matrix)
    factor_box: list[Any] = [None]

    def factor_task() -> None:
        factor_box[0] = backend.factorize(matrix)

    factor_task()  # warm-up and the factor used by the solve tasks
    prepared = factor_box[0]
    tasks: dict[str, Callable[[], object]] = {"factor": factor_task}
    for count in columns_list:
        subset = rhs[:count]

        def loop_task(subset: list[tuple[float, ...]] = subset) -> object:
            return [prepared.solve(column) for column in subset]

        def many_task(subset: list[tuple[float, ...]] = subset) -> object:
            return prepared.solve_many(subset)

        tasks[f"loop_{count}"] = loop_task
        tasks[f"many_{count}"] = many_task
    for task in tasks.values():
        task()  # warm-up of every task
    gc.collect()
    samples: dict[str, list[float]] = {name: [] for name in tasks}
    rng = random.Random(seed + 7 * size)
    names = list(tasks)
    for _ in range(repeats):
        rng.shuffle(names)
        for name in names:
            samples[name].append(time_once(tasks[name]))

    splits: dict[str, Any] | None = None
    if backend_name == "numpy" and has_numpy:
        import numpy as np

        holder: list[Any] = [None]

        def convert_task() -> None:
            holder[0] = np.asarray(matrix, dtype=np.float64)

        convert_task()
        array_matrix = holder[0]

        def kernel_task() -> None:
            np.linalg.cholesky(array_matrix)

        kernel_task()
        convert_times = [time_once(convert_task) for _ in range(repeats)]
        kernel_times = [time_once(kernel_task) for _ in range(repeats)]
        splits = {
            "convert": describe(convert_times),
            "kernel": describe(kernel_times),
            "other_median_s": samples_median(samples["factor"])
            - statistics.median(convert_times)
            - statistics.median(kernel_times),
            "note": (
                "other = factor median - convert median - kernel median "
                "(finiteness check, tril, tuple view of the factor)"
            ),
        }

    records = []
    for count in columns_list:
        subset = rhs[:count]
        solutions = prepared.solve_many(subset)
        reference_error = 0.0
        for found, wanted in zip(solutions, truth[:count], strict=True):
            norm = max(abs(v) for v in wanted)
            reference_error = max(
                reference_error,
                max(abs(a - b) for a, b in zip(found, wanted, strict=True)) / norm,
            )
        checked = sorted({0, count // 2, count - 1})
        residual = max(
            scaled_residual(matrix, solutions[i], subset[i]).backward_error
            for i in checked
        )
        loop = samples[f"loop_{count}"]
        many = samples[f"many_{count}"]
        factor_times = samples["factor"]
        records.append(
            {
                "case_id": f"P-DENSE-n{size}-k{count}",
                "workload": "P-DENSE",
                "n": size,
                "rhs": count,
                "backend": backend_name,
                "status": "ok",
                "input_sha256": digest,
                "repeats": repeats,
                "warmup": 1,
                "factor": describe(factor_times),
                "solve_loop": describe(loop),
                "solve_many": describe(many),
                "e2e_loop": describe(
                    [f + s for f, s in zip(factor_times, loop, strict=True)]
                ),
                "e2e_many": describe(
                    [f + s for f, s in zip(factor_times, many, strict=True)]
                ),
                "e2e_note": "paired sums of the measured repeats, not separate runs",
                "backward_error_inf": residual,
                "backward_error_columns": checked,
                "reference_error_inf": reference_error,
                "splits": splits,
            }
        )
    return records


def samples_median(values: list[float]) -> float:
    """Median of a list (named for readability at the call site)."""
    return statistics.median(values)


def summarize(records: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Speed-up rows with bootstrap intervals, only from measured records."""
    index = {
        (r["n"], r["rhs"], r["backend"]): r for r in records if r["status"] == "ok"
    }
    rows: list[dict[str, Any]] = []
    for (size, count, backend), record in sorted(index.items()):
        row: dict[str, Any] = {"n": size, "rhs": count, "backend": backend}
        row["solve_many_vs_loop"] = bootstrap_ratio(
            record["solve_loop"]["times_s"], record["solve_many"]["times_s"], seed
        )
        other = index.get((size, count, "python"))
        if backend == "numpy" and other is not None:
            for key in ("factor", "solve_loop", "solve_many", "e2e_loop", "e2e_many"):
                row[f"python_over_numpy_{key}"] = bootstrap_ratio(
                    other[key]["times_s"], record[key]["times_s"], seed
                )
        rows.append(row)
    return rows


def main(argv: list[str]) -> int:
    """Run the benchmark and write the raw JSON."""
    arguments = parse_arguments(argv)
    if arguments.repeats < MIN_REPEATS and not arguments.smoke:
        print(
            f"--repeats must be at least {MIN_REPEATS} (or pass --smoke)",
            file=sys.stderr,
        )
        return 2
    if arguments.threads is not None:
        for name in THREAD_VARIABLES:
            os.environ[name] = str(arguments.threads)
    if (
        str(ROOT / "src") not in sys.path
        and importlib.util.find_spec("uncertis") is None
    ):
        sys.path.insert(0, str(ROOT / "src"))
    has_numpy = importlib.util.find_spec("numpy") is not None

    from uncertis.numerics.linalg import NumPyBackend, PythonBackend

    available: dict[str, Any] = {"python": PythonBackend()}
    if has_numpy:
        available["numpy"] = NumPyBackend()

    records: list[dict[str, Any]] = []
    for size in arguments.sizes:
        columns_list = sorted(arguments.rhs)
        matrix, rhs, truth, digest = build_system(
            size, max(columns_list), arguments.seed, has_numpy
        )
        for name in arguments.backends:
            if name not in available:
                for count in columns_list:
                    records.append(
                        {
                            "case_id": f"P-DENSE-n{size}-k{count}",
                            "n": size,
                            "rhs": count,
                            "backend": name,
                            "status": "skipped",
                            "reason": "NumPy is not installed",
                        }
                    )
                continue
            if name == "python" and size > arguments.python_max_n:
                for count in columns_list:
                    records.append(
                        {
                            "case_id": f"P-DENSE-n{size}-k{count}",
                            "n": size,
                            "rhs": count,
                            "backend": name,
                            "status": "not_run",
                            "reason": f"pure Python above n = {arguments.python_max_n}",
                        }
                    )
                continue
            records.extend(
                run_group(
                    name,
                    available[name],
                    matrix,
                    rhs,
                    truth,
                    columns_list,
                    digest,
                    arguments.repeats,
                    arguments.seed,
                    has_numpy,
                )
            )
            print(f"done n={size} backend={name}", file=sys.stderr)

    result = {
        "schema": SCHEMA,
        "smoke_only": arguments.repeats < MIN_REPEATS,
        "arguments": vars(arguments),
        "environment": environment(has_numpy, arguments.threads),
        "records": records,
        "summary": summarize(records, arguments.seed),
    }
    path = Path(arguments.json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
