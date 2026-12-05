"""Benchmark of the batch Gaussian log density (ADR-0358).

Usage (from the repository root)::

    python benchmarks/batch_gaussian.py                  # d = 3, 10, 50; n = 1e3, 1e4
    python benchmarks/batch_gaussian.py --smoke          # one tiny case, no file
    python benchmarks/batch_gaussian.py --repeats 7 --output PATH

For every case (dimension ``d``, number of points ``n``, dense backend) the
script times, after one warm-up call and ``--repeats`` measured calls, the
median wall time of

* ``rebuild``: one ``MultivariateNormal`` constructed and evaluated per point,
  the pattern of a caller that does not keep the law (one factorization per
  point). It is timed on the first ``--rebuild-rows`` points only and the
  per-point time is multiplied by ``n``; the full-``n`` figure is therefore an
  extrapolation and is labelled as such in the record;
* ``loop``: one law, ``log_pdf`` called once per point (one factorization);
* ``batch``: ``uncertis.stats.multivariate.batch_log_pdf`` (one factorization).

The factorization counts come from a separate untimed run through a counting
backend. The agreement of ``batch`` with ``loop`` is recorded as the largest
absolute difference and the largest relative difference. Nothing here is part
of ``benchmarks/run.py``; the figures describe one machine and one run, not a
promise.

References:
    [EQ-DIST-MVN-001], [EQ-DIST-MVN-008]. No source was read for the timing
    method.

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
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uncertis.numerics.linalg import PythonBackend, use_backend  # noqa: E402
from uncertis.stats.multivariate import MultivariateNormal, batch_log_pdf  # noqa: E402

SCHEMA = "batch_gaussian/1"
DIMENSIONS = (3, 10, 50)
COUNTS = (1000, 10000)


class CountingBackend(PythonBackend):
    """Python backend that counts the factorizations it performs."""

    def __init__(self) -> None:
        """Start the count at zero.

        References:
            No mathematical equation is evaluated.

        """
        super().__init__()
        self.factorizations = 0

    def factorize(  # type: ignore[no-untyped-def]
        self, matrix, *, jitter=0.0, symmetry_tolerance=None
    ):
        """Count the call and delegate to the Python backend.

        References:
            [EQ-LINALG-003].

        """
        self.factorizations += 1
        return super().factorize(
            matrix, jitter=jitter, symmetry_tolerance=symmetry_tolerance
        )


def make_problem(
    dimension: int, count: int, seed: int
) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...], list[tuple[float, ...]]]:
    """Return a mean, an SPD covariance ``B B' + d I`` and ``count`` points.

    Args:
        dimension: Dimension ``d``.
        count: Number of points.
        seed: Seed of the generator that draws ``B`` and the points.

    Returns:
        ``(mean, covariance, points)`` with the points drawn around the mean
        with standard deviation about 2.

    References:
        No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    factor = [
        [rng.uniform(-1.0, 1.0) for _ in range(dimension)] for _ in range(dimension)
    ]
    covariance = tuple(
        tuple(
            math.fsum(factor[i][k] * factor[j][k] for k in range(dimension))
            + (float(dimension) if i == j else 0.0)
            for j in range(dimension)
        )
        for i in range(dimension)
    )
    mean = tuple(rng.uniform(-1.0, 1.0) for _ in range(dimension))
    points = [
        tuple(rng.gauss(0.0, 2.0) for _ in range(dimension)) for _ in range(count)
    ]
    return mean, covariance, points


def median_time(task: Callable[[], object], repeats: int) -> tuple[float, list[float]]:
    """Return the median wall time of ``task`` after one warm-up call.

    Args:
        task: Zero-argument callable.
        repeats: Number of measured calls.

    Returns:
        ``(median, all measured times)`` in seconds.

    References:
        No mathematical equation is evaluated.

    """
    task()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        task()
        times.append(time.perf_counter() - start)
    return statistics.median(times), times


def run_case(
    dimension: int, count: int, backend: str, repeats: int, rebuild_rows: int
) -> dict[str, Any]:
    """Time the three routes for one case and record accuracy and counts.

    Args:
        dimension: Dimension ``d``.
        count: Number of points ``n``.
        backend: ``"python"`` or ``"numpy"``.
        repeats: Number of measured calls per route.
        rebuild_rows: Points used to time the per-point rebuild route.

    Returns:
        A JSON-ready record.

    References:
        [EQ-DIST-MVN-001], [EQ-DIST-MVN-008].

    """
    mean, covariance, points = make_problem(dimension, count, 20261204 + dimension)
    rows = min(rebuild_rows, count)
    with use_backend(backend):
        law = MultivariateNormal(mean, covariance)

        def loop() -> list[float]:
            """Evaluate every point with ``log_pdf``."""
            return [law.log_pdf(point) for point in points]

        def batch() -> tuple[float, ...]:
            """Evaluate every point with the batch routine."""
            return batch_log_pdf(law, points).values

        def rebuild() -> list[float]:
            """Rebuild the law for each of the first ``rows`` points."""
            return [
                MultivariateNormal(mean, covariance).log_pdf(point)
                for point in points[:rows]
            ]

        loop_median, loop_times = median_time(loop, repeats)
        batch_median, batch_times = median_time(batch, repeats)
        rebuild_median, rebuild_times = median_time(rebuild, max(2, repeats // 2))
        reference = loop()
        values = batch()
    absolute = max(abs(a - b) for a, b in zip(values, reference, strict=True))
    relative = max(
        abs(a - b) / max(abs(b), 1e-300) for a, b in zip(values, reference, strict=True)
    )
    counter = CountingBackend()
    with use_backend(counter):
        counted_law = MultivariateNormal(mean, covariance)
        after_construction = counter.factorizations
        batch_log_pdf(counted_law, points[: min(count, 50)])
        after_batch = counter.factorizations
        for point in points[: min(count, 50)]:
            counted_law.log_pdf(point)
        after_loop = counter.factorizations
        for point in points[:5]:
            MultivariateNormal(mean, covariance).log_pdf(point)
        after_rebuild = counter.factorizations
    return {
        "dimension": dimension,
        "points": count,
        "backend": backend,
        "repeats": repeats,
        "median_seconds": {
            "loop": loop_median,
            "batch": batch_median,
            "rebuild_extrapolated": rebuild_median / rows * count,
        },
        "raw_seconds": {
            "loop": loop_times,
            "batch": batch_times,
            "rebuild_first_rows": rebuild_times,
        },
        "rebuild_rows_timed": rows,
        "speedup_batch_over_loop": loop_median / batch_median,
        "speedup_batch_over_rebuild_extrapolated": (
            rebuild_median / rows * count / batch_median
        ),
        "factorizations": {
            "law_construction": after_construction,
            "batch_call": after_batch - after_construction,
            "loop_of_log_pdf_50_points": after_loop - after_batch,
            "rebuild_per_point_5_points": after_rebuild - after_loop,
        },
        "batch_vs_loop_max_abs_difference": absolute,
        "batch_vs_loop_max_relative_difference": relative,
    }


def environment() -> dict[str, Any]:
    """Return the platform description stored next to the timings.

    Returns:
        Interpreter, platform and optional NumPy information.

    References:
        No mathematical equation is evaluated.

    """
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    if importlib.util.find_spec("numpy") is not None:
        import numpy

        info["numpy"] = numpy.__version__
    return info


def main(argv: list[str]) -> int:
    """Run the grid and write the JSON file.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        Process exit status.

    References:
        No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--rebuild-rows", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "benchmarks/results/batch_gaussian.json"
    )
    arguments = parser.parse_args(argv)
    backends = ["python"]
    if importlib.util.find_spec("numpy") is not None:
        backends.append("numpy")
    dimensions, counts = (DIMENSIONS, COUNTS)
    if arguments.smoke:
        dimensions, counts, arguments.repeats = ((3,), (50,), 2)
    records = []
    for backend in backends:
        for dimension in dimensions:
            for count in counts:
                record = run_case(
                    dimension, count, backend, arguments.repeats, arguments.rebuild_rows
                )
                records.append(record)
                medians = record["median_seconds"]
                print(  # noqa: T201
                    f"{backend:6s} d={dimension:3d} n={count:6d} "
                    f"loop={medians['loop']:.4f}s batch={medians['batch']:.4f}s "
                    f"x{record['speedup_batch_over_loop']:.2f}"
                )
    if not arguments.smoke:
        payload = {
            "schema": SCHEMA,
            "environment": environment(),
            "note": "one machine, one run; medians of the repeats",
            "records": records,
        }
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
