"""Coverage and error of two matrix-free spectral estimators on known operators.

``linalg.hutchinson_trace`` estimates ``tr(M)`` and
``linalg.stochastic_lanczos_logdet`` estimates ``log det(M)`` of a symmetric
positive-definite operator ``M`` from Rademacher probes. Each reports a
standard error from the probe-to-probe spread. This script measures, on
operators whose trace and log-determinant are known in closed form, how often
``estimate +/- 2 SE`` covers the exact value and how the root-mean-square
error falls with the number of probes. It is a standalone laboratory script,
not part of the installed package and not a test; the fast regression test
``tests/test_trace_logdet.py`` checks the stored result file and the protocol
digest.

PREREGISTERED PROTOCOL (numbers fixed before the validation run)
================================================================

Operators (``CASES`` below holds the same numbers)
--------------------------------------------------
Three families, each at ``n`` in {10, 100, 1000}; nine cases.

``diag``
    ``diag(d)`` with ``d_i = 1 + 9 i / (n - 1)``, ``i = 0..n-1``. The trace is
    ``5.5 n`` and the log-determinant is ``sum_i log d_i``.
``lap``
    The one-dimensional Dirichlet Laplacian ``tridiag(-1, 2, -1)``, with
    eigenvalues ``2 - 2 cos(k pi / (n + 1))``. The trace is ``2 n``; the
    determinant is ``n + 1``, so the log-determinant is ``log(n + 1)``. Its
    condition number grows like ``n^2``.
``lowrank``
    ``I + sum_(k=1..3) g_k u_k u_k'`` with orthonormal cosine vectors
    ``u_k[j] = sqrt(2 / n) cos(pi (j + 1/2) k / n)`` and ``g = (10, 5, 2)``.
    The trace is ``n + 17`` and the log-determinant ``log 11 + log 6 + log 3``.

Estimators and probes
---------------------
One run per replicate draws ``S_MAX = 64`` Rademacher probes. The result for
``s`` probes (``s`` in ``PROBE_GRID = (4, 16, 64)``) uses the first ``s``
probes of that run: probe ``k`` of a seed is a function of ``(seed, k)``
alone, so the first ``s`` probes are exactly the run with ``s`` probes (a
property the test file asserts). The mean and the standard error
(sample standard deviation divided by ``sqrt(s)``) are recomputed from the
stored per-probe values with the formulas of the library.

``hutchinson``
    ``hutchinson_trace(M, probes=64, seed=seed)``.
``slq``
    ``stochastic_lanczos_logdet(M, probes=64, steps=20, seed=seed,
    reorthogonalize=False)``; ``steps`` is capped at ``n``, so ``n = 10``
    uses 10. Reorthogonalization is switched off to keep the run within a few
    minutes in pure Python; the default of the function is ``True`` and is
    exercised by the tests, not by this sweep.

Seeds and replicates
--------------------
Replicate ``i`` of case number ``c`` (``CASES`` order, from 0) uses the
integer seed ``base + c * 10000 + i``. The development partition has
``base = 4000000`` and the validation partition ``base = 8000000``. The
replicate counts are ``REPLICATES = {10: 400, 100: 200, 1000: 60}`` by ``n``;
a block of 10000 seeds per case keeps the seed ranges disjoint.

Quantities and verdict rule
---------------------------
Coverage: the share of replicates with
``|estimate - exact| <= 2 SE + 1e-12 |exact|`` (the last term absorbs the
rounding of a zero-variance estimate), with its Wilson 95 percent interval
(1927). The verdict reads ``"below 0.95"`` when the Wilson upper limit is
below 0.95 and ``"consistent with >= 0.95"`` otherwise; no outcome is
expected in advance, and every case is reported. Also recorded: the root-mean-
square error at each ``s``; the fitted log-log slope of that error against
``s`` (the Monte Carlo rate is ``-0.5``); the mean reported standard error
over the empirical standard deviation of the estimates (calibration, 1 is
right); the mean signed error; and, for ``slq``, the mean
``truncation_indicator`` of the 64-probe run next to the mean absolute signed
error of its estimate. The exit status is always 0: a shortfall is a
finding, not a script failure.

Usage (from the repository root)::

    python benchmarks/trace_logdet.py --partition validation
    python benchmarks/trace_logdet.py --partition development \
        --scale 0.1 --out-dir <dir>

References:
    [REF-HUTCHINSON-1989], [REF-LANCZOS-1950], [REF-WILSON-1927],
    [REF-MORRIS-WHITE-CROWTHER-2019, Table 6] (performance measures, as cited
    in ``docs/references.md``; not read for this script).

"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.numerics.linalg import (  # noqa: E402
    CallbackOperator,
    hutchinson_trace,
    stochastic_lanczos_logdet,
)
from uncertis.stats.inference import wilson_score_interval  # noqa: E402

#: Replicate seeds of one case occupy a block of this size.
BLOCK = 10_000
#: First seed of each partition.
PARTITION_BASE = {"development": 4_000_000, "validation": 8_000_000}
#: Probes per run and the probe counts reported from its prefixes.
S_MAX = 64
PROBE_GRID = (4, 16, 64)
#: Lanczos steps per probe of the quadrature estimator.
STEPS = 20
#: Replicates by dimension.
REPLICATES = {10: 400, 100: 200, 1000: 60}
#: Half-width multiplier of the interval, nominal level and rounding slack.
Z_SE = 2.0
NOMINAL = 0.95
SLACK = 1e-12
DIMENSIONS = (10, 100, 1000)
FAMILIES = ("diag", "lap", "lowrank")
ESTIMATORS = ("hutchinson", "slq")
#: Low-rank weights of the ``lowrank`` family.
LOWRANK_GAINS = (10.0, 5.0, 2.0)


@dataclass(frozen=True)
class CaseSpec:
    """One operator of the preregistered table.

    Attributes:
        name: Case name ``<family>-<n>``.
        family: One of ``FAMILIES``.
        n: Dimension.
        number: Position in ``CASES``, used in the seed formula.

    References:
        No mathematical equation is evaluated.

    """

    name: str
    family: str
    n: int
    number: int


CASES = tuple(
    CaseSpec(f"{family}-{n}", family, n, index)
    for index, (family, n) in enumerate(
        (family, n) for family in FAMILIES for n in DIMENSIONS
    )
)


def build_operator(family: str, n: int) -> CallbackOperator:
    """Return the symmetric positive-definite operator of a case.

    Args:
        family: One of ``FAMILIES``.
        n: Dimension.

    Returns:
        A callback operator with ``matvec`` and the same ``rmatvec``.

    Raises:
        ValueError: If the family is unknown.

    References:
        [EQ-LINALG-OP-001].

    """
    if family == "diag":
        entries = [1.0 + 9.0 * i / (n - 1) for i in range(n)]

        def apply_diag(v: Sequence[float]) -> tuple[float, ...]:
            """Return ``diag(d) v``.

            References:
                [EQ-LINALG-OP-001].

            """
            return tuple(a * b for a, b in zip(entries, v, strict=True))

        return CallbackOperator((n, n), apply_diag, apply_diag, name="diag")
    if family == "lap":

        def apply_lap(v: Sequence[float]) -> tuple[float, ...]:
            """Return ``tridiag(-1, 2, -1) v``.

            References:
                [EQ-LINALG-OP-001].

            """
            return tuple(
                2.0 * v[i]
                - (v[i - 1] if i > 0 else 0.0)
                - (v[i + 1] if i < n - 1 else 0.0)
                for i in range(n)
            )

        return CallbackOperator((n, n), apply_lap, apply_lap, name="lap")
    if family == "lowrank":
        scale = math.sqrt(2.0 / n)
        vectors = [
            [scale * math.cos(math.pi * (j + 0.5) * (k + 1) / n) for j in range(n)]
            for k in range(len(LOWRANK_GAINS))
        ]

        def apply_lowrank(v: Sequence[float]) -> tuple[float, ...]:
            """Return ``(I + sum_k g_k u_k u_k') v``.

            References:
                [EQ-LINALG-OP-001].

            """
            out = list(v)
            for gain, u in zip(LOWRANK_GAINS, vectors, strict=True):
                weight = gain * math.fsum(a * b for a, b in zip(u, v, strict=True))
                for j in range(n):
                    out[j] += weight * u[j]
            return tuple(out)

        return CallbackOperator((n, n), apply_lowrank, apply_lowrank, name="lowrank")
    raise ValueError(f"unknown family: {family}")


def exact_values(family: str, n: int) -> tuple[float, float]:
    """Return the exact ``(trace, log-determinant)`` of a case.

    Args:
        family: One of ``FAMILIES``.
        n: Dimension.

    Returns:
        The closed forms written in the protocol.

    Raises:
        ValueError: If the family is unknown.

    References:
        No mathematical equation is evaluated beyond the closed forms of the
        protocol.

    """
    if family == "diag":
        values = [1.0 + 9.0 * i / (n - 1) for i in range(n)]
        return 5.5 * n, math.fsum(math.log(v) for v in values)
    if family == "lap":
        return 2.0 * n, math.log(n + 1.0)
    if family == "lowrank":
        return n + sum(LOWRANK_GAINS), math.fsum(
            math.log(1.0 + g) for g in LOWRANK_GAINS
        )
    raise ValueError(f"unknown family: {family}")


def seed_block(spec: CaseSpec, partition: str, replicates: int) -> range:
    """Return the replicate seeds of a case.

    Args:
        spec: Case description.
        partition: ``"development"`` or ``"validation"``.
        replicates: Number of replicates.

    Returns:
        The seed range.

    Raises:
        ValueError: If ``replicates`` exceeds the block size.

    References:
        No mathematical equation is evaluated.

    """
    if replicates > BLOCK:
        raise ValueError("replicates must not exceed the seed block")
    start = PARTITION_BASE[partition] + spec.number * BLOCK
    return range(start, start + replicates)


def assert_disjoint_partitions() -> None:
    """Check that no two cases or partitions share a seed.

    Raises:
        AssertionError: If two seed ranges intersect.

    References:
        No mathematical equation is evaluated.

    """
    ranges = [
        seed_block(spec, partition, BLOCK)
        for partition in PARTITION_BASE
        for spec in CASES
    ]
    ranges.sort(key=lambda r: r.start)
    for first, second in zip(ranges, ranges[1:], strict=False):
        assert first.stop <= second.start, "seed ranges intersect"


def prefix_summary(samples: Sequence[float], s: int) -> tuple[float, float]:
    """Return the mean and standard error of the first ``s`` samples.

    Args:
        samples: Per-probe values.
        s: Prefix length.

    Returns:
        ``(mean, standard error)`` with the formulas of the library.

    References:
        [EQ-LINALG-KRY-003].

    """
    chosen = samples[:s]
    mean = math.fsum(chosen) / s
    variance = math.fsum((v - mean) ** 2 for v in chosen) / (s - 1)
    return mean, math.sqrt(variance / s)


@dataclass
class Replicate:
    """Per-probe values of one run and, for ``slq``, its diagnostics.

    Attributes:
        samples: The ``S_MAX`` per-probe values.
        indicator: ``truncation_indicator`` of the run (``slq``), else 0.

    References:
        No mathematical equation is evaluated.

    """

    samples: list[float]
    indicator: float


def run_replicates(
    estimator: str, spec: CaseSpec, partition: str, replicates: int
) -> list[Replicate]:
    """Run one estimator on every replicate seed of a case.

    Args:
        estimator: One of ``ESTIMATORS``.
        spec: Case description.
        partition: ``"development"`` or ``"validation"``.
        replicates: Number of replicates.

    Returns:
        One :class:`Replicate` per seed.

    Raises:
        ValueError: If the estimator is unknown.

    References:
        [EQ-LINALG-KRY-003], [EQ-LINALG-KRY-010].

    """
    operator = build_operator(spec.family, spec.n)
    out: list[Replicate] = []
    for seed in seed_block(spec, partition, replicates):
        if estimator == "hutchinson":
            trace = hutchinson_trace(operator, probes=S_MAX, seed=seed)
            out.append(Replicate(list(trace.samples), 0.0))
        elif estimator == "slq":
            logdet = stochastic_lanczos_logdet(
                operator,
                probes=S_MAX,
                steps=min(STEPS, spec.n),
                seed=seed,
                reorthogonalize=False,
            )
            out.append(Replicate(list(logdet.samples), logdet.truncation_indicator))
        else:
            raise ValueError(f"unknown estimator: {estimator}")
    return out


def summarize(
    spec: CaseSpec,
    estimator: str,
    runs: Sequence[Replicate],
    wall_time_s: float,
) -> dict[str, Any]:
    """Apply the preregistered quantities to one case and estimator.

    Args:
        spec: Case description.
        estimator: One of ``ESTIMATORS``.
        runs: One run per replicate.
        wall_time_s: Wall time of the runs.

    Returns:
        Per probe count: coverage with its Wilson interval and verdict, the
        root-mean-square error, the calibration ratio and the mean signed
        error; plus the fitted rate and the truncation diagnostics.

    References:
        [REF-WILSON-1927], [REF-MORRIS-WHITE-CROWTHER-2019, Table 6].

    """
    trace_exact, logdet_exact = exact_values(spec.family, spec.n)
    exact = trace_exact if estimator == "hutchinson" else logdet_exact
    m = len(runs)
    rows: list[dict[str, Any]] = []
    rmses: list[float] = []
    for s in PROBE_GRID:
        pairs = [prefix_summary(run.samples, s) for run in runs]
        errors = [mean - exact for mean, _ in pairs]
        hits = sum(
            1
            for (mean, se) in pairs
            if abs(mean - exact) <= Z_SE * se + SLACK * abs(exact)
        )
        wilson = wilson_score_interval(hits, m, confidence=NOMINAL)
        center = math.fsum(e for e in errors) / m
        spread = math.sqrt(math.fsum((e - center) ** 2 for e in errors) / (m - 1))
        mean_se = math.fsum(se for _, se in pairs) / m
        rmse = math.sqrt(math.fsum(e * e for e in errors) / m)
        rmses.append(rmse)
        rows.append(
            {
                "probes": s,
                "coverage": hits / m,
                "coverage_wilson_lower": wilson.lower,
                "coverage_wilson_upper": wilson.upper,
                "verdict": (
                    "below 0.95"
                    if wilson.upper < NOMINAL
                    else "consistent with >= 0.95"
                ),
                "rmse": rmse,
                "mean_error": center,
                "empirical_sd": spread,
                "mean_reported_se": mean_se,
                "calibration": mean_se / spread if spread > 0.0 else None,
            }
        )
    slope = None
    if all(value > 0.0 for value in rmses):
        logs = [math.log(k) for k in PROBE_GRID]
        values = [math.log(value) for value in rmses]
        lm = math.fsum(logs) / len(logs)
        vm = math.fsum(values) / len(values)
        slope = math.fsum(
            (a - lm) * (b - vm) for a, b in zip(logs, values, strict=True)
        ) / math.fsum((a - lm) ** 2 for a in logs)
    summary: dict[str, Any] = {
        "case": spec.name,
        "estimator": estimator,
        "family": spec.family,
        "n": spec.n,
        "exact": exact,
        "replicates": m,
        "by_probes": rows,
        "rmse_slope_vs_log_probes": slope,
        "wall_time_s": wall_time_s,
    }
    if estimator == "slq":
        final = [prefix_summary(run.samples, S_MAX)[0] - exact for run in runs]
        summary["mean_truncation_indicator"] = math.fsum(r.indicator for r in runs) / m
        summary["mean_abs_error_at_max_probes"] = math.fsum(abs(e) for e in final) / m
    return summary


def protocol_fingerprint() -> str:
    """Return a SHA-256 digest of the preregistered numbers.

    Returns:
        Hex digest of the case table, the operator constants, the probe
        grid, the step count, the replicate counts, the seed bases and block
        size, the interval multiplier, the slack and nominal level, the
        estimator names and the verdict rule, all of which are literals; no
        value that a library function computes enters the hash. The
        estimator code and the operators are pinned by the git commit.

    References:
        No mathematical equation is evaluated.

    """
    payload = {
        "cases": [asdict(spec) for spec in CASES],
        "bases": PARTITION_BASE,
        "block": BLOCK,
        "s_max": S_MAX,
        "probe_grid": list(PROBE_GRID),
        "steps": STEPS,
        "reorthogonalize": False,
        "replicates": {str(k): v for k, v in REPLICATES.items()},
        "z_se": Z_SE,
        "slack": SLACK,
        "nominal": NOMINAL,
        "lowrank_gains": list(LOWRANK_GAINS),
        "diag": "1 + 9 i / (n - 1)",
        "estimators": list(ESTIMATORS),
        "verdict_rule": "wilson upper limit below nominal is below 0.95",
    }
    text = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_suite(
    partition: str,
    scale: float = 1.0,
    only: Sequence[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[Replicate]]]]:
    """Run every selected case with both estimators.

    Args:
        partition: ``"development"`` or ``"validation"``.
        scale: Factor on the replicate counts (1 for the protocol).
        only: Case names to run; all by default.
        progress: Optional callback receiving one line per finished run.

    Returns:
        The summaries and the runs, keyed by case name and estimator.

    Raises:
        ValueError: If a name in ``only`` is not a case.

    References:
        [REF-MORRIS-WHITE-CROWTHER-2019, Table 6]. No mathematical equation
        is evaluated.

    """
    unknown = sorted(set(only or ()) - {spec.name for spec in CASES})
    if unknown:
        raise ValueError(f"unknown case(s): {', '.join(unknown)}")
    assert_disjoint_partitions()
    summaries: list[dict[str, Any]] = []
    raw: dict[str, dict[str, list[Replicate]]] = {}
    for spec in CASES:
        if only and spec.name not in only:
            continue
        raw[spec.name] = {}
        count = max(2, round(REPLICATES[spec.n] * scale))
        for estimator in ESTIMATORS:
            start = time.perf_counter()
            runs = run_replicates(estimator, spec, partition, count)
            elapsed = time.perf_counter() - start
            raw[spec.name][estimator] = runs
            summaries.append(summarize(spec, estimator, runs, elapsed))
            if progress is not None:
                progress(f"{spec.name} {estimator} {elapsed:.1f}s")
    return summaries, raw


def format_table(summaries: Sequence[dict[str, Any]]) -> str:
    """Return a plain-text table of the summaries.

    Args:
        summaries: Output of :func:`run_suite`.

    Returns:
        One line per case, estimator and probe count.

    References:
        No mathematical equation is evaluated.

    """
    head = (
        f"{'case':<12}{'est':<11}{'M':>5}{'s':>4}{'cover':>8}{'wilson 95%':>17}"
        f"{'rmse':>11}{'bias':>11}{'cal':>6}  verdict"
    )
    lines = [head]
    for item in summaries:
        for row in item["by_probes"]:
            lo, hi = row["coverage_wilson_lower"], row["coverage_wilson_upper"]
            band = f"[{lo:.3f}, {hi:.3f}]"
            cal = "-" if row["calibration"] is None else f"{row['calibration']:.2f}"
            lines.append(
                f"{item['case']:<12}{item['estimator']:<11}{item['replicates']:>5}"
                f"{row['probes']:>4}{row['coverage']:>8.3f}{band:>17}"
                f"{row['rmse']:>11.3e}{row['mean_error']:>11.2e}{cal:>6}"
                f"  {row['verdict']}"
            )
    return "\n".join(lines)


def _environment() -> dict[str, str]:
    """Return the platform description stored with a recorded run.

    References:
        No mathematical equation is evaluated.

    """
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark from the command line.

    Args:
        argv: Arguments (``sys.argv[1:]`` by default).

    Returns:
        Always ``0``.

    References:
        No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--partition", choices=sorted(PARTITION_BASE), default="validation"
    )
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--only", action="append", default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "benchmarks" / "results")
    args = parser.parse_args(argv)
    summaries, raw = run_suite(
        args.partition,
        args.scale,
        args.only,
        progress=lambda line: print(line, file=sys.stderr, flush=True),
    )
    print(format_table(summaries))
    stamp = {
        "partition": args.partition,
        "scale": args.scale,
        "protocol_sha256": protocol_fingerprint(),
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "environment": _environment(),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"trace-logdet-{args.partition}"
    summary_path = args.out_dir / f"{stem}-summary.json"
    summary_path.write_text(
        json.dumps({**stamp, "cases": summaries}, indent=2) + "\n", encoding="utf-8"
    )
    columns = {
        name: {
            estimator: {
                "estimate_by_probes": {
                    str(k): [prefix_summary(run.samples, k)[0] for run in runs]
                    for k in PROBE_GRID
                },
                "standard_error_by_probes": {
                    str(k): [prefix_summary(run.samples, k)[1] for run in runs]
                    for k in PROBE_GRID
                },
                "truncation_indicator": [run.indicator for run in runs],
            }
            for estimator, runs in by_estimator.items()
        }
        for name, by_estimator in raw.items()
    }
    replicate_path = args.out_dir / f"{stem}-replicates.json"
    replicate_path.write_text(
        json.dumps({**stamp, "replicates_by_case": columns}) + "\n", encoding="utf-8"
    )
    print(f"wrote {summary_path} and {replicate_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
