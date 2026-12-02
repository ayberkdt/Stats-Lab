"""Run the probstat benchmark suite and write JSON results and a Markdown report.

Usage (from the repository root)::

    python benchmarks/run.py --quick      # CI-sized, under a minute
    python benchmarks/run.py              # full sizes and seed counts
    python benchmarks/run.py --quick --figures docs/figures/benchmarks
                                          # also performance-profile PNGs
    python benchmarks/run.py --suite measurement --quick
                                          # measurement rows of Table 17.1

The exit status is 1 when a method run failed unexpectedly (every failure is
recorded in both outputs; known limitations are listed in
``benchmarks.methods.EXPECTED_FAILURES``), unless ``--allow-failures`` is given.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _prepare_path() -> None:
    """Make ``benchmarks`` and (if not installed) ``probstat`` importable."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        import probstat  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(ROOT / "src"))


def parse_arguments(argv: list[str]) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="Benchmark probstat methods against known reference answers."
    )
    parser.add_argument(
        "--quick", action="store_true", help="CI-sized run (< 60 s); default is full"
    )
    parser.add_argument(
        "--suite",
        choices=("core", "measurement"),
        default="core",
        help="problem set: 'core' (default) or the measurement rows "
        "(benchmarks/measurement.py; --only takes row IDs such as M01)",
    )
    parser.add_argument(
        "--newer",
        action="store_true",
        help="measurement suite: also run the rows added since the first full run",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="measurement suite: skip the peak-memory pass",
    )
    parser.add_argument(
        "--seeds", type=int, default=None, help="seeds per category (overrides mode)"
    )
    parser.add_argument(
        "--only",
        default="",
        help="comma-separated problem keys or categories, e.g. 'reliability,ishigami'",
    )
    parser.add_argument(
        "--json",
        default=None,
        help="results file (default benchmarks/results/<mode>.json)",
    )
    parser.add_argument(
        "--report",
        default=str(ROOT / "docs" / "benchmarks.md"),
        help="Markdown report path, or '-' to skip the report",
    )
    parser.add_argument(
        "--figures",
        default=None,
        help="directory for optional performance-profile figures (light and "
        "dark PNG per category; needs Matplotlib, skipped without it)",
    )
    parser.add_argument(
        "--allow-failures",
        action="store_true",
        help="exit 0 even if a method run failed unexpectedly",
    )
    return parser.parse_args(argv)


def select(problems: tuple[Any, ...], only: str) -> tuple[Any, ...]:
    """Return the problems matching ``--only`` (all when empty)."""
    wanted = {item.strip().lower() for item in only.split(",") if item.strip()}
    if not wanted:
        return problems
    chosen = tuple(
        p
        for p in problems
        if p.category in wanted or p.key in wanted or any(w in p.key for w in wanted)
    )
    if not chosen:
        raise SystemExit(f"--only matched no problem: {sorted(wanted)}")
    return chosen


def write_figures(
    chosen: tuple[Any, ...],
    summary: list[dict[str, Any]],
    folder: Path,
    relative_to: Path,
) -> dict[str, tuple[str, str]]:
    """Write light and dark performance-profile PNGs per category.

    Returns, per category, the light and dark paths relative to
    ``relative_to``; an empty mapping when Matplotlib is not installed.
    """
    from benchmarks import problems, report
    from probstat.visualization.theme import matplotlib_available

    if not matplotlib_available():
        print("--figures: Matplotlib is not installed; figures skipped", flush=True)
        return {}
    import matplotlib

    matplotlib.use("Agg")
    from probstat.visualization.profile_plots import plot_performance_profile
    from probstat.visualization.theme import (
        GRAPHITE,
        PORCELAIN,
        chart_theme,
        pyplot,
        save_figure,
    )

    written: dict[str, tuple[str, str]] = {}
    for category in problems.CATEGORIES:
        profiles = report.category_profiles(chosen, summary, category)
        if profiles is None:
            continue
        paths: list[str] = []
        for palette, suffix in ((PORCELAIN, ""), (GRAPHITE, "-dark")):
            with chart_theme(palette):
                axes = plot_performance_profile(profiles.performance)
                path = save_figure(
                    axes.figure, folder / f"profile-{category}{suffix}.png"
                )
                pyplot().close(axes.figure)
            paths.append(Path(os.path.relpath(path, relative_to)).as_posix())
        written[category] = (paths[0], paths[1])
    return written


def main(argv: list[str] | None = None) -> int:
    """Run the suite; return the process exit status."""
    arguments = parse_arguments(sys.argv[1:] if argv is None else argv)
    _prepare_path()
    if arguments.suite == "measurement":
        from benchmarks import measurement

        return measurement.run_cli(
            quick=arguments.quick,
            only=arguments.only,
            json_path=arguments.json,
            allow_failures=arguments.allow_failures,
            newer=arguments.newer,
            memory=not arguments.no_memory,
            command="python benchmarks/run.py "
            + " ".join(sys.argv[1:] if argv is None else argv),
        )
    from benchmarks import harness, methods, problems, report

    mode = "quick" if arguments.quick else "full"
    sizes = methods.SIZES[mode]
    seeds = None
    if arguments.seeds is not None:
        if arguments.seeds < 1:
            raise SystemExit("--seeds must be at least 1")
        seeds = {category: arguments.seeds for category in problems.CATEGORIES}
    chosen = select(problems.registry(), arguments.only)
    omitted: tuple[Any, ...] = ()
    if mode == "quick":
        omitted = tuple(p for p in chosen if p.full_only)
        chosen = tuple(p for p in chosen if not p.full_only)
        if not chosen:
            raise SystemExit("--only matched only full-mode problems; drop --quick")
    command = "python benchmarks/run.py" + "".join(
        f" {item}" for item in (sys.argv[1:] if argv is None else argv)
    )
    print(f"probstat benchmarks, {mode} mode: {len(chosen)} problems", flush=True)
    if omitted:
        print(
            "  full mode only, omitted: " + ", ".join(p.key for p in omitted),
            flush=True,
        )
    start = time.perf_counter()
    records = harness.run_benchmarks(
        chosen,
        methods.registry(),
        sizes,
        seeds=seeds,
        progress=lambda line: print("  " + line, flush=True),
    )
    elapsed = time.perf_counter() - start
    summary = harness.aggregate(records, chosen)
    import probstat

    meta = {
        "command": command,
        "mode": mode,
        "seeds": seeds or sizes["seeds"],
        "omitted_problems": [p.key for p in omitted],
        "sizes": {k: v for k, v in sizes.items() if k != "seeds"},
        "total_time_s": elapsed,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "probstat_version": getattr(probstat, "__version__", "unknown"),
    }
    json_path = Path(arguments.json or ROOT / "benchmarks" / "results" / f"{mode}.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta,
        "problems": [report.problem_meta(p) for p in chosen],
        "summary": summary,
        "records": records,
    }
    json_path.write_text(json.dumps(payload, indent=1, default=str) + "\n", "utf-8")
    written = [str(json_path)]
    if arguments.report != "-":
        report_path = Path(arguments.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        figures = (
            write_figures(chosen, summary, Path(arguments.figures), report_path.parent)
            if arguments.figures
            else None
        )
        report_path.write_text(report.render(meta, chosen, summary, figures), "utf-8")
        written.append(str(report_path))
    runs = {(r["problem"], r["method"], r["seed"]): r for r in records}
    failed = [r for r in runs.values() if r["status"] == "failed"]
    unexpected = [r for r in failed if not r.get("expected_failure")]
    skipped = sum(1 for r in runs.values() if r["status"] == "skipped")
    print(
        f"Done in {elapsed:.1f} s: {len(runs)} runs, {len(failed)} failed "
        f"({len(unexpected)} unexpected), {skipped} skipped. "
        f"Wrote {' and '.join(written)}. Next: read {written[-1]}.",
        flush=True,
    )
    if unexpected and not arguments.allow_failures:
        for record in unexpected:
            print(
                f"  UNEXPECTED FAILURE {record['problem']} / {record['method']} "
                f"seed {record['seed']}: {record['error']}",
                flush=True,
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
