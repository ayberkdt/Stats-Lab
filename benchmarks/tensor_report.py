"""Write the tables of the report on high-dimensional problems from the stored results.

Usage (from the repository root)::

    python benchmarks/tensor_report.py           # rewrite the tables
    python benchmarks/tensor_report.py --check   # fail if a table is out of date

The text of ``docs/research/tensor-mathematics/HIGH_DIMENSIONAL_BENCHMARK_REPORT.md`` is
written by hand. Its tables stand between two comments with a name and are generated
here, so that no number is copied by hand. The results come from
``benchmarks/tensor_*.py``. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
REPORT = (
    ROOT
    / "docs"
    / "research"
    / "tensor-mathematics"
    / "HIGH_DIMENSIONAL_BENCHMARK_REPORT.md"
)
Numbers = dict[str, Any]
Row = Sequence[str]


def stored(name: str) -> Numbers:
    """Return the results of one benchmark."""
    path = RESULTS / f"tensor_{name}.json"
    result: Numbers = json.loads(path.read_text(encoding="utf-8"))
    return result


def table(head: Row, rows: Sequence[Row]) -> str:
    """Return a Markdown table; the first column is text, the others are numbers."""
    lines = [
        "| " + " | ".join(head) + " |",
        "|---|" + "---:|" * (len(head) - 1),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
    return "\n".join(lines)


def short(value: float | None) -> str:
    """Return a number with one or two digits."""
    if value is None or not math.isfinite(value):
        return "–"
    if value == 0.0:
        return "0"
    if 0.0095 <= abs(value) < 9.5:
        return f"{value:.2f}" if abs(value) < 1.0 else f"{value:.1f}"
    if 9.5 <= abs(value) < 1e5:
        return f"{value:,.0f}"
    mantissa, exponent = f"{value:.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def share(value: float | None) -> str:
    """Return a relative error in percent."""
    if value is None:
        return "–"
    size = abs(100.0 * value)
    if size >= 9.95:
        return f"{size:.0f} %"
    if size >= 0.095:
        return f"{size:.1f} %"
    return "0 %" if size == 0.0 else f"{short(size)} %"


def seconds(value: float | None) -> str:
    """Return a time in seconds."""
    if value is None:
        return "–"
    if value < 0.095:
        return "< 0.1"
    return f"{value:.1f}" if value < 9.95 else f"{value:,.0f}"


def labelled(name: str, title: str, budget: Any) -> str:
    """Return the name of a method, with its tolerance if this is its budget."""
    if name in ("train", "proof", "equation"):
        return f"{title}, tolerance {budget:g}"
    return title


def count(value: float | None) -> str:
    """Return a number of runs."""
    return "–" if value is None else f"{value:,.0f}"


def megabytes(value: float | None) -> str:
    """Return a size of memory."""
    return "< 1" if value is not None and value < 0.95 else count(value)


# Targets.


def targets() -> str:
    """Return every target with what was measured."""
    lines = ["| Class of problem | Target | Measured |", "|---|---|---|"]
    for key, found in stored("targets")["classes"].items():
        verdict = "met" if found["met"] else "**missed**"
        text = measured(key, found["numbers"])
        lines.append(f"| {found['title']} | {verdict} | {text} |")
    return "\n".join(lines)


def measured(key: str, n: Numbers) -> str:
    """Return one sentence with the numbers of a class of problems."""
    match key:
        case "truncation":
            gap = short(n["largest_difference_of_reported_and_true_error"])
            broken = n["cases_where_a_rank_limit_broke_the_tolerance"]
            return (
                f"{n['cases']:,} tables: reported and true error differ by {gap} at "
                f"most; {broken} tolerances broken by a rank limit, "
                f"{n['of_these_without_a_report']} of them without a report"
            )
        case "operators":
            gap = short(n["largest_relative_difference"])
            broken = n["broken_bounds_of_the_spectral_norm"]
            return (
                f"{n['cases']:,} cases: largest difference {gap}, {broken} broken "
                "bounds of the norm"
            )
        case "honesty":
            wrong = n["called_converged_with_a_larger_dense_residual"]
            return f"{n['cases']:,} systems, {wrong} false claims"
        case "accuracy":
            rows = n["rows"]
            error = short(max(row["error"] for row in rows))
            first, last = rows[0]["indices"], rows[-1]["indices"]
            return f"{first} to {last} indices: error at most {error}"
        case "timing":
            fast, slow = (n[k]["median_seconds"] for k in ("numpy", "python"))
            return f"{fast:.1f} s with NumPy, {slow:.0f} s in plain Python"
        case "inverse":
            terms = n["terms_for_condition_1e6_and_error_1e-8"]
            return (
                f"{n['cases']} cases, {n['broken_bounds']} broken bounds; {terms} terms"
            )
        case "completion":
            few = n["cases_with_too_few_entries"]
            return (
                f"{n['found']} of {n['cases']} tables found, "
                f"{n['false_success_among_these']} false claims; with too few entries "
                f"{n['false_success_with_too_few_entries']} false claims in {few} cases"
            )
        case "low_rank_dynamics":
            orders = " and ".join(
                f"{min(v):.2f} to {max(v):.2f}" for v in n["observed_orders"].values()
            )
            changed = n["cases_with_a_change_of_three_or_more"]
            return (
                f"orders {orders}; the error changes by a factor of three or more in "
                f"{changed} of {n['cases']} cases, by {n['largest_change']:.1f} at most"
            )
        case "derivatives":
            gap = short(max(n["largest_difference"].values()))
            return f"{n['cases']} cases: largest difference {gap}"
        case "densities":
            laws = n["normal_laws"]
            evidence = short(max(law["error_of_log_evidence"] for law in laws))
            quantiles = short(max(law["error_of_quantiles"] for law in laws))
            return (
                f"evidence within {evidence}, quantiles within {quantiles} "
                f"deviations{coverage(n)}"
            )
        case "elliptic":
            found = ratios(n["rows"])
            return (
                f"{len(n['rows'])} cases, the bound is {min(found):.0f} to "
                f"{max(found):.0f} times the error where this is known"
            )
        case "fokker_planck":
            rows = n["linear_processes_64_cells"]
            names = ("error_of_the_mean_over_sd", "relative_error_of_the_covariance")
            moments = share(max(row[name] for row in rows for name in names))
            mass = short(max(abs(row["mass"]) for row in rows))
            gap = short(n["two_states"]["difference_of_the_densities"])
            return (
                f"densities within {gap} of `DiffusionGrid`; moments within {moments}; "
                f"mass within {mass}"
            )
        case "feedback":
            error = short(max(row["relative_error_of_the_value"] for row in n["rows"]))
            return f"one to six states: value within {error}"
        case "calculus":
            gap = short(max(n["largest_relative_error"].values()))
            broken = n["broken_bianchi_identities_in_fractions"]
            return f"curvatures within {gap}; {broken} broken identities in fractions"
    raise KeyError(key)


def ratios(rows: Sequence[Numbers]) -> list[float]:
    """Return bounds over true errors, where the true error is known well enough."""
    return [
        r["bound"] / r["true_error"]
        for r in rows
        if r["true_error"] > 10.0 * r["true_error_known_to"]
    ]


def coverage(numbers: Numbers) -> str:
    """Return the coverage of the intervals for the posterior."""
    found = [
        case["coverage_of_95_percent_intervals"]
        for case in numbers.get("coverage", {}).values()
    ]
    text = " and ".join(f"{100.0 * share:.1f} %" for share in found)
    return f"; intervals cover {text}" if found else ""


# Benchmark A.

ERRORS = ("mean", "sd", "quantile", "chance", "first")
HEAD_A = (
    "Method",
    "Runs",
    "Mean",
    "Deviation",
    "99 % quantile",
    "Event",
    "First indices",
    "Time [s]",
    "Memory [MB]",
)


# The tables show some of the numbers of points. ``needed`` uses all of them.
SHOWN = {"monte-carlo": (256, 4096, 65536), "sobol-points": (256, 4096, 65536)}


def propagation(problem: str) -> str:
    """Return the errors of all methods for one problem."""
    data = stored("uncertainty")
    rows = []
    for name, title in data["methods"].items():
        for line in data["results"][problem].get(name, []):
            if name in SHOWN and line["budget"] not in SHOWN[name]:
                continue
            rows.append(
                (
                    labelled(name, title, line["budget"]),
                    count(line["runs"]),
                    *(share(line.get(key)) for key in ERRORS),
                    seconds(line["seconds"]),
                    megabytes(line.get("peak_megabytes")),
                )
            )
    return table(HEAD_A, rows)


def needed(quantity: str, limit: float) -> str:
    """Return the runs that every method needs for an accuracy, against the rank.

    For a method with a bound of its error the bound counts, not the error.
    """
    data = stored("uncertainty")
    waves = [key for key in data["results"] if key.startswith("waves-")]
    waves.sort(key=lambda key: int(key.split("-")[1]))
    head = ("Method", *(f"rank {2 * int(k.split('-')[1])}" for k in waves))
    rows = []
    for name, title in data["methods"].items():
        cells = []
        for key in waves:
            lines = [r for r in data["results"][key].get(name, []) if quantity in r]
            errors = [r.get(f"{quantity}_bound", r[quantity]) for r in lines]
            good = [r for r, e in zip(lines, errors, strict=True) if e <= limit]
            if good:
                best = min(good, key=lambda r: (r["runs"], r["seconds"]))
                cells.append(f"{count(best['runs'])} ({seconds(best['seconds'])} s)")
            elif lines:
                cells.append(f"not reached: {share(min(errors))}")
            else:
                cells.append("–")
        if any(cell != "–" for cell in cells):
            rows.append((title, *cells))
    return table(head, rows)


def proofs() -> str:
    """Return the proved bounds for all problems."""
    data = stored("uncertainty")
    rows = []
    for key, problem in data["problems"].items():
        for name in ("proof", "equation"):
            lines = data["results"][key].get(name, [])
            if not lines:
                continue
            line = min(lines, key=lambda r: r["mean_bound"])
            low, high = line["proved_chance"]
            rows.append(
                (
                    problem["title"],
                    short(line["largest_rank"]),
                    share(line["mean_bound"]),
                    share(line["sd_bound"]),
                    f"{short(low)} to {short(high)}",
                    str(line["degree"]),
                    seconds(line["seconds"]),
                    seconds(line["seconds_of_the_event"]),
                )
            )
    head = (
        "Problem",
        "Rank",
        "Mean",
        "Deviation",
        "Event, 0.01",
        "Moments",
        "Time [s]",
        "Time of the event [s]",
    )
    return table(head, rows)


# Benchmarks B to D.


def flights(flight: str) -> str:
    """Return the errors for one flight to the Moon."""
    data = stored("orbit")
    found = data["flights"][flight]
    rows = []
    for name, title in data["methods"].items():
        for line in found["methods"][name]:
            rows.append(
                (
                    labelled(name, title, line["budget"]),
                    count(line["runs"]),
                    *(share(line.get(k)) for k in ("mean", "sd", "quantile", "loss")),
                    share(line.get("error_at_points")),
                    seconds(line["seconds"]),
                )
            )
    head = (
        "Method",
        "Runs",
        "Mean",
        "Deviation",
        "1 % quantile",
        "Probability of loss",
        "Single points",
        "Time [s]",
    )
    return table(head, rows)


def above(ratio: float | None) -> str:
    """Return how far a cost is above the best one."""
    if ratio is None:
        return "–"
    if ratio >= 10.0:
        return f"{ratio:,.0f} times"
    return f"{100.0 * abs(ratio - 1.0):.2f} %"


def feedback() -> str:
    """Return the costs of all feedback laws."""
    rows = []
    for system in stored("control")["systems"].values():
        for name, law in system["laws"].items():
            rows.append(
                (
                    f"{system['title']}, {name}",
                    above(law.get("mean_cost_over_best")),
                    above(law.get("largest_cost_over_best")),
                    str(law.get("largest_rank", "–")),
                    short(law.get("residual")),
                    str(law["starts_that_left_the_box"]),
                    "yes" if law.get("converged", True) else "**no**",
                    seconds(law["seconds"]),
                )
            )
    head = (
        "System, method",
        "Mean cost above the best",
        "Largest",
        "Rank",
        "Residual",
        "Starts that left the box",
        "Converged",
        "Time [s]",
    )
    return table(head, rows)


def posteriors() -> str:
    """Return the accuracy of all methods for the inverse problem."""
    data = stored("inverse")
    rows = []
    for name, title in data["methods"].items():
        line = data["accuracy"][name]
        rows.append(
            (
                title,
                count(line["runs"]),
                *(short(line.get(k)) for k in ("mean", "covariance", "quantiles")),
                short(line.get("evidence")),
                share(data["calibration"][name]["coverage"]),
                share(data["wrong_model"][name]["coverage"]),
                seconds(line["seconds"]),
            )
        )
    head = (
        "Method",
        "Runs",
        "Means",
        "Covariance",
        "Quantiles",
        "Log evidence",
        "Coverage",
        "Coverage, wrong model",
        "Time [s]",
    )
    return table(head, rows)


TABLES: dict[str, Callable[[], str]] = {
    "targets": targets,
    "wing": lambda: propagation("wing"),
    "wall": lambda: propagation("wall"),
    "network": lambda: propagation("network"),
    "runs-for-the-deviation": lambda: needed("sd", 0.01),
    "runs-for-the-event": lambda: needed("chance", 0.1),
    "proofs": proofs,
    "flight-mild": lambda: flights("mild"),
    "flight-strong": lambda: flights("strong"),
    "feedback": feedback,
    "posteriors": posteriors,
}
PLACE = re.compile(r"<!-- table: ([a-z-]+) -->\n.*?<!-- end -->", re.DOTALL)


def filled(text: str) -> str:
    """Return the report with fresh tables.

    Raises:
        KeyError: If the report names a table that does not exist.

    """
    return PLACE.sub(
        lambda place: f"<!-- table: {place[1]} -->\n{TABLES[place[1]]()}\n<!-- end -->",
        text,
    )


def main(argv: list[str]) -> int:
    """Rewrite or check the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args(argv)
    old = REPORT.read_text(encoding="utf-8")
    new = filled(old)
    if options.check:
        if new != old:
            print("the tables of the report are out of date")
            return 1
        print("the tables of the report are current")
        return 0
    REPORT.write_text(new, encoding="utf-8", newline="\n")
    print(f"wrote {len(PLACE.findall(new))} tables")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
