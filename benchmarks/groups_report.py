"""Write the tables of the comparisons for groups and operators from stored results.

Usage (from the repository root)::

    python benchmarks/groups_report.py           # rewrite the tables
    python benchmarks/groups_report.py --check   # fail if a table is out of date

The text of ``docs/research/groups-and-operators/COMPARISONS.md`` is written by hand.
Its tables stand between two comments with a name and are generated here from
``benchmarks/results/groups_and_operators.json``, so no number is copied by hand.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "groups_and_operators.json"
REPORT = ROOT / "docs" / "research" / "groups-and-operators" / "COMPARISONS.md"
Numbers = dict[str, Any]


def stored(name: str) -> Numbers:
    """Return the results of one case."""
    found: Numbers = json.loads(RESULTS.read_text(encoding="utf-8"))["cases"][name]
    return found


def table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Return a Markdown table; the first column is text, the others are numbers."""
    lines = [
        "| " + " | ".join(head) + " |",
        "|---|" + "---:|" * (len(head) - 1),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
    return "\n".join(lines)


def short(value: float | None) -> str:
    """Return a number with two digits."""
    if value is None:
        return "–"
    if value == 0.0:
        return "0"
    if 0.01 <= abs(value) < 100.0:
        return f"{value:.2g}"
    if 100.0 <= abs(value) < 1e6:
        return f"{value:,.0f}"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def seconds(value: float | None) -> str:
    """Return a time with its unit."""
    if value is None:
        return "–"
    if value < 1e-4:
        return "< 0.1 ms"
    if value < 0.0995:
        return f"{1000.0 * value:.2g} ms"
    return f"{value:.2g} s" if value < 9.95 else f"{value:.0f} s"


def filters() -> str:
    """Return the table of the two filters."""
    found = stored("filters")
    names = {"group": "on the group", "usual": "usual"}
    cases = {"no compass": "heading not measured", "compass": "heading measured"}
    rows = [
        [
            f"{names[kind]}, {title}",
            f"{n['claimed_degrees']:.2f}°",
            f"{n['real_degrees']:.2f}°",
            f"{n['normalized_square']:.2f}",
            seconds(n["seconds"]),
        ]
        for case, title in cases.items()
        for kind, n in found[case].items()
    ]
    head = ("Filter", "Claimed", "Real", "Real over claimed, squared", "Time per run")
    return table(head, rows)


def averaging() -> str:
    """Return the table of the networks of attitudes."""
    found = stored("averaging")
    rows = [
        [
            f"{angle} rad",
            f"{n['proved']} of {found['trials']}",
            f"{n['local_search_missed']} of {found['trials']}",
            seconds(n["seconds_with_proof"]),
            seconds(n["seconds_local"]),
        ]
        for angle, n in found.items()
        if isinstance(n, dict)
    ]
    head = (
        "Error of a measurement",
        "Best solution proved",
        "Missed by the local search",
        "Time with proof",
        "Time of the local search",
    )
    return table(head, rows)


def actions() -> str:
    """Return the table of the exponentials."""
    rows = [
        [
            f"{int(n):,}",
            seconds(v["seconds_action"]),
            short(v["bound"]),
            short(v.get("difference")),
            seconds(v.get("seconds_whole")),
            seconds(v.get("seconds_whole_scipy")),
        ]
        for n, v in stored("actions").items()
    ]
    head = (
        "Unknowns",
        "`exponential_action`",
        "Bound",
        "Difference",
        "`matrix_exponential`",
        "SciPy `expm`",
    )
    return table(head, rows)


def spectra() -> str:
    """Return the table of the eigenvalues from data."""
    found = stored("spectra")
    rows = []
    for key, entry in found.items():
        if not isinstance(entry, dict):
            continue
        noise = float(key.split()[1])
        cells = [short(noise) if noise else "none"]
        for limit in ("all", "0.1", "0.01", "1e-08"):
            n = entry[limit]
            cells.append(f"{n['kept'] - n['false']} true, {n['false']} false")
        rows.append(cells)
    head = ("Noise", "All", "Residual ≤ 0.1", "≤ 0.01", "≤ 1e-8")
    return table(head, rows)


def predictions() -> str:
    """Return the table of the tubes."""
    found = stored("predictions")
    small, large = found["start 0.02"], found["start 0.4"]
    names = {
        "degree 1, with products": "linearization",
        "degree 5, without products": "21 functions, no products",
        "degree 3, with products": "10 functions with products",
        "degree 5, with products": "21 functions with products",
    }
    rows = [
        [
            title,
            short(small[key]["radius"]),
            short(large[key]["radius"]),
            seconds(large[key]["seconds_model"]),
            seconds(large[key]["seconds_tube"]),
        ]
        for key, title in names.items()
    ]
    head = (
        "Model",
        "Radius, small swing",
        "Radius, large swing",
        "Time for the model",
        "Time per prediction",
    )
    return table(head, rows)


def reduction() -> str:
    """Return the table of the small models of a plate."""
    found = stored("reduction")
    rows = [
        [
            f"{title}, {n['states']}",
            short(n["error"]),
            short(n["bound"]),
            seconds(n["seconds"]),
        ]
        for title, kind in (("balanced states", "balanced"), ("sine waves", "waves"))
        for n in found["plate"][kind]
    ]
    head = (f"Model of {found['plate']['states']} states", "Error", "Bound", "Time")
    return table(head, rows)


def families() -> str:
    """Return the table of the models for all ratios."""
    found = stored("families")
    sizes = list(found)
    names = (
        "new reduction",
        "one space, any matrix",
        "one space, fixed parts",
        "interpolated spaces",
        "nearest given model",
    )
    rows = []
    for name in names:
        row = [name]
        for size in sizes:
            n = found[size][name]
            row += [seconds(n["seconds_before"]), seconds(n["seconds_each"])]
        last = found[sizes[-1]][name]
        row += [short(last["median_error"]), short(last["median_bound"])]
        rows.append(row)
    head = ["Way"]
    for size in sizes:
        head += [f"Before, {size}", "Each"]
    return table([*head, "Median error", "Median bound"], rows)


def memory() -> str:
    """Return the table of the solvers for equations with memory."""
    found = stored("memory")
    rows = []
    for case, title in (("smooth", "relaxation"), ("switched", "load switched on")):
        for n in found[case]["predictor_corrector"]:
            rows.append(
                [
                    f"{title}, predictor and corrector, {n['steps']:,} steps",
                    short(n["error"]),
                    short(n["error_at_end"]),
                    seconds(n["seconds"]),
                ]
            )
        for n in found[case]["collocation"]:
            named = ", time of the load named" if n["switches"] else ""
            if "refused" in n:
                cells = ["refused", "refused"]
            else:
                cells = [short(n["error"]), short(n["error_at_end"])]
            rows.append(
                [f"{title}, `solve_fractional`{named}", *cells, seconds(n["seconds"])]
            )
    return table(("Problem and method", "Largest error", "At the end", "Time"), rows)


def safety() -> str:
    """Return the table of the proofs of safety."""
    found = stored("safety")
    near, far = found["limit 2"], found["limit 3"]
    rows = [
        [
            name,
            short(near[name]["radius"]) if near[name]["radius"] else "none",
            seconds(near[name]["seconds"]),
            short(far[name]["radius"]) if far[name]["radius"] else "none",
            seconds(far[name]["seconds"]),
        ]
        for name in near
    ]
    head = ("Way", "Radius, limit 2", "Time", "Radius, limit 3", "Time")
    return table(head, rows)


def regions() -> str:
    """Return the table of the separate regions."""
    found = stored("regions")
    n = found["absorber"]
    sampled, proved, points = n["samples"], n["proved"], n["design points"]
    rows = [
        [
            f"{sampled['count']:,} samples",
            f"{sampled['probability']:.5f} ± {sampled['deviation']:.5f}",
            "–",
            seconds(sampled["seconds"]),
        ],
        [
            "`certify_regions`",
            f"{proved['low']:.5f} to {proved['high']:.5f}",
            str(proved["regions"]),
            seconds(proved["seconds"]),
        ],
        [
            "design points",
            "refused" if "refused" in points else short(points["sum_of_probabilities"]),
            "–" if "refused" in points else str(points["found"]),
            seconds(points["seconds"]),
        ],
    ]
    return table(("Way", "Probability", "Regions", "Time"), rows)


def planes() -> str:
    """Return the table of the plane limits."""
    rows = [
        [
            str(n["variables"]),
            f"{n['low']:.5f} to {n['high']:.5f}",
            f"{n['exact']:.5f}",
            seconds(n["seconds"]),
        ]
        for n in stored("regions")["plane"]
    ]
    return table(("Variables", "`certify_regions`", "Exact", "Time"), rows)


def moments() -> str:
    """Return the table of the moments."""
    found = stored("moments")
    rows = [
        [name, short(n["error"]), seconds(n["seconds"])]
        for name, n in found.items()
        if isinstance(n, dict)
    ]
    head = ("Way", f"Error of the variance {found['variance']:.4f}", "Time")
    return table(head, rows)


def mixtures() -> str:
    """Return the table of the random mixtures."""
    found = stored("mixtures")
    rows = []
    for name in ("several grids", "finest grid only"):
        n = found[name]
        samples = n["samples"]
        rows.append(
            [
                name,
                " + ".join(map(str, samples))
                if isinstance(samples, list)
                else str(samples),
                f"{n['estimate']:.2f} ± {n['deviation']:.2f}",
                seconds(n["seconds"]),
            ]
        )
    return table(("Sampling", "Pieces", "Mean conductivity", "Time"), rows)


TABLES: dict[str, Callable[[], str]] = {
    "filters": filters,
    "averaging": averaging,
    "actions": actions,
    "spectra": spectra,
    "predictions": predictions,
    "reduction": reduction,
    "families": families,
    "memory": memory,
    "safety": safety,
    "regions": regions,
    "planes": planes,
    "moments": moments,
    "mixtures": mixtures,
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
