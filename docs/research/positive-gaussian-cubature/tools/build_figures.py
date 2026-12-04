"""Figure and tables of the positive-cubature programme note.

Reads ``benchmarks/results/positive_cubature.json`` (written by
``python benchmarks/positive_cubature.py``) and writes

* ``figures/points_by_dimension.png`` and ``.svg``: the number of points of
  every rule of degree five and seven against the dimension, with Moller's
  lower bound for any rule of that degree (as quoted by Hinrichs and Novak,
  2007, eq. (1));
* ``figures/noise_gain_by_dimension.png`` and ``.svg``: ``sqrt(sum w_i^2)``,
  the standard deviation of the estimate when every evaluation carries
  independent unit noise (at most one for non-negative weights summing to
  one); Stroud 5-3 is left out (it lies on the positive rule, 0.10 to 0.22);

  the audit report of each figure goes next to it (``.denetim.txt``);
* ``tables/benchmark.md``: the Markdown tables of the note (``datawiz.Tablo``:
  counts exact, columns spread over three or more decades in scientific
  notation), with the audit lines of ``datawiz.tablo.denetle`` on the raw
  frames in ``tables/table_audit.txt``.

Needs the ``datawiz`` package (not a dependency of the library) and
matplotlib. Run from the repository root:
``python docs/research/positive-gaussian-cubature/tools/build_figures.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import datawiz as dw
from datawiz import tablo

ROOT = Path(__file__).resolve().parents[4]
NOTE = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/results/positive_cubature.json"

LABELS = {
    "positive": "Positive (this library)",
    "smolyak": "Smolyak",
    "symmetric": "Fully symmetric",
    "stroud": "Stroud 5-3",
}
SMOOTH = ("exp", "cos", "bump", "prodcos", "quadexp")


def moller(d: int, degree: int) -> float:
    """Return Moller's lower bound for a rule of degree five or seven."""
    if degree == 5:
        return d * d + d + 1
    return (d**3 + 3 * d * d + 8 * d) / 3


def figure(
    records: list[dict], key: str, ylabel: str, ticks, name: str, methods: tuple
) -> None:
    """Draw ``key`` of the deterministic rules ``methods`` against the dimension."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    fig, axes = dw.figur("web", hedef="web-640", oran=0.55, ncols=2, sharey=True)
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {
        m: cycle[i]
        for i, m in enumerate(("positive", "smolyak", "symmetric", "stroud"))
    }
    for ax, degree, letter in zip(axes, (5, 7), "ab", strict=True):
        dims = sorted({r["d"] for r in records if r["degree"] == degree})
        if key == "points":
            ax.plot(
                dims,
                [moller(d, degree) for d in dims],
                color="0.6",
                linestyle="--",
                linewidth=1.0,
                label="Lower bound (Möller)",
            )
        for method in methods:
            rows = sorted(
                (r["d"], r[key])
                for r in records
                if r["method"] == method and r["degree"] == degree
            )
            if not rows:
                continue
            xs, ys = zip(*rows, strict=True)
            ax.plot(
                xs,
                ys,
                marker="o",
                markersize=4,
                linewidth=2.2 if method == "positive" else 1.4,
                color=colors[method],
                label=LABELS[method],
            )
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))
        ax.set_xticks(dims)
        ax.set_xlabel("Dimension d")
        ax.set_title(f"({letter}) degree {degree}", loc="left")
        dw.etiket.cizgi_sonu(ax)
    axes[0].set_ylabel(ylabel)
    out = NOTE / "figures" / name
    result = dw.kaydet(fig, str(out), bicimler=("png", "svg"), iz=False)
    if result.get("hata"):
        raise SystemExit(f"figure audit has errors: {name}")


def tables(records: list[dict]) -> str:
    """Return the Markdown tables and write the audit lines."""
    import pandas as pd

    rows = []
    for r in records:
        if r["method"] in ("monte_carlo", "sobol"):
            continue
        smooth = max(r["errors"][k] for k in SMOOTH)
        rows.append(
            {
                "Degree": r["degree"],
                "d": r["d"],
                "Method": LABELS[r["method"]],
                "Points": r["points"],
                "Min weight": r["min_weight"],
                "L1 norm of w": r["weight_l1"],
                "Noise gain": r["noise_gain"],
                "PSD failures / 200": r["psd_failures"],
                "Worst smooth error": smooth,
                "Build (s)": r["build_seconds"],
                "Peak memory (MB)": r["build_peak_bytes"] / 1e6,
            }
        )
    rules = pd.DataFrame(rows)
    budget = []
    for r in records:
        if r["method"] not in ("positive", "monte_carlo", "sobol"):
            continue
        for k in (*SMOOTH, "abs"):
            budget.append(
                {
                    "Degree": r["degree"],
                    "d": r["d"],
                    "Integrand": k,
                    "Method": r["method"],
                    "Error": r["errors"][k],
                }
            )
    wide = (
        pd.DataFrame(budget)
        .pivot_table(index=["Degree", "d", "Integrand"], columns="Method")["Error"]
        .reset_index()
        .rename(
            columns={
                "positive": "Positive rule",
                "sobol": "Sobol (RMS)",
                "monte_carlo": "Monte Carlo (RMS)",
            }
        )
    )
    audit = [*tablo.denetle(rules), *tablo.denetle(wide)]
    (NOTE / "tables").mkdir(exist_ok=True)
    (NOTE / "tables/table_audit.txt").write_text(
        "\n".join(str(a) for a in audit) + "\n", encoding="utf-8"
    )
    return dw.Tablo(rules).markdown() + "\n\n" + dw.Tablo(wide).markdown() + "\n"


def main() -> None:
    """Build the figure and the tables."""
    records = json.loads(DATA.read_text(encoding="utf-8"))["records"]
    figure(
        records,
        "points",
        "Points",
        [30, 100, 300, 1000, 3000, 10000],
        "points_by_dimension",
        ("stroud", "symmetric", "smolyak", "positive"),
    )
    figure(
        records,
        "noise_gain",
        "Noise gain, sqrt(sum w²)",
        [0.01, 0.1, 1, 10, 100, 1000],
        "noise_gain_by_dimension",
        ("symmetric", "smolyak", "positive"),
    )
    (NOTE / "tables").mkdir(exist_ok=True)
    (NOTE / "tables/benchmark.md").write_text(tables(records), encoding="utf-8")


if __name__ == "__main__":
    main()
