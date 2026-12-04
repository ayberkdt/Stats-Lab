"""Figures and tables of the orbital directional-cubature note.

Reads ``benchmarks/results/orbital_directional_cubature.json`` (written by
``python benchmarks/orbital_directional_cubature.py``) and writes

* ``figures/moment_error_by_points.png`` and ``.svg``: the Mahalanobis error
  of the propagated mean against the number of points, for the isotropic rules
  and the directional rules with complement degree three and five, in the two
  J2 cases propagated for 100 periods;
* ``figures/pc_ratio.png`` and ``.svg``: the ratio of the linearized and of the
  exact-moment Gaussian collision probability to Monte Carlo, with the
  Monte Carlo 95% interval;

  the audit report of each figure goes next to it (``.denetim.txt``);
* ``tables/benchmark.md``: the Markdown tables of the note
  (``datawiz.Tablo``), with the audit lines of ``datawiz.tablo.denetle`` on the
  raw frames in ``tables/table_audit.txt``.

Needs the ``datawiz`` package (not a dependency of the library), pandas and
matplotlib. Run from the repository root:
``python docs/research/orbital-directional-cubature/tools/build_figures.py``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import datawiz as dw
from datawiz import tablo

ROOT = Path(__file__).resolve().parents[4]
NOTE = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/results/orbital_directional_cubature.json"

ISOTROPIC = ("positive-3", "positive-5", "positive-7", "symmetric-7", "symmetric-9")


def _case_label(case: dict) -> str:
    """Return a short label of a moment case."""
    dyn = "J2" if case["dynamics"] == "j2" else "Two-body"
    return (
        f"{dyn}, {case['sigma_position_km']:g} km / "
        f"{case['sigma_velocity_km_s'] * 1e3:g} m/s, {case['periods']} periods"
    )


def moment_figure(cases: list[dict]) -> None:
    """Draw the mean error against the number of points."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    chosen = [c for c in cases if c["dynamics"] == "j2" and c["periods"] == 100]
    fig, axes = dw.figur("web", hedef="web-640", oran=0.55, ncols=2, sharey=True)
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    series = {
        "Isotropic rules": (lambda r: r["rule"] in ISOTROPIC, cycle[1], 1.4),
        "Directional, complement degree 3": (
            lambda r: r["rule"].startswith("directional") and r["rule"][-2:] == "-3",
            cycle[0],
            2.2,
        ),
        "Directional, complement degree 5": (
            lambda r: r["rule"].startswith("directional") and r["rule"][-2:] == "-5",
            cycle[2],
            2.2,
        ),
    }
    for ax, case, letter in zip(axes, chosen, "ab", strict=True):
        for name, (keep, color, width) in series.items():
            rows = sorted(
                (r["points"], r["mean_error"]) for r in case["rules"] if keep(r)
            )
            xs, ys = zip(*rows, strict=True)
            ax.plot(
                xs,
                ys,
                marker="o",
                markersize=4,
                linewidth=width,
                color=color,
                label=name,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(FixedLocator([10, 30, 100, 300, 1000]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))
        ax.yaxis.set_major_locator(FixedLocator([1e-11, 1e-8, 1e-5, 1e-2, 1]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"$10^{{{round(math.log10(v))}}}$")
        )
        ax.set_xlabel("Points")
        ax.set_title(
            f"({letter}) {case['sigma_position_km']:g} km / "
            f"{case['sigma_velocity_km_s'] * 1e3:g} m/s, drift "
            f"{case['drift_sd_rad']:.2f} rad",
            loc="left",
        )
    axes[0].set_ylabel("Mean error (reference SD)")
    dw.lejant.ortak(fig)
    out = NOTE / "figures" / "moment_error_by_points"
    result = dw.kaydet(fig, str(out), bicimler=("png", "svg"), iz=False)
    if result.get("hata"):
        raise SystemExit("figure audit has errors: moment_error_by_points")


def pc_figure(pcs: list[dict]) -> None:
    """Draw the Pc ratios to Monte Carlo as a dot plot on a log axis."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    fig, ax = dw.figur("web", hedef="web-640", oran=0.6)
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    labels = []
    for i, r in enumerate(pcs):
        mc = r["monte_carlo"]
        p, se = mc["pc"], mc["standard_error"]
        ax.plot(
            [1 - 1.96 * se / p, 1 + 1.96 * se / p],
            [i, i],
            color="0.75",
            linewidth=5,
            solid_capstyle="butt",
        )
        ax.plot(
            r["linear_pc"] / p,
            i,
            "o",
            color=cycle[0],
            markersize=6,
            label="Linearized covariance" if i == 0 else None,
        )
        ax.plot(
            r["exact_moment_gaussian_pc"] / p,
            i,
            "s",
            color=cycle[1],
            markersize=6,
            label="Exact propagated moments" if i == 0 else None,
        )
        labels.append(
            f"{r['sigma_position_km']:g} km, {r['periods']} periods, "
            f"{r['crossing_deg']:g} deg"
        )
    ax.axvline(1.0, color="0.4", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.002, 1.5)
    ax.xaxis.set_major_locator(FixedLocator([0.003, 0.01, 0.03, 0.1, 0.3, 1]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks(range(len(pcs)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Gaussian Pc / Monte Carlo Pc")
    ax.set_ylabel("Conjunction case")
    dw.lejant.yerlestir(ax)
    out = NOTE / "figures" / "pc_ratio"
    result = dw.kaydet(fig, str(out), bicimler=("png", "svg"), iz=False)
    if result.get("hata"):
        raise SystemExit("figure audit has errors: pc_ratio")


def tables(data: dict) -> str:
    """Return the Markdown tables and write the audit lines."""
    import pandas as pd

    rows = []
    for c in data["moments"]:
        for r in c["rules"]:
            rows.append(
                {
                    "Case": _case_label(c),
                    "Drift SD (rad)": c["drift_sd_rad"],
                    "Rule": r["rule"],
                    "Points": r["points"],
                    "Mean error": r["mean_error"],
                    "Covariance error": r["cov_error"],
                }
            )
    moments = pd.DataFrame(rows)
    checks = pd.DataFrame(
        [
            {
                "Case": _case_label(c),
                "Reference": c["reference"],
                "Reference vs check, mean": c["reference_vs_check"]["mean_error"],
                "Monte Carlo vs reference, mean": c["monte_carlo"]["mean_error"],
                "Monte Carlo standard error": c["monte_carlo"]["mean_standard_error"],
            }
            for c in data["moments"]
        ]
    )
    pcs = pd.DataFrame(
        [
            {
                "Initial SD (km)": r["sigma_position_km"],
                "Periods": r["periods"],
                "Crossing (deg)": r["crossing_deg"],
                "Radius (m)": r["hard_body_radius_m"],
                "Monte Carlo Pc": r["monte_carlo"]["pc"],
                "MC standard error": r["monte_carlo"]["standard_error"],
                "Linear / MC": r["linear_pc"] / r["monte_carlo"]["pc"],
                "Exact moments / MC": r["exact_moment_gaussian_pc"]
                / r["monte_carlo"]["pc"],
            }
            for r in data["collision_probability"]
        ]
    )
    audit = [*tablo.denetle(moments), *tablo.denetle(checks), *tablo.denetle(pcs)]
    (NOTE / "tables").mkdir(exist_ok=True)
    (NOTE / "tables/table_audit.txt").write_text(
        "\n".join(str(a) for a in audit) + "\n", encoding="utf-8"
    )
    return "\n\n".join(dw.Tablo(t).markdown() for t in (moments, checks, pcs)) + "\n"


def main() -> None:
    """Build the figures and the tables."""
    data = json.loads(DATA.read_text(encoding="utf-8"))
    moment_figure(data["moments"])
    pc_figure(data["collision_probability"])
    (NOTE / "tables/benchmark.md").write_text(tables(data), encoding="utf-8")


if __name__ == "__main__":
    main()
