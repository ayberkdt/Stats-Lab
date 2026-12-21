"""Draw the figures of the fuel study from the stored benchmark results.

Needs the figure package ``datawiz`` of the author, which is not part of the library.
"""

from __future__ import annotations

import json
from pathlib import Path

import datawiz as dw
import numpy as np

from uncertis.engineering.aerospace import limited_correction_rate

HERE = Path(__file__).parent
RESULTS = HERE.parents[3] / "benchmarks" / "results"
EDGE = 0.9241388730045918
SERIES = (
    ("Band with side part, each step", ("band", "side"), None),
    ("LQR, each step", ("quadratic",), None),
    ("LQR, 8 per revolution", ("quadratic",), 8),
    ("Target point, 8 per revolution", ("target",), 8),
)


def load(name: str) -> dict:
    """Return stored results."""
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def main() -> None:
    """Draw both figures."""
    s = dw.Seti(
        str(HERE / "fuel_floor.seti.json"), hedef="genel-cift", palet="okabe-ito"
    )
    s.nicelik("error", "Position error, RMS", "km", eksen="x", olcek="log")
    s.nicelik("fuel", "Fuel", "m/s per year", eksen="y", olcek="log")
    s.nicelik("impulse", "Smallest impulse", "mm/s", eksen="x")
    s.nicelik("gap", "Growth times between chances", None, eksen="x")
    s.nicelik("ratio", "Cost relative to the least", None, eksen="y", sinir=(0.9, 2.6))
    for name, *_ in SERIES:
        s.varlik(name)
    s.varlik("Earth-Moon L2 halo")
    s.varlik("Sun-Earth L2 halo", baglam=True)
    s.varlik("Cut to the best band")
    s.varlik("Correction to zero", baglam=True)
    s.nicelik("closest", "Closest approach to the Moon", "km", eksen="x", olcek="log")
    s.varlik("LQ rule, daily", baglam=True)
    s.varlik("Trained rule, hourly", renk="#000000")
    s.varlik("Trained rule, daily", renk="#882255")

    rows = load("station_keeping_baselines")["holdout"]
    sure = load("station_keeping_certificates")["orbits"]
    fig, axes = s.figur(oran=0.48, mozaik=[["a", "b"]])
    for key, orbit in (
        ("a", "Earth-Moon L2 halo"),
        ("b", "Earth-Moon L2, near the Moon"),
    ):
        ax = axes[key]
        for name, rules, split in SERIES:
            line = sorted(
                (r["rms_km"], r["fuel_m_s_year"])
                for r in rows
                if r["orbit"] == orbit
                and r["rule"] in rules
                and r["times_per_revolution"] == split
                and (r["rule"] != "band" or r["value"] == 1.0)
                and (r["rule"] != "side" or r["value"] < 1.0)
                and r["fuel_m_s_year"] < 4.0
                and r["rms_km"] < 1e4
            )
            x, y = np.array(line).T
            ax.plot(x, y, **s.stil(name, "cizgi", isaretli=True))
        floor = next(
            r["floor"]
            for r in sure
            if r["orbit"] == orbit and r["corrections"] == "free"
        )
        s.eksen(ax, x="error", y="fuel")
        ax.axhline(floor, color="0.35", lw=0.8, ls=(0, (1, 1.5)))
        ax.annotate(
            "certified floor",
            (0.02, floor),
            xycoords=("axes fraction", "data"),
            xytext=(0, 5),
            textcoords="offset points",
            ha="left",
            va="bottom",
            color="0.35",
        )
        ax.set_title(orbit)
    axes["b"].set_ylabel("Fuel (m/s per year)")
    s.panel_harfleri([axes["a"], axes["b"]])
    dw.lejant.ortak(fig)
    s.kaydet(fig, str(HERE / "fuel_accuracy"))

    limits = load("station_keeping_impulses")
    fig, axes = s.figur(oran=0.42, mozaik=[["a", "b"]])
    ax = axes["a"]
    size = np.linspace(0.0, 30.0, 121)
    for r in limits["orbits"]:
        if r["orbit"] not in ("Earth-Moon L2 halo", "Sun-Earth L2 halo"):
            continue
        ratio = [
            limited_correction_rate(
                1.0, 1.0, response=1.0, smallest=v / r["unit_mm_s"]
            ).cost
            / EDGE
            for v in size
        ]
        ax.plot(size, ratio, **s.stil(r["orbit"], "cizgi"))
        first = r["orbit"].startswith("Earth")
        i = 80 if first else 105
        ax.annotate(
            r["orbit"],
            (size[i], ratio[i]),
            xytext=(-14, 6) if first else (0, -26),
            textcoords="offset points",
            ha="right" if first else "center",
        )
    s.eksen(ax, x="impulse", y="ratio")
    ax = axes["b"]
    regular = [
        r for r in limits["regular_times"] if r["growth_times_between_chances"] <= 2.0
    ]
    gap = [r["growth_times_between_chances"] for r in regular]
    for name, field in (
        ("Cut to the best band", "cost"),
        ("Correction to zero", "cost_to_zero"),
    ):
        ax.plot(gap, [r[field] / EDGE for r in regular], **s.stil(name, "cizgi"))
    s.eksen(ax, x="gap", y="ratio")
    ax.annotate("cut to the best band", (0.95, 1.36), xytext=(0.75, 1.08))
    ax.annotate("correction to zero", (0.2, 2.14), xytext=(0.27, 2.14))
    s.panel_harfleri([axes["a"], axes["b"]])
    s.kaydet(fig, str(HERE / "operational_limits"))
    accuracy(s)
    family(s)


def accuracy(s: dw.Seti) -> None:
    """Draw the floor for all coordinates and three rules."""
    flown = load("station_keeping_fair")["result"]
    fig, axes = s.figur(oran=0.48, mozaik=[["a", "b"]], sharey=True)
    for key, file, orbit in (
        ("a", "station_keeping_accuracy_L2", "Earth-Moon L2 halo"),
        ("b", "station_keeping_accuracy_L1", "Earth-Moon L1 halo"),
    ):
        ax, row = axes[key], load(file)
        low, high = row["floor_run"], row["rule_run"]
        known = low["navigation_error_km2"]
        error = np.geomspace(0.4, 10.0, 200)
        lines = [
            g - 3.0 * e - a * (error**2 - known)
            for a, g, e in zip(
                low["prices"], low["mean_m_s_year"], low["error_m_s_year"], strict=True
            )
        ]
        floor = np.max([*lines, np.full(200, row["scalar_floor"])], axis=0)
        ax.fill_between(error, 0.6, floor, color="0.9", lw=0)
        ax.plot(error, floor, color="0.35", lw=0.8, ls=(0, (1, 1.5)))
        ax.annotate(
            "below the lower bound",
            (0.05, 0.05),
            xycoords="axes fraction",
            color="0.35",
        )
        points = sorted(zip(high["square_km2"], high["fuel_m_s_year"], strict=True))
        x, y = np.array([(np.sqrt(q + known), f) for q, f in points]).T
        ax.plot(x, y, **s.stil("Trained rule, hourly", "cizgi", isaretli=True))
        for name, rule in (
            ("Trained rule, daily", "trained rule"),
            ("LQ rule, daily", "linear quadratic"),
        ):
            line = sorted(
                {
                    (r["rms_km"], r["fuel_m_s_year"])
                    for r in flown
                    if (r["orbit"], r["smallest_mm_s"], r["rule"]) == (orbit, 1.0, rule)
                }
            )
            ax.plot(*np.array(line).T, **s.stil(name, "cizgi", isaretli=True))
        s.eksen(ax, x="error", y="fuel")
        ax.set_xlim(0.4, 11.0)
        ax.set_ylim(0.6, 3.6)
        ax.set_yticks([0.6, 1.0, 1.5, 2.0, 3.0], ["0.6", "1", "1.5", "2", "3"])
        ax.set_title(orbit)
    axes["b"].set_ylabel("")
    s.panel_harfleri([axes["a"], axes["b"]])
    dw.lejant.ortak(fig)
    s.kaydet(fig, str(HERE / "accuracy_bounds"))


def family(s: dw.Seti) -> None:
    """Draw the floor and the fuel at 1 km along the halo family."""
    rows = [r for r in load("station_keeping_family") if r["closest_km"] > 1737.4]
    fig, ax = s.figur(oran=0.55)
    x = [r["closest_km"] for r in rows]
    y = [r["quadratic_rule_m_s_year"]["every 24 h"]["1.0"] for r in rows]
    ax.plot(x, y, **s.stil("LQ rule, daily", "cizgi"))
    # A gap where the orbit has no growing mode or two of them.
    y = [r["floor_m_s_year"] if r["growing_modes"] == 1 else np.nan for r in rows]
    ax.plot(x, y, color="0.35", lw=1.2, marker="o", ms=2.5)
    s.eksen(ax, x="closest", y="fuel")
    ax.annotate(
        "LQ rule, daily, 1 km RMS",
        (9000, 1.3),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
    )
    ax.annotate(
        "floor of the growing mode",
        (24000, 0.42),
        xytext=(-6, 6),
        textcoords="offset points",
        ha="right",
        color="0.35",
    )
    s.kaydet(fig, str(HERE / "family"))


if __name__ == "__main__":
    main()
