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
    ("Band with side part, each hour", ("band", "side"), None),
    ("LQR, each hour", ("quadratic",), None),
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


if __name__ == "__main__":
    main()
