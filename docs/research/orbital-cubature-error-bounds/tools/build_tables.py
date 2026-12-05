"""Tables of the orbital cubature error-bound note.

Reads ``docs/research/orbital-cubature-error-bounds/check_bound.json`` (written
by ``tools/check_bound.py --output``) and writes ``tables/tables.md``, the
Markdown tables of the note (``datawiz.Tablo``), with the audit lines of
``datawiz.tablo.denetle`` on the raw frames in ``tables/table_audit.txt``.

Needs the ``datawiz`` package (not a dependency of the library) and pandas. Run
from the repository root:
``python docs/research/orbital-cubature-error-bounds/tools/build_tables.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import datawiz as dw
import pandas as pd
from datawiz import tablo

NOTE = Path(__file__).resolve().parents[1]
SCIENTIFIC = {
    "Measured",
    "Line model",
    "Complement floor",
    "Model + floor",
    "Line bound (Thm 1)",
    "Direct",
    "Whole-line Lemma 1",
}


def _case(row: dict) -> str:
    """Return a short case label."""
    sigma = row["sigma_position_km"]
    name = "J2" if row.get("dynamics") == "j2" else "Two-body"
    return f"{name}, {sigma:g} km, {row['periods']} periods"


def benchmark_table(data: dict) -> pd.DataFrame:
    """Return stored errors against the line model, line bound and floor."""
    rows = []
    for r in data["benchmark"]:
        rows.append(
            {
                "Case": _case(r),
                "Drift SD (rad)": round(r["drift_sd_rad"], 2),
                "m": r["m"],
                "k": r["k"],
                "Measured": r["measured"],
                "Line model": r["line_model"],
                "Complement floor": (
                    float("nan") if r["k"] != 3 else r["complement_floor"]
                ),
                "Model + floor": r["model_plus_floor"],
                "Line bound (Thm 1)": r["line_bound"],
            }
        )
    return pd.DataFrame(rows)


def line_table(data: dict) -> pd.DataFrame:
    """Return direct two-body line quadrature against model and bound."""
    rows = []
    for r in data["line"]:
        if r["m"] not in (7, 11, 15, 19):
            continue
        rows.append(
            {
                "Case": _case(r),
                "Drift SD (rad)": round(r["drift_sd_rad"], 2),
                "gamma_e": round(r["gamma_e"], 3),
                "m": r["m"],
                "Direct": r["direct"],
                "Line model": r["line_model"],
                "Line bound (Thm 1)": r["line_bound"],
            }
        )
    return pd.DataFrame(rows)


def eccentricity_table(data: dict) -> pd.DataFrame:
    """Return the eccentricity test."""
    rows = []
    for r in data["eccentricity"]:
        rows.append(
            {
                "e": r["e"],
                "rho(e)": round(r["rho"], 2),
                "Drift SD (rad)": round(r["drift_sd_rad"], 2),
                "gamma_e": round(r["gamma_e"], 3),
                "m": r["m"],
                "Direct": r["direct"],
                "Line model": r["line_model"],
                "Line bound (Thm 1)": r["line_bound"],
            }
        )
    return pd.DataFrame(rows)


def isotropic_table(data: dict) -> pd.DataFrame:
    """Return isotropic rules against the line model at m = (d + 1) / 2."""
    rows = []
    for r in data["isotropic"]:
        rows.append(
            {
                "Case": _case(r),
                "Rule": r["rule"],
                "Measured": r["measured"],
                "Model m": r["line_model_m"],
                "Line model": r["line_model"],
                "Ratio": round(r["line_model"] / r["measured"], 2),
            }
        )
    return pd.DataFrame(rows)


def derivative_table(data: dict) -> pd.DataFrame:
    """Return Lemma 1 on the whole line against the harmonic bound."""
    rows = []
    for r in data["derivative"]:
        rows.append(
            {
                "Case": _case(r),
                "m": r["m"],
                "Whole-line Lemma 1": r["derivative_remainder"],
                "Line bound (Thm 1)": r["line_bound"],
                "Direct": r["direct"],
            }
        )
    return pd.DataFrame(rows)


def recommendation_table(data: dict) -> pd.DataFrame:
    """Return the smallest line_points from the model and the bound."""
    by_key: dict[tuple[float, float], dict] = {}
    for r in data["recommendation"]:
        row = by_key.setdefault(
            (r["e"], r["drift_sd_rad"]),
            {"e": r["e"], "Drift SD (rad)": r["drift_sd_rad"]},
        )
        tag = "1e-6" if r["tol"] > 1e-7 else "1e-8"
        row[f"Model, {tag}"] = r["m_model"]
        row[f"Bound, {tag}"] = r["m_bound"]
        row[f"(KD)^2/2, {tag}"] = r["rule_of_thumb"]
    return pd.DataFrame(list(by_key.values()))


def main() -> None:
    """Write the tables and their audit."""
    data = json.loads((NOTE / "check_bound.json").read_text(encoding="utf-8"))
    notes = {
        1: "Mahalanobis mean error in the reference covariance. Complement floor:"
        " leading term of section 5, degree three only (— : not modelled).",
        6: "Template amplitudes A_1 = A_2 = 10, A_k = 10 exp(-rho (k - 2)). — :"
        " more than 100 points (the library limit of line_points).",
    }
    frames = [
        ("Table 1. Benchmark errors against the prediction", benchmark_table(data)),
        ("Table 2. Two-body line quadrature against the model", line_table(data)),
        (
            "Table 3. Eccentricity test (two-body, 1 km, 300 periods)",
            eccentricity_table(data),
        ),
        ("Table 4. Isotropic rules against the line model", isotropic_table(data)),
        ("Table 5. Whole-line derivative remainder", derivative_table(data)),
        ("Table 6. Smallest line_points for a tolerance", recommendation_table(data)),
    ]
    fixed = {"Drift SD (rad)": 2, "e": 3, "rho(e)": 2, "gamma_e": 3, "Ratio": 2}
    audit: list[str] = []
    parts: list[str] = []
    for number, (title, frame) in enumerate(frames, start=1):
        audit.append(f"# {title}")
        audit.extend(str(a) for a in tablo.denetle(frame))
        table = dw.Tablo(
            frame,
            ondaliklar={c: d for c, d in fixed.items() if c in frame},
            bilimsel=[c for c in frame if c in SCIENTIFIC],
        )
        if number in notes:
            table.genel_not(notes[number])
        text = table.markdown().replace("*Not.*", "*Note.*")
        parts.append(f"### {title}\n\n{text}")
    (NOTE / "tables").mkdir(exist_ok=True)
    (NOTE / "tables/table_audit.txt").write_text(
        "\n".join(audit) + "\n", encoding="utf-8"
    )
    (NOTE / "tables/tables.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
