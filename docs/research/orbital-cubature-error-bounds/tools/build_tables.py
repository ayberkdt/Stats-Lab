"""Tables of the orbital cubature error-bound note.

Reads ``docs/research/orbital-cubature-error-bounds/check_bound.json`` (written
by ``tools/check_bound.py --output``) and ``check_j2.json`` (written by
``tools/check_j2.py --output``) and writes ``tables/tables.md``, the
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
    "Two-body, two-body cov",
    "Two-body, J2 cov",
    "Secular J2",
    "Full J2",
    "Full J2, energy direction",
    "Measured (full J2)",
    "J2 triangle sum",
    "Bound (Thm 1, J2 amplitudes)",
    "k = 1",
    "k = 2",
    "k = 3",
    "k = 4",
    "k = 5",
    "k = 6",
}
#: A row is kept when both line errors exceed this multiple of the case's
#: two-body error at ``m = 31``, the floating-point floor of the propagated
#: means (it removes 1 km with ``m >= 11``, 10 km with ``m >= 23``, 3 km with
#: ``m = 31``).
FLOOR_FACTOR = 10.0
#: Order of the J2 cases in the tables: by drift, as in Table 1.
J2_ORDER = {1.0: 0, 10.0: 1, 3.0: 2}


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


def _j2_rows(j2: dict) -> list[dict]:
    """Return the J2 line rows above the floor, ordered by drift and ``m``."""
    lines = [r for r in j2["attribution"] if "m" in r]
    floor = {
        r["sigma_position_km"]: FLOOR_FACTOR * r["two_body_2b_cov"]
        for r in lines
        if r["m"] == 31
    }
    rows = [
        r
        for r in lines
        if min(r["j2_j2_cov"], r["two_body_2b_cov"]) > floor[r["sigma_position_km"]]
    ]
    return sorted(rows, key=lambda r: (J2_ORDER[r["sigma_position_km"]], r["m"]))


def j2_decomposition_table(data: dict, j2: dict) -> pd.DataFrame:
    """Return the Table 1 J2 ratios split into the three measured factors."""
    stored = {
        (r["sigma_position_km"], r["m"]): r
        for r in data["benchmark"]
        if r.get("dynamics") == "j2" and r["k"] == 3
    }
    rows = []
    for r in _j2_rows(j2):
        b = stored.get((r["sigma_position_km"], r["m"]))
        if b is None or b["line_model"] < b["complement_floor"]:
            continue
        agreement = r["two_body_2b_cov"] / b["model_plus_floor"]
        normaliser = r["two_body_j2_cov"] / r["two_body_2b_cov"]
        dynamics = r["j2_j2_cov"] / r["two_body_j2_cov"]
        rows.append(
            {
                "Case": f"{r['sigma_position_km']:g} km, {r['periods']} periods",
                "m": r["m"],
                "Measured / model + floor": b["measured"] / b["model_plus_floor"],
                "Two-body agreement": agreement,
                "Normaliser factor": normaliser,
                "J2 dynamics factor": dynamics,
                "Product": agreement * normaliser * dynamics,
            }
        )
    return pd.DataFrame(rows)


def j2_attribution_table(j2: dict) -> pd.DataFrame:
    """Return J2 line errors per mechanism and the two ratio factors."""
    rows = []
    for r in _j2_rows(j2):
        rows.append(
            {
                "Case": f"{r['sigma_position_km']:g} km, {r['periods']} periods",
                "m": r["m"],
                "Two-body, two-body cov": r["two_body_2b_cov"],
                "Two-body, J2 cov": r["two_body_j2_cov"],
                "Secular J2": r["secular_j2_j2_cov"],
                "Full J2": r["j2_j2_cov"],
                "Full J2, energy direction": r.get(
                    "j2_energy_direction_j2_cov", float("nan")
                ),
                "Normaliser factor": r["two_body_j2_cov"] / r["two_body_2b_cov"],
                "J2 dynamics factor": r["j2_j2_cov"] / r["two_body_j2_cov"],
            }
        )
    return pd.DataFrame(rows)


def j2_model_table(j2: dict) -> pd.DataFrame:
    """Return the J2 triangle sum and Theorem 1 with J2 amplitudes."""
    rows = []
    for r in _j2_rows(j2):
        rows.append(
            {
                "Case": f"{r['sigma_position_km']:g} km, {r['periods']} periods",
                "m": r["m"],
                "Measured (full J2)": r["j2_j2_cov"],
                "J2 triangle sum": r["j2_harmonic_triangle"],
                "Measured / triangle, J2": r["j2_j2_cov"] / r["j2_harmonic_triangle"],
                "Measured / triangle, two-body": r["two_body_2b_cov"]
                / r["two_body_triangle_2b_cov"],
                "Bound (Thm 1, J2 amplitudes)": r["j2_harmonic_bound"],
            }
        )
    return pd.DataFrame(rows)


def j2_scaling_table(j2: dict) -> pd.DataFrame:
    """Return raw position harmonic amplitudes (km) against J2 and e."""
    rows = []
    for r in j2["scaling"]:
        row = {"e": r["e"], "J2 scale": r["j2_scale"]}
        row.update({f"k = {k}": r[f"k{k}_km"] for k in range(1, 7)})
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """Write the tables and their audit."""
    data = json.loads((NOTE / "check_bound.json").read_text(encoding="utf-8"))
    j2 = json.loads((NOTE / "check_j2.json").read_text(encoding="utf-8"))
    notes = {
        1: "Mahalanobis mean error in the reference covariance. Complement floor:"
        " leading term of section 5, degree three only (— : not modelled).",
        6: "Template amplitudes A_1 = A_2 = 10, A_k = 10 exp(-rho (k - 2)). — :"
        " more than 100 points (the library limit of line_points).",
        7: "Ratio of Table 1 (stored J2 error over the two-body model plus floor,"
        " k = 3), for the rows where the line model exceeds the complement floor."
        " Two-body agreement: two-body line error over model plus floor."
        " Normaliser and J2 dynamics factors as in Table 8. Product: the last"
        " three columns multiplied.",
        8: "Line part only (m points against m = 61 along the semi-major-axis"
        " direction), e = 0.01. Errors are Mahalanobis norms in the two-body or"
        " the J2 reference covariance. Normaliser factor = column 4 / column 3;"
        " J2 dynamics factor = column 6 / column 4. Rows within a factor 10 of the"
        " case's two-body error at m = 31 (the floating-point floor) are omitted:"
        " 1 km with m >= 11, 10 km with m >= 23, 3 km with m = 31. — : not run.",
        9: "Triangle sum: sum_k A_k |E_m(k D)| with whitened amplitudes A_k of the"
        " nominal J2 orbit (windowed spectrum, nodal precession removed), no"
        " phases. The two-body column is the same ratio with the two-body"
        " amplitudes of check_bound.py.",
        10: "Raw position amplitudes (km) of the nominal orbit, 24 periods, RK4"
        " with 400 steps per period; J2 scale multiplies the Earth value. Values"
        " below about 5e-7 km are at the floor of the windowed spectrum.",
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
        (
            "Table 7. The J2 ratios of Table 1 split into three factors",
            j2_decomposition_table(data, j2),
        ),
        ("Table 8. J2 line errors by mechanism", j2_attribution_table(j2)),
        (
            "Table 9. J2 harmonic amplitudes in the model and the bound",
            j2_model_table(j2),
        ),
        ("Table 10. Orbit harmonics against J2 and eccentricity", j2_scaling_table(j2)),
    ]
    fixed = {
        "Drift SD (rad)": 2,
        "e": 3,
        "rho(e)": 2,
        "gamma_e": 3,
        "Ratio": 2,
        "Normaliser factor": 2,
        "J2 dynamics factor": 2,
        "Measured / triangle, J2": 2,
        "Measured / triangle, two-body": 2,
        "J2 scale": 2,
        "Measured / model + floor": 2,
        "Two-body agreement": 2,
        "Product": 2,
    }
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
