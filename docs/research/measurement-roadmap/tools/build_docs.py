"""Generate the data-driven parts of the roadmap from data/*.json.

Usage: python tools/build_docs.py <roadmap_dir>

Regenerates the table block between the markers
<!-- BEGIN GENERATED --> and <!-- END GENERATED --> in
19_REFERENCE_LEDGER.md, 20_ORACLE_FIXTURES.md and 21_TRACEABILITY_MATRIX.md.
Tables are produced with datawiz.tablo.markdown_tablo and audited with
datawiz.tablo.denetle; the audit lines are written to data/table_audit.txt.
Never edit the generated blocks by hand.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
from datawiz import tablo

BEGIN, END = "<!-- BEGIN GENERATED -->", "<!-- END GENERATED -->"
WP_TITLES = {
    "01": "Architecture", "02": "Measurands, units, scale types", "03": "GUM and uncertainty",
    "04": "Instruments", "05": "Calibration and detection", "06": "MSA, agreement, PT, reliability",
    "07": "Classical DOE", "08": "Power and stopping", "09": "Data and provenance", "10": "Dynamic metrology",
    "11": "Fusion and identifiability", "12": "Optimal design", "13": "Interpretation and validation",
    "14": "Conformity and VOI", "15": "Traceability", "16": "Workflow and labs", "17": "Release gate",
    "18": "Research",
}


def citation(r: dict) -> str:
    parts = [r["authors"], f"({r['year']})" if r.get("year") else "(n.d.)", r["title"] + "."]
    venue = r.get("venue", "")
    if r.get("vol"):
        venue += f" {r['vol']}"
        if r.get("issue"):
            venue += f"({r['issue']})"
    if r.get("pages"):
        venue += f", {r['pages']}"
    if r.get("edition") and r.get("edition") not in r["title"]:
        venue += f", {r['edition']}"
    parts.append(venue + ".")
    return " ".join(p for p in parts if p).replace("|", "/")


def ident(r: dict) -> str:
    if r.get("doi"):
        return f"doi:{r['doi']}"
    if r.get("isbn"):
        return f"ISBN {r['isbn']}"
    return r.get("url", "") or "none"


def replace_block(path: Path, body: str) -> None:
    text = path.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        raise SystemExit(f"markers missing in {path.name}")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    path.write_text(head + BEGIN + "\n" + body.rstrip() + "\n" + END + tail, encoding="utf-8")


def audit(name: str, df: pd.DataFrame, lines: list[str]) -> None:
    found = tablo.denetle(df)
    lines.append(f"[{name}] rows={len(df)} cols={len(df.columns)} findings={len(found)}")
    lines.extend(f"  - {f}" for f in found)


def main() -> int:
    root = Path(sys.argv[1])
    data = root / "data"
    refs = json.loads((data / "references.json").read_text(encoding="utf-8"))
    ver = {v["id"]: v for v in json.loads((data / "reference_verification.json").read_text(encoding="utf-8"))}
    cat = {c["id"]: c for c in json.loads((data / "catalogue_verification.json").read_text(encoding="utf-8"))}
    reads = {s["id"]: s for s in json.loads((data / "source_reads.json").read_text(encoding="utf-8"))}
    abch = {s["id"]: s for s in json.loads((data / "abstract_checks.json").read_text(encoding="utf-8"))}
    fx = json.loads((data / "fixtures.json").read_text(encoding="utf-8"))["fixtures"]
    md_text = {p.name: p.read_text(encoding="utf-8") for p in root.glob("[0-9][0-9]_*.md")}
    audit_lines: list[str] = []

    # ---- 19 ledger
    rows = []
    for r in refs:
        v = ver.get(r["id"], {})
        if v.get("status") == "metadata_match":
            meta = "Crossref match"
        elif r["id"] in cat and cat[r["id"]]["method"].startswith("page read"):
            meta = "catalogue page read"
        elif r["id"] in cat and cat[r["id"]]["method"].startswith("web search"):
            meta = "catalogue search snippet"
        elif r["id"] in cat and cat[r["id"]]["method"].startswith("repository file"):
            meta = "repository file present"
        elif r["type"] == "book" and r["id"] in {"R24a", "R24b", "R38a", "R44a", "R50", "R159"}:
            meta = "Open Library record"
        else:
            meta = "not checked"
        if r["id"] in reads:
            content = reads[r["id"]]["what"]
        elif r["id"] in abch:
            content = "abstract only: " + abch[r["id"]]["result"]
        else:
            content = "not read"
        rows.append({"ID": r["id"], "Citation": citation(r), "Identifier": ident(r), "Metadata": meta,
                     "Content read": content, "Work packages": ", ".join(r.get("wp", []))})
    df = pd.DataFrame(rows)
    audit("19 ledger", df, audit_lines)
    counts = df["Metadata"].value_counts().to_dict()
    summary = ", ".join(f"{v} {k}" for k, v in counts.items())
    body = (f"**Table 19.1. {len(df)} sources; {counts.get('Crossref match', 0)} match their Crossref record "
            f"field by field, {len(reads)} were read in part.** Metadata status: {summary}. "
            f"Content status: {len(reads)} read in part; for {sum(1 for k in abch if k not in reads)} others the citing "
            "sentences were compared with the abstract (\"abstract only\"); "
            f"{sum(1 for x in rows if x['Content read'] == 'not read')} rest on metadata alone. "
            "\"Crossref match\" means title, year, volume and first page agree with the DOI record; it says "
            "nothing about the content. Verification state lives in `data/reference_verification.json`, "
            "`data/catalogue_verification.json`, `data/source_reads.json` and `data/abstract_checks.json`.\n\n")
    body += tablo.markdown_tablo(df)
    # Table 19.2: the explicit register of printed values that do not reproduce
    def src_of(fid):
        explicit = {"FX-03-JCGM101-MASS": ("R05", "JCGM 101 9.3"), "FX-03-JCGM102-RX": ("R06", "JCGM 102 9.4"),
                    "FX-06-NIST-NESTED": ("R11", "NIST/SEMATECH e-Handbook 2.6.1"),
                    "FX-05-GUM5-EX13": ("R06", "JCGM 102 9.5.2.6 (cross-check in the GUM-5 Example 13 fixture)")}
        if fid in explicit:
            return explicit[fid]
        if "GUM5-EX" in fid:
            return "R09b", "GUM-5:2026 Example " + fid.split("GUM5-EX")[1]
        if "GUM-H" in fid:
            return "R03", "JCGM 100 H." + fid.split("GUM-H")[1]
        if "TN1900-" in fid:
            return "R160", "NIST TN 1900 " + fid.split("TN1900-")[1]
        return "", ""
    drows = []
    for f in fx:
        if f.get("source_discrepancy"):
            rid, where = src_of(f["id"])
            drows.append({"Fixture": f["id"], "Source": f"{where} ({rid})" if rid else where,
                          "Printed value or statement that does not reproduce": f["source_discrepancy"].replace("|", "/")})
    ddf = pd.DataFrame(drows).sort_values("Fixture").reset_index(drop=True)
    audit("19 discrepancies", ddf, audit_lines)
    body += (f"\n\n**Table 19.2. {len(ddf)} fixtures record printed values or statements in their sources that independent "
             "computation does not reproduce.** Generated from the `source_discrepancy` field of `data/fixtures.json`; the "
             "computation is in each fixture's note. None of these values is used as an oracle.\n\n")
    body += tablo.markdown_tablo(ddf)
    replace_block(root / "19_REFERENCE_LEDGER.md", body)

    # ---- 20 fixtures
    def key_outputs(o: dict, limit: int = 4) -> str:
        items = []
        for k, v in o.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                items.append(f"{k} = {v:.6g}")
            elif isinstance(v, str) and len(v) < 40:
                items.append(f"{k} = {v}")
            elif isinstance(v, list) and v and isinstance(v[0], str):
                items.append(f"{k} = {v[0]}")
            elif isinstance(v, bool):
                items.append(f"{k} = {str(v).lower()}")
            elif isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v) and len(v) <= 4:
                items.append(f"{k} = [" + ", ".join(f"{x:.6g}" for x in v) + "]")
            elif isinstance(v, dict):
                for k2, v2 in v.items():
                    if isinstance(v2, (int, float)) and not isinstance(v2, bool):
                        items.append(f"{k}.{k2} = {v2:.6g}")
                        break
            if len(items) == limit:
                break
        return "; ".join(items).replace("|", "/")

    frows = [{"Fixture": f["id"], "WP": f["wp"], "What it pins down": f["title"].replace("|", "/"),
              "Key values": key_outputs(f["outputs"]), "Independent check": f["check"], "Evidence": f["evidence"]}
             for f in fx]
    fdf = pd.DataFrame(frows)
    audit("20 fixtures", fdf, audit_lines)
    ev = fdf["Evidence"].value_counts().to_dict()
    passed = int((fdf["Independent check"] == "passed").sum())
    fbody = (f"**Table 20.1. {passed} of {len(fdf)} fixtures pass their independent check.** Evidence classes: "
             + ", ".join(f"{v} {k}" for k, v in ev.items())
             + ". Full inputs, outputs, method and check text are in `data/fixtures.json`.\n\n")
    fbody += tablo.markdown_tablo(fdf)
    replace_block(root / "20_ORACLE_FIXTURES.md", fbody)

    # ---- 21 traceability
    trows = []
    for wp, title in WP_TITLES.items():
        fname = next((n for n in md_text if n.startswith(wp + "_")), None)
        text = md_text.get(fname, "")
        cited = sorted(set(re.findall(r"\bR\d{2,}[a-z]?\b", text)), key=lambda s: (int(re.sub(r"\D", "", s)), s))
        fixtures = sorted({f["id"] for f in fx if f["wp"] == wp})
        bench = sorted(set(re.findall(r"\bM\d{2}\b", md_text.get("17_VALIDATION_RELEASE.md", "")
                                     if wp == "17" else text)))
        trows.append({"WP": wp, "Topic": title, "Sources cited": len(cited),
                      "Source IDs": ", ".join(cited) if cited else "none",
                      "Fixtures": ", ".join(x.replace("FX-", "") for x in fixtures) if fixtures else "none",
                      "Benchmarks": ", ".join(bench) if bench else "none"})
    tdf = pd.DataFrame(trows)
    audit("21 traceability", tdf, audit_lines)
    zero = tdf[tdf["Sources cited"] == 0]["WP"].tolist()
    tbody = (f"**Table 21.1. {len(tdf) - len(zero)} of {len(tdf)} work packages cite sources"
             + (f"; {', '.join(zero)} cites none (it is the architecture audit)" if zero else "") + ".** Counts are recomputed from the Markdown text by "
             "`tools/build_docs.py`; fixture IDs drop the `FX-` prefix.\n\n")
    tbody += tablo.markdown_tablo(tdf)
    replace_block(root / "21_TRACEABILITY_MATRIX.md", tbody)

    # ---- 22 glossary
    gl = json.loads((data / "glossary.json").read_text(encoding="utf-8"))
    gdf = pd.DataFrame([{"Entry": g["entry"], "English term (as printed)": g["en"], "Turkish term": g["tr"],
                         "UME page": g["ume_pdf_page"], "Where used": g["wp"]} for g in gl])
    audit("22 glossary", gdf, audit_lines)
    n_vim = sum(1 for g in gl if g["entry"].startswith("VIM"))
    diff = [g for g in gl if "earlier_working" in g]
    gbody = (f"**Table 22.1. {len(gdf)} terms: {n_vim} from the VIM and {len(gdf) - n_vim} from JCGM 106, in source order.** "
             "English terms were checked against the source text. The Turkish term of each VIM row is the preferred term "
             "of the UME 2008 edition (R182); \"UME page\" is its PDF page. The JCGM 106 rows are working translations.\n\n")
    gbody += tablo.markdown_tablo(gdf, ondaliklar={"UME page": 0})
    ddf = pd.DataFrame([{"Entry": g["entry"], "UME 2008 term": g["tr"], "Earlier working term": g["earlier_working"],
                         "Comment": g["comment"] or "—"} for g in diff])
    audit("22 glossary differences", ddf, audit_lines)
    gbody += (f"\n\n**Table 22.2. In {len(diff)} of {n_vim} VIM rows the earlier working translation differs from the "
              "UME term.** Rows in source order; the comment names the UME admitted terms where they explain the "
              "difference.\n\n")
    gbody += tablo.markdown_tablo(ddf)
    replace_block(root / "22_GLOSSARY_EN_TR.md", gbody)

    # ---- CHANGES_v3 and README_TR summaries
    pubfx = [f for f in fx if f["evidence"] == "published_value_reproduced"]
    flagged = [f for f in fx if f.get("source_discrepancy")]
    n_doi = sum(1 for r in refs if r.get("doi"))
    n_match = sum(1 for v in ver.values() if v.get("status") == "metadata_match")
    prows = [{"Fixture": f["id"], "WP": f["wp"], "Published result": f["title"].replace("|", "/"),
              "Printed values that did not reproduce": ("yes (" + src_of(f["id"])[1].split(" (")[0] + "), see note"
                                                        if f["id"] == "FX-05-GUM5-EX13" else "yes, see note")
              if f in flagged else "none"} for f in pubfx]
    pdf = pd.DataFrame(prows)
    audit("CHANGES published", pdf, audit_lines)
    pubflag = [f for f in pubfx if f.get("source_discrepancy")]
    cbody = (f"**Table C.1. {len(pubfx)} of {len(fx)} fixtures reproduce published results; {len(pubflag)} of those also record "
             f"printed values that did not reproduce.** Sources: {len(refs)} entries, {n_match} of {n_doi} DOI records match "
             f"Crossref, {len(reads)} sources read in the sections listed in `data/source_reads.json`.\n\n")
    cbody += tablo.markdown_tablo(pdf)
    replace_block(root / "CHANGES_v3.md", cbody)
    tr = ("Güncel durum (otomatik üretilir):\n\n"
          f"- kaynak sayısı: {len(refs)};\n"
          f"- Crossref ile eşleşen DOI kaydı: {n_match} / {n_doi};\n"
          f"- ilgili bölümleri okunan kaynak sayısı: {len(reads)};\n"
          f"- oracle fixture sayısı: {len(fx)};\n"
          f"- yayımlanmış sonucu bağımsız kodla yeniden üreten fixture sayısı: {len(pubfx)};\n"
          f"- yeniden üretilemeyen basılı değer not edilen fixture sayısı: {len(flagged)}.")
    import re as _re
    gum5 = sorted({int(m.group(1)) for f in pubfx for m in [_re.search(r"GUM5-EX(\d+)$", f["id"])] if m})
    tn = sorted({int(k) for f in fx if "TN1900-E" in f["id"] for k in _re.findall(r"E(\d+)", f["id"].split("TN1900-")[1])})
    tn_part = {int(k) for f in fx if "TN1900-E" in f["id"] and f["evidence"] != "published_value_reproduced"
               for k in _re.findall(r"E(\d+)", f["id"].split("TN1900-")[1])}
    gumh = sorted({"H." + m.group(1)[1:] for f in pubfx for m in [_re.search(r"GUM-(H\d+)$", f["id"])] if m})
    tr += ("\n\nYayımlanmış sonuçları yeniden üretilen örnekler (fixture kimliklerinden üretilir):\n\n"
           f"- GUM-5:2026 Örnek {', '.join(str(k) + (' (kısmen)' if k == 11 else '') for k in gum5)};\n"
           f"- JCGM 100 Ek {', '.join(gumh)};\n"
           f"- NIST TN 1900 Örnek {', '.join('E' + str(k) + (' (yalnızca denetlendi; basılı tahminler üretilemedi)' if k in tn_part else '') for k in tn)}.\n\n"
           "Yeniden üretilemeyen basılı değerler (kısa açıklamalar İngilizce, hesap fixture notunda):\n\n")
    tr += "\n".join(f"- {f['id']}: {f['source_discrepancy']}." for f in flagged)
    replace_block(root / "README_TR.md", tr)

    (data / "table_audit.txt").write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    print("\n".join(audit_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
