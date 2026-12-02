"""Consistency gate for the roadmap package.

Usage: python -I tools/check_roadmap.py <roadmap_dir>

Errors (exit code 1):
  E1  an R ID cited in a Markdown file is not in data/references.json
  E2  a reference in data/references.json is cited by no Markdown file (19 and 21 excluded)
  E3  an FX ID cited in a Markdown file is not in data/fixtures.json
  E4  a number in the parenthesis right after an FX ID matches no value of that fixture
  E5  a fixture failed its independent check, or a DOI entry disagrees with Crossref
  E6  a Markdown file names another roadmap file that does not exist
  E7  forbidden wording (assistant or vendor names, conversation or session language)
  E8  a generated block is missing its markers
  E9  a Markdown file is not valid UTF-8 or contains a tab or a non-breaking space
  E10 a benchmark row M.. cited outside 17 is not defined in 17
  E11 a work-package file has a "**Sources:**" line that omits an R ID cited in its body
  E12 the reference-evidence counts in README_TR differ from Table 19.1, or the abstract-check counts in
      README_TR or CHANGES_v3 differ from data/abstract_checks.json
  E13 a VIM row of data/glossary.json lacks its UME 2008 term or page, or Table 22.2 omits a row whose earlier
      working term differs
Warnings: fixtures not cited by any work package.
The report is printed and written to data/check_report.txt.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

FORBIDDEN = [r"\bClaude\b", r"\bAnthropic\b", r"conversation date", r"\bthis (chat|conversation|session)\b",
             r"\bin our (chat|conversation)\b", r"generated with \[?claude",r"\bco-authored-by\b"]


def numbers_in(obj):
    out = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(numbers_in(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(numbers_in(v))
    elif isinstance(obj, str):
        for m in re.findall(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", obj):
            out.append(float(m))
    return out


def matches(x: float, pool: list[float], text: str) -> bool:
    if "e" in text.lower():
        mant, ex = text.lower().split("e")
        dec = len(mant.split(".")[1]) if "." in mant else 0
        tol = 0.5 * 10 ** (int(ex) - dec)
    else:
        dec = len(text.split(".")[1]) if "." in text else 0
        tol = 0.5 * 10 ** (-dec) if dec else 0.5
    for v in pool:
        if abs(v - x) <= tol * (1 + 1e-9) or (v != 0 and abs(v - x) / abs(v) < 5e-4):
            return True
    return False


def main() -> int:
    root = Path(sys.argv[1])
    errors: list[str] = []
    warns: list[str] = []
    refs = json.loads((root / "data/references.json").read_text(encoding="utf-8"))
    ref_ids = {r["id"] for r in refs}
    fxd = json.loads((root / "data/fixtures.json").read_text(encoding="utf-8"))["fixtures"]
    fx = {f["id"]: f for f in fxd}
    ver = json.loads((root / "data/reference_verification.json").read_text(encoding="utf-8"))
    files = sorted(root.glob("*.md"))
    names = {p.name for p in files}
    cited_refs: set[str] = set()
    cited_fx: set[str] = set()
    bench17 = set()
    texts = {}
    for p in files:
        raw = p.read_bytes()
        try:
            t = raw.decode("utf-8")
        except UnicodeDecodeError:
            errors.append(f"E9 {p.name}: not UTF-8")
            continue
        if "\t" in t or " " in t:
            errors.append(f"E9 {p.name}: tab or non-breaking space")
        texts[p.name] = t
    if "17_VALIDATION_RELEASE.md" in texts:
        bench17 = set(re.findall(r"^\| (M\d{2}) \|", texts["17_VALIDATION_RELEASE.md"], re.M))
    for name, t in texts.items():
        body = t
        if name in ("19_REFERENCE_LEDGER.md", "21_TRACEABILITY_MATRIX.md", "20_ORACLE_FIXTURES.md", "22_GLOSSARY_EN_TR.md"):
            body = re.sub(r"<!-- BEGIN GENERATED -->.*?<!-- END GENERATED -->", "", t, flags=re.S)
            if "<!-- BEGIN GENERATED -->" not in t:
                errors.append(f"E8 {name}: generated markers missing")
        code_free = re.sub(r"```.*?```", "", body, flags=re.S)
        for rid in re.findall(r"(?<![\w-])R\d{2,}[a-z]?(?![\w-])", code_free):
            if rid not in ref_ids:
                errors.append(f"E1 {name}: {rid} not in references.json")
            elif name not in ("19_REFERENCE_LEDGER.md", "21_TRACEABILITY_MATRIX.md"):
                cited_refs.add(rid)
        for m in re.finditer(r"(FX-[0-9]{2}-[A-Z0-9-]+[A-Z0-9])(?:\s*\(([^()]*)\)|:\s*((?:[^()]|\([^()]*\))*)\))?", code_free):
            fid = m.group(1)
            if fid not in fx:
                errors.append(f"E3 {name}: {fid} not in fixtures.json")
                continue
            cited_fx.add(fid)
            quoted = m.group(2) or m.group(3)
            if quoted:
                pool = numbers_in(fx[fid]["outputs"]) + numbers_in(fx[fid]["inputs"])
                inner = re.sub(r"\d+(?:\.\d+)?\s?%", "", quoted)  # percentages are labels, not values
                for num in re.findall(r"(?<![\w.^-])-?\d+\.\d+(?:[eE][-+]?\d+)?|(?<![\w.^-])-?\d+(?![\w.^])", inner):
                    if not matches(float(num), pool, num):
                        errors.append(f"E4 {name}: {fid} quotes {num}, not found in fixture values")
        for ref in re.findall(r"\b(\d{2}_[A-Z0-9_]+\.md)\b", t):
            if ref not in names:
                errors.append(f"E6 {name}: names missing file {ref}")
        for pat in FORBIDDEN:
            for hit in re.findall(pat, t, flags=re.I):
                errors.append(f"E7 {name}: forbidden wording '{hit}'")
        src = re.search(r"^\*\*Sources:\*\*(.*)$", t, re.M)
        if src:
            pre = re.sub(r"```.*?```", "", t[: src.start()], flags=re.S)
            body_ids = set(re.findall(r"(?<![\w-])R\d{2,}[a-z]?(?![\w-])", pre))
            listed = set(re.findall(r"(?<![\w-])R\d{2,}[a-z]?(?![\w-])", src.group(1)))
            for rid in sorted(body_ids - listed):
                errors.append(f"E11 {name}: {rid} cited in the text but missing from the Sources line")
        if name != "17_VALIDATION_RELEASE.md":
            for b in set(re.findall(r"\bM\d{2}\b", code_free)):
                if bench17 and b not in bench17:
                    errors.append(f"E10 {name}: benchmark {b} not defined in 17")
    for rid in sorted(ref_ids - cited_refs, key=lambda s: (int(re.sub(r"\D", "", s)), s)):
        errors.append(f"E2 {rid} is in references.json but cited by no work package")
    for f in fxd:
        if f["check"] != "passed":
            errors.append(f"E5 fixture {f['id']} check {f['check']}")
    for v in ver:
        if v["status"] not in ("metadata_match", "no_doi"):
            errors.append(f"E5 reference {v['id']} {v['status']}")
    led = (root / "19_REFERENCE_LEDGER.md").read_text(encoding="utf-8")
    trm = (root / "README_TR.md").read_text(encoding="utf-8")
    for en, tr in (("Crossref match", "Crossref kaydıyla"), ("catalogue search snippet", "katalog arama özetiyle"),
                   ("catalogue page read", "okunan katalog sayfasıyla"), ("Open Library record", "Open Library kaydıyla"),
                   ("repository file present", "depodaki dosyayla")):
        m1 = re.search(r"(\d+) " + re.escape(en), led)
        m2 = re.search(r"(\d+)'\w+ " + re.escape(tr), trm)
        if not (m1 and m2) or m1.group(1) != m2.group(1):
            errors.append(f"E12 README_TR '{tr}' = {m2 and m2.group(1)} but Table 19.1 '{en}' = {m1 and m1.group(1)}")
    mc = re.search(r"Content status: (\d+) read in part; for (\d+) others.*?; (\d+) rest on metadata alone", led)
    mt = re.search(r"(\d+) kaynak kısmen okundu, (\d+) kaynağın atıf cümleleri özetiyle karşılaştırıldı, (\d+) kaynak "
                   r"yalnızca künye", trm)
    if not (mc and mt) or mc.groups() != mt.groups():
        errors.append(f"E12 README_TR content counts {mt and mt.groups()} differ from Table 19.1 {mc and mc.groups()}")
    abc = json.loads((root / "data/abstract_checks.json").read_text(encoding="utf-8"))
    n_ab, n_sup = len(abc), sum(e["result"] == "supported" for e in abc)
    chg = (root / "CHANGES_v3.md").read_text(encoding="utf-8")
    for label, text, pat, want in (("README_TR total", trm, r"(\d+) DOI'li kaynak", n_ab),
                                   ("README_TR supported", trm, r"(\d+)'\w+ destekleniyor", n_sup),
                                   ("CHANGES total", chg, r"For the (\d+) DOI references", n_ab),
                                   ("CHANGES supported", chg, r"(\d+) were supported", n_sup)):
        m = re.search(pat, text)
        if not m or int(m.group(1)) != want:
            errors.append(f"E12 {label} = {m and m.group(1)} but data/abstract_checks.json gives {want}")
    gls = json.loads((root / "data/glossary.json").read_text(encoding="utf-8"))
    g22 = (root / "22_GLOSSARY_EN_TR.md").read_text(encoding="utf-8").split("**Table 22.2.")
    for g in gls:
        if g["entry"].startswith("VIM") and not (g.get("tr") and g.get("tr_source", "").startswith("UME")
                                                 and isinstance(g.get("ume_pdf_page"), int)):
            errors.append(f"E13 glossary {g['entry']} lacks its UME 2008 term or page")
        if "earlier_working" in g and (len(g22) < 2 or f"| {g['entry']} | {g['tr']} | {g['earlier_working']} |" not in g22[1]):
            errors.append(f"E13 Table 22.2 omits {g['entry']}")
    for fid in sorted(set(fx) - cited_fx):
        warns.append(f"W1 fixture {fid} is not cited in any Markdown file outside the catalogue")
    lines = [f"files={len(texts)} refs={len(ref_ids)} cited_refs={len(cited_refs)} fixtures={len(fx)} "
             f"cited_fixtures={len(cited_fx)} errors={len(errors)} warnings={len(warns)}"]
    lines += errors + warns
    report = "\n".join(lines)
    (root / "data/check_report.txt").write_text(report + "\n", encoding="utf-8")
    print(report)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
