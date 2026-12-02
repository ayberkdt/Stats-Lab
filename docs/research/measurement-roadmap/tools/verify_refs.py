"""Check bibliographic metadata in data/references.json against Crossref.

Usage: python -I tools/verify_refs.py <roadmap_dir> [--offline]

For every entry with a DOI the Crossref record is fetched once and cached in
data/crossref_cache/. Title similarity, year, volume and first page are
compared with the ledger entry. The result is written to
data/reference_verification.json; the exit code is 1 if any DOI entry
disagrees with Crossref or could not be resolved.

This establishes metadata only (verification level `metadata_only` in
19_REFERENCE_LEDGER.md). It does not show that anyone has read the source.
"""

from __future__ import annotations

import concurrent.futures as cf
import difflib
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

UA = "roadmap-reference-check/1.0 (metadata verification script)"


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(text.split())


def fetch(doi: str, cache: Path, offline: bool) -> dict | None:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", doi)
    path = cache / f"{safe}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if offline:
        return None
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/()<>;:")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))["message"]
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            return data
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {"__error__": "404"}
            time.sleep(2 * (attempt + 1))
        except Exception:  # network hiccup
            time.sleep(2 * (attempt + 1))
    return {"__error__": "unreachable"}


def year_of(msg: dict) -> int | None:
    for key in ("published-print", "published", "issued", "published-online"):
        parts = msg.get(key, {}).get("date-parts")
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    return None


def first_page(pages: str | None) -> str | None:
    if not pages:
        return None
    return re.split(r"[-–]", str(pages))[0].strip().lstrip("Ss").lstrip("0") or None


def check(entry: dict, msg: dict | None) -> dict:
    out = {"id": entry["id"], "doi": entry.get("doi")}
    if msg is None:
        out["status"] = "not_fetched"
        return out
    if "__error__" in msg:
        out["status"] = "doi_" + msg["__error__"]
        return out
    cr_title = " ".join(msg.get("title") or [])
    sub = " ".join(msg.get("subtitle") or [])
    ratio = max(
        difflib.SequenceMatcher(None, norm(entry["title"]), norm(cr_title)).ratio(),
        difflib.SequenceMatcher(None, norm(entry["title"]), norm(cr_title + " " + sub)).ratio(),
    )
    cr_year = year_of(msg)
    years = {year_of({k: msg[k]}) for k in ("published-print", "published-online", "issued", "published") if k in msg}
    years.discard(None)
    problems = []
    if ratio < 0.80:
        problems.append(f"title ratio {ratio:.2f}")
    if entry.get("year") and entry["year"] not in years:
        problems.append(f"year {entry['year']} vs crossref {sorted(years)}")
    if entry.get("vol") and msg.get("volume") and str(entry["vol"]) != str(msg["volume"]):
        problems.append(f"volume {entry['vol']} vs {msg['volume']}")
    fp_e, fp_c = first_page(entry.get("pages")), first_page(msg.get("page") or msg.get("article-number"))
    if fp_e and fp_c and fp_e != fp_c:
        problems.append(f"first page {fp_e} vs {fp_c}")
    authors = [a.get("family", a.get("name", "")) for a in msg.get("author", [])]
    out.update(
        {
            "status": "metadata_match" if not problems else "mismatch",
            "problems": problems,
            "crossref_title": cr_title + (": " + sub if sub else ""),
            "crossref_year": cr_year,
            "crossref_volume": msg.get("volume"),
            "crossref_issue": msg.get("issue"),
            "crossref_page": msg.get("page") or msg.get("article-number"),
            "crossref_container": " ".join(msg.get("container-title") or []),
            "crossref_publisher": msg.get("publisher"),
            "crossref_authors": authors,
            "title_ratio": round(ratio, 3),
        }
    )
    return out


def main() -> int:
    root = Path(sys.argv[1])
    offline = "--offline" in sys.argv
    refs = json.loads((root / "data" / "references.json").read_text(encoding="utf-8"))
    ids = [r["id"] for r in refs]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        print("duplicate ids:", sorted(dup))
        return 1
    cache = root / "data" / "crossref_cache"
    cache.mkdir(parents=True, exist_ok=True)
    with_doi = [r for r in refs if r.get("doi")]
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        msgs = list(pool.map(lambda r: fetch(r["doi"], cache, offline), with_doi))
    results = [check(r, m) for r, m in zip(with_doi, msgs)]
    for r in refs:
        if not r.get("doi"):
            results.append({"id": r["id"], "status": "no_doi", "type": r["type"], "url": r.get("url"), "isbn": r.get("isbn")})
    order = {r["id"]: k for k, r in enumerate(refs)}
    results.sort(key=lambda x: order[x["id"]])
    (root / "data" / "reference_verification.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    counts: dict[str, int] = {}
    for res in results:
        counts[res["status"]] = counts.get(res["status"], 0) + 1
    print("entries:", len(refs), "status counts:", counts)
    bad = [res for res in results if res["status"] not in ("metadata_match", "no_doi")]
    for res in bad:
        print(res["id"], res["status"], res.get("problems"), "|", res.get("crossref_title", "")[:90],
              res.get("crossref_year"), res.get("crossref_volume"), res.get("crossref_page"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
