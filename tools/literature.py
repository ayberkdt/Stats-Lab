"""Keep a local archive of the open-access works that ``docs/references.md`` cites.

``literature/manifest.json`` holds one record per bibliography key: the
identifiers read from the entry, the bibliographic check of each DOI or arXiv
identifier against its external record, the open-access copy that can be
retrieved legally, and the size and SHA-256 digest of the archived file.
The PDFs live in ``literature/pdf/`` and stay out of the repository: only the
manifest is committed, because the redistribution terms of most copies do not
allow publishing them again.

    python tools/literature.py resolve [--only KEY ...]
    python tools/literature.py refresh
    python tools/literature.py fetch [--only KEY ...]
    python tools/literature.py documents [--only KEY ...]
    python tools/literature.py verify
    python tools/literature.py report

``resolve`` checks each DOI against Crossref (DataCite when Crossref does not
know it) and each arXiv identifier against the arXiv API, comparing title,
year and first author. It never edits the bibliography: a mismatch is marked
``conflict`` for a person to review, and a DOI that Crossref finds for an
article without one is only a ``suggested_doi``, recorded when title, year
and first author all agree. Open-access copies come from the arXiv
identifier, from Semantic Scholar's open-access record, or from a direct PDF
link to a public agency or open proceedings. Each phase is saved before the
next starts; a refused or failed service marks its records ``unavailable``.

Many books, reports and older papers have neither a DOI nor an arXiv
identifier. ``literature/catalogue.json`` holds what a library or index
catalogue (Open Library, DBLP, Semantic Scholar, OpenAlex) says about them,
as read by hand; ``resolve`` compares such an entry with that record by the
same rule as a Crossref record. ``refresh`` does only the offline part: it
reads the bibliography again, applies the catalogue records, and keeps the
check of every entry whose title, authors, year and identifiers are as they
were. An entry that changed becomes ``unchecked`` and is named, so that
``resolve --only KEY`` can ask the service again.

``fetch`` downloads each recorded open-access PDF that is missing, keeps it
only if it starts with a PDF header, and records its digest the first time;
a later download with a different digest is refused as ``CHANGED``. When a
candidate answers with an HTML landing page instead of a PDF, ``fetch`` looks
for the Highwire tag ``citation_pdf_url`` and requests that address once;
a refusal (403) is never retried and no header or cookie is added.

``documents`` archives open web documentation and specifications whose only
identifier is a URL on one of ``DOCUMENTATION_HOSTS``: the page is kept as
``literature/html/<name>.html`` if it is HTML, and its digest is recorded the
same way (a later difference is ``CHANGED``).
``verify`` reads the archive offline (PDF and HTML files). ``report`` prints
counts.

Exit codes: 0 when nothing is wrong, 1 when a file is missing, differs or was
refused, 2 on a usage error.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import html.parser
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BIBLIOGRAPHY = ROOT / "docs" / "references.md"
ARCHIVE = ROOT / "literature"
MANIFEST = ARCHIVE / "manifest.json"
REVIEWED = ARCHIVE / "reviewed.json"
CATALOGUE = ARCHIVE / "catalogue.json"
SCHEMA = "uncertis-literature/1"

AGENT = "literature-archive/1.0"
LARGEST = 100 * 1024 * 1024
CROSSREF = "https://api.crossref.org/works"
DATACITE = "https://api.datacite.org/dois"
ARXIV_API = "https://export.arxiv.org/api/query"
SEMANTIC_SCHOLAR = "https://api.semanticscholar.org/graph/v1/paper/batch"
OPENALEX = "https://api.openalex.org/works"
DOCUMENTATION_HOSTS = frozenset(
    {
        "docs.python.org",
        "peps.python.org",
        "www.w3.org",
        "html.spec.whatwg.org",
        "dlmf.nist.gov",
        "www.itl.nist.gov",
        "numpy.org",
        "mc-stan.org",
        "cldr.unicode.org",
        "www.unicode.org",
    }
)
OPEN_STATUSES = frozenset({"GOLD", "GREEN", "HYBRID", "BRONZE", "DIAMOND"})

HEADING = re.compile(r"(?m)^## (REF-[A-Z0-9-]+)[ \t]*$")
DOI = re.compile(r"\b(10\.\d{4,9}/[^\s\]\)>,;\"]+[^\s\]\)>,;.\"])")
DOI_LINK_TEXT = re.compile(
    r"(?:DOI:?\s*\[|\[DOI:?\s*)(10\.\d{4,9}/[^\]\s]+)\]", re.IGNORECASE
)
# One DOI names an R package across its versions and is dated by the first one.
PACKAGE_DOI = re.compile(r"10\.32614/CRAN\.package\.", re.IGNORECASE)
DOI_PLAIN = re.compile(r"(?:DOI:?\s*|doi\.org/)(10\.\d{4,9}/[^\s\]]+)", re.IGNORECASE)
ARXIV = re.compile(
    r"(?:arXiv[: ]\s*|arxiv\.org/(?:abs|pdf)/)"
    r"((?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?)",
    re.IGNORECASE,
)
ISBN = re.compile(r"ISBN(?:-1[03])?:?\s*((?:97[89][- ]?)?(?:\d[- ]?){9}[\dXx])")
URL = re.compile(r"https://[^\s\)\]>]+")
YEAR = re.compile(r"(?<![\w./:–-])(1[5-9]\d\d|20\d\d)(?![\d/–-])")
# A year that closes the citation: a full stop or semicolon follows it, also after
# a venue in italics ("Proceedings (NIPS 2013)*."), or a note in parentheses
# ("1990 (Routledge reissue 2017)"). A comma ("1995, 299-317") counts only if no
# other year closes the citation: "Technical Note 1900, 2015." has a number first.
CITATION_YEAR = re.compile(
    r"(?<![\w./:–-])(1[5-9]\d\d|20\d\d)[a-z]?(?:\)?\*?[.;](?:\s|$)|\s\()"
)
YEAR_BEFORE_COMMA = re.compile(r"(?<![\w./:–-])(1[5-9]\d\d|20\d\d)[a-z]?,")
QUOTED = re.compile(r"[\"“]([^\"”]{3,})[\"”]")
ITALIC = re.compile(r"(?<!\*)\*([^*\n][^*]*?)\*(?!\*)")

# Public-domain or open documents whose direct PDF links can be archived.
OPEN_HOSTS = (
    "arxiv.org",
    "gaussianprocess.org",
    "sites.stat.columbia.edu",
    "users.aalto.fi",
    "dlmf.nist.gov",
    "nvlpubs.nist.gov",
    "www.itl.nist.gov",
    "tsapps.nist.gov",
    "ntrs.nasa.gov",
    "standards.nasa.gov",
    "www.nasa.gov",
    "www.osti.gov",
    "www.bipm.org",
    "proceedings.mlr.press",
    "jmlr.org",
    "www.jmlr.org",
    "papers.nips.cc",
    "proceedings.neurips.cc",
)


def _today() -> str:
    return _dt.date.today().isoformat()


TITLE_PREFIX = re.compile(
    r"^\s*(?:[IVXLC]+\.\s+|\([ivx]+\)\s+|Letter to the Editor\s*[-—–:]\s*)"
)


def _greek_name(character: str) -> str:
    name = unicodedata.name(character, "")
    if name.startswith(("GREEK SMALL LETTER ", "GREEK CAPITAL LETTER ")):
        return name.rsplit(" ", 1)[-1].lower()
    return character


def normalize_title(text: str) -> str:
    r"""Return a title reduced to lower-case ASCII letters and digits.

    Markup and typesetting differences between catalogues are removed: HTML
    tags, a leading section number such as "LIII.", Greek letters (spelled
    out) and the TeX forms ``\ell`` and ``\hat R``.
    """
    text = re.sub(r"<[^>]+>", " ", text)
    text = TITLE_PREFIX.sub("", text)
    text = re.sub(r"\\hat\s*\{?(\w)\}?", r"\1hat", text)
    text = text.replace("\\ell", "l").replace("×", "x")
    text = text.replace("&amp;", "and").replace("&", "and")
    text = "".join(_greek_name(c) for c in text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _spellings(name: str) -> set[str]:
    """Return a family name with and without the German umlaut transliteration."""
    variants = {name}
    for umlaut, spelled in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        variants |= {variant.replace(umlaut, spelled) for variant in variants}
    return {normalize_title(variant) for variant in variants}


def _strip_links(text: str) -> str:
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = URL.sub(" ", text)
    return DOI.sub(" ", text)


def _primary_doi(text: str) -> re.Match[str] | None:
    """Return the work's own DOI, skipping DOIs quoted inside parenthetical notes.

    Notes cite other records, for example "(DOI 10.2307/1266213)" for a review
    that confirmed a book's title; such a DOI does not identify the entry.
    """
    for pattern in (DOI_LINK_TEXT, DOI_PLAIN, DOI):
        for match in pattern.finditer(text):
            prefix = re.sub(r"\]\([^)\s]*\)", "]", text[: match.start()])
            if prefix.count("(") <= prefix.count(")"):
                return match
    return None


def parse_entry(key: str, entry: str) -> dict[str, Any]:
    """Read title, authors, year, kind and identifiers from one bibliography entry."""
    flat = " ".join(entry.split())
    plain = _strip_links(flat)
    quoted = QUOTED.search(plain)
    italic = ITALIC.search(plain)
    if quoted and (not italic or quoted.start() < italic.start()):
        title, title_start = quoted[1], quoted.start()
        kind = "article"
    elif italic:
        title, title_start = italic[1], italic.start()
        kind = "book"
    else:
        title, title_start = "", len(plain)
        kind = "other"
    title = title.strip().rstrip(".").strip()
    authors = plain[:title_start].strip().rstrip(".").strip()
    title_end = title_start + len(title)
    # The first year after the title that closes a citation belongs to the work;
    # later years are dates of notes such as "checked against Crossref
    # (2026-12-08)" or of a reissue. A year inside a sentence ("citing Student
    # (1908)", "since 1972") is not a date of the work, so an undated web page
    # has no year. Author-date entries name the year before the title.
    after, before = plain[title_end:], plain[:title_start]
    found = (
        CITATION_YEAR.findall(after)
        or YEAR_BEFORE_COMMA.findall(after)
        or CITATION_YEAR.findall(before)
    )
    years = [int(year) for year in found]
    identifiers: dict[str, str] = {}
    doi = _primary_doi(flat)
    if doi:
        identifiers["doi"] = doi[1].rstrip(".,;)")
        if identifiers["doi"].count("(") > identifiers["doi"].count(")"):
            identifiers["doi"] += ")"
    arxiv = ARXIV.search(flat)
    if arxiv:
        identifiers["arxiv"] = re.sub(r"v\d+$", "", arxiv[1])
    isbn = ISBN.search(flat)
    if isbn:
        identifiers["isbn"] = re.sub(r"[ ]", "-", isbn[1]).strip("-")
    urls = [
        url.rstrip(".,;")
        for url in URL.findall(flat)
        if "doi.org/" not in url and "arxiv.org/" not in url
    ]
    if urls:
        identifiers["url"] = urls[0]
    if "isbn" in identifiers and kind == "article" and not doi:
        kind = "book"
    if re.search(r"\b(?:Standard|JCGM|ISO|IEC|ASME|NASA-STD|GUM)\b", flat):
        kind = "standard" if kind != "article" else kind
    if re.search(r"\b(?:Technical Report|Report|SAND\d|NASA/TM|NIST)\b", flat):
        kind = "report" if kind == "other" else kind
    return {
        "key": key,
        "text": plain,
        "kind": kind,
        "title": title,
        "authors": authors,
        "year": years[0] if years else None,
        "identifiers": identifiers,
    }


def read_bibliography(path: Path = BIBLIOGRAPHY) -> dict[str, dict[str, Any]]:
    """Return every bibliography key with its parsed fields, in file order."""
    content = path.read_text(encoding="utf-8")
    headings = list(HEADING.finditer(content))
    ends = [*(match.start() for match in headings[1:]), len(content)]
    entries: dict[str, dict[str, Any]] = {}
    for match, end in zip(headings, ends, strict=True):
        key = match[1]
        if key in entries:
            raise ValueError(f"duplicate bibliography key: {key}")
        entries[key] = parse_entry(key, content[match.end() : end].strip())
    return entries


def titles_agree(local: str, external: str) -> bool:
    """Accept equal titles, equal main titles, or a long title and its extension."""
    a, b = normalize_title(local), normalize_title(external)
    if not a or not b:
        return False
    if a == b:
        return True
    main_a = normalize_title(re.split(r"[:?.]\s", local, maxsplit=1)[0])
    main_b = normalize_title(re.split(r"[:?.]\s", external, maxsplit=1)[0])
    if len(main_a) >= 6 and main_a == main_b:
        return True
    shorter, longer = sorted((a, b), key=len)
    return len(shorter) >= 20 and shorter in longer


def _family_names(authors: Iterable[str]) -> list[set[str]]:
    names = []
    for author in authors:
        # A parenthesised qualifier such as "(US)" after a corporate author
        # is not a family name.
        author = re.sub(r"\([^)]*\)", " ", author)
        parts = re.sub(r"[^\w\s'-]", " ", author).split()
        if parts:
            names.append(_spellings(parts[-1].lower()))
    return [name for name in names if any(name)]


def check_record(
    entry: dict[str, Any],
    title: str,
    year: int | None,
    authors: list[str],
    *,
    other_years: Iterable[int] = (),
    preprint: bool = False,
    publisher: str = "",
) -> tuple[str, list[str]]:
    """Compare an entry with an external record; return a status and the mismatches.

    ``other_years`` are further dates of the same record (print and online
    publication); the entry may give any of them. For a ``preprint``, that is a
    record of an earlier version, the entry may give the later year of the
    published version or of the package release it cites. An external year that
    the entry text names (a reissue or republication) also agrees. An entry may
    name the institution that published the work instead of the person a
    catalogue lists, if its text writes the ``publisher`` in full.
    """
    problems = []
    external = normalize_title(title)
    written = len(external) >= 15 and external in normalize_title(entry.get("text", ""))
    if not titles_agree(entry["title"], title) and not written:
        problems.append(f"title: {title!r}")
    if entry["year"] is not None and year is not None:
        candidates = {year, *other_years}
        if preprint:
            agrees = entry["year"] >= year - 1
        else:
            agrees = any(abs(entry["year"] - other) <= 1 for other in candidates)
        # An entry may name the external date itself, as a reissue or a
        # republication ("Reissued by Routledge, 2017").
        agrees = agrees or year in {int(y) for y in YEAR.findall(entry.get("text", ""))}
        if not agrees:
            problems.append(f"year: {year}")
    families = _family_names(authors[:1])
    local = _spellings(entry["authors"].lower())
    institution = normalize_title(publisher)
    by_institution = len(institution) >= 8 and institution in normalize_title(
        entry.get("text", "")
    )
    if (
        families
        and not by_institution
        and any(local)
        and not any(
            spelling in written for spelling in families[0] for written in local
        )
    ):
        problems.append(f"first author: {authors[0]!r}")
    return ("conflict" if problems else "confirmed"), problems


class ServiceUnavailable(RuntimeError):
    """A service refused, limited or failed a request."""


def _request(
    url: str, *, accept: str = "*/*", data: bytes | None = None, timeout: int = 60
) -> bytes:
    headers = {"User-Agent": AGENT, "Accept": accept}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(LARGEST + 1)


def _call(
    url: str,
    *,
    accept: str = "application/json",
    data: bytes | None = None,
    waits: tuple[int, ...] = (2, 4, 6),
):
    """Return the response body, ``None`` for 404, or raise ServiceUnavailable."""
    attempts = len(waits) + 1
    for attempt in range(attempts):
        try:
            return _request(url, accept=accept, data=data)
        except urllib.error.HTTPError as error:
            if error.code in {404, 410}:
                return None
            retry = error.headers.get("Retry-After", "")
            last = attempt == attempts - 1
            wait = int(retry) if retry.isdigit() else (0 if last else waits[attempt])
            if error.code in {429, 500, 502, 503, 504} and not last and wait <= 60:
                time.sleep(wait)
                continue
            raise ServiceUnavailable(f"{error.code} from {url[:80]}") from error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt < attempts - 1:
                time.sleep(waits[attempt])
                continue
            raise ServiceUnavailable(f"{error} from {url[:80]}") from error
    raise ServiceUnavailable(url[:80])


def _chunks(items: list[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _crossref_record(item: dict) -> dict:
    parts = (item.get("issued") or {}).get("date-parts") or [[None]]
    dates = [
        ((item.get(field) or {}).get("date-parts") or [[None]])[0][0]
        for field in ("published-print", "published-online", "published")
    ]
    authors = [
        " ".join(filter(None, (person.get("given"), person.get("family"))))
        or person.get("name", "")
        for person in item.get("author") or ()
    ]
    return {
        "doi": item["DOI"],
        "title": " ".join((item.get("title") or [""])[0].split()),
        "year": parts[0][0] if parts and parts[0] else None,
        "other_years": sorted({date for date in dates if isinstance(date, int)}),
        "authors": [author for author in authors if author],
        "venue": " ".join((item.get("container-title") or [""])[0].split()),
        "source": "api.crossref.org",
    }


def crossref_by_doi(dois: list[str]) -> dict[str, dict]:
    """Fetch Crossref records for DOIs, keyed by lower-case DOI."""
    found: dict[str, dict] = {}
    for chunk in _chunks(sorted({doi.lower() for doi in dois}), 40):
        query = urllib.parse.urlencode(
            {
                "filter": ",".join(f"doi:{doi}" for doi in chunk),
                "rows": "100",
                "select": (
                    "DOI,title,issued,published-print,published-online,author,container-title"
                ),
            },
            safe=":/,",
        )
        body = _call(f"{CROSSREF}?{query}")
        for item in json.loads(body)["message"]["items"] if body else ():
            found[item["DOI"].lower()] = _crossref_record(item)
        time.sleep(0.25)
    return found


def crossref_single(doi: str) -> dict | None:
    """Return the Crossref record of one DOI, following an alias to its target."""
    body = _call(f"{CROSSREF}/{urllib.parse.quote(doi, safe='/()<>:;')}")
    if not body:
        return None
    record = _crossref_record(json.loads(body)["message"])
    if record["doi"].lower() != doi.lower():
        record["alias_of"] = record["doi"]
    return record


def datacite_by_doi(doi: str) -> dict | None:
    """Return the DataCite record of a DOI that Crossref does not register."""
    body = _call(f"{DATACITE}/{urllib.parse.quote(doi, safe='/')}")
    if not body:
        return None
    attributes = json.loads(body)["data"]["attributes"]
    return {
        "doi": doi,
        "title": " ".join(
            ((attributes.get("titles") or [{}])[0].get("title") or "").split()
        ),
        "year": attributes.get("publicationYear"),
        "authors": [
            f"{creator.get('givenName') or ''} {creator['familyName']}".strip()
            if creator.get("familyName")
            else creator.get("name", "")
            for creator in attributes.get("creators") or ()
        ],
        "publisher": attributes.get("publisher") or "",
        "source": "api.datacite.org",
    }


STOP_WORDS = frozenset({"a", "an", "and", "for", "in", "of", "on", "the", "to"})


def venue_agrees(entry: dict[str, Any], venue: str) -> bool:
    """Accept a journal or proceedings name that the entry writes or nearly writes.

    The same title by the same authors can appear twice, for example in
    proceedings and again in a journal; only the venue tells them apart.
    """
    if not venue:
        return False
    text = normalize_title(entry.get("text", ""))
    if normalize_title(venue) in text:
        return True
    words = {
        normalize_title(word)
        for word in re.split(r"[\s:,.&/()-]+", venue)
        if word and word.lower() not in STOP_WORDS
    } - {""}
    written = {
        normalize_title(word)
        for word in re.split(r"[\s:,.&/()*-]+", entry.get("text", ""))
        if word
    }
    return bool(words) and len(words & written) / len(words) >= 0.75


def crossref_by_title(entry: dict[str, Any]) -> dict | None:
    """Return the single Crossref record whose title, year and first author agree."""
    if len(normalize_title(entry["title"])) < 12 or not entry["year"]:
        return None
    families = (
        _family_names([entry["authors"].split(",")[0]]) if entry["authors"] else []
    )
    query = {
        "query.bibliographic": f"{entry['title']} {entry['authors'][:80]}",
        "rows": "5",
        "select": (
            "DOI,title,issued,published-print,published-online,author,container-title"
        ),
        "filter": (
            f"from-pub-date:{entry['year'] - 1},until-pub-date:{entry['year'] + 1}"
        ),
    }
    body = _call(f"{CROSSREF}?{urllib.parse.urlencode(query)}")
    time.sleep(0.25)
    matches = {}
    for item in json.loads(body)["message"]["items"] if body else ():
        record = _crossref_record(item)
        if normalize_title(record["title"]) != normalize_title(entry["title"]):
            continue
        status, _ = check_record(
            entry, record["title"], record["year"], record["authors"]
        )
        if status == "confirmed" and families and venue_agrees(entry, record["venue"]):
            matches[record["doi"].lower()] = record
    return next(iter(matches.values())) if len(matches) == 1 else None


def arxiv_records(identifiers: list[str]) -> dict[str, dict]:
    """Fetch title, year and authors of arXiv identifiers from the arXiv API."""
    found: dict[str, dict] = {}
    atom = "{http://www.w3.org/2005/Atom}"
    for chunk in _chunks(sorted(set(identifiers)), 50):
        query = urllib.parse.urlencode(
            {"id_list": ",".join(chunk), "max_results": str(len(chunk))}
        )
        body = _call(f"{ARXIV_API}?{query}", accept="application/atom+xml")
        for item in ET.fromstring(body).findall(f"{atom}entry") if body else ():
            link = item.findtext(f"{atom}id") or ""
            identifier = re.sub(r"v\d+$", "", link.split("/abs/")[-1])
            title = " ".join((item.findtext(f"{atom}title") or "").split())
            if not identifier or title == "Error":
                continue
            published = item.findtext(f"{atom}published") or ""
            found[identifier] = {
                "title": title,
                "year": int(published[:4]) if published[:4].isdigit() else None,
                "authors": [
                    author.findtext(f"{atom}name") or ""
                    for author in item.findall(f"{atom}author")
                ],
                "source": "export.arxiv.org",
            }
        time.sleep(3)
    return found


def semantic_scholar(identifiers: list[str]) -> dict[str, dict]:
    """Return Semantic Scholar records for ``DOI:``/``ARXIV:`` identifiers."""
    found: dict[str, dict] = {}
    fields = "title,year,openAccessPdf,externalIds"
    for chunk in _chunks(sorted(set(identifiers)), 400):
        body = _call(
            f"{SEMANTIC_SCHOLAR}?fields={fields}",
            data=json.dumps({"ids": chunk}).encode(),
            waits=(5, 15, 30, 60),
        )
        for identifier, record in zip(
            chunk, json.loads(body) if body else (), strict=False
        ):
            if record:
                found[identifier] = record
        time.sleep(2)
    return found


def openalex_locations(dois: list[str]) -> dict[str, list[dict]]:
    """Return the https PDF locations OpenAlex lists for each DOI (lower case)."""
    found: dict[str, list[dict]] = {}
    for chunk in _chunks(sorted({doi.lower() for doi in dois}), 50):
        query = urllib.parse.urlencode(
            {
                "filter": "doi:" + "|".join(chunk),
                "select": "doi,locations",
                "per-page": "50",
            }
        )
        body = _call(f"{OPENALEX}?{query}")
        for work in json.loads(body)["results"] if body else ():
            doi = (work.get("doi") or "").lower().removeprefix("https://doi.org/")
            copies = []
            for place in work.get("locations") or ():
                url = place.get("pdf_url") or ""
                if not url.startswith("https://"):
                    continue
                source = place.get("source") or {}
                copies.append(
                    {
                        "url": url,
                        "host": urllib.parse.urlparse(url).netloc,
                        "license": place.get("license"),
                        "version": place.get("version"),
                        "provider": source.get("display_name"),
                        "found_by": "openalex",
                    }
                )
            if doi and copies:
                found[doi] = copies
        time.sleep(0.2)
    return found


def arxiv_by_title(entry: dict[str, Any]) -> str | None:
    """Return the arXiv identifier whose title and first author match the entry."""
    words = re.findall(r"[A-Za-z0-9]+", entry["title"])
    if len(words) < 3:
        return None
    query = urllib.parse.urlencode(
        {"search_query": "ti:" + " AND ti:".join(words[:12]), "max_results": "5"}
    )
    body = _call(
        f"{ARXIV_API}?{query}", accept="application/atom+xml", waits=(10, 30, 60)
    )
    time.sleep(3)
    atom = "{http://www.w3.org/2005/Atom}"
    matches = set()
    for item in ET.fromstring(body).findall(f"{atom}entry") if body else ():
        title = " ".join((item.findtext(f"{atom}title") or "").split())
        published = item.findtext(f"{atom}published") or ""
        authors = [
            a.findtext(f"{atom}name") or "" for a in item.findall(f"{atom}author")
        ]
        if normalize_title(title) != normalize_title(entry["title"]):
            continue
        year = int(published[:4]) if published[:4].isdigit() else None
        status, _ = check_record(entry, title, year, authors, preprint=True)
        if status == "confirmed" and authors:
            link = item.findtext(f"{atom}id") or ""
            matches.add(re.sub(r"v\d+$", "", link.split("/abs/")[-1]))
    return next(iter(matches)) if len(matches) == 1 else None


def alternates(only: set[str] | None = None, *, openalex: bool = True) -> int:
    """Collect further open copies for references that have no archived file."""
    manifest = load_manifest()
    records = manifest["references"]
    entries = read_bibliography()
    missing = [
        key
        for key, record in records.items()
        if "sha256" not in record and (only is None or key in only) and key in entries
    ]
    lookups = {
        key: (
            records[key]["identifiers"].get("doi") or records[key].get("suggested_doi")
        )
        for key in missing
    }
    try:
        located = (
            openalex_locations([doi for doi in lookups.values() if doi])
            if openalex
            else {}
        )
    except ServiceUnavailable as error:
        print(f"openalex unavailable: {error}")
        located = {}
    asked = sum(map(bool, lookups.values()))
    print(f"openalex: {len(located)} of {asked} DOIs list a PDF")
    searched = found = 0
    for key in missing:
        record = records[key]
        known = {c["url"] for c in record.get("alternates", ())}
        rejected = {c["url"] for c in record.get("rejected_copies", ())}
        additions = [
            copy
            for copy in located.get((lookups[key] or "").lower(), ())
            if copy["url"] not in known | rejected
        ]
        has_arxiv = (
            any(
                c["host"] == "arxiv.org"
                for c in [*record.get("alternates", ()), *additions]
            )
            or (record.get("copy") or {}).get("host") == "arxiv.org"
        )
        entry = entries[key]
        if not has_arxiv and entry["kind"] == "article" and entry["title"]:
            searched += 1
            try:
                identifier = arxiv_by_title(entry)
            except ServiceUnavailable as error:
                print(f"arxiv unavailable: {error}")
                identifier = None
            if identifier:
                found += 1
                additions.append(_arxiv_copy(identifier, "arxiv_title_search"))
            if searched % 25 == 0:
                print(f"  arxiv title search {searched}", flush=True)
                save_manifest(manifest)
        if additions:
            record["alternates"] = [*record.get("alternates", ()), *additions]
    save_manifest(manifest)
    print(f"arxiv title search: {found} of {searched} articles matched")
    return report()


def _arxiv_copy(identifier: str, found_by: str) -> dict:
    return {
        "url": f"https://arxiv.org/pdf/{identifier}",
        "host": "arxiv.org",
        "license": None,
        "version": "preprint",
        "provider": "arXiv",
        "found_by": found_by,
    }


def _copy(entry: dict[str, Any], scholar: dict | None) -> dict | None:
    """Choose the open-access copy: arXiv, then Semantic Scholar, then a direct link."""
    if "arxiv" in entry["identifiers"]:
        return _arxiv_copy(entry["identifiers"]["arxiv"], "bibliography_arxiv")
    external = (scholar or {}).get("externalIds") or {}
    if external.get("ArXiv"):
        return _arxiv_copy(external["ArXiv"], "semantic_scholar_arxiv")
    pdf = (scholar or {}).get("openAccessPdf") or {}
    url = pdf.get("url") or ""
    if url.startswith("https://") and pdf.get("status") in OPEN_STATUSES:
        return {
            "url": url,
            "host": urllib.parse.urlparse(url).netloc,
            "license": pdf.get("license"),
            "version": pdf.get("status", "").lower(),
            "provider": urllib.parse.urlparse(url).netloc,
            "found_by": "semantic_scholar",
        }
    url = entry["identifiers"].get("url", "")
    host = urllib.parse.urlparse(url).netloc
    if url.lower().endswith(".pdf") and host in OPEN_HOSTS:
        return {
            "url": url,
            "host": host,
            "license": None,
            "version": None,
            "provider": host,
            "found_by": "bibliography_url",
        }
    return None


def _file_name(key: str) -> str:
    return f"pdf/{key.removeprefix('REF-').lower()}.pdf"


def load_manifest() -> dict[str, Any]:
    """Return the manifest, or an empty one if none was written yet."""
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"schema": SCHEMA, "references": {}}


def save_manifest(manifest: dict[str, Any]) -> None:
    """Write the manifest with sorted keys and a final newline."""
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    manifest["references"] = dict(sorted(manifest["references"].items()))
    text = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    temporary = MANIFEST.with_suffix(".json.tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(MANIFEST)


def _check(entry: dict[str, Any], external: dict | None, source: str) -> dict:
    today = _today()
    if external is None:
        return {"status": "unresolved", "checked_at": today, "source": source}
    earlier_version = (
        external.get("preprint", False)
        or external["source"] == "export.arxiv.org"
        or PACKAGE_DOI.match(entry["identifiers"].get("doi", "")) is not None
    )
    status, problems = check_record(
        entry,
        external["title"],
        external["year"],
        external["authors"],
        other_years=external.get("other_years", ()),
        preprint=earlier_version,
        publisher=external.get("publisher", ""),
    )
    check: dict[str, Any] = {
        "status": status,
        "checked_at": external.get("read_at", today),
        "source": external["source"],
    }
    if external.get("alias_of"):
        check["alias_of"] = external["alias_of"]
    accepted = set(load_reviewed().get(entry["key"], {}).get("accepted", ()))
    reviewed = [problem for problem in problems if problem in accepted]
    problems = [problem for problem in problems if problem not in accepted]
    if reviewed:
        check["reviewed_mismatches"] = reviewed
        if not problems:
            check["status"] = "confirmed"
    if problems:
        check["mismatches"] = problems
    return check


def load_reviewed() -> dict[str, dict[str, Any]]:
    """Return the mismatches a person reviewed and accepted, by bibliography key.

    ``literature/reviewed.json`` lists, for each key, the exact mismatch strings
    that were read against the source and found to be the catalogue's own
    convention rather than an error in the entry, with the reason. A mismatch
    whose text changes (a different external title or year) is not covered.
    """
    if not REVIEWED.exists():
        return {}
    data: dict[str, Any] = json.loads(REVIEWED.read_text(encoding="utf-8"))
    entries: dict[str, dict[str, Any]] = data["entries"]
    return entries


def load_catalogue() -> dict[str, dict[str, Any]]:
    """Return the catalogue records that were read by hand, by bibliography key.

    ``literature/catalogue.json`` holds, for a work without a DOI or an arXiv
    identifier, what a library or index catalogue says about it: ``title``,
    ``years`` (all years the record lists, possibly none), ``authors`` (the first
    one is compared; empty if the record names none), ``source`` and ``read_at``.
    ``found_by`` says how the record was found, for example by ISBN;
    ``preprint`` marks a record of an earlier version of the published work.
    """
    if not CATALOGUE.exists():
        return {}
    data: dict[str, Any] = json.loads(CATALOGUE.read_text(encoding="utf-8"))
    records: dict[str, dict[str, Any]] = data["records"]
    return records


def catalogue_check(entry: dict[str, Any], record: dict[str, Any]) -> dict:
    """Compare an entry with its catalogue record as with a Crossref record."""
    years = sorted(record["years"])
    external = {
        "title": record["title"],
        "year": years[0] if years else None,
        "other_years": years,
        "authors": record["authors"],
        "publisher": record.get("publisher", ""),
        "preprint": record.get("preprint", False),
        "source": record["source"],
        "read_at": record["read_at"],
    }
    return _check(entry, external, record["source"])


FIELDS = ("kind", "title", "authors", "year", "identifiers")
UNCHECKED = {"status": "unchecked", "checked_at": None, "source": None}


def _has_service(entry: dict[str, Any]) -> bool:
    """Say whether Crossref, DataCite or arXiv can be asked about an entry."""
    return bool({"doi", "arxiv"} & set(entry["identifiers"]))


def refresh() -> int:
    """Bring the manifest up to date with the bibliography without a network.

    Prints the entries whose check was lost because they changed, and returns 1
    if there are any.
    """
    entries = read_bibliography()
    manifest = load_manifest()
    records: dict[str, dict] = manifest["references"]
    catalogue = load_catalogue()
    for key in sorted(set(records) - set(entries)):
        print(f"REMOVED  {key}")
        del records[key]
    lost = 0
    for key, entry in entries.items():
        record = records.setdefault(key, {})
        fields = {field: entry[field] for field in FIELDS}
        before = record.get("bibliographic_check", UNCHECKED)
        same = all(record.get(field) == value for field, value in fields.items())
        record.update(fields)
        if key in catalogue and not _has_service(entry):
            record["bibliographic_check"] = catalogue_check(entry, catalogue[key])
        elif not same or "bibliographic_check" not in record:
            record["bibliographic_check"] = dict(UNCHECKED)
        after = record["bibliographic_check"]
        if _has_service(entry) and after["status"] == "unchecked":
            print(f"CHANGED  {key}: run resolve --only {key}")
            lost += 1
        elif before["status"] == "confirmed" != after["status"]:
            print(f"LOST     {key}: {after['status']} {after.get('mismatches', '')}")
            lost += 1
    save_manifest(manifest)
    report()
    return 1 if lost else 0


def _unavailable(source: str, reason: str) -> dict:
    return {
        "status": "unavailable",
        "checked_at": _today(),
        "source": source,
        "reason": reason[:160],
    }


def resolve(only: set[str] | None = None, *, title_search: bool = True) -> int:
    """Refresh identifiers, bibliographic checks and open-access copies."""
    entries = read_bibliography()
    manifest = load_manifest()
    records: dict[str, dict] = manifest["references"]
    catalogue = load_catalogue()
    for key in list(records):
        if key not in entries:
            del records[key]
    selected = [key for key in entries if only is None or key in only]
    for key in selected:
        entry = entries[key]
        record = records.setdefault(key, {})
        if title_search or "doi" in entry["identifiers"]:
            for field in ("suggested_doi", "suggested_by"):
                record.pop(field, None)
        record.update({field: entry[field] for field in FIELDS})
        record["bibliographic_check"] = (
            catalogue_check(entry, catalogue[key])
            if key in catalogue and not _has_service(entry)
            else dict(UNCHECKED)
        )
    manifest["generated_from"] = "docs/references.md"
    save_manifest(manifest)

    with_doi = [key for key in selected if "doi" in entries[key]["identifiers"]]
    print(f"crossref: {len(with_doi)} DOIs", flush=True)
    try:
        crossref = crossref_by_doi([entries[k]["identifiers"]["doi"] for k in with_doi])
    except ServiceUnavailable as error:
        crossref = None
        for key in with_doi:
            records[key]["bibliographic_check"] = _unavailable(
                "api.crossref.org", str(error)
            )
    if crossref is not None:
        for key in with_doi:
            doi = entries[key]["identifiers"]["doi"]
            external = crossref.get(doi.lower())
            if external is None:
                try:
                    external = crossref_single(doi) or datacite_by_doi(doi)
                except ServiceUnavailable as error:
                    records[key]["bibliographic_check"] = _unavailable(
                        "api.datacite.org", str(error)
                    )
                    continue
            records[key]["bibliographic_check"] = _check(
                entries[key], external, "api.crossref.org, api.datacite.org"
            )
    save_manifest(manifest)

    arxiv_only = [
        key
        for key in selected
        if "arxiv" in entries[key]["identifiers"]
        and "doi" not in entries[key]["identifiers"]
    ]
    print(f"arxiv: {len(arxiv_only)} identifiers", flush=True)
    try:
        arxiv = arxiv_records([entries[k]["identifiers"]["arxiv"] for k in arxiv_only])
        for key in arxiv_only:
            records[key]["bibliographic_check"] = _check(
                entries[key],
                arxiv.get(entries[key]["identifiers"]["arxiv"]),
                "export.arxiv.org",
            )
    except ServiceUnavailable as error:
        for key in arxiv_only:
            records[key]["bibliographic_check"] = _unavailable(
                "export.arxiv.org", str(error)
            )
    save_manifest(manifest)

    if title_search:
        candidates = [
            key
            for key in selected
            if entries[key]["kind"] == "article"
            and not entries[key]["identifiers"]
            and key not in catalogue
        ]
        print(f"crossref title search: {len(candidates)} articles", flush=True)
        for number, key in enumerate(candidates, 1):
            try:
                found = crossref_by_title(entries[key])
            except ServiceUnavailable as error:
                print(f"title search stopped: {error}", flush=True)
                break
            if found is not None:
                records[key]["suggested_doi"] = found["doi"]
                records[key]["suggested_by"] = "crossref title, year and first author"
            if number % 50 == 0:
                save_manifest(manifest)
                print(f"  {number}/{len(candidates)}", flush=True)
        save_manifest(manifest)

    lookups: dict[str, str] = {}
    for key in selected:
        identifiers = entries[key]["identifiers"]
        doi = identifiers.get("doi") or records[key].get("suggested_doi")
        if doi:
            lookups[key] = f"DOI:{doi}"
        elif "arxiv" in identifiers:
            lookups[key] = f"ARXIV:{identifiers['arxiv']}"
    print(f"semantic scholar: {len(lookups)} identifiers", flush=True)
    try:
        scholar = semantic_scholar(list(lookups.values()))
    except ServiceUnavailable as error:
        print(f"semantic scholar unavailable, copies kept as they were: {error}")
        return report()
    for key in selected:
        record = records[key]
        found = scholar.get(lookups.get(key, ""))
        if found is not None:
            status = (found.get("openAccessPdf") or {}).get("status")
            record["open_access"] = status.lower() if status else None
        copy = _copy(entries[key], found)
        old_copy = record.get("copy")
        if copy is None:
            if "sha256" not in record:  # a copy saved by hand keeps its file
                record.pop("copy", None)
                record.pop("file", None)
            continue
        if copy["url"] in {r["url"] for r in record.get("rejected_copies", ())}:
            continue  # a person found this URL to hold something else
        record["file"] = _file_name(key)
        if old_copy and old_copy.get("url") != copy["url"] and "sha256" in record:
            continue  # keep the archived copy and its digest
        record["copy"] = copy
    save_manifest(manifest)
    return report()


def _place(name: object) -> Path | None:
    pattern = r"pdf/[a-z0-9-]+\.pdf|html/[a-z0-9-]+\.html"
    if not isinstance(name, str) or not re.fullmatch(pattern, name):
        return None
    return ARCHIVE / name


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _PdfLink(html.parser.HTMLParser):
    """Collect the content of ``<meta name="citation_pdf_url">``."""

    def __init__(self) -> None:
        super().__init__()
        self.url: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "meta" or self.url is not None:
            return
        found = {name.lower(): value for name, value in attrs}
        if (found.get("name") or "").lower() == "citation_pdf_url":
            self.url = (found.get("content") or "").strip() or None


def citation_pdf_url(page: bytes) -> str | None:
    """Return the ``citation_pdf_url`` address of an HTML page, if it has one."""
    parser = _PdfLink()
    try:
        parser.feed(page.decode("utf-8", errors="replace"))
        parser.close()
    except (ValueError, AssertionError):
        return None
    return parser.url


def _pause(last_request: dict[str, float], host: str) -> None:
    """Wait until the per-host delay has passed, then note the request time."""
    wait = last_request.get(host, 0.0) + (3.0 if host == "arxiv.org" else 1.0)
    if wait > time.monotonic():
        time.sleep(wait - time.monotonic())
    last_request[host] = time.monotonic()


def _landing_pdf(
    body: bytes, tried: str, last_request: dict[str, float]
) -> tuple[bytes, dict[str, str]] | None:
    """Follow the ``citation_pdf_url`` of an HTML landing page once."""
    if not body.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html")):
        return None
    link = citation_pdf_url(body)
    if link is None or not link.startswith("https://") or link == tried:
        return None
    host = urllib.parse.urlparse(link).netloc
    _pause(last_request, host)
    try:
        pdf = _request(link, accept="application/pdf", timeout=90)
    except (OSError, urllib.error.URLError, ValueError):
        return None
    if len(pdf) > LARGEST or not pdf.startswith(b"%PDF-"):
        return None
    return pdf, {"url": link, "host": host, "found_by": "citation_pdf_url"}


def fetch(only: set[str] | None = None) -> int:
    """Download missing open-access copies and record their digests."""
    manifest = load_manifest()
    problems = 0
    last_request: dict[str, float] = {}
    fetched = 0
    for key, record in manifest["references"].items():
        if only is not None and key not in only:
            continue
        copy = record.get("copy")
        if (copy or {}).get("format") == "html":
            continue
        if copy is None and record.get("alternates"):
            copy = record["alternates"][0]
            record["file"] = _file_name(key)
        if record.get("file") is None and (ARCHIVE / _file_name(key)).exists():
            record["file"] = _file_name(key)  # saved by hand: no open copy known
        path = _place(record.get("file"))
        if path is None:
            continue
        if path.exists() and record.get("sha256") == _digest(path.read_bytes()):
            continue
        if path.exists() and "sha256" not in record:
            data = path.read_bytes()
            if len(data) > LARGEST or not data.startswith(b"%PDF-"):
                print(f"NOT PDF  {key}: {path.name} was saved by hand", flush=True)
                problems += 1
                continue
            record.update(
                {
                    "bytes": len(data),
                    "sha256": _digest(data),
                    "retrieved_at": _today(),
                    "retrieved_by": "hand",
                }
            )
            record.pop("fetch_error", None)
            print(f"RECORDED {key}: copy saved by hand", flush=True)
            fetched += 1
            continue
        if copy is None:
            continue
        failed = set(record.get("failed_urls", ()))
        rejected = {c["url"] for c in record.get("rejected_copies", ())}
        candidates = [
            c
            for c in [copy, *record.get("alternates", ())]
            if c["url"] not in failed | rejected
        ]
        candidates = list({c["url"]: c for c in candidates}.values())
        data = None
        for candidate in candidates:
            url = candidate["url"]
            if not url.startswith("https://"):
                continue
            host = candidate["host"]
            _pause(last_request, host)
            try:
                body = _request(url, accept="application/pdf", timeout=90)
            except (OSError, urllib.error.URLError, ValueError) as error:
                record["fetch_error"] = str(error)[:160]
                failed.add(url)
                continue
            if len(body) <= LARGEST and body.startswith(b"%PDF-"):
                data, copy = body, candidate
                break
            linked = _landing_pdf(body, url, last_request)
            if linked is not None:
                data, copy = linked
                break
            record["fetch_error"] = "response is not a PDF"
            failed.add(url)
        if failed:
            record["failed_urls"] = sorted(failed)
        if data is None:
            print(f"FAILED   {key}: {record.get('fetch_error', 'no candidate')[:90]}")
            problems += 1
            continue
        record["copy"] = copy
        digest = _digest(data)
        if record.get("sha256") and record["sha256"] != digest:
            print(f"CHANGED  {key}: the download differs from the archived copy")
            problems += 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        record.update({"bytes": len(data), "sha256": digest, "retrieved_at": _today()})
        record.pop("fetch_error", None)
        fetched += 1
        print(f"FETCHED  {key} ({len(data) // 1024} KiB)", flush=True)
        if fetched % 20 == 0:
            save_manifest(manifest)
    save_manifest(manifest)
    return 1 if problems else 0


def _is_html(data: bytes) -> bool:
    return data.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html"))


def documents(only: set[str] | None = None) -> int:
    """Archive open documentation pages that are cited by URL alone."""
    manifest = load_manifest()
    problems = saved = 0
    last_request: dict[str, float] = {}
    for key, record in manifest["references"].items():
        if only is not None and key not in only:
            continue
        held = _place(record.get("file"))
        if "sha256" in record and (held is None or held.exists()):
            continue
        url = record.get("identifiers", {}).get("url", "")
        parts = urllib.parse.urlparse(url)
        if parts.scheme != "https" or parts.netloc not in DOCUMENTATION_HOSTS:
            continue
        _pause(last_request, parts.netloc)
        try:
            body = _request(url, accept="text/html", timeout=60)
        except (OSError, urllib.error.URLError, ValueError) as error:
            record["fetch_error"] = str(error)[:160]
            print(f"FAILED   {key}: {record['fetch_error'][:90]}")
            problems += 1
            continue
        if len(body) > LARGEST or not _is_html(body):
            record["fetch_error"] = "response is not HTML"
            print(f"FAILED   {key}: response is not HTML")
            problems += 1
            continue
        digest = _digest(body)
        if record.get("sha256") and record["sha256"] != digest:
            print(f"CHANGED  {key}: the download differs from the archived copy")
            problems += 1
            continue
        name = f"html/{Path(_file_name(key)).stem}.html"
        path = ARCHIVE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        record["file"] = name
        record.update({"bytes": len(body), "sha256": digest, "retrieved_at": _today()})
        record["copy"] = {
            "url": url,
            "host": parts.netloc,
            "found_by": "documentation_page",
            "format": "html",
        }
        record.pop("fetch_error", None)
        saved += 1
        print(f"SAVED    {key} ({len(body) // 1024} KiB)", flush=True)
        if saved % 20 == 0:
            save_manifest(manifest)
    save_manifest(manifest)
    return 1 if problems else 0


def verify() -> int:
    """Compare every archived file with its recorded digest, offline."""
    manifest = load_manifest()
    keys = set(read_bibliography())
    problems = 0
    for key in sorted(set(manifest["references"]) - keys):
        print(f"STALE    {key}: not in docs/references.md")
        problems += 1
    for key in sorted(keys - set(manifest["references"])):
        print(f"UNLISTED {key}: run resolve")
        problems += 1
    archived = 0
    for key, record in manifest["references"].items():
        if "sha256" not in record:
            continue
        path = _place(record.get("file"))
        if path is None or not path.exists():
            print(f"MISSING  {key}: {record.get('file')}")
            problems += 1
        elif _digest(path.read_bytes()) != record["sha256"]:
            print(f"DIFFERS  {key}: {path.name} does not match its digest")
            problems += 1
        else:
            archived += 1
    print(f"{archived} archived files match their digests")
    return 1 if problems else 0


def report() -> int:
    """Print counts of checks, open-access copies and archived files."""
    records = load_manifest()["references"]
    checks = Counter(r["bibliographic_check"]["status"] for r in records.values())
    print(f"references: {len(records)}")
    print(
        "bibliographic_check: "
        + ", ".join(f"{k} {v}" for k, v in sorted(checks.items()))
    )
    print(f"suggested DOIs: {sum('suggested_doi' in r for r in records.values())}")
    print(f"open-access copies: {sum('copy' in r for r in records.values())}")
    archived = [r for r in records.values() if "sha256" in r]
    size = sum(r["bytes"] for r in archived) / 2**20
    pages = sum(r.get("copy", {}).get("format") == "html" for r in archived)
    print(f"archived: {len(archived)} files ({pages} HTML), {size:.1f} MiB")
    return 0


def main(argv: list[str]) -> int:
    """Run one of the commands named in the module documentation."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "command",
        choices=(
            "resolve",
            "refresh",
            "alternates",
            "fetch",
            "documents",
            "verify",
            "report",
        ),
    )
    parser.add_argument("--only", nargs="+", metavar="KEY")
    parser.add_argument(
        "--no-title-search",
        action="store_true",
        help="skip the Crossref title search for articles without identifiers",
    )
    parser.add_argument(
        "--no-openalex",
        action="store_true",
        help="skip the OpenAlex location lookup (its anonymous daily budget is small)",
    )
    arguments = parser.parse_args(argv)
    only = set(arguments.only) if arguments.only else None
    if arguments.command == "resolve":
        return resolve(only, title_search=not arguments.no_title_search)
    if arguments.command == "refresh":
        return refresh()
    if arguments.command == "alternates":
        return alternates(only, openalex=not arguments.no_openalex)
    if arguments.command == "fetch":
        return fetch(only)
    if arguments.command == "documents":
        return documents(only)
    if arguments.command == "verify":
        return verify()
    return report()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
