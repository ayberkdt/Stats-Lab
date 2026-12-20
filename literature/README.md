# Literature archive

Local copies of the open-access works that [`docs/references.md`](../docs/references.md)
cites, so that the sources behind the equation registry and the `@source`
declarations can be read without depending on publishers' servers.

[`manifest.json`](manifest.json) has one record for every bibliography key:

| Field | Meaning |
|---|---|
| `kind`, `title`, `authors`, `year`, `identifiers` | Read from the bibliography entry (DOI, arXiv, ISBN, URL) |
| `bibliographic_check` | Comparison of title, year and first author with Crossref or DataCite (DOI) or the arXiv API: `confirmed`, `conflict` (with `mismatches`), `unresolved`, `unavailable` or `unchecked`; `reviewed_mismatches` lists differences accepted in `reviewed.json` |
| `suggested_doi` | A DOI Crossref found for an article without one: the only record whose title, year, first author and journal or proceedings name all agree with the entry. It is not in the bibliography until a person adds it |
| `open_access` | Open-access status reported by Semantic Scholar |
| `copy` | Where the open-access copy comes from (URL, host, licence if known, how it was found: for example `citation_pdf_url`, the PDF link a landing page names, or `documentation_page` with `format: html`) |
| `file`, `bytes`, `sha256`, `retrieved_at` | The archived file and its digest; `retrieved_by: hand` marks a copy a person saved. A work with no open copy, such as a closed article or book, is recorded too when its PDF is saved under `pdf/<key without REF-, lower case>.pdf` and `fetch` runs; `resolve` keeps such a file |
| `fetch_error` | Why the last download failed. Most failures are publisher pages that refuse automated clients (HTTP 403); such a copy can be saved from a browser into `pdf/` under the `file` name and recorded with `fetch`, which then only checks it |

Titles are compared after removing typesetting: case, punctuation, HTML,
TeX (`\ell`, `\hat R`), Greek letters, and section numbers such as "LIII.".
A family name may be written with or without the German umlaut
transliteration. The year may differ by one, may be any of the record's print
or online dates, for an arXiv record the later year of the journal version,
or a year the entry itself names (a reissue or republication). A parenthesised qualifier after a corporate author, such as
"(US)", is not a family name.

[`reviewed.json`](reviewed.json) lists mismatches that a person read against
the external record and found to be the catalogue's own convention rather than
an error in the entry, each with the reason: for example a DOI registered for
a whole journal section, or a software package DOI dated by its first
release. The check accepts exactly the listed text; a different external
title or year is a conflict again.

The PDFs are kept in `pdf/`, and documentation pages and web specifications
(Python, NumPy, Stan, W3C, WHATWG, Unicode, NIST) in `html/`. Neither is
committed: most open-access copies may be read and stored, but not published again, and their licences were not
checked one by one. Only works with a lawful free copy are archived (arXiv
preprints, publisher open access, repository copies and public-agency
documents). Books and subscription articles stay out of the archive.

```powershell
python tools/literature.py resolve    # refresh identifiers, checks and copies (network)
python tools/literature.py fetch      # download missing copies (network)
python tools/literature.py documents  # save documentation pages as HTML (network)
python tools/literature.py verify     # check the archive against the digests (offline)
python tools/literature.py report     # print counts
```

`resolve` never edits the bibliography. A `conflict` means that an external
record disagrees with the entry; a person decides which one is wrong. `fetch`
keeps a download only if it is a PDF; when a candidate answers with a landing
page, it follows that page's `citation_pdf_url` once. Once a digest is
recorded, a download is kept only if the digest is unchanged; a changed file is reported as `CHANGED` and not
stored. A record in the manifest says where a copy came from, not that the
work was read: what was read and where is recorded in the `where` locators of
the source declarations and in the bibliography entries.
