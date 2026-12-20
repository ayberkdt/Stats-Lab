# Literature archive

Local copies of the open-access works that [`docs/references.md`](../docs/references.md)
cites, so that the sources behind the equation registry and the `@source`
declarations can be read without depending on publishers' servers.

[`manifest.json`](manifest.json) has one record for every bibliography key:

| Field | Meaning |
|---|---|
| `kind`, `title`, `authors`, `year`, `identifiers` | Read from the bibliography entry (DOI, arXiv, ISBN, URL) |
| `bibliographic_check` | Comparison of title, year and first author with Crossref or DataCite (DOI) or the arXiv API: `confirmed`, `conflict` (with `mismatches`), `unresolved`, `unavailable` or `unchecked` |
| `suggested_doi` | A DOI Crossref found for an article without one: the only record whose title, year, first author and journal or proceedings name all agree with the entry. It is not in the bibliography until a person adds it |
| `open_access` | Open-access status reported by Semantic Scholar |
| `copy` | Where the open-access PDF comes from (URL, host, licence if known, how it was found) |
| `file`, `bytes`, `sha256`, `retrieved_at` | The archived file and its digest |
| `fetch_error` | Why the last download failed. Most failures are publisher pages that refuse automated clients (HTTP 403); such a copy can be saved from a browser into `pdf/` under the `file` name and recorded with `fetch`, which then only checks it |

Titles are compared after removing typesetting: case, punctuation, HTML,
TeX (`\ell`, `\hat R`), Greek letters, and section numbers such as "LIII.".
A family name may be written with or without the German umlaut
transliteration. The year may differ by one, may be any of the record's print
or online dates, and for an arXiv record may be the later year of the
journal version.

The PDFs are kept in `pdf/` and are not committed: most open-access copies
may be read and stored, but not published again, and their licences were not
checked one by one. Only works with a lawful free copy are archived (arXiv
preprints, publisher open access, repository copies and public-agency
documents). Books and subscription articles stay out of the archive.

```powershell
python tools/literature.py resolve    # refresh identifiers, checks and copies (network)
python tools/literature.py fetch      # download missing copies (network)
python tools/literature.py verify     # check the archive against the digests (offline)
python tools/literature.py report     # print counts
```

`resolve` never edits the bibliography. A `conflict` means that an external
record disagrees with the entry; a person decides which one is wrong. `fetch`
keeps a download only if it is a PDF and, once a digest is recorded, only if
the digest is unchanged; a changed file is reported as `CHANGED` and not
stored. A record in the manifest says where a copy came from, not that the
work was read: what was read and where is recorded in the `where` locators of
the source declarations and in the bibliography entries.
