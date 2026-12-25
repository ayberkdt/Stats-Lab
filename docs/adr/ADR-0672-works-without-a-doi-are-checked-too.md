# ADR-0672: Works without a DOI are checked too

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0361, ADR-0614

## Context

`docs/references.md` had 1,544 entries. The check of `tools/literature.py` compares title, year and first author with Crossref, DataCite or arXiv, so it only
reaches an entry with a DOI or an arXiv identifier. 335 entries had none, or had one that was not asked for yet, and stood as `unchecked`. Most of them are
books and older papers that are easy to find in a library catalogue. A review of these entries also found:

- Two works had two keys each: `REF-RAINFORTH-2018` beside `REF-RAINFORTH-ETAL-2018`, and `REF-JOHNSON-KOTZ-BALAKRISHNAN-1995` beside `REF-JKB-1995`.
- Seventeen articles were written without quotation marks. The tool then read the name of the journal as the title of the work.
- The year came from a note in eleven entries: "1990 (Routledge reissue 2017)" was read as 2017. Eleven works without a date got one from a sentence of the
  text, for example "citing Student (1908)".
- The first author of a DataCite record was compared by the last word of "Meyer, Raphael A.", that is by the letter A, which almost every entry contains.
- `bibliography_line` in the manifest was wrong for 1,253 entries, because every edit moves the lines below it. Nothing used it.

## Decision

1. A DOI or an arXiv identifier is added to the entry where one exists: 109 DOIs and 12 arXiv identifiers, each read in its record. If the DOI belongs to a
   reissue or an electronic edition, the entry says so.
2. For the other works, `literature/catalogue.json` holds what Open Library, DBLP, Semantic Scholar, OpenAlex, DataCite or the NASA Technical Reports Server
   says: title, years, first author, the day it was read and how it was found. These are data. The verdict is computed by the same rule as for Crossref, in
   `resolve`, in the new offline command `refresh`, and again in a test.
3. `refresh` rereads the bibliography after an edit without a network. An entry whose title, authors, year and identifiers did not change keeps its check.
   One that changed loses it and is named.
4. The year is the first one that closes the citation: a full stop, a semicolon or a note in parentheses follows it. A year inside a sentence is none.
5. An entry may name the institution that published the work instead of the person a catalogue lists, if the entry writes the publisher in full. The DOI of
   an R package is dated by its first release, so an entry may cite a later one.
6. One work has one key. `REF-RAINFORTH-ETAL-2018` and `REF-JKB-1995` stay; the other two keys are gone. A test compares title, first author and year of all
   entries, and another looks for cited keys that no entry defines.
7. The check says that a work exists as cited. It does not say that anyone read it. What was read is stated in the entry and in the `where` locators, and none
   of these statements was changed.

## Consequences

- 1,465 of 1,542 entries are confirmed. 77 stay `unchecked`: documentation pages and web specifications, standards and agency handbooks, data sets and source
  files, this project's own contracts, and about ten reports, theses and lecture notes that none of the catalogues lists.
- zbMATH was not used: it does not let an automated client in.
- Six differences between an entry and its record are listed with their reasons in `literature/reviewed.json`.
