# ADR-0614: The bibliography reaches YKN, and docstrings follow the checked locator

- Status: Accepted
- Date: 2026-12-22

## Context

Source links are kept in three places: the docstring that `help()` shows, the
`@source` declaration that carries the review state, and the equation registry.
The bibliography is `docs/references.md`, with a machine-readable copy in
`literature/manifest.json`. An audit of these links against each other and
against the current YKN (`b19c44a4`) found five faults.

1. **Docstrings kept locators that a review had corrected.** In 74 places the
   docstring named a part of the work that no checked declaration of the same
   function names. `radical_inverse` cited Section 15.4 of Owen (2013), whose
   review note says that this section is about the Koksma-Hlawka inequality.
2. **YKN never saw the bibliography.** No reference store was configured and no
   sidecar had a `citations` list, so `ykn check --offline` failed on all 3,955
   contracts and its citation rules had never run.
3. **The review queue reported every contract as changed on Python 3.13.** The
   fingerprints hashed `ast.dump`, which leaves empty lists out since 3.13.
4. **`equation_links.py --audit` needed a patched YKN.** The published catalog
   has no `equations` field.
5. **Nothing ranked the open work.** `trust.py` grades one equation at a time.

## Decision

1. The docstring locator has to agree with a checked one: one number of each is
   equal to, or a subdivision of, a number of the other. Pages and arXiv
   identifiers are not compared. `science/ykn/test_attributions.py` enforces it.
2. `prepare.py` writes the bibliography as YKN `Reference` records, built from
   the manifest, and the `@source` links of each method as its sidecar's
   `citations`. Nothing is kept twice. `[tool.ykn]` names the store.
3. `canonical_dump` writes the text that `ast.dump` gives on Python 3.12, on
   which the stamps were made, on every version. No stamp had to be renewed.
4. The equations of a symbol are read from `attributions.json`.
5. `reading_queue.py` ranks the works by the equations that wait for them and
   the equations that rest on those.

### How the 74 locators were decided

The declaration was not assumed to be right. Each pair was read with its review
note.

- In 58 places the docstring was replaced by the checked locator.
- In 15 places both locators are useful (a theorem number and the equation
  beside it, or the worked example and the general clause). The docstring now
  gives both.
- In one place the *declaration* was wrong. `combine_results` was marked
  `equation_read` at Example E11 of NIST TN 1900. The table of contents gives
  E11 as the microwave step attenuator (p. 44) and E12 as the tin standard
  solution (p. 47), with the average, the weighted average and the
  Welch-Satterthwaite approximation among its methods. The declaration names
  E12 and is `pending` until the passage is read again.

For JCGM 106 the clause titles were read in the BIPM edition: 7.4 is limited to
normal PDFs and two-sided intervals, 9.4 is the joint PDF, and acceptance limits
are set in 9.5.4, not in 9.5.3. The registry repeated the same slips and was
corrected in ten entries.

### Bibliography

Fifteen articles without an identifier got a DOI, each read in its Crossref
record together with title, first author, year and pages. Fourteen are
`confirmed`. Demarta and McNeil (2005) stays `unchecked`, because only the
online date of the record (2007) was read.

Once YKN read the store it reported that Renault and Scheeres (2002) and (2003)
had the same DOI. The manifest had taken the DOI of the related journal article
named in the note of the conference paper, and the check had confirmed it,
because the title of that article is also in the note. The entry now gives its
own DOI first. Two new tests compare every manifest record with its entry and
refuse a DOI with two owners.

## Consequences

- `ykn check --offline` reports no error and 2,346 warnings: links without a
  locator. That is the open work, and the reading queue orders it.
- `ykn export --format bibtex --all-references` writes a BibTeX file of all
  1,271 works.
- `ykn doctor` still objects to the shim `src/uncertis/_scimeta.py`. Its
  protocol `1.1` adds `@equation`, which YKN has not published.
- A checked state is a record of a reading, not a proof of the label. The E11
  slip was found only because a docstring contradicted it.

## Verification

- `science/ykn/test_attributions.py`, `test_reading_queue.py`,
  `test_reference_export.py` and `test_review_queue.py`.
- `canonical_dump` equals `ast.dump` of Python 3.12.3 on 157 source files. The
  queue is the same on 3.11.18, 3.12.3 and 3.13.18: two contracts on
  `94dd202c`, where 3.13 had listed all 3,955.
- Every command of `science/ykn/README.md` that needs no Lean was run with YKN
  `b19c44a4`.
