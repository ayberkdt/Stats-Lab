"""Keep the literature manifest consistent with the bibliography, offline.

``tools/literature.py`` reads ``docs/references.md``; these tests check how it
reads identifiers and years from entries written in the bibliography's own
style, when it accepts an external record as the same work, and that the
committed manifest lists exactly the bibliography keys with well-formed
archive records. No test opens a network connection.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _load_tool() -> object:
    """Import ``tools/literature.py`` as a module."""
    path = ROOT / "tools" / "literature.py"
    spec = importlib.util.spec_from_file_location("literature_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOOL = _load_tool()


class EntryParsingTests(unittest.TestCase):
    """Identifiers, title and year are read from one bibliography entry."""

    def test_doi_with_parentheses_is_read_from_the_link_text(self) -> None:
        """Keep parentheses and angle brackets that belong to the DOI."""
        entry = TOOL.parse_entry(  # type: ignore[attr-defined]
            "REF-X",
            'Craig H. Bishop. "Adaptive Sampling." *Monthly Weather Review* '
            "129(3), 420-436, 2001.\nDOI: [10.1175/1520-0493(2001)129<0420:ASWTET>"
            "2.0.CO;2](https://doi.org/10.1175/1520-0493(2001)129%3C0420:ASWTET%3E"
            "2.0.CO;2).",
        )
        self.assertEqual(
            entry["identifiers"]["doi"],
            "10.1175/1520-0493(2001)129<0420:ASWTET>2.0.CO;2",
        )
        self.assertEqual(entry["title"], "Adaptive Sampling")
        self.assertEqual(entry["kind"], "article")

    def test_year_of_the_citation_wins_over_dates_of_notes(self) -> None:
        """Ignore later dates such as the day the metadata was checked."""
        entry = TOOL.parse_entry(  # type: ignore[attr-defined]
            "REF-X",
            'Kristian Bredies. "Total Generalized Variation." *SIAM Journal on '
            "Imaging Sciences* 3(3), 492-526, 2010. Metadata checked against "
            "Crossref (2026-11-26).",
        )
        self.assertEqual(entry["year"], 2010)

    def test_page_ranges_are_not_years(self) -> None:
        """Skip a four-digit page range before the year of publication."""
        entry = TOOL.parse_entry(  # type: ignore[attr-defined]
            "REF-X",
            'Sourav Chatterjee. "A New Coefficient of Correlation." *Journal of '
            "the American Statistical Association* 116(536), 2009-2022, 2021.",
        )
        self.assertEqual(entry["year"], 2021)

    def test_digits_inside_a_name_are_not_years(self) -> None:
        """Do not read a year out of an identifier such as ``sobol2002``."""
        entry = TOOL.parse_entry(  # type: ignore[attr-defined]
            "REF-X",
            "Bertrand Iooss. *sensitivity: Global Sensitivity Analysis*. R "
            "package. The estimators `sobol2002` and `sobol2007`.",
        )
        self.assertIsNone(entry["year"])

    def test_year_that_closes_the_citation(self) -> None:
        """Take the cited edition, not a reissue, a note or a report number."""
        cases = {
            "A. Author. *Tables*. Press, New York, 1965 (translated from the "
            "Russian edition, Moscow, 1964).": 1965,
            "A. Author. *Models*. Hall, London, 1990 (Routledge reissue 2017). "
            "Additive models.": 1990,
            'A. Author. "Probabilities." Report, Murray Hill, NJ, 2000; revised '
            "version dated 5 February 2002.": 2000,
            "A. Author. *Simple Guide*. NIST Technical Note 1900, 2015.": 2015,
            'A. Author. "A Method." In *Advances in Systems 27 (NIPS 2014)*; '
            "arXiv:1407.0202.": 2014,
            'A. Author. "A Loss." In *Statistics 106*, Springer, 1995, 299-317.': 1995,
            "Author, A. (1951). Aspects of combustion. *Journal of Rockets* 21.": 1951,
            "Team. *Sleep Data*. Documentation of a data set, citing Cushny "
            "(1905) and page 20 of Student (1908) as its sources.": None,
            "Service. *leap-seconds.list*. The leap seconds of UTC from 1972 on.": None,
        }
        for text, year in cases.items():
            with self.subTest(text=text):
                entry = TOOL.parse_entry("REF-X", text)  # type: ignore[attr-defined]
                self.assertEqual(entry["year"], year)

    def test_book_title_arxiv_and_isbn(self) -> None:
        """Read an italic book title, an ISBN and an arXiv identifier."""
        book = TOOL.parse_entry(  # type: ignore[attr-defined]
            "REF-X",
            "Christopher M. Bishop. *Pattern Recognition and Machine Learning*. "
            "Springer, 2006. ISBN 978-0-387-31073-2.",
        )
        self.assertEqual(book["kind"], "book")
        self.assertEqual(book["identifiers"]["isbn"], "978-0-387-31073-2")
        preprint = TOOL.parse_entry(  # type: ignore[attr-defined]
            "REF-X",
            'A. Author. "A Preprint." arXiv:1807.08855v2, 2018.',
        )
        self.assertEqual(preprint["identifiers"]["arxiv"], "1807.08855")


class RecordMatchingTests(unittest.TestCase):
    """An external record is the same work only if title, year and author agree."""

    ENTRY = {
        "title": "Total Generalized Variation",
        "authors": "Kristian Bredies, Karl Kunisch and Thomas Pock",
        "year": 2010,
    }

    def test_matching_record_is_confirmed(self) -> None:
        """Accept case and punctuation differences and a one-year offset."""
        status, problems = TOOL.check_record(  # type: ignore[attr-defined]
            self.ENTRY, "Total generalized variation", 2011, ["Kristian Bredies"]
        )
        self.assertEqual((status, problems), ("confirmed", []))

    def test_each_disagreement_is_reported(self) -> None:
        """Name every field that differs instead of correcting the entry."""
        status, problems = TOOL.check_record(  # type: ignore[attr-defined]
            self.ENTRY, "Image Denoising", 2014, ["Someone Else"]
        )
        self.assertEqual(status, "conflict")
        self.assertEqual(len(problems), 3)

    def test_subtitle_may_be_missing_on_one_side(self) -> None:
        """Accept a long title that the other side extends with a subtitle."""
        self.assertTrue(
            TOOL.titles_agree(  # type: ignore[attr-defined]
                "Bayesian Calibration of Computer Models",
                "Bayesian calibration of computer models: with discussion",
            )
        )
        self.assertFalse(
            TOOL.titles_agree("Learning", "Learning to Rank")  # type: ignore[attr-defined]
        )
        self.assertTrue(
            TOOL.titles_agree(  # type: ignore[attr-defined]
                "QuickCheck: A Lightweight Tool for Random Testing", "QuickCheck"
            )
        )

    def test_unquoted_title_is_found_in_the_entry_text(self) -> None:
        """Confirm a title the entry writes without quotation marks."""
        entry = TOOL.parse_entry(  # type: ignore[attr-defined]
            "REF-X",
            "Adrian W. Bowman. An alternative method of cross-validation for the "
            "smoothing of density estimates. *Biometrika* 71(2), 353-360, 1984.",
        )
        status, _ = TOOL.check_record(  # type: ignore[attr-defined]
            entry,
            "An alternative method of cross-validation for the smoothing of "
            "density estimates",
            1984,
            ["Adrian W. Bowman"],
        )
        self.assertEqual(status, "confirmed")

    def test_typesetting_differences_are_ignored(self) -> None:
        """Treat TeX, Greek letters, HTML and section numbers as the same title."""
        pairs = [
            (
                "Flexible Krylov Methods for lp Regularization",
                "Flexible Krylov Methods for $\\ell_p$ Regularization",
            ),
            ("Fast epsilon-free Inference", "Fast $ε$-free Inference"),
            (
                "Nested R-hat: Assessing Convergence",
                "Nested $\\hat R$: Assessing Convergence",
            ),
            (
                "On Lines and Planes of Closest Fit to Systems of Points in Space",
                "LIII. <i>On lines and planes of closest fit to systems of points "
                "in space</i>",
            ),
        ]
        for local, external in pairs:
            with self.subTest(external=external):
                self.assertTrue(
                    TOOL.titles_agree(local, external)  # type: ignore[attr-defined]
                )

    def test_transliterated_umlaut_names_the_same_author(self) -> None:
        """Accept "Eichstaedt" for "Eichstädt" and reject another family name."""
        entry = {"title": "Filters", "authors": "S. Eichstaedt", "year": 2010}
        confirmed = TOOL.check_record(  # type: ignore[attr-defined]
            entry, "Filters", 2010, ["S Eichstädt"]
        )
        other = TOOL.check_record(  # type: ignore[attr-defined]
            entry, "Filters", 2010, ["S Eichstein"]
        )
        self.assertEqual(confirmed, ("confirmed", []))
        self.assertEqual(other[0], "conflict")

    def test_journal_year_of_a_preprint_and_print_date(self) -> None:
        """Accept the later journal year of a preprint and a print date."""
        entry = dict(self.ENTRY, year=2014)
        preprint = TOOL.check_record(  # type: ignore[attr-defined]
            entry, entry["title"], 2010, ["Kristian Bredies"], preprint=True
        )
        printed = TOOL.check_record(  # type: ignore[attr-defined]
            entry, entry["title"], 2010, ["Kristian Bredies"], other_years=[2014]
        )
        neither = TOOL.check_record(  # type: ignore[attr-defined]
            entry, entry["title"], 2010, ["Kristian Bredies"]
        )
        self.assertEqual(preprint, ("confirmed", []))
        self.assertEqual(printed, ("confirmed", []))
        self.assertEqual(neither[0], "conflict")

    def test_reissue_year_named_in_the_entry(self) -> None:
        """Accept the date of a reissue that the entry itself names."""
        entry = dict(
            self.ENTRY,
            year=1986,
            text="Total Generalized Variation. Reissued by Routledge, 2017.",
        )
        reissue = TOOL.check_record(  # type: ignore[attr-defined]
            entry, entry["title"], 2017, ["Kristian Bredies"]
        )
        other = TOOL.check_record(  # type: ignore[attr-defined]
            entry, entry["title"], 2005, ["Kristian Bredies"]
        )
        self.assertEqual(reissue, ("confirmed", []))
        self.assertEqual(other[0], "conflict")

    def test_qualifier_of_a_corporate_author_is_ignored(self) -> None:
        """Read "(US)" after an agency name as a qualifier, not a family name."""
        entry = dict(
            self.ENTRY, authors="National Institute of Standards and Technology"
        )
        status, problems = TOOL.check_record(  # type: ignore[attr-defined]
            entry,
            entry["title"],
            2010,
            ["National Institute of Standards and Technology (US)"],
        )
        self.assertEqual((status, problems), ("confirmed", []))

    def test_institution_may_stand_for_the_listed_person(self) -> None:
        """Accept the publisher as author only if the entry writes its name."""
        entry = dict(
            self.ENTRY,
            authors="NIST/SEMATECH",
            text="NIST/SEMATECH. Total Generalized Variation. National Institute "
            "of Standards and Technology.",
        )
        for publisher, expected in (
            ("National Institute of Standards and Technology", "confirmed"),
            ("Another Institute of Measurement", "conflict"),
            ("NIST", "conflict"),  # too short to tell an institution from a word
            ("", "conflict"),
        ):
            with self.subTest(publisher=publisher):
                status, _ = TOOL.check_record(  # type: ignore[attr-defined]
                    entry,
                    entry["title"],
                    2010,
                    ["William F. Guthrie"],
                    publisher=publisher,
                )
                self.assertEqual(status, expected)

    def test_datacite_author_is_compared_by_family_name(self) -> None:
        """Read "Meyer, Raphael A." as Meyer; an initial matches any entry."""
        reply = {
            "data": {
                "attributes": {
                    "titles": [{"title": "Optimal Stochastic Trace Estimation"}],
                    "creators": [
                        {
                            "name": "Meyer, Raphael A.",
                            "givenName": "Raphael A.",
                            "familyName": "Meyer",
                        }
                    ],
                    "publisher": "arXiv",
                    "publicationYear": 2020,
                }
            }
        }
        body = json.dumps(reply).encode()
        with mock.patch.object(TOOL, "_call", return_value=body):
            record = TOOL.datacite_by_doi("10.1/x")  # type: ignore[attr-defined]
        assert record is not None
        self.assertEqual(record["authors"], ["Raphael A. Meyer"])
        entry = {"title": record["title"], "year": 2020}
        for authors, expected in (
            ("Raphael A. Meyer and Cameron Musco", "confirmed"),
            ("Aleksandr Ivanov", "conflict"),
        ):
            with self.subTest(authors=authors):
                status, _ = TOOL.check_record(  # type: ignore[attr-defined]
                    {**entry, "authors": authors},
                    record["title"],
                    record["year"],
                    record["authors"],
                )
                self.assertEqual(status, expected)

    def test_package_doi_is_dated_by_the_first_release(self) -> None:
        """Accept a later release of an R package, not an earlier one."""
        external = {
            "title": "nortest: Tests for Normality",
            "year": 2006,
            "authors": ["Juergen Gross"],
            "source": "api.crossref.org",
        }
        for doi, year, expected in (
            ("10.32614/CRAN.package.nortest", 2015, "confirmed"),
            ("10.32614/CRAN.package.nortest", 2001, "conflict"),
            ("10.1000/nortest", 2015, "conflict"),
        ):
            with self.subTest(doi=doi, year=year):
                entry = {
                    "key": "REF-X",
                    "title": "nortest: Tests for Normality",
                    "authors": "Juergen Gross and Uwe Ligges",
                    "year": year,
                    "identifiers": {"doi": doi},
                }
                check = TOOL._check(entry, external, "x")  # type: ignore[attr-defined]
                self.assertEqual(check["status"], expected)

    def test_reviewed_mismatch_is_accepted_only_verbatim(self) -> None:
        """A listed mismatch is accepted; any other text stays a conflict."""
        entry = dict(self.ENTRY, key="REF-X", text="", identifiers={})
        reviewed = {"REF-X": {"accepted": ["year: 2005"]}}
        with mock.patch.object(TOOL, "load_reviewed", return_value=reviewed):
            listed = TOOL._check(  # type: ignore[attr-defined]
                entry,
                {
                    "title": entry["title"],
                    "year": 2005,
                    "authors": ["Kristian Bredies"],
                    "source": "api.crossref.org",
                },
                "api.crossref.org",
            )
            unlisted = TOOL._check(  # type: ignore[attr-defined]
                entry,
                {
                    "title": entry["title"],
                    "year": 2004,
                    "authors": ["Kristian Bredies"],
                    "source": "api.crossref.org",
                },
                "api.crossref.org",
            )
        self.assertEqual(listed["status"], "confirmed")
        self.assertEqual(listed["reviewed_mismatches"], ["year: 2005"])
        self.assertEqual(unlisted["status"], "conflict")

    def test_reviewed_file_names_bibliography_keys(self) -> None:
        """Every reviewed entry is a bibliography key with a reason."""
        keys = set(TOOL.read_bibliography())  # type: ignore[attr-defined]
        for key, review in TOOL.load_reviewed().items():  # type: ignore[attr-defined]
            with self.subTest(key=key):
                self.assertIn(key, keys)
                self.assertTrue(review["accepted"])
                self.assertTrue(review["reason"])

    def test_venue_must_be_written_in_the_entry(self) -> None:
        """Tell a proceedings paper from the journal paper of the same title."""
        entry = {"text": 'A. Author. "Title." *SIAM Journal on Numerical Analysis*.'}
        self.assertTrue(
            TOOL.venue_agrees(  # type: ignore[attr-defined]
                entry, "SIAM Journal on Numerical Analysis"
            )
        )
        self.assertFalse(
            TOOL.venue_agrees(  # type: ignore[attr-defined]
                entry, "2004 43rd IEEE Conference on Decision and Control"
            )
        )
        self.assertFalse(TOOL.venue_agrees(entry, ""))  # type: ignore[attr-defined]


class CatalogueTests(unittest.TestCase):
    """Works without a DOI are compared with library and index catalogues."""

    SOURCES = frozenset(
        {
            "openlibrary.org",
            "dblp.org",
            "api.semanticscholar.org",
            "api.openalex.org",
            "api.datacite.org",
            "api.crossref.org",
            "ntrs.nasa.gov",
        }
    )

    def test_catalogue_records_are_well_formed(self) -> None:
        """Each record names its source and day, and an entry without a DOI."""
        entries = TOOL.read_bibliography()  # type: ignore[attr-defined]
        fields = {"source", "title", "years", "authors", "found_by", "read_at"}
        optional = {"publisher", "preprint", "record"}
        for key, record in TOOL.load_catalogue().items():  # type: ignore[attr-defined]
            with self.subTest(key=key):
                self.assertIn(key, entries)
                self.assertFalse({"doi", "arxiv"} & set(entries[key]["identifiers"]))
                self.assertLessEqual(fields, set(record))
                self.assertLessEqual(set(record), fields | optional)
                self.assertIn(record["source"], self.SOURCES)
                self.assertRegex(record["read_at"], r"^20\d\d-\d\d-\d\d$")
                self.assertTrue(all(isinstance(y, int) for y in record["years"]))
                self.assertTrue(record["title"] and record["found_by"])

    def test_manifest_holds_the_comparison_with_each_record(self) -> None:
        """The stored check is what the comparison gives today."""
        entries = TOOL.read_bibliography()  # type: ignore[attr-defined]
        stored = TOOL.load_manifest()["references"]  # type: ignore[attr-defined]
        for key, record in TOOL.load_catalogue().items():  # type: ignore[attr-defined]
            with self.subTest(key=key):
                check = TOOL.catalogue_check(entries[key], record)  # type: ignore[attr-defined]
                self.assertEqual(check["status"], "confirmed", check)
                self.assertEqual(stored[key]["bibliographic_check"], check)

    def test_any_listed_year_of_the_work_agrees(self) -> None:
        """A library record lists the years of all editions."""
        entry = {
            "key": "REF-X",
            "title": "Finite Markov Chains",
            "authors": "John G. Kemeny and J. Laurie Snell",
            "year": 1976,
            "identifiers": {},
        }
        record = {
            "source": "openlibrary.org",
            "title": "Finite Markov chains",
            "years": [1983, 1960, 1976],
            "authors": ["John G. Kemeny"],
            "found_by": "ISBN",
            "read_at": "2026-12-25",
        }
        check = TOOL.catalogue_check(entry, record)  # type: ignore[attr-defined]
        self.assertEqual(check["status"], "confirmed")
        self.assertEqual(check["checked_at"], "2026-12-25")
        other = TOOL.catalogue_check(  # type: ignore[attr-defined]
            {**entry, "year": 1970}, record
        )
        self.assertEqual(other["mismatches"], ["year: 1960"])

    def test_refresh_keeps_only_checks_of_unchanged_entries(self) -> None:
        """Ask no service; reset an edited entry and apply catalogue records."""
        text = (
            "# Bibliography\n\n"
            '## REF-SAME-2001\n\nA. Bell. "A Title." *Journal* 1, 2001.\n'
            "DOI: [10.1000/a](https://doi.org/10.1000/a).\n\n"
            '## REF-EDITED-2002\n\nA. Bell. "A New Title." *Journal* 2, 2002.\n'
            "DOI: [10.1000/b](https://doi.org/10.1000/b).\n\n"
            "## REF-BOOK-2003\n\nC. Dale. *A Book*. Press, 2003.\n\n"
            "## REF-PAGE\n\nTeam. *A Page*. Documentation.\n"
        )
        confirmed = {
            "status": "confirmed",
            "checked_at": "2026-12-20",
            "source": "api.crossref.org",
        }
        with tempfile.TemporaryDirectory() as folder:
            place = Path(folder)
            (place / "references.md").write_text(text, encoding="utf-8")
            entries = TOOL.read_bibliography(  # type: ignore[attr-defined]
                place / "references.md"
            )
            old = {
                key: {
                    **{field: entries[key][field] for field in TOOL.FIELDS},  # type: ignore[attr-defined]
                    "bibliographic_check": dict(confirmed),
                    "file": "kept",
                }
                for key in ("REF-SAME-2001", "REF-EDITED-2002")
            }
            old["REF-EDITED-2002"]["title"] = "An Old Title"
            old["REF-GONE-1999"] = {"bibliographic_check": dict(confirmed)}
            manifest = {"references": old}
            catalogue = {
                "REF-BOOK-2003": {
                    "source": "openlibrary.org",
                    "title": "A book",
                    "years": [2003],
                    "authors": ["Carol Dale"],
                    "found_by": "title",
                    "read_at": "2026-12-25",
                }
            }
            output = io.StringIO()
            with (
                mock.patch.object(TOOL, "read_bibliography", return_value=entries),
                mock.patch.object(TOOL, "load_manifest", return_value=manifest),
                mock.patch.object(TOOL, "save_manifest", lambda _: None),
                mock.patch.object(TOOL, "load_catalogue", return_value=catalogue),
                mock.patch.object(TOOL, "_request", side_effect=AssertionError),
                contextlib.redirect_stdout(output),
            ):
                status = TOOL.refresh()  # type: ignore[attr-defined]
        records = manifest["references"]
        checks = {key: r["bibliographic_check"]["status"] for key, r in records.items()}
        self.assertEqual(
            checks,
            {
                "REF-SAME-2001": "confirmed",
                "REF-EDITED-2002": "unchecked",
                "REF-BOOK-2003": "confirmed",
                "REF-PAGE": "unchecked",
            },
        )
        self.assertEqual(records["REF-EDITED-2002"]["title"], "A New Title")
        self.assertEqual(records["REF-EDITED-2002"]["file"], "kept")
        self.assertEqual(status, 1)
        self.assertIn("CHANGED  REF-EDITED-2002", output.getvalue())
        self.assertNotIn("REF-SAME-2001", output.getvalue())


class CitationKeyTests(unittest.TestCase):
    """Every cited key exists, and one work has one key."""

    def test_every_cited_key_is_in_the_bibliography(self) -> None:
        """Find a key in square brackets that no entry defines."""
        keys = set(TOOL.read_bibliography())  # type: ignore[attr-defined]
        cited = re.compile(r"\[(REF-[A-Z0-9]+(?:-[A-Z0-9]+)+)")
        unknown: dict[str, str] = {}
        for folder in ("src", "tools", "tests", "examples", "benchmarks", "docs"):
            for path in sorted((ROOT / folder).rglob("*")):
                if path.suffix not in {".py", ".md"} or not path.is_file():
                    continue
                for key in cited.findall(path.read_text(encoding="utf-8")):
                    if key not in keys:
                        unknown[key] = str(path.relative_to(ROOT))
        self.assertEqual(unknown, {})

    def test_no_work_has_two_keys(self) -> None:
        """Compare title, first author and year; handbook sections may share them."""
        normalize = TOOL.normalize_title  # type: ignore[attr-defined]
        owners: dict[tuple[str, str, object], list[str]] = {}
        for key, entry in TOOL.read_bibliography().items():  # type: ignore[attr-defined]
            title = normalize(entry["title"])
            if not title or title == "ehandbookofstatisticalmethods":
                continue
            first = re.split(r",| and ", entry["authors"])[0].split()
            family = normalize(first[-1]) if first else ""
            owners.setdefault((title, family, entry["year"]), []).append(key)
        self.assertEqual([keys for keys in owners.values() if len(keys) > 1], [])


class HandSavedCopyTests(unittest.TestCase):
    """A copy a person saved from a browser is recorded without a download."""

    def test_saved_pdf_is_recorded_and_other_files_are_refused(self) -> None:
        """Record the digest of a PDF; refuse a file that is not a PDF."""
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder)
            (archive / "pdf").mkdir()
            (archive / "pdf" / "good.pdf").write_bytes(b"%PDF-1.7 body")
            (archive / "pdf" / "bad.pdf").write_bytes(b"<html>sign in</html>")
            copy = {"url": "https://example.org/x.pdf", "host": "example.org"}
            manifest = {
                "references": {
                    "REF-GOOD": {"copy": copy, "file": "pdf/good.pdf"},
                    "REF-BAD": {"copy": copy, "file": "pdf/bad.pdf"},
                }
            }
            saved: list[dict] = []
            with (
                mock.patch.object(TOOL, "ARCHIVE", archive),
                mock.patch.object(TOOL, "load_manifest", return_value=manifest),
                mock.patch.object(TOOL, "save_manifest", saved.append),
                mock.patch.object(TOOL, "_request", side_effect=AssertionError),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                status = TOOL.fetch()  # type: ignore[attr-defined]
        good = manifest["references"]["REF-GOOD"]
        self.assertEqual(status, 1)
        self.assertEqual(good["retrieved_by"], "hand")
        self.assertEqual(good["bytes"], len(b"%PDF-1.7 body"))
        self.assertRegex(good["sha256"], r"^[0-9a-f]{64}$")
        self.assertNotIn("sha256", manifest["references"]["REF-BAD"])
        self.assertTrue(saved)

    def test_saved_pdf_of_a_closed_work_is_recorded_under_its_key(self) -> None:
        """A PDF saved under the key's file name is recorded with no open copy."""
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder)
            (archive / "pdf").mkdir()
            (archive / "pdf" / "closed-2001.pdf").write_bytes(b"%PDF-1.3 body")
            manifest = {
                "references": {
                    "REF-CLOSED-2001": {"open_access": "closed"},
                    "REF-NONE": {},
                }
            }
            with (
                mock.patch.object(TOOL, "ARCHIVE", archive),
                mock.patch.object(TOOL, "load_manifest", return_value=manifest),
                mock.patch.object(TOOL, "save_manifest", lambda _: None),
                mock.patch.object(TOOL, "_request", side_effect=AssertionError),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                status = TOOL.fetch()  # type: ignore[attr-defined]
        closed = manifest["references"]["REF-CLOSED-2001"]
        self.assertEqual(status, 0)
        self.assertEqual(closed["file"], "pdf/closed-2001.pdf")
        self.assertEqual(closed["retrieved_by"], "hand")
        self.assertNotIn("copy", closed)
        self.assertEqual(manifest["references"]["REF-NONE"], {})


def _fetch_with(
    record: dict, responses: dict[str, object], archive: Path
) -> tuple[int, dict, list[str]]:
    """Run ``fetch`` on one record with ``_request`` answering from ``responses``."""
    manifest = {"references": {"REF-X": record}}
    asked: list[str] = []

    def answer(url: str, **_: object) -> bytes:
        asked.append(url)
        reply = responses[url]
        if isinstance(reply, Exception):
            raise reply
        assert isinstance(reply, bytes)
        return reply

    with (
        mock.patch.object(TOOL, "ARCHIVE", archive),
        mock.patch.object(TOOL, "load_manifest", return_value=manifest),
        mock.patch.object(TOOL, "save_manifest", lambda _: None),
        mock.patch.object(TOOL, "_request", answer),
        mock.patch.object(TOOL.time, "sleep", lambda _: None),  # type: ignore[attr-defined]
        contextlib.redirect_stdout(io.StringIO()),
    ):
        status = TOOL.fetch()  # type: ignore[attr-defined]
    return status, record, asked


class LandingPageTests(unittest.TestCase):
    """A landing page that names its PDF is followed once."""

    LANDING = "https://example.org/article"
    PDF = "https://cdn.example.org/a.pdf"

    def _record(self) -> dict:
        return {
            "copy": {"url": self.LANDING, "host": "example.org"},
            "file": "pdf/x.pdf",
        }

    def test_meta_tag_is_found_with_either_attribute_order(self) -> None:
        """Read ``citation_pdf_url`` whatever the attribute order and quoting."""
        for tag in (
            f'<meta name="citation_pdf_url" content="{self.PDF}">',
            f"<meta content='{self.PDF}' name='citation_pdf_url'/>",
        ):
            with self.subTest(tag=tag), tempfile.TemporaryDirectory() as folder:
                page = f"<!DOCTYPE html><html><head>{tag}</head></html>".encode()
                status, record, asked = _fetch_with(
                    self._record(),
                    {self.LANDING: page, self.PDF: b"%PDF-1.5 body"},
                    Path(folder),
                )
                self.assertEqual(status, 0)
                self.assertEqual(asked, [self.LANDING, self.PDF])
                self.assertEqual(
                    record["copy"],
                    {
                        "url": self.PDF,
                        "host": "cdn.example.org",
                        "found_by": "citation_pdf_url",
                    },
                )
                self.assertRegex(record["sha256"], r"^[0-9a-f]{64}$")

    def test_refused_pdf_link_is_not_retried(self) -> None:
        """Ask once; a 403 marks the record failed and nothing is repeated."""
        refusal = urllib.error.HTTPError(self.PDF, 403, "Forbidden", None, None)  # type: ignore[arg-type]
        page = (
            f'<html><meta name="citation_pdf_url" content="{self.PDF}"></html>'
        ).encode()
        with tempfile.TemporaryDirectory() as folder:
            status, record, asked = _fetch_with(
                self._record(), {self.LANDING: page, self.PDF: refusal}, Path(folder)
            )
        self.assertEqual(status, 1)
        self.assertEqual(asked, [self.LANDING, self.PDF])
        self.assertNotIn("sha256", record)


class DocumentationTests(unittest.TestCase):
    """Open documentation pages are kept as HTML, nothing else."""

    URL = "https://docs.python.org/3/library/hashlib.html"

    def _run(self, body: bytes) -> tuple[int, dict, Path | None]:
        record = {"identifiers": {"url": self.URL}}
        other = {"identifiers": {"url": "https://example.org/page"}}
        manifest = {"references": {"REF-DOC-1": record, "REF-OTHER": other}}
        asked: list[str] = []

        def answer(url: str, **_: object) -> bytes:
            asked.append(url)
            return body

        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder)
            with (
                mock.patch.object(TOOL, "ARCHIVE", archive),
                mock.patch.object(TOOL, "load_manifest", return_value=manifest),
                mock.patch.object(TOOL, "save_manifest", lambda _: None),
                mock.patch.object(TOOL, "_request", answer),
                mock.patch.object(TOOL.time, "sleep", lambda _: None),  # type: ignore[attr-defined]
                contextlib.redirect_stdout(io.StringIO()),
            ):
                status = TOOL.documents()  # type: ignore[attr-defined]
            self.assertEqual(asked, [self.URL])
            self.assertNotIn("file", other)
            written = archive / "html" / "doc-1.html"
            saved = written.read_bytes() if written.exists() else None
        return status, record, (None if saved is None else Path(str(len(saved))))

    def test_documentation_page_is_saved_and_recorded(self) -> None:
        """Save an HTML page and record its digest and copy."""
        page = b"\n <!DOCTYPE HTML><html><body>docs</body></html>"
        status, record, size = self._run(page)
        self.assertEqual(status, 0)
        self.assertEqual(size, Path(str(len(page))))
        self.assertEqual(record["file"], "html/doc-1.html")
        self.assertEqual(record["bytes"], len(page))
        self.assertRegex(record["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(
            record["copy"],
            {
                "url": self.URL,
                "host": "docs.python.org",
                "found_by": "documentation_page",
                "format": "html",
            },
        )

    def test_non_html_response_is_refused(self) -> None:
        """A PDF or any other body is not archived as a documentation page."""
        status, record, size = self._run(b"%PDF-1.7 body")
        self.assertEqual(status, 1)
        self.assertIsNone(size)
        self.assertNotIn("sha256", record)

    def test_documentation_hosts_are_the_ten_named(self) -> None:
        """Keep the host list exact."""
        self.assertEqual(len(TOOL.DOCUMENTATION_HOSTS), 10)  # type: ignore[attr-defined]


class ManifestTests(unittest.TestCase):
    """The committed manifest matches the bibliography and holds valid records."""

    def setUp(self) -> None:
        """Skip when no manifest was generated yet."""
        path = ROOT / "literature" / "manifest.json"
        if not path.exists():
            self.skipTest("literature/manifest.json is not generated")
        self.manifest = json.loads(path.read_text(encoding="utf-8"))

    def test_manifest_lists_exactly_the_bibliography_keys(self) -> None:
        """Run ``python tools/literature.py refresh`` on failure."""
        keys = set(TOOL.read_bibliography())  # type: ignore[attr-defined]
        self.assertEqual(set(self.manifest["references"]), keys)

    def test_manifest_repeats_what_the_bibliography_says(self) -> None:
        """An edited entry needs ``refresh``, or its check is stale."""
        entries = TOOL.read_bibliography()  # type: ignore[attr-defined]
        stale = [
            (key, field)
            for key, entry in entries.items()
            for field in ("title", "authors", "year", "kind", "identifiers")
            if self.manifest["references"][key][field] != entry[field]
        ]
        self.assertEqual(stale, [])

    def test_no_doi_belongs_to_two_entries(self) -> None:
        """A related work named in a note must not lend its DOI to the entry."""
        owners: dict[str, list[str]] = {}
        for key, record in self.manifest["references"].items():
            if "doi" in record["identifiers"]:
                doi = record["identifiers"]["doi"].casefold()
                owners.setdefault(doi, []).append(key)
        self.assertEqual([keys for keys in owners.values() if len(keys) > 1], [])

    def test_archive_records_are_well_formed(self) -> None:
        """Every archived file has a plain name, a size and a SHA-256 digest."""
        statuses = {"unchecked", "confirmed", "conflict", "unresolved", "unavailable"}
        for key, record in self.manifest["references"].items():
            with self.subTest(key=key):
                self.assertIn(record["bibliographic_check"]["status"], statuses)
                if "sha256" in record:
                    self.assertRegex(
                        record["file"], r"^(pdf/[a-z0-9-]+\.pdf|html/[a-z0-9-]+\.html)$"
                    )
                    self.assertRegex(record["sha256"], r"^[0-9a-f]{64}$")
                    self.assertGreater(record["bytes"], 0)
                    if "copy" in record:
                        self.assertTrue(record["copy"]["url"].startswith("https://"))
                    else:  # a closed work a person saved: no open copy to name
                        self.assertEqual(record.get("retrieved_by"), "hand")
                if "suggested_doi" in record:
                    self.assertNotIn("doi", record["identifiers"])
                    self.assertTrue(re.match(r"^10\.\d{4,9}/", record["suggested_doi"]))


if __name__ == "__main__":
    unittest.main()
