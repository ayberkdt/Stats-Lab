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

    def test_reviewed_mismatch_is_accepted_only_verbatim(self) -> None:
        """A listed mismatch is accepted; any other text stays a conflict."""
        entry = dict(self.ENTRY, key="REF-X", text="")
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


class ManifestTests(unittest.TestCase):
    """The committed manifest matches the bibliography and holds valid records."""

    def setUp(self) -> None:
        """Skip when no manifest was generated yet."""
        path = ROOT / "literature" / "manifest.json"
        if not path.exists():
            self.skipTest("literature/manifest.json is not generated")
        self.manifest = json.loads(path.read_text(encoding="utf-8"))

    def test_manifest_lists_exactly_the_bibliography_keys(self) -> None:
        """Run ``python tools/literature.py resolve --only KEY`` on failure."""
        keys = set(TOOL.read_bibliography())  # type: ignore[attr-defined]
        self.assertEqual(set(self.manifest["references"]), keys)

    def test_archive_records_are_well_formed(self) -> None:
        """Every archived file has a plain name, a size and a SHA-256 digest."""
        statuses = {"unchecked", "confirmed", "conflict", "unresolved", "unavailable"}
        for key, record in self.manifest["references"].items():
            with self.subTest(key=key):
                self.assertIn(record["bibliographic_check"]["status"], statuses)
                if "sha256" in record:
                    self.assertRegex(record["file"], r"^pdf/[a-z0-9-]+\.pdf$")
                    self.assertRegex(record["sha256"], r"^[0-9a-f]{64}$")
                    self.assertGreater(record["bytes"], 0)
                    self.assertTrue(record["copy"]["url"].startswith("https://"))
                if "suggested_doi" in record:
                    self.assertNotIn("doi", record["identifiers"])
                    self.assertTrue(re.match(r"^10\.\d{4,9}/", record["suggested_doi"]))


if __name__ == "__main__":
    unittest.main()
