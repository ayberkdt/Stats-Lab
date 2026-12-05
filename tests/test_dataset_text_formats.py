"""Tests for tab-separated and JSON Lines files under a dataset manifest.

The code adds no formula. The tests check that the same table written as
comma-, tab-separated and JSON Lines text gives the same table and table
digests, that the raw-file hashes and derived-cache keys differ where they
must, that the declared format is enforced, that every refusal names its
line, that the comma route is bit-identical to the commit before the change
(stored literals) and that the campaign route accepts the new formats
through the manifest and replays them. Files are synthetic and written to a
temporary directory; nothing is fetched. Expected values are written out in
this file or recomputed here with ``hashlib``.

References:
    [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005], [EQ-MEAS-QC-008].

"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any

import test_campaign_manifest_ingest as campaign_tests

from uncertis.core.evidence_records import canonical_json
from uncertis.measurement import (
    PARSER_CSV,
    PARSER_JSONL,
    PARSER_TSV,
    ColumnSpec,
    CsvFormat,
    DatasetFormatError,
    DatasetManifest,
    JsonlFormat,
    ManifestVerificationError,
    RawFile,
    ResourceLimitError,
    ResourceLimits,
    SchemaDriftError,
    SourceInfo,
    TransformationStep,
    assign_rows,
    declared_text_format,
    derived_cache_key,
    format_kind,
    indication_csv_text,
    jsonl_cell_rows,
    load_json_limited,
    load_jsonl_limited,
    plan_unit_split,
    read_dataset_csv,
    read_dataset_jsonl,
    read_dataset_table,
    text_format_from_dict,
)
from uncertis.workflow import (
    CampaignIntegrityError,
    CampaignState,
    ExperimentCampaign,
    campaign_data_report,
)

COLUMNS = (
    ColumnSpec("id", "text"),
    ColumnSpec("day", "text"),
    ColumnSpec("temp", "float", "K", ("", "NA")),
    ColumnSpec("count", "int", "1", ("",)),
)
STRICT = (
    ColumnSpec("id", "text"),
    ColumnSpec("temp", "float", "K", ("",), "refuse"),
)
STRICT_ID = (ColumnSpec("id", "text", "", ("",), "refuse"), *COLUMNS[1:])
HEAD = "id,day,temp,count\n"
# (id, day, temp, count); None is a missing cell. 252.0 is written as the
# integer literal 252 in the JSON Lines file.
ROWS = (
    ("r1", "d1", "250.5", "1"),
    ("r2", "d1", None, "2"),
    ("r3", "d2", "251.25", None),
    ("r4", "d2", "252", "4"),
)
EXPECTED_VALUES = (
    ("r1", "d1", 250.5, 1),
    ("r2", "d1", None, 2),
    ("r3", "d2", 251.25, None),
    ("r4", "d2", 252.0, 4),
)
EXPECTED_STATES = (
    ("ok", "ok", "ok", "ok"),
    ("ok", "ok", "missing", "ok"),
    ("ok", "ok", "ok", "missing"),
    ("ok", "ok", "ok", "ok"),
)

# Values produced by the modules of commit 88d0ac61 (before this change) for
# ``BASE_TEXT`` read as comma text; they hold only text, integers and
# floats that print exactly, so they do not depend on the C library.
BASE_TEXT = (
    "id,day,temp,count\nr1,d1,250.5,1\nr2,d1,NA,2\nr3,d2,251.25,\nr4,d2,  252 ,4\n"
)
BASE_CONTENT_DIGEST = (
    "sha256:4741a7e9b147ff4003b11265047567d76e42fcba3463bee0e7b213c163eaaed9"
)
BASE_ORDER_FREE_DIGEST = (
    "sha256:46e4b2b39cceda311c827a57e93b41c5b106a99c07e515f348dcdec4dee7fe89"
)
# The four values below that hold the parser name were recomputed when its
# text took the current package name (ADR-0464).
BASE_MANIFEST_DIGEST = (
    "sha256:4e1c73861709c0cc633fa22d41b2eb77aecdb483542ff9c3523bad78e01ed7da"
)
BASE_CACHE_KEY = (
    "sha256:1eda3045d17d2ed0073acb5b333bcb2ad0fa4ad9e625710484a94a21b04c8e08"
)
# SHA-256 of the canonical JSON of the ``dataset`` record and of the whole
# ``ingest`` payload of the comma route for the fixture of
# ``test_campaign_manifest_ingest`` at the same commit.
BASE_DATASET_RECORD_SHA256 = (
    "96af624b9eb58a95c099b93f8ac7891ea442c1f0f9df84eadb28f062d0fca4a5"
)
BASE_INGEST_PAYLOAD_SHA256 = (
    "3bc76015820a6d2956a705c7155d93c7068550333fe030a72b4b7950e7669e68"
)


def csv_file(rows: tuple[tuple[Any, ...], ...] = ROWS, sep: str = ",") -> str:
    """Return the fixture as delimited text with Unix newlines.

    Args:
        rows: Rows of cell texts; ``None`` is an empty cell.
        sep: Delimiter.

    Returns:
        The text with a header line.

    References:
        [EQ-MEAS-QC-008]. No equation is evaluated.

    """
    lines = [sep.join(c.name for c in COLUMNS)]
    lines += [sep.join("" if c is None else c for c in row) for row in rows]
    return "\n".join(lines) + "\n"


def jsonl_file(rows: tuple[tuple[Any, ...], ...] = ROWS) -> str:
    """Return the fixture as JSON Lines with Unix newlines.

    The number literals are written as the cell texts say, so the file holds
    ``250.5`` and ``252`` exactly as the comma file does.

    Args:
        rows: Rows of cell texts; ``None`` becomes ``null``.

    Returns:
        The text.

    References:
        [EQ-MEAS-QC-008]. No equation is evaluated.

    """
    out = []
    for i, d, t, n in rows:
        out.append(
            f'{{"id":{json.dumps(i)},"day":{json.dumps(d)},'
            f'"temp":{"null" if t is None else t},"count":{n or "null"}}}'
        )
    return "\n".join(out) + "\n"


class Base(unittest.TestCase):
    """A temporary data directory and manifest builder."""

    def setUp(self) -> None:
        """Create a temporary directory."""
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def manifest(
        self,
        text: str | bytes,
        name: str = "raw.csv",
        parser: str = PARSER_CSV,
        columns: tuple[ColumnSpec, ...] = COLUMNS,
        **kw: Any,
    ) -> DatasetManifest:
        """Write a file and return a manifest whose hash is made with hashlib.

        Args:
            text: File content.
            name: File name.
            parser: Parser name that declares the format.
            columns: Declared columns.
            **kw: Further manifest fields.

        References:
            [EQ-MEAS-OBS-005]. No equation is evaluated.

        """
        data = text if isinstance(text, bytes) else text.encode("utf-8")
        (self.root / name).write_bytes(data)
        args: dict[str, Any] = {
            "dataset_id": "synthetic-text",
            "label": "simulated",
            "source": SourceInfo(),
            "license_note": "synthetic test data, no restriction",
            "files": (RawFile(name, len(data), hashlib.sha256(data).hexdigest()),),
            "parser": parser,
            "parser_version": "1",
            "data_schema_version": "1",
            "columns": columns,
        }
        args.update(kw)
        return DatasetManifest(**args)

    def jsonl(self, text: str | bytes, **kw: Any) -> DatasetManifest:
        """Return a manifest that declares JSON Lines for ``text``.

        References:
            [EQ-MEAS-OBS-005]. No equation is evaluated.

        """
        return self.manifest(text, "raw.jsonl", PARSER_JSONL, **kw)

    def tsv(self, text: str | bytes, **kw: Any) -> DatasetManifest:
        """Return a manifest that declares tab-separated text for ``text``.

        References:
            [EQ-MEAS-OBS-005]. No equation is evaluated.

        """
        return self.manifest(text, "raw.tsv", PARSER_TSV, **kw)


class SameTableTests(Base):
    """The same table in three formats."""

    def tables(self) -> dict[str, Any]:
        """Read the fixture as comma, tab-separated and JSON Lines text."""
        sources = {
            "csv": (csv_file(), self.manifest(csv_file())),
            "tsv": (csv_file(sep="\t"), self.tsv(csv_file(sep="\t"))),
            "jsonl": (jsonl_file(), self.jsonl(jsonl_file())),
        }
        return {
            kind: (
                text,
                manifest,
                read_dataset_table(manifest, self.root, format=default_format(kind)),
            )
            for kind, (text, manifest) in sources.items()
        }

    def test_values_states_and_ids_are_the_written_table(self) -> None:
        """Every format gives the rows that are written out above."""
        for kind, (_, _, table) in self.tables().items():
            with self.subTest(kind=kind):
                self.assertEqual(
                    [r.values for r in table.rows], [tuple(v) for v in EXPECTED_VALUES]
                )
                self.assertEqual([r.states for r in table.rows], list(EXPECTED_STATES))
                self.assertEqual(
                    [r.row_id for r in table.rows], ["r1", "r2", "r3", "r4"]
                )
                self.assertEqual(table.columns, COLUMNS)
                self.assertEqual((table.invalid, table.rejected_rows), ((), 0))

    def test_table_digests_equal_and_file_hashes_differ(self) -> None:
        """Same rows, same digests; the raw files differ, so do their hashes."""
        tables = self.tables()
        digests = {k: t.content_digest() for k, (_, _, t) in tables.items()}
        free = {k: t.order_free_digest() for k, (_, _, t) in tables.items()}
        self.assertEqual(len(set(digests.values())), 1)
        self.assertEqual(len(set(free.values())), 1)
        hashes = {k: t.file_sha256 for k, (_, _, t) in tables.items()}
        self.assertEqual(len(set(hashes.values())), 3)
        for text, _, table in tables.values():
            self.assertEqual(
                table.file_sha256, hashlib.sha256(text.encode()).hexdigest()
            )

    def test_derived_cache_keys_differ_across_formats(self) -> None:
        """The key holds the raw hashes and the parse format, so it differs."""
        keys = {}
        for kind, (_, manifest, _) in self.tables().items():
            fmt = default_format(kind)
            keys[kind] = derived_cache_key(
                manifest, {"stage": 1}, parse_format=fmt.as_dict()
            )
        self.assertEqual(len(set(keys.values())), 3)

    def test_derived_cache_key_follows_the_contract_for_jsonl(self) -> None:
        """The key is stable for the same bytes and moves with every input."""
        manifest = self.jsonl(jsonl_file())
        fmt = JsonlFormat(id_column="id").as_dict()
        key = derived_cache_key(manifest, {"a": 1}, parse_format=fmt)
        self.assertEqual(key, derived_cache_key(manifest, {"a": 1}, parse_format=fmt))
        # The history of transformations and a column description are not
        # part of the key (the contract of ADR-0355).
        noted = manifest.with_transformation(TransformationStep("t1", "none", {}))
        self.assertNotEqual(manifest.digest(), noted.digest())
        self.assertEqual(key, derived_cache_key(noted, {"a": 1}, parse_format=fmt))
        # A changed configuration, a changed text format and a changed file
        # do change it.
        self.assertNotEqual(
            key, derived_cache_key(manifest, {"a": 2}, parse_format=fmt)
        )
        other = JsonlFormat(id_column="id", units_line=True).as_dict()
        self.assertNotEqual(
            key, derived_cache_key(manifest, {"a": 1}, parse_format=other)
        )
        self.assertNotEqual(key, derived_cache_key(manifest, {"a": 1}))
        # With ``root`` the hash is recomputed from the file on disk.
        self.assertEqual(
            key,
            derived_cache_key(manifest, {"a": 1}, root=self.root, parse_format=fmt),
        )
        changed = self.jsonl(jsonl_file().replace("250.5", "250.6"))
        self.assertNotEqual(key, derived_cache_key(changed, {"a": 1}, parse_format=fmt))
        self.assertNotEqual(
            key,
            derived_cache_key(manifest, {"a": 1}, root=self.root, parse_format=fmt),
        )

    def test_order_free_digest_ignores_line_order(self) -> None:
        """Reordered JSON Lines give the same order-free digest only."""
        a = read_dataset_jsonl(
            self.jsonl(jsonl_file()), self.root, format=JsonlFormat(id_column="id")
        )
        b = read_dataset_jsonl(
            self.jsonl(jsonl_file(ROWS[::-1])),
            self.root,
            format=JsonlFormat(id_column="id"),
        )
        self.assertEqual(a.order_free_digest(), b.order_free_digest())
        self.assertNotEqual(a.content_digest(), b.content_digest())

    def test_batch_and_splits_agree_across_formats(self) -> None:
        """The observation batch and the unit split do not depend on the format."""
        tables = self.tables()
        batches = {
            k: t.to_observation_batch("temp", batch_id="b")
            for k, (_, _, t) in tables.items()
        }
        for batch in batches.values():
            self.assertEqual(batch.values, (250.5, None, 251.25, 252.0))
            self.assertEqual(set(batch.units), {"K"})
        split = plan_unit_split(
            "by-day", ("d1", "d2"), {"a": 0.5, "b": 0.5}, unit_column="day", root_seed=3
        )
        parts = {k: assign_rows(t, split) for k, (_, _, t) in tables.items()}
        self.assertEqual(parts["csv"], parts["tsv"])
        self.assertEqual(parts["csv"], parts["jsonl"])


def default_format(kind: str) -> CsvFormat | JsonlFormat:
    """Return the format of a kind with ``id`` as the row identifier."""
    if kind == "jsonl":
        return JsonlFormat(id_column="id")
    if kind == "tsv":
        return CsvFormat.tsv(id_column="id")
    return CsvFormat(id_column="id")


class CommaRouteTests(Base):
    """The comma route has not moved."""

    def test_stored_literals_of_the_comma_route(self) -> None:
        """Digests and key equal the values the previous commit produced."""
        manifest = self.manifest(BASE_TEXT)
        fmt = CsvFormat(id_column="id", key_columns=("day",))
        table = read_dataset_csv(manifest, self.root, format=fmt, on_invalid="report")
        self.assertEqual(table.content_digest(), BASE_CONTENT_DIGEST)
        self.assertEqual(table.order_free_digest(), BASE_ORDER_FREE_DIGEST)
        self.assertEqual(manifest.digest(), BASE_MANIFEST_DIGEST)
        self.assertEqual(
            derived_cache_key(manifest, {"a": 1}, parse_format=fmt.as_dict()),
            BASE_CACHE_KEY,
        )
        self.assertEqual(
            [(r.record, r.values) for r in table.rows],
            [
                (2, ("r1", "d1", 250.5, 1)),
                (3, ("r2", "d1", None, 2)),
                (4, ("r3", "d2", 251.25, None)),
                (5, ("r4", "d2", 252.0, 4)),
            ],
        )
        self.assertEqual([g.records for g in table.duplicates], [(2, 3), (4, 5)])
        # The new entry point gives the same table for a comma manifest.
        again = read_dataset_table(manifest, self.root, format=fmt, on_invalid="report")
        self.assertEqual(again, table)

    def test_comma_format_dictionary_is_unchanged(self) -> None:
        """``CsvFormat.as_dict`` has the five keys it had, in the same order."""
        self.assertEqual(
            list(CsvFormat().as_dict()),
            ["delimiter", "decimal", "units_row", "id_column", "key_columns"],
        )

    def test_an_undeclared_parser_still_reads_comma_text(self) -> None:
        """A manifest with any other parser name is read as before."""
        manifest = self.manifest(csv_file(), parser="my.reader")
        self.assertIsNone(declared_text_format(manifest))
        table = read_dataset_table(manifest, self.root)
        self.assertEqual(
            [r.values for r in table.rows], [tuple(v) for v in EXPECTED_VALUES]
        )

    def refusal(self, text: str, columns: Any = COLUMNS, **kw: Any) -> Any:
        """Read comma text and return the exception class name and message."""
        manifest = self.manifest(text, columns=columns)
        try:
            read_dataset_csv(manifest, self.root, **kw)
        except ValueError as error:
            return type(error).__name__, str(error)
        return None

    def test_refusal_messages_and_their_order(self) -> None:
        """Class and message of each refusal, as the previous commit gave them."""
        ident = CsvFormat(id_column="id")
        cases = [
            (
                HEAD + "r1,d1,1,1\nr2,d1,1\n",
                {},
                ("ValueError", "record 3: 3 cells, expected 4"),
            ),
            (
                HEAD + "r1,d1,x,1\nr2,d1\n",
                {},
                ("ValueError", "record 2, column 'temp': not a decimal number"),
            ),
            (
                HEAD + "r1,d1\nr2,d1,x,1\n",
                {},
                ("ValueError", "record 2: 2 cells, expected 4"),
            ),
            (
                HEAD + ",d1,1,1\n",
                {"format": ident},
                ("ValueError", "record 2: the row identifier is missing"),
            ),
            (
                HEAD + ",d1,,1\n",
                {"format": ident, "columns": STRICT_ID},
                (
                    "ValueError",
                    "record 2, column 'id': a missing value is not allowed "
                    "in this column",
                ),
            ),
            (
                BASE_TEXT,
                {"format": CsvFormat(id_column="zz"), "on_invalid": "q"},
                ("ValueError", "on_invalid must be one of ('refuse', 'report')"),
            ),
            (
                BASE_TEXT,
                {"format": CsvFormat(id_column="yy")},
                ("ValueError", "unknown column 'yy' in the format"),
            ),
            (
                HEAD,
                {"format": CsvFormat(units_row=True)},
                ("ValueError", "the file has no units row"),
            ),
            (
                HEAD.replace("temp", "tmp"),
                {},
                (
                    "SchemaDriftError",
                    "columns differ: missing ['temp'], unexpected ['tmp']",
                ),
            ),
            (
                HEAD + "r1,d1,1,1\nr2,d1,1,1\n",
                {
                    "format": CsvFormat(id_column="id", key_columns=("day",)),
                    "on_duplicate": "refuse",
                },
                ("ValueError", "repeated ['day'] ['d1'] at records [2, 3]"),
            ),
        ]
        for text, kw, expected in cases:
            with self.subTest(expected=expected[1]):
                columns = kw.pop("columns", COLUMNS)
                self.assertEqual(self.refusal(text, columns, **kw), expected)

    def test_comma_reader_does_not_read_what_the_manifest_declares_otherwise(
        self,
    ) -> None:
        """A manifest that declares JSON Lines, or tabs, is not a comma file."""
        lines = self.jsonl_manifest()
        with self.assertRaises(DatasetFormatError):
            read_dataset_csv(lines, self.root)
        tab = self.tsv(csv_file(sep="\t"))
        with self.assertRaises(DatasetFormatError):
            read_dataset_csv(tab, self.root)
        self.assertEqual(
            len(read_dataset_csv(tab, self.root, format=CsvFormat.tsv()).rows), 4
        )

    def jsonl_manifest(self) -> DatasetManifest:
        """Return a manifest that declares JSON Lines for the fixture."""
        return self.jsonl(jsonl_file())

    def test_jsonl_reader_needs_the_declaration(self) -> None:
        """The JSON Lines reader refuses a manifest that declares another parser."""
        for parser in (PARSER_CSV, PARSER_TSV, "my.reader"):
            with self.subTest(parser=parser):
                manifest = self.manifest(jsonl_file(), "raw.jsonl", parser)
                with self.assertRaisesRegex(DatasetFormatError, "does not declare"):
                    read_dataset_jsonl(manifest, self.root)


class TsvTests(Base):
    """Tab-separated text is the comma reader with a tab."""

    def test_same_table_as_the_comma_reader_with_a_tab(self) -> None:
        """The table equals ``read_dataset_csv`` with a tab delimiter."""
        manifest = self.tsv(csv_file(sep="\t"))
        via_table = read_dataset_table(manifest, self.root)
        via_csv = read_dataset_csv(
            manifest, self.root, format=CsvFormat(delimiter="\t")
        )
        self.assertEqual(via_table, via_csv)
        self.assertEqual(CsvFormat.tsv(), CsvFormat(delimiter="\t"))
        self.assertEqual(format_kind(CsvFormat.tsv()), "tsv")
        self.assertEqual(format_kind(CsvFormat(delimiter=";")), "csv")

    def test_commas_inside_cells_are_data(self) -> None:
        """A comma is an ordinary character in a tab-separated text cell."""
        columns = (ColumnSpec("id", "text"), ColumnSpec("note", "text"))
        manifest = self.tsv("id\tnote\na\tx, y, z\n", columns=columns)
        table = read_dataset_table(manifest, self.root)
        self.assertEqual(table.rows[0].values, ("a", "x, y, z"))

    def test_quoted_cell_may_hold_a_tab(self) -> None:
        """The quoting rule of the csv module applies, as stated."""
        columns = (ColumnSpec("id", "text"), ColumnSpec("note", "text"))
        manifest = self.tsv('id\tnote\na\t"x\ty"\n', columns=columns)
        table = read_dataset_table(manifest, self.root)
        self.assertEqual(table.rows[0].values, ("a", "x\ty"))

    def test_units_row_header_bom_and_newlines(self) -> None:
        """A units row, a BOM and Windows newlines behave as for commas."""
        text = "id\tday\ttemp\tcount\n\t\tK\t1\nr1\td1\t250.5\t1\n"
        plain = read_dataset_table(
            self.tsv(text), self.root, format=CsvFormat.tsv(units_row=True)
        )
        data = ("\ufeff" + text.replace("\n", "\r\n")).encode("utf-8")
        bom = read_dataset_table(
            self.tsv(data), self.root, format=CsvFormat.tsv(units_row=True)
        )
        self.assertEqual(bom.content_digest(), plain.content_digest())
        self.assertEqual(plain.rows[0].record, 3)
        bad = "id\tday\ttemp\tcount\n\t\tmK\t1\nr1\td1\t250.5\t1\n"
        with self.assertRaises(SchemaDriftError):
            read_dataset_table(
                self.tsv(bad), self.root, format=CsvFormat.tsv(units_row=True)
            )

    def test_wrong_cell_count_and_header_are_refused_with_the_record(self) -> None:
        """A short row is named by record number; a drifted header is refused."""
        short = "id\tday\ttemp\tcount\nr1\td1\t250.5\n"
        with self.assertRaisesRegex(ValueError, "record 2: 3 cells, expected 4"):
            read_dataset_table(self.tsv(short), self.root)
        report = read_dataset_table(self.tsv(short), self.root, on_invalid="report")
        self.assertEqual((report.rejected_rows, report.rows), (1, ()))
        self.assertEqual(report.invalid[0].column, "<row>")
        drift = "id\tday\ttemperature\tcount\nr1\td1\t250.5\t1\n"
        with self.assertRaises(SchemaDriftError):
            read_dataset_table(self.tsv(drift), self.root)

    def test_a_comma_file_read_as_tabs_is_one_column(self) -> None:
        """Comma text with a tab manifest fails the header check, not silently."""
        manifest = self.tsv(csv_file())
        with self.assertRaises(SchemaDriftError):
            read_dataset_table(manifest, self.root)

    def test_tsv_refuses_one_text_for_key_columns(self) -> None:
        """A text is not a tuple of names (as for ``JsonlFormat``)."""
        with self.assertRaises(ValueError):
            CsvFormat.tsv(key_columns="day")  # type: ignore[arg-type]
        self.assertEqual(CsvFormat.tsv(key_columns=("day",)).key_columns, ("day",))


class JsonlTests(Base):
    """What the JSON Lines reader accepts and refuses."""

    def read(self, text: str | bytes, **kw: Any) -> Any:
        """Read ``text`` as JSON Lines under the fixture columns."""
        columns = kw.pop("columns", COLUMNS)
        fmt = kw.pop("format", None)
        manifest = self.jsonl(text, columns=columns)
        return read_dataset_jsonl(manifest, self.root, format=fmt, **kw)

    def line(self, **cells: str) -> str:
        """Return one object line from raw JSON texts per key."""
        return "{" + ",".join(f'"{k}":{v}' for k, v in cells.items()) + "}"

    def good(self, **over: str) -> str:
        """Return a valid line of the fixture with some cells replaced."""
        cells = {"id": '"r1"', "day": '"d1"', "temp": "250.5", "count": "1"}
        cells.update(over)
        return self.line(**cells)

    def test_records_are_physical_line_numbers(self) -> None:
        """Blank lines are skipped and still counted in the numbering."""
        text = "\n" + self.good() + "\n\n   \n" + self.good(id='"r2"') + "\n"
        table = self.read(text)
        self.assertEqual([r.record for r in table.rows], [2, 5])
        self.assertEqual([r.row_id for r in table.rows], ["row-1", "row-2"])

    def test_bom_and_windows_newlines(self) -> None:
        """A BOM is removed after the hash check, as for comma text."""
        plain = self.read(jsonl_file())
        data = ("\ufeff" + jsonl_file().replace("\n", "\r\n")).encode("utf-8")
        bom = self.read(data)
        self.assertEqual(bom.content_digest(), plain.content_digest())
        self.assertNotEqual(bom.file_sha256, plain.file_sha256)

    def test_separator_characters_inside_a_string_do_not_split_a_line(self) -> None:
        """U+2028 and U+0085 are legal in a JSON string: one line."""
        weird = "a b\x85c"
        text = self.good(id=json.dumps(weird, ensure_ascii=False)) + "\n"
        table = self.read(text)
        self.assertEqual(table.rows[0].values[0], weird)
        self.assertEqual(len(table.rows), 1)

    def test_numbers_are_read_from_their_text(self) -> None:
        """Exponent forms, signs and integer literals in a float column."""
        cases = {"1e2": 100.0, "-0.5E+1": -5.0, "252": 252.0, "0.1": 0.1, "-0": -0.0}
        for literal, expected in cases.items():
            with self.subTest(literal=literal):
                table = self.read(self.good(temp=literal) + "\n")
                self.assertEqual(table.rows[0].values[2], expected)
                self.assertEqual(table.rows[0].states[2], "ok")

    def test_float_column_accepts_the_literals_the_csv_route_accepts(self) -> None:
        """A JSON number and a CSV cell with the same text give the same float."""
        for literal in ("250.5", "1e-3", "123456789.125", "0.30000000000000004"):
            with self.subTest(literal=literal):
                columns = (ColumnSpec("x", "float", "K"),)
                j = self.read('{"x":' + literal + "}\n", columns=columns)
                c = read_dataset_csv(
                    self.manifest("x\n" + literal + "\n", columns=columns),
                    self.root,
                )
                self.assertEqual(j.rows[0].values, c.rows[0].values)

    def test_missing_is_null_or_a_declared_token(self) -> None:
        """``null`` and a declared token are missing; zero is not."""
        table = self.read(
            "\n".join(
                [
                    self.good(temp="null"),
                    self.good(temp='"NA"'),
                    self.good(temp='""'),
                    self.good(temp="0", count="0"),
                ]
            )
        )
        self.assertEqual(
            [r.states[2] for r in table.rows], ["missing", "missing", "missing", "ok"]
        )
        self.assertEqual(table.rows[3].values[2:], (0.0, 0))

    def test_null_in_a_column_that_refuses_missing_is_invalid(self) -> None:
        """The missing-value policy of the column applies to null."""
        text = '{"id":"a","temp":null}\n'
        with self.assertRaisesRegex(ValueError, "line 1, column 'temp': a missing"):
            self.read(text, columns=STRICT)
        table = self.read(text, columns=STRICT, on_invalid="report")
        self.assertEqual(table.rows[0].states, ("ok", "invalid"))

    def test_type_mismatches_are_refused_with_line_and_column(self) -> None:
        """A JSON type that differs from the declared type is an invalid cell."""
        cases = [
            (self.good(temp='"250.5"'), "temp", "a JSON string where float"),
            (self.good(temp="true"), "temp", "a JSON boolean where float"),
            (self.good(temp="[1]"), "temp", "a JSON array where float"),
            (self.good(temp='{"a":1}'), "temp", "a JSON object where float"),
            (self.good(id="7"), "id", "a JSON number where text"),
            (self.good(id="false"), "id", "a JSON boolean where text"),
            (self.good(count="1.0"), "count", "point or exponent for int"),
            (self.good(count="1e2"), "count", "point or exponent for int"),
            (self.good(count='"1"'), "count", "a JSON string where int"),
            (self.good(temp="1e999"), "temp", "number out of range"),
            (self.good(temp="1e-999"), "temp", "underflows to zero"),
            (self.good(count="1" * 5000), "count", "too many digits"),
            (self.good(id='"\\ud800"'), "id", "unpaired surrogate"),
        ]
        for text, column, reason in cases:
            with self.subTest(column=column, reason=reason):
                with self.assertRaises(ValueError) as caught:
                    self.read("\n" + self.good() + "\n" + text + "\n")
                message = str(caught.exception)
                self.assertIn(f"line 3, column {column!r}", message)
                self.assertIn(reason, message)

    def test_invalid_cells_are_reported_with_their_text(self) -> None:
        """Under ``report`` the row stays, the cell is ``None`` and listed."""
        table = self.read(
            self.good(temp='"hot"') + "\n" + self.good(temp="[1,2]") + "\n",
            on_invalid="report",
        )
        self.assertEqual([r.values[2] for r in table.rows], [None, None])
        self.assertEqual([r.states[2] for r in table.rows], ["invalid", "invalid"])
        self.assertEqual(
            [(c.record, c.column, c.text) for c in table.invalid],
            [(1, "temp", "hot"), (2, "temp", "[1,2]")],
        )

    def test_non_finite_constants_are_refused_as_malformed_lines(self) -> None:
        """NaN and infinities are not JSON; the line is named."""
        for constant in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(constant=constant):
                text = self.good() + "\n" + self.good(temp=constant) + "\n"
                with self.assertRaisesRegex(ValueError, "line 2: .*non-finite"):
                    self.read(text)
                with self.assertRaisesRegex(ValueError, "line 2: "):
                    self.read(text, on_invalid="report")

    def test_malformed_lines_are_refused_by_line_number_under_any_policy(self) -> None:
        """Not JSON, not an object and truncated lines are never skipped."""
        for bad in ("{", "[1,2]", "42", '"text"', "null", '{"id": }', "{}}"):
            with self.subTest(line=bad):
                text = self.good() + "\n\n" + bad + "\n"
                for policy in ("refuse", "report"):
                    with self.assertRaisesRegex(ValueError, "line 3: "):
                        self.read(text, on_invalid=policy)

    def test_duplicate_keys_in_an_object_are_refused(self) -> None:
        """A repeated key is refused with its line, not resolved silently."""
        text = self.good() + "\n" + '{"id":"a","id":"b","day":"d","temp":1,"count":1}\n'
        with self.assertRaisesRegex(ValueError, "line 2: repeated JSON key 'id'"):
            self.read(text)

    def test_absent_keys_are_a_malformed_row(self) -> None:
        """A declared key that is absent is refused, or the row is dropped."""
        text = self.good() + "\n" + '{"id":"r2","day":"d1"}\n' + self.good() + "\n"
        with self.assertRaisesRegex(
            ValueError, r"line 2: keys differ: missing \['temp'"
        ):
            self.read(text)
        table = self.read(text, on_invalid="report")
        self.assertEqual((len(table.rows), table.rejected_rows), (2, 1))
        (cell,) = table.invalid
        self.assertEqual((cell.record, cell.column), (2, "<row>"))
        self.assertEqual([r.row_id for r in table.rows], ["row-1", "row-3"])

    def test_undeclared_keys_are_refused_or_recorded(self) -> None:
        """An extra key is refused, or listed with its line while the row stays."""
        extra = self.good()[:-1] + ',"colour":"red"}\n'
        with self.assertRaisesRegex(ValueError, "line 1, column 'colour': a key"):
            self.read(extra)
        table = self.read(extra, on_invalid="report")
        self.assertEqual(len(table.rows), 1)
        self.assertEqual(table.rows[0].states, ("ok", "ok", "ok", "ok"))
        (cell,) = table.invalid
        self.assertEqual((cell.record, cell.column, cell.text), (1, "colour", "red"))
        self.assertEqual(table.rejected_rows, 0)

    def test_key_order_is_free(self) -> None:
        """Keys may come in any order; columns follow the manifest."""
        line = '{"count":1,"temp":250.5,"day":"d1","id":"r1"}\n'
        table = self.read(line)
        self.assertEqual(table.rows[0].values, ("r1", "d1", 250.5, 1))

    def test_units_line(self) -> None:
        """The units line is compared with the manifest like a units row."""
        units = '{"id":"","day":"","temp":"K","count":"1"}\n'
        table = self.read(
            units + self.good() + "\n", format=JsonlFormat(units_line=True)
        )
        self.assertEqual((len(table.rows), table.rows[0].record), (1, 2))
        empty = self.read(units, format=JsonlFormat(units_line=True))
        self.assertEqual(empty.rows, ())
        wrong = units.replace('"K"', '"mK"')
        with self.assertRaisesRegex(SchemaDriftError, "units differ"):
            self.read(wrong + self.good(), format=JsonlFormat(units_line=True))
        short = '{"id":"","day":"","temp":"K"}\n'
        with self.assertRaisesRegex(SchemaDriftError, "columns differ"):
            self.read(short + self.good(), format=JsonlFormat(units_line=True))
        numeric = '{"id":"","day":"","temp":"K","count":1}\n'
        with self.assertRaisesRegex(ValueError, "line 1: every unit"):
            self.read(numeric + self.good(), format=JsonlFormat(units_line=True))
        # Without a declared units line the first line is data.
        with self.assertRaises(ValueError):
            self.read(units + self.good())

    def test_empty_file_is_refused(self) -> None:
        """A file with no non-blank line has no evidence of a schema."""
        with self.assertRaisesRegex(ValueError, "the file is empty"):
            self.read("\n  \n")

    def test_identifier_and_key_columns(self) -> None:
        """Row identifiers, repeated identifiers and repeated keys."""
        text = (
            self.good()
            + "\n"
            + self.good(day='"d2"')
            + "\n"
            + self.good(id='"r2"')
            + "\n"
        )
        table = self.read(
            text, format=JsonlFormat(id_column="id", key_columns=("day",))
        )
        self.assertEqual([r.row_id for r in table.rows], ["r1", "r1", "r2"])
        columns = [(g.columns, g.key, g.records) for g in table.duplicates]
        self.assertEqual(
            columns,
            [(("id",), ("r1",), (1, 2)), (("day",), ("d1",), (1, 3))],
        )
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.read(text, format=JsonlFormat(id_column="id"), on_duplicate="refuse")
        with self.assertRaisesRegex(ValueError, "unknown column"):
            self.read(text, format=JsonlFormat(id_column="nope"))
        with self.assertRaises(ValueError):
            JsonlFormat(units_line="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            JsonlFormat(key_columns="day")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.read(text, on_invalid="skip")

    def test_changed_file_is_refused(self) -> None:
        """The hash is checked on the bytes that are parsed."""
        manifest = self.jsonl(jsonl_file())
        altered = bytearray(jsonl_file().encode())
        altered[10] ^= 0x01
        (self.root / "raw.jsonl").write_bytes(bytes(altered))
        with self.assertRaises(ManifestVerificationError):
            read_dataset_jsonl(manifest, self.root)

    def test_resource_limits_name_the_line(self) -> None:
        """Limits on lines, depth and key count apply, with the line number."""
        text = self.good() + "\n" + self.good() + "\n" + self.good() + "\n"
        with self.assertRaises(ResourceLimitError):
            self.read(text, limits=ResourceLimits(max_rows=2))
        deep = self.good() + "\n" + '{"id":[[[[1]]]]}\n'
        with self.assertRaisesRegex(ResourceLimitError, "line 2: "):
            self.read(deep, limits=ResourceLimits(max_depth=3))
        wide = self.good() + "\n" + self.good()[:-1] + ',"a":1,"b":2}\n'
        with self.assertRaisesRegex(ResourceLimitError, "line 2: "):
            self.read(wide, limits=ResourceLimits(max_columns=5))
        long_text = self.good(id='"%s"' % ("x" * 50)) + "\n"
        with self.assertRaisesRegex(ResourceLimitError, "line 1: "):
            self.read(long_text, limits=ResourceLimits(max_field_length=20))
        with self.assertRaises(ResourceLimitError):
            self.read(text, limits=ResourceLimits(max_bytes=20))

    def test_invalid_utf8_is_refused(self) -> None:
        """Bytes that are not UTF-8 are refused after the hash check."""
        with self.assertRaisesRegex(ValueError, "not valid UTF-8"):
            self.read(b'{"id":"\xff"}\n')

    def test_default_loader_is_unchanged(self) -> None:
        """Without the new flag the JSON loader still returns ints and floats."""
        value = load_json_limited('{"a":1,"b":2.5}', ResourceLimits())
        self.assertEqual(value, {"a": 1, "b": 2.5})
        self.assertIs(type(value["a"]), int)

    def test_every_line_end_that_json_forbids_in_a_string_ends_a_line(self) -> None:
        """LF, CR+LF, CR, VT, FF and U+001C to U+001E separate records."""
        seps = ("\n", "\r\n", "\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e")
        for sep in seps:
            with self.subTest(sep=sep):
                text = self.good() + sep + self.good(id='"r2"') + sep
                table = self.read(text)
                self.assertEqual([r.values[0] for r in table.rows], ["r1", "r2"])
                loaded = load_jsonl_limited(text, ResourceLimits())
                self.assertEqual([d["id"] for d in loaded], ["r1", "r2"])
                with self.assertRaisesRegex(ValueError, "line 2: "):
                    self.read(self.good() + sep + "{")

    def test_cr_only_file_through_the_reader(self) -> None:
        """A file whose lines end in a lone CR reads, with line numbers."""
        text = "\r".join(self.good(id=f'"r{i}"') for i in (1, 2, 3)) + "\r"
        table = self.read(text)
        self.assertEqual(
            [(r.record, r.values[0]) for r in table.rows],
            [(1, "r1"), (2, "r2"), (3, "r3")],
        )

    def test_separators_that_json_allows_in_a_string_stay_in_it(self) -> None:
        """U+0085, U+2028 and U+2029 inside a string do not split a line."""
        for ch in ("\u0085", "\u2028", "\u2029"):
            with self.subTest(code=hex(ord(ch))):
                text = self.good(id=json.dumps("a" + ch + "b", ensure_ascii=False))
                self.assertEqual(
                    self.read(text + "\n").rows[0].values[0], "a" + ch + "b"
                )
                loaded = load_jsonl_limited(text + "\n", ResourceLimits())
                self.assertEqual(loaded[0]["id"], "a" + ch + "b")

    def test_raw_form_feed_inside_a_string_is_invalid_json(self) -> None:
        """A C0 control cannot be unescaped in a string: the line is malformed."""
        with self.assertRaisesRegex(ValueError, "line 1: "):
            self.read(self.good(id='"a\x0cb"') + "\n")

    def test_unpaired_surrogates_are_stored_as_escaped_text(self) -> None:
        """Reported text always encodes to UTF-8."""
        extra = r'{"id":"a","day":"d","temp":1,"count":1,"\udc00":"\ud800"}'
        table = self.read(extra + "\n", on_invalid="report")
        (cell,) = table.invalid
        self.assertEqual((cell.column, cell.text), ('"\\udc00"', '"\\ud800"'))
        bad = r'{"id":"\ud800","day":"d","temp":1,"count":1}'
        table = self.read(bad + "\n", on_invalid="report")
        (cell,) = table.invalid
        self.assertEqual(cell.text, '"\\ud800"')
        for item in table.invalid:
            json.dumps(item.text, ensure_ascii=False).encode("utf-8")
            item.text.encode("utf-8")

    def test_jsonl_loader_splits_on_line_feeds_only(self) -> None:
        """A U+2028 or a U+0085 inside a string does not end a line."""
        text = '{"a":"x y"}\r\n\n{"a":"p\x85q"}\n'
        self.assertEqual(
            load_jsonl_limited(text, ResourceLimits()),
            [{"a": "x y"}, {"a": "p\x85q"}],
        )
        with self.assertRaisesRegex(ValueError, "line 5: "):
            load_jsonl_limited(text + "\n{\n", ResourceLimits())


class DeclaredFormatTests(Base):
    """The manifest declares the format; a read must agree."""

    def test_default_format_follows_the_declared_parser(self) -> None:
        """With no ``format`` the declared parser picks the reader."""
        for parser, text, name in (
            (PARSER_CSV, csv_file(), "raw.csv"),
            (PARSER_TSV, csv_file(sep="\t"), "raw.tsv"),
            (PARSER_JSONL, jsonl_file(), "raw.jsonl"),
        ):
            with self.subTest(parser=parser):
                manifest = self.manifest(text, name, parser)
                table = read_dataset_table(manifest, self.root)
                self.assertEqual(len(table.rows), 4)

    def test_a_format_that_is_not_declared_is_refused(self) -> None:
        """Tab or JSON Lines on a manifest that does not declare it, and back."""
        plain = self.manifest(csv_file())
        tab = self.tsv(csv_file(sep="\t"))
        lines = self.jsonl(jsonl_file())
        cases = [
            (plain, CsvFormat.tsv(), "does not declare tsv"),
            (plain, JsonlFormat(), "does not declare jsonl"),
            (tab, JsonlFormat(), "does not declare jsonl"),
            (tab, CsvFormat(), "declares tsv"),
            (lines, CsvFormat(), "declares jsonl"),
            (lines, CsvFormat.tsv(), "does not declare tsv"),
            (lines, CsvFormat(delimiter=";"), "declares jsonl"),
        ]
        for manifest, fmt, text in cases:
            with self.subTest(parser=manifest.parser, fmt=format_kind(fmt)):
                with self.assertRaisesRegex(DatasetFormatError, text):
                    read_dataset_table(manifest, self.root, format=fmt)
        # A manifest with an unknown parser does not declare tab or JSON Lines.
        other = self.manifest(csv_file(sep="\t"), parser="my.reader")
        with self.assertRaises(DatasetFormatError):
            read_dataset_table(other, self.root, format=CsvFormat.tsv())
        with self.assertRaises(TypeError):
            read_dataset_table(plain, self.root, format="csv")  # type: ignore[arg-type]

    def test_indication_text_is_comma_text_for_every_delimited_format(self) -> None:
        """A semicolon file with CR+LF, a BOM and a units row becomes plain text."""
        data = (
            "\ufeffid;day;temp;count\r\n;;K;1\r\nr1;d1;250.5;1\r\nr2;d1;;2\r\n"
        ).encode()
        manifest = self.manifest(data, parser="my.reader")
        fmt = CsvFormat(";", units_row=True)
        self.assertEqual(
            indication_csv_text(data, manifest, fmt),
            "id,day,temp,count\nr1,d1,250.5,1\nr2,d1,,2\n",
        )
        comma = ("\ufeff" + csv_file()).encode()
        self.assertEqual(
            indication_csv_text(comma, self.manifest(comma), CsvFormat()), csv_file()
        )
        with self.assertRaisesRegex(ValueError, "decimal comma"):
            indication_csv_text(data, manifest, CsvFormat(";", ","))

    def test_format_records_round_trip(self) -> None:
        """``as_dict`` and ``text_format_from_dict`` are inverse."""
        for fmt in (
            CsvFormat(id_column="a", key_columns=("b",)),
            CsvFormat.tsv(units_row=True),
            JsonlFormat(units_line=True, id_column="a", key_columns=("b", "c")),
        ):
            self.assertEqual(text_format_from_dict(fmt.as_dict()), fmt)
        for bad in ({}, {"kind": "jsonl"}, {"delimiter": ","}):
            with self.assertRaises(ValueError):
                text_format_from_dict(bad)

    def test_indication_text_is_a_function_of_bytes_and_manifest(self) -> None:
        """Tab and JSON Lines give the comma text of the same cells."""
        expected = csv_file()
        tab = self.tsv(csv_file(sep="\t"))
        lines = self.jsonl(jsonl_file())
        text_tab = indication_csv_text(
            csv_file(sep="\t").encode(), tab, CsvFormat.tsv(id_column="id")
        )
        text_json = indication_csv_text(
            jsonl_file().encode(), lines, JsonlFormat(id_column="id")
        )
        self.assertEqual(text_tab, expected)
        self.assertEqual(text_json, expected)
        # Comma text is returned as decoded; quoting survives the conversion.
        comma = indication_csv_text(
            expected.encode(), self.manifest(expected), CsvFormat()
        )
        self.assertEqual(comma, expected)
        columns = (ColumnSpec("id", "text"), ColumnSpec("note", "text"))
        quoted = self.tsv("id\tnote\na\tx, y\n", columns=columns)
        converted = indication_csv_text(b"id\tnote\na\tx, y\n", quoted, CsvFormat.tsv())
        self.assertEqual(converted, 'id,note\na,"x, y"\n')
        self.assertEqual(
            jsonl_cell_rows(jsonl_file(), lines),
            [
                ["r1", "d1", "250.5", "1"],
                ["r2", "d1", "", "2"],
                ["r3", "d2", "251.25", ""],
                ["r4", "d2", "252", "4"],
            ],
        )
        with self.assertRaisesRegex(ValueError, "line 1: keys differ"):
            jsonl_cell_rows('{"id":"a"}\n', lines)


class CampaignTextFormatTests(campaign_tests.Base):
    """The campaign route accepts the new formats through the manifest."""

    def rows(self) -> list[list[str]]:
        """Return the cells of the fixture file."""
        return campaign_tests.csv_rows(self.plan)

    def tsv_text(self) -> str:
        """Return the fixture as tab-separated text."""
        lines = ["\t".join(c.name for c in campaign_tests.COLUMNS)]
        lines += ["\t".join(r) for r in self.rows()]
        return "\n".join(lines) + "\n"

    def jsonl_text(self) -> str:
        """Return the fixture as JSON Lines with the CSV number literals."""
        lines = []
        for row in self.rows():
            cells = dict(
                zip((c.name for c in campaign_tests.COLUMNS), row, strict=True)
            )
            parts = []
            for name, text in cells.items():
                numeric = name in ("reference", "indication")
                parts.append(
                    f'"{name}":'
                    + (
                        ("null" if text == "" else text)
                        if numeric
                        else json.dumps(text)
                    )
                )
            lines.append("{" + ",".join(parts) + "}")
        return "\n".join(lines) + "\n"

    def manifest_for(
        self, text: str, name: str, parser: str, **kw: Any
    ) -> DatasetManifest:
        """Write ``text`` and return a manifest that declares ``parser``."""
        base = campaign_tests.make_manifest(self.root, text, name=name, **kw)
        return DatasetManifest(
            base.dataset_id,
            base.label,
            base.source,
            base.license_note,
            base.files,
            parser,
            base.parser_version,
            base.data_schema_version,
            base.columns,
            transformations=base.transformations,
            splits=base.splits,
        )

    def ingest_three(self) -> dict[str, dict[str, Any]]:
        """Ingest the fixture in each format into its own campaign."""
        out: dict[str, dict[str, Any]] = {}
        specs = {
            "csv": (self.text, "raw.csv", PARSER_CSV),
            "tsv": (self.tsv_text(), "raw.tsv", PARSER_TSV),
            "jsonl": (self.jsonl_text(), "raw.jsonl", PARSER_JSONL),
        }
        for kind, (text, name, parser) in specs.items():
            campaign = campaign_tests.planned_campaign()
            manifest = self.manifest_for(text, name, parser)
            summary = campaign.ingest_manifest(
                manifest, self.root, plan_id="P1", schema=campaign_tests.SCHEMA
            )
            out[kind] = {"campaign": campaign, "summary": summary, "manifest": manifest}
        return out

    def test_comma_route_record_is_unchanged(self) -> None:
        """The dataset record and ingest payload equal the previous commit's."""
        summary = self.ingest(self.manifest())
        self.assertEqual(
            hashlib.sha256(canonical_json(summary["dataset"]).encode()).hexdigest(),
            BASE_DATASET_RECORD_SHA256,
        )
        payload = self.last_event().payload
        self.assertEqual(
            hashlib.sha256(canonical_json(payload).encode()).hexdigest(),
            BASE_INGEST_PAYLOAD_SHA256,
        )
        self.assertEqual(
            set(summary["dataset"]["csv_format"]),
            {"delimiter", "decimal", "units_row", "id_column", "key_columns"},
        )

    def test_new_formats_reach_the_campaign_like_the_comma_file(self) -> None:
        """Observations, roles, units, cost and table hash do not depend on format."""
        runs = self.ingest_three()
        csv_payload = runs["csv"]["campaign"].events[-1].payload
        for kind in ("tsv", "jsonl"):
            with self.subTest(kind=kind):
                campaign = runs[kind]["campaign"]
                payload = campaign.events[-1].payload
                for key in (
                    "batch_id",
                    "plan_id",
                    "run_ids",
                    "roles",
                    "units",
                    "cost",
                    "table_sha256",
                    "n_complete",
                    "n_excluded",
                    "missing_run_ids",
                ):
                    self.assertEqual(payload[key], csv_payload[key], key)
                self.assertEqual(
                    [o.record for o in campaign.observations],
                    [o.record for o in runs["csv"]["campaign"].observations],
                )
                self.assertEqual(len(campaign.observations), 14)
                d = payload["dataset"]
                c = csv_payload["dataset"]
                self.assertEqual(d["table_digest"], c["table_digest"])
                self.assertEqual(d["n_rows"], c["n_rows"])
                self.assertEqual(d["split_row_counts"], c["split_row_counts"])
                self.assertNotEqual(d["file_sha256"], c["file_sha256"])
                self.assertNotEqual(d["derived_cache_key"], c["derived_cache_key"])
                self.assertNotEqual(d["manifest_digest"], c["manifest_digest"])
                self.assertEqual(
                    d["file_sha256"],
                    hashlib.sha256(payload["raw_csv"].encode()).hexdigest(),
                )

    def test_stored_text_is_the_file_as_received(self) -> None:
        """The raw text of the event is the file, whatever its format."""
        runs = self.ingest_three()
        self.assertEqual(
            runs["tsv"]["campaign"].events[-1].payload["raw_csv"], self.tsv_text()
        )
        self.assertEqual(
            runs["jsonl"]["campaign"].events[-1].payload["raw_csv"], self.jsonl_text()
        )
        self.assertEqual(
            runs["jsonl"]["summary"]["dataset"]["csv_format"],
            JsonlFormat(id_column="record_id").as_dict(),
        )
        self.assertEqual(
            runs["tsv"]["summary"]["dataset"]["csv_format"],
            CsvFormat.tsv(id_column="record_id").as_dict(),
        )

    def test_missing_indication_stays_missing_in_jsonl(self) -> None:
        """A null indication is an excluded record, as an empty comma cell is."""
        run = sorted(r["run_id"] for r in self.plan["runs"])[3]
        rows = campaign_tests.csv_rows(self.plan, missing=(run,))
        self.text = campaign_tests.csv_text(rows)
        self.rows = lambda: rows  # type: ignore[method-assign]
        manifest = self.manifest_for(self.jsonl_text(), "raw.jsonl", PARSER_JSONL)
        summary = self.ingest(manifest)
        self.assertEqual((summary["n_excluded"], summary["n_complete"]), (1, 13))

    def test_resume_replays_tab_and_jsonl_records(self) -> None:
        """A saved record resumes to the same state, report and observations."""
        for kind, parser, name, text in (
            ("tsv", PARSER_TSV, "raw.tsv", self.tsv_text()),
            ("jsonl", PARSER_JSONL, "raw.jsonl", self.jsonl_text()),
        ):
            with self.subTest(kind=kind):
                self.campaign = campaign_tests.planned_campaign()
                self.ingest(self.manifest_for(text, name, parser))
                resumed = ExperimentCampaign.from_json(self.campaign.to_json())
                self.assertEqual(resumed.to_json(), self.campaign.to_json())
                self.assertEqual(
                    campaign_data_report(resumed), campaign_data_report(self.campaign)
                )
                self.assertEqual(len(resumed.observations), 14)
                report = campaign_data_report(self.campaign)
                self.assertEqual(report["batches"][0]["origin"], "manifest")
                self.assertEqual(
                    report["batches"][0]["csv_format"],
                    text_format_from_dict(report["batches"][0]["csv_format"]).as_dict(),
                )
                self.assertEqual(report["datasets"][0]["parser"], parser)

    def test_a_forged_format_is_refused_at_resume(self) -> None:
        """The stored format cannot be swapped for another one."""
        self.ingest(self.manifest_for(self.jsonl_text(), "raw.jsonl", PARSER_JSONL))
        swaps = {
            "to_comma": (CsvFormat(id_column="record_id"), "declares jsonl"),
            "to_tab": (CsvFormat.tsv(id_column="record_id"), "does not declare tsv"),
            "no_id": (JsonlFormat(), "fields differ from their re-derivation"),
            "units_line": (
                JsonlFormat(id_column="record_id", units_line=True),
                "units row or units line",
            ),
        }
        for name, (fmt, reason) in swaps.items():
            with self.subTest(swap=name):
                self.assertForged(fmt.as_dict(), reason)
        self.assertForged({"kind": "jsonl"}, "keys of neither format")

    def assertForged(self, stored: dict[str, Any], reason: str) -> None:
        """Assert that resume refuses a record whose format was replaced."""
        data = json.loads(self.campaign.to_json())
        for event in data["events"]:
            if event["kind"] == "ingest":
                event["payload"]["dataset"]["csv_format"] = stored
        campaign_tests.ReportTests.rehash(data)
        with self.assertRaises(CampaignIntegrityError) as caught:
            ExperimentCampaign.from_json(json.dumps(data))
        self.assertIn("dataset record", str(caught.exception))
        self.assertIn(reason, str(caught.exception))

    def test_a_file_that_would_not_replay_is_refused_before_it_is_committed(
        self,
    ) -> None:
        """Raised limits cannot commit a record that resume would refuse."""
        lines = self.jsonl_text().splitlines()
        pad = " " * 16_100_000
        lines[0] = lines[0][:-1] + pad + "}"
        manifest = self.manifest_for("\n".join(lines) + "\n", "raw.jsonl", PARSER_JSONL)
        self.assert_refused(
            manifest,
            "exceeds the 16000000 byte limit",
            limits=ResourceLimits(max_bytes=32_000_000),
        )
        self.assertEqual(self.campaign.state, CampaignState.PLAN_ISSUED)

    def test_edited_jsonl_text_with_its_own_hash_is_refused(self) -> None:
        """Changing a stored JSON Lines value fails the manifest hash check."""
        self.ingest(self.manifest_for(self.jsonl_text(), "raw.jsonl", PARSER_JSONL))
        data = json.loads(self.campaign.to_json())
        payload = next(e for e in data["events"] if e["kind"] == "ingest")["payload"]
        self.assertIn("3.10", payload["raw_csv"])
        payload["raw_csv"] = payload["raw_csv"].replace("3.10", "3.11")
        payload["content_sha256"] = campaign_tests.sha256_text(payload["raw_csv"])
        campaign_tests.ReportTests.rehash(data)
        with self.assertRaisesRegex(CampaignIntegrityError, "does not match"):
            ExperimentCampaign.from_json(json.dumps(data))

    def test_refusals_are_recorded_and_change_no_data(self) -> None:
        """Undeclared format, units line, other delimiters, bad lines."""
        jsonl = self.manifest_for(self.jsonl_text(), "raw.jsonl", PARSER_JSONL)
        tab = self.manifest_for(self.tsv_text(), "raw.tsv", PARSER_TSV)
        undeclared = self.manifest_for(self.jsonl_text(), "raw2.jsonl", PARSER_CSV)
        self.assert_refused(
            undeclared, "format: ", format=JsonlFormat(id_column="record_id")
        )
        self.assert_refused(jsonl, "format: ", format=CsvFormat(id_column="record_id"))
        self.assert_refused(tab, "format: ", format=JsonlFormat(id_column="record_id"))
        self.assert_refused(
            jsonl,
            "units line",
            format=JsonlFormat(id_column="record_id", units_line=True),
        )
        self.assert_refused(
            tab,
            "units row",
            format=CsvFormat.tsv(id_column="record_id", units_row=True),
        )
        self.assert_refused(
            tab, "format: ", format=CsvFormat(delimiter=";", id_column="record_id")
        )
        self.assert_refused(
            tab,
            "format: ",
            format=CsvFormat(delimiter="\t", decimal=",", id_column="record_id"),
        )

    def test_bad_jsonl_lines_are_refused_with_the_line(self) -> None:
        """A type mismatch and a malformed line stop the ingestion."""
        lines = self.jsonl_text().splitlines()
        lines[2] = re.sub(r'"indication":([^,]+)', r'"indication":"\1"', lines[2])
        manifest = self.manifest_for("\n".join(lines) + "\n", "raw.jsonl", PARSER_JSONL)
        self.assert_refused(manifest, "line 3")
        lines = self.jsonl_text().splitlines()
        lines[4] = lines[4][:-1]
        manifest = self.manifest_for("\n".join(lines) + "\n", "raw.jsonl", PARSER_JSONL)
        self.assert_refused(manifest, "line 5")

    def test_repeated_ids_and_unknown_keys_are_refused(self) -> None:
        """A repeated record id and an undeclared key are refused."""
        lines = self.jsonl_text().splitlines()
        lines[1] = lines[1].replace('"R002"', '"R001"')
        manifest = self.manifest_for("\n".join(lines) + "\n", "raw.jsonl", PARSER_JSONL)
        self.assert_refused(manifest, "repeated")
        lines = self.jsonl_text().splitlines()
        lines[0] = lines[0][:-1] + ',"extra":1}'
        manifest = self.manifest_for("\n".join(lines) + "\n", "raw.jsonl", PARSER_JSONL)
        self.assert_refused(manifest, "line 1, column 'extra'")


if __name__ == "__main__":
    unittest.main()
