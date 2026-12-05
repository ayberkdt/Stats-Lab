"""Tests for dataset manifests, offline CSV ingestion and unit splits."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any

import uncertis.measurement as measurement
from uncertis.core.random_streams import derive_seed
from uncertis.measurement import (
    ColumnSpec,
    CsvFormat,
    DatasetManifest,
    ManifestVerificationError,
    ProvenanceGraph,
    ProvenanceNode,
    RawFile,
    ResourceLimitError,
    ResourceLimits,
    SchemaDriftError,
    SourceInfo,
    TransformationStep,
    assign_rows,
    derived_cache_key,
    plan_unit_split,
    read_csv_rows_limited,
    read_dataset_csv,
    table_units,
    verify_split_plan,
)

COLUMNS = (
    ColumnSpec("id", "text"),
    ColumnSpec("day", "text"),
    ColumnSpec("stamp", "text"),
    ColumnSpec("temp", "float", "K", ("", "NA")),
    ColumnSpec("count", "int", "1", ("",)),
)
HEADER = "id,day,stamp,temp,count"


def _csv_text(rows: list[tuple[str, str, str, str, str]]) -> str:
    """Join a header and rows into CSV text with Unix newlines."""
    return "\n".join([HEADER, *(",".join(r) for r in rows)]) + "\n"


def _synthetic_rows(days: int = 12, per_day: int = 10) -> list[Any]:
    """Return deterministic synthetic rows over several independent days."""
    rng = random.Random(7)
    rows = []
    n = 0
    for d in range(days):
        for k in range(per_day):
            n += 1
            temp = f"{250 + rng.random() * 50:.4f}"
            rows.append(
                (f"r{n:04d}", f"d{d:02d}", f"2000-01-{d + 1:02d}T{k:02d}", temp, str(k))
            )
    return rows


class _Base(unittest.TestCase):
    """Temporary data directory and manifest builder."""

    def setUp(self) -> None:
        """Create a temporary directory."""
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def write(self, name: str, text: str, newline: str = "\n") -> bytes:
        """Write a UTF-8 file and return its bytes."""
        data = text.replace("\n", newline).encode("utf-8")
        (self.root / name).write_bytes(data)
        return data

    def manifest(
        self, data: bytes, name: str = "raw.csv", **kw: Any
    ) -> DatasetManifest:
        """Build a manifest whose hash is computed here with hashlib."""
        args: dict[str, Any] = {
            "dataset_id": "synthetic-1",
            "label": "simulated",
            "source": SourceInfo(),
            "license_note": "synthetic test data, no restriction",
            "files": (RawFile(name, len(data), hashlib.sha256(data).hexdigest()),),
            "parser": "probstat.measurement.dataset_csv",
            "parser_version": "1",
            "data_schema_version": "1",
            "columns": COLUMNS,
        }
        args.update(kw)
        return DatasetManifest(**args)


class RawFileAndVerifyTests(_Base):
    """Hashes, sizes, path safety and verification."""

    def test_hash_and_size_match_hashlib(self) -> None:
        """RawFile.from_file agrees with hashlib computed here."""
        data = self.write("raw.csv", _csv_text(_synthetic_rows()))
        entry = RawFile.from_file(self.root, "raw.csv")
        self.assertEqual(entry.size, len(data))
        self.assertEqual(entry.sha256, hashlib.sha256(data).hexdigest())
        report = self.manifest(data).verify(self.root)
        self.assertEqual((report.files_checked, report.bytes_checked), (1, len(data)))

    def test_hash_of_a_file_larger_than_one_chunk(self) -> None:
        """Chunked hashing equals the one-shot digest."""
        blob = bytes(range(256)) * 5000
        (self.root / "blob.bin").write_bytes(blob)
        entry = RawFile.from_file(self.root, "blob.bin")
        self.assertEqual(entry.sha256, hashlib.sha256(blob).hexdigest())

    def test_changed_byte_is_refused(self) -> None:
        """One flipped byte of equal length fails the hash check."""
        data = self.write("raw.csv", _csv_text(_synthetic_rows()))
        manifest = self.manifest(data)
        altered = bytearray(data)
        altered[-3] ^= 0x01
        (self.root / "raw.csv").write_bytes(bytes(altered))
        with self.assertRaises(ManifestVerificationError) as ctx:
            manifest.verify(self.root)
        self.assertIn("hash differs", str(ctx.exception))

    def test_size_change_and_missing_file_are_refused(self) -> None:
        """A truncated and a missing file are listed together."""
        data = self.write("raw.csv", _csv_text(_synthetic_rows()))
        extra = self.manifest(data).files[0]
        manifest = self.manifest(data, files=(extra, RawFile("other.csv", 3, "0" * 64)))
        (self.root / "raw.csv").write_bytes(data[:-5])
        with self.assertRaises(ManifestVerificationError) as ctx:
            manifest.verify(self.root)
        self.assertEqual(len(ctx.exception.problems), 2)
        self.assertIn("bytes", ctx.exception.problems[0])
        self.assertIn("missing", ctx.exception.problems[1])

    def test_unsafe_paths_are_refused(self) -> None:
        """Traversal, absolute paths, drives and odd segments are refused."""
        good = "0" * 64
        for bad in (
            "../x.csv",
            "a/../../x.csv",
            "/etc/x.csv",
            "C:/x.csv",
            "C:x.csv",
            "a\\b.csv",
            "a/./b.csv",
            "a//b.csv",
            "a/b/",
            "",
            "a:stream",
            "a\x00b.csv",
        ):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                RawFile(bad, 1, good)
        RawFile("sub/dir/ok.csv", 1, good)

    def test_symbolic_link_leaving_the_root_is_refused(self) -> None:
        """A link that points outside the data directory is not followed."""
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        target = Path(outside.name) / "secret.csv"
        target.write_bytes(b"a,b\n1,2\n")
        link = self.root / "link.csv"
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError):
            self.skipTest("symbolic links are not available")
        data = target.read_bytes()
        manifest = self.manifest(data, "link.csv")
        with self.assertRaises(ManifestVerificationError) as ctx:
            manifest.verify(self.root)
        self.assertIn("outside", str(ctx.exception))

    def test_bad_digest_text_and_size_are_refused(self) -> None:
        """Digest must be 64 lowercase hex digits; size a nonnegative int."""
        for digest in ("A" * 64, "0" * 63, "g" * 64, 5):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                RawFile("a.csv", 1, digest)  # type: ignore[arg-type]
        for size in (-1, True, 1.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                RawFile("a.csv", size, "0" * 64)  # type: ignore[arg-type]


class ManifestSerialisationTests(_Base):
    """Canonical JSON, digest, labels and corruption."""

    def build(self) -> DatasetManifest:
        """Return a fully populated manifest for a real-data label."""
        data = self.write("raw.csv", _csv_text(_synthetic_rows()))
        return self.manifest(
            data,
            label="real_data",
            source=SourceInfo(
                "Example Institute", "Product X", "v2", "query:a=1", "2026-12-01"
            ),
            time_scale="UTC",
            epoch="1970-01-01",
            quality_flags={"0": "good", "1": "suspect"},
            uncertainty_fields={"temp": "standard uncertainty"},
        ).with_transformation(
            TransformationStep("t1", "dropped day 03", {"day": "d03", "n": 10})
        )

    def test_round_trip_and_digest(self) -> None:
        """to_json then from_json restores an equal manifest and digest."""
        manifest = self.build()
        text = manifest.to_json()
        again = DatasetManifest.from_json(text)
        self.assertEqual(again, manifest)
        self.assertEqual(again.digest(), manifest.digest())
        doc = json.loads(text)
        self.assertEqual(
            text,
            json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
        )
        body = {k: v for k, v in doc.items() if k != "manifest_digest"}
        expected = hashlib.sha256(
            json.dumps(
                body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode()
        ).hexdigest()
        self.assertEqual(doc["manifest_digest"], "sha256:" + expected)

    def test_save_and_load_from_path(self) -> None:
        """Atomic save leaves no temporary file and reads back."""
        manifest = self.build()
        path = manifest.save(self.root / "manifest.json")
        self.assertFalse((self.root / "manifest.json.tmp").exists())
        self.assertEqual(DatasetManifest.from_json(path), manifest)

    def test_corrupted_manifests_are_refused(self) -> None:
        """Changed content, schema version, kind, keys and constants fail."""
        text = self.build().to_json()
        doc = json.loads(text)

        def dump(d: dict[str, Any]) -> str:
            return json.dumps(d)

        edits: list[tuple[str, Any]] = [
            ("dataset_id", "other"),
            ("schema_version", 2),
            ("kind", "something_else"),
            ("extra_key", 1),
        ]
        for key, value in edits:
            with self.subTest(key=key):
                bad = dict(doc)
                bad[key] = value
                with self.assertRaises(ValueError):
                    DatasetManifest.from_json(dump(bad))
        bad = json.loads(text)
        bad["files"][0]["sha256"] = "1" * 64
        with self.assertRaises(ValueError) as ctx:
            DatasetManifest.from_json(dump(bad))
        self.assertIn("digest", str(ctx.exception))
        missing = dict(doc)
        del missing["columns"]
        with self.assertRaises(ValueError):
            DatasetManifest.from_json(dump(missing))
        with self.assertRaises(ValueError):
            DatasetManifest.from_json(
                text.replace('"label":"real_data"', '"label":NaN')
            )
        with self.assertRaises(ValueError):
            DatasetManifest.from_json(text[: len(text) // 2])
        with self.assertRaises(ValueError):
            DatasetManifest.from_json('{"kind":"dataset_manifest","kind":"x"}')

    def test_labels_and_source_rules(self) -> None:
        """Real data and reference products need a complete source."""
        data = self.write("raw.csv", _csv_text(_synthetic_rows(2, 2)))
        for label in ("real_data", "reference_product"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.manifest(data, label=label)
        for label in ("simulated", "analytic_benchmark"):
            self.assertEqual(self.manifest(data, label=label).label, label)
        with self.assertRaises(ValueError):
            self.manifest(data, label="measured")
        with self.assertRaises(ValueError):
            SourceInfo(retrieved="12/01/2026")

    def test_other_field_validation(self) -> None:
        """Duplicate columns, bad time scale, unknown uncertainty column."""
        data = self.write("raw.csv", _csv_text(_synthetic_rows(2, 2)))
        with self.assertRaises(ValueError):
            self.manifest(data, columns=(COLUMNS[0], COLUMNS[0]))
        with self.assertRaises(ValueError):
            self.manifest(data, time_scale="LOCAL", epoch="x")
        with self.assertRaises(ValueError):
            self.manifest(data, time_scale="UTC")
        with self.assertRaises(ValueError):
            self.manifest(data, epoch="x")
        with self.assertRaises(ValueError):
            self.manifest(data, uncertainty_fields={"nope": "sigma"})
        with self.assertRaises(ValueError):
            ColumnSpec("x", "float", "not-a-unit")
        with self.assertRaises(ValueError):
            ColumnSpec("x", "text", "m")
        with self.assertRaises(ValueError):
            TransformationStep("s", "d", {"bad": float("nan")})

    def test_manifest_is_immutable(self) -> None:
        """Fields cannot be assigned and mappings are read-only."""
        manifest = self.build()
        with self.assertRaises(AttributeError):
            manifest.dataset_id = "x"  # type: ignore[misc]
        with self.assertRaises(TypeError):
            manifest.quality_flags["9"] = "bad"  # type: ignore[index]
        with self.assertRaises(TypeError):
            manifest.transformations[0].parameters["n"] = 1  # type: ignore[index]

    def test_provenance_node_tracks_the_digest(self) -> None:
        """The manifest is a data node; a new split changes derived digests."""
        manifest = self.build()
        node = manifest.as_provenance_node()
        self.assertEqual(node.payload_digest, manifest.digest())
        step = ProvenanceNode(
            "fit", "transformation", transform="fit", parents=(node.node_id,)
        )
        before = ProvenanceGraph().add(node).add(step).digests()
        decl = plan_unit_split(
            "s1",
            [f"d{d:02d}" for d in range(12)],
            {"train": 0.75, "test": 0.25},
            unit_column="day",
            root_seed=3,
        )
        changed = manifest.with_split(decl)
        after = ProvenanceGraph().add(changed.as_provenance_node()).add(step).digests()
        self.assertNotEqual(before["fit"], after["fit"])


class SchemaDriftTests(_Base):
    """Column set, order and unit drift."""

    def test_drift_cases(self) -> None:
        """Each kind of drift raises SchemaDriftError."""
        data = self.write("raw.csv", _csv_text(_synthetic_rows(2, 2)))
        manifest = self.manifest(data)
        names = [c.name for c in COLUMNS]
        manifest.check_schema(names)
        units = [c.unit for c in COLUMNS]
        manifest.check_schema(names, units)
        with self.assertRaises(SchemaDriftError):
            manifest.check_schema(names[1:])
        with self.assertRaises(SchemaDriftError):
            manifest.check_schema([*names, "extra"])
        with self.assertRaises(SchemaDriftError) as ctx:
            manifest.check_schema([*names[1:], names[0]])
        self.assertIn("order", str(ctx.exception))
        with self.assertRaises(SchemaDriftError) as ctx:
            manifest.check_schema(names, [*units[:3], "C", units[4]])
        self.assertIn("temp", str(ctx.exception))

    def test_reader_refuses_drifted_files(self) -> None:
        """A file with reordered columns fails before any row is read."""
        text = "id,day,temp,stamp,count\nr1,d0,1.0,t,1\n"
        data = self.write("raw.csv", text)
        with self.assertRaises(SchemaDriftError):
            read_dataset_csv(self.manifest(data), self.root)

    def test_units_row(self) -> None:
        """A units row is compared with the manifest, empty for text columns."""
        row = "r1,d0,t0,1.5,1\n"
        fmt = CsvFormat(units_row=True)
        data = self.write("raw.csv", HEADER + "\n,,,K,1\n" + row)
        table = read_dataset_csv(self.manifest(data), self.root, format=fmt)
        self.assertEqual(table.column("temp"), (1.5,))
        self.assertEqual(table.rows[0].record, 3)
        data = self.write("raw.csv", HEADER + "\n,,,C,1\n" + row)
        with self.assertRaises(SchemaDriftError):
            read_dataset_csv(self.manifest(data), self.root, format=fmt)
        data = self.write("raw.csv", HEADER + "\n")
        with self.assertRaises(ValueError):
            read_dataset_csv(self.manifest(data), self.root, format=fmt)


class IngestTests(_Base):
    """Reading, missing values, decimal marks, invalid cells, duplicates."""

    def read(self, text: str, **kw: Any) -> Any:
        """Write text, build a manifest and read it."""
        fmt_kw = kw.pop("fmt", {})
        newline = kw.pop("newline", "\n")
        data = self.write("raw.csv", text, newline)
        manifest = self.manifest(data, **kw.pop("manifest", {}))
        return read_dataset_csv(manifest, self.root, format=CsvFormat(**fmt_kw), **kw)

    def test_parsed_values_match_the_text(self) -> None:
        """Floats and ints equal the values written by the test."""
        rows = _synthetic_rows(3, 4)
        table = self.read(_csv_text(rows), fmt={"id_column": "id"})
        self.assertEqual(len(table.rows), 12)
        self.assertEqual(table.column("temp"), tuple(float(r[3]) for r in rows))
        self.assertEqual(table.column("count"), tuple(int(r[4]) for r in rows))
        self.assertEqual(table.column("day"), tuple(r[1] for r in rows))
        self.assertEqual(table.rows[0].row_id, "r0001")
        self.assertEqual(table.rows[0].record, 2)
        self.assertEqual(table.invalid, ())
        self.assertEqual(
            table.file_sha256,
            self.manifest((self.root / "raw.csv").read_bytes()).files[0].sha256,
        )

    def test_windows_newlines_and_bom(self) -> None:
        """CRLF line ends and a byte order mark do not change the parse."""
        text = _csv_text(_synthetic_rows(2, 3))
        plain = self.read(text)
        crlf = self.read(text, newline="\r\n")
        self.assertEqual(plain.content_digest(), crlf.content_digest())
        data = ("\ufeff" + text).encode("utf-8")
        (self.root / "raw.csv").write_bytes(data)
        bom = read_dataset_csv(self.manifest(data), self.root)
        self.assertEqual(bom.content_digest(), plain.content_digest())

    def test_missing_is_not_zero(self) -> None:
        """Empty and NA cells are missing; 0 and 0.0 are real zeros."""
        text = _csv_text(
            [
                ("a", "d1", "t1", "0", "0"),
                ("b", "d1", "t2", "", ""),
                ("c", "d1", "t3", "NA", "7"),
                ("d", "d1", "t4", "0.0", "0"),
            ]
        )
        table = self.read(text)
        self.assertEqual(table.column("temp"), (0.0, None, None, 0.0))
        self.assertEqual(table.count("temp", "ok"), 2)
        self.assertEqual(table.count("temp", "missing"), 2)
        self.assertEqual(table.count("count", "missing"), 1)
        batch = table.to_observation_batch("temp", batch_id="b")
        self.assertEqual(batch.values, (0.0, None, None, 0.0))
        self.assertEqual(batch.units, ("K",) * 4)

    def test_semicolon_and_decimal_comma(self) -> None:
        """A ';' file with decimal commas reads like the '.' file."""
        rows = _synthetic_rows(2, 3)
        dot = self.read(_csv_text(rows))
        semi = (
            HEADER.replace(",", ";")
            + "\n"
            + "\n".join(";".join(r[:3] + (r[3].replace(".", ","), r[4])) for r in rows)
            + "\n"
        )
        eu = self.read(semi, fmt={"delimiter": ";", "decimal": ","})
        self.assertEqual(dot.column("temp"), eu.column("temp"))
        bad = HEADER.replace(",", ";") + "\nr1;d;t;1.5;2\n"
        report = self.read(
            bad, fmt={"delimiter": ";", "decimal": ","}, on_invalid="report"
        )
        self.assertEqual(
            report.invalid[0].reason, "a point in a file that uses a decimal comma"
        )
        for fmt in (
            {"delimiter": ",", "decimal": ","},
            {"delimiter": "ab"},
            {"decimal": ";"},
            {"delimiter": '"'},
        ):
            with self.subTest(fmt=fmt), self.assertRaises(ValueError):
                CsvFormat(**fmt)

    def test_invalid_cells_refused_or_reported(self) -> None:
        """Bad numbers raise by default and are listed on request."""
        bad_cells = ["abc", "nan", "inf", "1e999", "1_0", '"1,5"', "١٢", "--1", "1 2"]
        rows = [(f"r{i}", "d", "t", cell, "1") for i, cell in enumerate(bad_cells)]
        rows.append(("ok", "d", "t", "2.5", "x"))
        text = _csv_text(rows)
        with self.assertRaises(ValueError):
            self.read(text)
        table = self.read(text, on_invalid="report")
        self.assertEqual(
            [(c.record, c.column) for c in table.invalid],
            [(i + 2, "temp") for i in range(len(bad_cells))] + [(11, "count")],
        )
        self.assertEqual(table.count("temp", "invalid"), len(bad_cells))
        self.assertEqual(table.column("temp")[-1], 2.5)
        with self.assertRaises(ValueError):
            table.to_observation_batch("temp", batch_id="b")

    def test_forbidden_missing_is_invalid(self) -> None:
        """A column with missing_policy refuse rejects an empty cell."""
        cols = (*COLUMNS[:4], ColumnSpec("count", "int", "1", ("",), "refuse"))
        text = _csv_text([("a", "d", "t", "1", "")])
        data = self.write("raw.csv", text)
        manifest = self.manifest(data, columns=cols)
        with self.assertRaises(ValueError):
            read_dataset_csv(manifest, self.root)
        table = read_dataset_csv(manifest, self.root, on_invalid="report")
        self.assertEqual(table.count("count", "invalid"), 1)

    def test_malformed_rows(self) -> None:
        """Short and long rows are refused or dropped and counted."""
        text = HEADER + "\nr1,d,t,1.0,1\nr2,d,t\nr3,d,t,1.0,1,9\nr4,d,t,2.0,2\n"
        with self.assertRaises(ValueError):
            self.read(text)
        table = self.read(text, on_invalid="report")
        self.assertEqual(table.rejected_rows, 2)
        self.assertEqual([r.row_id for r in table.rows], ["row-1", "row-4"])
        self.assertEqual([c.record for c in table.invalid], [3, 4])
        with self.assertRaises(ValueError):
            self.read(HEADER + '\nr1,"unterminated,d,t,1,1\n')

    def test_repeated_timestamps_and_ids(self) -> None:
        """Repeated keys and ids are reported or refused."""
        text = _csv_text(
            [
                ("a", "d1", "t1", "1", "1"),
                ("b", "d1", "t1", "2", "1"),
                ("c", "d1", "t2", "3", "1"),
                ("a", "d1", "t3", "4", "1"),
                ("e", "d1", "", "5", "1"),
                ("f", "d1", "", "6", "1"),
            ]
        )
        fmt = {"id_column": "id", "key_columns": ("day", "stamp")}
        table = self.read(text, fmt=fmt)
        by_columns = {g.columns: g for g in table.duplicates}
        self.assertEqual(by_columns[("id",)].row_ids, ("a", "a"))
        self.assertEqual(by_columns[("id",)].records, (2, 5))
        group = by_columns[("day", "stamp")]
        self.assertEqual((group.key, group.row_ids), (("d1", "t1"), ("a", "b")))
        self.assertEqual(len(table.duplicates), 2)
        with self.assertRaises(ValueError):
            self.read(text, fmt=fmt, on_duplicate="refuse")
        with self.assertRaises(ValueError):
            table.to_observation_batch("temp", batch_id="b")
        with self.assertRaises(ValueError):
            self.read(text, fmt={"id_column": "nope"})
        with self.assertRaises(ValueError):
            self.read(text, on_invalid="ignore")

    def test_permuted_rows(self) -> None:
        """Row order changes the content digest but not the order-free one."""
        rows = _synthetic_rows(4, 5)
        shuffled = list(rows)
        random.Random(1).shuffle(shuffled)
        fmt = {"id_column": "id"}
        first = self.read(_csv_text(rows), fmt=fmt)
        second = self.read(_csv_text(shuffled), fmt=fmt)
        self.assertNotEqual(first.content_digest(), second.content_digest())
        self.assertEqual(first.order_free_digest(), second.order_free_digest())
        changed = list(shuffled)
        changed[0] = (*changed[0][:3], "999.0", changed[0][4])
        third = self.read(_csv_text(changed), fmt=fmt)
        self.assertNotEqual(first.order_free_digest(), third.order_free_digest())

    def test_modified_file_is_refused_before_parsing(self) -> None:
        """The reader hashes the bytes it parses."""
        text = _csv_text(_synthetic_rows(2, 2))
        data = self.write("raw.csv", text)
        manifest = self.manifest(data)
        self.write("raw.csv", text.replace("d00", "d99", 1))
        with self.assertRaises(ManifestVerificationError):
            read_dataset_csv(manifest, self.root)

    def test_resource_limits_and_file_choice(self) -> None:
        """Limits apply; several files need an explicit path."""
        text = _csv_text(_synthetic_rows(2, 5))
        data = self.write("raw.csv", text)
        manifest = self.manifest(data)
        with self.assertRaises(ResourceLimitError):
            read_dataset_csv(manifest, self.root, limits=ResourceLimits(max_bytes=50))
        with self.assertRaises(ResourceLimitError):
            read_dataset_csv(manifest, self.root, limits=ResourceLimits(max_rows=4))
        data2 = self.write("second.csv", text)
        two = self.manifest(
            data,
            files=(
                RawFile("raw.csv", len(data), hashlib.sha256(data).hexdigest()),
                RawFile("second.csv", len(data2), hashlib.sha256(data2).hexdigest()),
            ),
        )
        with self.assertRaises(ValueError):
            read_dataset_csv(two, self.root)
        table = read_dataset_csv(two, self.root, "second.csv")
        self.assertEqual(table.file_path, "second.csv")
        with self.assertRaises(ValueError):
            read_dataset_csv(two, self.root, "unlisted.csv")

    def test_observation_batch_links_provenance(self) -> None:
        """The batch carries the manifest node identifier."""
        data = self.write("raw.csv", _csv_text(_synthetic_rows(1, 3)))
        manifest = self.manifest(data)
        table = read_dataset_csv(manifest, self.root, format=CsvFormat(id_column="id"))
        batch = table.to_observation_batch(
            "temp",
            batch_id="b1",
            provenance_ids=(manifest.as_provenance_node().node_id,),
        )
        self.assertEqual(batch.provenance_ids, ("dataset:synthetic-1",))
        self.assertEqual(batch.observation_ids, ("r0001", "r0002", "r0003"))
        with self.assertRaises(ValueError):
            table.to_observation_batch("day", batch_id="b2")

    def test_existing_row_reader_keeps_its_comma_default(self) -> None:
        """The delimiter keyword is optional and defaults to a comma."""
        limits = ResourceLimits()
        self.assertEqual(
            read_csv_rows_limited("a,b\n1,2\n", limits), [["a", "b"], ["1", "2"]]
        )
        self.assertEqual(
            read_csv_rows_limited("a;b\n1;2\n", limits, delimiter=";"),
            [["a", "b"], ["1", "2"]],
        )


def _expected_sizes(fractions: dict[str, str], n: int) -> dict[str, int]:
    """Largest-remainder part sizes by exact decimal arithmetic (test oracle)."""
    quota = {k: Fraction(v) * n for k, v in fractions.items()}
    floor = {k: q.numerator // q.denominator for k, q in quota.items()}
    spare = n - sum(floor.values())
    ranked = sorted(quota, key=lambda k: (floor[k] - quota[k], list(quota).index(k)))
    for k in ranked[:spare]:
        floor[k] += 1
    return floor


class SplitTests(_Base):
    """Splits by independent unit."""

    def days(self, n: int = 12) -> list[str]:
        """Return day identifiers."""
        return [f"d{d:02d}" for d in range(n)]

    def test_sizes_follow_exact_largest_remainder(self) -> None:
        """Part sizes equal an independent Fraction computation."""
        cases = [
            (12, {"train": "0.75", "test": "0.25"}),
            (10, {"train": "0.7", "dev": "0.2", "test": "0.1"}),
            (7, {"a": "0.5", "b": "0.3", "c": "0.2"}),
            (11, {"a": "0.34", "b": "0.33", "c": "0.33"}),
            (2, {"a": "0.5", "b": "0.5"}),
        ]
        for n, fr in cases:
            with self.subTest(n=n):
                decl = plan_unit_split(
                    "s",
                    [f"u{i}" for i in range(n)],
                    {k: float(v) for k, v in fr.items()},
                    unit_column="day",
                    root_seed=11,
                )
                got = {name: len(units) for name, units in decl.parts}
                self.assertEqual(got, _expected_sizes(fr, n))

    def test_order_follows_the_lineage_seed(self) -> None:
        """Units are cut in the order of derive_seed(root, stage, unit)."""
        units = self.days()
        decl = plan_unit_split(
            "s", units, {"train": 0.75, "test": 0.25}, unit_column="day", root_seed=5
        )
        ordered = sorted(units, key=lambda u: (derive_seed(5, "split", u), u))
        self.assertEqual(dict(decl.parts)["train"], tuple(sorted(ordered[:9])))
        self.assertEqual(dict(decl.parts)["test"], tuple(sorted(ordered[9:])))

    def test_reproducible_and_independent_of_input_order(self) -> None:
        """Same inputs give the same declaration however units are listed."""
        units = self.days()
        args: dict[str, Any] = {"unit_column": "day", "root_seed": 21}
        fr = {"train": 0.5, "dev": 0.25, "test": 0.25}
        base = plan_unit_split("s", units, fr, **args)
        again = plan_unit_split("s", units, fr, **args)
        reversed_ = plan_unit_split("s", [*reversed(units), units[0]], fr, **args)
        self.assertEqual(base, again)
        self.assertEqual(base.digest(), reversed_.digest())
        seeds = {
            plan_unit_split("s", units, fr, unit_column="day", root_seed=s).parts
            for s in range(6)
        }
        self.assertGreater(len(seeds), 1)
        other_stage = plan_unit_split("s", units, fr, stage="other", **args)
        self.assertNotEqual(base.parts, other_stage.parts)

    def test_planner_refusals(self) -> None:
        """Too few units, bad fractions and empty units are refused."""
        args: dict[str, Any] = {"unit_column": "day", "root_seed": 1}
        with self.assertRaises(ValueError):
            plan_unit_split("s", ["a"], {"x": 0.5, "y": 0.5}, **args)
        with self.assertRaises(ValueError):
            plan_unit_split("s", self.days(), {"x": 0.5, "y": 0.4}, **args)
        with self.assertRaises(ValueError):
            plan_unit_split("s", self.days(), {"x": 1.5, "y": -0.5}, **args)
        with self.assertRaises(ValueError):
            plan_unit_split("s", [], {"x": 1.0}, **args)
        with self.assertRaises(ValueError):
            plan_unit_split("s", ["a", ""], {"x": 1.0}, **args)

    def test_rows_of_a_unit_stay_together(self) -> None:
        """No unit is shared and every row lands in exactly one part."""
        rows = _synthetic_rows(12, 10)
        data = self.write("raw.csv", _csv_text(rows))
        manifest = self.manifest(data)
        table = read_dataset_csv(manifest, self.root, format=CsvFormat(id_column="id"))
        units = table_units(table, "day")
        self.assertEqual(units, tuple(self.days()))
        decl = plan_unit_split(
            "by-day",
            units,
            {"train": 0.75, "test": 0.25},
            unit_column="day",
            root_seed=9,
        )
        registered = manifest.with_split(decl)
        assigned = assign_rows(table, registered.split("by-day"))
        day_of = {r[0]: r[1] for r in rows}
        parts_of_day: dict[str, set[str]] = {}
        for part, ids in assigned.items():
            for i in ids:
                parts_of_day.setdefault(day_of[i], set()).add(part)
        self.assertTrue(all(len(p) == 1 for p in parts_of_day.values()))
        all_ids = [i for ids in assigned.values() for i in ids]
        self.assertEqual(sorted(all_ids), sorted(r[0] for r in rows))
        self.assertEqual(len(assigned["train"]), 90)
        self.assertEqual(len(assigned["test"]), 30)

    def test_permuted_file_gives_the_same_assignment(self) -> None:
        """Splitting depends on the unit names, not on the row order."""
        rows = _synthetic_rows(6, 4)
        shuffled = list(rows)
        random.Random(2).shuffle(shuffled)
        results = []
        for content in (rows, shuffled):
            data = self.write("raw.csv", _csv_text(content))
            table = read_dataset_csv(
                self.manifest(data), self.root, format=CsvFormat(id_column="id")
            )
            decl = plan_unit_split(
                "s",
                table_units(table, "day"),
                {"a": 0.5, "b": 0.5},
                unit_column="day",
                root_seed=4,
            )
            assigned = assign_rows(table, decl)
            results.append((decl.digest(), {k: sorted(v) for k, v in assigned.items()}))
        self.assertEqual(results[0], results[1])

    def test_new_or_missing_unit_is_refused(self) -> None:
        """A unit absent from the declaration, or an empty unit, is refused."""
        rows = _synthetic_rows(4, 2)
        data = self.write("raw.csv", _csv_text(rows))
        table = read_dataset_csv(self.manifest(data), self.root)
        decl = plan_unit_split(
            "s",
            ["d00", "d01", "d02"],
            {"a": 0.5, "b": 0.5},
            unit_column="day",
            root_seed=1,
        )
        with self.assertRaises(ValueError) as ctx:
            assign_rows(table, decl)
        self.assertIn("d03", str(ctx.exception))
        blank = self.write("raw.csv", _csv_text([("a", "", "t", "1", "1")]))
        table2 = read_dataset_csv(self.manifest(blank), self.root)
        with self.assertRaises(ValueError):
            table_units(table2, "day")
        with self.assertRaises(ValueError):
            table_units(table2, "nope")

    def test_manifest_registration_and_amendment(self) -> None:
        """A split is stored with digests; amending it changes the digest."""
        data = self.write("raw.csv", _csv_text(_synthetic_rows(4, 2)))
        manifest = self.manifest(data)
        decl = plan_unit_split(
            "s", self.days(4), {"a": 0.5, "b": 0.5}, unit_column="day", root_seed=1
        )
        registered = manifest.with_split(decl)
        self.assertEqual(manifest.splits, ())
        self.assertNotEqual(manifest.digest(), registered.digest())
        with self.assertRaises(ValueError):
            registered.with_split(decl)
        with self.assertRaises(ValueError):
            registered.split("nope")
        wrong_column = plan_unit_split(
            "t", self.days(4), {"a": 0.5, "b": 0.5}, unit_column="zzz", root_seed=1
        )
        with self.assertRaises(ValueError):
            manifest.with_split(wrong_column)
        again = DatasetManifest.from_json(registered.to_json())
        self.assertEqual(again.split("s"), decl)
        part_digest = json.loads(registered.to_json())["splits"][0]["parts"][0][
            "digest"
        ]
        expected = hashlib.sha256(
            json.dumps(
                sorted(dict(decl.parts)["a"]), separators=(",", ":"), ensure_ascii=False
            ).encode()
        ).hexdigest()
        self.assertEqual(part_digest, "sha256:" + expected)

    def test_edited_split_is_detected(self) -> None:
        """Moving a unit is caught by the digests, or by the plan check."""
        data = self.write("raw.csv", _csv_text(_synthetic_rows(4, 2)))
        decl = plan_unit_split(
            "s", self.days(4), {"a": 0.5, "b": 0.5}, unit_column="day", root_seed=1
        )
        registered = self.manifest(data).with_split(decl)
        doc = json.loads(registered.to_json())
        parts = doc["splits"][0]["parts"]
        parts[0]["units"], parts[1]["units"] = parts[1]["units"], parts[0]["units"]
        with self.assertRaises(ValueError):
            DatasetManifest.from_json(json.dumps(doc))

        def canon(value: Any) -> str:
            return json.dumps(
                value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )

        # Rewrite every digest consistently: only the plan check can object.
        for part in parts:
            part["digest"] = (
                "sha256:"
                + hashlib.sha256(canon(sorted(part["units"])).encode()).hexdigest()
            )
        body = {k: v for k, v in doc.items() if k != "manifest_digest"}
        doc["manifest_digest"] = (
            "sha256:" + hashlib.sha256(canon(body).encode()).hexdigest()
        )
        forged = DatasetManifest.from_json(json.dumps(doc))
        verify_split_plan(decl)
        with self.assertRaises(ValueError):
            verify_split_plan(forged.split("s"))


class CacheKeyTests(_Base):
    """Derived-cache keys change with raw hashes, parser version and config."""

    def test_key_sensitivity(self) -> None:
        """Changed bytes, parser version or config give another key."""
        text = _csv_text(_synthetic_rows(2, 3))
        data = self.write("raw.csv", text)
        manifest = self.manifest(data)
        config = {"window": 5, "drop": ["d00"]}
        key = derived_cache_key(manifest, config)
        self.assertEqual(key, derived_cache_key(manifest, dict(config)))
        self.assertEqual(key, derived_cache_key(manifest, config, root=self.root))
        self.assertTrue(key.startswith("sha256:"))
        self.assertNotEqual(key, derived_cache_key(manifest, {**config, "window": 6}))
        newer = self.manifest(data, parser_version="2")
        self.assertNotEqual(key, derived_cache_key(newer, config))
        notes = self.manifest(data, license_note="a different note")
        self.assertEqual(key, derived_cache_key(notes, config))
        self.write("raw.csv", text.replace("d00", "d77", 1))
        self.assertNotEqual(key, derived_cache_key(manifest, config, root=self.root))
        refreshed = self.manifest((self.root / "raw.csv").read_bytes())
        self.assertNotEqual(key, derived_cache_key(refreshed, config))
        with self.assertRaises(ValueError):
            derived_cache_key(manifest, {"bad": float("inf")})

    def test_key_does_not_depend_on_file_order(self) -> None:
        """Listing the same files in another order gives the same key."""
        a = self.write("a.csv", "x\n1\n")
        b = self.write("b.csv", "x\n2\n")
        ea = RawFile("a.csv", len(a), hashlib.sha256(a).hexdigest())
        eb = RawFile("b.csv", len(b), hashlib.sha256(b).hexdigest())
        first = self.manifest(a, files=(ea, eb))
        second = self.manifest(a, files=(eb, ea))
        self.assertEqual(derived_cache_key(first, {}), derived_cache_key(second, {}))


class ReviewFixTests(_Base):
    """Cache-key coverage, parsed-value duplicates and path aliases."""

    def _small(self, columns: tuple[ColumnSpec, ...], text: str = "") -> Any:
        """Write a two-column file and return its manifest."""
        data = self.write("raw.csv", text or "id,v\nr1,0\nr2,1\n")
        return self.manifest(data, columns=columns)

    def test_key_covers_column_definitions_and_more(self) -> None:
        """Parse-changing settings change the key; descriptions do not."""
        idc = ColumnSpec("id", "text")
        base = self._small((idc, ColumnSpec("v", "float", "K")))
        cfg = {"w": 1}
        key = derived_cache_key(base, cfg)
        a = read_dataset_csv(base, self.root).column("v")
        tokens = self._small((idc, ColumnSpec("v", "float", "K", ("", "0"))))
        b = read_dataset_csv(tokens, self.root).column("v")
        self.assertNotEqual(a, b)
        variants = [
            tokens,
            self._small((idc, ColumnSpec("v", "float", "m"))),
            self._small((idc, ColumnSpec("v", "int", "K"))),
            self._small((idc, ColumnSpec("v", "float", "K", ("",), "refuse"))),
            self._small((idc, ColumnSpec("v", "float", "K")), "id,v\nr1,0\nr2,2\n"),
        ]
        for other in variants:
            with self.subTest(other=other.columns[1]):
                self.assertNotEqual(key, derived_cache_key(other, cfg))
        timed = self.manifest(
            (self.root / "raw.csv").read_bytes(),
            columns=base.columns,
            time_scale="UTC",
            epoch="e",
        )
        self.assertNotEqual(key, derived_cache_key(timed, cfg))
        decl = plan_unit_split(
            "s", ["a", "b"], {"x": 0.5, "y": 0.5}, unit_column="id", root_seed=1
        )
        self.assertNotEqual(key, derived_cache_key(base.with_split(decl), cfg))
        fmt = CsvFormat().as_dict()
        keyed = derived_cache_key(base, cfg, parse_format=fmt)
        self.assertNotEqual(key, keyed)
        other_fmt = CsvFormat(decimal=",", delimiter=";").as_dict()
        self.assertNotEqual(keyed, derived_cache_key(base, cfg, parse_format=other_fmt))
        described = self._small(
            (idc, ColumnSpec("v", "float", "K", description="now described"))
        )
        self.assertEqual(key, derived_cache_key(described, cfg))

    def test_duplicates_use_parsed_values(self) -> None:
        """Int ids 1 and 01 and float times 100 and 100.0 are repeats."""
        cols = (
            ColumnSpec("id", "int", "1"),
            ColumnSpec("t", "float", "s"),
            ColumnSpec("v", "float", "K"),
        )
        data = self.write("raw.csv", "id,t,v\n1,100,1.0\n01,100.0,2.0\n+2,1e2, 3\n")
        manifest = self.manifest(data, columns=cols)
        fmt = CsvFormat(id_column="id", key_columns=("t",))
        table = read_dataset_csv(manifest, self.root, format=fmt)
        found = {g.columns: g.records for g in table.duplicates}
        self.assertEqual(found, {("id",): (2, 3), ("t",): (2, 3, 4)})
        with self.assertRaises(ValueError):
            read_dataset_csv(manifest, self.root, format=fmt, on_duplicate="refuse")

    def test_path_aliases_and_case(self) -> None:
        """Windows-rewritten names and case variants are refused."""
        good = "0" * 64
        for bad in (
            "raw.csv.",
            "raw.csv ",
            " raw.csv",
            "...",
            "a/.. /x",
            "NUL",
            "con.txt",
            "a/COM1",
        ):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                RawFile(bad, 1, good)
        data = self.write("raw.csv", "a\n")
        entry = RawFile("raw.csv", 2, hashlib.sha256(data).hexdigest())
        with self.assertRaises(ValueError):
            self.manifest(data, files=(entry, RawFile("RAW.csv", 2, entry.sha256)))

    def test_junction_outside_root_is_refused(self) -> None:
        """A directory junction (no privilege needed on Windows) is refused."""
        if os.name != "nt":
            self.skipTest("junctions exist on Windows only")
        import subprocess

        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        (Path(outside.name) / "secret.csv").write_bytes(b"a\n1\n")
        link = self.root / "sub"
        done = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), outside.name],
            capture_output=True,
            check=False,
        )
        if done.returncode != 0:
            self.skipTest("junction creation failed")
        self.addCleanup(os.rmdir, link)
        data = (Path(outside.name) / "secret.csv").read_bytes()
        manifest = self.manifest(data, "sub/secret.csv")
        with self.assertRaises(ManifestVerificationError):
            manifest.verify(self.root)
        with self.assertRaises(ManifestVerificationError):
            manifest.read_verified(self.root)
        with self.assertRaises(ManifestVerificationError):
            derived_cache_key(manifest, {}, root=self.root)

    def test_from_json_raises_value_error_on_wrong_types(self) -> None:
        """Wrong container types give ValueError, never TypeError."""
        data = self.write("raw.csv", "a\n")
        doc = json.loads(self.manifest(data).to_json())
        for key, value in (
            ("quality_flags", []),
            ("splits", None),
            ("files", 5),
            ("columns", [5]),
            ("time_scale", None),
            ("source", []),
        ):
            with self.subTest(key=key):
                bad = dict(doc)
                bad[key] = value
                with self.assertRaises(ValueError):
                    DatasetManifest.from_json(json.dumps(bad))

    def test_strict_dates_and_small_validations(self) -> None:
        """Only YYYY-MM-DD dates, text flag keys and tuple tokens pass."""
        for bad in ("20261204", "2026-W49-5", "2026-12-4", "2026-13-01"):
            with self.subTest(date=bad), self.assertRaises(ValueError):
                SourceInfo(retrieved=bad)
        SourceInfo(retrieved="2026-12-04")
        data = self.write("raw.csv", "a\n")
        with self.assertRaises(ValueError):
            self.manifest(data, quality_flags={0: "good"})
        with self.assertRaises(ValueError):
            ColumnSpec("v", "float", "K", "NA")  # type: ignore[arg-type]

    def test_dropped_rows_block_the_batch_and_extreme_cells_are_invalid(self) -> None:
        """Malformed rows, huge ints and underflow are never silent."""
        text = "id,day,stamp,temp,count\nr1,d,t,1.0,1\nr2,d,t\nr3,d,t,1e-400,2\n"
        data = self.write("raw.csv", text)
        table = read_dataset_csv(
            self.manifest(data),
            self.root,
            format=CsvFormat(id_column="id"),
            on_invalid="report",
        )
        self.assertEqual(table.rejected_rows, 1)
        self.assertEqual(
            table.invalid[-1].reason, "a nonzero number underflows to zero"
        )
        with self.assertRaises(ValueError):
            table.to_observation_batch("count", batch_id="b")
        huge = "9" * 5000
        data = self.write("raw.csv", f"id,day,stamp,temp,count\nr1,d,t,0.0,{huge}\n")
        table = read_dataset_csv(self.manifest(data), self.root, on_invalid="report")
        self.assertEqual(table.invalid[0].reason, "integer has too many digits")
        self.assertEqual(table.column("temp"), (0.0,))


class PublicSurfaceTests(unittest.TestCase):
    """Exports and import hygiene."""

    def test_names_are_exported(self) -> None:
        """New public names are in the package __all__."""
        for name in (
            "DatasetManifest",
            "RawFile",
            "read_dataset_csv",
            "plan_unit_split",
            "derived_cache_key",
            "SplitDeclaration",
        ):
            self.assertIn(name, measurement.__all__)

    def test_no_third_party_import(self) -> None:
        """The new modules import only the standard library and uncertis."""
        import ast

        stdlib = {
            "__future__",
            "hashlib",
            "json",
            "math",
            "os",
            "re",
            "dataclasses",
            "collections",
            "datetime",
            "pathlib",
            "types",
            "typing",
            "fractions",
        }
        for name in ("dataset_manifest", "dataset_csv", "dataset_splits"):
            path = Path(measurement.__file__).parent / "data" / f"{name}.py"
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    roots = [node.module.split(".")[0]]
                else:
                    continue
                for root in roots:
                    self.assertIn(root, stdlib | {"uncertis"}, f"{name}: {root}")


if __name__ == "__main__":
    unittest.main()
