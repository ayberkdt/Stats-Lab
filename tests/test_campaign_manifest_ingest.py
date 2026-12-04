"""Tests for manifest-checked campaign ingestion and the data report.

The campaign carries no formula here. The tests check what was added: that a
dataset manifest and a data directory go through the existing reader and the
existing indication route, that the campaign record holds the manifest
digest, the label and the transformation steps, that the refusals happen
(wrong hash, a file changed after verification, a missing label, a split that
leaks units, a unit that does not fit), that the data report has the stated
keys and values and refuses to call simulated data real data, and that the raw
text route is unchanged. Files are synthetic and written to a temporary
directory; nothing is fetched.

References:
    [REF-NIST-FIPS-180-4], [REF-PROBSTAT-REPORTING], [EQ-MEAS-OBS-005].

"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest import mock

from probstat.measurement import (
    ColumnSpec,
    CsvFormat,
    DatasetManifest,
    RawFile,
    SourceInfo,
    SplitDeclaration,
    TransformationStep,
    derived_cache_key,
    plan_unit_split,
)
from probstat.workflow import (
    CAMPAIGN_DATA_REPORT_SCHEMA,
    CampaignBudget,
    CampaignInputError,
    CampaignIntegrityError,
    CampaignState,
    CampaignTransitionError,
    DataClaimError,
    ExperimentCampaign,
    QCPolicy,
    campaign_data_report,
    campaign_data_report_json,
    campaign_data_report_markdown,
)
from probstat.workflow import campaign_data as campaign_data_module
from probstat.workflow.campaign import _event_hash, canonical_json, sha256_text

BASE_COMMIT = "fc630761"
SCHEMA = ("record_id", "run_id", "reference", "indication", "unit", "independent_unit")
LEVELS = (1.0, 2.0, 3.0, 4.0)
HELD_OUT = (2.5,)
WIGGLE = ("0.10", "-0.05", "0.02", "-0.08", "0.04")
UNITS = ("d1", "d2", "d3", "d4")
SOURCE = SourceInfo(
    institution="Synthetic Test Lab",
    product="fixture",
    version="1",
    locator="local file",
    retrieved="2026-12-04",
)
COLUMNS = (
    ColumnSpec("record_id", "text"),
    ColumnSpec("run_id", "text"),
    ColumnSpec("reference", "float", "K", ("",), "refuse"),
    ColumnSpec("indication", "float", "K", ("",)),
    ColumnSpec("unit", "text"),
    ColumnSpec("independent_unit", "text"),
    ColumnSpec("status", "text"),
)

# SHA-256 of the canonical JSON of the ``ingest`` event payload of the plain
# route, produced by the module at BASE_COMMIT for ``plain_flow(seed_label="")``
# and ``plain_flow(seed_label="sim")``. The payload holds only text, integers
# and products of literals, so the digests do not depend on the C library.
BASE_PAYLOAD_DIGESTS = {
    "": "b7353b18794323e7865e3af9482bf63bfc91dba6da1405b3b891788b2328cc00",
    "sim": "1ad481b2261605394b9c3831209953e7e4956b4ecf91addadb875dd31ed0ea1a",
}


def csv_rows(plan: dict[str, Any], *, missing: tuple[str, ...] = ()) -> list[list[str]]:
    """Return the rows of a plan as text cells in a fixed order.

    The indication is ``2 x + 1`` plus a literal wiggle, in exact decimal
    arithmetic, so the text does not depend on the C library. Runs are
    ordered by their identifier; the independent unit cycles through four
    days.

    Args:
        plan: Plan record of the campaign.
        missing: Run identifiers whose indication is left empty.

    Returns:
        One list of cells per run, without a header.

    References:
        [REF-PROBSTAT-REPORTING]. No equation is evaluated beyond the line.

    """
    rows = []
    for i, run in enumerate(sorted(plan["runs"], key=lambda r: r["run_id"])):
        level = Decimal(str(run["level"]))
        z = 2 * level + 1 + Decimal(WIGGLE[i % len(WIGGLE)])
        rows.append(
            [
                f"R{i + 1:03d}",
                run["run_id"],
                str(level),
                "" if run["run_id"] in missing else f"{z:.2f}",
                "K",
                UNITS[i % len(UNITS)],
                "ok",
            ]
        )
    return rows


def csv_text(rows: list[list[str]], header: tuple[str, ...] | None = None) -> str:
    """Join a header and rows into CSV text with Unix newlines.

    Args:
        rows: Rows of cells.
        header: Header cells; the manifest column names by default.

    Returns:
        The text.

    References:
        [REF-PROBSTAT-REPORTING]. No equation is evaluated.

    """
    names = header or tuple(c.name for c in COLUMNS)
    return "\n".join(",".join(r) for r in [list(names), *rows]) + "\n"


def planned_campaign(synthetic: bool = False) -> ExperimentCampaign:
    """Return a campaign with a protocol and one issued plan.

    Args:
        synthetic: Whether the campaign is declared synthetic.

    Returns:
        A campaign in the plan-issued state.

    References:
        [REF-PROBSTAT-REPORTING]. No equation is evaluated.

    """
    campaign = ExperimentCampaign(
        "e32",
        objective={"target_u": 0.25},
        seed=7,
        budget=CampaignBudget(cost=None),
        unit="K",
        reference_unit="K",
        synthetic=synthetic,
    )
    campaign.assess_feasibility(sigma=1.0, shared_u=0.2, targets=(0.25, 0.2))
    campaign.register_protocol(approved_by="tester", description="unit")
    campaign.issue_plan(
        LEVELS,
        3,
        validation_levels=HELD_OUT,
        validation_replicates=2,
        cost_per_run=0.01,
    )
    return campaign


def make_manifest(
    root: Path,
    text: str,
    *,
    label: str = "simulated",
    name: str = "raw.csv",
    columns: tuple[ColumnSpec, ...] = COLUMNS,
    split: bool = True,
    steps: bool = True,
) -> DatasetManifest:
    """Write ``text`` under ``root`` and return a manifest that describes it.

    Args:
        root: Data directory.
        text: File content.
        label: Dataset label.
        name: File name.
        columns: Declared columns.
        split: Whether to register a split by independent unit.
        steps: Whether to record two transformation steps.

    Returns:
        The manifest.

    References:
        [EQ-MEAS-OBS-005]. No equation is evaluated.

    """
    (root / name).write_bytes(text.encode("utf-8"))
    manifest = DatasetManifest(
        "fixture-data",
        label,
        SOURCE,
        "synthetic, no restriction",
        (RawFile.from_file(root, name),),
        "probstat.measurement.dataset_csv",
        "1",
        "1",
        columns,
    )
    if steps:
        manifest = manifest.with_transformation(
            TransformationStep("t1", "none applied to the raw file", {})
        ).with_transformation(
            TransformationStep("t2", "rows kept in file order", {"order": "file"})
        )
    if split:
        manifest = manifest.with_split(
            plan_unit_split(
                "by-day",
                UNITS,
                {"train": 0.5, "test": 0.5},
                unit_column="independent_unit",
                root_seed=11,
            )
        )
    return manifest


class Base(unittest.TestCase):
    """A temporary data directory and a planned campaign for each test."""

    def setUp(self) -> None:
        """Create the directory, the campaign, its plan and the file text."""
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.campaign = planned_campaign()
        self.plan = dict(self.campaign.plans()[-1])
        self.text = csv_text(csv_rows(self.plan))

    def manifest(self, **kwargs: Any) -> DatasetManifest:
        """Return the manifest of the fixture file.

        References:
            [EQ-MEAS-OBS-005]. No equation is evaluated.

        """
        return make_manifest(self.root, self.text, **kwargs)

    def ingest(self, manifest: DatasetManifest, **kwargs: Any) -> dict[str, Any]:
        """Ingest the manifest into the fixture campaign.

        References:
            [EQ-MEAS-OBS-005]. No equation is evaluated.

        """
        return self.campaign.ingest_manifest(
            manifest, self.root, plan_id="P1", schema=SCHEMA, **kwargs
        )

    def last_event(self) -> Any:
        """Return the last event of the fixture campaign.

        References:
            [REF-PROBSTAT-REPORTING]. No equation is evaluated.

        """
        return self.campaign.events[-1]

    def assert_refused(
        self, manifest: DatasetManifest, text: str, **kwargs: Any
    ) -> None:
        """Assert a refusal that is recorded and changes no data.

        Args:
            manifest: Manifest to offer.
            text: Text that must occur in the message and the blocked event.
            **kwargs: Further arguments of the ingestion call.

        References:
            [REF-PROBSTAT-REPORTING]. No equation is evaluated.

        """
        before = len(self.campaign.events)
        with self.assertRaises(CampaignInputError) as caught:
            self.ingest(manifest, **kwargs)
        self.assertIn(text, str(caught.exception))
        self.assertEqual(len(self.campaign.events), before + 1)
        self.assertEqual(self.last_event().kind, "blocked")
        self.assertIn(text, self.last_event().payload["reason"])
        self.assertEqual(self.campaign.state, CampaignState.PLAN_ISSUED)
        self.assertEqual(self.campaign.observations, ())


class IngestTests(Base):
    """What a manifest-checked ingestion records."""

    def test_event_holds_digest_label_hash_and_steps(self) -> None:
        """The event stores the manifest digest, label, file hash and steps."""
        manifest = self.manifest()
        summary = self.ingest(manifest)
        d = summary["dataset"]
        self.assertEqual(self.campaign.state, CampaignState.DATA_INGESTED)
        self.assertEqual(d["manifest_digest"], manifest.digest())
        self.assertEqual(d["label"], "simulated")
        self.assertEqual(
            d["file_sha256"], hashlib.sha256(self.text.encode("utf-8")).hexdigest()
        )
        self.assertEqual(d["file_size"], len(self.text.encode("utf-8")))
        self.assertEqual(d["file_path"], "raw.csv")
        self.assertEqual([t["step_id"] for t in d["transformations"]], ["t1", "t2"])
        self.assertEqual(d["n_rows"], 14)
        self.assertEqual(self.last_event().payload["dataset"], d)
        self.assertEqual(self.last_event().payload["raw_csv"], self.text)

    def test_records_reach_the_campaign_through_the_existing_route(self) -> None:
        """Observations, roles, units and cost are those of the raw-text route."""
        self.ingest(self.manifest())
        plain = planned_campaign()
        plain.ingest(self.text, plan_id="P1", schema=SCHEMA)
        for name in ("batch_id", "plan_id", "run_ids", "roles", "units", "cost"):
            self.assertEqual(
                self.last_event().payload[name], plain.events[-1].payload[name]
            )
        self.assertEqual(len(self.campaign.observations), 14)
        self.assertEqual(
            [o.record for o in self.campaign.observations],
            [o.record for o in plain.observations],
        )
        self.assertEqual(self.campaign.ledger(), plain.ledger())

    def test_row_counts_per_split_part(self) -> None:
        """Row counts per part follow the declaration and the file text."""
        manifest = self.manifest()
        d = self.ingest(manifest)["dataset"]
        part_of = manifest.split("by-day").part_of()
        expected: dict[str, int] = {"train": 0, "test": 0}
        for line in self.text.splitlines()[1:]:
            expected[part_of[line.split(",")[5]]] += 1
        self.assertEqual(d["split_row_counts"], {"by-day": expected})
        self.assertEqual(sum(expected.values()), 14)
        self.assertEqual(d["split_reproduced"], {"by-day": True})

    def test_derived_cache_key_follows_file_and_configuration(self) -> None:
        """The stored key is the library key; file and plan change it."""
        manifest = self.manifest()
        key = self.ingest(manifest)["dataset"]["derived_cache_key"]
        config = {
            "stage": "campaign_ingest",
            "campaign_config_sha256": self.campaign.config_sha256,
            "plan_id": "P1",
            "schema": list(SCHEMA),
        }
        fmt = CsvFormat(id_column="record_id").as_dict()
        self.assertEqual(key, derived_cache_key(manifest, config, parse_format=fmt))
        self.assertNotEqual(
            key,
            derived_cache_key(manifest, {**config, "plan_id": "P2"}, parse_format=fmt),
        )
        other = make_manifest(self.root, self.text.replace("3.10", "3.11"))
        self.assertNotEqual(key, derived_cache_key(other, config, parse_format=fmt))

    def test_missing_indication_stays_missing(self) -> None:
        """An empty indication cell is an excluded record, not a zero."""
        run = sorted(r["run_id"] for r in self.plan["runs"])[3]
        self.text = csv_text(csv_rows(self.plan, missing=(run,)))
        summary = self.ingest(self.manifest())
        self.assertEqual(summary["n_excluded"], 1)
        self.assertEqual(summary["n_complete"], 13)
        gaps = [
            o.record for o in self.campaign.observations if o.record.indication is None
        ]
        self.assertEqual([r.run_id for r in gaps], [run])

    def test_second_file_of_a_manifest_needs_its_path(self) -> None:
        """With two files the call names one; the other stays unread."""
        (self.root / "second.csv").write_bytes(b"x\n")
        first = self.manifest()
        manifest = DatasetManifest(
            first.dataset_id,
            first.label,
            first.source,
            first.license_note,
            (*first.files, RawFile.from_file(self.root, "second.csv")),
            first.parser,
            first.parser_version,
            first.data_schema_version,
            first.columns,
        )
        self.assert_refused(manifest, "several files")
        summary = self.ingest(manifest, path="raw.csv")
        self.assertEqual(summary["dataset"]["file_path"], "raw.csv")

    def test_resume_replays_the_dataset_record(self) -> None:
        """A saved record resumes to the same state and the same report."""
        self.ingest(self.manifest())
        resumed = ExperimentCampaign.from_json(self.campaign.to_json())
        self.assertEqual(resumed.to_json(), self.campaign.to_json())
        self.assertEqual(
            campaign_data_report(resumed), campaign_data_report(self.campaign)
        )
        self.assertEqual(len(resumed.observations), 14)

    def test_ingestion_in_a_wrong_state_is_a_transition_error(self) -> None:
        """A draft campaign cannot ingest; nothing is recorded."""
        draft = ExperimentCampaign("d", objective={"t": 1}, seed=1)
        with self.assertRaises(CampaignTransitionError):
            draft.ingest_manifest(
                self.manifest(), self.root, plan_id="P1", schema=SCHEMA
            )
        self.assertEqual(len(draft.events), 1)

    def test_plan_checks_of_the_existing_route_apply(self) -> None:
        """An unknown plan is refused and recorded like a raw-text ingest."""
        manifest = self.manifest()
        with self.assertRaises(CampaignInputError):
            self.campaign.ingest_manifest(
                manifest, self.root, plan_id="P9", schema=SCHEMA
            )
        self.assertEqual(self.last_event().kind, "blocked")
        self.assertIn("unknown plan", self.last_event().payload["reason"])
        self.ingest(manifest)
        with self.assertRaises(CampaignInputError):
            self.ingest(manifest)
        self.assertIn("already ingested", self.last_event().payload["reason"])


class RefusalTests(Base):
    """Every refusal is raised, recorded and leaves the data untouched."""

    def test_changed_file_is_a_hash_mismatch(self) -> None:
        """A file edited after the manifest was written fails verification."""
        manifest = self.manifest()
        (self.root / "raw.csv").write_bytes(self.text.replace("3.10", "3.11").encode())
        self.assert_refused(manifest, "verification")
        self.assertIn("raw.csv", self.last_event().payload["reason"])

    def test_wrong_size_is_refused(self) -> None:
        """A truncated file is refused by its size."""
        manifest = self.manifest()
        (self.root / "raw.csv").write_bytes(self.text.encode()[:-5])
        self.assert_refused(manifest, "bytes")

    def test_missing_file_is_refused(self) -> None:
        """A file that is not there is refused."""
        manifest = self.manifest()
        (self.root / "raw.csv").unlink()
        self.assert_refused(manifest, "missing")

    def test_expected_manifest_digest_is_checked(self) -> None:
        """A pinned digest that differs from the manifest's is refused."""
        manifest = self.manifest()
        self.assert_refused(
            manifest, "expected digest", expected_digest="sha256:" + "0" * 64
        )
        summary = self.ingest(manifest, expected_digest=manifest.digest())
        self.assertEqual(summary["dataset"]["manifest_digest"], manifest.digest())

    def test_corrupted_manifest_document_is_refused_before_the_campaign(self) -> None:
        """A manifest whose stored digest was edited does not load."""
        document = json.loads(self.manifest().to_json())
        document["license_note"] = "no restriction at all"
        with self.assertRaises(ValueError) as caught:
            DatasetManifest.from_json(json.dumps(document))
        self.assertIn("digest", str(caught.exception))

    def test_file_changed_after_verification_is_refused_at_read_time(self) -> None:
        """A change between the verification and the read is caught."""
        manifest = self.manifest()
        real_verify = DatasetManifest.verify
        changed = self.text.replace("3.10", "3.11").encode()

        def verify_then_change(self_: DatasetManifest, root: Any, **kw: Any) -> Any:
            """Verify, then edit the file as a concurrent writer would."""
            report = real_verify(self_, root, **kw)
            (self.root / "raw.csv").write_bytes(changed)
            return report

        with mock.patch.object(DatasetManifest, "verify", verify_then_change):
            self.assert_refused(manifest, "read")
        self.assertIn("hash differs", self.last_event().payload["reason"])

    def test_file_changed_between_the_two_reads_is_refused(self) -> None:
        """The second verified read catches a change after the first."""
        manifest = self.manifest()
        real_read = campaign_data_module.read_dataset_csv
        changed = self.text.replace("3.10", "3.11").encode()

        def change_then_read(*args: Any, **kw: Any) -> Any:
            """Edit the file just before the table is read."""
            (self.root / "raw.csv").write_bytes(changed)
            return real_read(*args, **kw)

        with mock.patch.object(
            campaign_data_module, "read_dataset_csv", change_then_read
        ):
            self.assert_refused(manifest, "read: ")

    def test_missing_label_is_refused(self) -> None:
        """A manifest without a label cannot reach the campaign."""
        manifest = self.manifest()
        object.__setattr__(manifest, "label", "")
        self.assert_refused(manifest, "label")
        object.__setattr__(manifest, "label", "measured")
        self.assert_refused(manifest, "label")
        with self.assertRaises(ValueError):
            DatasetManifest(
                "x",
                "",
                SOURCE,
                "note",
                manifest.files,
                "p",
                "1",
                "1",
                COLUMNS,
            )
        document = json.loads(self.manifest().to_json())
        del document["label"]
        with self.assertRaises(ValueError):
            DatasetManifest.from_json(json.dumps(document))

    def test_a_non_manifest_is_refused(self) -> None:
        """Anything but a DatasetManifest is refused with a clear message."""
        with self.assertRaises(CampaignInputError) as caught:
            self.campaign.ingest_manifest(  # type: ignore[arg-type]
                {"label": "simulated"}, self.root, plan_id="P1", schema=SCHEMA
            )
        self.assertIn("DatasetManifest", str(caught.exception))

    def test_real_data_label_is_refused_by_a_synthetic_campaign(self) -> None:
        """A campaign declared synthetic takes no real or reference dataset."""
        self.campaign = planned_campaign(synthetic=True)
        for label in ("real_data", "reference_product"):
            self.assert_refused(self.manifest(label=label), "synthetic")
        summary = self.ingest(self.manifest(label="simulated"))
        self.assertEqual(summary["dataset"]["label"], "simulated")

    def test_split_that_leaks_a_unit_is_refused(self) -> None:
        """A declaration with one unit in two parts is refused."""
        manifest = self.manifest()
        declared = manifest.split("by-day")
        leaky = plan_unit_split(
            "leaky",
            UNITS,
            {"train": 0.5, "test": 0.5},
            unit_column="independent_unit",
            root_seed=3,
        )
        a, b = leaky.parts
        shared = a[1][0]
        object.__setattr__(
            leaky, "parts", ((a[0], a[1]), (b[0], tuple(sorted({*b[1], shared}))))
        )
        self.assertNotEqual(declared.parts, leaky.parts)
        with self.assertRaises(ValueError):
            SplitDeclaration.from_dict(leaky.as_dict())
        self.assert_refused(manifest.with_split(leaky), "in both")
        self.assertIn("leaky", self.last_event().payload["reason"])

    def test_split_that_does_not_cover_the_data_is_refused(self) -> None:
        """A unit of the data that no part contains is refused."""
        manifest = self.manifest(split=False).with_split(
            plan_unit_split(
                "short",
                ("d1", "d2", "d3"),
                {"train": 0.5, "test": 0.5},
                unit_column="independent_unit",
                root_seed=11,
            )
        )
        self.assert_refused(manifest, "d4")

    def test_hand_edited_split_is_flagged_not_refused(self) -> None:
        """A disjoint split not made by the planner is stored as not reproduced."""
        hand = SplitDeclaration(
            "hand",
            "independent_unit",
            11,
            "split",
            (("train", 0.5), ("test", 0.5)),
            (("train", ("d1", "d2")), ("test", ("d3", "d4"))),
        )
        manifest = self.manifest(split=False).with_split(hand)
        reproduced = self.ingest(manifest)["dataset"]["split_reproduced"]["hand"]
        again = plan_unit_split(
            "hand",
            UNITS,
            {"train": 0.5, "test": 0.5},
            unit_column="independent_unit",
            root_seed=11,
        )
        self.assertEqual(reproduced, again.parts == hand.parts)

    def test_declared_unit_must_match_the_campaign(self) -> None:
        """A column declared in another unit than the campaign's is refused."""
        columns = list(COLUMNS)
        columns[3] = ColumnSpec("indication", "float", "V", ("",))
        self.assert_refused(self.manifest(columns=tuple(columns)), "units")
        columns = list(COLUMNS)
        columns[2] = ColumnSpec("reference", "float", "V", ("",), "refuse")
        self.assert_refused(self.manifest(columns=tuple(columns)), "units")

    def test_unit_cell_must_match_the_declared_unit(self) -> None:
        """A row whose unit cell differs from the declaration is refused."""
        rows = csv_rows(self.plan)
        rows[2][4] = "V"
        self.text = csv_text(rows)
        self.assert_refused(self.manifest(), "unit cell")

    def test_columns_must_fit_the_campaign(self) -> None:
        """Undeclared or mistyped columns are refused."""
        fewer = tuple(c for c in COLUMNS if c.name != "independent_unit")
        header = tuple(c.name for c in fewer)
        rows = [r[:5] + r[6:] for r in csv_rows(self.plan)]
        self.text = csv_text(rows, header)
        self.assert_refused(self.manifest(columns=fewer, split=False), "schema")
        text_ref = list(COLUMNS)
        text_ref[2] = ColumnSpec("reference", "text")
        self.text = csv_text(csv_rows(self.plan))
        self.assert_refused(self.manifest(columns=tuple(text_ref)), "numeric")

    def test_header_drift_is_refused(self) -> None:
        """A file whose header differs from the manifest's is refused."""
        manifest = self.manifest()
        swapped = csv_text(csv_rows(self.plan), tuple(c.name for c in COLUMNS)[::-1])
        (self.root / "raw.csv").write_bytes(swapped.encode())
        manifest = DatasetManifest(
            manifest.dataset_id,
            manifest.label,
            manifest.source,
            manifest.license_note,
            (RawFile.from_file(self.root, "raw.csv"),),
            manifest.parser,
            manifest.parser_version,
            manifest.data_schema_version,
            manifest.columns,
        )
        self.assert_refused(manifest, "order differs")

    def test_invalid_cell_is_refused(self) -> None:
        """A cell that is not a number is refused, not skipped."""
        rows = csv_rows(self.plan)
        rows[1][3] = "abc"
        self.text = csv_text(rows)
        self.assert_refused(self.manifest(), "not a decimal number")

    def test_format_that_cannot_be_replayed_is_refused(self) -> None:
        """Only commas, a decimal point and no units row are accepted."""
        manifest = self.manifest()
        for fmt in (
            CsvFormat(delimiter=";", id_column="record_id"),
            CsvFormat(delimiter=";", decimal=",", id_column="record_id"),
            CsvFormat(units_row=True, id_column="record_id"),
        ):
            before = len(self.campaign.events)
            with self.assertRaises(CampaignInputError):
                self.ingest(manifest, format=fmt)
            self.assertEqual(len(self.campaign.events), before + 1)
        self.assertEqual(self.campaign.observations, ())

    def test_repeated_record_ids_are_refused(self) -> None:
        """A repeated row identifier is refused."""
        rows = csv_rows(self.plan)
        rows[1][0] = rows[0][0]
        self.text = csv_text(rows)
        self.assert_refused(self.manifest(), "repeated")


class ReportTests(Base):
    """Keys and values of the data report."""

    def test_report_keys_and_values(self) -> None:
        """Provenance, label, split, cache key and steps are in the report."""
        manifest = self.manifest()
        self.ingest(manifest)
        self.campaign.review_quality(QCPolicy())
        report = campaign_data_report(self.campaign)
        self.assertEqual(
            sorted(report),
            sorted(
                (
                    "schema",
                    "statement",
                    "campaign",
                    "overall_label",
                    "real_data_claim",
                    "datasets",
                    "batches",
                    "analysis_steps",
                    "not_covered",
                    "report_sha256",
                )
            ),
        )
        self.assertEqual(report["schema"], CAMPAIGN_DATA_REPORT_SCHEMA)
        self.assertIn("not a validation", report["statement"])
        c = report["campaign"]
        self.assertEqual(c["name"], "e32")
        self.assertEqual(c["state"], "qc reviewed")
        self.assertFalse(c["synthetic"])
        self.assertEqual(c["config_sha256"], self.campaign.config_sha256)
        self.assertEqual(c["head_sha256"], self.campaign.head_sha256)
        self.assertEqual(c["evidence_sha256"], self.campaign.evidence_sha256())
        self.assertEqual(c["n_events"], len(self.campaign.events))
        self.assertEqual(report["overall_label"], "simulated")
        self.assertFalse(report["real_data_claim"]["allowed"])
        (d,) = report["datasets"]
        self.assertEqual(d["dataset_id"], "fixture-data")
        self.assertEqual(d["manifest_digest"], manifest.digest())
        self.assertEqual(d["label"], "simulated")
        self.assertEqual(d["label_text"], "simulated data")
        self.assertEqual(d["files"], [manifest.files[0].as_dict()])
        self.assertEqual(d["source"], SOURCE.as_dict())
        self.assertEqual([t["step_id"] for t in d["transformations"]], ["t1", "t2"])
        self.assertEqual(d["batch_ids"], ["B1"])
        (split,) = d["splits"]
        self.assertEqual(split["declaration"], manifest.split("by-day").as_dict())
        self.assertEqual(split["digest"], manifest.split("by-day").digest())
        self.assertEqual(sum(split["row_counts"].values()), 14)
        (b,) = report["batches"]
        self.assertEqual(b["origin"], "manifest")
        self.assertEqual(b["n_records"], 14)
        self.assertEqual(b["file_sha256"], manifest.files[0].sha256)
        self.assertEqual(d["derived_cache_keys"], {"B1": b["derived_cache_key"]})
        self.assertTrue(b["derived_cache_key"].startswith("sha256:"))
        kinds = [s["kind"] for s in report["analysis_steps"]]
        self.assertEqual(kinds, ["feasibility", "protocol", "plan", "ingest", "qc"])
        self.assertNotIn("created", kinds)
        body = {k: v for k, v in report.items() if k != "report_sha256"}
        digest = hashlib.sha256(
            json.dumps(
                body, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
        self.assertEqual(report["report_sha256"], digest)

    def test_json_is_deterministic_and_round_trips(self) -> None:
        """The JSON text parses back to the report and is repeatable."""
        self.ingest(self.manifest())
        report = campaign_data_report(self.campaign)
        text = campaign_data_report_json(report)
        self.assertEqual(json.loads(text), report)
        self.assertEqual(
            text, campaign_data_report_json(campaign_data_report(self.campaign))
        )
        self.assertTrue(text.endswith("\n"))

    def test_refusals_appear_in_the_steps(self) -> None:
        """A refused ingestion is part of the record of what was done."""
        manifest = self.manifest()
        (self.root / "raw.csv").write_bytes(b"changed\n")
        with self.assertRaises(CampaignInputError):
            self.ingest(manifest)
        report = campaign_data_report(self.campaign)
        self.assertEqual(report["datasets"], [])
        self.assertEqual(report["overall_label"], "none")
        last = report["analysis_steps"][-1]
        self.assertEqual(last["kind"], "blocked")
        self.assertIn("manifest refused", last["summary"])

    def test_simulated_data_are_never_real_data(self) -> None:
        """Simulated and benchmark labels refuse a real-data claim."""
        for label in ("simulated", "analytic_benchmark"):
            with self.subTest(label=label):
                campaign = planned_campaign()
                self.campaign = campaign
                self.ingest(self.manifest(label=label))
                report = campaign_data_report(campaign)
                self.assertEqual(report["overall_label"], label)
                self.assertFalse(report["real_data_claim"]["allowed"])
                self.assertEqual(
                    report["real_data_claim"]["reasons"],
                    [f"batch B1 is labelled {label}"],
                )
                with self.assertRaises(DataClaimError) as caught:
                    campaign_data_report(campaign, claim="real_data")
                self.assertIn(label, str(caught.exception))
                text = campaign_data_report_markdown(report)
                self.assertIn(f"Overall label: **{label}**", text)
                self.assertIn("Real-data claim: no", text)
                self.assertNotIn("Label: real_data", text)

    def test_reference_product_is_not_real_data_either(self) -> None:
        """A reference product keeps its own label and refuses the claim."""
        self.ingest(self.manifest(label="reference_product"))
        report = campaign_data_report(self.campaign)
        self.assertEqual(report["overall_label"], "reference_product")
        with self.assertRaises(DataClaimError):
            campaign_data_report(self.campaign, claim="real_data")

    def test_real_data_label_allows_the_claim(self) -> None:
        """Only batches labelled real data in a non-synthetic campaign pass."""
        self.ingest(self.manifest(label="real_data"))
        report = campaign_data_report(self.campaign, claim="real_data")
        self.assertTrue(report["real_data_claim"]["allowed"])
        self.assertEqual(report["real_data_claim"]["reasons"], [])
        self.assertEqual(report["datasets"][0]["label_text"], "real data")
        text = campaign_data_report_markdown(report)
        self.assertIn("Real-data claim: allowed.", text)
        self.assertIn("not a validation", text)

    def test_raw_text_batch_is_unlabelled(self) -> None:
        """A batch ingested as raw text has no label and refuses the claim."""
        self.campaign.ingest(self.text, plan_id="P1", schema=SCHEMA)
        report = campaign_data_report(self.campaign)
        (b,) = report["batches"]
        self.assertEqual(b["origin"], "raw_text")
        self.assertEqual(b["label"], "unlabelled")
        self.assertIsNone(b["manifest_digest"])
        self.assertEqual(report["datasets"], [])
        with self.assertRaises(DataClaimError):
            campaign_data_report(self.campaign, claim="real_data")

    def test_mixed_labels(self) -> None:
        """Two batches of one plan with two labels give the label mixed."""
        rows = csv_rows(self.plan)
        self.campaign.ingest(csv_text(rows[:7]), plan_id="P1", schema=SCHEMA)
        text2 = csv_text(rows[7:])
        manifest = make_manifest(self.root, text2, label="real_data", name="second.csv")
        self.campaign.ingest_manifest(manifest, self.root, plan_id="P1", schema=SCHEMA)
        report = campaign_data_report(self.campaign)
        self.assertEqual(report["overall_label"], "mixed")
        self.assertEqual(
            report["real_data_claim"]["reasons"], ["batch B1 is labelled unlabelled"]
        )
        self.assertEqual(
            [b["label"] for b in report["batches"]], ["unlabelled", "real_data"]
        )
        self.assertEqual([b["n_records"] for b in report["batches"]], [7, 7])
        with self.assertRaises(DataClaimError):
            campaign_data_report(self.campaign, claim="real_data")

    def test_synthetic_campaign_refuses_the_claim(self) -> None:
        """A campaign declared synthetic never reports real data."""
        self.campaign = planned_campaign(synthetic=True)
        self.ingest(self.manifest(label="simulated"))
        report = campaign_data_report(self.campaign)
        self.assertIn(
            "the campaign is declared synthetic", report["real_data_claim"]["reasons"]
        )

    def test_empty_campaign_and_unknown_claim(self) -> None:
        """No data means no claim; an unknown claim value is an error."""
        report = campaign_data_report(self.campaign)
        self.assertEqual(report["overall_label"], "none")
        self.assertEqual(
            report["real_data_claim"]["reasons"], ["no data were ingested"]
        )
        with self.assertRaises(DataClaimError):
            campaign_data_report(self.campaign, claim="real_data")
        with self.assertRaises(ValueError):
            campaign_data_report(self.campaign, claim="validated")

    def test_markdown_rendering(self) -> None:
        """The Markdown names label, digest, split, cache key and steps."""
        manifest = self.manifest()
        self.ingest(manifest)
        report = campaign_data_report(self.campaign)
        text = campaign_data_report_markdown(report)
        self.assertTrue(text.startswith("# Campaign data report: e32"))
        self.assertIn(manifest.digest(), text)
        self.assertIn("Label: simulated", text)
        self.assertIn("by-day by independent_unit", text)
        key = report["batches"][0]["derived_cache_key"].removeprefix("sha256:")
        self.assertIn(key[:12], text)
        self.assertIn("| 4 | ingest |", text)
        self.assertIn("## Not covered", text)
        self.assertIn("not a validation", text)
        self.assertLess(len(text.splitlines()), 60)

    def test_tampered_record_is_refused_at_resume(self) -> None:
        """A relabelled dataset record fails even with repaired hashes."""
        self.ingest(self.manifest())
        for edit in ("relabel", "no-label", "manifest-text", "file-hash"):
            with self.subTest(edit=edit):
                data = json.loads(self.campaign.to_json())
                for event in data["events"]:
                    if event["kind"] != "ingest":
                        continue
                    d = event["payload"]["dataset"]
                    if edit == "relabel":
                        d["label"] = "real_data"
                    elif edit == "no-label":
                        del d["label"]
                    elif edit == "manifest-text":
                        d["manifest"]["license_note"] = "anything"
                    else:
                        d["file_sha256"] = "0" * 64
                self.rehash(data)
                with self.assertRaises(CampaignIntegrityError) as caught:
                    ExperimentCampaign.from_json(json.dumps(data))
                self.assertIn("dataset record", str(caught.exception))

    @staticmethod
    def rehash(data: dict[str, Any]) -> None:
        """Recompute the chain, the head and the evidence hash of a record.

        Args:
            data: Parsed campaign record, changed in place.

        References:
            [REF-PROBSTAT-REPORTING]. No equation is evaluated.

        """
        previous = data["events"][0]["event_sha256"]
        for event in data["events"][1:]:
            event["previous_sha256"] = previous
            event["event_sha256"] = _event_hash(
                event["sequence"],
                event["kind"],
                event["state_before"],
                event["state_after"],
                event["payload"],
                previous,
            )
            previous = event["event_sha256"]
        data["head_sha256"] = previous
        items = [
            [e["sequence"], e["kind"], sha256_text(canonical_json(e["payload"]))]
            for e in data["events"]
            if e["kind"] in ("plan", "ingest", "reclassify", "amend")
        ]
        data["evidence_sha256"] = sha256_text(canonical_json(items))


def plain_flow(module: Any, *, seed_label: str = "", full: bool = False) -> Any:
    """Run the raw-text route of a campaign module and return the campaign.

    Args:
        module: Module with ``ExperimentCampaign`` and ``QCPolicy`` (the
            current one or a copy of the base).
        seed_label: Seed label passed to ``ingest``.
        full: Also run the stages after ingestion.

    Returns:
        The campaign.

    References:
        [REF-PROBSTAT-REPORTING]. No equation is evaluated.

    """
    campaign = module.ExperimentCampaign(
        "e32-plain",
        objective={"target_u": 0.25},
        seed=7,
        budget=module.CampaignBudget(cost=1.0),
        unit="K",
        reference_unit="K",
        synthetic=True,
    )
    campaign.assess_feasibility(sigma=1.0, shared_u=0.2, targets=(0.25, 0.2))
    campaign.register_protocol(approved_by="tester", description="unit")
    plan = campaign.issue_plan(
        LEVELS,
        3,
        validation_levels=HELD_OUT,
        validation_replicates=2,
        cost_per_run=0.01,
    )
    campaign.ingest(
        csv_text(csv_rows(dict(plan))),
        plan_id=plan["plan_id"],
        schema=SCHEMA,
        seed_label=seed_label,
    )
    if full:
        campaign.review_quality(module.QCPolicy())
        campaign.calibrate(method="ols")
        campaign.infer(indication=7.0, u_indication=0.1, label="item")
        campaign.validate(limit=3.0, u_indication=0.2)
        campaign.assess_conformity(
            upper=4.0, accept_threshold=0.9, reject_threshold=0.1
        )
        campaign.record_decision(decided_by="tester", text="hold")
    return campaign


def payload_digest(campaign: Any) -> str:
    """Return the SHA-256 of the canonical JSON of the ingest payload.

    Args:
        campaign: A campaign with one ingest event.

    References:
        [REF-NIST-FIPS-180-4]. No equation is evaluated.

    """
    (event,) = [e for e in campaign.events if e.kind == "ingest"]
    text = json.dumps(
        dict(event.payload), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_base_module() -> Any:
    """Load ``workflow/campaign.py`` of the base commit as a module.

    Returns:
        The module, or ``None`` if git or the commit is not available.

    References:
        [REF-PROBSTAT-REPORTING]. No equation is evaluated.

    """
    if shutil.which("git") is None:
        return None
    repo = Path(__file__).resolve().parents[1]
    try:
        done = subprocess.run(
            ["git", "show", f"{BASE_COMMIT}:src/probstat/workflow/campaign.py"],
            cwd=repo,
            capture_output=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0 or not done.stdout:
        return None
    directory = Path(tempfile.mkdtemp())
    target = directory / "campaign_base_copy.py"
    target.write_bytes(done.stdout)
    name = "probstat.workflow._campaign_base_copy"
    spec = importlib.util.spec_from_file_location(name, target)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    return module


class BitIdentityTests(unittest.TestCase):
    """The raw-text route is unchanged by the manifest route."""

    def test_ingest_payload_matches_the_base_digest(self) -> None:
        """The plain ingest event payload has the digest the base produced."""
        import probstat.workflow as current

        for seed_label, expected in BASE_PAYLOAD_DIGESTS.items():
            with self.subTest(seed_label=seed_label):
                campaign = plain_flow(current, seed_label=seed_label)
                self.assertEqual(payload_digest(campaign), expected)
                self.assertNotIn("dataset", campaign.events[-1].payload)

    def test_whole_record_equals_the_base_copy(self) -> None:
        """A full flow gives the same JSON and Markdown as the base module."""
        import probstat.workflow as current

        base = load_base_module()
        if base is None:
            self.skipTest("the base commit is not available in this checkout")
        try:
            for seed_label in ("", "sim"):
                a = plain_flow(current, seed_label=seed_label, full=True)
                b = plain_flow(base, seed_label=seed_label, full=True)
                self.assertEqual(a.to_json(), b.to_json())
                self.assertEqual(a.to_markdown(), b.to_markdown())
                self.assertEqual(a.evidence_sha256(), b.evidence_sha256())
                self.assertEqual(a.head_sha256, b.head_sha256)
        finally:
            sys.modules.pop("probstat.workflow._campaign_base_copy", None)

    def test_raw_text_errors_are_unchanged(self) -> None:
        """A bad raw-text file is blocked with the old message."""
        import probstat.workflow as current

        base = load_base_module()
        if base is None:
            self.skipTest("the base commit is not available in this checkout")
        try:
            reasons = []
            for module in (current, base):
                campaign = plain_flow(module, full=False)
                with self.assertRaises(Exception) as caught:
                    campaign.ingest(
                        "record_id,run_id\nR1,x\n", plan_id="P1", schema=SCHEMA
                    )
                reasons.append(
                    (
                        type(caught.exception).__name__,
                        str(caught.exception),
                        campaign.events[-1].payload["reason"],
                    )
                )
            self.assertEqual(reasons[0], reasons[1])
        finally:
            sys.modules.pop("probstat.workflow._campaign_base_copy", None)


class OfflineTests(Base):
    """Ingestion and the report open no network connection."""

    def test_no_socket_is_created(self) -> None:
        """A complete ingestion and report run with sockets disabled."""

        def refuse(*args: Any, **kw: Any) -> Any:
            """Fail the test if a socket is requested."""
            raise AssertionError("a network socket was requested")

        with (
            mock.patch.object(socket, "socket", refuse),
            mock.patch.object(socket, "create_connection", refuse),
        ):
            self.ingest(self.manifest())
            report = campaign_data_report(self.campaign)
            campaign_data_report_markdown(report)
            campaign_data_report_json(report)
        self.assertEqual(report["datasets"][0]["label"], "simulated")


if __name__ == "__main__":
    unittest.main()
