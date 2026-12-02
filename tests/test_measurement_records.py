"""Tests for observation records, seed lineage, provenance and data quality.

No fixture of ``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``
covers these records, so every expected value is recomputed in the test from
its definition (principal submatrix, hand-derived Rubin moments, the SplitMix64
seed rule of :func:`probstat.foundations.derive_seed`, the Brook-Evans average
run length). Monte Carlo runs are independent checks within their standard
error with a fixed seed, never expected values.

References:
    [REF-JCGM-100-2008], [REF-RUBIN-1987], [REF-BROOK-EVANS-1972],
    [REF-W3C-PROV-2013].

"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from probstat.foundations import (
    DesignCandidate,
    ObservationBatch,
    ResultEvidence,
    SeedLineage,
    canonical_json,
    derive_seed,
    run_named_tasks,
    sha256_digest,
)
from probstat.linalg import LowRankPlusDiagonalCovariance
from probstat.measurement import (
    CusumMonitor,
    EwmaMonitor,
    ExperimentRun,
    IndicationRecord,
    ProvenanceGraph,
    ProvenanceNode,
    ResourceLimitError,
    ResourceLimits,
    check_run_leakage,
    cusum_arl,
    ewma_arl,
    false_alarm_study,
    read_indications_csv,
    rubin_pool,
    rubin_pool_vector,
)

COVARIANCE = (
    (5.0, 4.0, 1.0),
    (4.0, 5.0, 2.0),
    (1.0, 2.0, 3.0),
)


def batch() -> ObservationBatch:
    """Return a three-observation batch with a covariance and a missing value."""
    return ObservationBatch(
        "b1",
        ("o1", "o2", "o3"),
        (1.5, None, -2.0),
        ("K", "K", "Pa"),
        (("ref",), ("ref", "drift"), ()),
        (False, False, True),
        COVARIANCE,
        ("node-a",),
    )


class ObservationRecordTests(unittest.TestCase):
    """Canonical JSON, digests and exact restriction of the three records."""

    def test_batch_round_trip_and_digest(self) -> None:
        """A batch survives canonical JSON and keeps its digest."""
        original = batch()
        text = original.canonical_json()
        rebuilt = ObservationBatch.from_json(text)
        self.assertEqual(rebuilt, original)
        self.assertEqual(rebuilt.canonical_json(), text)
        self.assertEqual(original.digest(), sha256_digest(text))
        self.assertTrue(original.digest().startswith("sha256:"))
        self.assertIsNone(json.loads(text)["values"][1])

    def test_digest_changes_with_every_field(self) -> None:
        """Changing a value, a unit, a source or the covariance changes the digest."""
        base = batch()
        values = (1.5, None, -2.5)
        cov = ((5.0, 4.0, 1.0), (4.0, 5.0, 2.5), (1.0, 2.5, 3.0))
        variants = [
            ObservationBatch(
                "b1",
                base.observation_ids,
                values,
                base.units,
                base.source_ids,
                base.censored,
                base.covariance,
                base.provenance_ids,
            ),
            ObservationBatch(
                "b1",
                base.observation_ids,
                base.values,
                ("K", "K", "kPa"),
                base.source_ids,
                base.censored,
                base.covariance,
                base.provenance_ids,
            ),
            ObservationBatch(
                "b1",
                base.observation_ids,
                base.values,
                base.units,
                (("ref",), ("ref",), ()),
                base.censored,
                base.covariance,
                base.provenance_ids,
            ),
            ObservationBatch(
                "b1",
                base.observation_ids,
                base.values,
                base.units,
                base.source_ids,
                base.censored,
                cov,
                base.provenance_ids,
            ),
        ]
        digests = {v.digest() for v in variants} | {base.digest()}
        self.assertEqual(len(digests), 5)

    def test_restriction_matches_dense_oracle(self) -> None:
        """Restriction and reordering subset every field and take Sigma[I, I]."""
        sub = batch().restrict(["o3", "o1"])
        self.assertEqual(sub.observation_ids, ("o3", "o1"))
        self.assertEqual(sub.values, (-2.0, 1.5))
        self.assertEqual(sub.units, ("Pa", "K"))
        self.assertEqual(sub.source_ids, ((), ("ref",)))
        self.assertEqual(sub.censored, (True, False))
        order = [2, 0]
        oracle = tuple(tuple(COVARIANCE[i][j] for j in order) for i in order)
        self.assertEqual(sub.covariance, oracle)
        self.assertEqual(batch().restrict(["o2"]).covariance, ((5.0,),))
        self.assertEqual(batch().restrict(["o2"]).values, (None,))

    def test_shared_source_stays_shared_in_subset(self) -> None:
        """The marginal of {y_2} keeps variance 5 of the shared-reference case."""
        cov = LowRankPlusDiagonalCovariance([1.0, 1.0], [[1.0], [1.0]], [4.0])
        b = ObservationBatch.from_covariance_like(
            "s", ["y1", "y2"], [0.0, 0.0], ["K", "K"], cov
        )
        self.assertEqual(b.covariance, ((5.0, 4.0), (4.0, 5.0)))
        self.assertEqual(b.restrict(["y2"]).covariance, ((5.0,),))

    def test_batch_validation(self) -> None:
        """Repeated ids, unknown units, bad shapes and asymmetry are refused."""
        with self.assertRaisesRegex(ValueError, "unique"):
            ObservationBatch("b", ("a", "a"), (1.0, 2.0), ("K", "K"))
        with self.assertRaisesRegex(ValueError, "not registered"):
            ObservationBatch("b", ("a",), (1.0,), ("furlong",))
        with self.assertRaisesRegex(ValueError, "expected 2"):
            ObservationBatch("b", ("a", "b"), (1.0,), ("K", "K"))
        with self.assertRaisesRegex(ValueError, "symmetric"):
            ObservationBatch(
                "b", ("a", "b"), (1.0, 2.0), ("K", "K"), covariance=((1, 0), (2, 1))
            )
        with self.assertRaisesRegex(ValueError, "2 x 2"):
            ObservationBatch(
                "b", ("a", "b"), (1.0, 2.0), ("K", "K"), covariance=((1.0,),)
            )
        with self.assertRaisesRegex(ValueError, "cannot be censored"):
            ObservationBatch("b", ("a",), (None,), ("K",), censored=(True,))
        with self.assertRaises(ValueError):
            ObservationBatch("b", ("a",), (math.nan,), ("K",))
        with self.assertRaisesRegex(ValueError, "unknown observation"):
            batch().restrict(["zz"])
        with self.assertRaisesRegex(ValueError, "distinct"):
            batch().restrict(["o1", "o1"])

    def test_design_candidate_round_trip(self) -> None:
        """A candidate keeps proposed and executed settings apart."""
        design = DesignCandidate(
            "d1",
            {"temperature": 300.0, "mode": "fast"},
            ("inst-1",),
            ("cal-7",),
            (0.0, 60.0),
            4,
            {"hours": 2.5},
            ("max 3 hours",),
            120.0,
            {"temperature": 301.2},
        )
        rebuilt = DesignCandidate.from_json(design.canonical_json())
        self.assertEqual(rebuilt, design)
        self.assertEqual(rebuilt.factors["temperature"], 300.0)
        self.assertEqual(rebuilt.executed, {"temperature": 301.2})
        planned = DesignCandidate("d1", design.factors)
        self.assertNotEqual(planned.digest(), design.digest())
        self.assertIsNone(planned.executed)
        with self.assertRaises(ValueError):
            DesignCandidate("d", independent_units=0)
        with self.assertRaises(ValueError):
            DesignCandidate("d", cost=-1.0)
        with self.assertRaises(ValueError):
            DesignCandidate("d", factors={"x": math.inf})

    def test_dict_order_does_not_change_digest(self) -> None:
        """Equal records built with differently ordered mappings share a digest."""
        one = DesignCandidate("d", {"a": 1.0, "b": 2.0}, resources={"x": 1.0, "y": 2.0})
        two = DesignCandidate("d", {"b": 2.0, "a": 1.0}, resources={"y": 2.0, "x": 1.0})
        self.assertEqual(one.digest(), two.digest())
        self.assertEqual(canonical_json({"b": 1, "a": [1, 2]}), '{"a":[1,2],"b":1}')

    def test_result_evidence_round_trip(self) -> None:
        """Evidence keeps lineage, counts and warnings through canonical JSON."""
        lineage = SeedLineage(11, "mc")
        lineage.claim(["chain-0", "chain-1"])
        evidence = ResultEvidence(
            "r1",
            "adaptive Monte Carlo",
            "expanded uncertainty",
            ("normal inputs",),
            "0 < x < 1",
            "approximate",
            {"stabilised": True, "u": 0.0123},
            2000,
            3.5,
            1e-4,
            ("o1", "o2"),
            "sha256:abc",
            lineage.record(),
            "1.0",
            ("REF-JCGM-101-2008",),
            ("one outlier kept",),
        )
        rebuilt = ResultEvidence.from_json(evidence.canonical_json())
        self.assertEqual(rebuilt, evidence)
        self.assertEqual(rebuilt.seed_lineage[0][0], "mc/chain-0")
        self.assertEqual(rebuilt.digest(), evidence.digest())
        with self.assertRaisesRegex(ValueError, "status"):
            ResultEvidence("r", "m", "k", status="done")
        with self.assertRaises(ValueError):
            ResultEvidence("r", "m", "k", model_evaluations=-1)

    def test_unknown_schema_or_kind_fails(self) -> None:
        """A document of another schema version or kind is refused."""
        doc = json.loads(batch().canonical_json())
        doc["schema_version"] = 2
        with self.assertRaisesRegex(ValueError, "schema version"):
            ObservationBatch.from_json(json.dumps(doc))
        doc["schema_version"] = 1
        with self.assertRaisesRegex(ValueError, "not a DesignCandidate"):
            DesignCandidate.from_json(json.dumps(doc))


class SeedLineageTests(unittest.TestCase):
    """Deterministic child seeds for named parallel tasks."""

    def test_seed_follows_the_splitmix_path_rule(self) -> None:
        """The seed of a task is derive_seed(root, stage, name)."""
        lineage = SeedLineage(2024, "boot")
        self.assertEqual(lineage.seed("a"), derive_seed(2024, "boot", "a"))

    def test_streams_reproducible_and_name_sensitive(self) -> None:
        """Same name gives the same stream; another name or stage another one."""
        first = [SeedLineage(5).generator("x").random() for _ in range(1)]
        again = [SeedLineage(5).generator("x").random() for _ in range(1)]
        self.assertEqual(first, again)
        draws = {
            name: [SeedLineage(5).generator(name).random() for _ in range(1)][0]
            for name in ("x", "y", "z")
        }
        self.assertEqual(len(set(draws.values())), 3)
        sequence = SeedLineage(5).generator("x")
        sequence_two = SeedLineage(5).generator("x")
        self.assertEqual(
            [sequence.random() for _ in range(5)],
            [sequence_two.random() for _ in range(5)],
        )
        self.assertNotEqual(
            SeedLineage(5, "a").seed("x"), SeedLineage(5, "b").seed("x")
        )
        self.assertNotEqual(SeedLineage(5).seed("x"), SeedLineage(6).seed("x"))

    def test_serial_and_parallel_runs_agree_in_order(self) -> None:
        """Results come back in the order of the names whatever the workers do."""
        names = [f"task-{i}" for i in range(12)]

        def task(name: str, seed: int) -> tuple[str, float]:
            """Draw one value from the task's own stream."""
            import random

            return name, random.Random(seed).random()

        serial = run_named_tasks(SeedLineage(9), names, task, workers=1)
        parallel = run_named_tasks(SeedLineage(9), names, task, workers=4)
        self.assertEqual(serial, parallel)
        self.assertEqual([n for n, _ in parallel], names)
        self.assertEqual(len({v for _, v in parallel}), 12)

    def test_lineage_record_and_refusals(self) -> None:
        """The record lists stage/name paths; repeated or empty names are refused."""
        lineage = SeedLineage(1, "st")
        lineage.claim(["b", "a"])
        self.assertEqual(
            lineage.record(),
            (("st/a", derive_seed(1, "st", "a")), ("st/b", derive_seed(1, "st", "b"))),
        )
        with self.assertRaisesRegex(ValueError, "distinct"):
            lineage.claim(["a", "a"])
        with self.assertRaises(ValueError):
            lineage.seed("")
        with self.assertRaises(ValueError):
            SeedLineage(-1)
        with self.assertRaises(ValueError):
            run_named_tasks(lineage, ["q"], lambda n, s: s, workers=0)


def chain() -> ProvenanceGraph:
    """Return raw -> clean -> fit -> report plus an unrelated branch."""
    graph = ProvenanceGraph()
    graph = graph.add(ProvenanceNode("raw", "data", payload_digest="sha256:r1"))
    graph = graph.add(ProvenanceNode("other", "data", payload_digest="sha256:o1"))
    graph = graph.add(
        ProvenanceNode(
            "clean", "transformation", "", "drop-saturated", {"k": 1}, ("raw",)
        )
    )
    graph = graph.add(
        ProvenanceNode("fit", "transformation", "", "ols", {}, ("clean", "other"))
    )
    return graph.add(ProvenanceNode("report", "result", "sha256:rep", "", {}, ("fit",)))


class ProvenanceTests(unittest.TestCase):
    """Digests that propagate downstream, canonical order and refusals."""

    def test_changing_an_input_changes_every_downstream_digest(self) -> None:
        """Only the descendants of the changed node change digest."""
        base = chain().digests()
        changed_graph = ProvenanceGraph()
        for node in chain().nodes:
            if node.node_id == "raw":
                node = ProvenanceNode("raw", "data", payload_digest="sha256:r2")
            changed_graph = changed_graph.add(node)
        changed = changed_graph.digests()
        downstream = set(chain().descendants("raw"))
        self.assertEqual(downstream, {"clean", "fit", "report"})
        for node_id, digest in base.items():
            if node_id in downstream | {"raw"}:
                self.assertNotEqual(digest, changed[node_id], node_id)
            else:
                self.assertEqual(digest, changed[node_id], node_id)
        self.assertNotEqual(chain().digest(), changed_graph.digest())

    def test_configuration_change_propagates(self) -> None:
        """A changed transformation configuration changes its descendants."""
        graph = ProvenanceGraph()
        graph = graph.add(ProvenanceNode("raw", "data", payload_digest="sha256:r1"))
        digests = []
        for k in (1, 2):
            g = graph.add(
                ProvenanceNode("t", "transformation", "", "scale", {"k": k}, ("raw",))
            ).add(ProvenanceNode("res", "result", "sha256:x", "", {}, ("t",)))
            digests.append(g.digests())
        self.assertEqual(digests[0]["raw"], digests[1]["raw"])
        self.assertNotEqual(digests[0]["t"], digests[1]["t"])
        self.assertNotEqual(digests[0]["res"], digests[1]["res"])

    def test_canonical_order_is_stable_and_round_trips(self) -> None:
        """Insertion order of independent nodes does not change the digest."""
        a = ProvenanceNode("a", "data", payload_digest="sha256:1")
        b = ProvenanceNode("b", "data", payload_digest="sha256:2")
        t = ProvenanceNode("t", "transformation", "", "merge", {}, ("b", "a"))
        one = ProvenanceGraph().add(a).add(b).add(t)
        two = ProvenanceGraph().add(b).add(a).add(t)
        self.assertEqual(one.canonical_json(), two.canonical_json())
        self.assertEqual(one.digest(), two.digest())
        rebuilt = ProvenanceGraph.from_json(chain().canonical_json())
        self.assertEqual(rebuilt.digests(), chain().digests())

    def test_cycles_unknown_parents_and_versions_fail(self) -> None:
        """Cycles, unknown parents, a tampered digest and a new schema fail."""
        with self.assertRaisesRegex(ValueError, "unknown parent"):
            ProvenanceGraph().add(
                ProvenanceNode("t", "transformation", "", "x", {}, ("ghost",))
            )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            chain().add(ProvenanceNode("raw", "data", payload_digest="sha256:z"))
        doc = json.loads(chain().canonical_json())
        cyc = json.loads(json.dumps(doc))
        for d in cyc["nodes"]:
            if d["node_id"] == "raw":
                d["kind"] = "result"
                d["payload_digest"] = ""
                d["parents"] = ["report"]
        with self.assertRaisesRegex(ValueError, "cycle"):
            ProvenanceGraph.from_json(json.dumps(cyc))
        tampered = json.loads(json.dumps(doc))
        tampered["nodes"][0]["digest"] = "sha256:00"
        with self.assertRaisesRegex(ValueError, "does not match"):
            ProvenanceGraph.from_json(json.dumps(tampered))
        doc["schema_version"] = 9
        with self.assertRaisesRegex(ValueError, "schema version"):
            ProvenanceGraph.from_json(json.dumps(doc))
        with self.assertRaises(ValueError):
            ProvenanceNode("d", "data")
        with self.assertRaises(ValueError):
            ProvenanceNode("t", "transformation", "", "", {}, ("a",))
        with self.assertRaises(ValueError):
            ProvenanceNode("x", "model", "sha256:1")

    def test_experiment_run_digest_and_node(self) -> None:
        """A run's digest follows its conditions and feeds the graph."""
        run = ExperimentRun(
            "r1", "c1", "u1", {"T": 300.0}, {"T": 300.4}, ("a", "b"), "sha256:d", 7
        )
        again = ExperimentRun(
            "r1", "c1", "u1", {"T": 300.0}, {"T": 300.4}, ("a", "b"), "sha256:d", 7
        )
        moved = ExperimentRun(
            "r1", "c1", "u1", {"T": 300.0}, {"T": 301.0}, ("a", "b"), "sha256:d", 7
        )
        self.assertEqual(run.digest(), again.digest())
        self.assertNotEqual(run.digest(), moved.digest())
        node = run.as_node()
        self.assertEqual(node.node_id, "run:r1")
        self.assertEqual(node.payload_digest, run.digest())
        with self.assertRaises(ValueError):
            ExperimentRun("r", "c", "u", record_ids=("a", "a"))


class LeakageTests(unittest.TestCase):
    """Run-level leakage between calibration and validation sets."""

    def test_shared_and_missing_runs_are_reported(self) -> None:
        """A run in both sets and records without a run id are listed."""
        cal = [("c1", "run1"), ("c2", "run1"), ("c3", "run2"), ("c4", None)]
        val = [("v1", "run2"), ("v2", "run3"), ("v3", ""), ("c1", "run9")]
        report = check_run_leakage(cal, val)
        self.assertEqual(report.shared_runs, ("run2",))
        self.assertEqual(report.shared_records, ("c1",))
        self.assertEqual(report.missing_run_calibration, ("c4",))
        self.assertEqual(report.missing_run_validation, ("v3",))
        self.assertEqual((report.n_calibration_runs, report.n_validation_runs), (2, 3))
        self.assertFalse(report.clean)

    def test_clean_split_and_record_objects(self) -> None:
        """A split by run is clean; indication records work as input."""

        def rec(rid: str, run: str) -> IndicationRecord:
            """Build a minimal indication record."""
            return IndicationRecord(rid, run, 1.0, 1.0, "K")

        cal = [rec("a", "r1"), rec("b", "r1")]
        val = [rec("c", "r2")]
        report = check_run_leakage(cal, val)
        self.assertTrue(report.clean)
        random_points = check_run_leakage([rec("a", "r1")], [rec("b", "r1")])
        self.assertEqual(random_points.shared_runs, ("r1",))


class VectorPoolingTests(unittest.TestCase):
    """Rubin's rules for a vector estimand."""

    def test_hand_computed_moments(self) -> None:
        """For m = 2, p = 2 check Qbar, W, B, T, gamma and the relative increase."""
        q = [(1.0, 2.0), (3.0, 6.0)]
        u = [((1.0, 0.0), (0.0, 1.0))] * 2
        pooled = rubin_pool_vector(q, u)
        self.assertEqual(pooled.estimate, (2.0, 4.0))
        self.assertEqual(pooled.between, ((2.0, 4.0), (4.0, 8.0)))
        self.assertEqual(pooled.within, ((1.0, 0.0), (0.0, 1.0)))
        total = [[1.0 + 1.5 * 2.0, 1.5 * 4.0], [1.5 * 4.0, 1.0 + 1.5 * 8.0]]
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(pooled.total[i][j], total[i][j], places=12)
        self.assertAlmostEqual(pooled.missing_information[0], 3.0 / 4.0, places=12)
        self.assertAlmostEqual(pooled.missing_information[1], 12.0 / 13.0, places=12)
        self.assertAlmostEqual(pooled.average_relative_increase or 0.0, 7.5, places=12)

    def test_contrasts_agree_with_scalar_rubin_rules(self) -> None:
        """The contrast c' Q pools like rubin_pool of c' Q_l with variances c' U_l c."""
        q = [(1.0, 2.0, 0.5), (3.0, 6.5, 0.1), (2.0, 4.0, 0.9), (2.5, 3.0, 0.2)]
        u = [
            ((2.0, 0.3, 0.1), (0.3, 1.0, 0.2), (0.1, 0.2, 0.5)),
            ((2.2, 0.2, 0.0), (0.2, 1.1, 0.1), (0.0, 0.1, 0.6)),
            ((1.8, 0.4, 0.2), (0.4, 0.9, 0.3), (0.2, 0.3, 0.4)),
            ((2.1, 0.1, 0.1), (0.1, 1.2, 0.2), (0.1, 0.2, 0.55)),
        ]
        pooled = rubin_pool_vector(q, u)
        for c in ((1.0, 0.0, 0.0), (1.0, -1.0, 0.0), (0.5, 0.25, -2.0)):
            est = [sum(ci * qi for ci, qi in zip(c, row, strict=True)) for row in q]
            var = [
                sum(c[i] * mat[i][j] * c[j] for i in range(3) for j in range(3))
                for mat in u
            ]
            scalar = rubin_pool(est, var)
            point, total = pooled.contrast(c)
            self.assertAlmostEqual(point, scalar.estimate, delta=1e-12 * 10)
            self.assertAlmostEqual(total, scalar.total, delta=1e-12 * 10)
        for j in range(3):
            scalar = rubin_pool([row[j] for row in q], [mat[j][j] for mat in u])
            self.assertAlmostEqual(
                pooled.missing_information[j], scalar.missing_information, places=12
            )

    def test_singular_within_covariance_and_refusals(self) -> None:
        """A singular W gives no average relative increase; bad input fails."""
        q = [(1.0, 1.0), (2.0, 2.0)]
        singular = [((1.0, 1.0), (1.0, 1.0))] * 2
        self.assertIsNone(rubin_pool_vector(q, singular).average_relative_increase)
        ident = ((1.0, 0.0), (0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "at least two"):
            rubin_pool_vector([(1.0, 2.0)], [ident])
        with self.assertRaisesRegex(ValueError, "same length"):
            rubin_pool_vector(q, [ident])
        with self.assertRaisesRegex(ValueError, "symmetric"):
            rubin_pool_vector(q, [((1.0, 0.5), (0.0, 1.0))] * 2)
        with self.assertRaisesRegex(ValueError, "2 x 2"):
            rubin_pool_vector(q, [((1.0,),)] * 2)
        with self.assertRaisesRegex(ValueError, "zero total"):
            rubin_pool_vector([(1.0, 1.0), (1.0, 1.0)], [((0.0, 0.0), (0.0, 1.0))] * 2)


class ResourceLimitReaderTests(unittest.TestCase):
    """read_indications_csv refuses oversized and wide files."""

    HEADER = "record_id,run_id,reference,indication,unit\n"

    def rows(self, count: int) -> str:
        """Return a CSV text with ``count`` valid data rows."""
        body = "".join(f"r{i},run,1.0,1.0,K\n" for i in range(count))
        return self.HEADER + body

    def test_default_limits_read_normal_files(self) -> None:
        """A small file reads unchanged under the default limits."""
        table = read_indications_csv(self.rows(3))
        self.assertEqual(len(table.records), 3)
        self.assertEqual(table.records[2].line, 4)

    def test_too_many_bytes_refused(self) -> None:
        """Text and files above max_bytes are refused before parsing."""
        limits = ResourceLimits(max_bytes=100)
        with self.assertRaises(ResourceLimitError):
            read_indications_csv(self.rows(50), limits=limits)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "big.csv"
            path.write_text(self.rows(50), encoding="utf-8")
            with self.assertRaisesRegex(ResourceLimitError, "bytes"):
                read_indications_csv(path, limits=limits)

    def test_too_many_rows_refused(self) -> None:
        """Header plus data rows above max_rows are refused; the limit is exact."""
        limits = ResourceLimits(max_rows=11)
        self.assertEqual(
            len(read_indications_csv(self.rows(10), limits=limits).records), 10
        )
        with self.assertRaisesRegex(ResourceLimitError, "rows"):
            read_indications_csv(self.rows(11), limits=limits)

    def test_columns_and_fields_refused(self) -> None:
        """Too many columns and overlong fields raise ResourceLimitError."""
        wide = self.HEADER.strip() + ",a,b,c\nr1,run,1.0,1.0,K,1,2,3\n"
        with self.assertRaisesRegex(ResourceLimitError, "columns"):
            read_indications_csv(wide, limits=ResourceLimits(max_columns=6))
        extra = self.HEADER + "r1,run,1.0,1.0,K,7,8\n"
        with self.assertRaisesRegex(ResourceLimitError, "columns"):
            read_indications_csv(extra, limits=ResourceLimits(max_columns=5))
        long_id = self.HEADER + "r" * 50 + ",run,1.0,1.0,K\n"
        with self.assertRaisesRegex(ResourceLimitError, "field"):
            read_indications_csv(long_id, limits=ResourceLimits(max_field_length=20))
        huge = self.HEADER + "x" * 200_000 + ",run,1.0,1.0,K\n"
        with self.assertRaises(ResourceLimitError):
            read_indications_csv(
                huge, limits=ResourceLimits(max_field_length=10**9, max_bytes=10**9)
            )

    def test_validation_errors_unchanged(self) -> None:
        """Existing ValueError behaviour for bad content is kept."""
        with self.assertRaisesRegex(ValueError, "repeated record_id"):
            read_indications_csv(self.HEADER + "a,r,1,1,K\na,r,1,1,K\n")
        with self.assertRaisesRegex(ValueError, "missing required"):
            read_indications_csv("record_id,run_id\n")


class DependentFalseAlarmTests(unittest.TestCase):
    """False-alarm behaviour of the monitors under AR(1) in-control data."""

    def test_independent_data_agrees_with_brook_evans(self) -> None:
        """At phi = 0 the simulated run length matches the Markov-chain ARL."""
        arl = cusum_arl(0.5, 3.0, n_states=120)
        study = false_alarm_study(
            lambda: CusumMonitor(0.5, 3.0, two_sided=False),
            phi=0.0,
            horizon=1500,
            replications=2000,
            seed=7,
            independent_arl=arl,
        )
        self.assertLess(study.censored_fraction, 0.001)
        self.assertLess(
            abs(study.restricted_mean_run_length - arl),
            4.0 * study.restricted_mean_mcse,
        )
        ewma = ewma_arl(0.2, 2.7, n_states=101)
        study_e = false_alarm_study(
            lambda: EwmaMonitor(0.2, 2.7),
            phi=0.0,
            horizon=2500,
            replications=1500,
            seed=8,
            independent_arl=ewma,
        )
        self.assertLess(
            abs(study_e.restricted_mean_run_length - ewma),
            4.0 * study_e.restricted_mean_mcse,
        )

    def test_positive_autocorrelation_shortens_the_run_length(self) -> None:
        """At phi = 0.5 both monitors signal far sooner than the independent ARL."""
        arl = cusum_arl(0.5, 3.0, n_states=120)
        study = false_alarm_study(
            lambda: CusumMonitor(0.5, 3.0, two_sided=False),
            phi=0.5,
            horizon=1500,
            replications=1500,
            seed=7,
            independent_arl=arl,
        )
        self.assertLess(
            study.restricted_mean_run_length + 10.0 * study.restricted_mean_mcse, arl
        )
        self.assertLess(study.arl_ratio or 1.0, 0.6)
        ewma = ewma_arl(0.2, 2.7, n_states=101)
        study_e = false_alarm_study(
            lambda: EwmaMonitor(0.2, 2.7),
            phi=0.5,
            horizon=1500,
            replications=1500,
            seed=8,
            independent_arl=ewma,
        )
        self.assertLess(
            study_e.restricted_mean_run_length + 10.0 * study_e.restricted_mean_mcse,
            ewma,
        )

    def test_reproducible_and_validated(self) -> None:
        """The same seed gives the same study; bad arguments are refused."""

        def make() -> CusumMonitor:
            """Return a fresh CUSUM."""
            return CusumMonitor(0.5, 3.0)

        args = {"phi": 0.3, "horizon": 200, "replications": 50, "seed": 3}
        self.assertEqual(
            false_alarm_study(make, **args), false_alarm_study(make, **args)
        )
        with self.assertRaises(ValueError):
            false_alarm_study(make, phi=1.0, horizon=10, replications=5, seed=1)
        with self.assertRaises(ValueError):
            false_alarm_study(make, phi=0.0, horizon=0, replications=5, seed=1)
        with self.assertRaises(ValueError):
            false_alarm_study(make, phi=0.0, horizon=10, replications=1, seed=1)


if __name__ == "__main__":
    unittest.main()
