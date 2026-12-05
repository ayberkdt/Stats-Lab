"""Tests for data quality and provenance of measured series.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name; analytic values are compared at relative 1e-12 with the
formula recomputed here, stored values within half a unit of their last
digit. Monte Carlo runs are independent checks within their standard error,
never expected values.

References:
    [REF-POSSOLO-2015], [REF-HUBER-1964], [REF-ROUSSEEUW-CROUX-1993].

"""

from __future__ import annotations

import json
import math
import random
import statistics
import unittest
from statistics import NormalDist

from uncertis.measurement import (
    Lineage,
    ProcessingStep,
    QualityPolicy,
    check_covariance,
    content_digest,
    fit_clock,
    huber_location,
    interpolate_with_covariance,
    pairwise_correlation,
    quality_flags,
    robust_scale,
)

COPPER = [
    2.9, 3.1, 3.4, 3.4, 3.7, 3.7, 2.8, 2.5, 2.4, 2.4, 2.7, 2.2,
    5.28, 3.37, 3.03, 3.03, 28.95, 3.77, 3.4, 2.2, 3.5, 3.6, 3.7, 3.7,
]  # fmt: skip


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place, scaled for an exponent if present.

    References:
        [REF-POSSOLO-2015]. No mathematical equation is evaluated.

    """
    mantissa, _, exponent = text.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


class StoredMixin(unittest.TestCase):
    """Comparison of a computed value with a stored decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` agrees with ``text`` within half a unit.

        Args:
            actual: Computed value.
            text: Stored value as written.

        References:
            [REF-POSSOLO-2015]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), f"{actual} vs {text}"
        )

    def assertRel(self, actual: float, expected: float) -> None:
        """Assert agreement at relative 1e-12.

        Args:
            actual: Computed value.
            expected: Formula recomputed in the test.

        References:
            [REF-POSSOLO-2015]. No mathematical equation is evaluated.

        """
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-300),
            f"{actual} vs {expected}",
        )


class InterpolationTests(StoredMixin):
    """Covariance of interpolated values."""

    COV = [[0.16, 0.5 * 0.4 * 0.3], [0.5 * 0.4 * 0.3, 0.09]]

    def test_fx_09_interp_cov_shared_term(self) -> None:
        """FX-09-INTERP-COV: 0.158125 with 0.04 shared; 0.095625 if ignored."""
        r = interpolate_with_covariance(
            [0.0, 1.0], [1.0, 2.0], self.COV, [0.25], shared_variance=0.04
        )
        w = 0.25
        formula = (1 - w) ** 2 * 0.16 + w**2 * 0.09 + 2 * (1 - w) * w * 0.06 + 0.04
        self.assertRel(r.covariance[0][0], formula)
        self.assertStored(r.covariance[0][0], "0.158125")
        self.assertStored(r.shared_variance, "0.04")
        naive = interpolate_with_covariance(
            [0.0, 1.0], [1.0, 2.0], [[0.16, 0.0], [0.0, 0.09]], [0.25]
        )
        self.assertStored(naive.covariance[0][0], "0.095625")
        dense = interpolate_with_covariance(
            [0.0, 1.0], [1.0, 2.0], self.COV, [0.1, 0.5, 0.9], shared_variance=0.04
        )
        for row in dense.covariance:
            self.assertGreaterEqual(min(row), 0.04)

    def test_fx_09_interp_cov_simulation_check(self) -> None:
        """FX-09-INTERP-COV: simulated variance within 4 MCSE."""
        rng = random.Random(9)
        draws = 100_000
        values = []
        for _ in range(draws):
            z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
            e1 = 0.4 * z1
            e2 = 0.3 * (0.5 * z1 + math.sqrt(0.75) * z2)
            shared = rng.gauss(0, 0.2)
            values.append(0.75 * e1 + 0.25 * e2 + shared)
        var = statistics.variance(values)
        mcse = 0.158125 * math.sqrt(2 / (draws - 1))
        self.assertLess(abs(var - 0.158125), 4 * mcse)

    def test_interpolation_refuses_extrapolation_and_wide_gaps(self) -> None:
        """No silent extrapolation; a gap wider than ``max_gap`` is refused."""
        with self.assertRaises(ValueError):
            interpolate_with_covariance([0.0, 1.0], [1.0, 2.0], self.COV, [1.5])
        with self.assertRaises(ValueError):
            interpolate_with_covariance(
                [0.0, 1.0, 5.0],
                [1.0, 2.0, 3.0],
                [[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
                [3.0],
                max_gap=2.0,
            )


class ClockTests(StoredMixin):
    """Offset and drift between two clocks."""

    ANCHORS = [300.0 * i for i in range(13)]

    def test_fx_09_clock_align_covariance(self) -> None:
        """FX-09-CLOCK-ALIGN: u 0.001048 and 4.942e-07, correlation -0.8485."""
        ref = [t + 0.25 + 2e-5 * t for t in self.ANCHORS]
        c = fit_clock(self.ANCHORS, ref, 0.002)
        self.assertTrue(math.isclose(c.offset, 0.25, rel_tol=1e-12))
        self.assertTrue(math.isclose(c.drift, 2e-5, rel_tol=1e-9))
        n = 13
        tm = statistics.fmean(self.ANCHORS)
        sxx = math.fsum((t - tm) ** 2 for t in self.ANCHORS)
        self.assertRel(c.covariance[1][1], 0.002**2 / sxx)
        self.assertRel(c.covariance[0][0], 0.002**2 * (1 / n + tm**2 / sxx))
        self.assertStored(math.sqrt(c.covariance[0][0]), "0.001048")
        self.assertStored(math.sqrt(c.covariance[1][1]), "4.942e-07")
        self.assertStored(c.correlation, "-0.8485")
        _, u_mid = c.align(tm)
        self.assertRel(u_mid, 0.002 / math.sqrt(n))

    def test_fx_09_clock_align_coverage_simulation(self) -> None:
        """FX-09-CLOCK-ALIGN: 95 % drift intervals cover within 4 MCSE."""
        rng = random.Random(1300)
        reps = 4000
        hits = 0
        for _ in range(reps):
            ref = [t + 0.25 + 2e-5 * t + rng.gauss(0, 0.002) for t in self.ANCHORS]
            c = fit_clock(self.ANCHORS, ref, 0.002)
            u = math.sqrt(c.covariance[1][1])
            hits += abs(c.drift - 2e-5) <= NormalDist().inv_cdf(0.975) * u
        mcse = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(hits / reps - 0.95), 4 * mcse)


class RobustTests(StoredMixin):
    """Robust location and scale."""

    def test_fx_09_tn1900_e22_mean_and_huber(self) -> None:
        """FX-09-TN1900-E22: mean 4.2804 (se 1.081); Huber 3.2067 (u 0.142)."""
        self.assertStored(statistics.fmean(COPPER), "4.2804")
        self.assertStored(statistics.stdev(COPPER), "5.297")
        self.assertStored(statistics.stdev(COPPER) / math.sqrt(24), "1.081")
        h = huber_location(COPPER, k=1.5)
        self.assertStored(h.scale, "0.52632")
        self.assertStored(h.estimate, "3.2067")
        self.assertStored(h.standard_error, "0.142")
        self.assertEqual(h.n, 24)
        self.assertLess(h.weights[16], 0.05)
        r = [(v - h.estimate) / h.scale for v in COPPER]
        psi = [max(-1.5, min(1.5, v)) for v in r]
        self.assertLess(abs(math.fsum(psi)), 1e-12)
        dpsi = statistics.fmean([1.0 if abs(v) <= 1.5 else 0.0 for v in r])
        formula = (
            h.scale
            * math.sqrt(statistics.fmean([p * p for p in psi]))
            / dpsi
            / math.sqrt(24)
        )
        self.assertRel(h.standard_error, formula)
        kept = sorted(COPPER)[:-1]
        self.assertStored(statistics.fmean(kept), "3.2078")
        self.assertStored(statistics.stdev(kept) / math.sqrt(23), "0.143")

    def test_qn_and_sn_against_their_definitions(self) -> None:
        """Qn and Sn equal their order-statistic definitions."""
        x = [2.0, 3.5, 1.0, 7.0, 4.0, 4.5, 3.0, 10.0, 2.5]
        n = len(x)
        h = n // 2 + 1
        pairs = sorted(abs(x[i] - x[j]) for i in range(n) for j in range(i + 1, n))
        qn = 2.2219 * pairs[h * (h - 1) // 2 - 1]
        inner = [sorted(abs(a - b) for b in x)[n // 2] for a in x]
        sn = 1.1926 * sorted(inner)[(n + 1) // 2 - 1]
        s = robust_scale(x)
        self.assertRel(s.qn, qn)
        self.assertRel(s.sn, sn)
        med = statistics.median(x)
        self.assertRel(s.mad, 1.4826 * statistics.median([abs(v - med) for v in x]))

    def test_identical_majority_gives_a_defined_zero_scale(self) -> None:
        """MAD, Qn and Sn are all zero; the Huber estimate refuses."""
        s = robust_scale([1.0, 1.0, 1.0, 2.0, 3.0])
        self.assertTrue(s.degenerate)
        self.assertEqual((s.mad, s.qn, s.sn), (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            huber_location([1.0, 1.0, 1.0, 2.0, 3.0])
        mad_only = robust_scale([1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual(mad_only.mad, 0.0)

    def test_robust_scales_are_consistent_for_normal_data(self) -> None:
        """Mean of each scale over replicated normal samples is near one."""
        rng = random.Random(1993)
        reps = 100
        est: dict[str, list[float]] = {"mad": [], "qn": [], "sn": []}
        for _ in range(reps):
            s = robust_scale([rng.gauss(0, 1) for _ in range(200)])
            est["mad"].append(s.mad)
            est["qn"].append(s.qn)
            est["sn"].append(s.sn)
        for values in est.values():
            mcse = statistics.stdev(values) / math.sqrt(reps)
            # Small-sample bias of order 1/n is not corrected.
            self.assertLess(abs(statistics.fmean(values) - 1.0), 4 * mcse + 2 / 200)


class CovarianceTests(StoredMixin):
    """Pairwise deletion and the positive-semidefinite check."""

    def test_fx_09_pairwise_nonpsd_detected(self) -> None:
        """FX-09-PAIRWISE-NONPSD: r = 1, 1, -1 and eigenvalues -1, 2, 2."""
        rows = [
            [1.0, 1.0, None], [2.0, 2.0, None], [3.0, 3.0, None],
            [None, 1.0, 1.0], [None, 2.0, 2.0], [None, 3.0, 3.0],
            [1.0, None, 3.0], [2.0, None, 2.0], [3.0, None, 1.0],
        ]  # fmt: skip
        pc = pairwise_correlation(rows)
        self.assertStored(pc.matrix[0][1], "1.0")
        self.assertStored(pc.matrix[1][2], "1.0")
        self.assertStored(pc.matrix[0][2], "-1.0")
        self.assertEqual(pc.counts[0][1], 3)
        check = check_covariance(pc.matrix)
        self.assertFalse(check.positive_semidefinite)
        for value, text in zip(check.eigenvalues, ["-1.0", "2.0", "2.0"], strict=True):
            self.assertStored(value, text)
        self.assertTrue(
            check_covariance([[2.0, 1.0], [1.0, 2.0]]).positive_semidefinite
        )


class QualityFlagTests(unittest.TestCase):
    """Flags are evidence; no record is removed."""

    def test_flags_keep_every_record(self) -> None:
        """A spike, a stuck run, clipping, an implausible and a missing value."""
        values: list[float | None] = [
            10.0, 10.2, 9.9, 10.1, 25.0, 10.0, 9.8, 10.3, 10.1, 9.9,
            7.0, 7.0, 7.0, 7.0, 7.0, None, 50.0, -5.0, 10.0, 10.2,
        ]  # fmt: skip
        original = list(values)
        policy = QualityPolicy(
            version="qc-1",
            valid_range=(0.0, 40.0),
            calibrated_range=(5.0, 20.0),
            clip_limits=(-5.0, 50.0),
            stuck_run=4,
            spike_threshold=6.0,
        )
        flags = quality_flags(values, policy)
        self.assertEqual(values, original)
        by_check: dict[str, list[int]] = {}
        for f in flags:
            by_check.setdefault(f.check, []).append(f.index)
            self.assertEqual(f.policy_version, "qc-1")
        self.assertEqual(by_check["missing"], [15])
        self.assertEqual(sorted(by_check["clipped"]), [16, 17])
        self.assertIn(4, by_check["spike"])
        self.assertEqual(by_check["stuck"], [10, 11, 12, 13, 14])
        self.assertIn(4, by_check["uncalibrated"])
        implausible = quality_flags([45.0], QualityPolicy("qc-1", valid_range=(0, 40)))
        self.assertEqual(implausible[0].check, "implausible")


class LineageTests(unittest.TestCase):
    """Processing lineage with digests and a schema version."""

    def steps(self, factor: float) -> tuple[ProcessingStep, ProcessingStep]:
        """Return an import step and a scaling step.

        Args:
            factor: Configuration value of the scaling step.

        Returns:
            The two steps.

        References:
            [EQ-MEAS-QC-006]. No mathematical equation is evaluated.

        """
        raw = content_digest(b"t,v\n0,1.0\n1,2.0\n")
        a = ProcessingStep("import", "csv-import", (raw,), ("sha256:aa",))
        b = ProcessingStep(
            "scale",
            "affine",
            ("sha256:aa",),
            ("sha256:bb",),
            {"factor": factor},
            "1.0",
            ("import",),
        )
        return a, b

    def test_digest_changes_with_configuration_and_round_trips(self) -> None:
        """The digest follows the configuration; canonical JSON round-trips."""
        a, b = self.steps(2.0)
        lineage = Lineage().add(a).add(b)
        _, b3 = self.steps(3.0)
        other = Lineage().add(a).add(b3)
        self.assertNotEqual(lineage.digest(), other.digest())
        again = Lineage.from_json(lineage.canonical_json())
        self.assertEqual(again.digest(), lineage.digest())
        self.assertTrue(lineage.digest().startswith("sha256:"))
        self.assertNotEqual(content_digest(b"a"), content_digest(b"b"))

    def test_unknown_parent_cycle_and_schema_are_refused(self) -> None:
        """Unknown parents, cycles and unknown schema versions fail explicitly."""
        a, b = self.steps(2.0)
        with self.assertRaises(ValueError):
            Lineage().add(b)
        with self.assertRaises(ValueError):
            Lineage().add(a).add(a)
        doc = json.loads(Lineage().add(a).add(b).canonical_json())
        doc["steps"][0]["parents"] = ["scale"]
        with self.assertRaises(ValueError):
            Lineage.from_json(json.dumps(doc))
        doc = json.loads(Lineage().add(a).canonical_json())
        doc["schema_version"] = 99
        with self.assertRaises(ValueError):
            Lineage.from_json(json.dumps(doc))


if __name__ == "__main__":
    unittest.main()
