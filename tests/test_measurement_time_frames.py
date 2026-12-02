"""Tests for time-scale conversions, reference frames and source records.

The roadmap fixtures (``docs/research/measurement-roadmap/data/fixtures.json``)
contain no entry for these functions, so no fixture ID is cited. Expected
values are definitions (the fixed offsets, the step function of a synthetic
leap-second table) or formulas recomputed here: analytic values are compared
at relative 1e-12.

References:
    [EQ-MEAS-TIME-001], [EQ-MEAS-TIME-002], [EQ-MEAS-TIME-003],
    [EQ-MEAS-TIME-004], [EQ-MEAS-SRC-002].

"""

from __future__ import annotations

import hashlib
import json
import math
import unittest

from probstat.foundations.timescales import TimeScale, TimeStamp, elapsed_seconds
from probstat.measurement import (
    FramedVector,
    FrameRotation,
    LeapSecondTable,
    ScaleOffsets,
    add_framed,
    convert_scale,
    elapsed_converted,
    subtract_framed,
)
from probstat.uq import (
    EvaluationType,
    MeasurementSource,
    SourceLaw,
    SourceScope,
)

EPOCH = "synthetic-origin"


def table() -> LeapSecondTable:
    """Return a synthetic leap-second table (not real data).

    Returns:
        ``TAI - UTC`` of 10 s from 0, 11 s from 1000 and 12 s from 5000.

    References:
        [EQ-MEAS-TIME-003]. No mathematical equation is evaluated.

    """
    return LeapSecondTable(EPOCH, ((0.0, 10.0), (1000.0, 11.0), (5000.0, 12.0)), 9000.0)


class FixedOffsets(unittest.TestCase):
    """TAI, GPS and TT convert by definitional offsets [EQ-MEAS-TIME-002]."""

    def test_gps_to_tai_and_tt(self) -> None:
        """GPS 100 s reads TAI 119 s and TT 151.184 s.

        References:
            [EQ-MEAS-TIME-002]. No mathematical equation is evaluated.

        """
        gps = TimeStamp(100.0, TimeScale.GPS, EPOCH)
        tai = convert_scale(gps, TimeScale.TAI)
        tt = convert_scale(gps, TimeScale.TT)
        self.assertAlmostEqual(tai.seconds, 119.0, delta=1e-12 * 119.0)
        self.assertAlmostEqual(tt.seconds, 100.0 + 19.0 + 32.184, delta=1e-10)
        self.assertEqual((tai.scale, tai.epoch), (TimeScale.TAI, EPOCH))

    def test_round_trip_and_identity(self) -> None:
        """TT to GPS to TT returns the stamp; same scale is the identity.

        References:
            [EQ-MEAS-TIME-002]. No mathematical equation is evaluated.

        """
        tt = TimeStamp(1234.5, TimeScale.TT, EPOCH)
        back = convert_scale(convert_scale(tt, TimeScale.GPS), TimeScale.TT)
        self.assertAlmostEqual(back.seconds, 1234.5, delta=1e-9)
        self.assertIs(convert_scale(tt, TimeScale.TT), tt)

    def test_offsets_are_parameters(self) -> None:
        """A caller-stated offset replaces the default.

        References:
            [EQ-MEAS-TIME-002]. No mathematical equation is evaluated.

        """
        out = convert_scale(
            TimeStamp(0.0, TimeScale.TAI, EPOCH),
            TimeScale.GPS,
            offsets=ScaleOffsets(gps_minus_tai=-20.0),
        )
        self.assertEqual(out.seconds, -20.0)
        with self.assertRaises(ValueError):
            ScaleOffsets(gps_minus_tai=math.nan)

    def test_relative_clock_is_refused(self) -> None:
        """A relative clock converts neither to nor from an absolute scale.

        References:
            [EQ-MEAS-TIME-001]. No mathematical equation is evaluated.

        """
        rel = TimeStamp(5.0, TimeScale.RELATIVE, "run-17 trigger")
        with self.assertRaises(ValueError):
            convert_scale(rel, TimeScale.TAI)
        with self.assertRaises(ValueError):
            convert_scale(TimeStamp(5.0, TimeScale.TAI, EPOCH), TimeScale.RELATIVE)

    def test_elapsed_refuses_mixed_scales_and_converts_on_request(self) -> None:
        """Plain subtraction refuses; ``elapsed_converted`` converts first.

        References:
            [EQ-MEAS-TIME-001], [EQ-MEAS-TIME-002]. No mathematical equation
            is evaluated.

        """
        a = TimeStamp(100.0, TimeScale.GPS, EPOCH)
        b = TimeStamp(119.0, TimeScale.TAI, EPOCH)
        with self.assertRaises(ValueError):
            elapsed_seconds(b, a)
        self.assertAlmostEqual(elapsed_converted(b, a, TimeScale.TAI), 0.0, delta=1e-12)
        later = TimeStamp(150.0, TimeScale.TAI, EPOCH)
        self.assertAlmostEqual(
            elapsed_converted(later, a, TimeScale.GPS),
            150.0 - 19.0 - 100.0,
            delta=1e-12,
        )
        other = TimeStamp(1.0, TimeScale.TAI, "other epoch")
        with self.assertRaises(ValueError):
            elapsed_converted(other, a, TimeScale.TAI)


class LeapSeconds(unittest.TestCase):
    """UTC conversions need a caller-supplied table [EQ-MEAS-TIME-003]."""

    def test_utc_to_tai_steps(self) -> None:
        """``TAI = UTC + d_k`` with ``d_k`` the entry in force.

        References:
            [EQ-MEAS-TIME-003]. No mathematical equation is evaluated.

        """
        for utc, expected in (
            (500.0, 510.0),
            (999.5, 1009.5),
            (1000.0, 1011.0),
            (4999.5, 5010.5),
            (5000.0, 5012.0),
            (9000.0, 9012.0),
        ):
            got = convert_scale(
                TimeStamp(utc, TimeScale.UTC, EPOCH), TimeScale.TAI, table=table()
            )
            self.assertEqual(got.seconds, expected)

    def test_tai_to_utc_and_round_trip(self) -> None:
        """TAI maps back to UTC outside an inserted second.

        References:
            [EQ-MEAS-TIME-003]. No mathematical equation is evaluated.

        """
        for tai, expected in ((510.0, 500.0), (1011.0, 1000.0), (5012.0, 5000.0)):
            got = convert_scale(
                TimeStamp(tai, TimeScale.TAI, EPOCH), TimeScale.UTC, table=table()
            )
            self.assertEqual(got.seconds, expected)
        for utc in (0.0, 999.25, 1000.0, 3000.0, 5001.5):
            tai = convert_scale(
                TimeStamp(utc, TimeScale.UTC, EPOCH), TimeScale.TAI, table=table()
            )
            back = convert_scale(tai, TimeScale.UTC, table=table())
            self.assertEqual(back.seconds, utc)

    def test_through_gps(self) -> None:
        """UTC 1000 s is TAI 1011 s and GPS 992 s.

        References:
            [EQ-MEAS-TIME-002], [EQ-MEAS-TIME-003]. No mathematical
            equation is evaluated.

        """
        gps = convert_scale(
            TimeStamp(1000.0, TimeScale.UTC, EPOCH), TimeScale.GPS, table=table()
        )
        self.assertEqual(gps.seconds, 992.0)
        back = convert_scale(gps, TimeScale.UTC, table=table())
        self.assertEqual(back.seconds, 1000.0)

    def test_unsupported_conversions_fail(self) -> None:
        """No table, wrong epoch, outside validity or inside a leap second.

        References:
            [EQ-MEAS-TIME-003]. No mathematical equation is evaluated.

        """
        utc = TimeStamp(500.0, TimeScale.UTC, EPOCH)
        with self.assertRaises(ValueError):
            convert_scale(utc, TimeScale.TAI)
        with self.assertRaises(ValueError):
            convert_scale(TimeStamp(1.0, TimeScale.TAI, EPOCH), TimeScale.UTC)
        with self.assertRaises(ValueError):
            convert_scale(
                TimeStamp(500.0, TimeScale.UTC, "other"), TimeScale.TAI, table=table()
            )
        with self.assertRaises(ValueError):
            convert_scale(
                TimeStamp(-1.0, TimeScale.UTC, EPOCH), TimeScale.TAI, table=table()
            )
        with self.assertRaises(ValueError):
            convert_scale(
                TimeStamp(9000.5, TimeScale.UTC, EPOCH), TimeScale.TAI, table=table()
            )
        with self.assertRaises(ValueError):
            convert_scale(
                TimeStamp(9013.0, TimeScale.TAI, EPOCH), TimeScale.UTC, table=table()
            )
        with self.assertRaises(ValueError):
            convert_scale(
                TimeStamp(5.0, TimeScale.TAI, EPOCH), TimeScale.UTC, table=table()
            )
        for tai in (1010.0, 1010.5):  # the inserted second [1010, 1011)
            with self.assertRaises(ValueError):
                convert_scale(
                    TimeStamp(tai, TimeScale.TAI, EPOCH), TimeScale.UTC, table=table()
                )
        with self.assertRaises(ValueError):
            convert_scale(
                TimeStamp(1.0, TimeScale.RELATIVE, EPOCH), TimeScale.UTC, table=table()
            )

    def test_table_validation(self) -> None:
        """Unordered, decreasing, empty and short-lived tables are refused.

        References:
            [EQ-MEAS-TIME-003]. No mathematical equation is evaluated.

        """
        for entries, valid in (
            ((), 10.0),
            (((0.0, 10.0), (0.0, 11.0)), 10.0),
            (((0.0, 10.0), (5.0, 9.0)), 10.0),
            (((0.0, 10.0), (5.0, 11.0)), 4.0),
        ):
            with self.assertRaises(ValueError):
                LeapSecondTable(EPOCH, entries, valid)
        with self.assertRaises(ValueError):
            LeapSecondTable(" ", ((0.0, 10.0),), 1.0)


def rot_z(theta: float) -> tuple[tuple[float, ...], ...]:
    """Return the rotation matrix about the third axis.

    Args:
        theta: Angle in radians.

    Returns:
        The 3 x 3 matrix with ``R[0][1] = -sin(theta)``.

    References:
        [EQ-MEAS-TIME-004]. No mathematical equation is evaluated.

    """
    c, s = math.cos(theta), math.sin(theta)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


class Frames(unittest.TestCase):
    """Frame labels, compatibility and rotation [EQ-MEAS-TIME-004]."""

    def test_rotation_value_and_covariance(self) -> None:
        """``R x`` and ``R S R^T`` for a rotation of 0.3 rad about z.

        References:
            [EQ-MEAS-TIME-004]. Formula recomputed from the 2 x 2 block.

        """
        theta = 0.3
        c, s = math.cos(theta), math.sin(theta)
        vec = FramedVector(
            (1.0, 2.0, 3.0),
            "body",
            "m",
            ((1.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 9.0)),
        )
        out = FrameRotation("body", "nav", rot_z(theta)).apply(vec)
        self.assertEqual((out.frame, out.unit), ("nav", "m"))
        expected = (c * 1.0 - s * 2.0, s * 1.0 + c * 2.0, 3.0)
        for got, want in zip(out.values, expected, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12 * max(1.0, abs(want)))
        assert out.covariance is not None
        vxx = c * c * 1.0 + s * s * 4.0
        vyy = s * s * 1.0 + c * c * 4.0
        vxy = c * s * 1.0 - s * c * 4.0
        for got, want in (
            (out.covariance[0][0], vxx),
            (out.covariance[1][1], vyy),
            (out.covariance[0][1], vxy),
            (out.covariance[1][0], vxy),
            (out.covariance[2][2], 9.0),
        ):
            self.assertAlmostEqual(got, want, delta=1e-12 * 9.0)
        trace = sum(out.covariance[i][i] for i in range(3))
        self.assertAlmostEqual(trace, 14.0, delta=1e-12 * 14.0)

    def test_inverse_restores(self) -> None:
        """The inverse rotation returns value and covariance.

        References:
            [EQ-MEAS-TIME-004]. No mathematical equation is evaluated.

        """
        cov = ((2.0, 0.5, 0.0), (0.5, 3.0, 0.1), (0.0, 0.1, 1.0))
        vec = FramedVector((1.0, -2.0, 0.5), "body", "m", cov)
        rotation = FrameRotation("body", "nav", rot_z(1.1))
        back = rotation.inverse().apply(rotation.apply(vec))
        self.assertEqual(back.frame, "body")
        assert back.covariance is not None
        for got, want in zip(back.values, vec.values, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)
        for row_g, row_w in zip(back.covariance, cov, strict=True):
            for got, want in zip(row_g, row_w, strict=True):
                self.assertAlmostEqual(got, want, delta=1e-12 * 3.0)

    def test_no_silent_conversion(self) -> None:
        """Arithmetic across frames, a wrong-frame rotation and units refuse.

        References:
            [EQ-MEAS-TIME-004]. No mathematical equation is evaluated.

        """
        a = FramedVector((1.0, 0.0, 0.0), "body", "m")
        b = FramedVector((1.0, 0.0, 0.0), "nav", "m")
        with self.assertRaises(ValueError):
            add_framed(a, b)
        with self.assertRaises(ValueError):
            subtract_framed(a, b)
        with self.assertRaises(ValueError):
            FrameRotation("nav", "ecef", rot_z(0.1)).apply(a)
        with self.assertRaises(ValueError):
            add_framed(a, FramedVector((1.0, 0.0, 0.0), "body", "km"))
        self.assertEqual(add_framed(a, a).values, (2.0, 0.0, 0.0))
        self.assertEqual(subtract_framed(a, a).values, (0.0, 0.0, 0.0))

    def test_covariances_add_and_one_sided_is_refused(self) -> None:
        """Independent covariances add; one covariance alone is refused.

        References:
            [EQ-MEAS-TIME-004]. No mathematical equation is evaluated.

        """
        a = FramedVector((1.0, 2.0), "f", "m", ((1.0, 0.0), (0.0, 2.0)))
        b = FramedVector((0.5, 0.5), "f", "m", ((3.0, 0.0), (0.0, 4.0)))
        self.assertEqual(subtract_framed(a, b).covariance, ((4.0, 0.0), (0.0, 6.0)))
        with self.assertRaises(ValueError):
            add_framed(a, FramedVector((0.5, 0.5), "f", "m"))

    def test_rotation_checks(self) -> None:
        """Non-orthonormal, reflecting and same-frame matrices are refused.

        References:
            [EQ-MEAS-TIME-004]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            FrameRotation("a", "b", ((1.0, 0.0), (0.0, 1.1)))
        with self.assertRaises(ValueError):
            FrameRotation("a", "b", ((1.0, 0.0), (0.0, -1.0)))
        reflection = FrameRotation(
            "a", "b", ((1.0, 0.0), (0.0, -1.0)), allow_reflection=True
        )
        self.assertEqual(
            reflection.apply(FramedVector((1.0, 2.0), "a")).values[1], -2.0
        )
        with self.assertRaises(ValueError):
            FrameRotation("a", "a", ((1.0, 0.0), (0.0, 1.0)))
        with self.assertRaises(ValueError):
            FrameRotation("a", "b", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
        with self.assertRaises(ValueError):
            FrameRotation("a", "b", ((1.0,),), tolerance=0.0)
        with self.assertRaises(ValueError):
            FrameRotation("a", "b", ((1.0,),)).apply(FramedVector((1.0, 2.0), "a"))

    def test_vector_validation(self) -> None:
        """Empty frames, asymmetric or wrong-sized covariances are refused.

        References:
            [EQ-MEAS-TIME-004]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            FramedVector((1.0,), " ")
        with self.assertRaises(ValueError):
            FramedVector((), "f")
        with self.assertRaises(ValueError):
            FramedVector((1.0, 2.0), "f", "", ((1.0, 0.5), (0.0, 1.0)))
        with self.assertRaises(ValueError):
            FramedVector((1.0, 2.0), "f", "", ((1.0,),))
        with self.assertRaises(ValueError):
            FramedVector((1.0,), "f", "", ((-1.0,),))


class SourceRecord(unittest.TestCase):
    """Canonical record of one measurement source [EQ-MEAS-SRC-002]."""

    def source(self) -> MeasurementSource:
        """Return a source with every field set.

        Returns:
            A reference-scoped Type B source.

        References:
            [EQ-MEAS-SRC-002]. No mathematical equation is evaluated.

        """
        return MeasurementSource(
            "ref-thermometer",
            0.05,
            EvaluationType.TYPE_B,
            SourceScope.REFERENCE,
            SourceLaw.RECTANGULAR,
            "K",
            12.0,
            "certificate uncertainty",
        )

    def test_canonical_text_and_digest(self) -> None:
        """The text is the sorted compact JSON; the digest is its SHA-256.

        References:
            [EQ-MEAS-SRC-002]. Recomputed with ``json`` and ``hashlib``.

        """
        src = self.source()
        document = {
            "kind": "MeasurementSource",
            "schema_version": 1,
            "source_id": "ref-thermometer",
            "standard_uncertainty": 0.05,
            "evaluation": "B",
            "scope": "reference",
            "law": "rectangular",
            "unit": "K",
            "degrees_of_freedom": 12.0,
            "description": "certificate uncertainty",
        }
        text = json.dumps(document, sort_keys=True, separators=(",", ":"))
        self.assertEqual(src.canonical_json(), text)
        digest = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
        self.assertEqual(src.digest(), digest)

    def test_round_trip_including_infinite_dof(self) -> None:
        """``from_json`` restores the source; infinite dof survives.

        References:
            [EQ-MEAS-SRC-002]. No mathematical equation is evaluated.

        """
        for src in (self.source(), MeasurementSource("s", 1.0)):
            back = MeasurementSource.from_json(src.canonical_json())
            self.assertEqual(back, src)
            self.assertEqual(back.digest(), src.digest())

    def test_digest_changes_with_content(self) -> None:
        """Changing any field changes the digest.

        References:
            [EQ-MEAS-SRC-002]. No mathematical equation is evaluated.

        """
        base = self.source()
        other = MeasurementSource(
            base.source_id, 0.06, base.evaluation, base.scope, base.law, base.unit,
            base.degrees_of_freedom, base.description,
        )  # fmt: skip
        self.assertNotEqual(base.digest(), other.digest())

    def test_unknown_version_kind_and_fields_refused(self) -> None:
        """An unknown schema version, kind, extra or missing field raises.

        References:
            [EQ-MEAS-SRC-002]. No mathematical equation is evaluated.

        """
        document = json.loads(self.source().canonical_json())
        for change in (
            {"schema_version": 2},
            {"schema_version": None},
            {"kind": "ObservationBatch"},
            {"surprise": 1},
        ):
            with self.assertRaises(ValueError):
                MeasurementSource.from_json(json.dumps({**document, **change}))
        del document["scope"]
        with self.assertRaises(ValueError):
            MeasurementSource.from_json(json.dumps(document))
        with self.assertRaises(ValueError):
            MeasurementSource.from_json("[1, 2]")


if __name__ == "__main__":
    unittest.main()
