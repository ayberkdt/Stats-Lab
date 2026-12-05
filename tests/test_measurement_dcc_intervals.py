"""Tests for the certificate reader and the calibration-interval rules.

The roadmap catalogue has no fixture for either part. The expected numbers
are therefore of two kinds, both stated where they are used: values written
in the test's own XML fragment (and recomputed from it), and values of the
rules of ILAC-G24:2007 / OIML D 10:2007 (section 3, Methods 1, 3 and 4)
worked by hand. The optional test reads the public example certificate only
when ``UNCERTIS_DCC_SAMPLE`` names a copy whose SHA-256 matches the pinned
digest; its expected numbers are the ones printed in that file.

References:
    [REF-PTB-DCC-MASS-SET], [REF-ILAC-G24-OIML-D10-2007],
    [EQ-MEAS-TRC-008], [EQ-MEAS-TRC-009], [EQ-MEAS-TRC-010].

"""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from uncertis.measurement import (
    OIML_D10_METHODS,
    DccDocument,
    DccQuantity,
    IntervalAction,
    check_trigger,
    read_dcc,
    read_dcc_file,
    staircase_history,
    staircase_step,
    usage_status,
    write_dcc,
)

SAMPLE_SHA256 = "dbb0db2a61586db263e5c63f6dc4771c0a0f23a8f9d1e731dedece84aa1ad226"

FRAGMENT = """<?xml version="1.0" encoding="utf-8"?>
<dcc:digitalCalibrationCertificate
    xmlns:dcc="https://ptb.de/dcc" xmlns:si="https://ptb.de/si"
    schemaVersion="3.2.1">
  <dcc:measurementResults>
    <dcc:measurementResult refId="item1">
      <dcc:name><dcc:content lang="en">mass calibration</dcc:content></dcc:name>
      <dcc:influenceConditions>
        <dcc:influenceCondition refType="basic_temperature">
          <dcc:name><dcc:content>temperature</dcc:content></dcc:name>
          <dcc:data>
            <dcc:quantity refType="basic_mean">
              <si:real>
                <si:value>294.05</si:value>
                <si:unit>\\kelvin</si:unit>
                <si:expandedUnc>
                  <si:uncertainty>0.50</si:uncertainty>
                  <si:coverageFactor>2</si:coverageFactor>
                  <si:coverageProbability>0.95</si:coverageProbability>
                </si:expandedUnc>
              </si:real>
            </dcc:quantity>
          </dcc:data>
        </dcc:influenceCondition>
      </dcc:influenceConditions>
      <dcc:results>
        <dcc:result refType="mass_conventionalMass">
          <dcc:name><dcc:content>Conventional mass</dcc:content></dcc:name>
          <dcc:data>
            <dcc:quantity refType="basic_nominalValue">
              <dcc:name><dcc:content>Nominal value</dcc:content></dcc:name>
              <si:real><si:value>5</si:value><si:unit>\\gram</si:unit></si:real>
            </dcc:quantity>
            <dcc:quantity refType="basic_measuredValue">
              <si:real>
                <si:value>5.0004</si:value>
                <si:unit>\\gram</si:unit>
                <si:expandedUnc>
                  <si:uncertainty>0.0006</si:uncertainty>
                  <si:coverageFactor>2</si:coverageFactor>
                  <si:coverageProbability>0.95</si:coverageProbability>
                </si:expandedUnc>
              </si:real>
            </dcc:quantity>
            <dcc:quantity refType="basic_text">
              <dcc:name><dcc:content>no number</dcc:content></dcc:name>
            </dcc:quantity>
          </dcc:data>
        </dcc:result>
      </dcc:results>
    </dcc:measurementResult>
  </dcc:measurementResults>
</dcc:digitalCalibrationCertificate>
"""


def wrap(real: str) -> str:
    """Return a minimal certificate holding one quantity with ``real``.

    Args:
        real: The text of an ``si:real`` element.

    Returns:
        The XML text.

    References:
        [REF-PTB-DCC-MASS-SET]. No mathematical equation is evaluated.

    """
    return (
        '<dcc:digitalCalibrationCertificate xmlns:dcc="https://ptb.de/dcc" '
        'xmlns:si="https://ptb.de/si"><dcc:measurementResults>'
        "<dcc:measurementResult><dcc:results><dcc:result><dcc:data>"
        f"<dcc:quantity>{real}</dcc:quantity>"
        "</dcc:data></dcc:result></dcc:results></dcc:measurementResult>"
        "</dcc:measurementResults></dcc:digitalCalibrationCertificate>"
    )


class FragmentReaderTests(unittest.TestCase):
    """The reader on a hand-written fragment."""

    def test_dcc_fragment_values(self) -> None:
        """Values, unit text, uncertainty, factor and probability as written."""
        doc = read_dcc(FRAGMENT)
        self.assertEqual(doc.schema_version, "3.2.1")
        self.assertEqual(doc.skipped, 1)  # the quantity without si:real
        self.assertEqual(len(doc.quantities), 3)
        temperature, nominal, measured = doc.quantities
        self.assertEqual(temperature.section, "influenceCondition")
        self.assertEqual(temperature.group_name, "temperature")
        self.assertEqual(temperature.group_ref_type, "basic_temperature")
        self.assertEqual(temperature.value, 294.05)
        self.assertEqual(temperature.unit, "\\kelvin")
        self.assertEqual(temperature.expanded_uncertainty, 0.5)
        self.assertEqual(nominal.name, "Nominal value")
        self.assertEqual(nominal.label, "Nominal value")
        self.assertIsNone(nominal.expanded_uncertainty)
        self.assertIsNone(nominal.standard_uncertainty())
        self.assertEqual(measured.name, None)
        self.assertEqual(measured.label, "basic_measuredValue")
        self.assertEqual(measured.section, "result")
        self.assertEqual(measured.subject, "item1")
        self.assertEqual(measured.measurement_name, "mass calibration")
        self.assertEqual(measured.value, 5.0004)
        self.assertEqual(measured.expanded_uncertainty, 0.0006)
        self.assertEqual(measured.coverage_factor, 2.0)
        self.assertEqual(measured.coverage_probability, 0.95)

    def test_dcc_standard_uncertainty_is_u_over_k(self) -> None:
        """EQ-MEAS-TRC-008: u = U / k, recomputed here at relative 1e-12."""
        measured = read_dcc(FRAGMENT).select(ref_type="basic_measuredValue")[0]
        expected = 0.0006 / 2.0
        got = measured.standard_uncertainty()
        assert got is not None
        self.assertLessEqual(abs(got - expected), 1e-12 * expected)

    def test_dcc_select(self) -> None:
        """Selection by reference type, subject and section."""
        doc = read_dcc(FRAGMENT)
        self.assertEqual(len(doc.select(section="result")), 2)
        self.assertEqual(len(doc.select(subject="item1")), 3)
        self.assertEqual(doc.select(subject="other"), ())
        self.assertEqual(len(doc.select(ref_type="basic_mean")), 1)

    def test_dcc_bytes_equal_text(self) -> None:
        """Bytes and text give the same document."""
        self.assertEqual(read_dcc(FRAGMENT), read_dcc(FRAGMENT.encode("utf-8")))

    def test_dcc_file_reader(self) -> None:
        """The file reader checks the size and reads the same document."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fragment.xml"
            path.write_text(FRAGMENT, encoding="utf-8")
            self.assertEqual(read_dcc_file(path), read_dcc(FRAGMENT))
            with self.assertRaises(ValueError):
                read_dcc_file(path, max_bytes=100)


class RefusalTests(unittest.TestCase):
    """What the reader refuses."""

    def test_dcc_doctype_refused(self) -> None:
        """A DOCTYPE with an entity is refused, never expanded."""
        text = '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY e "x">]>' + wrap(
            "<si:real><si:value>1</si:value><si:unit>\\one</si:unit></si:real>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            read_dcc(text)
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            read_dcc("<!DOCTYPE dcc:digitalCalibrationCertificate>" + wrap(""))

    def test_dcc_external_entity_refused(self) -> None:
        """An external entity declaration is refused before any lookup."""
        text = (
            '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY e SYSTEM "file:///x">]>'
            "<r>&e;</r>"
        )
        with self.assertRaises(ValueError):
            read_dcc(text)

    def test_dcc_structure_refused(self) -> None:
        """Wrong root, missing results, bad numbers and size are refused."""
        with self.assertRaises(ValueError):
            read_dcc("<a/>")
        with self.assertRaises(ValueError):
            read_dcc("<a")
        root = '<dcc:digitalCalibrationCertificate xmlns:dcc="https://ptb.de/dcc"/>'
        with self.assertRaisesRegex(ValueError, "measurementResults"):
            read_dcc(root)
        with self.assertRaisesRegex(ValueError, "not a number"):
            read_dcc(
                wrap("<si:real><si:value>x</si:value><si:unit>u</si:unit></si:real>")
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            read_dcc(
                wrap("<si:real><si:value>nan</si:value><si:unit>u</si:unit></si:real>")
            )
        with self.assertRaisesRegex(ValueError, "si:unit"):
            read_dcc(wrap("<si:real><si:value>1</si:value></si:real>"))
        with self.assertRaisesRegex(ValueError, "uncertainty"):
            read_dcc(
                wrap(
                    "<si:real><si:value>1</si:value><si:unit>u</si:unit>"
                    "<si:expandedUnc/></si:real>"
                )
            )
        with self.assertRaisesRegex(ValueError, "larger"):
            read_dcc(FRAGMENT, max_bytes=100)

    def test_dcc_quantity_validation(self) -> None:
        """A quantity refuses inconsistent numbers."""
        with self.assertRaises(ValueError):
            DccQuantity(float("inf"), "u")
        with self.assertRaises(ValueError):
            DccQuantity(1.0, " ")
        with self.assertRaises(ValueError):
            DccQuantity(1.0, "u", section="other")
        with self.assertRaises(ValueError):
            DccQuantity(1.0, "u", coverage_factor=2.0)
        with self.assertRaises(ValueError):
            DccQuantity(1.0, "u", expanded_uncertainty=-1.0)
        with self.assertRaises(ValueError):
            DccQuantity(1.0, "u", expanded_uncertainty=1.0, coverage_factor=0.0)
        with self.assertRaises(ValueError):
            DccQuantity(1.0, "u", expanded_uncertainty=1.0, coverage_probability=1.0)


class WriterTests(unittest.TestCase):
    """The writer and the round trip."""

    def synthetic(self) -> tuple[DccQuantity, ...]:
        """Return a small synthetic certificate in the writer's order.

        Returns:
            Quantities of two measurement results.

        References:
            [EQ-MEAS-TRC-008]. No mathematical equation is evaluated.

        """
        return (
            DccQuantity(
                294.05,
                "\\kelvin",
                ref_type="basic_mean",
                section="influenceCondition",
                group_name="temperature <°C & co>",
                group_ref_type="basic_temperature",
                subject="a",
                measurement_name="first",
                expanded_uncertainty=0.5,
                coverage_factor=2.0,
                coverage_probability=0.95,
            ),
            DccQuantity(
                1.0,
                "\\kilogram",
                name="Nominal value",
                ref_type="basic_nominalValue",
                group_name="Conventional mass",
                group_ref_type="mass_conventionalMass",
                subject="a",
                measurement_name="first",
            ),
            DccQuantity(
                1.00000012,
                "\\kilogram",
                ref_type="basic_measuredValue",
                group_name="Conventional mass",
                group_ref_type="mass_conventionalMass",
                subject="a",
                measurement_name="first",
                expanded_uncertainty=3e-07,
                coverage_factor=2.0,
                coverage_probability=0.95,
            ),
            DccQuantity(
                2.0000002,
                "\\kilogram",
                ref_type="basic_measuredValue",
                group_name="Conventional mass",
                subject="b",
                measurement_name="second",
                expanded_uncertainty=5.3e-07,
            ),
        )

    def test_dcc_round_trip(self) -> None:
        """Reading what the writer wrote returns the same quantities."""
        quantities = self.synthetic()
        text = write_dcc(quantities)
        back = read_dcc(text)
        self.assertEqual(back.quantities, quantities)
        self.assertEqual(back.schema_version, "3.2.1")
        self.assertEqual(back.skipped, 0)
        self.assertEqual(write_dcc(back.quantities), text)

    def test_dcc_round_trip_is_exact_for_floats(self) -> None:
        """Numbers are written with repr and read back bit for bit."""
        value = 0.1 + 0.2
        q = DccQuantity(value, "\\one", expanded_uncertainty=1e-300)
        back = read_dcc(write_dcc([q])).quantities[0]
        self.assertEqual(back.value, value)
        self.assertEqual(back.expanded_uncertainty, 1e-300)

    def test_dcc_writer_orders_influence_before_results(self) -> None:
        """Influence conditions are written before results of one subject."""
        result = DccQuantity(1.0, "u", subject="s")
        condition = DccQuantity(2.0, "u", subject="s", section="influenceCondition")
        back = read_dcc(write_dcc([result, condition])).quantities
        self.assertEqual(back, (condition, result))

    def test_dcc_writer_refuses_forbidden_characters(self) -> None:
        """A control character XML 1.0 cannot hold is refused."""
        with self.assertRaises(ValueError):
            write_dcc([DccQuantity(1.0, "u\x01")])
        with self.assertRaises(ValueError):
            write_dcc([DccQuantity(1.0, "u", name="a\x00b")])

    def test_dcc_writer_is_not_a_complete_certificate(self) -> None:
        """The output declares the namespaces and has no administrative data."""
        text = write_dcc(self.synthetic())
        self.assertIn('xmlns:dcc="https://ptb.de/dcc"', text)
        self.assertNotIn("administrativeData", text)
        self.assertEqual(isinstance(read_dcc(text), DccDocument), True)


class SampleCertificateTests(unittest.TestCase):
    """Optional test on the public example certificate."""

    def test_dcc_ptb_mass_set_sample(self) -> None:
        """Reads the pinned PTB sample when supplied; values as printed in it."""
        location = os.environ.get("UNCERTIS_DCC_SAMPLE")
        if not location:
            self.skipTest("not run: UNCERTIS_DCC_SAMPLE is not set")
        path = Path(location)
        if not path.is_file():
            self.skipTest("not run: UNCERTIS_DCC_SAMPLE does not name a file")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != SAMPLE_SHA256:
            self.skipTest(f"not run: SHA-256 {digest} differs from the pinned one")
        doc = read_dcc_file(path)
        self.assertEqual(doc.schema_version, "3.2.1")
        self.assertEqual(doc.skipped, 0)
        self.assertEqual(len(doc.quantities), 14)
        self.assertEqual(len(doc.select(section="influenceCondition")), 8)
        two = {q.ref_type: q for q in doc.select(subject="weightABC1234")}
        one = {q.ref_type: q for q in doc.select(subject="weightABC5678")}
        # Values printed in the file (lines 356-368 and 524-537).
        self.assertEqual(two["basic_nominalValue"].value, 2.0)
        self.assertEqual(two["basic_measuredValue"].value, 2.00000020)
        self.assertEqual(two["basic_measuredValue"].unit, "\\kilogram")
        self.assertEqual(two["basic_measuredValue"].expanded_uncertainty, 0.00000053)
        self.assertEqual(two["basic_measuredValue"].coverage_factor, 2.0)
        self.assertEqual(two["basic_measuredValue"].coverage_probability, 0.95)
        self.assertEqual(two["basic_measurementError"].value, 0.0000002)
        self.assertEqual(one["basic_nominalValue"].value, 1.0)
        self.assertEqual(one["basic_measuredValue"].value, 1.00000012)
        self.assertEqual(one["basic_measuredValue"].expanded_uncertainty, 0.00000030)
        self.assertEqual(one["basic_measurementError"].value, 0.0000001)
        self.assertEqual(one["basic_measurementError"].expanded_uncertainty, 0.0000003)
        density = two["basic_referencedValue"]
        self.assertEqual(density.value, 8010.0)
        self.assertEqual(density.unit, "\\kilogram\\metre\\tothe(-3)")
        self.assertEqual(density.expanded_uncertainty, 30.0)
        # A write and read of what was read returns the same numbers.
        again = read_dcc(write_dcc(doc.quantities))
        self.assertEqual(
            [(q.value, q.expanded_uncertainty) for q in again.quantities],
            [(q.value, q.expanded_uncertainty) for q in doc.quantities],
        )


class StaircaseTests(unittest.TestCase):
    """Method 1 of OIML D 10 section 3 (EQ-MEAS-TRC-009), worked by hand."""

    rule = {
        "extend_factor": 1.5,
        "shorten_factor": 0.5,
        "minimum": 3.0,
        "maximum": 24.0,
    }

    def test_staircase_extends_within_eighty_percent(self) -> None:
        """E = 0.5 L gives 12 * 1.5 = 18; e = 0.8 L is still extended."""
        step = staircase_step(0.5, 1.0, 12.0, **self.rule)
        self.assertEqual(step.action, IntervalAction.EXTEND)
        self.assertEqual(step.interval_after, 18.0)
        self.assertFalse(step.clipped)
        self.assertTrue(step.requires_review)
        again = staircase_step(-0.8, 1.0, 12.0, **self.rule)
        self.assertEqual(again.action, IntervalAction.EXTEND)
        self.assertEqual(again.ratio, 0.8)

    def test_staircase_keeps_between_eighty_and_hundred(self) -> None:
        """E = 0.9 L and e = L keep the interval (a reading of the text)."""
        for e in (0.9, 1.0):
            step = staircase_step(e, 1.0, 12.0, **self.rule)
            self.assertEqual(step.action, IntervalAction.KEEP)
            self.assertEqual(step.interval_after, 12.0)

    def test_staircase_shortens_outside_the_error(self) -> None:
        """E = 1.2 L gives 12 * 0.5 = 6."""
        step = staircase_step(-1.2, 1.0, 12.0, **self.rule)
        self.assertEqual(step.action, IntervalAction.SHORTEN)
        self.assertEqual(step.interval_after, 6.0)

    def test_staircase_is_clipped_to_the_bounds(self) -> None:
        """Extremes are not reached: 24 * 1.5 -> 24 and 4 * 0.5 -> 3."""
        top = staircase_step(0.1, 1.0, 24.0, **self.rule)
        self.assertEqual(top.interval_after, 24.0)
        self.assertTrue(top.clipped)
        bottom = staircase_step(2.0, 1.0, 4.0, **self.rule)
        self.assertEqual(bottom.interval_after, 3.0)
        self.assertTrue(bottom.clipped)

    def test_staircase_history_replay(self) -> None:
        """12 -> 18 -> 24 (27 clipped) -> 24 (36 clipped) -> 12 -> 12."""
        steps = staircase_history([0.3, 0.5, 0.7, 1.3, 0.9], 1.0, 12.0, **self.rule)
        self.assertEqual([s.interval_after for s in steps], [18, 24, 24, 12, 12])
        self.assertEqual([s.clipped for s in steps], [False, True, True, False, False])
        self.assertEqual(steps[3].interval_before, 24.0)

    def test_staircase_threshold_parameter(self) -> None:
        """A threshold of 0.5 keeps e = 0.6 L, which 0.8 would extend."""
        keep = staircase_step(0.6, 1.0, 12.0, extend_threshold=0.5, **self.rule)
        self.assertEqual(keep.action, IntervalAction.KEEP)

    def test_staircase_in_hours_of_use(self) -> None:
        """Method 3 keeps the rule and changes the unit: 500 h -> 750 h."""
        step = staircase_step(
            0.2,
            1.0,
            500.0,
            extend_factor=1.5,
            shorten_factor=0.5,
            minimum=100.0,
            maximum=2000.0,
        )
        self.assertEqual(step.interval_after, 750.0)

    def test_staircase_validation(self) -> None:
        """Invalid arguments are refused."""
        with self.assertRaises(ValueError):
            staircase_step(0.1, 0.0, 12.0, **self.rule)
        with self.assertRaises(ValueError):
            staircase_step(0.1, 1.0, 30.0, **self.rule)  # above the maximum
        with self.assertRaises(ValueError):
            staircase_step(float("nan"), 1.0, 12.0, **self.rule)
        with self.assertRaises(ValueError):
            staircase_step(0.1, 1.0, 12.0, **{**self.rule, "extend_factor": 1.0})
        with self.assertRaises(ValueError):
            staircase_step(0.1, 1.0, 12.0, **{**self.rule, "shorten_factor": 1.0})
        with self.assertRaises(ValueError):
            staircase_step(0.1, 1.0, 12.0, **{**self.rule, "minimum": 30.0})
        with self.assertRaises(ValueError):
            staircase_step(0.1, 1.0, 12.0, extend_threshold=1.5, **self.rule)
        with self.assertRaises(ValueError):
            staircase_history([], 1.0, 12.0, **self.rule)


class UsageAndCheckTests(unittest.TestCase):
    """Methods 3 and 4 (EQ-MEAS-TRC-010), worked by hand."""

    def test_usage_status(self) -> None:
        """450 of 500 h leaves 50; 500 h is due; 520 h is overdue by 20."""
        status = usage_status(450.0, 500.0)
        self.assertEqual((status.remaining, status.due), (50.0, False))
        self.assertTrue(usage_status(500.0, 500.0).due)
        late = usage_status(520.0, 500.0)
        self.assertEqual((late.remaining, late.due), (-20.0, True))
        with self.assertRaises(ValueError):
            usage_status(-1.0, 500.0)
        with self.assertRaises(ValueError):
            usage_status(1.0, 0.0)

    def test_check_trigger_first_outside(self) -> None:
        """The first check beyond L = 1 is index 2 at time 30; largest 1.2."""
        result = check_trigger(
            [0.2, -0.5, 1.1, 0.4, -1.2], 1.0, times=[0, 10, 30, 40, 50]
        )
        self.assertTrue(result.triggered)
        self.assertEqual(result.first_index, 2)
        self.assertEqual(result.first_time, 30.0)
        self.assertEqual(result.largest_ratio, 1.2)
        self.assertEqual(result.checks, 5)

    def test_check_trigger_inside(self) -> None:
        """A check exactly at the error does not trigger."""
        result = check_trigger([0.2, -1.0], 1.0)
        self.assertFalse(result.triggered)
        self.assertIsNone(result.first_index)
        self.assertIsNone(result.first_time)
        self.assertEqual(result.largest_ratio, 1.0)

    def test_check_trigger_validation(self) -> None:
        """Empty checks, bad tolerance and mismatched times are refused."""
        with self.assertRaises(ValueError):
            check_trigger([], 1.0)
        with self.assertRaises(ValueError):
            check_trigger([0.1], -1.0)
        with self.assertRaises(ValueError):
            check_trigger([0.1, 0.2], 1.0, times=[0.0])

    def test_method_catalogue_is_honest(self) -> None:
        """Methods 2 and 5 are listed as not implemented, with the reason."""
        self.assertEqual(sorted(OIML_D10_METHODS), [1, 2, 3, 4, 5])
        implemented = {k for k, v in OIML_D10_METHODS.items() if v[1]}
        self.assertEqual(implemented, {1, 3, 4})
        self.assertIn("no formula", OIML_D10_METHODS[2][2])


if __name__ == "__main__":
    unittest.main()
