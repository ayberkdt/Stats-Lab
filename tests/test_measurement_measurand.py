"""Tests for measurand definitions, unit expressions and timestamps.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name; analytic values are compared at relative 1e-12 with the
formula recomputed here, stored values within half a unit of their last
digit.

References:
    [REF-JCGM-200-2012], [REF-JCGM-100-2008], [REF-BIPM-SI-2019].

"""

from __future__ import annotations

import math
import unittest

from probstat.foundations import (
    ScaleType,
    TimeScale,
    TimeStamp,
    amplitude_level_db,
    convert_timestamp,
    elapsed_seconds,
    parse_unit,
    power_level_db,
)
from probstat.measurement import (
    Measurand,
    MeasurandUndefinedError,
    MeasurementProcedure,
    variance_shares,
)
from probstat.uq import MeasurementSource, SourceGraph, SourceObservation, SourceScope


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


# ---------------------------------------------------------------- units


class UnitExpressionTests(unittest.TestCase):
    """Restricted unit-expression parser."""

    def test_prefixed_symbol_keeps_kind_and_scale(self) -> None:
        """A prefix multiplies the scale and keeps the registered kind."""
        u = parse_unit("uV")
        self.assertEqual(u.kind, "electric potential difference")
        self.assertAlmostEqual(u.scale, 1e-6, delta=1e-18)
        self.assertEqual(parse_unit("km").scale, 1000.0)

    def test_registered_compound_is_returned_as_registered(self) -> None:
        """``N*m`` is the registered torque unit; ``rad/s`` likewise."""
        self.assertEqual(parse_unit("N*m").kind, "torque")
        self.assertIs(parse_unit("rad/s"), parse_unit("rad/s"))

    def test_compound_needs_kind(self) -> None:
        """A compound's dimension does not identify its kind."""
        with self.assertRaisesRegex(ValueError, "explicit kind"):
            parse_unit("m/s^2")
        u = parse_unit("m/s^2", kind="acceleration")
        self.assertEqual(str(u.dimension), "L T^-2")

    def test_parenthesized_denominator(self) -> None:
        """``W/(m^2*K)`` has dimension M T^-3 Theta^-1 and scale 1."""
        u = parse_unit("W/(m^2*K)", kind="heat transfer coefficient")
        self.assertEqual(str(u.dimension), "M T^-3 Theta^-1")
        self.assertEqual(u.scale, 1.0)

    def test_prefixed_compound_scale(self) -> None:
        """``kN*mm`` is 1e3 * 1e-3 = 1 N m."""
        u = parse_unit("kN*mm", kind="torque")
        self.assertTrue(math.isclose(u.scale, 1.0, rel_tol=1e-12))

    def test_ambiguous_and_invalid_expressions_are_refused(self) -> None:
        """Ambiguous, logarithmic, affine compound and unknown symbols."""
        cases = {
            "J/kg*K": "ambiguous",
            "m/s/s": "more than one",
            "dB": "logarithmic",
            "degC*m": "affine",
            "kdegC": "unknown",
            "kkg": "unknown",
            "foo": "unknown",
            "m^x": "integer",
            "m s": "spaces",
        }
        for text, message in cases.items():
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                parse_unit(text, kind="any")

    def test_kind_mismatch_is_refused(self) -> None:
        """A single factor cannot be relabelled with another kind."""
        with self.assertRaisesRegex(ValueError, "not 'energy'"):
            parse_unit("Pa", kind="energy")

    def test_levels_in_decibels(self) -> None:
        """Power level 10 log10 r and amplitude level 20 log10 r."""
        self.assertTrue(math.isclose(power_level_db(2.0), 10.0 * math.log10(2.0)))
        self.assertTrue(math.isclose(amplitude_level_db(2.0), 20.0 * math.log10(2.0)))
        self.assertEqual(power_level_db(100.0), 20.0)
        for f in (power_level_db, amplitude_level_db):
            with self.subTest(f=f.__name__), self.assertRaises(ValueError):
                f(0.0)


# ---------------------------------------------------------------- time


class TimeStampTests(unittest.TestCase):
    """Timestamps with scale and epoch."""

    def test_elapsed_on_same_scale_and_epoch(self) -> None:
        """The difference of two compatible timestamps."""
        a = TimeStamp(10.5, TimeScale.TAI, "run-1")
        b = TimeStamp(12.0, TimeScale.TAI, "run-1")
        self.assertEqual(elapsed_seconds(b, a), 1.5)

    def test_mixed_scale_or_epoch_is_refused(self) -> None:
        """UTC and TAI differ by leap seconds; epochs must agree."""
        a = TimeStamp(0.0, TimeScale.UTC, "e")
        with self.assertRaisesRegex(ValueError, "cannot be subtracted"):
            elapsed_seconds(TimeStamp(1.0, TimeScale.TAI, "e"), a)
        with self.assertRaisesRegex(ValueError, "epochs"):
            elapsed_seconds(TimeStamp(1.0, TimeScale.UTC, "f"), a)

    def test_conversion_only_identity(self) -> None:
        """Conversion between scales fails explicitly."""
        a = TimeStamp(0.0, TimeScale.GPS, "1980-01-06T00:00:00")
        self.assertIs(convert_timestamp(a, TimeScale.GPS), a)
        with self.assertRaisesRegex(ValueError, "leap-second"):
            convert_timestamp(a, TimeScale.UTC)

    def test_epoch_required(self) -> None:
        """A timestamp without an epoch is refused."""
        with self.assertRaises(ValueError):
            TimeStamp(0.0, TimeScale.RELATIVE, " ")


# ---------------------------------------------------------------- measurand


class MeasurandTests(StoredValueMixin):
    """Measurand definitions and method-defined quantities."""

    def test_undefined_measurand_is_refused(self) -> None:
        """An empty definition raises with a diagnostic naming what to state."""
        with self.assertRaisesRegex(MeasurandUndefinedError, "time interval"):
            Measurand("T", " ", "K", ScaleType.INTERVAL)

    def test_method_defined_needs_procedure(self) -> None:
        """A method-defined measurand without procedure is refused."""
        with self.assertRaisesRegex(MeasurandUndefinedError, "procedure"):
            Measurand(
                "HRC",
                "Rockwell C hardness of block B",
                "HRC",
                ScaleType.ORDINAL,
                method_defined=True,
            )
        with self.assertRaises(MeasurandUndefinedError):
            MeasurementProcedure("ISO 6508-1", "")

    def test_nominal_property_is_examined_not_measured(self) -> None:
        """VIM 1.30: a nominal property has no magnitude."""
        colour = Measurand("colour", "colour class of sample S", "1", "nominal")
        self.assertFalse(colour.is_measurement)
        length = Measurand("L", "length of gauge block G at 20 degC", "mm", "ratio")
        self.assertTrue(length.is_measurement)

    def test_fx_02_gum_h6_hardness_budget(self) -> None:
        """FX-02-GUM-H6: u_c^2 0.30717, u_c 0.5542, 64.0 HRC, share 0.814."""
        d_bar, s_p, resolution, x, z = 36.0, 0.45, 0.1, 0.015, 0.002
        variances = {
            "repeatability": s_p**2 / 5.0,
            "resolution": resolution**2 / 12.0,
            "standard_machine_comparison": 0.1**2 / 6.0,
            "calibration_machine_comparison": 0.11**2 / 6.0,
            "transfer_block": (x * d_bar) ** 2 / 24.0,
            "national_standard": 0.5**2,
        }
        stored = {
            "repeatability": "0.0405",
            "resolution": "0.0008333",
            "standard_machine_comparison": "0.001667",
            "calibration_machine_comparison": "0.002017",
            "transfer_block": "0.01215",
            "national_standard": "0.25",
        }
        for name, text in stored.items():
            with self.subTest(term=name):
                self.assertStored(variances[name], text)
        procedure = MeasurementProcedure(
            "Rockwell C", "GUM H.6", definitional_source="national_standard"
        )
        shares = variance_shares(variances, procedure=procedure)
        self.assertTrue(
            math.isclose(
                shares.combined_variance, math.fsum(variances.values()), rel_tol=1e-12
            )
        )
        self.assertStored(shares.combined_variance, "0.30717")
        self.assertStored(shares.combined_uncertainty, "0.5542")
        self.assertStored(shares.combined_uncertainty * z, "0.00111")
        self.assertStored(100.0 - d_bar, "64.0")
        self.assertEqual(shares.dominant, "national_standard")
        assert shares.definitional_share is not None
        self.assertStored(shares.definitional_share, "0.814")
        self.assertEqual(shares.irreducible_by_repetition, ("national_standard",))
        hardness = Measurand(
            "HRC",
            "Rockwell C hardness of test block B at 23 degC",
            "HRC",
            ScaleType.ORDINAL,
            procedure=procedure,
            method_defined=True,
        )
        self.assertTrue(hardness.is_measurement)

    def test_variance_shares_validation(self) -> None:
        """Negative, all-zero and unknown named components are refused."""
        with self.assertRaises(ValueError):
            variance_shares({"a": -1.0})
        with self.assertRaises(ValueError):
            variance_shares({"a": 0.0})
        with self.assertRaises(ValueError):
            variance_shares({"a": 1.0}, irreducible=("b",))
        with self.assertRaises(ValueError):
            variance_shares(
                {"a": 1.0},
                procedure=MeasurementProcedure("p", "1", definitional_source="b"),
            )


# ---------------------------------------------------------------- weighing


def tn1900_e1_graph(*, shared_reference: bool) -> SourceGraph:
    """Return the four weighings of FX-02-TN1900-E1 as a source graph.

    Args:
        shared_reference: Whether the two reference weighings name one
            reference container.

    Returns:
        The graph with observations ``c_P``, ``c_E``, ``c_R1``, ``c_R2``.

    References:
        [REF-POSSOLO-2015]. No mathematical equation is evaluated.

    """
    balance = (0.0001, 0.0001, 0.0002, 0.0003)
    sources = [MeasurementSource("container", 0.005, scope=SourceScope.REFERENCE)]
    sources += [
        MeasurementSource(f"balance{i}", u, scope=SourceScope.OBSERVATION)
        for i, u in enumerate(balance)
    ]
    sens = {"container": 1.0} | {f"balance{i}": 1.0 for i in range(len(balance))}
    keys = {"c_P": "P", "c_E": "E", "c_R1": "R", "c_R2": "R"}
    if not shared_reference:
        keys |= {"c_R1": "R1", "c_R2": "R2"}
    return SourceGraph(
        sources,
        [SourceObservation(o, sens, {"reference": k}) for o, k in keys.items()],
    )


class WeighingTests(StoredValueMixin):
    """NIST TN 1900 Example 1."""

    def test_fx_02_tn1900_e1_shared_reference(self) -> None:
        """FX-02-TN1900-E1: m_P 50.284 g, u 0.0071134 g; 0.01003 g if split."""
        readings = (53.768, 3.436, 3.428, 3.476)
        weights = (1.0, -1.0, 1.0, -1.0)
        m_p = math.fsum(w * c for w, c in zip(weights, readings, strict=True))
        self.assertStored(m_p, "50.284")
        graph = tn1900_e1_graph(shared_reference=True)
        cov = graph.covariance()
        balance_var = math.fsum(u**2 for u in (0.0001, 0.0001, 0.0002, 0.0003))
        single = 0.005**2 + balance_var
        self.assertTrue(math.isclose(cov[0][0], single, rel_tol=1e-12))
        self.assertStored(math.sqrt(cov[0][0]), "0.00501498")
        diff_var = cov[2][2] + cov[3][3] - 2.0 * cov[2][3]
        self.assertTrue(math.isclose(diff_var, 2.0 * balance_var, rel_tol=1e-9))
        self.assertStored(math.sqrt(diff_var), "0.000547723")
        var = graph.combination_variance(weights)
        self.assertTrue(
            math.isclose(var, 2.0 * single + 2.0 * balance_var, rel_tol=1e-12)
        )
        u = math.sqrt(var)
        self.assertStored(u, "0.0071134")
        self.assertStored(m_p - 1.96 * u, "50.2701")
        self.assertStored(m_p + 1.96 * u, "50.2979")
        split = tn1900_e1_graph(shared_reference=False).combination_variance(weights)
        self.assertTrue(math.isclose(split, 4.0 * single, rel_tol=1e-12))
        self.assertStored(math.sqrt(split), "0.01003")


if __name__ == "__main__":
    unittest.main()
