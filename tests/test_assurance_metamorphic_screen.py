"""Tests of the screen for results that depend on the unit or the origin of the data.

The screen (``tools/metamorphic_screen.py``) is tested on small functions
written here, whose behaviour is known by construction: a variance formed
from the mean of the squares cancels under an offset, a root of a sum of
squares overflows for large data, and their centred and scaled forms do
neither. The expected verdicts follow from those constructions, not from a
run of the screen. One library function with a known closed form is
screened as an end-to-end check.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import random
import sys
import unittest
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "metamorphic_screen.py"
_SPEC = importlib.util.spec_from_file_location("metamorphic_screen", _TOOL)
assert _SPEC is not None and _SPEC.loader is not None
screen = importlib.util.module_from_spec(_SPEC)
sys.modules["metamorphic_screen"] = screen
_SPEC.loader.exec_module(screen)


def _mean(values: Sequence[float]) -> float:
    """Return the correctly rounded mean."""
    return math.fsum(values) / len(values)


def _raw_moment_variance(values: Sequence[float]) -> float:
    """Return the mean of the squares minus the square of the mean."""
    mean = _mean(values)
    return math.fsum(v * v for v in values) / len(values) - mean * mean


def _centred_variance(values: Sequence[float]) -> float:
    """Return the mean of the squared deviations from the mean."""
    mean = _mean(values)
    return math.fsum((v - mean) ** 2 for v in values) / len(values)


def _unscaled_root_mean_square(values: Sequence[float]) -> float:
    """Return the root of the mean of the squares, squaring the data as given."""
    return math.sqrt(math.fsum(v * v for v in values) / len(values))


def _scaled_root_mean_square(values: Sequence[float]) -> float:
    """Return the root mean square from data divided by their largest magnitude."""
    largest = max(abs(v) for v in values)
    return largest * math.sqrt(
        math.fsum((v / largest) ** 2 for v in values) / len(values)
    )


def _zero_below_a_floor(values: Sequence[float]) -> float:
    """Return the spread, or zero when it is below an absolute floor."""
    spread = max(values) - min(values)
    return spread if spread > 1e-100 else 0.0


@dataclasses.dataclass(frozen=True)
class _Summary:
    """A result with a location, a spread and a count."""

    location: float
    spread: float
    count: int
    label: str


def _summary(values: Sequence[float]) -> _Summary:
    """Return the mean, the range and the number of values."""
    return _Summary(_mean(values), max(values) - min(values), len(values), "summary")


class LeavesTests(unittest.TestCase):
    """Numbers are found by their path; other content is skipped."""

    def test_dataclass_fields_and_nested_containers(self) -> None:
        """Fields, tuple items and dictionary values are followed."""
        result = (
            _Summary(1.5, 2.0, 3, "s"),
            [4.0, (5.0,)],
            {"k": 6.0},
            None,
            "text",
            True,
        )
        found = screen.leaves(result)
        self.assertEqual(
            found,
            {
                "[0].location": 1.5,
                "[0].spread": 2.0,
                "[0].count": 3.0,
                "[1][0]": 4.0,
                "[1][1][0]": 5.0,
                "[2]['k']": 6.0,
            },
        )

    def test_a_bare_number_is_called_value(self) -> None:
        """A function that returns one number has one leaf."""
        self.assertEqual(screen.leaves(2.5), {"value": 2.5})

    def test_complex_numbers_give_two_leaves(self) -> None:
        """Real and imaginary parts are screened separately."""
        self.assertEqual(
            screen.leaves((1.0 + 2.0j,)), {"[0].real": 1.0, "[0].imag": 2.0}
        )


class ScreenableTests(unittest.TestCase):
    """Only functions whose required parameters can be supplied are screened."""

    def test_sample_parameters_are_accepted(self) -> None:
        """One or two samples, with or without defaulted parameters."""

        def one(values: Sequence[float], *, method: str = "a") -> float:
            """Return a number."""
            return 0.0

        def two(x: Sequence[float], y: Sequence[float]) -> float:
            """Return a number."""
            return 0.0

        self.assertEqual(screen.screenable(one), ("values",))
        self.assertEqual(screen.screenable(two), ("x", "y"))

    def test_a_known_dimensionless_parameter_is_supplied(self) -> None:
        """A probability is given by name and is not scaled."""

        def quantile(values: Sequence[float], probability: float) -> float:
            """Return a number."""
            return 0.0

        self.assertEqual(screen.screenable(quantile), ("values", "probability"))

    def test_an_unknown_required_parameter_excludes_the_function(self) -> None:
        """A parameter with a unit that the screen cannot guess is not invented."""

        def needs_bandwidth(values: Sequence[float], bandwidth: float) -> float:
            """Return a number."""
            return 0.0

        def no_sample(probability: float) -> float:
            """Return a number."""
            return 0.0

        self.assertIsNone(screen.screenable(needs_bandwidth))
        self.assertIsNone(screen.screenable(no_sample))

    def test_a_seed_with_a_default_is_supplied(self) -> None:
        """A default seed may draw from the operating system; the screen fixes it."""

        def restarts(values: Sequence[float], *, seed: int | None = None) -> float:
            """Return a number."""
            return 0.0

        self.assertEqual(screen.screenable(restarts), ("values", "seed"))

    def test_a_required_seed_is_named_once(self) -> None:
        """A seed without a default is already among the required parameters."""

        def draws(values: Sequence[float], seed: int) -> float:
            """Return a number."""
            return 0.0

        self.assertEqual(screen.screenable(draws), ("values", "seed"))


class UnitScreenTests(unittest.TestCase):
    """A change of the unit by a power of two is exact: a deviation is the routine's."""

    def setUp(self) -> None:
        """Use a fresh set of samples."""
        self.samples = screen._Samples()

    def test_squaring_unscaled_data_is_flagged(self) -> None:
        """The mean square of data near 2^531 is beyond the largest double.

        The squares are ``2^1062`` times numbers of order one, and the
        largest double is below ``2^1024``; at ``2^-664`` the squares
        underflow to zero. The scale-one behaviour (degree one) is
        therefore lost at the six largest and at four smallest scales.
        """
        found = screen.unit_screen(
            _unscaled_root_mean_square, "rms", ("values",), self.samples
        )
        changes = {d.change for d in found}
        for exponent in (531, 664, 830, 997, -664, -830, -997):
            self.assertIn(f"2^{exponent}", changes)
        for exponent in (332, -332, 500, -500):
            self.assertNotIn(f"2^{exponent}", changes)
        self.assertTrue(all(d.kind == "unit" for d in found))

    def test_scaling_first_passes(self) -> None:
        """Dividing by the largest magnitude keeps every square near one."""
        found = screen.unit_screen(
            _scaled_root_mean_square, "rms", ("values",), self.samples
        )
        self.assertEqual(found, [])

    def test_an_absolute_floor_is_flagged_as_a_wrong_value(self) -> None:
        """A spread replaced by zero below 1e-100 is reported with both numbers."""
        found = screen.unit_screen(
            _zero_below_a_floor, "spread", ("values",), self.samples
        )
        self.assertEqual(
            {d.change for d in found},
            {"2^-500", "2^-531", "2^-664", "2^-830", "2^-997"},
        )
        self.assertTrue(all(d.got == "0.0" and d.leaf == "value" for d in found))

    def test_degrees_are_found_per_leaf(self) -> None:
        """A mean and a range are of degree one; the count does not move."""
        found = screen.unit_screen(_summary, "summary", ("values",), self.samples)
        self.assertEqual(found, [])

    def test_a_variance_is_not_checked_where_it_is_not_representable(self) -> None:
        """A degree-two leaf beyond ``2^1000`` is skipped, not reported."""
        found = screen.unit_screen(
            _centred_variance, "variance", ("values",), self.samples
        )
        leaves = {(d.change, d.leaf) for d in found if d.leaf}
        self.assertEqual(leaves, set())


class OffsetScreenTests(unittest.TestCase):
    """The samples are multiples of 1/1024, so the shifted data are exact."""

    def setUp(self) -> None:
        """Use a fresh set of samples."""
        self.samples = screen._Samples()

    def test_raw_moment_variance_is_flagged(self) -> None:
        """At an offset of 2^30 the squares are near 2^60 and carry no fraction.

        The mean of the squares and the square of the mean agree to about
        ``2^60`` and are each rounded to ``2^8`` or coarser, so their
        difference, a number of order one, is noise.
        """
        found = screen.offset_screen(
            _raw_moment_variance, "variance", ("values",), self.samples
        )
        changes = {d.change for d in found}
        self.assertIn(f"{2.0**30:g}", changes)
        self.assertIn(f"{2.0**40:g}", changes)
        values = [Fraction(v) for v in self.samples.signed("values")]
        mean = sum(values) / len(values)
        exact = float(sum((v - mean) ** 2 for v in values) / len(values))
        for deviation in found:
            self.assertEqual(deviation.leaf, "value")
            self.assertAlmostEqual(float(deviation.want) / exact, 1.0, delta=1e-12)
            self.assertGreater(abs(float(deviation.got) - exact), 1e-6 * exact)

    def test_centred_variance_passes(self) -> None:
        """Deviations from the mean are of order one at every offset."""
        found = screen.offset_screen(
            _centred_variance, "variance", ("values",), self.samples
        )
        self.assertEqual(found, [])

    def test_location_moves_with_the_offset_and_spread_does_not(self) -> None:
        """The mean is equivariant, the range invariant, the count invariant."""
        found = screen.offset_screen(_summary, "summary", ("values",), self.samples)
        self.assertEqual(found, [])

    def test_a_function_that_draws_is_compared_under_one_seed(self) -> None:
        """Without a seed two calls on the same data differ; with one they agree.

        The range of exactly shifted data is exact, so the only difference
        between two calls is the draw.
        """

        def jittered_range(
            values: Sequence[float], *, seed: int | None = None
        ) -> float:
            """Return the range of the data plus one draw from the seed."""
            return max(values) - min(values) + random.Random(seed).random()

        self.assertNotEqual(jittered_range([0.0, 1.0]), jittered_range([0.0, 1.0]))
        parameters = screen.screenable(jittered_range)
        self.assertEqual(parameters, ("values", "seed"))
        found = screen.offset_screen(
            jittered_range, "jittered_range", parameters, self.samples
        )
        self.assertEqual(found, [])


class RunTests(unittest.TestCase):
    """The driver finds functions by module and reports what it could not screen."""

    def test_library_mean_passes_both_screens(self) -> None:
        """``fsum_mean`` is an exactly rounded mean: degree one, equivariant."""
        from uncertis.core._scalar import fsum_mean

        samples = screen._Samples()
        self.assertEqual(
            screen.unit_screen(fsum_mean, "mean", ("values",), samples), []
        )
        self.assertEqual(
            screen.offset_screen(fsum_mean, "mean", ("values",), samples), []
        )

    def test_report_counts_functions_and_flags_by_name(self) -> None:
        """A report lists each flagged function once, sorted."""
        report = screen.ScreenReport()
        report.deviations.append(screen.Deviation("b.f", "unit", "2^531", "", "E", ""))
        report.deviations.append(
            screen.Deviation("a.g", "offset", "1e+12", "value", "1", "2")
        )
        report.deviations.append(screen.Deviation("b.f", "unit", "2^664", "", "E", ""))
        self.assertEqual(report.flagged(), ["a.g", "b.f"])

    def test_expected_names_file_decides_the_exit_status(self) -> None:
        """With ``--expect`` the status is zero only when the flagged set matches."""
        import contextlib
        import io
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            listed = Path(folder) / "expected.txt"
            listed.write_text("# none expected\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                status = screen.main(["uncertis.core._scalar", "--expect", str(listed)])
            self.assertEqual(status, 0, out.getvalue())
            listed.write_text("uncertis.core._scalar.not_there\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                status = screen.main(["uncertis.core._scalar", "--expect", str(listed)])
            self.assertEqual(status, 1)
            self.assertIn(
                "expected, not flagged: uncertis.core._scalar.not_there", out.getvalue()
            )

    def test_a_sample_does_not_depend_on_what_was_drawn_before(self) -> None:
        """The sample of a parameter is the same in any order of first use."""
        first = screen._Samples()
        second = screen._Samples()
        values = first.signed("values")
        second.signed("x")
        second.positive("values")
        second.signed("readings")
        self.assertEqual(second.signed("values"), values)
        self.assertEqual(first.positive("weights"), second.positive("weights"))
        self.assertNotEqual(first.signed("x"), values)
        self.assertNotEqual(first.positive("values"), values)
        self.assertTrue(all(value * 1024.0 == int(value * 1024.0) for value in values))

    def test_a_skipped_function_is_not_called(self) -> None:
        """A name in ``skip`` is counted and neither screened nor flagged."""
        whole = screen.run(["uncertis.stats.descriptive.robust_mean"], kinds=("unit",))
        name = "uncertis.stats.descriptive.robust_mean.catoni_mean"
        self.assertIn(name, whole.flagged())
        part = screen.run(
            ["uncertis.stats.descriptive.robust_mean"], kinds=("unit",), skip={name}
        )
        self.assertEqual(part.skipped, [name])
        self.assertNotIn(name, part.flagged())
        self.assertEqual(part.candidates, whole.candidates)
        self.assertEqual(part.screened, whole.screened - 1)

    def test_expected_file_separates_compared_and_uncompared_names(self) -> None:
        """A name after ``?`` is read as not called; comments are dropped."""
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            listed = Path(folder) / "expected.txt"
            listed.write_text(
                "a.f  # a named refusal\n\n# a comment\n"
                "? b.slow  # near the limit\n?c.g\n",
                encoding="utf-8",
            )
            self.assertEqual(
                screen._expected(str(listed)), ({"a.f"}, {"b.slow", "c.g"})
            )

    def test_a_run_that_matches_has_no_difference(self) -> None:
        """The expected set and nothing abandoned give no line."""
        self.assertEqual(screen.compare_with_expected({"a.f"}, [], {"a.f"}, set()), [])

    def test_each_kind_of_difference_is_named(self) -> None:
        """A new flag, a missing flag and a call without a result each get a line."""
        lines = screen.compare_with_expected(
            {"a.f", "a.new"}, ["b.slow"], {"a.f", "a.gone"}, set()
        )
        self.assertEqual(
            lines,
            [
                "not expected: a.new",
                "expected, not flagged: a.gone",
                "no result, not listed with '?': b.slow",
            ],
        )

    def test_an_uncompared_name_may_be_flagged_pass_or_not_return(self) -> None:
        """Any of the three outcomes of an uncompared function is accepted."""
        uncompared = {"b.slow"}
        self.assertEqual(
            screen.compare_with_expected({"b.slow"}, [], set(), uncompared), []
        )
        self.assertEqual(screen.compare_with_expected(set(), [], set(), uncompared), [])
        self.assertEqual(
            screen.compare_with_expected(set(), ["b.slow"], set(), uncompared), []
        )

    def test_an_uncompared_name_does_not_excuse_another_function(self) -> None:
        """Only the listed name is exempt."""
        lines = screen.compare_with_expected({"a.new"}, ["c.slow"], set(), {"b.slow"})
        self.assertEqual(
            lines, ["not expected: a.new", "no result, not listed with '?': c.slow"]
        )


if __name__ == "__main__":
    unittest.main()
