"""Boundary tests for the guard branches of the small ``uncertis.core`` modules.

Each test drives one refusal, shortcut or fallback of the scalar helpers, the
campaign report and preregistration records, the evidence records, the random
streams, the seed lineage, the scale types, the units and the resource
records, and states what the routine must do there.

Expected values come from closed forms (``logsumexp`` of two minus infinities),
exact ``Fraction`` searches written out in the test (the zero-failure size, the
unit conversions), hand derivations stated in the docstrings, or ``mpmath`` at
60 digits (the normal-theory sample size near a tie). Messages are matched by
the fragment that names the reason.

References:
    [EQ-INF-CI-ZERO-001], [EQ-INF-CI-NMEAN-001], [EQ-MEAS-OBS-005],
    [EQ-MEAS-UNIT-001], [EQ-MEAS-SCALE-001], [EQ-RNG-SPLITMIX-001].

"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any
from unittest import mock

from uncertis.core import (
    CampaignReport,
    CampaignReportError,
    Preregistration,
    RandomStream,
    ResultEvidence,
    SeedLineage,
    campaign_report_from_stored,
    derive_seed,
    evaluate_sample_size_rule,
    load_stored_campaign_report,
    validate_campaign_report,
)
from uncertis.core import resource_records as resources
from uncertis.core import units as unit_module
from uncertis.core._scalar import logsumexp, zero_failure_size
from uncertis.core.campaign_report import _binomial_cdf
from uncertis.core.evidence_records import DesignCandidate, ObservationBatch
from uncertis.core.random_streams import splitmix64
from uncertis.core.scales import ScaleType, is_admissible, meaningfulness
from uncertis.core.units import (
    Dimension,
    QuantityValue,
    Unit,
    convert_covariance,
    difference_unit,
    parse_unit,
    quantity_sum,
    unit,
)

try:
    import mpmath
except ImportError as error:  # the sample size reference needs mpmath
    raise unittest.SkipTest("mpmath is not installed") from error


def _report(**changes: Any) -> CampaignReport:
    """Return a small valid campaign report with the given fields replaced.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    fields: dict[str, Any] = {
        "case_id": "T-1",
        "title": "toy",
        "command": "python toy.py",
        "seed_lineage": {"root_seed": 7},
        "assumptions": ["noise is Gaussian"],
        "objective_history": [3.0, 2.0, 1.0],
    }
    fields.update(changes)
    return CampaignReport(**fields)


def _prereg_fields(**changes: Any) -> dict[str, Any]:
    """Return the fields of a valid preregistration with some replaced.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    fields: dict[str, Any] = {
        "prereg_id": "PR-1",
        "hypothesis": "coverage is at least 93 percent",
        "estimator": "empirical coverage",
        "sample_size_rule": "500 replications",
        "stopping_rule": "fixed sample",
        "decision_rule": "pass above 0.93",
        "registered_at": "2026-12-05T08:00:00+00:00",
        "parameters": {"level": 0.95, "seeds": [1, 2]},
    }
    fields.update(changes)
    return fields


class ScalarGuardTests(unittest.TestCase):
    """The shortcuts of ``logsumexp`` and of the zero-failure size.

    The first is the ``-inf`` exit; the second the neighbour search.

    References:
        [EQ-INV-OLX-005], [EQ-INF-CI-ZERO-001].

    """

    def test_logsumexp_of_minus_infinities_is_minus_infinity(self) -> None:
        """``log(exp(-inf) + exp(-inf)) = log 0 = -inf``, not ``nan``.

        References:
            [EQ-INV-OLX-005]. Closed form: the sum of two zeros is zero.

        """
        self.assertEqual(logsumexp([-math.inf, -math.inf]), -math.inf)

    def test_zero_failure_size_steps_down_from_an_overshooting_quotient(self) -> None:
        """The size steps down where the log quotient rounds up.

        It is the smallest ``n`` with ``(3/4)^n <= 1 - c``.

        ``c`` is the double near ``1 - (3/4)^9``; the ceiling of the quotient
        ``log(1 - c) / log(3/4)`` is above 9 in binary64 although the exact
        inequality already holds at 9 (checked below by a ``Fraction`` search
        over ``n``).

        References:
            [EQ-INF-CI-ZERO-001]. Oracle: smallest ``n`` in exact rational
            arithmetic on the two doubles.

        """
        confidence = 0.9249153137207031
        violation = 0.25
        exact_alpha = Fraction(1) - Fraction(confidence)
        exact_survival = Fraction(1) - Fraction(violation)
        expected = 1
        while exact_survival**expected > exact_alpha:
            expected += 1
        self.assertEqual(expected, 9)
        self.assertGreater(
            math.ceil(math.log1p(-confidence) / math.log1p(-violation)), expected
        )
        self.assertEqual(zero_failure_size(confidence, violation), expected)
        self.assertEqual(
            evaluate_sample_size_rule(
                {
                    "kind": "zero_failure",
                    "n": 9,
                    "confidence": confidence,
                    "violation_level": violation,
                }
            ),
            expected,
        )

    def test_zero_failure_size_steps_up_from_an_undershooting_quotient(self) -> None:
        """The size steps up where the log quotient rounds down.

        It is the smallest ``n`` with ``(7/8)^n <= 1 - c``.

        For ``c = 0.9470120440637096`` the quotient ``log(1 - c) / log(7/8)``
        ceils to 22 in binary64 although ``(7/8)^22`` exceeds ``1 - c`` in
        exact arithmetic (checked below by a ``Fraction`` search over ``n``).

        References:
            [EQ-INF-CI-ZERO-001]. Oracle: smallest ``n`` in exact rational
            arithmetic on the two doubles.

        """
        confidence = 0.9470120440637096
        violation = 0.125
        exact_alpha = Fraction(1) - Fraction(confidence)
        exact_survival = Fraction(1) - Fraction(violation)
        expected = 1
        while exact_survival**expected > exact_alpha:
            expected += 1
        self.assertEqual(expected, 23)
        self.assertEqual(
            math.ceil(math.log1p(-confidence) / math.log1p(-violation)), 22
        )
        self.assertEqual(zero_failure_size(confidence, violation), expected)


class SampleSizeRuleGuardTests(unittest.TestCase):
    """The binomial helper guards and the neighbour search of the mean rule.

    References:
        [EQ-INF-CI-CP-002], [EQ-INF-CI-NMEAN-001].

    """

    def test_binomial_cdf_limits(self) -> None:
        """The binomial distribution function at the edges.

        ``P(X <= k)`` is 0 below the support, 1 at ``k >= n``, 1 for ``p = 0``
        and 0 for ``p = 1``.

        References:
            [EQ-INF-CI-CP-002]. Closed forms of the cumulative distribution
            function at the edges of ``(k, p)``.

        """
        self.assertEqual(_binomial_cdf(5, -1, 0.3), 0.0)
        self.assertEqual(_binomial_cdf(5, 5, 0.3), 1.0)
        self.assertEqual(_binomial_cdf(5, 9, 0.3), 1.0)
        self.assertEqual(_binomial_cdf(5, 2, 0.0), 1.0)
        self.assertEqual(_binomial_cdf(5, 2, 1.0), 0.0)

    def _true_size(self, sigma: float, half_width: float, level: float) -> int:
        """Return ``ceil((z sigma / h)^2)`` with the normal quantile at 60 digits.

        References:
            [EQ-INF-CI-NMEAN-001]. ``mpmath`` quantile of the standard normal.

        """
        with mpmath.workdps(60):
            quantile = mpmath.sqrt(2) * mpmath.erfinv(mpmath.mpf(level))
            ratio = quantile * mpmath.mpf(sigma) / mpmath.mpf(half_width)
            return int(mpmath.ceil(ratio * ratio))

    def test_mean_size_rounds_up_where_the_float_quotient_is_just_below(self) -> None:
        """A half width just below the 6-observation target needs 7.

        The half width is one rounding below the target.

        ``half_width = 0.8001519460592181`` is below ``z / sqrt(6)`` for
        ``level = 0.95`` by an amount the quotient ``(z sigma / h)^2`` hides in
        binary64 (it rounds to 6); the exact reference gives 7.

        References:
            [EQ-INF-CI-NMEAN-001]. Reference: 60-digit quantile.

        """
        rule = {
            "kind": "mean_half_width",
            "n": 7,
            "sigma": 1.0,
            "half_width": 0.8001519460592181,
            "level": 0.95,
        }
        self.assertEqual(self._true_size(1.0, 0.8001519460592181, 0.95), 7)
        self.assertEqual(evaluate_sample_size_rule(rule), 7)

    def test_mean_size_steps_down_where_the_float_quotient_is_just_above(self) -> None:
        """A half width at the 2-observation target is met by 2 observations, not 3.

        ``half_width = 0.9061938024368233`` is ``z / sqrt(2)`` for
        ``level = 0.8`` rounded to a double; the quotient ``(z sigma / h)^2``
        evaluates above 2 in binary64, the 60-digit reference gives 2.

        References:
            [EQ-INF-CI-NMEAN-001]. Reference: 60-digit quantile.

        """
        rule = {
            "kind": "mean_half_width",
            "n": 2,
            "sigma": 1.0,
            "half_width": 0.9061938024368233,
            "level": 0.8,
        }
        self.assertEqual(self._true_size(1.0, 0.9061938024368233, 0.8), 2)
        self.assertEqual(evaluate_sample_size_rule(rule), 2)


class PreregistrationGuardTests(unittest.TestCase):
    """Refusals of the preregistration record and of its JSON form.

    References:
        [EQ-MEAS-OBS-005].

    """

    def test_parameters_must_be_a_mapping(self) -> None:
        """A list of parameters is refused with the reason named.

        References:
            [EQ-MEAS-OBS-005]. Message fragment.

        """
        with self.assertRaisesRegex(
            CampaignReportError, "parameters must be a mapping"
        ):
            Preregistration(**_prereg_fields(parameters=[1, 2]))

    def test_from_json_refuses_foreign_documents(self) -> None:
        """Foreign documents are not preregistrations.

        A JSON array, another kind and another schema version are refused.

        References:
            [EQ-MEAS-OBS-005]. Message fragment.

        """
        record = Preregistration(**_prereg_fields())
        other_kind = json.loads(record.canonical_json())
        other_kind["kind"] = "Report"
        other_version = json.loads(record.canonical_json())
        other_version["schema_version"] = 99
        for text in ("[1, 2]", json.dumps(other_kind), json.dumps(other_version)):
            with self.subTest(text=text[:30]):
                with self.assertRaisesRegex(
                    CampaignReportError, "not a Preregistration of a known version"
                ):
                    Preregistration.from_json(text)

    def test_from_json_names_a_missing_field(self) -> None:
        """A document without ``prereg_id`` is refused with the field named.

        References:
            [EQ-MEAS-OBS-005]. Message fragment.

        """
        record = Preregistration(**_prereg_fields())
        doc = json.loads(record.canonical_json())
        del doc["prereg_id"]
        with self.assertRaisesRegex(CampaignReportError, "missing field.*prereg_id"):
            Preregistration.from_json(json.dumps(doc))


class CampaignReportGuardTests(unittest.TestCase):
    """Refusals of the report constructor, its schema check and its renderings.

    References:
        [EQ-MEAS-OBS-005].

    """

    def test_constructor_refusals(self) -> None:
        """Each malformed field is refused with its own reason.

        References:
            [EQ-MEAS-OBS-005]. Message fragments.

        """
        cases = (
            ({"profile": 3}, "profile must be text"),
            ({"objective_history": 5}, "objective_history must be a list or mapping"),
            (
                {"claims_statistical_target": "yes"},
                "claims_statistical_target must be a bool",
            ),
            (
                {"preregistration_digest": "sha256:xyz", "run_started_at": "x"},
                "not a sha256 digest",
            ),
            ({"run_started_at": 5}, "run_started_at must be text"),
        )
        for changes, fragment in cases:
            with self.subTest(fragment=fragment):
                with self.assertRaisesRegex(CampaignReportError, fragment):
                    _report(**changes)

    def test_markdown_without_source_and_with_a_list_history(self) -> None:
        """The rendering omits an empty source and sizes a list history.

        A report without a source has no source line; a list history is
        summarised by its length.

        References:
            [EQ-MEAS-OBS-005]. The history ``[3.0, 2.0, 1.0]`` has three items.

        """
        text = _report().to_markdown()
        self.assertNotIn("- Source:", text)
        self.assertIn("## Objective history\n\n- list of 3\n", text)

    def test_schema_check_lists_each_problem(self) -> None:
        """The schema check names every independent problem of a damaged document.

        References:
            [EQ-MEAS-OBS-005]. Message fragments.

        """
        doc = json.loads(_report().canonical_json())
        doc["case_id"] = "  "
        del doc["assumptions"]
        del doc["objective_history"]
        doc["run_started_at"] = 5
        problems = validate_campaign_report(doc)
        self.assertIn("case_id must be nonempty text", problems)
        self.assertIn("section assumptions is missing", problems)
        self.assertIn("section objective_history is missing", problems)
        self.assertIn("run_started_at must be text", problems)

        doc = json.loads(_report().canonical_json())
        doc["objective_history"] = "flat"
        self.assertIn(
            "section objective_history must be a list or mapping",
            validate_campaign_report(doc),
        )

    def _stored(self) -> dict[str, Any]:
        """Return a minimal stored study with every section the adapter needs.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        stored: dict[str, Any] = {
            "case": "S-1",
            "command": "python s.py",
            "assumptions": [],
            "unresolved_findings": [],
            "objective_history": [1.0, 0.5],
        }
        for name in (
            "problem_definition",
            "units",
            "derivative_provider",
            "backend",
            "optimizer_settings",
            "linear_solver_settings",
            "model_and_mesh_version",
            "seed_lineage",
            "budgets",
            "failure_handling",
            "kkt_or_residual_evidence",
            "validation_plan",
            "studies",
            "timing_seconds",
        ):
            stored[name] = {"k": 1}
        return stored

    def test_stored_study_with_nan_is_refused(self) -> None:
        """A stored study that holds a NaN is not plain finite data and is refused.

        References:
            [EQ-MEAS-OBS-005]. Message fragment.

        """
        stored = self._stored()
        report = campaign_report_from_stored(stored, source_label="s.json")
        self.assertEqual(report.case_id, "S-1")
        stored["objective_history"] = [1.0, math.nan]
        with self.assertRaisesRegex(
            CampaignReportError, "the stored data is not plain"
        ):
            campaign_report_from_stored(stored, source_label="s.json")

    def test_stored_file_that_is_not_an_object_is_refused(self) -> None:
        """A stored result file holding a JSON array is refused.

        References:
            [EQ-MEAS-OBS-005]. Message fragment.

        """
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "list.json"
            file.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaisesRegex(
                CampaignReportError, "the stored document is not an object"
            ):
                load_stored_campaign_report(file)


class EvidenceRecordGuardTests(unittest.TestCase):
    """Refusals of the observation, design and result records.

    References:
        [EQ-MEAS-OBS-004], [EQ-MEAS-OBS-005].

    """

    def test_text_sequences_must_be_sequences_of_text(self) -> None:
        """A bare string and a non-text item are refused for a text sequence field.

        References:
            [EQ-MEAS-OBS-005]. Message fragments.

        """
        with self.assertRaisesRegex(TypeError, "not one string"):
            DesignCandidate("c", instrument_ids="ab")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "must contain only text"):
            DesignCandidate("c", instrument_ids=(1,))  # type: ignore[arg-type]

    def test_factor_keys_must_be_text(self) -> None:
        """A factor mapping with an integer key is refused.

        References:
            [EQ-MEAS-OBS-005]. Message fragment.

        """
        with self.assertRaisesRegex(ValueError, "factors keys must be text"):
            DesignCandidate("c", factors={1: 2.0})  # type: ignore[arg-type]

    def test_negative_resource_is_refused(self) -> None:
        """A negative resource amount is refused.

        References:
            [EQ-MEAS-OBS-005]. Message fragment.

        """
        with self.assertRaisesRegex(ValueError, "resources must be nonnegative"):
            DesignCandidate("c", resources={"memory": -1.0})

    def test_negative_cost_and_numerical_error_of_a_result_are_refused(self) -> None:
        """A result with a negative cost or a negative numerical error is refused.

        References:
            [EQ-MEAS-OBS-005]. Message fragments.

        """
        with self.assertRaisesRegex(ValueError, "cost must be nonnegative"):
            ResultEvidence("r", "m", "k", cost=-1.0)
        with self.assertRaisesRegex(ValueError, "numerical_error must be nonnegative"):
            ResultEvidence("r", "m", "k", numerical_error=-1.0)

    def test_empty_observation_identifier_is_refused(self) -> None:
        """An empty observation identifier is refused even when it is unique.

        References:
            [EQ-MEAS-OBS-004]. Message fragment.

        """
        with self.assertRaisesRegex(ValueError, "observation_ids must be nonempty"):
            ObservationBatch("b", ("",), (1.0,), ("m",))

    def test_covariance_entries_and_diagonal_are_checked(self) -> None:
        """A non-finite covariance entry and a negative variance are refused.

        References:
            [EQ-MEAS-OBS-004]. Message fragments.

        """
        ids = ("a", "b")
        with self.assertRaisesRegex(ValueError, "entries must be finite"):
            ObservationBatch(
                "b",
                ids,
                (1.0, 2.0),
                ("m", "m"),
                covariance=((1.0, 0.0), (0.0, math.inf)),
            )
        with self.assertRaisesRegex(ValueError, "diagonal must be nonnegative"):
            ObservationBatch(
                "b", ids, (1.0, 2.0), ("m", "m"), covariance=((1.0, 0.0), (0.0, -1.0))
            )


class RandomStreamGuardTests(unittest.TestCase):
    """Type and range refusals of the stream helpers and of the seed lineage.

    References:
        [EQ-RNG-SPLITMIX-001], [EQ-MEAS-OBS-006].

    """

    def test_boolean_state_seed_key_and_count_are_refused(self) -> None:
        """A bool is not an integer for the finalizer, a key, a seed or a count.

        References:
            [EQ-RNG-SPLITMIX-001]. Messages name the argument.

        """
        with self.assertRaisesRegex(TypeError, "state must be an integer"):
            splitmix64(True)
        with self.assertRaisesRegex(
            TypeError, "stream keys must be integers or strings"
        ):
            derive_seed(1, True)
        with self.assertRaisesRegex(TypeError, "seed must be an integer"):
            RandomStream(True)  # type: ignore[arg-type]
        stream = RandomStream(1)
        for count in (-1, True, 2.0):
            with self.subTest(count=count):
                with self.assertRaisesRegex(ValueError, "count must be a non-negative"):
                    stream.spawn(count)  # type: ignore[arg-type]

    def test_empty_stage_is_refused(self) -> None:
        """A seed lineage with an empty stage name is refused.

        References:
            [EQ-MEAS-OBS-006]. Message fragment.

        """
        with self.assertRaisesRegex(ValueError, "stage must be nonempty"):
            SeedLineage(1, stage="")


class ScaleGuardTests(unittest.TestCase):
    """Refusals and shortcuts of the scale checks.

    References:
        [EQ-MEAS-SCALE-001], [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971].

    """

    def test_only_the_nominal_scale_is_not_a_measurement(self) -> None:
        """Only the nominal scale is not a measurement.

        Every scale above nominal holds quantities (VIM 2.1, note 1).

        References:
            [REF-JCGM-200-2012, entries 1.30 and 2.1].

        """
        self.assertFalse(ScaleType.NOMINAL.is_measurement)
        for scale in (
            ScaleType.ORDINAL,
            ScaleType.INTERVAL,
            ScaleType.RATIO,
            ScaleType.ABSOLUTE,
        ):
            with self.subTest(scale=scale):
                self.assertTrue(scale.is_measurement)

    def test_unknown_statistic_is_refused(self) -> None:
        """A statistic with no rule is a ``KeyError`` naming it.

        References:
            [EQ-MEAS-SCALE-001]. Message fragment.

        """
        with self.assertRaisesRegex(KeyError, "no meaningfulness rule for 'nonsense'"):
            meaningfulness("nonsense", "ratio")

    def test_length_mismatch_is_refused(self) -> None:
        """Sequences of different lengths cannot be compared.

        References:
            [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971]. Message fragment.

        """
        with self.assertRaisesRegex(ValueError, "same length"):
            is_admissible("ratio", [1.0, 2.0], [1.0])

    def test_one_input_with_two_images_is_not_a_map(self) -> None:
        """A relation with two images of one input is no map.

        Sending 1 to both 2 and 3 is admitted by no scale.

        References:
            [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971]. A transformation is a map.

        """
        for scale in ScaleType:
            with self.subTest(scale=scale):
                self.assertFalse(is_admissible(scale, [1.0, 1.0], [2.0, 3.0]))

    def test_nominal_admits_exactly_the_one_to_one_maps(self) -> None:
        """A relabelling that merges two labels is not admissible; one that permutes is.

        References:
            [REF-STEVENS-1946]. Nominal group: one-to-one maps.

        """
        self.assertFalse(is_admissible("nominal", [1.0, 2.0, 3.0], [10.0, 20.0, 10.0]))
        self.assertTrue(is_admissible("nominal", [1.0, 2.0, 3.0], [5.0, -1.0, 7.0]))

    def test_order_reversal_is_not_admissible_above_nominal(self) -> None:
        """An order-reversing map is refused above nominal.

        The ordinal, interval and ratio scales refuse it.

        References:
            [REF-STEVENS-1946]. The group of these scales preserves order.

        """
        for scale in ("ordinal", "interval", "ratio"):
            with self.subTest(scale=scale):
                self.assertFalse(is_admissible(scale, [1.0, 2.0, 3.0], [3.0, 2.0, 1.0]))

    def test_ratio_scale_edge_cases(self) -> None:
        """A similarity fixes zero; a sample of zeros alone is admissible.

        References:
            [REF-STEVENS-1946]. Ratio group: ``y = a x`` with ``a > 0``.

        """
        self.assertFalse(is_admissible("ratio", [0.0, 1.0, 2.0], [1.0, 2.0, 3.0]))
        self.assertTrue(is_admissible("ratio", [0.0, 0.0], [0.0, 0.0]))

    def test_interval_scale_with_one_distinct_value_is_admissible(self) -> None:
        """One distinct value fixes no slope, so any image is an admissible affine map.

        References:
            [REF-STEVENS-1946]. Interval group: ``y = a x + b`` with ``a > 0``.

        """
        self.assertTrue(is_admissible("interval", [3.0, 3.0], [7.0, 7.0]))


class UnitGuardTests(unittest.TestCase):
    """Refusals and fallbacks of the dimension and unit algebra.

    References:
        [REF-BIPM-SI-2019], [EQ-MEAS-UNIT-001], [EQ-MEAS-UNIT-003].

    """

    def test_dimension_exponents_are_validated(self) -> None:
        """Exponents must be integers or fractions, seven of them, with known names.

        References:
            [REF-BIPM-SI-2019]. Message fragments.

        """
        with self.assertRaisesRegex(TypeError, "integers or fractions"):
            Dimension((True, 0, 0, 0, 0, 0, 0))  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "integers or fractions"):
            Dimension((None, 0, 0, 0, 0, 0, 0))  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "exactly seven exponents"):
            Dimension((0, 0, 0))  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "unknown base dimensions"):
            Dimension.of(Q=1)  # type: ignore[arg-type]

    def test_dimensionless_means_all_exponents_zero(self) -> None:
        """The empty dimension is dimensionless; a length is not.

        References:
            [REF-BIPM-SI-2019]. Definition of a quantity of dimension one.

        """
        self.assertTrue(Dimension.of().is_dimensionless)
        self.assertFalse(Dimension.of(L=1).is_dimensionless)

    def test_unit_constructor_refusals(self) -> None:
        """Malformed unit definitions are refused.

        An empty symbol or kind, a foreign dimension and a non-positive scale.

        References:
            [REF-JCGM-200-2012, entry 1.9]. Message fragments.

        """
        length = Dimension.of(L=1)
        with self.assertRaisesRegex(ValueError, "non-empty symbol"):
            Unit(" ", length, "length")
        with self.assertRaisesRegex(ValueError, "quantity kind"):
            Unit("x", length, "")
        with self.assertRaisesRegex(TypeError, "dimension must be a Dimension"):
            Unit("x", (1,), "length")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "scale must be positive"):
            Unit("x", length, "length", scale=0.0)

    def test_si_round_trip_of_the_celsius_scale(self) -> None:
        """``x_SI = scale * x + offset``: 25 degC is 298.15 K and back.

        References:
            [EQ-MEAS-UNIT-001]. Hand derivation: ``1.0 * 25 + 273.15``. The
            sum and the difference of the two doubles are computed in the
            same way, so the comparison is within one rounding (``1e-13``).

        """
        celsius = unit("degC")
        self.assertAlmostEqual(celsius.to_si(25.0), 298.15, delta=1e-13)
        self.assertAlmostEqual(celsius.from_si(298.15), 25.0, delta=1e-13)

    def test_unregistered_symbol_and_foreign_object_are_refused(self) -> None:
        """A unit must be a unit or a registered symbol.

        A number is not a unit; an unknown symbol is not registered.

        References:
            [REF-JCGM-200-2012, entry 1.19]. Message fragments.

        """
        with self.assertRaisesRegex(TypeError, "expected a Unit or a registered"):
            QuantityValue(1.0, 3)  # type: ignore[arg-type]
        with self.assertRaisesRegex(KeyError, "not registered"):
            QuantityValue(1.0, "furlong")

    def test_covariance_conversion_shape_checks(self) -> None:
        """A ragged covariance and a wrong number of units are refused.

        References:
            [EQ-MEAS-UNIT-002]. Message fragments.

        """
        with self.assertRaisesRegex(ValueError, "covariance must be square"):
            convert_covariance([[1.0, 0.0], [0.0]], ["m", "m"], ["mm", "mm"])
        with self.assertRaisesRegex(ValueError, "one source and one target"):
            convert_covariance([[1.0]], ["m", "m"], ["mm"])

    def test_difference_unit_of_a_plain_unit_is_the_unit(self) -> None:
        """The difference unit of a plain unit is the unit.

        Only absolute temperatures have a difference kind.

        References:
            [REF-BIPM-SI-2019]. Differences of non-point kinds keep the kind.

        """
        self.assertIs(difference_unit("m"), unit("m"))

    def test_difference_unit_of_an_unregistered_point_unit_is_built(self) -> None:
        """An unregistered point unit gets a built difference unit.

        A Rankine-like unit of scale 5/9 gets an offset-free unit of that scale.

        References:
            [REF-BIPM-SI-2019]. No registered difference unit has scale 5/9.

        """
        rankine = Unit(
            "degR", Dimension.of(Theta=1), unit_module.TEMPERATURE, scale=5.0 / 9.0
        )
        difference = difference_unit(rankine)
        self.assertEqual(difference.symbol, "degR_diff")
        self.assertEqual(difference.kind, unit_module.TEMPERATURE_DIFFERENCE)
        self.assertEqual(difference.scale, 5.0 / 9.0)
        self.assertEqual(difference.offset, 0.0)

    def test_quantity_sum_rules(self) -> None:
        """Sums follow the kind rules.

        Lengths add; a length and a temperature, in either order, do not.

        References:
            [REF-BIPM-SI-2019]. Hand value: 2 m + 300 mm = 2.3 m. The
            conversion factor 1e-3 is rounded once, so the tolerance is one
            rounding of 2.3 (``1e-15``).

        """
        total = quantity_sum(QuantityValue(2.0, "m"), QuantityValue(300.0, "mm"))
        self.assertEqual(total.unit, unit("m"))
        self.assertAlmostEqual(total.value, 2.3, delta=1e-15)
        with self.assertRaisesRegex(ValueError, "cannot add thermodynamic temperature"):
            quantity_sum(QuantityValue(1.0, "m"), QuantityValue(300.0, "K"))
        with self.assertRaises(ValueError):
            quantity_sum(QuantityValue(300.0, "K"), QuantityValue(1.0, "m"))

    def test_parse_unit_refusals(self) -> None:
        """Each malformed expression is refused with its own reason.

        References:
            [EQ-MEAS-UNIT-003]. Message fragments.

        """
        cases = (
            ("", "non-empty text"),
            ("^2", "empty factor"),
            ("m^0", "zero exponent"),
            ("m/", "missing denominator"),
            ("m/(s", "unbalanced parentheses"),
            ("m/(s*(K))", "unbalanced parentheses"),
            ("(m)/s", "parentheses are allowed only after"),
            ("m/s*K", "ambiguous"),
        )
        for text, fragment in cases:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_unit(text, kind="length")

    def test_affine_units_cannot_be_raised(self) -> None:
        """``degC^2`` has no meaning because the Celsius scale has an offset.

        References:
            [EQ-MEAS-UNIT-003]. Message fragment.

        """
        with self.assertRaisesRegex(
            ValueError, "affine unit 'degC' cannot be prefixed"
        ):
            parse_unit("degC^2", kind="x")

    def test_a_symbol_with_two_readings_is_ambiguous(self) -> None:
        """A symbol with two readings is ambiguous.

        A registered ``dm`` of another kind than decimetre is refused.

        With the registry extended by a unit called ``dm`` (here a mass of
        scale 1), the text ``dm`` reads both as that unit and as deci-metre.

        References:
            [EQ-MEAS-UNIT-003]. Message fragment.

        """
        odd = Unit("dm", Dimension.of(M=1), "mass", scale=1.0)
        with mock.patch.dict(unit_module.UNIT_REGISTRY, {"dm": odd}):
            with self.assertRaisesRegex(ValueError, "ambiguous unit symbol 'dm'"):
                parse_unit("dm^2", kind="x")


class ResourceRecordGuardTests(unittest.TestCase):
    """The platform readers of the resident memory and the wall-time check.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """

    def test_linux_reader_parses_the_status_file(self) -> None:
        """``VmRSS: 100 kB`` and ``VmHWM: 250 kB`` are 102400 and 256000 bytes.

        References:
            [REF-PYTHON-DATAMODEL]. Hand derivation: kibibytes times 1024.

        """
        text = "Name:\tpython\nVmHWM:\t     250 kB\nVmRSS:\t     100 kB\n"
        with mock.patch("builtins.open", mock.mock_open(read_data=text)):
            snapshot = resources._rss_linux()
        assert snapshot is not None
        self.assertEqual(snapshot.current_bytes, 102400)
        self.assertEqual(snapshot.peak_bytes, 256000)
        self.assertEqual(snapshot.method, "linux:/proc/self/status")

    def test_linux_reader_refuses_a_file_without_resident_size(self) -> None:
        """A status file without ``VmRSS`` and an unreadable file give no snapshot.

        References:
            [REF-PYTHON-DATAMODEL]. ``None`` means no reading.

        """
        with mock.patch("builtins.open", mock.mock_open(read_data="Name:\tx\n")):
            self.assertIsNone(resources._rss_linux())
        with mock.patch("builtins.open", mock.mock_open(read_data="VmRSS:\tabc kB\n")):
            self.assertIsNone(resources._rss_linux())
        with mock.patch("builtins.open", side_effect=OSError("no proc")):
            self.assertIsNone(resources._rss_linux())

    @unittest.skipUnless(sys.platform == "win32", "needs the Windows API")
    def test_windows_reader_reports_a_positive_working_set(self) -> None:
        """The Windows reader reports a positive working set.

        The peak is not below the current value.

        References:
            [REF-PYTHON-DATAMODEL]. The peak working set is a maximum of the
            working set over the life of the process.

        """
        snapshot = resources._rss_windows()
        assert snapshot is not None
        assert snapshot.current_bytes is not None and snapshot.peak_bytes is not None
        self.assertGreater(snapshot.current_bytes, 0)
        self.assertGreaterEqual(snapshot.peak_bytes, snapshot.current_bytes)
        self.assertEqual(snapshot.method, "windows:K32GetProcessMemoryInfo")

    def test_posix_peak_converts_kibibytes_except_on_macos(self) -> None:
        """``ru_maxrss = 300`` is 307200 bytes on Linux and 300 bytes on macOS.

        References:
            [REF-PYTHON-DATAMODEL]. Unit of ``ru_maxrss`` per platform.

        """
        fake = mock.Mock()
        fake.RUSAGE_SELF = 0
        fake.getrusage.return_value = mock.Mock(ru_maxrss=300)
        with mock.patch.dict("sys.modules", {"resource": fake}):
            with mock.patch.object(resources.sys, "platform", "linux"):
                linux = resources._rss_posix_peak()
            with mock.patch.object(resources.sys, "platform", "darwin"):
                mac = resources._rss_posix_peak()
        assert linux is not None and mac is not None
        self.assertEqual((linux.current_bytes, linux.peak_bytes), (None, 307200))
        self.assertEqual((mac.current_bytes, mac.peak_bytes), (None, 300))
        self.assertEqual(linux.method, "posix:getrusage")

    def test_snapshot_falls_back_when_a_reader_fails_or_is_empty(self) -> None:
        """A failing or empty reader is skipped.

        With none left the method is "unavailable".

        References:
            [REF-PYTHON-DATAMODEL]. Documented fallback order.

        """
        good = resources.RssSnapshot(1, 2, "fake")

        def failing() -> resources.RssSnapshot | None:
            """Raise the error a reader raises when the platform call fails."""
            raise OSError("denied")

        with (
            mock.patch.object(resources.sys, "platform", "linux"),
            mock.patch.object(resources, "_rss_linux", failing),
            mock.patch.object(resources, "_rss_posix_peak", lambda: good),
        ):
            self.assertIs(resources.rss_snapshot(), good)
        with (
            mock.patch.object(resources.sys, "platform", "linux"),
            mock.patch.object(resources, "_rss_linux", lambda: None),
            mock.patch.object(resources, "_rss_posix_peak", lambda: None),
        ):
            self.assertEqual(
                resources.rss_snapshot(),
                resources.RssSnapshot(None, None, "unavailable"),
            )

    def test_non_finite_wall_time_is_refused(self) -> None:
        """A non-finite wall time is refused.

        A clock that returns infinity gives no record.

        References:
            [REF-PYTHON-DATAMODEL]. Message fragment.

        """
        readings = iter([0.0, math.inf, 0.0, math.inf, 0.0, math.inf])
        with mock.patch.object(resources.time, "perf_counter", lambda: next(readings)):
            with self.assertRaisesRegex(ValueError, "a wall time is not finite"):
                resources.measure_resources(
                    lambda: 1, label="x", repeats=3, warmup=0, trace_memory=False
                )


if __name__ == "__main__":
    unittest.main()
