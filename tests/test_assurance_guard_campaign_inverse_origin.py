"""A campaign whose reference levels lie far from zero infers and validates.

The calibration line of a campaign is stored with its event and rebuilt
from it. The stored form held the coefficients at zero only, so the
inference was formed from terms that cancel when the references lie far
from zero: for twelve records at four levels moved by ``2^30`` the
standard uncertainty came back low by four per cent, and once the plain
inverse prediction refused such a call (ADR-0501, item 43) the campaign
was refused from an offset of ``2^20``.

The data of these tests are exact doubles at every offset: the levels are
multiples of one half, the deviations from the line are multiples of
``1/1024``, and the offsets are powers of two up to ``2^40``. A line fitted
to them moves with the references, so the inferred value has to move by
the offset and its uncertainty must not change.
"""

from __future__ import annotations

import csv
import io
import math
import unittest
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from uncertis.measurement.calibration.calibration import ols_line
from uncertis.workflow import CampaignBudget, ExperimentCampaign, QCPolicy
from uncertis.workflow import campaign as campaign_module

SCHEMA = ("record_id", "run_id", "reference", "indication", "unit", "session")
LEVELS = (1.0, 2.0, 3.0, 4.0)
HELD_OUT = (2.5,)
OFFSETS = (2.0**10, 2.0**20, 2.0**22, 2.0**26, 2.0**30, 2.0**40, -(2.0**40))
DEVIATIONS = (-187, 64, 141, -23, 96, -110, 12, 171, -58, -139, 33)
SLOPE = 2.0
INTERCEPT = 1.0
INDICATION = 7.0


def _deviation(run_id: str) -> float:
    """Return the deviation of a run from the line, a multiple of 1/1024.

    It depends on the name of the run only, so the same run has the same
    deviation at every offset.
    """
    return DEVIATIONS[sum(map(ord, run_id)) % len(DEVIATIONS)] / 1024.0


def _indication(level: float, run_id: str) -> float:
    """Return the indication of a run at a level, exact up to ``2^40``."""
    return SLOPE * level + INTERCEPT + _deviation(run_id)


def _raw_file(plan: Mapping[str, Any]) -> str:
    """Return the raw file of a plan with every number at full precision."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([*SCHEMA, "status"])
    for run in plan["runs"]:
        writer.writerow(
            [
                f"R{run['position']:03d}",
                run["run_id"],
                repr(run["level"]),
                repr(_indication(run["level"], run["run_id"])),
                "K",
                f"S{run['position'] % 2 + 1}",
                "ok",
            ]
        )
    return out.getvalue()


def _calibrated(offset: float, **calibration: Any) -> ExperimentCampaign:
    """Return a campaign calibrated on levels moved by an offset."""
    campaign = ExperimentCampaign(
        "origin",
        objective={"target_u": 0.25},
        seed=7,
        budget=CampaignBudget(cost=None),
        unit="K",
        reference_unit="K",
        synthetic=True,
    )
    campaign.assess_feasibility(sigma=1.0, shared_u=0.2, targets=(0.25, 0.2))
    campaign.register_protocol(approved_by="tester", description="origin")
    campaign.issue_plan(
        tuple(offset + level for level in LEVELS),
        3,
        validation_levels=tuple(offset + level for level in HELD_OUT),
        validation_replicates=2,
        cost_per_run=0.01,
    )
    plan = campaign.plans()[-1]
    campaign.ingest(_raw_file(plan), plan_id=plan["plan_id"], schema=SCHEMA)
    campaign.review_quality(QCPolicy())
    campaign.calibrate(**(calibration or {"method": "ols"}))
    return campaign


def _tolerance(offset: float) -> float:
    """Return the relative tolerance of an uncertainty at an offset.

    The value of the line at the centre is of the size of the indications
    and is rounded to their spacing, ``2^-11`` at an offset of ``2^40``.
    That rounding enters the sensitivity to the slope, whose size here is
    of order one, so the uncertainty carries a relative error of a
    fraction of the spacing: ``2.7e-6`` was seen at ``2^40``, nothing
    above ``1e-15`` up to ``2^36``. The loss is in proportion to the
    offset, not to its square.
    """
    return 1e-9 + math.ulp(SLOPE * offset) / 16.0


def _moved_indication(offset: float) -> float:
    """Return the indication that belongs to the same item at an offset."""
    return INDICATION + SLOPE * offset


def _calibration_data(campaign: ExperimentCampaign) -> tuple[list[float], list[float]]:
    """Return the references and indications of the calibration runs."""
    plan = campaign.plans()[-1]
    runs = [run for run in plan["runs"] if run["role"] == "calibration"]
    xs = [run["level"] for run in runs]
    zs = [_indication(run["level"], run["run_id"]) for run in runs]
    return xs, zs


def _exact_inverse(
    xs: Sequence[float], zs: Sequence[float], z_new: float, u_z: float
) -> tuple[Fraction, Fraction]:
    """Return the inverse prediction and its variance in rational arithmetic.

    The least-squares line ``z = a x + b`` with residual variance
    ``s^2 = RSS / (n - 2)`` gives ``x = (z_new - b) / a`` and, to first
    order, ``var(x) = (u_z^2 + s^2 (1/n + (x - mean_x)^2 / Sxx)) / a^2``.
    """
    x = [Fraction(v) for v in xs]
    z = [Fraction(v) for v in zs]
    n = len(x)
    mean_x, mean_z = sum(x) / n, sum(z) / n
    sxx = sum((v - mean_x) ** 2 for v in x)
    sxz = sum((u - mean_x) * (v - mean_z) for u, v in zip(x, z, strict=True))
    slope = sxz / sxx
    intercept = mean_z - slope * mean_x
    rss = sum((v - slope * u - intercept) ** 2 for u, v in zip(x, z, strict=True))
    variance = rss / (n - 2)
    estimate = (Fraction(z_new) - intercept) / slope
    spread = variance * (Fraction(1, n) + (estimate - mean_x) ** 2 / sxx)
    return estimate, (Fraction(u_z) ** 2 + spread) / slope**2


class InferenceTests(unittest.TestCase):
    """The inferred value moves with the references; its uncertainty does not."""

    def setUp(self) -> None:
        """Infer the item of the campaign whose levels are not moved."""
        self.base = _calibrated(0.0).infer(indication=INDICATION, u_indication=0.1)

    def test_the_unmoved_inference_is_the_exact_one(self) -> None:
        """At zero the campaign gives the value of rational arithmetic."""
        xs, zs = _calibration_data(_calibrated(0.0))
        estimate, variance = _exact_inverse(xs, zs, INDICATION, 0.1)
        self.assertAlmostEqual(self.base["x"] / float(estimate), 1.0, delta=1e-13)
        self.assertAlmostEqual(
            self.base["u_first_order"] ** 2 / float(variance), 1.0, delta=1e-12
        )

    def test_inference_moves_with_the_references(self) -> None:
        """Every offset gives the exact value and the exact uncertainty."""
        for offset in OFFSETS:
            with self.subTest(offset=offset):
                campaign = _calibrated(offset)
                found = campaign.infer(
                    indication=_moved_indication(offset), u_indication=0.1
                )
                xs, zs = _calibration_data(campaign)
                estimate, variance = _exact_inverse(
                    xs, zs, _moved_indication(offset), 0.1
                )
                self.assertLessEqual(
                    abs(Fraction(found["x"]) - estimate),
                    2 * Fraction(math.ulp(offset)),
                )
                self.assertAlmostEqual(
                    found["u_first_order"] ** 2 / float(variance),
                    1.0,
                    delta=2.0 * _tolerance(offset),
                )
                self.assertAlmostEqual(
                    found["u_first_order"] / self.base["u_first_order"],
                    1.0,
                    delta=_tolerance(offset),
                )

    def test_the_shared_reference_offset_is_added_in_quadrature(self) -> None:
        """The combined uncertainty far from zero is that of the unmoved data."""
        near = _calibrated(0.0).infer(
            indication=INDICATION, u_indication=0.1, u_reference_offset=0.05
        )
        far = _calibrated(2.0**30).infer(
            indication=_moved_indication(2.0**30),
            u_indication=0.1,
            u_reference_offset=0.05,
        )
        self.assertAlmostEqual(far["u_combined"] / near["u_combined"], 1.0, delta=1e-9)
        self.assertAlmostEqual(
            far["u_combined"],
            math.hypot(self.base["u_first_order"], 0.05),
            delta=1e-9,
        )

    def test_the_monte_carlo_check_runs_far_from_zero(self) -> None:
        """The check of the first-order value is made about the centre too."""
        found = _calibrated(2.0**30).infer(
            indication=_moved_indication(2.0**30),
            u_indication=0.1,
            monte_carlo_draws=4000,
        )
        self.assertEqual(found["draws"], 4000)
        self.assertAlmostEqual(
            found["u_monte_carlo"] / self.base["u_first_order"], 1.0, delta=0.1
        )
        self.assertLess(abs(found["relative_gap"]), 0.1)

    def test_the_gradient_is_that_of_the_unmoved_item(self) -> None:
        """The sensitivity to the indication does not depend on the origin."""
        found = _calibrated(2.0**30).infer(
            indication=_moved_indication(2.0**30), u_indication=0.1
        )
        self.assertAlmostEqual(
            found["gradient"][0] / self.base["gradient"][0], 1.0, delta=1e-9
        )

    def test_a_weighted_fit_infers_far_from_zero(self) -> None:
        """The errors-in-variables line carries its centre as well."""
        settings = {"method": "york", "u_reference": 0.05, "u_indication": 0.1}
        near = _calibrated(0.0, **settings).infer(
            indication=INDICATION, u_indication=0.1
        )
        for offset in (2.0**22, 2.0**30):
            with self.subTest(offset=offset):
                far = _calibrated(offset, **settings).infer(
                    indication=_moved_indication(offset), u_indication=0.1
                )
                self.assertAlmostEqual(far["x"] - offset, near["x"], delta=1e-5)
                self.assertAlmostEqual(
                    far["u_first_order"] / near["u_first_order"], 1.0, delta=1e-6
                )


class ValidationTests(unittest.TestCase):
    """The held-out levels are checked with the same line."""

    def test_held_out_levels_are_checked_far_from_zero(self) -> None:
        """Prediction, uncertainty and normalized error do not depend on the origin."""
        near = _calibrated(0.0).validate(limit=3.0, u_indication=0.2)["checks"]
        for offset in OFFSETS:
            with self.subTest(offset=offset):
                far = _calibrated(offset).validate(limit=3.0, u_indication=0.2)
                self.assertEqual(len(far["checks"]), len(near))
                for moved, unmoved in zip(far["checks"], near, strict=True):
                    self.assertEqual(moved["reference"] - offset, unmoved["reference"])
                    self.assertAlmostEqual(
                        moved["predicted"] - offset,
                        unmoved["predicted"],
                        delta=4 * math.ulp(offset) + 1e-12,
                    )
                    self.assertAlmostEqual(
                        moved["u_predicted"] / unmoved["u_predicted"],
                        1.0,
                        delta=_tolerance(offset),
                    )
                    if abs(offset) <= 2.0**30:
                        self.assertAlmostEqual(
                            moved["normalized_error"],
                            unmoved["normalized_error"],
                            delta=1e-5,
                        )
                    self.assertEqual(moved["passed"], unmoved["passed"])


class StoredFitTests(unittest.TestCase):
    """The line is stored and rebuilt with its centred description."""

    def test_the_rebuilt_fit_holds_the_centred_fields(self) -> None:
        """The fit of a campaign is the fit of the routine, field for field."""
        campaign = _calibrated(2.0**30)
        xs, zs = _calibration_data(campaign)
        direct = ols_line(xs, zs)
        rebuilt = campaign.fit
        assert rebuilt is not None
        self.assertEqual(rebuilt.centre, direct.centre)
        self.assertEqual(rebuilt.centred_intercept, direct.centred_intercept)
        self.assertEqual(rebuilt.centred_covariance, direct.centred_covariance)
        self.assertIsNotNone(rebuilt.centred_covariance)

    def test_a_resumed_campaign_infers_far_from_zero(self) -> None:
        """Saving and resuming keeps the centred description of the line."""
        offset = 2.0**30
        campaign = _calibrated(offset)
        resumed = ExperimentCampaign.from_json(campaign.to_json())
        first = campaign.infer(indication=_moved_indication(offset), u_indication=0.1)
        second = resumed.infer(indication=_moved_indication(offset), u_indication=0.1)
        self.assertEqual(first["x"], second["x"])
        self.assertEqual(first["u_first_order"], second["u_first_order"])

    def test_a_stored_fit_without_a_centre_is_still_read(self) -> None:
        """A record written before the centred fields existed gives a plain fit."""
        campaign = _calibrated(0.0)
        fit = campaign.fit
        assert fit is not None
        stored = campaign_module._fit_to_dict(fit)
        for key in ("centre", "centred_intercept", "centred_covariance"):
            self.assertIn(key, stored)
            del stored[key]
        plain = campaign_module._fit_from_dict(stored)
        self.assertIsNone(plain.centre)
        self.assertIsNone(plain.centred_intercept)
        self.assertIsNone(plain.centred_covariance)
        self.assertEqual(plain.slope, fit.slope)
        self.assertEqual(plain.covariance, fit.covariance)

    def test_the_stored_fit_is_plain_data(self) -> None:
        """The centred covariance is stored as lists of numbers."""
        fit = _calibrated(2.0**20).fit
        assert fit is not None
        stored = campaign_module._fit_to_dict(fit)
        self.assertEqual(stored["centre"], fit.centre)
        self.assertEqual(stored["centred_intercept"], fit.centred_intercept)
        assert fit.centred_covariance is not None
        self.assertEqual(
            stored["centred_covariance"], [list(r) for r in fit.centred_covariance]
        )


if __name__ == "__main__":
    unittest.main()
