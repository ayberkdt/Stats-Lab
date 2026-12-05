"""Tests for joint measurement-and-calibration design and dynamic observability.

Research directions R-A and R-B of the measurement roadmap, linear-Gaussian
parts only (ADR-0184, no novelty claim). Expected numbers come from the
fixtures FX-12-EIG-SHARED-OFFSET and FX-14-CAL-VS-REPEATS of
``docs/research/measurement-roadmap/data/fixtures.json`` (stored values within
half a unit of their last digit) or from formulas recomputed here without the
code under test: stacked joint covariances and log-determinants, Gaussian
conditioning, a fine scan of the budget line, finite differences of the
negative log-likelihood, the analytic response of a lagged mode, and brute
force over all sampling subsets. Monte Carlo is only an independent check
within four standard errors with a fixed seed.

References:
    [EQ-MEAS-DES-018], [EQ-MEAS-DES-019], [EQ-MEAS-DES-020],
    [EQ-MEAS-DES-021], [EQ-MEAS-DES-022], [EQ-MEAS-DES-023].

"""

from __future__ import annotations

import json
import math
import random
import unittest
from itertools import combinations
from pathlib import Path

from uncertis.engineering.risk import (
    effective_noise_variance,
    normal_value_of_information,
)
from uncertis.measurement.design import (
    MeasurementAwareDesignProblem,
    calibration_information_gain,
    goal_oriented_variance,
    search_calibration_allocation,
)
from uncertis.measurement.design.metrology.joint_calibration import (
    LinearStateSpaceModel,
    SharedNuisanceModel,
    best_sampling_times,
    calibrated_offset_variance,
    compare_marginal_purchase,
    design_effective_variance,
    design_information,
    evaluate_design_value,
    lagged_modal_information,
    lagged_modal_information_spectral,
    normal_preposterior_evsi,
    observation_covariance,
    optimal_budget_split,
    optimal_net_value_design,
    repeats_for_information_fraction,
    response_matrix,
    sampling_loss,
    sensor_gain,
    state_space_fisher_information,
    state_space_negative_log_likelihood,
    with_first_order_sensor,
)
from uncertis.measurement.inference.profile_likelihood_sbc import profile_adapter
from uncertis.numerics.linalg import inverse_spd, log_det_spd

FIXTURES = (
    Path(__file__).parents[1]
    / "docs"
    / "research"
    / "measurement-roadmap"
    / "data"
    / "fixtures.json"
)


def load_fixture(fixture_id: str) -> dict[str, dict[str, str]]:
    """Return a fixture with its numbers kept as the stored decimal text.

    Args:
        fixture_id: Fixture identifier.

    Returns:
        The ``inputs`` and ``outputs`` dictionaries as text.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    with FIXTURES.open(encoding="utf-8") as handle:
        data = json.load(handle, parse_float=str)
    rows = data if isinstance(data, list) else data["fixtures"]
    for row in rows:
        if row["id"] == fixture_id:
            return {"inputs": row["inputs"], "outputs": row["outputs"]}
    raise KeyError(fixture_id)


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class Base(unittest.TestCase):
    """Assertions shared by the test classes."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the stored decimal to its last digit.

        Args:
            actual: Computed value.
            text: Stored value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )

    def assertRel(self, actual: float, expected: float, rel: float = 1e-12) -> None:
        """Assert a relative match.

        Args:
            actual: Computed value.
            expected: Recomputed value.
            rel: Relative tolerance.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - expected),
            rel * max(abs(expected), 1e-300),
            msg=f"{actual} vs {expected}",
        )


def joint_covariance(
    model: SharedNuisanceModel, repeats: int, calibrations: int, with_theta: bool
) -> tuple[tuple[float, ...], ...]:
    """Return the covariance of the stacked readings and calibration readings.

    Brute force from the definition: ``y_i = theta + a b + e_i`` and
    ``c_j = h b + d_j``.

    Args:
        model: The sensor and prior.
        repeats: Number of readings.
        calibrations: Number of calibration readings.
        with_theta: Whether ``theta`` is random (else fixed).

    Returns:
        The ``(n + k)`` square covariance.

    References:
        [EQ-MEAS-DES-018]. Evaluates the stacked covariance.

    """
    a, h = model.item_loading, model.calibration_loading
    s = model.offset_variance
    size = repeats + calibrations
    cal_var = model.calibration_variance or 1.0
    rows = []
    for i in range(size):
        row = []
        for j in range(size):
            if i < repeats and j < repeats:
                value = a * a * s + (model.prior_variance if with_theta else 0.0)
                value += model.repeat_variance if i == j else 0.0
            elif i >= repeats and j >= repeats:
                value = h * h * s + (cal_var if i == j else 0.0)
            else:
                value = a * h * s
            row.append(value)
        rows.append(tuple(row))
    return tuple(rows)


def brute_force_gain(model: SharedNuisanceModel, n: int, k: int) -> float:
    """Return ``I(theta; data)`` from the joint log-determinants.

    Args:
        model: The sensor and prior.
        n: Number of readings.
        k: Number of calibration readings.

    Returns:
        ``1/2 (ln det Cov(data) - ln det Cov(data | theta))``.

    References:
        [EQ-MEAS-DES-018]. Evaluates the log-determinants.

    """
    full = joint_covariance(model, n, k, True)
    cond = joint_covariance(model, n, k, False)
    return 0.5 * (log_det_spd(full) - log_det_spd(cond))


def brute_force_posterior_variance(model: SharedNuisanceModel, n: int, k: int) -> float:
    """Return ``Var(theta | data)`` by Gaussian conditioning.

    Args:
        model: The sensor and prior.
        n: Number of readings.
        k: Number of calibration readings.

    Returns:
        ``v - c' Sigma^-1 c`` with ``c = (v 1_n, 0_k)``.

    References:
        [EQ-MEAS-DES-018]. Evaluates the conditional variance.

    """
    sigma = joint_covariance(model, n, k, True)
    inv = inverse_spd(sigma)
    c = [model.prior_variance] * n + [0.0] * k
    quad = sum(c[i] * inv[i][j] * c[j] for i in range(n + k) for j in range(n + k))
    return model.prior_variance - quad


FX12 = SharedNuisanceModel(4.0, 1.0, 0.5)
FX14 = SharedNuisanceModel(1.0, 1.0, 0.5, 0.05)


class SaturationTests(Base):
    """EQ-MEAS-DES-018: repeats saturate under a shared offset."""

    def test_fx_12_eig_shared_offset(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: 0.649641, 0.952119, 1.05648, limit 1.09861."""
        fx = load_fixture("FX-12-EIG-SHARED-OFFSET")
        self.assertEqual(float(fx["inputs"]["prior_var"]), FX12.prior_variance)
        for n, key in ((1, "EIG_n1"), (5, "EIG_n5"), (20, "EIG_n20")):
            info = design_information(FX12, n)
            self.assertStored(info.information_gain, fx["outputs"][key])
            self.assertRel(info.information_gain, brute_force_gain(FX12, n, 0))
        self.assertStored(
            design_information(FX12, 1).information_limit, fx["outputs"]["EIG_limit"]
        )

    def test_fx_12_limit_is_never_reached(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: the gain rises with n but stays below the limit."""
        limit = 0.5 * math.log(1.0 + 4.0 / 0.5)
        gains = [design_information(FX12, n).information_gain for n in range(1, 60)]
        self.assertTrue(all(b > a for a, b in zip(gains, gains[1:], strict=False)))
        self.assertLess(gains[-1], limit)
        self.assertGreater(design_information(FX12, 100000).saturation, 0.9999)

    def test_joint_covariance_with_calibration_and_gain_loading(self) -> None:
        """Gain and posterior variance match the stacked covariance with k > 0."""
        model = SharedNuisanceModel(2.5, 0.8, 0.6, 0.3, 2.0, 0.5)
        for n, k in ((1, 0), (3, 1), (4, 3), (2, 6)):
            info = design_information(model, n, k)
            self.assertRel(info.information_gain, brute_force_gain(model, n, k), 1e-10)
            self.assertRel(
                info.goal_variance, brute_force_posterior_variance(model, n, k), 1e-10
            )

    def test_agrees_with_the_existing_calibration_gain(self) -> None:
        """The effective-variance gain equals calibration_information_gain."""
        for n, k in ((1, 0), (2, 1), (10, 2), (5, 9)):
            expected = calibration_information_gain(1.0, 0.5, 1.0, n, 0.05, k)
            self.assertRel(design_information(FX14, n, k).information_gain, expected)

    def test_goal_variance_agrees_with_goal_oriented_variance(self) -> None:
        """With k = 0 the posterior variance equals EQ-MEAS-DES-014 (c = 1)."""
        problem = MeasurementAwareDesignProblem(
            ((0.0,),), lambda x: (1.0,), lambda x: FX12.repeat_variance
        )
        for n in (1, 4, 9):
            expected = goal_oriented_variance(
                problem,
                [(0.0,)] * n,
                (1.0,),
                prior_covariance=((FX12.prior_variance,),),
                offset_variance=FX12.offset_variance,
            )
            self.assertRel(design_information(FX12, n).goal_variance, expected)

    def test_floor_after_calibration(self) -> None:
        """The floor is 1 / (1 / (a^2 s) + k h^2 / (a^2 r_c))."""
        model = SharedNuisanceModel(1.0, 1.0, 0.5, 0.05, 3.0, 2.0)
        for k in (0, 1, 4):
            expected = 1.0 / (1.0 / (9.0 * 0.5) + k * 4.0 / (9.0 * 0.05))
            self.assertRel(calibrated_offset_variance(model, k), expected)
        self.assertEqual(
            calibrated_offset_variance(SharedNuisanceModel(1.0, 1.0, 0.0, 0.1), 3), 0.0
        )

    def test_repeats_for_fraction_against_scan(self) -> None:
        """The closed-form repeat count equals the smallest n found by scanning."""
        for k in (0, 2):
            for f in (0.5, 0.9, 0.99):
                point = repeats_for_information_fraction(FX14, k, f)
                target = f * point.information_limit
                scan = next(
                    n
                    for n in range(1, 100000)
                    if design_information(FX14, n, k).information_gain >= target
                )
                self.assertEqual(point.repeats, scan)
                self.assertGreaterEqual(point.information_gain, target)
                exact = design_information(FX14, 1, k)
                self.assertRel(exact.information_limit, point.information_limit, 1e-12)
                self.assertLessEqual(point.repeats - 1, point.repeats_exact)
                self.assertLessEqual(point.repeats_exact, point.repeats)

    def test_calibration_raises_the_repeats_needed(self) -> None:
        """Lowering the floor by calibration raises the repeats for a fraction."""
        a = repeats_for_information_fraction(FX14, 0, 0.9).repeats
        b = repeats_for_information_fraction(FX14, 3, 0.9).repeats
        self.assertGreater(b, a)

    def test_validation(self) -> None:
        """Unsupported inputs raise ValueError."""
        with self.assertRaises(ValueError):
            SharedNuisanceModel(0.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            SharedNuisanceModel(1.0, 1.0, -0.1)
        with self.assertRaises(ValueError):
            SharedNuisanceModel(1.0, 1.0, 0.5, 0.0)
        with self.assertRaises(ValueError):
            SharedNuisanceModel(1.0, 1.0, 0.5, 0.1, 0.0)
        with self.assertRaises(ValueError):
            design_information(FX12, 0)
        with self.assertRaises(ValueError):
            design_information(FX12, 3, 1)
        with self.assertRaises(ValueError):
            repeats_for_information_fraction(FX14, 0, 1.0)
        with self.assertRaises(ValueError):
            repeats_for_information_fraction(SharedNuisanceModel(1.0, 1.0, 0.0), 0, 0.5)


class CrossoverTests(Base):
    """EQ-MEAS-DES-019: when a calibration beats one more repeat."""

    def test_marginal_comparison_against_brute_force(self) -> None:
        """The preferred purchase is the argmin of r_eff per unit cost."""
        for n in (1, 2, 3, 6, 15):
            for k in (0, 1, 3):
                for cr, cc in ((1.0, 1.0), (0.002, 0.01), (1.0, 4.0)):
                    m = compare_marginal_purchase(
                        FX14, n, k, cost_per_repeat=cr, cost_per_calibration=cc
                    )
                    now = design_effective_variance(FX14, n, k)
                    drop_r = now - design_effective_variance(FX14, n + 1, k)
                    drop_c = now - design_effective_variance(FX14, n, k + 1)
                    self.assertRel(m.variance_drop_repeat, drop_r, 1e-9)
                    self.assertRel(m.variance_drop_calibration, drop_c, 1e-9)
                    want = "calibration" if drop_c / cc > drop_r / cr else "repeat"
                    self.assertEqual(m.preferred, want)

    def test_crossover_is_the_tie_point(self) -> None:
        """At the real crossover n the two drops per cost are equal."""
        for k, cr, cc in ((0, 1.0, 1.0), (1, 0.002, 0.01), (2, 1.0, 3.0)):
            m = compare_marginal_purchase(
                FX14, 1, k, cost_per_repeat=cr, cost_per_calibration=cc
            )
            n = m.crossover_repeats
            drop_repeat = FX14.repeat_variance / (n * (n + 1.0))
            self.assertRel(drop_repeat / cr, m.variance_drop_calibration / cc, 1e-12)

    def test_fx_14_calibration_beats_repeats_beyond_one(self) -> None:
        """FX-14-CAL-VS-REPEATS: the second repeat is the last one worth buying."""
        one = compare_marginal_purchase(FX14, 1, 0)
        two = compare_marginal_purchase(FX14, 2, 0)
        self.assertEqual(one.preferred, "repeat")
        self.assertEqual(two.preferred, "calibration")
        self.assertGreater(one.crossover_repeats, 1.0)
        self.assertLess(one.crossover_repeats, 2.0)
        self.assertRel(one.crossover_repeats, 0.5 * (-1.0 + math.sqrt(1.0 + 4.0 * 2.2)))

    def test_no_floor_means_no_calibration_gain(self) -> None:
        """With nothing to calibrate the crossover is infinite."""
        model = SharedNuisanceModel(1.0, 1.0, 0.0, 0.1)
        m = compare_marginal_purchase(model, 3, 0)
        self.assertEqual(m.variance_drop_calibration, 0.0)
        self.assertEqual(m.preferred, "repeat")
        self.assertTrue(math.isinf(m.crossover_repeats))

    def test_validation(self) -> None:
        """Unsupported inputs raise ValueError."""
        with self.assertRaises(ValueError):
            compare_marginal_purchase(FX12, 2, 0)
        with self.assertRaises(ValueError):
            compare_marginal_purchase(FX14, 0, 0)
        with self.assertRaises(ValueError):
            compare_marginal_purchase(FX14, 2, 0, cost_per_repeat=0.0)


class BudgetSplitTests(Base):
    """EQ-MEAS-DES-019: the optimal split under a linear cost."""

    @staticmethod
    def scan_minimum(
        model: SharedNuisanceModel, budget: float, cr: float, cc: float
    ) -> tuple[float, float]:
        """Return ``(k, r_eff)`` minimizing r_eff along the real budget line.

        Args:
            model: The sensor and prior.
            budget: Budget.
            cr: Cost of a repeat.
            cc: Cost of a calibration reading.

        Returns:
            The best ``k`` on a fine grid and its effective variance.

        References:
            [EQ-MEAS-DES-019]. Evaluates r_eff on the budget line.

        """
        scale = model.effective_calibration_variance
        assert scale is not None
        best = (0.0, math.inf)
        steps = 200000
        k_max = budget / cc * (1.0 - 1e-9)
        for i in range(steps + 1):
            k = k_max * i / steps
            n = (budget - cc * k) / cr
            value = model.repeat_variance / n + 1.0 / (
                1.0 / model.floor_variance + k / scale
            )
            if value < best[1]:
                best = (k, value)
        return best

    def test_continuous_optimum_against_fine_scan(self) -> None:
        """The closed-form n, k and r_eff equal the minimum of a fine scan."""
        for model, budget, cr, cc in (
            (FX14, 0.1, 0.002, 0.01),
            (FX14, 30.0, 1.0, 2.0),
            (SharedNuisanceModel(1.0, 2.0, 0.8, 0.2, 2.0, 1.5), 60.0, 1.0, 3.0),
        ):
            split = optimal_budget_split(
                model, budget, cost_per_repeat=cr, cost_per_calibration=cc
            )
            self.assertTrue(split.uses_calibration)
            k_scan, r_scan = self.scan_minimum(model, budget, cr, cc)
            self.assertAlmostEqual(split.calibrations_continuous, k_scan, delta=2e-3)
            self.assertRel(split.effective_variance_continuous, r_scan, 1e-8)
            self.assertRel(
                cr * split.repeats_continuous + cc * split.calibrations_continuous,
                budget,
                1e-12,
            )

    def test_standard_design_is_optimal_below_the_critical_budget(self) -> None:
        """A small shared error: the optimum buys no calibration."""
        model = SharedNuisanceModel(1.0, 1.0, 0.02, 0.5)
        cr, cc = 1.0, 5.0
        critical = math.sqrt(1.0 * 0.5 * cr * cc) / 0.02
        split = optimal_budget_split(
            model, 40.0, cost_per_repeat=cr, cost_per_calibration=cc
        )
        self.assertRel(split.critical_budget, critical)
        self.assertFalse(split.uses_calibration)
        self.assertEqual((split.repeats, split.calibrations), (40, 0))
        self.assertEqual(split.gain_over_standard, 0.0)
        self.assertEqual(split.calibrations_continuous, 0.0)
        k_scan, _ = self.scan_minimum(model, 40.0, cr, cc)
        self.assertAlmostEqual(k_scan, 0.0, delta=1e-3)
        above = optimal_budget_split(
            model, 2.0 * critical, cost_per_repeat=cr, cost_per_calibration=cc
        )
        self.assertTrue(above.uses_calibration)
        self.assertGreater(above.calibrations, 0)
        self.assertGreater(above.gain_over_standard, 0.0)

    def test_critical_budget_is_the_switch(self) -> None:
        """Just below and above the critical budget the scan optimum switches."""
        model = SharedNuisanceModel(1.0, 1.0, 0.3, 0.4)
        cr, cc = 1.0, 2.0
        critical = optimal_budget_split(
            model, 5.0, cost_per_repeat=cr, cost_per_calibration=cc
        ).critical_budget
        below = self.scan_minimum(model, 0.98 * critical, cr, cc)[0]
        above = self.scan_minimum(model, 1.2 * critical, cr, cc)[0]
        self.assertAlmostEqual(below, 0.0, delta=1e-3)
        self.assertGreater(above, 0.05)

    def test_integer_optimum_against_exhaustive_search(self) -> None:
        """The integer split has the gain of the existing exhaustive search."""
        for budget in (5.0, 12.0, 25.0, 60.0):
            split = optimal_budget_split(
                FX14, budget, cost_per_repeat=1.0, cost_per_calibration=3.0
            )
            search = search_calibration_allocation(
                budget,
                1.0,
                3.0,
                prior_variance=1.0,
                offset_variance=0.5,
                noise_variance=1.0,
                calibration_variance=0.05,
            )
            self.assertRel(split.best.information_gain, search.best.information_gain)
            self.assertLessEqual(split.repeats + 3.0 * split.calibrations, budget)

    def test_every_criterion_has_the_same_split(self) -> None:
        """EIG, posterior variance and EVSI are monotone in r_eff: same optimum."""
        split = optimal_budget_split(
            FX14, 40.0, cost_per_repeat=1.0, cost_per_calibration=3.0
        )
        designs = [
            (n, k) for k in range(0, 13) for n in range(1, 41) if n + 3.0 * k <= 40.0
        ]
        by_gain = max(
            designs, key=lambda d: design_information(FX14, *d).information_gain
        )
        by_var = min(designs, key=lambda d: design_information(FX14, *d).goal_variance)
        by_evsi = max(designs, key=lambda d: evaluate_design_value(FX14, 0.3, *d).evsi)
        self.assertEqual(by_gain, (split.repeats, split.calibrations))
        self.assertEqual(by_var, by_gain)
        self.assertEqual(by_evsi, by_gain)

    def test_without_calibration_only_repeats(self) -> None:
        """A model without calibration variance buys repeats only."""
        split = optimal_budget_split(
            FX12, 10.0, cost_per_repeat=1.0, cost_per_calibration=1.0
        )
        self.assertEqual((split.repeats, split.calibrations), (10, 0))
        self.assertTrue(math.isinf(split.critical_budget))

    def test_validation(self) -> None:
        """Unsupported inputs raise ValueError."""
        with self.assertRaises(ValueError):
            optimal_budget_split(
                FX14, 0.5, cost_per_repeat=1.0, cost_per_calibration=1.0
            )
        with self.assertRaises(ValueError):
            optimal_budget_split(
                FX14, 10.0, cost_per_repeat=0.0, cost_per_calibration=1.0
            )
        with self.assertRaises(ValueError):
            optimal_budget_split(
                FX14, -1.0, cost_per_repeat=1.0, cost_per_calibration=1.0
            )


class ValueOfInformationTests(Base):
    """EQ-MEAS-DES-020: value of information of a design."""

    def test_fx_14_cal_vs_repeats(self) -> None:
        """FX-14-CAL-VS-REPEATS: r_eff, EVSI and net value of both options."""
        fx = load_fixture("FX-14-CAL-VS-REPEATS")
        inp = fx["inputs"]
        cr, cc = float(inp["cost_per_repeat"]), float(inp["cost_per_calibration"])
        a = evaluate_design_value(
            FX14, 0.3, 10, 0, cost_per_repeat=cr, cost_per_calibration=cc
        )
        b = evaluate_design_value(
            FX14, 0.3, 2, 1, cost_per_repeat=cr, cost_per_calibration=cc
        )
        out = fx["outputs"]
        self.assertStored(a.effective_variance, out["r_eff_A"])
        self.assertStored(b.effective_variance, out["r_eff_B"])
        self.assertStored(a.evsi, out["EVSI_A"])
        self.assertStored(b.evsi, out["EVSI_B"])
        self.assertStored(a.net_value, out["net_A"])
        self.assertStored(b.net_value, out["net_B"])
        self.assertGreater(b.net_value, a.net_value)
        self.assertGreater(b.evsi, a.evsi)

    def test_fx_14_against_the_risk_closed_form(self) -> None:
        """FX-14-CAL-VS-REPEATS: the same numbers from uncertis.engineering.risk."""
        for repeats, cals in ((10, 0), (2, 1)):
            r_eff = effective_noise_variance(
                repeats, 1.0, 0.5, calibrations=cals, calibration_variance=0.05
            )
            self.assertRel(design_effective_variance(FX14, repeats, cals), r_eff)
            ref = normal_value_of_information(0.3, 1.0, r_eff)
            self.assertRel(normal_preposterior_evsi(0.3, 1.0, r_eff), ref.evsi)
        ref = normal_value_of_information(0.3, 1.0, 0.7, break_even=0.9)
        self.assertRel(
            normal_preposterior_evsi(0.3, 1.0, 0.7, break_even=0.9), ref.evsi
        )

    def test_fx_14_independent_quadrature(self) -> None:
        """FX-14-CAL-VS-REPEATS: EVSI of option B by Simpson quadrature."""
        r_eff = design_effective_variance(FX14, 2, 1)
        tau = 1.0 / math.sqrt(1.0 + r_eff)
        steps = 40000
        lo, hi = -12.0, 12.0
        h = (hi - lo) / steps
        total = 0.0
        for i in range(steps + 1):
            z = lo + i * h
            w = 1.0 if i in (0, steps) else (4.0 if i % 2 else 2.0)
            total += w * max(0.3 + tau * z, 0.0) * math.exp(-0.5 * z * z)
        quad = total * h / 3.0 / math.sqrt(2.0 * math.pi) - 0.3
        self.assertAlmostEqual(
            normal_preposterior_evsi(0.3, 1.0, r_eff), quad, delta=1e-8
        )

    def test_fx_14_monte_carlo_of_the_joint_model(self) -> None:
        """FX-14-CAL-VS-REPEATS: simulate theta, b, readings and calibration."""
        rng = random.Random(1411)
        n_draw = 400000
        s_b, r, vc = 0.5, 1.0, 0.05
        w = s_b / (s_b + vc)
        post_var_b = s_b * vc / (s_b + vc)
        r_eff = r / 2.0 + post_var_b
        gain = 1.0 / (1.0 + r_eff)
        values = []
        for _ in range(n_draw):
            theta = rng.gauss(0.3, 1.0)
            b = rng.gauss(0.0, math.sqrt(s_b))
            ybar = theta + b + rng.gauss(0.0, math.sqrt(r / 2.0))
            cal = b + rng.gauss(0.0, math.sqrt(vc))
            est = ybar - w * cal
            post = 0.3 + gain * (est - 0.3)
            values.append(max(post, 0.0))
        mean = sum(values) / n_draw
        var = sum((v - mean) ** 2 for v in values) / (n_draw - 1)
        exact = normal_preposterior_evsi(
            0.3, 1.0, design_effective_variance(FX14, 2, 1)
        )
        self.assertLess(abs(mean - 0.3 - exact), 4.0 * math.sqrt(var / n_draw))

    def test_net_value_search_prefers_calibration_in_fx_14(self) -> None:
        """FX-14-CAL-VS-REPEATS: the best net-value design buys calibration."""
        found = optimal_net_value_design(
            FX14, 0.3, cost_per_repeat=0.002, cost_per_calibration=0.01
        )
        self.assertGreater(found.best.calibrations, 0)
        self.assertGreater(found.best.net_value, found.best_standard.net_value)
        self.assertTrue(found.worth_measuring)
        self.assertEqual(found.evaluated, 100 * 21)
        brute = max(
            evaluate_design_value(
                FX14, 0.3, n, k, cost_per_repeat=0.002, cost_per_calibration=0.01
            ).net_value
            for n in range(1, 101)
            for k in range(0, 21)
        )
        self.assertEqual(found.best.net_value, brute)

    def test_standard_design_wins_when_the_offset_is_small(self) -> None:
        """A small offset: the net-value optimum buys no calibration."""
        model = SharedNuisanceModel(1.0, 1.0, 0.001, 0.05)
        found = optimal_net_value_design(
            model, 0.3, cost_per_repeat=0.002, cost_per_calibration=0.02
        )
        self.assertEqual(found.best.calibrations, 0)
        self.assertEqual(found.best.net_value, found.best_standard.net_value)

    def test_validation(self) -> None:
        """Unsupported inputs raise ValueError."""
        with self.assertRaises(ValueError):
            normal_preposterior_evsi(0.3, 0.0, 1.0)
        with self.assertRaises(ValueError):
            normal_preposterior_evsi(0.3, 1.0, -1.0)
        with self.assertRaises(ValueError):
            evaluate_design_value(FX14, 0.3, 2, 1, cost_per_repeat=-1.0)
        with self.assertRaises(ValueError):
            optimal_net_value_design(
                FX14, 0.3, cost_per_repeat=0.0, cost_per_calibration=1.0
            )


# ---------------------------------------------------------------- R-B


PLANT = ((0.9, 0.0), (0.0, -0.9))
IDEAL = LinearStateSpaceModel(PLANT, (1.0, 1.0), 0.25)
LAGGED = with_first_order_sensor(IDEAL, 0.8)
TRUTH = (2.0, 1.0, 0.3)


def lagged_response(a: float, lag: float, t: int) -> float:
    """Return ``(1 - lag)(a^{t+1} - lag^{t+1})/(a - lag)``, the lagged mode.

    Args:
        a: Plant mode.
        lag: Sensor pole.
        t: Sample index.

    Returns:
        The sensor output to a unit initial amplitude.

    References:
        [EQ-MEAS-DES-022]. Evaluates the closed form of the lagged mode.

    """
    return (1.0 - lag) * (a ** (t + 1) - lag ** (t + 1)) / (a - lag)


def central_hessian(f, x: tuple[float, ...], h: float = 1e-3):  # type: ignore[no-untyped-def]
    """Return the central finite-difference Hessian of ``f`` at ``x``.

    Args:
        f: Scalar function.
        x: Point.
        h: Step.

    Returns:
        The Hessian as nested lists.

    References:
        [REF-UNCERTIS-VALIDATION]. Evaluates second differences.

    """
    n = len(x)

    def at(i: int, j: int, si: float, sj: float) -> float:
        """Return ``f`` at ``x`` shifted by ``si h`` in ``i`` and ``sj h`` in ``j``.

        Args:
            i: First coordinate.
            j: Second coordinate.
            si: Signed step multiple of ``i``.
            sj: Signed step multiple of ``j``.

        Returns:
            The function value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        y = list(x)
        y[i] += si * h
        y[j] += sj * h
        return f(tuple(y))

    return [
        [
            (at(i, j, 1, 1) - at(i, j, 1, -1) - at(i, j, -1, 1) + at(i, j, -1, -1))
            / (4.0 * h * h)
            for j in range(n)
        ]
        for i in range(n)
    ]


class StackedFisherTests(Base):
    """EQ-MEAS-DES-021: exact stacked Fisher information with a shared offset."""

    def test_scalar_plant_closed_forms(self) -> None:
        """No offset, unknown offset and marginalized offset against by-hand sums."""
        a, sigma2, horizon = 0.8, 0.5, 6
        model = LinearStateSpaceModel(((a,),), (1.0,), sigma2)
        g = [a**t for t in range(horizon)]
        sg2, sg = sum(x * x for x in g), sum(g)
        none = state_space_fisher_information(model, horizon, offset_variance=0.0)
        self.assertRel(none.information[0][0], sg2 / sigma2)
        schur = state_space_fisher_information(model, horizon)
        self.assertRel(schur.information[0][0], (sg2 - sg * sg / horizon) / sigma2)
        s = 0.7
        marg = state_space_fisher_information(model, horizon, offset_variance=s)
        # Sherman-Morrison: J'(sigma2 I + s 11')^-1 J.
        expected = (sg2 - s * sg * sg / (sigma2 + s * horizon)) / sigma2
        self.assertRel(marg.information[0][0], expected)
        self.assertGreater(none.information[0][0], marg.information[0][0])
        self.assertGreater(marg.information[0][0], schur.information[0][0])
        self.assertRel(schur.covariance_bound[0][0], 1.0 / schur.information[0][0])

    def test_marginalized_offset_tends_to_the_unknown_constant(self) -> None:
        """Large prior variance reproduces the Schur complement."""
        schur = state_space_fisher_information(LAGGED, 12)
        big = state_space_fisher_information(LAGGED, 12, offset_variance=1e9)
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    big.information[i][j],
                    schur.information[i][j],
                    delta=1e-6 * abs(schur.information[0][0]),
                )

    def test_full_information_inverse_block_is_the_bound(self) -> None:
        """The inverse of the full information has the Schur bound as its block."""
        fisher = state_space_fisher_information(LAGGED, 15)
        assert fisher.full_information is not None
        inv = inverse_spd(fisher.full_information)
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    inv[i][j], fisher.covariance_bound[i][j], delta=1e-10
                )

    def test_process_noise_covariance_by_hand_and_simulation(self) -> None:
        """C = sigma^2 I + q [[0,0,0],[0,1,a],[0,a,1+a^2]], and a simulation."""
        a, q, sigma2 = 0.7, 0.4, 0.3
        model = LinearStateSpaceModel(((a,),), (1.0,), sigma2, ((q,),))
        cov = observation_covariance(model, 3)
        by_hand = (
            (sigma2, 0.0, 0.0),
            (0.0, sigma2 + q, q * a),
            (0.0, q * a, sigma2 + q * (1.0 + a * a)),
        )
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(cov[i][j], by_hand[i][j], delta=1e-14)
        # Two-state model checked by simulation of the recursion itself.
        a2 = ((0.6, 0.3), (-0.2, 0.5))
        q2 = ((0.5, 0.1), (0.1, 0.2))
        two = LinearStateSpaceModel(a2, (1.0, 0.5), 0.2, q2)
        c2 = observation_covariance(two, 4)
        rng = random.Random(77)
        draws = 120000
        chol = (
            (math.sqrt(0.5), 0.0),
            (0.1 / math.sqrt(0.5), math.sqrt(0.2 - 0.01 / 0.5)),
        )
        acc = [[0.0] * 4 for _ in range(4)]
        acc2 = [[0.0] * 4 for _ in range(4)]
        for _ in range(draws):
            x = [0.0, 0.0]
            z = []
            for _ in range(4):
                z.append(x[0] + 0.5 * x[1] + rng.gauss(0.0, math.sqrt(0.2)))
                e = (rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0))
                w = (chol[0][0] * e[0], chol[1][0] * e[0] + chol[1][1] * e[1])
                x = [
                    a2[0][0] * x[0] + a2[0][1] * x[1] + w[0],
                    a2[1][0] * x[0] + a2[1][1] * x[1] + w[1],
                ]
            for i in range(4):
                for j in range(4):
                    p = z[i] * z[j]
                    acc[i][j] += p
                    acc2[i][j] += p * p
        for i in range(4):
            for j in range(4):
                mean = acc[i][j] / draws
                sd = math.sqrt((acc2[i][j] / draws - mean * mean) / draws)
                self.assertLess(abs(mean - c2[i][j]), 4.5 * sd + 1e-12)

    def test_fisher_matches_finite_difference_hessian(self) -> None:
        """The information equals the finite-difference Hessian of the NLL."""
        process = LinearStateSpaceModel(
            PLANT, (1.0, 1.0), 0.25, ((0.05, 0.0), (0.0, 0.1))
        )
        for model in (IDEAL, LAGGED, with_first_order_sensor(process, 0.5)):
            horizon = 9
            j = response_matrix(model, horizon)
            z = tuple(
                sum(j[t][c] * TRUTH[c] for c in range(2)) + TRUTH[2]
                for t in range(horizon)
            )
            nll = state_space_negative_log_likelihood(model, z)
            hess = central_hessian(nll, TRUTH)
            full = state_space_fisher_information(model, horizon).full_information
            assert full is not None
            for a in range(3):
                for b in range(3):
                    self.assertAlmostEqual(
                        hess[a][b], full[a][b], delta=1e-5 * (1.0 + abs(full[a][b]))
                    )

    def test_lagged_system_is_the_analytic_lagged_mode(self) -> None:
        """The augmented system reproduces (1 - lag)(a^{t+1} - lag^{t+1})/(a - lag)."""
        jac = response_matrix(LAGGED, 25)
        for t in range(25):
            self.assertAlmostEqual(jac[t][0], lagged_response(0.9, 0.8, t), delta=1e-13)
            self.assertAlmostEqual(
                jac[t][1], lagged_response(-0.9, 0.8, t), delta=1e-13
            )
        ideal = response_matrix(with_first_order_sensor(IDEAL, 0.0), 10)
        plain = response_matrix(IDEAL, 10)
        for t in range(10):
            self.assertAlmostEqual(ideal[t][0], plain[t][0], delta=1e-15)
            self.assertAlmostEqual(ideal[t][1], plain[t][1], delta=1e-15)

    def test_sensor_gain(self) -> None:
        """The gain is 1 at DC and (1 - lag)/(1 + lag) at Nyquist."""
        self.assertRel(sensor_gain(0.8, 0.0), 1.0)
        self.assertRel(sensor_gain(0.8, math.pi), 0.2 / 1.8)
        self.assertEqual(sensor_gain(0.0, 1.234), 1.0)

    def test_validation(self) -> None:
        """Unsupported inputs raise ValueError."""
        with self.assertRaises(ValueError):
            with_first_order_sensor(IDEAL, 1.0)
        with self.assertRaises(ValueError):
            LinearStateSpaceModel(PLANT, (1.0,), 0.25)
        with self.assertRaises(ValueError):
            LinearStateSpaceModel(PLANT, (1.0, 1.0), 0.0)
        with self.assertRaises(ValueError):
            LinearStateSpaceModel(PLANT, (1.0, 1.0), 0.25, ((1.0, 2.0), (0.0, 1.0)))
        with self.assertRaises(ValueError):
            state_space_fisher_information(IDEAL, 5, times=(2, 1))
        with self.assertRaises(ValueError):
            state_space_fisher_information(IDEAL, 5, times=(1, 7))
        with self.assertRaises(ValueError):
            state_space_fisher_information(IDEAL, 5, offset_variance=-1.0)
        with self.assertRaises(ValueError):
            state_space_fisher_information(IDEAL, 3, times=(0, 1))
        with self.assertRaises(ValueError):
            sensor_gain(1.0, 0.0)


class SamplingDesignTests(Base):
    """EQ-MEAS-DES-022: time-domain criterion and exact sampling design."""

    def lagged_info_by_formula(self, times: tuple[int, ...]) -> float:
        """Return ``ln det`` of the Schur information by an independent route.

        With white noise and an unknown offset, ``det`` of the Schur
        complement is ``det([J 1]'[J 1] / sigma^2) / (T / sigma^2)``.

        Args:
            times: Sample indices.

        Returns:
            The log-determinant.

        References:
            [EQ-MEAS-DES-022]. Evaluates a 3 by 3 determinant.

        """
        rows = [
            (lagged_response(0.9, 0.8, t), lagged_response(-0.9, 0.8, t), 1.0)
            for t in times
        ]
        g = [
            [sum(r[i] * r[j] for r in rows) / 0.25 for j in range(3)] for i in range(3)
        ]
        det = (
            g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1])
            - g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0])
            + g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0])
        )
        if det / g[2][2] <= 1e-9:
            return -math.inf
        return math.log(det / g[2][2])

    def test_d_loss_against_the_determinant_formula(self) -> None:
        """The D loss of a schedule equals -ln det by the 3 by 3 formula."""
        for times in ((0, 1, 2, 3), (0, 4, 8, 11), (2, 3, 5, 7, 9)):
            self.assertAlmostEqual(
                sampling_loss(LAGGED, 12, times),
                -self.lagged_info_by_formula(times),
                delta=1e-9,
            )

    def test_exhaustive_search_matches_brute_force_over_all_subsets(self) -> None:
        """The best D schedule equals the minimum of the independent formula."""
        best = best_sampling_times(LAGGED, 12, 4)
        formula = {
            times: -self.lagged_info_by_formula(times)
            for times in combinations(range(12), 4)
        }
        want = min(formula, key=lambda k: formula[k])
        self.assertEqual(best.evaluated, 495)
        self.assertEqual(best.times, want)
        self.assertAlmostEqual(best.loss, formula[want], delta=1e-9)

    def test_ignoring_the_sensor_lag_costs_information(self) -> None:
        """The ideal-sensor design is strictly worse under the lagged sensor."""
        ideal_design = best_sampling_times(IDEAL, 12, 4)
        aware_design = best_sampling_times(LAGGED, 12, 4)
        self.assertNotEqual(ideal_design.times, aware_design.times)
        regret = sampling_loss(LAGGED, 12, ideal_design.times) - aware_design.loss
        self.assertGreater(regret, 0.5)
        c_ideal = best_sampling_times(IDEAL, 12, 4, criterion="c", contrast=(0.0, 1.0))
        c_aware = best_sampling_times(LAGGED, 12, 4, criterion="c", contrast=(0.0, 1.0))
        loss_ideal = sampling_loss(
            LAGGED, 12, c_ideal.times, criterion="c", contrast=(0.0, 1.0)
        )
        self.assertGreater(loss_ideal, c_aware.loss)

    def test_a_criterion_and_singular_schedule(self) -> None:
        """The A loss is tr(bound) and too few samples give an infinite loss."""
        fisher = state_space_fisher_information(LAGGED, 10, times=(0, 2, 4, 6, 8))
        self.assertRel(
            sampling_loss(LAGGED, 10, (0, 2, 4, 6, 8), criterion="a"),
            fisher.covariance_bound[0][0] + fisher.covariance_bound[1][1],
        )
        self.assertTrue(math.isinf(sampling_loss(LAGGED, 10, (0, 1))))

    def test_validation(self) -> None:
        """Unsupported inputs raise ValueError."""
        with self.assertRaises(ValueError):
            sampling_loss(LAGGED, 10, (0, 1, 2, 3), criterion="e")
        with self.assertRaises(ValueError):
            sampling_loss(LAGGED, 10, (0, 1, 2, 3), criterion="c")
        with self.assertRaises(ValueError):
            best_sampling_times(LAGGED, 10, 11)
        with self.assertRaises(ValueError):
            best_sampling_times(LAGGED, 60, 12)
        with self.assertRaises(ValueError):
            best_sampling_times(LAGGED, 6, 2)


class SpectralTests(Base):
    """EQ-MEAS-DES-023: infinite-horizon information, time and frequency domain."""

    def test_time_domain_sum_equals_spectral_integral(self) -> None:
        """Closed form against the Parseval integral for several mode pairs."""
        for a, c, lag in (
            (0.9, 0.9, 0.8),
            (-0.9, -0.9, 0.8),
            (0.9, -0.9, 0.8),
            (0.5, 0.7, 0.2),
            (0.9, 0.3, 0.0),
            (-0.4, 0.6, 0.5),
        ):
            time = lagged_modal_information(a, c, lag, 0.25)
            freq = lagged_modal_information_spectral(a, c, lag, 0.25)
            self.assertRel(time, freq, 1e-12)

    def test_closed_form_against_the_direct_sum(self) -> None:
        """The closed form equals the sum of the analytic lagged responses."""
        for a, c, lag in ((0.9, -0.9, 0.8), (0.6, 0.6, 0.3)):
            direct = sum(
                lagged_response(a, lag, t) * lagged_response(c, lag, t)
                for t in range(600)
            )
            self.assertRel(lagged_modal_information(a, c, lag, 1.0), direct, 1e-12)

    def test_ideal_sensor_is_the_geometric_series(self) -> None:
        """With lag 0 the entry is 1 / (sigma^2 (1 - a c))."""
        self.assertRel(
            lagged_modal_information(0.9, -0.9, 0.0, 0.25), 1.0 / (0.25 * (1.0 + 0.81))
        )
        self.assertRel(
            lagged_modal_information(0.9, 0.9, 0.0, 0.25), 1.0 / (0.25 * (1.0 - 0.81))
        )

    def test_finite_horizon_stacked_information_converges_to_the_integral(self) -> None:
        """The stacked time-domain matrix (no offset) tends to the spectral one."""
        fisher = state_space_fisher_information(LAGGED, 110, offset_variance=0.0)
        modes = (0.9, -0.9)
        for i in range(2):
            for j in range(2):
                spectral = lagged_modal_information_spectral(
                    modes[i], modes[j], 0.8, 0.25
                )
                self.assertRel(fisher.information[i][j], spectral, 1e-6)

    def test_lag_removes_most_of_the_fast_mode_information(self) -> None:
        """The fast mode keeps a small fraction of its ideal-sensor information."""
        ideal = lagged_modal_information(-0.9, -0.9, 0.0, 0.25)
        lagged = lagged_modal_information(-0.9, -0.9, 0.8, 0.25)
        slow_ideal = lagged_modal_information(0.9, 0.9, 0.0, 0.25)
        slow_lagged = lagged_modal_information(0.9, 0.9, 0.8, 0.25)
        self.assertLess(lagged / ideal, 0.05)
        self.assertGreater(slow_lagged / slow_ideal, 0.2)

    def test_validation(self) -> None:
        """Unsupported inputs raise ValueError."""
        with self.assertRaises(ValueError):
            lagged_modal_information(1.0, 0.5, 0.2, 1.0)
        with self.assertRaises(ValueError):
            lagged_modal_information(0.8, 0.5, 0.8, 1.0)
        with self.assertRaises(ValueError):
            lagged_modal_information(0.5, 0.5, 1.0, 1.0)
        with self.assertRaises(ValueError):
            lagged_modal_information(0.5, 0.5, 0.2, 0.0)
        with self.assertRaises(ValueError):
            lagged_modal_information_spectral(0.5, 0.5, 0.2, 1.0, points=4)


class PracticalIdentifiabilityTests(Base):
    """EQ-MEAS-DES-021: a finite sensor bandwidth hides an observable direction."""

    horizon = 40

    def profile(self, model: LinearStateSpaceModel, index: int):  # type: ignore[no-untyped-def]
        """Return the profile-likelihood classification of one parameter.

        Args:
            model: The state-space model.
            index: Parameter to profile (0 slow mode, 1 fast mode).

        Returns:
            The profile adapter result on a bounded physical grid.

        References:
            [REF-RAUE-ETAL-2009]. No mathematical equation is evaluated.

        """
        jac = response_matrix(model, self.horizon)
        z = tuple(
            sum(jac[t][c] * TRUTH[c] for c in range(2)) + TRUTH[2]
            for t in range(self.horizon)
        )
        nll = state_space_negative_log_likelihood(model, z)
        center = TRUTH[index]
        grid = tuple(center - 2.0 + 0.5 * i for i in range(9))
        return profile_adapter(nll, TRUTH, index, grid)

    def test_both_systems_are_structurally_observable(self) -> None:
        """The ideal and the lagged system both have full observability rank."""
        for model in (IDEAL, LAGGED):
            fisher = state_space_fisher_information(model, self.horizon)
            self.assertEqual(fisher.observability_rank, 2)
            self.assertGreater(fisher.eigenvalues[0], 0.0)

    def test_condition_number_separates_the_two(self) -> None:
        """The lag worsens the condition number and the fast-mode bound."""
        ideal = state_space_fisher_information(IDEAL, self.horizon)
        lagged = state_space_fisher_information(LAGGED, self.horizon)
        self.assertGreater(lagged.condition_number, 5.0 * ideal.condition_number)
        self.assertGreater(
            lagged.covariance_bound[1][1], 20.0 * ideal.covariance_bound[1][1]
        )

    def test_profile_likelihood_classification(self) -> None:
        """Fast mode: identified with the ideal sensor, not with the lag."""
        ideal = self.profile(IDEAL, 1)
        lagged = self.profile(LAGGED, 1)
        self.assertEqual(ideal.classification, "identified")
        self.assertEqual(lagged.classification, "practically_nonidentifiable")
        self.assertEqual(lagged.lower_status, "unbounded_within_grid")
        self.assertEqual(lagged.upper_status, "unbounded_within_grid")
        slow = self.profile(LAGGED, 0)
        self.assertEqual(slow.classification, "identified")

    def test_profile_equals_the_cramer_rao_parabola(self) -> None:
        """In the linear-Gaussian model LR(q) = (q - q_hat)^2 / bound exactly."""
        for model in (IDEAL, LAGGED):
            result = self.profile(model, 1)
            bound = state_space_fisher_information(model, self.horizon)
            var = bound.covariance_bound[1][1]
            for q, ratio in zip(result.grid, result.likelihood_ratio, strict=True):
                self.assertAlmostEqual(
                    ratio, (q - TRUTH[1]) ** 2 / var, delta=1e-5 * (1.0 + ratio)
                )
            self.assertIsNotNone(result.wald_standard_error)
            assert result.wald_standard_error is not None
            self.assertRel(result.wald_standard_error, math.sqrt(var), 1e-4)


if __name__ == "__main__":
    unittest.main()
