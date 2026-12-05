"""Tests for recalibration intervals from a fitted drift and held-out checks.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name where one exists; analytic values are compared at relative
1e-12 against the formula recomputed here, stored values within half a unit
of their last printed digit. Simulated histories are used only as seeded
independent checks, never as expected values.

References:
    [REF-ILAC-G24-2022], [REF-KLEIN-MOESCHBERGER-2003].

"""

from __future__ import annotations

import dataclasses
import math
import random
import unittest
from statistics import NormalDist

from uncertis.measurement import (
    DriftObservation,
    LinearDriftFit,
    LinearDriftModel,
    fit_linear_drift,
    fitted_drift_risks,
    holdout_drift_check,
    recalibration_interval,
    recalibration_interval_from_fit,
)

N01 = NormalDist()

# FX-15-DRIFT-OOT: initial bias sd 0.05, drift 0.02 +- 0.01 per month, L = 0.3.
FX_15_STORED = {
    3.0: "1.92784e-05",
    6.0: "0.0105927",
    9.0: "0.121901",
    12.0: "0.322223",
    18.0: "0.626166",
}


def stored_tolerance(text: str) -> float:
    """Return half a unit of the last stored digit, in the stored scale.

    Args:
        text: The stored value, decimal or with an exponent (``1.92784e-05``).

    Returns:
        Half a unit in the last place of the mantissa, times the exponent.

    References:
        [REF-ILAC-G24-2022]. No mathematical equation is evaluated.

    """
    mantissa, _, exponent = text.partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (-decimals) * (10.0 ** int(exponent) if exponent else 1.0)


def fx_15_fit() -> LinearDriftFit:
    """Return a fit whose predictive law is that of FX-15-DRIFT-OOT.

    Returns:
        A converged fit with intercept 0, slope 0.02, ``sigma = 0.05`` and a
        diagonal covariance with ``Var(b) = 0.01^2`` and ``Var(a) = 0``, so
        that ``sigma^2 + t^2 Var(b)`` is ``0.05^2 + (0.01 t)^2``.

    References:
        [EQ-MEAS-TRC-002], [EQ-MEAS-TRC-006].

    """
    cov = ((0.0, 0.0, 0.0), (0.0, 1e-4, 0.0), (0.0, 0.0, 0.0))
    return LinearDriftFit(0.0, 0.02, 0.05, 0.0, cov, 3, 0, 1, True, 0.0)


def normal_cdf(z: float) -> float:
    """Return ``Phi(z)`` through ``erfc``, accurate in the lower tail.

    Args:
        z: Argument.

    Returns:
        ``erfc(-z / sqrt(2)) / 2``; ``NormalDist.cdf`` goes through ``erf``
        and loses relative accuracy below about ``1e-6``.

    References:
        [EQ-MEAS-TRC-002]. No mathematical equation of the registry beyond
        the normal law is evaluated.

    """
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def two_sided(mean: float, sd: float, limit: float) -> float:
    """Return ``P(|Y| > limit)`` for ``Y ~ N(mean, sd^2)`` with ``NormalDist``.

    Args:
        mean: Mean.
        sd: Positive standard deviation.
        limit: Positive limit.

    Returns:
        The two tails added.

    References:
        [EQ-MEAS-TRC-002]. No mathematical equation of the registry beyond
        the normal law is evaluated.

    """
    return normal_cdf((-limit - mean) / sd) + normal_cdf((mean - limit) / sd)


def simulated_history(
    seed: int, n: int, *, bend: float = 0.0, limit: float = 0.3
) -> list[DriftObservation]:
    """Return a seeded history with upper out-of-tolerance entries.

    Args:
        seed: Generator seed.
        n: Number of inspections.
        bend: Coefficient of an added ``t^2`` term (zero for a linear
            drift).
        limit: Deviations of ``limit`` or more become interval entries.

    Returns:
        Inspections of ``dev = 0.02 + 0.03 t + bend t^2 + N(0, 0.05^2)`` at
        uniform times in ``[0, 12]``.

    References:
        [EQ-MEAS-TRC-005]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        t = rng.uniform(0.0, 12.0)
        d = 0.02 + 0.03 * t + bend * t * t + rng.gauss(0.0, 0.05)
        out.append(
            DriftObservation.exact(t, d)
            if d < limit
            else DriftObservation.out_of_tolerance(t, limit)
        )
    return out


class Fx15IntervalTests(unittest.TestCase):
    """The interval search driven by a fitted drift, against FX-15-DRIFT-OOT."""

    def test_fx_15_drift_oot_risks_from_a_fit(self) -> None:
        """FX-15-DRIFT-OOT: risks at 3, 6, 9, 12 and 18 months."""
        times = tuple(FX_15_STORED)
        risks = fitted_drift_risks(fx_15_fit(), 0.3, times)
        for t, risk in zip(times, risks, strict=True):
            text = FX_15_STORED[t]
            self.assertLess(abs(risk - float(text)), stored_tolerance(text), t)

    def test_fx_15_drift_oot_equals_the_model_function(self) -> None:
        """FX-15-DRIFT-OOT: risks and interval equal ``recalibration_interval``."""
        model = LinearDriftModel(0.05, 0.02, 0.01, 0.3)
        grid = [float(m) for m in range(1, 19)]
        want = recalibration_interval(
            model, risk_limit=0.05, candidates=grid, policy_maximum=18.0
        )
        got = recalibration_interval_from_fit(
            fx_15_fit(),
            tolerance=0.3,
            risk_limit=0.05,
            candidates=grid,
            policy_maximum=18.0,
        )
        self.assertEqual(want.interval, 7.0)
        self.assertEqual(got.recommendation.interval, 7.0)
        self.assertEqual(got.recommendation.limited_by, "risk")
        self.assertEqual(got.recommendation.candidates, want.candidates)
        for a, b in zip(got.recommendation.risks, want.risks, strict=True):
            self.assertAlmostEqual(a / b, 1.0, delta=1e-12)
        self.assertTrue(got.recommendation.requires_review)
        self.assertLessEqual(got.recommendation.risks[6], 0.05)
        self.assertGreater(got.recommendation.risks[7], 0.05)

    def test_fx_15_policy_maximum_cannot_be_exceeded(self) -> None:
        """FX-15-DRIFT-OOT: the maximum caps the interval; a tiny limit gives none."""
        fit = fx_15_fit()
        grid = [float(m) for m in range(1, 19)]
        capped = recalibration_interval_from_fit(
            fit, tolerance=0.3, risk_limit=0.05, candidates=grid, policy_maximum=5.0
        )
        self.assertEqual(capped.recommendation.interval, 5.0)
        self.assertEqual(capped.recommendation.limited_by, "policy_maximum")
        self.assertEqual(capped.recommendation.candidates, (1.0, 2.0, 3.0, 4.0, 5.0))
        none = recalibration_interval_from_fit(
            fit, tolerance=0.3, risk_limit=1e-12, candidates=grid, policy_maximum=18.0
        )
        self.assertIsNone(none.recommendation.interval)
        self.assertIsNone(none.recommendation.risk_at_interval)

    def test_scan_stops_at_the_first_violation(self) -> None:
        """A later candidate with low risk is not chosen across a violation."""
        fit = dataclasses.replace(fx_15_fit(), intercept=-0.4, slope=0.1)
        grid = [1.0, 2.0, 3.0, 4.0]
        got = recalibration_interval_from_fit(
            fit, tolerance=0.3, risk_limit=0.05, candidates=grid, policy_maximum=18.0
        )
        risks = got.recommendation.risks
        self.assertGreater(risks[0], 0.05)
        self.assertLessEqual(risks[2], 0.05)
        self.assertIsNone(got.recommendation.interval)
        self.assertEqual(got.recommendation.limited_by, "risk")

    def test_covariance_cross_term_enters_the_predictive_spread(self) -> None:
        """Var(a + b t) = C_aa + 2 t C_ab + t^2 C_bb is used, with sigma^2."""
        cov = ((4e-4, -3e-5, 0.0), (-3e-5, 9e-5, 0.0), (0.0, 0.0, 1e-3))
        fit = LinearDriftFit(0.05, 0.03, 0.04, 0.0, cov, 6, 2, 5, True, 0.0)
        for t in (2.0, 6.0, 10.0):
            var = 0.04**2 + 4e-4 + 2.0 * t * -3e-5 + t * t * 9e-5
            want = two_sided(0.05 + 0.03 * t, math.sqrt(var), 0.3)
            got = fitted_drift_risks(fit, 0.3, [t])[0]
            self.assertAlmostEqual(got / want, 1.0, delta=1e-12)
            plug = two_sided(0.05 + 0.03 * t, 0.04, 0.3)
            got_plug = fitted_drift_risks(fit, 0.3, [t], parameter_uncertainty=False)[0]
            self.assertAlmostEqual(got_plug / plug, 1.0, delta=1e-12)
            if 0.05 + 0.03 * t < 0.3:
                self.assertGreater(got, got_plug)
            else:
                self.assertLess(got, got_plug)


class FittedHistoryTests(unittest.TestCase):
    """The interval from a maximum-likelihood fit of a censored history."""

    def test_interval_from_a_censored_history(self) -> None:
        """Exhaustive scan of the candidates equals the recommendation."""
        history = simulated_history(41, 40)
        fit = fit_linear_drift(history)
        self.assertTrue(fit.converged)
        self.assertGreater(fit.n_censored, 0)
        grid = [0.5 * k for k in range(1, 41)]
        got = recalibration_interval_from_fit(
            fit, tolerance=0.3, risk_limit=0.05, candidates=grid, policy_maximum=15.0
        )
        assert fit.covariance is not None
        c = fit.covariance
        longest = None
        for t in grid:
            if t > 15.0:
                break
            var = fit.sigma**2 + c[0][0] + 2.0 * t * c[0][1] + t * t * c[1][1]
            risk = two_sided(fit.intercept + fit.slope * t, math.sqrt(var), 0.3)
            if risk > 0.05:
                break
            longest = t
        self.assertEqual(got.recommendation.interval, longest)
        self.assertIsNotNone(longest)
        self.assertLessEqual(got.recommendation.interval or 0.0, 15.0)
        self.assertEqual(len(got.plug_in_risks), len(got.recommendation.risks))
        self.assertAlmostEqual(got.slope, fit.slope)
        self.assertAlmostEqual(got.slope_standard_error or 0.0, math.sqrt(c[1][1]))
        shorter = recalibration_interval_from_fit(
            fit,
            tolerance=0.3,
            risk_limit=0.05,
            candidates=grid,
            policy_maximum=15.0,
            parameter_uncertainty=False,
        )
        self.assertGreaterEqual(shorter.recommendation.interval or 0.0, longest or 0.0)

    def test_slope_within_noise_is_warned(self) -> None:
        """A drift rate within one standard error of zero is flagged."""
        cov = ((1e-4, 0.0, 0.0), (0.0, 4e-4, 0.0), (0.0, 0.0, 1e-3))
        fit = LinearDriftFit(0.0, 0.01, 0.05, 0.0, cov, 5, 0, 3, True, 0.0)
        got = recalibration_interval_from_fit(
            fit, tolerance=0.3, risk_limit=0.05, candidates=[1.0], policy_maximum=2.0
        )
        self.assertTrue(any("standard error of zero" in w for w in got.warnings))
        clear = recalibration_interval_from_fit(
            fx_15_fit(),
            tolerance=0.3,
            risk_limit=0.05,
            candidates=[1.0],
            policy_maximum=2.0,
        )
        self.assertEqual(clear.warnings, ())

    def test_refusals(self) -> None:
        """Unusable fits and invalid settings raise ValueError."""
        fit = fx_15_fit()
        args = {"tolerance": 0.3, "risk_limit": 0.05, "candidates": [1.0, 2.0]}
        with self.assertRaises(ValueError):
            recalibration_interval_from_fit(
                dataclasses.replace(fit, converged=False),
                policy_maximum=2.0,
                **args,  # type: ignore[arg-type]
            )
        no_cov = dataclasses.replace(fit, covariance=None)
        with self.assertRaises(ValueError):
            recalibration_interval_from_fit(
                no_cov,
                policy_maximum=2.0,
                **args,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            fitted_drift_risks(no_cov, 0.3, [1.0])
        plug = fitted_drift_risks(no_cov, 0.3, [1.0], parameter_uncertainty=False)
        self.assertEqual(len(plug), 1)
        warned = recalibration_interval_from_fit(
            no_cov,
            tolerance=0.3,
            risk_limit=0.05,
            candidates=[1.0],
            policy_maximum=2.0,
            parameter_uncertainty=False,
        )
        self.assertTrue(any("no covariance" in w for w in warned.warnings))
        for bad in ({"tolerance": 0.0}, {"risk_limit": 1.0}, {"policy_maximum": 0.0}):
            settings = {**args, "policy_maximum": 2.0, **bad}
            with self.assertRaises(ValueError):
                recalibration_interval_from_fit(fit, **settings)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            recalibration_interval_from_fit(
                fit,
                tolerance=0.3,
                risk_limit=0.05,
                candidates=[0.0, 1.0],
                policy_maximum=2.0,
            )
        with self.assertRaises(ValueError):
            recalibration_interval_from_fit(
                fit, tolerance=0.3, risk_limit=0.05, candidates=[], policy_maximum=2.0
            )
        with self.assertRaises(ValueError):
            fitted_drift_risks(fit, 0.3, [-1.0])
        with self.assertRaises(ValueError):
            fitted_drift_risks(fit, -0.3, [1.0])


class HoldoutTests(unittest.TestCase):
    """Validation on inspections later than the fit."""

    def test_residuals_equal_the_predictive_formula(self) -> None:
        """Z and the interval probability recomputed from the fit's covariance."""
        history = simulated_history(51, 60)
        check = holdout_drift_check(history, cutoff_time=7.0)
        fit = check.fit
        assert fit.covariance is not None
        c = fit.covariance
        held = sorted((o for o in history if o.time > 7.0), key=lambda o: o.time)
        self.assertEqual(check.n_heldout, len(held))
        self.assertEqual(check.n_train, len(history) - len(held))
        exact = [o for o in held if not o.censored]
        for o, (t, z) in zip(exact, sorted(check.exact_residuals), strict=True):
            self.assertEqual(t, o.time)
            var = fit.sigma**2 + c[0][0] + 2.0 * t * c[0][1] + t * t * c[1][1]
            want = (o.lower - fit.intercept - fit.slope * t) / math.sqrt(var)
            self.assertAlmostEqual(z, want, delta=1e-12)
        for t, p in check.interval_probabilities:
            var = fit.sigma**2 + c[0][0] + 2.0 * t * c[0][1] + t * t * c[1][1]
            want = 1.0 - N01.cdf((0.3 - fit.intercept - fit.slope * t) / math.sqrt(var))
            self.assertAlmostEqual(p, want, delta=1e-12)
            self.assertTrue(0.0 <= p <= 1.0)
        self.assertEqual(
            len(check.exact_residuals) + len(check.interval_probabilities),
            check.n_heldout,
        )

    def test_linear_truth_gives_small_bias_and_unit_spread(self) -> None:
        """A linear drift: mean z within four standard errors, rms z near one."""
        check = holdout_drift_check(simulated_history(52, 80), cutoff_time=6.0)
        n = len(check.exact_residuals)
        self.assertGreater(n, 10)
        assert check.mean_z is not None and check.rms_z is not None
        self.assertLess(abs(check.mean_z), 4.0 / math.sqrt(n))
        self.assertGreater(check.rms_z, 0.5)
        self.assertLess(check.rms_z, 1.6)

    def test_curved_truth_is_detected_by_the_check(self) -> None:
        """A drift that bends upward after the cutoff gives large positive z."""
        history = simulated_history(53, 80, bend=0.012, limit=2.0)
        check = holdout_drift_check(history, cutoff_time=5.0)
        assert check.mean_z is not None
        self.assertGreater(check.mean_z, 2.0)

    def test_without_parameter_uncertainty_the_spread_is_smaller(self) -> None:
        """Plug-in z values are larger in absolute value than with the covariance."""
        history = simulated_history(54, 60)
        full = holdout_drift_check(history, cutoff_time=7.0)
        plug = holdout_drift_check(
            history, cutoff_time=7.0, parameter_uncertainty=False
        )
        assert full.rms_z is not None and plug.rms_z is not None
        self.assertGreater(plug.rms_z, full.rms_z)

    def test_refusals(self) -> None:
        """Nothing held out, or a training part too short, raises ValueError."""
        history = simulated_history(55, 30)
        with self.assertRaises(ValueError):
            holdout_drift_check(history, cutoff_time=100.0)
        with self.assertRaises(ValueError):
            holdout_drift_check(history, cutoff_time=0.0)
        with self.assertRaises(ValueError):
            holdout_drift_check(history, cutoff_time=math.nan)


if __name__ == "__main__":
    unittest.main()
