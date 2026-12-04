"""Regression tests for five recorded defects of the engineering-infrastructure record.

Each defect has a test that fails on the code before ADR-0365 and a check that
ordinary inputs are unchanged. References come from independent routes: mpmath
closed forms at 50 digits (script ``tools/oracles/generate_beta_shape_one_oracles.py``,
values stored below), exact ``fractions.Fraction`` arithmetic, and enumeration.

References:
    [EQ-DIST-BETA-002], [EQ-MEAS-QC-050], [EQ-NUM-DD-001], [EQ-MEAS-DES-018].

"""

from __future__ import annotations

import importlib
import math
import unittest
from fractions import Fraction

from probstat import design
from probstat.distributions import Beta, Normal
from probstat.distributions._continuous import standardized_double_double
from probstat.foundations.stability import package_stability
from probstat.measurement.monitor_delay_ar1 import (
    cusum_arl_ar1,
    cusum_delay_ar1,
    ewma_arl_ar1,
)

# 1 - x^a, the survival function of Beta(a, 1): (a, x, value), mpmath, 50 digits.
BETA_SF_REFERENCES = (
    (1e-20, 0.1, 2.3025850929940455e-20),
    (1e-20, 0.5, 6.931471805599452e-21),
    (1e-20, 0.9, 1.0536051565782626e-21),
    (1e-20, 0.999, 1.0005003335835343e-23),
    (1e-15, 0.1, 2.302585092994043e-15),
    (1e-15, 0.5, 6.931471805599452e-16),
    (1e-15, 0.9, 1.0536051565782628e-16),
    (1e-15, 0.999, 1.0005003335835344e-18),
    (1e-12, 0.1, 2.3025850929913946e-12),
    (1e-12, 0.5, 6.931471805597051e-13),
    (1e-12, 0.9, 1.0536051565782073e-13),
    (1e-12, 0.999, 1.000500333583534e-15),
    (1e-10, 0.1, 2.3025850927289508e-10),
    (1e-10, 0.5, 6.931471805359227e-11),
    (1e-10, 0.9, 1.0536051565727124e-11),
    (1e-10, 0.999, 1.0005003335834844e-13),
    (1e-9, 0.1, 2.3025850903430966e-09),
    (1e-9, 0.5, 6.931471803197188e-10),
    (1e-9, 0.9, 1.0536051565227586e-10),
    (1e-9, 0.999, 1.0005003335830339e-12),
    (1e-8, 0.1, 2.3025850664845553e-08),
    (1e-8, 0.5, 6.931471781576803e-09),
    (1e-8, 0.9, 1.0536051560232208e-09),
    (1e-8, 0.999, 1.0005003335785294e-11),
    (1e-6, 0.1, 2.302582442047025e-06),
    (1e-6, 0.5, 6.931469403334938e-07),
    (1e-6, 0.9, 1.0536051010740733e-07),
    (1e-6, 0.999, 1.000500333083034e-09),
    (1e-4, 0.1, 0.00023023200184341366),
    (1e-4, 0.5, 6.931231584642809e-05),
    (1e-4, 0.9, 1.053599606178626e-05),
    (1e-4, 0.999, 1.0005002835334903e-07),
)

# 1 - (1 - x)^b, the CDF of Beta(1, b): (b, x, value), mpmath, 50 digits.
BETA_CDF_REFERENCES = (
    (1e-20, 0.1, 1.053605156578263e-21),
    (1e-20, 0.5, 6.931471805599452e-21),
    (1e-20, 0.9, 2.3025850929940458e-20),
    (1e-20, 0.999, 6.907755278982135e-20),
    (1e-15, 0.1, 1.0536051565782631e-16),
    (1e-15, 0.5, 6.931471805599452e-16),
    (1e-15, 0.9, 2.3025850929940434e-15),
    (1e-15, 0.999, 6.907755278982113e-15),
    (1e-12, 0.1, 1.0536051565782075e-13),
    (1e-12, 0.5, 6.931471805597051e-13),
    (1e-12, 0.9, 2.302585092991395e-12),
    (1e-12, 0.999, 6.9077552789582775e-12),
    (1e-10, 0.1, 1.0536051565727127e-11),
    (1e-10, 0.5, 6.931471805359227e-11),
    (1e-10, 0.9, 2.302585092728951e-10),
    (1e-10, 0.999, 6.907755276596282e-10),
    (1e-9, 0.1, 1.053605156522759e-10),
    (1e-9, 0.5, 6.931471803197188e-10),
    (1e-9, 0.9, 2.302585090343097e-09),
    (1e-9, 0.999, 6.907755255123595e-09),
    (1e-8, 0.1, 1.0536051560232212e-09),
    (1e-8, 0.5, 6.931471781576803e-09),
    (1e-8, 0.9, 2.3025850664845556e-08),
    (1e-8, 0.999, 6.907755040396727e-08),
    (1e-6, 0.1, 1.0536051010740737e-07),
    (1e-6, 0.5, 6.931469403334938e-07),
    (1e-6, 0.9, 2.3025824420470254e-06),
    (1e-6, 0.999, 6.907731420495575e-06),
    (1e-4, 0.1, 1.0535996061786264e-05),
    (1e-4, 0.5, 6.931231584642809e-05),
    (1e-4, 0.9, 0.0002302320018434137),
    (1e-4, 0.999, 0.0006905369974100783),
)


def _relative(value: float, reference: float) -> float:
    """Return ``|value - reference| / |reference|``.

    References:
        No mathematical equation is evaluated.

    """
    return abs(value - reference) / abs(reference)


class BetaShapeOneTailTests(unittest.TestCase):
    """``Beta(a, 1).sf`` and ``Beta(1, b).cdf`` for a small shape."""

    def test_sf_with_second_shape_one_matches_closed_form(self) -> None:
        """Survival function of ``Beta(a, 1)`` keeps full digits for a tiny ``a``."""
        for shape, point, reference in BETA_SF_REFERENCES:
            with self.subTest(shape=shape, point=point):
                value = Beta(shape, 1.0).sf(point)
                self.assertLess(_relative(value, reference), 4e-15)

    def test_cdf_with_first_shape_one_matches_closed_form(self) -> None:
        """CDF of ``Beta(1, b)`` keeps full digits for a tiny ``b``."""
        for shape, point, reference in BETA_CDF_REFERENCES:
            with self.subTest(shape=shape, point=point):
                value = Beta(1.0, shape).cdf(point)
                self.assertLess(_relative(value, reference), 4e-15)

    def test_recorded_example(self) -> None:
        """The recorded case ``Beta(1e-20, 1).sf(0.1)`` is about 2.3e-20."""
        value = Beta(1e-20, 1.0).sf(0.1)
        self.assertLess(_relative(value, 2.3025850929940455e-20), 4e-15)

    def test_logs_and_inverse_follow(self) -> None:
        """``log_sf`` and ``isf`` of ``Beta(a, 1)`` inherit the repaired tail."""
        law = Beta(1e-20, 1.0)
        reference = 2.3025850929940455e-20
        self.assertLess(
            abs(law.log_sf(0.1) - math.log(reference)), 4e-15 * abs(math.log(reference))
        )
        self.assertLess(abs(law.isf(reference) - 0.1), 1e-12)
        other = Beta(1.0, 1e-20)
        value = 2.3025850929940458e-20
        self.assertLess(abs(other.quantile(value) - 0.9), 1e-12)
        self.assertLess(
            abs(other.log_cdf(0.9) - math.log(value)), 4e-15 * abs(math.log(value))
        )


class BetaOrdinaryInputsTests(unittest.TestCase):
    """Inputs away from the repaired corner keep the established route."""

    def test_moderate_shapes_equal_the_pair_routine(self) -> None:
        """Shapes of ordinary size are returned by the pair routine unchanged."""
        from probstat.distributions._special import regularized_beta_pair

        for shape in (0.5, 1.0, 1.5, 3.0, 40.0):
            for point in (0.05, 0.3, 0.5, 0.8, 0.95):
                with self.subTest(shape=shape, point=point):
                    self.assertEqual(
                        Beta(shape, 1.0).sf(point),
                        regularized_beta_pair(1.0 - point, point, 1.0, shape),
                    )
                    self.assertEqual(
                        Beta(1.0, shape).cdf(point),
                        regularized_beta_pair(point, 1.0 - point, 1.0, shape),
                    )

    def test_uniform_tails_are_exact_complements(self) -> None:
        """``Beta(1, 1)`` is the uniform law: cdf ``x``, sf ``1 - x`` (to 4 ulp)."""
        law = Beta(1.0, 1.0)
        for point in (1e-9, 0.01, 0.4, 0.7, 0.99):
            self.assertLess(abs(law.cdf(point) - point), 4e-16 * max(point, 1e-3))
            self.assertLess(abs(law.sf(point) - (1.0 - point)), 4e-16)


class RunLengthRefusalTests(unittest.TestCase):
    """A coarse grid is refused instead of returning a run length below one."""

    RECORDED = {"phi": 0.3, "n_states": 2, "n_z": 2, "quad": 8}

    def test_recorded_call_is_refused(self) -> None:
        """The recorded call (value -57.73 before the repair) raises."""
        with self.assertRaises(ValueError) as caught:
            cusum_arl_ar1(0.5, 12.0, **self.RECORDED)
        self.assertIn("too coarse", str(caught.exception))

    def test_refinement_sweep_never_returns_below_one(self) -> None:
        """Every grid of the sweep is refused or gives at least one reading."""
        refused = []
        for nodes, n_z, quad in (
            (2, 2, 8),
            (3, 3, 8),
            (4, 4, 8),
            (6, 6, 8),
            (8, 6, 12),
            (14, 6, 12),
            (20, 6, 12),
        ):
            try:
                value = cusum_arl_ar1(
                    0.5, 12.0, phi=0.3, n_states=nodes, n_z=n_z, quad=quad
                )
            except ValueError:
                refused.append(nodes)
                continue
            with self.subTest(n_states=nodes):
                self.assertGreaterEqual(value, 1.0)
        self.assertEqual(refused, [2, 3, 4, 6, 8])

    def test_refined_grids_agree(self) -> None:
        """Past the refusal the value settles: two fine grids agree to 5 percent."""
        fine = [
            cusum_arl_ar1(0.5, 12.0, phi=0.3, n_states=n, n_z=6, quad=12)
            for n in (26, 40)
        ]
        self.assertLess(abs(fine[0] - fine[1]) / fine[1], 0.05)
        self.assertGreater(fine[1], 5e3)

    def test_ordinary_grids_keep_their_values(self) -> None:
        """Values on grids that were accepted before are unchanged (1e-12)."""
        grid = {"n_states": 12, "n_z": 10, "quad": 48}
        pinned = (
            (cusum_arl_ar1(0.5, 3.0, phi=0.5, **grid), 44.051717442121735),
            (cusum_arl_ar1(0.5, 2.5, phi=0.3, shift=1.0, **grid), 5.850263157010869),
            (ewma_arl_ar1(0.2, 2.7, phi=0.3, **grid), 70.88285707558254),
            (
                cusum_delay_ar1(0.5, 3.0, phi=0.3, shift=1.0, change_time=5, **grid),
                6.2458584401269075,
            ),
        )
        for value, expected in pinned:
            self.assertLess(abs(value - expected), 1e-12 * expected)


class StandardizedOverflowTests(unittest.TestCase):
    """``(x - mu) / sigma`` that overflows gives the signed infinity."""

    def test_returns_signed_infinity_with_zero_remainder(self) -> None:
        """The pair is ``(+-inf, 0.0)``, not NaN."""
        self.assertEqual(
            standardized_double_double(1e300, 0.0, 1e-300), (math.inf, 0.0)
        )
        self.assertEqual(
            standardized_double_double(-1e300, 0.0, 1e-300), (-math.inf, 0.0)
        )
        self.assertEqual(
            standardized_double_double(1e300, 0.0, 5e-324), (math.inf, 0.0)
        )

    def test_normal_functions_take_the_limits(self) -> None:
        """A normal law with sigma 1e-300 has limiting tails at 1e300."""
        law = Normal(0.0, 1e-300)
        self.assertEqual(law.cdf(1e300), 1.0)
        self.assertEqual(law.cdf(-1e300), 0.0)
        self.assertEqual(law.sf(1e300), 0.0)
        self.assertEqual(law.sf(-1e300), 1.0)
        self.assertEqual(law.log_cdf(1e300), 0.0)
        self.assertEqual(law.log_cdf(-1e300), -math.inf)
        self.assertEqual(law.log_sf(1e300), -math.inf)
        self.assertEqual(law.log_sf(-1e300), 0.0)

    def test_ordinary_points_are_exact_to_double_double(self) -> None:
        """The pair still carries ``(x - mu) / sigma`` to about 2^-100 (Fractions)."""
        for x, mu, sigma in (
            (7.0, 0.1, 0.3),
            (-12.5, 3.0, 0.7),
            (1e5, 1.0, 3e-3),
            (3.0, 1.0, 0.9),
        ):
            with self.subTest(x=x):
                high, low = standardized_double_double(x, mu, sigma)
                exact = (Fraction(x) - Fraction(mu)) / Fraction(sigma)
                error = abs(Fraction(high) + Fraction(low) - exact)
                self.assertLess(error, abs(exact) * Fraction(1, 2**100))
        self.assertEqual(standardized_double_double(3.0, 1.0, 2.0), (1.0, 0.0))


class InformationDomainTests(unittest.TestCase):
    """Zero readings: the two design functions differ by documented choice."""

    MODEL = design.SharedNuisanceModel(1.0, 1.0, 0.25, 0.25)

    def test_design_information_refuses_zero_repeats(self) -> None:
        """``design_information`` requires ``n >= 1`` (effective variance)."""
        with self.assertRaises(ValueError):
            design.design_information(self.MODEL, 0)

    def test_gain_accepts_zero_readings_and_gives_zero(self) -> None:
        """``calibration_information_gain`` at ``n = 0`` is the limit, zero."""
        for k in range(4):
            value = design.calibration_information_gain(1.0, 0.25, 1.0, 0, 0.25, k)
            self.assertLess(abs(value), 1e-14)

    def test_the_two_agree_for_positive_repeats(self) -> None:
        """For ``n >= 1`` both give ``1/2 ln(1 + v / r_eff)`` (1e-12)."""
        for n in (1, 2, 5, 30):
            for k in (0, 1, 3):
                info = design.design_information(self.MODEL, n, k)
                gain = design.calibration_information_gain(1.0, 0.25, 1.0, n, 0.25, k)
                with self.subTest(n=n, k=k):
                    self.assertLess(abs(info.information_gain - gain), 1e-12)

    def test_the_difference_is_documented(self) -> None:
        """Each docstring names the other function and the zero-reading rule."""
        first = design.design_information.__doc__ or ""
        second = design.calibration_information_gain.__doc__ or ""
        self.assertIn("Zero repeats are refused", first)
        self.assertIn("calibration_information_gain", first)
        self.assertIn("design_information", second)
        self.assertIn("refuses ``n = 0``", second)


class KrylovLabelTests(unittest.TestCase):
    """The module docstring states the label of the stability registry."""

    def test_docstring_matches_registry(self) -> None:
        """The registry says stable; the docstring no longer says experimental."""
        self.assertEqual(package_stability("probstat.linalg.krylov"), "stable")
        doc = importlib.import_module("probstat.linalg.krylov").__doc__ or ""
        self.assertNotIn("Experimental", doc)
        self.assertIn("Stable (added in 0.28)", doc)


if __name__ == "__main__":
    unittest.main()
