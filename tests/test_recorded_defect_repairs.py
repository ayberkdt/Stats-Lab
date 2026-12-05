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
import importlib.util
import math
import unittest
from fractions import Fraction

from uncertis.core.stability import package_stability
from uncertis.measurement import design
from uncertis.measurement.quality_control.monitor_delay_ar1 import (
    cusum_arl_ar1,
    cusum_delay_ar1,
    ewma_arl_ar1,
)
from uncertis.measurement.quality_control.monitor_steady_ar1 import (
    cusum_limit_for_arl_ar1,
    ewma_steady_delay_ar1,
)
from uncertis.stats.distributions import Beta, Normal
from uncertis.stats.distributions._autodiff import Dual
from uncertis.stats.distributions._continuous import standardized_double_double

# 1 - x^a, the survival function of Beta(a, 1): (a, x, value), mpmath, 50 digits.
BETA_SF_REFERENCES = (
    (1e-20, 0.01, 4.605170185988091e-20),
    (1e-20, 0.1, 2.3025850929940455e-20),
    (1e-20, 0.2, 1.6094379124341002e-20),
    (1e-20, 0.3, 1.203972804325936e-20),
    (1e-20, 0.5, 6.931471805599452e-21),
    (1e-20, 0.7, 3.566749439387324e-21),
    (1e-20, 0.8, 2.2314355131420967e-21),
    (1e-20, 0.9, 1.0536051565782626e-21),
    (1e-20, 0.95, 5.1293294387550575e-22),
    (1e-20, 0.999, 1.0005003335835343e-23),
    (1e-15, 0.01, 4.605170185988081e-15),
    (1e-15, 0.1, 2.302585092994043e-15),
    (1e-15, 0.2, 1.6094379124340991e-15),
    (1e-15, 0.3, 1.2039728043259353e-15),
    (1e-15, 0.5, 6.931471805599452e-16),
    (1e-15, 0.7, 3.566749439387324e-16),
    (1e-15, 0.8, 2.231435513142097e-16),
    (1e-15, 0.9, 1.0536051565782628e-16),
    (1e-15, 0.95, 5.129329438755058e-17),
    (1e-15, 0.999, 1.0005003335835344e-18),
    (1e-12, 0.01, 4.605170185977488e-12),
    (1e-12, 0.1, 2.3025850929913946e-12),
    (1e-12, 0.2, 1.6094379124328052e-12),
    (1e-12, 0.3, 1.2039728043252113e-12),
    (1e-12, 0.5, 6.931471805597051e-13),
    (1e-12, 0.7, 3.5667494393866883e-13),
    (1e-12, 0.8, 2.231435513141848e-13),
    (1e-12, 0.9, 1.0536051565782073e-13),
    (1e-12, 0.95, 5.1293294387549265e-14),
    (1e-12, 0.999, 1.000500333583534e-15),
    (1e-9, 0.01, 4.6051701753842955e-09),
    (1e-9, 0.1, 2.3025850903430966e-09),
    (1e-9, 0.2, 1.6094379111389553e-09),
    (1e-9, 0.3, 1.2039728036011608e-09),
    (1e-9, 0.5, 6.931471803197188e-10),
    (1e-9, 0.7, 3.5667494387512393e-10),
    (1e-9, 0.8, 2.231435512893132e-10),
    (1e-9, 0.9, 1.0536051565227586e-10),
    (1e-9, 0.95, 5.129329438623508e-11),
    (1e-9, 0.999, 1.0005003335830339e-12),
    (1e-8, 0.01, 4.605170079950131e-08),
    (1e-8, 0.1, 2.3025850664845553e-08),
    (1e-8, 0.2, 1.6094378994826485e-08),
    (1e-8, 0.3, 1.2039727970781835e-08),
    (1e-8, 0.5, 6.931471781576803e-09),
    (1e-8, 0.7, 3.5667494330264736e-09),
    (1e-8, 0.8, 2.231435510652445e-09),
    (1e-8, 0.9, 1.0536051560232208e-09),
    (1e-8, 0.95, 5.129329437439557e-10),
    (1e-8, 0.999, 1.0005003335785294e-11),
    (1e-6, 0.01, 4.605159582208148e-06),
    (1e-6, 0.1, 2.302582442047025e-06),
    (1e-6, 0.2, 1.609436617289598e-06),
    (1e-6, 0.3, 1.20397207955097e-06),
    (1e-6, 0.5, 6.931469403334938e-07),
    (1e-6, 0.7, 3.5667488033023215e-07),
    (1e-6, 0.8, 2.231435264176893e-07),
    (1e-6, 0.9, 1.0536051010740733e-07),
    (1e-6, 0.95, 5.1293293072049574e-08),
    (1e-6, 0.999, 1.000500333083034e-09),
    (1e-4, 0.01, 0.0004604109969121545),
    (1e-4, 0.1, 0.00023023200184341366),
    (1e-4, 0.2, 0.0001609308404862308),
    (1e-4, 0.3, 0.00012039003297088697),
    (1e-4, 0.5, 6.931231584642809e-05),
    (1e-4, 0.7, 3.566685831635753e-05),
    (1e-4, 0.8, 2.2314106168050327e-05),
    (1e-4, 0.9, 1.053599606178626e-05),
    (1e-4, 0.95, 5.129316283767304e-06),
    (1e-4, 0.999, 1.0005002835334903e-07),
    (5e-4, 0.01, 0.002299936177446683),
    (5e-4, 0.1, 0.0011506300634948506),
    (5e-4, 0.2, 0.0008043952567526567),
    (5e-4, 0.3, 0.0006018052447020397),
    (5e-4, 0.5, 0.0003465135405906454),
    (5e-4, 0.7, 0.00017832157078768491),
    (5e-4, 0.8, 0.00011156555175801586),
    (5e-4, 0.9, 5.267887024849682e-05),
    (5e-4, 0.95, 2.5646318321330647e-05),
    (5e-4, 0.999, 5.002500416666734e-07),
)

# 1 - (1 - x)^b, the CDF of Beta(1, b): (b, x, value), mpmath, 50 digits.
BETA_CDF_REFERENCES = (
    (1e-20, 0.01, 1.005033585350144e-22),
    (1e-20, 0.1, 1.053605156578263e-21),
    (1e-20, 0.2, 2.2314355131420975e-21),
    (1e-20, 0.3, 3.566749439387323e-21),
    (1e-20, 0.5, 6.931471805599452e-21),
    (1e-20, 0.7, 1.2039728043259358e-20),
    (1e-20, 0.8, 1.6094379124341005e-20),
    (1e-20, 0.9, 2.3025850929940458e-20),
    (1e-20, 0.95, 2.99573227355399e-20),
    (1e-20, 0.999, 6.907755278982135e-20),
    (1e-15, 0.01, 1.0050335853501441e-17),
    (1e-15, 0.1, 1.0536051565782631e-16),
    (1e-15, 0.2, 2.2314355131420974e-16),
    (1e-15, 0.3, 3.5667494393873234e-16),
    (1e-15, 0.5, 6.931471805599452e-16),
    (1e-15, 0.7, 1.2039728043259351e-15),
    (1e-15, 0.8, 1.6094379124340995e-15),
    (1e-15, 0.9, 2.3025850929940434e-15),
    (1e-15, 0.95, 2.995732273553986e-15),
    (1e-15, 0.999, 6.907755278982113e-15),
    (1e-12, 0.01, 1.005033585350139e-14),
    (1e-12, 0.1, 1.0536051565782075e-13),
    (1e-12, 0.2, 2.2314355131418487e-13),
    (1e-12, 0.3, 3.5667494393866873e-13),
    (1e-12, 0.5, 6.931471805597051e-13),
    (1e-12, 0.7, 1.203972804325211e-12),
    (1e-12, 0.8, 1.6094379124328054e-12),
    (1e-12, 0.9, 2.302585092991395e-12),
    (1e-12, 0.95, 2.9957322735495027e-12),
    (1e-12, 0.999, 6.9077552789582775e-12),
    (1e-9, 0.01, 1.0050335853450938e-11),
    (1e-9, 0.1, 1.053605156522759e-10),
    (1e-9, 0.2, 2.2314355128931325e-10),
    (1e-9, 0.3, 3.566749438751239e-10),
    (1e-9, 0.5, 6.931471803197188e-10),
    (1e-9, 0.7, 1.2039728036011606e-09),
    (1e-9, 0.8, 1.6094379111389555e-09),
    (1e-9, 0.9, 2.302585090343097e-09),
    (1e-9, 0.95, 2.9957322690667843e-09),
    (1e-9, 0.999, 6.907755255123595e-09),
    (1e-8, 0.01, 1.0050335852996396e-10),
    (1e-8, 0.1, 1.0536051560232212e-09),
    (1e-8, 0.2, 2.2314355106524457e-09),
    (1e-8, 0.3, 3.5667494330264728e-09),
    (1e-8, 0.5, 6.931471781576803e-09),
    (1e-8, 0.7, 1.2039727970781833e-08),
    (1e-8, 0.8, 1.6094378994826488e-08),
    (1e-8, 0.9, 2.3025850664845556e-08),
    (1e-8, 0.95, 2.995732228681931e-08),
    (1e-8, 0.999, 6.907755040396727e-08),
    (1e-6, 0.01, 1.0050335802996816e-08),
    (1e-6, 0.1, 1.0536051010740737e-07),
    (1e-6, 0.2, 2.2314352641768937e-07),
    (1e-6, 0.3, 3.566748803302321e-07),
    (1e-6, 0.5, 6.931469403334938e-07),
    (1e-6, 0.7, 1.2039720795509698e-06),
    (1e-6, 0.8, 1.6094366172895984e-06),
    (1e-6, 0.9, 2.3025824420470254e-06),
    (1e-6, 0.95, 2.9957277863525433e-06),
    (1e-6, 0.999, 6.907731420495575e-06),
    (1e-4, 0.01, 1.0050330803040595e-06),
    (1e-4, 0.1, 1.0535996061786264e-05),
    (1e-4, 0.2, 2.2314106168050334e-05),
    (1e-4, 0.3, 3.566685831635752e-05),
    (1e-4, 0.5, 6.931231584642809e-05),
    (1e-4, 0.7, 0.00012039003297088696),
    (1e-4, 0.8, 0.00016093084048623082),
    (1e-4, 0.9, 0.0002302320018434137),
    (1e-4, 0.95, 0.00029952835977661195),
    (1e-4, 0.999, 0.0006905369974100783),
    (5e-4, 0.01, 5.025155300615524e-06),
    (5e-4, 0.1, 5.267887024849683e-05),
    (5e-4, 0.2, 0.0001115655517580159),
    (5e-4, 0.3, 0.00017832157078768486),
    (5e-4, 0.5, 0.0003465135405906454),
    (5e-4, 0.7, 0.0006018052447020396),
    (5e-4, 0.8, 0.000804395256752657),
    (5e-4, 0.9, 0.0011506300634948506),
    (5e-4, 0.95, 0.001496744895188284),
    (5e-4, 0.999, 0.0034479198652316435),
)


def _relative(value: float, reference: float) -> float:
    """Return ``|value - reference| / |reference|``.

    References:
        No mathematical equation is evaluated.

    """
    return abs(value - reference) / abs(reference)


def _tolerance(reference: float) -> float:
    """Return the relative tolerance for a tail value.

    Values below the 1e-3 switch use the closed form (4e-15); larger ones keep
    the established route, whose error for a shape near 1e-4 is up to 2.5e-13.

    References:
        No mathematical equation is evaluated.

    """
    return 4e-15 if reference < 1e-3 else 5e-13


class BetaShapeOneTailTests(unittest.TestCase):
    """``Beta(a, 1).sf`` and ``Beta(1, b).cdf`` for a small shape."""

    def test_sf_with_second_shape_one_matches_closed_form(self) -> None:
        """Survival function of ``Beta(a, 1)`` keeps full digits for a tiny ``a``."""
        for shape, point, reference in BETA_SF_REFERENCES:
            with self.subTest(shape=shape, point=point):
                value = Beta(shape, 1.0).sf(point)
                self.assertLess(_relative(value, reference), _tolerance(reference))

    def test_cdf_with_first_shape_one_matches_closed_form(self) -> None:
        """CDF of ``Beta(1, b)`` keeps full digits for a tiny ``b``."""
        for shape, point, reference in BETA_CDF_REFERENCES:
            with self.subTest(shape=shape, point=point):
                value = Beta(1.0, shape).cdf(point)
                self.assertLess(_relative(value, reference), _tolerance(reference))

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


@unittest.skipUnless(importlib.util.find_spec("mpmath"), "mpmath is not installed")
class BetaGateAgainstIncompleteBetaTests(unittest.TestCase):
    """The gate of the closed form agrees with ``mpmath.betainc`` at 30 digits."""

    def test_points_on_both_sides_of_the_gate(self) -> None:
        """Tails of ``Beta(a, 1)`` and ``Beta(1, b)`` match the regularized beta."""
        import mpmath

        mpmath.mp.dps = 30
        for shape in (1e-8, 1e-5, 5e-4, 2e-3, 0.3):
            for point in (0.05, 0.2, 0.3, 0.6, 0.7, 0.9, 0.99):
                with self.subTest(shape=shape, point=point):
                    a, x = mpmath.mpf(shape), mpmath.mpf(point)
                    sf = 1 - mpmath.betainc(a, 1, 0, x, regularized=True)
                    cdf = mpmath.betainc(1, a, 0, x, regularized=True)
                    self.assertLess(
                        _relative(Beta(shape, 1.0).sf(point), float(sf)), 5e-13
                    )
                    self.assertLess(
                        _relative(Beta(1.0, shape).cdf(point), float(cdf)), 5e-13
                    )


class BetaGuardTests(unittest.TestCase):
    """A derivative is never dropped and no wrong quantile replaces an error."""

    def test_unit_dual_shape_still_raises(self) -> None:
        """A ``Dual`` shape equal to one is refused by cdf and sf, as before."""
        with self.assertRaises(TypeError):
            Beta(Dual(1.0, (1.0,)), 1e-20).cdf(0.9)
        with self.assertRaises(TypeError):
            Beta(1e-20, Dual(1.0, (1.0,))).sf(0.1)

    def test_non_unit_tiny_shape_quantile_is_refused(self) -> None:
        """No quantile is returned when the centre rounds to one and no shape is one."""
        for first, second in ((1000.0, 1e-20), (2.0, 1e-20), (0.5, 1e-20)):
            for target in (1e-300, 1e-20, 0.5):
                with self.subTest(first=first, target=target):
                    with self.assertRaises(ValueError):
                        Beta(first, second).quantile(target)

    def test_unit_shape_quantile_matches_the_closed_form(self) -> None:
        """``Beta(1, b).quantile(p) = -expm1(log1p(-p) / b)`` and rises with ``p``."""
        law = Beta(1.0, 1e-20)
        previous = 0.0
        for target in (1e-300, 1e-30, 1e-25, 2.3025850929940458e-20):
            reference = -math.expm1(math.log1p(-target) / 1e-20)
            value = law.quantile(target)
            with self.subTest(target=target):
                self.assertLess(abs(value - reference), 1e-12 * reference)
                self.assertGreaterEqual(value, previous)
                self.assertLess(abs(law.cdf(value) - target), 1e-12 * target)
            previous = value


# Values of the code before ADR-0365: (tail, shape, point, value). Recorded
# from the unchanged source, so they pin the established route in this build.
BETA_BASE_VALUES = (
    ("sf", 0.5, 0.05, 0.7763932022500211),
    ("cdf", 0.5, 0.05, 0.025320565519103614),
    ("sf", 0.5, 0.3, 0.4522774424948339),
    ("cdf", 0.5, 0.3, 0.16333997346592444),
    ("sf", 0.5, 0.5, 0.29289321881345265),
    ("cdf", 0.5, 0.5, 0.29289321881345265),
    ("sf", 0.5, 0.8, 0.10557280900008413),
    ("cdf", 0.5, 0.8, 0.5527864045000421),
    ("sf", 0.5, 0.95, 0.02532056551910364),
    ("cdf", 0.5, 0.95, 0.776393202250021),
    ("sf", 1.0, 0.05, 0.95),
    ("cdf", 1.0, 0.05, 0.049999999999999996),
    ("sf", 1.0, 0.3, 0.7),
    ("cdf", 1.0, 0.3, 0.3),
    ("sf", 1.0, 0.5, 0.5),
    ("cdf", 1.0, 0.5, 0.5),
    ("sf", 1.0, 0.8, 0.19999999999999993),
    ("cdf", 1.0, 0.8, 0.8),
    ("sf", 1.0, 0.95, 0.050000000000000044),
    ("cdf", 1.0, 0.95, 0.95),
    ("sf", 1.5, 0.05, 0.988819660112501),
    ("cdf", 1.5, 0.05, 0.07405453724314844),
    ("sf", 1.5, 0.3, 0.8356832327484501),
    ("cdf", 1.5, 0.3, 0.41433798142614703),
    ("sf", 1.5, 0.5, 0.6464466094067263),
    ("cdf", 1.5, 0.5, 0.6464466094067263),
    ("sf", 1.5, 0.8, 0.2844582472000672),
    ("cdf", 1.5, 0.8, 0.9105572809000084),
    ("sf", 1.5, 0.95, 0.0740545372431485),
    ("cdf", 1.5, 0.95, 0.988819660112501),
    ("sf", 3.0, 0.05, 0.999875),
    ("cdf", 3.0, 0.05, 0.14262499999999997),
    ("sf", 3.0, 0.3, 0.973),
    ("cdf", 3.0, 0.3, 0.657),
    ("sf", 3.0, 0.5, 0.875),
    ("cdf", 3.0, 0.5, 0.875),
    ("sf", 3.0, 0.8, 0.4879999999999998),
    ("cdf", 3.0, 0.8, 0.992),
    ("sf", 3.0, 0.95, 0.14262500000000009),
    ("cdf", 3.0, 0.95, 0.999875),
    ("sf", 40.0, 0.05, 1.0),
    ("cdf", 40.0, 0.05, 0.871487843434897),
    ("sf", 40.0, 0.3, 1.0),
    ("cdf", 40.0, 0.3, 0.999999363319424),
    ("sf", 40.0, 0.5, 0.9999999999990905),
    ("cdf", 40.0, 0.5, 0.9999999999990905),
    ("sf", 40.0, 0.8, 0.9998670772004216),
    ("cdf", 40.0, 0.8, 1.0),
    ("sf", 40.0, 0.95, 0.8714878434348972),
    ("cdf", 40.0, 0.95, 1.0),
    ("sf", 0.001, 0.2, 0.0016081434617760682),
    ("cdf", 0.001, 0.2, 0.0002231186566436927),
    ("sf", 0.001, 0.4, 0.0009158710657100212),
    ("cdf", 0.001, 0.4, 0.0005106951745702522),
    ("sf", 0.001, 0.9, 0.00010535496543362289),
    ("cdf", 0.001, 0.9, 0.0022999361774468374),
    ("sf", 0.001, 0.99, 1.0050285349045257e-05),
    ("cdf", 0.001, 0.99, 0.004594582648473011),
    ("sf", 0.002, 0.2, 0.0032137007981590804),
    ("cdf", 0.002, 0.2, 0.0004461875313524429),
    ("sf", 0.002, 0.4, 0.0018309033116110384),
    ("cdf", 0.002, 0.4, 0.0010211295395791754),
    ("sf", 0.002, 0.9, 0.00021069883119850433),
    ("cdf", 0.002, 0.9, 0.004594582648473233),
    ("sf", 0.002, 0.99, 2.0100469689854932e-05),
    ("cdf", 0.002, 0.99, 0.009168055107232287),
    ("sf", 0.00095, 0.2, 0.0015277977437645474),
    ("cdf", 0.00095, 0.2, 0.00021196390622480268),
    ("sf", 0.00095, 0.4, 0.0008700974407840679),
    ("cdf", 0.00095, 0.4, 0.00048516661117628735),
    ("sf", 0.00095, 0.9, 0.00010008748078879568),
    ("cdf", 0.00095, 0.9, 0.0021850651003509913),
    ("sf", 0.00095, 0.99, 9.54777348054703e-06),
    ("cdf", 0.00095, 0.99, 0.004365355691208994),
    ("sf", 0.0009, 0.2, 0.0014474455599206015),
    ("cdf", 0.0009, 0.2, 0.00020080903134968748),
    ("sf", 0.0009, 0.4, 0.0008243217187126613),
    ("cdf", 0.0009, 0.4, 0.0004596373957417803),
    ("sf", 0.0009, 0.9, 9.481996839465028e-05),
    ("cdf", 0.0009, 0.9, 0.002070180797472454),
    ("sf", 0.0009, 0.99, 9.045261359528084e-06),
    ("cdf", 0.0009, 0.99, 0.004136075946410633),
)


class BetaOrdinaryInputsTests(unittest.TestCase):
    """Inputs away from the repaired corner keep the established values."""

    def test_moderate_shapes_equal_the_recorded_base_values(self) -> None:
        """Shapes of ordinary size reproduce the stored base values (1e-14)."""
        for tail, shape, point, expected in BETA_BASE_VALUES:
            if shape < 0.1:
                continue
            with self.subTest(tail=tail, shape=shape, point=point):
                value = (
                    Beta(shape, 1.0).sf(point)
                    if tail == "sf"
                    else Beta(1.0, shape).cdf(point)
                )
                self.assertLess(abs(value - expected), 1e-14 * expected)

    def test_shapes_next_to_the_switch_stay_within_the_old_error(self) -> None:
        """Shapes of 9e-4 to 2e-3 differ from the base by at most 1e-12 relative."""
        for tail, shape, point, expected in BETA_BASE_VALUES:
            if shape >= 0.1:
                continue
            with self.subTest(tail=tail, shape=shape, point=point):
                value = (
                    Beta(shape, 1.0).sf(point)
                    if tail == "sf"
                    else Beta(1.0, shape).cdf(point)
                )
                self.assertLess(abs(value - expected), 1e-12 * expected)

    def test_closed_form_is_continuous_across_the_switch(self) -> None:
        """Around the 1e-3 switch of ``Beta(5e-4, 1).sf`` the value stays accurate.

        The reference is ``-expm1(a log x)``, evaluated here; 41 points spread
        over 4000 doubles on each side of the switch point must agree to 5e-13
        and the sequence may fall by at most 4.5e-16 anywhere it should rise.
        """
        shape = 5e-4
        centre = 0.13519992539749967
        law = Beta(shape, 1.0)
        points = [centre]
        up = down = centre
        for _ in range(20):
            for _ in range(200):
                up = math.nextafter(up, 1.0)
                down = math.nextafter(down, 0.0)
            points += [up, down]
        points.sort()
        previous = None
        for point in points:
            value = law.sf(point)
            reference = -math.expm1(shape * math.log(point))
            self.assertLess(abs(value - reference), 5e-13 * reference)
            if previous is not None:
                self.assertLess(value, previous + 4.5e-16)
            previous = value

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

    def test_ewma_grid_refused(self) -> None:
        """An EWMA grid that returned -72078.36 on the base is refused."""
        with self.assertRaises(ValueError):
            ewma_arl_ar1(0.2, 3.0, phi=-0.4, n_states=10, n_z=8, quad=24)

    def test_strong_autocorrelation_on_default_grids_is_refused(self) -> None:
        """Default grids at phi = 0.9 gave 44.76 (EWMA) and 22.83 (CUSUM) on the base.

        Finer grids give about 33.1 and 28, so the base values were off by
        roughly 35 and 18 percent.
        """
        with self.assertRaises(ValueError):
            ewma_arl_ar1(0.2, 3.0, phi=0.9)
        with self.assertRaises(ValueError):
            cusum_arl_ar1(0.25, 2.0, phi=0.9)

    def test_steady_state_and_limit_design_propagate_the_refusal(self) -> None:
        """The steady-state delay and the limit design refuse the same grids."""
        with self.assertRaises(ValueError):
            ewma_steady_delay_ar1(0.2, 3.0, phi=0.9, shift=1.0)
        with self.assertRaises(ValueError):
            cusum_limit_for_arl_ar1(1.0, 100.0, phi=0.9)

    def test_refined_grids_agree(self) -> None:
        """Two fine grids differ by under 5 percent (the sequence is not monotone)."""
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
        self.assertEqual(package_stability("uncertis.numerics.linalg.krylov"), "stable")
        doc = importlib.import_module("uncertis.numerics.linalg.krylov").__doc__ or ""
        self.assertNotIn("Experimental", doc)
        self.assertIn("Stable (added in 0.28)", doc)


if __name__ == "__main__":
    unittest.main()
