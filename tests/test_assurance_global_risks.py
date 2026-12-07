"""Far-tail accuracy of the global consumer's and producer's risks.

References are 50-digit ``mpmath`` evaluations that use no library routine.
For one item (tabulated in ``_SINGLE``, composite tanh-sinh quadrature of the
positive integrands) the risks are the integrals of the normal process density
times the acceptance probability over the non-conforming set (consumer) and times the
rejection probability over the conforming set (producer). For two independent
identical items with single-item acceptance probability ``a``, conformance
probability ``c`` and single-item risks ``r_c`` and ``r_p``, the lot risks are
``a^2 - j^2 = r_c (2 a - r_c)`` and ``c^2 - j^2 = r_p (2 c - r_p)`` with
``j = a - r_c = c - r_p``. For a disc of radius ``R`` as tolerance and as
acceptance region in the plane, with ``q ~ N(0, s^2 I)`` and reading error
``N(0, u^2 I)``, the risks are the negative-binomial mixtures of regularized
incomplete gamma functions

    consumer = sum_k pi0 (1 - pi0)^k P(k + 1, x) Q(k + 1, y),
    producer = sum_k pi0 (1 - pi0)^k Q(k + 1, x) P(k + 1, y),

with ``pi0 = u^2 / (s^2 + u^2)``, ``x = R^2 / (2 u^2)`` and
``y = R^2 (1 / (2 s^2) + 1 / (2 u^2))``; the tabulated values were produced
from these series at 30 digits and are all sums of positive terms.
"""

from __future__ import annotations

import unittest

from uncertis.engineering.risk import global_conformity_risks
from uncertis.engineering.risk.lot.correlated import LotModel, lot_global_risks
from uncertis.engineering.risk.regions.ellipsoid import Ellipsoid
from uncertis.engineering.risk.regions.ellipsoid_global import ellipsoid_global_risks

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

mpmath.mp.dps = 40
_IDENTITY2 = ((1.0, 0.0), (0.0, 1.0))


def _phi(x):
    """Return the standard normal distribution function in mpmath."""
    return mpmath.ncdf(x)


def _relative(observed, exact):
    """Return ``|observed - exact| / exact`` as a float."""
    exact = mpmath.mpf(exact)
    return float(abs(mpmath.mpf(observed) - exact) / exact)


# (process_sd, measurement_sd, half-width of the tolerance, consumer's risk,
# producer's risk) of one item with mean zero and acceptance limits equal to the
# tolerance limits. The values are composite tanh-sinh quadratures at 50 digits
# of the positive integrands, split at geometric distances from the limits,
# with the acceptance probability written as a difference of upper tails.
_SINGLE = (
    (1.0, 0.2, 9.0, 7.245166266753020856974169e-20, 9.391230219628313679261537e-19),
    (1.0, 0.1, 5.0, 8.922571570142984703457847e-8, 0.0000001677729226821705667520551),
    (1.0, 0.3, 3.0, 0.0006518830839609157230709353, 0.002011869547015638941764085),
    (1.0, 0.01, 13.0, 5.895911325377769381632981e-40, 6.94008597328036154805932e-40),
    (1.0, 1.0, 13.0, 5.748111805359979935171459e-39, 3.842148327120647469227183e-20),
    (1.0, 0.1, 2.0, 0.003809551070393287789238967, 0.004892029697050383653222837),
    (0.1, 0.01, 1.0, 3.663145699113699123997448e-24, 1.3547692176845950323273e-23),
    (1.0, 0.5, 2.0, 0.01238874930782329896512358, 0.04052675553176753820243144),
    (1.0, 0.1, 8.0, 2.625432178329517422640596e-16, 7.346120183321674781304705e-16),
    (1.0, 0.2, 10.0, 5.089160388361428115552412e-24, 9.614363463291295522329984e-23),
    (1.0, 0.5, 3.0, 0.0008448121377927752354212119, 0.005435374166068227663550481),
    (1.0, 0.3, 6.0, 6.391647112972553285997361e-10, 7.752333683494704199244626e-9),
    (1.0, 1.0, 9.0, 1.031943733906637591714413e-19, 1.966160440317654398278117e-10),
)
# lot items: (process_sd, measurement_sd, half-width) of the single-item table
_LOT_ITEMS = (
    (1.0, 0.1, 8.0),
    (1.0, 0.2, 10.0),
    (1.0, 0.5, 3.0),
    (1.0, 0.3, 6.0),
    (1.0, 1.0, 9.0),
)


def _single(sp, um, half):
    """Return the tabulated consumer's and producer's risks of one item."""
    for row in _SINGLE:
        if row[:3] == (sp, um, half):
            return mpmath.mpf(row[3]), mpmath.mpf(row[4])
    raise KeyError((sp, um, half))


class ScalarGlobalRisksFarTail(unittest.TestCase):
    """The scalar global risks keep a relative accuracy in the far tail."""

    def test_symmetric_grid_is_relatively_accurate(self) -> None:
        """Risks from 1e-2 to 1e-40 agree with the references to 1e-8 relative."""
        for sp, um, half, consumer, producer in _SINGLE:
            with self.subTest(sp=sp, um=um, half=half):
                result = global_conformity_risks(0.0, sp, um, lower=-half, upper=half)
                self.assertLess(_relative(result.consumer_risk, consumer), 1e-8)
                self.assertLess(_relative(result.producer_risk, producer), 1e-8)

    def test_peak_far_inside_a_wide_tolerance_is_found(self) -> None:
        """A narrow peak 100 process standard deviations out is integrated."""
        # the producer's mass sits within 0.01 of the limits of +-1, which are
        # 100 process standard deviations away
        result = global_conformity_risks(0.0, 0.01, 0.1, lower=-1.0, upper=1.0)
        self.assertLess(
            _relative(result.producer_risk, "2.512425252605338875842784e-23"), 1e-8
        )
        # the consumer's risk, about 1e-2174, underflows to zero
        self.assertLess(result.consumer_risk, 1e-300)

    def test_one_sided_guard_band_with_offset_mean(self) -> None:
        """A one-sided rule with a guard band and an offset mean is accurate."""
        result = global_conformity_risks(0.3, 1.0, 0.2, upper=6.0, accept_upper=5.5)
        self.assertLess(
            _relative(result.consumer_risk, "1.043648606077450421505116e-11"), 1e-8
        )
        self.assertLess(
            _relative(result.producer_risk, "0.0000001647287439498736211797933"), 1e-8
        )

    def test_acceptance_probability_and_conditional_risk(self) -> None:
        """The acceptance probability is a closed form."""
        result = global_conformity_risks(0.0, 1.0, 0.2, lower=-9.0, upper=9.0)
        s = mpmath.sqrt(mpmath.mpf(1) + mpmath.mpf("0.2") ** 2)
        accept = 1 - 2 * _phi(-9 / s)
        self.assertLess(_relative(result.probability_accept, accept), 1e-12)
        consumer = mpmath.mpf("7.245166266753020856974169e-20")
        self.assertLess(
            _relative(result.conditional_consumer_risk, consumer / accept), 1e-8
        )


class LotGlobalRisksFarTail(unittest.TestCase):
    """The lot risks of independent items keep a relative accuracy."""

    @staticmethod
    def _lot_reference(sp, um, half):
        """Return the lot risks of two independent identical items."""
        consumer, producer = _single(sp, um, half)
        s = mpmath.sqrt(mpmath.mpf(sp) ** 2 + mpmath.mpf(um) ** 2)
        accept = 1 - 2 * _phi(-mpmath.mpf(half) / s)
        conform = 1 - 2 * _phi(-mpmath.mpf(half) / mpmath.mpf(sp))
        return consumer * (2 * accept - consumer), producer * (2 * conform - producer)

    def test_independent_pair_grid_is_relatively_accurate(self) -> None:
        """Both lot risks agree with the closed-form pair to 1e-8 relative."""
        for sp, um, half in _LOT_ITEMS:
            with self.subTest(sp=sp, um=um, half=half):
                model = LotModel((0.0, 0.0), (sp, sp), _IDENTITY2, (um, um), _IDENTITY2)
                result = lot_global_risks(model, lower=-half, upper=half)
                consumer, producer = self._lot_reference(sp, um, half)
                self.assertLess(_relative(result.consumer_risk, consumer), 1e-8)
                self.assertLess(_relative(result.producer_risk, producer), 1e-8)

    def test_error_estimate_bounds_the_true_error(self) -> None:
        """The true error of the worse risk is at most four error estimates."""
        for sp, um, half in _LOT_ITEMS:
            with self.subTest(sp=sp, um=um, half=half):
                model = LotModel((0.0, 0.0), (sp, sp), _IDENTITY2, (um, um), _IDENTITY2)
                result = lot_global_risks(model, lower=-half, upper=half)
                consumer, producer = self._lot_reference(sp, um, half)
                worst = max(
                    abs(mpmath.mpf(result.consumer_risk) - consumer),
                    abs(mpmath.mpf(result.producer_risk) - producer),
                )
                self.assertLessEqual(float(worst), 4.0 * result.error_estimate)

    def test_error_estimate_is_relative_to_the_risk(self) -> None:
        """The error estimate is far below the risk it qualifies."""
        model = LotModel((0.0, 0.0), (1.0, 1.0), _IDENTITY2, (0.1, 0.1), _IDENTITY2)
        result = lot_global_risks(model, lower=-8.0, upper=8.0)
        # the risks are about 5e-16 and 1.5e-15: an absolute estimate of 1e-15
        # would hide a relative error of one
        self.assertLess(result.error_estimate, 1e-3 * result.consumer_risk)

    def test_three_items_in_a_chain_of_blocks(self) -> None:
        """Three independent items combine as a sum of products of blocks."""
        # three independent items: the lot risk is a sum over blocks of products
        model = LotModel(
            (0.0,) * 3,
            (1.0,) * 3,
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            (0.3,) * 3,
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        )
        result = lot_global_risks(model, lower=-6.0, upper=6.0)
        consumer, _ = _single(1.0, 0.3, 6.0)
        s = mpmath.sqrt(mpmath.mpf(1) + mpmath.mpf("0.3") ** 2)
        accept = 1 - 2 * _phi(-6 / s)
        # 1 - (1 - consumer/accept)^3 of accepted lots has a non-conforming item
        expected = accept**3 * (1 - (1 - consumer / accept) ** 3)
        self.assertLess(_relative(result.consumer_risk, expected), 1e-8)

    def test_weakly_coupled_pair_in_one_block_matches_independent_items(self) -> None:
        """A block of two items agrees with independent items when coupled weakly."""
        # a correlation of 1e-12 joins the items into one block of four
        # dimensions without changing the answer beyond the accuracy of the rule
        rho = 1e-12
        coupled = ((1.0, rho), (rho, 1.0))
        model = LotModel((0.0, 0.0), (1.0, 1.0), coupled, (0.5, 0.5), _IDENTITY2)
        result = lot_global_risks(model, lower=-3.0, upper=3.0)
        self.assertEqual(result.blocks, ((0, 1),))
        consumer, producer = self._lot_reference(1.0, 0.5, 3.0)
        self.assertLess(_relative(result.consumer_risk, consumer), 1e-6)
        self.assertLess(_relative(result.producer_risk, producer), 1e-6)


# (radius, measurement_sd, consumer's risk, producer's risk) for q ~ N(0, I)
_DISC_TABLE = (
    (2.0, 0.1, 0.009530909359062036110471, 0.01223752569710618329837),
    (2.0, 0.3, 0.02244334688093113103307, 0.04674353208466384287433),
    (2.0, 1.0, 0.03628547535023636709092, 0.2688296332850659967924),
    (3.0, 0.1, 0.001109703909116157783218, 0.001615851028466908502716),
    (3.0, 0.3, 0.002419423676784179810765, 0.007418408920733619807293),
    (3.0, 1.0, 0.003638699825133820254195, 0.09792892784875585054127),
    (5.0, 0.1, 5.583061001561175090517e-7, 0.000001049281136812927215025),
    (5.0, 0.3, 0.0000010736737139137814789, 0.000007807671080662402033227),
    (5.0, 1.0, 0.000001444823043371529030276, 0.001928172306099002100251),
    (6.0, 0.1, 2.605071399505968334825e-9, 5.57622126640173252881e-9),
    (6.0, 0.3, 4.760846840900574861137e-9, 5.685403119262919178028e-8),
    (6.0, 1.0, 6.164570527095582144452e-9, 0.0001234007386774619324513),
    (7.0, 0.1, 4.355527629072676265626e-12, 1.06414425620632135265e-11),
    (7.0, 0.3, 7.611729675420076822894e-12, 1.578295166303640675344e-10),
    (7.0, 1.0, 9.558390204371331669989e-12, 0.000004785104053170757005413),
    (9.0, 0.1, 5.755411747300082423824e-19, 1.846661855417693939378e-18),
    (9.0, 0.3, 9.337016683713660742124e-19, 7.136489688175776633495e-17),
    (9.0, 1.0, 1.120750623799679308988e-18, 1.605228053729605123299e-9),
)


def _disc_risks(radius, um, **options):
    """Return the library's risks of the disc case."""
    region = Ellipsoid((0.0, 0.0), ((1 / radius**2, 0.0), (0.0, 1 / radius**2)))
    return ellipsoid_global_risks(
        region,
        region,
        (0.0, 0.0),
        _IDENTITY2,
        ((um * um, 0.0), (0.0, um * um)),
        **options,
    )


class EllipsoidGlobalRisksFarTail(unittest.TestCase):
    """The ellipsoid global risks keep a relative accuracy in the far tail."""

    def test_disc_grid_is_relatively_accurate(self) -> None:
        """Risks from 1e-2 to 1e-19 agree with the series to 1e-8 relative."""
        run = {(2.0, 0.3), (3.0, 0.3), (5.0, 0.3), (6.0, 0.3)}
        run |= {(7.0, 0.3), (7.0, 1.0), (9.0, 0.3), (9.0, 1.0)}
        for radius, um, consumer, producer in _DISC_TABLE:
            if (radius, um) not in run:
                continue
            with self.subTest(radius=radius, um=um):
                result = _disc_risks(radius, um)
                self.assertLess(_relative(result.consumer_risk, consumer), 1e-8)
                self.assertLess(_relative(result.producer_risk, producer), 1e-8)
                self.assertTrue(result.converged)
                self.assertLess(result.series_error_bound, 1e-8 * (consumer + producer))
                accept = -mpmath.expm1(-(mpmath.mpf(radius) ** 2) / (2 * (1 + um**2)))
                conform = -mpmath.expm1(-(mpmath.mpf(radius) ** 2) / 2)
                self.assertLess(_relative(result.probability_accept, accept), 1e-12)
                self.assertLess(_relative(result.probability_conform, conform), 1e-12)

    def test_converged_is_false_when_the_series_is_cut_short(self) -> None:
        """A mixture cut at three terms cannot meet the relative target."""
        result = _disc_risks(7.0, 0.3, max_terms=3)
        self.assertFalse(result.converged)


if __name__ == "__main__":
    unittest.main()
