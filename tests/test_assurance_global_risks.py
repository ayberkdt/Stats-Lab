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

For two items with correlated true values (``_CORRELATED_PAIRS``: unit
variances, correlation ``rho``, independent errors of standard deviation
``u``, limits ``|.| <= L``) the references are integrals over the true values
only, because the readings are independent given them. With
``g(q) = P(|q + e| <= L)`` and ``T = [-L, L]``,

    producer = int_T phi(q2) (1 - g(q2)) P(q1 in T | q2) dq2
             + int_T phi(q2) g(q2) int_T phi(q1 | q2) (1 - g(q1)) dq1 dq2,
    consumer = int_{q2 not in T} phi(q2) g(q2) int phi(q1 | q2) g(q1) dq1 dq2
             + int_T phi(q2) g(q2) int_{q1 not in T} phi(q1 | q2) g(q1) dq1 dq2.

Every term is positive and the tails come from ``erfc``. The integrals were
evaluated in double precision by composite Gauss-Legendre rules on panels
refined toward the limits and toward the centre of the conditional density;
rules of 10 and of 16 nodes per panel agree to ``3e-15`` relative or better
on every row, and at zero correlation the same code reproduces the product
form of the single-item table to ``4e-15``.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from uncertis.engineering.risk import (
    global_conformity_risks,
    lot_risks_common_error,
    normal_error,
)
from uncertis.engineering.risk.conformity import scalar as scalar_module
from uncertis.engineering.risk.lot import correlated as lot_module
from uncertis.engineering.risk.lot.correlated import LotModel, lot_global_risks
from uncertis.engineering.risk.regions.ellipsoid import Ellipsoid
from uncertis.engineering.risk.regions.ellipsoid_global import ellipsoid_global_risks

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

_REFERENCE_DIGITS = 40


def setUpModule() -> None:
    """Set the reference precision again when the tests of this module start.

    The precision is one setting of the process, and a module that ran
    earlier may have changed it since this one was imported.
    """
    mpmath.mp.dps = _REFERENCE_DIGITS


mpmath.mp.dps = _REFERENCE_DIGITS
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
    (1.0, 0.08, 2.0, 0.003122203997986031332754183, 0.003814383529808286527727878),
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

    def test_weakly_coupled_pair_keeps_the_far_tail_consumer_risk(self) -> None:
        """The consumer's risk of a two-item block keeps its relative accuracy.

        The difference of rectangle probabilities cancels to 1e-16 of its
        minuend here; the block must take the risk from disjoint regions.
        """
        rho = 1e-12
        coupled = ((1.0, rho), (rho, 1.0))
        for sp, um, half in ((1.0, 0.1, 8.0), (1.0, 0.2, 10.0), (1.0, 1.0, 9.0)):
            with self.subTest(sp=sp, um=um, half=half):
                model = LotModel((0.0, 0.0), (sp, sp), coupled, (um, um), _IDENTITY2)
                result = lot_global_risks(model, lower=-half, upper=half)
                self.assertEqual(result.blocks, ((0, 1),))
                consumer, _ = self._lot_reference(sp, um, half)
                self.assertLess(_relative(result.consumer_risk, consumer), 1e-8)

    def test_weakly_coupled_pair_keeps_the_far_tail_producer_risk(self) -> None:
        """The producer's risk of a two-item block keeps its relative accuracy.

        A rejected item whose true value conforms has its true value within a
        few measurement standard deviations of the limit. A rule that
        integrates the true value over the whole tolerance interval before
        the reading has no node there and returns ``6e-21`` for ``1.47e-15``.
        """
        rho = 1e-12
        coupled = ((1.0, rho), (rho, 1.0))
        for sp, um, half in (
            (1.0, 0.3, 6.0),
            (1.0, 0.1, 8.0),
            (1.0, 0.2, 10.0),
            (1.0, 1.0, 9.0),
        ):
            with self.subTest(sp=sp, um=um, half=half):
                model = LotModel((0.0, 0.0), (sp, sp), coupled, (um, um), _IDENTITY2)
                result = lot_global_risks(model, lower=-half, upper=half)
                self.assertEqual(result.blocks, ((0, 1),))
                _, producer = self._lot_reference(sp, um, half)
                self.assertLess(_relative(result.producer_risk, producer), 1e-8)

    def test_far_tail_error_of_a_pair_is_covered(self) -> None:
        """The stated error of a two-item block covers its error in the tail.

        A sum of rectangle probabilities of regions in a tail agrees with the
        reference to about ``1e-13`` relative; the comparison of two orders of
        the rule reported a tenth of that or less.
        """
        rho = 1e-12
        coupled = ((1.0, rho), (rho, 1.0))
        for sp, um, half in _LOT_ITEMS:
            with self.subTest(sp=sp, um=um, half=half):
                model = LotModel((0.0, 0.0), (sp, sp), coupled, (um, um), _IDENTITY2)
                result = lot_global_risks(model, lower=-half, upper=half)
                consumer, producer = self._lot_reference(sp, um, half)
                error = abs(mpmath.mpf(result.consumer_risk) - consumer) + abs(
                    mpmath.mpf(result.producer_risk) - producer
                )
                self.assertLessEqual(float(error), result.error_estimate)
                # the estimate qualifies both risks together
                larger = max(result.consumer_risk, result.producer_risk)
                self.assertLess(result.error_estimate, 1e-9 * larger)

    def test_block_of_three_keeps_both_far_tail_risks(self) -> None:
        """Three weakly coupled items: both risks follow the product form.

        Six coordinates leave the nested rule few nodes per level, so the
        risks agree to a few per cent; the reported error must cover that.
        """
        rho = 1e-12
        coupled = ((1.0, rho, rho), (rho, 1.0, rho), (rho, rho, 1.0))
        identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        for sp, um, half in ((1.0, 0.1, 8.0), (1.0, 1.0, 9.0)):
            with self.subTest(sp=sp, um=um, half=half):
                model = LotModel((0.0,) * 3, (sp,) * 3, coupled, (um,) * 3, identity)
                result = lot_global_risks(model, lower=-half, upper=half)
                self.assertEqual(result.blocks, ((0, 1, 2),))
                c1, p1 = _single(sp, um, half)
                s = mpmath.sqrt(mpmath.mpf(sp) ** 2 + mpmath.mpf(um) ** 2)
                accept = 1 - 2 * _phi(-mpmath.mpf(half) / s)
                conform = 1 - 2 * _phi(-mpmath.mpf(half) / mpmath.mpf(sp))
                consumer = accept**3 - (accept - c1) ** 3
                producer = conform**3 - (conform - p1) ** 3
                self.assertLess(_relative(result.consumer_risk, consumer), 0.05)
                self.assertLess(_relative(result.producer_risk, producer), 0.05)
                self.assertLessEqual(
                    abs(mpmath.mpf(result.consumer_risk) - consumer)
                    + abs(mpmath.mpf(result.producer_risk) - producer),
                    result.error_estimate,
                )


# (rho, measurement_sd, half-width, consumer's risk, producer's risk) of a
# pair of items; see the module docstring for the integrals behind the values
_CORRELATED_PAIRS = (
    (0.5, 0.5, 3.0, 0.0015435448787130086, 0.010496339136085815),
    (0.5, 0.3, 4.0, 3.418238817583863e-05, 0.00016161562904451834),
    (0.5, 0.1, 4.0, 1.6707961012115116e-05, 2.7696069077047827e-05),
    (0.5, 0.3, 5.0, 3.44804842932271e-07, 2.545691789433334e-06),
    (0.5, 0.1, 5.0, 1.7802309785773737e-07, 3.3492504244727904e-07),
    (0.5, 0.03, 5.0, 6.483065023105609e-08, 7.82609772901372e-08),
    (0.5, 0.3, 6.0, 1.2774396226441211e-09, 1.550151535419929e-08),
    (0.5, 0.1, 6.0, 6.93604833525045e-10, 1.4857064185263393e-09),
    (0.5, 0.1, 8.0, 5.250850044827882e-16, 1.4692214371884015e-15),
    (0.5, 1.0, 9.0, 2.0630885742926066e-19, 3.932319872875331e-10),
    (0.9, 0.2, 7.0, 1.3259736358122643e-12, 9.450673449974745e-12),
    (-0.7, 0.3, 8.0, 8.870520410387551e-16, 3.483263736108063e-14),
    (-0.7, 1.0, 6.0, 1.5816357827327538e-09, 4.413098173033475e-05),
    (0.5, 0.2, 10.0, 1.0178320652331496e-23, 1.9228726873022385e-22),
    (0.3, 0.2, 7.0, 1.479253326768596e-12, 9.745658140519132e-12),
    (0.99, 0.3, 5.0, 1.1850959856264423e-07, 2.2702184726362454e-06),
)


class CorrelatedPairRisks(unittest.TestCase):
    """A block of two correlated items keeps its accuracy at every level."""

    def test_both_risks_agree_with_the_reference(self) -> None:
        """Risks from 1e-2 to 1e-19 agree to 1e-8 relative, errors are covered.

        Three things are checked together. A risk between ``1e-8`` and a
        ten-thousandth of its minuend is no longer a difference of rectangle
        probabilities (``rho = 0.5``, ``u = 0.3``, ``L = 5``: off by
        ``1.9e-7``). With limits beyond 7.5 process standard deviations the
        item that leaves its interval is integrated first; behind another
        item its conditional mass lies outside the window of that item's
        level (``rho = 0.5``, ``u = 1``, ``L = 9``: off by ``1.5e-4``). The
        stated error covers the true one.
        """
        for rho, um, half, consumer, producer in _CORRELATED_PAIRS:
            with self.subTest(rho=rho, um=um, half=half):
                coupled = ((1.0, rho), (rho, 1.0))
                model = LotModel((0.0, 0.0), (1.0, 1.0), coupled, (um, um), _IDENTITY2)
                result = lot_global_risks(model, lower=-half, upper=half)
                self.assertEqual(result.blocks, ((0, 1),))
                self.assertLess(_relative(result.consumer_risk, consumer), 1e-8)
                self.assertLess(_relative(result.producer_risk, producer), 1e-8)
                error = abs(result.consumer_risk - consumer) + abs(
                    result.producer_risk - producer
                )
                self.assertLessEqual(error, result.error_estimate)


class UnresolvedBlockDifference(unittest.TestCase):
    """A difference that its stated error does not resolve is not returned.

    The joint vector of three items has six coordinates and the nested rule
    13 nodes per level at the default size, so a difference of two rectangle
    probabilities carries an error of several thousandths. Where the stated
    error is not below the difference, the sum of the probabilities of the
    disjoint regions, all positive, is the value to return.
    """

    def test_three_weakly_coupled_items_of_ordinary_size(self) -> None:
        """Both risks of three items follow the product form.

        For an error standard deviation of ``0.3`` and limits at three
        process standard deviations the producer's risk ``5.99e-3`` was
        returned as ``3.56e-4``.
        """
        rho = 1e-12
        coupled = ((1.0, rho, rho), (rho, 1.0, rho), (rho, rho, 1.0))
        identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        for um, bound in ((0.3, 5e-3), (0.5, 2e-2)):
            with self.subTest(um=um):
                model = LotModel((0.0,) * 3, (1.0,) * 3, coupled, (um,) * 3, identity)
                result = lot_global_risks(model, lower=-3.0, upper=3.0)
                self.assertEqual(result.blocks, ((0, 1, 2),))
                c1, p1 = _single(1.0, um, 3.0)
                s = mpmath.sqrt(1 + mpmath.mpf(um) ** 2)
                accept = 1 - 2 * _phi(-3 / s)
                conform = 1 - 2 * _phi(-mpmath.mpf(3))
                consumer = accept**3 - (accept - c1) ** 3
                producer = conform**3 - (conform - p1) ** 3
                self.assertLess(_relative(result.consumer_risk, consumer), bound)
                self.assertLess(_relative(result.producer_risk, producer), bound)
                self.assertLessEqual(
                    abs(mpmath.mpf(result.consumer_risk) - consumer)
                    + abs(mpmath.mpf(result.producer_risk) - producer),
                    result.error_estimate,
                )

    def test_three_items_with_a_shared_calibration_error(self) -> None:
        """Guard bands and correlated errors: the shared-error integral agrees.

        A common error of standard deviation ``0.15`` and item errors of
        ``0.2`` are errors of ``0.25`` with a correlation of ``0.36``;
        ``lot_risks_common_error`` integrates the lot over the common error
        and shares no rule with the rectangle probabilities. The consumer's
        risk ``3.688e-4`` was returned as ``2.780e-4`` with an error estimate
        of ``7.4e-3``.
        """
        limits = {
            "lower": 8.0,
            "upper": 12.0,
            "accept_lower": 8.5,
            "accept_upper": 11.5,
        }
        reference = lot_risks_common_error(
            3,
            10.0,
            1.0,
            normal_error(0.2),
            normal_error(0.15),
            process_correlation=0.5,
            **limits,
        )
        process = tuple(
            tuple(1.0 if i == j else 0.5 for j in range(3)) for i in range(3)
        )
        errors = tuple(
            tuple(1.0 if i == j else 0.36 for j in range(3)) for i in range(3)
        )
        model = LotModel((10.0,) * 3, (1.0,) * 3, process, (0.25,) * 3, errors)
        result = lot_global_risks(model, **limits)
        self.assertLess(_relative(result.consumer_risk, reference.consumer_risk), 2e-3)
        self.assertLess(_relative(result.producer_risk, reference.producer_risk), 2e-3)
        self.assertLessEqual(
            abs(result.consumer_risk - reference.consumer_risk)
            + abs(result.producer_risk - reference.producer_risk),
            result.error_estimate,
        )


class BlockRuleSelection(unittest.TestCase):
    """Below a ten-thousandth of its minuend a block risk has two estimates.

    The difference of rectangle probabilities and the sum over disjoint
    regions are both computed; the one with the smaller stated error is
    returned, and the sum whenever the difference does not exceed its own
    error. The sum is replaced by a stub here so that each branch is reached.
    """

    @staticmethod
    def _risks(half: float, um: float, pieces: tuple[float, float]):
        """Return the lot risks of a correlated pair with a stubbed sum."""
        coupled = ((1.0, 0.5), (0.5, 1.0))
        model = LotModel((0.0, 0.0), (1.0, 1.0), coupled, (um, um), _IDENTITY2)
        with mock.patch.object(lot_module, "_leaving_risk", return_value=pieces):
            return lot_global_risks(model, lower=-half, upper=half)

    def test_smaller_stated_error_takes_the_sum(self) -> None:
        """A sum with a smaller error than the difference is returned."""
        result = self._risks(5.0, 0.3, (1.25e-7, 1e-20))
        self.assertEqual(result.consumer_risk, 1.25e-7)
        self.assertEqual(result.producer_risk, 1.25e-7)
        self.assertLess(result.error_estimate, 1e-18)

    def test_larger_stated_error_keeps_the_difference(self) -> None:
        """A sum with a larger error than the difference is not returned."""
        result = self._risks(5.0, 0.3, (1.25e-7, 1e-3))
        self.assertLess(_relative(result.consumer_risk, 3.44804842932271e-07), 1e-5)
        self.assertLess(_relative(result.producer_risk, 2.545691789433334e-06), 1e-5)
        self.assertLess(result.error_estimate, 1e-11)

    def test_unresolved_difference_takes_the_sum(self) -> None:
        """A difference within its own error gives way whatever the sum states."""
        result = self._risks(8.0, 0.1, (5e-16, 1e-3))
        self.assertEqual(result.consumer_risk, 5e-16)
        self.assertEqual(result.producer_risk, 5e-16)


class LotDifferenceErrorEstimate(unittest.TestCase):
    """The error of a difference of rectangle probabilities is reported.

    Each outer level of the nested rule integrates over at most 7.5 standard
    deviations beyond zero and omits up to ``2 Phi(-7.5) = 6.4e-14`` of the
    probability. A comparison of two orders does not see this: a pair with
    ``u = 0.3`` and limits at 3 was off by ``9.7e-14`` in both risks together
    with a stated error of ``2.1e-15``.
    """

    def _check(self, um: float, half: float) -> None:
        """Compare the stated error of a weakly coupled pair with the true one."""
        rho = 1e-12
        coupled = ((1.0, rho), (rho, 1.0))
        model = LotModel((0.0, 0.0), (1.0, 1.0), coupled, (um, um), _IDENTITY2)
        result = lot_global_risks(model, lower=-half, upper=half)
        self.assertEqual(result.blocks, ((0, 1),))
        consumer, producer = LotGlobalRisksFarTail._lot_reference(1.0, um, half)
        error = abs(mpmath.mpf(result.consumer_risk) - consumer) + abs(
            mpmath.mpf(result.producer_risk) - producer
        )
        self.assertLessEqual(float(error), result.error_estimate)
        # the allowance stays far below the risks it qualifies
        self.assertLess(result.error_estimate, 1e-9 * result.consumer_risk)

    def test_plain_difference_states_the_window(self) -> None:
        """Both risks above 1e-5 and an error of at least a tenth of the process."""
        for um, half in ((0.3, 3.0), (0.5, 3.0), (0.1, 2.0), (0.5, 2.0)):
            with self.subTest(um=um, half=half):
                self._check(um, half)

    def test_block_difference_states_the_window(self) -> None:
        """An error below a tenth of the process takes the block rule."""
        self._check(0.08, 2.0)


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


class UnresolvedTailIntegralTests(unittest.TestCase):
    """A tail integral that is not resolved is refused, not returned."""

    def test_resolved_integral_matches_the_closed_form(self) -> None:
        """``int exp(-x^2) dx`` over ``[-1, 1]`` is ``sqrt(pi) erf(1)``."""
        value, error = scalar_module._log_concave_integral(
            lambda x: -x * x, -1.0, 1.0, 0.1
        )
        self.assertAlmostEqual(value, 1.4936482656248541, delta=1e-12)
        self.assertLess(error, 1e-9 * value)

    def test_unconverged_pieces_raise(self) -> None:
        """Pieces that report no convergence make the whole integral refused."""
        unresolved = SimpleNamespace(
            value=1.0, error_estimate=1e-3, converged=False, nonzero_samples=5
        )
        with mock.patch.object(scalar_module, "integrate", return_value=unresolved):
            with self.assertRaisesRegex(ValueError, "did not converge"):
                scalar_module._log_concave_integral(lambda x: -x * x, -1.0, 1.0, 0.1)


if __name__ == "__main__":
    unittest.main()
