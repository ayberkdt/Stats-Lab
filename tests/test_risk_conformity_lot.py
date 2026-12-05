"""Tests for lot-level conformity risks of several items and the requirement report.

Printed values come from fixtures of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``, ``FX-14-GLOBAL-RISK``
and ``FX-14-SPECIFIC-RISK``) and are compared within half a unit of the last
stored digit. The lot risks of ``k`` items have no stored value: each is
checked against a formula recomputed here by a different route (the existing
pair code at ``k = 2``, products of single-item results, a two-factor
integral of products of bivariate normal rectangles for exchangeable
correlations, the one-dimensional exchangeable integral already in the
library) and by seeded simulation within four standard errors, never used as
an expected value. The requirement report is checked against a literal
expected text and a digest computed here with ``hashlib``.

References:
    [EQ-MEAS-CONF-040], [EQ-MEAS-CONF-041], [EQ-MEAS-CONF-042],
    [REF-JCGM-106-2012].

"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import random
import unittest
from statistics import NormalDist

from uncertis.engineering.reliability import bivariate_normal_cdf
from uncertis.engineering.risk import (
    LotModel,
    PairModel,
    RequirementReport,
    equicorrelated_all_conform_probability,
    global_conformity_risks,
    lot_global_risks,
    normal_box_probability,
    pair_global_risks,
    requirement_report,
)

_STANDARD = NormalDist()


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The decimal as written.

    Returns:
        ``0.5 * 10^-decimals``.

    References:
        [REF-JCGM-106-2012]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def gauss_legendre(order: int) -> tuple[list[float], list[float]]:
    """Return Gauss-Legendre nodes and weights on ``[-1, 1]`` by Newton steps.

    Args:
        order: Number of nodes.

    Returns:
        Nodes and weights, computed here independently of the library.

    References:
        [REF-DAVIS-RABINOWITZ-1984, Section 2.7]. No registry equation is
        evaluated.

    """
    nodes, weights = [], []
    for i in range(order):
        x = math.cos(math.pi * (i + 0.75) / (order + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for n in range(2, order + 1):
                p0, p1 = p1, ((2 * n - 1) * x * p1 - (n - 1) * p0) / n
            dp = order * (x * p1 - p0) / (x * x - 1.0)
            x -= p1 / dp
        nodes.append(x)
        weights.append(2.0 / ((1.0 - x * x) * dp * dp))
    return nodes, weights


def factor_route(
    items: int,
    mu: float,
    s: float,
    rq: float,
    u: float,
    re: float,
    lo: float,
    hi: float,
    alo: float,
    ahi: float,
    order: int = 40,
) -> tuple[float, float, float]:
    """Return ``P(accept)``, ``P(conform)`` and ``P(accept, conform)`` by factors.

    With ``q_i = mu + s (sqrt(rq) Z + sqrt(1 - rq) A_i)`` and
    ``e_i = u (sqrt(re) W + sqrt(1 - re) B_i)`` the items are independent
    given ``(Z, W)`` and each pair ``(q_i, y_i)`` is bivariate normal with
    correlation ``sqrt(A / (A + B))``, ``A = s^2 (1 - rq)``,
    ``B = u^2 (1 - re)``. The three probabilities are two-dimensional
    integrals of products of bivariate rectangle probabilities (derived
    here, independent of the Cholesky separation of variables).

    Args:
        items: Number of exchangeable items.
        mu: Process mean.
        s: Process standard deviation.
        rq: Process correlation in ``[0, 1)``.
        u: Error standard deviation.
        re: Error correlation in ``[0, 1)``.
        lo: Tolerance lower limit.
        hi: Tolerance upper limit.
        alo: Acceptance lower limit.
        ahi: Acceptance upper limit.
        order: Gauss-Legendre nodes per factor on ``[-8, 8]``.

    Returns:
        ``(P(accept), P(conform), P(accept and conform))``.

    References:
        [EQ-MEAS-CONF-041]. Derived here.

    """
    nodes, weights = gauss_legendre(order)
    big_a = s * s * (1.0 - rq)
    big_b = u * u * (1.0 - re)
    rho = math.sqrt(big_a / (big_a + big_b))
    sq, sy = math.sqrt(big_a), math.sqrt(big_a + big_b)

    def rect(
        mq: float, my: float, q_lo: float, q_hi: float, y_lo: float, y_hi: float
    ) -> float:
        """Return a rectangle probability of one ``(q, y)`` pair.

        References:
            [EQ-MEAS-CONF-041]. Derived here.

        """
        a1, b1 = (q_lo - mq) / sq, (q_hi - mq) / sq
        a2, b2 = (y_lo - my) / sy, (y_hi - my) / sy

        def f(x: float, y: float) -> float:
            """Return the bivariate normal distribution function.

            References:
                [EQ-REL-BVN-001].

            """
            if x == -math.inf or y == -math.inf:
                return 0.0
            if x == math.inf:
                return _STANDARD.cdf(y) if y != math.inf else 1.0
            if y == math.inf:
                return _STANDARD.cdf(x)
            return bivariate_normal_cdf(x, y, rho)

        return f(b1, b2) - f(a1, b2) - f(b1, a2) + f(a1, a2)

    inf = math.inf
    total = [0.0, 0.0, 0.0]
    for xi, wi in zip(nodes, weights, strict=True):
        z = 8.0 * xi
        for xj, wj in zip(nodes, weights, strict=True):
            w = 8.0 * xj
            weight = 64.0 * wi * wj * _STANDARD.pdf(z) * _STANDARD.pdf(w)
            mq = mu + s * math.sqrt(rq) * z
            my = mq + u * math.sqrt(re) * w
            acc = rect(mq, my, -inf, inf, alo, ahi)
            conf = rect(mq, my, lo, hi, -inf, inf)
            both = rect(mq, my, lo, hi, alo, ahi)
            total[0] += weight * acc**items
            total[1] += weight * conf**items
            total[2] += weight * both**items
    return total[0], total[1], total[2]


def simulate(
    model: LotModel,
    lower: float,
    upper: float,
    accept_lower: float,
    accept_upper: float,
    runs: int,
    seed: int,
) -> tuple[float, float, float, float]:
    """Return simulated consumer and producer risks of a lot and their MCSE.

    Args:
        model: Lot model.
        lower: Tolerance lower limit for every item.
        upper: Tolerance upper limit for every item.
        accept_lower: Acceptance lower limit.
        accept_upper: Acceptance upper limit.
        runs: Number of simulated lots.
        seed: Seed of the generator.

    Returns:
        ``(consumer, producer, mcse_consumer, mcse_producer)`` from the
        frequencies of ``accept and not all conform`` and
        ``reject and all conform``.

    References:
        [EQ-MEAS-CONF-041]. Simulation only, never an expected value.

    """
    k = model.size
    sq, se = model.covariances()

    def chol(a: list[list[float]]) -> list[list[float]]:
        """Return the Cholesky factor.

        References:
            [EQ-MEAS-CONF-040]. Standard recursion.

        """
        n = len(a)
        out = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1):
                v = a[i][j] - sum(out[i][t] * out[j][t] for t in range(j))
                out[i][j] = math.sqrt(v) if i == j else v / out[j][j]
        return out

    lq, le = chol(sq), chol(se)
    rng = random.Random(seed)
    cons = prod = 0
    for _ in range(runs):
        zq = [rng.gauss(0.0, 1.0) for _ in range(k)]
        ze = [rng.gauss(0.0, 1.0) for _ in range(k)]
        accept = True
        conform = True
        for i in range(k):
            q = model.process_mean[i] + sum(lq[i][j] * zq[j] for j in range(i + 1))
            y = q + sum(le[i][j] * ze[j] for j in range(i + 1))
            accept = accept and accept_lower <= y <= accept_upper
            conform = conform and lower <= q <= upper
        cons += accept and not conform
        prod += (not accept) and conform
    pc, pp = cons / runs, prod / runs
    return (
        pc,
        pp,
        math.sqrt(pc * (1.0 - pc) / runs),
        math.sqrt(pp * (1.0 - pp) / runs),
    )


class PairAndSingleItemTests(unittest.TestCase):
    """The lot code equals the existing results at k = 1 and k = 2."""

    def test_k2_equals_pair_global_risks(self) -> None:
        """At k = 2 every risk equals ``pair_global_risks`` at 1e-10."""
        cases = [
            ((0.0, 0.1), (1.0, 1.2), 0.4, (0.3, 0.4), 0.5),
            ((10.0, 9.5), (1.0, 0.8), -0.3, (0.25, 0.25), 0.9),
            ((1.0, -1.0), (0.7, 1.3), 0.85, (0.1, 0.9), 0.0),
        ]
        for mean, sd, rho_q, u, rho_e in cases:
            pair = PairModel(mean, sd, rho_q, u, rho_e)
            lot = LotModel(
                mean,
                sd,
                ((1.0, rho_q), (rho_q, 1.0)),
                u,
                ((1.0, rho_e), (rho_e, 1.0)),
            )
            lower = (mean[0] - 1.5 * sd[0], mean[1] - 1.1 * sd[1])
            upper = (mean[0] + 1.4 * sd[0], mean[1] + 1.8 * sd[1])
            a_lo = (lower[0] + 0.2, lower[1] + 0.1)
            a_hi = (upper[0] - 0.1, upper[1] - 0.3)
            ref = pair_global_risks(
                pair, lower=lower, upper=upper, accept_lower=a_lo, accept_upper=a_hi
            )
            got = lot_global_risks(
                lot, lower=lower, upper=upper, accept_lower=a_lo, accept_upper=a_hi
            )
            self.assertEqual(got.methods, ("tensor",))
            for a, b in (
                (got.consumer_risk, ref.consumer_risk),
                (got.producer_risk, ref.producer_risk),
                (got.probability_accept, ref.probability_accept),
                (got.probability_all_conforming, ref.probability_both_conforming),
                (got.accept_and_all_conforming, ref.accept_and_both_conforming),
            ):
                self.assertAlmostEqual(a, b, delta=1e-10)
            self.assertLess(got.error_estimate, 1e-9)

    def test_k2_item_order_does_not_matter(self) -> None:
        """Swapping the two items leaves the lot risks unchanged at 1e-12."""
        a = LotModel(
            (0.0, 0.3),
            (1.0, 0.6),
            ((1.0, 0.45), (0.45, 1.0)),
            (0.2, 0.5),
            ((1.0, -0.35), (-0.35, 1.0)),
        )
        b = LotModel(
            (0.3, 0.0),
            (0.6, 1.0),
            ((1.0, 0.45), (0.45, 1.0)),
            (0.5, 0.2),
            ((1.0, -0.35), (-0.35, 1.0)),
        )
        ra = lot_global_risks(
            a,
            lower=(-1.0, -0.5),
            upper=(1.5, 1.1),
            accept_lower=(-0.8, -0.4),
            accept_upper=(1.2, 1.0),
        )
        rb = lot_global_risks(
            b,
            lower=(-0.5, -1.0),
            upper=(1.1, 1.5),
            accept_lower=(-0.4, -0.8),
            accept_upper=(1.0, 1.2),
        )
        self.assertAlmostEqual(ra.consumer_risk, rb.consumer_risk, delta=1e-12)
        self.assertAlmostEqual(ra.producer_risk, rb.producer_risk, delta=1e-12)

    def test_fx_14_global_risk_one_item(self) -> None:
        """FX-14-GLOBAL-RISK for k = 1: printed risks without and with a guard band."""
        lot = LotModel((10.0,), (1.0,), ((1.0,),), (0.25,), ((1.0,),))
        for a_lo, a_hi, cons, prod in (
            (8.0, 12.0, "0.008006084834", "0.01485088421"),
            (8.5, 11.5, "0.0001946147747", "0.1003044463"),
        ):
            got = lot_global_risks(
                lot, lower=8.0, upper=12.0, accept_lower=a_lo, accept_upper=a_hi
            )
            self.assertLessEqual(abs(got.consumer_risk - float(cons)), half_unit(cons))
            self.assertLessEqual(abs(got.producer_risk - float(prod)), half_unit(prod))
            self.assertEqual(got.methods, ("tensor",))

    def test_one_sided_limits_equal_closed_forms(self) -> None:
        """Infinite limits: box probabilities equal bivariate normal closed forms."""
        rho = 0.37
        cov = [[1.0, rho], [rho, 1.0]]
        inf = math.inf
        got = normal_box_probability([0.0, 0.0], cov, [-inf, -inf], [0.4, -0.2])
        self.assertAlmostEqual(
            got.value, bivariate_normal_cdf(0.4, -0.2, rho), delta=1e-12
        )
        got = normal_box_probability([0.0, 0.0], cov, [0.4, -inf], [inf, 0.9])
        want = _STANDARD.cdf(0.9) - bivariate_normal_cdf(0.4, 0.9, rho)
        self.assertAlmostEqual(got.value, want, delta=1e-12)

    def test_guard_band_trades_consumer_for_producer_risk(self) -> None:
        """A guard band lowers the consumer's risk and raises the producer's.

        Three correlated items, tolerance [-1.5, 1.5] against narrower acceptance.
        """
        lot = LotModel.exchangeable(
            3,
            process_mean=0.0,
            process_sd=1.0,
            process_correlation=0.5,
            error_sd=0.4,
            error_correlation=0.3,
        )
        kw = {"max_evaluations": 30_000, "order": 14}
        wide = lot_global_risks(
            lot, lower=-1.5, upper=1.5, accept_lower=-1.5, accept_upper=1.5, **kw
        )
        narrow = lot_global_risks(
            lot, lower=-1.5, upper=1.5, accept_lower=-1.1, accept_upper=1.1, **kw
        )
        self.assertLess(narrow.consumer_risk, wide.consumer_risk)
        self.assertGreater(narrow.producer_risk, wide.producer_risk)


class IndependentItemsTests(unittest.TestCase):
    """With every correlation zero the lot risks factorise."""

    def test_zero_correlations_equal_product_of_single_item_risks(self) -> None:
        """Five different items: lot probabilities are products at 1e-10."""
        mean = (10.0, 9.0, 11.0, 10.5, 9.5)
        sd = (1.0, 0.8, 1.2, 0.9, 1.1)
        u = (0.25, 0.3, 0.2, 0.35, 0.15)
        identity = tuple(
            tuple(1.0 if i == j else 0.0 for j in range(5)) for i in range(5)
        )
        lot = LotModel(mean, sd, identity, u, identity)
        lower = (8.0, 7.5, 8.5, 8.0, 7.0)
        upper = (12.0, 10.5, 13.5, 12.5, 12.0)
        a_lo = tuple(v + 0.4 for v in lower)
        a_hi = tuple(v - 0.3 for v in upper)
        got = lot_global_risks(
            lot, lower=lower, upper=upper, accept_lower=a_lo, accept_upper=a_hi
        )
        self.assertEqual(got.methods, ("tensor",) * 5)
        self.assertEqual(got.blocks, ((0,), (1,), (2,), (3,), (4,)))
        p_acc = p_conf = p_joint = 1.0
        for i in range(5):
            single = global_conformity_risks(
                mean[i],
                sd[i],
                u[i],
                lower=lower[i],
                upper=upper[i],
                accept_lower=a_lo[i],
                accept_upper=a_hi[i],
            )
            p_acc *= single.probability_accept
            p_conf *= single.probability_conforming
            p_joint *= single.probability_accept - single.consumer_risk
        self.assertAlmostEqual(got.probability_accept, p_acc, delta=1e-10)
        self.assertAlmostEqual(got.probability_all_conforming, p_conf, delta=1e-10)
        self.assertAlmostEqual(got.consumer_risk, p_acc - p_joint, delta=1e-10)
        self.assertAlmostEqual(got.producer_risk, p_conf - p_joint, delta=1e-10)

    def test_blocks_follow_the_correlation_graph(self) -> None:
        """Items joined only through a third item share one block."""
        rq = ((1.0, 0.3, 0.0), (0.3, 1.0, 0.2), (0.0, 0.2, 1.0))
        eye = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        lot = LotModel((0.0,) * 3, (1.0,) * 3, rq, (0.3,) * 3, eye)
        got = lot_global_risks(
            lot, lower=-1.5, upper=1.5, max_evaluations=30_000, order=14
        )
        self.assertEqual(got.blocks, ((0, 1, 2),))

    def test_independent_block_and_correlated_pair_multiply(self) -> None:
        """An independent item and a correlated pair multiply.

        The lot risks equal the product of the single-item and pair results, 1e-10.
        """
        rq = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.5), (0.0, 0.5, 1.0))
        re = ((1.0, 0.0, 0.0), (0.0, 1.0, -0.4), (0.0, -0.4, 1.0))
        lot = LotModel((1.0, 0.0, 0.2), (0.9, 1.0, 1.1), rq, (0.3, 0.4, 0.2), re)
        kw = {"lower": -1.4, "upper": 1.6, "accept_lower": -1.1, "accept_upper": 1.3}
        got = lot_global_risks(lot, **kw)
        self.assertEqual(got.blocks, ((0,), (1, 2)))
        single = global_conformity_risks(
            1.0, 0.9, 0.3, lower=-1.4, upper=1.6, accept_lower=-1.1, accept_upper=1.3
        )
        pair = pair_global_risks(
            PairModel((0.0, 0.2), (1.0, 1.1), 0.5, (0.4, 0.2), -0.4),
            lower=-1.4,
            upper=1.6,
            accept_lower=-1.1,
            accept_upper=1.3,
        )
        p_joint = (single.probability_accept - single.consumer_risk) * (
            pair.accept_and_both_conforming
        )
        p_acc = single.probability_accept * pair.probability_accept
        self.assertAlmostEqual(got.consumer_risk, p_acc - p_joint, delta=1e-10)


class BoxProbabilityTests(unittest.TestCase):
    """The rectangle probability against independent routes."""

    def test_independent_coordinates_equal_product_of_masses(self) -> None:
        """A diagonal covariance gives the product of normal masses at 1e-12."""
        sd = [1.0, 2.0, 0.5, 1.5]
        cov = [[sd[i] ** 2 if i == j else 0.0 for j in range(4)] for i in range(4)]
        lo, hi = [-1.0, -2.5, -0.2, 0.0], [1.5, 2.0, 0.9, 3.0]
        mean = [0.1, -0.2, 0.0, 0.5]
        want = 1.0
        for i in range(4):
            want *= _STANDARD.cdf((hi[i] - mean[i]) / sd[i]) - _STANDARD.cdf(
                (lo[i] - mean[i]) / sd[i]
            )
        got = normal_box_probability(mean, cov, lo, hi)
        self.assertAlmostEqual(got.value, want, delta=1e-12)

    def test_exchangeable_box_equals_one_dimensional_integral(self) -> None:
        """Exchangeable boxes equal the library's one-dimensional integral.

        Equicorrelated 3 and 4 dimensional boxes against EQ-MEAS-CONF-022 at 1e-9.
        """
        for k, rho in ((3, 0.45), (4, 0.2)):
            cov = [[1.0 if i == j else rho for j in range(k)] for i in range(k)]
            lo, hi = [-1.2, -0.8, -1.5, -1.0][:k], [1.0, 1.4, 0.9, 1.6][:k]
            got = normal_box_probability(
                [0.0] * k, cov, lo, hi, max_evaluations=2_000_000, order=24
            )
            want = equicorrelated_all_conform_probability(
                [0.0] * k, [1.0] * k, rho, lower=lo, upper=hi
            )
            self.assertEqual(got.method, "tensor")
            self.assertAlmostEqual(got.value, want, delta=1e-9)

    def test_lattice_agrees_with_tensor_within_its_error(self) -> None:
        """The lattice rule agrees with the tensor rule within its error.

        A four-dimensional box, four of the lattice's own standard errors.
        """
        k = 4
        cov = [[1.0 if i == j else 0.35 for j in range(k)] for i in range(k)]
        lo, hi = [-1.2, -0.8, -1.5, -1.0], [1.0, 1.4, 0.9, 1.6]
        tensor = normal_box_probability([0.0] * k, cov, lo, hi, order=30)
        lattice = normal_box_probability([0.0] * k, cov, lo, hi, max_evaluations=1)
        self.assertEqual(tensor.method, "tensor")
        self.assertEqual(lattice.method, "lattice")
        self.assertLessEqual(
            abs(lattice.value - tensor.value), 4.0 * lattice.error_estimate + 1e-12
        )
        self.assertLess(lattice.error_estimate, 1e-3)

    def test_validation(self) -> None:
        """Bad shapes, limits, covariances and rule parameters are refused."""
        eye = [[1.0, 0.0], [0.0, 1.0]]
        with self.assertRaises(ValueError):
            normal_box_probability([0.0], eye, [0.0, 0.0], [1.0, 1.0])
        with self.assertRaises(ValueError):
            normal_box_probability([0.0, 0.0], eye, [0.0, 1.0], [1.0, 1.0])
        with self.assertRaises(ValueError):
            normal_box_probability(
                [0.0, 0.0], [[1.0, 1.0], [1.0, 1.0]], [-1, -1], [1, 1]
            )
        with self.assertRaises(ValueError):
            normal_box_probability([0.0, 0.0], eye, [-1, -1], [1, 1], order=2)
        with self.assertRaises(ValueError):
            normal_box_probability([0.0, 0.0], eye, [-1, -1], [1, 1], lattice_points=5)


class ExchangeableLotTests(unittest.TestCase):
    """Three and five items against a factor integral and a simulation."""

    @classmethod
    def setUpClass(cls) -> None:
        """Compute the lot risks once for k = 3 (tensor) and k = 5 (lattice)."""
        cls.mu, cls.s, cls.rq, cls.u, cls.re = 0.0, 1.0, 0.5, 0.4, 0.3
        cls.limits = {
            "lower": -1.5,
            "upper": 1.5,
            "accept_lower": -1.2,
            "accept_upper": 1.2,
        }
        cls.lots = {
            k: LotModel.exchangeable(
                k,
                process_mean=cls.mu,
                process_sd=cls.s,
                process_correlation=cls.rq,
                error_sd=cls.u,
                error_correlation=cls.re,
            )
            for k in (3, 5)
        }
        cls.risks = {3: lot_global_risks(cls.lots[3], **cls.limits)}
        cls.risks[5] = lot_global_risks(cls.lots[5], **cls.limits)

    def reference(self, k: int) -> tuple[float, float, float]:
        """Return the factor-integral probabilities for ``k`` items.

        References:
            [EQ-MEAS-CONF-041]. Derived here.

        """
        lim = self.limits
        return factor_route(
            k,
            self.mu,
            self.s,
            self.rq,
            self.u,
            self.re,
            lim["lower"],
            lim["upper"],
            lim["accept_lower"],
            lim["accept_upper"],
        )

    def test_k3_tensor_equals_factor_integral(self) -> None:
        """Three items: the tensor rule equals the two-factor integral.

        Agreement within 5e-6 and the reported error estimate below 1e-5.
        """
        got = self.risks[3]
        acc, conf, both = self.reference(3)
        self.assertEqual(got.methods, ("tensor",))
        tol = 5e-6
        self.assertAlmostEqual(got.probability_accept, acc, delta=tol)
        self.assertAlmostEqual(got.probability_all_conforming, conf, delta=tol)
        self.assertAlmostEqual(got.accept_and_all_conforming, both, delta=tol)
        self.assertAlmostEqual(got.consumer_risk, acc - both, delta=tol)
        self.assertAlmostEqual(got.producer_risk, conf - both, delta=tol)
        self.assertLess(got.error_estimate, 1e-5)

    def test_k5_lattice_equals_factor_integral(self) -> None:
        """Five items: the lattice rule equals the two-factor integral.

        Agreement within four times the reported error estimate (about 1e-4).
        """
        got = self.risks[5]
        acc, conf, both = self.reference(5)
        self.assertEqual(got.methods, ("lattice",))
        bound = 4.0 * got.error_estimate
        self.assertLess(got.error_estimate, 5e-4)
        self.assertLessEqual(abs(got.consumer_risk - (acc - both)), bound)
        self.assertLessEqual(abs(got.producer_risk - (conf - both)), bound)
        self.assertLessEqual(abs(got.probability_accept - acc), bound)

    def test_k5_conformity_probability_equals_exchangeable_integral(self) -> None:
        """P(all five true values conform) equals the exchangeable integral.

        The tensor rule on the five-dimensional box against EQ-MEAS-CONF-022 at 1e-8.
        """
        k = 5
        cov = [[1.0 if i == j else self.rq for j in range(k)] for i in range(k)]
        got = normal_box_probability(
            [0.0] * k, cov, [-1.5] * k, [1.5] * k, max_evaluations=200_000, order=16
        )
        want = equicorrelated_all_conform_probability(
            [0.0] * k, [1.0] * k, self.rq, lower=-1.5, upper=1.5
        )
        self.assertEqual(got.method, "tensor")
        self.assertAlmostEqual(got.value, want, delta=1e-8)

    def test_simulation_within_standard_errors(self) -> None:
        """Seeded simulated lots agree within four standard errors.

        Consumer and producer risks for k = 3 and 5, the lattice error added
        in quadrature for k = 5.
        """
        for k, runs in ((3, 80_000), (5, 80_000)):
            got = self.risks[k]
            lim = self.limits
            cons, prod, m_cons, m_prod = simulate(
                self.lots[k],
                lim["lower"],
                lim["upper"],
                lim["accept_lower"],
                lim["accept_upper"],
                runs,
                seed=20261203 + k,
            )
            extra = got.error_estimate if got.methods == ("lattice",) else 0.0
            self.assertLessEqual(
                abs(got.consumer_risk - cons), 4.0 * math.hypot(m_cons, extra)
            )
            self.assertLessEqual(
                abs(got.producer_risk - prod), 4.0 * math.hypot(m_prod, extra)
            )


class LotModelValidationTests(unittest.TestCase):
    """Refusals of ill-formed models and limits."""

    def test_model_validation(self) -> None:
        """Sizes, standard deviations and correlation matrices are checked."""
        eye2 = ((1.0, 0.0), (0.0, 1.0))
        with self.assertRaises(ValueError):
            LotModel((0.0, 0.0), (1.0,), eye2, (0.1, 0.1), eye2)
        with self.assertRaises(ValueError):
            LotModel((0.0, 0.0), (1.0, 0.0), eye2, (0.1, 0.1), eye2)
        with self.assertRaises(ValueError):
            LotModel((0.0, 0.0), (1.0, 1.0), ((1.0, 0.5), (0.4, 1.0)), (1, 1), eye2)
        with self.assertRaises(ValueError):
            LotModel((0.0, 0.0), (1.0, 1.0), ((2.0, 0.0), (0.0, 1.0)), (1, 1), eye2)
        with self.assertRaises(ValueError):
            LotModel((0.0, 0.0), (1.0, 1.0), ((1.0, 1.0), (1.0, 1.0)), (1, 1), eye2)
        with self.assertRaises(ValueError):
            LotModel.exchangeable(
                3,
                process_mean=0.0,
                process_sd=1.0,
                process_correlation=-0.6,
                error_sd=1.0,
                error_correlation=0.0,
            )

    def test_limit_validation(self) -> None:
        """Missing, reversed or mis-sized limits are refused."""
        lot = LotModel.exchangeable(
            2,
            process_mean=0.0,
            process_sd=1.0,
            process_correlation=0.2,
            error_sd=0.3,
            error_correlation=0.1,
        )
        with self.assertRaises(ValueError):
            lot_global_risks(lot)
        with self.assertRaises(ValueError):
            lot_global_risks(lot, lower=1.0, upper=-1.0)
        with self.assertRaises(ValueError):
            lot_global_risks(lot, lower=(-1.0, -1.0, -1.0), upper=1.0)
        with self.assertRaises(ValueError):
            lot_global_risks(
                lot, lower=-1.0, upper=1.0, accept_lower=0.5, accept_upper=0.4
            )


EXPECTED_TEXT = (
    "uncertis requirement report v1\n"
    "identifier: resistor-17\n"
    "quantity: resistance\n"
    "unit: ohm\n"
    "lower: 8.0\n"
    "upper: 12.0\n"
    "rule: accept when the reading lies in the guard-banded tolerance\n"
    "guard_band: 0.5\n"
    "accept_lower: 8.5\n"
    "accept_upper: 11.5\n"
    "measured_value: 11.0\n"
    "standard_uncertainty: 0.25\n"
    "decision: accept\n"
    "conformance_probability: {pc}\n"
    "specific_consumer_risk: {sc}\n"
    "specific_producer_risk: {pc}\n"
    "global_consumer_risk: {gc}\n"
    "global_producer_risk: {gp}\n"
    "lot_items: none\n"
    "lot_consumer_risk: none\n"
    "lot_producer_risk: none\n"
    "method: risk.conformity.conformance_probability\n"
    "method: risk.conformity.global_conformity_risks\n"
)


class RequirementReportTests(unittest.TestCase):
    """The report: numbers, stable text, hash, determinism and sensitivity."""

    def build(self, **changes: object) -> RequirementReport:
        """Return the reference report, optionally with keyword changes.

        References:
            [EQ-MEAS-CONF-042]. No mathematical equation is evaluated.

        """
        args: dict[str, object] = {
            "measured_value": 11.0,
            "standard_uncertainty": 0.25,
            "lower": 8.0,
            "upper": 12.0,
            "guard_band": 0.5,
            "process": (10.0, 1.0),
        }
        args.update(changes)
        return requirement_report("resistor-17", "resistance", "ohm", **args)  # type: ignore[arg-type]

    def test_fx_14_global_risk_values_in_report(self) -> None:
        """FX-14-GLOBAL-RISK: the report carries the printed global risks.

        Guard-banded rule within half a unit of the stored digit; the
        conformance probability is recomputed here.
        """
        rep = self.build()
        self.assertLessEqual(
            abs(rep.global_consumer_risk - 0.0001946147747),
            half_unit("0.0001946147747"),
        )
        self.assertLessEqual(
            abs(rep.global_producer_risk - 0.1003044463), half_unit("0.1003044463")
        )
        want = _STANDARD.cdf((12.0 - 11.0) / 0.25) - _STANDARD.cdf((8.0 - 11.0) / 0.25)
        self.assertAlmostEqual(rep.conformance_probability, want, delta=1e-15)
        self.assertEqual(rep.decision, "accept")

    def test_fx_14_specific_risk_in_report(self) -> None:
        """FX-14-SPECIFIC-RISK: the specific consumer's risk is the printed value.

        A reading of 505 with u = 5 and a lower limit 500.
        """
        rep = requirement_report(
            "item",
            "length",
            "mm",
            measured_value=505.0,
            standard_uncertainty=5.0,
            lower=500.0,
        )
        self.assertLessEqual(
            abs(rep.specific_consumer_risk - 0.1586552539), half_unit("0.1586552539")
        )
        self.assertEqual(rep.global_consumer_risk, None)
        self.assertEqual(rep.upper, None)

    def test_rendering_is_the_expected_text_and_hash(self) -> None:
        """The text equals a literal template and the digest is the SHA-256 of it.

        The digest is recomputed with hashlib over the UTF-8 bytes of the literal text.
        """
        rep = self.build()
        text = EXPECTED_TEXT.format(
            pc=repr(rep.conformance_probability),
            sc=repr(rep.specific_consumer_risk),
            gc=repr(rep.global_consumer_risk),
            gp=repr(rep.global_producer_risk),
        )
        self.assertEqual(rep.render(), text)
        self.assertEqual(rep.digest(), hashlib.sha256(text.encode("utf-8")).hexdigest())
        self.assertNotIn("\r", rep.render())
        self.assertEqual(len(rep.digest()), 64)

    def test_deterministic(self) -> None:
        """Equal inputs give equal text and digest.

        Negative zero is written as zero.
        """
        self.assertEqual(self.build().render(), self.build().render())
        self.assertEqual(self.build().digest(), self.build().digest())
        zero = dataclasses.replace(self.build(), guard_band=-0.0)
        self.assertIn("guard_band: 0.0\n", zero.render())

    def test_every_field_changes_the_digest(self) -> None:
        """Changing any one field changes the text and the digest."""
        base = self.build()
        changes: dict[str, object] = {
            "identifier": "resistor-18",
            "quantity": "conductance",
            "unit": "siemens",
            "lower": 7.9,
            "upper": 12.1,
            "rule": "another rule",
            "guard_band": 0.4,
            "accept_lower": 8.4,
            "accept_upper": 11.6,
            "measured_value": 11.1,
            "standard_uncertainty": 0.26,
            "decision": "reject",
            "conformance_probability": 0.5,
            "specific_consumer_risk": 0.5,
            "specific_producer_risk": 0.4,
            "global_consumer_risk": 0.01,
            "global_producer_risk": 0.2,
            "lot_items": 3,
            "lot_consumer_risk": 0.02,
            "lot_producer_risk": 0.3,
            "methods": ("risk.conformity.conformance_probability", "other method"),
        }
        self.assertEqual(set(changes), {f.name for f in dataclasses.fields(base)})
        seen = {base.digest()}
        for name, value in changes.items():
            other = dataclasses.replace(base, **{name: value})
            self.assertNotEqual(other.render(), base.render(), name)
            self.assertNotEqual(other.digest(), base.digest(), name)
            seen.add(other.digest())
        self.assertEqual(len(seen), len(changes) + 1)
        # an absent value differs from a present one
        absent = dataclasses.replace(base, lower=None)
        self.assertNotEqual(absent.digest(), base.digest())

    def test_lot_risks_are_recorded(self) -> None:
        """A lot result adds its risks, item count and block rules to the report."""
        lot = LotModel.exchangeable(
            2,
            process_mean=10.0,
            process_sd=1.0,
            process_correlation=0.4,
            error_sd=0.25,
            error_correlation=0.5,
        )
        risks = lot_global_risks(
            lot, lower=8.0, upper=12.0, accept_lower=8.5, accept_upper=11.5
        )
        rep = self.build(lot=risks)
        self.assertEqual(rep.lot_items, 2)
        self.assertEqual(rep.lot_consumer_risk, risks.consumer_risk)
        self.assertEqual(rep.lot_producer_risk, risks.producer_risk)
        self.assertIn("method: lot block rule: tensor\n", rep.render())
        self.assertNotEqual(rep.digest(), self.build().digest())

    def test_decision_follows_the_guard_band(self) -> None:
        """A reading inside the tolerance but inside the guard band is rejected."""
        self.assertEqual(self.build(measured_value=11.7).decision, "reject")
        self.assertEqual(
            self.build(measured_value=11.7, guard_band=0.0).decision, "accept"
        )

    def test_validation(self) -> None:
        """Ill-formed reports are refused.

        Line breaks, empty names, reversed limits and bad probabilities.
        """
        with self.assertRaises(ValueError):
            requirement_report(
                "a\nb",
                "q",
                "u",
                measured_value=1.0,
                standard_uncertainty=1.0,
                lower=0.0,
            )
        with self.assertRaises(ValueError):
            self.build(guard_band=2.5)
        with self.assertRaises(ValueError):
            self.build(standard_uncertainty=0.0)
        with self.assertRaises(ValueError):
            self.build(lower=None, upper=None)
        base = self.build()
        for name, value in (
            ("decision", "maybe"),
            ("conformance_probability", 1.5),
            ("lot_items", 0),
            ("methods", ()),
            ("accept_lower", 12.0),
        ):
            with self.assertRaises(ValueError, msg=name):
                dataclasses.replace(base, **{name: value})


if __name__ == "__main__":
    unittest.main()
