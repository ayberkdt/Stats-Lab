"""Tests for lot risks and the guard band of ellipsoidal regions.

No roadmap fixture covers this module, so no test name carries an ``FX-``
identifier; every expected number is recomputed here by another route and
none is a stored value. The routes are: a noncentral chi-square law summed
here as a Poisson mixture of chi-square laws (the lot probabilities of
circles and spheres with isotropic laws), the powers of single-item results
of ``uncertis.engineering.risk.ellipsoid_global_risks`` (the independence products), a
seeded simulation of whole lots written in this file (never used as an
expected value, only as a check within four standard errors), inscribed and
circumscribed boxes evaluated by ``uncertis.engineering.risk.lot_global_risks`` (bounds
from both sides), and the risks recomputed at the scale returned by the
guard band. Correlation across items is not supported by the module and not
tested.

References:
    [EQ-MEAS-CONF-110], [EQ-MEAS-CONF-111], [EQ-MEAS-CONF-070],
    [REF-JCGM-106-2012].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.engineering.risk import (
    Ellipsoid,
    EllipsoidLotRisks,
    LotEllipsoidItem,
    LotModel,
    ellipsoid_global_risks,
    ellipsoid_lot_guard_band,
    ellipsoid_lot_risks,
    lot_global_risks,
    scale_ellipsoid,
)

Matrix = list[list[float]]


def gamma_p(a: float, x: float) -> float:
    """Return the regularized lower incomplete gamma function by its series.

    Args:
        a: Shape, positive.
        x: Argument, non-negative.

    Returns:
        ``P(a, x) = x^a e^-x / Gamma(a + 1) sum_n x^n / ((a + 1) ... (a + n))``.

    References:
        [EQ-MEAS-CONF-110]. Classical series, written here as an independent
        route and not read from a source.

    """
    if x <= 0.0:
        return 0.0
    term = 1.0
    total = 1.0
    n = 0
    while term > 1e-18 * total:
        n += 1
        term *= x / (a + n)
        total += term
    return math.exp(a * math.log(x) - x - math.lgamma(a + 1.0)) * total


def noncentral_chi_square_cdf(x: float, dof: int, noncentrality: float) -> float:
    """Return the noncentral chi-square distribution function.

    Args:
        x: Argument.
        dof: Degrees of freedom.
        noncentrality: Noncentrality ``lambda``.

    Returns:
        ``sum_j Poisson(j; lambda / 2) P(chi2_(dof + 2 j) <= x)``, summed
        until the Poisson weights are below 1e-18 beyond the mode.

    References:
        [EQ-MEAS-CONF-110]. Classical Poisson mixture, written here as an
        independent route and not read from a source.

    """
    half = 0.5 * noncentrality
    total = 0.0
    j = 0
    while True:
        log_w = -half + j * math.log(half) - math.lgamma(j + 1.0) if half > 0 else 0.0
        weight = math.exp(log_w) if half > 0 else (1.0 if j == 0 else 0.0)
        total += weight * gamma_p(0.5 * dof + j, 0.5 * x)
        j += 1
        if j > half and weight < 1e-18:
            return total


def sym(rows: list[list[float]]) -> tuple[tuple[float, ...], ...]:
    """Return a matrix as a tuple of tuples.

    Args:
        rows: Nested lists.

    Returns:
        The same entries.

    References:
        [EQ-MEAS-CONF-110]. No mathematical equation is evaluated.

    """
    return tuple(tuple(r) for r in rows)


def chol(a: Matrix) -> Matrix:
    """Return the lower Cholesky factor of a positive definite matrix.

    Args:
        a: Symmetric positive definite matrix.

    Returns:
        The lower factor.

    References:
        [EQ-MEAS-CONF-110]. No mathematical equation of the registry is
        evaluated.

    """
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - math.fsum(low[i][t] * low[j][t] for t in range(j))
            low[i][j] = math.sqrt(s) if i == j else s / low[j][j]
    return low


def inside(point: list[float], region: Ellipsoid) -> bool:
    """Return whether a point lies in an ellipsoid, by an explicit quadratic form.

    Args:
        point: The point.
        region: The ellipsoid.

    Returns:
        ``(p - c)' M (p - c) <= level``.

    References:
        [EQ-MEAS-CONF-070]. No mathematical equation of the registry is
        evaluated beyond the quadratic form.

    """
    d = [p - c for p, c in zip(point, region.center, strict=True)]
    k = len(d)
    form = math.fsum(
        d[i] * region.matrix[i][j] * d[j] for i in range(k) for j in range(k)
    )
    return form <= region.level


def simulate_lots(
    groups: list[LotEllipsoidItem], lots: int, seed: int
) -> dict[str, tuple[float, float]]:
    """Simulate whole lots and return risk estimates with standard errors.

    Args:
        groups: Groups of independent items.
        lots: Number of simulated lots.
        seed: Seed of the generator.

    Returns:
        ``(estimate, standard error)`` of ``accept``, ``conform``, ``joint``,
        ``consumer`` and ``producer``.

    References:
        [EQ-MEAS-CONF-110]. Direct simulation of the model, used only as an
        independent check.

    """
    rng = random.Random(seed)
    factors = [
        (
            chol([list(r) for r in g.prior_covariance]),
            chol([list(r) for r in g.error_covariance]),
        )
        for g in groups
    ]
    counts = {key: 0 for key in ("accept", "conform", "joint", "consumer", "producer")}
    for _ in range(lots):
        all_accept = all_conform = True
        for group, (lq, le) in zip(groups, factors, strict=True):
            k = len(group.prior_mean)
            for _ in range(group.count):
                zq = [rng.gauss(0.0, 1.0) for _ in range(k)]
                ze = [rng.gauss(0.0, 1.0) for _ in range(k)]
                q = [
                    group.prior_mean[i] + sum(lq[i][j] * zq[j] for j in range(i + 1))
                    for i in range(k)
                ]
                y = [
                    q[i] + sum(le[i][j] * ze[j] for j in range(i + 1)) for i in range(k)
                ]
                all_accept = all_accept and inside(y, group.acceptance)
                all_conform = all_conform and inside(q, group.tolerance)
        counts["accept"] += all_accept
        counts["conform"] += all_conform
        counts["joint"] += all_accept and all_conform
        counts["consumer"] += all_accept and not all_conform
        counts["producer"] += all_conform and not all_accept
    out = {}
    for key, c in counts.items():
        p = c / lots
        out[key] = (p, math.sqrt(max(p * (1.0 - p), 1e-12) / lots))
    return out


def configuration_a() -> list[LotEllipsoidItem]:
    """Return three plane items with correlated process and reading error.

    Returns:
        One group of three items with a tilted ellipse as tolerance region, a
        shifted ellipse of the same shape as acceptance region and correlated
        reading errors.

    References:
        [EQ-MEAS-CONF-110]. No mathematical equation is evaluated.

    """
    shape = sym([[2.0, 0.8], [0.8, 1.0]])
    return [
        LotEllipsoidItem(
            Ellipsoid((0.0, 0.0), shape, 1.5),
            Ellipsoid((0.1, 0.0), shape, 1.2),
            (0.2, -0.1),
            sym([[0.20, 0.06], [0.06, 0.15]]),
            sym([[0.05, 0.03], [0.03, 0.06]]),
            3,
        )
    ]


def configuration_b() -> list[LotEllipsoidItem]:
    """Return two items in three components with correlated reading errors.

    Returns:
        One group of two items with ellipsoidal regions.

    References:
        [EQ-MEAS-CONF-110]. No mathematical equation is evaluated.

    """
    shape = sym([[1.5, 0.3, 0.0], [0.3, 1.0, 0.2], [0.0, 0.2, 0.8]])
    return [
        LotEllipsoidItem(
            Ellipsoid((0.0, 0.0, 0.0), shape, 1.6),
            Ellipsoid((0.05, 0.0, 0.0), shape, 1.3),
            (0.2, 0.1, -0.1),
            sym([[0.2, 0.05, 0.02], [0.05, 0.15, 0.04], [0.02, 0.04, 0.1]]),
            sym([[0.04, 0.02, 0.01], [0.02, 0.05, 0.015], [0.01, 0.015, 0.03]]),
            2,
        )
    ]


def configuration_c() -> list[LotEllipsoidItem]:
    """Return a lot of unlike items: two plane items and one in three components.

    Returns:
        Two groups with different dimensions, balls as regions.

    References:
        [EQ-MEAS-CONF-110]. No mathematical equation is evaluated.

    """
    return [
        LotEllipsoidItem(
            Ellipsoid.ball((0.0, 0.0), 1.0),
            Ellipsoid.ball((0.0, 0.0), 0.9),
            (0.1, 0.1),
            sym([[0.1, 0.0], [0.0, 0.2]]),
            sym([[0.03, 0.01], [0.01, 0.03]]),
            2,
        ),
        LotEllipsoidItem(
            Ellipsoid.ball((0.0, 0.0, 0.0), 1.2),
            Ellipsoid.ball((0.0, 0.0, 0.0), 1.1),
            (0.1, 0.0, 0.1),
            sym([[0.2, 0.05, 0.0], [0.05, 0.2, 0.0], [0.0, 0.0, 0.1]]),
            sym([[0.03, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 0.05]]),
            1,
        ),
    ]


def single_risks(group: LotEllipsoidItem, radial: int, angular: int):  # type: ignore[no-untyped-def]
    """Return the single-item risks of a group by the existing routine.

    Args:
        group: The group.
        radial: Radial order.
        angular: Angular order.

    Returns:
        The result of ``ellipsoid_global_risks`` for one item.

    References:
        [EQ-MEAS-CONF-070]. No mathematical equation of the registry is
        evaluated beyond the routine it calls.

    """
    return ellipsoid_global_risks(
        group.tolerance,
        group.acceptance,
        group.prior_mean,
        group.prior_covariance,
        group.error_covariance,
        radial_order=radial,
        angular_order=angular,
    )


class TestLotProbabilitiesOfBalls(unittest.TestCase):
    """The lot probabilities of balls and isotropic laws equal chi-square laws."""

    def check_ball_lot(self, k: int, count: int, orders: tuple[int, int]) -> None:
        """Compare the lot probabilities with powers of noncentral chi-square laws.

        Args:
            k: Number of components.
            count: Number of items.
            orders: Radial and angular order of the cubature.

        References:
            [EQ-MEAS-CONF-060], [EQ-MEAS-CONF-110].

        """
        mu = tuple(0.3 * (i + 1) for i in range(k))
        center_t = tuple(0.1 * i for i in range(k))
        center_a = tuple(-0.2 + 0.05 * i for i in range(k))
        sq, se = 0.25, 0.04
        r_t, r_a = 1.1, 0.9

        def iso(v: float) -> tuple[tuple[float, ...], ...]:
            """Return ``v`` times the identity.

            References:
                [EQ-MEAS-CONF-110]. No mathematical equation is evaluated.

            """
            return tuple(
                tuple(v if i == j else 0.0 for j in range(k)) for i in range(k)
            )

        group = LotEllipsoidItem(
            Ellipsoid.ball(center_t, r_t),
            Ellipsoid.ball(center_a, r_a),
            mu,
            iso(sq),
            iso(se),
            count,
        )
        lot = ellipsoid_lot_risks(
            [group], radial_order=orders[0], angular_order=orders[1]
        )
        lam_c = sum((m - c) ** 2 for m, c in zip(mu, center_t, strict=True)) / sq
        lam_a = sum((m - c) ** 2 for m, c in zip(mu, center_a, strict=True)) / (sq + se)
        p_conf = noncentral_chi_square_cdf(r_t**2 / sq, k, lam_c)
        p_acc = noncentral_chi_square_cdf(r_a**2 / (sq + se), k, lam_a)
        self.assertAlmostEqual(
            lot.probability_all_conforming / p_conf**count, 1.0, delta=1e-10
        )
        self.assertAlmostEqual(lot.probability_accept / p_acc**count, 1.0, delta=1e-10)
        self.assertGreater(lam_c, 1.0)

    def test_circle_lot_equals_noncentral_chi_square_power(self) -> None:
        """Three items in the plane: ``P(accept)`` and ``P(conform)`` are powers."""
        self.check_ball_lot(2, 3, (16, 10))

    def test_sphere_lot_equals_noncentral_chi_square_power(self) -> None:
        """Two items in three components: the same, for spheres."""
        self.check_ball_lot(3, 2, (10, 6))


class TestIndependenceProducts(unittest.TestCase):
    """The lot is the product of single-item results (independent items)."""

    def test_one_item_equals_the_single_item_routine(self) -> None:
        """A lot of one item reproduces ``ellipsoid_global_risks`` exactly."""
        group = configuration_a()[0]
        one = LotEllipsoidItem(
            group.tolerance,
            group.acceptance,
            group.prior_mean,
            group.prior_covariance,
            group.error_covariance,
        )
        lot = ellipsoid_lot_risks([one], radial_order=10, angular_order=6)
        ref = single_risks(one, 10, 6)
        self.assertEqual(lot.consumer_risk, ref.consumer_risk)
        self.assertEqual(lot.producer_risk, ref.producer_risk)
        self.assertEqual(lot.probability_accept, ref.probability_accept)
        self.assertEqual(lot.items, 1)

    def test_powers_products_and_risks(self) -> None:
        """Three plane items: risks equal ``pa^3 - pj^3`` and ``pc^3 - pj^3``."""
        group = configuration_a()[0]
        lot = ellipsoid_lot_risks([group], radial_order=10, angular_order=6)
        ref = single_risks(group, 10, 6)
        n = group.count
        pa, pc, pj = (
            ref.probability_accept,
            ref.probability_conform,
            ref.accept_and_conform,
        )
        self.assertAlmostEqual(lot.consumer_risk / (pa**n - pj**n), 1.0, delta=1e-12)
        self.assertAlmostEqual(lot.producer_risk / (pc**n - pj**n), 1.0, delta=1e-12)
        self.assertAlmostEqual(
            lot.conditional_consumer_risk / ((pa**n - pj**n) / pa**n), 1.0, delta=1e-12
        )
        self.assertEqual(lot.items, 3)
        self.assertTrue(lot.converged)
        self.assertTrue(math.isnan(lot.cubature_error))

    def test_count_equals_repeated_items_and_order_is_irrelevant(self) -> None:
        """A count of 2 equals two groups of one, in any order of the groups."""
        c1, c2 = configuration_c()
        twice = ellipsoid_lot_risks([c1], radial_order=10, angular_order=6)
        halves = LotEllipsoidItem(
            c1.tolerance,
            c1.acceptance,
            c1.prior_mean,
            c1.prior_covariance,
            c1.error_covariance,
            1,
        )
        split = ellipsoid_lot_risks([halves, halves], radial_order=10, angular_order=6)
        self.assertAlmostEqual(twice.consumer_risk, split.consumer_risk, delta=1e-15)
        self.assertAlmostEqual(twice.producer_risk, split.producer_risk, delta=1e-15)
        forward = ellipsoid_lot_risks([c1, c2], radial_order=10, angular_order=6)
        backward = ellipsoid_lot_risks([c2, c1], radial_order=10, angular_order=6)
        self.assertAlmostEqual(
            forward.consumer_risk, backward.consumer_risk, delta=1e-15
        )
        self.assertAlmostEqual(
            forward.producer_risk, backward.producer_risk, delta=1e-15
        )
        self.assertEqual(forward.items, 3)

    def test_error_indicator_is_not_zero_at_low_orders(self) -> None:
        """Orders 3 give a non-zero indicator; order 2 is refused."""
        group = configuration_a()[0]
        coarse = ellipsoid_lot_risks(
            [group], radial_order=3, angular_order=3, estimate_error=True
        )
        fine = ellipsoid_lot_risks([group], radial_order=24, angular_order=14)
        true_error = abs(coarse.consumer_risk - fine.consumer_risk)
        self.assertGreater(coarse.cubature_error, 0.0)
        self.assertGreater(true_error, 1e-3)
        self.assertGreater(coarse.cubature_error, 0.05 * true_error)
        for orders in ((2, 2), (2, 5), (5, 2)):
            with self.assertRaises(ValueError):
                ellipsoid_lot_risks(
                    [group],
                    radial_order=orders[0],
                    angular_order=orders[1],
                    estimate_error=True,
                )

    def test_series_bound_and_cubature_error_indicator(self) -> None:
        """The series bound is ``sum n b``, and the cubature estimate is small."""
        group = configuration_a()[0]
        lot = ellipsoid_lot_risks([group], estimate_error=True)
        ref = single_risks(group, 16, 10)
        self.assertAlmostEqual(
            lot.series_error_bound / (group.count * ref.series_error_bound),
            1.0,
            delta=1e-12,
        )
        self.assertGreaterEqual(lot.cubature_error, 0.0)
        self.assertLess(lot.cubature_error, 1e-4)
        finer = ellipsoid_lot_risks([group], radial_order=20, angular_order=12)
        self.assertLess(abs(finer.consumer_risk - lot.consumer_risk), 1e-6)
        self.assertLess(abs(finer.producer_risk - lot.producer_risk), 1e-6)


class TestSimulatedLots(unittest.TestCase):
    """Seeded simulation of whole lots, within four standard errors."""

    def check(
        self, groups: list[LotEllipsoidItem], orders: tuple[int, int], seed: int
    ) -> None:
        """Compare the five probabilities with a simulation of 4000 lots.

        Args:
            groups: The lot.
            orders: Radial and angular order.
            seed: Seed of the simulation.

        References:
            [EQ-MEAS-CONF-110].

        """
        lot = ellipsoid_lot_risks(
            groups, radial_order=orders[0], angular_order=orders[1]
        )
        sim = simulate_lots(groups, 4000, seed)
        computed = {
            "accept": lot.probability_accept,
            "conform": lot.probability_all_conforming,
            "joint": lot.accept_and_all_conforming,
            "consumer": lot.consumer_risk,
            "producer": lot.producer_risk,
        }
        for key, value in computed.items():
            estimate, se = sim[key]
            self.assertLess(
                abs(value - estimate), 4.0 * se, msg=f"{key}: {value} vs {estimate}"
            )

    def test_correlated_errors_in_the_plane(self) -> None:
        """Configuration A: three plane items, correlated errors and values."""
        self.check(configuration_a(), (16, 10), 20261203)

    def test_three_components_with_correlated_errors(self) -> None:
        """Configuration B: two items in three components, correlated errors."""
        self.check(configuration_b(), (10, 6), 20261204)

    def test_unlike_items(self) -> None:
        """Configuration C: two plane items and one item in three components."""
        self.check(configuration_c(), (10, 6), 20261205)


class TestShrinkingAcceptance(unittest.TestCase):
    """Shrinking the acceptance ellipse lowers consumer's, raises producer's."""

    def test_monotone_sequence_of_scales(self) -> None:
        """Along ``g = 1.5 ... 0.6`` the consumer's risk falls, the producer's rises."""
        group = configuration_a()[0]
        scales = [1.5, 1.25, 1.0, 0.8, 0.6]
        consumer = []
        producer = []
        for g in scales:
            scaled = LotEllipsoidItem(
                group.tolerance,
                scale_ellipsoid(group.acceptance, g),
                group.prior_mean,
                group.prior_covariance,
                group.error_covariance,
                group.count,
            )
            lot = ellipsoid_lot_risks([scaled], radial_order=8, angular_order=5)
            consumer.append(lot.consumer_risk)
            producer.append(lot.producer_risk)
        for a, b in zip(consumer, consumer[1:], strict=False):
            self.assertGreater(a, b)
        for a, b in zip(producer, producer[1:], strict=False):
            self.assertLess(a, b)


class TestBoxBounds(unittest.TestCase):
    """Inscribed and circumscribed boxes bound a lot of balls with diagonal laws."""

    def check_bounds(self, k: int, count: int) -> None:
        """Bound the three lot probabilities and both risks from both sides.

        Args:
            k: Number of components.
            count: Number of items.

        References:
            [EQ-MEAS-CONF-110], [REF-JCGM-106-2012].

        """
        mu = tuple(0.2 * (i + 1) - 0.3 for i in range(k))
        sq = tuple(0.12 + 0.05 * i for i in range(k))
        se = tuple(0.02 + 0.01 * i for i in range(k))
        center_t = tuple(0.05 * i for i in range(k))
        center_a = tuple(-0.1 + 0.03 * i for i in range(k))
        r_t, r_a = 1.0, 0.85

        def diag(values: tuple[float, ...]) -> tuple[tuple[float, ...], ...]:
            """Return a diagonal matrix.

            References:
                [EQ-MEAS-CONF-110]. No mathematical equation is evaluated.

            """
            return tuple(
                tuple(values[i] if i == j else 0.0 for j in range(k)) for i in range(k)
            )

        group = LotEllipsoidItem(
            Ellipsoid.ball(center_t, r_t),
            Ellipsoid.ball(center_a, r_a),
            mu,
            diag(sq),
            diag(se),
            count,
        )
        lot = ellipsoid_lot_risks([group], radial_order=10, angular_order=6)
        total = count * k
        model = LotModel(
            tuple(mu[c % k] for c in range(total)),
            tuple(math.sqrt(sq[c % k]) for c in range(total)),
            tuple(
                tuple(1.0 if i == j else 0.0 for j in range(total))
                for i in range(total)
            ),
            tuple(math.sqrt(se[c % k]) for c in range(total)),
            tuple(
                tuple(1.0 if i == j else 0.0 for j in range(total))
                for i in range(total)
            ),
        )

        def box(half_t: float, half_a: float):  # type: ignore[no-untyped-def]
            """Return the box lot risks for two half-widths.

            References:
                [EQ-MEAS-CONF-041].

            """
            return lot_global_risks(
                model,
                lower=[center_t[c % k] - half_t for c in range(total)],
                upper=[center_t[c % k] + half_t for c in range(total)],
                accept_lower=[center_a[c % k] - half_a for c in range(total)],
                accept_upper=[center_a[c % k] + half_a for c in range(total)],
            )

        inner = box(r_t / math.sqrt(k), r_a / math.sqrt(k))
        outer = box(r_t, r_a)
        slack = 1e-9
        pairs = (
            (
                inner.probability_accept,
                lot.probability_accept,
                outer.probability_accept,
            ),
            (
                inner.probability_all_conforming,
                lot.probability_all_conforming,
                outer.probability_all_conforming,
            ),
            (
                inner.accept_and_all_conforming,
                lot.accept_and_all_conforming,
                outer.accept_and_all_conforming,
            ),
        )
        for low, mid, high in pairs:
            self.assertLessEqual(low - slack, mid)
            self.assertLessEqual(mid, high + slack)
            self.assertLess(low, high)
        self.assertLessEqual(
            inner.probability_accept - outer.accept_and_all_conforming - slack,
            lot.consumer_risk,
        )
        self.assertLessEqual(
            lot.consumer_risk,
            outer.probability_accept - inner.accept_and_all_conforming + slack,
        )
        self.assertLessEqual(
            inner.probability_all_conforming - outer.accept_and_all_conforming - slack,
            lot.producer_risk,
        )
        self.assertLessEqual(
            lot.producer_risk,
            outer.probability_all_conforming - inner.accept_and_all_conforming + slack,
        )

    def test_circles_between_squares(self) -> None:
        """Two plane items: circles lie between inscribed and circumscribed squares."""
        self.check_bounds(2, 2)

    def test_spheres_between_cubes(self) -> None:
        """Two items in three components: spheres lie between cubes."""
        self.check_bounds(3, 2)


class TestUnits(unittest.TestCase):
    """The risks do not depend on the unit of length."""

    def test_rescaled_lot_has_the_same_risks(self) -> None:
        """Lengths times 1000 (matrices over 10^6, covariances times 10^6)."""
        group = configuration_a()[0]
        a = 1000.0

        def scaled_matrix(
            m: tuple[tuple[float, ...], ...], f: float
        ) -> tuple[tuple[float, ...], ...]:
            """Return a matrix times a factor.

            References:
                [EQ-MEAS-CONF-110]. No mathematical equation is evaluated.

            """
            return tuple(tuple(v * f for v in r) for r in m)

        def region(e: Ellipsoid) -> Ellipsoid:
            """Return the ellipsoid in the new unit.

            References:
                [EQ-MEAS-CONF-110]. No mathematical equation is evaluated.

            """
            return Ellipsoid(
                tuple(v * a for v in e.center),
                scaled_matrix(e.matrix, 1.0 / a**2),
                e.level,
            )

        big = LotEllipsoidItem(
            region(group.tolerance),
            region(group.acceptance),
            tuple(v * a for v in group.prior_mean),
            scaled_matrix(group.prior_covariance, a**2),
            scaled_matrix(group.error_covariance, a**2),
            group.count,
        )
        small = ellipsoid_lot_risks([group], radial_order=12, angular_order=8)
        large = ellipsoid_lot_risks([big], radial_order=12, angular_order=8)
        self.assertAlmostEqual(
            large.consumer_risk / small.consumer_risk, 1.0, delta=1e-9
        )
        self.assertAlmostEqual(
            large.producer_risk / small.producer_risk, 1.0, delta=1e-9
        )


def ball_groups() -> list[LotEllipsoidItem]:
    """Return two groups of plane balls with different laws, for the guard band.

    Returns:
        The first group of configuration C with two items and a second group
        with one item, centred elsewhere.

    References:
        [EQ-MEAS-CONF-110]. No mathematical equation is evaluated.

    """
    c1 = configuration_c()[0]
    first = LotEllipsoidItem(
        c1.tolerance,
        c1.acceptance,
        c1.prior_mean,
        c1.prior_covariance,
        c1.error_covariance,
        2,
    )
    second = LotEllipsoidItem(
        Ellipsoid.ball((0.2, 0.0), 1.1),
        Ellipsoid.ball((0.2, 0.0), 1.0),
        (0.1, -0.1),
        sym([[0.15, 0.02], [0.02, 0.1]]),
        sym([[0.02, 0.0], [0.0, 0.03]]),
        1,
    )
    return [first, second]


class TestGuardBand(unittest.TestCase):
    """The guard band meets the target at accurate orders and refuses otherwise."""

    def test_scale_below_one_after_several_halvings(self) -> None:
        """Target 2 % of the risk at ``g = 1`` gives ``g < 1/2``."""
        group = configuration_a()[0]
        orders = {"radial_order": 8, "angular_order": 5}
        target = 0.02 * ellipsoid_lot_risks([group], **orders).consumer_risk
        band = ellipsoid_lot_guard_band([group], target, scale_tolerance=1e-6, **orders)
        self.assertLess(band.scale, 0.5)
        self.assertEqual(band.items[0].count, group.count)
        self.assertGreater(band.evaluations, 5)
        self.assertAlmostEqual(band.risks.consumer_risk, target, delta=1e-7)
        finer = ellipsoid_lot_risks(list(band.items), radial_order=20, angular_order=12)
        self.assertLess(abs(finer.consumer_risk - target), 1e-3 * target)
        self.assertLess(band.risks.cubature_error, 0.1 * target)

    def test_multi_group_scale_above_one_and_unit_invariance(self) -> None:
        """Two groups, target 1.5 times the risk at ``g = 1``; lengths times 1000."""
        groups = ball_groups()
        orders = {"radial_order": 10, "angular_order": 6}
        at_one = ellipsoid_lot_risks(groups, **orders).consumer_risk
        target = 1.5 * at_one
        band = ellipsoid_lot_guard_band(groups, target, scale_tolerance=1e-6, **orders)
        self.assertGreater(band.scale, 1.0)
        self.assertEqual(len(band.items), 2)
        finer = ellipsoid_lot_risks(list(band.items), radial_order=18, angular_order=12)
        self.assertLess(abs(finer.consumer_risk - target), 1e-5)
        a = 1000.0

        def big(g: LotEllipsoidItem) -> LotEllipsoidItem:
            """Return a group with lengths multiplied by ``a``.

            References:
                [EQ-MEAS-CONF-110]. No mathematical equation is evaluated.

            """

            def region(e: Ellipsoid) -> Ellipsoid:
                """Return the ellipsoid in the new unit.

                References:
                    [EQ-MEAS-CONF-110]. No mathematical equation is evaluated.

                """
                return Ellipsoid(
                    tuple(v * a for v in e.center),
                    tuple(tuple(v / a**2 for v in r) for r in e.matrix),
                    e.level,
                )

            return LotEllipsoidItem(
                region(g.tolerance),
                region(g.acceptance),
                tuple(v * a for v in g.prior_mean),
                tuple(tuple(v * a**2 for v in r) for r in g.prior_covariance),
                tuple(tuple(v * a**2 for v in r) for r in g.error_covariance),
                g.count,
            )

        scaled = ellipsoid_lot_guard_band(
            [big(g) for g in groups], target, scale_tolerance=1e-6, **orders
        )
        self.assertAlmostEqual(scaled.scale / band.scale, 1.0, delta=1e-9)

    def test_target_near_the_ceiling_is_refused_not_misplaced(self) -> None:
        """Targets near ``1 - P(conform)`` at low orders raise, not a wrong scale."""
        group = configuration_a()[0]
        orders = {"radial_order": 8, "angular_order": 5}
        ceiling = (
            1.0 - ellipsoid_lot_risks([group], **orders).probability_all_conforming
        )
        for fraction in (0.99, 0.999):
            with self.assertRaises(ValueError):
                ellipsoid_lot_guard_band([group], fraction * ceiling, **orders)

    def test_unreachable_and_invalid_targets_are_refused_early(self) -> None:
        """A target at or above ``1 - P(conform)`` is refused before any search."""
        group = configuration_a()[0]
        orders = {"radial_order": 5, "angular_order": 4}
        ceiling = (
            1.0 - ellipsoid_lot_risks([group], **orders).probability_all_conforming
        )
        for bad in (ceiling, 1.01 * ceiling, 1.0, 0.0, -0.1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                ellipsoid_lot_guard_band([group], bad, **orders)
        with self.assertRaises(ValueError):
            ellipsoid_lot_guard_band([group], 0.01, scale_tolerance=0.0, **orders)
        with self.assertRaises(ValueError):
            ellipsoid_lot_guard_band([group], 0.01, radial_order=2, angular_order=4)


class TestRefusals(unittest.TestCase):
    """Invalid lots are refused."""

    def test_invalid_inputs(self) -> None:
        """Empty lots, wrong entries, wrong counts, sizes and orders are refused."""
        group = configuration_c()[0]
        with self.assertRaises(ValueError):
            ellipsoid_lot_risks([])
        with self.assertRaises(ValueError):
            ellipsoid_lot_risks([group.tolerance])  # type: ignore[list-item]
        for count in (0, -1, True, 2.0):
            with self.assertRaises(ValueError):
                LotEllipsoidItem(
                    group.tolerance,
                    group.acceptance,
                    group.prior_mean,
                    group.prior_covariance,
                    group.error_covariance,
                    count,  # type: ignore[arg-type]
                )
        with self.assertRaises(ValueError):
            LotEllipsoidItem(
                group.tolerance,
                Ellipsoid.ball((0.0, 0.0, 0.0), 1.0),
                group.prior_mean,
                group.prior_covariance,
                group.error_covariance,
            )
        with self.assertRaises(ValueError):
            LotEllipsoidItem(
                group.tolerance,
                group.acceptance,
                (0.0,),
                group.prior_covariance,
                group.error_covariance,
            )
        with self.assertRaises(ValueError):
            LotEllipsoidItem(
                group.tolerance,
                group.acceptance,
                group.prior_mean,
                ((1.0, 2.0), (2.0, 1.0)),
                group.error_covariance,
            )
        with self.assertRaises(ValueError):
            ellipsoid_lot_risks([group], radial_order=1)
        with self.assertRaises(ValueError):
            LotEllipsoidItem(
                (0.0, 0.0),  # type: ignore[arg-type]
                group.acceptance,
                group.prior_mean,
                group.prior_covariance,
                group.error_covariance,
            )
        with self.assertRaises(ValueError):
            LotEllipsoidItem(
                group.tolerance,
                None,  # type: ignore[arg-type]
                group.prior_mean,
                group.prior_covariance,
                group.error_covariance,
            )
        self.assertIsInstance(
            ellipsoid_lot_risks([group], radial_order=4, angular_order=3),
            EllipsoidLotRisks,
        )


if __name__ == "__main__":
    unittest.main()
