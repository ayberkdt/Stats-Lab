"""Tests for lot risks of polytope tolerance and acceptance regions.

The one stored value comes from the fixture ``FX-14-GLOBAL-RISK`` of the measurement
roadmap (``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``: process N(10, 1),
tolerance [8, 12], measurement standard uncertainty 0.25, acceptance [8.5, 11.5]),
reproduced by a lot of one item in one component. No other roadmap fixture covers this
module, so no other test name carries an ``FX-`` identifier; every other expected number
is recomputed here by another route and none is a stored value. The routes are: the lot
of scalar items of ``uncertis.engineering.risk.lot_global_risks`` for boxes (``n`` items
of two components as ``2n`` scalar items), the single-item routine
``uncertis.engineering.risk.polyhedron_global_risks`` (a lot of one item and the
independence products of unlike groups), the normal distribution function (a half space
and one component), a seeded simulation of whole lots written in this file (never used
as an expected value, only as a check within four standard errors), a lattice with four
times the points (for the propagated error), and the unit of length. Correlation across
items is not supported by the module and not tested.

References:
    [EQ-MEAS-CONF-130], [EQ-MEAS-CONF-131], [EQ-MEAS-CONF-082],
    [REF-JCGM-106-2012].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.engineering.risk import (
    LotModel,
    Polyhedron,
    PolytopeLotItem,
    PolytopeLotRisks,
    lot_global_risks,
    polyhedron_global_risks,
    polyhedron_probability,
    polytope_lot_risks,
)
from uncertis.engineering.risk.regions.polytope_lot import _has_interior

_PHI = NormalDist().cdf

SQ = ((0.09, 0.03), (0.03, 0.09))
SE = ((0.02, 0.005), (0.005, 0.03))
MU = (0.7, 0.6)
TRIANGLE = Polyhedron(((-1.0, 0.0), (0.0, -1.0), (1.0, 1.0)), (0.0, 0.0, 2.0))
CENTRE = (2.0 / 3.0, 2.0 / 3.0)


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


def triangle_item(count: int = 3, widen: float = 1.1) -> PolytopeLotItem:
    """Return a group of triangle items with an acceptance triangle widened.

    Args:
        count: Number of items.
        widen: Factor applied to the tolerance triangle about its centroid.

    Returns:
        The group.

    References:
        [EQ-MEAS-CONF-130]. No mathematical equation is evaluated.

    """
    return PolytopeLotItem(
        TRIANGLE, TRIANGLE.scaled(widen, CENTRE), MU, SQ, SE, count=count
    )


def inside(region: Polyhedron, x: float, y: float) -> bool:
    """Return whether a plane point satisfies every inequality of a region.

    Args:
        region: A polytope in two components.
        x: First coordinate.
        y: Second coordinate.

    Returns:
        ``True`` when every inequality holds.

    References:
        [EQ-MEAS-CONF-130]. No mathematical equation is evaluated.

    """
    return all(
        n[0] * x + n[1] * y <= b
        for n, b in zip(region.normals, region.offsets, strict=True)
    )


def cholesky2(s: tuple[tuple[float, float], tuple[float, float]]) -> tuple[float, ...]:
    """Return ``(l11, l21, l22)`` of a 2 by 2 covariance.

    Args:
        s: Symmetric positive definite covariance.

    Returns:
        The entries of its lower Cholesky factor.

    References:
        [EQ-MEAS-CONF-130]. No mathematical equation of the registry is
        evaluated.

    """
    a = math.sqrt(s[0][0])
    b = s[1][0] / a
    return a, b, math.sqrt(s[1][1] - b * b)


def simulate_lots(
    item: PolytopeLotItem, lots: int, seed: int
) -> dict[str, tuple[float, float]]:
    """Simulate whole lots of one group of plane items.

    Args:
        item: The group.
        lots: Number of simulated lots.
        seed: Seed of the generator.

    Returns:
        ``(estimate, standard error)`` of ``accept``, ``conform``, ``joint``,
        ``consumer`` and ``producer``.

    References:
        [EQ-MEAS-CONF-130]. Seeded simulation written here as an independent
        route, never used as an expected value.

    """
    rng = random.Random(seed)
    cq = cholesky2(SQ)
    ce = cholesky2(SE)
    names = ("accept", "conform", "joint", "consumer", "producer")
    hits = dict.fromkeys(names, 0)
    for _ in range(lots):
        acc = conf = True
        for _ in range(item.count):
            z1, z2, w1, w2 = (rng.gauss(0.0, 1.0) for _ in range(4))
            qx = MU[0] + cq[0] * z1
            qy = MU[1] + cq[1] * z1 + cq[2] * z2
            ex = ce[0] * w1
            ey = ce[1] * w1 + ce[2] * w2
            acc = acc and inside(item.acceptance, qx + ex, qy + ey)
            conf = conf and inside(item.tolerance, qx, qy)
        hits["accept"] += acc
        hits["conform"] += conf
        hits["joint"] += acc and conf
        hits["consumer"] += acc and not conf
        hits["producer"] += conf and not acc
    out = {}
    for name in names:
        p = hits[name] / lots
        out[name] = (p, math.sqrt(p * (1.0 - p) / lots))
    return out


class PolytopeLotFixtureTests(unittest.TestCase):
    """A lot of one item in one component and its closed forms."""

    def test_fx_14_global_risk_lot_of_one_item(self) -> None:
        """FX-14-GLOBAL-RISK: the stored risks of one item as a lot of one."""
        stored = (
            (
                (8.0, 12.0),
                {
                    "consumer_risk": "0.008006084834",
                    "producer_risk": "0.01485088421",
                    "conditional_consumer_risk": "0.008448312275",
                },
            ),
            (
                (8.5, 11.5),
                {
                    "consumer_risk": "0.0001946147747",
                    "producer_risk": "0.1003044463",
                },
            ),
        )
        for (lo, hi), values in stored:
            item = PolytopeLotItem(
                Polyhedron.box([8.0], [12.0]),
                Polyhedron.box([lo], [hi]),
                (10.0,),
                ((1.0,),),
                ((0.0625,),),
            )
            got = polytope_lot_risks([item], lattice_points=16381, lattice_copies=4)
            self.assertEqual((got.items, got.groups), (1, 1))
            for name, text in values.items():
                # the joint probability is a one-dimensional sum that
                # reproduces the stored digits to the lattice error, 1e-9
                self.assertLess(abs(getattr(got, name) - float(text)), 1e-9, msg=name)
        self.assertLess(half_unit("0.1003044463"), 1e-9)

    def test_one_component_lot_equals_powers_of_distribution_functions(self) -> None:
        """Five items in one component: the three probabilities are exact powers."""
        n = 5
        item = PolytopeLotItem(
            Polyhedron.box([8.0], [12.0]),
            Polyhedron.box([8.5], [11.5]),
            (10.0,),
            ((1.0,),),
            ((0.0625,),),
            count=n,
        )
        got = polytope_lot_risks([item], lattice_copies=4)
        sy = math.sqrt(1.0 + 0.0625)
        pa = (_PHI((11.5 - 10.0) / sy) - _PHI((8.5 - 10.0) / sy)) ** n
        pc = (_PHI(2.0) - _PHI(-2.0)) ** n
        self.assertAlmostEqual(got.probability_accept / pa, 1.0, delta=1e-12)
        self.assertAlmostEqual(got.probability_all_conforming / pc, 1.0, delta=1e-12)
        one = polyhedron_global_risks(
            item.tolerance,
            item.acceptance,
            item.prior_mean,
            item.prior_covariance,
            item.error_covariance,
            lattice_copies=4,
        )
        pj = one.accept_and_conform**n
        self.assertAlmostEqual(got.accept_and_all_conforming / pj, 1.0, delta=1e-12)
        self.assertAlmostEqual(got.consumer_risk, pa - pj, delta=1e-14)
        self.assertAlmostEqual(got.producer_risk, pc - pj, delta=1e-14)
        self.assertEqual(got.items, n)

    def test_half_space_is_unbounded_and_has_a_closed_form(self) -> None:
        """An unbounded tolerance and acceptance half space equal Phi powers."""
        a = (1.0, 2.0)
        tol = Polyhedron((a,), (2.0,))
        acc = Polyhedron((a,), (1.8,))
        n = 4
        item = PolytopeLotItem(tol, acc, MU, SQ, SE, count=n)
        got = polytope_lot_risks([item])

        def var(cov: tuple[tuple[float, float], ...]) -> float:
            return sum(a[i] * cov[i][j] * a[j] for i in range(2) for j in range(2))

        centre = a[0] * MU[0] + a[1] * MU[1]
        pc = _PHI((2.0 - centre) / math.sqrt(var(SQ))) ** n
        var_y = var(SQ) + var(SE)
        pa = _PHI((1.8 - centre) / math.sqrt(var_y)) ** n
        # one inequality in two components: the lattice sums a smooth function
        # of the first level, so the closed form holds to the propagated error
        self.assertLess(
            abs(got.probability_all_conforming - pc), 3.0 * got.error_conform + 1e-12
        )
        self.assertLess(
            abs(got.probability_accept - pa), 3.0 * got.error_accept + 1e-12
        )
        self.assertLess(abs(got.probability_all_conforming / pc - 1.0), 1e-6)
        self.assertLess(abs(got.probability_accept / pa - 1.0), 1e-6)
        self.assertGreater(got.error_conform, 0.0)
        self.assertAlmostEqual(
            got.consumer_risk,
            got.probability_accept - got.accept_and_all_conforming,
            delta=1e-15,
        )


class PolytopeLotBoxTests(unittest.TestCase):
    """Boxes: the lot of scalar items of ``lot_global_risks``."""

    def box_lot(self, rho_q: float, rho_e: float, n: int) -> None:
        """Compare ``n`` box items of two components with ``2n`` scalar items.

        Args:
            rho_q: Correlation of the two true values of an item.
            rho_e: Correlation of the two errors of an item.
            n: Number of items.

        References:
            [EQ-MEAS-CONF-130]. No mathematical equation is evaluated.

        """
        sq = (0.3, 0.2)
        se = (0.1, 0.15)
        mu = (0.1, -0.05)
        tl, tu = (-0.5, -0.4), (0.6, 0.5)
        al, au = (-0.45, -0.3), (0.5, 0.45)
        cov_q = (
            (sq[0] ** 2, rho_q * sq[0] * sq[1]),
            (rho_q * sq[0] * sq[1], sq[1] ** 2),
        )
        cov_e = (
            (se[0] ** 2, rho_e * se[0] * se[1]),
            (rho_e * se[0] * se[1], se[1] ** 2),
        )
        item = PolytopeLotItem(
            Polyhedron.box(tl, tu),
            Polyhedron.box(al, au),
            mu,
            cov_q,
            cov_e,
            count=n,
        )
        got = polytope_lot_risks([item], lattice_copies=4)

        def block(rho: float) -> tuple[tuple[float, ...], ...]:
            size = 2 * n
            return tuple(
                tuple(
                    1.0 if i == j else rho if i // 2 == j // 2 else 0.0
                    for j in range(size)
                )
                for i in range(size)
            )

        model = LotModel(mu * n, sq * n, block(rho_q), se * n, block(rho_e))
        ref = lot_global_risks(
            model,
            lower=tl * n,
            upper=tu * n,
            accept_lower=al * n,
            accept_upper=au * n,
            order=24,
        )
        slack = 5.0 * (got.error_consumer + ref.error_estimate) + 1e-7
        pairs = (
            (got.probability_accept, ref.probability_accept),
            (got.probability_all_conforming, ref.probability_all_conforming),
            (got.accept_and_all_conforming, ref.accept_and_all_conforming),
            (got.consumer_risk, ref.consumer_risk),
            (got.producer_risk, ref.producer_risk),
        )
        for value, want in pairs:
            self.assertLess(abs(value - want), slack)

    def test_box_lot_independent_components(self) -> None:
        """Three box items of two independent components equal six scalar items."""
        self.box_lot(0.0, 0.0, 3)

    def test_box_lot_correlated_components(self) -> None:
        """Two box items with correlated true values and errors equal four."""
        self.box_lot(0.5, -0.3, 2)


class PolytopeLotSingleItemTests(unittest.TestCase):
    """One item, unlike groups, orientation and the unit of length."""

    def test_one_item_equals_single_item_polyhedron_result(self) -> None:
        """A lot of one triangle item has the risks of ``polyhedron_global_risks``."""
        item = triangle_item(count=1)
        got = polytope_lot_risks([item], lattice_copies=2)
        ref = polyhedron_global_risks(
            item.tolerance, item.acceptance, MU, SQ, SE, lattice_copies=2
        )
        self.assertEqual(got.consumer_risk, ref.consumer_risk)
        self.assertEqual(got.producer_risk, ref.producer_risk)
        self.assertEqual(got.probability_accept, ref.probability_accept)
        self.assertEqual(got.probability_all_conforming, ref.probability_conform)
        self.assertEqual(got.accept_and_all_conforming, ref.accept_and_conform)
        self.assertEqual(got.conditional_consumer_risk, ref.conditional_consumer_risk)
        self.assertEqual(got.error_joint, ref.error_joint)
        # the errors of the single probabilities are recovered from the errors
        # of the risks; the recovery loses at most 1.5e-8 of the joint error
        acc = polyhedron_probability(
            item.acceptance,
            MU,
            tuple(tuple(SQ[i][j] + SE[i][j] for j in range(2)) for i in range(2)),
            lattice_copies=2,
        )
        conf = polyhedron_probability(item.tolerance, MU, SQ, lattice_copies=2)
        self.assertLess(
            abs(got.error_accept - acc.error_estimate), 1.5e-8 * got.error_joint
        )
        self.assertLess(
            abs(got.error_conform - conf.error_estimate), 1.5e-8 * got.error_joint
        )
        self.assertAlmostEqual(
            got.error_consumer, got.error_accept + got.error_joint, delta=1e-18
        )

    def test_bookkeeping_of_unlike_groups_and_their_first_order_errors(self) -> None:
        """Bookkeeping only: unlike groups multiply and the errors follow the formula.

        This test recomputes the module's own product formula from the same
        single-item calls; it checks counts, grouping and the first-order
        error of [EQ-MEAS-CONF-131], not values (the values are checked
        against exact products in the rotated-box test).
        """
        g1 = PolytopeLotItem(
            Polyhedron.box([8.0], [12.0]),
            Polyhedron.box([8.5], [11.5]),
            (10.0,),
            ((1.0,),),
            ((0.0625,),),
            count=3,
        )
        g2 = PolytopeLotItem(
            Polyhedron.box([0.0], [1.5]),
            Polyhedron.box([0.05], [1.4]),
            (0.7,),
            ((0.04,),),
            ((0.01,),),
            count=2,
        )
        got = polytope_lot_risks([g1, g2], lattice_copies=2)
        singles = [
            polyhedron_global_risks(
                g.tolerance,
                g.acceptance,
                g.prior_mean,
                g.prior_covariance,
                g.error_covariance,
                lattice_copies=2,
            )
            for g in (g1, g2)
        ]
        n1, n2 = g1.count, g2.count
        pa1, pa2 = (r.probability_accept for r in singles)
        pc1, pc2 = (r.probability_conform for r in singles)
        pj1, pj2 = (r.accept_and_conform for r in singles)
        pa, pc, pj = pa1**n1 * pa2**n2, pc1**n1 * pc2**n2, pj1**n1 * pj2**n2
        self.assertAlmostEqual(got.probability_accept / pa, 1.0, delta=1e-12)
        self.assertAlmostEqual(got.probability_all_conforming / pc, 1.0, delta=1e-12)
        self.assertAlmostEqual(got.accept_and_all_conforming / pj, 1.0, delta=1e-12)
        self.assertAlmostEqual(got.consumer_risk, pa - pj, delta=1e-14)
        self.assertAlmostEqual(got.producer_risk, pc - pj, delta=1e-14)
        self.assertEqual((got.items, got.groups), (5, 2))
        # first-order error: sum_j n_j p_j^(n_j - 1) prod_(i != j) p_i^n_i e_j
        e1, e2 = singles[0].error_joint, singles[1].error_joint
        want = n1 * pj1 ** (n1 - 1) * pj2**n2 * e1 + n2 * pj2 ** (n2 - 1) * pj1**n1 * e2
        self.assertAlmostEqual(got.error_joint / want, 1.0, delta=1e-12)
        self.assertGreater(want, 0.0)
        self.assertAlmostEqual(
            got.error_consumer, got.error_accept + got.error_joint, delta=1e-18
        )

    def test_risks_move_with_the_acceptance_region(self) -> None:
        """A narrower acceptance polytope lowers the consumer risk, raises the other."""
        wide = polytope_lot_risks([triangle_item(widen=1.1)], lattice_copies=2)
        narrow = polytope_lot_risks([triangle_item(widen=0.9)], lattice_copies=2)
        self.assertLess(narrow.consumer_risk, wide.consumer_risk)
        self.assertGreater(narrow.producer_risk, wide.producer_risk)

    def test_lengths_times_a_thousand_give_the_same_risks(self) -> None:
        """Changing the unit of length leaves every probability unchanged."""
        base = triangle_item(count=3)
        c = 1000.0
        scaled = PolytopeLotItem(
            Polyhedron(
                base.tolerance.normals, tuple(c * b for b in base.tolerance.offsets)
            ),
            Polyhedron(
                base.acceptance.normals, tuple(c * b for b in base.acceptance.offsets)
            ),
            tuple(c * m for m in MU),
            tuple(tuple(c * c * v for v in row) for row in SQ),
            tuple(tuple(c * c * v for v in row) for row in SE),
            count=3,
        )
        a = polytope_lot_risks([base], lattice_copies=2)
        b = polytope_lot_risks([scaled], lattice_copies=2)
        for name in (
            "consumer_risk",
            "producer_risk",
            "probability_accept",
            "probability_all_conforming",
            "accept_and_all_conforming",
        ):
            self.assertLess(abs(getattr(a, name) - getattr(b, name)), 1e-9, msg=name)


class PolytopeLotSimulationAndErrorTests(unittest.TestCase):
    """Whole lots by simulation and the propagated integration error."""

    def test_triangle_lot_against_a_seeded_simulation_of_whole_lots(self) -> None:
        """Three triangle items: five probabilities within 4 Monte Carlo errors."""
        item = triangle_item(count=3)
        got = polytope_lot_risks([item], lattice_copies=3)
        sim = simulate_lots(item, 15_000, 20261203)
        pairs = (
            ("accept", got.probability_accept),
            ("conform", got.probability_all_conforming),
            ("joint", got.accept_and_all_conforming),
            ("consumer", got.consumer_risk),
            ("producer", got.producer_risk),
        )
        for key, value in pairs:
            p, se = sim[key]
            self.assertLess(abs(value - p), 4.0 * se + got.error_consumer, msg=key)
            # the simulation must be able to tell the answer from a wrong one
            self.assertLess(4.0 * se, 0.017, msg=key)

    def test_propagated_error_covers_the_difference_to_a_finer_lattice(self) -> None:
        """The first-order error at 4093 points covers 16381 points (12 items)."""
        item = triangle_item(count=12)
        coarse = polytope_lot_risks([item], lattice_points=4093, lattice_copies=3)
        fine = polytope_lot_risks([item], lattice_points=16381, lattice_copies=4)
        for name, err in (
            ("probability_accept", "error_accept"),
            ("probability_all_conforming", "error_conform"),
            ("accept_and_all_conforming", "error_joint"),
            ("consumer_risk", "error_consumer"),
            ("producer_risk", "error_producer"),
        ):
            diff = abs(getattr(coarse, name) - getattr(fine, name))
            bound = 2.0 * (getattr(coarse, err) + getattr(fine, err))
            self.assertLess(diff, bound, msg=name)
            # the error is not far above the difference either (the sum of
            # the single-item errors would be of the order of n times more)
            self.assertLess(bound, 30.0 * diff + 1e-9, msg=name)
        self.assertGreater(coarse.error_consumer, 1e-7)
        self.assertLess(fine.error_consumer, coarse.error_consumer)

    def test_error_of_a_lot_is_the_first_order_propagation(self) -> None:
        """The error of n items is n p^(n-1) times that of one item."""
        one = polytope_lot_risks([triangle_item(count=1)], lattice_copies=2)
        n = 6
        six = polytope_lot_risks([triangle_item(count=n)], lattice_copies=2)
        pairs = (
            (six.error_accept, one.probability_accept, one.error_accept),
            (six.error_conform, one.probability_all_conforming, one.error_conform),
            (six.error_joint, one.accept_and_all_conforming, one.error_joint),
        )
        for got, p, e in pairs:
            self.assertAlmostEqual(got / (n * p ** (n - 1) * e), 1.0, delta=1e-12)
        # far below the sum n e that ignores the factor p^(n-1)
        self.assertLess(six.error_joint, 0.5 * n * one.error_joint)


def rotation_2d(angle: float) -> list[list[float]]:
    """Return the rotation of the plane by an angle.

    Args:
        angle: Angle in radians.

    Returns:
        The orthogonal matrix as rows.

    References:
        [EQ-MEAS-CONF-130]. No mathematical equation of the registry is
        evaluated.

    """
    c, s = math.cos(angle), math.sin(angle)
    return [[c, -s], [s, c]]


def rotation_3d(about_z: float, about_x: float) -> list[list[float]]:
    """Return ``R_z(about_z) R_x(about_x)`` of three components.

    Args:
        about_z: Angle about the third axis in radians.
        about_x: Angle about the first axis in radians.

    Returns:
        The orthogonal matrix as rows.

    References:
        [EQ-MEAS-CONF-130]. No mathematical equation of the registry is
        evaluated.

    """
    cz, sz = math.cos(about_z), math.sin(about_z)
    cx, sx = math.cos(about_x), math.sin(about_x)
    rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]
    rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]
    return [
        [sum(rz[i][m] * rx[m][j] for m in range(3)) for j in range(3)] for i in range(3)
    ]


def rotated_box_item(
    rot: list[list[float]],
    mean_u: tuple[float, ...],
    sd_q: tuple[float, ...],
    sd_e: tuple[float, ...],
    tolerance: tuple[tuple[float, float], ...],
    acceptance: tuple[tuple[float, float], ...],
    count: int,
) -> PolytopeLotItem:
    """Return an item whose regions are a box rotated by an orthogonal matrix.

    With ``u = R' x`` the item is a box in independent coordinates ``u``:
    the true value is ``x = R u`` with ``u ~ N(mean_u, diag(sd_q^2))`` and the
    error is ``R w`` with ``w ~ N(0, diag(sd_e^2))``; the regions are the
    oblique polytopes ``lo_i <= r_i . x <= hi_i`` with ``r_i`` the columns of
    ``R``.

    Args:
        rot: Orthogonal matrix ``R``.
        mean_u: Mean of ``u``.
        sd_q: Standard deviations of the true ``u``.
        sd_e: Standard deviations of the error in ``u``.
        tolerance: ``(lo, hi)`` per coordinate of ``u``.
        acceptance: ``(lo, hi)`` per coordinate of ``u``.
        count: Number of items.

    Returns:
        The group.

    References:
        [EQ-MEAS-CONF-130]. No mathematical equation is evaluated.

    """
    k = len(mean_u)
    cols = [tuple(rot[j][i] for j in range(k)) for i in range(k)]

    def region(limits: tuple[tuple[float, float], ...]) -> Polyhedron:
        rows = []
        offs = []
        for col, (lo, hi) in zip(cols, limits, strict=True):
            rows += [col, tuple(-v for v in col)]
            offs += [hi, -lo]
        return Polyhedron(tuple(rows), tuple(offs))

    def covariance(sd: tuple[float, ...]) -> tuple[tuple[float, ...], ...]:
        return tuple(
            tuple(
                math.fsum(rot[i][m] * sd[m] ** 2 * rot[j][m] for m in range(k))
                for j in range(k)
            )
            for i in range(k)
        )

    centre = tuple(math.fsum(rot[i][m] * mean_u[m] for m in range(k)) for i in range(k))
    return PolytopeLotItem(
        region(tolerance),
        region(acceptance),
        centre,
        covariance(sd_q),
        covariance(sd_e),
        count,
    )


def box_oracle(
    mean_u: tuple[float, ...],
    sd_q: tuple[float, ...],
    sd_e: tuple[float, ...],
    tolerance: tuple[tuple[float, float], ...],
    acceptance: tuple[tuple[float, float], ...],
) -> tuple[float, float, float]:
    """Return exact ``(pa, pc, pj)`` of one rotated-box item.

    In the coordinates ``u`` the components are independent, so each
    probability is a product of one-dimensional terms: ``pa`` and ``pc`` from
    the normal distribution function, ``pj`` from the integral over the
    tolerance interval of the normal density times the probability that the
    reading falls in the acceptance interval, by composite Simpson's rule
    with 4000 intervals (error far below the lattice error tested).

    Args:
        mean_u: Mean of ``u``.
        sd_q: Standard deviations of the true ``u``.
        sd_e: Standard deviations of the error.
        tolerance: ``(lo, hi)`` per coordinate.
        acceptance: ``(lo, hi)`` per coordinate.

    Returns:
        ``(P(accept), P(conform), P(accept and conform))`` of one item.

    References:
        [EQ-MEAS-CONF-130]. Classical normal integrals, written here as an
        independent route.

    """
    pa = pc = pj = 1.0
    for m, sq, se, (tl, tu), (al, au) in zip(
        mean_u, sd_q, sd_e, tolerance, acceptance, strict=True
    ):
        sy = math.hypot(sq, se)
        pa *= _PHI((au - m) / sy) - _PHI((al - m) / sy)
        pc *= _PHI((tu - m) / sq) - _PHI((tl - m) / sq)
        n = 4000
        h = (tu - tl) / n
        total = 0.0
        for i in range(n + 1):
            q = tl + i * h
            dens = math.exp(-0.5 * ((q - m) / sq) ** 2) / (sq * math.sqrt(2 * math.pi))
            val = dens * (_PHI((au - q) / se) - _PHI((al - q) / se))
            total += val * (1 if i in (0, n) else 4 if i % 2 else 2)
        pj *= total * h / 3.0
    return pa, pc, pj


class PolytopeLotRotatedBoxOracleTests(unittest.TestCase):
    """Rotated boxes: exact products of one-dimensional normal terms."""

    def test_rotated_boxes_in_two_and_three_components_equal_exact_products(
        self,
    ) -> None:
        """A lot of oblique polytopes in 2 and 3 components against exact products."""
        spec2 = (
            (0.1, -0.05),
            (0.5, 0.4),
            (0.15, 0.2),
            ((-1.0, 1.2), (-0.8, 1.0)),
            ((-0.9, 1.1), (-0.7, 0.9)),
        )
        spec3 = (
            (0.0, 0.1, -0.1),
            (0.5, 0.4, 0.45),
            (0.12, 0.15, 0.1),
            ((-1.1, 1.0), (-0.9, 1.1), (-1.0, 0.9)),
            ((-1.0, 0.9), (-0.8, 1.0), (-0.9, 0.8)),
        )
        n2, n3 = 3, 2
        g2 = rotated_box_item(rotation_2d(0.6), *spec2, n2)
        g3 = rotated_box_item(rotation_3d(0.4, 0.9), *spec3, n3)
        got = polytope_lot_risks([g2, g3], lattice_copies=8)
        pa2, pc2, pj2 = box_oracle(*spec2)
        pa3, pc3, pj3 = box_oracle(*spec3)
        pa, pc, pj = pa2**n2 * pa3**n3, pc2**n2 * pc3**n3, pj2**n2 * pj3**n3
        want = (
            (got.probability_accept, pa, got.error_accept, "accept"),
            (got.probability_all_conforming, pc, got.error_conform, "conform"),
            (got.accept_and_all_conforming, pj, got.error_joint, "joint"),
            (got.consumer_risk, pa - pj, got.error_consumer, "consumer"),
            (got.producer_risk, pc - pj, got.error_producer, "producer"),
        )
        for value, exact, err, name in want:
            self.assertLess(abs(value - exact), 4.0 * err + 1e-9, msg=name)
            # the window is narrow: far below the 0.016 of the simulation
            self.assertLess(4.0 * err, 2e-3, msg=name)
        self.assertGreater(got.error_joint, 0.0)
        self.assertGreater(pa - pj, 1e-3)


def _fm_has_interior(rows: list[tuple[float, ...]], offs: list[float]) -> bool:
    """Return whether a polytope has an interior by Fourier-Motzkin elimination.

    An independent oracle for small cases: unit normals, components
    eliminated one at a time with every positive row added to every negative
    row, and an interior exactly when every remaining ``0 <= b`` has ``b``
    above ``1e-12 (1 + max |b|)``. It keeps every derived row, so it is used
    only for a few inequalities.

    Args:
        rows: Normals.
        offs: Offsets.

    Returns:
        ``True`` when the polytope has a non-empty interior.

    References:
        [EQ-MEAS-CONF-130]. No mathematical equation of the registry is
        evaluated (classical, not read).

    """
    k = len(rows[0])
    work = []
    for r, b in zip(rows, offs, strict=True):
        nrm = math.hypot(*r)
        work.append(([v / nrm for v in r], b / nrm))
    scale = 1.0 + max(abs(b) for _, b in work)
    for j in range(k):
        plus = [w for w in work if w[0][j] > 1e-12]
        minus = [w for w in work if w[0][j] < -1e-12]
        keep = [w for w in work if abs(w[0][j]) <= 1e-12]
        work = keep
        for ap, bp in plus:
            for am, bm in minus:
                wp, wm = -am[j], ap[j]
                coef = [
                    (wp * x + wm * y) / max(wp, wm) for x, y in zip(ap, am, strict=True)
                ]
                coef[j] = 0.0
                b = (wp * bp + wm * bm) / max(wp, wm)
                nrm = math.hypot(*coef)
                if nrm > 1e-12:
                    coef = [v / nrm for v in coef]
                    b /= nrm
                work.append((coef, b))
    return all(b > 1e-12 * scale for _, b in work)


def tangent_polytope(k: int, faces: int, seed: int) -> Polyhedron:
    """Return ``faces`` planes tangent to the unit sphere in ``k`` components.

    Args:
        k: Number of components.
        faces: Number of faces.
        seed: Seed of the generator.

    Returns:
        The polytope with random unit normals and offset 1; it contains the
        origin in its interior.

    References:
        [EQ-MEAS-CONF-130]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    rows = []
    for _ in range(faces):
        v = [rng.gauss(0.0, 1.0) for _ in range(k)]
        nrm = math.hypot(*v)
        rows.append(tuple(x / nrm for x in v))
    return Polyhedron(tuple(rows), (1.0,) * faces)


class PolytopeLotInteriorTests(unittest.TestCase):
    """The interior test (a linear program) against Fourier-Motzkin elimination."""

    HAND = (
        ("1D interval", [(1,), (-1,)], [1, 0], True),
        ("1D point", [(1,), (-1,)], [1, -1], False),
        ("1D empty", [(1,), (-1,)], [0, -1], False),
        ("1D half line", [(1,)], [3], True),
        ("1D redundant rows", [(1,), (2,), (-1,), (-3,)], [1, 4, 0, 0], True),
        (
            "1D point by redundant rows",
            [(1,), (2,), (-1,), (-3,)],
            [1, 2, -1, -3],
            False,
        ),
        ("1D unnormalised point", [(2,), (-3,)], [2, -3], False),
        (
            "2D square, duplicated rows",
            [(1, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (0, -1)],
            [1, 1, 0, 1, 0, 0],
            True,
        ),
        (
            "2D square, dominated rows",
            [(1, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1)],
            [1, 5, 0, 1, 0, 10],
            True,
        ),
        (
            "2D redundant row makes a point",
            [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1)],
            [1, 0, 1, 0, 0],
            False,
        ),
        ("2D segment", [(1, 0), (-1, 0), (0, 1), (0, -1)], [0, 0, 1, 0], False),
        (
            "2D oblique segment",
            [(1, 1), (-1, -1), (1, 0), (-1, 0)],
            [1, -1, 1, 0],
            False,
        ),
        ("2D line", [(1, -1), (-1, 1)], [0, 0], False),
        (
            "3D piece of a plane",
            [(0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)],
            [0.5, -0.5, 1, 0, 1, 0],
            False,
        ),
        (
            "3D point",
            [(-1, 0, 0), (0, -1, 0), (0, 0, -1), (1, 1, 1)],
            [0, 0, 0, 0],
            False,
        ),
        (
            "3D segment",
            [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
            [0, 0, 0, 0, 1, 0],
            False,
        ),
        (
            "3D tetrahedron",
            [(-1, 0, 0), (0, -1, 0), (0, 0, -1), (1, 1, 1)],
            [0, 0, 0, 1],
            True,
        ),
        ("3D wedge", [(-1, 0, 0), (0, -1, 0)], [0, 0], True),
        ("thin box 1e-6", [(1, 0), (-1, 0), (0, 1), (0, -1)], [1e-6, 0, 1, 0], True),
        (
            "far thin box (1e6, width 1e-5)",
            [(1, 0), (-1, 0), (0, 1), (0, -1)],
            [1e6 + 1e-5, -1e6, 1, 0],
            True,
        ),
        ("slab, leading 1e-6", [(1e-6, 1.0), (-1e-6, -1.0)], [0.01, 0.01], True),
        (
            "slab, leading 1e-11 (D2)",
            [(1e-11, 1.0), (-1e-11, -1.0)],
            [0.01, 0.01],
            True,
        ),
        (
            "slab, width 2, leading 1e-11",
            [(1e-11, 1.0), (-1e-11, -1.0)],
            [1.0, 1.0],
            True,
        ),
        ("tiny normal 1e-200 (D3)", [(1e-200, 0.0), (0.0, 1.0)], [1e-200, 1.0], True),
        ("huge normal 1e200 (D3)", [(1e200, 0.0)], [1e200], True),
        (
            "huge normals 1e160, box",
            [(1e160, 0.0), (-1e160, 0.0), (0.0, 1.0), (0.0, -1.0)],
            [1e160, 0.0, 1.0, 0.0],
            True,
        ),
    )

    def test_hand_cases_by_the_program_and_by_elimination(self) -> None:
        """26 cases with a known answer, including degenerate and badly scaled ones."""
        self.assertEqual(len(self.HAND), 26)
        for label, rows, offs, expect in self.HAND:
            rows_f = [tuple(float(v) for v in r) for r in rows]
            offs_f = [float(v) for v in offs]
            region = Polyhedron(tuple(rows_f), tuple(offs_f))
            self.assertEqual(_has_interior(region), expect, msg=label)
            self.assertEqual(_fm_has_interior(rows_f, offs_f), expect, msg=label)

    def test_conditioning_scale_and_overflow_cases(self) -> None:
        """Near-identical rows, far and long boxes, far redundant rows, overflow."""
        # two almost identical half spaces: a region close to a half space
        pair = Polyhedron(
            ((1.0, 0.3, 0.3), (1.0 + 1e-9, 0.3 + 1e-6, 0.3 + 1e-6)), (0.0, 0.0)
        )
        self.assertTrue(_has_interior(pair))
        rng = random.Random(20261204)
        for _ in range(200):
            v = [rng.gauss(0.0, 1.0) for _ in range(3)]
            eps = 10.0 ** rng.uniform(-9.0, -4.0)
            w = [x + eps * rng.gauss(0.0, 1.0) for x in v]
            self.assertTrue(
                _has_interior(Polyhedron((tuple(v), tuple(w)), (0.0, 0.0))),
                msg=(v, w),
            )
        # unit boxes far from the origin, a long side, a far redundant row
        cov = ((0.04, 0.0), (0.0, 0.04))
        want = (2.0 * _PHI(2.5) - 1.0) ** 2
        for x0 in (6e11, 1e13):
            box = Polyhedron.box([x0, x0], [x0 + 1.0, x0 + 1.0])
            self.assertTrue(_has_interior(box), msg=x0)
            centre = (x0 + 0.5, x0 + 0.5)
            got = polyhedron_probability(box, centre, cov).value
            self.assertLess(abs(got - want), 1e-3, msg=x0)
        self.assertTrue(_has_interior(Polyhedron.box([0.0, 0.0], [1.0, 1e15])))
        redundant = Polyhedron(
            ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1.0, 1.0)),
            (1.0, 0.0, 1.0, 0.0, 1e13),
        )
        self.assertTrue(_has_interior(redundant))
        # what stays refused: a unit box at 1e15 (the interior cannot be
        # resolved against offsets of 1e15), a box of side 1e-9 at 1e6, and
        # sets that are flat at large offsets
        self.assertFalse(
            _has_interior(Polyhedron.box([1e15, 1e15], [1e15 + 2, 1e15 + 2]))
        )
        self.assertFalse(_has_interior(Polyhedron.box([1e6, 0.0], [1e6 + 1e-9, 1.0])))
        flat = Polyhedron(
            ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)), (1e12, -1e12, 1.0, 0.0)
        )
        self.assertFalse(_has_interior(flat))
        with self.assertRaisesRegex(ValueError, "confirmed"):
            PolytopeLotItem(flat, flat, (0.0, 0.0), _eye(2), _eye(2))
        # offsets near the overflow limit raise ValueError and not NaN
        for bad in (
            Polyhedron(((1.0, 0.0), (0.0, 1.0)), (1e308, 1.0)),
            Polyhedron.box([-1e308, 0.0], [1.0, 1.0]),
        ):
            with self.assertRaisesRegex(ValueError, "too large"):
                _has_interior(bad)

    def test_random_small_regions_agree_with_elimination(self) -> None:
        """Random plane and space regions of 3 to 6 inequalities: program == oracle."""
        rng = random.Random(20261203)
        counts = {True: 0, False: 0}
        for k, trials in ((2, 150), (3, 100)):
            for _ in range(trials):
                m = rng.randint(k + 1, 6)
                rows = []
                for _ in range(m):
                    v = [rng.gauss(0.0, 1.0) for _ in range(k)]
                    nrm = math.hypot(*v)
                    rows.append(tuple(x / nrm for x in v))
                offs = [rng.uniform(-0.5, 1.0) for _ in range(m)]
                want = _fm_has_interior(rows, offs)
                counts[want] += 1
                self.assertEqual(
                    _has_interior(Polyhedron(tuple(rows), tuple(offs))), want
                )
        # both answers occur, so the comparison can fail either way
        self.assertGreater(counts[True], 20)
        self.assertGreater(counts[False], 20)

    def test_polytopes_with_many_faces_are_accepted(self) -> None:
        """3-D regions with 20 and 40 faces and 4-D regions with 12 and 16 faces."""
        for k, faces in ((3, 20), (3, 40), (4, 12), (4, 16)):
            for seed in range(3):
                region = tangent_polytope(k, faces, 100 * faces + seed)
                self.assertTrue(_has_interior(region), msg=(k, faces, seed))
                item = PolytopeLotItem(
                    region, region, (0.0,) * k, _eye(k), _eye(k), count=2
                )
                self.assertEqual(item.tolerance.dimension, k)
        # the same normals with every offset negative have no common point
        base = tangent_polytope(3, 20, 7)
        inward = Polyhedron(base.normals, (-0.5,) * 20)
        self.assertFalse(_has_interior(inward))

    def test_badly_scaled_normals_are_accepted_and_give_the_same_probability(
        self,
    ) -> None:
        """Normals of 1e-200, 1e160 and 1e200 give the probability of unit normals."""
        cov = ((1.0, 0.3), (0.3, 1.0))
        unit = Polyhedron(((1.0, 0.0), (0.0, 1.0), (-1.0, -1.0)), (1.0, 1.0, 1.5))
        want = polyhedron_probability(unit, (0.0, 0.0), cov, lattice_copies=2).value
        for scale in (1e-200, 1e160, 1e200):
            region = Polyhedron(
                tuple(tuple(scale * v for v in r) for r in unit.normals),
                tuple(scale * b for b in unit.offsets),
            )
            item = PolytopeLotItem(region, region, (0.0, 0.0), cov, cov)
            self.assertEqual(item.tolerance.dimension, 2)
            got = polyhedron_probability(
                region, (0.0, 0.0), cov, lattice_copies=2
            ).value
            self.assertLess(abs(got - want), 1e-12, msg=scale)

    def test_an_offset_that_cannot_be_scaled_is_refused_with_value_error(self) -> None:
        """A normal so small that its scaled offset overflows raises ValueError."""
        region = Polyhedron(((1e-320, 0.0), (0.0, 1.0)), (1.0, 1.0))
        with self.assertRaisesRegex(ValueError, "too small"):
            PolytopeLotItem(region, region, (0.0, 0.0), _eye(2), _eye(2))


class PolytopeLotRefusalTests(unittest.TestCase):
    """Invalid inputs are refused."""

    def item(self, **changes: object) -> PolytopeLotItem:
        """Return a valid group with some fields replaced.

        Args:
            **changes: Fields to replace.

        Returns:
            The group.

        References:
            [EQ-MEAS-CONF-130]. No mathematical equation is evaluated.

        """
        fields: dict[str, object] = {
            "tolerance": TRIANGLE,
            "acceptance": TRIANGLE,
            "prior_mean": MU,
            "prior_covariance": SQ,
            "error_covariance": SE,
            "count": 2,
        }
        fields.update(changes)
        return PolytopeLotItem(**fields)  # type: ignore[arg-type]

    def test_a_polytope_without_interior_is_refused(self) -> None:
        """An empty polytope and one with an empty interior are refused."""
        contradictory = Polyhedron(((1.0, 0.0), (-1.0, 0.0)), (0.0, -1.0))
        flat = Polyhedron(((1.0, 0.0), (-1.0, 0.0)), (1.0, -1.0))
        # empty only through the three inequalities together
        tetra = Polyhedron(
            ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0), (1.0, 1.0, 1.0)),
            (0.0, 0.0, 0.0, -1.0),
        )
        for bad in (contradictory, flat):
            with self.assertRaisesRegex(ValueError, "interior"):
                self.item(tolerance=bad)
            with self.assertRaisesRegex(ValueError, "interior"):
                self.item(acceptance=bad)
        with self.assertRaisesRegex(ValueError, "interior"):
            PolytopeLotItem(tetra, tetra, (0.0,) * 3, _eye(3), _eye(3), count=1)
        with self.assertRaisesRegex(ValueError, "at least one inequality"):
            Polyhedron((), ())
        # a non-empty tetrahedron and an unbounded wedge are accepted
        ok = Polyhedron(tetra.normals, (0.0, 0.0, 0.0, 1.0))
        PolytopeLotItem(ok, ok, (0.0,) * 3, _eye(3), _eye(3))
        wedge = Polyhedron(((-1.0, 0.0), (0.0, -1.0)), (0.0, 0.0))
        self.item(tolerance=wedge, acceptance=wedge)

    def test_nan_and_infinity_are_refused(self) -> None:
        """NaN or infinity in a region, a mean or a covariance is refused."""
        nan, inf = math.nan, math.inf
        with self.assertRaises(ValueError):
            Polyhedron(((1.0, 0.0),), (nan,))
        with self.assertRaises(ValueError):
            Polyhedron(((1.0, nan),), (1.0,))
        with self.assertRaises(ValueError):
            Polyhedron(((1.0, 0.0),), (inf,))
        for field, value in (
            ("prior_mean", (nan, 0.0)),
            ("prior_mean", (inf, 0.0)),
            ("prior_covariance", ((nan, 0.0), (0.0, 1.0))),
            ("prior_covariance", ((inf, 0.0), (0.0, 1.0))),
            ("error_covariance", ((1.0, nan), (nan, 1.0))),
            ("error_covariance", ((1.0, 0.0), (0.0, -1.0))),
        ):
            with self.assertRaises(ValueError, msg=field):
                self.item(**{field: value})

    def test_lot_sizes_and_arguments_are_refused(self) -> None:
        """A non-positive or non-integer count, an empty lot and bad rules fail."""
        for count in (0, -3, 2.5, True, math.nan):
            with self.assertRaisesRegex(ValueError, "count"):
                self.item(count=count)
        with self.assertRaisesRegex(ValueError, "at least one item"):
            polytope_lot_risks([])
        with self.assertRaisesRegex(ValueError, "PolytopeLotItem"):
            polytope_lot_risks([TRIANGLE])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "Polyhedron"):
            self.item(tolerance="triangle")
        with self.assertRaisesRegex(ValueError, "dimension"):
            self.item(acceptance=Polyhedron.box([0.0], [1.0]))
        with self.assertRaises(ValueError):
            polytope_lot_risks([self.item()], lattice_points=100)
        with self.assertRaises(ValueError):
            polytope_lot_risks([self.item()], lattice_copies=1)

    def test_result_type(self) -> None:
        """The result is a ``PolytopeLotRisks`` with a defined conditional risk."""
        got = polytope_lot_risks([self.item()], lattice_copies=2)
        self.assertIsInstance(got, PolytopeLotRisks)
        self.assertAlmostEqual(
            got.conditional_consumer_risk,
            got.consumer_risk / got.probability_accept,
            delta=1e-15,
        )
        # a lot that is never accepted has no conditional risk
        far = Polyhedron.box([50.0, 50.0], [51.0, 51.0])
        never = polytope_lot_risks([self.item(acceptance=far)], lattice_copies=2)
        self.assertEqual(never.probability_accept, 0.0)
        self.assertTrue(math.isnan(never.conditional_consumer_risk))


def _eye(k: int) -> tuple[tuple[float, ...], ...]:
    """Return the identity matrix of size ``k``.

    Args:
        k: Size.

    Returns:
        The identity as nested tuples.

    References:
        [EQ-MEAS-CONF-130]. No mathematical equation is evaluated.

    """
    return tuple(tuple(1.0 if i == j else 0.0 for j in range(k)) for i in range(k))


if __name__ == "__main__":
    unittest.main()
