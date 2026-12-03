"""Tests for lot risks of polytope tolerance and acceptance regions.

The one stored value comes from the fixture ``FX-14-GLOBAL-RISK`` of the
measurement roadmap (``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``:
process N(10, 1), tolerance [8, 12], measurement standard uncertainty 0.25,
acceptance [8.5, 11.5]), reproduced by a lot of one item in one component. No
other roadmap fixture covers this module, so no other test name carries an
``FX-`` identifier; every other expected number is recomputed here by another
route and none is a stored value. The routes are: the lot of scalar items of
``probstat.risk.lot_global_risks`` for boxes (``n`` items of two components as
``2n`` scalar items), the single-item routine
``probstat.risk.polyhedron_global_risks`` (a lot of one item and the
independence products of unlike groups), the normal distribution function (a
half space and one component), a seeded simulation of whole lots written in
this file (never used as an expected value, only as a check within four
standard errors), a lattice with four times the points (for the propagated
error), and the unit of length. Correlation across items is not supported by
the module and not tested.

References:
    [EQ-MEAS-CONF-130], [EQ-MEAS-CONF-131], [EQ-MEAS-CONF-082],
    [REF-JCGM-106-2012].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from probstat.risk import (
    LotModel,
    Polyhedron,
    PolytopeLotItem,
    PolytopeLotRisks,
    lot_global_risks,
    polyhedron_global_risks,
    polyhedron_probability,
    polytope_lot_risks,
)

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

    def test_unlike_groups_are_products_of_single_item_powers(self) -> None:
        """Two unlike groups give the products of the powers of single items."""
        g1 = triangle_item(count=2, widen=1.1)
        g2 = PolytopeLotItem(
            Polyhedron.box([0.0, 0.0], [1.5, 1.5]),
            Polyhedron.box([0.05, 0.05], [1.4, 1.45]),
            (0.7, 0.8),
            ((0.04, -0.01), (-0.01, 0.05)),
            ((0.01, 0.0), (0.0, 0.02)),
            count=3,
        )
        got = polytope_lot_risks([g1, g2], lattice_copies=2)
        parts = [
            (
                g.count,
                polyhedron_global_risks(
                    g.tolerance,
                    g.acceptance,
                    g.prior_mean,
                    g.prior_covariance,
                    g.error_covariance,
                    lattice_copies=2,
                ),
            )
            for g in (g1, g2)
        ]
        pa = math.prod(r.probability_accept**c for c, r in parts)
        pc = math.prod(r.probability_conform**c for c, r in parts)
        pj = math.prod(r.accept_and_conform**c for c, r in parts)
        self.assertAlmostEqual(got.probability_accept / pa, 1.0, delta=1e-12)
        self.assertAlmostEqual(got.probability_all_conforming / pc, 1.0, delta=1e-12)
        self.assertAlmostEqual(got.accept_and_all_conforming / pj, 1.0, delta=1e-12)
        self.assertAlmostEqual(got.consumer_risk, pa - pj, delta=1e-14)
        self.assertAlmostEqual(got.producer_risk, pc - pj, delta=1e-14)
        self.assertEqual((got.items, got.groups), (5, 2))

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
        """The propagated error of the lattice at 4093 points covers 16381 points."""
        item = triangle_item(count=3)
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
        # the error is real (not zero) and is reduced by the finer lattice
        self.assertGreater(coarse.error_consumer, 1e-6)
        self.assertLess(fine.error_consumer, coarse.error_consumer)
        # the measured difference is of the size of the error and not far below
        self.assertGreater(abs(coarse.consumer_risk - fine.consumer_risk), 1e-8)

    def test_error_grows_with_the_number_of_items_by_the_sum_rule(self) -> None:
        """The error of a lot of n items is n times that of one for the same group."""
        one = polytope_lot_risks([triangle_item(count=1)], lattice_copies=2)
        four = polytope_lot_risks([triangle_item(count=4)], lattice_copies=2)
        self.assertAlmostEqual(four.error_joint / one.error_joint, 4.0, delta=1e-12)
        self.assertAlmostEqual(four.error_accept / one.error_accept, 4.0, delta=1e-6)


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

    def test_a_region_too_large_to_check_is_refused(self) -> None:
        """Too many inequalities for the emptiness check give a refusal."""
        k = 5
        rows = []
        offs = []
        rng = random.Random(7)
        for _ in range(400):
            v = [rng.gauss(0.0, 1.0) for _ in range(k)]
            rows.append(tuple(v))
            offs.append(1.0)
        with self.assertRaisesRegex(ValueError, "too many inequalities"):
            PolytopeLotItem(
                Polyhedron(tuple(rows), tuple(offs)),
                TRIANGLE if k == 2 else Polyhedron.box([-1.0] * k, [1.0] * k),
                (0.0,) * k,
                _eye(k),
                _eye(k),
            )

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
