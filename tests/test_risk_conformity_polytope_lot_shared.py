"""Tests for lot risks of polytope regions whose readings share an error.

No roadmap fixture covers this module, so no test name carries an ``FX-`` identifier and
no expected number is a stored value. Every expected number is recomputed here by
another route: ``uncertis.engineering.risk.polytope_lot_risks`` (no shared error),
``uncertis.engineering.risk.lot_risks_common_error`` (one component, normal laws, an
adaptive panel rule written elsewhere), a calculation written in this file from
one-dimensional normal terms with its own Simpson rule (boxes rotated by an orthogonal
matrix, with the shared error rotated with them and with it along an arbitrary
direction), a seeded simulation of whole lots (a check within four Monte Carlo standard
errors, never an expected value) and a quadrature of much higher order. The lattice uses
the minimum of two copies to keep the file short (the reviewer measured 28 s wall on a
quiet machine, of which 7.7 s is the import), so the lattice errors are those of two
copies and the windows are built from the reported errors.

References:
    [EQ-MEAS-CONF-140], [EQ-MEAS-CONF-141], [EQ-MEAS-CONF-131],
    [REF-JCGM-106-2012].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.engineering.risk import (
    Polyhedron,
    PolytopeLotItem,
    SharedErrorPolytopeLotRisks,
    lot_risks_common_error,
    normal_error,
    polytope_lot_risks,
    polytope_lot_risks_shared_error,
)

_N = NormalDist()
_PHI = _N.cdf
_COPIES = 2

# one component: process N(10, 0.5^2), reading error 0.25, shared error 0.2
N1, S1, W1, U1 = 4, 0.5, 0.25, 0.2


def item_1d(count: int = N1, reading: float = W1) -> PolytopeLotItem:
    """Return the one-component group of the tests.

    Args:
        count: Number of items.
        reading: Standard deviation of the reading error.

    Returns:
        Tolerance [9, 11] and acceptance [9.2, 10.8] around the mean 10.

    References:
        [EQ-MEAS-CONF-140]. No mathematical equation is evaluated.

    """
    return PolytopeLotItem(
        Polyhedron.box([9.0], [11.0]),
        Polyhedron.box([9.2], [10.8]),
        (10.0,),
        ((S1 * S1,),),
        ((reading * reading,),),
        count=count,
    )


def simpson(f, lo: float, hi: float, panels: int) -> float:
    """Return the composite Simpson rule of ``f`` on ``[lo, hi]``.

    Args:
        f: Function of one variable.
        lo: Lower limit.
        hi: Upper limit.
        panels: Even number of panels.

    Returns:
        The Simpson approximation of the integral.

    References:
        [EQ-MEAS-CONF-141]. No mathematical equation of the registry is
        evaluated.

    """
    h = (hi - lo) / panels
    total = f(lo) + f(hi)
    for i in range(1, panels):
        total += (4.0 if i % 2 else 2.0) * f(lo + i * h)
    return total * h / 3.0


def normal_pdf(x: float, sd: float) -> float:
    """Return the density of ``N(0, sd^2)``.

    Args:
        x: Point.
        sd: Standard deviation.

    Returns:
        The density.

    References:
        [EQ-MEAS-CONF-141]. No mathematical equation of the registry is
        evaluated.

    """
    return math.exp(-0.5 * (x / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))


def one_dim_terms(t: float, a: float, sq: float, se: float):
    """Return ``pa(u)`` and ``pj(u)`` of a centred interval pair.

    Args:
        t: Tolerance half width.
        a: Acceptance half width.
        sq: Variance of the true value.
        se: Variance of the reading error.

    Returns:
        Functions of the shared error ``u`` for ``P(q + e in [-a - u, a - u])``
        and ``P(|q| <= t, q + e + u in [-a, a])``.

    References:
        [EQ-MEAS-CONF-140]. No mathematical equation of the registry is
        evaluated.

    """
    sy, sqs, ses = math.sqrt(sq + se), math.sqrt(sq), math.sqrt(se)

    def pa(u: float) -> float:
        """Return ``pa(u)``.

        References:
            [EQ-MEAS-CONF-140].

        """
        return _PHI((a - u) / sy) - _PHI((-a - u) / sy)

    def pj(u: float) -> float:
        """Return ``pj(u)``.

        References:
            [EQ-MEAS-CONF-140].

        """

        def inner(q: float) -> float:
            """Return the integrand over the true value.

            References:
                [EQ-MEAS-CONF-140].

            """
            return normal_pdf(q, sqs) * (
                _PHI((a - u - q) / ses) - _PHI((-a - u - q) / ses)
            )

        return simpson(inner, -t, t, 240)

    return pa, pj


def rotated_item(
    angle: float, t: tuple[float, float], a: tuple[float, float], sq, se, n: int
) -> PolytopeLotItem:
    """Return an item with boxes rotated by ``angle`` about the mean.

    Args:
        angle: Rotation angle.
        t: Tolerance half widths along the rotated axes.
        a: Acceptance half widths along the rotated axes.
        sq: Variances of the true value along the rotated axes.
        se: Variances of the reading error along the rotated axes.
        n: Number of items.

    Returns:
        The item with mean ``(1, -0.5)`` and covariances ``R diag R'``.

    References:
        [EQ-MEAS-CONF-140]. No mathematical equation is evaluated.

    """
    c, s = math.cos(angle), math.sin(angle)
    axes = ((c, s), (-s, c))
    mu = (1.0, -0.5)

    def region(half: tuple[float, float]) -> Polyhedron:
        """Return the rotated box with the given half widths.

        References:
            [EQ-MEAS-CONF-140].

        """
        rows, offs = [], []
        for r, h in zip(axes, half, strict=True):
            centre = r[0] * mu[0] + r[1] * mu[1]
            rows += [r, (-r[0], -r[1])]
            offs += [h + centre, h - centre]
        return Polyhedron(tuple(rows), tuple(offs))

    return PolytopeLotItem(
        region(t),
        region(a),
        mu,
        rotated_matrix(axes, sq),
        rotated_matrix(axes, se),
        count=n,
    )


def rotated_matrix(axes, variances) -> tuple[tuple[float, float], ...]:
    """Return ``sum_i v_i r_i r_i'`` for axes ``r_i``.

    Args:
        axes: The two orthonormal axes.
        variances: The two variances.

    Returns:
        The 2 by 2 covariance matrix.

    References:
        [EQ-MEAS-CONF-140]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(
            sum(v * r[i] * r[j] for r, v in zip(axes, variances, strict=True))
            for j in range(2)
        )
        for i in range(2)
    )


def offcentre_terms(m: float, tol, acc, sq: float, se: float):
    """Return ``pa(u)`` and ``pj(u)`` of an off-centre interval pair.

    Args:
        m: Mean of the true value.
        tol: Tolerance interval ``(lower, upper)``.
        acc: Acceptance interval ``(lower, upper)``.
        sq: Variance of the true value.
        se: Variance of the reading error.

    Returns:
        Functions of the shared error ``u`` for ``P(q + e + u in acc)`` and
        ``P(q in tol, q + e + u in acc)``.

    References:
        [EQ-MEAS-CONF-140]. No mathematical equation of the registry is
        evaluated.

    """
    sy, sqs, ses = math.sqrt(sq + se), math.sqrt(sq), math.sqrt(se)

    def pa(u: float) -> float:
        """Return ``pa(u)``.

        References:
            [EQ-MEAS-CONF-140].

        """
        return _PHI((acc[1] - u - m) / sy) - _PHI((acc[0] - u - m) / sy)

    def pj(u: float) -> float:
        """Return ``pj(u)``.

        References:
            [EQ-MEAS-CONF-140].

        """

        def inner(q: float) -> float:
            """Return the integrand over the true value.

            References:
                [EQ-MEAS-CONF-140].

            """
            return normal_pdf(q - m, sqs) * (
                _PHI((acc[1] - u - q) / ses) - _PHI((acc[0] - u - q) / ses)
            )

        return simpson(inner, tol[0], tol[1], 240)

    return pa, pj


def windows(got: SharedErrorPolytopeLotRisks) -> dict[str, float]:
    """Return the test window of each quantity from the reported errors.

    Args:
        got: A result of the shared-error routine.

    Returns:
        ``4 * lattice error + 2 * quadrature error + 1e-6`` for the
        acceptance probability, the joint probability, the conformity
        probability and the two risks; the floor of 1e-6 is the largest
        disagreement measured with the closed forms of these cases when both
        reported errors were below it.

    References:
        [EQ-MEAS-CONF-141]. No mathematical equation is evaluated.

    """
    floor = 1e-6
    return {
        "acc": 4 * got.error_accept + 2 * got.quadrature_error_accept + floor,
        "joint": 4 * got.error_joint + 2 * got.quadrature_error_joint + floor,
        "conf": 4 * got.error_conform + floor,
        "consumer": 4 * got.error_consumer + 2 * got.quadrature_error_consumer + floor,
        "producer": 4 * got.error_producer + 2 * got.quadrature_error_producer + floor,
    }


def assert_rotated(
    case: unittest.TestCase,
    got: SharedErrorPolytopeLotRisks,
    exact: tuple[float, float, float],
    shortcut_accept: float,
) -> None:
    """Compare a result with the exact probabilities and exclude the shortcut.

    Args:
        case: The test case that reports failures.
        got: The result of the routine.
        exact: Exact ``P(accept)``, ``P(accept and conform)`` and
            ``P(conform)``.
        shortcut_accept: ``P(accept)`` of independent items with the shared
            variance added to the reading error.

    References:
        [EQ-MEAS-CONF-141]. No mathematical equation is evaluated.

    """
    p_acc, p_joint, p_conf = exact
    w = windows(got)
    case.assertAlmostEqual(got.probability_accept, p_acc, delta=w["acc"])
    case.assertAlmostEqual(got.accept_and_all_conforming, p_joint, delta=w["joint"])
    case.assertAlmostEqual(got.probability_all_conforming, p_conf, delta=w["conf"])
    case.assertAlmostEqual(got.consumer_risk, p_acc - p_joint, delta=w["consumer"])
    case.assertAlmostEqual(got.producer_risk, p_conf - p_joint, delta=w["producer"])
    case.assertGreater(abs(shortcut_accept - p_acc), w["acc"])


class ShapesCase(unittest.TestCase):
    """Check the result type and the rank-zero delegation."""

    def test_zero_shared_error_equals_polytope_lot_risks_exactly(self) -> None:
        """A zero ``Sigma_u`` returns the independent-item result unchanged."""
        tri = Polyhedron(((-1.0, 0.0), (0.0, -1.0), (1.0, 1.0)), (0.0, 0.0, 2.0))
        wide = Polyhedron(((-1.0, 0.0), (0.0, -1.0), (1.0, 1.0)), (0.2, 0.2, 2.4))
        group = PolytopeLotItem(
            tri,
            wide,
            (0.7, 0.6),
            ((0.09, 0.03), (0.03, 0.09)),
            ((0.02, 0.005), (0.005, 0.03)),
            count=3,
        )
        base = polytope_lot_risks([group], lattice_copies=_COPIES)
        got = polytope_lot_risks_shared_error(
            [group], ((0.0, 0.0), (0.0, 0.0)), lattice_copies=_COPIES
        )
        self.assertIsInstance(got, SharedErrorPolytopeLotRisks)
        for name in (
            "consumer_risk",
            "producer_risk",
            "probability_accept",
            "probability_all_conforming",
            "accept_and_all_conforming",
            "conditional_consumer_risk",
            "error_accept",
            "error_conform",
            "error_joint",
            "error_consumer",
            "error_producer",
            "items",
            "groups",
        ):
            self.assertEqual(getattr(got, name), getattr(base, name), name)
        self.assertEqual((got.order, got.rank, got.nodes), (0, 0, 1))
        self.assertEqual(
            (got.quadrature_error_accept, got.quadrature_error_consumer), (0.0, 0.0)
        )

    def test_rank_decision_and_threshold(self) -> None:
        """A zero matrix has rank 0 and a tiny one on its own scale rank 1."""
        group = item_1d()
        base = polytope_lot_risks([group], lattice_copies=_COPIES)
        tiny = polytope_lot_risks_shared_error(
            [group], ((1e-14,),), order=2, lattice_copies=_COPIES
        )
        self.assertEqual(tiny.rank, 1)
        zero = polytope_lot_risks_shared_error(
            [group], ((0.0,),), lattice_copies=_COPIES
        )
        self.assertEqual(zero.rank, 0)
        self.assertAlmostEqual(tiny.consumer_risk, base.consumer_risk, delta=1e-10)


class OneComponentCase(unittest.TestCase):
    """One component against the independent routine and a high order."""

    @classmethod
    def setUpClass(cls) -> None:
        """Compute the orders 3 and 8 once."""
        cls.group = item_1d()
        cls.low = polytope_lot_risks_shared_error(
            [cls.group], ((U1 * U1,),), order=3, lattice_copies=_COPIES
        )
        cls.high = polytope_lot_risks_shared_error(
            [cls.group], ((U1 * U1,),), order=8, lattice_copies=_COPIES
        )
        cls.ref = lot_risks_common_error(
            N1,
            10.0,
            S1,
            normal_error(W1),
            normal_error(U1),
            lower=9.0,
            upper=11.0,
            accept_lower=9.2,
            accept_upper=10.8,
        )

    def test_interval_regions_equal_lot_risks_common_error(self) -> None:
        """Order 8 matches the panel rule of ``lot_risks_common_error``."""
        r, ref = self.high, self.ref
        pairs = (
            (r.consumer_risk, ref.consumer_risk),
            (r.producer_risk, ref.producer_risk),
            (r.probability_accept, ref.probability_accept),
            (r.accept_and_all_conforming, ref.accept_and_all_conforming),
            (r.probability_all_conforming, ref.probability_all_conforming),
        )
        for got, want in pairs:
            self.assertAlmostEqual(got, want, delta=1e-7)
        self.assertEqual((r.order, r.rank, r.nodes), (8, 1, 8))
        # the shared error matters: variance added to the reading error is not it
        added = polytope_lot_risks(
            [item_1d(reading=math.hypot(W1, U1))], lattice_copies=_COPIES
        )
        self.assertGreater(abs(added.consumer_risk - ref.consumer_risk), 5e-4)
        self.assertGreater(abs(added.probability_accept - ref.probability_accept), 4e-3)

    def test_quadrature_error_estimate_against_much_higher_order(self) -> None:
        """The order 3 estimate is above its true error and order 8 is small."""
        low, high = self.low, self.high
        true_consumer = abs(low.consumer_risk - high.consumer_risk)
        true_accept = abs(low.probability_accept - high.probability_accept)
        self.assertGreater(true_consumer, 1e-4)
        self.assertGreaterEqual(low.quadrature_error_consumer, true_consumer)
        self.assertGreaterEqual(low.quadrature_error_accept, true_accept)
        self.assertLess(low.quadrature_error_consumer, 20.0 * true_consumer)
        self.assertLess(high.quadrature_error_consumer, 1e-6)
        self.assertLess(high.quadrature_error_accept, 1e-6)
        self.assertLess(high.quadrature_error_joint, 1e-6)
        self.assertLess(high.quadrature_error_producer, 1e-6)
        self.assertGreater(high.quadrature_error_joint, 0.0)
        # the lattice error is reported next to it and is of the stated size
        self.assertGreater(high.error_joint, 0.0)
        self.assertLess(high.error_consumer, 1e-6)
        self.assertEqual(high.error_consumer, high.error_accept + high.error_joint)
        self.assertEqual(high.error_producer, high.error_conform + high.error_joint)

    def test_probability_of_conformity_does_not_depend_on_shared_error(self) -> None:
        """``P(conform)`` is the power of the single-item probability."""
        pc = _PHI(1.0 / S1) - _PHI(-1.0 / S1)
        self.assertAlmostEqual(
            self.high.probability_all_conforming, pc**N1, delta=1e-12
        )
        self.assertAlmostEqual(
            self.low.probability_all_conforming,
            self.high.probability_all_conforming,
            delta=1e-15,
        )

    def test_simulation_of_whole_lots_within_four_mcse(self) -> None:
        """Seeded lots with one shared error agree within four MCSE."""
        rng = random.Random(20261203)
        runs = 25000
        counts = [0, 0, 0]
        for _ in range(runs):
            u = rng.gauss(0.0, U1)
            accept = conform = True
            for _ in range(N1):
                q = rng.gauss(10.0, S1)
                y = q + rng.gauss(0.0, W1) + u
                accept = accept and 9.2 <= y <= 10.8
                conform = conform and 9.0 <= q <= 11.0
            counts[0] += accept
            counts[1] += conform
            counts[2] += accept and not conform
        r = self.high
        targets = (r.probability_accept, r.probability_all_conforming, r.consumer_risk)
        for count, target in zip(counts, targets, strict=True):
            p = count / runs
            mcse = math.sqrt(target * (1.0 - target) / runs)
            self.assertLess(abs(p - target), 4.0 * mcse)


class RotatedBoxesCase(unittest.TestCase):
    """Rotated boxes in two components against one-dimensional terms."""

    def test_shared_error_along_an_arbitrary_direction(self) -> None:
        """A rank one ``Sigma_u`` at 0.4 rad, items at 0.6 rad, order 5."""
        angle, theta, n, v = 0.6, 0.4, 3, 0.12**2
        t, a = (0.7, 0.6), (0.85, 0.75)
        sq, se = (0.3**2, 0.3**2), (0.15**2, 0.2**2)
        group = rotated_item(angle, t, a, sq, se, n)
        d = (math.cos(theta), math.sin(theta))
        got = polytope_lot_risks_shared_error(
            [group],
            ((v * d[0] * d[0], v * d[0] * d[1]), (v * d[0] * d[1], v * d[1] * d[1])),
            order=5,
            lattice_copies=_COPIES,
        )
        c, s = math.cos(angle), math.sin(angle)
        gains = (c * d[0] + s * d[1], -s * d[0] + c * d[1])
        terms = [one_dim_terms(t[i], a[i], sq[i], se[i]) for i in range(2)]

        def accept(x: float) -> float:
            """Return ``prod_i pa_i(g_i x)^n``."""
            return (terms[0][0](gains[0] * x) * terms[1][0](gains[1] * x)) ** n

        def joint(x: float) -> float:
            """Return ``prod_i pj_i(g_i x)^n``."""
            return (terms[0][1](gains[0] * x) * terms[1][1](gains[1] * x)) ** n

        sd = math.sqrt(v)

        def expect(f) -> float:
            """Return ``E[f(sd Z)]``."""
            return simpson(lambda z: normal_pdf(z, 1.0) * f(sd * z), -9.0, 9.0, 120)

        p_acc, p_joint = expect(accept), expect(joint)
        p_conf = math.prod(
            (_PHI(t[i] / math.sqrt(sq[i])) * 2.0 - 1.0) for i in range(2)
        )
        p_conf **= n
        added = polytope_lot_risks(
            [
                PolytopeLotItem(
                    group.tolerance,
                    group.acceptance,
                    group.prior_mean,
                    group.prior_covariance,
                    tuple(
                        tuple(
                            group.error_covariance[i][j] + v * d[i] * d[j]
                            for j in range(2)
                        )
                        for i in range(2)
                    ),
                    count=n,
                )
            ],
            lattice_copies=_COPIES,
        )
        assert_rotated(self, got, (p_acc, p_joint, p_conf), added.probability_accept)
        self.assertGreater(got.consumer_risk, 5e-3)
        self.assertGreater(got.producer_risk, 5e-2)
        self.assertEqual((got.rank, got.nodes), (1, 5))

    def test_two_components_of_shared_error_aligned_with_the_items(self) -> None:
        """A full rank ``Sigma_u`` rotated with the boxes, order 4."""
        angle, n = -0.5, 2
        t, a = (0.7, 0.6), (0.85, 0.75)
        sq, se, vu = (0.3**2, 0.3**2), (0.15**2, 0.2**2), (0.15**2, 0.12**2)
        group = rotated_item(angle, t, a, sq, se, n)
        got = polytope_lot_risks_shared_error(
            [group],
            rotated_matrix(
                (
                    (math.cos(angle), math.sin(angle)),
                    (-math.sin(angle), math.cos(angle)),
                ),
                vu,
            ),
            order=4,
            lattice_copies=_COPIES,
        )
        p_acc = p_joint = p_conf = 1.0
        for i in range(2):
            pa, pj = one_dim_terms(t[i], a[i], sq[i], se[i])
            sd = math.sqrt(vu[i])

            def expect(f, sd=sd) -> float:
                """Return ``E[f(sd Z)]``."""
                return simpson(lambda z: normal_pdf(z, 1.0) * f(sd * z), -9.0, 9.0, 120)

            p_acc *= expect(lambda u, pa=pa: pa(u) ** n)
            p_joint *= expect(lambda u, pj=pj: pj(u) ** n)
            p_conf *= (_PHI(t[i] / math.sqrt(sq[i])) * 2.0 - 1.0) ** n
        rows = rotated_matrix(
            ((math.cos(angle), math.sin(angle)), (-math.sin(angle), math.cos(angle))),
            vu,
        )
        added = polytope_lot_risks(
            [
                PolytopeLotItem(
                    group.tolerance,
                    group.acceptance,
                    group.prior_mean,
                    group.prior_covariance,
                    tuple(
                        tuple(
                            group.error_covariance[i][j] + rows[i][j] for j in range(2)
                        )
                        for i in range(2)
                    ),
                    count=n,
                )
            ],
            lattice_copies=_COPIES,
        )
        assert_rotated(self, got, (p_acc, p_joint, p_conf), added.probability_accept)
        self.assertGreater(got.consumer_risk, 1e-2)
        self.assertEqual((got.rank, got.nodes), (2, 16))


class TwoGroupsCase(unittest.TestCase):
    """Two off-centre groups share one error, against closed-form terms."""

    def test_two_off_centre_groups_with_a_shared_error(self) -> None:
        """Both groups see the same ``u``; a flipped sign for one is excluded."""
        specs = (
            (10.15, (9.0, 11.0), (9.2, 10.8), 0.25, 0.0625, 2),
            (9.80, (8.9, 10.7), (9.1, 10.4), 0.16, 0.04, 3),
        )
        groups = [
            PolytopeLotItem(
                Polyhedron.box([t[0]], [t[1]]),
                Polyhedron.box([a[0]], [a[1]]),
                (m,),
                ((sq,),),
                ((se,),),
                count=n,
            )
            for m, t, a, sq, se, n in specs
        ]
        got = polytope_lot_risks_shared_error(
            groups, ((U1 * U1,),), order=5, lattice_copies=_COPIES
        )
        terms = [offcentre_terms(m, t, a, sq, se) for m, t, a, sq, se, _ in specs]
        counts = [s[5] for s in specs]

        def expect(index: int, flip: bool) -> float:
            """Return ``E_u[prod_j p_j(+-u)^n_j]`` with ``p`` = ``pa`` or ``pj``."""

            def f(u: float) -> float:
                """Return the lot integrand at ``u``."""
                value = 1.0
                for j, (pair, n) in enumerate(zip(terms, counts, strict=True)):
                    value *= pair[index](-u if flip and j == 1 else u) ** n
                return value

            return simpson(lambda z: normal_pdf(z, 1.0) * f(U1 * z), -9.0, 9.0, 120)

        p_acc, p_joint = expect(0, False), expect(1, False)
        p_conf = 1.0
        for (m, t, _a, sq, _se, _n), n in zip(specs, counts, strict=True):
            p_conf *= (
                _PHI((t[1] - m) / math.sqrt(sq)) - _PHI((t[0] - m) / math.sqrt(sq))
            ) ** n
        w = windows(got)
        self.assertAlmostEqual(got.probability_accept, p_acc, delta=w["acc"])
        self.assertAlmostEqual(got.accept_and_all_conforming, p_joint, delta=w["joint"])
        self.assertAlmostEqual(got.probability_all_conforming, p_conf, delta=w["conf"])
        self.assertAlmostEqual(got.consumer_risk, p_acc - p_joint, delta=w["consumer"])
        self.assertAlmostEqual(got.producer_risk, p_conf - p_joint, delta=w["producer"])
        # the lot with the sign of u flipped for the second group differs
        flipped = expect(0, True)
        self.assertGreater(abs(flipped - p_acc), 5.0 * w["acc"])
        self.assertEqual((got.groups, got.items, got.rank), (2, 5, 1))


class RefusalCase(unittest.TestCase):
    """Check every refusal before any lattice call is needed."""

    def setUp(self) -> None:
        """Build a one-component group and a three-component group."""
        self.one = item_1d()
        self.three = PolytopeLotItem(
            Polyhedron.box([9.0] * 3, [11.0] * 3),
            Polyhedron.box([9.2] * 3, [10.8] * 3),
            (10.0,) * 3,
            tuple(tuple(0.25 if i == j else 0.0 for j in range(3)) for i in range(3)),
            tuple(tuple(0.0625 if i == j else 0.0 for j in range(3)) for i in range(3)),
        )

    def refused(self, items, matrix, **kw) -> None:
        """Assert that the call raises ``ValueError``."""
        with self.assertRaises(ValueError):
            polytope_lot_risks_shared_error(items, matrix, **kw)

    def test_covariance_refusals(self) -> None:
        """A bad ``Sigma_u`` is refused by size, symmetry, sign and value."""
        two = PolytopeLotItem(
            Polyhedron.box([9.0, 9.0], [11.0, 11.0]),
            Polyhedron.box([9.2, 9.2], [10.8, 10.8]),
            (10.0, 10.0),
            ((0.25, 0.0), (0.0, 0.25)),
            ((0.0625, 0.0), (0.0, 0.0625)),
        )
        self.refused([two], ((1.0,),))
        self.refused([two], ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)))
        self.refused([two], ((1.0, 0.5), (0.0, 1.0)))
        self.refused([two], ((1.0, 2.0), (2.0, 1.0)))
        # asymmetry is judged against the scale of the matrix, not against 1
        self.refused([two], ((1e-12, 9e-13), (0.0, 1e-12)))
        self.refused([two], ((1e-8, 9e-13), (0.0, 1e-8)))
        self.refused([two], ((1e12, 9e11), (0.0, 1e12)))
        self.refused([two], ((-1.0, 0.0), (0.0, 1.0)))
        self.refused([two], ((0.0, 1.0), (1.0, 0.0)))
        self.refused([two], ((1.0, 0.0), (0.0, -1e-3)))
        self.refused([self.one], ((math.nan,),))
        self.refused([self.one], ((math.inf,),))
        self.refused([self.one], ((-math.inf,),))
        self.refused([self.one], ((True,),))
        self.refused([self.one], ((10**400,),))
        self.refused([self.one], (("a",),))
        self.refused([self.one], 3.0)
        self.refused([self.one], ())
        self.refused([two], ((1.0, math.nan), (math.nan, 1.0)))

    def test_order_refusals(self) -> None:
        """An order outside 2 to 30 or not an integer is refused."""
        for order in (1, 0, -3, 31, 2.5, True, math.nan):
            self.refused([self.one], ((0.04,),), order=order)

    def test_rank_and_node_count_refusals(self) -> None:
        """A rank above 3 and a rule above 1000 calls are refused."""
        four = PolytopeLotItem(
            Polyhedron.box([9.0] * 4, [11.0] * 4),
            Polyhedron.box([9.2] * 4, [10.8] * 4),
            (10.0,) * 4,
            tuple(tuple(0.25 if i == j else 0.0 for j in range(4)) for i in range(4)),
            tuple(tuple(0.0625 if i == j else 0.0 for j in range(4)) for i in range(4)),
        )
        identity4 = tuple(
            tuple(1.0 if i == j else 0.0 for j in range(4)) for i in range(4)
        )
        self.refused([four], identity4)
        identity3 = tuple(
            tuple(1.0 if i == j else 0.0 for j in range(3)) for i in range(3)
        )
        self.refused([self.three], identity3, order=10)
        with self.assertRaises(ValueError) as caught:
            polytope_lot_risks_shared_error([self.three], identity3, order=11)
        self.assertIn("single-item calls", str(caught.exception))

    def test_group_refusals(self) -> None:
        """An empty lot, a wrong entry and unlike dimensions are refused."""
        self.refused([], ((1.0,),))
        self.refused(["x"], ((1.0,),))
        self.refused([self.one, self.three], ((1.0,),))
        self.refused([self.one], ((0.04,),), lattice_copies=1)
        self.refused([self.one], ((0.04,),), lattice_points=100)

    def test_extreme_variance_is_not_taken_for_zero(self) -> None:
        """A variance near the largest float is a huge shared error, not none."""
        base = polytope_lot_risks([self.one], lattice_copies=_COPIES)
        self.assertGreater(base.probability_accept, 0.5)
        for value in (1e300, 1.7e308):
            r = polytope_lot_risks_shared_error(
                [self.one], ((value,),), order=2, lattice_copies=_COPIES
            )
            self.assertEqual(r.rank, 1)
            self.assertLess(r.probability_accept, 1e-12)
            self.assertLess(abs(r.consumer_risk), 1e-12)

    def test_call_budget_counts_the_groups(self) -> None:
        """Seventeen groups at order 30 need 1003 calls and are refused."""
        with self.assertRaises(ValueError) as caught:
            polytope_lot_risks_shared_error(
                [self.one] * 17, ((0.04,),), order=30, lattice_copies=_COPIES
            )
        self.assertIn("1003 single-item calls", str(caught.exception))
        self.assertIn("17 groups", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
