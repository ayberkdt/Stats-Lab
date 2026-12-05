"""Tests for lot risks of polytope regions with a lot effect on the true values.

No roadmap fixture covers this module, so no test name carries an ``FX-`` identifier and
no expected number is a stored value. Every expected number is recomputed here by
another route: ``uncertis.engineering.risk.polytope_lot_risks`` (no lot effect),
products of ``statistics.NormalDist`` terms integrated over the lot effect by a Simpson
rule written in this file, and a seeded simulation of whole lots (a check within four
Monte Carlo standard errors, never an expected value). The lattice uses two copies, so
the windows built from the reported lattice and quadrature errors are those of two
copies. One shared direction with a rank above one is not exercised: the components of
the lot effect are checked only through the one-component oracle and the rank and
call-budget refusals.

References:
    [EQ-MEAS-CONF-142], [EQ-MEAS-CONF-131], [REF-JCGM-106-2012].

"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import fields
from statistics import NormalDist

from uncertis.engineering.risk import (
    ExchangeablePolytopeLotRisks,
    Polyhedron,
    PolytopeLotItem,
    polytope_lot_risks,
    polytope_lot_risks_exchangeable,
)

_N = NormalDist()
_PHI = _N.cdf
_COPIES = 2
G1 = 0.3  # standard deviation of the lot effect

# (mean, tolerance, acceptance, process variance, reading variance, count)
SPECS = (
    (10.15, (9.0, 11.0), (9.2, 10.8), 0.25**2, 0.0625, 2),
    (9.80, (8.9, 10.7), (9.1, 10.4), 0.16, 0.04, 3),
)


def group(spec: tuple) -> PolytopeLotItem:
    """Return the one-component group of a specification.

    Args:
        spec: Mean, tolerance, acceptance, variances and count.

    Returns:
        The group.

    References:
        [EQ-MEAS-CONF-142]. No mathematical equation is evaluated.

    """
    m, t, a, sq, se, n = spec
    return PolytopeLotItem(
        Polyhedron.box([t[0]], [t[1]]),
        Polyhedron.box([a[0]], [a[1]]),
        (m,),
        ((sq,),),
        ((se,),),
        count=n,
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
        [EQ-MEAS-CONF-142]. No mathematical equation of the registry is
        evaluated.

    """
    h = (hi - lo) / panels
    total = f(lo) + f(hi)
    for i in range(1, panels):
        total += (4.0 if i % 2 else 2.0) * f(lo + i * h)
    return total * h / 3.0


def terms(spec: tuple, g: float) -> tuple[float, float, float]:
    """Return ``pa``, ``pj`` and ``pc`` of one item given the lot effect ``g``.

    Args:
        spec: Mean, tolerance, acceptance, variances and count.
        g: Value of the lot effect.

    Returns:
        ``P(x + e in A)``, ``P(x in T, x + e in A)`` and ``P(x in T)`` for
        ``x ~ N(m + g, sq)``, from one-dimensional normal terms.

    References:
        [EQ-MEAS-CONF-142]. No mathematical equation of the registry is
        evaluated.

    """
    m, t, a, sq, se, _n = spec
    mean, sqs, ses = m + g, math.sqrt(sq), math.sqrt(se)
    sy = math.sqrt(sq + se)
    pa = _PHI((a[1] - mean) / sy) - _PHI((a[0] - mean) / sy)
    pc = _PHI((t[1] - mean) / sqs) - _PHI((t[0] - mean) / sqs)

    def inner(x: float) -> float:
        """Return the integrand over the true value.

        References:
            [EQ-MEAS-CONF-142].

        """
        dens = math.exp(-0.5 * ((x - mean) / sqs) ** 2) / (sqs * math.sqrt(2 * math.pi))
        return dens * (_PHI((a[1] - x) / ses) - _PHI((a[0] - x) / ses))

    return pa, simpson(inner, t[0], t[1], 200), pc


def oracle(
    specs: tuple,
    sd: float,
    signs: tuple[float, ...] | None = None,
) -> tuple[float, float, float]:
    """Return ``E_g[prod p^n]`` for acceptance, joint and conformity.

    Args:
        specs: Group specifications.
        sd: Standard deviation of the lot effect.
        signs: Optional factor on ``g`` for each group (to flip a sign).

    Returns:
        ``P(accept)``, ``P(accept and conform)`` and ``P(conform)``.

    References:
        [EQ-MEAS-CONF-142]. No mathematical equation of the registry is
        evaluated.

    """
    signs = signs or (1.0,) * len(specs)

    def expect(index: int) -> float:
        """Return the expectation of the product of the ``index`` terms."""

        def f(z: float) -> float:
            """Return the product at the standardised lot effect ``z``."""
            value = 1.0
            for s, sign in zip(specs, signs, strict=True):
                value *= terms(s, sign * sd * z)[index] ** s[5]
            return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) * value

        return simpson(f, -9.0, 9.0, 120)

    return expect(0), expect(1), expect(2)


def windows(r: ExchangeablePolytopeLotRisks) -> dict[str, float]:
    """Return comparison windows from the reported errors.

    Args:
        r: A result.

    Returns:
        Three lattice errors plus two quadrature errors plus ``1e-7`` per
        quantity.

    References:
        [EQ-MEAS-CONF-131]. No mathematical equation of the registry is
        evaluated.

    """
    return {
        "acc": 3 * r.error_accept + 2 * r.quadrature_error_accept + 1e-7,
        "joint": 3 * r.error_joint + 2 * r.quadrature_error_joint + 1e-7,
        "conf": 3 * r.error_conform + 2 * r.quadrature_error_conform + 1e-7,
        "consumer": 3 * r.error_consumer + 2 * r.quadrature_error_consumer + 1e-7,
        "producer": 3 * r.error_producer + 2 * r.quadrature_error_producer + 1e-7,
    }


class ZeroCase(unittest.TestCase):
    """A lot effect of zero variance is the independent-item lot."""

    def test_zero_covariance_equals_polytope_lot_risks_exactly(self) -> None:
        """Every shared field equals that of ``polytope_lot_risks``."""
        groups = [group(s) for s in SPECS]
        base = polytope_lot_risks(groups, lattice_copies=_COPIES)
        got = polytope_lot_risks_exchangeable(groups, ((0.0,),), lattice_copies=_COPIES)
        for f in fields(base):
            self.assertEqual(getattr(got, f.name), getattr(base, f.name), f.name)
        self.assertEqual((got.order, got.rank, got.nodes), (0, 0, 1))
        self.assertEqual(got.quadrature_error_conform, 0.0)


class OneComponentCase(unittest.TestCase):
    """One component, interval regions, against products of normal terms."""

    @classmethod
    def setUpClass(cls) -> None:
        """Evaluate one group and the two off-centre groups once."""
        cls.one = polytope_lot_risks_exchangeable(
            [group(SPECS[0])], ((G1 * G1,),), order=5, lattice_copies=_COPIES
        )
        cls.two = polytope_lot_risks_exchangeable(
            [group(s) for s in SPECS], ((G1 * G1,),), order=9, lattice_copies=_COPIES
        )

    def check(self, got, specs, signs=None) -> None:
        """Compare all five quantities with the oracle inside the windows."""
        acc, joint, conf = oracle(specs, G1, signs)
        w = windows(got)
        self.assertAlmostEqual(got.probability_accept, acc, delta=w["acc"])
        self.assertAlmostEqual(got.accept_and_all_conforming, joint, delta=w["joint"])
        self.assertAlmostEqual(got.probability_all_conforming, conf, delta=w["conf"])
        self.assertAlmostEqual(got.consumer_risk, acc - joint, delta=w["consumer"])
        self.assertAlmostEqual(got.producer_risk, conf - joint, delta=w["producer"])

    def test_one_group_against_independent_quadrature(self) -> None:
        """A single group of two items agrees with the oracle."""
        self.check(self.one, SPECS[:1])
        self.assertEqual((self.one.rank, self.one.nodes, self.one.items), (1, 5, 2))

    def test_conformity_depends_on_the_lot_effect(self) -> None:
        """``P(conform)`` differs from the independent-item product."""
        base = polytope_lot_risks([group(SPECS[0])], lattice_copies=_COPIES)
        self.assertGreater(
            abs(self.one.probability_all_conforming - base.probability_all_conforming),
            5 * windows(self.one)["conf"],
        )

    def test_two_off_centre_groups_and_flipped_sign(self) -> None:
        """Two groups see the same ``g``; a flipped sign for one is excluded."""
        self.check(self.two, SPECS)
        w = windows(self.two)
        acc, joint, conf = oracle(SPECS, G1, (1.0, -1.0))
        straight = oracle(SPECS, G1)
        self.assertGreater(abs(acc - straight[0]), 5 * w["acc"])
        self.assertGreater(abs(joint - straight[1]), 5 * w["joint"])
        # the second group is centred in its tolerance, so ``P(conform)`` is
        # even in ``g`` for it and a flipped sign cannot change that quantity
        self.assertAlmostEqual(conf, straight[2], delta=1e-12)
        self.assertEqual((self.two.groups, self.two.items), (2, 5))

    def test_ignoring_the_lot_effect_gives_other_risks(self) -> None:
        """Adding ``Sigma_g`` to the process variance of independent items differs."""
        wide = []
        for m, t, a, sq, se, n in SPECS:
            wide.append(group((m, t, a, sq + G1 * G1, se, n)))
        indep = polytope_lot_risks(wide, lattice_copies=_COPIES)
        self.assertGreater(
            abs(indep.consumer_risk - self.two.consumer_risk),
            5 * windows(self.two)["consumer"],
        )

    def test_quadrature_error_estimate_against_much_higher_order(self) -> None:
        """Order 5 is within twice its reported difference of order 12."""
        groups = [group(s) for s in SPECS]
        low = polytope_lot_risks_exchangeable(
            groups, ((G1 * G1,),), order=5, lattice_copies=_COPIES
        )
        high = polytope_lot_risks_exchangeable(
            groups, ((G1 * G1,),), order=12, lattice_copies=_COPIES
        )
        pairs = (
            ("probability_accept", "quadrature_error_accept"),
            ("probability_all_conforming", "quadrature_error_conform"),
            ("accept_and_all_conforming", "quadrature_error_joint"),
        )
        for name, err in pairs:
            gap = abs(getattr(low, name) - getattr(high, name))
            self.assertLess(gap, 2 * getattr(low, err) + 1e-7, name)
            self.assertGreater(getattr(low, err), 1e-4, name)

    def test_simulation_of_whole_lots_within_four_mcse(self) -> None:
        """Seeded lots with one lot effect agree within four MCSE."""
        rng = random.Random(20261203)
        runs = 25000
        counts = [0, 0, 0]
        for _ in range(runs):
            g = rng.gauss(0.0, G1)
            accept = conform = True
            for m, t, a, sq, se, n in SPECS:
                for _ in range(n):
                    x = m + g + rng.gauss(0.0, math.sqrt(sq))
                    y = x + rng.gauss(0.0, math.sqrt(se))
                    accept = accept and a[0] <= y <= a[1]
                    conform = conform and t[0] <= x <= t[1]
            counts[0] += accept
            counts[1] += conform
            counts[2] += accept and not conform
        r = self.two
        targets = (r.probability_accept, r.probability_all_conforming, r.consumer_risk)
        for count, target in zip(counts, targets, strict=True):
            p = count / runs
            mcse = math.sqrt(target * (1.0 - target) / runs)
            self.assertLess(abs(p - target), 4.0 * mcse)


class RefusalCase(unittest.TestCase):
    """Check every refusal."""

    def setUp(self) -> None:
        """Build a one-component and a three-component group."""
        self.one = group(SPECS[0])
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
            polytope_lot_risks_exchangeable(items, matrix, **kw)

    def test_covariance_refusals(self) -> None:
        """A bad ``Sigma_g`` is refused by size, symmetry, sign and value."""
        for bad in (
            ((math.nan,),),
            ((math.inf,),),
            ((-math.inf,),),
            ((True,),),
            ((10**400,),),
            (("a",),),
            ((-1.0,),),
            (),
            3.0,
            ((1.0, 0.0), (0.0, 1.0)),
        ):
            self.refused([self.one], bad)

    def test_covariance_message_names_lot_covariance(self) -> None:
        """A refused matrix is reported under the name of this argument."""
        for bad in (((math.nan,),), ((-1.0,),), ((1.0, 0.0), (0.0, 1.0))):
            with self.assertRaisesRegex(ValueError, "lot_covariance"):
                polytope_lot_risks_exchangeable([self.one], bad)

    def test_order_group_and_lattice_refusals(self) -> None:
        """Bad orders, empty lots, unlike dimensions and lattices are refused."""
        for order in (1, 0, 31, 2.5, True, math.nan):
            self.refused([self.one], ((0.04,),), order=order)
        self.refused([], ((1.0,),))
        self.refused(["x"], ((1.0,),))
        self.refused([self.one, self.three], ((1.0,),))
        self.refused([self.one], ((0.04,),), lattice_copies=1)
        self.refused([self.one], ((0.04,),), lattice_points=100)

    def test_rank_and_call_budget_refusals(self) -> None:
        """A rank above 3 and a rule above 1000 calls are refused."""
        identity3 = tuple(
            tuple(1.0 if i == j else 0.0 for j in range(3)) for i in range(3)
        )
        self.refused([self.three], identity3, order=10)
        with self.assertRaises(ValueError) as caught:
            polytope_lot_risks_exchangeable([self.one] * 17, ((0.04,),), order=30)
        self.assertIn("1003 single-item calls", str(caught.exception))
        four = PolytopeLotItem(
            Polyhedron.box([9.0] * 4, [11.0] * 4),
            Polyhedron.box([9.2] * 4, [10.8] * 4),
            (10.0,) * 4,
            tuple(tuple(0.25 if i == j else 0.0 for j in range(4)) for i in range(4)),
            tuple(tuple(0.0625 if i == j else 0.0 for j in range(4)) for i in range(4)),
        )
        self.refused(
            [four], tuple(tuple(float(i == j) for j in range(4)) for i in range(4))
        )


if __name__ == "__main__":
    unittest.main()
