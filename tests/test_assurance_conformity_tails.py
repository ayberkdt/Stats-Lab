"""Conformity probabilities and specific risks far in the tail of the normal law.

A risk is the probability of the complement of a region whose probability is
close to one. These tests compare the library with the exact values of the
normal law evaluated at 60 digits, on a grid of limits from 3 to 35 standard
deviations, for the scalar, the rectangular, the box and the ellipsoidal
cases.
"""

from __future__ import annotations

import math
import unittest

from uncertis.engineering.risk.conformity.scalar import (
    ConformityDecision,
    conformance_probability,
    decide_conformity,
)
from uncertis.engineering.risk.conformity.two_sided import (
    capability_conformance_probability,
    inspection_outcomes,
)
from uncertis.engineering.risk.regions.bivariate import (
    ConvexPolygon,
    region_specific_risk,
)
from uncertis.engineering.risk.regions.ellipsoid import (
    Ellipsoid,
    ellipsoid_specific_risk,
)
from uncertis.engineering.risk.regions.polyhedron import (
    Polyhedron,
    polyhedron_specific_risk,
)

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

_REFERENCE_DIGITS = 60


def setUpModule() -> None:
    """Set the reference precision again when the tests of this module start.

    The precision is one setting of the process, and a module that ran
    earlier may have changed it since this one was imported.
    """
    mpmath.mp.dps = _REFERENCE_DIGITS


mpmath.mp.dps = _REFERENCE_DIGITS

_Z_GRID = (3.0, 5.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 35.0)
_MEANS = (0.0, 100.0)
_SDS = (1e-3, 1.0, 1e3)
_TOL = 1e-10


def _phi(z: object) -> mpmath.mpf:
    """Return the standard normal distribution function at 60 digits."""
    return mpmath.ncdf(z)


def _exact_split(
    mean: float, sd: float, lower: float | None, upper: float | None
) -> tuple[mpmath.mpf, mpmath.mpf]:
    """Return ``(P(inside), P(outside))`` for the float limits, at 60 digits."""
    m, s = mpmath.mpf(mean), mpmath.mpf(sd)
    zl = -mpmath.inf if lower is None else (mpmath.mpf(lower) - m) / s
    zh = mpmath.inf if upper is None else (mpmath.mpf(upper) - m) / s
    outside = _phi(zl) + _phi(-zh)
    if zl >= 0:
        inside = _phi(-zl) - _phi(-zh)
    elif zh <= 0:
        inside = _phi(zh) - _phi(zl)
    else:
        inside = 1 - outside
    return inside, outside


def _rel(observed: float, exact: object) -> float:
    """Return the relative error of a float against an exact value."""
    e = mpmath.mpf(exact)
    return float(abs(mpmath.mpf(observed) - e) / abs(e))


class ScalarTailTests(unittest.TestCase):
    """The scalar conformance probability and the decision's specific risk."""

    def test_probability_of_far_band_and_one_sided_tails(self) -> None:
        """Probabilities of tail events match the exact values on the grid."""
        for m in _MEANS:
            for s in _SDS:
                for z in _Z_GRID:
                    cases = (
                        (m + z * s, m + (z + 0.5) * s),
                        (None, m - z * s),
                        (m + z * s, None),
                    )
                    for lo, hi in cases:
                        with self.subTest(m=m, s=s, z=z, lo=lo, hi=hi):
                            got = conformance_probability(m, s, lower=lo, upper=hi)
                            exact, _ = _exact_split(m, s, lo, hi)
                            self.assertLessEqual(_rel(got, exact), _TOL)

    def test_specific_risk_of_accepting_two_sided_and_one_sided(self) -> None:
        """The accept branch reports the complement without cancellation."""
        for m in _MEANS:
            for s in _SDS:
                for z in _Z_GRID:
                    for lo, hi in ((m - z * s, m + z * s), (None, m + z * s)):
                        with self.subTest(m=m, s=s, z=z, lo=lo):
                            r = decide_conformity(
                                m,
                                s,
                                lower=lo,
                                upper=hi,
                                accept_threshold=0.95,
                                reject_threshold=0.05,
                            )
                            self.assertIs(r.decision, ConformityDecision.ACCEPT)
                            _, outside = _exact_split(m, s, lo, hi)
                            assert r.specific_risk is not None
                            self.assertLessEqual(_rel(r.specific_risk, outside), _TOL)

    def test_specific_risk_of_rejecting_is_the_tail_probability(self) -> None:
        """The reject branch reports the probability of the far band."""
        for z in _Z_GRID:
            with self.subTest(z=z):
                r = decide_conformity(
                    0.0,
                    1.0,
                    lower=z,
                    upper=z + 0.5,
                    accept_threshold=0.95,
                    reject_threshold=0.05,
                )
                self.assertIs(r.decision, ConformityDecision.REJECT)
                exact, _ = _exact_split(0.0, 1.0, z, z + 0.5)
                assert r.specific_risk is not None
                self.assertLessEqual(_rel(r.specific_risk, exact), _TOL)

    def test_named_failures(self) -> None:
        """The values reported as wrong before the fix are now exact."""
        got = conformance_probability(0.0, 1.0, lower=10.0, upper=10.5)
        self.assertLessEqual(_rel(got, _exact_split(0.0, 1.0, 10.0, 10.5)[0]), _TOL)
        self.assertGreater(got, 0.0)
        r = decide_conformity(
            0.0,
            1.0,
            lower=-10.0,
            upper=10.0,
            accept_threshold=0.95,
            reject_threshold=0.05,
        )
        assert r.specific_risk is not None
        self.assertLessEqual(_rel(r.specific_risk, 2 * _phi(-10)), _TOL)

    def test_boundary_behaviour_is_unchanged(self) -> None:
        """Zero spread, a mean on a limit and infinite limits keep their values."""
        self.assertEqual(conformance_probability(1.0, 0.0, lower=1.0, upper=2.0), 1.0)
        self.assertEqual(conformance_probability(3.0, 0.0, lower=1.0, upper=2.0), 0.0)
        self.assertAlmostEqual(
            conformance_probability(1.0, 2.0, lower=1.0), 0.5, delta=1e-15
        )
        self.assertAlmostEqual(
            conformance_probability(1.0, 2.0, upper=1.0), 0.5, delta=1e-15
        )
        self.assertAlmostEqual(
            conformance_probability(0.0, 1.0, upper=40.0), 1.0, delta=1e-15
        )
        self.assertAlmostEqual(
            conformance_probability(0.0, 1.0, lower=-40.0), 1.0, delta=1e-15
        )
        r = decide_conformity(
            1.0,
            0.0,
            lower=0.0,
            upper=2.0,
            accept_threshold=0.9,
            reject_threshold=0.1,
        )
        self.assertIs(r.decision, ConformityDecision.ACCEPT)
        self.assertEqual(r.specific_risk, 0.0)


class CapabilityTailTests(unittest.TestCase):
    """The conformance probability of expression (14) of JCGM 106."""

    def test_probability_outside_the_interval(self) -> None:
        """The probability for a position far outside the tolerance is exact."""
        for y, cm in ((1.5, 3.0), (2.0, 3.0), (1.2, 3.0), (2.5, 2.0), (-1.0, 3.0)):
            with self.subTest(y=y, cm=cm):
                got = capability_conformance_probability(y, cm)
                a, b = 4 * mpmath.mpf(cm) * (1 - mpmath.mpf(y)), -4 * mpmath.mpf(cm) * y
                lo, hi = (a, b) if a < b else (b, a)
                if lo >= 0:
                    exact = _phi(-lo) - _phi(-hi)
                else:
                    exact = _phi(hi) - _phi(lo)
                self.assertLessEqual(_rel(got, exact), _TOL)

    def test_probability_near_the_centre(self) -> None:
        """A centred position keeps its value."""
        exact = _phi(4 * 3 * 0.5) - _phi(-4 * 3 * 0.5)
        self.assertLessEqual(
            _rel(capability_conformance_probability(0.5, 3.0), exact), 1e-15
        )


class InspectionTailTests(unittest.TestCase):
    """The four outcomes of an inspection with a tight tolerance."""

    def test_nonconforming_cells_sum_to_the_exact_tail(self) -> None:
        """Rejected and accepted nonconforming items add up to the tail mass."""
        for sp, um, limit in ((1.0, 0.5, 6.0), (1.0, 0.5, 8.0), (1.0, 0.25, 7.0)):
            with self.subTest(limit=limit, um=um):
                r = inspection_outcomes(0.0, sp, um, lower=-limit, upper=limit)
                exact = 2 * _phi(-mpmath.mpf(limit) / sp)
                total = r.reject_nonconforming + r.accept_nonconforming
                self.assertLessEqual(_rel(total, exact), 1e-9)


class RectangleTailTests(unittest.TestCase):
    """Specific risks of a rectangular tolerance region with a flat prior."""

    def _exact_risk(
        self, reading: tuple[float, float], half: float, sd: float
    ) -> mpmath.mpf:
        """Return ``1 - prod P_i`` as a sum of tail masses at 60 digits."""
        log_keep = mpmath.mpf(0)
        for y in reading:
            _, out = _exact_split(y, sd, -half, half)
            log_keep += mpmath.log1p(-out)
        return -mpmath.expm1(log_keep)

    def test_consumer_risk_of_a_square(self) -> None:
        """The consumer risk is the complement of the product of the sides."""
        for half in (6.0, 8.0, 10.0, 12.0, 20.0):
            for reading in ((0.0, 0.0), (0.5, -0.25)):
                with self.subTest(half=half, reading=reading):
                    poly = ConvexPolygon.rectangle(-half, half, -half, half)
                    r = region_specific_risk(reading, poly, ((1.0, 0.0), (0.0, 1.0)))
                    exact = self._exact_risk(reading, half, 1.0)
                    self.assertLessEqual(_rel(r.consumer_risk, exact), _TOL)
                    self.assertGreaterEqual(r.risk_resolution, 0.0)

    def test_scale_of_the_law(self) -> None:
        """A different standard deviation per axis is handled."""
        poly = ConvexPolygon.rectangle(-9.0, 9.0, -30.0, 30.0)
        r = region_specific_risk((0.0, 0.0), poly, ((1.0, 0.0), (0.0, 4.0)))
        q1 = 2 * _phi(-mpmath.mpf(9))
        q2 = 2 * _phi(-mpmath.mpf(15))
        exact = -mpmath.expm1(mpmath.log1p(-q1) + mpmath.log1p(-q2))
        self.assertLessEqual(_rel(r.consumer_risk, exact), _TOL)

    def test_correlated_law_reports_its_resolution(self) -> None:
        """A correlated law takes the quadrature path and says what it resolves."""
        poly = ConvexPolygon.rectangle(-3.0, 3.0, -3.0, 3.0)
        r = region_specific_risk((0.0, 0.0), poly, ((1.0, 0.5), (0.5, 1.0)))
        self.assertGreater(r.risk_resolution, 0.0)
        self.assertGreater(r.consumer_risk, 0.0)


class PolyhedronTailTests(unittest.TestCase):
    """Specific risks of a polyhedral tolerance region."""

    def test_box_consumer_risk(self) -> None:
        """A box with a diagonal law uses the product of its sides."""
        for half in (4.0, 6.0, 8.0, 10.0, 12.0):
            with self.subTest(half=half):
                box = Polyhedron.box((-half, -half), (half, half))
                r = polyhedron_specific_risk((0.0, 0.0), box, ((1.0, 0.0), (0.0, 1.0)))
                q = 2 * _phi(-mpmath.mpf(half))
                exact = -mpmath.expm1(2 * mpmath.log1p(-q))
                self.assertLessEqual(_rel(r.consumer_risk, exact), _TOL)

    def test_three_dimensional_box_with_a_free_axis(self) -> None:
        """An axis without faces adds nothing to the risk."""
        box = Polyhedron.box((-8.0, -9.0, -math.inf), (8.0, 9.0, math.inf))
        eye = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        r = polyhedron_specific_risk((0.0, 0.0, 0.0), box, eye)
        q1, q2 = 2 * _phi(-mpmath.mpf(8)), 2 * _phi(-mpmath.mpf(9))
        exact = -mpmath.expm1(mpmath.log1p(-q1) + mpmath.log1p(-q2))
        self.assertLessEqual(_rel(r.consumer_risk, exact), _TOL)

    def test_general_polyhedron_states_its_resolution(self) -> None:
        """A tilted face cannot give the far tail; the result says so."""
        region = Polyhedron(((1.0, 1.0),), (12.0,))
        r = polyhedron_specific_risk((0.0, 0.0), region, ((1.0, 0.0), (0.0, 1.0)))
        exact = _phi(-mpmath.mpf(12) / mpmath.sqrt(2))
        self.assertGreater(r.risk_resolution, 0.0)
        self.assertLessEqual(abs(r.consumer_risk - float(exact)), r.risk_resolution)

    def test_general_polyhedron_ordinary_risk(self) -> None:
        """An ordinary risk of a tilted face stays within its stated resolution."""
        region = Polyhedron(((1.0, 1.0),), (1.0,))
        r = polyhedron_specific_risk((0.0, 0.0), region, ((1.0, 0.0), (0.0, 1.0)))
        exact = _phi(-mpmath.mpf(1) / mpmath.sqrt(2))
        self.assertLessEqual(abs(r.consumer_risk - float(exact)), r.risk_resolution)


class EllipsoidTailTests(unittest.TestCase):
    """The consumer risk of an ellipsoidal tolerance region."""

    def test_centred_disc_far_tail(self) -> None:
        """The chi-square upper tail of two degrees of freedom is exp(-x/2)."""
        for sd in (0.1, 0.05, 0.03):
            with self.subTest(sd=sd):
                region = Ellipsoid((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)), 1.0)
                r = ellipsoid_specific_risk(
                    (0.0, 0.0), region, ((sd * sd, 0.0), (0.0, sd * sd))
                )
                exact = mpmath.e ** (-mpmath.mpf(1) / (2 * mpmath.mpf(sd) ** 2))
                self.assertLessEqual(_rel(r.consumer_risk, exact), 1e-9)
                self.assertLessEqual(r.risk_resolution, 1e-9 * float(exact))

    def test_offset_disc_far_tail(self) -> None:
        """The non-central chi-square upper tail agrees with its Poisson mixture."""
        sd, offset = 0.1, 0.5
        region = Ellipsoid((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)), 1.0)
        r = ellipsoid_specific_risk(
            (offset, 0.0), region, ((sd * sd, 0.0), (0.0, sd * sd))
        )
        lam = mpmath.mpf(offset) ** 2 / mpmath.mpf(sd) ** 2
        x = 1 / mpmath.mpf(sd) ** 2
        exact = mpmath.nsum(
            lambda j: (
                mpmath.e ** (-lam / 2)
                * (lam / 2) ** j
                / mpmath.factorial(j)
                * mpmath.gammainc(1 + j, x / 2, mpmath.inf, regularized=True)
            ),
            [0, mpmath.inf],
        )
        self.assertLessEqual(_rel(r.consumer_risk, exact), 1e-9)

    def test_ball_of_three_components(self) -> None:
        """Three components: the upper tail of a chi-square with 3 degrees."""
        sd = 0.15
        region = Ellipsoid((0.0, 0.0, 0.0), ((1, 0, 0), (0, 1, 0), (0, 0, 1)), 1.0)
        r = ellipsoid_specific_risk(
            (0.0, 0.0, 0.0),
            region,
            ((sd * sd, 0, 0), (0, sd * sd, 0), (0, 0, sd * sd)),
        )
        exact = mpmath.gammainc(
            mpmath.mpf(3) / 2,
            1 / (2 * mpmath.mpf(sd) ** 2),
            mpmath.inf,
            regularized=True,
        )
        self.assertLessEqual(_rel(r.consumer_risk, exact), 1e-9)

    def test_ordinary_risk_keeps_its_value(self) -> None:
        """A risk of order one half is the complement of the probability."""
        region = Ellipsoid((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)), 1.0)
        r = ellipsoid_specific_risk((0.5, 0.0), region, ((1.0, 0.0), (0.0, 1.0)))
        self.assertAlmostEqual(
            r.consumer_risk, 1.0 - r.conform_probability, delta=1e-12
        )


if __name__ == "__main__":
    unittest.main()
