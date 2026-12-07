"""Consumer's risk of a general polyhedron far in the tail of the normal law.

The consumer's risk ``P(q outside T | y)`` of a polyhedron with oblique faces is
the probability of a union of half-spaces. It must keep its relative accuracy
far into the tail, and ``risk_resolution`` must never be smaller than the error
that can be measured. The references are exact normal tails (half-spaces,
strips), the product form of a rotated box, the angle of a wedge whose apex is
the mean, and one-dimensional integrals of the bivariate normal density over
the polygon at 60 digits; none of them calls the library.
"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.engineering.risk.regions.bivariate import (
    ConvexPolygon,
    region_global_risks,
)
from uncertis.engineering.risk.regions.polyhedron import (
    Polyhedron,
    polyhedron_global_risks,
    polyhedron_specific_risk,
)

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

mp = mpmath.mp
_REFERENCE_DIGITS = 60


def setUpModule() -> None:
    """Set the reference precision again when the tests of this module start.

    The precision is one setting of the process, and a module that ran
    earlier may have changed it since this one was imported.
    """
    mp.dps = _REFERENCE_DIGITS


mp.dps = _REFERENCE_DIGITS

_REL_2D = 1e-9
_REL_3D = 1e-10
_NOISE = 1e-13


def _tail(x: object) -> mpmath.mpf:
    """Return the standard normal upper tail ``Q(x)`` at 60 digits."""
    return mpmath.ncdf(-mpmath.mpf(x))


def _standardised(
    normals: tuple[tuple[float, ...], ...],
    offsets: tuple[float, ...],
    mean: tuple[float, ...],
    cov: tuple[tuple[float, ...], ...],
) -> list[tuple[list[mpmath.mpf], mpmath.mpf]]:
    """Return unit normals and offsets ``u'z <= c`` of the standardised law."""
    k = len(mean)
    low = mpmath.cholesky(mpmath.matrix([[mpmath.mpf(v) for v in r] for r in cov]))
    out = []
    for a, b in zip(normals, offsets, strict=True):
        g = [sum(low[i, j] * mpmath.mpf(a[i]) for i in range(j, k)) for j in range(k)]
        h = mpmath.mpf(b) - sum(
            mpmath.mpf(a[i]) * mpmath.mpf(mean[i]) for i in range(k)
        )
        n = mpmath.sqrt(sum(v * v for v in g))
        out.append(([v / n for v in g], h / n))
    return out


def _polygon_risk(faces: list[tuple[list[mpmath.mpf], mpmath.mpf]]) -> mpmath.mpf:
    """Return ``1 - P(inside)`` of a planar polyhedron by a one-dimensional integral.

    For each abscissa the inside is an interval of the second coordinate; the
    integral of ``phi(x) (Phi(hi) - Phi(lo))`` is taken between the abscissae
    of the vertices, where it is smooth. The working precision is 100 digits,
    so that a risk down to ``1e-50`` is a difference with 50 correct digits.
    """
    with mpmath.workdps(100):
        return _polygon_risk_at(faces)


def _polygon_risk_at(faces: list[tuple[list[mpmath.mpf], mpmath.mpf]]) -> mpmath.mpf:
    """Return the planar risk at the working precision in force."""
    zero = mpmath.mpf(10) ** -40
    xlo, xhi = mpmath.mpf(-45), mpmath.mpf(45)
    cuts = {xlo, xhi}
    for i, (u, c) in enumerate(faces):
        if abs(u[1]) < zero:
            x0 = c / u[0]
            if u[0] > 0:
                xhi = min(xhi, x0)
            else:
                xlo = max(xlo, x0)
            continue
        for v, d in faces[i + 1 :]:
            det = u[0] * v[1] - u[1] * v[0]
            if abs(det) > zero:
                cuts.add((c * v[1] - d * u[1]) / det)
    pts = sorted(x for x in cuts if xlo <= x <= xhi) + [xlo, xhi]
    pts = sorted(set(pts))

    def mass(x: mpmath.mpf) -> mpmath.mpf:
        """Return ``phi(x)`` times the second-coordinate mass at ``x``."""
        lo, hi = -mpmath.inf, mpmath.inf
        for u, c in faces:
            if abs(u[1]) < zero:
                continue
            r = (c - u[0] * x) / u[1]
            if u[1] > 0:
                hi = min(hi, r)
            else:
                lo = max(lo, r)
        if hi <= lo:
            return mpmath.mpf(0)
        return mpmath.npdf(x) * (mpmath.ncdf(hi) - mpmath.ncdf(lo))

    inside = mpmath.mpf(0)
    for a, b in zip(pts[:-1], pts[1:], strict=False):
        inside += mpmath.quad(mass, [a, b])
    return 1 - inside


def _case(
    normals: tuple[tuple[float, ...], ...],
    levels: tuple[float, ...],
    mean: tuple[float, ...],
    cov: tuple[tuple[float, ...], ...],
) -> tuple[Polyhedron, tuple[float, ...], tuple[tuple[float, ...], ...]]:
    """Return a polyhedron whose face ``i`` lies ``levels[i]`` deviations out."""
    offs = []
    for a, c in zip(normals, levels, strict=True):
        am = sum(a[i] * mean[i] for i in range(len(a)))
        var = sum(a[i] * cov[i][j] * a[j] for i in range(len(a)) for j in range(len(a)))
        offs.append(am + c * math.sqrt(var))
    return Polyhedron(normals, tuple(offs)), mean, cov


def _agrees(value: float, reference: object, tol: float) -> bool:
    """Return whether ``value`` equals ``reference`` to a relative ``tol``."""
    ref = mpmath.mpf(reference)
    return abs(mpmath.mpf(value) - ref) <= tol * abs(ref)


_I2 = ((1.0, 0.0), (0.0, 1.0))
_C2 = ((2.0, 0.6), (0.6, 1.0))
_I3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_C3 = ((2.0, 0.5, 0.2), (0.5, 1.5, -0.3), (0.2, -0.3, 1.0))
_I4 = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)
_S2 = math.sqrt(0.5)


class _Probe(unittest.TestCase):
    """Shared check of one probe against its reference."""

    def probe(
        self,
        case: tuple[Polyhedron, tuple[float, ...], tuple[tuple[float, ...], ...]],
        reference: object,
        tol: float,
    ) -> None:
        """Compare the consumer's risk, its resolution and the reference."""
        region, mean, cov = case
        r = polyhedron_specific_risk(mean, region, cov)
        ref = mpmath.mpf(reference)
        err = abs(mpmath.mpf(r.consumer_risk) - ref)
        self.assertTrue(
            _agrees(r.consumer_risk, ref, tol),
            f"risk {r.consumer_risk!r} reference {mpmath.nstr(ref, 12)}",
        )
        self.assertLessEqual(
            err,
            mpmath.mpf(r.risk_resolution),
            f"resolution {r.risk_resolution!r} below the error {mpmath.nstr(err, 3)}",
        )


class HalfSpaceTails(_Probe):
    """A single half-space is an exact normal tail."""

    def test_tilted_half_plane_isotropic(self) -> None:
        """``x + y <= c`` has the risk ``Q(c / sqrt 2)``."""
        for c in (3.0, 6.0, 8.0, 10.0, 12.0, 20.0, 30.0, 40.0, 45.0):
            with self.subTest(c=c):
                region = Polyhedron(((1.0, 1.0),), (c,))
                self.probe(
                    (region, (0.0, 0.0), _I2),
                    _tail(mpmath.mpf(c) / mpmath.sqrt(2)),
                    _REL_2D,
                )

    def test_half_plane_correlated_off_centre(self) -> None:
        """A correlated law and a mean away from the centre."""
        for level in (4.0, 7.0, 11.0, 17.0, 25.0):
            with self.subTest(level=level):
                case = _case(((0.7, -1.3),), (level,), (0.4, -0.9), _C2)
                face = _standardised(case[0].normals, case[0].offsets, case[1], _C2)
                self.probe(case, _tail(face[0][1]), _REL_2D)

    def test_half_space_three_dimensions(self) -> None:
        """A half-space in three dimensions with a correlated law."""
        for level in (5.0, 9.0, 14.0, 22.0):
            with self.subTest(level=level):
                case = _case(((0.3, -1.0, 0.8),), (level,), (0.5, 0.1, -0.7), _C3)
                face = _standardised(case[0].normals, case[0].offsets, case[1], _C3)
                self.probe(case, _tail(face[0][1]), _REL_2D)

    def test_strip_is_two_tails(self) -> None:
        """A strip between two parallel faces has the two tails as risk."""
        for lo, hi in ((6.0, 9.0), (8.0, 8.0), (12.0, 20.0)):
            with self.subTest(lo=lo, hi=hi):
                case = _case(((1.0, 2.0), (-1.0, -2.0)), (hi, lo), (0.3, 0.2), _C2)
                faces = _standardised(case[0].normals, case[0].offsets, case[1], _C2)
                self.probe(case, _tail(faces[0][1]) + _tail(faces[1][1]), _REL_2D)


class RotatedBoxTails(_Probe):
    """A rotated box under an isotropic law has the product form."""

    @staticmethod
    def _reference(halves: tuple[float, ...]) -> mpmath.mpf:
        """Return ``1 - prod(1 - 2 Q(L_k))`` evaluated with ``expm1``."""
        return -mpmath.expm1(sum(mpmath.log1p(-2 * _tail(h)) for h in halves))

    def test_rotated_square(self) -> None:
        """A square rotated by 45 degrees."""
        for half in (3.0, 6.0, 8.0, 10.0, 15.0, 25.0, 30.0):
            with self.subTest(half=half):
                s = _S2
                rows = ((s, s), (-s, -s), (s, -s), (-s, s))
                region = Polyhedron(rows, (half,) * 4)
                self.probe(
                    (region, (0.0, 0.0), _I2), self._reference((half, half)), _REL_2D
                )

    def test_rotated_rectangle_other_angle(self) -> None:
        """A rectangle rotated by 0.4 rad with unequal half widths."""
        ca, sa = math.cos(0.4), math.sin(0.4)
        rows = ((ca, sa), (-ca, -sa), (-sa, ca), (sa, -ca))
        for lx, ly in ((5.0, 9.0), (8.0, 12.0), (14.0, 6.0), (20.0, 25.0)):
            with self.subTest(lx=lx, ly=ly):
                region = Polyhedron(rows, (lx, lx, ly, ly))
                self.probe(
                    (region, (0.0, 0.0), _I2), self._reference((lx, ly)), _REL_2D
                )

    def test_rotated_box_three_dimensions(self) -> None:
        """A box rotated in three dimensions; the inner level is a polygon."""
        c, s = math.cos(0.5), math.sin(0.5)
        axes = ((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0))
        rows = []
        for ax in axes:
            rows.append(ax)
            rows.append(tuple(-v for v in ax))
        for halves in ((4.0, 5.0, 6.0), (6.0, 8.0, 7.0), (9.0, 10.0, 12.0)):
            with self.subTest(halves=halves):
                offs = tuple(h for h in halves for _ in range(2))
                region = Polyhedron(tuple(rows), offs)
                self.probe(
                    (region, (0.0, 0.0, 0.0), _I3), self._reference(halves), _REL_3D
                )


class PolygonTails(_Probe):
    """Wedges, triangles and polygons against a planar integral at 60 digits."""

    def _polygon(
        self,
        normals: tuple[tuple[float, ...], ...],
        levels: tuple[float, ...],
        mean: tuple[float, ...],
        cov: tuple[tuple[float, ...], ...],
    ) -> None:
        """Check one polygon under one law."""
        case = _case(normals, levels, mean, cov)
        faces = _standardised(case[0].normals, case[0].offsets, mean, cov)
        self.probe(case, _polygon_risk(faces), _REL_2D)

    def test_wedge_unbounded(self) -> None:
        """An unbounded wedge with the apex far from the mean."""
        for lv in ((6.0, 7.0), (9.0, 12.0), (14.0, 14.0)):
            with self.subTest(levels=lv):
                self._polygon(((1.0, 1.0), (1.0, -0.4)), lv, (0.0, 0.0), _I2)
                self._polygon(((1.0, 1.0), (1.0, -0.4)), lv, (0.3, -0.2), _C2)

    def test_triangle(self) -> None:
        """A triangle around the mean, correlated and isotropic."""
        rows = ((1.0, 0.2), (-0.7, 1.0), (-0.5, -1.1))
        for lv in (
            (5.0, 5.5, 6.0),
            (8.0, 7.0, 9.0),
            (12.0, 12.0, 12.0),
            (13.0, 15.0, 14.0),
        ):
            with self.subTest(levels=lv):
                self._polygon(rows, lv, (0.0, 0.0), _I2)
                self._polygon(rows, lv, (0.4, -0.3), _C2)

    def test_pentagon(self) -> None:
        """A polygon with five faces."""
        rows = tuple(
            (
                math.cos(0.3 + 2.0 * math.pi * j / 5),
                math.sin(0.3 + 2.0 * math.pi * j / 5),
            )
            for j in range(5)
        )
        for lv in ((6.0,) * 5, (9.0, 10.0, 11.0, 12.0, 13.0)):
            with self.subTest(levels=lv):
                self._polygon(rows, lv, (0.0, 0.0), _I2)

    def test_redundant_and_repeated_faces(self) -> None:
        """A face implied by the others and a repeated face change nothing."""
        base = ((1.0, 1.0), (-1.0, 1.0), (0.0, -1.0))
        levels = (7.0, 8.0, 9.0)
        plain = _case(base, levels, (0.0, 0.0), _I2)
        reference = _polygon_risk(
            _standardised(plain[0].normals, plain[0].offsets, (0.0, 0.0), _I2)
        )
        extra = (*base, (1.0, 1.0), (0.2, -1.0))
        self.probe(
            _case(extra, (*levels, 7.0, 30.0), (0.0, 0.0), _I2), reference, _REL_2D
        )
        self.probe(
            _case((*base, (1.0, 1.0)), (*levels, 12.0), (0.0, 0.0), _I2),
            reference,
            _REL_2D,
        )

    def test_wedge_with_the_apex_at_the_mean(self) -> None:
        """A wedge with its apex at the mean has the outside angle over ``2 pi``."""
        for angle in (0.5, 1.0, 2.0, 3.0):
            with self.subTest(angle=angle):
                n1 = (math.sin(angle / 2), -math.cos(angle / 2))
                n2 = (math.sin(angle / 2), math.cos(angle / 2))
                region = Polyhedron((n1, n2), (0.0, 0.0))
                # The inside is the wedge of opening `angle`; the rest is outside.
                reference = 1 - mpmath.mpf(angle) / (2 * mpmath.pi)
                self.probe((region, (0.0, 0.0), _I2), reference, 1e-10)

    def test_random_ordinary_polygons(self) -> None:
        """Seeded polygons with an ordinary risk keep the old absolute accuracy."""
        rng = random.Random(20260901)
        checked = 0
        while checked < 12:
            n = rng.randint(3, 5)
            rows = []
            for _ in range(n):
                t = rng.uniform(0.0, 2.0 * math.pi)
                rows.append((math.cos(t), math.sin(t)))
            levels = tuple(rng.uniform(1.6, 3.5) for _ in range(n))
            case = _case(tuple(rows), levels, (0.2, -0.1), _C2)
            faces = _standardised(case[0].normals, case[0].offsets, case[1], _C2)
            reference = _polygon_risk(faces)
            if not 1e-6 < reference < 0.9:
                continue
            checked += 1
            r = polyhedron_specific_risk(case[1], case[0], _C2)
            self.assertLessEqual(abs(r.consumer_risk - float(reference)), _NOISE)
            self.assertLessEqual(
                abs(mpmath.mpf(r.consumer_risk) - reference), r.risk_resolution
            )


class FourDimensions(unittest.TestCase):
    """Above three dimensions a small risk is reported between two bounds."""

    @staticmethod
    def _box(
        halves: tuple[float, float, float, float],
    ) -> tuple[Polyhedron, mpmath.mpf]:
        """Return a box rotated in two planes and its exact risk."""
        c, s = math.cos(0.5), math.sin(0.5)
        g, h = math.cos(1.1), math.sin(1.1)
        axes = (
            (c, s, 0.0, 0.0),
            (-s, c, 0.0, 0.0),
            (0.0, 0.0, g, h),
            (0.0, 0.0, -h, g),
        )
        rows = []
        for ax in axes:
            rows.append(ax)
            rows.append(tuple(-v for v in ax))
        offs = tuple(v for v in halves for _ in range(2))
        exact = -mpmath.expm1(sum(mpmath.log1p(-2 * _tail(v)) for v in halves))
        return Polyhedron(tuple(rows), offs), exact

    def test_small_risk_lies_between_the_bounds(self) -> None:
        """The value is an upper bound and the resolution reaches the risk."""
        mean = (0.0, 0.0, 0.0, 0.0)
        for halves in (
            (6.0, 6.5, 7.0, 7.5),
            (8.0, 9.0, 10.0, 11.0),
            (12.0, 12.0, 12.0, 12.0),
            (20.0, 21.0, 22.0, 23.0),
        ):
            with self.subTest(halves=halves):
                region, exact = self._box(halves)
                r = polyhedron_specific_risk(mean, region, _I4)
                value = mpmath.mpf(r.consumer_risk)
                self.assertGreaterEqual(value, exact * (1 - mpmath.mpf(10) ** -12))
                self.assertLessEqual(value - exact, mpmath.mpf(r.risk_resolution))
                self.assertLessEqual(r.risk_resolution, r.consumer_risk)
                self.assertEqual(r.conformance_probability, 1.0 - r.consumer_risk)

    def test_one_dominant_face_gives_a_sharp_value(self) -> None:
        """With one face much nearer than the others the bounds coincide."""
        region, exact = self._box((9.0, 14.0, 15.0, 16.0))
        rows = region.normals[:1] + region.normals[2:]
        offs = region.offsets[:1] + region.offsets[2:]
        r = polyhedron_specific_risk((0.0, 0.0, 0.0, 0.0), Polyhedron(rows, offs), _I4)
        reference = _tail(9.0) + _tail(14.0) * 2 + _tail(15.0) * 2 + _tail(16.0) * 2
        self.assertTrue(_agrees(r.consumer_risk, _tail(9.0), 1e-10))
        self.assertLessEqual(
            abs(mpmath.mpf(r.consumer_risk) - reference),
            mpmath.mpf(10) ** -10 * reference,
        )
        self.assertLessEqual(r.risk_resolution, 1e-10 * r.consumer_risk)

    def test_ordinary_risk_keeps_the_lattice_value(self) -> None:
        """A risk the lattice resolves is not replaced by the upper bound."""
        region, exact = self._box((1.5, 2.0, 2.5, 3.0))
        r = polyhedron_specific_risk((0.0, 0.0, 0.0, 0.0), region, _I4)
        upper = sum(2 * _tail(v) for v in (1.5, 2.0, 2.5, 3.0))
        self.assertLess(mpmath.mpf(r.consumer_risk), upper * (1 - mpmath.mpf("0.01")))
        self.assertLessEqual(
            abs(mpmath.mpf(r.consumer_risk) - exact), mpmath.mpf(r.risk_resolution)
        )


def _interval_risks(
    tol: float, acc: float, u: float
) -> tuple[mpmath.mpf, mpmath.mpf, mpmath.mpf, mpmath.mpf]:
    """Return the global risks and outside probabilities of an interval rule.

    The true value is standard normal, the reading adds an error of standard
    deviation ``u``, the tolerance is ``|q| <= tol`` and the acceptance
    ``|y| <= acc``. Each risk is one integral of the normal density times a
    normal probability, divided by its largest value before the quadrature
    so that the absolute tolerance acts on a function of order one.
    """
    t, a, s = mpmath.mpf(tol), mpmath.mpf(acc), mpmath.mpf(u)

    def accepted(q: mpmath.mpf) -> mpmath.mpf:
        return mpmath.ncdf((a - q) / s) - mpmath.ncdf((-a - q) / s)

    def rejected(q: mpmath.mpf) -> mpmath.mpf:
        return mpmath.ncdf((q - a) / s) + mpmath.ncdf((-a - q) / s)

    top = mpmath.npdf(t) * accepted(t)
    consumer = (
        2
        * top
        * mpmath.quad(
            lambda q: mpmath.npdf(q) * accepted(q) / top,
            [t, t + s, t + 4 * s, t + 12 * s, t + 40],
        )
    )
    top = max(mpmath.npdf(t) * rejected(t), mpmath.npdf(0) * rejected(0))
    producer = (
        2
        * top
        * mpmath.quad(
            lambda q: mpmath.npdf(q) * rejected(q) / top,
            [0, max(t - 12 * s, 0), max(t - 4 * s, 0), max(t - s, 0), t],
        )
    )
    return consumer, producer, 2 * _tail(t), 2 * _tail(a / mpmath.sqrt(1 + s * s))


class GlobalRiskBounds(unittest.TestCase):
    """Global risks stay inside bounds that need no lattice."""

    CASES = (
        (2.0, 2.0, 0.5),
        (4.0, 3.5, 0.2),
        (6.0, 5.5, 0.1),
        (8.0, 7.5, 0.1),
        (6.0, 6.5, 0.1),
        (3.0, 6.0, 0.4),
    )

    def _check(self, r: object, consumer: mpmath.mpf, producer: mpmath.mpf) -> None:
        """Assert that both risks are non-negative and within their errors."""
        slack = mpmath.mpf(10) ** -12
        for name, got, error, ref in (
            ("consumer", r.consumer_risk, r.error_consumer, consumer),
            ("producer", r.producer_risk, r.error_producer, producer),
        ):
            self.assertGreaterEqual(got, 0.0, name)
            self.assertLessEqual(
                abs(mpmath.mpf(got) - ref),
                3 * mpmath.mpf(error) + slack * ref,
                f"{name} {got!r} reference {mpmath.nstr(ref, 10)} error {error!r}",
            )

    def test_interval(self) -> None:
        """One dimension: no negative risk, and the error covers the miss."""
        for tol, acc, u in self.CASES:
            with self.subTest(tol=tol, acc=acc, u=u):
                consumer, producer, _, _ = _interval_risks(tol, acc, u)
                r = polyhedron_global_risks(
                    Polyhedron(((1.0,), (-1.0,)), (tol, tol)),
                    Polyhedron(((1.0,), (-1.0,)), (acc, acc)),
                    (0.0,),
                    ((1.0,),),
                    ((u * u,),),
                )
                self._check(r, consumer, producer)

    def test_oblique_strip(self) -> None:
        """Two dimensions: a strip across the diagonal is the interval rule."""
        s = _S2
        rows = ((s, s), (-s, -s))
        for tol, acc, u in self.CASES[1:]:
            with self.subTest(tol=tol, acc=acc, u=u):
                consumer, producer, _, _ = _interval_risks(tol, acc, u)
                r = polyhedron_global_risks(
                    Polyhedron(rows, (tol, tol)),
                    Polyhedron(rows, (acc, acc)),
                    (0.0, 0.0),
                    _I2,
                    ((u * u, 0.0), (0.0, u * u)),
                )
                self._check(r, consumer, producer)

    def test_larger_risk_is_sharp_far_in_the_tail(self) -> None:
        """The larger risk is the smaller one plus an exact difference."""
        for tol, acc, u, name in (
            (8.0, 7.5, 0.1, "producer"),
            (6.0, 6.5, 0.1, "consumer"),
            (3.0, 6.0, 0.4, "consumer"),
        ):
            with self.subTest(tol=tol, acc=acc, u=u):
                consumer, producer, out_t, out_a = _interval_risks(tol, acc, u)
                r = polyhedron_global_risks(
                    Polyhedron(((1.0,), (-1.0,)), (tol, tol)),
                    Polyhedron(((1.0,), (-1.0,)), (acc, acc)),
                    (0.0,),
                    ((1.0,),),
                    ((u * u,),),
                )
                ref = consumer if name == "consumer" else producer
                got = r.consumer_risk if name == "consumer" else r.producer_risk
                # the miss is at most the smaller of the two outside probabilities
                self.assertLessEqual(
                    abs(mpmath.mpf(got) - ref),
                    min(out_t, out_a) * (1 + mpmath.mpf(10) ** -9),
                )
                self.assertLess(min(out_t, out_a), ref / 10)

    def test_four_dimensions(self) -> None:
        """A box of four independent coordinates has product probabilities."""
        rows = []
        for j in range(4):
            axis = tuple(1.0 if i == j else 0.0 for i in range(4))
            rows.append(axis)
            rows.append(tuple(-v for v in axis))
        for tol, acc, u in ((2.0, 2.0, 0.5), (6.0, 5.5, 0.1), (6.0, 6.5, 0.1)):
            with self.subTest(tol=tol, acc=acc, u=u):
                c1, p1, out_t, out_a = _interval_risks(tol, acc, u)
                both = 1 - out_t - p1
                consumer = (1 - out_a) ** 4 - both**4
                producer = (1 - out_t) ** 4 - both**4
                r = polyhedron_global_risks(
                    Polyhedron(tuple(rows), (tol,) * 8),
                    Polyhedron(tuple(rows), (acc,) * 8),
                    (0.0,) * 4,
                    _I4,
                    tuple(tuple(u * u * v for v in row) for row in _I4),
                )
                self._check(r, consumer, producer)

    def test_ordinary_risks_are_the_plain_differences(self) -> None:
        """Where the lattice resolves both risks nothing is moved."""
        r = polyhedron_global_risks(
            Polyhedron(((1.0, 0.2), (-1.0, 0.1), (0.1, 1.0), (0.0, -1.0)), (2.0,) * 4),
            Polyhedron(((1.0, 0.2), (-1.0, 0.1), (0.1, 1.0), (0.0, -1.0)), (1.8,) * 4),
            (0.1, -0.1),
            ((1.0, 0.3), (0.3, 0.8)),
            ((0.09, 0.01), (0.01, 0.04)),
        )
        self.assertEqual(r.consumer_risk, r.probability_accept - r.accept_and_conform)
        self.assertEqual(r.producer_risk, r.probability_conform - r.accept_and_conform)


class PlanarRegionResolution(unittest.TestCase):
    """The nested rule of the planar regions states what it cannot resolve."""

    @staticmethod
    def _square(half: float) -> ConvexPolygon:
        """Return the axis-aligned square of the given half width."""
        return ConvexPolygon(
            ((half, half), (-half, half), (-half, -half), (half, -half))
        )

    def test_tail_risks_are_within_the_stated_resolution(self) -> None:
        """Two independent coordinates: the risks are products of intervals."""
        for tol, acc, u in ((9.0, 9.0, 1.0), (10.0, 9.0, 1.0), (9.0, 10.0, 1.0)):
            with self.subTest(tol=tol, acc=acc, u=u):
                _, p1, out_t, out_a = _interval_risks(tol, acc, u)
                both = 1 - out_t - p1
                consumer = (1 - out_a) ** 2 - both**2
                producer = (1 - out_t) ** 2 - both**2
                r = region_global_risks(
                    self._square(tol),
                    self._square(acc),
                    (0.0, 0.0),
                    _I2,
                    ((u * u, 0.0), (0.0, u * u)),
                )
                self.assertGreaterEqual(r.consumer_risk, 0.0)
                self.assertGreaterEqual(r.producer_risk, 0.0)
                self.assertLessEqual(abs(mpmath.mpf(r.consumer_risk) - consumer), 5e-15)
                self.assertLessEqual(abs(mpmath.mpf(r.producer_risk) - producer), 5e-15)
                # the consumer's risk itself is far below what is resolved
                self.assertLess(consumer, mpmath.mpf(10) ** -17)

    def test_polyhedron_routine_bounds_the_same_risk(self) -> None:
        """The polyhedron routine keeps the risk that the nested rule loses."""
        tol, acc, u = 9.0, 10.0, 1.0
        rows = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
        _, p1, out_t, out_a = _interval_risks(tol, acc, u)
        both = 1 - out_t - p1
        consumer = (1 - out_a) ** 2 - both**2
        r = polyhedron_global_risks(
            Polyhedron(rows, (tol,) * 4),
            Polyhedron(rows, (acc,) * 4),
            (0.0, 0.0),
            _I2,
            ((u * u, 0.0), (0.0, u * u)),
        )
        self.assertGreaterEqual(r.consumer_risk, 0.0)
        self.assertLessEqual(
            abs(mpmath.mpf(r.consumer_risk) - consumer),
            3 * mpmath.mpf(r.error_consumer) + mpmath.mpf(10) ** -12 * consumer,
        )
        self.assertLess(r.consumer_risk + 3 * r.error_consumer, 1e-17)


class ResolutionHonesty(_Probe):
    """The stated resolution and the controls of the comparison."""

    def test_negative_control(self) -> None:
        """A reference moved by one part in a million is rejected."""
        region = Polyhedron(((1.0, 1.0),), (10.0,))
        r = polyhedron_specific_risk((0.0, 0.0), region, _I2)
        exact = _tail(mpmath.mpf(10) / mpmath.sqrt(2))
        self.assertTrue(_agrees(r.consumer_risk, exact, _REL_2D))
        self.assertFalse(
            _agrees(r.consumer_risk, exact * (1 + mpmath.mpf(10) ** -6), _REL_2D)
        )

    def test_empty_inside_is_certain_risk(self) -> None:
        """Contradictory faces leave nothing inside: the risk is one."""
        region = Polyhedron(((1.0, 1.0), (-1.0, -1.0)), (-5.0, -5.0))
        r = polyhedron_specific_risk((0.0, 0.0), region, _I2)
        self.assertEqual(r.consumer_risk, 1.0)

    def test_resolution_never_understates_on_a_sweep(self) -> None:
        """Across angles and levels the resolution is at least the error."""
        for t in (0.1, 0.9, 2.3):
            rows = (
                (math.cos(t), math.sin(t)),
                (-math.sin(t), math.cos(t)),
                (-0.6, -0.8),
            )
            for lv in (4.0, 9.0, 12.0):
                with self.subTest(t=t, level=lv):
                    case = _case(rows, (lv, lv + 1.0, lv + 2.0), (0.0, 0.0), _I2)
                    faces = _standardised(
                        case[0].normals, case[0].offsets, case[1], _I2
                    )
                    self.probe(case, _polygon_risk(faces), _REL_2D)


if __name__ == "__main__":
    unittest.main()
