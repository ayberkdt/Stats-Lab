"""Tests of the manifold protocol and the Riemannian first-order methods.

Fixtures MI-42, MI-43, MI-44 and MI-46 of the mathematical-infrastructure set
are named in the docstrings. Expected values come from routes that do not
import the modules under test: closed forms, a Gram-Schmidt QR, a truncated
exponential series in ``decimal`` arithmetic, brute-force sampling of
rotations, and finite differences of the gradient field written here.
"""

from __future__ import annotations

import math
import os
import random
import unittest
from decimal import Decimal, getcontext
from itertools import pairwise
from typing import Any

from uncertis.numerics.optimize import (
    EuclideanSpace,
    HessianManifold,
    Manifold,
    ProductManifold,
    SpecialOrthogonal3,
    Sphere,
    Stiefel,
    TransportManifold,
    check_gradient,
    check_retraction,
    riemannian_conjugate_gradient,
    riemannian_hessian_eigenvalues,
    riemannian_steepest_descent,
)

# --- independent helpers -------------------------------------------------


def mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Return the product of two small matrices (plain loops)."""
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def mat_t(a: list[list[float]]) -> list[list[float]]:
    """Return the transpose."""
    return [list(col) for col in zip(*a, strict=True)]


def to_rows(flat: Any, n: int, p: int) -> list[list[float]]:
    """Reshape a flat vector row by row."""
    return [list(flat[i * p : (i + 1) * p]) for i in range(n)]


def to_flat(m: list[list[float]]) -> tuple[float, ...]:
    """Flatten a matrix row by row."""
    return tuple(v for row in m for v in row)


def frob(m: list[list[float]]) -> float:
    """Frobenius norm."""
    return math.sqrt(sum(v * v for row in m for v in row))


def gram_schmidt_positive(a: list[list[float]]) -> list[list[float]]:
    """Return Q of the modified Gram-Schmidt QR with a positive R diagonal."""
    n, p = len(a), len(a[0])
    cols = [[a[i][j] for i in range(n)] for j in range(p)]
    q: list[list[float]] = []
    for j in range(p):
        w = cols[j][:]
        for u in q:
            c = sum(x * y for x, y in zip(u, w, strict=True))
            w = [x - c * y for x, y in zip(w, u, strict=True)]
        length = math.sqrt(sum(x * x for x in w))
        q.append([x / length for x in w])
    return [[q[j][i] for j in range(p)] for i in range(n)]


def skew3(w: tuple[float, float, float]) -> list[list[float]]:
    """Return the cross-product matrix of a 3-vector."""
    return [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]]


def decimal_expm(w: list[list[float]], terms: int = 120) -> list[list[Decimal]]:
    """Matrix exponential by the truncated Taylor series in 60-digit arithmetic."""
    getcontext().prec = 60
    wd = [[Decimal(v) for v in row] for row in w]
    result = [[Decimal(int(i == j)) for j in range(3)] for i in range(3)]
    term = [row[:] for row in result]
    for k in range(1, terms):
        term = [
            [sum(term[i][m] * wd[m][j] for m in range(3)) / k for j in range(3)]
            for i in range(3)
        ]
        result = [[result[i][j] + term[i][j] for j in range(3)] for i in range(3)]
    return result


def rotation(axis: tuple[float, float, float], angle: float) -> list[list[float]]:
    """Rotation matrix about a unit axis by the Rodrigues formula (float)."""
    k = skew3(axis)
    k2 = mat_mul(k, k)
    s, c = math.sin(angle), 1.0 - math.cos(angle)
    return [[(i == j) + s * k[i][j] + c * k2[i][j] for j in range(3)] for i in range(3)]


def unit(v: tuple[float, ...]) -> tuple[float, ...]:
    """Normalize a vector."""
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def det3(r: list[list[float]]) -> float:
    """Return the determinant of a 3x3 matrix."""
    return (
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    )


def projector(x: Any, n: int, p: int) -> list[list[float]]:
    """Return X X' for a flat n x p matrix."""
    xm = to_rows(x, n, p)
    return mat_mul(xm, mat_t(xm))


def sub(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Return a - b."""
    return [
        [x - y for x, y in zip(r, s, strict=True)] for r, s in zip(a, b, strict=True)
    ]


def max_abs(v: Any) -> float:
    """Largest absolute entry."""
    return max(abs(c) for c in v)


def fd_hessian_action(
    egrad: Any, project: Any, x: Any, v: Any, h: float = 1e-6
) -> tuple[float, ...]:
    """Hess[v] as Pi_x of the central difference of the extended gradient field."""
    plus = egrad(tuple(a + h * b for a, b in zip(x, v, strict=True)))
    minus = egrad(tuple(a - h * b for a, b in zip(x, v, strict=True)))
    diff = tuple((p - m) / (2 * h) for p, m in zip(plus, minus, strict=True))
    return tuple(project(x, diff))


def sphere_field(d: tuple[float, ...]) -> Any:
    """Return the extended Riemannian gradient field of x'Dx on the sphere."""

    def field(y: Any) -> tuple[float, ...]:
        g = [2 * di * yi for di, yi in zip(d, y, strict=True)]
        c = sum(a * b for a, b in zip(y, g, strict=True))
        return tuple(gi - c * yi for gi, yi in zip(g, y, strict=True))

    return field


def random_unit(rng: random.Random, n: int) -> tuple[float, ...]:
    """Return a random unit vector."""
    return unit(tuple(rng.gauss(0, 1) for _ in range(n)))


def random_stiefel(rng: random.Random, n: int, p: int) -> tuple[float, ...]:
    """Return a random Stiefel point by Gram-Schmidt of a Gaussian matrix."""
    a = [[rng.gauss(0, 1) for _ in range(p)] for _ in range(n)]
    return to_flat(gram_schmidt_positive(a))


def random_so3(rng: random.Random) -> tuple[float, ...]:
    """Return a random rotation (Gram-Schmidt, then fix the determinant)."""
    q = gram_schmidt_positive([[rng.gauss(0, 1) for _ in range(3)] for _ in range(3)])
    if det3(q) < 0:
        q = [[-v for v in row] if i == 2 else row for i, row in enumerate(q)]
    return to_flat(q)


def tangent_sample(m: Any, x: Any, rng: random.Random) -> tuple[float, ...]:
    """Random tangent vector: projection of a Gaussian ambient vector."""
    return tuple(m.project_tangent(x, [rng.gauss(0, 1) for _ in range(m.ambient_size)]))


# --- the protocol and the checks ----------------------------------------


class ProtocolTests(unittest.TestCase):
    """Protocol membership, residual checks and refusals."""

    def test_protocol_membership(self) -> None:
        """Every manifold satisfies the protocols it claims."""
        for m in (
            EuclideanSpace(3),
            Sphere(3),
            Stiefel(4, 2),
            SpecialOrthogonal3(),
            ProductManifold(Sphere(3), EuclideanSpace(2)),
        ):
            self.assertIsInstance(m, Manifold)
            self.assertIsInstance(m, TransportManifold)
            self.assertIsInstance(m, HessianManifold)
        self.assertNotIsInstance(object(), Manifold)

    def test_dimensions(self) -> None:
        """Intrinsic dimensions by the counting formulas."""
        self.assertEqual(Sphere(5).dimension, 4)
        self.assertEqual(Stiefel(6, 3).dimension, 18 - 6)
        self.assertEqual(Stiefel(3, 3).dimension, 3)
        self.assertEqual(SpecialOrthogonal3().dimension, 3)
        product = ProductManifold(Sphere(3), Stiefel(4, 2), EuclideanSpace(5))
        self.assertEqual(product.dimension, 2 + 5 + 5)
        self.assertEqual(product.ambient_size, 3 + 8 + 5)

    def test_residuals_and_refusals(self) -> None:
        """Off-manifold points and non-tangent vectors raise with a residual."""
        s = Sphere(3)
        self.assertEqual(s.check_point((0.0, 0.0, 1.0)), 0.0)
        self.assertAlmostEqual(s.check_point((0.0, 0.0, 1.0 + 1e-12)), 1e-12, places=15)
        with self.assertRaises(ValueError):
            s.check_point((0.0, 0.0, 1.1))
        self.assertAlmostEqual(s.check_point((0.0, 0.0, 1.1), tolerance=math.inf), 0.1)
        with self.assertRaises(ValueError):
            s.check_point((0.0, 1.0))
        with self.assertRaises(ValueError):
            s.check_point((0.0, math.nan, 1.0))
        with self.assertRaises(ValueError):
            s.check_tangent((0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
        self.assertEqual(s.check_tangent((0.0, 0.0, 1.0), (1.0, 2.0, 0.0)), 0.0)
        st = Stiefel(3, 2)
        with self.assertRaises(ValueError):
            st.check_point((1.0, 0.0, 0.0, 1.0, 0.5, 0.0))
        so = SpecialOrthogonal3()
        reflection = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
        self.assertAlmostEqual(so.check_point(reflection, tolerance=math.inf), 2.0)
        with self.assertRaises(ValueError):
            so.check_point(reflection)
        with self.assertRaises(ValueError):
            Stiefel(2, 3)
        with self.assertRaises(ValueError):
            Sphere(1)
        with self.assertRaises(TypeError):
            Sphere(3.0)  # type: ignore[arg-type]

    def test_euclidean_space(self) -> None:
        """The flat space is its own tangent space and retraction is addition."""
        e = EuclideanSpace(2)
        self.assertEqual(e.retract((1.0, 2.0), (0.5, -1.0)), (1.5, 1.0))
        self.assertEqual(e.project_tangent((0.0, 0.0), (3.0, 4.0)), (3.0, 4.0))
        self.assertEqual(e.norm((0.0, 0.0), (3.0, 4.0)), 5.0)
        self.assertEqual(
            e.riemannian_hvp((0.0, 0.0), (1.0, 0.0), (9.0, 9.0), (2.0, 5.0)), (2.0, 5.0)
        )


# --- sphere -------------------------------------------------------------


class SphereTests(unittest.TestCase):
    """Sphere geometry against closed forms."""

    def test_projection_and_retraction_closed_forms(self) -> None:
        """Pi_x(z) = z - x (x'z) and R = (x + v)/||x + v|| at a hand-made point."""
        s = Sphere(3)
        x = (0.6, 0.0, 0.8)
        z = (1.0, 2.0, 3.0)
        c = 0.6 * 1.0 + 0.8 * 3.0
        expected = (1.0 - c * 0.6, 2.0, 3.0 - c * 0.8)
        got = s.project_tangent(x, z)
        for a, b in zip(got, expected, strict=True):
            self.assertAlmostEqual(a, b, places=14)
        v = (0.8, 0.0, -0.6)
        r = s.retract(x, tuple(0.5 * c for c in v))
        denominator = math.sqrt(1 + 0.25)
        for a, b in zip(r, (0.6 + 0.4, 0.0, 0.8 - 0.3), strict=True):
            self.assertAlmostEqual(a, b / denominator, places=14)

    def test_retraction_is_not_the_exponential_map(self) -> None:
        """The normalization retraction differs from x cos|v| + v sin|v|/|v|."""
        s = Sphere(3)
        x, v = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
        exp = (math.sin(1.0), 0.0, math.cos(1.0))
        got = s.retract(x, v)
        self.assertGreater(max(abs(a - b) for a, b in zip(got, exp, strict=True)), 0.1)
        # but they agree to second order for a small step
        t = 1e-3
        small = s.retract(x, tuple(t * c for c in v))
        exp_small = (math.sin(t), 0.0, math.cos(t))
        self.assertLess(
            max(abs(a - b) for a, b in zip(small, exp_small, strict=True)), 1e-8
        )

    def test_retraction_scan_and_failure(self) -> None:
        """First-order scan has slope 2; x + v = 0 is refused."""
        s = Sphere(4)
        rng = random.Random(7)
        x = random_unit(rng, 4)
        v = tangent_sample(s, x, rng)
        report = check_retraction(s, x, v)
        self.assertTrue(report.consistent)
        self.assertGreater(report.slope, 1.8)
        self.assertLess(report.slope, 2.2)
        self.assertEqual(report.identity_error, 0.0)
        with self.assertRaises(ValueError):
            s.retract(x, tuple(-c for c in x))

    def test_hessian_action_against_gradient_field_difference(self) -> None:
        """Hess[v] = Pi(H v) - (x'g) v matches Pi_x of d(grad field)/dt (MI-42)."""
        d = (1.0, 2.0, 5.0, 0.5)
        s = Sphere(4)
        rng = random.Random(3)
        for _ in range(5):
            x = random_unit(rng, 4)
            v = tangent_sample(s, x, rng)
            g = tuple(2 * di * xi for di, xi in zip(d, x, strict=True))
            hv = tuple(2 * di * vi for di, vi in zip(d, v, strict=True))
            got = s.riemannian_hvp(x, v, g, hv)
            want = fd_hessian_action(sphere_field(d), s.project_tangent, x, v)
            self.assertLess(
                max_abs([a - b for a, b in zip(got, want, strict=True)]), 1e-7
            )
            # the projected ambient Hessian alone is wrong when x'g != 0
            naive = s.project_tangent(x, hv)
            self.assertGreater(
                max_abs([a - b for a, b in zip(naive, want, strict=True)]), 1e-3
            )

    def test_projection_transport_is_tangent(self) -> None:
        """Transported vectors are tangent at the target."""
        s = Sphere(5)
        rng = random.Random(11)
        x, y = random_unit(rng, 5), random_unit(rng, 5)
        w = s.transport(x, y, tangent_sample(s, x, rng))
        self.assertLess(s.check_tangent(y, w), 1e-14)


# --- Stiefel ------------------------------------------------------------


class StiefelTests(unittest.TestCase):
    """Stiefel geometry: projection, QR retraction, Hessian."""

    def test_projection_is_tangent_and_idempotent(self) -> None:
        """Pi_X(Z) satisfies the tangent equation and Pi_X(Pi_X Z) = Pi_X Z."""
        st = Stiefel(6, 3)
        rng = random.Random(5)
        x = random_stiefel(rng, 6, 3)
        z = tuple(rng.gauss(0, 1) for _ in range(18))
        pz = st.project_tangent(x, z)
        self.assertLess(st.check_tangent(x, pz), 1e-14)
        again = st.project_tangent(x, pz)
        self.assertLess(max_abs([a - b for a, b in zip(pz, again, strict=True)]), 1e-14)
        # orthogonality of the residual: <Z - Pi Z, W> = 0 for tangent W
        w = tangent_sample(st, x, rng)
        resid = [a - b for a, b in zip(z, pz, strict=True)]
        self.assertAlmostEqual(
            sum(a * b for a, b in zip(resid, w, strict=True)), 0.0, places=12
        )

    def test_qr_retraction_matches_gram_schmidt(self) -> None:
        """R_X(V) equals the Gram-Schmidt Q of X + V with a positive diagonal."""
        st = Stiefel(7, 3)
        rng = random.Random(21)
        for scale in (0.1, 1.0, 5.0):
            x = random_stiefel(rng, 7, 3)
            v = tuple(scale * c for c in tangent_sample(st, x, rng))
            got = st.retract(x, v)
            a = to_rows(tuple(p + q for p, q in zip(x, v, strict=True)), 7, 3)
            want = to_flat(gram_schmidt_positive(a))
            self.assertLess(
                max_abs([p - q for p, q in zip(got, want, strict=True)]), 1e-12
            )
            self.assertLess(st.check_point(got), 1e-13)

    def test_retraction_properties_and_wrong_derivative_mutant(self) -> None:
        """The scan accepts the QR retraction and rejects one with DR(0) = 2 id."""
        st = Stiefel(5, 2)
        rng = random.Random(2)
        x = random_stiefel(rng, 5, 2)
        v = tangent_sample(st, x, rng)
        self.assertTrue(check_retraction(st, x, v).consistent)

        class Doubled:
            """Mutant: retracts along 2 v, so the differential at 0 is 2 id."""

            def __getattr__(self, name: str) -> Any:
                return getattr(st, name)

            def retract(self, x: Any, v: Any) -> Any:
                return st.retract(x, [2 * c for c in v])

        bad = check_retraction(Doubled(), x, v)  # type: ignore[arg-type]
        self.assertFalse(bad.consistent)
        self.assertLess(bad.slope, 1.3)

    def test_rank_loss_is_refused(self) -> None:
        """X + V with a zero column raises instead of returning a basis."""
        st = Stiefel(3, 2)
        x = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            st.retract(x, (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            st.retract(x, (0.0, 0.0, 0.0, -1.0, 0.0, 0.0))

    def test_positive_diagonal_when_qr_would_flip(self) -> None:
        """A step that reverses a column still returns a positive-R basis."""
        st = Stiefel(3, 2)
        x = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        v = (-1.9, 0.0, 0.0, 0.0, 0.0, 0.5)  # first column of X + V is (-0.9, 0, 0)
        q = st.retract(x, v)
        # first column points along -e1, so Q[0][0] < 0 but R_00 = 0.9 > 0
        self.assertAlmostEqual(q[0], -1.0, places=14)
        qm = to_rows(q, 3, 2)
        r00 = sum(qm[i][0] * (x[i * 2] + v[i * 2]) for i in range(3))
        self.assertGreater(r00, 0.0)

    def test_hessian_action_against_gradient_field_difference(self) -> None:
        """Hess[V] matches the tangent part of the difference of the gradient field."""
        n, p = 5, 2
        rng = random.Random(9)
        c = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)]
        c = [[0.5 * (c[i][j] + c[j][i]) for j in range(n)] for i in range(n)]
        st = Stiefel(n, p)

        def egrad(y: Any) -> tuple[float, ...]:
            return to_flat(mat_mul(c, to_rows(y, n, p)))

        def field(y: Any) -> tuple[float, ...]:
            ym = to_rows(y, n, p)
            gm = to_rows(egrad(y), n, p)
            m = mat_mul(mat_t(ym), gm)
            sym = [[0.5 * (m[i][j] + m[j][i]) for j in range(p)] for i in range(p)]
            corr = mat_mul(ym, sym)
            return to_flat(sub(gm, corr))

        for _ in range(4):
            x = random_stiefel(rng, n, p)
            v = tangent_sample(st, x, rng)
            got = st.riemannian_hvp(x, v, egrad(x), egrad(v))
            want = fd_hessian_action(field, st.project_tangent, x, v)
            self.assertLess(
                max_abs([a - b for a, b in zip(got, want, strict=True)]), 1e-7
            )


class RetractionCheckSmallStepTests(unittest.TestCase):
    """check_retraction scans along the unit direction."""

    def test_tiny_step_cannot_hide_a_wrong_differential(self) -> None:
        """||v|| = 1e-15 with DR = 2 id is flagged; the true retraction passes."""
        s = Sphere(3)
        x = (0.0, 0.0, 1.0)

        class Doubled(Sphere):
            """Mutant: retracts along 2 v."""

            def retract(self, x: Any, v: Any) -> Any:
                return s.retract(x, [2 * c for c in v])

        for scale in (1.0, 1e-12, 1e-15):
            v = (scale, 0.0, 0.0)
            good = check_retraction(s, x, v)
            bad = check_retraction(Doubled(3), x, v)
            self.assertTrue(good.consistent and good.conclusive, msg=str(scale))
            self.assertFalse(bad.consistent, msg=str(scale))
            self.assertTrue(bad.conclusive)
            self.assertLess(bad.slope, 1.3)

    def test_zero_vector_is_refused_and_exact_retraction_passes(self) -> None:
        """Raise for a zero vector; a linear retraction with no error is consistent."""
        with self.assertRaises(ValueError):
            check_retraction(Sphere(3), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0))
        flat = check_retraction(EuclideanSpace(2), (1.0, 2.0), (3.0, 4.0))
        self.assertTrue(flat.consistent and flat.conclusive)

    def test_single_measurable_error_is_inconclusive(self) -> None:
        """With one entry above the cut-off no slope exists: not a pass."""
        s = Sphere(3)
        x = (0.0, 0.0, 1.0)
        report = check_retraction(s, x, (1.0, 0.0, 0.0), exponents=(1, 40))
        self.assertFalse(report.conclusive)
        self.assertFalse(report.consistent)


class HessianAvailabilityTests(unittest.TestCase):
    """A product with a component lacking riemannian_hvp raises TypeError."""

    def test_product_without_hvp_component(self) -> None:
        """The documented TypeError is raised, as for the transport."""
        e = EuclideanSpace(2)

        class NoHvp:
            """Flat space without a Hessian action."""

            name = "nohvp"
            ambient_size = 2
            dimension = 2
            check_point = e.check_point
            check_tangent = e.check_tangent
            inner = e.inner
            norm = e.norm
            project_tangent = e.project_tangent
            retract = e.retract
            transport = e.transport

        product = ProductManifold(Sphere(3), NoHvp())  # type: ignore[arg-type]
        self.assertFalse(product.hessian_available())
        self.assertTrue(ProductManifold(Sphere(3), e).hessian_available())
        point = (0.0, 0.0, 1.0, 0.0, 0.0)
        with self.assertRaises(TypeError):
            riemannian_hessian_eigenvalues(
                product, point, lambda x: (0.0,) * 5, lambda x, v: (0.0,) * 5
            )


# --- SO(3) --------------------------------------------------------------


class SO3Tests(unittest.TestCase):
    """Rodrigues retraction against a series in decimal arithmetic."""

    def test_rodrigues_matches_decimal_series(self) -> None:
        """R_I(W) equals expm(W) from a 60-digit Taylor series at awkward angles."""
        so = SpecialOrthogonal3()
        eye = to_flat([[float(i == j) for j in range(3)] for i in range(3)])
        axis = unit((1.0, -2.0, 2.0))
        angles = [
            1e-12,
            1e-8,
            1e-4,
            0.5,
            2.0,
            math.pi - 1e-9,
            math.pi,
            math.pi + 1e-9,
            4.0,
            3 * math.pi,
        ]
        for angle in angles:
            w = skew3((axis[0] * angle, axis[1] * angle, axis[2] * angle))
            got = so.retract(eye, to_flat(w))
            want = decimal_expm(w)
            error = max(
                abs(float(want[i][j]) - got[i * 3 + j])
                for i in range(3)
                for j in range(3)
            )
            self.assertLess(error, 3e-15 * max(1.0, angle), msg=f"angle {angle}")

    def test_orthogonality_and_determinant(self) -> None:
        """Retracted points stay in SO(3) near 0 and pi for random bases."""
        so = SpecialOrthogonal3()
        rng = random.Random(4)
        for _ in range(20):
            r = random_so3(rng)
            for angle in (1e-10, 0.3, math.pi - 1e-7, math.pi + 1e-7):
                w = skew3(tuple(angle * c for c in random_unit(rng, 3)))  # type: ignore[arg-type]
                v = to_flat(mat_mul(to_rows(r, 3, 3), w))
                out = so.retract(r, v)
                self.assertLess(so.check_point(out), 1e-13)
                self.assertAlmostEqual(det3(to_rows(out, 3, 3)), 1.0, places=14)

    def test_small_steps_are_first_order_accurate(self) -> None:
        """A tiny tangent step moves R by V up to second order (no cancellation)."""
        so = SpecialOrthogonal3()
        rng = random.Random(8)
        r = random_so3(rng)
        v0 = tangent_sample(so, r, rng)
        for t in (1e-6, 1e-9, 1e-12):
            v = tuple(t * c for c in v0)
            out = so.retract(r, v)
            err = max_abs([o - a - b for o, a, b in zip(out, r, v, strict=True)])
            self.assertLess(err, 3 * t * t * max_abs(v0) ** 2 + 1e-16)

    def test_projection_and_tangent_form(self) -> None:
        """Pi_R(Z) = R skew(R'Z) is tangent and equals Z - R sym(R'Z)."""
        so = SpecialOrthogonal3()
        rng = random.Random(6)
        r = random_so3(rng)
        z = tuple(rng.gauss(0, 1) for _ in range(9))
        pz = so.project_tangent(r, z)
        rm = to_rows(r, 3, 3)
        m = mat_mul(mat_t(rm), to_rows(z, 3, 3))
        skew_part = [[0.5 * (m[i][j] - m[j][i]) for j in range(3)] for i in range(3)]
        want = to_flat(mat_mul(rm, skew_part))
        self.assertLess(max_abs([a - b for a, b in zip(pz, want, strict=True)]), 1e-14)
        self.assertLess(so.check_tangent(r, pz), 1e-14)

    def test_retraction_is_the_exponential_map(self) -> None:
        """Geodesic property: R_R(tV) composed twice equals R_R(2tV)."""
        so = SpecialOrthogonal3()
        rng = random.Random(10)
        r = random_so3(rng)
        v = tangent_sample(so, r, rng)
        half = so.retract(r, tuple(0.5 * c for c in v))
        # the velocity at the midpoint is the transported tangent R_half (R' V)
        w = mat_mul(mat_t(to_rows(r, 3, 3)), to_rows(v, 3, 3))
        v_half = to_flat(mat_mul(to_rows(half, 3, 3), w))
        end = so.retract(half, tuple(0.5 * c for c in v_half))
        direct = so.retract(r, v)
        self.assertLess(
            max_abs([a - b for a, b in zip(end, direct, strict=True)]), 1e-13
        )

    def test_frobenius_norm_is_sqrt2_times_angle(self) -> None:
        """||R W||_F = sqrt(2) t for a rotation angle t."""
        so = SpecialOrthogonal3()
        eye = to_flat([[float(i == j) for j in range(3)] for i in range(3)])
        w = to_flat(skew3((0.0, 0.0, 0.7)))
        self.assertAlmostEqual(so.norm(eye, w), math.sqrt(2) * 0.7, places=14)

    def test_hessian_action_against_gradient_field_difference(self) -> None:
        """Hess[V] of f = ||R - R0||^2/2 matches the difference of the field."""
        so = SpecialOrthogonal3()
        rng = random.Random(12)
        r0 = random_so3(rng)

        def egrad(y: Any) -> tuple[float, ...]:
            return tuple(a - b for a, b in zip(y, r0, strict=True))

        def field(y: Any) -> tuple[float, ...]:
            ym, gm = to_rows(y, 3, 3), to_rows(egrad(y), 3, 3)
            m = mat_mul(mat_t(ym), gm)
            sym = [[0.5 * (m[i][j] + m[j][i]) for j in range(3)] for i in range(3)]
            return to_flat(sub(gm, mat_mul(ym, sym)))

        r = random_so3(rng)
        v = tangent_sample(so, r, rng)
        got = so.riemannian_hvp(r, v, egrad(r), v)
        want = fd_hessian_action(field, so.project_tangent, r, v)
        self.assertLess(max_abs([a - b for a, b in zip(got, want, strict=True)]), 1e-7)


# --- MI-42 --------------------------------------------------------------

D3 = (1.0, 2.0, 5.0)


def rayleigh(x: Any) -> float:
    """F = x' diag(1, 2, 5) x."""
    return sum(d * c * c for d, c in zip(D3, x, strict=True))


def rayleigh_grad(x: Any) -> tuple[float, ...]:
    """Ambient gradient 2 D x."""
    return tuple(2 * d * c for d, c in zip(D3, x, strict=True))


class MI42SphereRayleighTests(unittest.TestCase):
    """MI-42: sphere Rayleigh quotient with minimizers +-e1."""

    def test_gradient_and_retraction_taylor(self) -> None:
        """MI-42: projected gradient matches the retraction derivative."""
        s = Sphere(3)
        x = unit((0.5, 0.6, 0.7))
        g = rayleigh_grad(x)
        c = sum(a * b for a, b in zip(x, g, strict=True))
        want = tuple(gi - c * xi for gi, xi in zip(g, x, strict=True))
        got = s.project_tangent(x, g)
        for a, b in zip(got, want, strict=True):
            self.assertAlmostEqual(a, b, places=14)
        rng = random.Random(1)
        v = tangent_sample(s, x, rng)
        report = check_gradient(s, rayleigh, rayleigh_grad, x, v)
        self.assertLess(report.relative_error, 1e-7)
        # the error of the central quotient falls like t^2 on the first entries
        e = dict(report.errors)
        self.assertLess(e[2.0**-4] / e[2.0**-3], 0.4)
        self.assertLess(e[2.0**-3] / e[2.0**-2], 0.4)

    def test_wrong_sign_gradient_is_detected(self) -> None:
        """Negative control: a gradient with the wrong sign fails the check."""
        s = Sphere(3)
        x = unit((0.5, 0.6, 0.7))
        v = tangent_sample(s, x, random.Random(1))
        report = check_gradient(
            s, rayleigh, lambda y: tuple(-c for c in rayleigh_grad(y)), x, v
        )
        self.assertGreater(report.relative_error, 0.5)

    def test_e3_is_stationary_with_negative_hessian(self) -> None:
        """MI-42: at e3 the gradient is zero and the Hessian is negative."""
        s = Sphere(3)
        e3 = (0.0, 0.0, 1.0)
        self.assertEqual(s.project_tangent(e3, rayleigh_grad(e3)), (0.0, 0.0, 0.0))
        values = riemannian_hessian_eigenvalues(
            s,
            e3,
            rayleigh_grad,
            lambda x, v: tuple(2 * d * c for d, c in zip(D3, v, strict=True)),
        )
        # Hess = 2 d_i - x'g = 2 d_i - 10 on span(e1, e2): -8 and -6
        self.assertAlmostEqual(values[0], -8.0, places=12)
        self.assertAlmostEqual(values[1], -6.0, places=12)
        result = riemannian_steepest_descent(s, rayleigh, rayleigh_grad, e3)
        # a first-order stop at a maximum: reported as stationarity, zero work
        self.assertTrue(result.converged)
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.value, 5.0)
        self.assertIn("second-order condition not checked", result.message)

    def test_converged_is_not_a_minimum(self) -> None:
        """MI-42: a run confined to the e2-e3 plane stops at the saddle e2.

        The status is "converged" (first-order stationary, value 2) while the
        Hessian has the eigenvalue -2 there: only the spectrum excludes a
        minimum.
        """
        s = Sphere(3)
        r = riemannian_steepest_descent(
            s, rayleigh, rayleigh_grad, unit((0.0, 1e-3, 1.0))
        )
        self.assertTrue(r.converged)
        self.assertAlmostEqual(r.value, 2.0, places=12)
        values = riemannian_hessian_eigenvalues(
            s,
            r.x,
            rayleigh_grad,
            lambda x, v: tuple(2 * d * c for d, c in zip(D3, v, strict=True)),
        )
        self.assertAlmostEqual(values[0], -2.0, places=9)
        self.assertAlmostEqual(values[1], 6.0, places=9)

    def test_hessian_spectrum_at_the_minimizer(self) -> None:
        """At e1 the eigenvalues are 2 d_i - 2 = 2 and 8 (a strict minimum)."""
        s = Sphere(3)
        e1 = (1.0, 0.0, 0.0)
        values = riemannian_hessian_eigenvalues(
            s,
            e1,
            rayleigh_grad,
            lambda x, v: tuple(2 * d * c for d, c in zip(D3, v, strict=True)),
        )
        self.assertAlmostEqual(values[0], 2.0, places=12)
        self.assertAlmostEqual(values[1], 8.0, places=12)

    def test_methods_reach_the_minimizer_from_near_e3(self) -> None:
        """MI-42: both methods leave the maximum and end at +-e1 with value 1."""
        s = Sphere(3)
        x0 = unit((1e-3, 1e-3, 1.0))
        for method in (riemannian_steepest_descent, riemannian_conjugate_gradient):
            r = method(s, rayleigh, rayleigh_grad, x0)
            self.assertEqual(r.status, "converged")
            self.assertAlmostEqual(r.value, 1.0, places=12)
            self.assertAlmostEqual(abs(r.x[0]), 1.0, places=9)
            self.assertLess(r.point_residual, 1e-12)
            self.assertGreaterEqual(r.gradient_evaluations, r.iterations + 1)

    def test_start_on_the_negative_axis(self) -> None:
        """The other minimizer -e1 is also found and equally good."""
        s = Sphere(3)
        r = riemannian_conjugate_gradient(
            s, rayleigh, rayleigh_grad, unit((-0.4, 0.5, 0.2))
        )
        self.assertAlmostEqual(r.x[0], -1.0, places=9)

    def test_higher_dimension_conjugate_gradient(self) -> None:
        """A 60-dimensional Rayleigh problem reaches the smallest eigenvalue."""
        n = 60
        d = tuple(1.0 + 0.5 * i for i in range(n))
        s = Sphere(n)

        def f(x: Any) -> float:
            return sum(a * c * c for a, c in zip(d, x, strict=True))

        def g(x: Any) -> tuple[float, ...]:
            return tuple(2 * a * c for a, c in zip(d, x, strict=True))

        x0 = random_unit(random.Random(31), n)
        cg = riemannian_conjugate_gradient(s, f, g, x0, gradient_tolerance=1e-7)
        sd = riemannian_steepest_descent(s, f, g, x0, gradient_tolerance=1e-7)
        self.assertTrue(cg.converged and sd.converged)
        self.assertAlmostEqual(cg.value, 1.0, places=12)
        self.assertAlmostEqual(sd.value, 1.0, places=12)
        # With the interpolation trial the conjugate gradient is clearly ahead
        # (67 against 241 iterations, 118 against 291 evaluations when written);
        # without it, 440 iterations and 516 evaluations.
        self.assertLess(cg.iterations, sd.iterations // 2)
        self.assertLess(cg.objective_evaluations, sd.objective_evaluations)

    def test_reproducible(self) -> None:
        """Two runs agree bit for bit."""
        s = Sphere(3)
        x0 = unit((0.3, 0.4, 0.5))
        a = riemannian_conjugate_gradient(s, rayleigh, rayleigh_grad, x0)
        b = riemannian_conjugate_gradient(s, rayleigh, rayleigh_grad, x0)
        self.assertEqual(a, b)


# --- MI-43 --------------------------------------------------------------


class MI43StiefelPCATests(unittest.TestCase):
    """MI-43: Stiefel PCA, compare projectors."""

    C = (5.0, 3.0, 1.0)

    def _objective(self, x: Any) -> float:
        return -sum(self.C[i] * x[2 * i + j] ** 2 for i in range(3) for j in range(2))

    def _gradient(self, x: Any) -> tuple[float, ...]:
        return tuple(-2 * self.C[i] * x[2 * i + j] for i in range(3) for j in range(2))

    def test_diag_c_projector_and_value(self) -> None:
        """MI-43: optimum value -8 and projector diag(1, 1, 0)."""
        st = Stiefel(3, 2)
        x0 = st.retract(
            (1, 0, 0, 1, 0, 0),
            st.project_tangent((1, 0, 0, 1, 0, 0), (0.1, 0.3, -0.2, 0.1, 0.4, 0.2)),
        )
        want = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
        for method in (riemannian_steepest_descent, riemannian_conjugate_gradient):
            r = method(st, self._objective, self._gradient, x0, gradient_tolerance=1e-7)
            self.assertEqual(r.status, "converged")
            self.assertAlmostEqual(r.value, -8.0, places=12)
            err = frob(sub(projector(r.x, 3, 2), want))
            self.assertLess(err, 1e-6)
            self.assertLess(r.point_residual, 1e-13)
            self.assertLess(
                st.check_tangent(r.x, st.project_tangent(r.x, self._gradient(r.x))),
                1e-12,
            )

    def test_basis_is_not_unique_but_projector_is(self) -> None:
        """The columns differ by a rotation; the projector does not."""
        st = Stiefel(3, 2)
        x0 = st.retract(
            (1, 0, 0, 1, 0, 0),
            st.project_tangent((1, 0, 0, 1, 0, 0), (0.1, 0.3, -0.2, 0.1, 0.4, 0.2)),
        )
        r = riemannian_conjugate_gradient(st, self._objective, self._gradient, x0)
        for theta in (0.3, 1.1):
            q = [
                [math.cos(theta), -math.sin(theta)],
                [math.sin(theta), math.cos(theta)],
            ]
            rotated = to_flat(mat_mul(to_rows(r.x, 3, 2), q))
            self.assertAlmostEqual(
                self._objective(rotated), self._objective(r.x), places=12
            )
            self.assertLess(
                frob(sub(projector(rotated, 3, 2), projector(r.x, 3, 2))), 1e-12
            )
            self.assertGreater(
                max_abs([a - b for a, b in zip(rotated, r.x, strict=True)]), 1e-2
            )

    def test_dense_covariance_against_known_spectrum(self) -> None:
        """C = Q diag(lam) Q' with p = 3: value -(sum of the top 3 lam)."""
        n, p = 7, 3
        lam = (9.0, 7.0, 5.0, 2.0, 1.5, 1.0, 0.5)
        rng = random.Random(15)
        q = gram_schmidt_positive(
            [[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)]
        )
        c = mat_mul(
            mat_mul(q, [[lam[i] * float(i == j) for j in range(n)] for i in range(n)]),
            mat_t(q),
        )
        st = Stiefel(n, p)

        def f(x: Any) -> float:
            xm = to_rows(x, n, p)
            cx = mat_mul(c, xm)
            return -sum(xm[i][j] * cx[i][j] for i in range(n) for j in range(p))

        def g(x: Any) -> tuple[float, ...]:
            return tuple(-2 * v for v in to_flat(mat_mul(c, to_rows(x, n, p))))

        x0 = random_stiefel(random.Random(16), n, p)
        top = [[q[i][j] for j in range(p)] for i in range(n)]
        want_projector = mat_mul(top, mat_t(top))
        for method in (riemannian_steepest_descent, riemannian_conjugate_gradient):
            r = method(st, f, g, x0, gradient_tolerance=1e-7, max_iterations=3000)
            self.assertTrue(r.converged, msg=r.message)
            self.assertAlmostEqual(r.value, -sum(lam[:p]), places=10)
            self.assertLess(frob(sub(projector(r.x, n, p), want_projector)), 1e-6)
        hess = riemannian_hessian_eigenvalues(
            st,
            r.x,
            g,
            lambda x, v: tuple(-2 * a for a in to_flat(mat_mul(c, to_rows(v, n, p)))),
        )
        # Invariance under X -> X Q gives p (p - 1) / 2 = 3 zero eigenvalues; the
        # remaining ones are positive (the gap between lam_3 and lam_4 is 3).
        self.assertGreater(hess[0], -1e-8)
        self.assertLess(hess[2], 1e-8)
        self.assertGreater(hess[3], 0.5)


# --- MI-44 --------------------------------------------------------------


def procrustes(target: tuple[float, ...]) -> tuple[Any, Any]:
    """Return f = ||R - R0||_F^2 / 2 and its ambient gradient R - R0."""

    def f(r: Any) -> float:
        return 0.5 * sum((a - b) ** 2 for a, b in zip(r, target, strict=True))

    def g(r: Any) -> tuple[float, ...]:
        return tuple(a - b for a, b in zip(r, target, strict=True))

    return f, g


class MI44ProcrustesTests(unittest.TestCase):
    """MI-44: orthogonal Procrustes on SO(3)."""

    def test_proper_rotation_target_is_reached(self) -> None:
        """MI-44: minimum 0 with det = 1 and R'R = I, from several starts."""
        so = SpecialOrthogonal3()
        rng = random.Random(14)
        r0 = to_flat(rotation(unit((1.0, 2.0, -2.0)), 1.1))  # type: ignore[arg-type]
        f, g = procrustes(r0)
        for _ in range(4):
            start = random_so3(rng)
            for method in (riemannian_steepest_descent, riemannian_conjugate_gradient):
                r = method(so, f, g, start, gradient_tolerance=1e-10)
                self.assertTrue(r.converged, msg=r.message)
                self.assertLess(r.value, 1e-18)
                self.assertLess(
                    max_abs([a - b for a, b in zip(r.x, r0, strict=True)]), 1e-9
                )
                self.assertAlmostEqual(det3(to_rows(r.x, 3, 3)), 1.0, places=12)
                self.assertLess(r.point_residual, 1e-13)

    def test_target_at_distance_near_pi(self) -> None:
        """A start at rotation angle pi - 0.05 from the target converges to it."""
        so = SpecialOrthogonal3()
        axis = unit((0.0, 1.0, 1.0))
        r0 = rotation(unit((1.0, 0.0, 0.0)), 0.4)
        start = mat_mul(r0, rotation(axis, math.pi - 0.05))  # type: ignore[arg-type]
        f, g = procrustes(to_flat(r0))
        r = riemannian_conjugate_gradient(
            so, f, g, to_flat(start), gradient_tolerance=1e-10, max_iterations=3000
        )
        self.assertTrue(r.converged, msg=r.message)
        self.assertLess(r.value, 1e-16)
        self.assertLess(r.point_residual, 1e-12)

    def test_exactly_at_pi_is_stationary_but_not_a_minimum(self) -> None:
        """At angle pi the gradient vanishes and a Hessian eigenvalue is negative."""
        so = SpecialOrthogonal3()
        flip = to_flat(rotation(unit((0.0, 0.0, 1.0)), math.pi))
        f, g = procrustes(
            to_flat([[float(i == j) for j in range(3)] for i in range(3)])
        )
        grad = so.project_tangent(flip, g(flip))
        self.assertLess(max_abs(grad), 1e-15)
        r = riemannian_steepest_descent(so, f, g, flip, gradient_tolerance=1e-12)
        self.assertEqual(r.iterations, 0)
        values = riemannian_hessian_eigenvalues(so, flip, g, lambda x, v: tuple(v))
        self.assertLess(values[0], -0.9)
        self.assertAlmostEqual(f(flip), 4.0, places=12)

    def test_reflection_target_cannot_reach_zero(self) -> None:
        """MI-44: for det R0 = -1 the minimum over SO(3) is 2, not 0.

        Derived: f = 3 - tr(R'R0); for R0 = diag(1, 1, -1) and R of angle a about
        a unit axis n, tr(R'R0) = cos a + (1 - 2 n3^2)(1 - cos a) <= 1.
        """
        so = SpecialOrthogonal3()
        r0 = to_flat([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
        f, g = procrustes(r0)
        rng = random.Random(17)
        # brute force: no sampled rotation does better than 2
        best = min(f(random_so3(rng)) for _ in range(4000))
        self.assertGreaterEqual(best, 2.0 - 1e-12)
        for _ in range(3):
            r = riemannian_conjugate_gradient(
                so, f, g, random_so3(rng), gradient_tolerance=1e-10
            )
            self.assertTrue(r.converged, msg=r.message)
            self.assertAlmostEqual(r.value, 2.0, places=9)
            self.assertAlmostEqual(det3(to_rows(r.x, 3, 3)), 1.0, places=12)
        with self.assertRaises(ValueError):
            so.check_point(r0)
        self.assertGreater(f(r.x), 1.9)

    def test_tiny_steps(self) -> None:
        """A start at 1e-9 from the target stops quickly and stays orthogonal."""
        so = SpecialOrthogonal3()
        r0 = to_flat(rotation(unit((1.0, 1.0, 1.0)), 0.8))  # type: ignore[arg-type]
        near = so.retract(
            r0, tuple(1e-9 * c for c in tangent_sample(so, r0, random.Random(3)))
        )
        f, g = procrustes(r0)
        r = riemannian_steepest_descent(so, f, g, near, gradient_tolerance=1e-8)
        self.assertTrue(r.converged)
        self.assertLessEqual(r.iterations, 3)
        self.assertLess(r.point_residual, 1e-14)


# --- MI-46 --------------------------------------------------------------


class MI46ProductTests(unittest.TestCase):
    """MI-46: product of a sphere and a Euclidean space."""

    def setUp(self) -> None:
        """Build S^2 x R^2 with a coupled objective f = |y - B x|^2/2 + x'Dx."""
        self.m = ProductManifold(Sphere(3), EuclideanSpace(2))
        self.b = [[1.0, 2.0, 0.0], [0.0, 1.0, -1.0]]

    def f(self, z: Any) -> float:
        """Objective with cross coupling between the blocks."""
        x, y = z[:3], z[3:]
        bx = [sum(self.b[i][j] * x[j] for j in range(3)) for i in range(2)]
        return 0.5 * sum((y[i] - bx[i]) ** 2 for i in range(2)) + sum(
            d * c * c for d, c in zip(D3, x, strict=True)
        )

    def grad(self, z: Any) -> tuple[float, ...]:
        """Ambient gradient of the objective."""
        x, y = z[:3], z[3:]
        r = [y[i] - sum(self.b[i][j] * x[j] for j in range(3)) for i in range(2)]
        gx = [
            2 * D3[j] * x[j] - sum(self.b[i][j] * r[i] for i in range(2))
            for j in range(3)
        ]
        return (*gx, *r)

    def test_metric_is_the_sum_of_block_metrics(self) -> None:
        """MI-46: <u, v> over the product equals the sum of the block dot products."""
        z = (*unit((1.0, 2.0, 2.0)), 0.3, -0.4)
        rng = random.Random(0)
        u = tangent_sample(self.m, z, rng)
        v = tangent_sample(self.m, z, rng)
        want = sum(a * b for a, b in zip(u[:3], v[:3], strict=True)) + sum(
            a * b for a, b in zip(u[3:], v[3:], strict=True)
        )
        self.assertAlmostEqual(self.m.inner(z, u, v), want, places=14)
        self.assertAlmostEqual(self.m.norm(z, u) ** 2, self.m.inner(z, u, u), places=13)
        # tangent check blocks: sphere block orthogonal to x, flat block free
        self.assertLess(self.m.check_tangent(z, u), 1e-14)

    def test_dimension_mismatch_is_refused(self) -> None:
        """MI-46: wrong-length points and vectors raise."""
        z = (*unit((1.0, 2.0, 2.0)), 0.3, -0.4)
        with self.assertRaises(ValueError):
            self.m.check_point(z[:-1])
        with self.assertRaises(ValueError):
            self.m.retract(z, (0.0,) * 4)
        with self.assertRaises(ValueError):
            self.m.inner(z, (0.0,) * 5, (0.0,) * 4)
        with self.assertRaises(ValueError):
            ProductManifold()
        with self.assertRaises(TypeError):
            ProductManifold(Sphere(3), object())  # type: ignore[arg-type]

    def test_gradient_through_the_retraction(self) -> None:
        """MI-46: the product gradient matches the retraction quotient."""
        z = (*unit((1.0, 2.0, 2.0)), 0.3, -0.4)
        v = tangent_sample(self.m, z, random.Random(2))
        report = check_gradient(self.m, self.f, self.grad, z, v)
        self.assertLess(report.relative_error, 1e-7)

        # the coupling matters: dropping the cross term fails the same check
        def uncoupled(z2: Any) -> tuple[float, ...]:
            full = self.grad(z2)
            return (*[2 * D3[j] * z2[j] for j in range(3)], *full[3:])

        self.assertGreater(
            check_gradient(self.m, self.f, uncoupled, z, v).relative_error, 1e-3
        )

    def test_optimization_on_the_product(self) -> None:
        """Both methods converge on the product; the sphere block stays unit."""
        z0 = (*unit((1.0, 1.0, 1.0)), 2.0, 2.0)
        results = []
        for method in (riemannian_steepest_descent, riemannian_conjugate_gradient):
            r = method(self.m, self.f, self.grad, z0, gradient_tolerance=1e-7)
            self.assertTrue(r.converged, msg=r.message)
            self.assertAlmostEqual(math.hypot(*r.x[:3]), 1.0, places=13)
            # y minimizes the quadratic part exactly: y = B x at a stationary point
            by = [sum(self.b[i][j] * r.x[j] for j in range(3)) for i in range(2)]
            self.assertLess(
                max_abs([a - b for a, b in zip(r.x[3:], by, strict=True)]), 1e-5
            )
            results.append(r.value)
        # with y = B x the objective is x'Dx, minimized on the sphere at e1: value 1
        self.assertAlmostEqual(results[0], 1.0, places=9)
        self.assertAlmostEqual(results[1], 1.0, places=9)

    def test_bad_retraction_mutants_are_detected(self) -> None:
        """MI-46: retractions off the sphere or with R(0) != x fail the check."""
        z = (*unit((1.0, 2.0, 2.0)), 0.3, -0.4)
        v = tangent_sample(self.m, z, random.Random(5))
        self.assertTrue(check_retraction(self.m, z, v).consistent)

        class NoNormalization:
            """Mutant: x + v on the sphere block (leaves the sphere)."""

            def __getattr__(self, name: str) -> Any:
                return getattr(ProductManifold(Sphere(3), EuclideanSpace(2)), name)

            def retract(self, x: Any, v: Any) -> Any:
                return tuple(a + b for a, b in zip(x, v, strict=True))

        off = check_retraction(NoNormalization(), z, v)  # type: ignore[arg-type]
        self.assertFalse(off.consistent)
        self.assertGreater(off.max_point_residual, 1e-3)

        class Shifted:
            """Mutant: R_x(0) != x."""

            def __getattr__(self, name: str) -> Any:
                return getattr(ProductManifold(Sphere(3), EuclideanSpace(2)), name)

            def retract(self, x: Any, v: Any) -> Any:
                base = ProductManifold(Sphere(3), EuclideanSpace(2)).retract(x, v)
                return (*base[:3], base[3] + 0.1, *base[4:])

        shifted = check_retraction(Shifted(), z, v)  # type: ignore[arg-type]
        self.assertFalse(shifted.consistent)
        self.assertGreater(shifted.identity_error, 0.05)

    def test_transport_and_hvp_are_blockwise(self) -> None:
        """The product transport and Hessian act blockwise."""
        sph = Sphere(3)
        z = (*unit((1.0, 2.0, 2.0)), 0.3, -0.4)
        w = (*unit((2.0, -1.0, 2.0)), 1.0, 1.0)
        rng = random.Random(8)
        u = tangent_sample(self.m, z, rng)
        got = self.m.transport(z, w, u)
        self.assertEqual(got[:3], sph.transport(z[:3], w[:3], u[:3]))
        self.assertEqual(got[3:], u[3:])
        self.assertTrue(self.m.transport_available())


# --- result conventions and options -------------------------------------


class ResultTests(unittest.TestCase):
    """Result fields, statuses and option validation."""

    def setUp(self) -> None:
        """Build a common sphere problem."""
        self.s = Sphere(3)
        self.x0 = unit((0.5, 0.6, 0.7))

    def test_optimization_result_view_and_counts(self) -> None:
        """The common view carries the objective count; counts are consistent."""
        r = riemannian_steepest_descent(self.s, rayleigh, rayleigh_grad, self.x0)
        view = r.as_optimization_result()
        self.assertEqual(view.evaluations, r.objective_evaluations)
        self.assertEqual(view.x, r.x)
        self.assertTrue(view.converged)
        self.assertEqual(r.gradient_evaluations, r.iterations + 1)
        self.assertEqual(len(r.gradient_norm_history), r.iterations + 1)
        self.assertEqual(r.gradient_norm_history[-1], r.gradient_norm)
        self.assertGreaterEqual(r.retractions, r.iterations)
        self.assertEqual(r.algorithm, "steepest_descent")

    def test_iteration_limit_is_not_convergence(self) -> None:
        """Hitting the limit reports max_iterations with converged False."""
        r = riemannian_steepest_descent(
            self.s, rayleigh, rayleigh_grad, self.x0, max_iterations=2
        )
        self.assertEqual(
            (r.status, r.stop_reason, r.converged),
            ("max_iterations", "max_iterations", False),
        )
        self.assertEqual(r.iterations, 2)

    def test_nonfinite_gradient_never_maps_to_success(self) -> None:
        """A NaN gradient after the first step gives status nonfinite."""
        calls = {"n": 0}

        def grad(x: Any) -> tuple[float, ...]:
            calls["n"] += 1
            return rayleigh_grad(x) if calls["n"] == 1 else (math.nan, 0.0, 0.0)

        r = riemannian_steepest_descent(self.s, rayleigh, grad, self.x0)
        self.assertEqual((r.status, r.converged), ("nonfinite", False))
        with self.assertRaises(ValueError):
            riemannian_steepest_descent(
                self.s, rayleigh, lambda x: (math.nan,) * 3, self.x0
            )

    def test_search_that_fails_on_nonfinite_values_is_nonfinite(self) -> None:
        """An objective that is NaN away from x0 gives status nonfinite."""
        x0 = self.x0

        def f(x: Any) -> float:
            return rayleigh(x) if x == x0 else math.nan

        r = riemannian_steepest_descent(self.s, f, rayleigh_grad, x0, max_backtracks=5)
        self.assertEqual(
            (r.status, r.stop_reason, r.converged),
            ("nonfinite", "nonfinite_objective", False),
        )
        self.assertEqual((r.retraction_failures, r.nonfinite_values), (0, 6))
        self.assertEqual(r.x, x0)

    def test_search_that_fails_on_retraction_errors_is_stagnation(self) -> None:
        """A retraction that always raises gives stagnation and its own counter."""

        class Broken(Sphere):
            """Sphere whose retraction always fails."""

            def retract(self, x: Any, v: Any) -> Any:
                raise ValueError("no retraction")

        r = riemannian_steepest_descent(
            Broken(3), rayleigh, rayleigh_grad, self.x0, max_backtracks=5
        )
        self.assertEqual((r.status, r.stop_reason), ("stagnation", "line_search"))
        self.assertEqual((r.retraction_failures, r.nonfinite_values), (6, 0))
        self.assertEqual(r.objective_evaluations, 1)

    def test_mixed_failures_are_stagnation(self) -> None:
        """Retraction errors and NaN values together are not reported as nonfinite."""
        x0 = self.x0
        s = self.s

        class Fragile(Sphere):
            """Sphere that refuses long steps."""

            def retract(self, x: Any, v: Any) -> Any:
                if math.hypot(*v) > 1e-3:
                    raise ValueError("step too long")
                return s.retract(x, v)

        r = riemannian_steepest_descent(
            Fragile(3),
            lambda x: rayleigh(x) if x == x0 else math.nan,
            rayleigh_grad,
            x0,
            max_backtracks=30,
        )
        self.assertEqual(r.status, "stagnation")
        self.assertGreater(r.retraction_failures, 0)
        self.assertGreater(r.nonfinite_values, 0)

    def test_retraction_failure_is_counted_and_survived(self) -> None:
        """A retraction that raises for long steps shrinks the step."""
        s = self.s

        class Fragile(Sphere):
            """Sphere whose retraction refuses steps longer than 0.2."""

            def retract(self, x: Any, v: Any) -> Any:
                if math.hypot(*v) > 0.2:
                    raise ValueError("step too long")
                return s.retract(x, v)

        r = riemannian_steepest_descent(Fragile(3), rayleigh, rayleigh_grad, self.x0)
        self.assertTrue(r.converged)
        self.assertGreater(r.retraction_failures, 0)

    def test_invalid_inputs(self) -> None:
        """Bad starts and options are refused."""
        with self.assertRaises(ValueError):
            riemannian_steepest_descent(
                self.s, rayleigh, rayleigh_grad, (1.0, 1.0, 1.0)
            )
        with self.assertRaises(ValueError):
            riemannian_steepest_descent(self.s, rayleigh, rayleigh_grad, (1.0, 0.0))
        with self.assertRaises(ValueError):
            riemannian_steepest_descent(
                self.s, rayleigh, rayleigh_grad, self.x0, shrink=1.5
            )
        with self.assertRaises(ValueError):
            riemannian_steepest_descent(
                self.s, rayleigh, rayleigh_grad, self.x0, sufficient_decrease=0.0
            )
        with self.assertRaises(ValueError):
            riemannian_steepest_descent(
                self.s, rayleigh, rayleigh_grad, self.x0, max_iterations=0
            )
        with self.assertRaises(ValueError):
            riemannian_conjugate_gradient(
                self.s, rayleigh, rayleigh_grad, self.x0, beta_rule="hs"
            )
        with self.assertRaises(ValueError):
            riemannian_steepest_descent(self.s, rayleigh, lambda x: (0.0, 0.0), self.x0)
        with self.assertRaises(TypeError):
            riemannian_steepest_descent(object(), rayleigh, rayleigh_grad, self.x0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            riemannian_steepest_descent(
                self.s, lambda x: math.nan, rayleigh_grad, self.x0
            )

    def test_conjugate_gradient_needs_a_transport(self) -> None:
        """A manifold without transport is refused by the conjugate gradient only."""
        s = self.s

        class NoTransport:
            """Sphere without a transport method."""

            name = "no-transport"
            ambient_size = 3
            dimension = 2

            def __getattr__(self, name: str) -> Any:
                if name == "transport":
                    raise AttributeError(name)
                return getattr(s, name)

            check_point = s.check_point
            check_tangent = s.check_tangent
            inner = s.inner
            norm = s.norm
            project_tangent = s.project_tangent
            retract = s.retract

        m = NoTransport()
        self.assertIsInstance(m, Manifold)
        self.assertNotIsInstance(m, TransportManifold)
        r = riemannian_steepest_descent(m, rayleigh, rayleigh_grad, self.x0)  # type: ignore[arg-type]
        self.assertTrue(r.converged)
        with self.assertRaises(TypeError):
            riemannian_conjugate_gradient(m, rayleigh, rayleigh_grad, self.x0)  # type: ignore[arg-type]

    def test_conjugate_gradient_variants_and_resets(self) -> None:
        """Fletcher-Reeves converges too; resets and restarts are counted."""
        s = Sphere(20)
        d = tuple(1.0 + i for i in range(20))

        def f(x: Any) -> float:
            return sum(a * c * c for a, c in zip(d, x, strict=True))

        def g(x: Any) -> tuple[float, ...]:
            return tuple(2 * a * c for a, c in zip(d, x, strict=True))

        x0 = random_unit(random.Random(40), 20)
        pr = riemannian_conjugate_gradient(s, f, g, x0, gradient_tolerance=1e-7)
        fr = riemannian_conjugate_gradient(
            s, f, g, x0, beta_rule="fletcher_reeves", gradient_tolerance=1e-7
        )
        self.assertTrue(pr.converged and fr.converged)
        self.assertAlmostEqual(pr.value, 1.0, places=12)
        self.assertAlmostEqual(fr.value, 1.0, places=12)
        self.assertEqual(fr.algorithm, "conjugate_gradient_fr")
        self.assertEqual(pr.algorithm, "conjugate_gradient_pr_plus")
        # restart period = dimension = 19; no descent reset on this problem
        self.assertEqual(pr.resets, 0)
        self.assertEqual(pr.restarts, pr.iterations // 19)
        self.assertGreater(pr.iterations, 19)
        every = riemannian_conjugate_gradient(
            s, f, g, x0, restart_every=1, gradient_tolerance=1e-7
        )
        self.assertEqual(every.restarts, every.iterations)
        self.assertTrue(every.converged)

    def test_search_directions_are_tangent_and_values_decrease(self) -> None:
        """Every retraction argument is tangent; accepted values never rise.

        The first catches a conjugate gradient that skips the transport of the
        old direction, the second an Armijo test with the wrong sign.
        """
        s = Sphere(6)
        d = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        seen: list[float] = []

        class Spy(Sphere):
            """Sphere that records the tangency residual of every step."""

            def retract(self, x: Any, v: Any) -> Any:
                seen.append(self.check_tangent(x, v, tolerance=math.inf))
                return super().retract(x, v)

        def f(x: Any) -> float:
            return sum(a * c * c for a, c in zip(d, x, strict=True))

        def g(x: Any) -> tuple[float, ...]:
            return tuple(2 * a * c for a, c in zip(d, x, strict=True))

        x0 = random_unit(random.Random(77), 6)
        riemannian_conjugate_gradient(Spy(6), f, g, x0, gradient_tolerance=1e-7)
        self.assertGreater(len(seen), 10)
        self.assertLess(max(seen), 1e-12)
        values: list[float] = []

        def recording(x: Any) -> tuple[float, ...]:
            values.append(f(x))
            return g(x)

        for method in (riemannian_steepest_descent, riemannian_conjugate_gradient):
            values.clear()
            method(
                s,
                f,
                recording,
                x0,
                initial_step=5.0,
                sufficient_decrease=0.99,
                gradient_tolerance=1e-6,
            )
            self.assertGreater(len(values), 5)
            rises = [
                b - a
                for a, b in pairwise(values)
                if b - a > 8 * 2.0**-52 * max(abs(a), 1.0)
            ]
            self.assertEqual(rises, [])

    def test_beta_formulas_are_pinned_on_the_first_three_directions(self) -> None:
        """Search directions 1 to 3 equal -g + beta T(d) with hand-built beta.

        At seed 15 the Polak-Ribiere value of the third direction is negative
        (the plus clips it to zero) and differs from Fletcher-Reeves at every
        step, so beta = 0, PR without the plus, PR replaced by FR and an
        inverted FR all change a recorded direction.
        """
        n = 6
        d = tuple(1.0 + 0.7 * i for i in range(n))

        def run(rule: str) -> tuple[list[Any], list[Any], Any]:
            events: list[tuple[str, tuple[float, ...]]] = []

            class Spy(Sphere):
                """Sphere that logs every retraction argument."""

                def retract(self, x: Any, v: Any) -> Any:
                    events.append(("r", tuple(v)))
                    return super().retract(x, v)

            def g(x: Any) -> tuple[float, ...]:
                events.append(("g", tuple(x)))
                return tuple(2 * a * c for a, c in zip(d, x, strict=True))

            def f(x: Any) -> float:
                return sum(a * c * c for a, c in zip(d, x, strict=True))

            result = riemannian_conjugate_gradient(
                Spy(n),
                f,
                g,
                random_unit(random.Random(15), n),
                beta_rule=rule,
                max_iterations=4,
            )
            points = [e[1] for e in events if e[0] == "g"]
            first_trials: list[tuple[float, ...]] = []
            fresh = False
            for kind, vec in events:
                if kind == "g":
                    fresh = True
                elif fresh:
                    first_trials.append(vec)
                    fresh = False
            return points, first_trials, result

        def dot(a: Any, b: Any) -> float:
            return math.fsum(p * q for p, q in zip(a, b, strict=True))

        def project(x: Any, z: Any) -> list[float]:
            c = dot(x, z)
            return [zi - c * xi for xi, zi in zip(x, z, strict=True)]

        for rule in ("polak_ribiere_plus", "fletcher_reeves"):
            points, trials, result = run(rule)
            self.assertEqual((result.resets, result.restarts), (0, 0))
            self.assertGreaterEqual(len(trials), 4)
            grads = [
                project(x, [2 * a * c for a, c in zip(d, x, strict=True)])
                for x in points
            ]
            direction = [-c for c in grads[0]]
            seen_negative = False
            for k in range(1, 4):
                x_new = points[k]
                old_g = project(x_new, grads[k - 1])
                old_d = project(x_new, direction)
                den = dot(grads[k - 1], grads[k - 1])
                fr = dot(grads[k], grads[k]) / den
                diff = [a - b for a, b in zip(grads[k], old_g, strict=True)]
                pr_raw = dot(grads[k], diff) / den
                self.assertNotAlmostEqual(fr, pr_raw, places=3)
                seen_negative |= pr_raw < 0.0
                beta = fr if rule == "fletcher_reeves" else max(0.0, pr_raw)
                direction = [
                    -a + beta * b for a, b in zip(grads[k], old_d, strict=True)
                ]
                got = trials[k]
                cosine = dot(got, direction) / math.sqrt(
                    dot(got, got) * dot(direction, direction)
                )
                self.assertAlmostEqual(cosine, 1.0, places=12, msg=f"{rule} k={k}")
            if rule == "polak_ribiere_plus":
                self.assertTrue(seen_negative)

    def test_projection_transport_is_tangent_and_raw_vector_is_not(self) -> None:
        """The transport lands in T_y; the untransported vector is refused there."""
        s = Sphere(4)
        rng = random.Random(51)
        x, y = random_unit(rng, 4), random_unit(rng, 4)
        v = tangent_sample(s, x, rng)
        self.assertLess(s.check_tangent(y, s.transport(x, y, v)), 1e-14)
        with self.assertRaises(ValueError):
            s.check_tangent(y, v)  # untransported v is not tangent at y


@unittest.skipUnless(os.environ.get("UNCERTIS_SLOW") == "1", "slow tier")
class LargeSphereTests(unittest.TestCase):
    """Slow tier: a large sphere without any dense object."""

    def test_sphere_with_a_hundred_thousand_coordinates(self) -> None:
        """Rayleigh quotient with a diagonal matrix and n = 10^5."""
        n = 100_000
        s = Sphere(n)
        d = [1.0 + (i % 7) * 0.5 for i in range(n)]
        d[17] = 0.25

        def f(x: Any) -> float:
            return sum(a * c * c for a, c in zip(d, x, strict=True))

        def g(x: Any) -> tuple[float, ...]:
            return tuple(2 * a * c for a, c in zip(d, x, strict=True))

        x0 = random_unit(random.Random(99), n)
        r = riemannian_conjugate_gradient(
            s, f, g, x0, gradient_tolerance=1e-6, max_iterations=300
        )
        self.assertAlmostEqual(r.value, 0.25, places=6)


if __name__ == "__main__":
    unittest.main()
