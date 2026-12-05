"""Tests of the polar retraction and the Riemannian L-BFGS (ADR-0442).

Requirement rows MR-09-02 (polar retraction) and MR-09-03 (quasi-Newton with
transport). Expected values come from routes that do not import the modules
under test: a Newton-Schulz iteration and a Sylvester test for the polar
factor, the closed form of a rotation block, exact ``Fraction`` BFGS matrices
for the two-loop recursion, the closed spectrum of the path-graph Laplacian
and the closed optimum of the Brockett cost (von Neumann trace inequality
for a diagonal matrix pair).
"""

from __future__ import annotations

import importlib.util
import math
import random
import sys
import unittest
from fractions import Fraction
from typing import Any
from unittest import mock

from uncertis.numerics.optimize import (
    PolarStiefel,
    Sphere,
    Stiefel,
    SymmetricPositiveDefinite,
    check_retraction,
    check_vector_transport,
    riemannian_conjugate_gradient,
    riemannian_lbfgs,
)
from uncertis.numerics.optimize.unconstrained.lbfgs import two_loop_direction

# the package attribute ``riemannian_lbfgs`` is the function; the module is here
lbfgs_module = sys.modules["uncertis.numerics.optimize.manifold.lbfgs"]

# --- independent helpers -------------------------------------------------

Mat = list[list[float]]


def mm(a: Mat, b: Mat) -> Mat:
    """Plain-loop matrix product."""
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def tr(a: Mat) -> Mat:
    """Transpose."""
    return [list(col) for col in zip(*a, strict=True)]


def fro(a: Mat) -> float:
    """Frobenius norm."""
    return math.sqrt(sum(v * v for row in a for v in row))


def flat(a: Mat) -> tuple[float, ...]:
    """Row-major flattening."""
    return tuple(v for row in a for v in row)


def mat(v: tuple[float, ...] | list[float], n: int, p: int) -> Mat:
    """Reshape a flat vector."""
    return [list(v[i * p : (i + 1) * p]) for i in range(n)]


def sub(a: Mat, b: Mat) -> Mat:
    """Difference."""
    return [
        [x - y for x, y in zip(r, s, strict=True)] for r, s in zip(a, b, strict=True)
    ]


def gram_schmidt(a: Mat) -> Mat:
    """Orthonormal columns by modified Gram-Schmidt."""
    cols = [list(c) for c in zip(*a, strict=True)]
    out: list[list[float]] = []
    for c in cols:
        for q in out:
            d = sum(x * y for x, y in zip(c, q, strict=True))
            c = [x - d * y for x, y in zip(c, q, strict=True)]
        nrm = math.sqrt(sum(x * x for x in c))
        out.append([x / nrm for x in c])
    return tr(out)


def random_stiefel(rng: random.Random, n: int, p: int) -> Mat:
    """Return a random point of St(n, p)."""
    return gram_schmidt([[rng.gauss(0.0, 1.0) for _ in range(p)] for _ in range(n)])


def tangent_of(x: Mat, z: Mat) -> Mat:
    """``Z - X sym(X'Z)``, written here."""
    xz = mm(tr(x), z)
    s = [[0.5 * (xz[i][j] + xz[j][i]) for j in range(len(xz))] for i in range(len(xz))]
    xs = mm(x, s)
    return sub(z, xs)


def random_tangent(rng: random.Random, x: Mat, scale: float = 1.0) -> Mat:
    """Return a random tangent matrix at ``x``."""
    n, p = len(x), len(x[0])
    z = [[scale * rng.gauss(0.0, 1.0) for _ in range(p)] for _ in range(n)]
    return tangent_of(x, z)


def newton_schulz_polar(a: Mat, iterations: int = 60) -> Mat:
    """Polar factor by ``Z <- Z (3 I - Z'Z) / 2`` from ``A / ||A||_F``.

    Converges to the orthogonal polar factor when every singular value of the
    start lies in ``(0, sqrt 3)``, which ``A / ||A||_F`` guarantees.
    """
    z = [[v / fro(a) for v in row] for row in a]
    p = len(a[0])
    for _ in range(iterations):
        g = mm(tr(z), z)
        m = [[(3.0 if i == j else 0.0) - g[i][j] for j in range(p)] for i in range(p)]
        z = [[0.5 * v for v in row] for row in mm(z, m)]
    return z


def leading_minors_positive(s: Mat) -> bool:
    """Sylvester test for a symmetric matrix (small, plain determinants)."""

    def det(m: Mat) -> float:
        if len(m) == 1:
            return m[0][0]
        return sum(
            (-1) ** j * m[0][j] * det([r[:j] + r[j + 1 :] for r in m[1:]])
            for j in range(len(m))
        )

    return all(det([r[:k] for r in s[:k]]) > 0.0 for k in range(1, len(s) + 1))


class _NegatedTransport:
    """Mixin: the projection transport with the wrong sign."""

    def transport(self, x: Any, y: Any, v: Any) -> Any:
        return tuple(-c for c in super().transport(x, y, v))  # type: ignore[misc]


class _BadSphere(_NegatedTransport, Sphere):
    """Sphere whose transport has the wrong sign (mutant)."""


class _BadStiefel(_NegatedTransport, Stiefel):
    """Stiefel whose transport has the wrong sign (mutant)."""


# --- the polar retraction ------------------------------------------------


class PolarRetractionTests(unittest.TestCase):
    """MR-09-02: the polar retraction on the Stiefel manifold."""

    def test_zero_step_returns_the_point(self) -> None:
        """``R_x(0) = x``."""
        rng = random.Random(1)
        man = PolarStiefel(6, 3)
        x = flat(random_stiefel(rng, 6, 3))
        y = man.retract(x, (0.0,) * 18)
        self.assertLess(max(abs(a - b) for a, b in zip(x, y, strict=True)), 1e-14)

    def test_rotation_block_closed_form(self) -> None:
        """Hand case: ``X = [e1 e2]``, ``V = a [[0,1],[-1,0],[0,0]]``.

        ``A = X + V`` is ``sqrt(1 + a^2)`` times a rotation, so its polar
        factor is ``A / sqrt(1 + a^2)`` exactly.
        """
        a = 0.75
        x = ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0))
        v = ((0.0, a), (-a, 0.0), (0.0, 0.0))
        got = PolarStiefel(3, 2).retract(
            flat([list(r) for r in x]), flat([list(r) for r in v])
        )
        k = math.sqrt(1.0 + a * a)
        want = (1.0 / k, a / k, -a / k, 1.0 / k, 0.0, 0.0)
        self.assertLess(max(abs(g - w) for g, w in zip(got, want, strict=True)), 1e-14)

    def test_equals_closest_orthonormal_matrix(self) -> None:
        """The result is the Frobenius-closest matrix with orthonormal columns.

        Independent routes: a Newton-Schulz iteration, the characterization
        ``Z'A`` symmetric positive definite (Sylvester minors), and a sampling
        of other orthonormal matrices that are never closer.
        """
        rng = random.Random(2)
        man = PolarStiefel(7, 3)
        for _ in range(5):
            x = random_stiefel(rng, 7, 3)
            v = random_tangent(rng, x, 0.8)
            a = [
                [p + q for p, q in zip(r, s, strict=True)]
                for r, s in zip(x, v, strict=True)
            ]
            z = mat(man.retract(flat(x), flat(v)), 7, 3)
            self.assertLess(
                fro(
                    sub(
                        mm(tr(z), z),
                        [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)],
                    )
                ),
                1e-13,
            )
            self.assertLess(fro(sub(z, newton_schulz_polar(a))), 1e-12)
            za = mm(tr(z), a)
            self.assertLess(fro(sub(za, tr(za))), 1e-12)
            self.assertTrue(leading_minors_positive(za))
            best = fro(sub(a, z))
            for _ in range(40):
                other = gram_schmidt(
                    [[c + 0.3 * rng.gauss(0.0, 1.0) for c in row] for row in z]
                )
                self.assertGreaterEqual(fro(sub(a, other)), best - 1e-12)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy not installed")
    def test_against_numpy_svd(self) -> None:
        """Optional comparator: ``U V'`` of the thin SVD (not the oracle of record)."""
        import numpy as np

        rng = random.Random(3)
        man = PolarStiefel(6, 2)
        x = random_stiefel(rng, 6, 2)
        v = random_tangent(rng, x, 1.5)
        a = np.array(x) + np.array(v)
        u, _, vt = np.linalg.svd(a, full_matrices=False)
        got = np.array(mat(man.retract(flat(x), flat(v)), 6, 2))
        self.assertLess(float(np.abs(got - u @ vt).max()), 1e-12)

    def test_first_order_taylor_ratio(self) -> None:
        """``R_x(t xi) = x + t xi + O(t^2)`` with a bounded second-order ratio."""
        rng = random.Random(4)
        man = PolarStiefel(6, 2)
        x = random_stiefel(rng, 6, 2)
        v = flat(random_tangent(rng, x))
        check = check_retraction(man, flat(x), v)
        self.assertTrue(check.consistent)
        self.assertTrue(check.conclusive)
        self.assertAlmostEqual(check.slope, 2.0, delta=0.1)
        ratios = []
        for t in (1e-2, 1e-3):
            r = man.retract(flat(x), tuple(t * c for c in v))
            e = math.sqrt(
                sum((a - b - t * c) ** 2 for a, b, c in zip(r, flat(x), v, strict=True))
            )
            ratios.append(e / t**2)
        self.assertLess(abs(ratios[0] - ratios[1]) / ratios[1], 0.02)
        # sharp oracle (derived here): the limit of e/t^2 is ||X V'V||_F / 2,
        # and the t^2 term is normal, so the retraction is second order
        vtv = mm(tr(mat(v, 6, 2)), mat(v, 6, 2))
        limit = 0.5 * fro(mm(x, vtv))
        self.assertLess(abs(ratios[1] - limit) / limit, 1e-3)
        t = 1e-3
        r = man.retract(flat(x), tuple(t * c for c in v))
        second = [(a - b - t * c) / t**2 for a, b, c in zip(r, flat(x), v, strict=True)]
        along = tangent_of(x, mat(second, 6, 2))
        self.assertLess(fro(along), 5e-3 * limit)

    def test_long_tangent_steps_stay_on_the_manifold_or_are_refused(self) -> None:
        """``X = [e1 e2] Q``, ``V = b e3 e1' Q``: the polar factor is closed form.

        Gram-route error is about ``eps (1 + b^2)``; the Newton-Schulz
        correction keeps the result on the manifold up to ``b = 3e6``.
        """
        c, sn = math.cos(0.7), math.sin(0.7)
        q = [[c, -sn], [sn, c]]
        x = mm([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], q)
        man = PolarStiefel(3, 2)
        for b in (1e2, 1e4, 1e5, 3e6):
            v = mm([[0.0, 0.0], [0.0, 0.0], [b, 0.0]], q)
            z = man.retract(flat(x), flat(v))
            self.assertLess(man.check_point(z), 1e-12, b)
            k = math.sqrt(1.0 + b * b)
            want = flat(mm([[1.0 / k, 0.0], [0.0, 1.0], [b / k, 0.0]], q))
            self.assertLess(
                max(abs(a - w) for a, w in zip(z, want, strict=True)), 1e-10, b
            )
        # beyond the edge the point is refused, never returned off the manifold
        v = mm([[0.0, 0.0], [0.0, 0.0], [1e8, 0.0]], q)
        try:
            z = man.retract(flat(x), flat(v))
        except ValueError:
            pass
        else:
            self.assertLess(man.check_point(z), 1e-9)

    def test_one_column_is_the_sphere_retraction_not_the_exponential(self) -> None:
        """For ``p = 1`` the polar factor is ``(x + v)/||x + v||``; not ``exp``."""
        x = (0.0, 0.6, 0.8)
        v = (1.0, 0.0, 0.0)
        polar = PolarStiefel(3, 1).retract(x, v)
        sphere = Sphere(3).retract(x, v)
        self.assertLess(
            max(abs(a - b) for a, b in zip(polar, sphere, strict=True)), 1e-15
        )
        exponential = tuple(
            c * math.cos(1.0) + w * math.sin(1.0) for c, w in zip(x, v, strict=True)
        )
        self.assertGreater(
            max(abs(a - b) for a, b in zip(polar, exponential, strict=True)), 0.05
        )

    def test_differs_from_qr_retraction_and_both_are_stiefel_points(self) -> None:
        """For ``p > 1`` the two retractions give different points."""
        rng = random.Random(5)
        x = random_stiefel(rng, 6, 3)
        v = flat(random_tangent(rng, x, 0.7))
        qr = Stiefel(6, 3).retract(flat(x), v)
        polar = PolarStiefel(6, 3).retract(flat(x), v)
        self.assertGreater(
            max(abs(a - b) for a, b in zip(qr, polar, strict=True)), 1e-3
        )
        self.assertLess(Stiefel(6, 3).check_point(polar), 1e-12)

    def test_rank_deficient_is_refused(self) -> None:
        """``X + V = 0`` has no polar factor."""
        x = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            PolarStiefel(3, 2).retract(x, tuple(-c for c in x))

    def test_labels(self) -> None:
        """The class says which retraction it uses."""
        self.assertEqual(PolarStiefel(3, 2).name, "stiefel_polar")
        self.assertEqual(Stiefel(3, 2).name, "stiefel")
        rng = random.Random(6)
        x = flat(random_stiefel(rng, 4, 2))
        man = Stiefel(4, 2)
        v = flat(random_tangent(rng, mat(x, 4, 2)))
        self.assertEqual(man.polar_retract(x, v), PolarStiefel(4, 2).retract(x, v))


# --- the two-loop recursion and the transport check -------------------------


class TwoLoopTests(unittest.TestCase):
    """The recursion equals the explicit BFGS matrix built in exact arithmetic."""

    def test_two_loop_equals_dense_bfgs_in_fractions(self) -> None:
        """``H = (I - r s y') H (I - r y s') + r s s'`` from ``gamma I``."""
        rng = random.Random(7)
        n = 5
        pairs_f: list[tuple[list[Fraction], list[Fraction]]] = []
        records = []
        while len(pairs_f) < 3:
            s = [rng.uniform(-1, 1) for _ in range(n)]
            y = [si + 0.3 * rng.uniform(-1, 1) for si in s]
            if sum(a * b for a, b in zip(s, y, strict=True)) > 0.1:
                sf = [Fraction(c) for c in s]
                yf = [Fraction(c) for c in y]
                pairs_f.append((sf, yf))
                records.append(
                    (
                        tuple(s),
                        tuple(y),
                        1.0 / sum(a * b for a, b in zip(s, y, strict=True)),
                    )
                )
        s_last, y_last = pairs_f[-1]
        gamma = sum(a * b for a, b in zip(s_last, y_last, strict=True)) / sum(
            a * a for a in y_last
        )
        h = [[gamma if i == j else Fraction(0) for j in range(n)] for i in range(n)]
        for s, y in pairs_f:
            rho = 1 / sum(a * b for a, b in zip(s, y, strict=True))
            left = [
                [(1 if i == j else 0) - rho * s[i] * y[j] for j in range(n)]
                for i in range(n)
            ]
            right = [
                [(1 if i == j else 0) - rho * y[i] * s[j] for j in range(n)]
                for i in range(n)
            ]
            lh = [
                [sum(left[i][k] * h[k][j] for k in range(n)) for j in range(n)]
                for i in range(n)
            ]
            h = [
                [
                    sum(lh[i][k] * right[k][j] for k in range(n)) + rho * s[i] * s[j]
                    for j in range(n)
                ]
                for i in range(n)
            ]
        g = tuple(rng.uniform(-1, 1) for _ in range(n))
        want = [sum(h[i][j] * Fraction(g[j]) for j in range(n)) for i in range(n)]
        got = two_loop_direction(g, [(s, y) for s, y, _ in records])
        self.assertLess(
            max(abs(float(w) - c) for w, c in zip(want, got, strict=True)), 1e-12
        )
        # secant equation: H y_newest = s_newest
        sec = two_loop_direction(
            tuple(float(c) for c in y_last), [(s, y) for s, y, _ in records]
        )
        self.assertLess(
            max(abs(float(c) - a) for c, a in zip(s_last, sec, strict=True)), 1e-12
        )


class MemoryTransportTests(unittest.TestCase):
    """The pairs handed to the two-loop recursion are tangent and admissible."""

    def test_every_pair_is_tangent_at_the_iterate_and_has_positive_curvature(
        self,
    ) -> None:
        """Spy on the recursion: ``s``, ``y`` tangent at ``x`` and ``<s, y> > 0``.

        Without the transport of the old pairs the stored vectors stay tangent
        at an earlier point and fail the tangency check.
        """
        n = 30
        f, g, _ = rayleigh_path(n)
        seen = {"calls": 0, "pairs": 0}
        original = lbfgs_module.two_loop_direction
        iterates: list[Any] = []
        original_gradient = g

        def recording_gradient(point: Any) -> Any:
            iterates.append(point)
            return original_gradient(point)

        def spy(vector: Any, pairs: Any, **kwargs: Any) -> Any:
            seen["calls"] += 1
            x = iterates[-1]
            for s, y in pairs:
                seen["pairs"] += 1
                self.assertLess(
                    abs(sum(a * b for a, b in zip(x, s, strict=True))), 1e-9
                )
                self.assertLess(
                    abs(sum(a * b for a, b in zip(x, y, strict=True))), 1e-9
                )
                sy = sum(a * b for a, b in zip(s, y, strict=True))
                self.assertGreater(sy, 0.0)
            return original(vector, pairs, **kwargs)

        with mock.patch.object(lbfgs_module, "two_loop_direction", spy):
            res = riemannian_lbfgs(
                Sphere(n), f, recording_gradient, unit_start(random.Random(14), n)
            )
        self.assertTrue(res.converged)
        self.assertGreater(seen["calls"], 10)
        self.assertGreater(seen["pairs"], 50)


class TransportCheckTests(unittest.TestCase):
    """The transport properties the memory update relies on."""

    def test_projection_transport_is_consistent(self) -> None:
        """Identity at zero, tangent image, linear; not an isometry."""
        rng = random.Random(8)
        x = random_stiefel(rng, 6, 2)
        man = Stiefel(6, 2)
        rec = check_vector_transport(
            man,
            flat(x),
            flat(random_tangent(rng, x)),
            flat(random_tangent(rng, x)),
            flat(random_tangent(rng, x)),
        )
        self.assertTrue(rec.consistent)
        self.assertLess(rec.identity_error, 1e-13)
        self.assertLessEqual(rec.isometry_ratio, 1.0 + 1e-12)
        errs = [e for _, e in rec.small_step_errors]
        self.assertLess(errs[-1], errs[0])

    def test_zero_vector_and_missing_transport_are_refused(self) -> None:
        """A zero ``w1`` raises ``ValueError``; no transport raises ``TypeError``."""
        zero = (0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            check_vector_transport(
                Sphere(3), (1.0, 0.0, 0.0), (0.0, 0.5, 0.0), zero, (0.0, 0.0, 1.0)
            )
        f, g, _ = rayleigh_path(2)
        with self.assertRaises(TypeError):
            riemannian_lbfgs(SymmetricPositiveDefinite(2), f, g, (1.0, 0.0, 0.0))

    def test_wrong_sign_transport_is_detected(self) -> None:
        """Mutant: the negated transport is not the identity at zero."""
        rng = random.Random(9)
        x = random_stiefel(rng, 6, 2)
        rec = check_vector_transport(
            _BadStiefel(6, 2),
            flat(x),
            flat(random_tangent(rng, x)),
            flat(random_tangent(rng, x)),
            flat(random_tangent(rng, x)),
        )
        self.assertFalse(rec.consistent)
        self.assertGreater(rec.identity_error, 0.1)


# --- the method ------------------------------------------------------------


def rayleigh_path(n: int) -> tuple[Any, Any, float]:
    """Path-graph Laplacian (Dirichlet) Rayleigh quotient and its smallest value."""

    def apply(x: tuple[float, ...]) -> tuple[float, ...]:
        return tuple(
            2.0 * x[i] - (x[i - 1] if i > 0 else 0.0) - (x[i + 1] if i < n - 1 else 0.0)
            for i in range(n)
        )

    def f(x: tuple[float, ...]) -> float:
        return sum(a * b for a, b in zip(x, apply(x), strict=True))

    def g(x: tuple[float, ...]) -> tuple[float, ...]:
        return tuple(2.0 * c for c in apply(x))

    return f, g, 2.0 - 2.0 * math.cos(math.pi / (n + 1))


def unit_start(rng: random.Random, n: int) -> tuple[float, ...]:
    """Return a random unit vector."""
    v = [rng.gauss(0.0, 1.0) for _ in range(n)]
    s = math.sqrt(sum(c * c for c in v))
    return tuple(c / s for c in v)


def brockett(n: int, p: int) -> tuple[Any, Any, float]:
    """``tr(X' A X N)``, ``A = diag(1..n)``, ``N = diag(1..p)``; closed optimum."""
    a = [float(i + 1) for i in range(n)]

    def f(x: tuple[float, ...]) -> float:
        return sum(
            a[i] * (j + 1) * x[i * p + j] ** 2 for i in range(n) for j in range(p)
        )

    def g(x: tuple[float, ...]) -> tuple[float, ...]:
        return tuple(
            2.0 * a[i] * (j + 1) * x[i * p + j] for i in range(n) for j in range(p)
        )

    optimum = float(sum((i + 1) * (p - i) for i in range(p)))
    return f, g, optimum


class RayleighTests(unittest.TestCase):
    """Rayleigh quotient on the sphere with an exactly known smallest eigenvalue."""

    def test_path_laplacian_smallest_eigenvalue(self) -> None:
        """``lambda_1 = 2 - 2 cos(pi/(n+1))`` and ``v_j = sin(pi j/(n+1))``."""
        n = 50
        f, g, exact = rayleigh_path(n)
        res = riemannian_lbfgs(Sphere(n), f, g, unit_start(random.Random(10), n))
        self.assertEqual(res.status, "converged")
        self.assertTrue(res.converged)
        self.assertAlmostEqual(res.value, exact, delta=1e-12)
        v = [math.sin(math.pi * (j + 1) / (n + 1)) for j in range(n)]
        nv = math.sqrt(sum(c * c for c in v))
        overlap = abs(sum(a * b / nv for a, b in zip(res.x, v, strict=True)))
        self.assertGreater(overlap, 1.0 - 1e-10)
        self.assertLess(res.point_residual, 1e-12)
        self.assertEqual(res.algorithm, "lbfgs")
        self.assertEqual(res.transport, "Sphere")

    def test_diagonal_1_2_5(self) -> None:
        """MI-42 form: minimizers ``+-e1`` of ``x' diag(1,2,5) x``."""
        d = (1.0, 2.0, 5.0)
        f = lambda x: sum(c * v * v for c, v in zip(d, x, strict=True))  # noqa: E731
        g = lambda x: tuple(2.0 * c * v for c, v in zip(d, x, strict=True))  # noqa: E731
        start = (0.3, 0.5, math.sqrt(1.0 - 0.34))
        res = riemannian_lbfgs(Sphere(3), f, g, start)
        self.assertTrue(res.converged)
        self.assertAlmostEqual(abs(res.x[0]), 1.0, delta=1e-9)
        self.assertAlmostEqual(res.value, 1.0, delta=1e-12)

    def test_pair_accounting(self) -> None:
        """Every accepted step forms exactly one pair: stored or skipped."""
        f, g, _ = rayleigh_path(30)
        res = riemannian_lbfgs(Sphere(30), f, g, unit_start(random.Random(11), 30))
        self.assertTrue(res.converged)
        self.assertEqual(res.pairs_stored + res.pairs_skipped, res.iterations)
        self.assertLessEqual(res.final_pairs, res.memory)
        self.assertGreaterEqual(res.pairs_transported, res.pairs_dropped)

    def test_curvature_condition_skips_pairs(self) -> None:
        """A threshold near one rejects every pair: the memory stays empty."""
        f, g, _ = rayleigh_path(30)
        res = riemannian_lbfgs(
            Sphere(30),
            f,
            g,
            unit_start(random.Random(11), 30),
            curvature_threshold=0.999999,
            max_iterations=50,
        )
        self.assertEqual(res.pairs_stored, 0)
        self.assertEqual(res.pairs_skipped, res.iterations)
        self.assertEqual(res.final_pairs, 0)

    def test_budget_and_stationary_start(self) -> None:
        """A tiny budget ends as ``budget_exhausted``; a stationary start at once."""
        f, g, _ = rayleigh_path(30)
        res = riemannian_lbfgs(
            Sphere(30), f, g, unit_start(random.Random(12), 30), max_evaluations=3
        )
        self.assertEqual(res.status, "budget_exhausted")
        self.assertFalse(res.converged)
        d = (1.0, 2.0, 5.0)
        f3 = lambda x: sum(c * v * v for c, v in zip(d, x, strict=True))  # noqa: E731
        g3 = lambda x: tuple(2.0 * c * v for c, v in zip(d, x, strict=True))  # noqa: E731
        at = riemannian_lbfgs(Sphere(3), f3, g3, (1.0, 0.0, 0.0))
        self.assertEqual((at.iterations, at.stop_reason), (0, "gradient"))

    def test_invalid_input(self) -> None:
        """Bad start, bad options."""
        f, g, _ = rayleigh_path(4)
        sph = Sphere(4)
        with self.assertRaises(ValueError):
            riemannian_lbfgs(sph, f, g, (1.0, 1.0, 0.0, 0.0))
        for bad in (
            {"memory": 0},
            {"shrink": 1.5},
            {"curvature_threshold": 1.0},
            {"max_evaluations": 0},
        ):
            with self.assertRaises(ValueError):
                riemannian_lbfgs(sph, f, g, (1.0, 0.0, 0.0, 0.0), **bad)


class BrockettTests(unittest.TestCase):
    """Brockett cost on St(n, p) with a known optimum."""

    def run_case(self, manifold: Stiefel, seed: int) -> None:
        """Run one seed and check the optimum and its location."""
        n, p = manifold.shape
        f, g, optimum = brockett(n, p)
        x0 = flat(random_stiefel(random.Random(seed), n, p))
        res = riemannian_lbfgs(manifold, f, g, x0, gradient_tolerance=1e-9)
        self.assertEqual(res.status, "converged", (seed, res.message))
        self.assertAlmostEqual(res.value, optimum, delta=1e-9)
        x = mat(res.x, n, p)
        # column j (weight j+1) sits on the eigenvector of the (p - j)-th smallest value
        for j in range(p):
            row = p - 1 - j
            self.assertAlmostEqual(abs(x[row][j]), 1.0, delta=1e-6)
        self.assertLess(res.point_residual, 1e-11)

    def test_qr_retraction(self) -> None:
        """Optimum ``sum_i i (p + 1 - i)`` = 10 for ``p = 3``."""
        for seed in (1, 2, 3):
            self.run_case(Stiefel(8, 3), seed)

    def test_polar_retraction(self) -> None:
        """The same optimum through the polar retraction."""
        for seed in (1, 2, 3):
            self.run_case(PolarStiefel(8, 3), seed)


def cg_within_cost(
    manifold: Any, f: Any, g: Any, x0: Any, cost: int, tolerance: float
) -> Any:
    """Return the longest conjugate-gradient run whose f + g calls fit ``cost``."""
    lo, hi = 1, 5000
    while lo < hi:
        mid = (lo + hi + 1) // 2
        r = riemannian_conjugate_gradient(
            manifold, f, g, x0, max_iterations=mid, gradient_tolerance=tolerance
        )
        if r.objective_evaluations + r.gradient_evaluations <= cost:
            lo = mid
        else:
            hi = mid - 1
    return riemannian_conjugate_gradient(
        manifold, f, g, x0, max_iterations=lo, gradient_tolerance=tolerance
    )


class ComparisonTests(unittest.TestCase):
    """Comparison with the conjugate gradient at an equal total cost.

    Counting rule: the cost of a run is ``objective_evaluations +
    gradient_evaluations`` (both are one matrix product on these fixtures).
    The conjugate gradient is run with the largest iteration limit whose cost
    does not exceed the cost of the converged L-BFGS run.
    """

    def test_rayleigh_report_without_a_winner(self) -> None:
        """Report both runs; assert validity only, no winner.

        On this fixture both methods need about the same number of iterations
        (L-BFGS 114, conjugate gradient 113 to converge) and the conjugate
        gradient pays one more objective call per iteration; under the f + g
        rule the gradient-norm ratio at equal cost is about 98, not a large
        margin, so nothing is asserted about the winner.
        """
        n = 40
        f, g, exact = rayleigh_path(n)
        x0 = unit_start(random.Random(13), n)
        sph = Sphere(n)
        lb = riemannian_lbfgs(sph, f, g, x0, gradient_tolerance=1e-8)
        cost = lb.objective_evaluations + lb.gradient_evaluations
        cg = cg_within_cost(sph, f, g, x0, cost, 1e-8)
        self.assertTrue(lb.converged)
        self.assertLessEqual(cg.objective_evaluations + cg.gradient_evaluations, cost)
        self.assertLess(lb.point_residual, 1e-12)
        self.assertLess(cg.point_residual, 1e-12)
        self.assertAlmostEqual(lb.value, exact, delta=1e-12)
        self.assertGreaterEqual(cg.value, exact - 1e-12)

    def test_non_diagonal_brockett_skips_pairs_and_wins_clearly(self) -> None:
        """``A = Q diag(0.5,1.25,2,3,4.5,6,9) Q'``, ``N = diag(1,3)`` on St(7,2).

        The optimum is ``3 * 0.5 + 1 * 1.25 = 2.75`` (von Neumann, closed
        form). Pairs fail the curvature condition here without any threshold
        trick (the skip path is exercised naturally), and under the f + g rule
        the conjugate gradient needs more than 1.5 times the cost of L-BFGS.
        """
        n, p = 7, 2
        q = random_stiefel(random.Random(7), n, n)
        lam = [0.5, 1.25, 2.0, 3.0, 4.5, 6.0, 9.0]
        a = [
            [sum(q[i][k] * lam[k] * q[j][k] for k in range(n)) for j in range(n)]
            for i in range(n)
        ]
        weights = [1.0, 3.0]

        def f(x: Any) -> float:
            ax = mm(a, mat(x, n, p))
            xm = mat(x, n, p)
            return sum(
                weights[j] * sum(xm[i][j] * ax[i][j] for i in range(n))
                for j in range(p)
            )

        def g(x: Any) -> Any:
            ax = mm(a, mat(x, n, p))
            return flat(
                [[2.0 * ax[i][j] * weights[j] for j in range(p)] for i in range(n)]
            )

        x0 = flat(random_stiefel(random.Random(SKIP_SEED), n, p))
        for man in (Stiefel(n, p), PolarStiefel(n, p)):
            lb = riemannian_lbfgs(man, f, g, x0, gradient_tolerance=1e-9)
            self.assertEqual(lb.status, "converged", (type(man).__name__, lb.message))
            self.assertAlmostEqual(lb.value, 2.75, delta=1e-9)
            self.assertGreater(lb.pairs_skipped + lb.pairs_dropped, 0)
            cost = lb.objective_evaluations + lb.gradient_evaluations
            cg = riemannian_conjugate_gradient(
                man, f, g, x0, gradient_tolerance=1e-9, max_iterations=2000
            )
            self.assertTrue(cg.converged)
            self.assertGreater(
                cg.objective_evaluations + cg.gradient_evaluations, 1.5 * cost
            )


SKIP_SEED = 1


class TransportMutantTests(unittest.TestCase):
    """A wrong-sign transport must visibly break the method."""

    def test_wrong_sign_transport_does_not_converge_like_the_real_one(self) -> None:
        """Same problem and start; the mutant needs a much longer run or fails."""
        n = 40
        f, g, _ = rayleigh_path(n)
        x0 = unit_start(random.Random(13), n)
        good = riemannian_lbfgs(Sphere(n), f, g, x0, max_iterations=400)
        bad = riemannian_lbfgs(_BadSphere(n), f, g, x0, max_iterations=400)
        self.assertTrue(good.converged)
        self.assertTrue(
            (not bad.converged) or bad.iterations > 2 * good.iterations,
            (good.iterations, bad.iterations, bad.stop_reason),
        )

    def test_wrong_sign_transport_on_stiefel(self) -> None:
        """The same on the Brockett cost."""
        f, g, _ = brockett(8, 3)
        x0 = flat(random_stiefel(random.Random(1), 8, 3))
        good = riemannian_lbfgs(Stiefel(8, 3), f, g, x0, max_iterations=300)
        bad = riemannian_lbfgs(_BadStiefel(8, 3), f, g, x0, max_iterations=300)
        self.assertTrue(good.converged)
        self.assertTrue(
            (not bad.converged) or bad.iterations > 2 * good.iterations,
            (good.iterations, bad.iterations, bad.stop_reason),
        )


if __name__ == "__main__":
    unittest.main()
