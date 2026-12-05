"""Tests of the SPD manifold and the Riemannian trust-region method.

Fixtures MI-45 (SPD manifold with the affine-invariant metric), the Karcher
mean of commuting and of non-commuting matrices, and the trust region on MI-42
(sphere Rayleigh quotient), MI-43 (Stiefel PCA), MI-44 (SO(3) Procrustes) and
MI-46 (product manifold) are named in the docstrings.

Expected values come from routes that do not import the modules under test:
the closed forms of the specification written as exact ``fractions.Fraction``
arithmetic (inverses, the geometric mean of two matrices, the metric), the
2 x 2 closed-form eigenproblem of ``math_infra_oracles``, matrix functions from
``uncertis.numerics.linalg.symmetric_eigen`` (a different module), Taylor expansions of
the objective along the retraction, and the first-order Riemannian methods of
wave M1 for the trust-region comparisons. The negative controls at the end are
subclasses with one deliberately wrong formula.
"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

import math_infra_oracles as oracles

from uncertis.numerics.linalg import symmetric_eigen
from uncertis.numerics.optimize import (
    EuclideanSpace,
    HessianManifold,
    Manifold,
    ProductManifold,
    SpecialOrthogonal3,
    Sphere,
    Stiefel,
    SymmetricPositiveDefinite,
    TransportManifold,
    check_gradient,
    check_retraction,
    check_second_order,
    riemannian_conjugate_gradient,
    riemannian_hessian_eigenvalues,
    riemannian_steepest_descent,
    riemannian_trust_region,
)

Rows = list[list[float]]

# a unit start off the e2-e3 plane (a start in that plane stays in it)
TILTED_START = tuple(c / math.sqrt(0.04 + 0.25 + 0.64) for c in (0.2, 0.5, 0.8))

# --- independent helpers (no import of the modules under test) -------------


def rows_of(flat: Sequence[float], n: int) -> Rows:
    """Reshape a flat row-major vector into ``n`` rows."""
    return [list(flat[i * n : (i + 1) * n]) for i in range(n)]


def flat_of(m: Rows) -> tuple[float, ...]:
    """Flatten a matrix row by row."""
    return tuple(v for row in m for v in row)


def mm(a: Rows, b: Rows) -> Rows:
    """Return the product of two small matrices."""
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def mt(a: Rows) -> Rows:
    """Return the transpose."""
    return [list(col) for col in zip(*a, strict=True)]


def madd(a: Rows, b: Rows, c: float = 1.0) -> Rows:
    """Return ``a + c b``."""
    return [
        [x + c * y for x, y in zip(r, s, strict=True)]
        for r, s in zip(a, b, strict=True)
    ]


def msym(a: Rows) -> Rows:
    """Return ``(a + a') / 2``."""
    return [[0.5 * (a[i][j] + a[j][i]) for j in range(len(a))] for i in range(len(a))]


def mfun(a: Rows, fn: Callable[[float], float]) -> Rows:
    """Return ``fn(a)`` of a symmetric matrix through ``linalg.symmetric_eigen``."""
    values, vectors = symmetric_eigen(tuple(tuple(r) for r in a))
    n = len(a)
    return [
        [
            sum(vectors[i][k] * fn(values[k]) * vectors[j][k] for k in range(n))
            for j in range(n)
        ]
        for i in range(n)
    ]


def frob(a: Rows) -> float:
    """Return the Frobenius norm."""
    return math.sqrt(sum(v * v for row in a for v in row))


def spd_close(a: Sequence[float], b: Sequence[float], tol: float) -> bool:
    """Return whether two flat vectors agree to ``tol`` entrywise."""
    return max(abs(x - y) for x, y in zip(a, b, strict=True)) <= tol


def inv_exact(flat: Sequence[float], n: int) -> Rows:
    """Return the inverse by exact ``Fraction`` elimination, converted to float."""
    m = oracles.mat(rows_of(flat, n))
    return [[float(v) for v in row] for row in oracles.inverse(m)]


def exact_inner(
    p: Sequence[float], u: Sequence[float], v: Sequence[float], n: int
) -> Fraction:
    """Return ``tr(P^-1 U P^-1 V)`` in exact rational arithmetic."""
    pinv = oracles.inverse(oracles.mat(rows_of(p, n)))
    um, vm = oracles.mat(rows_of(u, n)), oracles.mat(rows_of(v, n))
    prod = oracles.mat_mul(oracles.mat_mul(pinv, um), oracles.mat_mul(pinv, vm))
    return sum((prod[i][i] for i in range(n)), Fraction(0))


def karcher_objective(mats: Sequence[Rows]) -> Callable[[Any], float]:
    """Return ``f(P) = 1/2 sum_i ||log(P^-1/2 A_i P^-1/2)||_F^2``."""

    def f(x: Any) -> float:
        n = len(mats[0])
        p = rows_of(x, n)
        root_inv = mfun(p, lambda t: 1.0 / math.sqrt(t))
        total = 0.0
        for a in mats:
            inner = msym(mm(mm(root_inv, a), root_inv))
            values, _ = symmetric_eigen(tuple(tuple(r) for r in inner))
            total += sum(math.log(v) ** 2 for v in values)
        return 0.5 * total

    return f


def log_map(p: Rows, a: Rows) -> Rows:
    """Return ``Log_P(A) = P^1/2 log(P^-1/2 A P^-1/2) P^1/2``."""
    root = mfun(p, math.sqrt)
    root_inv = mfun(p, lambda t: 1.0 / math.sqrt(t))
    inner = msym(mm(mm(root_inv, a), root_inv))
    return msym(mm(mm(root, mfun(inner, math.log)), root))


def karcher_gradient(mats: Sequence[Rows]) -> Callable[[Any], tuple[float, ...]]:
    """Return the ambient gradient ``-P^-1 (sum_i Log_P(A_i)) P^-1``."""

    def g(x: Any) -> tuple[float, ...]:
        n = len(mats[0])
        p = rows_of(x, n)
        pinv = mfun(p, lambda t: 1.0 / t)
        total = [[0.0] * n for _ in range(n)]
        for a in mats:
            total = madd(total, log_map(p, a))
        return flat_of([[-v for v in row] for row in mm(mm(pinv, total), pinv)])

    return g


def central_difference_action(
    gradient: Callable[[Any], Sequence[float]], step: float = 1e-6
) -> Callable[[Any, Any], tuple[float, ...]]:
    """Return ``(x, v) -> (g(x + h v) - g(x - h v)) / (2 h)``, a model Hessian."""

    def action(x: Any, v: Any) -> tuple[float, ...]:
        plus = gradient(tuple(a + step * b for a, b in zip(x, v, strict=True)))
        minus = gradient(tuple(a - step * b for a, b in zip(x, v, strict=True)))
        return tuple((p - m) / (2.0 * step) for p, m in zip(plus, minus, strict=True))

    return action


# --- the SPD manifold ------------------------------------------------------


class MI45ScalarAndMatrixGeodesics(unittest.TestCase):
    """MI-45: geodesics of the affine-invariant metric."""

    def test_scalar_geodesic_is_p_exp_u_over_p(self) -> None:
        """MI-45: ``Exp_p(u) = p exp(u / p)`` for the scalar metric ``u v / p^2``."""
        m = SymmetricPositiveDefinite(1)
        for p, u in ((2.0, 1.0), (0.5, -0.3), (7.0, 20.0), (1e-3, 5e-4)):
            got = m.exponential((p,), (u,))[0]
            want = p * math.exp(u / p)
            self.assertLess(abs(got - want), 4e-15 * want)
            self.assertEqual(m.retract((p,), (u,)), m.exponential((p,), (u,)))
        self.assertAlmostEqual(m.inner((2.0,), (3.0,), (5.0,)), 15.0 / 4.0, places=14)
        # the oracle value of the fixture
        fixture = oracles.mi_45()
        self.assertLess(
            abs(
                m.exponential((2.0,), (1.0,))[0]
                - float(fixture["scalar_exponential_float"])
            ),  # type: ignore[arg-type]
            1e-15,
        )

    def test_scalar_distance_and_group_property(self) -> None:
        """The distance is ``|ln(q/p)|`` and ``Exp`` composes along a geodesic."""
        m = SymmetricPositiveDefinite(1)
        self.assertAlmostEqual(m.distance((2.0,), (9.0,)), math.log(4.5), places=14)
        # the geodesic p exp(t u / p) through p = 2 with u = 1 has, at t = s, the
        # velocity u exp(s u / p) = q / p * u; continuing for time t from q along
        # it must land on the point of the same geodesic at time s + t
        s, t = 0.7, 0.3
        q = m.exponential((2.0,), (s,))
        velocity = (q[0] / 2.0,)
        direct = m.exponential((2.0,), (s + t,))[0]
        self.assertAlmostEqual(
            m.exponential(q, tuple(t * c for c in velocity))[0], direct, places=13
        )

    def test_commuting_diagonal_matrices(self) -> None:
        """For diagonal data ``Exp`` acts entrywise: ``p_i exp(u_i / p_i)``."""
        m = SymmetricPositiveDefinite(3)
        p = (2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.5)
        u = (1.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.25)
        got = m.exponential(p, u)
        want = [0.0] * 9
        for i in range(3):
            want[4 * i] = p[4 * i] * math.exp(u[4 * i] / p[4 * i])
        self.assertTrue(spd_close(got, want, 1e-13))

    def test_noncommuting_2x2_example(self) -> None:
        """MI-45: symmetry and positivity preserved, value of the 2 x 2 route."""
        m = SymmetricPositiveDefinite(2)
        fixture = oracles.mi_45()
        p = fixture["noncommuting_point"]
        u = fixture["noncommuting_tangent"]
        want = fixture["noncommuting_exponential_float"]
        p_flat = flat_of([list(r) for r in p])  # type: ignore[union-attr]
        u_flat = flat_of([list(r) for r in u])  # type: ignore[union-attr]
        got = m.exponential(p_flat, u_flat)
        self.assertTrue(spd_close(got, flat_of([list(r) for r in want]), 1e-13))  # type: ignore[union-attr]
        self.assertEqual(got[1], got[2])
        values, _ = symmetric_eigen(tuple(tuple(r) for r in rows_of(got, 2)))
        self.assertGreater(values[0], 0.0)
        # P and U do not commute
        pm, um = rows_of(p_flat, 2), rows_of(u_flat, 2)
        self.assertGreater(frob(madd(mm(pm, um), mm(um, pm), -1.0)), 0.5)
        self.assertEqual(m.check_point(got), 0.0)
        # the result is the exponential of the scaled tangent: log recovers U
        back = m.logarithm(p_flat, got)
        self.assertTrue(spd_close(back, u_flat, 1e-12))

    def test_indefinite_and_singular_inputs_are_refused(self) -> None:
        """MI-45: an indefinite matrix is refused, never clipped, for any tolerance."""
        m = SymmetricPositiveDefinite(2)
        indefinite = flat_of([list(r) for r in oracles.mi_45()["indefinite_input"]])  # type: ignore[union-attr]
        good = (2.0, 1.0, 1.0, 2.0)
        with self.assertRaisesRegex(ValueError, "not positive definite"):
            m.check_point(indefinite)
        with self.assertRaises(ValueError):
            m.check_point(indefinite, tolerance=math.inf)
        with self.assertRaises(ValueError):
            m.exponential(indefinite, (1.0, 0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            m.logarithm(good, indefinite)
        with self.assertRaises(ValueError):
            m.inner(indefinite, good, good)
        with self.assertRaises(ValueError):
            m.check_point((1.0, 1.0, 1.0, 1.0))  # singular: eigenvalues 0 and 2
        with self.assertRaises(ValueError):
            m.check_point((1.0, 1.0, 1.0, 1.0 + 1e-17))
        # the asymmetric matrix of a positive symmetric part is refused by the tolerance
        with self.assertRaisesRegex(ValueError, "not symmetric"):
            m.check_point((2.0, 1.0, 0.5, 2.0))
        self.assertGreater(
            m.check_point((2.0, 1.0, 0.5, 2.0), tolerance=math.inf), 0.01
        )
        with self.assertRaises(ValueError):
            m.check_point((1.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            m.check_point((1.0, 0.0, 0.0, math.nan))

    def test_large_step_overflow_is_an_error_not_infinity(self) -> None:
        """An exponent above about 709 raises instead of returning infinity."""
        m = SymmetricPositiveDefinite(1)
        with self.assertRaises(ValueError):
            m.exponential((1.0,), (1e4,))

    def test_exp_log_roundtrip_and_distance(self) -> None:
        """``Log_P(Exp_P(V)) = V`` and ``d(P, Exp_P(V)) = ||V||_P``."""
        m = SymmetricPositiveDefinite(3)
        p = (4.0, 1.0, 0.5, 1.0, 3.0, -0.5, 0.5, -0.5, 2.0)
        v = (0.5, -0.2, 0.1, -0.2, 0.3, 0.4, 0.1, 0.4, -0.6)
        q = m.exponential(p, v)
        self.assertTrue(spd_close(m.logarithm(p, q), v, 1e-12))
        self.assertAlmostEqual(m.distance(p, q), m.norm(p, v), places=12)
        # independent distance: sqrt(sum ln^2 eig(P^-1/2 Q P^-1/2))
        root_inv = mfun(rows_of(p, 3), lambda t: 1.0 / math.sqrt(t))
        inner = msym(mm(mm(root_inv, rows_of(q, 3)), root_inv))
        values, _ = symmetric_eigen(tuple(tuple(r) for r in inner))
        self.assertAlmostEqual(
            m.distance(p, q),
            math.sqrt(sum(math.log(t) ** 2 for t in values)),
            places=12,
        )
        self.assertAlmostEqual(m.distance(p, q), m.distance(q, p), places=12)


class MetricAndGradient(unittest.TestCase):
    """The metric, its invariance and the Riemannian gradient (EQ-OPT-RIEM-009)."""

    P = (4.0, 1.0, 0.5, 1.0, 3.0, -0.5, 0.5, -0.5, 2.0)
    U = (1.0, 0.5, 0.0, 0.5, -1.0, 0.25, 0.0, 0.25, 2.0)
    V = (0.5, -1.0, 0.75, -1.0, 0.0, 1.5, 0.75, 1.5, -0.25)

    def test_inner_product_against_exact_rational_trace(self) -> None:
        """``<U, V>_P = tr(P^-1 U P^-1 V)`` against exact ``Fraction`` arithmetic."""
        m = SymmetricPositiveDefinite(3)
        want = float(exact_inner(self.P, self.U, self.V, 3))
        self.assertAlmostEqual(m.inner(self.P, self.U, self.V), want, places=13)
        self.assertAlmostEqual(m.inner(self.P, self.V, self.U), want, places=13)
        self.assertAlmostEqual(
            m.norm(self.P, self.U),
            math.sqrt(float(exact_inner(self.P, self.U, self.U, 3))),
            places=13,
        )
        self.assertGreater(m.inner(self.P, self.V, self.V), 0.0)

    def test_affine_invariance(self) -> None:
        """``<X U X', X V X'>_{X P X'} = <U, V>_P`` for an invertible ``X``."""
        m = SymmetricPositiveDefinite(3)
        x = [[1.0, 2.0, 0.0], [0.0, 1.0, -1.0], [1.0, 0.0, 3.0]]

        def congruent(flat: Sequence[float]) -> tuple[float, ...]:
            return flat_of(mm(mm(x, rows_of(flat, 3)), mt(x)))

        self.assertAlmostEqual(
            m.inner(congruent(self.P), congruent(self.U), congruent(self.V)),
            m.inner(self.P, self.U, self.V),
            places=11,
        )
        # the exponential map is equivariant too
        self.assertTrue(
            spd_close(
                m.exponential(congruent(self.P), congruent(self.U)),
                congruent(m.exponential(self.P, self.U)),
                1e-10,
            )
        )

    def test_riemannian_gradient_is_the_metric_gradient(self) -> None:
        """``<P sym(G) P, V>_P = tr(G' V)`` for a nonsymmetric ``G`` (exact)."""
        m = SymmetricPositiveDefinite(3)
        g = (1.0, 2.0, -1.0, 0.5, 3.0, 4.0, 2.0, -2.0, 1.0)
        grad = m.riemannian_gradient(self.P, g)
        self.assertEqual(m.check_tangent(self.P, grad), 0.0)
        want = sum(g[3 * i + j] * self.V[3 * i + j] for i in range(3) for j in range(3))
        self.assertAlmostEqual(m.inner(self.P, grad, self.V), want, places=12)
        # project_tangent is only sym, which differs from the gradient map
        sym = m.project_tangent(self.P, g)
        self.assertTrue(spd_close(sym, flat_of(msym(rows_of(g, 3))), 0.0))
        self.assertGreater(max(abs(a - b) for a, b in zip(sym, grad, strict=True)), 1.0)

    def test_frame_is_an_isometry(self) -> None:
        """Frame coordinates carry the Euclidean dot product to the metric."""
        m = SymmetricPositiveDefinite(3)
        fu = m.to_orthonormal_frame(self.P, self.U)
        fv = m.to_orthonormal_frame(self.P, self.V)
        self.assertAlmostEqual(
            sum(a * b for a, b in zip(fu, fv, strict=True)),
            m.inner(self.P, self.U, self.V),
            places=12,
        )
        self.assertTrue(spd_close(m.from_orthonormal_frame(self.P, fu), self.U, 1e-13))

    def test_tangent_checks_and_protocols(self) -> None:
        """Symmetric tangents pass, asymmetric ones are refused; protocol membership."""
        m = SymmetricPositiveDefinite(2)
        p = (2.0, 1.0, 1.0, 2.0)
        self.assertEqual(m.check_tangent(p, (1.0, 2.0, 2.0, 3.0)), 0.0)
        with self.assertRaisesRegex(ValueError, "not symmetric"):
            m.check_tangent(p, (1.0, 2.0, 0.0, 3.0))
        self.assertEqual((m.ambient_size, m.dimension, m.order), (4, 3, 2))
        self.assertEqual(m.name, "spd_affine_invariant")
        self.assertIsInstance(m, Manifold)
        self.assertIsInstance(m, HessianManifold)
        self.assertNotIsInstance(m, TransportManifold)
        with self.assertRaises(ValueError):
            SymmetricPositiveDefinite(2, retraction="cayley")
        with self.assertRaises(ValueError):
            SymmetricPositiveDefinite(0)

    def test_check_retraction_both_maps(self) -> None:
        """Both retractions satisfy ``R(0) = P`` and ``DR(0) = id`` and stay SPD."""
        p = (2.0, 1.0, 1.0, 2.0)
        v = (1.0, -0.5, -0.5, 2.0)
        for name in ("exponential", "quadratic"):
            m = SymmetricPositiveDefinite(2, retraction=name)
            check = check_retraction(m, p, v)
            self.assertTrue(check.consistent, name)
            self.assertLess(check.max_point_residual, 1e-14)
            self.assertGreater(check.slope, 1.8)

    def test_quadratic_retraction_is_second_order(self) -> None:
        """The quadratic retraction differs from ``Exp_P(V)`` by ``O(t^3)``; SPD."""
        p = (2.0, 1.0, 1.0, 2.0)
        v = (1.0, -0.5, -0.5, 2.0)
        exp = SymmetricPositiveDefinite(2)
        quad = SymmetricPositiveDefinite(2, retraction="quadratic")
        pinv = inv_exact(p, 2)
        errors = []
        for j in (3, 4, 5, 6):
            t = 2.0**-j
            tv = tuple(t * c for c in v)
            vm = rows_of(tv, 2)
            explicit = madd(madd(rows_of(p, 2), vm), mm(mm(vm, pinv), vm), 0.5)
            self.assertTrue(spd_close(quad.retract(p, tv), flat_of(explicit), 1e-14))
            errors.append(
                max(
                    abs(a - b)
                    for a, b in zip(
                        quad.retract(p, tv), exp.retract(p, tv), strict=True
                    )
                )
            )
        for coarse, fine in zip(errors, errors[1:], strict=False):
            self.assertAlmostEqual(coarse / fine, 8.0, delta=0.6)
        # a huge step stays positive definite
        self.assertEqual(
            quad.check_point(quad.retract(p, tuple(50.0 * c for c in v))), 0.0
        )


# --- Taylor tests of the gradient and Hessian along the retraction --------


def logdet_problem(
    a: Rows,
) -> tuple[
    Callable[[Any], float],
    Callable[[Any], tuple[float, ...]],
    Callable[[Any, Any], tuple[float, ...]],
]:
    """Return ``f = tr(A P) - log det P`` with ambient gradient and Hessian action.

    ``log det P`` is ``sum ln(lambda)`` of the eigenvalues; the gradient is
    ``A - P^-1`` and ``D^2 f[V] = P^-1 V P^-1`` (exact rational inverse).
    """
    n = len(a)

    def f(x: Any) -> float:
        p = rows_of(x, n)
        values, _ = symmetric_eigen(tuple(tuple(r) for r in p))
        return sum(a[i][j] * p[j][i] for i in range(n) for j in range(n)) - sum(
            math.log(t) for t in values
        )

    def grad(x: Any) -> tuple[float, ...]:
        return flat_of(madd(a, inv_exact(x, n), -1.0))

    def hess(x: Any, v: Any) -> tuple[float, ...]:
        pinv = inv_exact(x, n)
        return flat_of(mm(mm(pinv, rows_of(v, n)), pinv))

    return f, grad, hess


class TaylorChecks(unittest.TestCase):
    """EQ-OPT-RIEM-009: gradient slope 2 and Hessian slope 3 along the geodesic."""

    A = [[2.0, 0.5, 0.0], [0.5, 1.0, -0.25], [0.0, -0.25, 3.0]]
    P = (4.0, 1.0, 0.5, 1.0, 3.0, -0.5, 0.5, -0.5, 2.0)
    V = (0.5, -1.0, 0.75, -1.0, 0.0, 1.5, 0.75, 1.5, -0.25)

    def test_log_det_gradient_and_hessian_slopes(self) -> None:
        """The exponential is exact to second order: the Hessian error has slope 3."""
        f, g, h = logdet_problem(self.A)
        for retraction in ("exponential", "quadratic"):
            m = SymmetricPositiveDefinite(3, retraction=retraction)
            check = check_second_order(
                m, f, g, h, self.P, self.V, exponents=range(2, 9)
            )
            self.assertAlmostEqual(
                check.gradient_slope, 2.0, delta=0.25, msg=retraction
            )
            self.assertAlmostEqual(check.hessian_slope, 3.0, delta=0.25, msg=retraction)
            self.assertGreater(check.window[1], check.window[0])

    def test_trace_objective_closed_form_hessian(self) -> None:
        """``f = tr(P)``: ``grad = P^2``, ``Hess[V] = sym(V P)`` (exact rationals)."""
        m = SymmetricPositiveDefinite(3)
        identity = flat_of([[float(i == j) for j in range(3)] for i in range(3)])
        zero = (0.0,) * 9
        got = m.riemannian_hvp(self.P, self.V, identity, zero)
        want = flat_of(msym(mm(rows_of(self.V, 3), rows_of(self.P, 3))))
        self.assertTrue(spd_close(got, want, 1e-14))
        self.assertTrue(
            spd_close(
                m.riemannian_gradient(self.P, identity),
                flat_of(mm(rows_of(self.P, 3), rows_of(self.P, 3))),
                1e-13,
            )
        )
        # the geodesic second derivative of tr(P) is tr(V P^-1 V) = <Hess V, V>_P
        exact = float(
            exact_inner(
                self.P,
                self.V,
                flat_of(msym(mm(rows_of(self.V, 3), rows_of(self.P, 3)))),
                3,
            )
        )
        self.assertAlmostEqual(
            exact,
            sum(
                inv_exact(self.P, 3)[i][j]
                * mm(rows_of(self.V, 3), rows_of(self.V, 3))[j][i]
                for i in range(3)
                for j in range(3)
            ),
            places=12,
        )

    def test_hessian_spectrum_of_a_known_minimum(self) -> None:
        """At ``P = A^-1`` of ``tr(AP) - log det P`` the Hessian is the identity metric.

        There ``P^-1 = A``, the gradient vanishes and ``<Hess[V], V>_P = tr(P^-1 V
        P^-1 V) = <V, V>_P``, so every eigenvalue in an orthonormal basis is 1.
        """
        f, g, h = logdet_problem(self.A)
        p = flat_of(inv_exact(flat_of(self.A), 3))
        m = SymmetricPositiveDefinite(3)
        values = riemannian_hessian_eigenvalues(m, p, g, h)
        self.assertEqual(len(values), 6)
        for value in values:
            self.assertAlmostEqual(value, 1.0, places=9)
        r = riemannian_trust_region(m, f, g, h, p)
        self.assertEqual((r.status, r.iterations), ("converged", 0))

    def test_wrong_hessian_correction_is_detected(self) -> None:
        """Negative control: dropping ``sym(V sym(G) P)`` gives Hessian slope 2."""

        class NoCorrection(SymmetricPositiveDefinite):
            def riemannian_hvp(
                self, x: Any, v: Any, g: Any, e: Any
            ) -> tuple[float, ...]:
                return super().riemannian_hvp(x, v, (0.0,) * 9, e)

        f, g, h = logdet_problem(self.A)
        check = check_second_order(
            NoCorrection(3), f, g, h, self.P, self.V, exponents=range(2, 9)
        )
        self.assertLess(check.hessian_slope, 2.4)
        self.assertAlmostEqual(check.gradient_slope, 2.0, delta=0.25)

    def test_wrong_gradient_map_is_detected(self) -> None:
        """Negative control: ``sym(G)`` as the gradient map breaks the slope."""

        class SymGradient(SymmetricPositiveDefinite):
            def riemannian_gradient(self, x: Any, g: Any) -> tuple[float, ...]:
                return self.project_tangent(x, g)

        f, g, h = logdet_problem(self.A)
        check = check_second_order(
            SymGradient(3), f, g, h, self.P, self.V, exponents=range(2, 9)
        )
        self.assertLess(check.gradient_slope, 1.3)

    def test_wrong_exponential_is_detected_by_the_geodesic_check(self) -> None:
        """Negative control: ``P + V`` is first order; the Hessian slope is 2."""

        class Additive(SymmetricPositiveDefinite):
            def retract(self, x: Any, v: Any) -> tuple[float, ...]:
                return tuple(a + b for a, b in zip(x, v, strict=True))

        f, g, h = logdet_problem(self.A)
        check = check_second_order(
            Additive(3), f, g, h, self.P, self.V, exponents=range(4, 10)
        )
        self.assertLess(check.hessian_slope, 2.4)

    def test_check_second_order_input_checks(self) -> None:
        """Invalid inputs of the Taylor helper are refused."""
        f, g, h = logdet_problem(self.A)
        m = SymmetricPositiveDefinite(3)
        with self.assertRaises(ValueError):
            check_second_order(m, f, g, h, self.P, self.V, exponents=(2, 3))
        with self.assertRaises(ValueError):
            check_second_order(m, f, g, h, self.P, (0.5, 5.0) + self.V[2:])
        with self.assertRaises(TypeError):
            check_second_order(object(), f, g, h, self.P, self.V)  # type: ignore[arg-type]


# --- Karcher means ---------------------------------------------------------


class KarcherMeans(unittest.TestCase):
    """Karcher means by the trust region (closed forms as oracles)."""

    def test_commuting_diagonal_matrices(self) -> None:
        """Karcher mean of ``diag(1,2), diag(4,8), diag(16,32)`` is ``diag(4, 8)``."""
        mats = [
            [[1.0, 0.0], [0.0, 2.0]],
            [[4.0, 0.0], [0.0, 8.0]],
            [[16.0, 0.0], [0.0, 32.0]],
        ]
        f, g = karcher_objective(mats), karcher_gradient(mats)
        h = central_difference_action(g)
        m = SymmetricPositiveDefinite(2)
        want = (4.0, 0.0, 0.0, 8.0)
        for start in ((1.0, 0.0, 0.0, 1.0), (30.0, 4.0, 4.0, 1.0)):
            r = riemannian_trust_region(m, f, g, h, start, gradient_tolerance=1e-8)
            self.assertEqual(r.status, "converged")
            self.assertTrue(spd_close(r.x, want, 1e-7), r.x)
            # the value is 1/2 * 4 (ln 4)^2 = 2 (ln 4)^2 from the closed form
            self.assertAlmostEqual(r.value, 2.0 * math.log(4.0) ** 2, places=12)
            self.assertLess(r.point_residual, 1e-15)

    def test_two_noncommuting_matrices(self) -> None:
        """The Karcher mean of two matrices is ``A # B``, the geometric mean.

        ``A # B = A^1/2 (A^-1/2 B A^-1/2)^1/2 A^1/2`` is the unique positive
        definite solution of ``G A^-1 G = B``.

        ``A = X X'`` and ``B = X S^2 X'`` with ``X = [[1, 1], [0, 1]]`` and
        ``S = [[2, 1], [1, 2]]`` do not commute and ``A # B = X S X'`` exactly;
        the defining relation ``G A^-1 G = B`` with ``G`` positive definite is
        checked here in ``Fraction`` arithmetic.
        """
        a = oracles.mat([[2, 1], [1, 1]])
        b = oracles.mat([[18, 9], [9, 5]])
        g_exact = oracles.mat([[6, 3], [3, 2]])
        self.assertEqual(
            oracles.mat_mul(oracles.mat_mul(g_exact, oracles.inverse(a)), g_exact), b
        )
        self.assertGreater(g_exact[0][0], 0)
        self.assertGreater(oracles.determinant(g_exact), 0)
        self.assertNotEqual(oracles.mat_mul(a, b), oracles.mat_mul(b, a))
        mats = [[[2.0, 1.0], [1.0, 1.0]], [[18.0, 9.0], [9.0, 5.0]]]
        f, g = karcher_objective(mats), karcher_gradient(mats)
        h = central_difference_action(g)
        # stationarity of the closed form, by the test's own matrix functions
        gm = [[6.0, 3.0], [3.0, 2.0]]
        residual = madd(log_map(gm, mats[0]), log_map(gm, mats[1]))
        self.assertLess(frob(residual), 1e-13)
        for retraction in ("exponential", "quadratic"):
            m = SymmetricPositiveDefinite(2, retraction=retraction)
            r = riemannian_trust_region(
                m, f, g, h, (3.0, 0.0, 0.0, 3.0), gradient_tolerance=1e-8
            )
            self.assertEqual(r.status, "converged", retraction)
            self.assertTrue(
                spd_close(r.x, (6.0, 3.0, 3.0, 2.0), 1e-6), (retraction, r.x)
            )
            # f = d(A, B)^2 / 4 = (ln 3)^2: A^-1 B has the eigenvalues of S^2, 1 and 9
            self.assertAlmostEqual(r.value, math.log(3.0) ** 2, places=11)
            self.assertLess(r.iterations, 30)
        self.assertAlmostEqual(f((6.0, 3.0, 3.0, 2.0)), math.log(3.0) ** 2, places=13)
        self.assertGreater(f((5.0, 2.0, 2.0, 2.0)), f((6.0, 3.0, 3.0, 2.0)))


# --- the trust region on the manifolds of wave M1 ---------------------------


def rayleigh_problem() -> tuple[
    Callable[[Any], float],
    Callable[[Any], tuple[float, ...]],
    Callable[[Any, Any], tuple[float, ...]],
]:
    """Return MI-42: ``f = x'Dx``, ``D = diag(1, 2, 5)`` with gradient and Hessian."""
    d = (1.0, 2.0, 5.0)

    def f(x: Any) -> float:
        return sum(c * v * v for c, v in zip(d, x, strict=True))

    def g(x: Any) -> tuple[float, ...]:
        return tuple(2.0 * c * v for c, v in zip(d, x, strict=True))

    def h(x: Any, v: Any) -> tuple[float, ...]:
        return tuple(2.0 * c * w for c, w in zip(d, v, strict=True))

    return f, g, h


class MI42SphereTrustRegion(unittest.TestCase):
    """MI-42 by the trust region, against wave M1's first-order results."""

    def test_converges_to_minimizer_and_agrees_with_first_order(self) -> None:
        """MI-42: value 1 at ``+-e1``; the same point as steepest descent and CG."""
        f, g, h = rayleigh_problem()
        s = Sphere(3)
        norm = math.sqrt(0.5**2 + 0.6**2 + 0.7**2)
        x0 = tuple(c / norm for c in (0.5, 0.6, 0.7))
        tr = riemannian_trust_region(s, f, g, h, x0)
        sd = riemannian_steepest_descent(s, f, g, x0, gradient_tolerance=1e-9)
        cg = riemannian_conjugate_gradient(s, f, g, x0, gradient_tolerance=1e-9)
        self.assertEqual(tr.status, "converged")
        self.assertTrue(tr.converged)
        self.assertAlmostEqual(tr.value, 1.0, places=14)
        self.assertAlmostEqual(abs(tr.x[0]), 1.0, places=12)
        self.assertLess(tr.point_residual, 1e-15)
        for first_order in (sd, cg):
            self.assertAlmostEqual(first_order.value, tr.value, places=12)
            sign = math.copysign(1.0, first_order.x[0]) * math.copysign(1.0, tr.x[0])
            self.assertTrue(
                spd_close(tuple(sign * c for c in first_order.x), tr.x, 1e-6)
            )
        self.assertLess(tr.iterations, sd.iterations)
        # eigenvalues of the Hessian at the solution: 2 d_i - 2 d_1 = (2, 8)
        values = riemannian_hessian_eigenvalues(s, tr.x, g, h)
        self.assertAlmostEqual(values[0], 2.0, places=6)
        self.assertAlmostEqual(values[1], 8.0, places=6)

    def test_counts_and_history_are_consistent(self) -> None:
        """Attempts, accepted steps, evaluations and the history agree."""
        f, g, h = rayleigh_problem()
        s = Sphere(3)
        x0 = (0.6, 0.0, 0.8)
        r = riemannian_trust_region(s, f, g, h, x0)
        self.assertEqual(len(r.history), r.attempts + 1)
        self.assertEqual(sum(1 for rec in r.history if rec.accepted), r.iterations)
        self.assertEqual(r.retractions, r.attempts)
        self.assertEqual(
            r.objective_evaluations, 1 + r.attempts - r.retraction_failures
        )
        self.assertEqual(r.gradient_evaluations, 1 + r.iterations)
        self.assertEqual(r.history[-1].inner_reason, "none")
        self.assertEqual(r.history[-1].step_norm, 0.0)
        self.assertEqual(
            r.inner_iterations, sum(rec.inner_iterations for rec in r.history)
        )
        # the objective never increases along accepted steps
        values = [rec.objective for rec in r.history]
        for earlier, later in zip(values, values[1:], strict=False):
            self.assertLessEqual(later, earlier + 1e-15)
        view = r.as_optimization_result()
        self.assertEqual(view.converged, True)
        self.assertEqual(view.evaluations, r.objective_evaluations)

    def test_ratio_test_rejects_poor_steps(self) -> None:
        """A huge initial radius gives rejected steps; acceptance is ``rho > eta``."""
        f, g, h = rayleigh_problem()
        r = riemannian_trust_region(Sphere(3), f, g, h, TILTED_START, radius=50.0)
        self.assertEqual(r.status, "converged")
        finite = [rec for rec in r.history[:-1] if math.isfinite(rec.rho)]
        self.assertTrue(any(not rec.accepted for rec in finite))
        for rec in finite:
            self.assertEqual(rec.accepted, rec.rho > 0.1)
        # the radius is cut to a quarter of the rejected step
        rejected = next(rec for rec in finite if not rec.accepted)
        following = r.history[rejected.iteration + 1]
        self.assertAlmostEqual(following.radius, 0.25 * rejected.step_norm, places=12)
        values = [rec.objective for rec in r.history]
        for earlier, later in zip(values, values[1:], strict=False):
            self.assertLessEqual(later, earlier)

    def test_saddle_start_is_stationary_without_escape(self) -> None:
        """At ``e3`` (a maximum) the gradient is zero: first-order stop at once."""
        f, g, h = rayleigh_problem()
        r = riemannian_trust_region(Sphere(3), f, g, h, (0.0, 0.0, 1.0))
        self.assertEqual((r.status, r.iterations, r.attempts), ("converged", 0, 0))
        self.assertEqual(r.value, 5.0)
        self.assertTrue(math.isnan(r.minimum_curvature))
        self.assertFalse(r.second_order_checked)

    def test_saddle_start_escapes_by_negative_curvature(self) -> None:
        """``escape_saddles`` leaves ``e3`` (curvatures -8, -6) and ``e2``."""
        f, g, h = rayleigh_problem()
        s = Sphere(3)
        for start in ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)):
            r = riemannian_trust_region(s, f, g, h, start, escape_saddles=True)
            self.assertEqual(r.status, "converged", start)
            self.assertAlmostEqual(r.value, 1.0, places=13)
            self.assertAlmostEqual(abs(r.x[0]), 1.0, places=10)
            self.assertGreaterEqual(r.negative_curvature_escapes, 1)
            self.assertEqual(r.history[0].inner_reason, "negative_curvature_escape")
            self.assertTrue(r.history[0].accepted)
            self.assertGreater(r.history[0].predicted_reduction, 0.0)
            # the last test ran at the minimizer: curvatures 2 d_i - 2 d_1 = 2, 8
            self.assertTrue(r.second_order_checked)
            self.assertAlmostEqual(r.minimum_curvature, 2.0, places=9)
        # at the minimizer the escape test finds positive curvature and stops
        done = riemannian_trust_region(s, f, g, h, (1.0, 0.0, 0.0), escape_saddles=True)
        self.assertEqual(done.status, "converged")
        self.assertEqual(done.negative_curvature_escapes, 0)
        self.assertEqual(done.hessian_actions, 2)
        self.assertTrue(done.second_order_checked)
        self.assertAlmostEqual(done.minimum_curvature, 2.0, places=9)

    def test_minimum_curvature_is_the_last_test_not_the_last_negative_one(self) -> None:
        """Stopped after the escape from ``e3``: the curvature is that of ``e3``."""
        f, g, h = rayleigh_problem()
        for start, curvature in (((0.0, 0.0, 1.0), -8.0), ((0.0, 1.0, 0.0), -2.0)):
            r = riemannian_trust_region(
                Sphere(3), f, g, h, start, escape_saddles=True, max_iterations=1
            )
            self.assertEqual(r.status, "max_iterations", start)
            self.assertEqual(r.negative_curvature_escapes, 1)
            self.assertTrue(r.second_order_checked)
            self.assertAlmostEqual(r.minimum_curvature, curvature, places=9)

    def test_perturbed_saddle_uses_negative_curvature_in_the_subproblem(self) -> None:
        """A start next to ``e3`` leaves it by Steihaug's negative-curvature exit."""
        f, g, h = rayleigh_problem()
        eps = 1e-3
        x0 = (eps, 0.0, math.sqrt(1.0 - eps * eps))
        r = riemannian_trust_region(Sphere(3), f, g, h, x0)
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.value, 1.0, places=12)
        self.assertEqual(r.history[0].inner_reason, "negative_curvature")
        self.assertTrue(r.history[0].accepted)

    def test_second_order_slopes_on_the_sphere(self) -> None:
        """The normalization retraction is second order: Hessian slope about 3."""
        f, g, h = rayleigh_problem()
        s = Sphere(3)
        x = (0.6, 0.8, 0.0)
        check = check_second_order(
            s, f, g, h, x, (-0.8, 0.6, 0.5), exponents=range(2, 9)
        )
        self.assertAlmostEqual(check.gradient_slope, 2.0, delta=0.3)
        self.assertAlmostEqual(check.hessian_slope, 3.0, delta=0.3)

    def test_nonfinite_objective_region_is_rejected_not_clipped(self) -> None:
        """Trials with a NaN objective are rejected; convergence is never claimed."""
        f, g, h = rayleigh_problem()

        def blocked(x: Any) -> float:
            return math.nan if x[0] > 0.5 else f(x)

        r = riemannian_trust_region(
            Sphere(3), blocked, g, h, TILTED_START, max_iterations=60
        )
        self.assertGreater(r.nonfinite_values, 0)
        self.assertFalse(r.converged)
        self.assertIn(r.status, ("stagnation", "max_iterations"))
        self.assertTrue(math.isfinite(r.value))
        self.assertLessEqual(r.x[0], 0.5 + 1e-12)
        self.assertLessEqual(r.value, f(TILTED_START))

    def test_failed_retraction_shrinks_the_radius(self) -> None:
        """A retraction that raises counts as a failure and the run still converges."""

        class Picky(Sphere):
            def retract(self, x: Any, v: Any) -> tuple[float, ...]:
                if math.hypot(*v) > 0.5:
                    raise ValueError("step refused")
                return super().retract(x, v)

        f, g, h = rayleigh_problem()
        r = riemannian_trust_region(Picky(3), f, g, h, TILTED_START, radius=2.0)
        self.assertEqual(r.status, "converged")
        self.assertGreater(r.retraction_failures, 0)
        self.assertAlmostEqual(r.value, 1.0, places=12)


def pca_problem(
    c: Sequence[float],
) -> tuple[
    Callable[[Any], float],
    Callable[[Any], tuple[float, ...]],
    Callable[[Any, Any], tuple[float, ...]],
]:
    """Return MI-43: ``f = -tr(X'CX)`` for ``C = diag(c)`` on 3 x 2 flat matrices."""

    def f(x: Any) -> float:
        return -sum(c[i] * x[2 * i + j] ** 2 for i in range(3) for j in range(2))

    def g(x: Any) -> tuple[float, ...]:
        return tuple(-2 * c[i] * x[2 * i + j] for i in range(3) for j in range(2))

    def h(x: Any, v: Any) -> tuple[float, ...]:
        return tuple(-2 * c[i] * v[2 * i + j] for i in range(3) for j in range(2))

    return f, g, h


class MI43StiefelTrustRegion(unittest.TestCase):
    """MI-43 by the trust region, against wave M1's first-order results."""

    C = (5.0, 3.0, 1.0)

    @staticmethod
    def _projector(x: Sequence[float]) -> Rows:
        xm = rows_of_rect(x, 3, 2)
        return mm(xm, mt(xm))

    def test_pca_projector_and_value(self) -> None:
        """MI-43: value -8 and projector ``diag(1, 1, 0)``, as the first-order runs."""
        f, g, h = pca_problem(self.C)
        st = Stiefel(3, 2)
        base = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        x0 = st.retract(base, st.project_tangent(base, (0.1, 0.3, -0.2, 0.1, 0.4, 0.2)))
        tr = riemannian_trust_region(st, f, g, h, x0)
        cg = riemannian_conjugate_gradient(st, f, g, x0, gradient_tolerance=1e-9)
        self.assertEqual(tr.status, "converged")
        self.assertAlmostEqual(tr.value, -8.0, places=13)
        want = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
        self.assertLess(frob(madd(self._projector(tr.x), want, -1.0)), 1e-7)
        self.assertLess(
            frob(madd(self._projector(tr.x), self._projector(cg.x), -1.0)), 1e-6
        )
        self.assertLess(tr.point_residual, 1e-14)
        self.assertLess(tr.iterations, cg.iterations)
        # all eigenvalues of the Riemannian Hessian at the solution are positive
        values = riemannian_hessian_eigenvalues(st, tr.x, g, h)
        self.assertGreater(min(values), 0.0)

    def test_stationary_nonminimizer_is_left_by_negative_curvature(self) -> None:
        """MI-43: ``X = (e1, e3)`` is stationary (value -6); the escape reaches -8."""
        f, g, h = pca_problem(self.C)
        st = Stiefel(3, 2)
        x_a = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        stuck = riemannian_trust_region(st, f, g, h, x_a)
        self.assertEqual((stuck.status, stuck.iterations), ("converged", 0))
        self.assertAlmostEqual(stuck.value, -6.0, places=14)
        r = riemannian_trust_region(st, f, g, h, x_a, escape_saddles=True)
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.value, -8.0, places=11)
        self.assertGreaterEqual(r.negative_curvature_escapes, 1)

    def test_second_order_slope_at_a_stationary_point(self) -> None:
        """At a stationary point the Hessian slope is 3 for the QR retraction too."""
        f, g, h = pca_problem(self.C)
        st = Stiefel(3, 2)
        x_a = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        v = st.project_tangent(x_a, (0.0, 0.7, 0.4, 0.0, -0.3, 0.0))
        check = check_second_order(st, f, g, h, x_a, v, exponents=range(2, 9))
        self.assertAlmostEqual(check.gradient_slope, 2.0, delta=0.3)
        self.assertGreater(check.hessian_slope, 2.7)


def rows_of_rect(flat: Sequence[float], rows: int, columns: int) -> Rows:
    """Reshape a flat row-major vector into ``rows`` by ``columns``."""
    return [list(flat[i * columns : (i + 1) * columns]) for i in range(rows)]


class OtherManifolds(unittest.TestCase):
    """Every manifold of ``manifolds.py`` with a Hessian action works."""

    def test_euclidean_quadratic_is_one_newton_step(self) -> None:
        """On ``R^2`` it solves ``A x = b`` (``Fraction`` solution) in one step."""
        a = oracles.mat([[4, 1], [1, 3]])
        b = oracles.vec([1, 2])
        exact = tuple(float(v) for v in oracles.solve(a, b))

        def f(x: Any) -> float:
            return 2.0 * x[0] ** 2 + x[0] * x[1] + 1.5 * x[1] ** 2 - x[0] - 2 * x[1]

        def g(x: Any) -> tuple[float, ...]:
            return (4 * x[0] + x[1] - 1.0, x[0] + 3 * x[1] - 2.0)

        def h(x: Any, v: Any) -> tuple[float, ...]:
            return (4 * v[0] + v[1], v[0] + 3 * v[1])

        r = riemannian_trust_region(
            EuclideanSpace(2),
            f,
            g,
            h,
            (5.0, -4.0),
            radius=100.0,
            max_radius=1000.0,
            inner_tolerance=1e-14,
        )
        self.assertEqual(r.status, "converged")
        self.assertTrue(spd_close(r.x, exact, 1e-12))
        self.assertLessEqual(r.iterations, 2)  # exact CG: one Newton step

    def test_so3_procrustes(self) -> None:
        """MI-44: ``f = ||R - R0||^2 / 2`` reaches 0 at a proper rotation target."""
        axis = (2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0)
        angle = 1.1
        k = [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
        k2 = mm(k, k)
        target = flat_of(
            [
                [
                    float(i == j)
                    + math.sin(angle) * k[i][j]
                    + (1 - math.cos(angle)) * k2[i][j]
                    for j in range(3)
                ]
                for i in range(3)
            ]
        )

        def f(x: Any) -> float:
            return 0.5 * sum((a - b) ** 2 for a, b in zip(x, target, strict=True))

        def g(x: Any) -> tuple[float, ...]:
            return tuple(a - b for a, b in zip(x, target, strict=True))

        def h(x: Any, v: Any) -> tuple[float, ...]:
            return tuple(v)

        so3 = SpecialOrthogonal3()
        r = riemannian_trust_region(
            so3, f, g, h, (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        )
        self.assertEqual(r.status, "converged")
        self.assertLess(r.value, 1e-18)
        self.assertTrue(spd_close(r.x, target, 1e-9))
        self.assertLess(r.point_residual, 1e-14)

    def test_product_sphere_times_euclidean_mi46(self) -> None:
        """MI-46 objective ``x'y + |y|^2 / 2`` on ``S^1 x R^2``: minimum -1/2."""
        prod = ProductManifold(Sphere(2), EuclideanSpace(2))

        def f(z: Any) -> float:
            return z[0] * z[2] + z[1] * z[3] + 0.5 * (z[2] ** 2 + z[3] ** 2)

        def g(z: Any) -> tuple[float, ...]:
            return (z[2], z[3], z[0] + z[2], z[1] + z[3])

        def h(z: Any, v: Any) -> tuple[float, ...]:
            return (v[2], v[3], v[0] + v[2], v[1] + v[3])

        start = (0.6, 0.8, 1.0, -2.0)
        r = riemannian_trust_region(prod, f, g, h, start, radius=1.0)
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.value, -0.5, places=12)
        self.assertTrue(spd_close(r.x[2:], tuple(-c for c in r.x[:2]), 1e-6))
        self.assertAlmostEqual(math.hypot(r.x[0], r.x[1]), 1.0, places=14)

    def test_product_with_spd_component_converges(self) -> None:
        """A product with an SPD block runs: ``(P - 2)^2 + z^2`` has minimum 0."""
        prod = ProductManifold(SymmetricPositiveDefinite(1), EuclideanSpace(1))

        def f(z: Any) -> float:
            return (z[0] - 2.0) ** 2 + z[1] ** 2

        def g(z: Any) -> tuple[float, ...]:
            return (2.0 * (z[0] - 2.0), 2.0 * z[1])

        def h(z: Any, v: Any) -> tuple[float, ...]:
            return (2.0 * v[0], 2.0 * v[1])

        # P = 3 (the metric differs from the dot product), P = 1 and P = 2 (the
        # SPD block of the gradient is zero)
        for start in ((3.0, 1.0), (1.0, 1.0), (2.0, 1.0)):
            r = riemannian_trust_region(prod, f, g, h, start)
            self.assertEqual(r.status, "converged", start)
            self.assertAlmostEqual(r.x[0], 2.0, places=7)
            self.assertAlmostEqual(r.x[1], 0.0, places=7)
        nested = ProductManifold(EuclideanSpace(1), prod)
        r = riemannian_trust_region(
            nested,
            lambda z: f(z[1:]),
            lambda z: (0.0,) + tuple(g(z[1:])),
            lambda z, v: (0.0,) + tuple(h(z[1:], v[1:])),
            (0.0, 1.0, 1.0),
        )
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[1], 2.0, places=7)

    def test_manifold_without_hessian_and_bad_options(self) -> None:
        """Input validation of ``riemannian_trust_region``."""

        class NoHessian:
            name = "x"
            ambient_size = 1
            dimension = 1

        f, g, h = rayleigh_problem()
        s = Sphere(3)
        x0 = (1.0, 0.0, 0.0)
        with self.assertRaises(TypeError):
            riemannian_trust_region(NoHessian(), f, g, h, x0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            riemannian_trust_region(s, f, g, h, x0, eta=0.3)
        with self.assertRaises(ValueError):
            riemannian_trust_region(s, f, g, h, x0, radius=5.0, max_radius=1.0)
        with self.assertRaises(ValueError):
            riemannian_trust_region(s, f, g, h, x0, max_iterations=0)
        with self.assertRaises(ValueError):
            riemannian_trust_region(s, f, g, h, (2.0, 0.0, 0.0))  # not on the sphere
        with self.assertRaises(ValueError):
            riemannian_trust_region(s, lambda x: math.nan, g, h, x0)
        with self.assertRaises(ValueError):
            riemannian_trust_region(s, f, lambda x: (math.nan,) * 3, h, x0)
        with self.assertRaises(TypeError):
            riemannian_trust_region(s, f, g, None, x0)  # type: ignore[arg-type]

    def test_iteration_limit_is_not_convergence(self) -> None:
        """One attempt from a far start ends as ``max_iterations``."""
        f, g, h = rayleigh_problem()
        r = riemannian_trust_region(
            Sphere(3), f, g, h, TILTED_START, max_iterations=1, radius=0.1
        )
        self.assertEqual(
            (r.status, r.stop_reason, r.converged),
            ("max_iterations", "max_iterations", False),
        )


class RobustnessFixes(unittest.TestCase):
    """Regression tests of defects of the first version."""

    MATS = [[[2.0, 1.0], [1.0, 1.0]], [[18.0, 9.0], [9.0, 5.0]]]

    def test_first_order_methods_use_the_riemannian_gradient_on_spd(self) -> None:
        """Steepest descent solves the Karcher problem; the norm is the true one."""
        f, g = karcher_objective(self.MATS), karcher_gradient(self.MATS)
        m = SymmetricPositiveDefinite(2)
        for start in ((3.0, 0.0, 0.0, 3.0), (40.0, 0.0, 0.0, 0.05)):
            r = riemannian_steepest_descent(m, f, g, start, gradient_tolerance=1e-8)
            self.assertEqual(r.status, "converged", start)
            self.assertTrue(spd_close(r.x, (6.0, 3.0, 3.0, 2.0), 1e-6), r.x)
            true = m.norm(r.x, m.riemannian_gradient(r.x, g(r.x)))
            self.assertLess(true, 1e-7)
            # the reported norm is the metric norm of the gradient map, not of sym(G)
            self.assertAlmostEqual(r.gradient_norm, true, delta=1e-7)
            self.assertLess(r.iterations, 60)

    def test_check_gradient_accepts_the_exact_gradient_on_spd(self) -> None:
        """The directional derivative is ``<P sym(G) P, V>_P``, so the check passes."""
        f, g = karcher_objective(self.MATS), karcher_gradient(self.MATS)
        m = SymmetricPositiveDefinite(2)
        point, v = (3.0, 0.5, 0.5, 2.0), (1.0, 0.5, 0.5, -1.0)
        check = check_gradient(m, f, g, point, v, exponents=range(8, 16))
        self.assertLess(check.relative_error, 1e-6)
        # the number the check compares with is tr(G'V), by hand
        trace = sum(a * b for a, b in zip(g(point), v, strict=True))
        self.assertAlmostEqual(check.directional_derivative, trace, delta=1e-12)

    def test_first_order_results_are_unchanged_on_embedded_manifolds(self) -> None:
        """A manifold that offers ``project_tangent`` as its gradient map is unchanged.

        Sphere and Stiefel have no ``riemannian_gradient`` and take the old
        path; a subclass whose gradient map is ``project_tangent`` takes the
        new path and the two results are ``repr``-identical.
        """

        class SphereWithMap(Sphere):
            def riemannian_gradient(self, x: Any, g: Any) -> tuple[float, ...]:
                return tuple(self.project_tangent(x, g))

        class StiefelWithMap(Stiefel):
            def riemannian_gradient(self, x: Any, g: Any) -> tuple[float, ...]:
                return tuple(self.project_tangent(x, g))

        f, g, _ = rayleigh_problem()
        start = TILTED_START
        for method in (riemannian_steepest_descent, riemannian_conjugate_gradient):
            plain = method(Sphere(3), f, g, start, gradient_tolerance=1e-9)
            mapped = method(SphereWithMap(3), f, g, start, gradient_tolerance=1e-9)
            self.assertEqual(repr(plain), repr(mapped), method.__name__)
        ones = tuple(1.0 if i == j else 0.0 for i in range(3) for j in range(2))
        start3 = tuple(c + 0.1 * math.sin(7.0 * k) for k, c in enumerate(ones))
        manifold = Stiefel(3, 2)
        start3 = manifold.retract(ones, manifold.project_tangent(ones, start3))

        def objective(x: Any) -> float:
            return -(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[3] ** 2)

        def grad(x: Any) -> tuple[float, ...]:
            return tuple(-2.0 * c for c in x[:4]) + (0.0, 0.0)

        for method in (riemannian_steepest_descent, riemannian_conjugate_gradient):
            plain = method(manifold, objective, grad, start3, gradient_tolerance=1e-9)
            mapped = method(
                StiefelWithMap(3, 2), objective, grad, start3, gradient_tolerance=1e-9
            )
            self.assertEqual(repr(plain), repr(mapped), method.__name__)

    def test_first_order_methods_run_on_a_product_with_an_spd_block(self) -> None:
        """The product gradient map is block by block, so the methods converge."""
        prod = ProductManifold(SymmetricPositiveDefinite(1), EuclideanSpace(1))

        def f(z: Any) -> float:
            return (z[0] - 2.0) ** 2 + z[1] ** 2

        def g(z: Any) -> tuple[float, ...]:
            return (2.0 * (z[0] - 2.0), 2.0 * z[1])

        r = riemannian_steepest_descent(prod, f, g, (1.0, 1.0))
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 2.0, places=6)
        check = check_gradient(prod, f, g, (1.0, 1.0), (0.1, 0.1))
        self.assertLess(check.relative_error, 1e-6)

    def test_numerically_singular_retraction_results_are_refused(self) -> None:
        """Underflow of ``exp`` or a huge condition number raises, never returns."""
        one = SymmetricPositiveDefinite(1)
        with self.assertRaisesRegex(ValueError, "positive definite"):
            one.exponential((1.0,), (-800.0,))
        with self.assertRaisesRegex(ValueError, "positive definite"):
            one.retract((1.0,), (-800.0,))
        quadratic = SymmetricPositiveDefinite(2, retraction="quadratic")
        ident = (1.0, 0.0, 0.0, 1.0)
        with self.assertRaisesRegex(ValueError, "positive definite"):
            quadratic.retract(ident, (1e9, 0.0, 0.0, 0.0))
        # moderate steps are unaffected
        self.assertAlmostEqual(one.exponential((1.0,), (-5.0,))[0], math.exp(-5.0))
        self.assertGreater(quadratic.retract(ident, (1e3, 0.0, 0.0, 0.0))[0], 1e3)

    def test_tangent_basis_is_orthonormal_in_the_metric(self) -> None:
        """``tangent_basis`` has ``dim`` symmetric vectors with Gram matrix ``I``."""
        m = SymmetricPositiveDefinite(3)
        point = (4.0, 1.0, 0.5, 1.0, 3.0, -0.5, 0.5, -0.5, 2.0)
        basis = m.tangent_basis(point)
        self.assertEqual(len(basis), m.dimension)
        for a, ba in enumerate(basis):
            m.check_tangent(point, ba)
            for b, bb in enumerate(basis):
                want = 1.0 if a == b else 0.0
                self.assertAlmostEqual(m.inner(point, ba, bb), want, delta=1e-13)

    def test_escape_test_works_at_a_large_scale(self) -> None:
        """At ``P = 1e9 diag(1, 1/2)`` the Hessian spectrum and the escape test work.

        ``f = tr(AP) - log det P`` with ``A = diag(1, 2) / s`` has its minimum at
        ``A^-1`` with all three Hessian eigenvalues equal to 1 at every
        scale (the geometry is scale invariant). A Gram-Schmidt threshold that
        is absolute in the metric norm finds no tangent directions there.
        """
        scale = 1e9
        a = (1.0 / scale, 0.0, 0.0, 2.0 / scale)

        def f(x: Any) -> float:
            return a[0] * x[0] + a[3] * x[3] - math.log(x[0] * x[3] - x[1] * x[2])

        def g(x: Any) -> tuple[float, ...]:
            det = x[0] * x[3] - x[1] * x[2]
            return (
                a[0] - x[3] / det,
                x[1] / det,
                x[2] / det,
                a[3] - x[0] / det,
            )

        def h(x: Any, v: Any) -> tuple[float, ...]:
            det = x[0] * x[3] - x[1] * x[2]
            inv = ((x[3] / det, -x[1] / det), (-x[2] / det, x[0] / det))
            vm = ((v[0], v[1]), (v[2], v[3]))
            t = mm([list(r) for r in inv], [list(r) for r in vm])
            u = mm(t, [list(r) for r in inv])
            return flat_of(u)

        m = SymmetricPositiveDefinite(2)
        minimizer = (scale, 0.0, 0.0, scale / 2.0)
        for value in riemannian_hessian_eigenvalues(m, minimizer, g, h):
            self.assertAlmostEqual(value, 1.0, delta=1e-6)
        r = riemannian_trust_region(m, f, g, h, minimizer, escape_saddles=True)
        self.assertEqual(r.status, "converged")
        self.assertTrue(r.second_order_checked)
        self.assertAlmostEqual(r.minimum_curvature, 1.0, delta=1e-6)

        class GramSchmidtOnly(SymmetricPositiveDefinite):
            tangent_basis = None  # type: ignore[assignment]

        with self.assertRaisesRegex(ValueError, "tangent directions"):
            riemannian_hessian_eigenvalues(GramSchmidtOnly(2), minimizer, g, h)

    def test_escape_dimension_limit_is_checked_at_entry(self) -> None:
        """A manifold above the dense-Hessian limit is refused before any call."""
        calls = [0]

        def f(x: Any) -> float:
            calls[0] += 1
            return float(x[0])

        def g(x: Any) -> tuple[float, ...]:
            return (1.0,) + (0.0,) * (len(x) - 1)

        def h(x: Any, v: Any) -> tuple[float, ...]:
            return (0.0,) * len(x)

        start = (1.0,) + (0.0,) * 400
        with self.assertRaisesRegex(ValueError, "escape_saddles"):
            riemannian_trust_region(Sphere(401), f, g, h, start, escape_saddles=True)
        self.assertEqual(calls[0], 0)

    def test_start_below_the_gradient_tolerance_stops_even_next_to_a_saddle(
        self,
    ) -> None:
        """Steihaug's negative-curvature exit needs ``||g_0|| > tolerance``."""
        f, g, h = rayleigh_problem()
        eps = 1e-9
        x0 = (eps, 0.0, math.sqrt(1.0 - eps * eps))
        r = riemannian_trust_region(Sphere(3), f, g, h, x0)
        self.assertEqual((r.status, r.iterations), ("converged", 0))
        self.assertGreater(r.value, 4.99)
        again = riemannian_trust_region(Sphere(3), f, g, h, x0, escape_saddles=True)
        self.assertAlmostEqual(again.value, 1.0, places=12)


class NegativeControls(unittest.TestCase):
    """Wrong variants of the SPD manifold fail the trust-region fixtures."""

    def test_euclidean_gradient_direction_does_not_solve_karcher(self) -> None:
        """Using ``sym(G)`` as the gradient map stalls or fails the Karcher fixture."""

        class SymGradient(SymmetricPositiveDefinite):
            def riemannian_gradient(self, x: Any, g: Any) -> tuple[float, ...]:
                return self.project_tangent(x, g)

        mats = [[[2.0, 1.0], [1.0, 1.0]], [[18.0, 9.0], [9.0, 5.0]]]
        f, g = karcher_objective(mats), karcher_gradient(mats)
        h = central_difference_action(g)
        r = riemannian_trust_region(
            SymGradient(2),
            f,
            g,
            h,
            (3.0, 0.0, 0.0, 3.0),
            gradient_tolerance=1e-8,
            max_iterations=60,
        )
        self.assertFalse(r.converged and spd_close(r.x, (6.0, 3.0, 3.0, 2.0), 1e-6))

    def test_additive_retraction_leaves_the_manifold(self) -> None:
        """``P + V`` is not SPD for large steps: failures are counted, none returned."""

        class Additive(SymmetricPositiveDefinite):
            def retract(self, x: Any, v: Any) -> tuple[float, ...]:
                return tuple(a + b for a, b in zip(x, v, strict=True))

        mats = [
            [[1.0, 0.0], [0.0, 2.0]],
            [[4.0, 0.0], [0.0, 8.0]],
            [[16.0, 0.0], [0.0, 32.0]],
        ]
        f, g = karcher_objective(mats), karcher_gradient(mats)
        h = central_difference_action(g)
        r = riemannian_trust_region(
            Additive(2),
            f,
            g,
            h,
            (30.0, 0.0, 0.0, 0.6),
            radius=30.0,
            max_radius=100.0,
            max_iterations=40,
        )
        self.assertGreater(r.retraction_failures, 0)
        values, _ = symmetric_eigen(tuple(tuple(row) for row in rows_of(r.x, 2)))
        self.assertGreater(values[0], 0.0)


if __name__ == "__main__":
    unittest.main()
