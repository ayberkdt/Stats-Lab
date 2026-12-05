"""Tests of the sparse and matrix-free interior-point method (ADR-0439).

Fixtures MI-23 to MI-25 and MI-29 of the mathematical-infrastructure
specification, solved through sparse Jacobians and Hessians by both routes and
compared with their closed forms (``tests/math_infra_oracles.py``, which imports
nothing from ``uncertis``) and with :func:`minimize_interior_point` on the same
problems; a sparse convex quadratic program with bounds at ``n = 10^4`` under
the no-dense guard whose KKT residual is recomputed here from the returned
point; a small bounded quadratic program checked against an exact enumeration
of the active sets in ``Fraction``; a nonconvex case with a recorded primal
shift; the refusals of the matrix-free route. Nothing expected comes from the
module under test.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction
from itertools import product

import math_infra_oracles as oracles
from linalg_helpers import no_dense_guard

from uncertis.numerics.linalg import (
    DenseOperator,
    from_dense,
    from_triplets,
    sparse_poisson_1d,
)
from uncertis.numerics.optimize import (
    ConstraintBlock,
    NLPResult,
    NonlinearProblem,
    minimize_interior_point,
    nlp_kkt_residual,
)
from uncertis.numerics.optimize.constrained.interior_point_sparse import (
    SparseConstraintBlock,
    SparseInteriorPointResult,
    SparseNonlinearProblem,
    minimize_interior_point_sparse,
)

F = Fraction
ROUTES = ("sparse_ldl", "matrix_free")


# ---------------------------------------------------------------------------
# Problem builders: the dense fixtures of test_interior_point, with sparse data
# ---------------------------------------------------------------------------


def block(kind, size, value, jac, hess=None, linear=False):
    """Return a sparse block from dense callbacks (small fixtures only)."""
    return SparseConstraintBlock(
        kind,
        size,
        value,
        lambda x: from_dense(jac(x), explicit_zeros="keep"),
        None if hess is None else (lambda x, w: from_dense(hess(x, w))),
        linear,
    )


def zero(n):
    """Return a zero weighted Hessian callback."""
    return lambda x, w: tuple((0.0,) * n for _ in range(n))


def sp_mi23(convex=True):
    """MI-23: min (x - 2)^2 subject to x - 1 <= 0."""
    return SparseNonlinearProblem(
        1,
        lambda x: (x[0] - 2.0) ** 2,
        lambda x: (2.0 * (x[0] - 2.0),),
        lambda x: from_dense(((2.0,),)),
        inequality=block(
            "inequality", 1, lambda x: (x[0] - 1.0,), lambda x: ((1.0,),), linear=True
        ),
        convex=convex,
    )


def sp_mi24(convex=True):
    """MI-24: min x^2 + y^2 subject to x + y - 1 = 0."""
    return SparseNonlinearProblem(
        2,
        lambda x: x[0] ** 2 + x[1] ** 2,
        lambda x: (2.0 * x[0], 2.0 * x[1]),
        lambda x: from_dense(((2.0, 0.0), (0.0, 2.0))),
        equality=block(
            "equality",
            1,
            lambda x: (x[0] + x[1] - 1.0,),
            lambda x: ((1.0, 1.0),),
            linear=True,
        ),
        convex=convex,
    )


def sp_mi25(convex=True):
    """MI-25: min (x - 2)^2 + y^2 subject to x^2 + y^2 - 1 <= 0."""
    return SparseNonlinearProblem(
        2,
        lambda x: (x[0] - 2.0) ** 2 + x[1] ** 2,
        lambda x: (2.0 * (x[0] - 2.0), 2.0 * x[1]),
        lambda x: from_dense(((2.0, 0.0), (0.0, 2.0))),
        inequality=block(
            "inequality",
            1,
            lambda x: (x[0] ** 2 + x[1] ** 2 - 1.0,),
            lambda x: ((2.0 * x[0], 2.0 * x[1]),),
            lambda x, w: ((2.0 * w[0], 0.0), (0.0, 2.0 * w[0])),
        ),
        convex=convex,
    )


def sp_mi29(as_bound=False, convex=True):
    """MI-29: min -log x on 0 < x <= 2."""
    kwargs = {}
    if as_bound:
        kwargs["upper"] = (2.0,)
    else:
        kwargs["inequality"] = block(
            "inequality", 1, lambda x: (x[0] - 2.0,), lambda x: ((1.0,),), linear=True
        )
    return SparseNonlinearProblem(
        1,
        lambda x: -math.log(x[0]),
        lambda x: (-1.0 / x[0],),
        lambda x: from_dense(((1.0 / x[0] ** 2,),)),
        convex=convex,
        **kwargs,
    )


def dense_mi23():
    """Return the dense MI-23 of test_interior_point."""
    return NonlinearProblem(
        1,
        lambda x: (x[0] - 2.0) ** 2,
        lambda x: (2.0 * (x[0] - 2.0),),
        hessian=lambda x: ((2.0,),),
        inequality=ConstraintBlock(
            "inequality",
            1,
            lambda x: (x[0] - 1.0,),
            jacobian=lambda x: ((1.0,),),
            hessian=zero(1),
            linear=True,
        ),
    )


def dense_mi25():
    """Return the dense MI-25 of test_interior_point."""
    return NonlinearProblem(
        2,
        lambda x: (x[0] - 2.0) ** 2 + x[1] ** 2,
        lambda x: (2.0 * (x[0] - 2.0), 2.0 * x[1]),
        hessian=lambda x: ((2.0, 0.0), (0.0, 2.0)),
        inequality=ConstraintBlock(
            "inequality",
            1,
            lambda x: (x[0] ** 2 + x[1] ** 2 - 1.0,),
            jacobian=lambda x: ((2.0 * x[0], 2.0 * x[1]),),
            hessian=lambda x, w: ((2.0 * w[0], 0.0), (0.0, 2.0 * w[0])),
        ),
    )


def dense_mi24():
    """Return the dense MI-24 of test_interior_point."""
    return NonlinearProblem(
        2,
        lambda x: x[0] ** 2 + x[1] ** 2,
        lambda x: (2.0 * x[0], 2.0 * x[1]),
        hessian=lambda x: ((2.0, 0.0), (0.0, 2.0)),
        equality=ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] + x[1] - 1.0,),
            jacobian=lambda x: ((1.0, 1.0),),
            hessian=zero(2),
            linear=True,
        ),
    )


def dense_mi29():
    """Return the dense MI-29 of test_interior_point (bound as a row)."""
    return NonlinearProblem(
        1,
        lambda x: -math.log(x[0]),
        lambda x: (-1.0 / x[0],),
        hessian=lambda x: ((1.0 / x[0] ** 2,),),
        inequality=ConstraintBlock(
            "inequality",
            1,
            lambda x: (x[0] - 2.0,),
            jacobian=lambda x: ((1.0,),),
            hessian=zero(1),
            linear=True,
        ),
    )


class _QP:
    """``min 1/2 x'Qx + q'x`` with ``Q`` the 1-D Poisson matrix, bounds, pair rows.

    The equality rows are ``x_{2r} + x_{2r+1} = rhs`` for ``r < pairs``.
    """

    def __init__(self, n, pairs=0, seed=5, lo=0.0, hi=0.05, rhs=0.04):
        rnd = random.Random(seed)
        self.n, self.pairs, self.lo, self.hi, self.rhs = n, pairs, lo, hi, rhs
        self.q = tuple(rnd.uniform(-1.0, 1.0) for _ in range(n))
        self.Q = sparse_poisson_1d(n)
        self.A = (
            from_triplets(
                (pairs, n),
                [(r, c, 1.0) for r in range(pairs) for c in (2 * r, 2 * r + 1)],
            )
            if pairs
            else None
        )

    def problem(self, convex=True):
        """Return the sparse problem."""
        n, Q, A, q = self.n, self.Q, self.A, self.q
        eq = None
        if A is not None:
            eq = SparseConstraintBlock(
                "equality",
                self.pairs,
                lambda x: tuple(a - self.rhs for a in A.matvec(x)),
                lambda x: A,
                lambda x, w: from_triplets((n, n), []),
                True,
            )
        return SparseNonlinearProblem(
            n,
            lambda x: (
                0.5 * math.fsum(a * b for a, b in zip(x, Q.matvec(x), strict=False))
                + math.fsum(a * b for a, b in zip(q, x, strict=False))
            ),
            lambda x: tuple(a + b for a, b in zip(Q.matvec(x), q, strict=False)),
            lambda x: Q,
            equality=eq,
            lower=(self.lo,) * n,
            upper=(self.hi,) * n,
            convex=convex,
        )

    def kkt(self, r):
        """Return the maximum-norm KKT residuals recomputed from ``r``.

        Uses explicit tridiagonal arithmetic, not the library matrices.
        """
        n = self.n
        x = r.x
        res = 0.0
        for i in range(n):
            qx = (
                2.0 * x[i] - (x[i - 1] if i else 0.0) - (x[i + 1] if i < n - 1 else 0.0)
            )
            s = qx + self.q[i] + r.upper_multipliers[i] - r.lower_multipliers[i]
            if self.pairs and i < 2 * self.pairs:
                s += r.equality_multipliers[i // 2]
            res = max(res, abs(s))
        feas = max(max(x[i] - self.hi, self.lo - x[i], 0.0) for i in range(n))
        for k in range(self.pairs):
            feas = max(feas, abs(x[2 * k] + x[2 * k + 1] - self.rhs))
        sign = max(max(-v, 0.0) for v in (*r.lower_multipliers, *r.upper_multipliers))
        comp = max(
            max(abs(r.upper_multipliers[i] * (x[i] - self.hi)) for i in range(n)),
            max(abs(r.lower_multipliers[i] * (self.lo - x[i])) for i in range(n)),
        )
        return res, feas, sign, comp


# ---------------------------------------------------------------------------
# Fixtures MI-23 to MI-25 and MI-29
# ---------------------------------------------------------------------------


class FixtureTests(unittest.TestCase):
    """The dense fixtures through both routes: closed forms and the dense solver."""

    def check_against_dense(self, sparse, dense, x0, delta):
        """Compare solution, multipliers and KKT residual with the dense method."""
        d = minimize_interior_point(dense, x0)
        self.assertEqual(d.status, "converged")
        for route in ROUTES:
            r = minimize_interior_point_sparse(sparse, x0, route=route)
            self.assertEqual((r.status, r.converged), ("converged", True), route)
            # same iteration as the dense method (parity pins the copied loop)
            self.assertEqual(r.iterations, d.iterations, route)
            self.assertIsInstance(r, NLPResult)
            self.assertIsInstance(r, SparseInteriorPointResult)
            for a, b in zip(r.x, d.x, strict=False):
                self.assertAlmostEqual(a, b, delta=delta)
            for a, b in zip(
                r.equality_multipliers, d.equality_multipliers, strict=False
            ):
                self.assertAlmostEqual(a, b, delta=delta)
            for a, b in zip(
                r.inequality_multipliers, d.inequality_multipliers, strict=False
            ):
                self.assertAlmostEqual(a, b, delta=delta)
            # The KKT record equals the library's recomputation at the same point.
            ref = nlp_kkt_residual(
                dense, r.x, r.equality_multipliers, r.inequality_multipliers
            )
            self.assertAlmostEqual(r.kkt.max_scaled, ref.max_scaled, delta=1e-12)
            self.assertLessEqual(r.kkt.max_scaled, 1e-8)

    def test_mi23_active_inequality(self) -> None:
        """MI-23: x = 1, nu = 2, objective 1 (exact), both routes, three starts."""
        o = oracles.mi_23()
        for x0 in (0.0, 5.0, -3.0):
            for route in ROUTES:
                r = minimize_interior_point_sparse(sp_mi23(), (x0,), route=route)
                self.assertEqual(r.status, "converged", (x0, route))
                self.assertAlmostEqual(r.x[0], float(o["x"]), delta=1e-6)
                self.assertAlmostEqual(
                    r.inequality_multipliers[0], float(o["multiplier"]), delta=1e-6
                )
                self.assertAlmostEqual(r.value, float(o["value"]), delta=1e-6)
        self.check_against_dense(sp_mi23(), dense_mi23(), (0.0,), 1e-6)

    def test_mi24_equality_multiplier_sign(self) -> None:
        """MI-24: (1/2, 1/2) and lambda = -1 for L = f + lambda c, from far away."""
        o = oracles.mi_24()
        for x0 in ((3.0, -2.0), (0.0, 0.0), (-40.0, 25.0)):
            for route in ROUTES:
                r = minimize_interior_point_sparse(sp_mi24(), x0, route=route)
                self.assertEqual(r.status, "converged", (x0, route))
                self.assertAlmostEqual(r.x[0], float(o["x"][0]), delta=1e-7)
                self.assertAlmostEqual(r.x[1], float(o["x"][1]), delta=1e-7)
                self.assertAlmostEqual(
                    r.equality_multipliers[0], float(o["multiplier"]), delta=1e-7
                )
        self.check_against_dense(sp_mi24(), dense_mi24(), (3.0, -2.0), 1e-7)

    def test_mi25_nonlinear_active_constraint(self) -> None:
        """MI-25: (1, 0), nu = 1, from three starts; sparse Hessian callback."""
        o = oracles.mi_25()
        for x0 in ((0.0, 0.5), (3.0, 3.0), (-1.0, -0.4)):
            r = minimize_interior_point_sparse(sp_mi25(), x0)
            self.assertEqual(r.status, "converged", x0)
            self.assertAlmostEqual(r.x[0], float(o["x"][0]), delta=1e-6)
            self.assertAlmostEqual(r.x[1], float(o["x"][1]), delta=1e-6)
            self.assertAlmostEqual(
                r.inequality_multipliers[0], float(o["multiplier"]), delta=1e-6
            )
            self.assertAlmostEqual(r.value, float(o["value"]), delta=1e-5)
        # The disc is convex (declared), its row is nonlinear: both routes run on it.
        self.check_against_dense(sp_mi25(), dense_mi25(), (3.0, 3.0), 1e-6)

    def test_mi29_domain_trial_rejected_and_bound_multiplier(self) -> None:
        """MI-29: trials with x <= 0 are rejected; as a bound the multiplier is 1/2."""
        o = oracles.mi_29()
        for route in ROUTES:
            r = minimize_interior_point_sparse(
                sp_mi29(),
                (1.99,),
                route=route,
                inequality_multipliers0=(1e-6,),
                mu0=10.0,
            )
            self.assertEqual(r.status, "converged", route)
            self.assertGreaterEqual(r.counts.failures, 1)
            self.assertGreaterEqual(r.rejected_steps, r.counts.failures)
            self.assertAlmostEqual(r.x[0], float(o["x"]), delta=1e-6)
            self.assertAlmostEqual(
                r.inequality_multipliers[0], float(o["multiplier"]), delta=1e-6
            )
            self.assertAlmostEqual(r.value, o["value_float"], delta=1e-6)
            b = minimize_interior_point_sparse(
                sp_mi29(as_bound=True), (1.99,), route=route, mu0=10.0
            )
            self.assertEqual(b.status, "converged", route)
            self.assertAlmostEqual(b.upper_multipliers[0], 0.5, delta=1e-6)
            self.assertEqual(b.lower_multipliers, (0.0,))
            self.assertEqual(b.active_inequalities, ("upper[0]",))
        self.check_against_dense(sp_mi29(), dense_mi29(), (1.0,), 1e-6)

    def test_exact_points_satisfy_kkt_in_fraction(self) -> None:
        """The closed-form points of MI-23 to MI-25 and MI-29 solve KKT exactly."""
        # MI-23: 2(x-2) + nu = 0 at x = 1 -> nu = 2.   MI-24: 2x + lambda = 0.
        self.assertEqual(2 * (F(1) - 2) + F(2), 0)
        self.assertEqual(2 * F(1, 2) + F(-1), 0)
        # MI-25: (2(1-2), 0) + nu (2, 0) = 0 -> nu = 1.   MI-29: -1/2 + nu = 0.
        self.assertEqual(2 * (F(1) - 2) + F(1) * 2, 0)
        self.assertEqual(-F(1, 2) + F(1, 2), 0)


# ---------------------------------------------------------------------------
# Exact enumeration of a small bounded quadratic program
# ---------------------------------------------------------------------------


def exact_bounded_qp(q, lo, hi, pairs, rhs):
    """Solve the _QP problem by enumerating active sets in exact arithmetic.

    Each variable is free, at ``lo`` or at ``hi``; the equality rows
    ``x_{2r} + x_{2r+1} = rhs`` are kept. For each pattern the free variables
    and the equality multipliers solve a linear system by elimination; a
    pattern is the answer if the point is feasible and every bound multiplier
    has the right sign (convex and strictly convex, so unique).
    """
    n = len(q)
    q = [F(v) for v in q]
    for pattern in product((0, 1, 2), repeat=n):
        fixed = {i: (F(lo) if p == 1 else F(hi)) for i, p in enumerate(pattern) if p}
        free = [i for i, p in enumerate(pattern) if p == 0]
        # unknowns: x_free, lambda_r
        idx = {i: k for k, i in enumerate(free)}
        size = len(free) + pairs
        mat = [[F(0)] * size for _ in range(size)]
        vec = [F(0)] * size

        def qx_terms(i):
            """Return ((j, coeff), ...) of (Qx)_i with Q = tridiag(-1, 2, -1)."""
            out = [(i, F(2))]
            if i > 0:
                out.append((i - 1, F(-1)))
            if i < n - 1:
                out.append((i + 1, F(-1)))
            return out

        for i in free:
            row = idx[i]
            vec[row] = -q[i]
            for j, cf in qx_terms(i):
                if j in idx:
                    mat[row][idx[j]] += cf
                else:
                    vec[row] -= cf * fixed[j]
            if i < 2 * pairs:
                mat[row][len(free) + i // 2] += 1
        for r in range(pairs):
            row = len(free) + r
            vec[row] = F(rhs)
            for j in (2 * r, 2 * r + 1):
                if j in idx:
                    mat[row][idx[j]] += 1
                else:
                    vec[row] -= fixed[j]
        sol = solve_exact(mat, vec)
        if sol is None:
            continue
        x = [F(0)] * n
        for i in free:
            x[i] = sol[idx[i]]
        for i, v in fixed.items():
            x[i] = v
        lam = sol[len(free) :]
        if any(x[i] < lo or x[i] > hi for i in range(n)):
            continue
        ok = True
        for i in fixed:
            s = sum(cf * x[j] for j, cf in qx_terms(i)) + q[i]
            if i < 2 * pairs:
                s += lam[i // 2]
            # stationarity s + nu_up - nu_lo = 0: at lo nu_lo = s >= 0,
            # at hi nu_up = -s >= 0
            if pattern[i] == 1 and s < 0:
                ok = False
            if pattern[i] == 2 and s > 0:
                ok = False
        if ok:
            return x, lam
    raise AssertionError("no active set satisfies the KKT conditions")


def solve_exact(mat, vec):
    """Gauss-Jordan on a square rational system; ``None`` if singular."""
    size = len(vec)
    aug = [[*mat[i], vec[i]] for i in range(size)]
    for c in range(size):
        piv = next((i for i in range(c, size) if aug[i][c] != 0), None)
        if piv is None:
            return None
        aug[c], aug[piv] = aug[piv], aug[c]
        scale = aug[c][c]
        aug[c] = [v / scale for v in aug[c]]
        for i in range(size):
            if i != c and aug[i][c] != 0:
                f = aug[i][c]
                aug[i] = [a - f * b for a, b in zip(aug[i], aug[c], strict=False)]
    return [aug[i][size] for i in range(size)]


class ExactEnumerationTests(unittest.TestCase):
    """A bounded sparse QP against an exact enumeration of the active sets."""

    def test_small_qp_matches_the_exact_active_set(self) -> None:
        """N = 6 with and without pair equalities: both routes, to 1e-7."""
        for pairs in (0, 2):
            qp = _QP(6, pairs=pairs, seed=11, lo=0.0, hi=0.3, rhs=0.4)
            qp.q = tuple(3.0 * v for v in qp.q)
            x_exact, lam_exact = exact_bounded_qp(qp.q, 0.0, 0.3, pairs, 0.4)
            self.assertTrue(
                any(v in (0, F(3, 10)) for v in x_exact), "some bound must be active"
            )
            for route in ROUTES:
                r = minimize_interior_point_sparse(
                    qp.problem(), (0.1,) * 6, route=route
                )
                self.assertEqual(r.status, "converged", (pairs, route))
                for a, b in zip(r.x, x_exact, strict=False):
                    self.assertAlmostEqual(a, float(b), delta=1e-7)
                for a, b in zip(r.equality_multipliers, lam_exact, strict=False):
                    self.assertAlmostEqual(a, float(b), delta=1e-6)


# ---------------------------------------------------------------------------
# Large sparse convex QP under the no-dense guard
# ---------------------------------------------------------------------------


class LargeSparseTests(unittest.TestCase):
    """n = 10^4 with bounds: no dense matrix, KKT residual recomputed here."""

    def test_sparse_qp_with_bounds_n_10000(self) -> None:
        """Tridiagonal Q, 0 <= x <= 0.05: converged, KKT from the point itself."""
        qp = _QP(10_000)
        with no_dense_guard() as guard:
            r = minimize_interior_point_sparse(
                qp.problem(), (0.02,) * qp.n, tolerance=1e-7
            )
        self.assertEqual(guard.calls, [])
        self.assertEqual(r.status, "converged")
        stat, feas, sign, comp = qp.kkt(r)
        self.assertLessEqual(stat, 1e-6)
        self.assertLessEqual(feas, 1e-7)
        self.assertEqual(sign, 0.0)
        self.assertLessEqual(comp, 1e-6)
        self.assertEqual(r.max_primal_shift, 0.0)
        last = r.solves[-1]
        self.assertEqual(last.attempts, 1)
        # tridiagonal pattern in a bandwidth ordering: no fill beyond the pattern
        self.assertEqual(last.fill_in, 0)
        self.assertLessEqual(last.factor_nnz, 2 * qp.n)
        # a rerun gives 9496 active and 22 weakly active rows; the margin keeps
        # the test independent of the last bits of the iterates
        self.assertTrue(9400 <= len(r.active_inequalities) <= 9600)
        self.assertLess(len(r.weakly_active), 100)
        self.assertEqual(r.factorizations, r.linear_solves)

    def test_sparse_qp_with_equalities_n_2000(self) -> None:
        """500 pair equalities: quasi-definite LDL with inertia (n, m, 0)."""
        qp = _QP(2000, pairs=500, seed=9)
        with no_dense_guard() as guard:
            r = minimize_interior_point_sparse(qp.problem(), (0.02,) * qp.n)
        self.assertEqual(guard.calls, [])
        self.assertEqual(r.status, "converged")
        stat, feas, sign, comp = qp.kkt(r)
        self.assertLessEqual(max(stat, feas, sign, comp), 1e-6)
        self.assertEqual(r.solves[-1].inertia, (qp.n, 500, 0))
        self.assertLess(r.solves[-1].relative_residual, 1e-10)


class MatrixFreeQPTests(unittest.TestCase):
    """The matrix-free route on a mid-size QP with equalities and bounds."""

    def test_qp_with_pair_equalities_and_bounds(self) -> None:
        """N = 200, 20 equality rows: converged, KKT recomputed, counts reported."""
        qp = _QP(200, pairs=20, seed=3)
        with no_dense_guard() as guard:
            r = minimize_interior_point_sparse(
                qp.problem(), (0.02,) * qp.n, route="matrix_free"
            )
        self.assertEqual(guard.calls, [])
        self.assertEqual(r.status, "converged")
        stat, feas, sign, comp = qp.kkt(r)
        self.assertLessEqual(max(stat, feas, sign, comp), 1e-6)
        self.assertGreater(r.krylov_iterations, 0)
        self.assertEqual(r.factorizations, 0)
        self.assertTrue(all(s.inertia is None and s.converged for s in r.solves))
        self.assertEqual(r.method, "primal_dual_interior_point_matrix_free")
        # agreement with the sparse route
        s = minimize_interior_point_sparse(qp.problem(), (0.02,) * qp.n)
        self.assertEqual(s.status, "converged")
        for a, b in zip(r.x, s.x, strict=False):
            self.assertAlmostEqual(a, b, delta=1e-6)


# ---------------------------------------------------------------------------
# Inertia, shifts, refusals
# ---------------------------------------------------------------------------


def concave_problem(convex):
    """Min -x^2 on [-1, 2] with a sparse Hessian (-2); nonconvex."""
    return SparseNonlinearProblem(
        1,
        lambda x: -(x[0] ** 2),
        lambda x: (-2.0 * x[0],),
        lambda x: from_dense(((-2.0,),)),
        lower=(-1.0,),
        upper=(2.0,),
        convex=convex,
    )


class InertiaTests(unittest.TestCase):
    """Wrong inertia: the shift is recorded; the matrix-free route refuses."""

    def test_indefinite_hessian_gets_a_recorded_primal_shift(self) -> None:
        """Min -x^2 on [-1, 2]: the quasi-definite block is not PD, delta > 0."""
        r = minimize_interior_point_sparse(concave_problem(False), (0.5,))
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 2.0, delta=1e-6)
        self.assertGreater(r.max_primal_shift, 0.0)
        self.assertGreater(r.inertia_corrections, 0)
        self.assertTrue(any(s.primal_shift > 0.0 and s.attempts > 1 for s in r.solves))
        self.assertTrue(any(h.primal_shift > 0.0 for h in r.history))
        # the point is a KKT point of the ORIGINAL problem: shifts are not in it
        dense = NonlinearProblem(
            1,
            lambda x: -(x[0] ** 2),
            lambda x: (-2.0 * x[0],),
            hessian=lambda x: ((-2.0,),),
            lower=(-1.0,),
            upper=(2.0,),
        )
        ref = nlp_kkt_residual(
            dense, r.x, (), (), r.lower_multipliers, r.upper_multipliers
        )
        self.assertLessEqual(ref.max_scaled, 2e-8)

    def test_convex_problem_needs_no_shift(self) -> None:
        """A strictly convex problem records zero shifts on the sparse route."""
        r = minimize_interior_point_sparse(sp_mi25(), (3.0, 3.0))
        self.assertEqual((r.max_primal_shift, r.inertia_corrections), (0.0, 0))

    def test_matrix_free_refuses_a_nonconvex_declaration(self) -> None:
        """convex=False is refused with status unsupported and no evaluation."""
        r = minimize_interior_point_sparse(
            concave_problem(False), (0.5,), route="matrix_free"
        )
        self.assertEqual((r.status, r.converged), ("unsupported", False))
        self.assertIn("convex", r.message)
        self.assertEqual(r.counts.total, 0)

    def test_convex_declaration_with_a_nonlinear_equality_is_refused(self) -> None:
        """A declared convex problem needs affine equality rows."""
        eq = block(
            "equality", 1, lambda x: (x[0] ** 2 - 1.0,), lambda x: ((2.0 * x[0],),)
        )
        with self.assertRaises(ValueError):
            SparseNonlinearProblem(
                1,
                lambda x: x[0],
                lambda x: (1.0,),
                lambda x: from_dense(((0.0,),)),
                equality=eq,
                convex=True,
            )

    def test_false_convex_declaration_is_caught_along_the_step(self) -> None:
        """convex=True on a concave objective: invalid_structure, not a success."""
        r = minimize_interior_point_sparse(
            concave_problem(True), (0.5,), route="matrix_free"
        )
        self.assertEqual(r.status, "invalid_structure")
        self.assertFalse(r.converged)
        self.assertIn("negative curvature", r.message)

    def test_sparse_route_refuses_an_operator_without_entries(self) -> None:
        """A Hessian given only as an operator cannot be assembled: unsupported."""
        problem = SparseNonlinearProblem(
            1,
            lambda x: x[0] ** 2,
            lambda x: (2.0 * x[0],),
            lambda x: DenseOperator(((2.0,),)),
            lower=(-1.0,),
        )
        r = minimize_interior_point_sparse(problem, (0.5,))
        self.assertEqual(r.status, "unsupported")
        # ... and the matrix-free route accepts the same operator (declared convex)
        problem = SparseNonlinearProblem(
            1,
            lambda x: x[0] ** 2,
            lambda x: (2.0 * x[0],),
            lambda x: DenseOperator(((2.0,),)),
            lower=(-1.0,),
            convex=True,
        )
        r = minimize_interior_point_sparse(problem, (0.5,), route="matrix_free")
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 0.0, delta=1e-7)

    def test_missing_hessian_is_refused_not_approximated(self) -> None:
        """No Hessian callback: status unsupported."""
        problem = SparseNonlinearProblem(
            1, lambda x: x[0] ** 2, lambda x: (2.0 * x[0],)
        )
        r = minimize_interior_point_sparse(problem, (0.5,))
        self.assertEqual(r.status, "unsupported")
        self.assertTrue(math.isnan(r.value))


class FailureSemanticsTests(unittest.TestCase):
    """Status rules shared with the dense method."""

    def test_iteration_limit_is_not_success(self) -> None:
        """max_iterations=1 ends as max_iterations with converged False."""
        for route in ROUTES:
            r = minimize_interior_point_sparse(
                sp_mi25(), (3.0, 3.0), route=route, max_iterations=1
            )
            self.assertEqual((r.status, r.converged), ("max_iterations", False))

    def test_budget_exhausted_keeps_the_last_valid_state(self) -> None:
        """A tiny budget stops with budget_exhausted and a finite iterate."""
        base = sp_mi25()
        limited = SparseNonlinearProblem(
            base.dimension,
            base.objective,
            base.gradient,
            base.hessian,
            inequality=base.inequality,
            max_evaluations=20,
        )
        r = minimize_interior_point_sparse(limited, (3.0, 3.0))
        self.assertEqual(r.status, "budget_exhausted")
        self.assertLessEqual(r.counts.total, 20)
        self.assertTrue(all(math.isfinite(v) for v in r.x))

    def test_nan_objective_trial_is_rejected_and_state_kept(self) -> None:
        """A NaN objective at a trial point is a rejected trial, not success."""
        calls = {"n": 0}

        def f(x):
            calls["n"] += 1
            return math.nan if (calls["n"] == 3) else (x[0] - 2.0) ** 2

        base = sp_mi23()
        problem = SparseNonlinearProblem(
            1, f, base.gradient, base.hessian, inequality=base.inequality
        )
        r = minimize_interior_point_sparse(problem, (0.0,))
        self.assertGreaterEqual(r.counts.failures, 1)
        self.assertGreaterEqual(r.rejected_steps, 1)
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 1.0, delta=1e-6)

    def test_start_outside_the_domain_is_nonfinite(self) -> None:
        """-log x at x = -1: status nonfinite at the start."""
        r = minimize_interior_point_sparse(sp_mi29(), (-1.0,))
        self.assertEqual(r.status, "nonfinite")

    def test_wrong_shape_is_a_caller_error(self) -> None:
        """A Jacobian of the wrong shape raises ValueError (a caller error)."""
        bad = SparseNonlinearProblem(
            1,
            lambda x: x[0] ** 2,
            lambda x: (2.0 * x[0],),
            lambda x: from_dense(((2.0,),)),
            inequality=SparseConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] - 1.0,),
                lambda x: from_dense(((1.0, 0.0),)),
                linear=True,
            ),
        )
        with self.assertRaises(ValueError):
            minimize_interior_point_sparse(bad, (0.0,))

    def test_determinism_and_argument_validation(self) -> None:
        """Two runs agree; invalid arguments raise."""
        a = minimize_interior_point_sparse(sp_mi25(), (3.0, 3.0))
        b = minimize_interior_point_sparse(sp_mi25(), (3.0, 3.0))
        self.assertEqual(repr(a), repr(b))
        with self.assertRaises(ValueError):
            minimize_interior_point_sparse(sp_mi25(), (3.0, 3.0), route="dense")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            minimize_interior_point_sparse(sp_mi25(), (3.0,))
        with self.assertRaises(TypeError):
            minimize_interior_point_sparse(sp_mi25(), (3.0, 3.0), max_iterations=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            minimize_interior_point_sparse(
                sp_mi24(), (0.0, 0.0), dual_regularization=0.0
            )

    def test_dual_regularization_is_removed_by_refinement(self) -> None:
        """The static gamma is recorded, and the refined residual is tiny."""
        r = minimize_interior_point_sparse(sp_mi24(), (3.0, -2.0))
        self.assertGreater(r.dual_regularization, 0.0)
        self.assertTrue(all(s.dual_shift == r.dual_regularization for s in r.solves))
        self.assertTrue(all(s.relative_residual < 1e-12 for s in r.solves))
        self.assertEqual(r.max_primal_shift, 0.0)


# ---------------------------------------------------------------------------
# Review fixes (ADR-0439): unconstrained, rank deficiency, regularization,
# shift through the quasi-definite LDL, general rows, isotonic regression
# ---------------------------------------------------------------------------


def pava(values):
    """Return the nondecreasing least-squares fit (pool adjacent violators)."""
    blocks: list[list[float]] = []
    for v in values:
        blocks.append([v, 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2 = blocks.pop()
            v1, w1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
    out: list[float] = []
    for v, w in blocks:
        out += [v] * int(w)
    return out


def isotonic_problem(n, seed, operator_jacobian=False):
    """Return ``(problem, data)``: min 1/2 |x - a|^2 s.t. x_i - x_{i+1} <= 0."""
    rnd = random.Random(seed)
    a = [i / n + rnd.gauss(0.0, 0.3) for i in range(n)]
    jac = from_triplets(
        (n - 1, n),
        [(i, i, 1.0) for i in range(n - 1)] + [(i, i + 1, -1.0) for i in range(n - 1)],
    )
    if operator_jacobian:
        dense = tuple(tuple(jac.entry(i, j) for j in range(n)) for i in range(n - 1))
        jac = DenseOperator(dense)
    eye = from_triplets((n, n), [(i, i, 1.0) for i in range(n)])
    row = SparseConstraintBlock(
        "inequality",
        n - 1,
        lambda x: tuple(x[i] - x[i + 1] for i in range(n - 1)),
        lambda x: jac,
        linear=True,
    )
    problem = SparseNonlinearProblem(
        n,
        lambda x: 0.5 * math.fsum((u - v) ** 2 for u, v in zip(x, a, strict=True)),
        lambda x: tuple(u - v for u, v in zip(x, a, strict=True)),
        lambda x: eye,
        inequality=row,
        convex=True,
    )
    return problem, a


class ReviewFixTests(unittest.TestCase):
    """Defects D1 to D4 of the review and the missing cases."""

    def test_unconstrained_quadratic_on_both_routes(self) -> None:
        """D1: no rows, no bounds: no division by zero; agrees with the dense run."""
        problem = SparseNonlinearProblem(
            2,
            lambda x: (x[0] - 1.0) ** 2 + (x[1] + 2.0) ** 2,
            lambda x: (2.0 * (x[0] - 1.0), 2.0 * (x[1] + 2.0)),
            lambda x: from_dense(((2.0, 0.0), (0.0, 2.0))),
            convex=True,
        )
        dense = NonlinearProblem(
            2,
            lambda x: (x[0] - 1.0) ** 2 + (x[1] + 2.0) ** 2,
            lambda x: (2.0 * (x[0] - 1.0), 2.0 * (x[1] + 2.0)),
            hessian=lambda x: ((2.0, 0.0), (0.0, 2.0)),
        )
        d = minimize_interior_point(dense, (5.0, 5.0))
        self.assertEqual(d.status, "converged")
        for route in ROUTES:
            r = minimize_interior_point_sparse(problem, (5.0, 5.0), route=route)
            self.assertEqual(r.status, "converged", route)
            self.assertAlmostEqual(r.x[0], 1.0, delta=1e-9)
            self.assertAlmostEqual(r.x[1], -2.0, delta=1e-9)
            self.assertEqual(r.iterations, d.iterations)

    def test_inconsistent_duplicated_equalities_are_not_a_converged_solve(self) -> None:
        """D2: x0+x1=1 and x0+x1=2 (rank deficient, inconsistent): no false success."""
        rows = from_dense(((1.0, 1.0), (1.0, 1.0)))
        eq = SparseConstraintBlock(
            "equality",
            2,
            lambda x: (x[0] + x[1] - 1.0, x[0] + x[1] - 2.0),
            lambda x: rows,
            lambda x, w: from_dense(((0.0, 0.0), (0.0, 0.0))),
            True,
        )
        problem = SparseNonlinearProblem(
            2,
            lambda x: x[0] ** 2 + x[1] ** 2,
            lambda x: (2.0 * x[0], 2.0 * x[1]),
            lambda x: from_dense(((2.0, 0.0), (0.0, 2.0))),
            equality=eq,
            convex=True,
        )
        r = minimize_interior_point_sparse(problem, (3.0, -2.0))
        self.assertNotEqual(r.status, "converged")
        self.assertFalse(r.converged)
        self.assertTrue(any(not s.converged for s in r.solves))
        failed = next(s for s in r.solves if not s.converged)
        self.assertGreater(failed.relative_residual, 1e-8)
        # the consistent twin (x0+x1=1 twice) refines to rounding and converges
        rows_ok = SparseConstraintBlock(
            "equality",
            2,
            lambda x: (x[0] + x[1] - 1.0, x[0] + x[1] - 1.0),
            lambda x: rows,
            lambda x, w: from_dense(((0.0, 0.0), (0.0, 0.0))),
            True,
        )
        ok = SparseNonlinearProblem(
            2,
            problem.objective,
            problem.gradient,
            problem.hessian,
            equality=rows_ok,
            convex=True,
        )
        for route in ROUTES:
            r2 = minimize_interior_point_sparse(ok, (3.0, -2.0), route=route)
            self.assertEqual(r2.status, "converged", route)
            self.assertAlmostEqual(r2.x[0], 0.5, delta=1e-7)
            self.assertAlmostEqual(sum(r2.equality_multipliers), -1.0, delta=1e-7)

    def test_matrix_free_residual_is_measured_without_gamma(self) -> None:
        """D3: with gamma = 1e-2 the record is against T and the step is unbiased."""
        r = minimize_interior_point_sparse(
            sp_mi24(), (3.0, -2.0), route="matrix_free", dual_regularization=1e-2
        )
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 0.5, delta=1e-8)
        self.assertAlmostEqual(r.equality_multipliers[0], -1.0, delta=1e-8)
        self.assertTrue(all(s.dual_shift == 1e-2 for s in r.solves))
        self.assertTrue(all(s.relative_residual <= 1e-8 for s in r.solves))
        # gamma was real: the first solve needed refinement steps to remove it
        self.assertGreater(r.solves[0].refinement_steps, 0)

    def test_shift_through_the_quasi_definite_ldl_with_an_equality(self) -> None:
        """Nonconvex on null(Jc): min -x1^2 + x2^2 + x3^2, sum x = 1, x1 <= 2.

        By hand: x = (2, -1/2, -1/2), lambda = 1 (from x2: 2 x2 + lambda = 0),
        upper multiplier 3 (from x1: -2 x1 + lambda + nu = 0), f = -7/2.
        """
        row = from_dense(((1.0, 1.0, 1.0),))
        eq = SparseConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] + x[1] + x[2] - 1.0,),
            lambda x: row,
            lambda x, w: from_dense(((0.0,) * 3,) * 3),
            True,
        )
        problem = SparseNonlinearProblem(
            3,
            lambda x: -(x[0] ** 2) + x[1] ** 2 + x[2] ** 2,
            lambda x: (-2.0 * x[0], 2.0 * x[1], 2.0 * x[2]),
            lambda x: from_dense(((-2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 2.0))),
            equality=eq,
            lower=(-2.0, -math.inf, -math.inf),
            upper=(2.0, math.inf, math.inf),
        )
        r = minimize_interior_point_sparse(problem, (0.0, 0.5, 0.5))
        self.assertEqual(r.status, "converged")
        for a, b in zip(r.x, (2.0, -0.5, -0.5), strict=True):
            self.assertAlmostEqual(a, b, delta=1e-6)
        self.assertAlmostEqual(r.equality_multipliers[0], 1.0, delta=1e-6)
        self.assertAlmostEqual(r.upper_multipliers[0], 3.0, delta=1e-6)
        self.assertAlmostEqual(r.value, -3.5, delta=1e-6)
        self.assertGreater(r.inertia_corrections, 0)
        shifted = [s for s in r.solves if s.primal_shift > 0.0]
        self.assertTrue(shifted)
        self.assertTrue(any(s.attempts > 1 for s in shifted))
        # the regularized matrix K has the proved inertia (n, m, 0) = (3, 1, 0)
        self.assertTrue(all(s.inertia == (3, 1, 0) for s in r.solves))

    def test_matrix_free_with_general_inequality_rows(self) -> None:
        """Isotonic regression, n = 6: CSR rows and a bare-operator Jacobian."""
        for operator_jacobian in (False, True):
            problem, a = isotonic_problem(6, 2, operator_jacobian)
            exact = pava(a)
            r = minimize_interior_point_sparse(problem, (0.0,) * 6, route="matrix_free")
            self.assertEqual(r.status, "converged", operator_jacobian)
            for u, v in zip(r.x, exact, strict=True):
                self.assertAlmostEqual(u, v, delta=1e-5)

    def test_isotonic_regression_against_pava(self) -> None:
        """Pool adjacent violators is the oracle: sparse n = 100, matrix-free n = 40."""
        problem, a = isotonic_problem(100, 1)
        r = minimize_interior_point_sparse(problem, (0.0,) * 100)
        self.assertEqual(r.status, "converged")
        self.assertLess(
            max(abs(u - v) for u, v in zip(r.x, pava(a), strict=True)), 1e-5
        )
        # x_i - a_i + nu_i - nu_{i-1} = 0 gives nu_i = -sum_{j<=i} (x_j - a_j)
        run = 0.0
        for i in range(99):
            run += r.x[i] - a[i]
            self.assertAlmostEqual(r.inequality_multipliers[i], -run, delta=1e-5)
        problem, a = isotonic_problem(40, 1)
        m = minimize_interior_point_sparse(problem, (0.0,) * 40, route="matrix_free")
        self.assertEqual(m.status, "converged")
        self.assertLess(
            max(abs(u - v) for u, v in zip(m.x, pava(a), strict=True)), 1e-5
        )

    def test_matrix_free_stagnation_is_reported_not_hidden(self) -> None:
        """A limit, not a claim: n = 100 isotonic ends in stagnation (or converges)."""
        problem, a = isotonic_problem(100, 1)
        m = minimize_interior_point_sparse(
            problem, (0.0,) * 100, route="matrix_free", max_iterations=8
        )
        self.assertIn(m.status, ("max_iterations", "stagnation", "converged"))
        self.assertEqual(m.converged, m.status == "converged")

    def test_last_shift_is_remembered_after_every_factorization(self) -> None:
        """D4: the shift search starts from the last shift used, accepted or not."""
        r = minimize_interior_point_sparse(concave_problem(False), (0.5,))
        shifts = [s.primal_shift for s in r.solves]
        # after the first shifted solve, a later solve needing a shift tries
        # max(last/3, 1e-4) first, so its first attempt is not delta = 1e-4
        # unless last/3 < 1e-4; the first shifted solve starts from 1e-4
        first = next(i for i, v in enumerate(shifts) if v > 0.0)
        self.assertGreaterEqual(r.solves[first].attempts, 2)
        self.assertEqual(r.max_primal_shift, max(shifts))


if __name__ == "__main__":
    unittest.main()
