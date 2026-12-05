"""Tests of the primal active-set solver for convex QPs (ADR-0420).

Every expected value comes from an independent route written in this file:
an enumeration of all active subsets in exact ``Fraction`` arithmetic (the KKT
conditions are checked per subset), closed forms derived in the ADR, or the
fixture oracles of ``tests/math_infra_oracles.py`` (which import nothing from
``uncertis``). Nothing is taken from the module under test; its own exact
certificate checkers are cross-checked against local ones.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction
from itertools import combinations
from unittest import mock

import math_infra_oracles as oracles

from uncertis.numerics.optimize import (
    box_constraint_rows,
    solve_convex_qp,
    verify_infeasibility_certificate,
    verify_recession_direction,
)
from uncertis.numerics.optimize.convex import inequality_qp as module

F = Fraction


# ---------------------------------------------------------------------------
# independent exact oracle: enumeration of all active subsets
# ---------------------------------------------------------------------------


def _solve_any(matrix, rhs):
    """Return one solution of a consistent rational system, or ``None``.

    Gauss-Jordan elimination with free variables set to zero.
    """
    rows = [list(r) + [b] for r, b in zip(matrix, rhs, strict=True)]
    cols = len(matrix[0])
    pivots = []
    r = 0
    for c in range(cols):
        pivot = next((i for i in range(r, len(rows)) if rows[i][c] != 0), None)
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        scale = rows[r][c]
        rows[r] = [v / scale for v in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                f = rows[i][c]
                rows[i] = [u - f * w for u, w in zip(rows[i], rows[r], strict=True)]
        pivots.append(c)
        r += 1
    if any(all(v == 0 for v in row[:-1]) and row[-1] != 0 for row in rows):
        return None
    x = [F(0)] * cols
    for i, c in enumerate(pivots):
        x[c] = rows[i][-1]
    return x


def enumerate_kkt(h, q, a_eq, b_eq, a_in, b_in):
    """Return every KKT point ``(x, lambda, nu, subset)`` found by enumeration.

    For each subset ``S`` of inequality rows treated as active (equalities
    always), solve ``[H A_S'; A_S 0][x; mu] = [-q; b_S]`` exactly; keep it if
    ``nu >= 0`` and all rows are satisfied. Complementarity holds by
    construction. A convex QP has the same objective at every KKT point.
    """
    n, me, mi = len(q), len(a_eq), len(a_in)
    found = []
    for size in range(mi + 1):
        for subset in combinations(range(mi), size):
            rows = list(a_eq) + [a_in[i] for i in subset]
            rhs = list(b_eq) + [b_in[i] for i in subset]
            k = len(rows)
            kkt = [list(h[i]) + [rows[j][i] for j in range(k)] for i in range(n)] + [
                list(rows[j]) + [F(0)] * k for j in range(k)
            ]
            sol = _solve_any(kkt, [-v for v in q] + rhs)
            if sol is None:
                continue
            x = sol[:n]
            mu = sol[n:]
            lam = mu[:me]
            nu_s = mu[me:]
            if any(v < 0 for v in nu_s):
                continue
            if any(
                sum(r[j] * x[j] for j in range(n)) > b
                for r, b in zip(a_in, b_in, strict=True)
            ):
                continue
            nu = [F(0)] * mi
            for i, v in zip(subset, nu_s, strict=True):
                nu[i] = v
            found.append((x, lam, nu, subset))
    return found


def objective(h, q, x):
    """Return ``1/2 x'Hx + q'x`` exactly."""
    n = len(q)
    return F(1, 2) * sum(
        x[i] * h[i][j] * x[j] for i in range(n) for j in range(n)
    ) + sum(q[i] * x[i] for i in range(n))


def fr(rows):
    """Return a nested list as ``Fraction``."""
    return [[F(v) for v in r] for r in rows]


def farkas_ok(a_eq, b_eq, a_in, b_in, y_eq, y_in):
    """Independent exact Farkas check (exact ``Fraction`` data)."""
    if any(v < 0 for v in y_in):
        return False
    n = len(a_eq[0]) if a_eq else len(a_in[0])
    for j in range(n):
        total = sum(y * r[j] for y, r in zip(y_eq, a_eq, strict=True))
        total += sum(y * r[j] for y, r in zip(y_in, a_in, strict=True))
        if total != 0:
            return False
    gap = sum(y * b for y, b in zip(y_eq, b_eq, strict=True))
    gap += sum(y * b for y, b in zip(y_in, b_in, strict=True))
    return gap < 0


def kkt_holds(h, q, a_eq, b_eq, a_in, b_in, x, lam, nu, tol):
    """Check all five KKT conditions with exact residuals of the float output.

    The float output is converted exactly; residuals are compared with ``tol``.
    """
    n = len(q)
    xs = [F(v) for v in x]
    ls = [F(v) for v in lam]
    ns = [F(v) for v in nu]
    for j in range(n):
        s = sum(h[j][k] * xs[k] for k in range(n)) + q[j]
        s += sum(ls[i] * a_eq[i][j] for i in range(len(a_eq)))
        s += sum(ns[i] * a_in[i][j] for i in range(len(a_in)))
        if abs(s) > tol:
            return False
    for r, b in zip(a_eq, b_eq, strict=True):
        if abs(sum(r[j] * xs[j] for j in range(n)) - b) > tol:
            return False
    for i, (r, b) in enumerate(zip(a_in, b_in, strict=True)):
        slack = sum(r[j] * xs[j] for j in range(n)) - b
        if slack > tol or ns[i] < -tol or abs(ns[i] * slack) > tol:
            return False
    return True


class OracleSelfTests(unittest.TestCase):
    """The enumeration oracle reproduces known answers (guards the oracle)."""

    def test_mi19_by_enumeration(self):
        """The oracle finds ``x = (3/2, -1/2)``, ``nu = 1/2`` for MI-19."""
        found = enumerate_kkt(
            fr([[1, 0], [0, 1]]), [F(-2), F(0)], [], [], fr([[1, 1]]), [F(1)]
        )
        self.assertEqual(len(found), 1)
        x, _, nu, subset = found[0]
        self.assertEqual((x, nu, subset), ([F(3, 2), F(-1, 2)], [F(1, 2)], (0,)))


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

I2 = [[1.0, 0.0], [0.0, 1.0]]


class Mi19Tests(unittest.TestCase):
    """MI-19: projection on a half-space, active and inactive versions."""

    def solve(self, bound):
        """Solve the fixture for a given bound."""
        return solve_convex_qp(I2, [-2.0, 0.0], None, None, [[1.0, 1.0]], [bound])

    def test_mi19_active(self):
        """MI-19: ``x = (3/2, -1/2)``, ``nu = 1/2``, value ``1/4`` (oracle)."""
        fx = oracles.mi_19()
        r = self.solve(1.0)
        self.assertEqual(r.status, "converged")
        self.assertTrue(r.converged)
        for got, want in zip(r.x, fx["x"], strict=True):
            self.assertAlmostEqual(got, float(want), places=12)
        self.assertAlmostEqual(r.inequality_multipliers[0], float(fx["multiplier"]), 12)
        # value with the constant 1/2 ||p||^2 = 2 restored: f + 2 = 1/4
        self.assertAlmostEqual(r.objective + 2.0, float(fx["value"]), places=12)
        self.assertEqual(r.active_set, (0,))
        self.assertEqual(r.active_rows, (0,))
        self.assertTrue(r.multipliers_unique and r.solution_unique)
        self.assertEqual(r.equality_multipliers, ())

    def test_mi19_inactive(self):
        """MI-19 with bound 3: ``x = (2, 0)``, ``nu = 0``, no active row."""
        fx = oracles.mi_19()
        r = self.solve(3.0)
        self.assertEqual(r.status, "converged")
        for got, want in zip(r.x, fx["inactive_x"], strict=True):
            self.assertAlmostEqual(got, float(want), places=12)
        self.assertEqual(r.inequality_multipliers, (0.0,))
        self.assertEqual(r.active_set, ())
        self.assertEqual(r.active_rows, ())
        self.assertAlmostEqual(r.objective + 2.0, float(fx["inactive_value"]), 12)

    def test_mi19_independent_kkt_and_complementarity(self):
        """The returned triple satisfies the five KKT conditions exactly."""
        r = self.solve(1.0)
        self.assertTrue(
            kkt_holds(
                fr(I2),
                fr([[-2, 0]])[0],
                [],
                [],
                fr([[1, 1]]),
                [F(1)],
                r.x,
                [],
                r.inequality_multipliers,
                F(1, 10**12),
            )
        )
        self.assertLess(r.kkt.max_scaled, 1e-12)
        self.assertLess(r.kkt.complementarity, 1e-12)
        self.assertEqual(r.kkt.dual_sign_violation, 0.0)

    def test_mi19_dual_bound(self):
        """Dual lower bound equals the optimal value (zero gap) here."""
        r = self.solve(1.0)
        self.assertAlmostEqual(r.dual_lower_bound, r.objective, places=12)
        self.assertAlmostEqual(r.dual_gap, 0.0, places=12)
        self.assertLessEqual(r.dual_lower_bound, r.objective + 1e-12)


class Mi23Tests(unittest.TestCase):
    """MI-23 posed as a QP."""

    def test_mi23_qp(self):
        """``min (x-2)^2`` with ``x <= 1``: ``x = 1``, ``nu = 2``, value 1."""
        fx = oracles.mi_23()
        # (x-2)^2 = 1/2 (2) x^2 + (-4) x + 4
        r = solve_convex_qp([[2.0]], [-4.0], None, None, [[1.0]], [1.0])
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], float(fx["x"]), places=14)
        self.assertAlmostEqual(r.inequality_multipliers[0], float(fx["multiplier"]), 14)
        self.assertAlmostEqual(r.objective + 4.0, float(fx["value"]), places=14)
        self.assertEqual(r.active_set, (0,))

    def test_mi23_wrong_sign_would_be_caught(self):
        """The multiplier is positive: ``2 (x - 2) + nu = 0`` gives ``+2``."""
        r = solve_convex_qp([[2.0]], [-4.0], None, None, [[1.0]], [1.0])
        self.assertGreater(r.inequality_multipliers[0], 0.0)
        # stationarity H x + q + nu a = 2 - 4 + 2 = 0 with the module's nu
        self.assertAlmostEqual(
            2.0 * r.x[0] - 4.0 + r.inequality_multipliers[0], 0.0, places=14
        )


class InfeasibleTests(unittest.TestCase):
    """The QP version of MI-27 and other infeasible systems."""

    def test_mi27_certificate(self):
        """``x >= 1`` and ``x <= 0``: a checked Farkas certificate is returned."""
        fx = oracles.mi_27()
        a = [[-1.0], [1.0]]
        d = [-1.0, 0.0]
        r = solve_convex_qp([[2.0]], [0.0], None, None, a, d)
        self.assertEqual(r.status, "infeasible_certified")
        self.assertFalse(r.converged)
        self.assertIsNone(r.x)
        cert = r.infeasibility_certificate
        self.assertIsNotNone(cert)
        y = cert.inequality
        # independent exact check on the returned rational vector
        self.assertTrue(farkas_ok([], [], fr(a), [F(v) for v in d], [], list(y)))
        self.assertEqual(cert.equality, ())
        # the oracle's certificate is (1, 1); every certificate here is a
        # nonnegative multiple of it, because A'y = 0 forces y1 = y2
        self.assertEqual(tuple(y), tuple(fx["certificate"]))
        self.assertEqual(
            sum(yy * F(dd) for yy, dd in zip(y, d, strict=True)),
            cert.gap,
        )
        self.assertEqual(oracles.dot(fx["certificate"], [F(v) for v in d]), F(-1))
        self.assertGreater(r.phase_one_value, 0.0)

    def test_certificate_sign_mutants_fail_both_checkers(self):
        """A flipped or off-by-one certificate is rejected by both checkers."""
        a = fr([[-1], [1]])
        d = [F(-1), F(0)]
        good = [F(1, 2), F(1, 2)]
        self.assertTrue(farkas_ok([], [], a, d, [], good))
        self.assertTrue(verify_infeasibility_certificate(None, None, a, d, [], good))
        for bad in ([F(-1, 2), F(-1, 2)], [F(1, 2), F(1, 3)], [F(0), F(0)]):
            self.assertFalse(farkas_ok([], [], a, d, [], bad))
            self.assertFalse(
                verify_infeasibility_certificate(None, None, a, d, [], bad)
            )

    def test_inconsistent_equalities_certificate(self):
        """MI-20 data inside a QP: ``x = 1`` and ``x = 2``."""
        r = solve_convex_qp([[1.0]], [0.0], [[1.0], [1.0]], [1.0, 2.0])
        self.assertEqual(r.status, "infeasible_certified")
        cert = r.infeasibility_certificate
        self.assertTrue(
            farkas_ok(fr([[1], [1]]), [F(1), F(2)], [], [], list(cert.equality), [])
        )
        self.assertEqual(cert.inequality, ())
        # MI-20: the oracle's certificate is (1, -1); the largest entry is scaled to 1
        self.assertEqual(tuple(cert.equality), (F(1), F(-1)))

    def test_infeasible_mixed_equality_and_inequality(self):
        """``x = 3`` with ``x <= 1``: the certificate uses both parts."""
        r = solve_convex_qp([[1.0]], [0.0], [[1.0]], [3.0], [[1.0]], [1.0])
        self.assertEqual(r.status, "infeasible_certified")
        cert = r.infeasibility_certificate
        self.assertTrue(
            farkas_ok(
                fr([[1]]),
                [F(3)],
                fr([[1]]),
                [F(1)],
                list(cert.equality),
                list(cert.inequality),
            )
        )

    def test_infeasible_plane_triangle(self):
        """``x1 + x2 <= 1`` with ``x1 >= 1`` and ``x2 >= 1``."""
        a = [[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
        b = [1.0, -1.0, -1.0]
        r = solve_convex_qp(I2, [0.0, 0.0], None, None, a, b)
        self.assertEqual(r.status, "infeasible_certified")
        self.assertTrue(
            farkas_ok(
                [],
                [],
                fr(a),
                [F(v) for v in b],
                [],
                list(r.infeasibility_certificate.inequality),
            )
        )

    def test_parallel_only_up_to_rounding_is_not_certified(self):
        """Rows that are antiparallel only up to one rounding unit.

        ``x1 + 0.1 x2 <= -1`` and ``-x1 - 0.1' x2 <= 0`` with ``0.1'`` the
        next float: for the data as stored the system is feasible (at
        ``|x| ~ 4.5e15``), so no exact certificate exists, and the solver may
        not claim one; with exactly antiparallel rows it does.
        """
        near = math.nextafter(0.1, 1.0)
        r = solve_convex_qp(
            I2, [0.0, 0.0], None, None, [[1.0, 0.1], [-1.0, -near]], [-1.0, 0.0]
        )
        self.assertEqual(r.status, "suspected_infeasible")
        self.assertIsNone(r.infeasibility_certificate)
        self.assertFalse(r.converged)
        # exact feasibility of the stored data far away: x2 = 2 / eps_rel
        x2 = F(2) / (F(near) - F(0.1))
        x1 = F(-1) - F(0.1) * x2 - 1
        self.assertLessEqual(x1 + F(0.1) * x2, -1)
        self.assertGreaterEqual(x1 + F(near) * x2, 0)
        exact = solve_convex_qp(
            I2, [0.0, 0.0], None, None, [[1.0, 0.1], [-1.0, -0.1]], [-1.0, 0.0]
        )
        self.assertEqual(exact.status, "infeasible_certified")
        self.assertTrue(
            farkas_ok(
                [],
                [],
                fr([[1, 0.1], [-1, -0.1]]),
                [F(-1), F(0)],
                [],
                list(exact.infeasibility_certificate.inequality),
            )
        )

    def test_scaled_rows_with_dyadic_factors_stay_certified(self):
        """Power-of-two row factors keep the certificate exact."""
        a = [[-1.0 * 1024.0], [1.0 / 1024.0]]
        r = solve_convex_qp([[2.0]], [0.0], None, None, a, [-1024.0, 0.0])
        self.assertEqual(r.status, "infeasible_certified")
        y = r.infeasibility_certificate.inequality
        self.assertTrue(farkas_ok([], [], fr(a), [F(-1024), F(0)], [], list(y)))

    def test_feasible_problem_is_not_called_infeasible(self):
        """A feasible polytope that needs phase I returns a solution."""
        a = [[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
        b = [3.0, -1.0, -1.0]  # x1, x2 >= 1, x1 + x2 <= 3
        r = solve_convex_qp(I2, [0.0, 0.0], None, None, a, b)
        self.assertEqual(r.status, "converged")
        self.assertGreaterEqual(r.phase_one_iterations, 1)
        self.assertLess(r.phase_one_value, 1e-9)
        for got, want in zip(r.x, (1.0, 1.0), strict=True):
            self.assertAlmostEqual(got, want, places=12)

    def test_empty_box(self):
        """``l > u`` as rows is infeasible with a certificate."""
        a, b = box_constraint_rows([2.0], [1.0], 1)
        r = solve_convex_qp([[1.0]], [0.0], None, None, a, b)
        self.assertEqual(r.status, "infeasible_certified")

    def test_zero_row_with_negative_rhs(self):
        """``0 <= -1`` is a certificate with ``y = e_i``."""
        r = solve_convex_qp([[1.0]], [0.0], None, None, [[0.0]], [-1.0])
        self.assertEqual(r.status, "infeasible_certified")
        self.assertEqual(r.infeasibility_certificate.inequality, (F(1),))

    def test_zero_row_with_nonnegative_rhs_is_ignored(self):
        """``0 <= 5`` never binds; its multiplier is zero."""
        r = solve_convex_qp([[2.0]], [-4.0], None, None, [[0.0], [1.0]], [5.0, 1.0])
        self.assertEqual(r.status, "converged")
        self.assertEqual(r.inequality_multipliers[0], 0.0)
        self.assertAlmostEqual(r.inequality_multipliers[1], 2.0, places=12)


class UnboundedTests(unittest.TestCase):
    """Unbounded PSD cases with a checked recession ray."""

    def test_unbounded_psd_ray(self):
        """``min -x1 + x2^2/2`` with ``x2 >= 0``: ray ``(1, 0)``."""
        h = [[0.0, 0.0], [0.0, 1.0]]
        r = solve_convex_qp(h, [-1.0, 0.0], None, None, [[0.0, -1.0]], [0.0])
        self.assertEqual(r.status, "unbounded_certified")
        ray = r.recession_certificate
        self.assertIsNotNone(ray)
        d = ray.direction
        # independent exact checks of the returned rational direction
        self.assertEqual(
            [sum(F(h[i][j]) * d[j] for j in range(2)) for i in range(2)], [0, 0]
        )
        self.assertLessEqual(-d[1], 0)  # A_in d = -d2 <= 0
        self.assertEqual(
            sum(q * v for q, v in zip((F(-1), F(0)), d, strict=True)), ray.slope
        )
        self.assertLess(ray.slope, 0)
        self.assertEqual((d[0] > 0, d[1]), (True, 0))
        self.assertEqual(ray.curvature_residual, 0)
        self.assertEqual(r.x, (0.0, 0.0))  # an exactly feasible base point
        self.assertEqual(ray.base_point, (F(0), F(0)))
        self.assertTrue(
            verify_recession_direction(h, [-1.0, 0.0], None, [[0.0, -1.0]], d)
        )

    def test_unbounded_lp_free_variable(self):
        """``min -x`` with no constraints (``H = 0``)."""
        r = solve_convex_qp([[0.0]], [-1.0])
        self.assertEqual(r.status, "unbounded_certified")
        self.assertEqual(r.recession_certificate.direction, (F(1),))

    def test_ray_blocked_gives_a_bounded_solution(self):
        """The same objective with ``x1 <= 4`` has the solution ``x1 = 4``."""
        h = [[0.0, 0.0], [0.0, 1.0]]
        r = solve_convex_qp(h, [-1.0, 0.0], None, None, [[1.0, 0.0]], [4.0])
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 4.0, places=12)
        self.assertAlmostEqual(r.x[1], 0.0, places=12)
        self.assertAlmostEqual(r.inequality_multipliers[0], 1.0, places=12)

    def test_ray_checker_rejects_wrong_directions(self):
        """Wrong sign, curvature or constraint violation are rejected."""
        h = [[0.0, 0.0], [0.0, 1.0]]
        q = [-1.0, 0.0]
        a = [[0.0, -1.0]]
        self.assertTrue(verify_recession_direction(h, q, None, a, [F(1), F(0)]))
        self.assertFalse(verify_recession_direction(h, q, None, a, [F(-1), F(0)]))
        self.assertFalse(verify_recession_direction(h, q, None, a, [F(1), F(1)]))
        self.assertFalse(verify_recession_direction(h, q, None, a, [F(1), F(-1)]))
        self.assertFalse(
            verify_recession_direction(h, q, [[1.0, 0.0]], a, [F(1), F(0)])
        )

    def test_unbounded_needs_a_feasible_start_first(self):
        """An infeasible problem is not reported as unbounded."""
        h = [[0.0]]
        r = solve_convex_qp(h, [-1.0], None, None, [[1.0], [-1.0]], [0.0, -1.0])
        self.assertEqual(r.status, "infeasible_certified")


class DegenerateTests(unittest.TestCase):
    """More active rows than unknowns; cycling guard."""

    A_CONE = [[1.0, -1.0], [0.0, -1.0], [-1.0, 0.0]]  # 0 <= x1 <= x2

    def test_degenerate_vertex_multiplier_family(self):
        """Three rows active at the origin in two unknowns."""
        r = solve_convex_qp(I2, [1.0, 3.0], None, None, self.A_CONE, [0.0] * 3)
        self.assertEqual(r.status, "converged")
        self.assertEqual(r.x, (0.0, 0.0))
        self.assertEqual(r.active_rows, (0, 1, 2))
        self.assertTrue(r.degenerate)
        self.assertFalse(r.multipliers_unique)
        # stationarity (1, 3) + nu0 (1,-1) + nu1 (0,-1) + nu2 (-1,0) = 0 gives
        # nu2 = 1 + nu0 and nu1 = 3 - nu0 (family, nu0 in [0, 3]); the exact
        # enumeration finds the whole family of vertex solutions
        nu = r.inequality_multipliers
        self.assertTrue(
            kkt_holds(
                fr(I2),
                [F(1), F(3)],
                [],
                [],
                fr(self.A_CONE),
                [F(0)] * 3,
                r.x,
                [],
                nu,
                F(1, 10**12),
            )
        )
        self.assertAlmostEqual(nu[2], 1.0 + nu[0], places=12)
        self.assertAlmostEqual(nu[1], 3.0 - nu[0], places=12)
        found = enumerate_kkt(fr(I2), [F(1), F(3)], [], [], fr(self.A_CONE), [F(0)] * 3)
        self.assertTrue(all(x == [0, 0] for x, _, _, _ in found))
        self.assertEqual(len(found), 2)  # subsets {1,2} (nu0 = 0), {0,2} (nu1 = 0)
        self.assertGreaterEqual(r.degenerate_steps, 1)

    def test_degenerate_start_with_other_working_set(self):
        """Row order changes the first working set; the answer does not."""
        for perm in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            a = [self.A_CONE[i] for i in perm]
            r = solve_convex_qp(I2, [1.0, 3.0], None, None, a, [0.0] * 3)
            self.assertEqual(r.status, "converged", perm)
            self.assertEqual(r.x, (0.0, 0.0), perm)
            self.assertTrue(
                kkt_holds(
                    fr(I2),
                    [F(1), F(3)],
                    [],
                    [],
                    fr(a),
                    [F(0)] * 3,
                    r.x,
                    [],
                    r.inequality_multipliers,
                    F(1, 10**12),
                ),
                perm,
            )

    # Beale's example of a linear program on which the simplex method with the
    # largest-coefficient rule and lowest-index ties cycles, written for the
    # four variables x4..x7 with the slacks x1..x3 eliminated:
    #   min -3/4 y1 + 20 y2 - 1/2 y3 + 6 y4
    #   1/4 y1 - 8 y2 - y3 + 9 y4 <= 0,  1/2 y1 - 12 y2 - 1/2 y3 + 3 y4 <= 0,
    #   y3 <= 1,  y >= 0.   Optimal value -5/4 (checked by enumeration below).
    BEALE_A = [
        [0.25, -8.0, -1.0, 9.0],
        [0.5, -12.0, -0.5, 3.0],
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, -1.0],
    ]
    BEALE_B = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    BEALE_Q = [-0.75, 20.0, -0.5, 6.0]
    ZERO4 = [[0.0] * 4 for _ in range(4)]

    def test_beale_lp_all_rules(self):
        """Beale's LP from the degenerate origin: optimum -5/4 in every mode."""
        h = fr(self.ZERO4)
        a = [[F(v) for v in row] for row in self.BEALE_A]
        a_exact = [
            [F(1, 4), F(-8), F(-1), F(9)],
            [F(1, 2), F(-12), F(-1, 2), F(3)],
            [F(0), F(0), F(1), F(0)],
            [F(-1), F(0), F(0), F(0)],
            [F(0), F(-1), F(0), F(0)],
            [F(0), F(0), F(-1), F(0)],
            [F(0), F(0), F(0), F(-1)],
        ]
        self.assertEqual(a, a_exact)  # the float data are exact here
        q_exact = [F(-3, 4), F(20), F(-1, 2), F(6)]
        found = enumerate_kkt(h, q_exact, [], [], a_exact, [F(v) for v in self.BEALE_B])
        best = min(objective(h, q_exact, x) for x, *_ in found)
        self.assertEqual(best, F(-5, 4))
        for mode in ("bland", "bland_always", "none"):
            r = solve_convex_qp(
                self.ZERO4,
                self.BEALE_Q,
                None,
                None,
                self.BEALE_A,
                self.BEALE_B,
                anti_cycling=mode,
            )
            self.assertEqual(r.status, "converged", mode)
            self.assertAlmostEqual(r.objective, -1.25, places=10, msg=mode)
            self.assertGreaterEqual(r.degenerate_steps, 1, mode)
            self.assertTrue(
                kkt_holds(
                    h,
                    q_exact,
                    [],
                    [],
                    a_exact,
                    [F(v) for v in self.BEALE_B],
                    r.x,
                    [],
                    r.inequality_multipliers,
                    F(1, 10**8),
                ),
                mode,
            )
        always = solve_convex_qp(
            self.ZERO4,
            self.BEALE_Q,
            None,
            None,
            self.BEALE_A,
            self.BEALE_B,
            anti_cycling="bland_always",
        )
        self.assertEqual(always.bland_steps, always.subproblem_solves)

    def test_beale_permuted_rows(self):
        """Every row order of the Beale rows reaches the same optimum."""
        rng = random.Random(7)
        order = list(range(7))
        for _ in range(12):
            rng.shuffle(order)
            a = [self.BEALE_A[i] for i in order]
            b = [self.BEALE_B[i] for i in order]
            r = solve_convex_qp(self.ZERO4, self.BEALE_Q, None, None, a, b)
            self.assertEqual(r.status, "converged", order)
            self.assertAlmostEqual(r.objective, -1.25, places=9)

    def test_cycle_detector_with_a_simulated_cycle(self):
        """A subproblem that returns the same two faces forever is reported.

        The patched subproblem makes the working set alternate between ``{0}``
        and ``{}`` without progress: at ``W = {0}`` it reports a stationary
        point with a negative multiplier, at ``W = {}`` a step into the row.
        """

        def face(h, g, rows, cfg, gscale):
            if len(rows) == 1:
                return module._Face("step", (0.0,), (-1.0,))
            return module._Face("step", (1.0,), ())

        for mode, bland_expected in (("none", False), ("bland", True)):
            with mock.patch.object(module, "_face_step", face):
                r = solve_convex_qp(
                    [[1.0]],
                    [0.0],
                    None,
                    None,
                    [[1.0]],
                    [0.0],
                    x0=[0.0],
                    anti_cycling=mode,
                )
            self.assertEqual(r.status, "stagnation", mode)
            self.assertEqual(r.stop_reason, "cycling", mode)
            self.assertFalse(r.converged)
            self.assertEqual(r.bland_steps > 0, bland_expected, mode)
            self.assertIn(("release", 0), r.events)


class ScalingTests(unittest.TestCase):
    """Row scaling 1e+-6 and the multiplier map-back."""

    def test_row_scaling_maps_multipliers_back(self):
        """Scaling a row by ``s`` divides its multiplier by ``s`` (MI-19)."""
        for s in (1e6, 1e-6, 1e3, 1e-3):
            r = solve_convex_qp(I2, [-2.0, 0.0], None, None, [[s, s]], [s * 1.0])
            self.assertEqual(r.status, "converged", s)
            self.assertAlmostEqual(r.x[0], 1.5, places=9)
            self.assertAlmostEqual(r.x[1], -0.5, places=9)
            self.assertAlmostEqual(r.inequality_multipliers[0] * s, 0.5, places=9)
            # unscaled residual: stationarity uses the unscaled row s * (1, 1)
            self.assertLess(r.kkt.scaled_stationarity, 1e-9)
            self.assertLess(r.scaled_kkt.max_scaled, 1e-9)

    def test_mixed_row_scales_two_bounds(self):
        """Two rows at scales ``1e6`` and ``1e-6`` of box bounds."""
        # min 1/2||x - (3, 3)||^2, x1 <= 1 (row scaled 1e6), x2 <= 2 (row 1e-6)
        a = [[1e6, 0.0], [0.0, 1e-6]]
        b = [1e6 * 1.0, 1e-6 * 2.0]
        r = solve_convex_qp(I2, [-3.0, -3.0], None, None, a, b)
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 1.0, places=9)
        self.assertAlmostEqual(r.x[1], 2.0, places=9)
        self.assertAlmostEqual(r.inequality_multipliers[0] * 1e6, 2.0, places=9)
        self.assertAlmostEqual(r.inequality_multipliers[1] * 1e-6, 1.0, places=9)
        self.assertEqual(r.equality_scale, ())
        self.assertEqual(r.inequality_scale, (1e6, 1e-6))
        self.assertTrue(
            kkt_holds(
                fr(I2),
                [F(-3), F(-3)],
                [],
                [],
                fr(a),
                [F(v) for v in b],
                r.x,
                [],
                r.inequality_multipliers,
                F(1, 10**8),
            ),
        )

    def test_scaled_equality_row(self):
        """An equality row scaled by 1e6: the multiplier follows ``lambda / s``."""
        base = solve_convex_qp(
            [[2.0, 0.0], [0.0, 4.0]], [0.0, 0.0], [[1.0, 1.0]], [3.0]
        )
        self.assertAlmostEqual(base.equality_multipliers[0], -4.0, places=12)
        r = solve_convex_qp([[2.0, 0.0], [0.0, 4.0]], [0.0, 0.0], [[1e6, 1e6]], [3e6])
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.equality_multipliers[0] * 1e6, -4.0, places=9)
        self.assertAlmostEqual(r.x[0], 2.0, places=9)
        self.assertAlmostEqual(r.x[1], 1.0, places=9)

    def test_no_row_scaling_option(self):
        """Without scaling the same problem still solves; scales are ``None``."""
        r = solve_convex_qp(
            I2, [-2.0, 0.0], None, None, [[1.0, 1.0]], [1.0], row_scaling=False
        )
        self.assertEqual(r.status, "converged")
        self.assertIsNone(r.inequality_scale)
        self.assertAlmostEqual(r.inequality_multipliers[0], 0.5, places=12)


class NonuniqueTests(unittest.TestCase):
    """Positive semidefinite, not positive definite, Hessians."""

    def test_nonunique_solution_is_reported(self):
        """``min x1^2/2 - x1`` with ``-1 <= x2 <= 1``: a segment of solutions."""
        h = [[1.0, 0.0], [0.0, 0.0]]
        a, b = box_constraint_rows([None, -1.0], [None, 1.0], 2)
        r = solve_convex_qp(h, [-1.0, 0.0], None, None, a, b)
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 1.0, places=12)
        self.assertIs(r.solution_unique, False)
        self.assertAlmostEqual(r.objective, -0.5, places=12)
        self.assertLessEqual(abs(r.x[1]), 1.0 + 1e-12)

    def test_unique_solution_flag_on_pd(self):
        """Positive definite Hessian: unique."""
        r = solve_convex_qp(I2, [-2.0, 0.0], None, None, [[1.0, 1.0]], [1.0])
        self.assertIs(r.solution_unique, True)

    def test_psd_lp_vertex(self):
        """``min x1 + x2`` on the unit simplex corner ``x >= 0``, ``x1 + x2 >= 1``."""
        a = [[-1.0, 0.0], [0.0, -1.0], [-1.0, -1.0]]
        b = [0.0, 0.0, -1.0]
        r = solve_convex_qp([[0.0, 0.0], [0.0, 0.0]], [1.0, 1.0], None, None, a, b)
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.objective, 1.0, places=12)
        self.assertIs(r.solution_unique, False)  # a whole edge is optimal

    def test_dual_bound_not_given_when_not_converged(self):
        """No dual bound without convergence."""
        r = solve_convex_qp([[1.0]], [0.0], None, None, [[1.0], [-1.0]], [0.0, -1.0])
        self.assertTrue(math.isnan(r.dual_lower_bound))


class EqualityMixTests(unittest.TestCase):
    """Equality rows together with inequality rows."""

    def test_equality_and_active_inequality(self):
        """``min x1^2 + x2^2`` with ``x1 + x2 = 1``, ``x1 <= 0.2``."""
        r = solve_convex_qp(
            [[2.0, 0.0], [0.0, 2.0]],
            [0.0, 0.0],
            [[1.0, 1.0]],
            [1.0],
            [[1.0, 0.0]],
            [0.2],
        )
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 0.2, places=12)
        self.assertAlmostEqual(r.x[1], 0.8, places=12)
        # stationarity: 2 x1 + lam + nu = 0, 2 x2 + lam = 0
        self.assertAlmostEqual(r.equality_multipliers[0], -1.6, places=12)
        self.assertAlmostEqual(r.inequality_multipliers[0], 1.2, places=12)

    def test_mi24_with_inactive_inequality(self):
        """MI-24 data with a slack bound: ``x = (1/2, 1/2)``, ``lambda = -1``."""
        fx = oracles.mi_24()
        r = solve_convex_qp(
            [[2.0, 0.0], [0.0, 2.0]],
            [0.0, 0.0],
            [[1.0, 1.0]],
            [1.0],
            [[1.0, 0.0]],
            [5.0],
        )
        self.assertEqual(r.status, "converged")
        for got, want in zip(r.x, fx["x"], strict=True):
            self.assertAlmostEqual(got, float(want), places=12)
        self.assertAlmostEqual(r.equality_multipliers[0], float(fx["multiplier"]), 12)
        self.assertEqual(r.inequality_multipliers, (0.0,))

    def test_redundant_equalities_dropped_with_zero_multiplier(self):
        """``x1 + x2 = 1`` twice (rows scaled 1 and 2): one row is dropped."""
        r = solve_convex_qp(
            I2, [0.0, 0.0], [[1.0, 1.0], [2.0, 2.0]], [1.0, 2.0], [[1.0, 0.0]], [5.0]
        )
        self.assertEqual(r.status, "converged")
        self.assertEqual(len(r.dropped_equality_rows), 1)
        self.assertFalse(r.multipliers_unique)
        lam = r.equality_multipliers
        # stationarity x + (lam0 + 2 lam1)(1, 1) = 0 with x = (1/2, 1/2)
        self.assertAlmostEqual(lam[0] + 2.0 * lam[1], -0.5, places=12)

    def test_start_point_is_used_when_feasible(self):
        """A feasible ``x0`` skips phase I."""
        r = solve_convex_qp(
            I2, [-2.0, 0.0], None, None, [[1.0, 1.0]], [1.0], x0=[0.0, 0.0]
        )
        self.assertEqual(r.phase_one_iterations, 0)
        self.assertTrue(math.isnan(r.phase_one_value))
        self.assertEqual(r.status, "converged")

    def test_infeasible_start_runs_phase_one(self):
        """An infeasible ``x0`` is repaired by phase I."""
        r = solve_convex_qp(
            I2, [-2.0, 0.0], None, None, [[1.0, 1.0]], [1.0], x0=[5.0, 5.0]
        )
        self.assertEqual(r.status, "converged")
        self.assertGreaterEqual(r.phase_one_iterations, 1)
        self.assertAlmostEqual(r.x[0], 1.5, places=12)


class BoxRowsTests(unittest.TestCase):
    """The bound helper and a box QP."""

    def test_rows(self):
        """Lower bounds first, then upper, none for ``None`` and infinities."""
        a, b = box_constraint_rows([0.0, None], [None, math.inf], 2)
        self.assertEqual((a, b), (((-1.0, 0.0),), (-0.0,)))
        a, b = box_constraint_rows([1.0, -2.0], [3.0, 4.0], 2)
        self.assertEqual(a, ((-1.0, 0.0), (0.0, -1.0), (1.0, 0.0), (0.0, 1.0)))
        self.assertEqual(b, (-1.0, 2.0, 3.0, 4.0))
        self.assertEqual(box_constraint_rows(None, None, 3), ((), ()))
        with self.assertRaises(ValueError):
            box_constraint_rows([0.0], None, 2)
        with self.assertRaises(ValueError):
            box_constraint_rows([math.nan], None, 1)

    def test_box_qp_against_enumeration(self):
        """``min 1/2||x - c||^2`` on a box equals the clipped point."""
        a, b = box_constraint_rows([0.0, 0.0], [1.0, 1.0], 2)
        r = solve_convex_qp(I2, [-3.0, -0.5], None, None, a, b)
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 1.0, places=12)
        self.assertAlmostEqual(r.x[1], 0.5, places=12)
        found = enumerate_kkt(
            fr(I2), [F(-3), F(-1, 2)], [], [], fr(a), [F(v) for v in b]
        )
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0][0], [F(1), F(1, 2)])
        self.assertAlmostEqual(r.inequality_multipliers[2], float(found[0][2][2]), 12)


class RandomAgainstEnumerationTests(unittest.TestCase):
    """Seeded random small problems against exact enumeration."""

    def make(self, rng, psd):
        """Return a random small problem (integer data)."""
        n = rng.choice((2, 3))
        m = rng.randint(1, 5)
        b_mat = [
            [rng.randint(-2, 2) for _ in range(n)]
            for _ in range(n if not psd else n - 1)
        ]
        h = [
            [
                sum(b_mat[k][i] * b_mat[k][j] for k in range(len(b_mat)))
                + (0 if psd else (1 if i == j else 0))
                for j in range(n)
            ]
            for i in range(n)
        ]
        if psd:
            z = [rng.randint(-2, 2) for _ in range(n)]
            q = [-sum(h[i][j] * z[j] for j in range(n)) for i in range(n)]
        else:
            q = [rng.randint(-4, 4) for _ in range(n)]
        a_in = [[rng.randint(-3, 3) for _ in range(n)] for _ in range(m)]
        a_in = [r if any(r) else [1] + [0] * (n - 1) for r in a_in]
        b_in = [rng.randint(-2, 4) for _ in range(m)]
        a_eq = []
        b_eq = []
        if rng.random() < 0.3:
            a_eq = [[rng.randint(-2, 2) for _ in range(n)]]
            if not any(a_eq[0]):
                a_eq = [[1] + [0] * (n - 1)]
            b_eq = [rng.randint(-1, 2)]
        return h, q, a_eq, b_eq, a_in, b_in

    def run_family(self, seed, count, psd):
        """Compare ``count`` seeded problems with the exact enumeration."""
        rng = random.Random(seed)
        stats = {"feasible": 0, "infeasible": 0, "unbounded": 0}
        for _ in range(count):
            h, q, a_eq, b_eq, a_in, b_in = self.make(rng, psd)
            hf, qf = fr(h), [F(v) for v in q]
            ae, ai = fr(a_eq), fr(a_in)
            be, bi = [F(v) for v in b_eq], [F(v) for v in b_in]
            found = enumerate_kkt(hf, qf, ae, be, ai, bi)
            r = solve_convex_qp(h, q, a_eq or None, b_eq or None, a_in, b_in)
            label = (h, q, a_eq, b_eq, a_in, b_in)
            if found:
                stats["feasible"] += 1
                best = objective(hf, qf, found[0][0])
                self.assertTrue(
                    all(objective(hf, qf, f[0]) == best for f in found), label
                )
                self.assertEqual(r.status, "converged", label)
                self.assertAlmostEqual(
                    r.objective, float(best), places=8, msg=str(label)
                )
                self.assertTrue(
                    kkt_holds(
                        hf,
                        qf,
                        ae,
                        be,
                        ai,
                        bi,
                        r.x,
                        r.equality_multipliers,
                        r.inequality_multipliers,
                        F(1, 10**7),
                    ),
                    label,
                )
                if not psd:
                    for got, want in zip(r.x, found[0][0], strict=True):
                        self.assertAlmostEqual(
                            got, float(want), places=8, msg=str(label)
                        )
            else:
                # no KKT point: infeasible (PD or PSD with q in range(H) is
                # bounded below on a nonempty set)
                self.assertEqual(r.status, "infeasible_certified", label)
                stats["infeasible"] += 1
                cert = r.infeasibility_certificate
                self.assertTrue(
                    farkas_ok(
                        ae, be, ai, bi, list(cert.equality), list(cert.inequality)
                    ),
                    label,
                )
        return stats

    def test_positive_definite(self):
        """120 seeded PD problems agree with enumeration (x, nu, status)."""
        stats = self.run_family(20261204, 120, psd=False)
        self.assertGreater(stats["feasible"], 20)
        self.assertGreater(stats["infeasible"], 5)

    def test_positive_semidefinite(self):
        """120 seeded PSD problems with ``q`` in the range agree in value."""
        stats = self.run_family(20261205, 120, psd=True)
        self.assertGreater(stats["feasible"], 20)


class ResultAndValidationTests(unittest.TestCase):
    """Result bookkeeping and argument checks."""

    def test_status_vocabulary_and_flags(self):
        """Converged results carry the documented fields."""
        r = solve_convex_qp(I2, [-2.0, 0.0], None, None, [[1.0, 1.0]], [1.0])
        self.assertEqual(
            (r.status, r.converged, r.stop_reason), ("converged", True, "kkt_residual")
        )
        self.assertGreaterEqual(r.iterations, 1)
        self.assertEqual(r.additions, 1)
        self.assertIn(("add", 0), r.events)
        self.assertEqual(r.dropped_equality_rows, ())
        self.assertGreater(r.subproblem_solves, 0)
        self.assertEqual(r.kkt.dual_scale, abs(r.inequality_multipliers[0]))

    def test_max_iterations_is_not_success(self):
        """An iteration limit is reported as such, never as converged."""
        a, b = box_constraint_rows([0.0, 0.0], [1.0, 1.0], 2)
        r = solve_convex_qp(I2, [-3.0, -0.5], None, None, a, b, max_iterations=1)
        self.assertEqual(r.status, "max_iterations")
        self.assertFalse(r.converged)
        self.assertIsNone(r.x)

    def test_nonconvex_hessian_is_refused(self):
        """An indefinite ``H`` is ``unsupported``."""
        r = solve_convex_qp(
            [[-1.0, 0.0], [0.0, 2.0]], [0.0, 0.0], None, None, [[1.0, 0.0]], [1.0]
        )
        self.assertEqual(r.status, "unsupported")
        self.assertFalse(r.converged)

    def test_validation(self):
        """Shape and option errors raise."""
        with self.assertRaises(ValueError):
            solve_convex_qp([[1.0, 0.0], [0.5, 1.0]], [0.0, 0.0])
        with self.assertRaises(ValueError):
            solve_convex_qp(I2, [0.0])
        with self.assertRaises(ValueError):
            solve_convex_qp(I2, [0.0, 0.0], None, None, [[1.0, 1.0]])
        with self.assertRaises(ValueError):
            solve_convex_qp(I2, [0.0, 0.0], [[1.0, 1.0]], None)
        with self.assertRaises(ValueError):
            solve_convex_qp(I2, [0.0, 0.0], None, None, [[1.0]], [1.0])
        with self.assertRaises(ValueError):
            solve_convex_qp(I2, [0.0, 0.0], anti_cycling="x")
        with self.assertRaises(TypeError):
            solve_convex_qp(I2, [0.0, 0.0], tolerance=True)
        with self.assertRaises(ValueError):
            solve_convex_qp(I2, [0.0, 0.0], max_iterations=0)

    def test_unconstrained_is_a_linear_solve(self):
        """No constraints: ``x = -H^-1 q``."""
        r = solve_convex_qp([[2.0, 0.0], [0.0, 4.0]], [-2.0, -4.0])
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 1.0, places=14)
        self.assertAlmostEqual(r.x[1], 1.0, places=14)
        self.assertEqual(r.inequality_multipliers, ())


class ReviewFixTests(unittest.TestCase):
    """Behaviour fixed after an independent review (each test failed before)."""

    BEALE_A = DegenerateTests.BEALE_A
    BEALE_B = DegenerateTests.BEALE_B
    BEALE_Q = DegenerateTests.BEALE_Q
    ZERO4 = DegenerateTests.ZERO4

    def exactly_feasible(self, r, a_eq, b_eq, a_in, b_in):
        """Check the returned base point against the stored data in ``Fraction``."""
        base = r.recession_certificate.base_point
        for row, rhs in zip(a_eq or [], b_eq or [], strict=True):
            self.assertEqual(
                sum(F(c) * v for c, v in zip(row, base, strict=True)), F(rhs)
            )
        for row, rhs in zip(a_in or [], b_in or [], strict=True):
            self.assertLessEqual(
                sum(F(c) * v for c, v in zip(row, base, strict=True)), F(rhs)
            )

    # D1 -------------------------------------------------------------------
    def test_unbounded_carries_an_exactly_feasible_point(self):
        """The ray comes with a base point that satisfies every row exactly."""
        h = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        a_eq, b_eq = [[0.0, 0.3, 0.1]], [0.7]
        a_in, b_in = [[0.0, -1.0, 0.0], [-0.2, 0.1, 0.1]], [0.0, 3.3]
        r = solve_convex_qp(h, [-1.0, 0.0, 0.0], a_eq, b_eq, a_in, b_in)
        self.assertEqual(r.status, "unbounded_certified")
        self.exactly_feasible(r, a_eq, b_eq, a_in, b_in)
        self.assertEqual(
            r.x, tuple(float(v) for v in r.recession_certificate.base_point)
        )

    def test_unbounded_random_family(self):
        """Random unbounded problems are all certified with a feasible point."""
        rng = random.Random(11)
        for _ in range(60):
            h = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
            q = [rng.uniform(-3, 3), -rng.uniform(0.1, 3), rng.uniform(-3, 3)]
            a_in = [[0.0, -1.0, 0.0], [rng.uniform(-1, 1), 0.0, 1.0]]
            b_in = [rng.uniform(-1, 1), rng.uniform(1, 4)]
            r = solve_convex_qp(h, q, None, None, a_in, b_in)
            self.assertEqual(r.status, "unbounded_certified", (q, b_in))
            self.exactly_feasible(r, None, None, a_in, b_in)

    def test_start_point_is_checked_exactly_not_by_tolerance(self):
        """``b = 1e6`` with a violation of 2.5e-4 is not an accepted start."""
        r = solve_convex_qp(
            [[0.0, 0.0], [0.0, 0.0]],
            [0.0, 0.0],
            None,
            None,
            [[1.0, 0.0]],
            [1e6],
            x0=[1e6 + 2.5e-4, 0.0],
        )
        self.assertEqual(r.status, "converged")
        self.assertLessEqual(r.x[0], 1e6)

    def test_tiny_gap_infeasibility_is_certified(self):
        """``x <= 0`` and ``-x <= -1e-10`` is infeasible, with an exact vector."""
        a, b = [[1.0, 0.0], [-1.0, 0.0]], [0.0, -1e-10]
        r = solve_convex_qp(I2, [0.0, 0.0], None, None, a, b)
        self.assertEqual(r.status, "infeasible_certified")
        y = r.infeasibility_certificate
        self.assertTrue(
            verify_infeasibility_certificate(None, None, a, b, [], y.inequality)
        )

    # D2 --------------------------------------------------------------------
    def test_equality_start_with_exact_zero_solution(self):
        """``x0 = (1, 1)`` on ``x1 + x2 = 0`` projects to zero and converges."""
        r = solve_convex_qp(
            I2, [0.0, 0.0], [[1.0, 1.0]], [0.0], None, None, x0=[1.0, 1.0]
        )
        self.assertEqual(r.status, "converged")
        self.assertLess(max(abs(v) for v in r.x), 1e-12)

    # D3 --------------------------------------------------------------------
    def test_mi19_scaled_by_small_factors(self):
        """MI-19 scaled by 1e-9 and 1e-12 keeps the active solution."""
        fx = oracles.mi_19()
        for scale in (1e-9, 1e-12):
            r = solve_convex_qp(
                I2, [-2.0 * scale, 0.0], None, None, [[1.0, 1.0]], [scale]
            )
            self.assertEqual(r.status, "converged", scale)
            for got, want in zip(r.x, fx["x"], strict=True):
                self.assertAlmostEqual(got / scale, float(want), places=6)
            self.assertEqual(r.active_set, (0,), scale)

    def test_tiny_hessian_has_a_large_unconstrained_minimizer(self):
        """``H = 1e-11 I``, ``q = -(1, 1)``: ``x = 1e11``; the box is inactive."""
        a = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
        r = solve_convex_qp(
            [[1e-11, 0.0], [0.0, 1e-11]], [-1.0, -1.0], None, None, a, [1e12] * 4
        )
        self.assertEqual(r.status, "converged")
        for v in r.x:
            self.assertAlmostEqual(v / 1e11, 1.0, places=6)
        self.assertEqual(r.active_set, ())

    def test_tiny_curvature_direction_with_a_far_bound(self):
        """``diag(1e-11, 1)`` with ``x1 <= 1e12`` binds at the bound only if hit."""
        r = solve_convex_qp(
            [[1e-11, 0.0], [0.0, 1.0]],
            [-1.0, 0.0],
            None,
            None,
            [[1.0, 0.0]],
            [1e12],
        )
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0] / 1e11, 1.0, places=6)
        self.assertEqual(r.active_set, ())

    # D4 --------------------------------------------------------------------
    def test_uniqueness_uses_the_relative_curvature_test(self):
        """``H = diag(1, 1e-6)`` is positive definite: the solution is unique."""
        r = solve_convex_qp(
            [[1.0, 0.0], [0.0, 1e-6]], [-1.0, -1.0], None, None, None, None
        )
        self.assertEqual(r.status, "converged")
        self.assertIs(r.solution_unique, True)
        self.assertAlmostEqual(r.x[1], 1e6, places=3)

    def test_nearly_parallel_rows_are_independent(self):
        """Rows at an angle of 1e-5 are independent, so the multipliers are unique."""
        a = [[1.0, 0.0], [1.0, 1e-5]]
        r = solve_convex_qp(I2, [-2.5, -1e-5], None, None, a, [0.5, 0.5])
        self.assertEqual(r.status, "converged")
        self.assertEqual(len(r.active_set), 2)
        self.assertIs(r.multipliers_unique, True)
        self.assertIs(r.solution_unique, True)

    # D6 --------------------------------------------------------------------
    def test_phase_one_cycling_is_stagnation(self):
        """A phase-one run that stagnates is reported as ``stagnation``."""
        stuck = module._Outcome("stagnation", "cycling", (0.0, 0.0, 1.0), (), (), ())
        with mock.patch.object(module, "_phase_one", return_value=(stuck, ((), ()))):
            r = solve_convex_qp(
                I2, [0.0, 0.0], None, None, [[1.0, 0.0]], [-1.0], x0=[0.0, 0.0]
            )
        self.assertEqual(r.status, "stagnation")
        self.assertEqual(r.stop_reason, "phase_one_cycling")

    # D7 --------------------------------------------------------------------
    def test_max_iterations_validation(self):
        """Booleans and non-integers are refused; zero is a value error."""
        for bad in (True, 2.5, "3"):
            with self.assertRaises(TypeError, msg=repr(bad)):
                solve_convex_qp(I2, [0.0, 0.0], max_iterations=bad)
        with self.assertRaises(ValueError):
            solve_convex_qp(I2, [0.0, 0.0], max_iterations=0)

    # D8 --------------------------------------------------------------------
    def test_certificate_verifier_checks_row_widths(self):
        """A ragged or mismatching row is a value error, not a wrong answer."""
        with self.assertRaises(ValueError):
            verify_infeasibility_certificate(
                [[1.0, 0.0]], [1.0], [[1.0]], [0.0], [1.0], [0.0]
            )
        with self.assertRaises(ValueError):
            verify_infeasibility_certificate(
                None, None, [[1.0, 0.0], [1.0]], [0.0, 0.0], [], [1.0, 1.0]
            )

    # D9 --------------------------------------------------------------------
    def test_farkas_flip_negates_the_whole_vector(self):
        """A vector with the wrong sign is flipped as a whole and then verified."""
        a_eq, b_eq, a_in, b_in = [[1.0]], [1.0], [[1.0]], [0.0]
        cert = module._farkas_exact(a_eq, b_eq, a_in, b_in, [1.0], [0.0], "test")
        self.assertIsNotNone(cert)
        self.assertTrue(
            verify_infeasibility_certificate(
                a_eq, b_eq, a_in, b_in, cert.equality, cert.inequality
            )
        )

    # T1 --------------------------------------------------------------------
    def test_bland_is_needed_on_beale_without_row_scaling(self):
        """With ``row_scaling=False`` the rule ``none`` cycles; ``bland`` ends."""
        common = (self.ZERO4, self.BEALE_Q, None, None, self.BEALE_A, self.BEALE_B)
        plain = solve_convex_qp(*common, anti_cycling="none", row_scaling=False)
        self.assertEqual(plain.status, "stagnation")
        self.assertEqual(plain.stop_reason, "cycling")
        bland = solve_convex_qp(*common, anti_cycling="bland", row_scaling=False)
        self.assertEqual(bland.status, "converged")
        self.assertAlmostEqual(bland.objective, -1.25, places=10)
        self.assertGreater(bland.bland_steps, 0)


if __name__ == "__main__":
    unittest.main()
