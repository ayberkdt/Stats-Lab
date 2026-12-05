"""Tests of the adaptive-step ODE adjoint and its gradient provider (ADR-0443).

Every expected value comes from a route that does not use the code under
test: exact ``Fraction`` arithmetic (order conditions, the rational stability
polynomial of the tableau, the exact discrete map of the linear test problem),
a forward-sensitivity integration with hand-written Jacobians (its own stage
loop), the closed-form solutions of the linear test problems and central
differences. The module under test is used through its public interface; the
tableau coefficients are the only data shared with it, and they are checked
here by the exact order conditions written as plain index sums.
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction
from unittest import mock

from uncertis import inverse
from uncertis.foundations.stability import MODULE_STABILITY
from uncertis.inverse import (
    BOGACKI_SHAMPINE_32,
    DORMAND_PRINCE_54,
    GRADIENT_MEANING,
    AdaptiveAdjointProvider,
    AdaptiveStepError,
    ButcherTableau,
    TrajectoryObjective,
    adaptive_adjoint_gradient,
    adaptive_integrate,
    frozen_mesh_adjoint,
    frozen_mesh_objective,
    frozen_vs_adaptive_gap,
    order_condition_residuals,
    verified_order,
)
from uncertis.inverse import adaptive_adjoint as module
from uncertis.numerics import (
    ApproximateGradientError,
    ExactOnlyProvider,
    GradientProvider,
)

Q = Fraction
PAIRS = (BOGACKI_SHAMPINE_32, DORMAND_PRINCE_54)


def linear_rhs(t, x, th):
    """Return ``x' = -theta x``."""
    return [-th[0] * x[0]]


# ---------------------------------------------------------------------------
# Independent oracles written here
# ---------------------------------------------------------------------------


def stability_coefficients(tab):
    """Return ``e_k = b A^k 1`` by repeated multiplication (exact)."""
    s = tab.stages
    v = [Q(1)] * s
    out = []
    for _ in range(s):
        out.append(sum(tab.b[i] * v[i] for i in range(s)))
        v = [sum(tab.a[i][j] * v[j] for j in range(s)) for i in range(s)]
    return out


def amplification(tab, z):
    """Return ``R(z)`` and ``R'(z)`` of the propagated solution, exactly.

    ``R(z) = 1 + sum_k (b A^k 1) z^(k+1)`` for the linear test equation
    ``x' = lambda x`` with ``z = lambda h`` (A is nilpotent, so it is finite).
    """
    e = stability_coefficients(tab)
    r = Q(1) + sum(ek * z ** (k + 1) for k, ek in enumerate(e))
    dr = sum((k + 1) * ek * z**k for k, ek in enumerate(e))
    return r, dr


def exact_discrete_linear(tab, theta, mesh, x0, observed, target, dx0=0):
    """Return the exact ``Q`` and ``dQ/dtheta`` of ``x' = -theta x`` on a mesh.

    ``Q = (1/2)(x_N - target)^2 + (1/2) sum_k (x_k - y_k)^2`` over the nodes in
    ``observed`` (a dict from node index to data), with the exact rational
    one-step map ``x -> R(-theta h) x``. ``theta`` and the mesh are the exact
    rationals of the given floats.
    """
    th = Q(theta)
    x = Q(x0)
    dx = Q(dx0)
    nodes = {0: (x, dx)}
    for k in range(len(mesh) - 1):
        h = Q(mesh[k + 1]) - Q(mesh[k])
        z = -th * h
        r, dr = amplification(tab, z)
        dx = dr * (-h) * x + r * dx
        x = r * x
        nodes[k + 1] = (x, dx)
    value = (x - Q(target)) ** 2 / 2
    grad = (x - Q(target)) * dx
    for index, y in observed.items():
        xk, dxk = nodes[index]
        value += (xk - Q(y)) ** 2 / 2
        grad += (xk - Q(y)) * dxk
    return value, grad


def lv_rhs(t, x, th):
    """Return a Lotka-Volterra field with an explicit time term."""
    return [
        th[0] * x[0] - th[1] * x[0] * x[1] + 0.2 * t,
        -th[2] * x[1] + th[3] * x[0] * x[1],
    ]


def lv_jac(t, x, th):
    """Return ``f_x`` (2x2) and ``f_theta`` (2x4) of ``lv_rhs`` by hand."""
    fx = [
        [th[0] - th[1] * x[1], -th[1] * x[0]],
        [th[3] * x[1], -th[2] + th[3] * x[0]],
    ]
    ft = [
        [x[0], -x[0] * x[1], 0.0, 0.0],
        [0.0, 0.0, -x[1], x[0] * x[1]],
    ]
    return fx, ft


def forward_sensitivity(tab, rhs_and_jac, theta, y0, mesh):
    """Integrate state and sensitivity ``S = dx/dtheta`` stage by stage.

    An independent algorithm: the variational equation ``S' = f_x S + f_theta``
    is advanced with the same tableau, written here with its own loops.
    Returns the final ``x`` and ``S`` (an ``n x p`` list of lists).
    """
    rhs, jac = rhs_and_jac
    c = [float(v) for v in tab.c]
    a = [[float(v) for v in row] for row in tab.a]
    b = [float(v) for v in tab.b]
    n, p = len(y0), len(theta)
    x = list(y0)
    s_mat = [[0.0] * p for _ in range(n)]
    for k in range(len(mesh) - 1):
        t, h = mesh[k], mesh[k + 1] - mesh[k]
        kx, ks = [], []
        for i in range(tab.stages):
            yi = [
                x[m] + h * sum(a[i][j] * kx[j][m] for j in range(i)) for m in range(n)
            ]
            si = [
                [
                    s_mat[m][q] + h * sum(a[i][j] * ks[j][m][q] for j in range(i))
                    for q in range(p)
                ]
                for m in range(n)
            ]
            ti = t + c[i] * h
            fx, ft = jac(ti, yi, theta)
            kx.append(list(rhs(ti, yi, theta)))
            ks.append(
                [
                    [
                        sum(fx[m][r] * si[r][q] for r in range(n)) + ft[m][q]
                        for q in range(p)
                    ]
                    for m in range(n)
                ]
            )
        x = [
            x[m] + h * sum(b[i] * kx[i][m] for i in range(tab.stages)) for m in range(n)
        ]
        s_mat = [
            [
                s_mat[m][q] + h * sum(b[i] * ks[i][m][q] for i in range(tab.stages))
                for q in range(p)
            ]
            for m in range(n)
        ]
    return x, s_mat


def central(function, theta, j, eps):
    """Return a central difference of ``function`` in coordinate ``j``."""
    plus = list(theta)
    minus = list(theta)
    plus[j] += eps
    minus[j] -= eps
    return (function(plus) - function(minus)) / (plus[j] - minus[j])


def tree_order(tree):
    """Return the number of vertices of a rooted tree."""
    return 1 + sum(tree_order(c) for c in tree)


def rooted_trees(max_order):
    """Return ``{order: [tree, ...]}`` of all rooted trees to ``max_order``.

    A tree is the tuple of its child trees (a leaf is ``()``); the children
    form a multiset, generated in nondecreasing pool order, so each tree
    appears once.
    """
    pool = [((), 1)]
    by_order = {1: [()]}

    def forests(total, start, snapshot):
        if total == 0:
            yield ()
            return
        for idx in range(start, len(snapshot)):
            tree, order = snapshot[idx]
            if order <= total:
                for rest in forests(total - order, idx, snapshot):
                    yield (tree, *rest)

    for n in range(2, max_order + 1):
        snapshot = list(pool)
        by_order[n] = [tuple(f) for f in forests(n - 1, 0, snapshot)]
        pool.extend((t, n) for t in by_order[n])
    return by_order


def tree_gamma(tree):
    """Return the density ``gamma`` of a rooted tree."""
    out = tree_order(tree)
    for child in tree:
        out *= tree_gamma(child)
    return out


def tree_phi(tree, a):
    """Return the elementary weight vector of a tree (built from ``A`` alone)."""
    s = len(a)
    out = [Q(1)] * s
    for child in tree:
        sub = tree_phi(child, a)
        av = [sum(a[i][j] * sub[j] for j in range(s)) for i in range(s)]
        out = [o * v for o, v in zip(out, av, strict=True)]
    return out


def order_reached(weights, a, max_order=6):
    """Return the order reached by ``weights`` and the tree counts per order.

    The order is the largest ``p`` with ``b . Phi(t) = 1/gamma(t)`` for every
    tree of order ``<= p``.
    """
    trees = rooted_trees(max_order)
    reached = 0
    for order in range(1, max_order + 1):
        ok = all(
            sum(w * v for w, v in zip(weights, tree_phi(t, a), strict=True))
            == Q(1, tree_gamma(t))
            for t in trees[order]
        )
        if not ok:
            break
        reached = order
    return reached, [len(trees[o]) for o in range(1, max_order + 1)]


# ---------------------------------------------------------------------------
# Tableaus
# ---------------------------------------------------------------------------


class TableauTests(unittest.TestCase):
    """The stored coefficients are checked, not trusted."""

    def test_row_sums_and_weight_sums_exact(self):
        """``c = A 1``, ``sum b = 1`` and ``sum b_hat = 1`` as plain sums."""
        for tab in PAIRS:
            for i in range(tab.stages):
                self.assertEqual(sum(tab.a[i]), tab.c[i], (tab.name, i))
            self.assertEqual(sum(tab.b), 1)
            self.assertEqual(sum(tab.b_hat), 1)

    def test_order_conditions_written_as_index_sums(self):
        """Orders 1 to 4 of ``b`` for both pairs, as explicit double sums."""
        for tab in PAIRS:
            s, a, b, c = tab.stages, tab.a, tab.b, tab.c
            self.assertEqual(sum(b[i] for i in range(s)), 1)
            self.assertEqual(sum(b[i] * c[i] for i in range(s)), Q(1, 2))
            self.assertEqual(sum(b[i] * c[i] ** 2 for i in range(s)), Q(1, 3))
            self.assertEqual(
                sum(b[i] * a[i][j] * c[j] for i in range(s) for j in range(s)),
                Q(1, 6),
            )
        for tab in (DORMAND_PRINCE_54,):
            s, a, b, c = tab.stages, tab.a, tab.b, tab.c
            self.assertEqual(sum(b[i] * c[i] ** 3 for i in range(s)), Q(1, 4))
            self.assertEqual(
                sum(b[i] * c[i] * a[i][j] * c[j] for i in range(s) for j in range(s)),
                Q(1, 8),
            )
            self.assertEqual(
                sum(
                    b[i] * a[i][j] * a[j][k] * c[k]
                    for i in range(s)
                    for j in range(s)
                    for k in range(s)
                ),
                Q(1, 24),
            )
            self.assertEqual(sum(b[i] * c[i] ** 4 for i in range(s)), Q(1, 5))

    def test_orders_from_independently_generated_rooted_trees(self):
        """All trees to order 6 (1, 1, 2, 4, 9, 20), for ``b`` and ``b_hat``.

        The reference generates the trees and ``gamma`` itself and builds the
        elementary weights from ``A`` alone; it does not use the module's
        condition list. Each weight vector reaches exactly its declared order
        (the conditions of the next order fail).
        """
        expected = (
            (BOGACKI_SHAMPINE_32, "b", 3),
            (BOGACKI_SHAMPINE_32, "b_hat", 2),
            (DORMAND_PRINCE_54, "b", 5),
            (DORMAND_PRINCE_54, "b_hat", 4),
        )
        for tab, which, order in expected:
            weights = tab.b if which == "b" else tab.b_hat
            reached, counts = order_reached(weights, tab.a)
            self.assertEqual(counts, [1, 1, 2, 4, 9, 20])
            self.assertEqual(reached, order, (tab.name, which))
            self.assertEqual(verified_order(tab, which), order)

    def test_verified_orders_of_both_pairs(self):
        """Propagated and embedded orders are those declared, and no higher."""
        self.assertEqual(verified_order(BOGACKI_SHAMPINE_32, "b"), 3)
        self.assertEqual(verified_order(BOGACKI_SHAMPINE_32, "b_hat"), 2)
        self.assertEqual(verified_order(DORMAND_PRINCE_54, "b"), 5)
        self.assertEqual(verified_order(DORMAND_PRINCE_54, "b_hat"), 4)
        for tab in PAIRS:
            self.assertEqual(verified_order(tab, "b"), tab.order)
            self.assertEqual(verified_order(tab, "b_hat"), tab.embedded_order)
            rows = order_condition_residuals(tab)
            self.assertEqual(sum(1 for o, _, _ in rows if o == 5), 9)
            self.assertEqual(sum(1 for o, _, _ in rows if 1 <= o <= 5), 17)

    def test_stability_polynomial_is_the_exponential_series(self):
        """``b A^k 1 = 1/(k+1)!`` for ``k < order`` (an independent route)."""
        for tab in PAIRS:
            e = stability_coefficients(tab)
            for k in range(tab.order):
                self.assertEqual(e[k], Q(1, math.factorial(k + 1)), (tab.name, k))
            self.assertNotEqual(e[tab.order], Q(1, math.factorial(tab.order + 1)))

    def test_a_mistyped_coefficient_is_detected(self):
        """Mutant: one wrong weight lowers the verified order."""
        b = list(DORMAND_PRINCE_54.b)
        b[2] += Q(1, 1000)
        bad = ButcherTableau(
            "bad",
            DORMAND_PRINCE_54.c,
            DORMAND_PRINCE_54.a,
            tuple(b),
            DORMAND_PRINCE_54.b_hat,
            5,
            4,
        )
        self.assertEqual(verified_order(bad, "b"), 0)
        a = [list(row) for row in DORMAND_PRINCE_54.a]
        a[3][1] += Q(1, 1000)
        bad2 = ButcherTableau(
            "bad2",
            DORMAND_PRINCE_54.c,
            tuple(tuple(r) for r in a),
            DORMAND_PRINCE_54.b,
            DORMAND_PRINCE_54.b_hat,
            5,
            4,
        )
        self.assertEqual(verified_order(bad2, "b"), 0)

    def test_explicit_structure_and_shapes_are_enforced(self):
        """A non-explicit ``a`` or a wrong length is refused."""
        with self.assertRaises(ValueError):
            ButcherTableau(
                "x",
                (Q(0), Q(1)),
                ((Q(0), Q(1)), (Q(1), Q(0))),
                (Q(1), Q(0)),
                (Q(1), Q(0)),
                1,
                1,
            )
        with self.assertRaises(ValueError):
            ButcherTableau("x", (Q(0),), ((Q(0),),), (Q(1), Q(0)), (Q(1),), 1, 1)
        with self.assertRaises(ValueError):
            order_condition_residuals(BOGACKI_SHAMPINE_32, "c")


# ---------------------------------------------------------------------------
# Adaptive integration
# ---------------------------------------------------------------------------


class AdaptiveIntegrationTests(unittest.TestCase):
    """The controller on the linear problem with an exact solution."""

    def test_linear_ode_against_the_exact_solution(self):
        """``x' = -theta x``: final error below a small multiple of the tolerance."""
        theta = 2.0
        exact = math.exp(-theta * 2.0)
        for tab, rtol in ((DORMAND_PRINCE_54, 1e-8), (BOGACKI_SHAMPINE_32, 1e-6)):
            s = adaptive_integrate(
                linear_rhs, [theta], [1.0], 2.0, tableau=tab, rtol=rtol, atol=1e-12
            )
            self.assertLess(abs(s.final_state[0] - exact), 50.0 * rtol * exact)
            self.assertEqual(s.accepted_steps, len(s.times) - 1)
            self.assertEqual(s.times[0], 0.0)
            self.assertEqual(s.times[-1], 2.0)
            self.assertTrue(
                all(b > a for a, b in zip(s.times, s.times[1:], strict=False))
            )
            self.assertLessEqual(s.max_error_estimate, 1.0)

    def test_tighter_tolerance_takes_more_steps_and_is_more_accurate(self):
        """Monotone behaviour in the tolerance, on exact error."""
        exact = math.exp(-4.0)
        counts, errors = [], []
        for rtol in (1e-3, 1e-5, 1e-7):
            s = adaptive_integrate(linear_rhs, [2.0], [1.0], 2.0, rtol=rtol, atol=1e-12)
            counts.append(s.accepted_steps)
            errors.append(abs(s.final_state[0] - exact))
        self.assertTrue(counts[0] < counts[1] < counts[2], counts)
        self.assertTrue(errors[0] > errors[1] > errors[2], errors)

    def test_observation_times_are_mesh_nodes(self):
        """The step is shortened to land on every requested time exactly."""
        s = adaptive_integrate(linear_rhs, [2.0], [1.0], 2.0, land_on=[0.3, 0.77, 1.5])
        for t in (0.3, 0.77, 1.5, 2.0):
            self.assertIn(t, s.times)

    def test_stiffish_case_rejects_steps_and_reports_them(self):
        """``x' = -L (x - cos t)``, ``L = 50``, a first step too large.

        The exact solution is ``xp + (x0 - xp(0)) exp(-L t)`` with
        ``xp = (L^2 cos t + L sin t) / (1 + L^2)``.
        """
        lam = 50.0

        def rhs(t, x, th):
            return [-th[0] * (x[0] - math.cos(t))]

        exact = (lam**2 * math.cos(2.0) + lam * math.sin(2.0)) / (1 + lam**2) + (
            0.0 - lam**2 / (1 + lam**2)
        ) * math.exp(-2.0 * lam)
        for tab in PAIRS:
            s = adaptive_integrate(
                rhs,
                [lam],
                [0.0],
                2.0,
                tableau=tab,
                rtol=1e-6,
                atol=1e-9,
                initial_step=1.0,
            )
            self.assertGreater(s.rejected_steps, 0, tab.name)
            self.assertEqual(len(s.rejected_sizes), s.rejected_steps)
            self.assertEqual(s.rejected_sizes[0], 1.0)
            self.assertLess(abs(s.final_state[0] - exact), 1e-4)
            self.assertEqual(
                s.rhs_evaluations, tab.stages * (s.accepted_steps + s.rejected_steps)
            )

    def test_rounding_sliver_before_a_landing_time_is_not_a_failure(self):
        """Ten steps of 0.1 reach 1.0 (``t + h`` falls an ulp short)."""

        def constant(t, x, th):
            return [1.0 + 0.0 * x[0]]

        s = adaptive_integrate(
            constant, [0.0], [1.0], 1.0, initial_step=0.1, max_step=0.1
        )
        self.assertEqual(s.times[-1], 1.0)
        self.assertAlmostEqual(s.final_state[0], 2.0, delta=1e-12)
        self.assertEqual(s.rejected_steps, 0)
        t = adaptive_integrate(
            linear_rhs, [2.0], [1.0], 1.0, rtol=1e-3, initial_step=0.1, max_step=0.1
        )
        self.assertEqual(t.times[-1], 1.0)
        self.assertLess(abs(t.final_state[0] - math.exp(-2.0)), 1e-3)
        objective = TrajectoryObjective(
            terminal_cost=lambda x, th: x[0], observations={0.7: [1.5]}
        )
        r = adaptive_adjoint_gradient(
            constant, [0.0], [1.0], 1.0, objective, max_step=0.1, initial_step=0.1
        )
        self.assertIn(0.7, r.adaptive.times)

    def test_no_try_is_hidden_from_the_counts(self):
        """Logged right-hand-side calls, grouped by tries of ``s``, rebuild the run.

        A try is accepted when the next try starts later; the accepted starts
        must be the mesh nodes (so no rejected try leaks into the mesh) and
        the number of tries is ``accepted + rejected``.
        """
        lam = 50.0
        for tab in PAIRS:
            log = []

            def rhs(t, x, th, log=log):
                log.append(t)
                return [-th[0] * (x[0] - math.cos(t))]

            sol = adaptive_integrate(
                rhs,
                [lam],
                [0.0],
                2.0,
                tableau=tab,
                rtol=1e-6,
                atol=1e-9,
                initial_step=1.0,
                land_on=[0.3, 1.5],
            )
            s = tab.stages
            self.assertEqual(len(log) % s, 0)
            starts = log[0::s]
            self.assertEqual(len(starts), sol.accepted_steps + sol.rejected_steps)
            accepted = [
                t0
                for t0, t1 in zip(starts, [*starts[1:], math.inf], strict=True)
                if t1 > t0
            ]
            self.assertEqual(accepted, list(sol.times[:-1]), tab.name)
            self.assertGreater(sol.rejected_steps, 0)

    def test_controller_gives_up_honestly(self):
        """Finite-time blow-up ends in ``AdaptiveStepError``; a spent budget too."""
        with self.assertRaises(AdaptiveStepError):
            adaptive_integrate(lambda t, x, th: [x[0] ** 2], [0.0], [1.0], 2.0)
        with self.assertRaises(AdaptiveStepError):
            adaptive_integrate(linear_rhs, [2.0], [1.0], 2.0, max_steps=2)

    def test_input_validation(self):
        """Bad inputs raise before any work."""
        for kwargs in ({"rtol": 0.0}, {"atol": -1.0}, {"safety": 2.0}):
            with self.assertRaises(ValueError):
                adaptive_integrate(linear_rhs, [1.0], [1.0], 1.0, **kwargs)
        with self.assertRaises(ValueError):
            adaptive_integrate(linear_rhs, [1.0], [1.0], 0.0)
        with self.assertRaises(ValueError):
            adaptive_integrate(linear_rhs, [math.nan], [1.0], 1.0)


# ---------------------------------------------------------------------------
# The frozen-mesh adjoint
# ---------------------------------------------------------------------------


class FrozenMeshAdjointTests(unittest.TestCase):
    """The gradient of the discrete map on a frozen mesh."""

    MESH = (0.0, 0.1, 0.25, 0.5, 0.55, 0.9, 1.0)

    def test_linear_ode_against_the_exact_rational_discrete_map(self):
        """Value and gradient equal the exact ``Fraction`` map to rounding."""
        theta, target = 1.7, 0.2
        obs = {3: 0.55, 5: 0.3}
        objective = TrajectoryObjective(
            terminal_cost=lambda x, th: 0.5 * (x[0] - target) ** 2,
            observations={self.MESH[3]: [obs[3]], self.MESH[5]: [obs[5]]},
        )
        for tab in PAIRS:
            value, grad = exact_discrete_linear(tab, theta, self.MESH, 1.0, obs, target)
            r = frozen_mesh_adjoint(
                linear_rhs, [theta], [1.0], self.MESH, objective, tableau=tab
            )
            self.assertAlmostEqual(r.objective, float(value), delta=1e-14)
            self.assertAlmostEqual(r.gradient[0], float(grad), delta=1e-13)
            self.assertEqual(r.meaning, GRADIENT_MEANING)

    def test_initial_state_depending_on_the_parameter(self):
        """``x_0 = theta``: the ``S_0' lambda_0`` term, against the exact map."""
        theta = 0.9
        mesh = self.MESH
        objective = TrajectoryObjective(terminal_cost=lambda x, th: x[0])
        for tab in PAIRS:
            # Q = x_N = theta prod R; exact product rule with dx_0 = 1.
            th = Q(theta)
            x, dx = th, Q(1)
            for k in range(len(mesh) - 1):
                h = Q(mesh[k + 1]) - Q(mesh[k])
                r, dr = amplification(tab, -th * h)
                dx = dr * (-h) * x + r * dx
                x = r * x
            res = frozen_mesh_adjoint(
                linear_rhs,
                [theta],
                [theta],
                mesh,
                objective,
                tableau=tab,
                initial_sensitivity=[[1.0]],
            )
            self.assertAlmostEqual(res.objective, float(x), delta=1e-14)
            self.assertAlmostEqual(res.gradient[0], float(dx), delta=1e-13)
            self.assertAlmostEqual(res.initial_adjoint[0], float(x / th), delta=1e-13)

    def _lv_problem(self):
        objective = TrajectoryObjective(
            terminal_cost=lambda x, th: 0.5 * (x[0] - 1.0) ** 2 + x[1] * x[1],
            observations={0.5: [1.1, 0.4], 1.0: [1.3, 0.9]},
            observation_weights=[1.0, 2.0],
        )
        return objective, [1.0, 0.8, 1.2, 0.6], [1.0, 0.5]

    def test_gradient_against_forward_sensitivity_and_central_difference(self):
        """Nonlinear 2-state, 4 parameters, explicit time term, DP 5(4).

        The reference integrates the variational equation with its own loops.
        """
        objective, theta, y0 = self._lv_problem()
        for tab in PAIRS:
            r = adaptive_adjoint_gradient(
                lv_rhs, theta, y0, 1.5, objective, tableau=tab, rtol=1e-5, atol=1e-8
            )
            mesh = r.adaptive.times
            x_n, s_mat = forward_sensitivity(tab, (lv_rhs, lv_jac), theta, y0, mesh)
            # Objective from the reference trajectory pieces: terminal + two
            # observation nodes, recomputed by the sensitivity integrator on
            # sub-meshes.
            grad = [0.0] * 4
            value = 0.5 * (x_n[0] - 1.0) ** 2 + x_n[1] ** 2
            for q in range(4):
                grad[q] = (x_n[0] - 1.0) * s_mat[0][q] + 2.0 * x_n[1] * s_mat[1][q]
            for time, data in ((0.5, [1.1, 0.4]), (1.0, [1.3, 0.9])):
                index = mesh.index(time)
                xo, so = forward_sensitivity(
                    tab, (lv_rhs, lv_jac), theta, y0, mesh[: index + 1]
                )
                for m, w in enumerate((1.0, 2.0)):
                    value += 0.5 * w * (xo[m] - data[m]) ** 2
                    for q in range(4):
                        grad[q] += w * (xo[m] - data[m]) * so[m][q]
            self.assertAlmostEqual(r.objective, value, delta=1e-12)
            for q in range(4):
                self.assertAlmostEqual(
                    r.gradient[q], grad[q], delta=1e-9 * (1 + abs(grad[q]))
                )
                fd = central(
                    lambda th, mesh=mesh, tab=tab: frozen_mesh_objective(
                        lv_rhs, th, y0, mesh, objective, tableau=tab
                    ),
                    theta,
                    q,
                    1e-6,
                )
                self.assertAlmostEqual(r.gradient[q], fd, delta=1e-6 * (1 + abs(fd)))

    def test_observation_at_node_zero_with_parameter_dependent_start(self):
        """Observations at nodes 0 and N, a terminal cost and ``x_0 = theta``.

        Exact rational map with ``dx_0 = 1``; the misfit at node 0 contributes
        ``(x_0 - y_0) dx_0`` through ``S_0' lambda_0``.
        """
        theta, target = 0.9, 0.2
        mesh = self.MESH
        last = len(mesh) - 1
        obs = {0: 1.3, last: 0.1}
        objective = TrajectoryObjective(
            terminal_cost=lambda x, th: 0.5 * (x[0] - target) ** 2,
            observations={mesh[0]: [obs[0]], mesh[-1]: [obs[last]]},
        )
        for tab in PAIRS:
            value, grad = exact_discrete_linear(
                tab, theta, mesh, theta, obs, target, dx0=1
            )
            r = frozen_mesh_adjoint(
                linear_rhs,
                [theta],
                [theta],
                mesh,
                objective,
                tableau=tab,
                initial_sensitivity=[[1.0]],
            )
            self.assertAlmostEqual(r.objective, float(value), delta=1e-14)
            self.assertAlmostEqual(r.gradient[0], float(grad), delta=1e-13)

    def test_parameter_dependent_observation_map_and_terminal_cost(self):
        """Central difference of the frozen map with ``theta`` in ``h`` and ``psi``."""
        mesh = self.MESH
        objective = TrajectoryObjective(
            terminal_cost=lambda x, th: x[0] * th[0] + th[0] ** 2,
            observations={mesh[2]: [0.3], mesh[4]: [0.2]},
            observation_map=lambda t, x, th: [th[0] * x[0] + t],
        )
        theta = [1.1]
        r = frozen_mesh_adjoint(linear_rhs, theta, [1.0], mesh, objective)
        fd = central(
            lambda th: frozen_mesh_objective(linear_rhs, th, [1.0], mesh, objective),
            theta,
            0,
            1e-6,
        )
        self.assertAlmostEqual(r.gradient[0], fd, delta=1e-7 * (1 + abs(fd)))

    def test_user_supplied_products_match_the_tape(self):
        """``vjp_y`` and ``vjp_theta`` from the hand Jacobians equal the tape."""
        objective, theta, y0 = self._lv_problem()

        def vy(t, x, th, w):
            fx, _ = lv_jac(t, x, th)
            return [sum(w[m] * fx[m][r] for m in range(2)) for r in range(2)]

        def vt(t, x, th, w):
            _, ft = lv_jac(t, x, th)
            return [sum(w[m] * ft[m][q] for m in range(2)) for q in range(4)]

        mesh = (0.0, 0.25, 0.5, 0.75, 1.0)
        tape = frozen_mesh_adjoint(lv_rhs, theta, y0, mesh, objective)
        hand = frozen_mesh_adjoint(
            lv_rhs, theta, y0, mesh, objective, vjp_y=vy, vjp_theta=vt
        )
        for a, b in zip(tape.gradient, hand.gradient, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-12 * (1 + abs(a)))
        with self.assertRaises(ValueError):
            frozen_mesh_adjoint(lv_rhs, theta, y0, mesh, objective, vjp_y=vy)

    def test_checkpointing_is_bitwise_and_counts_follow_the_formulas(self):
        """Gradient independent of ``c``; counts as in EQ-NUM-ODE-008."""
        objective, theta, y0 = self._lv_problem()
        mesh = tuple(i / 14.0 for i in range(15))
        base = frozen_mesh_adjoint(lv_rhs, theta, y0, mesh, objective)
        n_steps = 14
        needed = 6
        self.assertEqual(base.recomputed_steps, 0)
        self.assertEqual(base.checkpoints_stored, n_steps)
        for c in (1, 2, 3, 5, 14, 40):
            r = frozen_mesh_adjoint(
                lv_rhs, theta, y0, mesh, objective, checkpoint_interval=c
            )
            self.assertEqual(r.gradient, base.gradient, c)
            self.assertEqual(r.objective, base.objective, c)
            stored = -(-n_steps // c)
            self.assertEqual(r.checkpoints_stored, stored, c)
            self.assertEqual(r.recomputed_steps, n_steps - stored, c)
            self.assertEqual(r.peak_states_stored, stored + min(c, n_steps) - 1, c)
            self.assertEqual(r.vjp_evaluations, n_steps * needed, c)
            self.assertEqual(
                r.rhs_evaluations,
                (n_steps + r.recomputed_steps) * needed + n_steps * (needed - 1),
                c,
            )
        with self.assertRaises(ValueError):
            frozen_mesh_adjoint(
                lv_rhs, theta, y0, mesh, objective, checkpoint_interval=0
            )

    def test_unused_stage_is_not_evaluated(self):
        """BS 3(2): the fourth stage has weight 0 and is not needed (3 stages)."""
        mesh = (0.0, 0.5, 1.0)
        objective = TrajectoryObjective(terminal_cost=lambda x, th: x[0])
        r = frozen_mesh_adjoint(
            linear_rhs, [1.0], [1.0], mesh, objective, tableau=BOGACKI_SHAMPINE_32
        )
        self.assertEqual(r.vjp_evaluations, 2 * 3)
        # forward 2 steps x 3 slopes; backward 2 steps x 2 slopes (the last
        # needed stage's slope is not used by the backward sweep)
        self.assertEqual(r.rhs_evaluations, 2 * 3 + 2 * 2)

    def test_wrong_adjoint_variants_fail_the_comparison(self):
        """Mutants: a flipped parameter product and a dropped stage coupling."""
        objective, theta, y0 = self._lv_problem()
        mesh = (0.0, 0.25, 0.5, 0.75, 1.0)
        good = frozen_mesh_adjoint(lv_rhs, theta, y0, mesh, objective).gradient
        original = module._backward_step

        def flipped(*args, **kwargs):
            xbar, thbar = original(*args, **kwargs)
            return xbar, [-v for v in thbar]

        with mock.patch.object(module, "_backward_step", flipped):
            bad = frozen_mesh_adjoint(lv_rhs, theta, y0, mesh, objective).gradient
        self.assertGreater(
            max(abs(a - b) for a, b in zip(good, bad, strict=True)), 1e-2
        )

        apply = module._Vjp.apply

        def no_state_coupling(self, t, y, w):
            gy, gt = apply(self, t, y, w)
            return [0.0] * len(gy), gt

        with mock.patch.object(module._Vjp, "apply", no_state_coupling):
            dropped = frozen_mesh_adjoint(lv_rhs, theta, y0, mesh, objective).gradient
        self.assertGreater(
            max(abs(a - b) for a, b in zip(good, dropped, strict=True)), 1e-2
        )

    def test_validation(self):
        """Mesh and observation errors are refused."""
        objective = TrajectoryObjective(terminal_cost=lambda x, th: x[0])
        for mesh in ((0.0,), (0.0, 0.5, 0.5), (0.0, 1.0, 0.5)):
            with self.assertRaises(ValueError):
                frozen_mesh_adjoint(linear_rhs, [1.0], [1.0], mesh, objective)
        off = TrajectoryObjective(observations={0.3: [1.0]})
        with self.assertRaises(ValueError):
            frozen_mesh_adjoint(linear_rhs, [1.0], [1.0], (0.0, 0.5, 1.0), off)
        with self.assertRaises(ValueError):
            TrajectoryObjective()
        with self.assertRaises(ValueError):
            TrajectoryObjective(
                observations={1.0: [1.0]}, observation_weights=[1.0, 2.0]
            )
        with self.assertRaises(ValueError):
            TrajectoryObjective(observations={1.0: [1.0]}, observation_weights=[-1.0])


# ---------------------------------------------------------------------------
# Frozen versus adaptive
# ---------------------------------------------------------------------------


class FrozenVersusAdaptiveTests(unittest.TestCase):
    """The gap between the frozen-mesh gradient and the adaptive map."""

    OBJECTIVE = TrajectoryObjective(terminal_cost=lambda x, th: x[0])

    def test_gradient_against_the_continuous_derivative(self):
        """``Q = exp(-2 theta)``: the frozen-mesh gradient is within a tolerance."""
        theta = 1.0
        exact = -2.0 * math.exp(-2.0 * theta)
        r = adaptive_adjoint_gradient(
            linear_rhs, [theta], [1.0], 2.0, self.OBJECTIVE, rtol=1e-8, atol=1e-12
        )
        self.assertAlmostEqual(r.gradient[0], exact, delta=1e-6)
        self.assertAlmostEqual(r.objective, math.exp(-2.0), delta=1e-7)

    def test_gap_is_reported_and_is_not_zero_at_loose_tolerance(self):
        """The adjoint is exact for the frozen map but not for the adaptive one.

        DP 5(4) at ``rtol = 1e-2``: about 1e-10 against the central difference
        of the frozen map, about 5e-2 (relative) against that of the adaptive
        map; at ``rtol = 1e-6`` the second falls to about 2e-6. Margins are
        factors of five or more.
        """
        loose = frozen_vs_adaptive_gap(
            linear_rhs,
            [2.0],
            [1.0],
            2.0,
            self.OBJECTIVE,
            rtol=1e-2,
            atol=1e-9,
            fd_step=1e-6,
        )
        self.assertLess(loose.frozen_error, 1e-7)
        self.assertGreater(loose.adaptive_gap, 1e-2)
        self.assertFalse(loose.mesh_changed)
        tight = frozen_vs_adaptive_gap(
            linear_rhs,
            [2.0],
            [1.0],
            2.0,
            self.OBJECTIVE,
            rtol=1e-6,
            atol=1e-9,
            fd_step=1e-6,
        )
        self.assertLess(tight.frozen_error, 1e-7)
        self.assertLess(tight.adaptive_gap, 1e-4)
        self.assertGreater(loose.adaptive_gap, 100.0 * tight.adaptive_gap)

    def test_gap_when_the_step_count_changes(self):
        """A wide central stencil crosses a change of the step count."""
        g = frozen_vs_adaptive_gap(
            linear_rhs,
            [2.0],
            [1.0],
            2.0,
            self.OBJECTIVE,
            rtol=1e-4,
            atol=1e-9,
            fd_step=0.1,
        )
        self.assertTrue(g.mesh_changed)
        sizes = g.mesh_sizes[0]
        self.assertTrue(sizes[0] < sizes[1] < sizes[2], sizes)
        self.assertGreater(g.adaptive_gap, 1e-3)

    def test_gap_refuses_initial_sensitivity(self):
        """The finite differences keep ``y0`` fixed, so the option is refused."""
        with self.assertRaises(ValueError):
            frozen_vs_adaptive_gap(
                linear_rhs,
                [2.0],
                [2.0],
                2.0,
                self.OBJECTIVE,
                initial_sensitivity=[[1.0]],
            )

    def test_gap_validation(self):
        """A bad finite-difference step is refused."""
        with self.assertRaises(ValueError):
            frozen_vs_adaptive_gap(
                linear_rhs, [2.0], [1.0], 2.0, self.OBJECTIVE, fd_step=0.0
            )

    def test_frozen_map_equals_the_adaptive_run_bitwise(self):
        """The adaptive final state is the frozen-map state on its own mesh."""
        r = adaptive_adjoint_gradient(
            lv_rhs,
            [1.0, 0.8, 1.2, 0.6],
            [1.0, 0.5],
            1.5,
            TrajectoryObjective(terminal_cost=lambda x, th: x[0] + x[1]),
        )
        self.assertEqual(r.frozen.final_state, r.adaptive.final_state)
        self.assertEqual(r.frozen.times, r.adaptive.times)
        self.assertEqual(
            r.total_rhs_evaluations,
            r.adaptive.rhs_evaluations + r.frozen.rhs_evaluations,
        )

    def test_rejected_steps_do_not_enter_the_mesh(self):
        """With rejections the mesh holds accepted nodes only.

        The gradient is that of the accepted mesh, checked against a central
        difference of it.
        """
        lam = 50.0

        def rhs(t, x, th):
            return [-th[0] * (x[0] - math.cos(t))]

        objective = TrajectoryObjective(terminal_cost=lambda x, th: x[0])
        r = adaptive_adjoint_gradient(
            rhs, [lam], [0.0], 2.0, objective, rtol=1e-6, atol=1e-9, initial_step=1.0
        )
        self.assertGreater(r.adaptive.rejected_steps, 0)
        self.assertEqual(r.frozen.times, r.adaptive.times)
        fd = central(
            lambda th: frozen_mesh_objective(
                rhs, th, [0.0], r.adaptive.times, objective
            ),
            [lam],
            0,
            1e-5,
        )
        self.assertAlmostEqual(r.gradient[0], fd, delta=1e-6 * (1 + abs(fd)))


# ---------------------------------------------------------------------------
# The gradient provider
# ---------------------------------------------------------------------------


class ProviderTests(unittest.TestCase):
    """The route through the existing provider protocol."""

    def _provider(self):
        objective = TrajectoryObjective(
            terminal_cost=lambda x, th: x[0], observations={1.0: [0.4]}
        )
        return AdaptiveAdjointProvider(
            linear_rhs,
            [1.0],
            2.0,
            objective,
            rtol=1e-7,
            atol=1e-11,
            initial_step=2.0,
        )

    def test_protocol_labels_and_values(self):
        """It satisfies the protocol; the label says what the gradient is."""
        provider = self._provider()
        self.assertIsInstance(provider, GradientProvider)
        result = provider.value_and_grad([1.0])
        self.assertEqual(result.method, "adjoint")
        self.assertFalse(result.exact)
        self.assertEqual(result.exact_note, GRADIENT_MEANING)
        self.assertEqual(result.backward_sweeps, 1)
        self.assertIsNone(result.step)
        counts = dict(result.counts)
        self.assertGreater(counts["rejected_steps"], 0)
        self.assertGreater(counts["accepted_steps"], 5)
        self.assertGreater(counts["vjp_evaluations"], 0)
        # Q = exp(-2 theta) + (exp(-theta) - 0.4)^2 / 2 on the exact solution.
        theta = 1.0
        value = math.exp(-2.0 * theta) + 0.5 * (math.exp(-theta) - 0.4) ** 2
        grad = -2.0 * math.exp(-2.0 * theta) - (math.exp(-theta) - 0.4) * math.exp(
            -theta
        )
        self.assertAlmostEqual(result.value, value, delta=1e-6)
        assert result.gradient is not None
        self.assertAlmostEqual(result.gradient[0], grad, delta=1e-5)

    def test_note_names_caller_supplied_products(self):
        """``vjp_y`` and ``vjp_theta`` are named in the note, as for RK4."""
        objective = TrajectoryObjective(terminal_cost=lambda x, th: x[0])
        provider = AdaptiveAdjointProvider(
            linear_rhs,
            [1.0],
            1.0,
            objective,
            vjp_y=lambda t, x, th, w: [-th[0] * w[0]],
            vjp_theta=lambda t, x, th, w: [-x[0] * w[0]],
        )
        result = provider.value_and_grad([1.0])
        self.assertFalse(result.exact)
        self.assertIn(GRADIENT_MEANING, result.exact_note)
        self.assertIn("vjp_y and vjp_theta", result.exact_note)

    def test_exact_only_wrapper_refuses_the_route(self):
        """A consumer that needs the derivative of the program that ran is refused."""
        with self.assertRaises(ApproximateGradientError):
            ExactOnlyProvider(self._provider()).value_and_grad([1.0])

    def test_provider_agrees_with_the_function_it_wraps(self):
        """The provider returns what ``adaptive_adjoint_gradient`` returns."""
        objective = TrajectoryObjective(terminal_cost=lambda x, th: x[0])
        provider = AdaptiveAdjointProvider(linear_rhs, [1.0], 2.0, objective)
        direct = adaptive_adjoint_gradient(linear_rhs, [0.7], [1.0], 2.0, objective)
        result = provider.value_and_grad([0.7])
        self.assertEqual(result.value, direct.objective)
        self.assertEqual(result.gradient, direct.gradient)


class RegistryTests(unittest.TestCase):
    """Stability label and exports."""

    def test_registered_experimental_and_exported(self):
        """The module is experimental and its names are exported."""
        self.assertEqual(MODULE_STABILITY["inverse.adaptive_adjoint"], "experimental")
        for name in module.__all__:
            self.assertTrue(hasattr(inverse, name), name)
            self.assertIn(name, inverse.__all__)


if __name__ == "__main__":
    unittest.main()
