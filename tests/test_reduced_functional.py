"""Tests of the reduced-space adjoint functional (ADR-0423), fixtures MI-37 to MI-40.

Every expected value comes from a route that does not use the code under
test: the independent fixture producer ``math_infra_oracles`` (exact
``Fraction`` arithmetic and closed forms), a dense Gaussian elimination
written in this file, the hand-derived adjoint formulas of the fixtures
(written here as callbacks), central differences, and the polynomial of the
RK4 amplification factor differentiated by hand. The module under test is
used only through its public interface.
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction
from unittest import mock

import math_infra_oracles as oracles

import probstat.inverse.reduced_functional as rf
from probstat import inverse
from probstat.foundations.stability import MODULE_STABILITY
from probstat.inverse import (
    EllipticDiffusion1D,
    ForwardMapFunctional,
    ReducedFunctional,
    ResidualModel,
    Rk4ReducedFunctional,
    StateObjective,
    StateSolveError,
    StateSolveResult,
    TridiagonalFactorization,
    affine_residual_model,
    misfit_objective,
    taylor_test,
)
from probstat.linalg import assemble_bar_stiffness, lu_solve

Q = Fraction


# ---------------------------------------------------------------------------
# Independent helpers written here
# ---------------------------------------------------------------------------


def gauss_solve(a, b):
    """Solve a dense float system by elimination with partial pivoting."""
    n = len(a)
    m = [[float(v) for v in row] + [float(b[i])] for i, row in enumerate(a)]
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(m[i][k]))
        m[k], m[p] = m[p], m[k]
        for i in range(k + 1, n):
            f = m[i][k] / m[k][k]
            for j in range(k, n + 1):
                m[i][j] -= f * m[k][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


class TridiagonalOperator:
    """``tridiag(-1, 2, -1) / h^2`` as a symmetric operator."""

    def __init__(self, n, h):
        """Store the arguments."""
        self.shape = (n, n)
        self.h2 = h * h

    def matvec(self, v):
        """Test helper method."""
        n = self.shape[0]
        return [
            (2 * v[i] - (v[i - 1] if i else 0.0) - (v[i + 1] if i < n - 1 else 0.0))
            / self.h2
            for i in range(n)
        ]

    rmatvec = matvec


class AbsTridiagonalOperator(TridiagonalOperator):
    """The entrywise absolute value ``|tridiag(-1, 2, -1)| / h^2``."""

    def matvec(self, v):
        """Test helper method."""
        n = self.shape[0]
        return [
            (2 * v[i] + (v[i - 1] if i else 0.0) + (v[i + 1] if i < n - 1 else 0.0))
            / self.h2
            for i in range(n)
        ]

    rmatvec = matvec


class IdentityOperator:
    """The identity map on ``R^n``."""

    def __init__(self, n):
        """Store the arguments."""
        self.shape = (n, n)

    def matvec(self, v):
        """Test helper method."""
        return list(v)

    rmatvec = matvec


class SelectOperator:
    """Picks the entries ``indices`` of a vector of length ``n``."""

    def __init__(self, n, indices):
        """Store the arguments."""
        self.shape = (len(indices), n)
        self.indices = indices
        self.n = n

    def matvec(self, v):
        """Test helper method."""
        return [v[i] for i in self.indices]

    def rmatvec(self, w):
        """Test helper method."""
        out = [0.0] * self.n
        for i, value in zip(self.indices, w, strict=True):
            out[i] += value
        return out


def poisson_functional(n, alpha, beta, scaled=False):
    """Return the reduced functional of the 1D Poisson control problem.

    With ``scaled`` the model also gets ``|A|``, so its backward-error scale is
    ``|A||u| + |B||m|`` instead of ``|A u| + |B m|``.
    """
    h = 1.0 / (n + 1)
    s = [math.sin(math.pi * (i + 1) * h) for i in range(n)]
    bands = [-1.0 / (h * h)] * (n - 1)
    solver = TridiagonalFactorization(bands, [2.0 / (h * h)] * n, bands)
    model = affine_residual_model(
        TridiagonalOperator(n, h),
        [[v] for v in s],
        solver=solver,
        absolute_a=AbsTridiagonalOperator(n, h) if scaled else None,
    )
    objective = misfit_objective(
        IdentityOperator(n),
        [beta * v for v in s],
        weights=[h] * n,
        prior_mean=[0.0],
        prior_scale=alpha,
    )
    return ReducedFunctional(model, objective)


def rel(a, b):
    """Return ``|a - b| / max(|b|, tiny)``."""
    return abs(a - b) / max(abs(b), 1e-300)


class WrongGradient:
    """A functional whose gradient is deliberately changed (negative control)."""

    def __init__(self, base, flip=False, scale=1.0):
        """Store the arguments."""
        self.base, self.flip, self.scale = base, flip, scale

    def value(self, m):
        """Test helper method."""
        return self.base.value(m)

    def gradient(self, m):
        """Test helper method."""
        record = self.base.gradient(m)
        sign = -1.0 if self.flip else 1.0
        wrong = tuple(sign * self.scale * g for g in record.gradient)

        class _Record:
            gradient = wrong

        return _Record()


# ---------------------------------------------------------------------------
# MI-37
# ---------------------------------------------------------------------------


class Mi37PoissonControlTests(unittest.TestCase):
    """MI-37: 1D Poisson control, analytic and discrete oracles."""

    def setUp(self):
        """Test helper method."""
        self.fx = oracles.mi_37()
        self.alpha, self.beta = self.fx["alpha"], self.fx["beta"]

    def test_discrete_oracle_on_every_mesh(self):
        """MI-37: value and gradient equal the closed form of the discrete problem."""
        for n in self.fx["mesh_sizes"]:
            functional = poisson_functional(n, self.alpha, self.beta)
            for m in (-2.0, 0.5, 3.0):
                record = functional.gradient([m])
                self.assertTrue(record.converged)
                self.assertLess(
                    rel(record.value, self.fx["discrete_objective"](m, n)), 1e-9
                )
                self.assertLess(
                    rel(record.gradient[0], self.fx["discrete_gradient"](m, n)), 1e-9
                )

    def test_state_is_the_discrete_eigenfunction(self):
        """MI-37: ``u_i = m sin(pi x_i) / lam_h`` (eigenvector of the stencil)."""
        n, m = 31, 2.0
        functional = poisson_functional(n, self.alpha, self.beta)
        u = functional.state([m]).state
        lam = self.fx["discrete_eigenvalue"](n)
        h = 1.0 / (n + 1)
        for i, ui in enumerate(u):
            self.assertAlmostEqual(
                ui, m * math.sin(math.pi * (i + 1) * h) / lam, delta=1e-10
            )

    def test_dense_tiny_solution(self):
        """MI-37: a dense solve written here agrees on a seven-node mesh."""
        n, m = 7, 1.25
        h = 1.0 / (n + 1)
        s = [math.sin(math.pi * (i + 1) * h) for i in range(n)]
        k = [
            [
                (2.0 if i == j else -1.0 if abs(i - j) == 1 else 0.0) / (h * h)
                for j in range(n)
            ]
            for i in range(n)
        ]
        u = gauss_solve(k, [m * v for v in s])
        value = (
            0.5
            * h
            * sum((ui - self.beta * si) ** 2 for ui, si in zip(u, s, strict=True))
        )
        value += 0.5 * self.alpha * m * m
        # Adjoint by the dense transpose: K p = -h (u - beta s).
        p = gauss_solve(
            k, [-h * (ui - self.beta * si) for ui, si in zip(u, s, strict=True)]
        )
        grad = self.alpha * m - sum(si * pi for si, pi in zip(s, p, strict=True))
        record = poisson_functional(n, self.alpha, self.beta).gradient([m])
        self.assertLess(rel(record.value, value), 1e-12)
        self.assertLess(rel(record.gradient[0], grad), 1e-10)

    def test_convergence_order_under_refinement(self):
        """MI-37: error against the analytic problem falls with order two."""
        m = 1.5
        errors_j, errors_g, optima = [], [], []
        for n in self.fx["mesh_sizes"]:
            functional = poisson_functional(n, self.alpha, self.beta)
            record = functional.gradient([m])
            errors_j.append(abs(record.value - self.fx["continuous_objective"](m)))
            errors_g.append(abs(record.gradient[0] - self.fx["continuous_gradient"](m)))
            # J is quadratic in m, so the gradient is affine: one secant step
            # (two gradient evaluations) gives the discrete optimum exactly.
            g0 = functional.gradient([0.0]).gradient[0]
            g1 = functional.gradient([1.0]).gradient[0]
            optima.append(-g0 / (g1 - g0))
            self.assertLess(rel(optima[-1], self.fx["discrete_optimum"](n)), 1e-8)
        for errors in (
            errors_j,
            errors_g,
            [abs(o - self.fx["optimum_float"]) for o in optima],
        ):
            orders = [
                math.log2(a / b) for a, b in zip(errors, errors[1:], strict=False)
            ]
            self.assertEqual(len(orders), 3)
            for order in orders:
                self.assertGreater(order, 1.85)
                self.assertLess(order, 2.15)

    def test_taylor_slope_two_and_negative_controls(self):
        """MI-37: the Taylor test passes; a sign flip and a scale error fail it."""
        functional = poisson_functional(63, self.alpha, self.beta)
        good = taylor_test(functional, [0.7], [1.0])
        self.assertTrue(good.passed)
        self.assertIsNotNone(good.window)
        self.assertGreaterEqual(good.window_points, 4)
        self.assertAlmostEqual(good.slope, 2.0, delta=0.05)
        self.assertLessEqual(good.window[1], good.window[0])
        for bad in (
            WrongGradient(functional, flip=True),
            WrongGradient(functional, scale=1.05),
        ):
            result = taylor_test(bad, [0.7], [1.0])
            self.assertFalse(result.passed)
            self.assertIsNone(result.window)

    def test_tangent_route_agrees_with_the_adjoint(self):
        """MI-37: ``g'dm`` from the adjoint equals the tangent solve."""
        functional = poisson_functional(63, self.alpha, self.beta)
        record = functional.gradient([0.7])
        tangent = functional.directional_derivative([0.7], [2.0]).value
        self.assertLess(rel(2.0 * record.gradient[0], tangent), 1e-10)

    def test_counts_and_cache(self):
        """MI-37: one state and one adjoint solve; hits are counted apart."""
        functional = poisson_functional(31, self.alpha, self.beta)
        functional.value([1.0])
        first = functional.gradient([1.0])
        again = functional.gradient([1.0])
        self.assertEqual(first.gradient, again.gradient)
        self.assertEqual(first.adjoint, again.adjoint)
        counts = functional.counts
        self.assertEqual(counts.state_solves, 1)
        self.assertEqual(counts.adjoint_solves, 1)
        self.assertEqual(counts.cache_misses, 1)
        self.assertEqual(counts.cache_hits, 2)
        self.assertLess(first.adjoint_residual, 1e-12)
        self.assertLess(first.state_residual_norm, 1e-6)


# ---------------------------------------------------------------------------
# MI-38
# ---------------------------------------------------------------------------


class Mi38ThermalInverseTests(unittest.TestCase):
    """MI-38: three-node distributed thermal inverse problem, exact in Fraction."""

    def setUp(self):
        """Test helper method."""
        self.fx = oracles.mi_38()
        self.c = oracles.mat([[1, 0, 0], [0, 0, 1]])
        a = self.fx["A"]
        self.assertEqual(oracles.mat_mul(self.c, oracles.inverse(a)), self.fx["G"])
        model = affine_residual_model(a, oracles.identity(3))
        self.model = model
        self.make = lambda **kw: ReducedFunctional(
            model,
            misfit_objective(
                self.c,
                self.fx["data"],
                weights=[self.fx["noise_precision"]] * 2,
                prior_mean=[Q(0)] * 3,
                **kw,
            ),
        )

    def test_gradient_is_exact_at_any_point(self):
        """MI-38: ``g = H m - G' Gamma_e^-1 y`` as exact Fractions."""
        h, g = self.fx["posterior_precision"], self.fx["G"]
        rhs = tuple(
            self.fx["noise_precision"] * v
            for v in oracles.mat_vec(oracles.transpose(g), self.fx["data"])
        )
        functional = self.make()
        for m in (oracles.vec([1, 2, 3]), oracles.vec([Q(1, 3), 0, Q(-5, 7)])):
            record = functional.gradient(m)
            expected = tuple(
                a - b for a, b in zip(oracles.mat_vec(h, m), rhs, strict=True)
            )
            self.assertEqual(record.gradient, expected)
            self.assertEqual(oracles.mat_vec(self.fx["A"], record.state), m)
            self.assertEqual(record.adjoint_residual, 0)
            self.assertTrue(record.converged)

    def test_map_has_zero_gradient_and_the_oracle_state(self):
        """MI-38: at the exact MAP the gradient vanishes and ``u = A^-1 m``."""
        functional = self.make()
        record = functional.gradient(self.fx["map"])
        self.assertEqual(record.gradient, (0, 0, 0))
        self.assertEqual(record.state, self.fx["state_of_map"])

    def test_value_matches_the_exact_normal_equation_objective(self):
        """MI-38: ``J`` equals the quadratic form of the posterior precision."""
        h, g, y = self.fx["posterior_precision"], self.fx["G"], self.fx["data"]
        gamma = self.fx["noise_precision"]
        m = oracles.vec([Q(1, 2), 1, Q(3, 2)])
        functional = self.make()
        const = gamma * oracles.dot(y, y) / 2
        linear = gamma * oracles.dot(oracles.mat_vec(oracles.transpose(g), y), m)
        expected = oracles.dot(m, oracles.mat_vec(h, m)) / 2 - linear + const
        self.assertEqual(functional.value(m), expected)

    def test_reduced_hessian_gives_the_goal_variance(self):
        """MI-38: gradient differences give ``H``; ``c' H^-1 c`` matches."""
        functional = self.make()
        base = oracles.vec([0, 0, 0])
        g0 = functional.gradient(base).gradient
        columns = []
        for j in range(3):
            e = [Q(int(i == j)) for i in range(3)]
            gj = functional.gradient(e).gradient
            columns.append(tuple(a - b for a, b in zip(gj, g0, strict=True)))
        hessian = oracles.transpose(tuple(columns))
        self.assertEqual(hessian, self.fx["posterior_precision"])
        variance = oracles.dot(self.fx["goal"], oracles.solve(hessian, self.fx["goal"]))
        self.assertEqual(variance, self.fx["goal_variance"])

    def test_identifiability_is_separate_from_solver_success(self):
        """MI-38: without the prior the solves succeed, the Hessian is singular."""
        no_prior = ReducedFunctional(
            self.model,
            misfit_objective(
                self.c, self.fx["data"], weights=[self.fx["noise_precision"]] * 2
            ),
        )
        g0 = no_prior.gradient(oracles.vec([0, 0, 0]))
        self.assertTrue(g0.converged)
        columns = []
        for j in range(3):
            e = [Q(int(i == j)) for i in range(3)]
            gj = no_prior.gradient(e)
            self.assertTrue(gj.converged)
            columns.append(
                tuple(a - b for a, b in zip(gj.gradient, g0.gradient, strict=True))
            )
        hessian = oracles.transpose(tuple(columns))
        self.assertEqual(
            oracles.determinant(hessian),
            self.fx["data_only_normal_matrix_determinant"],
        )
        self.assertEqual(oracles.determinant(hessian), 0)

    def test_tangent_and_adjoint_agree_exactly(self):
        """MI-38: the tangent route equals ``g'dm`` in exact arithmetic."""
        functional = self.make()
        m = oracles.vec([Q(1, 3), 2, Q(-1, 5)])
        dm = oracles.vec([1, -2, Q(1, 2)])
        record = functional.gradient(m)
        self.assertEqual(
            functional.directional_derivative(m, dm).value,
            oracles.dot(record.gradient, dm),
        )

    def test_held_out_node_prediction(self):
        """MI-38: the MAP predicts the node 2 temperature that no sensor saw."""
        a_inv = oracles.inverse(self.fx["A"])
        true_state = oracles.mat_vec(a_inv, self.fx["m_true"])
        u_map = self.make().state(self.fx["map"]).state
        error = u_map[1] - true_state[1]
        self.assertEqual(error, self.fx["state_of_map"][1] - true_state[1])
        # Synthetic validation only: the error is reported and bounded by the
        # size of the state itself, not claimed small.
        self.assertLess(abs(error), abs(true_state[1]))


# ---------------------------------------------------------------------------
# MI-39
# ---------------------------------------------------------------------------


def bar_functional(n_elements, youngs, force, length, **options):
    """Return the compliance functional of a bar with the areas as parameters."""
    h = length / n_elements
    n_free = n_elements + 1 - len(options.get("fixed", (0,)))
    load = [0.0] * (n_free - 1) + [force]

    def stiffness(areas):
        return assemble_bar_stiffness(
            n_elements + 1,
            [(e, e + 1) for e in range(n_elements)],
            [youngs * a / h for a in areas],
            fixed=options.get("fixed", (0,)),
        ).matrix

    def residual(u, m):
        return [k - f for k, f in zip(stiffness(m).matvec(u), load, strict=True)]

    def state_solve(u, m, rhs, transpose):
        k = stiffness(m)
        try:
            return lu_solve(k.to_dense(max_entries=10_000), tuple(rhs))
        except ValueError as exc:  # the dense solver's singular-matrix signal
            raise rf.SingularStateError(str(exc)) from exc

    def state_product(u, m, v, transpose):
        return stiffness(m).matvec(v)

    def jump(vector, e):
        # b_e' v with the fixed node 0 carrying zero displacement.
        left = vector[e - 1] if e >= 1 else 0.0
        return vector[e] - left

    def parameter_transpose_product(u, m, p):
        # R_m[:, e] = (E/h) b_e (b_e' u), so (R_m' p)_e = (E/h)(b_e'u)(b_e'p).
        return [youngs / h * jump(u, e) * jump(p, e) for e in range(n_elements)]

    def parameter_product(u, m, dm):
        out = [0.0] * n_free
        for e in range(n_elements):
            d = youngs / h * jump(u, e) * dm[e]
            out[e] += d
            if e >= 1:
                out[e - 1] -= d
        return out

    model = ResidualModel(
        state_size=n_free,
        parameter_size=n_elements,
        residual=residual,
        state_solve=state_solve,
        state_product=state_product,
        parameter_transpose_product=parameter_transpose_product,
        parameter_product=parameter_product,
        name="static bar",
    )
    objective = StateObjective(
        value=lambda u, m: sum(f * x for f, x in zip(load, u, strict=True)),
        state_gradient=lambda u, m: list(load),
    )
    return ReducedFunctional(model, objective)


class Mi39StaticBarTests(unittest.TestCase):
    """MI-39: static bar with an end load against the hand formulas."""

    def setUp(self):
        """Test helper method."""
        self.fx = oracles.mi_39()
        self.args = (4, float(self.fx["E"]), float(self.fx["F"]), float(self.fx["L"]))
        self.areas = [float(a) for a in self.fx["areas"]]

    def test_state_compliance_and_gradient(self):
        """MI-39: displacements, compliance and ``dQ/dA_e = -F^2 h/(E A_e^2)``."""
        functional = bar_functional(*self.args)
        record = functional.gradient(self.areas)
        self.assertTrue(record.converged)
        for got, want in zip(record.state, self.fx["displacements"], strict=True):
            self.assertLess(rel(got, float(want)), 1e-12)
        self.assertLess(rel(record.value, float(self.fx["compliance"])), 1e-12)
        for got, want in zip(
            record.gradient, self.fx["compliance_gradient"], strict=True
        ):
            self.assertLess(rel(got, float(want)), 1e-11)
        self.assertLess(record.adjoint_residual, 1e-13)

    def test_newton_converges_in_one_iteration_on_a_linear_state(self):
        """MI-39: the built-in Newton solver is exact on a linear residual."""
        functional = bar_functional(*self.args)
        result = functional.state(self.areas)
        self.assertEqual(result.status, "converged")
        self.assertLessEqual(result.iterations, 2)
        self.assertLessEqual(result.linear_solves, 2)

    def test_one_element_equals_the_continuous_formula(self):
        """MI-39: one element reproduces ``F^2 L/(E A)`` and ``-F^2 L/(E A^2)``."""
        e, f, length = self.args[1:]
        functional = bar_functional(1, e, f, length)
        for area in (0.5, 1.0, 3.0):
            record = functional.gradient([area])
            self.assertLess(
                rel(
                    record.state[0], float(self.fx["continuous_tip_displacement"](area))
                ),
                1e-12,
            )
            self.assertLess(rel(record.value, f * f * length / (e * area)), 1e-12)
            self.assertLess(
                rel(
                    record.gradient[0],
                    float(self.fx["continuous_compliance_derivative"](area)),
                ),
                1e-12,
            )

    def test_taylor_and_tangent(self):
        """MI-39: slope two over a window; tangent route equals the adjoint."""
        functional = bar_functional(*self.args)
        direction = [0.1, -0.05, 0.2, 0.05]
        result = taylor_test(functional, self.areas, direction, step=0.25)
        self.assertTrue(result.passed)
        record = functional.gradient(self.areas)
        tangent = functional.directional_derivative(self.areas, direction).value
        expected = sum(g * d for g, d in zip(record.gradient, direction, strict=True))
        self.assertLess(rel(tangent, expected), 1e-11)

    def test_nonpositive_area_is_an_input_error(self):
        """MI-39: a nonpositive area raises from the assembly and propagates."""
        functional = bar_functional(*self.args)
        with self.assertRaises(ValueError):
            functional.state([1.0, -2.0, 1.0, 1.0])
        self.assertEqual(functional.counts.state_solves, 1)

    def test_free_free_bar_is_singular_never_converged(self):
        """MI-39: without a fixed end the state solve reports ``singular``."""
        functional = bar_functional(2, 1.0, 1.0, 1.0, fixed=())
        result = functional.state([1.0, 1.0])
        self.assertEqual(result.status, "singular")
        self.assertFalse(result.converged)
        with self.assertRaises(StateSolveError):
            functional.value([1.0, 1.0])


# ---------------------------------------------------------------------------
# MI-40
# ---------------------------------------------------------------------------


def rk4_factor(a, h):
    """Return the RK4 factor ``sum_j (-a h)^j / j!`` for ``j = 0..4``."""
    w = -a * h
    return 1 + w + w**2 / 2 + w**3 / 6 + w**4 / 24


def rk4_factor_derivative(a, h):
    """Return ``d r / d a``, the polynomial differentiated by hand."""
    w = -a * h
    return -h * (1 + w + w**2 / 2 + w**3 / 6)


def decay_residual_functional(x0, h, steps, observed, data):
    """Return the residual-model functional of the RK4 decay scheme.

    States ``u_k = x_k`` for ``k = 1..N``; ``R_k = u_k - r(a) u_(k-1)``.
    """

    def previous(u):
        return [x0, *u[:-1]]

    def residual(u, m):
        r = rk4_factor(m[0], h)
        return [uk - r * up for uk, up in zip(u, previous(u), strict=True)]

    def state_solve(u, m, rhs, transpose):
        r = rk4_factor(m[0], h)
        z = [0.0] * steps
        if not transpose:
            for k in range(steps):
                z[k] = rhs[k] + (r * z[k - 1] if k else 0.0)
        else:
            for k in range(steps - 1, -1, -1):
                z[k] = rhs[k] + (r * z[k + 1] if k < steps - 1 else 0.0)
        return z

    def state_product(u, m, v, transpose):
        r = rk4_factor(m[0], h)
        if not transpose:
            return [v[k] - (r * v[k - 1] if k else 0.0) for k in range(steps)]
        return [v[k] - (r * v[k + 1] if k < steps - 1 else 0.0) for k in range(steps)]

    def parameter_transpose_product(u, m, p):
        dr = rk4_factor_derivative(m[0], h)
        return [-dr * sum(pk * up for pk, up in zip(p, previous(u), strict=True))]

    def parameter_product(u, m, dm):
        dr = rk4_factor_derivative(m[0], h)
        return [-dr * up * dm[0] for up in previous(u)]

    model = ResidualModel(
        state_size=steps,
        parameter_size=1,
        residual=residual,
        state_solve=state_solve,
        state_product=state_product,
        parameter_transpose_product=parameter_transpose_product,
        parameter_product=parameter_product,
        name="rk4 decay",
    )
    objective = misfit_objective(SelectOperator(steps, [k - 1 for k in observed]), data)
    return ReducedFunctional(model, objective)


def decay_rk4_functional(x0, observations, h, steps, **extra):
    """Return the RK4 adapter for ``x' = -a x``."""
    return Rk4ReducedFunctional(
        lambda t, x, th: [-th[0] * x[0]],
        x0 if callable(x0) else [x0],
        step=h,
        steps=steps,
        observations=observations,
        **extra,
    )


class Mi40OdeIdentificationTests(unittest.TestCase):
    """MI-40: ``x' = -a x`` with fixed-step RK4."""

    def setUp(self):
        """Test helper method."""
        self.fx = oracles.mi_40()
        self.x0, self.a = float(self.fx["x0"]), float(self.fx["a"])
        self.h, self.steps = float(self.fx["h"]), self.fx["steps"]
        self.observed = self.fx["observed_steps"]
        self.data = [float(v) for v in self.fx["data"]]
        self.obs = {k: [y] for k, y in zip(self.observed, self.data, strict=True)}

    def test_residual_model_equals_the_exact_discrete_gradient(self):
        """MI-40: the adjoint of the scheme gives the exact discrete gradient."""
        functional = decay_residual_functional(
            self.x0, self.h, self.steps, self.observed, self.data
        )
        record = functional.gradient([self.a])
        self.assertTrue(record.converged)
        self.assertLess(rel(record.value, float(self.fx["objective"])), 1e-13)
        self.assertLess(rel(record.gradient[0], float(self.fx["gradient"])), 1e-12)
        for k, x in enumerate(record.state, start=1):
            self.assertLess(rel(x, float(self.fx["state"](k))), 1e-13)
        # The tangent route reaches the same number from the forward products.
        tangent = functional.directional_derivative([self.a], [1.0]).value
        self.assertLess(rel(tangent, float(self.fx["gradient"])), 1e-12)

    def test_rk4_adapter_equals_the_exact_discrete_gradient(self):
        """MI-40: the wrapped RK4 adjoint sweep matches the exact map derivative."""
        functional = decay_rk4_functional(self.x0, self.obs, self.h, self.steps)
        record = functional.gradient([self.a])
        self.assertEqual(record.method, "rk4_adjoint")
        self.assertLess(rel(record.value, float(self.fx["objective"])), 1e-13)
        self.assertLess(rel(record.gradient[0], float(self.fx["gradient"])), 1e-12)
        self.assertLess(rel(record.state[0], float(self.fx["state"](8))), 1e-13)

    def test_discrete_gradient_tends_to_the_continuous_one_with_order_four(self):
        """MI-40: the gap to ``dJ/da`` of the exact flow shrinks like ``h^4``."""
        times = [k * self.h for k in self.observed]
        y = dict(zip(times, self.data, strict=True))

        def continuous(a):
            total = 0.0
            for t, yt in y.items():
                x = self.x0 * math.exp(-a * t)
                total += (x - yt) * (-t * x)
            return total

        gaps = []
        for level in range(5):
            h = self.h / 2**level
            scale = 2**level
            observations = {
                k * scale: [yy] for k, yy in zip(self.observed, self.data, strict=True)
            }
            functional = decay_rk4_functional(
                self.x0, observations, h, self.steps * scale
            )
            gaps.append(
                abs(functional.gradient([self.a]).gradient[0] - continuous(self.a))
            )
        orders = [math.log2(p / q) for p, q in zip(gaps, gaps[1:], strict=False)]
        for order in orders:
            self.assertGreater(order, 3.5)
            self.assertLess(order, 4.5)
        self.assertLess(gaps[-1], gaps[0] / 1000.0)

    def test_missing_observations_use_only_the_observed_index(self):
        """MI-40: one observation at step 4 gives ``(x_4 - y) dx_4/da``."""
        fx = self.fx
        functional = decay_rk4_functional(
            self.x0, {4: [self.data[1]]}, self.h, self.steps
        )
        record = functional.gradient([self.a])
        expected = (fx["state"](4) - fx["data"][1]) * fx["state_derivative"](4)
        self.assertLess(rel(record.gradient[0], float(expected)), 1e-12)

    def test_initial_state_depending_on_the_parameter(self):
        """MI-40: ``x_0 = (4/3) a`` adds ``(4/3) r^k`` to the state derivative."""
        fx = self.fx
        functional = decay_rk4_functional(
            lambda th: [4.0 / 3.0 * th[0]],
            self.obs,
            self.h,
            self.steps,
            initial_sensitivity=lambda th: [[4.0 / 3.0]],
        )
        record = functional.gradient([self.a])
        r = fx["rk4_factor"]
        expected = sum(
            (
                (fx["state"](k) - y) * (Q(4, 3) * r**k + fx["state_derivative"](k))
                for k, y in zip(fx["observed_steps"], fx["data"], strict=True)
            ),
            Q(0),
        )
        self.assertLess(rel(record.gradient[0], float(expected)), 1e-12)

    def test_checkpoint_interval_does_not_change_a_bit(self):
        """MI-40: every checkpoint interval gives the same gradient bits."""
        reference = decay_rk4_functional(
            self.x0, self.obs, self.h, self.steps
        ).gradient([self.a])
        for interval in (2, 3, 5, 8, 20):
            functional = decay_rk4_functional(
                self.x0, self.obs, self.h, self.steps, checkpoint_interval=interval
            )
            record = functional.gradient([self.a])
            self.assertEqual(repr(record.gradient), repr(reference.gradient))
            self.assertEqual(repr(record.value), repr(reference.value))
        self.assertGreater(functional.recomputed_steps, 0)

    def test_direct_dependence_of_the_goal_on_the_parameter(self):
        """MI-40: a term ``(lam/2)(a - a0)^2`` adds ``lam (a - a0)`` exactly."""
        lam, a0 = 0.75, 1.0
        base = decay_rk4_functional(self.x0, self.obs, self.h, self.steps)
        plus = decay_rk4_functional(
            self.x0,
            self.obs,
            self.h,
            self.steps,
            terminal_cost=lambda x, th: 0.5 * lam * (th[0] - a0) * (th[0] - a0),
        )
        g0 = base.gradient([self.a])
        g1 = plus.gradient([self.a])
        self.assertAlmostEqual(
            g1.gradient[0] - g0.gradient[0], lam * (self.a - a0), delta=1e-12
        )
        self.assertAlmostEqual(
            g1.value - g0.value, 0.5 * lam * (self.a - a0) ** 2, delta=1e-13
        )

    def test_taylor_slope_two(self):
        """MI-40: the discrete gradient passes the Taylor test."""
        functional = decay_rk4_functional(self.x0, self.obs, self.h, self.steps)
        result = taylor_test(functional, [self.a], [1.0], step=0.25)
        self.assertTrue(result.passed)
        self.assertAlmostEqual(result.slope, 2.0, delta=0.1)
        residual_route = decay_residual_functional(
            self.x0, self.h, self.steps, self.observed, self.data
        )
        self.assertTrue(taylor_test(residual_route, [self.a], [1.0], step=0.25).passed)

    def test_held_out_synthetic_times(self):
        """MI-40: a fit on early times predicts held-out times (synthetic only)."""
        a_true, steps = 1.2, 16
        truth = [self.x0 * rk4_factor(a_true, self.h) ** k for k in range(steps + 1)]
        train = {k: [truth[k]] for k in (2, 4, 6, 8)}
        functional = decay_rk4_functional(self.x0, train, self.h, steps)
        # Secant iteration on the reduced gradient (a scalar parameter).
        a_prev, a_now = 0.5, 2.0
        g_prev = functional.gradient([a_prev]).gradient[0]
        for _ in range(40):
            g_now = functional.gradient([a_now]).gradient[0]
            if g_now == g_prev:
                break
            a_next = a_now - g_now * (a_now - a_prev) / (g_now - g_prev)
            a_prev, g_prev, a_now = a_now, g_now, a_next
            if abs(a_now - a_prev) < 1e-13:
                break
        self.assertAlmostEqual(a_now, a_true, delta=1e-8)
        for k in (10, 12, 16):  # held-out grid indices
            predicted = self.x0 * rk4_factor(a_now, self.h) ** k
            self.assertAlmostEqual(predicted, truth[k], delta=1e-7)


# ---------------------------------------------------------------------------
# Cache, failure semantics and wrappers
# ---------------------------------------------------------------------------


def scalar_cubic_functional(data):
    """Return ``R(u, m) = u^3 + u - m`` with a nonlinear state (Newton path)."""
    model = ResidualModel(
        state_size=1,
        parameter_size=1,
        residual=lambda u, m: [u[0] ** 3 + u[0] - m[0]],
        state_solve=lambda u, m, rhs, transpose: [rhs[0] / (3 * u[0] ** 2 + 1)],
        state_product=lambda u, m, v, transpose: [(3 * u[0] ** 2 + 1) * v[0]],
        parameter_transpose_product=lambda u, m, p: [-p[0]],
        parameter_product=lambda u, m, dm: [-dm[0]],
        name="cubic",
    )
    objective = StateObjective(
        value=lambda u, m: 0.5 * (u[0] - data) ** 2,
        state_gradient=lambda u, m: [u[0] - data],
    )
    return ReducedFunctional(model, objective)


class CacheTests(unittest.TestCase):
    """The cache is keyed on the parameter vector and the model version."""

    def test_a_state_is_never_reused_for_another_parameter(self):
        """A different ``m`` (even one ulp away) solves again; same bits come back."""
        f = scalar_cubic_functional(0.3)
        v1 = f.value([2.0])
        v2 = f.value([math.nextafter(2.0, 3.0)])
        self.assertEqual(f.counts.state_solves, 2)
        self.assertNotEqual(v1, v2)
        v1_again = f.value([2.0])
        self.assertEqual(f.counts.state_solves, 3)
        self.assertEqual(repr(v1), repr(v1_again))
        fresh = scalar_cubic_functional(0.3)
        self.assertEqual(repr(fresh.value([2.0])), repr(v1))

    def test_model_version_and_invalidate_force_a_new_solve(self):
        """A change behind the callbacks is seen only after a bump or invalidate."""
        coef = [2.0]
        model = ResidualModel(
            state_size=1,
            parameter_size=1,
            residual=lambda u, m: [coef[0] * u[0] - m[0]],
            state_solve=lambda u, m, rhs, transpose: [rhs[0] / coef[0]],
            state_product=lambda u, m, v, transpose: [coef[0] * v[0]],
            parameter_transpose_product=lambda u, m, p: [-p[0]],
            solve_state=lambda m, start: [m[0] / coef[0]],
        )
        f = ReducedFunctional(
            model, StateObjective(lambda u, m: u[0], lambda u, m: [1.0])
        )
        self.assertEqual(f.value([2.0]), 1.0)
        coef[0] = 4.0
        # The cached state is reused: a change behind the callbacks is invisible.
        self.assertEqual(f.value([2.0]), 1.0)
        f.model_version += 1
        self.assertEqual(f.value([2.0]), 0.5)
        coef[0] = 8.0
        f.invalidate()
        self.assertEqual(f.value([2.0]), 0.25)

    def test_invalid_parameters_are_refused(self):
        """Wrong length, NaN, bool and strings raise before any solve."""
        f = scalar_cubic_functional(0.0)
        for bad in ([], [1.0, 2.0], [math.nan], [math.inf], [True], "a"):
            with self.assertRaises((ValueError, TypeError)):
                f.value(bad)
        self.assertEqual(f.counts.state_solves, 0)


class NewtonAndFailureTests(unittest.TestCase):
    """A nonlinear state, and every failure state is reported, never success."""

    def test_nonlinear_state_gradient_by_central_difference(self):
        """Newton state, adjoint gradient against a central difference."""
        f = scalar_cubic_functional(0.3)
        for m in (-3.0, 0.2, 5.0):
            record = f.gradient([m])
            self.assertTrue(record.converged)
            d = 1e-6
            fd = (f.value([m + d]) - f.value([m - d])) / (2 * d)
            self.assertAlmostEqual(record.gradient[0], fd, delta=1e-8)
            # u^3 + u = m: the exact derivative du/dm = 1 / (3 u^2 + 1).
            u = record.state[0]
            self.assertAlmostEqual(
                record.gradient[0], (u - 0.3) / (3 * u * u + 1), delta=1e-12
            )
        self.assertTrue(taylor_test(f, [1.0], [1.0], step=0.5).passed)

    def test_iteration_limit_is_not_success(self):
        """One Newton step is not enough: ``max_iterations`` and a refusal."""
        f = scalar_cubic_functional(0.3)
        g = ReducedFunctional(f.model, f.objective, max_newton_iterations=1)
        result = g.state([50.0])
        self.assertEqual(result.status, "max_iterations")
        self.assertFalse(result.converged)
        with self.assertRaises(StateSolveError) as caught:
            g.value([50.0])
        self.assertIs(caught.exception.result.converged, False)
        with self.assertRaises(StateSolveError):
            g.gradient([50.0])

    def test_nonfinite_residual_is_reported(self):
        """A residual that returns NaN gives ``nonfinite``."""
        model = ResidualModel(
            state_size=1,
            parameter_size=1,
            residual=lambda u, m: [math.nan],
            state_solve=lambda u, m, r, t: [1.0],
            state_product=lambda u, m, v, t: [v[0]],
            parameter_transpose_product=lambda u, m, p: [p[0]],
        )
        f = ReducedFunctional(
            model, StateObjective(lambda u, m: u[0], lambda u, m: [1.0])
        )
        self.assertEqual(f.state([1.0]).status, "nonfinite")

    def test_singular_state_matrix_is_reported(self):
        """A singular ``R_u`` gives ``singular`` on both solver paths."""
        with self.assertRaises(ZeroDivisionError):
            affine_residual_model([[1.0, 2.0], [2.0, 4.0]], [[1.0], [1.0]])
        singular = ResidualModel(
            state_size=1,
            parameter_size=1,
            residual=lambda u, m: [0.0 * u[0] - m[0]],
            state_solve=lambda u, m, r, t: (_ for _ in ()).throw(ZeroDivisionError()),
            state_product=lambda u, m, v, t: [0.0],
            parameter_transpose_product=lambda u, m, p: [-p[0]],
        )
        f = ReducedFunctional(
            singular, StateObjective(lambda u, m: u[0], lambda u, m: [1.0])
        )
        result = f.state([1.0])
        self.assertEqual(result.status, "singular")
        self.assertFalse(result.converged)

    def test_a_user_solver_is_verified_not_trusted(self):
        """A solver that returns a wrong state is ``stagnation``; claims are checked."""
        base = affine_residual_model([[2.0]], [[1.0]])

        cheating = _replace(base, solve_state=lambda m, start: [999.0])
        f = ReducedFunctional(
            cheating, StateObjective(lambda u, m: u[0], lambda u, m: [1.0])
        )
        self.assertEqual(f.state([2.0]).status, "stagnation")
        honest_but_failed = _replace(
            base,
            solve_state=lambda m, s: StateSolveResult(
                (m[0] / 2,), 0.0, 1.0, 1e-10, 3, 0, "max_iterations", False, "x"
            ),
        )
        g = ReducedFunctional(
            honest_but_failed, StateObjective(lambda u, m: u[0], lambda u, m: [1.0])
        )
        self.assertEqual(g.state([2.0]).status, "max_iterations")
        with self.assertRaises(StateSolveError):
            g.value([2.0])

    def test_a_wrong_transpose_is_caught_by_the_adjoint_residual(self):
        """MI-05 style: an adjoint solve that ignores the transpose is refused."""
        a = [[2.0, 1.0], [0.0, 3.0]]  # nonsymmetric
        base = affine_residual_model(a, [[1.0], [1.0]])
        broken = _replace(
            base,
            state_solve=lambda u, m, rhs, transpose: base.state_solve(u, m, rhs, False),
        )
        objective = StateObjective(
            value=lambda u, m: u[0] + 2 * u[1],
            state_gradient=lambda u, m: [1.0, 2.0],
        )
        good = ReducedFunctional(base, objective).gradient([1.0])
        bad = ReducedFunctional(broken, objective).gradient([1.0])
        self.assertTrue(good.converged)
        self.assertEqual(bad.status, "stagnation")
        self.assertFalse(bad.converged)
        self.assertGreater(bad.adjoint_residual, 0.1)
        # Hand check of the good gradient: u = A^-1 (1, 1), p = -A^-T (1, 2).
        self.assertAlmostEqual(good.gradient[0], -(good.adjoint[0] + good.adjoint[1]))

    def test_the_gradient_without_the_direct_term_fails_the_taylor_test(self):
        """Negative control: dropping ``Q_m`` is detected."""
        model = affine_residual_model([[2.0]], [[1.0]])
        full = StateObjective(
            value=lambda u, m: 0.5 * (u[0] - 1) ** 2 + 0.5 * m[0] ** 2,
            state_gradient=lambda u, m: [u[0] - 1],
            parameter_gradient=lambda u, m: [m[0]],
        )
        missing = StateObjective(full.value, full.state_gradient)
        self.assertTrue(
            taylor_test(ReducedFunctional(model, full), [1.0], [1.0]).passed
        )
        self.assertFalse(
            taylor_test(ReducedFunctional(model, missing), [1.0], [1.0]).passed
        )

    def test_affine_goal_is_reported_as_exact(self):
        """A goal that is affine along the direction has no second-order term."""
        model = affine_residual_model([[2.0]], [[1.0]])
        objective = StateObjective(lambda u, m: 3 * u[0], lambda u, m: [3.0])
        result = taylor_test(ReducedFunctional(model, objective), [1.0], [1.0])
        self.assertTrue(result.exact)
        self.assertTrue(result.passed)
        self.assertIsNone(result.window)


def _replace(model, **changes):
    """Return a copy of a frozen model with some fields replaced."""
    import dataclasses

    return dataclasses.replace(model, **changes)


class ForwardMapAdapterTests(unittest.TestCase):
    """The adapter over :class:`EllipticDiffusion1D` (value and vjp)."""

    def test_gradient_cache_counts_and_taylor(self):
        """Central differences, one forward and one adjoint solve per point."""
        model = EllipticDiffusion1D(12, sensors=[0.2, 0.5, 0.8], source=1.0)
        x_true = [0.1 * math.sin(i) for i in range(12)]
        data = [v + 0.01 * (j - 1) for j, v in enumerate(model.value(x_true))]
        functional = ForwardMapFunctional(
            model, data, 0.05, regularization=0.1, reference=[0.0] * 12
        )
        x = [0.05 * i - 0.2 for i in range(12)]
        record = functional.gradient(x)
        self.assertEqual(record.method, "forward_map_vjp")
        for j in (0, 5, 11):
            e = [0.0] * 12
            e[j] = 1e-6
            plus = functional.value([a + b for a, b in zip(x, e, strict=True)])
            minus = functional.value([a - b for a, b in zip(x, e, strict=True)])
            self.assertAlmostEqual(
                record.gradient[j], (plus - minus) / 2e-6, delta=1e-5
            )
        functional2 = ForwardMapFunctional(
            model, data, 0.05, regularization=0.1, reference=[0.0] * 12
        )
        functional2.value(x)
        functional2.gradient(x)
        self.assertEqual(functional2.counts.state_solves, 1)
        self.assertEqual(functional2.counts.adjoint_solves, 1)
        self.assertEqual(functional2.counts.cache_hits, 1)
        self.assertTrue(taylor_test(functional, x, [1.0] * 12, step=0.5).passed)

    def test_bad_arguments(self):
        """Nonpositive noise and negative regularization are refused."""
        model = EllipticDiffusion1D(4, sensors=[0.5], source=1.0)
        with self.assertRaises(ValueError):
            ForwardMapFunctional(model, [0.0], 0.0)
        with self.assertRaises(ValueError):
            ForwardMapFunctional(model, [0.0], 1.0, regularization=-1.0)


class TaylorHelperTests(unittest.TestCase):
    """The helper reports its window and refuses bad options."""

    def test_report_fields(self):
        """Steps halve, the window lies inside them and slopes are logged."""
        f = scalar_cubic_functional(0.3)
        result = taylor_test(f, [1.0], [1.0], step=0.5, levels=8)
        self.assertEqual(len(result.steps), 8)
        self.assertEqual(result.steps[1] * 2, result.steps[0])
        self.assertEqual(len(result.slopes), 7)
        self.assertIn(result.window[0], result.steps)
        self.assertIn(result.window[1], result.steps)
        self.assertEqual(result.tolerance, 0.25)

    def test_bad_options(self):
        """Zero direction, small level count and a bad step raise."""
        f = scalar_cubic_functional(0.3)
        for kwargs in (
            {"direction": [0.0]},
            {"direction": [1.0], "levels": 2},
            {"direction": [1.0], "step": -1.0},
            {"direction": [1.0], "tolerance": 0.0},
            {"direction": [1.0], "min_points": 2},
        ):
            direction = kwargs.pop("direction")
            with self.assertRaises(ValueError):
                taylor_test(f, [1.0], direction, **kwargs)


class FixedFunctional:
    """A scalar functional with a claimed gradient (negative-control helper)."""

    def __init__(self, value, claimed, converged=True):
        """Store the value function, the claimed slope and the record flag."""
        self._value, self._claimed, self._converged = value, claimed, converged

    def value(self, m):
        """Test helper method."""
        return self._value(m[0])

    def gradient(self, m):
        """Test helper method."""

        class _Record:
            pass

        record = _Record()
        record.gradient = (self._claimed,)
        record.converged = self._converged
        return record


def _scalar_model(**changes):
    """Return ``R(u, m) = 2 u - m`` as a plain model (no solve_state)."""
    model = ResidualModel(
        state_size=1,
        parameter_size=1,
        residual=lambda u, m: [2 * u[0] - m[0]],
        state_solve=lambda u, m, rhs, transpose: [rhs[0] / 2],
        state_product=lambda u, m, v, transpose: [2 * v[0]],
        parameter_transpose_product=lambda u, m, p: [-p[0]],
        parameter_product=lambda u, m, dm: [-dm[0]],
    )
    return _replace(model, **changes)


GOAL = StateObjective(lambda u, m: u[0], lambda u, m: [1.0])


class StateAcceptanceTests(unittest.TestCase):
    """D1, D2: the acceptance scale and the non-finite starting residual."""

    def test_exact_solve_on_a_very_fine_mesh_is_accepted(self):
        """MI-37 at n = 4095: the backward-error scale accepts the exact state."""
        fx = oracles.mi_37()
        n, m = 4095, 1.5
        functional = poisson_functional(n, fx["alpha"], fx["beta"], scaled=True)
        result = functional.state([m])
        self.assertEqual(result.status, "converged")
        h = 1.0 / (n + 1)
        lam = fx["discrete_eigenvalue"](n)
        u = result.state
        discrete = max(
            abs(ui - m * math.sin(math.pi * (i + 1) * h) / lam)
            for i, ui in enumerate(u)
        )
        self.assertLess(discrete, 1e-11)
        # State convergence to the analytic m sin(pi x) / pi^2 is O(h^2).
        analytic = max(
            abs(ui - m * math.sin(math.pi * (i + 1) * h) / math.pi**2)
            for i, ui in enumerate(u)
        )
        self.assertLess(analytic, 2e-8)
        record = functional.gradient([m])
        self.assertTrue(record.converged)
        self.assertLess(rel(record.value, fx["discrete_objective"](m, n)), 1e-8)
        self.assertLess(rel(record.gradient[0], fx["discrete_gradient"](m, n)), 1e-7)

    def test_the_default_scale_of_an_operator_is_the_documented_limit(self):
        """Without ``|A|`` the scale is ``|A u|``: the fine mesh is refused."""
        fx = oracles.mi_37()
        functional = poisson_functional(4095, fx["alpha"], fx["beta"])
        self.assertEqual(functional.state([1.5]).status, "stagnation")

    def test_state_error_falls_with_order_two_on_the_scaled_meshes(self):
        """State convergence against ``m sin(pi x) / pi^2`` on three meshes."""
        fx = oracles.mi_37()
        errors = []
        for n in (63, 255, 1023):
            h = 1.0 / (n + 1)
            u = poisson_functional(n, fx["alpha"], fx["beta"], True).state([1.0]).state
            errors.append(
                max(
                    abs(ui - math.sin(math.pi * (i + 1) * h) / math.pi**2)
                    for i, ui in enumerate(u)
                )
            )
        for a, b in zip(errors, errors[1:], strict=False):
            self.assertGreater(math.log2(a / b), 3.8)  # a factor 4 per mesh: 2 each
            self.assertLess(math.log2(a / b), 4.2)

    def test_dense_affine_model_has_a_row_sum_scale(self):
        """``residual_scale`` of dense rows is ``| |A||u| + |B||m| + |c| |_inf``."""
        model = affine_residual_model(
            [[2.0, -1.0], [-1.0, 3.0]], [[1.0], [-4.0]], constant=[0.5, -0.5]
        )
        scale = model.residual_scale((1.0, -2.0), (3.0,))
        self.assertEqual(scale, max(2 + 2 + 3 + 0.5, 1 + 6 + 12 + 0.5))

    def test_a_model_scale_is_used_by_the_newton_path(self):
        """A nonlinear model supplies its own scale; the result reports it."""
        model = ResidualModel(
            state_size=1,
            parameter_size=1,
            residual=lambda u, m: [u[0] ** 3 + u[0] - m[0]],
            state_solve=lambda u, m, rhs, transpose: [rhs[0] / (3 * u[0] ** 2 + 1)],
            state_product=lambda u, m, v, transpose: [(3 * u[0] ** 2 + 1) * v[0]],
            parameter_transpose_product=lambda u, m, p: [-p[0]],
            residual_scale=lambda u, m: abs(u[0]) ** 3 + abs(u[0]) + abs(m[0]),
        )
        result = ReducedFunctional(model, GOAL).state([50.0])
        self.assertEqual(result.status, "converged")
        u = result.state[0]
        self.assertEqual(result.residual_scale, abs(u) ** 3 + abs(u) + 50.0)
        bad = _replace(model, residual_scale=lambda u, m: math.nan)
        with self.assertRaises(ValueError):
            ReducedFunctional(bad, GOAL).state([50.0])

    def test_an_infinite_start_residual_never_accepts_a_wrong_state(self):
        """A user solver that returns 999 is refused, not accepted against inf."""
        model = _scalar_model(
            residual=lambda u, m: [math.inf if u[0] == 0 else 2 * u[0] - m[0]],
            solve_state=lambda m, start: [999.0],
        )
        result = ReducedFunctional(model, GOAL).state([2.0])
        self.assertEqual(result.status, "nonfinite")
        self.assertFalse(result.converged)

    def test_a_pole_at_the_start_is_a_status_not_a_crash(self):
        """``R = 1/u - m`` with a correct solver: refused at ``u = 0``, fixable."""
        model = ResidualModel(
            state_size=1,
            parameter_size=1,
            residual=lambda u, m: [1.0 / u[0] - m[0]],
            state_solve=lambda u, m, rhs, transpose: [-(u[0] ** 2) * rhs[0]],
            state_product=lambda u, m, v, transpose: [-v[0] / u[0] ** 2],
            parameter_transpose_product=lambda u, m, p: [-p[0]],
            solve_state=lambda m, start: [1.0 / m[0]],
        )
        result = ReducedFunctional(model, GOAL).state([4.0])
        self.assertEqual(result.status, "nonfinite")
        for fixed in (
            _replace(model, initial_state=[1.0]),
            _replace(model, residual_scale=lambda u, m: 1.0 / abs(u[0]) + abs(m[0])),
        ):
            result = ReducedFunctional(fixed, GOAL).state([4.0])
            self.assertEqual(result.status, "converged")
            self.assertEqual(result.state, (0.25,))


class TaylorOutcomeTests(unittest.TestCase):
    """D3: an unresolvable remainder and a refused record never pass."""

    def test_a_goal_that_hides_every_change_is_unresolved(self):
        """``J = 1e16 + m`` with a wrong slope 2 (true 1) does not pass."""
        for claimed in (2.0, 1.0):
            result = taylor_test(
                FixedFunctional(lambda m: 1e16 + m, claimed), [0.0], [1.0]
            )
            self.assertEqual(result.outcome, "unresolved")
            self.assertFalse(result.passed)
            self.assertFalse(result.exact)

    def test_a_large_constant_with_a_curved_goal_is_unresolved(self):
        """``J = 1e14 + m + m^2/2`` with slope 1.5 (true 1) at ``h = 1e-3``."""
        result = taylor_test(
            FixedFunctional(lambda m: 1e14 + m + m * m / 2, 1.5),
            [0.0],
            [1.0],
            step=1e-3,
        )
        self.assertEqual(result.outcome, "unresolved")
        self.assertFalse(result.passed)

    def test_a_resolved_wrong_slope_still_fails_and_a_right_one_is_exact(self):
        """With ``J = m`` the change is resolved: wrong fails, right is exact."""
        wrong = taylor_test(FixedFunctional(lambda m: 3.0 * m, 2.0), [1.0], [1.0])
        right = taylor_test(FixedFunctional(lambda m: 3.0 * m, 3.0), [1.0], [1.0])
        self.assertEqual(wrong.outcome, "failed")
        self.assertFalse(wrong.passed)
        self.assertEqual(right.outcome, "exact")
        self.assertTrue(right.passed)

    def test_a_gradient_record_that_is_not_converged_is_refused(self):
        """A record flagged not converged fails even when the slopes are right."""
        good = scalar_cubic_functional(0.3)
        self.assertEqual(taylor_test(good, [1.0], [1.0], step=0.5).outcome, "slope_two")
        refused = taylor_test(
            FixedFunctional(lambda m: m * m, 2.0, converged=False), [1.0], [1.0]
        )
        self.assertEqual(refused.outcome, "refused")
        self.assertFalse(refused.passed)
        self.assertFalse(refused.gradient_converged)

    def test_a_stagnated_adjoint_record_is_refused(self):
        """A real refused record (broken transpose) does not pass the helper."""
        base = affine_residual_model([[2.0, 1.0], [0.0, 3.0]], [[1.0], [1.0]])
        broken = _replace(
            base,
            state_solve=lambda u, m, rhs, transpose: base.state_solve(u, m, rhs, False),
        )
        objective = StateObjective(
            lambda u, m: u[0] ** 2 + 2 * u[1] ** 2, lambda u, m: [2 * u[0], 4 * u[1]]
        )
        result = taylor_test(ReducedFunctional(broken, objective), [1.0], [1.0])
        self.assertEqual(result.outcome, "refused")
        self.assertFalse(result.passed)


class TangentCheckTests(unittest.TestCase):
    """D4: the tangent solve is verified by its own residual."""

    def setUp(self):
        """Build a nonsymmetric affine model with a broken plain solve."""
        self.base = affine_residual_model([[2.0, 1.0], [0.0, 3.0]], [[1.0], [1.0]])
        self.objective = StateObjective(
            lambda u, m: u[0] + 2 * u[1], lambda u, m: [1.0, 2.0]
        )

    def test_a_correct_tangent_solve_is_converged_and_matches(self):
        """The record carries a small tangent residual and equals ``g'dm``."""
        f = ReducedFunctional(self.base, self.objective)
        record = f.directional_derivative([1.0], [2.0])
        self.assertIsInstance(record, rf.DirectionalDerivative)
        self.assertTrue(record.converged)
        self.assertLess(record.tangent_residual, 1e-14)
        self.assertAlmostEqual(record.value, 2.0 * f.gradient([1.0]).gradient[0])

    def test_a_broken_forward_solve_is_flagged_not_returned_silently(self):
        """Forward solve times seven: gradient fine, tangent flagged."""

        def broken_solve(u, m, rhs, transpose):
            solved = self.base.state_solve(u, m, rhs, transpose)
            return list(solved) if transpose else [7.0 * x for x in solved]

        f = ReducedFunctional(
            _replace(self.base, state_solve=broken_solve), self.objective
        )
        self.assertTrue(f.gradient([1.0]).converged)
        record = f.directional_derivative([1.0], [1.0])
        self.assertEqual(record.status, "stagnation")
        self.assertFalse(record.converged)
        self.assertGreater(record.tangent_residual, 0.1)

    def test_a_singular_tangent_solve_is_a_status(self):
        """A singular forward solve gives ``singular`` and a ``nan`` value."""

        def singular(u, m, rhs, transpose):
            if transpose:
                return self.base.state_solve(u, m, rhs, True)
            raise ZeroDivisionError

        f = ReducedFunctional(_replace(self.base, state_solve=singular), self.objective)
        record = f.directional_derivative([1.0], [1.0])
        self.assertEqual(record.status, "singular")
        self.assertTrue(math.isnan(record.value))


class CacheKeyAndRecordTests(unittest.TestCase):
    """D5, D6, D7: type-exact keys, honest repeated records, copied data."""

    def _exact_functional(self):
        model = affine_residual_model([[Q(2)]], [[Q(1)]])
        return ReducedFunctional(
            model, StateObjective(lambda u, m: u[0] * u[0] / 2, lambda u, m: [u[0]])
        )

    def test_float_and_fraction_requests_do_not_share_a_record(self):
        """``0.5`` then ``Fraction(1, 2)`` (and back) each solve and keep types."""
        f = self._exact_functional()
        as_float = f.gradient([0.5])
        as_exact = f.gradient([Q(1, 2)])
        self.assertEqual(f.counts.cache_misses, 2)
        self.assertIsInstance(as_exact.gradient[0], Fraction)
        self.assertEqual(as_exact.parameters, (Q(1, 2),))
        self.assertIsInstance(as_exact.parameters[0], Fraction)
        self.assertNotIsInstance(as_float.parameters[0], Fraction)
        again = f.gradient([0.5])
        self.assertEqual(f.counts.cache_misses, 3)
        self.assertNotIsInstance(again.gradient[0], Fraction)

    def test_signed_zero_is_a_different_point(self):
        """``-0.0`` after ``0.0`` solves again and the record keeps the sign."""
        f = scalar_cubic_functional(0.3)
        f.gradient([0.0])
        record = f.gradient([-0.0])
        self.assertEqual(f.counts.cache_misses, 2)
        self.assertEqual(math.copysign(1.0, record.parameters[0]), -1.0)

    def test_the_adapters_use_the_same_key(self):
        """Forward-map and RK4 adapters also separate ``0.0`` from ``-0.0``."""
        model = EllipticDiffusion1D(4, sensors=[0.5], source=1.0)
        fm = ForwardMapFunctional(model, [0.1], 0.1)
        fm.gradient([0.0] * 4)
        fm.gradient([-0.0, 0.0, 0.0, 0.0])
        self.assertEqual(fm.counts.cache_misses, 2)
        rk = decay_rk4_functional(1.0, {2: [0.5]}, 0.1, 2)
        rk.gradient([0.0])
        rk.gradient([-0.0])
        self.assertEqual(rk.counts.cache_misses, 2)

    def test_a_repeated_gradient_reports_the_cache_hit_and_live_counts(self):
        """The second record says ``cache_hit`` and carries the current counts."""
        f = poisson_functional(15, 0.01, 1.0)
        first = f.gradient([1.0])
        again = f.gradient([1.0])
        self.assertFalse(first.cache_hit)
        self.assertEqual(first.counts.cache_hits, 0)
        self.assertTrue(again.cache_hit)
        self.assertEqual(again.counts.cache_hits, 1)
        self.assertEqual(again.counts.adjoint_solves, 1)
        self.assertEqual(again.gradient, first.gradient)

    def test_the_adapters_report_repeated_records_honestly(self):
        """Forward-map and RK4 records are refreshed on a hit as well."""
        model = EllipticDiffusion1D(4, sensors=[0.5], source=1.0)
        fm = ForwardMapFunctional(model, [0.1], 0.1)
        x = [0.1, 0.2, 0.3, 0.4]
        first, again = fm.gradient(x), fm.gradient(x)
        self.assertFalse(first.cache_hit)
        self.assertTrue(again.cache_hit)
        self.assertEqual(again.counts.cache_hits, 1)
        rk = decay_rk4_functional(1.0, {2: [0.5]}, 0.1, 2)
        first, again = rk.gradient([0.7]), rk.gradient([0.7])
        self.assertFalse(first.cache_hit)
        self.assertTrue(again.cache_hit)
        self.assertEqual(again.counts.cache_hits, 1)

    def test_rk4_adapter_copies_its_data(self):
        """Changing the caller's lists afterwards does not change the problem."""
        obs = {4: [0.3]}
        y0 = [1.0]
        f = Rk4ReducedFunctional(
            lambda t, x, th: [-th[0] * x[0]], y0, step=0.1, steps=5, observations=obs
        )
        theta = [1.5]
        before = f.value(theta)
        obs[4][0] = 5.0
        y0[0] = 3.0
        f.invalidate()
        self.assertEqual(f.value(theta), before)
        self.assertEqual(
            f.value(theta), decay_rk4_functional(1.0, {4: [0.3]}, 0.1, 5).value(theta)
        )


class ExactNewtonTests(unittest.TestCase):
    """D8: the built-in Newton path keeps ``Fraction`` exact."""

    def test_a_linear_fraction_model_gives_exact_state_value_and_gradient(self):
        """No ``solve_state``, no ``initial_state``: everything stays rational."""
        model = _scalar_model()
        objective = StateObjective(
            lambda u, m: (u[0] - Q(1, 5)) ** 2 / 2, lambda u, m: [u[0] - Q(1, 5)]
        )
        f = ReducedFunctional(model, objective)
        record = f.gradient([Q(1, 3)])
        self.assertEqual(record.state, (Q(1, 6),))
        self.assertIsInstance(record.state[0], Fraction)
        self.assertEqual(record.value, (Q(1, 6) - Q(1, 5)) ** 2 / 2)
        self.assertIsInstance(record.value, Fraction)
        self.assertEqual(record.gradient, ((Q(1, 6) - Q(1, 5)) / 2,))
        self.assertIsInstance(record.gradient[0], Fraction)
        self.assertEqual(f.state([Q(1, 3)]).status, "converged")
        self.assertEqual(f.state([Q(1, 3)]).residual_norm, 0)


class SingularSignalTests(unittest.TestCase):
    """D10: only an arithmetic failure means ``singular``."""

    def test_the_documented_signal_gives_singular_on_every_path(self):
        """``SingularStateError`` maps to ``singular`` in Newton, user and adjoint."""

        def fail(u, m, rhs, transpose):
            raise rf.SingularStateError("zero pivot")

        newton = ReducedFunctional(_scalar_model(state_solve=fail), GOAL)
        self.assertEqual(newton.state([1.0]).status, "singular")
        user = ReducedFunctional(
            _scalar_model(solve_state=lambda m, s: fail(s, m, m, False)), GOAL
        )
        self.assertEqual(user.state([1.0]).status, "singular")
        adjoint_fails = _scalar_model(
            solve_state=lambda m, s: [m[0] / 2],
            state_solve=lambda u, m, rhs, transpose: fail(u, m, rhs, transpose),
        )
        record = ReducedFunctional(adjoint_fails, GOAL).gradient([1.0])
        self.assertEqual(record.status, "singular")
        self.assertFalse(record.converged)

    def test_a_value_error_from_a_callback_propagates(self):
        """A ``ValueError`` is a programming or input error, not a diagnosis."""

        def bad(u, m, rhs, transpose):
            raise ValueError("could not convert string to float: 'x'")

        with self.assertRaises(ValueError):
            ReducedFunctional(_scalar_model(state_solve=bad), GOAL).state([1.0])
        with self.assertRaises(ValueError):
            ReducedFunctional(
                _scalar_model(solve_state=lambda m, s: bad(s, m, m, False)), GOAL
            ).state([1.0])
        fails_on_adjoint = _scalar_model(
            solve_state=lambda m, s: [m[0] / 2],
            state_solve=lambda u, m, rhs, transpose: bad(u, m, rhs, transpose),
        )
        with self.assertRaises(ValueError):
            ReducedFunctional(fails_on_adjoint, GOAL).gradient([1.0])


class ValidationTests(unittest.TestCase):
    """D9, D11, D12: building blocks, prior validation, pivot scaling."""

    def test_the_forward_map_adapter_calls_the_existing_adjoint_gradient(self):
        """One call of ``adjoint_gradient`` per point; the record is unchanged."""
        model = EllipticDiffusion1D(6, sensors=[0.3, 0.7], source=1.0)
        data, sigma, a = [0.2, 0.1], [0.1, 0.2], 0.3
        x, ref = [0.1 * i for i in range(6)], [0.05] * 6
        functional = ForwardMapFunctional(
            model, data, sigma, regularization=a, reference=ref
        )
        with mock.patch.object(
            rf, "adjoint_gradient", wraps=rf.adjoint_gradient
        ) as spy:
            record = functional.gradient(x)
        self.assertEqual(spy.call_count, 1)
        predicted = tuple(model.value(x))
        residual = [g - d for g, d in zip(predicted, data, strict=True)]
        misfit = math.fsum((r / s) ** 2 for r, s in zip(residual, sigma, strict=True))
        prior = math.fsum((u - v) ** 2 for u, v in zip(x, ref, strict=True))
        self.assertEqual(record.value, 0.5 * misfit + 0.5 * a * prior)
        self.assertEqual(record.state, predicted)
        pulled = model.vjp(
            x, [r / (s * s) for r, s in zip(residual, sigma, strict=True)]
        )
        self.assertEqual(
            record.gradient,
            tuple(g + a * (u - v) for g, u, v in zip(pulled, x, ref, strict=True)),
        )

    def test_the_prior_is_validated(self):
        """NaN, infinite scale, a stray weight and a size clash are refused."""
        obs = IdentityOperator(1)
        for kwargs in (
            {"prior_mean": [math.nan]},
            {"prior_mean": [0.0], "prior_weights": [math.nan]},
            {"prior_mean": [0.0], "prior_scale": math.inf},
            {"prior_mean": [0.0], "prior_scale": math.nan},
            {"prior_mean": [0.0], "prior_scale": -1.0},
            {"prior_weights": [1.0]},
            {"prior_mean": [0.0], "prior_weights": [1.0, 2.0]},
            {"prior_mean": [0.0], "prior_weights": [0.0]},
            {"prior_mean": [0.0], "parameter_size": 2},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                misfit_objective(obs, [0.0], **kwargs)
        goal = misfit_objective(obs, [0.0], prior_mean=[0.0, 0.0])
        model = affine_residual_model([[1.0]], [[1.0]])
        with self.assertRaises(ValueError):
            ReducedFunctional(model, goal)

    def test_a_badly_scaled_but_regular_matrix_is_solved(self):
        """``diag(1, 1e-15)`` is regular; a rank-one matrix is still singular."""
        model = affine_residual_model([[1.0, 0.0], [0.0, 1e-15]], [[1.0], [1.0]])
        result = ReducedFunctional(model, GOAL_2).state([1.0])
        self.assertEqual(result.status, "converged")
        self.assertEqual(result.state[0], 1.0)
        self.assertLess(rel(result.state[1], 1e15), 1e-14)
        with self.assertRaises(ZeroDivisionError):
            affine_residual_model([[1.0, 2.0], [2.0, 4.0]], [[1.0], [1.0]])
        with self.assertRaises(ZeroDivisionError):
            affine_residual_model([[1e-9, 2e-9], [2e-9, 4e-9]], [[1.0], [1.0]])


GOAL_2 = StateObjective(lambda u, m: u[0], lambda u, m: [1.0, 0.0])


class RegistrationTests(unittest.TestCase):
    """The module is registered and exported."""

    def test_stability_and_exports(self):
        """The module is experimental and its names are exported."""
        self.assertEqual(MODULE_STABILITY["inverse.reduced_functional"], "experimental")
        for name in (
            "ResidualModel",
            "StateSolveResult",
            "ReducedFunctional",
            "ReducedGradient",
            "SingularStateError",
            "DirectionalDerivative",
            "taylor_test",
        ):
            self.assertIn(name, inverse.__all__)


if __name__ == "__main__":
    unittest.main()
