"""Tests for the matrix-free Levenberg-Marquardt and the trust-region audit.

Fixtures: MI-14 (negative curvature to the trust-region boundary, predicted
reduction), MI-15 (root ``x = 2`` of ``(x^2 - 4, x - 2)`` from ``x0 = 1``,
analytic Jacobian against central differences), the least-squares parts of
MI-16 (Rosenbrock and extended Rosenbrock residuals, an ill-scaled problem, a
rank-deficient problem) and a matrix-free case with ``n = 10^4`` (and
``10^5`` in the slow tier) that never forms a dense matrix.

Oracles are independent of the module: closed forms (the root, the Rosenbrock
minimizer), exact ``fractions.Fraction`` normal equations for linear problems,
central differences of the residual for the Jacobian and for the stationarity
of the gradient, the dense ``probstat.optimization.least_squares`` as a second
implementation, wrapper counters for the product counts, and a bisection for
the trust-region boundary root.
"""

from __future__ import annotations

import math
import os
import tracemalloc
import unittest
from fractions import Fraction

from probstat.linalg import adjoint_test
from probstat.optimization import (
    central_jacobian,
    least_squares,
    steihaug_cg,
    trust_region_newton_cg,
)
from probstat.optimization.operator_least_squares import (
    OperatorLeastSquaresResult,
    derivative_product_callbacks,
    jacobian_operator,
    operator_least_squares,
)

SLOW = os.environ.get("PROBSTAT_SLOW") == "1"


def mi15_residual(x):
    """MI-15 residual ``(x^2 - 4, x - 2)``."""
    return (x[0] ** 2 - 4.0, x[0] - 2.0)


def mi15_jvp(x, v):
    """Analytic ``J v`` of MI-15 with ``J = (2x, 1)'``."""
    return (2.0 * x[0] * v[0], v[0])


def mi15_vjp(x, w):
    """Analytic ``J' w`` of MI-15."""
    return (2.0 * x[0] * w[0] + w[1],)


def rosenbrock_residual(x):
    """Return the extended Rosenbrock residuals (even number of variables)."""
    out = []
    for i in range(0, len(x), 2):
        out.append(10.0 * (x[i + 1] - x[i] ** 2))
        out.append(1.0 - x[i])
    return out


def rosenbrock_jvp(x, v):
    """``J v`` of the extended Rosenbrock residuals."""
    out = []
    for i in range(0, len(x), 2):
        out.append(10.0 * (v[i + 1] - 2.0 * x[i] * v[i]))
        out.append(-v[i])
    return out


def rosenbrock_vjp(x, w):
    """``J' w`` of the extended Rosenbrock residuals."""
    out = [0.0] * len(x)
    for k in range(0, len(x), 2):
        out[k] = -20.0 * x[k] * w[k] - w[k + 1]
        out[k + 1] = 10.0 * w[k]
    return out


def counted(residual, jvp, vjp):
    """Wrap three callbacks with independent counters."""
    box = {"r": 0, "jvp": 0, "vjp": 0}

    def r(x):
        """Count residual calls."""
        box["r"] += 1
        return residual(x)

    def jv(x, v):
        """Count JVP calls."""
        box["jvp"] += 1
        return jvp(x, v)

    def jt(x, w):
        """Count VJP calls."""
        box["vjp"] += 1
        return vjp(x, w)

    return r, jv, jt, box


def fraction_solve(matrix, rhs):
    """Solve a small square system exactly by Gauss-Jordan in Fractions."""
    n = len(matrix)
    aug = [
        list(map(Fraction, row)) + [Fraction(b)]
        for row, b in zip(matrix, rhs, strict=True)
    ]
    for col in range(n):
        piv = next(i for i in range(col, n) if aug[i][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        aug[col] = [v / aug[col][col] for v in aug[col]]
        for i in range(n):
            if i != col and aug[i][col] != 0:
                factor = aug[i][col]
                aug[i] = [a - factor * b for a, b in zip(aug[i], aug[col], strict=True)]
    return [aug[i][n] for i in range(n)]


class TestMI15(unittest.TestCase):
    """MI-15: root x = 2 of (x^2 - 4, x - 2) from x0 = 1."""

    def test_mi15_root_and_zero_objective(self) -> None:
        """MI-15: the iterate reaches the root and the cost is zero."""
        result = operator_least_squares(
            mi15_residual, mi15_jvp, mi15_vjp, (1.0,), gradient_tolerance=1e-10
        )
        self.assertTrue(result.converged)
        self.assertEqual((result.stop_reason, result.status), ("gradient", "converged"))
        self.assertAlmostEqual(result.x[0], 2.0, delta=1e-9)
        self.assertLess(result.cost, 1e-18)
        self.assertGreater(result.history[0].rho, 0.0)

    def test_mi15_analytic_jacobian_against_finite_differences(self) -> None:
        """MI-15: the analytic products equal central-difference Jacobian products."""
        for x in (0.3, 1.0, 1.7, 2.0):
            matrix, _ = central_jacobian(mi15_residual, (x,))
            for v in (1.0, -0.5):
                jv = mi15_jvp((x,), (v,))
                for row in range(2):
                    self.assertAlmostEqual(jv[row], matrix[row][0] * v, delta=1e-6)
            for w in ((1.0, 0.0), (0.3, -2.0)):
                jt = mi15_vjp((x,), w)
                want = sum(w[i] * matrix[i][0] for i in range(2))
                self.assertAlmostEqual(jt[0], want, delta=1e-6)

    def test_mi15_adjoint_test_passes_and_wrong_transpose_fails(self) -> None:
        """MI-15: the dot test accepts the adjoint pair and rejects a wrong VJP."""
        good = jacobian_operator(mi15_jvp, mi15_vjp, (1.3,), (2, 1))
        self.assertTrue(adjoint_test(good, (0.7,), (0.4, -1.1)).passed)
        bad = jacobian_operator(
            mi15_jvp, lambda x, w: (x[0] * w[0] + w[1],), (1.3,), (2, 1)
        )
        self.assertFalse(adjoint_test(bad, (0.7,), (0.4, -1.1)).passed)

    def test_mi15_wrong_vjp_does_not_pass_as_the_root(self) -> None:
        """A wrong-sign VJP never reports convergence to the root."""
        result = operator_least_squares(
            mi15_residual,
            mi15_jvp,
            lambda x, w: (-(2.0 * x[0] * w[0] + w[1]),),
            (1.0,),
            max_iterations=30,
        )
        self.assertFalse(result.converged and abs(result.x[0] - 2.0) < 1e-6)

    def test_mi15_agrees_with_dense_reference(self) -> None:
        """MI-15: dense least_squares (analytic J) reaches the same root."""
        dense = least_squares(
            mi15_residual, (1.0,), jacobian=lambda x: ((2.0 * x[0],), (1.0,))
        )
        free = operator_least_squares(mi15_residual, mi15_jvp, mi15_vjp, (1.0,))
        self.assertAlmostEqual(dense.x[0], free.x[0], delta=1e-6)

    def test_mi15_derivative_product_route(self) -> None:
        """The derivative-product callbacks give the same iterates as analytic ones."""
        r, jv, jt = derivative_product_callbacks(
            lambda x: (x[0] ** 2 - 4.0, x[0] - 2.0)
        )
        auto = operator_least_squares(r, jv, jt, (1.0,))
        hand = operator_least_squares(mi15_residual, mi15_jvp, mi15_vjp, (1.0,))
        self.assertEqual(auto.attempts, hand.attempts)
        self.assertAlmostEqual(auto.x[0], hand.x[0], delta=1e-12)
        self.assertAlmostEqual(auto.cost, hand.cost, delta=1e-20)


class TestCountsAndStops(unittest.TestCase):
    """Counts, stop reasons and the never-stale contract."""

    def test_counts_equal_wrapper_counters(self) -> None:
        """Residual, JVP and VJP counts equal independent wrapper counters."""
        r, jv, jt, box = counted(mi15_residual, mi15_jvp, mi15_vjp)
        result = operator_least_squares(r, jv, jt, (1.0,))
        self.assertEqual(result.residual_evaluations, box["r"])
        self.assertEqual(result.jvp_products, box["jvp"])
        self.assertEqual(result.vjp_products, box["vjp"])
        self.assertEqual(result.residual_evaluations, result.attempts + 1)
        self.assertEqual(result.attempts, result.iterations + result.rejected_steps)
        self.assertEqual(len(result.history), result.attempts)
        self.assertGreaterEqual(result.inner_iterations, result.attempts)

    def test_final_triple_belongs_to_the_returned_point(self) -> None:
        """The returned residual and normal residual are those of ``x``."""
        result = operator_least_squares(
            rosenbrock_residual, rosenbrock_jvp, rosenbrock_vjp, (-1.2, 1.0)
        )
        again = rosenbrock_residual(result.x)
        self.assertEqual(tuple(again), result.residual)
        g = rosenbrock_vjp(result.x, again)
        self.assertEqual(math.sqrt(math.fsum(v * v for v in g)), result.gradient_norm)
        self.assertEqual(0.5 * math.fsum(v * v for v in again), result.cost)

    def test_zero_residual_start_makes_no_attempt(self) -> None:
        """A start at the root returns at once with one residual and one VJP."""
        r, jv, jt, box = counted(mi15_residual, mi15_jvp, mi15_vjp)
        result = operator_least_squares(r, jv, jt, (2.0,))
        self.assertEqual((result.stop_reason, result.attempts), ("gradient", 0))
        self.assertEqual((box["r"], box["jvp"], box["vjp"]), (1, 0, 1))
        self.assertEqual(result.x, (2.0,))

    def test_iteration_cap_and_budget(self) -> None:
        """Attempt cap and residual budget are failures with their own status."""
        capped = operator_least_squares(
            rosenbrock_residual,
            rosenbrock_jvp,
            rosenbrock_vjp,
            (-1.2, 1.0),
            max_iterations=2,
        )
        self.assertEqual((capped.status, capped.converged), ("max_iterations", False))
        self.assertEqual(capped.attempts, 2)
        r, jv, jt, box = counted(rosenbrock_residual, rosenbrock_jvp, rosenbrock_vjp)
        budget = operator_least_squares(
            r, jv, jt, (-1.2, 1.0), max_residual_evaluations=3
        )
        self.assertEqual((budget.status, budget.converged), ("budget_exhausted", False))
        self.assertLessEqual(box["r"], 3)

    def test_nonfinite_trial_is_rejected_not_clipped(self) -> None:
        """A trial with a non-finite residual is rejected; the run never clips."""

        def residual(x):
            """``x - 2``, undefined (nan) below 2.5."""
            return (math.nan,) if x[0] < 2.5 else (x[0] - 2.0,)

        result = operator_least_squares(
            residual, lambda x, v: (v[0],), lambda x, w: (w[0],), (3.0,)
        )
        self.assertGreaterEqual(result.x[0], 2.5)
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "stagnation")
        bad = [h for h in result.history if math.isnan(h.trial_cost)]
        self.assertTrue(bad)
        self.assertTrue(all(not h.accepted and math.isnan(h.rho) for h in bad))

    def test_nonfinite_product_at_accepted_point_stops(self) -> None:
        """A non-finite VJP at an accepted point ends with ``nonfinite``."""
        calls = {"n": 0}

        def vjp(x, w):
            """Finite at the start point, nan at every other point."""
            calls["n"] += 1
            return mi15_vjp(x, w) if x[0] == 1.0 else (math.nan,)

        result = operator_least_squares(mi15_residual, mi15_jvp, vjp, (1.0,))
        self.assertEqual(
            (result.stop_reason, result.status), ("nonfinite", "nonfinite")
        )
        self.assertFalse(result.converged)
        self.assertTrue(math.isnan(result.gradient_norm))
        self.assertNotEqual(result.x, (1.0,))
        self.assertEqual(tuple(mi15_residual(result.x)), result.residual)

    def test_nonfinite_start_and_bad_options_raise(self) -> None:
        """Invalid inputs are exceptions, not statuses."""
        args = (mi15_residual, mi15_jvp, mi15_vjp)
        with self.assertRaises(ValueError):
            operator_least_squares(*args, (math.nan,))
        with self.assertRaises(ValueError):
            operator_least_squares(lambda x: (math.inf,), *args[1:], (1.0,))
        with self.assertRaises(ValueError):
            operator_least_squares(*args, ())
        with self.assertRaises(ValueError):
            operator_least_squares(*args, (1.0,), acceptance=0.3)
        with self.assertRaises(ValueError):
            operator_least_squares(*args, (1.0,), initial_damping=0.0)
        with self.assertRaises(ValueError):
            operator_least_squares(*args, (1.0,), scaling=(-1.0,))
        with self.assertRaises(ValueError):
            operator_least_squares(*args, (1.0,), inner_solver="cg")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            operator_least_squares(
                mi15_residual, lambda x, v: (v[0],), mi15_vjp, (1.0,)
            )
        with self.assertRaises(TypeError):
            operator_least_squares(1, *args[1:], (1.0,))  # type: ignore[arg-type]

    def test_runs_are_deterministic(self) -> None:
        """Two runs return identical results."""
        a = operator_least_squares(
            rosenbrock_residual, rosenbrock_jvp, rosenbrock_vjp, (-1.2, 1.0)
        )
        b = operator_least_squares(
            rosenbrock_residual, rosenbrock_jvp, rosenbrock_vjp, (-1.2, 1.0)
        )
        self.assertEqual(a, b)
        self.assertIsInstance(a, OperatorLeastSquaresResult)


class TestLinearAndDense(unittest.TestCase):
    """Agreement with exact and dense references."""

    def test_linear_problem_matches_exact_normal_equations(self) -> None:
        """A linear residual ``A x - b`` reaches the exact least-squares point."""
        a = ((1, 2), (3, -1), (0, 4), (2, 2))
        b = (1, 2, 3, 5)
        normal = [
            [sum(Fraction(a[k][i] * a[k][j]) for k in range(4)) for j in range(2)]
            for i in range(2)
        ]
        rhs = [sum(Fraction(a[k][i] * b[k]) for k in range(4)) for i in range(2)]
        exact = fraction_solve(normal, rhs)

        def residual(x):
            """Return ``A x - b``."""
            return [sum(a[k][j] * x[j] for j in range(2)) - b[k] for k in range(4)]

        def jvp(x, v):
            """Return ``A v``."""
            return [sum(a[k][j] * v[j] for j in range(2)) for k in range(4)]

        def vjp(x, w):
            """Return ``A' w``."""
            return [sum(a[k][j] * w[k] for k in range(4)) for j in range(2)]

        for solver in ("lsqr", "lsmr"):
            result = operator_least_squares(
                residual,
                jvp,
                vjp,
                (0.0, 0.0),
                inner_solver=solver,  # type: ignore[arg-type]
            )
            self.assertTrue(result.converged, solver)
            for got, want in zip(result.x, exact, strict=True):
                self.assertAlmostEqual(got, float(want), delta=1e-8)

    def test_exponential_fit_agrees_with_dense_and_is_stationary(self) -> None:
        """A nonzero-residual fit matches dense LM and has a vanishing gradient."""
        t = [0.25 * i for i in range(9)]
        y = [2.0 * math.exp(-0.7 * s) + 0.02 * (-1) ** i for i, s in enumerate(t)]

        def residual(p):
            """Model minus data."""
            return [p[0] * math.exp(-p[1] * s) - d for s, d in zip(t, y, strict=True)]

        def jvp(p, v):
            """``J v``."""
            return [math.exp(-p[1] * s) * (v[0] - p[0] * s * v[1]) for s in t]

        def vjp(p, w):
            """``J' w``."""
            e = [math.exp(-p[1] * s) for s in t]
            return [
                sum(wi * ei for wi, ei in zip(w, e, strict=True)),
                -p[0] * sum(wi * s * ei for wi, s, ei in zip(w, t, e, strict=True)),
            ]

        free = operator_least_squares(
            residual, jvp, vjp, (1.0, 0.1), gradient_tolerance=1e-10
        )
        dense = least_squares(residual, (1.0, 0.1), tolerance=1e-12)
        self.assertTrue(free.converged)
        self.assertLess(free.cost, 0.01)
        for got, want in zip(free.x, dense.x, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-5)
        # stationarity through a Jacobian that does not use the callbacks
        matrix, _ = central_jacobian(residual, free.x)
        r = residual(free.x)
        grad = [sum(matrix[k][j] * r[k] for k in range(len(r))) for j in range(2)]
        self.assertLess(math.hypot(*grad), 1e-6)


class TestMI16LeastSquares(unittest.TestCase):
    """MI-16, least-squares parts."""

    def test_mi16_rosenbrock_residuals(self) -> None:
        """MI-16: the Rosenbrock residuals reach (1, 1) from (-1.2, 1)."""
        result = operator_least_squares(
            rosenbrock_residual, rosenbrock_jvp, rosenbrock_vjp, (-1.2, 1.0)
        )
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.x[0], 1.0, delta=1e-7)
        self.assertAlmostEqual(result.x[1], 1.0, delta=1e-7)
        self.assertLess(result.cost, 1e-14)

    def test_mi16_extended_rosenbrock(self) -> None:
        """MI-16: extended Rosenbrock with n = 20 reaches the all-ones point."""
        n = 20
        x0 = tuple(-1.2 if i % 2 == 0 else 1.0 for i in range(n))
        result = operator_least_squares(
            rosenbrock_residual, rosenbrock_jvp, rosenbrock_vjp, x0
        )
        self.assertTrue(result.converged)
        for value in result.x:
            self.assertAlmostEqual(value, 1.0, delta=1e-6)

    def test_mi16_ill_scaled_quadratic_with_and_without_scaling(self) -> None:
        """MI-16: an ill-scaled fit needs the scaling to resolve the weak parameter."""
        s = (1e3, 1e-3)

        def residual(x):
            """``(1e3 (x0 - 1), 1e-3 (x1 - 2))``."""
            return (s[0] * (x[0] - 1.0), s[1] * (x[1] - 2.0))

        def jvp(x, v):
            """Diagonal ``J v``."""
            return (s[0] * v[0], s[1] * v[1])

        def vjp(x, w):
            """Diagonal ``J' w``."""
            return (s[0] * w[0], s[1] * w[1])

        plain = operator_least_squares(residual, jvp, vjp, (0.0, 0.0))
        scaled = operator_least_squares(
            residual, jvp, vjp, (0.0, 0.0), scaling=s, initial_damping=1e-3
        )
        self.assertTrue(scaled.converged)
        self.assertAlmostEqual(scaled.x[0], 1.0, delta=1e-9)
        self.assertAlmostEqual(scaled.x[1], 2.0, delta=1e-9)
        # documented pitfall: without scaling the relative gradient test cannot
        # see the weak parameter (gradient component 1e-6 |x1 - 2| against a
        # tolerance of 1e-8 ||g0||), so the run stops early on a wrong x1
        self.assertEqual(plain.stop_reason, "gradient")
        self.assertAlmostEqual(plain.x[0], 1.0, delta=1e-6)
        self.assertGreater(abs(plain.x[1] - 2.0), 1e-3)

    def test_mi16_rank_deficient_makes_no_full_rank_claim(self) -> None:
        """MI-16: a rank-one fit is solved in the row space, with no rank claim."""
        rows = ((1.0, 1.0), (2.0, 2.0))
        b = (1.0, 2.0)

        def residual(x):
            """Return ``A x - b`` with ``A = [[1, 1], [2, 2]]``."""
            return [rows[k][0] * x[0] + rows[k][1] * x[1] - b[k] for k in range(2)]

        def jvp(x, v):
            """Return ``A v``."""
            return [rows[k][0] * v[0] + rows[k][1] * v[1] for k in range(2)]

        def vjp(x, w):
            """Return ``A' w``."""
            return [rows[0][j] * w[0] + rows[1][j] * w[1] for j in range(2)]

        # exact: x = x0 + t (1, 1) with x0_1 + x0_2 + 2 t = 1 (steps stay in the
        # row space span{(1, 1)} of A, by the Krylov structure of LSQR from 0)
        for x0 in ((0.0, 0.0), (1.0, -1.0), (3.0, 1.0)):
            t = (1.0 - x0[0] - x0[1]) / 2.0
            want = (x0[0] + t, x0[1] + t)
            result = operator_least_squares(residual, jvp, vjp, x0)
            self.assertTrue(result.converged)
            self.assertLess(result.cost, 1e-14)
            for got, w in zip(result.x, want, strict=True):
                self.assertAlmostEqual(got, w, delta=1e-6)
        first = operator_least_squares(residual, jvp, vjp, (0.0, 0.0))
        second = operator_least_squares(residual, jvp, vjp, (1.0, -1.0))
        # two different minimizers with equal cost: the result must not (and
        # does not) offer a rank or uniqueness field
        self.assertNotAlmostEqual(first.x[0], second.x[0], delta=0.1)
        self.assertAlmostEqual(first.cost, second.cost, delta=1e-14)
        self.assertFalse(hasattr(first, "rank"))
        self.assertFalse(hasattr(first, "unique"))
        dense = least_squares(residual, (0.0, 0.0))
        self.assertAlmostEqual(dense.x[0] + dense.x[1], 1.0, delta=1e-6)


class TestMatrixFree(unittest.TestCase):
    """A diagonal nonlinear problem that never builds a dense matrix."""

    @staticmethod
    def build(n: int):
        """Residual ``a_i d_i + 0.1 d_i^3`` with ``d = x - t`` and its products."""
        a = [1.0 + (i % 4) for i in range(n)]
        t = [0.5 * ((i % 4) - 1.5) for i in range(n)]

        def residual(x):
            """Componentwise residual."""
            return [a[i] * (x[i] - t[i]) + 0.1 * (x[i] - t[i]) ** 3 for i in range(n)]

        def jvp(x, v):
            """Diagonal ``J v`` with ``J_ii = a_i + 0.3 d_i^2``."""
            return [(a[i] + 0.3 * (x[i] - t[i]) ** 2) * v[i] for i in range(n)]

        return residual, jvp, jvp, t

    def run_case(self, n: int, *, trace: bool) -> None:
        """Solve at size ``n`` and check the root, the counts and the memory."""
        residual, jvp, vjp, t = self.build(n)
        r, jv, jt, box = counted(residual, jvp, vjp)
        peak = 0
        if trace:
            tracemalloc.start()
        try:
            result = operator_least_squares(r, jv, jt, (0.0,) * n)
            if trace:
                _, peak = tracemalloc.get_traced_memory()
        finally:
            if trace:
                tracemalloc.stop()
        self.assertTrue(result.converged)
        self.assertLess(max(abs(a - b) for a, b in zip(result.x, t, strict=True)), 1e-6)
        self.assertEqual(result.jvp_products, box["jvp"])
        self.assertEqual(result.vjp_products, box["vjp"])
        if trace:
            # a dense n x n matrix of floats would need n vectors of length n;
            # the run stays within a fixed number of them (O(n) storage)
            self.assertLess(peak, 200 * 8 * n)
            self.assertLess(200, n)
        self.assertLess(result.attempts, 15)
        # product counts do not grow with n: bounded by attempts times the
        # inner-iteration cap, not by n
        self.assertLess(result.inner_iterations, 15 * 12)

    def test_matrix_free_n_10000(self) -> None:
        """Size 10^4: converges to the root with products independent of n."""
        self.run_case(10_000, trace=False)

    def test_matrix_free_memory_is_linear_in_n(self) -> None:
        """Size 2000: the traced peak is under 200 vectors, a dense matrix is 2000."""
        self.run_case(2_000, trace=True)

    @unittest.skipUnless(SLOW, "slow tier")
    def test_matrix_free_n_100000(self) -> None:
        """Size 10^5: the same case in the slow tier."""
        self.run_case(100_000, trace=False)

    def test_product_counts_do_not_grow_with_n(self) -> None:
        """The inner-iteration total is the same at n = 400 and n = 4000."""
        totals = []
        for n in (400, 4000):
            residual, jvp, vjp, _ = self.build(n)
            result = operator_least_squares(residual, jvp, vjp, (0.0,) * n)
            self.assertTrue(result.converged)
            totals.append((result.attempts, result.inner_iterations))
        self.assertEqual(totals[0], totals[1])


def bisect_boundary(z, d, delta):
    """Return ``tau >= 0`` with ``||z + tau d|| = delta`` by bisection."""

    def gap(tau):
        """Norm of ``z + tau d`` minus the radius."""
        return math.hypot(*(a + tau * b for a, b in zip(z, d, strict=True))) - delta

    lo, hi = 0.0, 1.0
    while gap(hi) < 0.0:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if gap(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class TestMI14TrustRegionAudit(unittest.TestCase):
    """MI-14: f = -x^2 / 2 at x = 1, radius 0.5 (tests only, no source change)."""

    def test_mi14_negative_curvature_step_and_predicted_reduction(self) -> None:
        """MI-14: step +0.5 and predicted reduction 0.625."""
        result = steihaug_cg((-1.0,), lambda v: (-v[0],), 0.5, tolerance=0.0)
        self.assertEqual(result.reason, "negative_curvature")
        self.assertEqual(result.step, (0.5,))
        # model m(p) = g p + H p^2 / 2 = -p - p^2 / 2 at p = 1/2: -5/8
        want = -(Fraction(-1) * Fraction(1, 2) + Fraction(1, 2) * Fraction(-1, 4))
        self.assertEqual(want, Fraction(5, 8))
        self.assertEqual(result.predicted_reduction, float(want))
        self.assertEqual((result.iterations, result.hessian_actions), (1, 1))
        self.assertEqual(result.step_norm, 0.5)

    def test_mi14_is_not_a_convexity_certificate(self) -> None:
        """MI-14: the full method never reports convergence on f = -x^2/2."""
        result = trust_region_newton_cg(
            lambda x: -0.5 * x[0] ** 2,
            lambda x: (-x[0],),
            lambda x, v: (-v[0],),
            (1.0,),
            radius=0.5,
            max_iterations=25,
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "max_iterations")
        self.assertEqual(result.history[0].inner_reason, "negative_curvature")
        self.assertEqual(result.history[0].step_norm, 0.5)
        self.assertEqual(result.history[0].predicted_reduction, 0.625)
        self.assertEqual(result.history[0].rho, 1.0)
        self.assertLess(result.value, -0.5)

    def test_mi14_indefinite_boundary_root_against_bisection(self) -> None:
        """Negative curvature after interior steps ends at the bisected boundary."""
        h = ((3.0, 0.0), (0.0, -2.0))
        g = (1.0, 0.5)

        def hv(v):
            """Dense indefinite Hessian action."""
            return (h[0][0] * v[0], h[1][1] * v[1])

        result = steihaug_cg(g, hv, 5.0, tolerance=1e-14)
        self.assertEqual(result.reason, "negative_curvature")
        self.assertAlmostEqual(result.step_norm, 5.0, delta=1e-12)
        # independent replay: one exact CG step, then the bisected boundary root
        d0 = (-g[0], -g[1])
        hd0 = hv(d0)
        alpha = (g[0] ** 2 + g[1] ** 2) / (d0[0] * hd0[0] + d0[1] * hd0[1])
        z = (alpha * d0[0], alpha * d0[1])
        r1 = (g[0] + alpha * hd0[0], g[1] + alpha * hd0[1])
        beta = (r1[0] ** 2 + r1[1] ** 2) / (g[0] ** 2 + g[1] ** 2)
        d1 = (-r1[0] + beta * d0[0], -r1[1] + beta * d0[1])
        hd1 = hv(d1)
        self.assertLess(d1[0] * hd1[0] + d1[1] * hd1[1], 0.0)
        tau = bisect_boundary(z, d1, 5.0)
        want = (z[0] + tau * d1[0], z[1] + tau * d1[1])
        self.assertAlmostEqual(result.step[0], want[0], delta=1e-9)
        self.assertAlmostEqual(result.step[1], want[1], delta=1e-9)
        step = result.step
        model = (
            g[0] * step[0]
            + g[1] * step[1]
            + 0.5 * (step[0] * hv(step)[0] + step[1] * hv(step)[1])
        )
        self.assertAlmostEqual(result.predicted_reduction, -model, delta=1e-10)
        self.assertGreater(result.predicted_reduction, 0.0)

    def test_first_order_stationarity_at_a_saddle_is_not_a_minimum(self) -> None:
        """Documented limit: a zero gradient at a saddle stops with ``gradient``."""
        result = trust_region_newton_cg(
            lambda x: x[0] ** 2 - x[1] ** 2,
            lambda x: (2.0 * x[0], -2.0 * x[1]),
            lambda x, v: (2.0 * v[0], -2.0 * v[1]),
            (0.0, 0.0),
        )
        self.assertEqual(result.stop_reason, "gradient")
        self.assertEqual(result.iterations, 0)
        off = trust_region_newton_cg(
            lambda x: x[0] ** 2 - x[1] ** 2,
            lambda x: (2.0 * x[0], -2.0 * x[1]),
            lambda x, v: (2.0 * v[0], -2.0 * v[1]),
            (0.1, 0.1),
            max_iterations=40,
        )
        self.assertFalse(off.converged)
        self.assertLess(off.value, -1.0)


if __name__ == "__main__":
    unittest.main()
