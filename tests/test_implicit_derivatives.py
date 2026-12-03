"""Tests for tangent and adjoint derivatives of implicit solves.

Expected values come from exact ``fractions.Fraction`` arithmetic, from closed
forms recomputed here, from an exact Gaussian elimination written in this file
and from central differences of an independent solve; none comes from the
module under test.
"""

from __future__ import annotations

import importlib.util
import math
import unittest
from fractions import Fraction
from unittest import mock

from probstat.numerics import (
    ImplicitAdjoint,
    ImplicitDerivativeError,
    ImplicitTangent,
    PrimalNotConvergedError,
    SingularSystemError,
    admath,
    linear_implicit_adjoint,
    linear_implicit_tangent,
    residual_implicit_adjoint,
    residual_implicit_tangent,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def exact_solve(matrix, rhs):
    """Solve ``M x = rhs`` exactly by Gauss-Jordan elimination on fractions.

    Args:
        matrix: Square matrix of numbers convertible to ``Fraction``.
        rhs: Right-hand side.

    Returns:
        List of ``Fraction`` entries.

    """
    n = len(matrix)
    work = [
        [Fraction(v) for v in row] + [Fraction(b)]
        for row, b in zip(matrix, rhs, strict=True)
    ]
    for col in range(n):
        pivot = next(r for r in range(col, n) if work[r][col] != 0)
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [v / scale for v in work[col]]
        for r in range(n):
            if r != col and work[r][col] != 0:
                factor = work[r][col]
                work[r] = [
                    a - factor * b for a, b in zip(work[r], work[col], strict=True)
                ]
    return [row[n] for row in work]


def mat_vec(matrix, vector):
    """Return ``M v`` for fractions or floats."""
    return [sum(a * b for a, b in zip(row, vector, strict=True)) for row in matrix]


def mat_t(matrix):
    """Return the transpose as a list of lists."""
    return [list(col) for col in zip(*matrix, strict=True)]


def dot(left, right):
    """Return the inner product of two sequences."""
    return sum(a * b for a, b in zip(left, right, strict=True))


class ScalarFixtureTests(unittest.TestCase):
    """AF-07: ``F(u, theta) = theta u - 4`` at ``theta = 2``."""

    def setUp(self) -> None:
        """Exact closed forms ``u = 4/theta`` and ``q = u^2 / 2`` at theta = 2."""
        theta = Fraction(2)
        self.u = 4 / theta
        self.du = -4 / theta**2
        self.q = self.u**2 / 2
        self.dq = -16 / theta**3  # q(theta) = 8 / theta^2
        self.lam = self.u / theta

    def test_af_07_closed_forms(self) -> None:
        """The closed forms used below are the numbers of the fixture."""
        self.assertEqual(
            (self.u, self.du, self.q, self.dq, self.lam),
            (2, -1, 2, -2, 1),
        )

    def test_af_07_scalar_residual_tangent_and_adjoint(self) -> None:
        """Residual form: u = 2, du = -1, q = 2, dq = -2, lambda = 1."""

        def residual(u, theta):
            return (theta[0] * u[0] - 4,)

        def goal(u, theta):
            return 0.5 * u[0] * u[0]

        tangent = residual_implicit_tangent(residual, (2.0,), (1.0,), u=(2.0,))
        self.assertIsInstance(tangent, ImplicitTangent)
        self.assertEqual(tangent.u, (2.0,))
        self.assertEqual(tangent.tangent, (-1.0,))
        adjoint = residual_implicit_adjoint(residual, (2.0,), goal, u=(2.0,))
        self.assertIsInstance(adjoint, ImplicitAdjoint)
        self.assertEqual(adjoint.goal, 2.0)
        self.assertEqual(adjoint.adjoint, (1.0,))
        self.assertEqual(adjoint.gradient, (-2.0,))
        self.assertTrue(adjoint.certificate.certified)
        self.assertEqual(adjoint.certificate.solves, 1)
        self.assertEqual(tangent.certificate.solves, 1)
        self.assertEqual(adjoint.certificate.primal_residual, 0.0)

    def test_af_07_explicit_jacobians_match_automatic(self) -> None:
        """Supplying F_u and F_theta gives the same numbers as the AD route."""

        def residual(u, theta):
            return (theta[0] * u[0] - 4,)

        auto = residual_implicit_tangent(residual, (2.0,), (1.0,), u=(2.0,))
        given = residual_implicit_tangent(
            residual,
            (2.0,),
            (1.0,),
            u=(2.0,),
            jacobian_u=lambda u, th: ((th[0],),),
            jacobian_theta=lambda u, th: ((u[0],),),
        )
        self.assertEqual(auto.tangent, given.tangent)

    def test_af_07_linear_form(self) -> None:
        """The same equation as A = [[theta]], b = [4]."""
        common = {
            "matrix": lambda th: ((th[0],),),
            "rhs": (4.0,),
            "theta": (2.0,),
            "matrix_derivatives": (((1.0,),),),
        }
        tangent = linear_implicit_tangent(direction=(1.0,), **common)
        self.assertEqual(tangent.u, (2.0,))
        self.assertEqual(tangent.tangent, (-1.0,))
        adjoint = linear_implicit_adjoint(
            goal=lambda u, th: 0.5 * u[0] * u[0], **common
        )
        self.assertEqual(adjoint.adjoint, (1.0,))
        self.assertEqual(adjoint.gradient, (-2.0,))
        self.assertEqual(adjoint.certificate.solves, 2)
        self.assertEqual(tangent.certificate.solves, 2)

    def test_af_07_theta_zero_is_refused(self) -> None:
        """At theta = 0 there is no regular solve: both forms refuse."""

        def residual(u, theta):
            return (theta[0] * u[0] - 4,)

        for point in ((0.0,), (4.0,)):
            with self.assertRaises(SingularSystemError):
                residual_implicit_tangent(residual, (0.0,), (1.0,), u=point)
            with self.assertRaises(SingularSystemError):
                residual_implicit_adjoint(residual, (0.0,), lambda u, th: u[0], u=point)
        with self.assertRaises(SingularSystemError):
            linear_implicit_tangent(
                ((0.0,),), (4.0,), (0.0,), (1.0,), matrix_derivatives=(((1.0,),),)
            )

    def test_af_07_perturbed_primal_is_not_certified(self) -> None:
        """U = 2.1 is refused; with the explicit opt-in it is flagged."""

        def residual(u, theta):
            return (theta[0] * u[0] - 4,)

        def goal(u, theta):
            return 0.5 * u[0] * u[0]

        with self.assertRaises(PrimalNotConvergedError):
            residual_implicit_tangent(residual, (2.0,), (1.0,), u=(2.1,))
        with self.assertRaises(PrimalNotConvergedError):
            residual_implicit_adjoint(residual, (2.0,), goal, u=(2.1,))
        flagged = residual_implicit_adjoint(
            residual, (2.0,), goal, u=(2.1,), allow_uncertified=True
        )
        cert = flagged.certificate
        self.assertFalse(cert.certified)
        # |F| = |2 * 2.1 - 4| = 0.2 and the scale is 1 + 2 * 2.1 = 5.2.
        self.assertAlmostEqual(cert.primal_residual_norm, 0.2, places=12)
        self.assertAlmostEqual(cert.primal_residual, 0.2 / 5.2, places=12)
        # The flagged gradient is the derivative of the nearby problem and
        # differs from the exact -2: lambda = 2.1 / 2, dq = -2.1 * 1.05.
        self.assertAlmostEqual(flagged.gradient[0], -2.1 * 2.1 / 2, places=12)
        self.assertNotAlmostEqual(flagged.gradient[0], -2.0, places=3)

    def test_solver_argument_supplies_the_root(self) -> None:
        """A solver callable replaces the supplied root and is called once."""
        calls = []

        def solver(theta):
            calls.append(theta)
            return (4.0 / theta[0],)

        result = residual_implicit_tangent(
            lambda u, th: (th[0] * u[0] - 4,), (2.0,), (1.0,), solver=solver
        )
        self.assertEqual(calls, [(2.0,)])
        self.assertAlmostEqual(result.tangent[0], -1.0, places=14)


class NonsymmetricTwoByTwoTests(unittest.TestCase):
    """AF-07 nonsymmetric system ``A = [[2,1],[0,3]]``, ``b = (1,3)``."""

    matrix = ((2.0, 1.0), (0.0, 3.0))

    def test_hand_transpose_solve(self) -> None:
        """U = (0, 1); lambda solves A' lambda = (1, 0) giving (1/2, -1/6)."""
        result = linear_implicit_adjoint(
            self.matrix,
            (1.0, 3.0),
            (0.0,),
            lambda u, th: u[0],
            goal_gradient=lambda u, th: ((1.0, 0.0), (0.0,)),
        )
        self.assertEqual(result.u, (0.0, 1.0))
        self.assertAlmostEqual(result.adjoint[0], 0.5, places=15)
        self.assertAlmostEqual(result.adjoint[1], -1 / 6, places=15)
        exact = exact_solve(mat_t(self.matrix), (1, 0))
        self.assertEqual(exact, [Fraction(1, 2), Fraction(-1, 6)])

    def test_wrong_transpose_fails_the_dot_test(self) -> None:
        """Solving with A instead of A' gives (1/2, 0), which the test rejects.

        The adjoint defining identity is ``<lambda, A v> = <q_u, v>`` for every
        ``v`` (``A' lambda = q_u``). The correct adjoint satisfies it for the
        unit vectors; the vector from the wrong system violates it for v = e2.
        """
        q_u = (Fraction(1), Fraction(0))
        wrong = exact_solve(self.matrix, q_u)
        self.assertEqual(wrong, [Fraction(1, 2), Fraction(0)])
        right = exact_solve(mat_t(self.matrix), q_u)
        columns = mat_t(self.matrix)  # columns of A are the rows of A'
        wrong_defect = [
            dot(wrong, col) - q for col, q in zip(columns, q_u, strict=True)
        ]
        right_defect = [
            dot(right, col) - q for col, q in zip(columns, q_u, strict=True)
        ]
        self.assertEqual(right_defect, [0, 0])
        self.assertEqual(wrong_defect, [0, Fraction(1, 2)])
        # The module returns the correct vector, not the wrong one.
        result = linear_implicit_adjoint(
            self.matrix,
            (1.0, 3.0),
            (0.0,),
            lambda u, th: u[0],
            goal_gradient=lambda u, th: ((1.0, 0.0), (0.0,)),
        )
        self.assertNotAlmostEqual(result.adjoint[1], 0.0, places=3)
        for col, q in zip(columns, (1.0, 0.0), strict=True):
            self.assertAlmostEqual(dot(result.adjoint, col), q, places=14)

    def test_automatic_goal_gradient_matches_explicit(self) -> None:
        """Goal gradients from forward AD equal the hand-written ones."""
        goal = lambda u, th: u[0] * u[1] + 0.5 * th[0] * u[0]  # noqa: E731
        auto = linear_implicit_adjoint(
            self.matrix,
            lambda th: (1.0, 3.0 + th[0]),
            (1.0,),
            goal,
            rhs_derivatives=((0.0, 1.0),),
        )
        explicit = linear_implicit_adjoint(
            self.matrix,
            lambda th: (1.0, 3.0 + th[0]),
            (1.0,),
            goal,
            rhs_derivatives=((0.0, 1.0),),
            goal_gradient=lambda u, th: (
                (u[1] + 0.5 * th[0], u[0]),
                (0.5 * u[0],),
            ),
        )
        self.assertEqual(auto.gradient, explicit.gradient)
        # Exact check at theta = 1: b = (1, 4), q_theta = u0 / 2, db = (0, 1).
        u = exact_solve(self.matrix, (1, 4))
        lam = exact_solve(mat_t(self.matrix), (u[1] + Fraction(1, 2), u[0]))
        expected = Fraction(1, 2) * u[0] + lam[1]  # q_theta + lambda' db
        self.assertAlmostEqual(auto.gradient[0], float(expected), places=14)


class FiveByFiveTests(unittest.TestCase):
    """Tangent, adjoint, exact fractions and central differences agree."""

    A0 = (
        (6, 1, 0, 2, -1),
        (0, 7, 1, 0, 1),
        (2, 0, 8, 1, 0),
        (1, -1, 0, 9, 2),
        (0, 2, 1, 0, 5),
    )
    A1 = (
        (1, 0, 0, 0, 0),
        (2, 1, 0, 0, 0),
        (0, 1, 0, 3, 0),
        (0, 0, 0, 0, 1),
        (1, 0, 0, 0, 0),
    )
    A2 = (
        (0, 0, 1, 0, 0),
        (0, 0, 0, 0, 0),
        (0, 0, 2, 0, 1),
        (0, 1, 0, 1, 0),
        (0, 0, 0, 0, 3),
    )
    B0 = (1, -2, 3, 0, 4)
    B1 = (0, 1, 0, 2, 0)
    B2 = (1, 0, 0, 0, -1)
    W = (1, 2, -1, 3, 1)

    @classmethod
    def system(cls, theta):
        """Return exact ``A(theta)`` and ``b(theta)`` for ``theta`` of length 2."""
        a = [
            [
                cls.A0[i][j] + theta[0] * cls.A1[i][j] + theta[1] * cls.A2[i][j]
                for j in range(5)
            ]
            for i in range(5)
        ]
        b = [cls.B0[i] + theta[0] * cls.B1[i] + theta[1] * cls.B2[i] for i in range(5)]
        return a, b

    @classmethod
    def goal(cls, u, theta):
        """Return ``q = sum w_i u_i^2 / 2 + theta0 theta1 u_0`` (any number type)."""
        return (
            sum(w * x * x for w, x in zip(cls.W, u, strict=True)) / 2
            + theta[0] * theta[1] * u[0]
        )

    @classmethod
    def exact_q(cls, theta):
        """Return ``q(u(theta), theta)`` with exact fractions."""
        a, b = cls.system(theta)
        return cls.goal(exact_solve(a, b), theta)

    def setUp(self) -> None:
        """Exact solution, tangents and gradient at theta = (3/10, -1/5)."""
        self.theta = (Fraction(3, 10), Fraction(-1, 5))
        self.theta_f = tuple(float(t) for t in self.theta)
        a, b = self.system(self.theta)
        self.u = exact_solve(a, b)
        self.tangents = []
        for ak, bk in ((self.A1, self.B1), (self.A2, self.B2)):
            rhs = [bk[i] - dot(ak[i], self.u) for i in range(5)]
            self.tangents.append(exact_solve(a, rhs))

    def derivative_lists(self):
        """Return the constant derivative lists for the module."""
        return (
            (self.A1, self.A2),
            (self.B1, self.B2),
        )

    def test_tangent_matches_exact_fractions(self) -> None:
        """Du along e_j equals the exactly computed tangent (rel 1e-13)."""
        d_a, d_b = self.derivative_lists()
        for j in range(2):
            direction = (1.0 if j == 0 else 0.0, 1.0 if j == 1 else 0.0)
            result = linear_implicit_tangent(
                lambda th: self.system(th)[0],
                lambda th: self.system(th)[1],
                self.theta_f,
                direction,
                matrix_derivatives=d_a,
                rhs_derivatives=d_b,
            )
            for got, want in zip(result.tangent, self.tangents[j], strict=True):
                self.assertAlmostEqual(got, float(want), delta=1e-13 * (1 + abs(want)))
            for got, want in zip(result.u, self.u, strict=True):
                self.assertAlmostEqual(got, float(want), delta=1e-13 * (1 + abs(want)))
            self.assertLess(result.certificate.tangent_residual, 1e-14)

    def test_adjoint_equals_tangent_route_and_finite_differences(self) -> None:
        """Adjoint gradient = W u . du + partials = central differences."""
        d_a, d_b = self.derivative_lists()
        result = linear_implicit_adjoint(
            lambda th: self.system(th)[0],
            lambda th: self.system(th)[1],
            self.theta_f,
            self.goal,
            matrix_derivatives=d_a,
            rhs_derivatives=d_b,
        )
        # Tangent route with exact fractions: chain rule on q.
        w_u = [w * x for w, x in zip(self.W, self.u, strict=True)]
        t0, t1 = self.theta
        via_tangent = [
            dot(w_u, self.tangents[0]) + t1 * self.u[0] + t0 * t1 * self.tangents[0][0],
            dot(w_u, self.tangents[1]) + t0 * self.u[0] + t0 * t1 * self.tangents[1][0],
        ]
        for got, want in zip(result.gradient, via_tangent, strict=True):
            self.assertAlmostEqual(got, float(want), delta=1e-12 * (1 + abs(want)))
        # Central differences of an independent exact solve (truncation only).
        h = Fraction(1, 1000)
        for j in range(2):
            plus = list(self.theta)
            minus = list(self.theta)
            plus[j] += h
            minus[j] -= h
            fd = (self.exact_q(plus) - self.exact_q(minus)) / (2 * h)
            self.assertAlmostEqual(result.gradient[j], float(fd), delta=1e-5)
        self.assertEqual(result.certificate.solves, 2)
        self.assertLess(result.certificate.adjoint_residual, 1e-14)

    def test_adjoint_dot_identity_with_tangent(self) -> None:
        """<lambda, db - dA u> equals <q_u, du> for each direction."""
        d_a, d_b = self.derivative_lists()
        result = linear_implicit_adjoint(
            lambda th: self.system(th)[0],
            lambda th: self.system(th)[1],
            self.theta_f,
            self.goal,
            matrix_derivatives=d_a,
            rhs_derivatives=d_b,
        )
        q_u = [w * x for w, x in zip(self.W, self.u, strict=True)]
        q_u[0] += self.theta[0] * self.theta[1]
        for j, (ak, bk) in enumerate(((self.A1, self.B1), (self.A2, self.B2))):
            rhs = [bk[i] - dot(ak[i], self.u) for i in range(5)]
            left = dot(result.adjoint, rhs)
            right = dot(q_u, self.tangents[j])
            self.assertAlmostEqual(left, float(right), delta=1e-12 * (1 + abs(right)))

    @unittest.skipUnless(HAS_NUMPY, "NumPy is not installed")
    def test_optional_numpy_comparator(self) -> None:
        """numpy.linalg.solve agrees on u and on the transposed solve."""
        import numpy as np

        a, b = self.system(self.theta)
        u = np.linalg.solve(np.array(a, dtype=float), np.array(b, dtype=float))
        result = linear_implicit_adjoint(
            lambda th: self.system(th)[0],
            lambda th: self.system(th)[1],
            self.theta_f,
            self.goal,
            matrix_derivatives=self.derivative_lists()[0],
            rhs_derivatives=self.derivative_lists()[1],
        )
        np.testing.assert_allclose(result.u, u, rtol=1e-12)
        q_u = np.array([w * x for w, x in zip(self.W, u, strict=True)], dtype=float)
        q_u[0] += self.theta_f[0] * self.theta_f[1]
        lam = np.linalg.solve(np.array(a, dtype=float).T, q_u)
        np.testing.assert_allclose(result.adjoint, lam, rtol=1e-11)


class NonlinearSystemTests(unittest.TestCase):
    """A 2-D nonlinear residual against an independent Newton solve."""

    @staticmethod
    def residual(u, theta):
        """Return ``F`` written with operators only (works on dual numbers)."""
        return (
            u[0] * u[0] + u[1] - theta[0],
            u[0] - u[1] * u[1] * u[1] + theta[1] * u[1],
        )

    @classmethod
    def newton(cls, theta, start=(1.5, 1.2)):
        """Solve ``F = 0`` with a plain Newton iteration and exact Jacobian."""
        u0, u1 = start
        for _ in range(60):
            f0, f1 = cls.residual((u0, u1), theta)
            # Jacobian [[2 u0, 1], [1, -3 u1^2 + theta1]] solved by Cramer.
            a, b, c, d = 2 * u0, 1.0, 1.0, -3 * u1 * u1 + theta[1]
            det = a * d - b * c
            u0 -= (d * f0 - b * f1) / det
            u1 -= (-c * f0 + a * f1) / det
        return (u0, u1)

    @staticmethod
    def goal(u, theta):
        """Return ``q = u0 u1 + theta0 u0``."""
        return u[0] * u[1] + theta[0] * u[0]

    def test_adjoint_tangent_and_finite_differences(self) -> None:
        """Gradient equals tangent-route chain rule and central differences."""
        theta = (2.0, 1.0)
        root = self.newton(theta)
        self.assertLess(max(abs(v) for v in self.residual(root, theta)), 1e-13)
        adjoint = residual_implicit_adjoint(
            self.residual, theta, self.goal, solver=self.newton
        )
        self.assertTrue(adjoint.certificate.certified)
        # Central differences of the re-solved goal (step 1e-5, truncation
        # about 1e-10).
        h = 1e-5
        for j in range(2):
            plus = list(theta)
            minus = list(theta)
            plus[j] += h
            minus[j] -= h
            fd = (
                self.goal(self.newton(plus, root), plus)
                - self.goal(self.newton(minus, root), minus)
            ) / (2 * h)
            self.assertAlmostEqual(adjoint.gradient[j], fd, delta=1e-7)
        # Tangent route: dq = q_u . du + q_theta . d along each unit direction.
        for j in range(2):
            direction = tuple(1.0 if k == j else 0.0 for k in range(2))
            tangent = residual_implicit_tangent(self.residual, theta, direction, u=root)
            q_u = (root[1] + theta[0], root[0])
            q_theta = (root[0], 0.0)
            chain = dot(q_u, tangent.tangent) + q_theta[j]
            self.assertAlmostEqual(adjoint.gradient[j], chain, delta=1e-12)

    def test_admath_residual_and_reported_certificate(self) -> None:
        """A residual using admath works with the AD Jacobian."""

        def residual(u, theta):
            return (admath.exp(u[0]) - theta[0],)

        result = residual_implicit_adjoint(
            residual, (math.e,), lambda u, th: u[0], u=(1.0,)
        )
        # u = ln(theta): dq/dtheta = 1/theta.
        self.assertAlmostEqual(result.gradient[0], 1 / math.e, places=14)
        self.assertLess(result.certificate.primal_residual, 1e-15)


class RefusalTests(unittest.TestCase):
    """Singular systems, bad shapes, bad values and bad arguments."""

    def test_singular_matrices_are_refused(self) -> None:
        """Exactly and numerically singular matrices raise SingularSystemError."""
        for matrix in (
            ((1.0, 2.0), (2.0, 4.0)),
            ((1.0, 1.0), (1.0, 1.0 + 1e-15)),
        ):
            with self.assertRaises(SingularSystemError):
                linear_implicit_tangent(matrix, (1.0, 1.0), (0.0,), (1.0,))

    def test_singular_f_u_with_zero_primal_residual(self) -> None:
        """F = u^2 - theta at theta = 0, u = 0 has F_u = 0: refused."""
        with self.assertRaises(SingularSystemError):
            residual_implicit_tangent(
                lambda u, th: (u[0] * u[0] - th[0],), (0.0,), (1.0,), u=(0.0,)
            )

    def test_pivot_test_is_the_only_conditioning_check(self) -> None:
        """Documents current behaviour: cond 4e9 passes the pivot test.

        The module does not estimate the condition number; the pivot rule of
        ``lu_solve`` and the backward error are the whole test, so an
        ill-conditioned but nonsingular matrix is accepted.
        """
        result = linear_implicit_tangent(
            ((1.0, 1.0), (1.0, 1.0 + 1e-9)),
            (2.0, 2.0),
            (0.0,),
            (1.0,),
        )
        self.assertEqual(len(result.u), 2)

    def test_large_backward_error_is_refused(self) -> None:
        """A solve whose residual is large raises, whatever the pivots were."""
        with mock.patch(
            "probstat.numerics.implicit_derivatives.lu_solve",
            return_value=(5.0, 5.0),
        ):
            with self.assertRaises(SingularSystemError):
                linear_implicit_tangent(
                    ((2.0, 0.0), (0.0, 2.0)), (1.0, 1.0), (0.0,), (1.0,)
                )

    def test_shape_and_value_errors(self) -> None:
        """Shape mismatches and non-finite numbers raise ImplicitDerivativeError."""
        a = ((2.0, 0.0), (0.0, 2.0))
        cases = (
            lambda: linear_implicit_tangent(a, (1.0,), (0.0,), (1.0,)),
            lambda: linear_implicit_tangent(a, (1.0, 1.0), (0.0,), (1.0, 2.0)),
            lambda: linear_implicit_tangent(
                ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), (1.0, 1.0), (0.0,), (1.0,)
            ),
            lambda: linear_implicit_tangent(
                a, (1.0, 1.0), (0.0,), (1.0,), matrix_derivatives=()
            ),
            lambda: linear_implicit_tangent(
                a,
                (1.0, 1.0),
                (0.0,),
                (1.0,),
                rhs_derivatives=((1.0, 2.0, 3.0),),
            ),
            lambda: linear_implicit_tangent(a, (1.0, math.nan), (0.0,), (1.0,)),
            lambda: linear_implicit_tangent(a, (1.0, 1.0), (math.inf,), (1.0,)),
            lambda: linear_implicit_tangent(
                a, (1.0, 1.0), (0.0,), (1.0,), tolerance=0.0
            ),
            lambda: linear_implicit_adjoint(
                a,
                (1.0, 1.0),
                (0.0,),
                lambda u, th: u[0],
                goal_gradient=lambda u, th: ((1.0,), (0.0,)),
            ),
            lambda: residual_implicit_tangent(
                lambda u, th: (u[0], u[0]), (0.0,), (1.0,), u=(1.0,)
            ),
            lambda: residual_implicit_tangent(
                lambda u, th: (u[0],),
                (0.0,),
                (1.0,),
                u=(1.0,),
                jacobian_u=lambda u, th: ((1.0, 2.0),),
            ),
        )
        for index, call in enumerate(cases):
            with self.subTest(case=index):
                with self.assertRaises(ImplicitDerivativeError):
                    call()

    def test_exactly_one_of_u_and_solver(self) -> None:
        """Giving both or neither of u and solver is refused."""

        def residual(u, theta):
            return (u[0] - theta[0],)

        with self.assertRaises(ImplicitDerivativeError):
            residual_implicit_tangent(residual, (1.0,), (1.0,))
        with self.assertRaises(ImplicitDerivativeError):
            residual_implicit_tangent(
                residual, (1.0,), (1.0,), u=(1.0,), solver=lambda th: (1.0,)
            )

    def test_error_hierarchy(self) -> None:
        """Both refusals are ImplicitDerivativeError and ValueError."""
        self.assertTrue(issubclass(SingularSystemError, ImplicitDerivativeError))
        self.assertTrue(issubclass(PrimalNotConvergedError, ImplicitDerivativeError))
        self.assertTrue(issubclass(ImplicitDerivativeError, ValueError))


if __name__ == "__main__":
    unittest.main()
