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

from uncertis.numerics import (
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
        # One solve for the derivative and one for the Newton correction.
        self.assertEqual(adjoint.certificate.solves, 2)
        self.assertEqual(tangent.certificate.solves, 2)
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
        # |F| = |2 * 2.1 - 4| = 0.2; the Newton correction is 0.2 / 2 = 0.1,
        # relative to |u| = 2.1.
        self.assertAlmostEqual(cert.primal_residual_norm, 0.2, places=12)
        self.assertAlmostEqual(cert.primal_residual, 0.1 / 2.1, places=12)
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

    def test_tangent_along_a_general_direction(self) -> None:
        """D = (0.7, -1.3): du = 0.7 t0 - 1.3 t1 from exact fractions."""
        d_a, d_b = self.derivative_lists()
        result = linear_implicit_tangent(
            lambda th: self.system(th)[0],
            lambda th: self.system(th)[1],
            self.theta_f,
            (0.7, -1.3),
            matrix_derivatives=d_a,
            rhs_derivatives=d_b,
        )
        for i in range(5):
            want = 0.7 * float(self.tangents[0][i]) - 1.3 * float(self.tangents[1][i])
            self.assertAlmostEqual(result.tangent[i], want, delta=1e-13)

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
            # Truncation of the central difference at h = 1e-5 is about 1e-10;
            # observed 5.7e-11 and 5.0e-13.
            self.assertAlmostEqual(adjoint.gradient[j], fd, delta=1e-9)
        # The tangent against central differences of the re-solved root, along
        # a non-unit direction (same truncation bound).
        direction = (0.7, -1.3)
        tangent = residual_implicit_tangent(self.residual, theta, direction, u=root)
        plus = tuple(t + h * d for t, d in zip(theta, direction, strict=True))
        minus = tuple(t - h * d for t, d in zip(theta, direction, strict=True))
        u_plus = self.newton(plus, root)
        u_minus = self.newton(minus, root)
        for got, hi, lo in zip(tangent.tangent, u_plus, u_minus, strict=True):
            self.assertAlmostEqual(got, (hi - lo) / (2 * h), delta=1e-9)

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


class ScaleInvarianceTests(unittest.TestCase):
    """The primal test uses the Newton correction, so it ignores row scaling."""

    @staticmethod
    def make(scale):
        """Return ``F = scale * (theta u - 4e-9)``, whose root is 4e-9 / theta."""
        return lambda u, th: (scale * (th[0] * u[0] - 4e-9),)

    def test_small_scale_wrong_points_are_refused_at_both_scalings(self) -> None:
        """U = 0 and u = 2e-9 are 100 % and 50 % off, at scale 1 and 1e9."""
        for scale in (1.0, 1e9):
            for wrong in (0.0, 2e-9):
                with self.subTest(scale=scale, u=wrong):
                    with self.assertRaises(PrimalNotConvergedError):
                        residual_implicit_tangent(
                            self.make(scale), (1.0,), (1.0,), u=(wrong,)
                        )

    def test_small_scale_root_is_certified_at_both_scalings(self) -> None:
        """At the root 4e-9 the tangent is -u/theta = -4e-9 for either scaling."""
        for scale in (1.0, 1e9, 1e-9):
            with self.subTest(scale=scale):
                result = residual_implicit_tangent(
                    self.make(scale), (1.0,), (1.0,), u=(4e-9,)
                )
                self.assertTrue(result.certificate.certified)
                self.assertAlmostEqual(result.tangent[0], -4e-9, delta=1e-20)

    def test_refusal_message_describes_the_newton_correction(self) -> None:
        """The message names the relative Newton correction and u_floor."""
        with self.assertRaises(PrimalNotConvergedError) as caught:
            residual_implicit_tangent(self.make(1.0), (1.0,), (1.0,), u=(0.0,))
        text = str(caught.exception)
        self.assertIn("Newton correction", text)
        self.assertIn("u_floor", text)

    def test_flagged_value_shows_the_error(self) -> None:
        """With the opt-in, u = 0 is flagged and its tangent is wrong (0)."""
        result = residual_implicit_tangent(
            self.make(1.0), (1.0,), (1.0,), u=(0.0,), allow_uncertified=True
        )
        self.assertFalse(result.certificate.certified)
        self.assertEqual(result.tangent[0], 0.0)
        # |delta| = 4e-9 against the floor 1e-12.
        self.assertAlmostEqual(result.certificate.primal_residual, 4e3, delta=1e-6)

    def test_u_floor_sets_the_unit_of_a_zero_root(self) -> None:
        """A caller who works in 1e-9 units can accept u = 0 with u_floor=1."""
        result = residual_implicit_tangent(
            self.make(1.0), (1.0,), (1.0,), u=(0.0,), u_floor=1.0, tolerance=1e-8
        )
        self.assertTrue(result.certificate.certified)

    def test_large_scale_wrong_point_is_refused(self) -> None:
        """F = theta u - 4e9 at u = 3.9e9 (2.5 % off) is refused as well."""
        with self.assertRaises(PrimalNotConvergedError):
            residual_implicit_tangent(
                lambda u, th: (th[0] * u[0] - 4e9,), (1.0,), (1.0,), u=(3.9e9,)
            )


class AdjointTransposeGateTests(unittest.TestCase):
    """The adjoint residual is built from A itself and sees a wrong transpose."""

    def test_wrong_transpose_is_refused(self) -> None:
        """If the transpose step returns A, the vector (1/2, 0) is rejected."""
        with mock.patch(
            "uncertis.numerics.implicit.tangent_adjoint.transpose", lambda m: m
        ):
            with self.assertRaises(ImplicitDerivativeError) as caught:
                linear_implicit_adjoint(
                    ((2.0, 1.0), (0.0, 3.0)),
                    (1.0, 3.0),
                    (0.0,),
                    lambda u, th: u[0],
                    goal_gradient=lambda u, th: ((1.0, 0.0), (0.0,)),
                )
        self.assertIn("adjoint residual", str(caught.exception))
        self.assertNotIsInstance(caught.exception, SingularSystemError)

    def test_adjoint_residual_of_the_right_vector_is_tiny(self) -> None:
        """The reported adjoint residual of the correct vector is at roundoff."""
        result = linear_implicit_adjoint(
            ((2.0, 1.0), (0.0, 3.0)),
            (1.0, 3.0),
            (0.0,),
            lambda u, th: u[0],
            goal_gradient=lambda u, th: ((1.0, 0.0), (0.0,)),
        )
        self.assertLess(result.certificate.adjoint_residual, 1e-15)


class RectangularJacobianTests(unittest.TestCase):
    """Three unknowns, two parameters: an explicit 3 x 2 ``F_theta``.

    ``F = (u0^3 + t0 u1 - 2, u1 u2 - t1 + u0, u2 + t0 t1 u0 - 1.5)`` and the
    goal ``q = u0 u1 + t1 u2^2`` at ``theta = (0.8, 1.3)``. The oracle is a
    central difference of an independent Newton re-solve (own Jacobian, exact
    rational elimination), not the module.
    """

    theta = (0.8, 1.3)

    @staticmethod
    def residual(u, th):
        """Return F for numbers or duals."""
        return (
            u[0] ** 3 + th[0] * u[1] - 2.0,
            u[1] * u[2] - th[1] + u[0],
            u[2] + th[0] * th[1] * u[0] - 1.5,
        )

    @staticmethod
    def goal(u, th):
        """Return q."""
        return u[0] * u[1] + th[1] * u[2] * u[2]

    @staticmethod
    def jac_u(u, th):
        """Return the 3 x 3 Jacobian in u."""
        return (
            (3 * u[0] ** 2, th[0], 0.0),
            (1.0, u[2], u[1]),
            (th[0] * th[1], 0.0, 1.0),
        )

    @staticmethod
    def jac_theta(u, th):
        """Return the 3 x 2 Jacobian in theta."""
        return (
            (u[1], 0.0),
            (0.0, -1.0),
            (th[1] * u[0], th[0] * u[0]),
        )

    @classmethod
    def newton(cls, th, start=(1.2, 0.4, 0.3)):
        """Newton iteration with exact rational linear solves."""
        u = list(start)
        for _ in range(40):
            f = cls.residual(u, th)
            step = exact_solve(cls.jac_u(u, th), f)
            u = [x - float(d) for x, d in zip(u, step, strict=True)]
        return tuple(u)

    def test_explicit_rectangular_jacobian_matches_finite_differences(self) -> None:
        """Tangent along a non-unit direction and the gradient agree with FD."""
        root = self.newton(self.theta)
        self.assertLess(max(abs(v) for v in self.residual(root, self.theta)), 1e-14)
        direction = (0.7, -1.3)
        tangent = residual_implicit_tangent(
            self.residual,
            self.theta,
            direction,
            u=root,
            jacobian_u=self.jac_u,
            jacobian_theta=self.jac_theta,
        )

        # Richardson-extrapolated central differences, (4 D(h) - D(2h)) / 3 with
        # h = 3e-5. The higher derivatives are large (plain central differences
        # are off by 1e-6 at h = 3e-5); scanning h gave 1.8e-10 at 1e-4, 8.3e-11 at 3e-5
        # and 5.4e-11 at 1e-5, a floor set by roundoff of the re-solves over h.
        # The comparison bound 5e-10 is that floor with a margin of 6.
        def richardson(function, direction_vector):
            """Return d/dt function(theta + t d) at t = 0, componentwise."""

            def central(h):
                hi = function(
                    tuple(
                        t + h * d
                        for t, d in zip(self.theta, direction_vector, strict=True)
                    )
                )
                lo = function(
                    tuple(
                        t - h * d
                        for t, d in zip(self.theta, direction_vector, strict=True)
                    )
                )
                return [(a - b) / (2 * h) for a, b in zip(hi, lo, strict=True)]

            fine, coarse = central(3e-5), central(6e-5)
            return [(4 * f - c) / 3 for f, c in zip(fine, coarse, strict=True)]

        fd_tangent = richardson(lambda th: self.newton(th, root), direction)
        for got, want in zip(tangent.tangent, fd_tangent, strict=True):
            self.assertAlmostEqual(got, want, delta=5e-10)
        adjoint = residual_implicit_adjoint(
            self.residual,
            self.theta,
            self.goal,
            u=root,
            jacobian_u=self.jac_u,
            jacobian_theta=self.jac_theta,
        )
        for j in range(2):
            unit = tuple(1.0 if k == j else 0.0 for k in range(2))
            (fd,) = richardson(lambda th: (self.goal(self.newton(th, root), th),), unit)
            self.assertAlmostEqual(adjoint.gradient[j], fd, delta=5e-10)
        # Automatic Jacobians give the same numbers as the explicit ones.
        auto = residual_implicit_adjoint(self.residual, self.theta, self.goal, u=root)
        for got, want in zip(auto.gradient, adjoint.gradient, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)

    def test_transposed_jacobian_theta_is_refused_by_shape(self) -> None:
        """A 2 x 3 ``F_theta`` (transposed) is refused, not misread."""
        root = self.newton(self.theta)
        with self.assertRaises(ImplicitDerivativeError):
            residual_implicit_tangent(
                self.residual,
                self.theta,
                (1.0, 0.0),
                u=root,
                jacobian_u=self.jac_u,
                jacobian_theta=lambda u, th: tuple(
                    zip(*self.jac_theta(u, th), strict=True)
                ),
            )


class ModuleStabilityTests(unittest.TestCase):
    """The module-level label overrides the stable package label."""

    def test_module_entry_and_package_fallback(self) -> None:
        """A listed module (and names below it) is experimental."""
        from uncertis.core import MODULE_STABILITY, package_stability

        self.assertEqual(
            MODULE_STABILITY["numerics.implicit.tangent_adjoint"], "experimental"
        )
        self.assertEqual(
            package_stability("numerics.implicit.tangent_adjoint"), "experimental"
        )
        self.assertEqual(
            package_stability("uncertis.numerics.implicit.tangent_adjoint.x"),
            "experimental",
        )
        self.assertEqual(package_stability("numerics"), "stable")
        self.assertEqual(
            package_stability("numerics.implicit.tangent_adjointX"), "stable"
        )
        self.assertEqual(
            package_stability("uncertis.numerics.autodiff.forward"), "stable"
        )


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
            "uncertis.numerics.implicit.tangent_adjoint.lu_solve",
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
            # D2: unusable goal values and malformed goal gradients.
            lambda: linear_implicit_adjoint(
                a, (1.0, 1.0), (0.0,), lambda u, th: math.nan
            ),
            lambda: linear_implicit_adjoint(
                a, (1.0, 1.0), (0.0,), lambda u, th: math.inf
            ),
            lambda: linear_implicit_adjoint(
                a, (1.0, 1.0), (0.0,), lambda u, th: (1.0, 2.0)
            ),
            lambda: linear_implicit_adjoint(
                a,
                (1.0, 1.0),
                (0.0,),
                lambda u, th: u[0],
                goal_gradient=lambda u, th: ((1.0, 0.0), (0.0,), (0.0,)),
            ),
            lambda: linear_implicit_adjoint(
                a,
                (1.0, 1.0),
                (0.0,),
                lambda u, th: u[0],
                goal_gradient=lambda u, th: 1.0,
            ),
            lambda: residual_implicit_adjoint(
                lambda u, th: (u[0] - th[0],),
                (1.0,),
                lambda u, th: math.nan,
                u=(1.0,),
            ),
            # Callable A or b without derivatives would silently mean zero.
            lambda: linear_implicit_tangent(lambda th: a, (1.0, 1.0), (0.0,), (1.0,)),
            lambda: linear_implicit_tangent(a, lambda th: (1.0, 1.0), (0.0,), (1.0,)),
            lambda: linear_implicit_adjoint(
                lambda th: a, (1.0, 1.0), (0.0,), lambda u, th: u[0]
            ),
            lambda: residual_implicit_tangent(
                lambda u, th: (u[0] - th[0],),
                (1.0,),
                (1.0,),
                u=(1.0,),
                u_floor=0.0,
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
