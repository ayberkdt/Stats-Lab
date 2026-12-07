"""Guard branches of the equality-constrained QP solver and its residual helper.

Every case uses a problem whose answer is derived by hand in the docstring:
``min 1/2 x'Hx + q'x`` with ``H = 2 I`` has the stationarity condition
``2 x + q + A'lambda = 0``. Refusals are asserted by exception type and by the
fragment of the message that names the reason.

References:
    [EQ-OPT-QP-001] for the KKT system, [REF-NOCEDAL-WRIGHT-2006, Chapter 16]
    for the null-space and range-space routes.

"""

from __future__ import annotations

import unittest

from uncertis.numerics.optimize.convex.equality_qp import (
    kkt_residual,
    solve_equality_qp,
)

H2 = [[2.0, 0.0], [0.0, 2.0]]


class KktResidualRefusalTests(unittest.TestCase):
    """``kkt_residual`` refuses inputs whose shapes disagree."""

    def test_linear_term_of_wrong_length(self) -> None:
        """A linear term of length 3 against a 2 x 2 Hessian is refused."""
        with self.assertRaisesRegex(ValueError, "linear and x must match"):
            kkt_residual(H2, [0.0, 0.0, 0.0], None, None, [0.0, 0.0], ())

    def test_point_of_wrong_length(self) -> None:
        """A point of length 1 against a 2 x 2 Hessian is refused."""
        with self.assertRaisesRegex(ValueError, "linear and x must match"):
            kkt_residual(H2, [0.0, 0.0], None, None, [0.0], ())

    def test_multipliers_without_constraints(self) -> None:
        """Multipliers given although there is no Jacobian are refused."""
        with self.assertRaisesRegex(ValueError, "multipliers must be empty"):
            kkt_residual(H2, [0.0, 0.0], None, None, [0.0, 0.0], [1.0])

    def test_jacobian_columns_do_not_match(self) -> None:
        """A Jacobian with three columns against n = 2 is refused."""
        with self.assertRaisesRegex(ValueError, "jacobian, rhs and multipliers"):
            kkt_residual(H2, [0.0, 0.0], [[1.0, 0.0, 0.0]], [1.0], [0.0, 0.0], [0.0])

    def test_rhs_does_not_match_rows(self) -> None:
        """A right-hand side of length 2 for one row is refused."""
        with self.assertRaisesRegex(ValueError, "jacobian, rhs and multipliers"):
            kkt_residual(H2, [0.0, 0.0], [[1.0, 0.0]], [1.0, 2.0], [0.0, 0.0], [0.0])

    def test_multipliers_do_not_match_rows(self) -> None:
        """Two multipliers for one row are refused."""
        with self.assertRaisesRegex(ValueError, "jacobian, rhs and multipliers"):
            kkt_residual(H2, [0.0, 0.0], [[1.0, 0.0]], [1.0], [0.0, 0.0], [0.0, 0.0])


class SolveEqualityQPOptionTests(unittest.TestCase):
    """Option validation of ``solve_equality_qp``."""

    def test_regularization_must_be_a_real(self) -> None:
        """A string shift raises TypeError naming the argument."""
        with self.assertRaisesRegex(TypeError, "regularization must be a real"):
            solve_equality_qp(H2, [0.0, 0.0], regularization="small")  # type: ignore[arg-type]

    def test_boolean_is_not_a_real(self) -> None:
        """A boolean tolerance is not accepted as the number 1."""
        with self.assertRaisesRegex(TypeError, "tolerance must be a real"):
            solve_equality_qp(H2, [0.0, 0.0], tolerance=True)  # type: ignore[arg-type]

    def test_unknown_redundancy_policy(self) -> None:
        """Only ``refuse`` and ``drop`` are policies."""
        with self.assertRaisesRegex(ValueError, "redundant_constraints"):
            solve_equality_qp(
                H2,
                [0.0, 0.0],
                redundant_constraints="ignore",  # type: ignore[arg-type]
            )

    def test_constraint_scaling_must_be_bool(self) -> None:
        """An integer flag is refused."""
        with self.assertRaisesRegex(TypeError, "constraint_scaling must be bool"):
            solve_equality_qp(H2, [0.0, 0.0], constraint_scaling=1)  # type: ignore[arg-type]


class NullspaceRouteTests(unittest.TestCase):
    """The null-space route on the two degenerate shapes of the basis."""

    def test_no_constraints(self) -> None:
        """Without rows the minimizer is ``-H^-1 q``.

        With ``H = 2 I`` and ``q = (1, -2)`` the stationary point is
        ``(-1/2, 1)``; all arithmetic is exact in binary floating point.
        """
        result = solve_equality_qp(H2, [1.0, -2.0], method="nullspace")
        self.assertEqual(result.status, "converged")
        self.assertEqual(result.method, "nullspace")
        self.assertEqual(result.x, (-0.5, 1.0))
        self.assertEqual(result.multipliers, ())

    def test_constraints_fix_the_point(self) -> None:
        """Two independent rows in two unknowns leave an empty null space.

        ``x = (1, 1)`` is forced; stationarity ``2 x + q + A'lambda = 0`` with
        ``A = I`` and ``q = (1, -2)`` gives ``lambda = (-3, 0)``.
        """
        result = solve_equality_qp(
            H2, [1.0, -2.0], [[1.0, 0.0], [0.0, 1.0]], [1.0, 1.0], method="nullspace"
        )
        self.assertEqual(result.status, "converged")
        self.assertEqual(result.x, (1.0, 1.0))
        self.assertEqual(result.multipliers, (-3.0, 0.0))


class IllConditionedRowsTests(unittest.TestCase):
    """Rows that pass a zero rank tolerance but are numerically dependent."""

    ROWS = [[1.0, 1.0], [1.0, 1.0 + 2.0**-52]]

    def test_schur_complement_not_positive_definite(self) -> None:
        """The Schur route reports ``singular_system`` instead of a point.

        The two rows differ by one unit in the last place, so
        ``A H^-1 A'`` has a determinant of order ``2**-104`` that the Cholesky
        factor cannot resolve. No point is returned as a solution.
        """
        result = solve_equality_qp(
            H2, [0.0, 0.0], self.ROWS, [1.0, 1.0], method="schur", rank_tolerance=0.0
        )
        self.assertEqual(result.status, "singular")
        self.assertEqual(result.stop_reason, "singular_system")
        self.assertFalse(result.converged)
        self.assertIsNone(result.x)

    def test_kkt_route_reports_singular_system(self) -> None:
        """The indefinite factorization of the same system refuses as well."""
        result = solve_equality_qp(
            H2, [0.0, 0.0], self.ROWS, [1.0, 1.0], method="kkt", rank_tolerance=0.0
        )
        self.assertEqual(result.status, "singular")
        self.assertEqual(result.stop_reason, "singular_system")
        self.assertIsNone(result.x)


class UnverifiedCurvatureTests(unittest.TestCase):
    """A rank-one positive semidefinite Hessian with a zero curvature bound."""

    def test_rounding_level_negative_eigenvalue_is_not_certified(self) -> None:
        """``H = v v'`` with ``v = (7, 1/2, 1/2)`` is exactly representable.

        It is positive semidefinite, so no direction of negative curvature
        exists. With ``curvature_tolerance = 0`` the eigenvalue solver may
        return a rounding-level negative value; the solver must then refuse
        with ``singular`` and must not certify unboundedness.
        """
        v = (7.0, 0.5, 0.5)
        h = [[a * b for b in v] for a in v]
        result = solve_equality_qp(h, list(v), curvature_tolerance=0.0)
        self.assertEqual(result.status, "singular")
        self.assertNotEqual(result.status, "unbounded_certified")
        self.assertFalse(result.converged)
        self.assertIsNone(result.x)


if __name__ == "__main__":
    unittest.main()
