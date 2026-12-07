"""Guard branches of the Krylov solvers, MINRES and MINRES-QLP.

Expected values are closed forms written in each docstring: a scalar operator
``s`` with data ``b`` has the solution ``b / s``; the power-iteration estimate
of ``diag(2, 1)`` lies between its smallest and largest singular value, 1 and
2; the preconditioned MINRES run on ``A = 2 I`` with data ``e_1`` ends after one
Lanczos step with ``x = e_1 / 2`` because ``e_1`` is an eigenvector.

References:
    [EQ-LINALG-KRY-001], [EQ-LINALG-KRY-002], [EQ-LINALG-KRY-012],
    [EQ-LINALG-PMR-001], [REF-LANCZOS-1950]. Every case names the closed form
    it checks.

"""

from __future__ import annotations

import unittest

from uncertis.numerics.linalg import (
    cgls,
    conjugate_gradient,
    hutchinson_trace,
    lanczos_eigenpairs,
    lsmr,
    lsqr,
    minres,
    minres_qlp,
    power_iteration,
    randomized_svd,
)
from uncertis.numerics.linalg.minres import check_operator_symmetry
from uncertis.numerics.linalg.operators import (
    CallbackOperator,
    DenseOperator,
    IdentityOperator,
)


def _empty_range() -> CallbackOperator:
    """Return an operator from two unknowns to an empty range.

    References:
        [EQ-LINALG-OP-001]. The operator has shape ``(0, 2)``.

    """
    return CallbackOperator((0, 2), lambda v: (), lambda v: (0.0, 0.0))


def _rectangle() -> DenseOperator:
    """Return the 2 x 3 matrix ``[[1, 0, 0], [0, 1, 0]]``.

    References:
        [EQ-LINALG-OP-001]. No equation is evaluated.

    """
    return DenseOperator(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))


class SolverInputRefusals(unittest.TestCase):
    """The solvers refuse an operator or option they cannot work with."""

    def test_operator_with_an_empty_range_is_refused(self) -> None:
        """A shape ``(0, 2)`` has no data vector to fit."""
        for solver in (cgls, lsqr, lsmr):
            with self.subTest(solver=solver.__name__):
                with self.assertRaisesRegex(ValueError, "non-empty dimensions"):
                    solver(_empty_range(), ())

    def test_tolerance_must_be_a_real_number(self) -> None:
        """A string tolerance is a type error naming the argument."""
        operator = DenseOperator(((1.0, 0.0), (0.0, 2.0)))
        with self.assertRaisesRegex(TypeError, "atol must be a real number"):
            lsqr(operator, (1.0, 1.0), atol="1e-8")  # type: ignore[arg-type]

    def test_condition_limit_must_exceed_one(self) -> None:
        """A limit of one would stop every run at once and is refused."""
        operator = DenseOperator(((1.0, 0.0), (0.0, 2.0)))
        for solver in (lsqr, lsmr):
            with self.subTest(solver=solver.__name__):
                with self.assertRaisesRegex(ValueError, "must exceed one"):
                    solver(operator, (1.0, 1.0), condition_limit=1.0)

    def test_conjugate_gradient_needs_a_square_operator(self) -> None:
        """A 2 x 3 operator has no symmetric positive definite reading."""
        with self.assertRaisesRegex(ValueError, "needs a square operator"):
            conjugate_gradient(_rectangle(), (1.0, 1.0))


class SpectralAndRandomizedGuards(unittest.TestCase):
    """The estimators refuse shapes and counts that do not fit."""

    def test_power_iteration_stops_at_the_cap_without_claiming_convergence(
        self,
    ) -> None:
        """One iteration on ``diag(2, 1)`` cannot show a small relative change.

        The estimate ``||A v||`` for a unit ``v`` lies between the smallest and
        largest singular values, 1 and 2, and the run is reported as not
        converged because the first iteration has no earlier estimate to
        compare with.
        """
        result = power_iteration(
            DenseOperator(((2.0, 0.0), (0.0, 1.0))), max_iterations=1
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.iterations, 1)
        self.assertGreaterEqual(result.estimate, 1.0 - 1e-15)
        self.assertLessEqual(result.estimate, 2.0 + 1e-15)

    def test_lanczos_needs_a_square_operator(self) -> None:
        """A 2 x 3 operator has no eigenpairs."""
        with self.assertRaisesRegex(ValueError, "needs a square operator"):
            lanczos_eigenpairs(_rectangle(), 2)

    def test_lanczos_steps_may_not_exceed_the_dimension(self) -> None:
        """Three steps on a 2 x 2 operator would leave the space."""
        with self.assertRaisesRegex(ValueError, "must not exceed the dimension"):
            lanczos_eigenpairs(IdentityOperator(2), 3)

    def test_hutchinson_needs_a_square_operator(self) -> None:
        """The trace of a 2 x 3 operator is not defined."""
        with self.assertRaisesRegex(ValueError, "needs a square operator"):
            hutchinson_trace(_rectangle())

    def test_randomized_svd_refuses_negative_counts(self) -> None:
        """Negative oversampling or power passes are not counts."""
        operator = DenseOperator(((2.0, 0.0), (0.0, 1.0)))
        with self.assertRaisesRegex(ValueError, "oversampling must be"):
            randomized_svd(operator, 1, oversampling=-1)
        with self.assertRaisesRegex(ValueError, "power_iterations must be"):
            randomized_svd(operator, 1, power_iterations=-1)


class ScaleBreakdowns(unittest.TestCase):
    """Beyond the documented scale range a run ends with a flagged breakdown."""

    def test_lsqr_on_data_of_scale_1e160_reports_breakdown_not_convergence(
        self,
    ) -> None:
        """``A = [1e160]`` and ``b = [1e160]`` have the solution ``1``.

        The squared norm ``(1e160)^2`` overflows the recurrence scalars, which
        the documentation lists as a non-finite recurrence value ending the
        run with ``"breakdown"``: ``converged`` must be false. (The iterate is
        in fact ``1``; the flag says only that the run cannot be certified.)
        """
        result = lsqr(DenseOperator(((1e160,),)), (1e160,))
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "breakdown")

    def test_lsmr_on_a_tiny_operator_reports_breakdown(self) -> None:
        """``A = [1e-200]`` squares to an underflowing recurrence scalar.

        The run is flagged as a breakdown and not converged; the documented
        scale range excludes operators this far from one.
        """
        result = lsmr(DenseOperator(((1e-200,),)), (1.0,))
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "breakdown")


class MinresGuards(unittest.TestCase):
    """MINRES refuses a symmetry probe of a non-square operator."""

    def test_symmetry_probe_needs_a_square_operator(self) -> None:
        """A 2 x 3 operator cannot be symmetric."""
        with self.assertRaisesRegex(ValueError, "needs a square operator"):
            check_operator_symmetry(_rectangle())

    def test_invariant_krylov_space_under_a_preconditioner(self) -> None:
        """``A = 2 I``, ``P = I``, ``b = e_1`` is solved by ``x = e_1 / 2``.

        The first residual vector is an eigenvector, so ``y = A z - alpha v``
        is exactly zero and the second Lanczos coefficient vanishes.
        """
        result = minres(
            DenseOperator(((2.0, 0.0), (0.0, 2.0))),
            (1.0, 0.0),
            preconditioner=IdentityOperator(2),
        )
        self.assertTrue(result.converged)
        self.assertEqual(result.solution, (0.5, 0.0))

    def test_invariant_space_that_misses_a_tiny_tolerance_is_a_breakdown(
        self,
    ) -> None:
        """``A = 49 I``, ``P = I``, ``b = e_1``, tolerance ``1e-300``.

        The Krylov space is invariant after one step, so the recursive
        residual is exactly zero, while ``49 * fl(1/49) = 1 - 2^-53`` leaves a
        true residual of about ``1.1e-16``, above ``1e-300 ||b||``. The run
        must not claim convergence: it ends as a breakdown, with the iterate
        equal to ``1/49`` to the rounding of one division.
        """
        result = minres(
            DenseOperator(((49.0, 0.0), (0.0, 49.0))),
            (1.0, 0.0),
            tolerance=1e-300,
            preconditioner=IdentityOperator(2),
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "breakdown")
        self.assertAlmostEqual(result.solution[0], 1.0 / 49.0, delta=1e-17)


class MinresQlpGuards(unittest.TestCase):
    """MINRES-QLP checks a preconditioner and reports non-finite recurrences."""

    def test_preconditioner_must_be_symmetric(self) -> None:
        """``P = [[1, 1/2], [0, 1]]`` fails the probe ``u'Pw = w'Pu``."""
        with self.assertRaisesRegex(ValueError, "preconditioner is not symmetric"):
            minres_qlp(
                DenseOperator(((2.0, 0.0), (0.0, 2.0))),
                (1.0, 1.0),
                preconditioner=DenseOperator(((1.0, 0.5), (0.0, 1.0))),
            )

    def test_skipping_the_probe_saves_exactly_two_products(self) -> None:
        """``A = [[2, 1], [1, 3]]``, ``b = (1, 2)`` has ``x = (1/5, 3/5)``.

        Cramer's rule with determinant 5 gives ``x_1 = (3 - 2) / 5`` and
        ``x_2 = (4 - 1) / 5``. The probe costs two counted products, so the
        run with ``symmetry_tolerance=None`` counts two fewer.
        """
        operator = DenseOperator(((2.0, 1.0), (1.0, 3.0)))
        probed = minres_qlp(operator, (1.0, 2.0))
        unprobed = minres_qlp(operator, (1.0, 2.0), symmetry_tolerance=None)
        for result in (probed, unprobed):
            self.assertAlmostEqual(result.solution[0], 0.2, delta=1e-14)
            self.assertAlmostEqual(result.solution[1], 0.6, delta=1e-14)
        self.assertEqual(probed.counts.forward - unprobed.counts.forward, 2)

    def test_scalar_operator_needs_no_symmetry_probe(self) -> None:
        """``A = [4]``, ``b = [2]`` has ``x = 1/2`` and needs no symmetry probe.

        A 1 x 1 operator is symmetric; the probe is made only for ``n > 1``.
        """
        result = minres_qlp(DenseOperator(((4.0,),)), (2.0,))
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.solution[0], 0.5, delta=1e-15)

    def test_indefinite_preconditioner_is_a_flagged_breakdown(self) -> None:
        """``P = diag(1, -1)`` is symmetric but not positive definite.

        For ``b = e_1`` the start is fine (``b'Pb = 1``) while the first
        Lanczos vector has ``q'z = -2 < 0``: the run stops as a
        preconditioner breakdown and is not converged.
        """
        result = minres_qlp(
            DenseOperator(((2.0, 1.0), (1.0, 2.0))),
            (1.0, 0.0),
            preconditioner=DenseOperator(((1.0, 0.0), (0.0, -1.0))),
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "preconditioner_breakdown")

    def test_exact_preconditioned_solution_is_returned(self) -> None:
        """``A = 2 I``, ``P = I``, ``b = e_1``: the solution is ``e_1 / 2``.

        ``e_1`` is an eigenvector, so the second Lanczos vector vanishes and
        the iterate is exact, with a true residual of exactly zero.
        """
        result = minres_qlp(
            DenseOperator(((2.0, 0.0), (0.0, 2.0))),
            (1.0, 0.0),
            preconditioner=IdentityOperator(2),
        )
        self.assertEqual(result.solution, (0.5, 0.0))
        self.assertEqual(result.true_residual_norm, 0.0)

    def test_overflowing_lanczos_coefficient_is_a_breakdown(self) -> None:
        """``A = c [[0, 1, 1], [1, 0, 0], [1, 0, 0]]`` with ``c = 1.7e308``.

        For ``b = e_1``: ``A e_1 = c (0, 1, 1)`` has ``alpha = 0`` and norm
        ``c sqrt(2) = 2.4e308``, beyond the largest double, so ``beta_2`` is
        infinite and the run ends as a non-converged breakdown.
        """
        c = 1.7e308
        result = minres_qlp(
            DenseOperator(((0.0, c, c), (c, 0.0, 0.0), (c, 0.0, 0.0))),
            (1.0, 0.0, 0.0),
            symmetry_tolerance=None,
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "breakdown")

    def test_overflowing_rotation_radius_is_a_breakdown(self) -> None:
        """``A = c [[1, 1], [1, 0]]`` with ``c = 1.7e308``, ``b = e_1``.

        ``alpha = c`` and ``beta_2 = c`` are finite but ``sqrt(alpha^2 +
        beta_2^2) = 2.4e308`` is not, so the rotation radius overflows and the
        run ends as a non-converged breakdown.
        """
        c = 1.7e308
        result = minres_qlp(
            DenseOperator(((c, c), (c, 0.0))), (1.0, 0.0), symmetry_tolerance=None
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "breakdown")


if __name__ == "__main__":
    unittest.main()
