"""Guard branches of the proximal maps and the first-order splitting methods.

Expected values are closed forms: soft thresholding ``sign(v) max(|v| - t, 0)``
solves ``min t |x| + 1/2 (x - v)^2``, so the lasso ``min 1/2 |x - b|^2 +
lam |x|_1`` has the solution ``soft(b, lam)`` and every splitting method must
reach it. Refusals are asserted by exception type and the message fragment that
names the reason; failed runs by the stop reason and ``converged`` being false.

References:
    [EQ-OPT-PROX-001] for soft thresholding, [EQ-OPT-PROX-005] for the ball
    projections, [EQ-OPT-PROX-006] to [EQ-OPT-PROX-011] for the iterations,
    [REF-BECK-TEBOULLE-2009], [REF-CHAMBOLLE-POCK-2011], [REF-BOYD-ETAL-2011].

"""

from __future__ import annotations

import unittest

from uncertis.numerics.linalg import IdentityOperator
from uncertis.numerics.optimize.convex.proximal import (
    admm,
    fista,
    ista,
    primal_dual_hybrid_gradient,
    project_l2_ball,
    project_pointwise_l2_ball,
    prox_group_l2,
    prox_l1,
    prox_pointwise_l2,
    soft_threshold,
)

B = (3.0, -0.5, 1.0)
LAM = 1.0
LASSO_SOLUTION = (2.0, 0.0, 0.0)


def _clip(values: tuple[float, ...], bound: float) -> tuple[float, ...]:
    """Return the projection on ``[-bound, bound]`` entrywise (prox of ``g*``)."""
    return tuple(max(-bound, min(bound, v)) for v in values)


class VectorValidationTests(unittest.TestCase):
    """Input validation shared by the proximal maps."""

    def test_string_is_not_a_vector(self) -> None:
        """A string is a sequence of characters, not of reals."""
        with self.assertRaisesRegex(TypeError, "must be a sequence of real"):
            soft_threshold("abc", 1.0)  # type: ignore[arg-type]

    def test_non_iterable_is_not_a_vector(self) -> None:
        """A bare number has no length."""
        with self.assertRaisesRegex(TypeError, "must be a sequence of real"):
            soft_threshold(3.0, 1.0)  # type: ignore[arg-type]

    def test_entry_of_wrong_type(self) -> None:
        """A string entry and a boolean entry are not reals."""
        with self.assertRaisesRegex(TypeError, "only real numbers"):
            soft_threshold([1.0, "x"], 1.0)  # type: ignore[list-item]
        with self.assertRaisesRegex(TypeError, "only real numbers"):
            soft_threshold([1.0, True], 1.0)

    def test_threshold_sequence_of_wrong_length(self) -> None:
        """Per-entry thresholds must have the length of the vector."""
        with self.assertRaisesRegex(ValueError, "must have length 3, got 2"):
            soft_threshold([1.0, 2.0, 3.0], [1.0, 1.0])

    def test_negative_threshold(self) -> None:
        """A negative threshold would amplify; it is refused."""
        with self.assertRaisesRegex(ValueError, "threshold must be non-negative"):
            soft_threshold([1.0, 2.0], [1.0, -1.0])

    def test_negative_step(self) -> None:
        """The step of a proximal map is non-negative."""
        with self.assertRaisesRegex(ValueError, "step must be non-negative"):
            prox_l1([1.0], -1.0)

    def test_lower_above_upper(self) -> None:
        """An empty box is refused."""
        with self.assertRaisesRegex(ValueError, "lower must not exceed upper"):
            prox_l1([1.0], 1.0, lower=2.0, upper=1.0)


class GroupAndBallTests(unittest.TestCase):
    """Group lists, ball projections and the block layout."""

    def test_empty_group(self) -> None:
        """A group without members is refused."""
        with self.assertRaisesRegex(ValueError, "groups must be non-empty"):
            prox_group_l2([1.0, 2.0], 1.0, [[]])

    def test_group_index_must_be_integer(self) -> None:
        """A float index is refused."""
        with self.assertRaisesRegex(TypeError, "indices must be integers"):
            prox_group_l2([1.0, 2.0], 1.0, [[0.0]])  # type: ignore[list-item]

    def test_group_index_out_of_range(self) -> None:
        """Index 2 is outside a vector of length 2."""
        with self.assertRaisesRegex(ValueError, r"outside \[0, 2\)"):
            prox_group_l2([1.0, 2.0], 1.0, [[0, 2]])

    def test_point_inside_the_ball_is_unchanged(self) -> None:
        """``(3, 4)`` has norm 5 and lies inside the ball of radius 6."""
        self.assertEqual(project_l2_ball([3.0, 4.0], 6.0), (3.0, 4.0))

    def test_point_outside_the_ball_is_scaled(self) -> None:
        """``(3, 4)`` projects on radius 1 to ``(3/5, 4/5)``."""
        projected = project_l2_ball([3.0, 4.0], 1.0)
        self.assertAlmostEqual(projected[0], 0.6, delta=1e-15)
        self.assertAlmostEqual(projected[1], 0.8, delta=1e-15)

    def test_pointwise_length_must_divide_by_components(self) -> None:
        """Five entries cannot be stacked into two blocks."""
        with self.assertRaisesRegex(ValueError, "multiple of components"):
            project_pointwise_l2_ball([1.0] * 5, 1.0)
        with self.assertRaisesRegex(ValueError, "multiple of components"):
            prox_pointwise_l2([1.0] * 5, 1.0)


class ProximalGradientGuardTests(unittest.TestCase):
    """ISTA and FISTA on quadratics with known gradients."""

    def test_callbacks_must_be_callable(self) -> None:
        """A non-callable gradient is refused before any evaluation."""
        with self.assertRaisesRegex(TypeError, "smooth_gradient must be callable"):
            ista(
                lambda x: 0.0,
                None,  # type: ignore[arg-type]
                lambda x: 0.0,
                lambda v, t: v,
                [1.0],
            )

    def _ista(self, **callbacks: object) -> object:
        """Run ISTA on ``f(x) = x^2`` with the given callbacks replaced."""
        arguments: dict[str, object] = {
            "smooth_value": lambda x: x[0] ** 2,
            "smooth_gradient": lambda x: (2.0 * x[0],),
            "nonsmooth_value": lambda x: 0.0,
            "prox": lambda v, t: v,
        }
        arguments.update(callbacks)
        return ista(
            arguments["smooth_value"],  # type: ignore[arg-type]
            arguments["smooth_gradient"],  # type: ignore[arg-type]
            arguments["nonsmooth_value"],  # type: ignore[arg-type]
            arguments["prox"],  # type: ignore[arg-type]
            [1.0],
            lipschitz=2.0,
        )

    def test_gradient_of_wrong_length_is_refused(self) -> None:
        """A gradient of length 2 for one unknown is a programming error."""
        with self.assertRaisesRegex(ValueError, "returned length 2, expected 1"):
            self._ista(smooth_gradient=lambda x: (1.0, 2.0))

    def test_gradient_that_is_not_a_sequence_is_refused(self) -> None:
        """A bare number is not a vector."""
        with self.assertRaisesRegex(TypeError, "must return a sequence of real"):
            self._ista(smooth_gradient=lambda x: 3.0)

    def test_value_that_is_not_real_is_refused(self) -> None:
        """A string value is not a number."""
        with self.assertRaisesRegex(TypeError, "smooth_value must return a real"):
            self._ista(smooth_value=lambda x: "big")

    def test_failed_line_search_is_reported(self) -> None:
        """A gradient with the wrong sign never satisfies the descent model.

        For ``f(x) = x^2`` and the reported gradient ``-2 x`` the trial point
        from ``y = 1`` with step ``s`` is ``1 + 2 s``; the quadratic model is
        ``1 - 2 s`` and ``f`` there is ``(1 + 2 s)^2``, larger for every step.
        With ``max_backtracks = 3`` the fourth reduction ends the search.
        """
        result = ista(
            lambda x: x[0] ** 2,
            lambda x: (-2.0 * x[0],),
            lambda x: 0.0,
            lambda v, t: v,
            [1.0],
            initial_step=1.0,
            backtrack_factor=0.5,
            max_backtracks=3,
        )
        self.assertEqual(result.stop_reason, "line_search_failed")
        self.assertFalse(result.converged)
        self.assertEqual(result.backtracks, 4)
        self.assertEqual(result.solution, (1.0,))

    def test_extrapolated_point_converged_but_iterate_not(self) -> None:
        """FISTA does not stop on the residual of the extrapolated point alone.

        ``f(x) = 5 x^2`` has ``L = 10``; with the too small constant
        ``lipschitz = 1`` the step is 1 and the map is ``T(y) = -9 y``. From
        ``y = 1`` the mapping norm is ``|T(y) - y| = 10`` and at the trial point
        ``-9`` it is ``90``. With tolerance 50 the first passes and the second
        fails, so the run must go on instead of reporting convergence; after one
        iteration the iterate is the trial point ``-9``.
        """
        result = fista(
            lambda x: 5.0 * x[0] ** 2,
            lambda x: (10.0 * x[0],),
            lambda x: 0.0,
            lambda v, t: v,
            [1.0],
            lipschitz=1.0,
            tolerance=50.0,
            max_iterations=1,
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "max_iterations")
        self.assertEqual(result.solution, (-9.0,))
        self.assertEqual(result.iterations, 1)


class PDHGTests(unittest.TestCase):
    """Chambolle-Pock for the lasso with ``K = I``."""

    def _run(self, **overrides: object) -> object:
        """Solve ``min 1/2 |x - b|^2 + lam |K x|_1`` with ``K = I``."""
        arguments: dict[str, object] = {
            "operator_norm_bound": 1.0,
            "tolerance_absolute": 1e-12,
            "tolerance_relative": 1e-10,
            "max_iterations": 20000,
        }
        arguments.update(overrides)
        return primal_dual_hybrid_gradient(
            IdentityOperator(3),
            lambda v, tau: tuple(
                (a + tau * b) / (1.0 + tau) for a, b in zip(v, B, strict=True)
            ),
            lambda q, sigma: _clip(q, LAM),
            [0.0, 0.0, 0.0],
            **arguments,  # type: ignore[arg-type]
        )

    def test_callbacks_must_be_callable(self) -> None:
        """A non-callable dual prox is refused."""
        with self.assertRaisesRegex(TypeError, "must be callable"):
            primal_dual_hybrid_gradient(
                IdentityOperator(1),
                lambda v, t: v,
                None,  # type: ignore[arg-type]
                [0.0],
                operator_norm_bound=1.0,
            )

    def test_primal_step_given_derives_the_dual_step(self) -> None:
        """``tau = 1/2`` gives ``sigma = 0.99^2 / 0.5``; the product is 0.9801."""
        result = self._run(tau=0.5)
        self.assertTrue(result.converged)
        self.assertEqual(result.tau, 0.5)
        self.assertAlmostEqual(result.sigma, 0.99**2 / 0.5, delta=1e-15)
        for got, want in zip(result.solution, LASSO_SOLUTION, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-8)

    def test_dual_step_given_derives_the_primal_step(self) -> None:
        """``sigma = 2`` gives ``tau = 0.99^2 / 2``; the product is 0.9801."""
        result = self._run(sigma=2.0)
        self.assertTrue(result.converged)
        self.assertEqual(result.sigma, 2.0)
        self.assertAlmostEqual(result.tau, 0.99**2 / 2.0, delta=1e-15)
        for got, want in zip(result.solution, LASSO_SOLUTION, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-8)

    def test_overrelaxation_out_of_range(self) -> None:
        """``theta = 2`` is outside ``[0, 1]``."""
        with self.assertRaisesRegex(ValueError, "theta must lie in"):
            self._run(theta=2.0)

    def test_non_finite_prox_output_stops_the_run(self) -> None:
        """A prox that returns nan ends the run with ``non_finite``."""
        result = primal_dual_hybrid_gradient(
            IdentityOperator(1),
            lambda v, t: (float("nan"),),
            lambda q, s: q,
            [0.0],
            operator_norm_bound=1.0,
        )
        self.assertEqual(result.stop_reason, "non_finite")
        self.assertFalse(result.converged)

    def test_overflowing_residual_stops_the_run(self) -> None:
        """Finite iterates ``1e308`` and ``-1e308`` have the residual ``inf``.

        The primal residual contains ``(x - x_new) / tau`` with
        ``x - x_new = 2e308``, beyond the largest double, although every
        callback output is finite. The run must stop as ``non_finite``.
        """
        result = primal_dual_hybrid_gradient(
            IdentityOperator(1),
            lambda v, t: (-1e308,),
            lambda q, s: _clip(q, 1.0),
            [1e308],
            operator_norm_bound=1.0,
        )
        self.assertEqual(result.stop_reason, "non_finite")
        self.assertFalse(result.converged)


class ADMMTests(unittest.TestCase):
    """Scaled ADMM for the lasso with ``L = I``."""

    @staticmethod
    def _x_update(
        v: tuple[float, ...], rho: float, old: tuple[float, ...]
    ) -> tuple[float, ...]:
        """Return ``argmin 1/2 |x - b|^2 + rho/2 |x - v|^2 = (b + rho v)/(1 + rho)``."""
        return tuple((b + rho * a) / (1.0 + rho) for a, b in zip(v, B, strict=True))

    @staticmethod
    def _prox(w: tuple[float, ...], t: float) -> tuple[float, ...]:
        """Return the soft thresholding with threshold ``lam t``."""
        return soft_threshold(w, LAM * t)

    def test_callbacks_must_be_callable(self) -> None:
        """A non-callable ``x_update`` is refused."""
        with self.assertRaisesRegex(TypeError, "must be callable"):
            admm(IdentityOperator(1), None, self._prox, [0.0])  # type: ignore[arg-type]

    def test_adaptation_parameters_must_exceed_one(self) -> None:
        """A factor of 1 would never change the penalty."""
        with self.assertRaisesRegex(ValueError, "must exceed 1"):
            admm(
                IdentityOperator(1),
                self._x_update,
                self._prox,
                [0.0],
                adapt_factor=1.0,
            )

    def test_iteration_cap_is_reported(self) -> None:
        """One iteration cannot reach the tolerance from the start ``0``."""
        result = admm(
            IdentityOperator(3),
            self._x_update,
            self._prox,
            [0.0, 0.0, 0.0],
            max_iterations=1,
        )
        self.assertEqual(result.stop_reason, "max_iterations")
        self.assertFalse(result.converged)
        self.assertEqual(result.iterations, 1)

    def test_penalty_adaptation_still_reaches_the_lasso_solution(self) -> None:
        """A tiny penalty makes the primal residual dominate and raises ``rho``.

        The unscaled multiplier is preserved by the rescaling, so the limit is
        still ``soft(b, lam)``; the run must have changed the penalty.
        """
        result = admm(
            IdentityOperator(3),
            self._x_update,
            self._prox,
            [0.0, 0.0, 0.0],
            rho=1e-3,
            adapt_rho=True,
            tolerance_absolute=1e-12,
            tolerance_relative=1e-10,
            max_iterations=5000,
        )
        self.assertGreater(result.rho_updates, 0)
        self.assertGreater(result.rho, 1e-3)
        self.assertTrue(result.converged)
        for got, want in zip(result.solution, LASSO_SOLUTION, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-7)

    def test_overflowing_residual_stops_the_run(self) -> None:
        """``L x = 1e308`` against ``z = -1e308`` has the residual ``inf``."""
        result = admm(
            IdentityOperator(1),
            lambda v, rho, old: (1e308,),
            lambda w, t: (-1e308,),
            [0.0],
        )
        self.assertEqual(result.stop_reason, "non_finite")
        self.assertFalse(result.converged)


if __name__ == "__main__":
    unittest.main()
