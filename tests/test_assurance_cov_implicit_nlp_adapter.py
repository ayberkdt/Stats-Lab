"""Gates and input checks of the nonlinear-program adapter.

One family is used throughout: ``min |x|^2 / 2`` subject to ``x1 + x2 =
theta``. Its solution is ``x = (theta/2, theta/2)`` with multiplier
``lambda = -theta/2`` (stationarity ``x + lambda (1, 1) = 0``), so the
derivative along ``theta`` is ``dx = (1/2, 1/2)`` and ``dlambda = -1/2``.
A second family, ``f = x'Hx/2 - b'x`` with the awkward matrix of the KKT
tests, is used where the arithmetic must leave a rounding residual.

A result is written by hand as a simple object with the attributes of a solver
result, so that a gate can be tested without running a solver. Every refusal
is asserted by its status and reason code and by the absence of a derivative.

References:
    [EQ-IMPL-NLP-001], [EQ-IMPL-NLP-002], [EQ-IMPL-NLP-003]. Closed forms are
    in the docstrings.

"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from uncertis.numerics import (
    ParametricNLP,
    SolutionDerivativeInputError,
    check_parameter_derivatives,
    nlp_solution_map,
    resolve_check,
)
from uncertis.numerics.optimize import ConstraintBlock, NonlinearProblem


def zero_hessian(n):
    """Return the weighted Hessian of an affine block."""
    return lambda x, w: tuple((0.0,) * n for _ in range(n))


def sum_family(style: str = "jacobian", gradient=None) -> ParametricNLP:
    """Return ``min |x|^2/2`` with ``x1 + x2 = theta``, Jacobian given by ``style``.

    ``style`` is ``"jacobian"`` (dense rows), ``"jvp"`` (products with the
    Jacobian only), ``"vjp"`` (products with its transpose only) or
    ``"bad_rows"`` (a dense Jacobian with the wrong number of rows).
    """

    def build(theta):
        sources = {
            "jacobian": {"jacobian": lambda x: ((1.0, 1.0),)},
            "jvp": {"jvp": lambda x, v: (v[0] + v[1],)},
            "vjp": {"vjp": lambda x, w: (w[0], w[0])},
            "bad_rows": {"jacobian": lambda x: ((1.0, 1.0), (1.0, 1.0))},
        }[style]
        return NonlinearProblem(
            2,
            lambda x: 0.5 * (x[0] ** 2 + x[1] ** 2),
            gradient or (lambda x: (x[0], x[1])),
            hessian=lambda x: ((1.0, 0.0), (0.0, 1.0)),
            equality=ConstraintBlock(
                "equality",
                1,
                lambda x: (x[0] + x[1] - theta[0],),
                hessian=zero_hessian(2),
                **sources,
            ),
        )

    return ParametricNLP(
        build,
        1,
        lambda x, th: ((0.0,), (0.0,)),
        equality_theta=lambda x, th: ((-1.0,),),
    )


def sum_result(theta: float = 2.0, **changes) -> SimpleNamespace:
    """Return the exact solver result of :func:`sum_family` at ``theta``."""
    fields = {
        "status": "converged",
        "converged": True,
        "x": (theta / 2.0, theta / 2.0),
        "equality_multipliers": (-theta / 2.0,),
        "inequality_multipliers": (),
        "lower_multipliers": (0.0, 0.0),
        "upper_multipliers": (0.0, 0.0),
        "equality_scales": (),
        "inequality_scales": (),
    }
    fields.update(changes)
    return SimpleNamespace(**fields)


class JacobianSources(unittest.TestCase):
    """A block may give its Jacobian densely or by either product."""

    def test_every_source_gives_the_same_derivative(self) -> None:
        """Rows, J v and J' w give dx = (1/2, 1/2) and dlambda = -1/2."""
        for style in ("jacobian", "jvp", "vjp"):
            with self.subTest(style=style):
                solution = nlp_solution_map(sum_family(style), (2.0,), sum_result())
                self.assertEqual(solution.status, "converged", solution.reason)
                tangent = solution.jvp((1.0,))
                self.assertEqual(tangent.dx, (0.5, 0.5))
                self.assertEqual(tangent.dequality_multipliers, (-0.5,))

    def test_wrong_row_count_is_invalid_structure(self) -> None:
        """A Jacobian of two rows for a one-row block is refused by status."""
        solution = nlp_solution_map(sum_family("bad_rows"), (2.0,), sum_result())
        self.assertEqual(solution.status, "invalid_structure")
        self.assertIn("jacobian must have 1 rows", solution.reason)
        self.assertIsNone(solution.jvp((1.0,)).dx)

    def test_a_gradient_with_a_string_is_invalid_structure(self) -> None:
        """A gradient entry that is not a number is refused by status."""
        family = sum_family(gradient=lambda x: ("a", x[1]))
        solution = nlp_solution_map(family, (2.0,), sum_result())
        self.assertEqual(solution.status, "invalid_structure")
        self.assertIn("gradient is not real", solution.reason)

    def test_block_without_any_jacobian_source(self) -> None:
        """A block that gives no Jacobian source is refused, not guessed.

        The library's own block type refuses to be built without a source, so
        a duck-typed block is used, as the adapter's protocol allows.
        """
        family = sum_family()

        def build(theta):
            real = family.build(theta)
            bare = SimpleNamespace(
                size=1,
                value=real.equality.value,
                jacobian=None,
                jvp=None,
                vjp=None,
                scale=None,
            )
            return SimpleNamespace(
                dimension=real.dimension,
                gradient=real.gradient,
                equality=bare,
                inequality=None,
                lower=None,
                upper=None,
                variable_scale=None,
                objective_scale=1.0,
                has_exact_hessian=True,
                lagrangian_hessian=real.lagrangian_hessian,
            )

        solution = nlp_solution_map(
            ParametricNLP(
                build, 1, family.gradient_theta, equality_theta=family.equality_theta
            ),
            (2.0,),
            sum_result(),
        )
        self.assertEqual(solution.status, "invalid_structure")
        self.assertIn("no Jacobian", solution.reason)


class GatesAndInputs(unittest.TestCase):
    """Refusals of the adapter before and after the solution map is built."""

    def test_row_scales_must_be_positive(self) -> None:
        """A zero equality scale is refused as invalid structure."""
        solution = nlp_solution_map(
            sum_family(), (2.0,), sum_result(equality_scales=(0.0,))
        )
        self.assertEqual(solution.status, "invalid_structure")
        self.assertIn("row scales must be positive", solution.reason)

    def test_refused_map_has_no_dot_test(self) -> None:
        """A map refused at the first gate reports its status, with no numbers."""
        solution = nlp_solution_map(
            sum_family(), (2.0,), sum_result(status="max_iterations", converged=False)
        )
        self.assertEqual(solution.status, "max_iterations")
        check = solution.dot_test()
        self.assertEqual(check.status, "max_iterations")
        self.assertIsNone(check.tangent_side)
        self.assertIsNone(check.adjoint_side)

    def test_thresholds_must_be_real_numbers(self) -> None:
        """A string threshold is refused by name."""
        with self.assertRaisesRegex(SolutionDerivativeInputError, "kkt_threshold"):
            nlp_solution_map(
                sum_family(),
                (2.0,),
                sum_result(),
                kkt_threshold="a",  # type: ignore[arg-type]
            )

    def test_parameter_size_must_be_positive(self) -> None:
        """A family with no parameter has no derivative to take."""
        family = sum_family()
        empty = ParametricNLP(family.build, 0, family.gradient_theta)
        with self.assertRaisesRegex(SolutionDerivativeInputError, "parameter_size"):
            nlp_solution_map(empty, (), sum_result())

    def test_result_vector_of_the_wrong_length_is_an_input_error(self) -> None:
        """A primal point of length three for two variables is refused."""
        with self.assertRaisesRegex(SolutionDerivativeInputError, "x must have 2"):
            nlp_solution_map(sum_family(), (2.0,), sum_result(x=(1.0, 1.0, 0.0)))


def awkward_family() -> tuple[ParametricNLP, SimpleNamespace]:
    """Return ``f = x'Hx/2 - b'x`` with ``x1 + 0.37 x2 = theta`` and its result.

    ``H = [[2.3, 0.7], [0.7, 1.9]]``, solution ``x = (0.8, 0.6)`` with
    multiplier ``0.5`` and ``b = H x + 0.5 (1, 0.37)``; the matrices are not
    exactly representable, so a recomputed solve leaves a rounding residual
    of about ``1e-17``.
    """
    h = ((2.3, 0.7), (0.7, 1.9))
    a = (1.0, 0.37)
    x0 = (0.8, 0.6)
    lam0 = 0.5
    hx = tuple(sum(h[i][j] * x0[j] for j in range(2)) for i in range(2))
    b = tuple(hx[i] + lam0 * a[i] for i in range(2))

    def build(theta):
        return NonlinearProblem(
            2,
            lambda x: (
                0.5 * sum(x[i] * h[i][j] * x[j] for i in range(2) for j in range(2))
                - sum(b[i] * x[i] for i in range(2))
            ),
            lambda x: tuple(
                sum(h[i][j] * x[j] for j in range(2)) - b[i] for i in range(2)
            ),
            hessian=lambda x: h,
            equality=ConstraintBlock(
                "equality",
                1,
                lambda x: (a[0] * x[0] + a[1] * x[1] - theta[0],),
                jacobian=lambda x: (a,),
                hessian=zero_hessian(2),
            ),
        )

    family = ParametricNLP(
        build,
        1,
        lambda x, th: ((0.0,), (0.0,)),
        equality_theta=lambda x, th: ((-1.0,),),
    )
    result = SimpleNamespace(
        status="converged",
        converged=True,
        x=x0,
        equality_multipliers=(lam0,),
        inequality_multipliers=(),
        lower_multipliers=(0.0, 0.0),
        upper_multipliers=(0.0, 0.0),
        equality_scales=(),
        inequality_scales=(),
    )
    return family, result


class BatchedFailures(unittest.TestCase):
    """The assembled Jacobians report a failed tangent or adjoint."""

    def test_primal_jacobian_is_refused_when_a_solve_is_refused(self) -> None:
        """With tolerance 1e-300 neither route returns a matrix.

        The rounding residual of the recomputed solves is above the
        tolerance, so every tangent and adjoint is refused as ``breakdown``;
        assembling ``dx/dtheta`` from refused pieces must give no matrix.
        """
        family, result = awkward_family()
        solution = nlp_solution_map(
            family, (0.8 + 0.37 * 0.6,), result, tolerance=1e-300
        )
        self.assertEqual(solution.status, "converged", solution.reason)
        for route in ("jvp", "vjp"):
            with self.subTest(route=route):
                jacobian = solution.primal_jacobian(route)
                self.assertEqual(jacobian.status, "breakdown")
                self.assertIsNone(jacobian.matrix)


class ParameterCheckInputs(unittest.TestCase):
    """The callback check and the re-solve check refuse malformed input."""

    def test_point_of_the_wrong_length_is_refused(self) -> None:
        """A point with three entries for a two-variable problem is refused."""
        with self.assertRaisesRegex(SolutionDerivativeInputError, "x must have 2"):
            check_parameter_derivatives(sum_family(), (2.0,), (1.0, 1.0, 1.0), (-1.0,))

    def test_parameter_callback_of_the_wrong_shape_is_refused(self) -> None:
        """The derivative d c / d theta with two rows for a one-row block is refused."""
        family = sum_family()
        broken = ParametricNLP(
            family.build,
            1,
            family.gradient_theta,
            equality_theta=lambda x, th: ((-1.0,), (0.0,)),
        )
        with self.assertRaisesRegex(SolutionDerivativeInputError, "must have 1 rows"):
            check_parameter_derivatives(broken, (2.0,), (1.0, 1.0), (-1.0,))

    def test_cold_start_must_be_real(self) -> None:
        """A cold start with a string entry is refused before any solve."""
        family = sum_family()
        solution = nlp_solution_map(family, (2.0,), sum_result())
        with self.assertRaisesRegex(SolutionDerivativeInputError, "cold_start"):
            resolve_check(
                solution,
                family,
                (2.0,),
                lambda problem, start: sum_result(),
                ("a", 0.0),
                (1.0,),
            )

    def test_no_accepted_resolve_means_no_validation(self) -> None:
        """If every perturbed re-solve fails, the derivative is not validated.

        The base solve converges and the perturbed ones report
        ``max_iterations``; the check must then say that no re-solve was
        accepted and carry no agreement flag.
        """
        family = sum_family()
        solution = nlp_solution_map(family, (2.0,), sum_result())
        calls = []

        def solve(problem, start):
            """Converge at the base problem, fail at every other one."""
            calls.append(problem)
            if len(calls) == 1:
                return sum_result()
            return sum_result(status="max_iterations", converged=False)

        check = resolve_check(solution, family, (2.0,), solve, (0.0, 0.0), (1.0,))
        self.assertEqual(check.status, "unsupported")
        self.assertIn("no re-solve was accepted", check.reason)

    def test_resolve_with_a_malformed_record_is_not_compared(self) -> None:
        """A re-solve whose multipliers have the wrong length has no label.

        Its active-set label cannot be computed, so it differs from the base
        label and the row is excluded; with every row excluded nothing is
        validated.
        """
        family = sum_family()
        solution = nlp_solution_map(family, (2.0,), sum_result())
        calls = []

        def solve(problem, start):
            """Return a good base result and malformed perturbed results."""
            calls.append(problem)
            if len(calls) == 1:
                return sum_result()
            return sum_result(inequality_multipliers=(1.0,))

        check = resolve_check(solution, family, (2.0,), solve, (0.0, 0.0), (1.0,))
        self.assertEqual(check.status, "unsupported")
        self.assertFalse(check.branch_consistent)


if __name__ == "__main__":
    unittest.main()
