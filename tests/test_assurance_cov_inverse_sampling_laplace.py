"""Guard branches of the Laplace, RTO, RML and Laplace-preconditioned chains.

The problems are diagonal linear maps ``G(x) = diag(a) x`` with unit noise and
an identity prior, whose Gauss-Newton Hessian has the eigenvalues ``a_i^2``
(closed form), and a map that returns nan outside a box so that a forward
solve can fail. Refusals are checked for exception type and the reason in the
message; failed solves must be counted, never returned as samples.

References:
    [EQ-INV-LAPX-001], [EQ-INV-LAPX-003], [EQ-INV-LAPX-004],
    [EQ-INV-LAPX-006], [EQ-INV-LAPX-007], [EQ-INV-LAPX-008],
    [EQ-INV-LAPX-009], [EQ-INV-LAPX-010].

"""

from __future__ import annotations

import dataclasses
import math
import unittest

from uncertis.inverse.sampling.laplace import (
    NonlinearBayesProblem,
    compute_map,
    dili_chain,
    laplace_approximation,
    pcn_chain,
    randomize_then_optimize,
    randomized_maximum_likelihood,
    sample_moments,
)
from uncertis.numerics.linalg import DenseOperator, DiagonalCovariance

Vec = tuple[float, ...]


class DiagonalMap:
    """``G(x) = diag(a) x``, optionally nan outside a box or with a bad adjoint."""

    def __init__(
        self,
        a: list[float],
        *,
        value_limit: float | None = None,
        adjoint_limit: float | None = None,
    ) -> None:
        """Store the diagonal and the limits of the finite region."""
        self.a = tuple(a)
        self.value_limit = value_limit
        self.adjoint_limit = adjoint_limit
        self.input_dimension = len(a)
        self.output_dimension = len(a)

    def value(self, x: object) -> Vec:
        """Return ``diag(a) x``, or nan outside ``value_limit``."""
        point = tuple(x)  # type: ignore[call-overload]
        if (
            self.value_limit is not None
            and max(abs(v) for v in point) > self.value_limit
        ):
            return (math.nan,) * len(point)
        return tuple(a * v for a, v in zip(self.a, point, strict=True))

    def jvp(self, x: object, v: object) -> Vec:
        """Return ``diag(a) v``."""
        return tuple(a * b for a, b in zip(self.a, tuple(v), strict=True))  # type: ignore[call-overload]

    def vjp(self, x: object, w: object) -> Vec:
        """Return ``diag(a) w``, or infinities beyond ``adjoint_limit``."""
        point = tuple(x)  # type: ignore[call-overload]
        if (
            self.adjoint_limit is not None
            and max(abs(v) for v in point) > self.adjoint_limit
        ):
            return (math.inf,) * len(point)
        return tuple(a * b for a, b in zip(self.a, tuple(w), strict=True))  # type: ignore[call-overload]


class QuadraticMap:
    """``G(x) = x + x^2`` in one dimension, nan beyond ``|x| > limit``."""

    input_dimension = 1
    output_dimension = 1

    def __init__(self, limit: float | None = None) -> None:
        """Store the limit of the finite region."""
        self.limit = limit

    def value(self, x: object) -> Vec:
        """Return ``x + x^2``, or nan outside the region."""
        (t,) = tuple(x)  # type: ignore[call-overload]
        if self.limit is not None and abs(t) > self.limit:
            return (math.nan,)
        return (t + t * t,)

    def jvp(self, x: object, v: object) -> Vec:
        """Return ``(1 + 2 x) v``."""
        (t,) = tuple(x)  # type: ignore[call-overload]
        (s,) = tuple(v)  # type: ignore[call-overload]
        return ((1.0 + 2.0 * t) * s,)

    def vjp(self, x: object, w: object) -> Vec:
        """Return ``(1 + 2 x) w``."""
        (t,) = tuple(x)  # type: ignore[call-overload]
        (s,) = tuple(w)  # type: ignore[call-overload]
        return ((1.0 + 2.0 * t) * s,)


def make_problem(model: object, data: Vec) -> NonlinearBayesProblem:
    """Return the unit-noise, identity-prior problem of ``model``."""
    n = model.input_dimension  # type: ignore[attr-defined]
    m = model.output_dimension  # type: ignore[attr-defined]
    identity = tuple(tuple(1.0 if i == j else 0.0 for j in range(n)) for i in range(n))
    return NonlinearBayesProblem(
        model,  # type: ignore[arg-type]
        data,
        noise=DiagonalCovariance([1.0] * m),
        prior_factor=DenseOperator(identity),
    )


class SampleMomentsGuards(unittest.TestCase):
    """Weighted moments refuse inconsistent input."""

    def test_unequal_lengths(self) -> None:
        """Draws of one and two components are refused."""
        with self.assertRaisesRegex(ValueError, "equal length"):
            sample_moments([[1.0], [1.0, 2.0]])

    def test_weight_checks(self) -> None:
        """Negative, wrongly counted, zero-sum and single-draw weights."""
        draws = [[0.0], [2.0]]
        for weights, message in (
            ([1.0, -1.0], "non-negative, one per sample"),
            ([1.0], "non-negative, one per sample"),
            ([0.0, 0.0], "positive sum"),
            ([1.0, 0.0], "single sample"),
        ):
            with (
                self.subTest(weights=weights),
                self.assertRaisesRegex(ValueError, message),
            ):
                sample_moments(draws, weights)

    def test_equal_weights_give_the_unweighted_moments(self) -> None:
        """Draws 0 and 2 with weights (1, 1) have mean 1 and variance 2.

        The variance is ``sum w (x - mean)^2 / (1 - sum w^2) = 1 / (1/2) = 2``.
        """
        mean, variance = sample_moments([[0.0], [2.0]], [1.0, 1.0])
        self.assertEqual(mean, (1.0,))
        self.assertAlmostEqual(variance[0], 2.0, delta=1e-12)


class ProblemGuards(unittest.TestCase):
    """The problem object checks its inputs and reports failed solves."""

    def test_noise_dimension_must_match_the_data(self) -> None:
        """Noise of dimension 3 for two data values is refused."""
        with self.assertRaisesRegex(ValueError, "noise has dimension 3, expected 2"):
            NonlinearBayesProblem(
                DiagonalMap([2.0, 1.0]),
                (1.0, 1.0),
                noise=DiagonalCovariance([1.0] * 3),
                prior_factor=DenseOperator(((1.0, 0.0), (0.0, 1.0))),
            )

    def test_covariance_factor_as_prior(self) -> None:
        """A diagonal prior covariance ``4 I`` maps ``z = (1, 1)`` to ``x = (2, 2)``.

        The factor is the matrix square root, ``P = 2 I``.
        """
        problem = NonlinearBayesProblem(
            DiagonalMap([2.0, 1.0]),
            (1.0, 1.0),
            noise=DiagonalCovariance([1.0] * 2),
            prior_factor=DiagonalCovariance([4.0, 4.0]),
        )
        self.assertEqual(problem.dimension, 2)
        self.assertEqual(problem.to_physical((1.0, 1.0)), (2.0, 2.0))

    def test_log_posterior_checks_the_length(self) -> None:
        """A point of length one in a two-dimensional problem is refused."""
        problem = make_problem(DiagonalMap([2.0, 1.0]), (1.0, 0.5))
        with self.assertRaisesRegex(ValueError, "z has length 1, expected 2"):
            problem.log_posterior((1.0,))

    def test_overflowing_misfit_is_minus_infinity(self) -> None:
        """Residuals of 1.3e154 square to 1.69e308 each; their sum overflows.

        The likelihood is ``-inf``, its gradient is not offered.
        """
        problem = make_problem(DiagonalMap([1.3e154, 1.3e154]), (0.0, 0.0))
        self.assertEqual(problem.log_likelihood((1.0, 1.0)), -math.inf)
        self.assertEqual(problem.likelihood_and_gradient((1.0, 1.0)), (-math.inf, None))

    def test_non_finite_adjoint_gives_no_gradient(self) -> None:
        """The likelihood is returned, the gradient is ``None``.

        With ``a = 1`` and data 0 the whitened misfit at ``(0.5, 0.5)`` is
        ``1/2 (0.25 + 0.25) = 0.25``.
        """
        problem = make_problem(DiagonalMap([1.0, 1.0], adjoint_limit=0.1), (0.0, 0.0))
        likelihood, gradient = problem.likelihood_and_gradient((0.5, 0.5))
        self.assertAlmostEqual(likelihood, -0.25, delta=1e-15)
        self.assertIsNone(gradient)

    def test_target_shares_the_likelihood_of_the_problem(self) -> None:
        """The sampler target reproduces the likelihood and the dimensions."""
        problem = make_problem(DiagonalMap([2.0, 1.0]), (1.0, 0.5))
        target = problem.as_target()
        point = (0.3, -0.2)
        self.assertEqual(target.dimension, 2)
        self.assertAlmostEqual(
            target.log_likelihood(point), problem.log_likelihood(point), delta=1e-15
        )


class LaplaceGuards(unittest.TestCase):
    """The Laplace approximation reports what it did not resolve."""

    def test_map_estimate_must_be_a_map_estimate(self) -> None:
        """A string is not a MAP."""
        problem = make_problem(DiagonalMap([2.0, 1.0]), (1.0, 0.5))
        with self.assertRaisesRegex(TypeError, "map_estimate must be a MapEstimate"):
            laplace_approximation(problem, map_estimate="x")  # type: ignore[arg-type]

    def test_map_at_a_failed_forward_solve_is_refused(self) -> None:
        """A supplied MAP where the forward map is nan is refused."""
        problem = make_problem(QuadraticMap(limit=2.0), (1.0,))
        good = compute_map(problem)
        bad = dataclasses.replace(good, whitened=(5.0,))
        with self.assertRaisesRegex(ValueError, "not finite at the MAP"):
            laplace_approximation(problem, map_estimate=bad)

    def test_bound_when_the_threshold_is_bracketed(self) -> None:
        """Three large and seventeen small eigenvalues: the bound is ``17/2 log 2``.

        With ``a = (10, 8, 6, 0.05 ... 0.114)`` the eigenvalues ``a_i^2`` above
        the threshold 1 are three; the truncated Gaussian term is
        ``1/2 sum_{i>=4} log(1 + a_i^2)`` (about 0.06), which the reported
        bound ``1/2 * 17 * log(1 + 1)`` must not undercut.
        """
        diagonal = [10.0, 8.0, 6.0, *[0.05 + 0.004 * i for i in range(17)]]
        problem = make_problem(DiagonalMap(diagonal), (1.0,) * 20)
        for method in ("randomized", "lanczos"):
            with self.subTest(method=method):
                result = laplace_approximation(
                    problem,
                    threshold=1.0,
                    lis_method=method,  # type: ignore[arg-type]
                )
                self.assertEqual(result.rank, 3)
                self.assertEqual(result.lis_stop_reason, "threshold_bracketed")
                omitted = 0.5 * sum(math.log1p(a * a) for a in diagonal[3:])
                bound = result.log_evidence_truncation_bound
                self.assertAlmostEqual(bound, 8.5 * math.log(2.0), delta=1e-12)
                self.assertGreaterEqual(bound, omitted)

    def test_eigenvalue_on_the_threshold_is_not_decided(self) -> None:
        """An eigenvalue equal to the threshold leaves the rank undecided.

        With ``a = (10, 0.1)`` the eigenvalues are 100 and ``0.1^2 = 0.01``,
        the default threshold. The Lanczos solver cannot say on which side
        the second one lies, so it reports no convergence and the evidence
        bound is nan rather than a number.
        """
        problem = make_problem(DiagonalMap([10.0, 0.1]), (1.0, 0.1))
        result = laplace_approximation(problem, threshold=0.01, lis_method="lanczos")
        self.assertFalse(result.lis_converged)
        self.assertFalse(result.converged)
        self.assertEqual(result.lis_stop_reason, "max_steps")
        self.assertTrue(math.isnan(result.log_evidence_truncation_bound))


class RandomizeThenOptimizeGuards(unittest.TestCase):
    """Failed perturbed optimizations are counted, never returned."""

    def test_correction_none_keeps_every_solved_proposal(self) -> None:
        """Without correction the weights are uniform over the solved proposals."""
        problem = make_problem(QuadraticMap(), (0.5,))
        result = randomize_then_optimize(problem, draws=6, correction="none", seed=1)
        kept = len(result.samples)
        self.assertEqual(kept + result.solver_failures, 6)
        self.assertGreater(kept, 0)
        self.assertEqual(result.weights, (1.0 / kept,) * kept)
        self.assertTrue(math.isnan(result.acceptance_rate))
        self.assertEqual(result.stop_reason, "completed")

    def test_newton_cap_too_small_fails_every_solve(self) -> None:
        """One Newton iteration cannot solve the quadratic equation.

        Every proposal fails, so nothing is returned: no samples, no weights,
        zero weight ESS, and the stop reason says so.
        """
        problem = make_problem(QuadraticMap(), (0.5,))
        result = randomize_then_optimize(
            problem, draws=6, correction="none", max_newton_iterations=1, seed=1
        )
        self.assertEqual(result.solver_failures, 6)
        self.assertEqual(result.samples, ())
        self.assertEqual(result.weights, ())
        self.assertEqual(result.weight_ess, 0.0)
        self.assertEqual(result.stop_reason, "no_valid_proposal")

    def test_reference_where_the_forward_map_fails(self) -> None:
        """A reference outside the finite region leaves no solvable proposal."""
        problem = make_problem(QuadraticMap(limit=1.2), (0.5,))
        result = randomize_then_optimize(
            problem, draws=3, reference=(3.0,), correction="importance", seed=1
        )
        self.assertEqual(result.solver_failures, 3)
        self.assertEqual(result.samples, ())
        self.assertEqual(result.stop_reason, "no_valid_proposal")

    def test_backtracking_across_the_failure_boundary(self) -> None:
        """Trial points outside the finite region are halved, not accepted.

        Every returned sample lies inside ``|x| <= 1.2`` where the map is
        finite, and the solves that could not be completed are counted.
        """
        problem = make_problem(QuadraticMap(limit=1.2), (0.5,))
        result = randomize_then_optimize(problem, draws=20, correction="none", seed=1)
        self.assertGreater(len(result.samples), 0)
        self.assertEqual(len(result.samples) + result.solver_failures, 20)
        self.assertTrue(all(abs(s[0]) <= 1.2 for s in result.samples))


class RandomizedMaximumLikelihoodGuards(unittest.TestCase):
    """Non-converged and failed optimizations are counted as failures."""

    def test_iteration_limit_fails_every_draw(self) -> None:
        """One iteration with a tight tolerance does not converge on a nonlinear map."""
        problem = make_problem(QuadraticMap(), (0.5,))
        result = randomized_maximum_likelihood(
            problem, draws=3, max_iterations=1, gradient_tolerance=1e-14
        )
        self.assertEqual(result.failures, 3)
        self.assertEqual(result.samples, ())

    def test_start_where_the_forward_map_fails(self) -> None:
        """A reference outside the finite region raises inside the solver; counted."""
        problem = make_problem(QuadraticMap(limit=1.2), (0.5,))
        result = randomized_maximum_likelihood(problem, draws=3, reference=(3.0,))
        self.assertEqual(result.failures, 3)
        self.assertEqual(result.samples, ())


class ChainGuards(unittest.TestCase):
    """The preconditioned chains validate their settings."""

    def setUp(self) -> None:
        """Build a two-parameter problem with a nan region and its Laplace fit."""
        self.problem = make_problem(
            DiagonalMap([2.0, 1.0], value_limit=3.0, adjoint_limit=1.5), (1.0, 0.5)
        )
        self.laplace = laplace_approximation(self.problem)

    def test_beta_bounds(self) -> None:
        """``max_beta`` must lie in ``(0, 1]``."""
        for max_beta in (0.0, 1.5):
            with (
                self.subTest(max_beta=max_beta),
                self.assertRaisesRegex(ValueError, "max_beta must lie in"),
            ):
                pcn_chain(self.problem, draws=5, max_beta=max_beta)

    def test_step_must_be_a_positive_real(self) -> None:
        """A string step is a type error, a zero step a value error."""
        with self.assertRaisesRegex(TypeError, "step must be a real number"):
            dili_chain(self.problem, self.laplace, draws=5, step="a")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            dili_chain(self.problem, self.laplace, draws=5, step=0.0)

    def test_integer_arguments(self) -> None:
        """Negative and fractional burn-in, and a zero thinning stride."""
        with self.assertRaisesRegex(ValueError, "burn_in must be non-negative"):
            pcn_chain(self.problem, draws=5, burn_in=-1)
        with self.assertRaisesRegex(TypeError, "burn_in must be an integer"):
            pcn_chain(self.problem, draws=5, burn_in=1.5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "thin must be at least 1"):
            pcn_chain(self.problem, draws=5, thin=0)

    def test_complement_beta_bounds(self) -> None:
        """The complement coefficient must lie in ``(0, 1]``."""
        with self.assertRaisesRegex(ValueError, "complement_beta must lie in"):
            dili_chain(self.problem, self.laplace, draws=5, complement_beta=1.5)

    def test_dili_needs_a_gradient_at_the_start(self) -> None:
        """The adjoint is infinite at ``(2, 2)``, so no Langevin move exists."""
        with self.assertRaisesRegex(ValueError, "non-finite gradient"):
            dili_chain(self.problem, self.laplace, draws=5, initial=(2.0, 2.0))

    def test_proposals_in_the_nan_region_are_rejected_and_counted(self) -> None:
        """A large step proposes points where the map is nan; they are rejected."""
        result = dili_chain(self.problem, self.laplace, draws=40, step=3.0, seed=0)
        self.assertGreater(result.nonfinite_rejections, 0)
        self.assertLess(result.acceptance_rate, 1.0)
        self.assertTrue(
            all(max(abs(v) for v in draw) <= 3.0 for draw in result.samples)
        )

    def test_trace_options(self) -> None:
        """Burn-in without adaptation, thinning, no storage and a custom quantity.

        Four post-burn-in iterations with ``thin = 2`` record two trace
        entries (iterations 1 and 3 of the four); with fewer than four trace
        entries the effective sample size is nan.
        """
        result = pcn_chain(
            self.problem,
            draws=4,
            burn_in=2,
            adapt=False,
            store=False,
            thin=2,
            quantities=[lambda x: x[0]],
            seed=0,
        )
        self.assertEqual(result.samples, ())
        self.assertEqual(len(result.log_likelihoods), 2)
        self.assertEqual(len(result.ess), 2)
        self.assertTrue(all(math.isnan(e) for e in result.ess))


if __name__ == "__main__":
    unittest.main()
