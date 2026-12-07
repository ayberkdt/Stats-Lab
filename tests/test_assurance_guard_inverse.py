"""Inverse-problem routines must not present a failed or partial result as complete.

The Laplace and likelihood-informed-subspace checks use a diagonal
linear-Gaussian model ``y = diag(g) x + e`` with prior ``x ~ N(0, I)`` and
noise ``e ~ N(0, s2 I)``. Its Gauss-Newton Hessian has the eigenvalues
``g_i**2 / s2`` and its evidence is the closed form
``sum_i log N(y_i; 0, g_i**2 + s2)``, computed in the tests from the
definition of the normal density. The Laplace evidence of the library keeps
only the retained directions, so it exceeds the closed form by exactly
``1/2 sum_omitted log(1 + lambda_i)``; a reported truncation bound must be at
least that error.

The remaining checks (derivative callbacks, simulator failures, line-search
decisions) state their expected outcome in the docstring of the test.

References:
    [EQ-INV-LAPX-004], [EQ-INV-LIS-015]. Gaussian marginal likelihood of a
    linear model.

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.core.random_streams import RandomStream
from uncertis.inverse.forward.laws import GaussianLaw, maximum_likelihood_linear
from uncertis.inverse.nonlinear.constrained import (
    bounded_gauss_newton,
    robust_gauss_newton,
)
from uncertis.inverse.sampling.sbi import (
    SimulationFailure,
    SimulatorContract,
    WorkLedger,
    draw_dataset,
    simulate_summary,
)
from uncertis.numerics.linalg import (
    DiagonalCovariance,
    IdentityOperator,
    ScaledIdentityCovariance,
)
from uncertis.workflow.inverse_study import InverseStudy


class DiagonalModel:
    """Forward model ``x -> g * x`` (componentwise) with its exact derivatives."""

    def __init__(self, gains: tuple[float, ...]) -> None:
        """Store the gains."""
        self.gains = gains
        self.input_dimension = self.output_dimension = len(gains)

    def value(self, x: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``g * x``."""
        return tuple(g * v for g, v in zip(self.gains, x, strict=True))

    def jvp(self, x: tuple[float, ...], v: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``g * v``."""
        return tuple(g * t for g, t in zip(self.gains, v, strict=True))

    def vjp(self, x: tuple[float, ...], w: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``g * w``."""
        return tuple(g * t for g, t in zip(self.gains, w, strict=True))


def make_data(count: int) -> tuple[float, ...]:
    """Return fixed data of the given length."""
    return tuple(0.3 * math.sin(1.0 + i) + 0.1 for i in range(count))


def closed_form_evidence(
    gains: tuple[float, ...], data: tuple[float, ...], noise_variance: float
) -> float:
    """Return ``sum_i log N(y_i; 0, g_i**2 + s2)``."""
    total = 0.0
    for g, y in zip(gains, data, strict=True):
        variance = g * g + noise_variance
        total += -0.5 * (math.log(2.0 * math.pi * variance) + y * y / variance)
    return total


def laplace_result(
    gains: tuple[float, ...],
    noise_variance: float,
    *,
    threshold: float,
    max_rank: int | None = None,
    method: str = "randomized",
) -> object:
    """Run the Laplace stage on the diagonal model and return its result."""
    count = len(gains)
    study = InverseStudy(
        DiagonalModel(gains),
        seed=1,
        data=make_data(count),
        noise=ScaledIdentityCovariance(count, noise_variance),
        prior_factor=IdentityOperator(count),
    )
    return study.laplace(
        threshold=threshold, max_rank=max_rank, lis_method=method
    ).result


class CappedRankBoundTest(unittest.TestCase):
    """A rank cap that drops informed directions must not report a zero bound."""

    GAINS = (6.0, 4.0, 3.0, 2.0)
    VARIANCE = 1.0

    def test_cap_below_informed_count_states_the_omitted_term(self) -> None:
        """Dropping three of four informed directions: bound equals the dropped term."""
        eigenvalues = [g * g / self.VARIANCE for g in self.GAINS]
        exact = closed_form_evidence(self.GAINS, make_data(4), self.VARIANCE)
        for cap in (1, 2, 3):
            with self.subTest(max_rank=cap):
                result = laplace_result(
                    self.GAINS, self.VARIANCE, threshold=1e-2, max_rank=cap
                )
                omitted = 0.5 * math.fsum(math.log1p(v) for v in eigenvalues[cap:])
                self.assertEqual(result.rank, cap)
                self.assertEqual(result.lis_stop_reason, "rank_cap")
                self.assertGreater(result.log_evidence_truncation_bound, 0.0)
                self.assertAlmostEqual(
                    result.log_evidence_truncation_bound, omitted, delta=1e-9 * omitted
                )
                self.assertLessEqual(
                    result.log_evidence - exact,
                    result.log_evidence_truncation_bound * (1.0 + 1e-9),
                )
                self.assertGreaterEqual(
                    result.log_evidence + result.log_evidence_truncation_bound,
                    exact - 1e-9,
                )

    def test_cap_equal_to_informed_count_drops_nothing(self) -> None:
        """A cap that removes no direction above the threshold keeps the zero bound."""
        exact = closed_form_evidence(self.GAINS, make_data(4), self.VARIANCE)
        result = laplace_result(self.GAINS, self.VARIANCE, threshold=1e-2, max_rank=4)
        self.assertEqual(result.rank, 4)
        self.assertEqual(result.log_evidence_truncation_bound, 0.0)
        self.assertAlmostEqual(result.log_evidence, exact, delta=1e-8)

    def test_omitted_term_below_threshold_is_not_reported_as_zero(self) -> None:
        """A resolved spectrum with directions below the threshold: bound is the sum."""
        gains = (6.0, 4.0, 0.5, 0.25)
        eigenvalues = [g * g / self.VARIANCE for g in gains]
        exact = closed_form_evidence(gains, make_data(4), self.VARIANCE)
        result = laplace_result(gains, self.VARIANCE, threshold=1.0)
        omitted = 0.5 * math.fsum(math.log1p(v) for v in eigenvalues[2:])
        self.assertEqual(result.rank, 2)
        self.assertAlmostEqual(
            result.log_evidence_truncation_bound, omitted, delta=1e-9 * omitted
        )
        self.assertAlmostEqual(
            result.log_evidence - exact, omitted, delta=1e-8 * omitted
        )

    def test_threshold_alone_never_gives_a_zero_bound(self) -> None:
        """Without a cap, a resolved direction below the threshold is in the bound.

        With ``g = (10, 3)`` and unit noise the eigenvalues are 100 and 9; for
        threshold 20 the second is left out of the determinant, so the
        evidence exceeds the closed form by ``1/2 log(10)``, and for a
        threshold of 1e300 both are left out.
        """
        for gains, threshold, kept in (
            ((10.0, 3.0), 20.0, 1),
            ((10.0, 3.0), 1.0e300, 0),
            ((10.0, 0.1), 1.0, 1),
        ):
            exact = closed_form_evidence(gains, make_data(2), 1.0)
            omitted = 0.5 * math.fsum(
                math.log1p(g * g) for g in sorted(gains, reverse=True)[kept:]
            )
            for method in ("randomized", "lanczos"):
                with self.subTest(gains=gains, threshold=threshold, method=method):
                    result = laplace_result(
                        gains, 1.0, threshold=threshold, method=method
                    )
                    bound = result.log_evidence_truncation_bound
                    self.assertEqual(result.rank, kept)
                    self.assertAlmostEqual(bound, omitted, delta=1e-9 * omitted)
                    self.assertAlmostEqual(
                        result.log_evidence - exact, omitted, delta=1e-9 * omitted
                    )

    def test_unresolved_tail_is_never_a_smaller_number(self) -> None:
        """When the subspace stays below the full dimension the bound is nan or true."""
        count = 30
        gains = tuple(3.0 - 0.09 * i for i in range(count))
        exact = closed_form_evidence(gains, make_data(count), self.VARIANCE)
        for cap in (1, 3):
            for method in ("randomized", "lanczos"):
                with self.subTest(max_rank=cap, method=method):
                    result = laplace_result(
                        gains,
                        self.VARIANCE,
                        threshold=0.05,
                        max_rank=cap,
                        method=method,
                    )
                    bound = result.log_evidence_truncation_bound
                    self.assertEqual(result.rank, cap)
                    self.assertTrue(
                        math.isnan(bound)
                        or result.log_evidence - exact <= bound * (1.0 + 1e-9)
                    )

    def test_capped_and_bracketed_bound_covers_the_dropped_directions(self) -> None:
        """Three eigenvalues 1e4 and 27 of 0.09, cap 1: the dropped ones are counted.

        The first six computed values are the three large ones and three small
        ones, so the threshold 1 is bracketed while two large directions are
        dropped by the cap; a bound that charged only ``log(1 + threshold)``
        for every omitted direction would undercut the dropped term
        ``1/2 * 2 * log(1 + 1e4)`` by far.
        """
        gains = (100.0,) * 3 + (0.3,) * 27
        exact = closed_form_evidence(gains, make_data(30), self.VARIANCE)
        result = laplace_result(gains, self.VARIANCE, threshold=1.0, max_rank=1)
        bound = result.log_evidence_truncation_bound
        self.assertEqual(result.rank, 1)
        self.assertEqual(result.lis_stop_reason, "rank_cap")
        self.assertFalse(math.isnan(bound))
        self.assertGreater(bound, math.log1p(1.0e4))
        self.assertLessEqual(result.log_evidence - exact, bound)

    def test_stage_warns_about_the_cap(self) -> None:
        """The Laplace stage record names the directions dropped by the cap."""
        count = len(self.GAINS)
        study = InverseStudy(
            DiagonalModel(self.GAINS),
            seed=1,
            data=make_data(count),
            noise=ScaledIdentityCovariance(count, self.VARIANCE),
            prior_factor=IdentityOperator(count),
        )
        record = study.laplace(threshold=1e-2, max_rank=1)
        self.assertTrue(any("max_rank" in text for text in record.warnings))


class LanczosRepeatedEigenvalueTest(unittest.TestCase):
    """A Lanczos breakdown must not be read as having found every direction."""

    VARIANCE = 0.25

    def check(
        self,
        gains: tuple[float, ...],
        threshold: float,
        expected_rank: int,
        max_rank: int | None = None,
    ) -> None:
        """Compare the Lanczos Laplace result against the closed-form evidence."""
        count = len(gains)
        eigenvalues = [g * g / self.VARIANCE for g in gains]
        exact = closed_form_evidence(gains, make_data(count), self.VARIANCE)
        result = laplace_result(
            gains,
            self.VARIANCE,
            threshold=threshold,
            max_rank=max_rank,
            method="lanczos",
        )
        retained = sorted(eigenvalues, reverse=True)[:expected_rank]
        omitted = 0.5 * math.fsum(
            math.log1p(v) for v in sorted(eigenvalues, reverse=True)[expected_rank:]
        )
        self.assertEqual(result.rank, expected_rank)
        self.assertTrue(result.converged)
        for found, wanted in zip(result.eigenvalues, retained, strict=True):
            self.assertAlmostEqual(found, wanted, delta=1e-7 * wanted)
        bound = result.log_evidence_truncation_bound
        self.assertFalse(math.isnan(bound))
        self.assertAlmostEqual(
            result.log_evidence - exact, omitted, delta=1e-7 * max(omitted, 1.0)
        )
        self.assertGreaterEqual(bound * (1.0 + 1e-9) + 1e-12, omitted)

    def test_identity_spectrum(self) -> None:
        """Hessian 4 I of dimension 40: all forty directions are retained."""
        self.check((1.0,) * 40, threshold=0.5, expected_rank=40)

    def test_two_repeated_eigenvalues(self) -> None:
        """Two distinct eigenvalues of multiplicity 12 each."""
        self.check((2.0,) * 12 + (1.0,) * 12, threshold=0.5, expected_rank=24)

    def test_only_part_of_the_spectrum_is_above_the_threshold(self) -> None:
        """Ten eigenvalues 4 above the threshold 0.5, thirty at 0.16 below it."""
        self.check((1.0,) * 10 + (0.2,) * 30, threshold=0.5, expected_rank=10)

    def test_cap_on_a_repeated_spectrum(self) -> None:
        """A cap of 5 on an eigenvalue of multiplicity 20 keeps exactly five."""
        count = 20
        gains = (1.0,) * count
        exact = closed_form_evidence(gains, make_data(count), self.VARIANCE)
        result = laplace_result(
            gains, self.VARIANCE, threshold=0.5, max_rank=5, method="lanczos"
        )
        bound = result.log_evidence_truncation_bound
        self.assertEqual(result.rank, 5)
        self.assertTrue(math.isnan(bound) or result.log_evidence - exact <= bound)
        self.assertGreater(result.log_evidence - exact, 0.0)

    def test_matches_randomized_method(self) -> None:
        """Both eigensolvers agree on rank and evidence for a repeated spectrum."""
        gains = (2.0,) * 6 + (1.0,) * 6 + (0.1,) * 6
        results = [
            laplace_result(gains, self.VARIANCE, threshold=0.5, method=method)
            for method in ("lanczos", "randomized")
        ]
        self.assertEqual(results[0].rank, results[1].rank)
        self.assertAlmostEqual(
            results[0].log_evidence, results[1].log_evidence, delta=1e-8
        )


class ReflectedGaussianLaw(GaussianLaw):
    """Gaussian law whose working response is reflected about the prediction.

    For ``eta = A x`` with the identity operator the exact Fisher step solves
    ``z = y``; the reflected response ``z = 2 eta - y`` makes the linear solve
    return the mirror image of that step, which is an ascent direction of the
    objective while the score stays correct.
    """

    def irls_system(self, y, eta):
        """Return the whitening and the reflected working response."""
        whitening, z = super().irls_system(y, eta)
        return whitening, tuple(2.0 * e - v for e, v in zip(eta, z, strict=True))


class AscentDirectionTest(unittest.TestCase):
    """A step that is not a descent direction is a failure, not convergence."""

    def test_reflected_step_is_not_reported_as_converged(self) -> None:
        """Objective 1/2 (y - x)^2 at x = 0: the decrement is -y^2, far below zero."""
        for y in (0.5, 3.0, -2.0, 1.0e3):
            with self.subTest(y=y):
                law = ReflectedGaussianLaw(DiagonalCovariance([1.0]))
                result = maximum_likelihood_linear([[1.0]], [y], law)
                self.assertFalse(result.converged)
                self.assertEqual(result.stop_reason, "ascent_direction")
                self.assertEqual(result.estimate, (0.0,))
                self.assertEqual(result.iterations, 0)

    def test_zero_decrement_at_the_optimum_still_converges(self) -> None:
        """At the minimiser x = y the reflected step is zero: decrement 0 converges."""
        for y in (0.5, -2.0, 40.0):
            with self.subTest(y=y):
                law = ReflectedGaussianLaw(DiagonalCovariance([1.0]))
                result = maximum_likelihood_linear([[1.0]], [y], law, initial=(y,))
                self.assertTrue(result.converged)
                self.assertEqual(result.stop_reason, "decrement_tolerance")

    def test_honest_law_converges_in_one_step(self) -> None:
        """The Gaussian Fisher step is exact: x = y after one step."""
        for y in (0.5, -2.0, 40.0):
            with self.subTest(y=y):
                law = GaussianLaw(DiagonalCovariance([1.0]))
                result = maximum_likelihood_linear([[1.0]], [y], law)
                self.assertTrue(result.converged)
                self.assertEqual(result.stop_reason, "decrement_tolerance")
                self.assertAlmostEqual(result.estimate[0], y, delta=1e-9 * abs(y))


class LinearMap:
    """Scalar map ``x -> 2 x`` whose derivatives turn non-finite on request."""

    input_dimension = 1
    output_dimension = 1

    def __init__(self, bad: str) -> None:
        """Store which derivative misbehaves."""
        self.bad = bad

    def value(self, x: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``2 x``."""
        return (2.0 * x[0],)

    def jvp(self, x: tuple[float, ...], v: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``2 v``, or nan if the map is set to misbehave."""
        if self.bad == "jvp":
            return (math.nan,)
        return (2.0 * v[0],)

    def vjp(self, x: tuple[float, ...], w: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``2 w``, or nan if the map is set to misbehave."""
        if self.bad == "vjp":
            return (math.nan,)
        return (2.0 * w[0],)


class QuadraticMap:
    """Scalar map ``x -> 2 x + x^2`` whose jvp is nan beyond ``region``."""

    input_dimension = 1
    output_dimension = 1

    def __init__(self, region: float) -> None:
        """Store the point beyond which the jvp is not finite."""
        self.region = region

    def value(self, x: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``2 x + x^2``."""
        return (2.0 * x[0] + x[0] ** 2,)

    def jvp(self, x: tuple[float, ...], v: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``(2 + 2 x) v``, or nan beyond the region."""
        if x[0] > self.region:
            return (math.nan,)
        return ((2.0 + 2.0 * x[0]) * v[0],)

    def vjp(self, x: tuple[float, ...], w: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``(2 + 2 x) w``."""
        return ((2.0 + 2.0 * x[0]) * w[0],)


class ActiveSplitMap:
    """Map ``x -> 2 x`` on the plane whose jvp is nan when ``v[1]`` is nonzero."""

    input_dimension = 2
    output_dimension = 2

    def value(self, x: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``2 x``."""
        return (2.0 * x[0], 2.0 * x[1])

    def jvp(self, x: tuple[float, ...], v: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``2 v``, with nan in the second component if ``v[1]`` is set."""
        return (2.0 * v[0], math.nan if v[1] != 0.0 else 0.0)

    def vjp(self, x: tuple[float, ...], w: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``2 w``."""
        return (2.0 * w[0], 2.0 * w[1])


class DecayingAdjointMap:
    """Scalar map ``x -> 2 x`` whose ``vjp`` turns nan after its first call."""

    input_dimension = 1
    output_dimension = 1

    def __init__(self) -> None:
        """Start with no adjoint call made."""
        self.adjoint_calls = 0

    def value(self, x: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``2 x``."""
        return (2.0 * x[0],)

    def jvp(self, x: tuple[float, ...], v: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``2 v``."""
        return (2.0 * v[0],)

    def vjp(self, x: tuple[float, ...], w: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``2 w`` on the first call (the gradient) and nan afterwards."""
        self.adjoint_calls += 1
        return (2.0 * w[0] if self.adjoint_calls == 1 else math.nan,)


class NonfiniteDerivativeStatusTest(unittest.TestCase):
    """Non-finite derivative output ends with the documented ``nonfinite`` status."""

    def test_bounded_gauss_newton_reports_the_status_for_both_derivatives(self) -> None:
        """Both derivative callbacks give the same status at the start point."""
        for bad in ("jvp", "vjp"):
            with self.subTest(bad=bad):
                result = bounded_gauss_newton(
                    LinearMap(bad), (1.0,), (-5.0,), (5.0,), (0.0,)
                )
                self.assertEqual(result.stop_reason, "nonfinite")
                self.assertFalse(result.converged)
                self.assertEqual(result.estimate, (0.0,))

    def test_bounded_gauss_newton_healthy_model_converges(self) -> None:
        """The same map with finite derivatives reaches x = 1/2, where 2 x = 1."""
        result = bounded_gauss_newton(
            LinearMap("none"), (1.0,), (-5.0,), (5.0,), (0.0,)
        )
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.estimate[0], 0.5, delta=1e-8)

    def test_nonfinite_after_progress_keeps_the_last_good_point(self) -> None:
        """For G(x) = 2 x + x^2 the first Gauss-Newton step is 1/2; there jvp is nan.

        From x = 0 with data 1: residual -1, Jacobian 2, step 1/2, accepted
        because the objective drops from 1/2 to 1/32. At x = 1/2 the Jacobian
        is 3 and the residual 1/4, so the gradient is nonzero and the next
        step needs the jvp, which returns nan beyond x = 1/4.
        """
        result = bounded_gauss_newton(
            QuadraticMap(region=0.25), (1.0,), (-5.0,), (5.0,), (0.0,)
        )
        self.assertEqual(result.stop_reason, "nonfinite")
        self.assertFalse(result.converged)
        self.assertEqual(result.iterations, 1)
        self.assertEqual(result.estimate, (0.5,))

    def test_active_variable_jvp_is_covered(self) -> None:
        """One free and one active variable: the jvp along the active gradient is nan.

        With ``G(x) = 2 x`` and data ``(1, -1)`` on ``[0, 5]^2`` the point
        ``(0, 0)`` has gradient ``(-2, 2)``: the first variable is free, the
        second sits at its lower bound with the gradient pointing out. The
        free solve touches only the first coordinate (finite), the step along
        the active gradient needs ``jvp`` with a second component (nan).
        """
        result = bounded_gauss_newton(
            ActiveSplitMap(), (1.0, -1.0), (0.0, 0.0), (5.0, 5.0), (0.0, 0.0)
        )
        self.assertEqual(result.stop_reason, "nonfinite")
        self.assertFalse(result.converged)

    def test_adjoint_inside_the_inner_solve_is_covered(self) -> None:
        """The gradient is finite; the adjoint calls of the inner solve are nan."""
        for solver, args in (
            (bounded_gauss_newton, ((1.0,), (-5.0,), (5.0,), (0.0,))),
            (robust_gauss_newton, ((1.0,),)),
        ):
            with self.subTest(solver=solver.__name__):
                result = solver(DecayingAdjointMap(), *args)
                self.assertEqual(result.stop_reason, "nonfinite")
                self.assertFalse(result.converged)

    def test_robust_gauss_newton_reports_the_status_for_both_derivatives(self) -> None:
        """The robust solver documents the same status and now returns it."""
        for bad in ("jvp", "vjp"):
            with self.subTest(bad=bad):
                result = robust_gauss_newton(LinearMap(bad), (1.0,), initial=(0.0,))
                self.assertEqual(result.stop_reason, "nonfinite")
                self.assertFalse(result.converged)


def _drawing_contract(
    error: type[Exception] | None, summary: object = None
) -> SimulatorContract:
    """Return a contract whose simulator raises ``error`` for draws below 0.3."""

    def simulator(theta: tuple[float, ...], rng: random.Random) -> tuple[float, ...]:
        """Fail on 30 percent of the draws, otherwise return the parameter."""
        if error is not None and rng.random() < 0.3:
            raise error("bad draw")
        return (theta[0],)

    return SimulatorContract(
        lambda rng: (rng.gauss(0.0, 1.0),),
        simulator,
        summary,  # type: ignore[arg-type]
    )


class SimulatorValueErrorTest(unittest.TestCase):
    """A ``ValueError`` raised by the simulator or summary is a counted failure."""

    def test_value_error_is_converted_and_counted(self) -> None:
        """The documented conversion holds for ValueError and ArithmeticError alike."""
        for error in (ValueError, ArithmeticError, ZeroDivisionError):
            with self.subTest(error=error.__name__):
                ledger = WorkLedger()
                contract = _drawing_contract(error)
                with self.assertRaises(SimulationFailure):
                    for index in range(40):
                        simulate_summary(contract, (0.0,), random.Random(index), ledger)
                self.assertEqual(ledger.failures, 1)
                self.assertGreaterEqual(ledger.simulator_calls, 1)

    def test_discard_policy_counts_the_failures(self) -> None:
        """Every failed call is redrawn and counted: attempts = kept + failures."""
        ledger = WorkLedger()
        dataset = draw_dataset(
            _drawing_contract(ValueError),
            20,
            RandomStream(1),
            failure_policy="discard",
            max_failure_fraction=0.9,
            ledger=ledger,
        )
        self.assertEqual(len(dataset.parameters), 20)
        self.assertGreater(dataset.failures, 0)
        self.assertEqual(ledger.failures, dataset.failures)
        self.assertEqual(ledger.simulator_calls, dataset.attempts)
        self.assertEqual(dataset.attempts, 20 + dataset.failures)

    def test_raise_policy_raises_the_failure_type(self) -> None:
        """Under the default policy the first failure surfaces as SimulationFailure."""
        ledger = WorkLedger()
        with self.assertRaises(SimulationFailure):
            draw_dataset(
                _drawing_contract(ValueError), 40, RandomStream(1), ledger=ledger
            )
        self.assertEqual(ledger.failures, 1)

    def test_value_error_of_the_summary_is_a_failure(self) -> None:
        """A summary callable that raises ValueError is converted too."""

        def summary(data: tuple[float, ...]) -> tuple[float, ...]:
            """Reject every output."""
            raise ValueError("cannot summarise")

        ledger = WorkLedger()
        with self.assertRaises(SimulationFailure):
            simulate_summary(
                _drawing_contract(None, summary), (0.0,), random.Random(1), ledger
            )
        self.assertEqual((ledger.simulator_calls, ledger.failures), (1, 1))

    def test_empty_summary_stays_a_contract_violation(self) -> None:
        """An empty summary is a ValueError of the function and is not a failure."""
        ledger = WorkLedger()
        with self.assertRaises(ValueError) as caught:
            simulate_summary(
                _drawing_contract(None, lambda data: ()),
                (0.0,),
                random.Random(1),
                ledger,
            )
        self.assertNotIsInstance(caught.exception, SimulationFailure)
        self.assertEqual((ledger.simulator_calls, ledger.failures), (1, 0))

    def test_empty_summary_is_not_discarded(self) -> None:
        """The discard policy must not swallow the contract violation."""
        with self.assertRaises(ValueError) as caught:
            draw_dataset(
                _drawing_contract(None, lambda data: ()),
                3,
                RandomStream(1),
                failure_policy="discard",
                max_failure_fraction=0.9,
            )
        self.assertNotIsInstance(caught.exception, SimulationFailure)


if __name__ == "__main__":
    unittest.main()
