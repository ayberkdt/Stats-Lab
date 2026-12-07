"""Guard branches of the observation laws and of maximum_likelihood_linear.

Every expected value is a closed form written in the docstring of its test:
the binomial working response ``z = eta + (y - n p) / (n p (1 - p))``, the
second moment ``E[score^2]`` of a left-censored normal observation computed
with ``math.erfc`` (independent of the information formula of the code), the
variances of a diagonal covariance, and the Poisson identity link for which a
single Fisher-scoring step from any feasible point lands on ``y``. Refusals
are asserted by exception type and a fragment of the message that names the
reason.
"""

from __future__ import annotations

import math
import unittest

from uncertis.inverse.forward.laws import (
    BinomialLaw,
    CensoredGaussianLaw,
    GaussianLaw,
    MissingMask,
    PoissonLaw,
    StudentTLaw,
    maximum_likelihood_linear,
)
from uncertis.numerics.linalg import DiagonalCovariance, IdentityOperator


def _phi(z: float) -> float:
    """Return the standard normal density."""
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _upper_tail(z: float) -> float:
    """Return the standard normal survival function from ``erfc``."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


class VectorAndIndexGuardTests(unittest.TestCase):
    """Malformed sequences are refused with the reason named."""

    def test_string_instead_of_sequence(self) -> None:
        """A string is not a sequence of reals."""
        with self.assertRaisesRegex(TypeError, "sequence of real numbers"):
            PoissonLaw().log_likelihood([1.0], "ab")

    def test_non_numeric_entry(self) -> None:
        """A non-number entry is refused."""
        with self.assertRaisesRegex(TypeError, "must contain real numbers"):
            PoissonLaw().log_likelihood([1.0, 2.0], [1.0, "a"])

    def test_empty_vector(self) -> None:
        """A law without a fixed size refuses an empty prediction."""
        with self.assertRaisesRegex(ValueError, "non-empty"):
            PoissonLaw().log_likelihood([], [])

    def test_index_validation(self) -> None:
        """Restriction indices must be integers, in range, increasing, non-empty."""
        law = BinomialLaw([4, 5, 6])
        with self.assertRaisesRegex(TypeError, "indices must be integers"):
            law.restrict([0.5])
        with self.assertRaisesRegex(TypeError, "indices must be integers"):
            law.restrict([True])
        with self.assertRaisesRegex(ValueError, "out of range"):
            law.restrict([-1])
        with self.assertRaisesRegex(ValueError, "out of range"):
            law.restrict([3])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            law.restrict([1, 1])
        with self.assertRaisesRegex(ValueError, "non-empty"):
            law.restrict([])


class BinomialLawTests(unittest.TestCase):
    """Constructor guards, scoring system and restriction of BinomialLaw."""

    def test_constructor_guards(self) -> None:
        """Trials must be a non-empty sequence of integers."""
        with self.assertRaisesRegex(TypeError, "trials must be integers"):
            BinomialLaw([4, 2.5])
        with self.assertRaisesRegex(ValueError, "non-empty"):
            BinomialLaw([])

    def test_irls_system_matches_closed_form(self) -> None:
        """At ``eta = 0`` the information is ``n/4`` and ``z = (y - n/2)/(n/4)``.

        With ``n = (4, 8)`` and ``y = (3, 2)`` the information is ``(1, 2)``,
        the working response is ``(0 + 1/1, 0 - 2/2) = (1, -1)`` and the
        whitening operator multiplies by ``sqrt(I) = (1, sqrt 2)``.
        """
        law = BinomialLaw([4, 8])
        whitening, response = law.irls_system([3.0, 2.0], [0.0, 0.0])
        self.assertEqual(response, (1.0, -1.0))
        scaled = whitening.matvec([1.0, 1.0])
        self.assertAlmostEqual(scaled[0], 1.0, delta=1e-15)
        self.assertAlmostEqual(scaled[1], math.sqrt(2.0), delta=1e-15)

    def test_restrict_keeps_the_selected_trials(self) -> None:
        """The restricted law carries the trials of the chosen indices."""
        restricted = BinomialLaw([4, 5, 6]).restrict([0, 2])
        self.assertIsInstance(restricted, BinomialLaw)
        self.assertEqual(restricted.trials, (4, 6))
        self.assertEqual(restricted.size, 2)


class StudentTLawTests(unittest.TestCase):
    """Degrees-of-freedom type guard and restriction of StudentTLaw."""

    def test_degrees_of_freedom_type(self) -> None:
        """A non-real or boolean degrees-of-freedom value is a TypeError."""
        with self.assertRaisesRegex(TypeError, "degrees_of_freedom"):
            StudentTLaw([1.0], "3")
        with self.assertRaisesRegex(TypeError, "degrees_of_freedom"):
            StudentTLaw([1.0], True)

    def test_restrict_keeps_scales_and_nu(self) -> None:
        """The restricted law has the chosen scales and the same nu."""
        restricted = StudentTLaw([1.0, 2.0, 3.0], 5.0).restrict([1, 2])
        self.assertEqual(restricted.scale, (2.0, 3.0))
        self.assertEqual(restricted.degrees_of_freedom, 5.0)
        with self.assertRaisesRegex(ValueError, "out of range"):
            StudentTLaw([1.0, 2.0], 5.0).restrict([2])


class CensoredGaussianLawTests(unittest.TestCase):
    """Limit validation, information with the mean below the limit, restriction."""

    def test_limit_entries_are_validated(self) -> None:
        """A non-number limit is a TypeError and a nan limit a ValueError."""
        with self.assertRaisesRegex(TypeError, "real numbers or None"):
            CensoredGaussianLaw([1.0], lower=[True])
        with self.assertRaisesRegex(TypeError, "real numbers or None"):
            CensoredGaussianLaw([1.0], upper=["x"])
        with self.assertRaisesRegex(ValueError, "nan"):
            CensoredGaussianLaw([1.0], lower=[math.nan])

    def test_information_when_mean_is_below_the_lower_limit(self) -> None:
        """Left censoring with ``a = (L - eta)/s > 0``.

        The expected score of the observation is ``z`` on the exact part
        ``z > a`` and ``-phi(a)/(s Phi(a))`` on the censored part, so
        ``s^2 E[score^2] = int_a^inf z^2 phi + phi(a)^2/Phi(a)`` with
        ``int_a^inf z^2 phi = a phi(a) + S(a)``. Here ``s = 2``, ``L = 3``,
        ``eta = 1`` give ``a = 1``; the survival function comes from
        ``erfc``. The agreement is limited by the rounding of a handful of
        operations, hence the relative tolerance 1e-12.
        """
        s, lower, eta = 2.0, 3.0, 1.0
        a = (lower - eta) / s
        expected = (
            a * _phi(a) + _upper_tail(a) + _phi(a) ** 2 / (1.0 - _upper_tail(a))
        ) / (s * s)
        law = CensoredGaussianLaw([s], lower=[lower])
        (value,) = law.fisher_information([eta])
        self.assertAlmostEqual(value / expected, 1.0, delta=1e-12)

    def test_restrict_selects_sd_and_limits(self) -> None:
        """Restriction keeps the standard deviations and limits of the indices."""
        law = CensoredGaussianLaw(
            [1.0, 2.0, 3.0], lower=[None, 0.0, 1.0], upper=[5.0, None, 9.0]
        )
        restricted = law.restrict([0, 2])
        self.assertEqual(restricted.sd, (1.0, 3.0))
        self.assertEqual(restricted.lower, (-math.inf, 1.0))
        self.assertEqual(restricted.upper, (5.0, 9.0))


class GaussianLawDiagonalTests(unittest.TestCase):
    """The diagonal covariance shortcuts of GaussianLaw."""

    def test_fisher_information_is_inverse_variance(self) -> None:
        """For ``Gamma = diag(1, 4, 9)`` the information diagonal is ``(1, 1/4, 1/9)``.

        The code stores square roots of the variances; the round trip costs at
        most a few units in the last place, so 1e-14 relative is generous.
        """
        law = GaussianLaw(DiagonalCovariance([1.0, 4.0, 9.0]))
        got = law.fisher_information([0.0, 0.0, 0.0])
        for value, variance in zip(got, (1.0, 4.0, 9.0), strict=True):
            self.assertAlmostEqual(value * variance, 1.0, delta=1e-14)

    def test_restrict_keeps_the_selected_variances(self) -> None:
        """Restricting ``diag(1, 4, 9)`` to ``(0, 2)`` gives ``diag(1, 9)``.

        The log-density at ``r = (1, 3)`` of that law is
        ``-(1/2)(1 + 1 + log 9 + 2 log 2 pi)``.
        """
        law = GaussianLaw(DiagonalCovariance([1.0, 4.0, 9.0]))
        restricted = law.restrict([0, 2])
        self.assertEqual(restricted.size, 2)
        expected = -0.5 * (2.0 + math.log(9.0) + 2.0 * math.log(2.0 * math.pi))
        got = restricted.log_likelihood([1.0, 3.0], [0.0, 0.0])
        self.assertAlmostEqual(got, expected, delta=1e-13)


class MissingMaskGuardTests(unittest.TestCase):
    """Constructor guards and restriction of MissingMask."""

    def test_constructor_guards(self) -> None:
        """The wrapped object, the flags and their length are validated."""
        law = PoissonLaw()
        with self.assertRaisesRegex(TypeError, "ObservationLaw"):
            MissingMask("not a law", [True])
        with self.assertRaisesRegex(TypeError, "booleans"):
            MissingMask(law, [1, 0])
        with self.assertRaisesRegex(ValueError, "non-empty"):
            MissingMask(law, [])
        with self.assertRaisesRegex(ValueError, "every observation is masked"):
            MissingMask(law, [False, False])

    def test_restrict_to_observed_entries(self) -> None:
        """Restriction to observed entries is the restriction of the inner law."""
        mask = MissingMask(BinomialLaw([4, 5, 6]), [True, False, True])
        restricted = mask.restrict([0, 2])
        self.assertEqual(restricted.trials, (4, 6))

    def test_restrict_to_a_masked_entry_is_refused(self) -> None:
        """A masked observation cannot be selected."""
        mask = MissingMask(BinomialLaw([4, 5, 6]), [True, False, True])
        with self.assertRaisesRegex(ValueError, "masked observation"):
            mask.restrict([0, 1])


class MaximumLikelihoodGuardTests(unittest.TestCase):
    """Argument guards and non-convergent exits of maximum_likelihood_linear."""

    def setUp(self) -> None:
        """Provide a one-parameter Poisson problem with ``y = 4``."""
        self.law = PoissonLaw()

    def test_regularization_type(self) -> None:
        """A boolean or string regularization is a TypeError."""
        with self.assertRaisesRegex(TypeError, "regularization"):
            maximum_likelihood_linear(
                [[1.0]], [4.0], self.law, regularization="1", initial=[1.0]
            )
        with self.assertRaisesRegex(TypeError, "regularization"):
            maximum_likelihood_linear(
                [[1.0]], [4.0], self.law, regularization=True, initial=[1.0]
            )

    def test_max_iterations_must_be_a_positive_integer(self) -> None:
        """Zero, a float and a boolean are refused."""
        for bad in (0, 1.5, True):
            with self.subTest(max_iterations=bad):
                with self.assertRaisesRegex(ValueError, "max_iterations"):
                    maximum_likelihood_linear(
                        [[1.0]], [4.0], self.law, initial=[1.0], max_iterations=bad
                    )

    def test_penalty_column_count(self) -> None:
        """A penalty with the wrong number of columns is refused."""
        with self.assertRaisesRegex(ValueError, "penalty must have as many columns"):
            maximum_likelihood_linear(
                [[1.0]], [4.0], self.law, penalty=[[1.0, 0.0]], initial=[1.0]
            )

    def test_iteration_budget_is_not_convergence(self) -> None:
        """One step with ``max_iterations = 1`` stops on the budget.

        For the Poisson identity link ``z = eta + (y/eta - 1)/(1/eta) = y``,
        so a single full step from ``x = 1`` lands on ``x = y = 4``. The loop
        ends before it can test the decrement, hence ``converged`` is False
        with ``stop_reason == "max_iterations"`` although the point is
        already optimal.
        """
        result = maximum_likelihood_linear(
            [[1.0]], [4.0], self.law, initial=[1.0], max_iterations=1
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "max_iterations")
        self.assertEqual(result.iterations, 1)
        self.assertAlmostEqual(result.estimate[0], 4.0, delta=1e-9)

    def test_every_trial_infeasible_stops_with_the_start_point(self) -> None:
        """If the law is undefined at all trial points the line search fails.

        The stub raises ``ValueError`` for any ``eta != 0``, which the solver
        treats as an infinite objective. The result must report the failure
        and return the unchanged start point, not a solution.
        """

        class _OnlyAtZero(GaussianLaw):
            """Gaussian law defined only at ``eta = 0``."""

            def log_likelihood(self, y, eta):
                """Raise for any prediction other than zero."""
                if eta[0] != 0.0:
                    raise ValueError("undefined away from zero")
                return super().log_likelihood(y, eta)

        law = _OnlyAtZero(DiagonalCovariance([1.0]))
        result = maximum_likelihood_linear([[1.0]], [1.0], law)
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "line_search_failed")
        self.assertEqual(result.estimate, (0.0,))
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.gradient_norm, 1.0)

    def test_identity_penalty_is_the_default(self) -> None:
        """Explicit identity penalty equals the default (sanity of the guard path)."""
        law = GaussianLaw(DiagonalCovariance([1.0]))
        plain = maximum_likelihood_linear([[1.0]], [1.0], law, regularization=1.0)
        explicit = maximum_likelihood_linear(
            [[1.0]],
            [1.0],
            law,
            regularization=1.0,
            penalty=IdentityOperator(1),
        )
        self.assertAlmostEqual(plain.estimate[0], 0.5, delta=1e-10)
        self.assertAlmostEqual(explicit.estimate[0], 0.5, delta=1e-10)


if __name__ == "__main__":
    unittest.main()
