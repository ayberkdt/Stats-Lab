"""Guard branches of the generic MCMC samplers, result container and Laplace fit.

Every refusal is driven with an input that breaks exactly one documented
condition and is checked by exception type and a fragment of the reason. The
Laplace approximation of ``log p(x) = -(x - 1)^2 / 8`` (the normal law with mean
1 and variance 4) is exact: mode 1, covariance 4 and log normalizer
``log sqrt(2 pi 4)``, whichever derivative option finds them.

References:
    [REF-GELMAN-ETAL-2013, Sections 4.1 and 11.4], [REF-VEHTARI-ETAL-2021],
    [REF-TIERNEY-KADANE-1986].

"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.inference.mcmc.core import (
    MarkovChain,
    MCMCResult,
    adaptive_metropolis,
    effective_sample_size,
    laplace_approximation,
    monte_carlo_standard_error,
    random_walk_metropolis,
)

COVARIANCE = ((1.0,),)


def standard_log_density(x) -> float:
    """Return the standard normal log-density up to a constant."""
    return -0.5 * x[0] ** 2


def chain(samples, seed: int = 0) -> MarkovChain:
    """Return a chain holding ``samples`` with placeholder bookkeeping."""
    return MarkovChain(
        tuple(tuple(s) for s in samples),
        (0.0,) * len(samples),
        1.0,
        math.nan,
        COVARIANCE,
        len(samples),
        seed,
    )


class MarkovChainTests(unittest.TestCase):
    """Access to one chain's coordinates."""

    def test_column_index_out_of_range(self) -> None:
        """A chain of 1-D draws has no coordinate 3, and an empty chain has none."""
        with self.assertRaisesRegex(IndexError, "out of range"):
            chain([(1.0,), (2.0,)]).column(3)
        with self.assertRaisesRegex(IndexError, "out of range"):
            chain([]).column(0)


class ResultContainerTests(unittest.TestCase):
    """Shape and name checks of ``MCMCResult``."""

    def build(self, chains, names=("a",)) -> MCMCResult:
        """Return a result with the given chains and names."""
        return MCMCResult(tuple(chains), tuple(names), "test", 0, 1)

    def test_shape_refusals(self) -> None:
        """Empty, ragged and mismatched containers are refused with the reason."""
        one = chain([(1.0,), (2.0,)])
        cases = (
            ("at least one chain", [], ("a",)),
            ("at least one kept draw", [chain([])], ("a",)),
            ("same number of draws", [one, chain([(1.0,)])], ("a",)),
            ("same dimension", [chain([(1.0,), (2.0, 3.0)])], ("a",)),
            ("match the chain dimension", [one], ("a", "b")),
            ("must be distinct", [chain([(1.0, 2.0), (3.0, 4.0)])], ("a", "a")),
        )
        for reason, chains, names in cases:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    self.build(chains, names)

    def test_parameter_lookup(self) -> None:
        """Unknown names and out-of-range positions are refused."""
        result = self.build([chain([(1.0,), (2.0,)])])
        self.assertEqual(result.index("a"), 0)
        with self.assertRaisesRegex(KeyError, "unknown parameter"):
            result.index("b")
        with self.assertRaisesRegex(IndexError, "out of range"):
            result.index(1)

    def test_covariance_needs_two_draws(self) -> None:
        """A single pooled draw has no sample covariance."""
        result = self.build([chain([(1.0,)])])
        with self.assertRaisesRegex(ValueError, "at least two draws"):
            result.covariance()


class SamplerArgumentTests(unittest.TestCase):
    """Argument checks shared by both Metropolis samplers."""

    def walk(self, initial=(0.0,), **kwargs):
        """Run a short random-walk Metropolis with overridable arguments."""
        options = {"proposal_covariance": COVARIANCE, "draws": 5, "seed": 1}
        options.update(kwargs)
        return random_walk_metropolis(standard_log_density, list(initial), **options)

    def test_run_lengths_must_be_positive(self) -> None:
        """Zero chains or a zero thinning interval are refused."""
        with self.assertRaisesRegex(ValueError, "chains must be positive"):
            self.walk(chains=0)
        with self.assertRaisesRegex(ValueError, "thin must be positive"):
            self.walk(thin=0)

    def test_initial_points(self) -> None:
        """Empty, mismatched and ragged starting points are refused."""
        with self.assertRaisesRegex(ValueError, "initial must be non-empty"):
            self.walk(initial=())
        with self.assertRaisesRegex(ValueError, "one initial point per chain"):
            random_walk_metropolis(
                standard_log_density,
                [[0.0], [0.0]],
                proposal_covariance=COVARIANCE,
                draws=5,
                chains=3,
            )
        for ragged in ([[], []], [[0.0, 0.0], [0.0]]):
            with self.subTest(initial=ragged):
                with self.assertRaisesRegex(ValueError, "positive dimension"):
                    random_walk_metropolis(
                        standard_log_density,
                        ragged,
                        proposal_covariance=COVARIANCE,
                        draws=5,
                        chains=2,
                    )

    def test_proposal_covariance_must_match_the_dimension(self) -> None:
        """A 2 x 2 covariance for a 1-D state is refused."""
        with self.assertRaisesRegex(ValueError, "match the state dimension"):
            self.walk(proposal_covariance=((1.0, 0.0), (0.0, 1.0)))

    def test_log_density_must_not_return_plus_infinity_or_nan(self) -> None:
        """A log-density of +inf (or NaN) at a proposal is refused, not accepted."""

        def positive_infinity(x) -> float:
            """Return 0 at the origin and +inf elsewhere."""
            return 0.0 if x[0] == 0.0 else math.inf

        def not_a_number(x) -> float:
            """Return 0 at the origin and NaN elsewhere."""
            return 0.0 if x[0] == 0.0 else math.nan

        for function, reason in (
            (positive_infinity, r"\+inf"),
            (not_a_number, "NaN"),
        ):
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    random_walk_metropolis(
                        function,
                        [0.0],
                        proposal_covariance=COVARIANCE,
                        draws=5,
                        seed=1,
                    )

    def test_adaptive_options(self) -> None:
        """Non-positive scale, regularization and interval are refused."""
        for option, reason in (
            ({"scale": -1.0}, "scale must be positive"),
            ({"regularization": 0.0}, "regularization must be positive"),
            ({"adaptation_interval": 0}, "adaptation_interval must be positive"),
        ):
            with self.subTest(option=option):
                with self.assertRaisesRegex(ValueError, reason):
                    adaptive_metropolis(
                        standard_log_density,
                        [0.0],
                        draws=5,
                        warmup=5,
                        seed=1,
                        **option,
                    )


class EffectiveSampleSizeTests(unittest.TestCase):
    """The estimator with one unsplit chain."""

    def test_four_draws_have_tau_two(self) -> None:
        """For n <= 5 the reference algorithm gives tau = 2, so ESS = n / 2 = 2."""
        value = effective_sample_size([[1.0, 2.0, 3.0, 5.0]], split=False)
        self.assertEqual(value, 2.0)


class StandardErrorTests(unittest.TestCase):
    """The Monte Carlo standard error of degenerate chains."""

    def test_constant_chains_have_no_defined_error(self) -> None:
        """Equal draws give zero variance, an undefined ESS and a NaN ratio.

        Four chains of ten equal draws are used.
        """
        chains = [[1.0] * 10 for _ in range(4)]
        self.assertTrue(math.isnan(monte_carlo_standard_error(chains)))


class LaplaceTests(unittest.TestCase):
    """Argument handling and derivative options of ``laplace_approximation``."""

    @staticmethod
    def log_density(x) -> float:
        """Return ``-(x - 1)^2 / 8``, the N(1, 4) log-density up to a constant."""
        return -((x[0] - 1.0) ** 2) / 8.0

    def test_arguments_are_checked(self) -> None:
        """An empty start and an unknown gradient option are refused."""
        with self.assertRaisesRegex(ValueError, "initial must be non-empty"):
            laplace_approximation(self.log_density, [])
        with self.assertRaisesRegex(ValueError, "gradient must be one of"):
            laplace_approximation(self.log_density, [0.0], gradient="bogus")

    def test_finite_difference_option(self) -> None:
        """``"finite"`` never tries dual numbers and still recovers N(1, 4).

        BFGS with a finite-difference gradient locates the mode to about 1e-6, and
        the central Hessian of a quadratic is exact to rounding, so the tolerances
        are 1e-5 for the mode and 1e-6 relative for the covariance.
        """
        result = laplace_approximation(self.log_density, [0.0], gradient="finite")
        self.assertEqual(result.gradient_method, "finite-difference")
        self.assertEqual(result.hessian_method, "finite-difference")
        self.assertAlmostEqual(result.mode[0], 1.0, delta=1e-5)
        self.assertAlmostEqual(result.covariance[0][0] / 4.0, 1.0, delta=1e-6)
        self.assertAlmostEqual(
            result.log_normalizer, math.log(math.sqrt(8.0 * math.pi)), delta=1e-5
        )

    def test_forward_is_an_alias_of_autodiff(self) -> None:
        """``"forward"`` is the exact forward-mode gradient: mode 1, covariance 4."""
        result = laplace_approximation(self.log_density, [0.0], gradient="forward")
        self.assertEqual(result.gradient_method, "autodiff")
        self.assertEqual(result.hessian_method, "autodiff")
        self.assertAlmostEqual(result.mode[0], 1.0, delta=1e-8)
        self.assertAlmostEqual(result.covariance[0][0], 4.0, delta=1e-9)

    def test_analytic_gradient_option(self) -> None:
        """A callable gradient ``-(x - 1)/4`` is labelled analytic.

        The Hessian is then taken by automatic differentiation, which is exact
        for a quadratic, so the covariance is 4 to rounding.
        """
        result = laplace_approximation(
            self.log_density, [0.0], gradient=lambda x: [-(x[0] - 1.0) / 4.0]
        )
        self.assertEqual(result.gradient_method, "analytic")
        self.assertEqual(result.hessian_method, "autodiff")
        self.assertAlmostEqual(result.mode[0], 1.0, delta=1e-8)
        self.assertAlmostEqual(result.covariance[0][0], 4.0, delta=1e-9)

    def test_density_of_the_wrong_dimension_is_refused(self) -> None:
        """A 2-vector is not a point of a 1-D approximation."""
        result = laplace_approximation(self.log_density, [0.0])
        with self.assertRaisesRegex(ValueError, "approximation dimension"):
            result.log_pdf([0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
