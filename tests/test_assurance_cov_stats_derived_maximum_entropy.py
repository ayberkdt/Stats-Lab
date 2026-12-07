"""Guard branches of the maximum-entropy solver and its distribution object.

Refusals of ``maximum_entropy`` are driven one condition at a time and checked
by exception type and a fragment naming the reason. The laws that are solved
in the previously unexecuted branches are compared with closed forms:

* ``upper=0`` with ``mean=-1`` is the mirrored exponential law, density
  ``exp(x)`` on ``x < 0``, so ``F(x) = exp(x)``, ``F^-1(p) = log p``, mean
  ``-1`` and variance ``1``;
* no constraint on ``[0, 1]`` is uniform;
* the single constraint ``E[X^8] = 1/8`` on the real line is solved by
  ``exp(-x^8)`` (``E[lambda x^8] = 1/8`` for the density
  ``exp(-lambda x^8)``), whose density at zero is ``1 / (2 Gamma(9/8))``;
* ``mean=1`` on ``[0, inf)`` is the exponential law whatever finite ``scale``
  the quadrature map uses, so its median is ``log 2``.

References:
    [REF-JAYNES-1957], [REF-COVER-THOMAS-2006, Chapter 12], [REF-JUNK-2000].

"""

from __future__ import annotations

import math
import unittest

from uncertis.core.random_streams import RandomStream
from uncertis.stats.distributions.derived.maximum_entropy import maximum_entropy

QUADRATURE_RELATIVE = 1e-10


class ScriptedGenerator:
    """Generator whose ``random`` method returns a fixed list of values."""

    def __init__(self, values):
        """Store the values to return in order."""
        self._values = list(values)

    def random(self) -> float:
        """Return the next scripted value."""
        return self._values.pop(0)


class ScriptedStream(RandomStream):
    """Stream whose generator replays scripted uniform draws."""

    def generator(self):
        """Return a generator that yields a zero twice and then 0.25."""
        return ScriptedGenerator([0.0, 0.0, 0.25])


class InputRefusalTests(unittest.TestCase):
    """Specification errors are refused with the reason named."""

    def assert_refused(self, reason, *args, error=ValueError, **kwargs) -> None:
        """Assert that ``maximum_entropy(*args, **kwargs)`` raises with ``reason``."""
        with self.assertRaisesRegex(error, reason):
            maximum_entropy(*args, **kwargs)

    def test_scalar_options(self) -> None:
        """Tolerance, constraint names, initial length and scale are checked."""
        self.assert_refused("tolerance must be positive", 0.0, 1.0, tolerance=0.0)
        self.assert_refused(
            "must name every constraint",
            0.0,
            1.0,
            constraints=((lambda x: x, 0.5),),
            constraint_names=("a", "b"),
        )
        self.assert_refused(
            "one multiplier per constraint", 0.0, 1.0, mean=0.5, initial=(0.0, 0.0)
        )
        self.assert_refused(
            "scale must be positive", 0.0, math.inf, mean=1.0, scale=-1.0
        )

    def test_constraint_pair_must_hold_a_callable(self) -> None:
        """A number in the function slot of a constraint pair is a TypeError."""
        self.assert_refused(
            "callable, value",
            0.0,
            1.0,
            constraints=((3.0, 0.5),),
            error=TypeError,
        )

    def test_moment_specification(self) -> None:
        """Inconsistent standardized and raw moment inputs are refused."""
        self.assert_refused(
            "variance must be positive", 0.0, 1.0, mean=0.5, variance=0.0
        )
        self.assert_refused(
            "require mean and variance", 0.0, 1.0, mean=0.5, skewness=0.0
        )
        self.assert_refused("positive integers", 0.0, 1.0, raw_moments={0: 1.0})
        self.assert_refused(
            "conflicts with raw_moments",
            mean=0.0,
            variance=1.0,
            excess_kurtosis=1.0,
            raw_moments={4: 4.0},
        )

    def test_raw_moments_with_non_positive_variance(self) -> None:
        """Raw moments m1 = 1/2 and m2 = 1/4 imply variance 0, which is refused."""
        self.assert_refused(
            "variance implied by the moments must be positive",
            0.0,
            1.0,
            raw_moments={1: 0.5, 2: 0.25},
        )

    def test_real_line_mean_with_a_custom_constraint_needs_a_start(self) -> None:
        """A mean and a custom pair give no decaying start on the real line."""
        self.assert_refused(
            "needs decaying initial multipliers",
            mean=0.0,
            constraints=((lambda x: x * x, 1.0),),
        )

    def test_odd_top_moment_on_the_real_line(self) -> None:
        """A lone odd moment has no maximizer (Junk): the order must be even."""
        self.assert_refused("must have even order", raw_moments={3: 0.0})
        self.assert_refused("must have even order", raw_moments={1: 0.0})

    def test_odd_top_moment_that_the_lower_solution_misses(self) -> None:
        """Mean 0, variance 1, third moment 0.3: the normal has third moment 0."""
        self.assert_refused(
            "cannot decay at both ends",
            raw_moments={1: 0.0, 2: 1.0, 3: 0.3},
        )

    def test_odd_top_moment_that_the_lower_solution_meets(self) -> None:
        """Mean 0, variance 1 and third moment 0 are met by the normal law."""
        law = maximum_entropy(raw_moments={1: 0.0, 2: 1.0, 3: 0.0})
        self.assertEqual(law.multipliers[-1], 0.0)
        self.assertEqual(law.constraint_names[-1], "E[X^3]")
        self.assertAlmostEqual(law.pdf(0.0), 1.0 / math.sqrt(2.0 * math.pi), delta=1e-9)


class SolverGuardTests(unittest.TestCase):
    """Non-convergence, degenerate constraints and non-finite features."""

    def test_iteration_limit_zero_is_not_presented_as_a_solution(self) -> None:
        """With no Newton step allowed, mean 0.3 on [0, 1] cannot be met.

        The start is the uniform law, whose mean is 1/2, so the residual is not
        within tolerance and the solve must report non-convergence.
        """
        with self.assertRaisesRegex(
            ValueError, r"did not converge \(iteration limit reached"
        ):
            maximum_entropy(0.0, 1.0, mean=0.3, max_iterations=0)

    def test_constant_constraint_with_unreachable_target(self) -> None:
        """E[1] = 2 cannot hold: the constant function has no variance."""
        with self.assertRaisesRegex(ValueError, "constant on the support"):
            maximum_entropy(0.0, 1.0, constraints=((lambda x: 1.0, 2.0),))

    def test_non_finite_constraint_function(self) -> None:
        """A feature that returns infinity at a node is refused."""
        with self.assertRaisesRegex(ValueError, "not finite at x"):
            maximum_entropy(0.0, 1.0, constraints=((lambda x: math.inf, 1.0),))

    def test_start_whose_exponent_overflows(self) -> None:
        """A multiplier of 1e308 on a feature of size 1e10 overflows the exponent."""
        with self.assertRaisesRegex(ValueError, "non-integrable exponent"):
            maximum_entropy(
                0.0,
                1.0,
                constraints=((lambda x: 1e10 * x, 5e9),),
                initial=(1e308,),
            )

    def test_constraint_that_leaves_the_exponent_flat_at_infinity(self) -> None:
        """E[1 / (1 + X)] on [0, inf) has no maximizer: exp(-l / (1 + x)) -> 1.

        The density tends to a positive constant, so the outermost panel keeps
        its mass under refinement and the solve must refuse.
        """
        with self.assertRaisesRegex(ValueError, "does not decay"):
            maximum_entropy(
                0.0,
                math.inf,
                constraints=((lambda x: 1.0 / (1.0 + x), 0.5),),
                initial=(1.0,),
            )

    def test_bfgs_without_constraints_is_the_uniform_law(self) -> None:
        """No constraint on [0, 1] is the uniform density 1 for either method."""
        law = maximum_entropy(0.0, 1.0, method="bfgs")
        self.assertEqual(law.diagnostics.message, "no constraints")
        self.assertEqual(law.diagnostics.iterations, 0)
        self.assertAlmostEqual(law.pdf(0.3), 1.0, delta=1e-12)
        self.assertAlmostEqual(law.cdf(0.3), 0.3, delta=1e-12)

    def test_even_power_decays_beyond_the_grid_checks(self) -> None:
        """E[X^8] = 1/8 on the real line is solved by exp(-x^8).

        Written as ``x**8`` the feature raises OverflowError far out, written as
        a product it returns infinity; the density at zero is
        ``1 / (2 Gamma(9/8))`` in both cases.
        """
        reference = 1.0 / (2.0 * math.gamma(1.0 + 1.0 / 8.0))
        for name, feature in (
            ("power", lambda x: x**8),
            ("product", lambda x: x * x * x * x * x * x * x * x),
        ):
            with self.subTest(form=name):
                law = maximum_entropy(constraints=((feature, 0.125),), initial=(1.0,))
                self.assertTrue(law.diagnostics.converged)
                self.assertAlmostEqual(
                    law.pdf(0.0) / reference, 1.0, delta=QUADRATURE_RELATIVE
                )
                self.assertAlmostEqual(law.cdf(0.0), 0.5, delta=1e-10)


class UpperHalfLineTests(unittest.TestCase):
    """The mirrored exponential law on ``(-inf, 0]``."""

    @classmethod
    def setUpClass(cls) -> None:
        """Solve the problem once."""
        cls.law = maximum_entropy(upper=0.0, mean=-1.0)

    def test_distribution_function_and_quantiles(self) -> None:
        """F(x) = exp(x) and F^-1(p) = log p, in both quantile directions."""
        for x in (-3.0, -1.0, -0.2):
            with self.subTest(x=x):
                self.assertAlmostEqual(
                    self.law.cdf(x) / math.exp(x), 1.0, delta=QUADRATURE_RELATIVE
                )
        for p in (0.25, 0.75):
            with self.subTest(p=p):
                self.assertAlmostEqual(
                    self.law.quantile(p) / math.log(p),
                    1.0,
                    delta=QUADRATURE_RELATIVE,
                )
        self.assertAlmostEqual(
            self.law.isf(0.75) / math.log(0.25), 1.0, delta=QUADRATURE_RELATIVE
        )

    def test_moments(self) -> None:
        """The mean is -1 and the variance 1."""
        self.assertAlmostEqual(self.law.mean, -1.0, delta=1e-9)
        self.assertAlmostEqual(self.law.variance, 1.0, delta=1e-9)

    def test_mean_and_variance_on_the_upper_half_line_are_met(self) -> None:
        """A mean -1 and variance 1 on (-inf, 0] are reproduced by the solution.

        The moment-space check uses the upper localizing matrix; the solved law
        is verified by the independent adaptive quadrature of ``expect``.
        """
        law = maximum_entropy(upper=0.0, mean=-1.0, variance=1.0)
        self.assertAlmostEqual(law.mean, -1.0, delta=1e-8)
        self.assertAlmostEqual(law.variance, 1.0, delta=1e-8)
        self.assertAlmostEqual(law.cdf(0.0), 1.0, delta=1e-12)


class ScaleOptionTests(unittest.TestCase):
    """The quadrature scale changes the map, not the law."""

    def test_given_scale_leaves_the_exponential_law_unchanged(self) -> None:
        """Mean 1 on [0, inf) with scale 2 still has median log 2 and density 1 at 0."""
        law = maximum_entropy(0.0, math.inf, mean=1.0, scale=2.0)
        self.assertAlmostEqual(
            law.quantile(0.5) / math.log(2.0), 1.0, delta=QUADRATURE_RELATIVE
        )
        self.assertAlmostEqual(law.pdf(0.0), 1.0, delta=1e-9)


class DistributionObjectTests(unittest.TestCase):
    """Edge behaviour of the quantile functions and of ``sample``."""

    @classmethod
    def setUpClass(cls) -> None:
        """Solve the uniform law on [0, 1] once."""
        cls.uniform = maximum_entropy(0.0, 1.0)

    def test_survival_function_below_the_support(self) -> None:
        """S(x) = 1 for x below the lower end."""
        self.assertEqual(self.uniform.sf(-1.0), 1.0)

    def test_isf_above_one_half_uses_the_quantile(self) -> None:
        """S^-1(3/4) = F^-1(1/4) = 1/4 for the uniform law."""
        self.assertAlmostEqual(self.uniform.isf(0.75), 0.25, delta=1e-12)

    def test_probabilities_below_the_resolution_of_the_support(self) -> None:
        """Probabilities of 1e-320 resolve to x < 1e-300 and, from above, to 1.0.

        The exact quantile of the uniform law is p itself; 1 - 1e-320 rounds to
        1.0 in double precision.
        """
        self.assertLess(self.uniform.quantile(1e-320), 1e-300)
        self.assertEqual(self.uniform.isf(1e-320), 1.0)

    def test_sample_redraws_a_zero_uniform(self) -> None:
        """A uniform draw of exactly 0 is rejected; the next draw 0.25 is used.

        The quantile of 0.25 of the uniform law on [0, 1] is 0.25.
        """
        (draw,) = self.uniform.sample(1, seed=ScriptedStream(1))
        self.assertAlmostEqual(draw, 0.25, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
