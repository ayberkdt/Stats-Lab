"""Guard branches of the non-normal location posteriors.

Expected values come from closed forms: the Cauchy law (Student ``t`` with one
degree of freedom) has the distribution function ``1/2 + atan(z) / pi`` and
quartiles at plus and minus one; the Student and Laplace log densities are
written out; the rectangular posterior with an unknown half-width and a
uniform prior on it is integrated by hand (``h(a) = a**-2`` on ``[0.6, 3]``);
and the heavy tail of a Student ``t`` law with half a degree of freedom is
the power law ``C |z|**-(nu + 1)`` whose mass beyond ``X`` is ``2 C X**-nu / nu``.

References:
    [EQ-MEAS-GUM-070], [EQ-MEAS-GUM-071], [EQ-MEAS-GUM-072] define the laws
    and the posteriors under test.

"""

from __future__ import annotations

import math
import unittest

from uncertis.uq.bayesian.nonnormal import (
    ErrorLaw,
    LocationPrior,
    _phi_mass,
    flat_location_prior,
    laplace_errors,
    location_posterior,
    normal_location_prior,
    rectangular_posterior,
    student_t_errors,
)
from uncertis.uq.bayesian.scale_priors import (
    half_cauchy_prior,
    log_uniform_prior,
    uniform_prior,
)

READINGS = [-1.0, 0.0, 1.0]


class ErrorLawDensityTests(unittest.TestCase):
    """Log densities of the three standardized error laws."""

    def test_student_t_with_one_degree_is_the_cauchy_density(self) -> None:
        """``f(z) = 1 / (pi (1 + z^2))``, so ``log f(2) = -log(5 pi)``.

        ``lgamma`` agrees with the exact Gamma values to a few ulps, so
        1e-12 relative leaves ample room.

        """
        value = student_t_errors(1.0).log_density(2.0)
        self.assertAlmostEqual(value, -math.log(5.0 * math.pi), delta=1e-12)

    def test_student_t_with_two_degrees_at_zero(self) -> None:
        """``f(0) = 1 / (2 sqrt 2)`` for ``nu = 2``."""
        value = student_t_errors(2.0).log_density(0.0)
        self.assertAlmostEqual(value, -1.5 * math.log(2.0), delta=1e-12)

    def test_laplace_density(self) -> None:
        """``f(z) = exp(-|z|) / 2``."""
        law = laplace_errors()
        self.assertAlmostEqual(law.log_density(-3.0), -3.0 - math.log(2.0), delta=1e-15)

    def test_rectangular_density_has_support_minus_one_to_one(self) -> None:
        """Density 1/2 on ``[-1, 1]`` and zero outside, the end points included."""
        law = ErrorLaw("rectangular")
        self.assertEqual(law.log_density(1.0), -math.log(2.0))
        self.assertEqual(law.log_density(-0.25), -math.log(2.0))
        self.assertEqual(law.log_density(1.0001), -math.inf)


class PriorAndInputGuardTests(unittest.TestCase):
    """Refusals at construction and at the entry of the posterior builders."""

    def test_location_prior_kind_and_sd(self) -> None:
        """An unknown kind and a non-positive standard deviation are refused."""
        with self.assertRaisesRegex(ValueError, "'flat' or 'normal'"):
            LocationPrior("uniform")
        with self.assertRaisesRegex(ValueError, "sd must be positive"):
            normal_location_prior(0.0, 0.0)

    def test_readings_are_required(self) -> None:
        """No reading, no posterior, for both builders."""
        with self.assertRaisesRegex(ValueError, "at least one reading"):
            location_posterior([], student_t_errors(3.0), 1.0)
        with self.assertRaisesRegex(ValueError, "at least one reading"):
            rectangular_posterior([], 1.0)

    def test_cells_per_unit_must_be_an_integer_of_at_least_two(self) -> None:
        """A boolean, a float and a value below two are refused."""
        for cells, fragment in ((True, "integer"), (2.5, "integer"), (1, "at least 2")):
            with self.subTest(cells=cells):
                with self.assertRaisesRegex(ValueError, fragment):
                    location_posterior(
                        READINGS, student_t_errors(3.0), 1.0, cells_per_unit=cells
                    )

    def test_known_scale_must_be_positive_and_unknown_scale_needs_spread(self) -> None:
        """A zero scale, a single reading and equal readings each name the reason."""
        law = student_t_errors(3.0)
        with self.assertRaisesRegex(ValueError, "scale must be positive"):
            location_posterior(READINGS, law, 0.0)
        with self.assertRaisesRegex(ValueError, "at least two readings"):
            location_posterior([1.0], law, log_uniform_prior())
        with self.assertRaisesRegex(ValueError, "not all be equal"):
            location_posterior([2.0, 2.0, 2.0], law, log_uniform_prior())

    def test_improper_posterior_is_refused(self) -> None:
        """Two readings and a flat prior on sigma give tail exponent 1.

        The exponent is ``n + k - 1 = 2 + 0 - 1 = 1`` and a density that
        decays like ``|mu|**-1`` has no finite mass.

        """
        with self.assertRaisesRegex(ValueError, "improper"):
            location_posterior([1.0, 2.0], student_t_errors(3.0), uniform_prior())

    def test_scale_prior_far_from_the_readings_is_refused(self) -> None:
        """A prior supported near 1e300 cannot meet readings of order one."""
        with self.assertRaisesRegex(ValueError, "too far from the readings"):
            location_posterior(
                READINGS, student_t_errors(3.0), uniform_prior(1e300, 2e300)
            )
        with self.assertRaisesRegex(ValueError, "too far from the readings"):
            rectangular_posterior([0.0, 1.0], uniform_prior(1e60, 2e60))


class LocationPosteriorTests(unittest.TestCase):
    """The tabulated posterior for one Cauchy reading with unit scale."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build the posterior once: ``mu = x + sigma t_1`` with ``x = 0``."""
        cls.posterior = location_posterior([0.0], student_t_errors(1.0), 1.0)

    def test_distribution_function_saturates_outside_the_grid(self) -> None:
        """Beyond the tabulated range the distribution function is 0 and 1."""
        self.assertEqual(self.posterior.cdf(-1e300), 0.0)
        self.assertEqual(self.posterior.cdf(1e300), 1.0)

    def test_distribution_function_is_the_cauchy_one(self) -> None:
        """``F(1) = 1/2 + atan(1) / pi = 3/4``.

        The grid keeps all but 1e-13 of the mass and cells are integrated
        by Gauss-Legendre, so 1e-10 is far above the achievable error.

        """
        self.assertAlmostEqual(self.posterior.cdf(1.0), 0.75, delta=1e-10)

    def test_shortest_half_interval_is_the_quartile_interval(self) -> None:
        """The Cauchy density is symmetric and unimodal: ``(-1, 1)`` is shortest."""
        low, high = self.posterior.interval(0.5)
        self.assertAlmostEqual(low, -1.0, delta=1e-9)
        self.assertAlmostEqual(high, 1.0, delta=1e-9)

    def test_probabilities_and_sizes_are_validated(self) -> None:
        """The quantile and the interval need ``0 < p < 1``; samples need ``n >= 1``."""
        for p in (0.0, 1.0, 1.5):
            with self.subTest(p=p):
                with self.assertRaisesRegex(ValueError, "strictly between 0 and 1"):
                    self.posterior.quantile(p)
                with self.assertRaisesRegex(ValueError, "strictly between 0 and 1"):
                    self.posterior.interval(p)
        for size in (0, True, 2.5):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    self.posterior.sample(size, seed=1)


class HeavyTailTests(unittest.TestCase):
    """A tail exponent just above one forces the full grid extent."""

    def test_grid_reaches_the_maximum_extent_and_reports_the_missing_mass(
        self,
    ) -> None:
        """Student ``t`` with ``nu = 1/2``: the grid stops at ``sinh(50)``.

        The density of the location is ``f_nu(mu)`` with unit scale and
        ``f_nu(z) ~ C nu^((nu+1)/2) |z|^-(nu+1)``,
        ``C = Gamma((nu+1)/2) / (sqrt(nu pi) Gamma(nu/2))``; the mass beyond
        ``X`` on both sides is ``2 C nu^((nu+1)/2) X^-nu / nu``. The relative
        correction of the asymptotic form is of order ``nu / X^2``, far below
        1e-6, the allowance for the quadrature normalisation.

        """
        nu = 0.5
        posterior = location_posterior([0.0], student_t_errors(nu), 1.0)
        edge = posterior.edges[-1]
        self.assertAlmostEqual(edge / math.sinh(50.0), 1.0, delta=1e-12)
        constant = (
            math.gamma(0.5 * (nu + 1.0))
            / (math.sqrt(nu * math.pi) * math.gamma(0.5 * nu))
            * nu ** (0.5 * (nu + 1.0))
        )
        expected = 2.0 * constant * edge**-nu / nu
        self.assertAlmostEqual(posterior.truncated_mass / expected, 1.0, delta=1e-6)
        self.assertAlmostEqual(posterior.cdf(0.0), 0.5, delta=1e-12)
        self.assertIsNone(posterior.mean)


class BoundedScalePriorTests(unittest.TestCase):
    """A proper, very wide log-uniform prior approaches the improper one."""

    def test_wide_bounds_reproduce_the_reference_posterior(self) -> None:
        """Bounds ``[1e-6, 1e6]`` change the interval by under 1e-9.

        The prior mass outside the bounds has relative weight about
        ``(1e-6)**n`` for ``n = 3`` readings of scale one; the observed
        difference of the 90 % interval ends is 6e-12, so 1e-9 is safe.

        """
        law = student_t_errors(3.0)
        bounded = location_posterior(READINGS, law, log_uniform_prior(1e-6, 1e6))
        reference = location_posterior(READINGS, law, log_uniform_prior())
        low_b, high_b = bounded.interval(0.9)
        low_r, high_r = reference.interval(0.9)
        self.assertAlmostEqual(low_b, low_r, delta=1e-9)
        self.assertAlmostEqual(high_b, high_r, delta=1e-9)
        self.assertAlmostEqual(bounded.cdf(0.0), 0.5, delta=1e-12)


class PhiMassTests(unittest.TestCase):
    """The normal mass helper picks the stable tail form."""

    def test_upper_tail_form(self) -> None:
        """``P(1 < Z < 2) = 0.1359051219832779`` (standard normal table)."""
        self.assertAlmostEqual(_phi_mass(1.0, 2.0), 0.1359051219832779, delta=1e-15)

    def test_lower_tail_form(self) -> None:
        """The same mass by symmetry for ``[-2, -1]``."""
        self.assertAlmostEqual(_phi_mass(-2.0, -1.0), 0.1359051219832779, delta=1e-15)


class RectangularKnownWidthTests(unittest.TestCase):
    """Known half-width: uniform for a flat prior, truncated normal otherwise."""

    def test_flat_prior_is_uniform_on_the_support(self) -> None:
        """Readings 0 and 1, half-width 1.5: support ``[0.5 - 1, 0.5 + 1]``.

        The distribution function is linear on ``[-0.5, 1.5]``, the quantile
        of 0.25 is ``-0.5 + 0.25 * 2``, and the 90 % interval of a uniform law
        has length 1.8.

        """
        posterior = rectangular_posterior([0.0, 1.0], 1.5)
        self.assertEqual(posterior.cdf(-0.5), 0.0)
        self.assertEqual(posterior.cdf(-2.0), 0.0)
        self.assertEqual(posterior.cdf(1.5), 1.0)
        self.assertEqual(posterior.cdf(9.0), 1.0)
        self.assertAlmostEqual(posterior.cdf(0.5), 0.5, delta=1e-15)
        self.assertAlmostEqual(posterior.quantile(0.25), 0.0, delta=1e-15)
        low, high = posterior.interval(0.9)
        self.assertAlmostEqual(high - low, 1.8, delta=1e-15)
        self.assertAlmostEqual(0.5 * (low + high), 0.5, delta=1e-15)

    def test_truncated_normal_cdf_above_and_below_the_prior_mean(self) -> None:
        """Readings 3 and 4, half-width 1.5, standard normal prior.

        The support is ``[2.5, 4.5]``, entirely above the prior mean 0, so
        ``F(3.5) = (Phi(3.5) - Phi(2.5)) / (Phi(4.5) - Phi(2.5))`` with
        ``Phi`` from ``erf``. The ``erf`` differences are about 6e-3 with
        1e-16 absolute error, hence 1e-12 relative. The mirror readings give
        the complementary value.

        """

        def phi(z: float) -> float:
            """Return the standard normal distribution function from ``erf``."""
            return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

        expected = (phi(3.5) - phi(2.5)) / (phi(4.5) - phi(2.5))
        prior = normal_location_prior(0.0, 1.0)
        above = rectangular_posterior([3.0, 4.0], 1.5, prior)
        self.assertAlmostEqual(above.cdf(3.5), expected, delta=1e-12)
        below = rectangular_posterior([-4.0, -3.0], 1.5, prior)
        self.assertAlmostEqual(below.cdf(-3.5), 1.0 - expected, delta=1e-12)

    def test_samples_stay_on_the_support_and_repeat_for_one_seed(self) -> None:
        """Known width: inverse-cdf draws lie in ``[-0.5, 1.5]`` and repeat."""
        posterior = rectangular_posterior([0.0, 1.0], 1.5)
        first = posterior.sample(20, seed=7)
        self.assertEqual(first, posterior.sample(20, seed=7))
        self.assertTrue(all(-0.5 <= x <= 1.5 for x in first))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            posterior.sample(0, seed=7)

    def test_probability_is_validated(self) -> None:
        """Quantile and interval need ``0 < p < 1``."""
        posterior = rectangular_posterior([0.0, 1.0], 1.5)
        with self.assertRaisesRegex(ValueError, "strictly between 0 and 1"):
            posterior.quantile(1.0)
        with self.assertRaisesRegex(ValueError, "strictly between 0 and 1"):
            posterior.interval(0.0)


class RectangularUnknownWidthTests(unittest.TestCase):
    """Unknown half-width with a uniform prior on ``[0.6, 3]``.

    With readings 0 and 1 (``c = R = 0.5``, ``n = 2``) the integrand is
    ``h(a) = a**-2`` on ``[0.6, 3]``; the normaliser is
    ``Z = int (a - R) h(a) da = ln 5 + 0.5 / 3 - 0.5 / 0.6`` and the density
    of ``mu`` is ``G(R + |mu - c|) / (2 Z)`` with ``G(r) = 1 / max(r, 0.6) -
    1 / 3``.

    """

    Z = math.log(5.0) + 0.5 / 3.0 - 0.5 / 0.6

    @classmethod
    def setUpClass(cls) -> None:
        """Build the posterior once."""
        cls.posterior = rectangular_posterior([0.0, 1.0], uniform_prior(0.6, 3.0))

    def one_sided(self, d: float) -> float:
        """Return ``P(c <= mu <= c + d)`` by the hand integral of ``G``."""
        flat = (1.0 / 0.6 - 1.0 / 3.0) * 0.1
        r1 = 0.5 + d
        if r1 <= 0.6:
            return (1.0 / 0.6 - 1.0 / 3.0) * d / (2.0 * self.Z)
        return (flat + math.log(r1 / 0.6) - (r1 - 0.6) / 3.0) / (2.0 * self.Z)

    def test_distribution_function_matches_the_hand_integral(self) -> None:
        """Both sides of the midrange, inside the flat part and beyond it.

        The quadrature is 8-point Gauss-Legendre on panels of width 0.5 in
        ``log t``; the observed agreement is 1e-16, the allowance 1e-12.

        """
        for d in (0.0, 0.05, 0.3, 1.0):
            with self.subTest(d=d):
                self.assertAlmostEqual(
                    self.posterior.cdf(0.5 + d), 0.5 + self.one_sided(d), delta=1e-12
                )
                self.assertAlmostEqual(
                    self.posterior.cdf(0.5 - d), 0.5 - self.one_sided(d), delta=1e-12
                )

    def test_quantile_inverts_the_hand_integral(self) -> None:
        """The median is the midrange and the 0.9 quantile has cdf 0.9."""
        self.assertEqual(self.posterior.quantile(0.5), 0.5)
        q = self.posterior.quantile(0.9)
        self.assertAlmostEqual(0.5 + self.one_sided(q - 0.5), 0.9, delta=1e-12)

    def test_interval_is_symmetric_about_the_midrange(self) -> None:
        """A density that falls away from ``c`` has a symmetric shortest interval."""
        low, high = self.posterior.interval(0.9)
        self.assertAlmostEqual(0.5 * (low + high), 0.5, delta=1e-12)
        self.assertAlmostEqual(
            0.5 + self.one_sided(high - 0.5) - (0.5 - self.one_sided(0.5 - low)),
            0.9,
            delta=1e-12,
        )

    def test_standard_deviation_matches_the_hand_integral(self) -> None:
        """``Var = int (a - R)^3 h(a) da / (3 Z)`` with an elementary antiderivative.

        ``(a - 0.5)^3 / a^2 = a - 1.5 + 0.75 / a - 0.125 / a^2`` integrates to
        ``a^2 / 2 - 1.5 a + 0.75 ln a + 0.125 / a``.

        """

        def antiderivative(a: float) -> float:
            """Return the antiderivative of ``(a - 0.5)^3 / a^2``."""
            return a * a / 2.0 - 1.5 * a + 0.75 * math.log(a) + 0.125 / a

        variance = (antiderivative(3.0) - antiderivative(0.6)) / (3.0 * self.Z)
        self.assertAlmostEqual(
            self.posterior.standard_deviation, math.sqrt(variance), delta=1e-12
        )

    def test_flat_location_prior_is_the_default(self) -> None:
        """An explicit flat prior builds the same posterior."""
        explicit = rectangular_posterior(
            [0.0, 1.0], uniform_prior(0.6, 3.0), flat_location_prior()
        )
        self.assertEqual(explicit.cdf(1.0), self.posterior.cdf(1.0))


class RectangularFarTailTests(unittest.TestCase):
    """Points far beyond the stored integration window."""

    def test_distribution_function_saturates_far_from_the_midrange(self) -> None:
        """A half-Cauchy prior on the half-width gives tail exponent 3.

        The mass beyond ``d`` decays like ``d**-2`` (``n = 2``, ``k = 2``),
        so at ``1e30`` from the midrange it is about 1e-60 and the
        distribution function is 1 and 0 to well within 1e-12.

        """
        posterior = rectangular_posterior([0.0, 1.0], half_cauchy_prior(1.0))
        self.assertEqual(posterior.tail_exponent, 3.0)
        self.assertAlmostEqual(posterior.cdf(0.5 + 1e30), 1.0, delta=1e-12)
        self.assertAlmostEqual(posterior.cdf(0.5 - 1e30), 0.0, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
