"""Tests for the Bayesian Type A evaluation.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name; analytic values are compared at relative 1e-12 with the
formula recomputed here, stored values within half a unit of their last
digit. The simulation is an independent check only.

References:
    [REF-JCGM-101-2008], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.numerics import integrate
from uncertis.stats.distributions import StudentT
from uncertis.uq import (
    NormalInverseGamma,
    bayesian_standard_uncertainty,
    bayesian_type_a,
    credible_interval,
    mean_posterior,
    normal_inverse_gamma_prior,
    normal_inverse_gamma_update,
    reference_prior,
    type_a_comparison_table,
    type_a_evaluation,
)

FX_03_TYPEA_T_READINGS = [10.03, 9.98, 10.05, 10.01, 9.96]


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


def relative(actual: float, expected: float) -> float:
    """Return ``|actual - expected| / |expected|``.

    Args:
        actual: Computed value.
        expected: Reference value, non-zero.

    Returns:
        The relative difference.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return abs(actual - expected) / abs(expected)


class ReferencePosteriorTests(StoredValueMixin):
    """Posterior of the mean under the reference prior."""

    def test_fx_03_typea_t_reference_posterior(self) -> None:
        """FX-03-TYPEA-T: u_GUM, the t-law deviation and their ratio."""
        result = bayesian_type_a(FX_03_TYPEA_T_READINGS)
        self.assertStored(result.mean, "10.006")
        self.assertStored(result.u_gum, "0.01630950643")
        assert result.u_bayes is not None and result.ratio is not None
        self.assertStored(result.u_bayes, "0.02306512519")
        self.assertStored(result.ratio, "1.414213562")
        self.assertEqual(result.posterior.dof, 4.0)
        self.assertEqual(result.evaluation, "reference prior p(mu, sigma) ~ 1/sigma")

    def test_fx_03_typea_t_matches_existing_type_a_evaluation(self) -> None:
        """FX-03-TYPEA-T: same numbers as ``uq.type_a_evaluation``."""
        old = type_a_evaluation(FX_03_TYPEA_T_READINGS)
        new = bayesian_type_a(FX_03_TYPEA_T_READINGS)
        assert old.u_t is not None and new.u_bayes is not None
        self.assertLess(relative(new.u_bayes, old.u_t), 1e-12)
        self.assertLess(relative(new.u_gum, old.u_mean), 1e-12)
        self.assertLess(relative(new.posterior.location, old.mean), 1e-12)

    def test_fx_03_typea_t_interval_equals_gum_t_interval(self) -> None:
        """FX-03-TYPEA-T: the 95 % credible interval is ``mean +- t u``."""
        result = bayesian_type_a(FX_03_TYPEA_T_READINGS)
        low, high = credible_interval(result.posterior, 0.95)
        half = StudentT(4.0).quantile(0.975) * result.u_gum
        self.assertLess(relative(high - result.mean, half), 1e-12)
        self.assertLess(relative(result.mean - low, half), 1e-12)

    def test_fx_03_typea_t_variance_refused_for_three_or_fewer(self) -> None:
        """FX-03-TYPEA-T: no variance for n <= 3, a number for n = 4."""
        for n in (2, 3):
            result = bayesian_type_a(FX_03_TYPEA_T_READINGS[:n])
            self.assertIsNone(result.u_bayes)
            self.assertIsNone(result.ratio)
            with self.assertRaisesRegex(ValueError, "variance does not exist"):
                bayesian_standard_uncertainty(FX_03_TYPEA_T_READINGS[:n])
        value = bayesian_standard_uncertainty(FX_03_TYPEA_T_READINGS[:4])
        self.assertLess(
            relative(
                value,
                math.sqrt(3.0) * type_a_evaluation(FX_03_TYPEA_T_READINGS[:4]).u_mean,
            ),
            1e-12,
        )

    def test_reference_prior_is_the_improper_limit(self) -> None:
        """The reference prior has kappa 0, alpha -1/2, beta 0."""
        prior = reference_prior()
        self.assertEqual((prior.kappa, prior.alpha, prior.beta), (0.0, -0.5, 0.0))
        self.assertFalse(prior.proper)
        with self.assertRaisesRegex(ValueError, "improper"):
            mean_posterior(prior)
        post = normal_inverse_gamma_update(prior, FX_03_TYPEA_T_READINGS)
        n = len(FX_03_TYPEA_T_READINGS)
        xbar = math.fsum(FX_03_TYPEA_T_READINGS) / n
        ss = math.fsum((x - xbar) ** 2 for x in FX_03_TYPEA_T_READINGS)
        self.assertEqual(post.kappa, n)
        self.assertEqual(post.alpha, (n - 1) / 2)
        self.assertLess(relative(post.beta, ss / 2), 1e-12)
        self.assertLess(relative(post.mean, xbar), 1e-12)

    def test_marginal_density_from_joint_law_by_quadrature(self) -> None:
        """The t density equals the integral of the joint law over sigma.

        The joint density under ``p(mu, sigma) ~ 1/sigma`` is
        ``sigma^(-n-1) exp(-(S + n (mu - xbar)^2) / (2 sigma^2))``; its
        ratios between two values of ``mu`` must equal the t density ratio.
        """
        data = FX_03_TYPEA_T_READINGS
        n = len(data)
        xbar = math.fsum(data) / n
        ss = math.fsum((x - xbar) ** 2 for x in data)

        def marginal(mu: float) -> float:
            """Integrate the joint density over ``t = log sigma``.

            Args:
                mu: Mean.

            Returns:
                The unnormalized marginal density.

            References:
                [EQ-MEAS-GUM-020].

            """
            a = ss + n * (mu - xbar) ** 2
            return integrate(
                lambda t: (
                    math.exp(-n * t - 0.5 * a * math.exp(-2.0 * t))
                    if t > -20.0
                    else 0.0
                ),
                -30.0,
                10.0,
                rel_tol=1e-13,
            ).value

        law = bayesian_type_a(data).posterior.law()
        reference = marginal(xbar)
        for offset in (0.01, 0.03, -0.05):
            mu = xbar + offset
            self.assertLess(
                relative(marginal(mu) / reference, law.pdf(mu) / law.pdf(xbar)),
                1e-8,
            )


class InformativePriorTests(StoredValueMixin):
    """Conjugate normal-inverse-gamma update."""

    def test_update_equals_the_sum_of_squares_decomposition(self) -> None:
        """Posterior beta = beta + (sum (x - m')^2 + kappa (m' - m0)^2) / 2."""
        prior = normal_inverse_gamma_prior(10.0, 2.0, 0.05, 4.0)
        data = FX_03_TYPEA_T_READINGS
        post = normal_inverse_gamma_update(prior, data)
        n = len(data)
        self.assertEqual(post.kappa, 2.0 + n)
        self.assertEqual(post.alpha, 2.0 + n / 2)
        m = (2.0 * 10.0 + math.fsum(data)) / (2.0 + n)
        self.assertLess(relative(post.mean, m), 1e-12)
        expected = prior.beta + 0.5 * (
            math.fsum((x - m) ** 2 for x in data) + 2.0 * (m - 10.0) ** 2
        )
        self.assertLess(relative(post.beta, expected), 1e-12)

    def test_batch_update_equals_sequential_update(self) -> None:
        """Conjugacy: two batches in turn equal the pooled batch."""
        prior = normal_inverse_gamma_prior(0.0, 1.0, 1.0, 3.0)
        data = [0.3, -0.2, 0.9, 0.4, 0.1, 0.7, -0.5, 0.2, 0.6]
        batch = normal_inverse_gamma_update(prior, data)
        step = normal_inverse_gamma_update(
            normal_inverse_gamma_update(prior, data[:4]), data[4:]
        )
        for a, b in zip(
            (batch.mean, batch.kappa, batch.alpha, batch.beta),
            (step.mean, step.kappa, step.alpha, step.beta),
            strict=True,
        ):
            self.assertLess(abs(a - b), 1e-12 * max(1.0, abs(a)))

    def test_informative_posterior_marginal_by_quadrature(self) -> None:
        """The marginal t law equals the integral of prior times likelihood."""
        prior = normal_inverse_gamma_prior(10.0, 2.0, 0.05, 4.0)
        data = FX_03_TYPEA_T_READINGS
        n = len(data)

        def marginal(mu: float) -> float:
            """Integrate prior times likelihood over ``t = log sigma``.

            Args:
                mu: Mean.

            Returns:
                The unnormalized marginal posterior density of ``mu``.

            References:
                [EQ-MEAS-GUM-021].

            """
            ss = math.fsum((x - mu) ** 2 for x in data)

            def joint(t: float) -> float:
                """Return the joint density times the Jacobian ``sigma^2``.

                Args:
                    t: ``log sigma``.

                Returns:
                    Prior times likelihood in ``(mu, t)``.

                References:
                    [EQ-MEAS-GUM-021].

                """
                if t < -20.0:
                    return 0.0
                v = math.exp(2.0 * t)
                log_prior = (
                    -0.5 * math.log(v)
                    - prior.kappa * (mu - prior.mean) ** 2 / (2.0 * v)
                    - (prior.alpha + 1.0) * math.log(v)
                    - prior.beta / v
                )
                log_like = -0.5 * n * math.log(v) - ss / (2.0 * v)
                return math.exp(log_prior + log_like + 2.0 * t)

            return integrate(joint, -30.0, 10.0, rel_tol=1e-13).value

        post = mean_posterior(normal_inverse_gamma_update(prior, data))
        law = post.law()
        self.assertEqual(post.dof, 2.0 * (2.0 + n / 2))
        reference = marginal(post.location)
        for offset in (0.01, -0.02, 0.04):
            mu = post.location + offset
            self.assertLess(
                relative(
                    marginal(mu) / reference, law.pdf(mu) / law.pdf(post.location)
                ),
                1e-8,
            )

    def test_prior_makes_a_small_sample_have_a_variance(self) -> None:
        """Three readings: no variance under the reference prior, one here."""
        data = FX_03_TYPEA_T_READINGS[:3]
        self.assertIsNone(bayesian_type_a(data).u_bayes)
        prior = normal_inverse_gamma_prior(10.0, 1.0, 0.04, 4.0)
        result = bayesian_type_a(data, prior)
        self.assertEqual(result.evaluation, "normal-inverse-gamma conjugate prior")
        post = normal_inverse_gamma_update(prior, data)
        scale = math.sqrt(post.beta / (post.alpha * post.kappa))
        dof = 2.0 * post.alpha
        assert result.u_bayes is not None
        self.assertLess(
            relative(result.u_bayes, scale * math.sqrt(dof / (dof - 2.0))), 1e-12
        )

    def test_simulation_of_the_posterior_within_mcse(self) -> None:
        """A seeded draw of (sigma^2, mu) agrees with the t law (4 MCSE)."""
        data = [10.03, 9.98, 10.05, 10.01, 9.96, 10.02, 9.99, 10.04, 10.00, 9.97]
        prior = normal_inverse_gamma_prior(10.0, 2.0, 0.05, 6.0)
        post = normal_inverse_gamma_update(prior, data)
        marginal = mean_posterior(post)
        assert marginal.standard_deviation is not None
        rng = random.Random(20261202)
        draws = 60000
        values = []
        for _ in range(draws):
            variance = 1.0 / rng.gammavariate(post.alpha, 1.0 / post.beta)
            values.append(rng.gauss(post.mean, math.sqrt(variance / post.kappa)))
        mean = math.fsum(values) / draws
        centred = [v - mean for v in values]
        var = math.fsum(c * c for c in centred) / (draws - 1)
        fourth = math.fsum(c**4 for c in centred) / draws
        mcse_mean = math.sqrt(var / draws)
        mcse_var = math.sqrt((fourth - var**2) / draws)
        self.assertLess(abs(mean - marginal.location), 4.0 * mcse_mean)
        self.assertLess(abs(var - marginal.standard_deviation**2), 4.0 * mcse_var)
        low, high = credible_interval(marginal, 0.9)
        inside = sum(low <= v <= high for v in values) / draws
        self.assertLess(abs(inside - 0.9), 4.0 * math.sqrt(0.09 / draws))

    def test_invalid_priors_are_refused(self) -> None:
        """Out-of-range parameters raise ValueError."""
        with self.assertRaises(ValueError):
            NormalInverseGamma(0.0, -1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            NormalInverseGamma(0.0, 1.0, -0.6, 1.0)
        with self.assertRaises(ValueError):
            NormalInverseGamma(0.0, 1.0, 1.0, -1.0)
        with self.assertRaises(ValueError):
            normal_inverse_gamma_prior(0.0, 0.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            normal_inverse_gamma_update(reference_prior(), [1.0])
        with self.assertRaises(ValueError):
            credible_interval(bayesian_type_a([1.0, 2.0, 3.0, 5.0]).posterior, 1.0)


class ComparisonTableTests(StoredValueMixin):
    """GUM versus Bayesian standard uncertainty for small n."""

    def test_fx_03_typea_t_table_ratios(self) -> None:
        """FX-03-TYPEA-T: ratio sqrt((n-1)/(n-3)) for n > 3, none below."""
        rows = {row.n: row for row in type_a_comparison_table(s=0.03646916506)}
        self.assertStored(rows[5].u_gum, "0.01630950643")
        assert rows[5].u_bayes is not None and rows[5].ratio is not None
        self.assertStored(rows[5].u_bayes, "0.02306512519")
        self.assertStored(rows[5].ratio, "1.414213562")
        for n, row in rows.items():
            if n <= 3:
                self.assertIsNone(row.u_bayes)
                self.assertIsNone(row.coverage_factor)
            else:
                assert row.ratio is not None and row.u_bayes is not None
                self.assertLess(
                    relative(row.ratio, math.sqrt((n - 1) / (n - 3))), 1e-12
                )
                self.assertLess(relative(row.u_bayes, row.ratio * row.u_gum), 1e-12)
        ratios = [rows[n].ratio for n in (4, 5, 6, 8, 10, 15, 20, 30)]
        self.assertEqual(ratios, sorted(ratios, reverse=True))

    def test_fx_03_typea_t_table_half_widths_closed_forms(self) -> None:
        """Half-widths equal t u: Cauchy tangent (n=2), nu=2 closed form (n=3)."""
        rows = {row.n: row for row in type_a_comparison_table((2, 3), s=1.0)}
        t1 = math.tan(math.pi * (0.975 - 0.5))
        self.assertLess(relative(rows[2].half_width, t1 / math.sqrt(2.0)), 1e-12)
        p = 0.975
        t2 = (2.0 * p - 1.0) / math.sqrt(2.0 * p * (1.0 - p))
        self.assertLess(relative(rows[3].half_width, t2 / math.sqrt(3.0)), 1e-12)

    def test_fx_03_typea_t_coverage_factor_matches_interval(self) -> None:
        """coverage_factor times u_bayes is the half-width; it scales with s."""
        small = {r.n: r for r in type_a_comparison_table((5, 10), s=1.0)}
        large = {r.n: r for r in type_a_comparison_table((5, 10), s=4.0)}
        for n in (5, 10):
            row = small[n]
            assert row.coverage_factor is not None and row.u_bayes is not None
            self.assertLess(
                relative(row.coverage_factor * row.u_bayes, row.half_width), 1e-12
            )
            self.assertLess(relative(large[n].half_width, 4.0 * row.half_width), 1e-12)
            self.assertEqual(large[n].coverage_factor, row.coverage_factor)

    def test_table_validation(self) -> None:
        """Bad sample sizes, s and probability are refused."""
        for bad in ((1,), (True,), (2.5,)):
            with self.assertRaises(ValueError):
                type_a_comparison_table(bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            type_a_comparison_table((5,), s=0.0)
        with self.assertRaises(ValueError):
            type_a_comparison_table((5,), probability=1.0)


if __name__ == "__main__":
    unittest.main()
