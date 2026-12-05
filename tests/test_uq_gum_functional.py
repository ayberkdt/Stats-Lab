"""Tests for functional measurands and Bayesian propagation of an output.

Expected numbers come from fixtures of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with the
fixture ID in the test name; analytic values are compared at relative 1e-12
with the formula recomputed here and stored values within half a unit of
their last digit. Monte Carlo runs are independent checks within a few
Monte Carlo standard errors with a fixed seed, never expected values. Cases
the roadmap describes without a stored fixture (exact affine models, rank-one
support) say so in their docstring.

References:
    [REF-JCGM-102-2011], [REF-JCGM-101-2008].

"""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from statistics import NormalDist

from uncertis.stats.distributions import StudentT
from uncertis.uq import (
    NormalInverseGamma,
    band_coverage,
    bayesian_type_a,
    common_variance_inputs,
    compare_functional,
    gaussian_band,
    joint_box_halfwidth,
    linear_output_independent,
    linear_output_posterior,
    mean_posterior,
    normal_inverse_gamma_update,
    propagate_functional_gum,
    propagate_functional_mc,
    reference_prior,
    sample_common_variance_output,
    sample_independent_output,
    simultaneous_band,
    summarize_draws,
)
from uncertis.uq.gum.monte_carlo import draw_multivariate_normal

READINGS = [10.03, 9.98, 10.05, 10.01, 9.96]  # FX-03-TYPEA-T


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place, scaled for an exponent if present.

    References:
        [REF-JCGM-101-2008]. No mathematical equation is evaluated.

    """
    mantissa, _, exponent = text.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


class Checks(unittest.TestCase):
    """Shared assertions."""

    def assertStored(self, value: float, text: str) -> None:
        """Assert a value equals a stored decimal within half a last unit."""
        self.assertLessEqual(abs(value - float(text)), half_unit(text))

    def assertRel(self, value: float, expected: float, tol: float = 1e-12) -> None:
        """Assert relative agreement with a recomputed analytic value."""
        self.assertLessEqual(abs(value - expected), tol * max(1.0, abs(expected)))


def line(x: object, t: float) -> object:
    """Return the straight-line curve ``x0 + x1 t``.

    References:
        [EQ-MEAS-GUM-023]. No mathematical equation is evaluated.

    """
    return x[0] + x[1] * t  # type: ignore[index]


class AffineCurve(Checks):
    """Exact affine curve: first-order propagation is exact."""

    S = ((1.0, 0.5), (0.5, 2.0))
    GRID = (0.0, 0.5, 1.0, 1.5, 2.0)

    def exact(self, tj: float, tk: float) -> float:
        """Return ``[1 tj] S [1 tk]^T``."""
        s = self.S
        return s[0][0] + (tj + tk) * s[0][1] + tj * tk * s[1][1]

    def test_affine_covariance_is_exact(self) -> None:
        """Roadmap 03 F (exact affine models): C = J S J^T at relative 1e-12."""
        r = propagate_functional_gum(line, (1.0, 2.0), self.S, self.GRID)
        for j, tj in enumerate(self.GRID):
            self.assertRel(r.estimate[j], 1.0 + 2.0 * tj)
            for k, tk in enumerate(self.GRID):
                self.assertRel(r.covariance[j][k], self.exact(tj, tk))
        self.assertRel(r.standard_uncertainties[2], math.sqrt(self.exact(1.0, 1.0)))
        self.assertEqual(r.method, "gum_first_order")
        corr = r.correlation()
        self.assertEqual(corr[3][3], 1.0)
        self.assertRel(
            corr[1][4],
            self.exact(0.5, 2.0)
            / math.sqrt(self.exact(0.5, 0.5) * self.exact(2.0, 2.0)),
        )

    def test_symmetric_derivatives_agree_for_an_affine_curve(self) -> None:
        """Central steps are exact for an affine curve (rounding only)."""
        a = propagate_functional_gum(line, (1.0, 2.0), self.S, self.GRID)
        b = propagate_functional_gum(
            line, (1.0, 2.0), self.S, self.GRID, derivatives="symmetric"
        )
        for j in range(len(self.GRID)):
            for k in range(len(self.GRID)):
                self.assertRel(b.covariance[j][k], a.covariance[j][k], 1e-9)

    def test_monte_carlo_covariance_within_standard_errors(self) -> None:
        """Seeded Monte Carlo covariance within 4.5 standard errors of C."""
        n = 20000
        gum = propagate_functional_gum(line, (1.0, 2.0), self.S, self.GRID)
        mc = propagate_functional_mc(line, (1.0, 2.0), self.S, self.GRID, n, 20261202)
        self.assertEqual(mc.size, n)
        assert mc.mean_mcse is not None and mc.u_mcse is not None
        for j in range(len(self.GRID)):
            self.assertLessEqual(
                abs(mc.estimate[j] - gum.estimate[j]), 4.5 * mc.mean_mcse[j]
            )
            self.assertLessEqual(
                abs(mc.standard_uncertainties[j] - gum.standard_uncertainties[j]),
                4.5 * mc.u_mcse[j],
            )
            for k in range(j, len(self.GRID)):
                se = math.sqrt(
                    (
                        gum.covariance[j][j] * gum.covariance[k][k]
                        + gum.covariance[j][k] ** 2
                    )
                    / n
                )
                self.assertLessEqual(
                    abs(mc.covariance[j][k] - gum.covariance[j][k]), 4.5 * se
                )
        cmp = compare_functional(gum, mc)
        self.assertLessEqual(cmp.max_covariance_difference_in_se, 4.5)
        self.assertLessEqual(cmp.max_estimate_difference_in_mcse, 4.5)

    def test_singular_input_covariance_is_accepted(self) -> None:
        """A rank-one input covariance gives a rank-one curve covariance."""
        s = ((1.0, 0.0), (0.0, 0.0))
        r = propagate_functional_gum(line, (1.0, 2.0), s, self.GRID)
        for j in range(len(self.GRID)):
            self.assertRel(r.standard_uncertainties[j], 1.0)
        mc = propagate_functional_mc(line, (1.0, 2.0), s, self.GRID, 200, 5)
        self.assertLessEqual(abs(mc.covariance[0][4] - 1.0), 0.3)

    def test_non_finite_curve_value_raises(self) -> None:
        """No Monte Carlo draw is silently dropped."""
        with self.assertRaisesRegex(ValueError, "non-finite"):
            propagate_functional_mc(
                lambda x, t: float("nan"), (0.0, 0.0), self.S, (0.0,), 50, 1
            )

    def test_input_validation(self) -> None:
        """Empty grids and tiny samples are refused."""
        with self.assertRaises(ValueError):
            propagate_functional_gum(line, (1.0, 2.0), self.S, ())
        with self.assertRaises(ValueError):
            propagate_functional_mc(line, (1.0, 2.0), self.S, self.GRID, 1, 1)


class SharedReferenceCurve(Checks):
    """FX-02-SHARED-REF as a two-point curve."""

    def test_fx_02_shared_ref_curve_covariance(self) -> None:
        """FX-02-SHARED-REF: cov [[5, 4], [4, 5]], difference 2, mean 4.5."""

        def curve(x: object, t: float) -> object:
            """Return ``b + e_t`` for inputs ``(b, e1, e2)``."""
            return x[0] + x[int(t)]  # type: ignore[index]

        cov = ((4.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        r = propagate_functional_gum(curve, (0.0, 0.0, 0.0), cov, (1.0, 2.0))
        self.assertEqual(r.covariance, ((5.0, 4.0), (4.0, 5.0)))
        c = r.covariance
        self.assertRel(c[0][0] + c[1][1] - 2 * c[0][1], 2.0)
        self.assertRel(0.25 * (c[0][0] + c[1][1] + 2 * c[0][1]), 4.5)
        self.assertRel(r.correlation()[0][1], 0.8)


class SimultaneousBands(Checks):
    """Sup-t bands and joint coverage."""

    def identity_curve(self, size: int) -> object:
        """Return the propagation of ``y_j = x_j`` with unit covariance."""
        cov = tuple(
            tuple(1.0 if i == j else 0.0 for j in range(size)) for i in range(size)
        )
        return propagate_functional_gum(
            lambda x, t: x[int(t)],
            (0.0,) * size,
            cov,
            tuple(float(j) for j in range(size)),
        )

    def test_fx_03_joint_box_factor(self) -> None:
        """FX-03-JOINT: joint 95 % box half-width 2.236476645 for two points."""
        r = self.identity_curve(2)
        band = gaussian_band(r, 0.95, 40000, 31)  # type: ignore[arg-type]
        exact = NormalDist().inv_cdf(0.5 * (1.0 + math.sqrt(0.95)))
        self.assertRel(joint_box_halfwidth(0.95, 2), exact)
        self.assertLessEqual(abs(exact - 2.236476645), half_unit("2.236476645"))
        self.assertLessEqual(band.factor_mcse, 0.03)
        self.assertLessEqual(
            abs(band.simultaneous_factor - exact), 4.0 * band.factor_mcse
        )
        self.assertGreater(band.simultaneous_factor, band.pointwise_factor)
        self.assertStored(band.pointwise_factor, "1.959964")

    def test_fx_03_joint_pointwise_band_covers_jointly_0_9025(self) -> None:
        """FX-03-JOINT: two marginal 95 % intervals cover jointly 0.9025."""
        r = self.identity_curve(2)
        band = gaussian_band(r, 0.95, 20000, 41)  # type: ignore[arg-type]
        fresh = draw_multivariate_normal(
            (0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)), 40000, 99
        )
        pointwise_only = replace(
            band, lower=band.pointwise_lower, upper=band.pointwise_upper
        )
        cov_p = band_coverage(pointwise_only, fresh)
        self.assertLessEqual(
            abs(cov_p.simultaneous - 0.9025), 4.0 * cov_p.simultaneous_mcse
        )
        cov_s = band_coverage(band, fresh)
        self.assertLessEqual(
            abs(cov_s.simultaneous - 0.95), 4.0 * cov_s.simultaneous_mcse
        )
        for value in cov_s.pointwise:
            self.assertGreaterEqual(value, 0.95)

    def test_rank_one_support_has_no_simultaneous_penalty(self) -> None:
        """Roadmap 03 F (rank-one support): y_t = t x0 gives the pointwise factor.

        The zero-scale point t = 0 is reported as excluded.
        """
        r = propagate_functional_gum(
            lambda x, t: t * x[0], (1.0,), ((1.0,),), (0.0, 1.0, 2.0, 3.0)
        )
        band = gaussian_band(r, 0.95, 40000, 17)
        z = NormalDist().inv_cdf(0.975)
        self.assertEqual(band.excluded, (0,))
        self.assertEqual(band.lower[0], band.upper[0])
        self.assertLessEqual(abs(band.simultaneous_factor - z), 4.0 * band.factor_mcse)

    def test_correlated_curve_factor_between_pointwise_and_bonferroni(self) -> None:
        """A correlated affine curve: z < sup-t factor <= Bonferroni bound."""
        r = propagate_functional_gum(line, (1.0, 2.0), AffineCurve.S, AffineCurve.GRID)
        band = gaussian_band(r, 0.95, 30000, 23)
        bonferroni = NormalDist().inv_cdf(1.0 - 0.05 / (2.0 * len(AffineCurve.GRID)))
        self.assertGreater(band.simultaneous_factor, band.pointwise_factor)
        self.assertLessEqual(band.simultaneous_factor, bonferroni)

    def test_band_from_monte_carlo_curves_covers_independent_curves(self) -> None:
        """A band built from Monte Carlo draws covers fresh draws near 95 %."""
        mc = propagate_functional_mc(
            line, (1.0, 2.0), AffineCurve.S, AffineCurve.GRID, 20000, 61
        )
        assert mc.draws is not None
        band = simultaneous_band(mc.draws, 0.95)
        fresh = draw_multivariate_normal((1.0, 2.0), AffineCurve.S, 20000, 62)
        curves = [tuple(p[0] + p[1] * t for t in AffineCurve.GRID) for p in fresh]
        cov = band_coverage(band, curves)
        self.assertLessEqual(
            abs(cov.simultaneous - 0.95), 4.0 * cov.simultaneous_mcse + 3.0 * 0.004
        )

    def test_band_input_validation(self) -> None:
        """Ragged, tiny and all-zero inputs are refused."""
        with self.assertRaises(ValueError):
            simultaneous_band([(1.0, 2.0)], 0.95)
        with self.assertRaises(ValueError):
            simultaneous_band([(1.0, 2.0), (1.0,)], 0.95)
        with self.assertRaises(ValueError):
            simultaneous_band([(1.0, 1.0), (1.0, 1.0), (1.0, 1.0)], 0.95)


class NonlinearCurve(Checks):
    """A nonlinear curve: first order against Monte Carlo."""

    def test_decay_curve_first_order_close_to_monte_carlo(self) -> None:
        """Decay a exp(-k t) with 2 % input uncertainty: u within Monte Carlo error.

        Autodiff and symmetric derivatives agree to the central-difference
        error; second-order terms are of relative size (u/x)^2 = 4e-4, below
        one Monte Carlo standard error of u at 20000 draws (0.5 %).
        """
        from uncertis.numerics import admath

        def decay(x: object, t: float) -> object:
            """Return ``a exp(-k t)``."""
            return x[0] * admath.exp(-x[1] * t)  # type: ignore[index]

        cov = ((0.02**2, 0.0), (0.0, 0.02**2))
        grid = (0.0, 0.5, 1.0, 2.0)
        auto = propagate_functional_gum(decay, (1.0, 1.0), cov, grid)
        sym = propagate_functional_gum(
            decay, (1.0, 1.0), cov, grid, derivatives="symmetric"
        )
        for j in range(len(grid)):
            self.assertLessEqual(
                abs(auto.standard_uncertainties[j] - sym.standard_uncertainties[j]),
                1e-3 * auto.standard_uncertainties[j],
            )
        mc = propagate_functional_mc(
            lambda x, t: x[0] * math.exp(-x[1] * t), (1.0, 1.0), cov, grid, 20000, 77
        )
        cmp = compare_functional(auto, mc)
        self.assertLessEqual(cmp.max_u_difference_in_mcse, 4.5)
        self.assertLessEqual(cmp.max_relative_u_difference, 0.03)

    def test_compare_refuses_mismatched_results(self) -> None:
        """Two first-order results cannot be compared."""
        a = propagate_functional_gum(line, (1.0, 2.0), AffineCurve.S, (0.0, 1.0))
        with self.assertRaises(ValueError):
            compare_functional(a, a)


class BayesianLinearOutput(Checks):
    """Predictive law of Y = c'X for normal-inverse-gamma inputs."""

    def posterior(self) -> NormalInverseGamma:
        """Return the reference-prior posterior of the FX-03-TYPEA-T readings."""
        return normal_inverse_gamma_update(reference_prior(), READINGS)

    def test_fx_03_typea_t_single_input_is_the_mean_posterior(self) -> None:
        """FX-03-TYPEA-T: c = 1 reproduces the t law, u 0.01631 and 0.02307."""
        nig = self.posterior()
        one = common_variance_inputs([nig])
        law = linear_output_posterior([1.0], one)
        ref = mean_posterior(nig)
        self.assertRel(law.location, ref.location)
        self.assertRel(law.scale, ref.scale)
        self.assertEqual(law.dof, ref.dof)
        assert law.standard_deviation is not None
        self.assertStored(law.scale, "0.01630950643")
        self.assertStored(law.standard_deviation, "0.02306512519")
        self.assertStored(law.location, "10.006")

    def test_scaling_the_output_scales_the_law(self) -> None:
        """Y = -2 X has location -2 m and scale 2 s with the same dof."""
        nig = self.posterior()
        base = linear_output_posterior([1.0], common_variance_inputs([nig]))
        scaled = linear_output_posterior([-2.0], common_variance_inputs([nig]))
        self.assertRel(scaled.location, -2.0 * base.location)
        self.assertRel(scaled.scale, 2.0 * base.scale)
        self.assertEqual(scaled.dof, base.dof)

    def test_common_variance_closed_form_against_seeded_monte_carlo(self) -> None:
        """Y = X1 - X2 with a shared variance: t_10 law within Monte Carlo error.

        Closed form: scale^2 = beta (1 / k1 + 1 / k2) / alpha, dof 2 alpha =
        10 so the variance exists. The sampler draws s^2 first, then X given
        s^2, a route that shares no code with the closed form.
        """
        a = NormalInverseGamma(5.0, 4.0, 5.0, 2.5)
        b = NormalInverseGamma(3.0, 9.0, 5.0, 2.5)
        joint = common_variance_inputs([a, b])
        law = linear_output_posterior([1.0, -1.0], joint)
        self.assertRel(law.location, 2.0)
        self.assertRel(law.scale, math.sqrt(2.5 / 5.0 * (1.0 / 4.0 + 1.0 / 9.0)))
        self.assertEqual(law.dof, 10.0)
        n = 40000
        draws = sample_common_variance_output([1.0, -1.0], joint, n, 20261203)
        summary = summarize_draws(draws, (0.025, 0.5, 0.975))
        t = StudentT(10.0, law.location, law.scale)
        self.assertLessEqual(abs(summary.mean - law.location), 4.5 * summary.mean_mcse)
        for p, q, se in zip(
            summary.probabilities, summary.quantiles, summary.quantile_mcse, strict=True
        ):
            self.assertLessEqual(abs(q - t.quantile(p)), 4.5 * se)
        assert law.standard_deviation is not None
        # Variance of a t_10 law: kurtosis 3 + 6 / (10 - 4) = 4.
        sd_se = law.standard_deviation * math.sqrt((4.0 - 1.0) / (4.0 * n))
        self.assertLessEqual(
            abs(summary.standard_deviation - law.standard_deviation), 4.5 * sd_se
        )

    def test_common_variance_requires_equal_shapes(self) -> None:
        """Inputs with different alpha or beta do not share a variance."""
        with self.assertRaisesRegex(ValueError, "share one variance"):
            common_variance_inputs(
                [
                    NormalInverseGamma(0.0, 1.0, 2.0, 1.0),
                    NormalInverseGamma(0.0, 1.0, 3.0, 1.0),
                ]
            )
        with self.assertRaisesRegex(ValueError, "proper"):
            common_variance_inputs([reference_prior()])

    def test_independent_inputs_moments_and_monte_carlo(self) -> None:
        """Independent t inputs: variance sum c^2 sd^2, not a t law.

        Two posteriors with 6 and 9 degrees of freedom; the variance of the
        combination is the sum of the scaled input variances. The seeded
        Monte Carlo agrees within 4.5 standard errors (fourth moments exist).
        """
        pa = mean_posterior(
            normal_inverse_gamma_update(reference_prior(), READINGS + [10.02, 9.99])
        )
        pb = mean_posterior(
            normal_inverse_gamma_update(
                reference_prior(), [3.1, 3.3, 2.9, 3.2, 3.0, 3.4, 3.1, 3.2, 2.8, 3.3]
            )
        )
        self.assertEqual((pa.dof, pb.dof), (6.0, 9.0))
        c = (2.0, -1.5)
        comb = linear_output_independent(c, [pa, pb])
        assert pa.standard_deviation is not None and pb.standard_deviation is not None
        expected = (c[0] * pa.standard_deviation) ** 2 + (
            c[1] * pb.standard_deviation
        ) ** 2
        assert comb.variance is not None and comb.mean is not None
        self.assertRel(comb.variance, expected)
        self.assertRel(comb.mean, c[0] * pa.location + c[1] * pb.location)
        n = 40000
        draws = sample_independent_output(c, [pa, pb], n, 20261204)
        s = summarize_draws(draws)
        self.assertLessEqual(abs(s.mean - comb.mean), 4.5 * s.mean_mcse)
        # Kurtosis of the sum is at most the largest component's, 3 + 6/(6 - 4) = 6.
        sd_se = comb.variance**0.5 * math.sqrt((6.0 - 1.0) / (4.0 * n))
        self.assertLessEqual(
            abs(s.standard_deviation - comb.variance**0.5), 4.5 * sd_se
        )

    def test_variance_refused_when_it_does_not_exist(self) -> None:
        """Three readings give 2 dof: no variance; a zero coefficient is skipped."""
        few = mean_posterior(
            normal_inverse_gamma_update(reference_prior(), READINGS[:3])
        )
        many = mean_posterior(normal_inverse_gamma_update(reference_prior(), READINGS))
        self.assertEqual(few.dof, 2.0)
        both = linear_output_independent([1.0, 1.0], [few, many])
        self.assertIsNone(both.variance)
        self.assertIsNone(both.standard_deviation)
        self.assertIsNotNone(both.mean)
        skipped = linear_output_independent([0.0, 1.0], [few, many])
        assert skipped.variance is not None
        assert many.standard_deviation is not None
        self.assertRel(skipped.variance, many.standard_deviation**2)
        one_dof = mean_posterior(
            normal_inverse_gamma_update(reference_prior(), READINGS[:2])
        )
        self.assertIsNone(linear_output_independent([1.0], [one_dof]).mean)

    def test_single_active_input_quantiles_equal_the_t_law(self) -> None:
        """Coefficients (2, 0): the draws follow the scaled t law of the first input."""
        pa = mean_posterior(normal_inverse_gamma_update(reference_prior(), READINGS))
        pb = mean_posterior(normal_inverse_gamma_update(reference_prior(), READINGS))
        draws = sample_independent_output((2.0, 0.0), [pa, pb], 40000, 20261205)
        s = summarize_draws(draws, (0.025, 0.5, 0.975))
        law = StudentT(pa.dof, 2.0 * pa.location, 2.0 * pa.scale)
        for p, q, se in zip(s.probabilities, s.quantiles, s.quantile_mcse, strict=True):
            self.assertLessEqual(abs(q - law.quantile(p)), 4.5 * se)

    def test_bayesian_type_a_agrees_with_output_law(self) -> None:
        """The scale of the output law equals the GUM Type A uncertainty."""
        result = bayesian_type_a(READINGS)
        law = linear_output_posterior([1.0], common_variance_inputs([self.posterior()]))
        self.assertRel(law.scale, result.u_gum)


if __name__ == "__main__":
    unittest.main()
