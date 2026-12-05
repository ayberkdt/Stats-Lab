"""Tests for the sparse grid of inputs joined by a Gaussian copula.

The roadmap stores no fixture for this propagation, so no identifier starts
with ``FX-``. The oracles are:

* the independent rules of :func:`uncertis.uq.propagate_sparse_grid`,
  :func:`uncertis.uq.propagate_beta_lognormal_sparse_grid` and
  :func:`uncertis.uq.propagate_correlated_sparse_grid` (the same rule, to
  rounding, for normal and lognormal marginals; a different rule for the
  others, whose difference is measured by level);
* closed forms: the Gaussian moments ``(p - 1)!! v^(p / 2)`` of a linear form
  of normal scores, the law of propagation ``c' S c`` of a linear model of
  normal inputs, the closed marginal moments of the gamma, beta, uniform,
  Student t, lognormal and normal laws, and the orthant probability of a
  bivariate normal law behind ``rho_S = (6 / pi) asin(r / 2)``;
* the round trip ``F(F^-1(Phi(z))) = Phi(z)`` against the distribution
  classes, and a seeded sampler written here with ``random.Random`` and
  ``statistics.NormalDist`` (it shares no code with the module);
* a tensor Gauss-Hermite rule of order 16 for two inputs, built from the
  distribution classes only;
* seeded Monte Carlo, compared within four standard errors and never used as
  an expected value.

References:
    [EQ-MEAS-GUM-140], [EQ-MEAS-GUM-141], [EQ-MEAS-GUM-142].

"""

from __future__ import annotations

import math
import random
import statistics
import unittest
from collections.abc import Callable, Sequence

from uncertis.stats.distributions import Beta, Gamma, Normal, StudentT
from uncertis.uq import (
    BetaPosterior,
    GammaPosterior,
    LognormalPosterior,
    NormalPosterior,
    StudentTPosterior,
    UniformPosterior,
    copula_correlation_from_spearman,
    copula_input_value,
    copula_sparse_grid_rule,
    copula_spearman_rho,
    correlation_cholesky_factor,
    gauss_hermite_rule,
    gaussian_joint_posterior,
    propagate_beta_lognormal_sparse_grid,
    propagate_copula_sparse_grid,
    propagate_correlated_sparse_grid,
    propagate_sparse_grid,
)
from uncertis.uq.modeling import spearman_to_latent_correlation

R3 = [[1.0, 0.5, -0.3], [0.5, 1.0, 0.2], [-0.3, 0.2, 1.0]]
R5 = [
    [1.0, 0.6, 0.3, -0.2, 0.1],
    [0.6, 1.0, 0.4, 0.0, -0.3],
    [0.3, 0.4, 1.0, 0.5, 0.2],
    [-0.2, 0.0, 0.5, 1.0, 0.4],
    [0.1, -0.3, 0.2, 0.4, 1.0],
]
MIXED = [
    GammaPosterior(3.0, 0.5),
    LognormalPosterior(0.2, 0.3),
    BetaPosterior(2.0, 5.0, 0.0, 4.0),
    StudentTPosterior(1.0, 0.5, 8.0),
    UniformPosterior(1.0, 3.0),
]


def double_factorial(n: int) -> int:
    """Return ``n!!`` for odd ``n >= -1``.

    Args:
        n: An odd integer, at least -1.

    Returns:
        The product ``n (n - 2) ... 1``, one for ``n = -1``.

    References:
        [EQ-MEAS-GUM-141]. No mathematical equation is evaluated.

    """
    out = 1
    while n > 1:
        out *= n
        n -= 2
    return out


def cholesky(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the lower Cholesky factor by the textbook recursion.

    Args:
        matrix: A symmetric positive definite matrix.

    Returns:
        The lower factor, computed without the module under test.

    References:
        [EQ-MEAS-GUM-140]. No mathematical equation is evaluated.

    """
    n = len(matrix)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                low[i][i] = math.sqrt(matrix[i][i] - s)
            else:
                low[i][j] = (matrix[i][j] - s) / low[j][j]
    return low


def marginal_quantile(post: object, p: float) -> float:
    """Return the marginal inverse CDF at ``p`` by the distribution classes.

    Args:
        post: A marginal posterior.
        p: A probability in ``(0, 1)``.

    Returns:
        ``F^-1(p)`` through ``quantile`` only, without the tail switch of the
        module under test.

    References:
        [EQ-DIST-INV-001]. No mathematical equation is evaluated.

    """
    if isinstance(post, NormalPosterior):
        return post.mean + post.sd * statistics.NormalDist().inv_cdf(p)
    if isinstance(post, LognormalPosterior):
        return math.exp(
            post.log_mean + post.log_sd * statistics.NormalDist().inv_cdf(p)
        )
    if isinstance(post, UniformPosterior):
        return post.lower + (post.upper - post.lower) * p
    if isinstance(post, GammaPosterior):
        return Gamma(post.shape, 1.0 / post.scale).quantile(p)
    if isinstance(post, BetaPosterior):
        return post.lower + (post.upper - post.lower) * Beta(
            post.alpha, post.beta
        ).quantile(p)
    assert isinstance(post, StudentTPosterior)
    return post.location + post.scale * StudentT(post.dof).quantile(p)


def sample_copula(
    posts: Sequence[object],
    correlation: Sequence[Sequence[float]],
    size: int,
    seed: int,
) -> list[list[float]]:
    """Draw inputs with the given marginals and Gaussian copula.

    Args:
        posts: The marginal posteriors.
        correlation: The correlation matrix.
        size: Number of draws.
        seed: Seed of ``random.Random``.

    Returns:
        ``size`` rows of ``len(posts)`` input values.

    References:
        [EQ-MEAS-GUM-140]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    low = cholesky(correlation)
    d = len(posts)
    phi = statistics.NormalDist().cdf
    rows = []
    for _ in range(size):
        w = [rng.gauss(0.0, 1.0) for _ in range(d)]
        z = [sum(low[i][j] * w[j] for j in range(i + 1)) for i in range(d)]
        rows.append([marginal_quantile(posts[i], phi(z[i])) for i in range(d)])
    return rows


def mean_and_variance_with_errors(
    values: Sequence[float],
) -> tuple[float, float, float, float]:
    """Return a sample mean, variance and their Monte Carlo standard errors.

    Args:
        values: The sample.

    Returns:
        ``(mean, variance, mcse of the mean, mcse of the variance)`` with
        ``sqrt(s2 / n)`` and ``sqrt((m4 - s2^2) / n)``, ``m4`` the fourth
        central moment.

    References:
        [EQ-MEAS-GUM-141]. No mathematical equation is evaluated.

    """
    n = len(values)
    mean = math.fsum(values) / n
    s2 = math.fsum((v - mean) ** 2 for v in values) / n
    m4 = math.fsum((v - mean) ** 4 for v in values) / n
    return mean, s2, math.sqrt(s2 / n), math.sqrt((m4 - s2 * s2) / n)


def ranks(values: Sequence[float]) -> list[float]:
    """Return the ranks of a sample without ties.

    Args:
        values: Distinct values.

    Returns:
        The ranks ``1, ..., n``.

    References:
        [EQ-MEAS-GUM-142]. No mathematical equation is evaluated.

    """
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.0] * len(values)
    for rank, index in enumerate(order, start=1):
        out[index] = float(rank)
    return out


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the Pearson correlation of two samples.

    Args:
        a: First sample.
        b: Second sample.

    Returns:
        The sample correlation.

    References:
        [EQ-MEAS-GUM-142]. No mathematical equation is evaluated.

    """
    n = len(a)
    ma = math.fsum(a) / n
    mb = math.fsum(b) / n
    sab = math.fsum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    saa = math.fsum((x - ma) ** 2 for x in a)
    sbb = math.fsum((y - mb) ** 2 for y in b)
    return sab / math.sqrt(saa * sbb)


class RoundTripTests(unittest.TestCase):
    """The map ``z -> F^-1(Phi(z))`` reproduces the marginal laws."""

    def test_round_trip_cdf_equals_phi(self) -> None:
        """The cdf (``z <= 0``) or survival function (``z > 0``) gives ``Phi(-|z|)``."""
        normal = Normal(0.0, 1.0)
        cases = [
            (GammaPosterior(2.0, 1.5), Gamma(2.0, 1.0 / 1.5), lambda x: x),
            (
                BetaPosterior(2.0, 5.0, -1.0, 3.0),
                Beta(2.0, 5.0),
                lambda x: (x + 1.0) / 4.0,
            ),
            (
                StudentTPosterior(1.0, 0.5, 8.0),
                StudentT(8.0),
                lambda x: (x - 1.0) / 0.5,
            ),
            (
                UniformPosterior(1.0, 3.0),
                None,
                lambda x: (x - 1.0) / 2.0,
            ),
        ]
        worst = 0.0
        for post, law, standardise in cases:
            for k in range(-70, 71):
                z = k / 10.0
                x = copula_input_value(post, z)
                u = standardise(x)
                tail = normal.cdf(-abs(z))
                if law is None:
                    # the uniform law has cdf u and survival 1 - u
                    value = u if z <= 0.0 else 1.0 - u
                else:
                    value = law.cdf(u) if z <= 0.0 else law.sf(u)
                scale = 1.0 if law is None else tail
                worst = max(worst, abs(value - tail) / scale)
        self.assertLess(worst, 1e-9)

    def test_normal_and_lognormal_are_written_directly(self) -> None:
        """A normal input is ``m + s z`` and a lognormal one ``exp(m + s z)``."""
        for z in (-3.5, -1.0, 0.0, 0.7, 6.0):
            self.assertEqual(
                copula_input_value(NormalPosterior(2.0, 0.5), z), 2.0 + 0.5 * z
            )
            self.assertEqual(
                copula_input_value(LognormalPosterior(0.1, 0.4), z),
                math.exp(0.1 + 0.4 * z),
            )

    def test_median_at_zero(self) -> None:
        """The score zero maps to the median of every marginal."""
        self.assertEqual(copula_input_value(UniformPosterior(1.0, 3.0), 0.0), 2.0)
        self.assertAlmostEqual(
            copula_input_value(StudentTPosterior(1.0, 0.5, 8.0), 0.0), 1.0, places=12
        )
        gamma = GammaPosterior(2.0, 1.5)
        self.assertAlmostEqual(
            Gamma(2.0, 1.0 / 1.5).cdf(copula_input_value(gamma, 0.0)), 0.5, places=12
        )

    def test_constants(self) -> None:
        """A zero spread is a constant input whatever the score."""
        self.assertEqual(copula_input_value(NormalPosterior(2.0, 0.0), 3.0), 2.0)
        self.assertEqual(copula_input_value(UniformPosterior(2.0, 2.0), -3.0), 2.0)
        self.assertEqual(
            copula_input_value(LognormalPosterior(0.5, 0.0), 3.0), math.exp(0.5)
        )
        self.assertEqual(copula_input_value(StudentTPosterior(2.0, 0.0, 5.0), 3.0), 2.0)


class IndependentCaseTests(unittest.TestCase):
    """Check 1: with ``R = I`` against the independent modules."""

    def test_identity_normal_and_lognormal_equal_independent_rules(self) -> None:
        """Normal and lognormal marginals give the rule of the independent modules."""

        def model(a: float, b: float, c: float) -> float:
            """Return a smooth non-polynomial model.

            Args:
                a: First input.
                b: Second input.
                c: Third input.

            Returns:
                The model value.

            References:
                [EQ-MEAS-GUM-141]. No mathematical equation is evaluated.

            """
            return a * b + math.sin(c) + b * b

        posts = [
            NormalPosterior(1.0, 0.5),
            LognormalPosterior(0.2, 0.3),
            NormalPosterior(-1.0, 2.0),
        ]
        identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        for level in (2, 3, 5):
            ours = propagate_copula_sparse_grid(model, posts, identity, level)
            theirs = propagate_beta_lognormal_sparse_grid(model, posts, level)
            self.assertEqual(ours.evaluations, theirs.evaluations)
            self.assertLess(abs(ours.mean - theirs.mean), 1e-12 * abs(theirs.mean))
            self.assertLess(
                abs(ours.variance - theirs.variance), 1e-12 * theirs.variance
            )
        normal_only = [NormalPosterior(1.0, 0.5), NormalPosterior(-1.0, 2.0)]
        ident2 = [[1.0, 0.0], [0.0, 1.0]]
        ours = propagate_copula_sparse_grid(
            lambda a, b: a * b + math.sin(b), normal_only, ident2, 4
        )
        theirs = propagate_sparse_grid(lambda a, b: a * b + math.sin(b), normal_only, 4)
        self.assertLess(abs(ours.mean - theirs.mean), 1e-12)
        self.assertLess(abs(ours.variance - theirs.variance), 1e-12 * theirs.variance)

    def test_identity_non_normal_is_a_different_rule_with_a_falling_difference(
        self,
    ) -> None:
        """With gamma and beta marginals the rules differ, and agree as the level grows.

        The rule of the independent module is exact for the polynomial model
        used here (a closed form by rational moments is checked in its own
        tests), the copula rule is not, so the difference is the error of the
        copula rule. The numbers are measured in this run.
        """

        def model(a: float, b: float) -> float:
            """Return a polynomial model of two inputs.

            Args:
                a: First input.
                b: Second input.

            Returns:
                The model value.

            References:
                [EQ-MEAS-GUM-141]. No mathematical equation is evaluated.

            """
            return 1.0 + a + 0.5 * b + 0.3 * a * b + 0.1 * a * a

        posts = [GammaPosterior(3.0, 0.5), BetaPosterior(2.0, 5.0, 0.0, 4.0)]
        identity = [[1.0, 0.0], [0.0, 1.0]]
        # exact values: E a = 1.5, E a^2 = 3, E b = 8/7
        exact_mean = 1.0 + 1.5 + 0.5 * 8.0 / 7.0 + 0.3 * 1.5 * 8.0 / 7.0 + 0.1 * 3.0
        diffs = {}
        for level in (1, 2, 4, 8):
            ours = propagate_copula_sparse_grid(model, posts, identity, level)
            theirs = propagate_beta_lognormal_sparse_grid(model, posts, level)
            self.assertLess(abs(theirs.mean - exact_mean), 1e-12)
            diffs[level] = abs(ours.mean - theirs.mean)
        self.assertGreater(diffs[1], 1e-3)
        self.assertGreater(diffs[2], 1e-5)
        self.assertLess(diffs[4], 5e-6)
        self.assertLess(diffs[8], 1e-7)
        self.assertGreater(diffs[2], 5.0 * diffs[4])


class GaussianCaseTests(unittest.TestCase):
    """Check 2 and the exactness statement for normal marginals."""

    def test_all_normal_equals_correlated_gaussian_rule(self) -> None:
        """All-normal marginals reproduce :func:`propagate_correlated_sparse_grid`."""

        def model(a: float, b: float, c: float) -> float:
            """Return a non-polynomial model of three inputs.

            Args:
                a: First input.
                b: Second input.
                c: Third input.

            Returns:
                The model value.

            References:
                [EQ-MEAS-GUM-141]. No mathematical equation is evaluated.

            """
            return a * b + math.sin(c) + math.exp(0.3 * b)

        posts = [
            NormalPosterior(1.0, 0.5),
            NormalPosterior(2.0, 1.0),
            NormalPosterior(-1.0, 2.0),
        ]
        joint = gaussian_joint_posterior(
            [1.0, 2.0, -1.0], uncertainties=[0.5, 1.0, 2.0], correlation=R3
        )
        for level in (2, 3, 5):
            ours = propagate_copula_sparse_grid(model, posts, R3, level)
            theirs = propagate_correlated_sparse_grid(model, joint, level)
            self.assertEqual(ours.evaluations, theirs.evaluations)
            self.assertLess(abs(ours.mean - theirs.mean), 1e-12 * abs(theirs.mean))
            self.assertLess(
                abs(ours.variance - theirs.variance), 1e-12 * theirs.variance
            )

    def test_polynomial_exactness_in_the_scores(self) -> None:
        """The mean of ``g^p`` is exact up to ``2 L + 1`` and not beyond.

        ``g = sum c_i (x_i - m_i)`` is normal with variance ``v = c' S c``, so
        ``E g^p = (p - 1)!! v^(p / 2)`` for even ``p``; the model is a
        polynomial of the inputs because every marginal is normal.
        """
        means = [1.0, 2.0, -1.0]
        sds = [0.5, 1.0, 2.0]
        c = [1.0, -2.0, 0.5]
        v = sum(
            c[i] * c[j] * sds[i] * sds[j] * R3[i][j] for i in range(3) for j in range(3)
        )
        posts = [NormalPosterior(m, s) for m, s in zip(means, sds, strict=True)]

        def power(p: int) -> Callable[..., float]:
            """Return the model ``g^p``.

            Args:
                p: The power.

            Returns:
                A function of the three inputs.

            References:
                [EQ-MEAS-GUM-141]. No mathematical equation is evaluated.

            """
            return lambda a, b, d: (
                (c[0] * (a - means[0]) + c[1] * (b - means[1]) + c[2] * (d - means[2]))
                ** p
            )

        level = 3
        for p in (2, 4, 6):
            got = propagate_copula_sparse_grid(power(p), posts, R3, level).mean
            want = double_factorial(p - 1) * v ** (p // 2)
            self.assertLess(abs(got - want), 1e-12 * want)
        eight = propagate_copula_sparse_grid(power(8), posts, R3, level).mean
        want8 = double_factorial(7) * v**4
        self.assertGreater(abs(eight - want8), 1e-3 * want8)
        exact_again = propagate_copula_sparse_grid(power(8), posts, R3, 4).mean
        self.assertLess(abs(exact_again - want8), 1e-12 * want8)
        variance = propagate_copula_sparse_grid(power(3), posts, R3, level).variance
        self.assertLess(abs(variance - double_factorial(5) * v**3), 1e-12 * v**3)

    def test_linear_normal_closed_form_and_simulation(self) -> None:
        """Check 3 for normal marginals: ``c' S c`` and a seeded simulation."""
        means = [1.0, 2.0, -1.0]
        sds = [0.5, 1.0, 2.0]
        a = [2.0, -1.0, 0.5]
        posts = [NormalPosterior(m, s) for m, s in zip(means, sds, strict=True)]
        out = propagate_copula_sparse_grid(
            lambda x, y, z: 3.0 + a[0] * x + a[1] * y + a[2] * z, posts, R3, 1
        )
        want_mean = 3.0 + sum(ai * mi for ai, mi in zip(a, means, strict=True))
        want_var = sum(
            a[i] * a[j] * sds[i] * sds[j] * R3[i][j] for i in range(3) for j in range(3)
        )
        self.assertLess(abs(out.mean - want_mean), 1e-12 * abs(want_mean))
        self.assertLess(abs(out.variance - want_var), 1e-12 * want_var)
        rows = sample_copula(posts, R3, 6000, 20261)
        values = [
            3.0 + sum(ai * xi for ai, xi in zip(a, row, strict=True)) for row in rows
        ]
        mean, var, se_mean, se_var = mean_and_variance_with_errors(values)
        self.assertLess(abs(mean - want_mean), 4.0 * se_mean)
        self.assertLess(abs(var - want_var), 4.0 * se_var)
        independent = sum(a[i] ** 2 * sds[i] ** 2 for i in range(3))
        self.assertGreater(abs(independent - want_var), 8.0 * se_var)


class NonGaussianTests(unittest.TestCase):
    """Checks 3 and the error by level for non-polynomial maps."""

    def check_linear_model(
        self,
        posts: Sequence[object],
        matrix: Sequence[Sequence[float]],
        means: Sequence[float],
        sds: Sequence[float],
        coefficients: Sequence[float],
        size: int,
        seed: int,
        fine_level: int,
    ) -> tuple[float, float]:
        """Compare a linear model with closed means and a simulation.

        Args:
            posts: The marginal posteriors.
            matrix: The correlation matrix.
            means: The closed marginal means.
            sds: The closed marginal standard deviations.
            coefficients: The coefficients ``a`` of the model ``a . x``.
            size: Number of simulated draws.
            seed: Seed of the simulation.
            fine_level: The finer level of the rule.

        Returns:
            The errors of the mean at level 3 and at the fine level.

        References:
            [EQ-MEAS-GUM-141]. No mathematical equation is evaluated.

        """

        def model(*x: float) -> float:
            """Return the linear model ``a . x``.

            Args:
                *x: The inputs.

            Returns:
                The model value.

            References:
                [EQ-MEAS-GUM-141]. No mathematical equation is evaluated.

            """
            return sum(ai * xi for ai, xi in zip(coefficients, x, strict=True))

        want_mean = sum(ai * mi for ai, mi in zip(coefficients, means, strict=True))
        coarse = propagate_copula_sparse_grid(model, posts, matrix, 3)  # type: ignore[arg-type]
        fine = propagate_copula_sparse_grid(model, posts, matrix, fine_level)  # type: ignore[arg-type]
        rows = sample_copula(posts, matrix, size, seed)
        values = [model(*row) for row in rows]
        mean, var, se_mean, se_var = mean_and_variance_with_errors(values)
        self.assertLess(abs(mean - want_mean), 4.0 * se_mean)
        self.assertLess(abs(fine.mean - mean), 4.0 * se_mean)
        self.assertLess(abs(fine.variance - var), 4.0 * se_var)
        # the correlation matters: independent inputs have another variance
        independent = sum(
            (ai * si) ** 2 for ai, si in zip(coefficients, sds, strict=True)
        )
        self.assertGreater(abs(independent - fine.variance), 8.0 * se_var)
        return abs(coarse.mean - want_mean), abs(fine.mean - want_mean)

    def test_linear_model_gamma_beta_t_against_closed_means_and_simulation(
        self,
    ) -> None:
        """Gamma, beta and Student t marginals: closed mean and simulation."""
        posts = [
            GammaPosterior(3.0, 0.5),
            BetaPosterior(2.0, 5.0, 0.0, 4.0),
            StudentTPosterior(1.0, 0.5, 8.0),
        ]
        matrix = [[1.0, 0.6, -0.3], [0.6, 1.0, 0.4], [-0.3, 0.4, 1.0]]
        sds = [
            0.5 * math.sqrt(3.0),
            4.0 * math.sqrt(10.0 / (49.0 * 8.0)),
            0.5 * math.sqrt(8.0 / 6.0),
        ]
        coarse, fine = self.check_linear_model(
            posts, matrix, [1.5, 8.0 / 7.0, 1.0], sds, [1.0, -2.0, 1.5], 1500, 20262, 5
        )
        self.assertGreater(coarse, 1e-5)
        self.assertLess(fine, 1e-6)

    def test_linear_model_lognormal_uniform_normal_against_closed_means_and_simulation(
        self,
    ) -> None:
        """Lognormal, uniform and normal marginals, by the same three checks."""
        posts = [
            LognormalPosterior(0.2, 0.3),
            UniformPosterior(1.0, 3.0),
            NormalPosterior(-1.0, 0.7),
        ]
        matrix = [[1.0, -0.5, 0.3], [-0.5, 1.0, 0.2], [0.3, 0.2, 1.0]]
        sds = [
            math.sqrt((math.exp(0.09) - 1.0) * math.exp(0.4 + 0.09)),
            2.0 / math.sqrt(12.0),
            0.7,
        ]
        coarse, fine = self.check_linear_model(
            posts,
            matrix,
            [math.exp(0.2 + 0.045), 2.0, -1.0],
            sds,
            [2.0, 1.0, -1.5],
            8000,
            20265,
            6,
        )
        self.assertGreater(coarse, 1e-8)
        self.assertLess(fine, 1e-9)

    def test_marginal_moments_error_by_level(self) -> None:
        """The error of the marginal mean and variance falls with the level.

        The moments of one input are closed forms; the rule is a Gauss-Hermite
        rule in ``w`` applied to ``F^-1(Phi(w))``, which is not a polynomial,
        so it is not exact at any level (the uniform mean excepted, by
        symmetry).
        """
        cases = [
            (GammaPosterior(2.0, 1.5), 3.0, 4.5),
            (BetaPosterior(2.0, 5.0, 0.0, 4.0), 8.0 / 7.0, 16.0 * 10.0 / (49.0 * 8.0)),
            (UniformPosterior(1.0, 3.0), 2.0, 1.0 / 3.0),
            (StudentTPosterior(1.0, 0.5, 8.0), 1.0, 0.25 * 8.0 / 6.0),
        ]
        for post, mean, var in cases:
            errors = {}
            for level in (1, 2, 6, 12):
                out = propagate_copula_sparse_grid(
                    lambda x, m=mean: (x - m) ** 2, [post], [[1.0]], level
                )
                errors[level] = abs(out.mean - var) / var
            self.assertGreater(errors[1], 1e-2, msg=str(post))
            self.assertGreater(errors[2], 1e-3, msg=str(post))
            self.assertLess(errors[12], 1e-3 * errors[2], msg=str(post))
        gamma = GammaPosterior(2.0, 1.5)
        gamma_errors = []
        for level in (2, 6, 12):
            out = propagate_copula_sparse_grid(lambda x: x * x, [gamma], [[1.0]], level)
            gamma_errors.append(abs(out.mean - 2.0 * 3.0 * 1.5**2) / (6.0 * 2.25))
        self.assertGreater(gamma_errors[0], 1e-4)
        self.assertLess(gamma_errors[1], 1e-5)
        self.assertLess(gamma_errors[2], 1e-8)

    def test_bivariate_level_error_against_a_tensor_rule(self) -> None:
        """The error of ``E[x1 x2]`` falls with the level (order-16 tensor rule).

        The oracle uses the ``quantile`` and ``isf`` of the distribution
        classes and ``statistics.NormalDist`` directly, not the map of the
        module. It also gives the Pearson correlation of the two inputs, which
        is not the correlation 0.6 of the scores.
        """
        posts = [GammaPosterior(3.0, 0.5), BetaPosterior(2.0, 5.0, 0.0, 4.0)]
        r = 0.6
        matrix = [[1.0, r], [r, 1.0]]
        gamma = Gamma(3.0, 2.0)
        beta = Beta(2.0, 5.0)
        phi = statistics.NormalDist().cdf

        def x_of(law: Gamma | Beta, z: float) -> float:
            """Return ``F^-1(Phi(z))`` by the quantile or the isf.

            Args:
                law: The standard marginal law.
                z: The score.

            Returns:
                The value.

            References:
                [EQ-MEAS-GUM-140]. No mathematical equation is evaluated.

            """
            return law.quantile(phi(z)) if z <= 0.0 else law.isf(phi(-z))

        nodes, weights = gauss_hermite_rule(16)
        low = cholesky(matrix)
        sums = dict.fromkeys(("1", "2", "11", "22", "12"), 0.0)
        for w1, u1 in zip(nodes, weights, strict=True):
            x1 = x_of(gamma, w1)
            for w2, u2 in zip(nodes, weights, strict=True):
                x2 = 4.0 * x_of(beta, low[1][0] * w1 + low[1][1] * w2)
                u = u1 * u2
                sums["1"] += u * x1
                sums["2"] += u * x2
                sums["11"] += u * x1 * x1
                sums["22"] += u * x2 * x2
                sums["12"] += u * x1 * x2
        total = sums["12"]
        self.assertAlmostEqual(total, 2.037739724683, places=9)
        pearson_x = (total - sums["1"] * sums["2"]) / math.sqrt(
            (sums["11"] - sums["1"] ** 2) * (sums["22"] - sums["2"] ** 2)
        )
        self.assertAlmostEqual(pearson_x, 0.584608, places=5)
        errors = {}
        for level in (2, 4, 6, 8):
            out = propagate_copula_sparse_grid(lambda a, b: a * b, posts, matrix, level)
            errors[level] = abs(out.mean - total) / total
        self.assertGreater(errors[2], 1e-4)
        self.assertLess(errors[6], 1e-6)
        self.assertLess(errors[8], 1e-8)
        self.assertLess(errors[8], 1e-4 * errors[2])
        # the correlation of the copula changes the answer
        independent = 1.5 * 8.0 / 7.0
        self.assertGreater(abs(total - independent) / independent, 0.05)

    def test_level_zero_is_the_median(self) -> None:
        """Level zero has one node, the medians, with weight one."""
        rule = copula_sparse_grid_rule(MIXED, R5, 0)
        self.assertEqual(len(rule.nodes), 1)
        self.assertEqual(rule.weights, (1.0,))
        self.assertAlmostEqual(rule.nodes[0][3], 1.0, places=12)
        self.assertEqual(rule.nodes[0][4], 2.0)

    def test_weights_add_up_to_one(self) -> None:
        """The weights of the rule add up to one and are those of the rule in ``w``."""
        for level in (1, 2):
            rule = copula_sparse_grid_rule(MIXED, R5, level)
            self.assertAlmostEqual(math.fsum(rule.weights), 1.0, places=12)


class SpearmanTests(unittest.TestCase):
    """Check 4: ``rho_S = (6 / pi) asin(r / 2)``."""

    def test_relation_values_and_inverse(self) -> None:
        """Closed values, the end points and the inverse."""
        self.assertEqual(copula_spearman_rho(0.0), 0.0)
        self.assertAlmostEqual(copula_spearman_rho(1.0), 1.0, places=14)
        self.assertAlmostEqual(copula_spearman_rho(-1.0), -1.0, places=14)
        self.assertAlmostEqual(
            copula_spearman_rho(0.5), 6.0 / math.pi * math.asin(0.25), places=15
        )
        for r in (-0.9, -0.3, 0.0, 0.2, 0.7, 1.0):
            back = copula_correlation_from_spearman(copula_spearman_rho(r))
            self.assertAlmostEqual(back, r, places=12)
        self.assertAlmostEqual(copula_correlation_from_spearman(1.0), 1.0, places=15)

    def test_agrees_with_the_modeling_functions(self) -> None:
        """The relation equals ``modeling.spearman_to_latent_correlation`` to 1e-15.

        The two live in different layers (``uq`` cannot import ``modeling``),
        so this test, which can import both, keeps them together.
        """
        for k in range(-20, 21):
            rho = k / 20.0
            self.assertAlmostEqual(
                copula_correlation_from_spearman(rho),
                spearman_to_latent_correlation(rho),
                delta=1e-15,
            )
            self.assertAlmostEqual(
                copula_spearman_rho(rho),
                6.0 / math.pi * math.asin(rho / 2.0),
                delta=1e-15,
            )

    def test_simulated_spearman_of_two_outputs(self) -> None:
        """Ten batches of 6000 draws give the relation within four standard errors.

        The two outputs are increasing functions of two inputs with gamma and
        Student t marginals; the ranks of the outputs are those of the
        scores, which the test asserts before using the scores for the large
        sample.
        """
        r = 0.7
        matrix = [[1.0, r], [r, 1.0]]
        posts = [GammaPosterior(2.0, 1.5), StudentTPosterior(1.0, 0.5, 8.0)]
        rows = sample_copula(posts, matrix, 400, 20263)
        y1 = [row[0] ** 3 for row in rows]
        y2 = [math.exp(0.5 * row[1]) for row in rows]
        rho_outputs = pearson(ranks(y1), ranks(y2))
        rho_inputs = pearson(
            ranks([row[0] for row in rows]), ranks([row[1] for row in rows])
        )
        self.assertAlmostEqual(rho_outputs, rho_inputs, places=12)
        rng = random.Random(20264)
        low = cholesky(matrix)
        batches = []
        for _ in range(10):
            s1 = []
            s2 = []
            for _ in range(6000):
                w1 = rng.gauss(0.0, 1.0)
                w2 = rng.gauss(0.0, 1.0)
                s1.append(w1)
                s2.append(low[1][0] * w1 + low[1][1] * w2)
            batches.append(pearson(ranks(s1), ranks(s2)))
        mean = math.fsum(batches) / len(batches)
        se = statistics.stdev(batches) / math.sqrt(len(batches))
        want = copula_spearman_rho(r)
        self.assertLess(abs(mean - want), 4.0 * se)
        self.assertGreater(abs(mean - r), 4.0 * se)

    def check_rule_on_cdfs(
        self,
        posts: Sequence[object],
        cdfs: Callable[[float, float], float],
        r: float,
    ) -> float:
        """Return the error of ``12 E[F1 F2] - 3`` at level 12 against the relation.

        Args:
            posts: The two marginal posteriors.
            cdfs: The product ``F1(x1) F2(x2)`` of their distribution functions.
            r: The correlation of the copula.

        Returns:
            ``|12 E[F1(X1) F2(X2)] - 3 - (6 / pi) asin(r / 2)|`` by the rule.

        References:
            [EQ-MEAS-GUM-142]. No mathematical equation is evaluated.

        """
        matrix = [[1.0, r], [r, 1.0]]
        want = copula_spearman_rho(r)
        out = propagate_copula_sparse_grid(cdfs, posts, matrix, 12)  # type: ignore[arg-type]
        coarse = propagate_copula_sparse_grid(cdfs, posts, matrix, 4)  # type: ignore[arg-type]
        fine_error = abs(12.0 * out.mean - 3.0 - want)
        self.assertGreater(abs(12.0 * coarse.mean - 3.0 - want), 1e-3)
        self.assertLess(fine_error, 1e-4)
        if abs(r) > 0.5:
            # the rule can tell the relation from the identity rho = r
            self.assertLess(fine_error, 0.01 * abs(want - r))
        return fine_error

    def test_rule_applied_to_the_marginal_cdfs(self) -> None:
        """``12 E[F1(X1) F2(X2)] - 3`` by the sparse grid equals the relation.

        The product of two distribution functions is a smooth bounded
        function of the scores, so the rule converges, slowly (the errors by
        level are in ADR-0331). Uniform marginals (``F(x)`` is linear) and a
        gamma with a Student t marginal are checked.
        """
        uniform = [UniformPosterior(0.0, 1.0), UniformPosterior(2.0, 4.0)]
        for r in (-0.6, 0.2, 0.7):
            self.check_rule_on_cdfs(uniform, lambda x, y: x * (y - 2.0) / 2.0, r)
        gamma = Gamma(2.0, 1.0 / 1.5)
        student = StudentT(8.0)
        mixed = [GammaPosterior(2.0, 1.5), StudentTPosterior(1.0, 0.5, 8.0)]
        self.check_rule_on_cdfs(
            mixed, lambda x, y: gamma.cdf(x) * student.cdf((y - 1.0) / 0.5), 0.7
        )


class RefusalTests(unittest.TestCase):
    """Check 5 and the other refused arguments."""

    def setUp(self) -> None:
        """Define two inputs and a valid matrix."""
        self.posts = [GammaPosterior(2.0, 1.0), NormalPosterior(0.0, 1.0)]

    def run_with(self, matrix: object) -> None:
        """Run the propagation with a correlation matrix.

        Args:
            matrix: The matrix to pass.

        References:
            [EQ-MEAS-GUM-140]. No mathematical equation is evaluated.

        """
        propagate_copula_sparse_grid(lambda a, b: a + b, self.posts, matrix, 2)  # type: ignore[arg-type]

    def test_valid_matrix_is_accepted(self) -> None:
        """A correlation of 0.99 is positive definite and accepted."""
        self.run_with([[1.0, 0.99], [0.99, 1.0]])
        factor = correlation_cholesky_factor([[1.0, 0.99], [0.99, 1.0]])
        self.assertAlmostEqual(factor[1][0], 0.99, places=15)
        self.assertAlmostEqual(factor[1][1], math.sqrt(1.0 - 0.99**2), places=15)

    def test_factor_reproduces_the_matrix(self) -> None:
        """``L L' = R`` for a five by five matrix."""
        low = correlation_cholesky_factor(R5)
        for i in range(5):
            for j in range(5):
                got = sum(low[i][k] * low[j][k] for k in range(5))
                self.assertAlmostEqual(got, R5[i][j], places=14)
        self.assertEqual(low[0][1], 0.0)

    def test_diagonal_not_one(self) -> None:
        """A diagonal entry other than one is refused."""
        with self.assertRaisesRegex(ValueError, "unit diagonal"):
            self.run_with([[1.0000001, 0.2], [0.2, 1.0]])
        with self.assertRaisesRegex(ValueError, "unit diagonal"):
            self.run_with([[2.0, 0.0], [0.0, 1.0]])

    def test_not_symmetric(self) -> None:
        """An asymmetric matrix is refused."""
        with self.assertRaisesRegex(ValueError, "symmetric"):
            self.run_with([[1.0, 0.2], [0.3, 1.0]])

    def test_symmetry_tolerance_is_pinned(self) -> None:
        """An asymmetry of 1e-9 is refused, one of 1e-13 accepted."""
        with self.assertRaisesRegex(ValueError, "symmetric"):
            self.run_with([[1.0, 0.2], [0.2 + 1e-9, 1.0]])
        self.run_with([[1.0, 0.2], [0.2 + 1e-13, 1.0]])

    def test_pivot_threshold_is_pinned(self) -> None:
        """A squared pivot of 1e-8 is accepted, one of 1e-12 refused."""
        for gap, accepted in ((1e-8, True), (1e-12, False)):
            r = math.sqrt(1.0 - gap)
            matrix = [[1.0, r], [r, 1.0]]
            if accepted:
                factor = correlation_cholesky_factor(matrix)
                self.assertAlmostEqual(factor[1][1] ** 2, gap, delta=1e-12)
            else:
                with self.assertRaisesRegex(ValueError, "positive definite"):
                    correlation_cholesky_factor(matrix)

    def test_not_positive_definite(self) -> None:
        """A singular and an indefinite matrix are refused."""
        with self.assertRaisesRegex(ValueError, "positive definite"):
            self.run_with([[1.0, 1.0], [1.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "positive definite"):
            self.run_with([[1.0, 1.5], [1.5, 1.0]])
        with self.assertRaisesRegex(ValueError, "positive definite"):
            correlation_cholesky_factor(
                [[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]]
            )

    def test_not_a_number_entries(self) -> None:
        """NaN, infinite and boolean entries are refused."""
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                self.run_with([[1.0, bad], [bad, 1.0]])
            with self.assertRaises(ValueError):
                self.run_with([[bad, 0.0], [0.0, 1.0]])
        with self.assertRaises(TypeError):
            self.run_with([[1.0, True], [True, 1.0]])
        with self.assertRaises(TypeError):
            self.run_with([[1.0, "0.2"], ["0.2", 1.0]])

    def test_dimension_mismatch(self) -> None:
        """A matrix of the wrong size, not square or ragged is refused."""
        with self.assertRaisesRegex(ValueError, "3 rows but there are 2 inputs"):
            self.run_with(R3)
        with self.assertRaisesRegex(ValueError, "2 rows but there are 3 inputs"):
            propagate_copula_sparse_grid(
                lambda a, b, c: a + b + c,
                [NormalPosterior(0.0, 1.0)] * 3,
                [[1.0, 0.0], [0.0, 1.0]],
                2,
            )
        with self.assertRaisesRegex(ValueError, "square"):
            self.run_with([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "square"):
            self.run_with([[1.0, 0.0], [0.0]])
        with self.assertRaises(ValueError):
            self.run_with([])

    def test_other_arguments(self) -> None:
        """Bad levels, inputs, scores and models are refused."""
        identity = [[1.0, 0.0], [0.0, 1.0]]
        for level in (-1, 13, 2.0, True):
            with self.assertRaises((ValueError, TypeError)):
                propagate_copula_sparse_grid(
                    lambda a, b: a + b, self.posts, identity, level
                )  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            propagate_copula_sparse_grid(lambda a: a, [], [[1.0]], 2)
        with self.assertRaises(ValueError):
            propagate_copula_sparse_grid(lambda a, b: a + b, [1.0, 2.0], identity, 2)  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "degrees of freedom"):
            propagate_copula_sparse_grid(
                lambda a: a, [StudentTPosterior(0.0, 1.0, 2.0)], [[1.0]], 2
            )
        with self.assertRaises(ValueError):
            propagate_copula_sparse_grid(lambda a, b: math.nan, self.posts, identity, 2)
        with self.assertRaises(ValueError):
            propagate_copula_sparse_grid(
                lambda *x: 0.0, [NormalPosterior(0.0, 1.0)] * 11, [[1.0]] * 11, 1
            )
        for bad in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                copula_input_value(self.posts[0], bad)
        with self.assertRaises(TypeError):
            copula_input_value(1.0, 0.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            copula_input_value(LognormalPosterior(0.0, 100.0), 8.0)

    def test_spearman_arguments(self) -> None:
        """The relation refuses values outside ``[-1, 1]`` and NaN."""
        for bad in (1.0000001, -1.5, math.nan, math.inf):
            with self.assertRaises(ValueError):
                copula_spearman_rho(bad)
            with self.assertRaises(ValueError):
                copula_correlation_from_spearman(bad)
        with self.assertRaises(TypeError):
            copula_spearman_rho(True)


if __name__ == "__main__":
    unittest.main()
