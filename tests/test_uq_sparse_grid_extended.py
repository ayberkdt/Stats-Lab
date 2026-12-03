"""Tests for the sparse grid of correlated Gaussian, gamma and Student-t posteriors.

The roadmap stores no fixture for this propagation, so no identifier starts
with ``FX-``. The oracles are:

* exact moments of monomials in rational arithmetic: the Gaussian moments of
  ``N(m, S)`` by the recursion ``E[x_i x^b] = m_i E[x^b] + sum_j S_ij b_j
  E[x^(b - e_j)]`` (Stein's identity, a route that shares nothing with the
  whitened rule), the gamma moments ``theta^a (shape)_a``, and the normal
  and uniform moments of the existing sparse-grid tests;
* closed forms: the two-point Gauss-Laguerre rule of the exponential law, the
  law of propagation ``c' S c`` for a linear model of eight correlated inputs,
  the variance of a product of independent gamma inputs and the second moment
  ``nu / (nu - 2)`` of a Student ``t`` law;
* the tensor rule of :func:`probstat.uq.propagate_correlated_quadrature` for
  three inputs, and the independent sparse grid of
  :func:`probstat.uq.propagate_sparse_grid` for a diagonal covariance;
* an independent one-dimensional integral of the Student ``t`` density
  (composite Simpson rule) and seeded Monte Carlo for eight correlated inputs
  and for a model with a ``t`` input, compared within four standard errors.
  A simulation is never an expected value.

References:
    [EQ-MEAS-GUM-090], [EQ-MEAS-GUM-091], [EQ-MEAS-GUM-092],
    [EQ-MEAS-GUM-093].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction
from functools import cache

from probstat.uq import (
    GammaPosterior,
    NormalPosterior,
    StudentTPosterior,
    UniformPosterior,
    correlated_sparse_grid_rule,
    gauss_laguerre_rule,
    gaussian_joint_posterior,
    mixed_sparse_grid_rule,
    propagate_correlated_quadrature,
    propagate_correlated_sparse_grid,
    propagate_mixed_sparse_grid,
    propagate_sparse_grid,
    sparse_grid_rule,
)

STATS: dict[str, float] = {}


def exponents(d: int, degree: int) -> list[tuple[int, ...]]:
    """List the exponent tuples of ``d`` variables with a given total degree.

    Args:
        d: Number of variables.
        degree: Total degree.

    Returns:
        All tuples of non-negative integers of length ``d`` adding up to
        ``degree``.

    References:
        [EQ-MEAS-GUM-090]. No mathematical equation is evaluated.

    """
    if d == 1:
        return [(degree,)]
    return [
        (first, *rest)
        for first in range(degree + 1)
        for rest in exponents(d - 1, degree - first)
    ]


def make_gaussian(
    d: int,
) -> tuple[list[Fraction], list[list[Fraction]]]:
    """Return rational means and a dense rational covariance of ``d`` inputs.

    Args:
        d: Number of inputs.

    Returns:
        Means ``(k + 1) / 4 - 1/2`` shifted by input and the covariance
        ``B B' / 10 + I / 4`` with ``B_ij = ((3 i + 5 j) mod 7) - 3``.

    References:
        [EQ-MEAS-GUM-090]. No mathematical equation is evaluated.

    """
    means = [Fraction((3 * i) % 5 - 2, 4) for i in range(d)]
    b = [[((3 * i + 5 * j) % 7) - 3 for j in range(d)] for i in range(d)]
    cov = [
        [
            Fraction(sum(b[i][k] * b[j][k] for k in range(d)), 10)
            + (Fraction(1, 4) if i == j else Fraction(0))
            for j in range(d)
        ]
        for i in range(d)
    ]
    return means, cov


def gaussian_monomial(
    means: list[Fraction], cov: list[list[Fraction]], beta: tuple[int, ...]
) -> Fraction:
    """Return ``E[prod x_i^beta_i]`` for ``x ~ N(means, cov)`` exactly.

    Stein's identity ``E[x_i g(x)] = m_i E g + sum_j S_ij E[d_j g]`` applied to
    ``g = x^(beta - e_i)`` gives a recursion on the exponent tuple.

    Args:
        means: Means.
        cov: Covariance.
        beta: Exponents, one per input.

    Returns:
        The moment as a fraction.

    References:
        [EQ-MEAS-GUM-090]. The moment is evaluated by the recursion.

    """

    @cache
    def moment(b: tuple[int, ...]) -> Fraction:
        """Return the moment of exponents ``b``.

        Args:
            b: Exponents.

        Returns:
            The moment.

        References:
            [EQ-MEAS-GUM-090]. The moment is evaluated by the recursion.

        """
        i = next((k for k, v in enumerate(b) if v > 0), None)
        if i is None:
            return Fraction(1)
        lower = list(b)
        lower[i] -= 1
        total = means[i] * moment(tuple(lower))
        for j, bj in enumerate(lower):
            if bj > 0 and cov[i][j] != 0:
                reduced = list(lower)
                reduced[j] -= 1
                total += cov[i][j] * bj * moment(tuple(reduced))
        return total

    return moment(beta)


def monomial(x: tuple[float, ...], beta: tuple[int, ...]) -> float:
    """Return ``prod x_i^beta_i``.

    Args:
        x: Point.
        beta: Exponents.

    Returns:
        The product.

    References:
        [EQ-MEAS-GUM-090]. The monomial is evaluated.

    """
    return math.prod(v**p for v, p in zip(x, beta, strict=True))


def rule_moment(
    rule_nodes: tuple[tuple[float, ...], ...],
    rule_weights: tuple[float, ...],
    beta: tuple[int, ...],
) -> float:
    """Return the weighted sum of a monomial over a rule.

    Args:
        rule_nodes: Nodes.
        rule_weights: Weights.
        beta: Exponents.

    Returns:
        ``sum w x^beta``.

    References:
        [EQ-MEAS-GUM-090]. The sum is evaluated.

    """
    return math.fsum(
        w * monomial(x, beta) for x, w in zip(rule_nodes, rule_weights, strict=True)
    )


def worst_error(
    rule_nodes: tuple[tuple[float, ...], ...],
    rule_weights: tuple[float, ...],
    exact: dict[tuple[int, ...], Fraction],
) -> float:
    """Return the largest error over monomials, relative to ``max(|exact|, 1)``.

    Args:
        rule_nodes: Nodes.
        rule_weights: Weights.
        exact: The exact moment of each exponent tuple.

    Returns:
        The largest scaled error.

    References:
        [EQ-MEAS-GUM-090]. The sums are evaluated.

    """
    worst = 0.0
    for beta, value in exact.items():
        ref = float(value)
        got = rule_moment(rule_nodes, rule_weights, beta)
        worst = max(worst, abs(got - ref) / max(abs(ref), 1.0))
    return worst


def joint_of(means: list[Fraction], cov: list[list[Fraction]]) -> object:
    """Return the float Gaussian joint posterior of rational moments.

    Args:
        means: Means.
        cov: Covariance.

    Returns:
        The joint posterior.

    References:
        [EQ-MEAS-GUM-090]. No mathematical equation is evaluated.

    """
    return gaussian_joint_posterior(
        [float(v) for v in means], [[float(v) for v in row] for row in cov]
    )


class CorrelatedExactness(unittest.TestCase):
    """The whitened rule is exact for total degree ``2 L + 1`` in ``x``."""

    CASES = ((4, 1), (4, 2), (5, 2), (6, 2), (8, 1), (8, 2), (5, 3))

    def test_every_monomial_up_to_total_degree(self) -> None:
        """Cholesky and symmetric root, every monomial of degree at most 2 L + 1."""
        count = 0
        worst = 0.0
        for d, level in self.CASES:
            means, cov = make_gaussian(d)
            joint = joint_of(means, cov)
            exact = {
                beta: gaussian_monomial(means, cov, beta)
                for degree in range(2 * level + 2)
                for beta in exponents(d, degree)
            }
            for factor in ("cholesky", "sqrt"):
                rule = correlated_sparse_grid_rule(joint, level, factor)  # type: ignore[arg-type]
                err = worst_error(rule.nodes, rule.weights, exact)
                self.assertLess(err, 1e-12, (d, level, factor))
                worst = max(worst, err)
                self.assertAlmostEqual(math.fsum(rule.weights), 1.0, delta=1e-13)
            count += len(exact)
        STATS["monomials"] = count
        STATS["worst_correlated"] = worst
        self.assertGreater(count, 3000)

    def test_not_exact_at_the_next_degree(self) -> None:
        """At total degree 2 L + 2 some monomial is integrated with a real error."""
        for d, level in ((4, 1), (5, 2), (6, 2)):
            means, cov = make_gaussian(d)
            joint = joint_of(means, cov)
            exact = {
                beta: gaussian_monomial(means, cov, beta)
                for beta in exponents(d, 2 * level + 2)
            }
            rule = correlated_sparse_grid_rule(joint, level)
            err = worst_error(rule.nodes, rule.weights, exact)
            self.assertGreater(err, 1e-3, (d, level))
            STATS[f"next_{d}_{level}"] = err

    def test_both_factors_give_the_same_polynomial_moments(self) -> None:
        """A degree-3 model has the same mean and variance for either factor."""
        means, cov = make_gaussian(6)
        joint = joint_of(means, cov)

        def model(*x: float) -> float:
            """Return a cubic polynomial with cross terms."""
            return x[0] * x[1] * x[2] + 0.3 * x[3] ** 2 - x[4] * x[5] + 2.0 * x[0]

        a = propagate_correlated_sparse_grid(model, joint, 3, "cholesky")  # type: ignore[arg-type]
        b = propagate_correlated_sparse_grid(model, joint, 3, "sqrt")  # type: ignore[arg-type]
        self.assertAlmostEqual(a.mean, b.mean, delta=1e-12 * abs(a.mean))
        self.assertAlmostEqual(a.variance, b.variance, delta=1e-12 * a.variance)

    def test_linear_model_of_eight_inputs_is_the_law_of_propagation(self) -> None:
        """Mean ``c' m`` and variance ``c' S c`` for eight correlated inputs."""
        means, cov = make_gaussian(8)
        joint = joint_of(means, cov)
        c = [1.0, -2.0, 0.5, 3.0, -1.0, 0.25, 2.0, -0.75]
        mean = 4.0 + math.fsum(ci * float(mi) for ci, mi in zip(c, means, strict=True))
        var = math.fsum(
            c[i] * c[j] * float(cov[i][j]) for i in range(8) for j in range(8)
        )
        worst = 0.0
        for level in (1, 2, 3):
            out = propagate_correlated_sparse_grid(
                lambda *x: 4.0 + sum(ci * xi for ci, xi in zip(c, x, strict=True)),
                joint,
                level,
            )
            worst = max(
                worst, abs(out.mean - mean) / mean, abs(out.variance - var) / var
            )
        STATS["linear_eight"] = worst
        self.assertLess(worst, 1e-12)


class CorrelatedAgainstOtherRules(unittest.TestCase):
    """Equality with the tensor rule and with the independent sparse grid."""

    def test_three_inputs_equal_the_tensor_quadrature(self) -> None:
        """A cubic model: mean and standard deviation equal at 1e-12."""
        means, cov = make_gaussian(3)
        joint = joint_of(means, cov)

        def model(a: float, b: float, c: float) -> float:
            """Return a cubic polynomial with cross terms."""
            return 1.0 + a * b * c - 0.5 * a * a + 2.0 * b * c + 0.1 * c**3

        tensor = propagate_correlated_quadrature(model, joint, 4)
        worst = 0.0
        for factor in ("cholesky", "sqrt"):
            out = propagate_correlated_sparse_grid(model, joint, 3, factor)  # type: ignore[arg-type]
            worst = max(
                worst,
                abs(out.mean - tensor.mean) / abs(tensor.mean),
                abs(out.standard_deviation - tensor.standard_deviation)
                / tensor.standard_deviation,
            )
        STATS["against_tensor"] = worst
        self.assertLess(worst, 1e-12)

    def test_diagonal_covariance_equals_the_independent_sparse_grid(self) -> None:
        """A non-polynomial model of five inputs, one with zero spread."""
        means = [0.3, -0.2, 0.5, 1.1, 0.0]
        sds = [0.4, 0.25, 0.0, 0.3, 0.5]
        joint = gaussian_joint_posterior(means, uncertainties=sds)
        posts = [NormalPosterior(m, s) for m, s in zip(means, sds, strict=True)]

        def model(*x: float) -> float:
            """Return a smooth non-polynomial function."""
            return math.exp(0.5 * x[0]) * math.cos(x[1]) + x[2] * x[3] + math.tanh(x[4])

        worst = 0.0
        for level in (2, 3, 4):
            reference = propagate_sparse_grid(model, posts, level)
            for factor in ("cholesky", "sqrt"):
                out = propagate_correlated_sparse_grid(model, joint, level, factor)  # type: ignore[arg-type]
                worst = max(
                    worst,
                    abs(out.mean - reference.mean) / abs(reference.mean),
                    abs(out.variance - reference.variance) / reference.variance,
                )
        STATS["against_independent"] = worst
        self.assertLess(worst, 1e-12)

    def test_standard_normal_rule_is_the_independent_rule(self) -> None:
        """Identity covariance: nodes and weights equal those of the base rule."""
        joint = gaussian_joint_posterior([0.0] * 4, uncertainties=[1.0] * 4)
        mine = correlated_sparse_grid_rule(joint, 3)
        base = sparse_grid_rule([NormalPosterior(0.0, 1.0)] * 4, 3)
        self.assertEqual(len(mine.nodes), len(base.nodes))
        for a, b in zip(mine.nodes, base.nodes, strict=True):
            for u, v in zip(a, b, strict=True):
                self.assertAlmostEqual(u, v, delta=1e-13)
        for u, v in zip(mine.weights, base.weights, strict=True):
            self.assertAlmostEqual(u, v, delta=1e-13)


def eight_input_model(*x: float) -> float:
    """Return a smooth non-polynomial function of eight inputs.

    Args:
        *x: Eight input values.

    Returns:
        The model value.

    References:
        [EQ-MEAS-GUM-090]. The model is evaluated.

    """
    return (
        x[0] * x[1]
        + math.sin(x[2] + 0.5 * x[3])
        + math.exp(0.4 * x[4])
        + 0.3 * x[5] ** 2 * x[6]
        + math.cos(x[7]) * x[0]
    )


class CorrelatedAgainstMonteCarlo(unittest.TestCase):
    """Eight correlated inputs against seeded sampling."""

    def test_eight_inputs_agree_with_seeded_sampling(self) -> None:
        """Mean and variance within four standard errors, level 0 far away."""
        d = 8
        means = [1.0, -0.5, 0.3, 0.8, -0.2, 0.5, 1.2, 0.1]
        b = [[math.sin(1.7 * i + 0.9 * j + 1.0) for j in range(d)] for i in range(d)]
        cov = [
            [
                0.08 / d * sum(b[i][k] * b[j][k] for k in range(d))
                + (0.01 if i == j else 0.0)
                for j in range(d)
            ]
            for i in range(d)
        ]
        joint = gaussian_joint_posterior(means, cov)
        out = propagate_correlated_sparse_grid(eight_input_model, joint, 4)
        rng = random.Random(20261203)
        size = 100_000
        ys = []
        for _ in range(size):
            z = [rng.gauss(0.0, 1.0) for _ in range(d)]
            x = [
                joint.means[i]
                + math.fsum(joint.factor[i][j] * z[j] for j in range(i + 1))
                for i in range(d)
            ]
            ys.append(eight_input_model(*x))
        mean = math.fsum(ys) / size
        var = math.fsum((y - mean) ** 2 for y in ys) / (size - 1)
        m4 = math.fsum((y - mean) ** 4 for y in ys) / size
        se_mean = math.sqrt(var / size)
        se_var = math.sqrt(max(m4 - var * var, 0.0) / size)
        z_mean = (out.mean - mean) / se_mean
        z_var = (out.variance - var) / se_var
        STATS["mc_z_mean"] = z_mean
        STATS["mc_z_var"] = z_var
        STATS["mc_nodes"] = out.evaluations
        self.assertLessEqual(abs(z_mean), 4.0)
        self.assertLessEqual(abs(z_var), 4.0)
        coarse = propagate_correlated_sparse_grid(eight_input_model, joint, 0)
        self.assertGreater(abs(coarse.mean - mean), 4 * se_mean)
        # successive levels settle
        values = [
            propagate_correlated_sparse_grid(eight_input_model, joint, k)
            for k in (2, 3, 4)
        ]
        self.assertLess(abs(values[2].mean - values[1].mean), 1e-5)
        self.assertLess(
            abs(values[2].mean - values[1].mean),
            abs(values[1].mean - values[0].mean),
        )


def gamma_moment(a: int, shape: Fraction, scale: Fraction) -> Fraction:
    """Return ``E[X^a]`` for ``X ~ Gamma(shape, scale)`` exactly.

    Args:
        a: Exponent.
        shape: Shape.
        scale: Scale.

    Returns:
        ``scale^a shape (shape + 1) ... (shape + a - 1)``.

    References:
        [EQ-MEAS-GUM-091]. The moment is evaluated.

    """
    total = scale**a
    for i in range(a):
        total *= shape + i
    return total


def normal_moment(a: int, mean: Fraction, variance: Fraction) -> Fraction:
    """Return ``E[X^a]`` for ``X ~ N(mean, variance)`` exactly.

    Args:
        a: Exponent.
        mean: Mean.
        variance: Variance.

    Returns:
        The moment.

    References:
        [EQ-MEAS-GUM-084]. The moment is evaluated.

    """
    total = Fraction(0)
    for j in range(0, a + 1, 2):
        double = 1
        for k in range(j - 1, 0, -2):
            double *= k
        total += math.comb(a, j) * mean ** (a - j) * variance ** (j // 2) * double
    return total


def uniform_moment(a: int, lower: Fraction, upper: Fraction) -> Fraction:
    """Return ``E[X^a]`` for ``X`` uniform on ``[lower, upper]`` exactly.

    Args:
        a: Exponent.
        lower: Lower end.
        upper: Upper end.

    Returns:
        The moment.

    References:
        [EQ-MEAS-GUM-084]. The moment is evaluated.

    """
    if upper == lower:
        return lower**a
    return (upper ** (a + 1) - lower ** (a + 1)) / ((a + 1) * (upper - lower))


class GammaRule(unittest.TestCase):
    """The generalized Gauss-Laguerre rule."""

    def test_two_point_rule_of_the_exponential_law(self) -> None:
        """Nodes ``2 -+ sqrt 2`` and weights ``(2 +- sqrt 2) / 4``."""
        nodes, weights = gauss_laguerre_rule(2, 1.0)
        r = math.sqrt(2.0)
        for u, v in zip(nodes, (2.0 - r, 2.0 + r), strict=True):
            self.assertAlmostEqual(u, v, delta=1e-14)
        for u, v in zip(weights, ((2.0 + r) / 4.0, (2.0 - r) / 4.0), strict=True):
            self.assertAlmostEqual(u, v, delta=1e-14)

    def test_one_point_rule_is_the_mean(self) -> None:
        """The one-point rule sits at the mean ``shape`` with weight one."""
        self.assertEqual(gauss_laguerre_rule(1, 3.5), ((3.5,), (1.0,)))

    def test_exact_moments_to_degree_two_n_minus_one(self) -> None:
        """``E[G^k] = (shape)_k`` for ``k <= 2 n - 1``, several shapes."""
        worst = 0.0
        for shape in (0.5, 1.0, 2.5, 7.0, 20.0):
            for order in (1, 2, 3, 5, 9, 13):
                nodes, weights = gauss_laguerre_rule(order, shape)
                self.assertTrue(all(x > 0.0 for x in nodes))
                self.assertTrue(all(w > 0.0 for w in weights))
                self.assertEqual(list(nodes), sorted(nodes))
                for k in range(2 * order):
                    exact = math.prod(shape + i for i in range(k))
                    got = math.fsum(
                        w * x**k for x, w in zip(nodes, weights, strict=True)
                    )
                    worst = max(worst, abs(got - exact) / exact)
        STATS["laguerre_moments"] = worst
        self.assertLess(worst, 1e-12)

    def test_fails_at_degree_two_n(self) -> None:
        """Degree ``2 n`` is not integrated exactly."""
        nodes, weights = gauss_laguerre_rule(4, 2.5)
        exact = math.prod(2.5 + i for i in range(8))
        got = math.fsum(w * x**8 for x, w in zip(nodes, weights, strict=True))
        self.assertGreater(abs(got - exact) / exact, 1e-3)

    def test_matches_the_density_by_numerical_integration(self) -> None:
        """A smooth function: the 30-point rule against Simpson on the density."""
        shape = 3.2
        nodes, weights = gauss_laguerre_rule(30, shape)
        got = math.fsum(w * math.cos(x) for x, w in zip(nodes, weights, strict=True))
        n, hi = 200_000, 80.0
        h = hi / n
        norm = math.exp(-math.lgamma(shape))

        def f(x: float) -> float:
            """Return ``cos(x)`` times the gamma density."""
            if x == 0.0:
                return 0.0
            return math.cos(x) * norm * math.exp((shape - 1.0) * math.log(x) - x)

        total = f(0.0) + f(hi)
        for i in range(1, n):
            total += (4 if i % 2 else 2) * f(i * h)
        ref = total * h / 3.0
        STATS["laguerre_cos"] = abs(got - ref)
        self.assertAlmostEqual(got, ref, delta=1e-11)

    def test_refusals(self) -> None:
        """Order and shape out of range."""
        for bad in (0, 41, True, 2.0):
            with self.assertRaisesRegex(ValueError, "order"):
                gauss_laguerre_rule(bad, 1.0)  # type: ignore[arg-type]
        for bad_shape in (0.0, -1.0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                gauss_laguerre_rule(3, bad_shape)


class MixedExactness(unittest.TestCase):
    """Gamma, normal and uniform inputs: exact moments of every monomial."""

    CASES = (
        ("g-g", 2, 3, 3),
        ("g-n-u-g", 4, 2, 3),
        ("n-g-g-u-n", 5, 2, 2),
        ("g-g-g-g", 4, 3, 2),
    )

    @staticmethod
    def posteriors(name: str) -> list[object]:
        """Return the input posteriors of a case.

        Args:
            name: Dash-separated families.

        Returns:
            The posteriors.

        References:
            [EQ-MEAS-GUM-093]. No mathematical equation is evaluated.

        """
        table = {
            "g": [GammaPosterior(2.5, 0.7), GammaPosterior(1.0, 1.5)],
            "n": [NormalPosterior(0.4, 0.6), NormalPosterior(-0.3, 0.5)],
            "u": [UniformPosterior(-1.0, 2.0), UniformPosterior(0.5, 1.5)],
        }
        used = {"g": 0, "n": 0, "u": 0}
        out: list[object] = []
        for key in name.split("-"):
            out.append(table[key][used[key] % 2])
            used[key] += 1
        return out

    @staticmethod
    def moment(post: object, a: int) -> Fraction:
        """Return the exact moment of one input posterior.

        Args:
            post: The posterior with the parameters used in ``posteriors``.
            a: Exponent.

        Returns:
            ``E[X^a]``.

        References:
            [EQ-MEAS-GUM-091]. The moment is evaluated.

        """
        if isinstance(post, GammaPosterior):
            return gamma_moment(a, Fraction(post.shape), Fraction(post.scale))
        if isinstance(post, NormalPosterior):
            return normal_moment(a, Fraction(post.mean), Fraction(post.sd) ** 2)
        assert isinstance(post, UniformPosterior)
        return uniform_moment(a, Fraction(post.lower), Fraction(post.upper))

    def test_every_monomial_up_to_total_degree(self) -> None:
        """Total degree at most 2 L + 1 against exact moments, 1e-12."""
        worst = 0.0
        count = 0
        for name, d, level, _ in self.CASES:
            posts = self.posteriors(name)
            self.assertEqual(len(posts), d)
            rule = mixed_sparse_grid_rule(posts, level)  # type: ignore[arg-type]
            exact = {
                beta: math.prod(
                    (self.moment(p, a) for p, a in zip(posts, beta, strict=True)),
                    start=Fraction(1),
                )
                for degree in range(2 * level + 2)
                for beta in exponents(d, degree)
            }
            err = worst_error(rule.nodes, rule.weights, exact)
            self.assertLess(err, 1e-12, name)
            worst = max(worst, err)
            count += len(exact)
            # the next degree fails somewhere
            nxt = {
                beta: math.prod(
                    (self.moment(p, a) for p, a in zip(posts, beta, strict=True)),
                    start=Fraction(1),
                )
                for beta in exponents(d, 2 * level + 2)
            }
            self.assertGreater(worst_error(rule.nodes, rule.weights, nxt), 1e-6, name)
        STATS["mixed_monomials"] = count
        STATS["mixed_worst"] = worst

    def test_normal_and_uniform_equal_the_independent_rule(self) -> None:
        """Without gamma and t inputs the rule is that of ``sparse_grid_rule``."""
        posts = [
            NormalPosterior(0.3, 0.4),
            UniformPosterior(-1.0, 2.0),
            NormalPosterior(-0.2, 0.0),
            UniformPosterior(0.5, 0.5),
            NormalPosterior(1.0, 0.7),
        ]
        a = mixed_sparse_grid_rule(posts, 3)
        b = sparse_grid_rule(posts, 3)
        self.assertEqual(a.nodes, b.nodes)
        for u, v in zip(a.weights, b.weights, strict=True):
            self.assertAlmostEqual(u, v, delta=1e-13)
        self.assertEqual(a.terms, b.terms)

    def test_product_of_independent_gamma_inputs(self) -> None:
        """Mean and variance of ``X Y Z`` against closed forms, level 3."""
        posts = [
            GammaPosterior(2.5, 0.7),
            GammaPosterior(1.0, 1.5),
            GammaPosterior(4.0, 0.2),
        ]
        out = propagate_mixed_sparse_grid(lambda a, b, c: a * b * c, posts, 3)
        mean = math.prod(p.shape * p.scale for p in posts)
        second = math.prod(p.scale**2 * p.shape * (p.shape + 1.0) for p in posts)
        var = second - mean * mean
        STATS["gamma_product"] = max(
            abs(out.mean - mean) / mean, abs(out.variance - var) / var
        )
        self.assertLess(STATS["gamma_product"], 1e-12)

    def test_sum_of_gamma_inputs_with_a_common_scale(self) -> None:
        """The sum is gamma: mean ``sum shape * s`` and variance ``sum shape * s^2``."""
        shapes = (0.8, 2.2, 3.5, 1.0)
        posts = [GammaPosterior(a, 0.6) for a in shapes]
        out = propagate_mixed_sparse_grid(lambda *x: sum(x), posts, 1)
        self.assertAlmostEqual(out.mean, 0.6 * sum(shapes), delta=1e-13)
        self.assertAlmostEqual(out.variance, 0.36 * sum(shapes), delta=1e-13)

    def test_refusals(self) -> None:
        """Parameters, levels and input lists."""
        with self.assertRaises(ValueError):
            GammaPosterior(0.0, 1.0)
        with self.assertRaises(ValueError):
            GammaPosterior(1.0, -1.0)
        with self.assertRaises(ValueError):
            GammaPosterior(math.nan, 1.0)
        with self.assertRaises(ValueError):
            StudentTPosterior(0.0, -1.0, 5.0)
        with self.assertRaises(ValueError):
            StudentTPosterior(0.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            StudentTPosterior(math.inf, 1.0, 5.0)
        with self.assertRaisesRegex(ValueError, "level"):
            mixed_sparse_grid_rule([GammaPosterior(1.0, 1.0)], 13)
        with self.assertRaisesRegex(ValueError, "inputs"):
            mixed_sparse_grid_rule([], 2)
        with self.assertRaisesRegex(ValueError, "every input"):
            mixed_sparse_grid_rule([(1.0, 2.0)], 2)  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "latent"):
            mixed_sparse_grid_rule([StudentTPosterior(0.0, 1.0, 5.0)] * 7, 1)
        with self.assertRaisesRegex(ValueError, "finite"):
            propagate_mixed_sparse_grid(
                lambda x: math.inf, [GammaPosterior(1.0, 1.0)], 2
            )
        means, cov = make_gaussian(3)
        joint = joint_of(means, cov)
        with self.assertRaisesRegex(ValueError, "factor"):
            correlated_sparse_grid_rule(joint, 2, "lu")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "level"):
            correlated_sparse_grid_rule(joint, -1)
        with self.assertRaisesRegex(ValueError, "finite"):
            propagate_correlated_sparse_grid(lambda *x: math.nan, joint, 2)


def student_density(x: float, c: float, s: float, nu: float) -> float:
    """Return the density of ``c + s T_nu`` at ``x``.

    Args:
        x: Point.
        c: Location.
        s: Scale.
        nu: Degrees of freedom.

    Returns:
        The density.

    References:
        [EQ-MEAS-GUM-092]. The density is evaluated.

    """
    z = (x - c) / s
    log_norm = math.lgamma((nu + 1.0) / 2.0) - math.lgamma(nu / 2.0)
    return (
        math.exp(log_norm)
        / math.sqrt(nu * math.pi)
        / s
        * (1.0 + z * z / nu) ** (-(nu + 1.0) / 2.0)
    )


def simpson_expectation(
    g: object, c: float, s: float, nu: float, half_width: float = 60.0
) -> float:
    """Return ``E[g(c + s T_nu)]`` by a composite Simpson rule on the density.

    Args:
        g: Bounded function with negligible tails.
        c: Location.
        s: Scale.
        nu: Degrees of freedom.
        half_width: The integral runs over ``c +- half_width``.

    Returns:
        The integral over 200000 panels.

    References:
        [EQ-MEAS-GUM-092]. The integral is evaluated.

    """
    assert callable(g)
    n = 200_000
    lo = c - half_width
    h = 2.0 * half_width / n
    total = g(lo) * student_density(lo, c, s, nu)
    total += g(lo + n * h) * student_density(lo + n * h, c, s, nu)
    for i in range(1, n):
        x = lo + i * h
        total += (4 if i % 2 else 2) * g(x) * student_density(x, c, s, nu)
    return total * h / 3.0


class StudentT(unittest.TestCase):
    """The Student t input as a normal scale mixture over a gamma rule."""

    def test_symmetric_in_the_location(self) -> None:
        """The weights add up to one and the mean of a linear model is the location."""
        post = StudentTPosterior(0.7, 1.3, 6.0)
        for level in (1, 3, 6):
            rule = mixed_sparse_grid_rule([post], level)
            self.assertAlmostEqual(math.fsum(rule.weights), 1.0, delta=1e-13)
            out = propagate_mixed_sparse_grid(lambda x: x, [post], level)
            self.assertAlmostEqual(out.mean, 0.7, delta=1e-13)

    def test_second_moment_converges_to_the_closed_form(self) -> None:
        """``E[X^2] = nu / (nu - 2)``: the error falls with the level."""
        post = StudentTPosterior(0.0, 1.0, 30.0)
        exact = 30.0 / 28.0
        errors = []
        for level in range(2, 13, 2):
            out = propagate_mixed_sparse_grid(lambda x: x * x, [post], level)
            errors.append(abs(out.mean - exact) / exact)
        STATS["t_second_moment_levels_2_12"] = errors[-1]
        self.assertEqual(errors, sorted(errors, reverse=True))
        self.assertLess(errors[-1], 1e-6)

    def test_smooth_expectation_against_the_density_integral(self) -> None:
        """Gaussian bump, ``nu = 12``: level 10 within 1e-5 of the integral."""

        def g(x: float) -> float:
            """Return a smooth bounded function."""
            return math.exp(-0.5 * (x - 0.5) ** 2)

        ref = simpson_expectation(g, 0.3, 0.8, 12.0)
        errors = []
        for level in (4, 6, 8, 10):
            out = propagate_mixed_sparse_grid(
                g, [StudentTPosterior(0.3, 0.8, 12.0)], level
            )
            errors.append(abs(out.mean - ref))
        STATS["t_bump_nu12_level10"] = errors[-1]
        STATS["t_bump_nu12_level4"] = errors[0]
        self.assertLess(errors[-1], 1e-5)
        self.assertLess(errors[-1], errors[0])
        # a heavier tail converges more slowly, and says so
        ref5 = simpson_expectation(g, 0.3, 0.8, 5.0)
        coarse = propagate_mixed_sparse_grid(g, [StudentTPosterior(0.3, 0.8, 5.0)], 4)
        fine = propagate_mixed_sparse_grid(g, [StudentTPosterior(0.3, 0.8, 5.0)], 12)
        STATS["t_bump_nu5_level12"] = abs(fine.mean - ref5)
        self.assertLess(abs(fine.mean - ref5), abs(coarse.mean - ref5))
        self.assertLess(abs(fine.mean - ref5), 5e-4)

    def test_large_dof_approaches_the_normal_input(self) -> None:
        """At 4000 degrees of freedom the mean and variance of a smooth model."""

        def model(x: float) -> float:
            """Return a smooth function."""
            return math.sin(x) + 0.2 * x * x

        t = propagate_mixed_sparse_grid(model, [StudentTPosterior(0.4, 0.5, 4000.0)], 6)
        n = propagate_mixed_sparse_grid(model, [NormalPosterior(0.4, 0.5)], 6)
        STATS["t_to_normal"] = abs(t.mean - n.mean)
        self.assertAlmostEqual(t.mean, n.mean, delta=2e-4)
        self.assertAlmostEqual(t.variance, n.variance, delta=2e-4)

    def test_zero_scale_is_a_constant(self) -> None:
        """A zero scale leaves the location as the only value."""
        out = propagate_mixed_sparse_grid(
            lambda a, b: a * b,
            [StudentTPosterior(2.0, 0.0, 5.0), NormalPosterior(1.0, 0.5)],
            3,
        )
        self.assertAlmostEqual(out.mean, 2.0, delta=1e-13)
        self.assertAlmostEqual(out.variance, 1.0, delta=1e-12)

    def test_model_with_a_t_input_agrees_with_seeded_sampling(self) -> None:
        """A Student t, a normal and a gamma input against 200000 draws."""
        nu = 12.0
        posts = [
            StudentTPosterior(0.3, 0.8, nu),
            NormalPosterior(0.5, 0.4),
            GammaPosterior(3.0, 0.3),
        ]

        def model(a: float, b: float, c: float) -> float:
            """Return a smooth bounded-in-a function."""
            return math.exp(-0.5 * (a - 0.5) ** 2) + 0.5 * b * math.sin(c) + 0.1 * c

        out = propagate_mixed_sparse_grid(model, posts, 8)
        rng = random.Random(20261203)
        size = 200_000
        ys = []
        for _ in range(size):
            # the definition of the Student t law: z / sqrt(chi-square / nu)
            chi = rng.gammavariate(nu / 2.0, 2.0)
            a = 0.3 + 0.8 * rng.gauss(0.0, 1.0) / math.sqrt(chi / nu)
            b = rng.gauss(0.5, 0.4)
            c = rng.gammavariate(3.0, 0.3)
            ys.append(model(a, b, c))
        mean = math.fsum(ys) / size
        var = math.fsum((y - mean) ** 2 for y in ys) / (size - 1)
        m4 = math.fsum((y - mean) ** 4 for y in ys) / size
        se_mean = math.sqrt(var / size)
        se_var = math.sqrt(max(m4 - var * var, 0.0) / size)
        STATS["t_mc_z_mean"] = (out.mean - mean) / se_mean
        STATS["t_mc_z_var"] = (out.variance - var) / se_var
        STATS["t_mc_nodes"] = out.evaluations
        self.assertLessEqual(abs(STATS["t_mc_z_mean"]), 4.0)
        self.assertLessEqual(abs(STATS["t_mc_z_var"]), 4.0)
        coarse = propagate_mixed_sparse_grid(model, posts, 0)
        self.assertGreater(abs(coarse.mean - mean), 4 * se_mean)


if __name__ == "__main__":
    unittest.main()
