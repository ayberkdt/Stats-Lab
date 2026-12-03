"""Tests for the sparse-grid propagation of independent input posteriors.

The roadmap stores no fixture for this propagation, so no identifier starts
with ``FX-``. The oracles are:

* exact moments of monomials of normal and uniform inputs in rational
  arithmetic (``E[(m + s Z)^a]`` by the double-factorial formula and
  ``(b^(a+1) - a^(a+1)) / ((a + 1)(b - a))``), against which the rule is
  tested on every monomial up to the stated total degree ``2 L + 1`` and
  shown to fail at ``2 L + 2``;
* the one-dimensional Gauss rules mapped to the input scale (the rule must
  equal them in one input) and the tensor rule of
  :func:`probstat.uq.propagate_correlated_quadrature` for three inputs;
* closed forms for a linear model and for products of independent inputs;
* a seeded Monte Carlo estimate for six inputs, compared within four standard
  errors. A simulation is never an expected value.

References:
    [EQ-MEAS-GUM-084], [EQ-MEAS-GUM-085], [EQ-MEAS-GUM-074].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Sequence
from fractions import Fraction

from probstat.uq import (
    NormalPosterior,
    SparseGridOutput,
    UniformPosterior,
    gauss_hermite_rule,
    gauss_legendre_rule,
    gaussian_joint_posterior,
    propagate_correlated_quadrature,
    propagate_sparse_grid,
    sparse_grid_rule,
)

Posterior = NormalPosterior | UniformPosterior


def normal_moment(a: int, mean: Fraction, variance: Fraction) -> Fraction:
    """Return ``E[X^a]`` for ``X ~ N(mean, variance)`` exactly.

    ``E[(m + s Z)^a] = sum_(j even) C(a, j) m^(a - j) s^j (j - 1)!!``.

    Args:
        a: Exponent.
        mean: Mean.
        variance: Variance ``s^2``.

    Returns:
        The moment as a fraction.

    References:
        [EQ-MEAS-GUM-084]. The moment is evaluated (binomial expansion and
        the moments of the standard normal law).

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
        ``(b^(a+1) - a^(a+1)) / ((a + 1)(b - a))``, or ``lower^a`` for a
        degenerate interval.

    References:
        [EQ-MEAS-GUM-084]. The moment is evaluated.

    """
    if upper == lower:
        return lower**a
    return (upper ** (a + 1) - lower ** (a + 1)) / ((a + 1) * (upper - lower))


def exact_moment(post: Posterior, a: int) -> Fraction:
    """Return the exact moment ``E[X^a]`` of an input posterior.

    Args:
        post: The posterior (its parameters are exact decimals).
        a: Exponent.

    Returns:
        The moment as a fraction.

    References:
        [EQ-MEAS-GUM-084]. The moment is evaluated.

    """
    if isinstance(post, NormalPosterior):
        m = Fraction(post.mean).limit_denominator(10**6)
        s = Fraction(post.sd).limit_denominator(10**6)
        return normal_moment(a, m, s * s)
    lo = Fraction(post.lower).limit_denominator(10**6)
    hi = Fraction(post.upper).limit_denominator(10**6)
    return uniform_moment(a, lo, hi)


def compositions(total: int, parts: int) -> list[tuple[int, ...]]:
    """List the exponent tuples of nonnegative integers with a given sum.

    Args:
        total: The sum.
        parts: Number of entries.

    Returns:
        All tuples of ``parts`` nonnegative integers adding to ``total``.

    References:
        [EQ-MEAS-GUM-084]. No mathematical equation is evaluated.

    """
    if parts == 1:
        return [(total,)]
    out: list[tuple[int, ...]] = []
    for first in range(total + 1):
        out.extend((first, *rest) for rest in compositions(total - first, parts - 1))
    return out


def mixed_inputs(d: int, kind: str) -> list[Posterior]:
    """Return a list of ``d`` input posteriors with exact decimal parameters.

    Args:
        d: Number of inputs.
        kind: ``"normal"``, ``"uniform"`` or ``"mixed"``.

    Returns:
        The posteriors.

    References:
        [EQ-MEAS-GUM-084]. No mathematical equation is evaluated.

    """
    normals = [(0.3, 0.7), (-0.5, 1.1), (1.2, 0.4), (0.0, 0.9), (-0.8, 0.6), (0.6, 1.3)]
    uniforms = [
        (-1.0, 2.0),
        (0.5, 1.5),
        (-2.0, -0.5),
        (0.0, 3.0),
        (1.0, 1.2),
        (-0.7, 0.9),
    ]
    out: list[Posterior] = []
    for k in range(d):
        use_normal = kind == "normal" or (kind == "mixed" and k % 2 == 0)
        out.append(
            NormalPosterior(*normals[k])
            if use_normal
            else UniformPosterior(*uniforms[k])
        )
    return out


class OneDimensionalRules(unittest.TestCase):
    """The rule in one input is the Gauss rule of ``L + 1`` points."""

    def test_normal_input_equals_the_hermite_rule(self) -> None:
        """Nodes and weights equal the mapped Gauss-Hermite rule."""
        for level in range(0, 8):
            rule = sparse_grid_rule([NormalPosterior(1.5, 0.4)], level)
            z, w = gauss_hermite_rule(level + 1)
            self.assertEqual(len(rule.nodes), level + 1)
            for (x,), wt, zi, wi in zip(rule.nodes, rule.weights, z, w, strict=True):
                self.assertAlmostEqual(x, 1.5 + 0.4 * zi, delta=1e-13)
                self.assertAlmostEqual(wt, wi, delta=1e-13)

    def test_uniform_input_equals_the_legendre_rule(self) -> None:
        """Nodes and weights equal the mapped Gauss-Legendre rule."""
        for level in range(0, 8):
            rule = sparse_grid_rule([UniformPosterior(-1.0, 3.0)], level)
            z, w = gauss_legendre_rule(level + 1)
            pairs = sorted(zip(z, w, strict=True))
            for (x,), wt, (zi, wi) in zip(rule.nodes, rule.weights, pairs, strict=True):
                self.assertAlmostEqual(x, 1.0 + 2.0 * zi, delta=1e-13)
                self.assertAlmostEqual(wt, wi / 2.0, delta=1e-13)

    def test_three_point_legendre_rule_closed_form(self) -> None:
        """The three-point rule has nodes ``0, +-sqrt(3/5)`` and weights 4/9, 5/18."""
        rule = sparse_grid_rule([UniformPosterior(-1.0, 1.0)], 2)
        xs = [p[0] for p in rule.nodes]
        r = math.sqrt(0.6)
        for got, want in zip(xs, (-r, 0.0, r), strict=True):
            self.assertLessEqual(abs(got - want), 1e-14)
        for got, want in zip(rule.weights, (5 / 18, 4 / 9, 5 / 18), strict=True):
            self.assertLessEqual(abs(got - want), 1e-14)

    def test_propagation_equals_the_tensor_rule_in_one_input(self) -> None:
        """Mean and standard deviation equal the one-input tensor quadrature."""
        joint = gaussian_joint_posterior([0.4], uncertainties=[0.5])
        for level in (1, 2, 3, 5, 7):
            ref = propagate_correlated_quadrature(
                lambda x: math.exp(x) + x**3, joint, order=level + 1
            )
            got = propagate_sparse_grid(
                lambda x: math.exp(x) + x**3, [NormalPosterior(0.4, 0.5)], level
            )
            self.assertLessEqual(abs(got.mean - ref.mean), 1e-12 * abs(ref.mean))
            self.assertLessEqual(
                abs(got.standard_deviation - ref.standard_deviation),
                1e-12 * ref.standard_deviation,
            )


class WeightsAndSizes(unittest.TestCase):
    """Weights add up to one and the node counts are those of the construction."""

    def test_weights_sum_to_one(self) -> None:
        """The weights of every rule add up to one at 1e-12."""
        for d in (3, 4, 6):
            for level in range(0, 5):
                for kind in ("normal", "uniform", "mixed"):
                    rule = sparse_grid_rule(mixed_inputs(d, kind), level)
                    self.assertLessEqual(abs(math.fsum(rule.weights) - 1.0), 1e-12)
                    self.assertEqual(len(rule.nodes), len(set(rule.nodes)))

    def test_level_zero_is_the_point_at_the_means(self) -> None:
        """Level 0 is one node at the mean (normal) or midpoint (uniform)."""
        rule = sparse_grid_rule(mixed_inputs(5, "mixed"), 0)
        self.assertEqual(rule.nodes, ((0.3, 1.0, 1.2, 1.5, -0.8),))
        self.assertEqual(rule.weights, (1.0,))

    def test_node_counts_are_far_below_the_tensor_rule(self) -> None:
        """Six normal inputs at level 3 need 389 nodes, a tensor rule 4096."""
        rule = sparse_grid_rule([NormalPosterior(0.0, 1.0)] * 6, 3)
        self.assertEqual(len(rule.nodes), 389)
        self.assertEqual(rule.terms, 84)
        self.assertLess(len(rule.nodes), 4**6)
        rule3 = sparse_grid_rule([NormalPosterior(0.0, 1.0)] * 3, 3)
        self.assertEqual(len(rule3.nodes), 69)

    def test_degenerate_inputs_are_constants(self) -> None:
        """A zero standard deviation or a point interval is a constant."""
        out = propagate_sparse_grid(
            lambda a, b, c: a + 2 * b + c,
            [
                NormalPosterior(1.0, 0.0),
                UniformPosterior(2.0, 2.0),
                NormalPosterior(0.0, 1.0),
            ],
            3,
        )
        self.assertLessEqual(abs(out.mean - 5.0), 1e-13)
        self.assertLessEqual(abs(out.variance - 1.0), 1e-12)


class ExactnessOnEveryMonomial(unittest.TestCase):
    """Exact for total degree ``2 L + 1``, not for ``2 L + 2``."""

    CASES = [
        (1, "mixed", 5),
        (2, "mixed", 4),
        (3, "normal", 3),
        (3, "uniform", 3),
        (3, "mixed", 4),
        (4, "mixed", 3),
        (5, "mixed", 3),
        (6, "normal", 3),
        (6, "mixed", 3),
        (6, "uniform", 2),
    ]

    @staticmethod
    def _monomials(
        rule_nodes: Sequence[Sequence[float]],
        weights: Sequence[float],
        exponents: tuple[int, ...],
    ) -> float:
        """Return the rule's value for one monomial.

        Args:
            rule_nodes: The nodes.
            weights: The weights.
            exponents: The exponent of each input.

        Returns:
            ``sum_k w_k prod_j x_kj^a_j``.

        References:
            [EQ-MEAS-GUM-084]. The sum is evaluated.

        """
        return math.fsum(
            w * math.prod(x**a for x, a in zip(node, exponents, strict=True))
            for node, w in zip(rule_nodes, weights, strict=True)
        )

    def test_every_monomial_up_to_the_stated_degree_is_exact(self) -> None:
        """All monomials of total degree at most ``2 L + 1`` at 1e-12."""
        checked = 0
        worst = 0.0
        for d, kind, top in self.CASES:
            posts = mixed_inputs(d, kind)
            for level in range(0, top):
                rule = sparse_grid_rule(posts, level)
                for degree in range(0, 2 * level + 2):
                    for ex in compositions(degree, d):
                        exact = math.prod(
                            exact_moment(p, a) for p, a in zip(posts, ex, strict=True)
                        )
                        want = float(exact)
                        got = self._monomials(rule.nodes, rule.weights, ex)
                        err = abs(got - want) / max(1.0, abs(want))
                        worst = max(worst, err)
                        self.assertLessEqual(err, 1e-12, (d, kind, level, ex))
                        checked += 1
        self.assertEqual(checked, 2137)
        self.assertLess(worst, 1e-12)

    def test_the_stated_degree_is_sharp(self) -> None:
        """Some monomial of degree ``2 L + 2`` is wrong by a relative 1e-3 or more."""
        for d, kind, top in self.CASES:
            posts = mixed_inputs(d, kind)
            for level in range(0, min(top, 4)):
                rule = sparse_grid_rule(posts, level)
                worst = 0.0
                for ex in compositions(2 * level + 2, d):
                    exact = float(
                        math.prod(
                            exact_moment(p, a) for p, a in zip(posts, ex, strict=True)
                        )
                    )
                    got = self._monomials(rule.nodes, rule.weights, ex)
                    worst = max(worst, abs(got - exact) / max(1.0, abs(exact)))
                self.assertGreater(worst, 1e-3, (d, kind, level))


def poly_multiply(
    p: dict[tuple[int, ...], Fraction], q: dict[tuple[int, ...], Fraction]
) -> dict[tuple[int, ...], Fraction]:
    """Multiply two polynomials stored as exponent-tuple dictionaries.

    Args:
        p: First polynomial.
        q: Second polynomial.

    Returns:
        The product.

    References:
        [EQ-MEAS-GUM-085]. The product is evaluated.

    """
    out: dict[tuple[int, ...], Fraction] = {}
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            e = tuple(a + b for a, b in zip(e1, e2, strict=True))
            out[e] = out.get(e, Fraction(0)) + c1 * c2
    return out


def poly_expectation(
    poly: dict[tuple[int, ...], Fraction], posts: Sequence[Posterior]
) -> Fraction:
    """Return the exact expectation of a polynomial of independent inputs.

    Args:
        poly: Exponent tuple to coefficient.
        posts: The input posteriors.

    Returns:
        ``sum c_e prod_j E[X_j^e_j]``.

    References:
        [EQ-MEAS-GUM-085]. The expectation is evaluated.

    """
    total = Fraction(0)
    for e, c in poly.items():
        total += c * math.prod(
            exact_moment(p, a) for p, a in zip(posts, e, strict=True)
        )
    return total


class MomentsOfPolynomialModels(unittest.TestCase):
    """Mean and variance of polynomial models, closed forms and products."""

    def test_degree_two_model_mean_and_variance_are_exact(self) -> None:
        """A quadratic model of three mixed inputs at level 2."""
        posts = mixed_inputs(3, "mixed")
        model = {
            (2, 0, 0): Fraction(1),
            (1, 1, 0): Fraction(3, 2),
            (0, 0, 1): Fraction(-2),
            (0, 0, 0): Fraction(5),
        }
        square = poly_multiply(model, model)
        mean = poly_expectation(model, posts)
        var = poly_expectation(square, posts) - mean * mean
        out = propagate_sparse_grid(
            lambda a, b, c: a * a + 1.5 * a * b - 2.0 * c + 5.0, posts, 2
        )
        self.assertLessEqual(abs(out.mean - float(mean)), 1e-12 * abs(float(mean)))
        self.assertLessEqual(abs(out.variance - float(var)), 1e-11 * float(var))
        self.assertAlmostEqual(
            out.standard_deviation, math.sqrt(float(var)), delta=1e-11
        )

    def test_linear_model_matches_the_law_of_propagation(self) -> None:
        """Mean ``c0 + c.m`` and variance ``sum c^2 v`` for 3 to 6 inputs."""
        coefficients = [1.5, -0.7, 2.0, 0.4, -1.1, 0.9]
        for d in (3, 4, 5, 6):
            for kind in ("normal", "uniform", "mixed"):
                posts = mixed_inputs(d, kind)
                means = []
                variances = []
                for p in posts:
                    if isinstance(p, NormalPosterior):
                        means.append(p.mean)
                        variances.append(p.sd**2)
                    else:
                        means.append(0.5 * (p.lower + p.upper))
                        variances.append((p.upper - p.lower) ** 2 / 12.0)
                c = coefficients[:d]
                want_mean = 3.0 + math.fsum(
                    a * m for a, m in zip(c, means, strict=True)
                )
                want_var = math.fsum(
                    a * a * v for a, v in zip(c, variances, strict=True)
                )
                for level in (1, 2, 3):
                    out = propagate_sparse_grid(
                        lambda *x, c=c: (
                            3.0 + math.fsum(a * v for a, v in zip(c, x, strict=True))
                        ),
                        posts,
                        level,
                    )
                    self.assertLessEqual(
                        abs(out.mean - want_mean), 1e-12 * max(1.0, abs(want_mean))
                    )
                    self.assertLessEqual(abs(out.variance - want_var), 1e-12 * want_var)

    def test_product_of_independent_inputs_has_the_closed_form_moments(self) -> None:
        """Mean ``prod m`` and variance ``prod (m^2 + v) - prod m^2``."""
        for d, level in ((3, 3), (3, 4), (4, 4)):
            posts = mixed_inputs(d, "mixed")
            second = [exact_moment(p, 2) for p in posts]
            first = [exact_moment(p, 1) for p in posts]
            want_mean = float(math.prod(first))
            want_var = float(math.prod(second) - math.prod(first) ** 2)
            out = propagate_sparse_grid(lambda *x: math.prod(x), posts, level)
            self.assertLessEqual(
                abs(out.mean - want_mean), 1e-12 * max(1.0, abs(want_mean))
            )
            self.assertLessEqual(abs(out.variance - want_var), 1e-11 * want_var)
        short = propagate_sparse_grid(
            lambda *x: math.prod(x), mixed_inputs(4, "mixed"), 3
        )
        want = float(
            math.prod(exact_moment(p, 2) for p in mixed_inputs(4, "mixed"))
            - math.prod(exact_moment(p, 1) for p in mixed_inputs(4, "mixed")) ** 2
        )
        self.assertGreater(abs(short.variance - want), 1e-3 * want)


def smooth_model(a: float, b: float, c: float) -> float:
    """Return a smooth nonlinear model of three inputs.

    Args:
        a: First input.
        b: Second input.
        c: Third input.

    Returns:
        ``exp(0.4 a) (1 + b^2) / (2 + sin c) + a c``.

    References:
        [EQ-MEAS-GUM-085]. The model is evaluated.

    """
    return math.exp(0.4 * a) * (1.0 + b * b) / (2.0 + math.sin(c)) + a * c


def tensor_rule(
    posts: Sequence[Posterior], order: int
) -> list[tuple[tuple[float, ...], float]]:
    """Return the full tensor rule of independent normal and uniform inputs.

    Args:
        posts: The input posteriors.
        order: Gauss points per input.

    Returns:
        Pairs of a node and its weight, from the library's one-dimensional
        rules only (no sparse construction).

    References:
        [EQ-MEAS-GUM-084], [EQ-MEAS-GUM-074]. The rule is evaluated.

    """
    per_input = []
    for p in posts:
        if isinstance(p, NormalPosterior):
            z, w = gauss_hermite_rule(order)
            per_input.append(
                [(p.mean + p.sd * a, b) for a, b in zip(z, w, strict=True)]
            )
        else:
            z, w = gauss_legendre_rule(order)
            mid, half = 0.5 * (p.lower + p.upper), 0.5 * (p.upper - p.lower)
            per_input.append(
                [(mid + half * a, b / 2.0) for a, b in zip(z, w, strict=True)]
            )
    out = []
    for combo in itertools.product(*per_input):
        out.append((tuple(c[0] for c in combo), math.prod(c[1] for c in combo)))
    return out


class AgainstTheTensorRule(unittest.TestCase):
    """Three inputs: the sparse grid converges to the tensor quadrature."""

    def test_three_normal_inputs_converge_to_the_library_tensor_rule(self) -> None:
        """Differences from ``propagate_correlated_quadrature`` shrink with level."""
        joint = gaussian_joint_posterior(
            [0.3, -0.2, 0.5], uncertainties=[0.25, 0.3, 0.2]
        )
        ref = propagate_correlated_quadrature(smooth_model, joint, order=14)
        posts = [
            NormalPosterior(0.3, 0.25),
            NormalPosterior(-0.2, 0.3),
            NormalPosterior(0.5, 0.2),
        ]
        previous = math.inf
        errors = []
        for level in (1, 2, 3, 4, 5, 6, 7):
            out = propagate_sparse_grid(smooth_model, posts, level)
            err = max(
                abs(out.mean - ref.mean) / abs(ref.mean),
                abs(out.standard_deviation - ref.standard_deviation)
                / ref.standard_deviation,
            )
            errors.append(err)
            self.assertLess(err, previous)
            previous = err
        self.assertLess(errors[3], 1e-6)
        self.assertLess(errors[-1], 1e-9)

    def test_three_mixed_inputs_converge_to_the_product_rule(self) -> None:
        """Normal and uniform inputs against a tensor rule built in the test."""
        posts: list[Posterior] = [
            NormalPosterior(0.3, 0.25),
            UniformPosterior(-0.6, 0.4),
            NormalPosterior(0.5, 0.2),
        ]
        rule = tensor_rule(posts, 12)
        ys = [smooth_model(*x) for x, _ in rule]
        ws = [w for _, w in rule]
        mean = math.fsum(w * y for w, y in zip(ws, ys, strict=True))
        var = math.fsum(w * (y - mean) ** 2 for w, y in zip(ws, ys, strict=True))
        out = propagate_sparse_grid(smooth_model, posts, 7)
        self.assertLessEqual(abs(out.mean - mean), 1e-9 * abs(mean))
        self.assertLessEqual(abs(out.variance - var), 1e-8 * var)
        low = propagate_sparse_grid(smooth_model, posts, 2)
        self.assertGreater(abs(low.mean - mean), 1e-8 * abs(mean))

    def test_node_counts_against_the_tensor_rule_of_the_same_exactness(self) -> None:
        """Fewer nodes than ``(L + 1)^d`` from four inputs, more for three at L >= 3."""
        for d in (4, 5, 6):
            for level in range(1, 6):
                rule = sparse_grid_rule([NormalPosterior(0.0, 1.0)] * d, level)
                self.assertLess(len(rule.nodes), (level + 1) ** d, (d, level))
        counts = [
            len(sparse_grid_rule([NormalPosterior(0.0, 1.0)] * 3, k).nodes)
            for k in range(1, 6)
        ]
        self.assertEqual(counts, [7, 25, 69, 165, 351])
        self.assertEqual([(k + 1) ** 3 for k in range(1, 6)], [8, 27, 64, 125, 216])
        # three inputs: smaller only at levels 1 and 2, larger from level 3 on
        self.assertTrue(
            all(a < (k + 1) ** 3 for k, a in zip((1, 2), counts, strict=False))
        )
        self.assertTrue(
            all(a > (k + 1) ** 3 for k, a in zip((3, 4, 5), counts[2:], strict=True))
        )


def six_input_model(
    a: float, b: float, c: float, d: float, e: float, f: float
) -> float:
    """Return a smooth nonlinear model of six inputs.

    Args:
        a: First input.
        b: Second input.
        c: Third input.
        d: Fourth input.
        e: Fifth input.
        f: Sixth input.

    Returns:
        ``exp(0.2 a) + b c + sin(d) e / (1 + 0.2 f^2)``.

    References:
        [EQ-MEAS-GUM-085]. The model is evaluated.

    """
    return math.exp(0.2 * a) + b * c + math.sin(d) * e / (1.0 + 0.2 * f * f)


class AgainstMonteCarlo(unittest.TestCase):
    """Six inputs: the sparse grid against seeded sampling."""

    def test_six_inputs_agree_with_seeded_sampling(self) -> None:
        """Mean and variance within four Monte Carlo standard errors."""
        posts = mixed_inputs(6, "mixed")
        out = propagate_sparse_grid(six_input_model, posts, 5)
        rng = random.Random(20261203)
        size = 120_000
        ys = []
        for _ in range(size):
            x = [
                rng.gauss(p.mean, p.sd)
                if isinstance(p, NormalPosterior)
                else rng.uniform(p.lower, p.upper)
                for p in posts
            ]
            ys.append(six_input_model(*x))
        mean = math.fsum(ys) / size
        var = math.fsum((y - mean) ** 2 for y in ys) / (size - 1)
        m4 = math.fsum((y - mean) ** 4 for y in ys) / size
        se_mean = math.sqrt(var / size)
        se_var = math.sqrt(max(m4 - var * var, 0.0) / size)
        self.assertLessEqual(abs(out.mean - mean), 4 * se_mean)
        self.assertLessEqual(abs(out.variance - var), 4 * se_var)
        self.assertLess(out.evaluations, 5000)
        # a coarse level differs from the sampled mean by more than the error
        coarse = propagate_sparse_grid(six_input_model, posts, 0)
        self.assertGreater(abs(coarse.mean - mean), 4 * se_mean)

    def test_levels_converge_for_six_inputs(self) -> None:
        """Successive levels approach a stable value."""
        posts = mixed_inputs(6, "mixed")
        values = [
            propagate_sparse_grid(six_input_model, posts, k) for k in (3, 4, 5, 6)
        ]
        diffs = [abs(b.mean - a.mean) for a, b in itertools.pairwise(values)]
        self.assertLess(diffs[-1], diffs[0])
        self.assertLess(diffs[-1], 1e-4)


class Errors(unittest.TestCase):
    """Inputs that must be refused."""

    def test_invalid_arguments_are_refused(self) -> None:
        """Levels, input lists, posteriors and model values."""
        post = NormalPosterior(0.0, 1.0)
        with self.assertRaisesRegex(ValueError, "level"):
            sparse_grid_rule([post], -1)
        with self.assertRaisesRegex(ValueError, "level"):
            sparse_grid_rule([post], 13)
        with self.assertRaisesRegex(ValueError, "level"):
            sparse_grid_rule([post], True)
        with self.assertRaisesRegex(ValueError, "inputs"):
            sparse_grid_rule([], 1)
        with self.assertRaisesRegex(ValueError, "inputs"):
            sparse_grid_rule([post] * 11, 1)
        with self.assertRaisesRegex(ValueError, "NormalPosterior"):
            sparse_grid_rule([(0.0, 1.0)], 1)  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "nodes"):
            sparse_grid_rule([post] * 10, 12)
        with self.assertRaisesRegex(ValueError, "sd"):
            NormalPosterior(0.0, -1.0)
        with self.assertRaisesRegex(ValueError, "upper"):
            UniformPosterior(1.0, 0.0)
        with self.assertRaisesRegex(ValueError, "mean"):
            NormalPosterior(math.nan, 1.0)
        with self.assertRaisesRegex(ValueError, "finite"):
            propagate_sparse_grid(lambda x: math.inf, [post], 2)
        with self.assertRaisesRegex(ValueError, "finite"):
            propagate_sparse_grid(lambda x: math.nan, [post], 2)
        with self.assertRaisesRegex(ValueError, "finite"):
            propagate_sparse_grid(lambda x: True, [post], 2)  # type: ignore[arg-type,return-value]

    def test_output_is_a_dataclass_with_the_level(self) -> None:
        """The record carries level, counts and the weight norm."""
        out = propagate_sparse_grid(
            lambda a, b: a + b, [NormalPosterior(0.0, 1.0)] * 2, 2
        )
        self.assertIsInstance(out, SparseGridOutput)
        self.assertEqual(out.level, 2)
        self.assertGreaterEqual(out.weight_l1, 1.0 - 1e-12)
        self.assertEqual(out.terms, 5)
        self.assertGreater(out.evaluations, 0)

    def test_a_poorly_resolved_model_can_have_negative_variance(self) -> None:
        """A negative weighted variance is reported as NaN, never clipped."""
        posts = [NormalPosterior(0.0, 1.0)] * 3
        rule = sparse_grid_rule(posts, 3)
        self.assertTrue(any(w < 0.0 for w in rule.weights))
        found = False
        for k in range(1, 40):
            out = propagate_sparse_grid(
                lambda a, b, c, k=k: (
                    math.cos(k * a) * math.cos(k * b) + math.sin(k * c)
                ),
                posts,
                3,
            )
            if out.variance < 0.0:
                found = True
                self.assertTrue(math.isnan(out.standard_deviation))
                break
        self.assertTrue(found)


if __name__ == "__main__":
    unittest.main()
