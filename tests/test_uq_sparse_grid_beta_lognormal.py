"""Tests for the sparse grid of beta and lognormal input posteriors.

The roadmap stores no fixture for this propagation, so no identifier starts
with ``FX-``. The oracles are:

* the recurrence coefficients of the monic beta polynomials computed from the
  exact moments by the Stieltjes procedure in rational arithmetic, a route
  that shares nothing with the closed forms of
  :func:`probstat.uq.beta_recurrence`;
* the exact moments ``prod_(i < r) (alpha + i) / (alpha + beta + i)`` of the
  beta law (and the normal, gamma and uniform moments for the mixed cases) in
  rational arithmetic;
* closed forms for polynomial models (expansion of the model and its square
  in monomials, then exact moments of each monomial);
* the existing uniform rule of :func:`probstat.uq.sparse_grid_rule` for a beta
  law with shapes ``(1, 1)``;
* the lognormal moments ``exp(r m + r^2 s^2 / 2)`` and the Gaussian moments of
  powers of the log;
* seeded Monte Carlo for a non-linear model of four inputs, compared within
  four standard errors. A simulation is never an expected value.

References:
    [EQ-MEAS-GUM-130], [EQ-MEAS-GUM-131], [EQ-MEAS-GUM-132].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction
from itertools import product

from probstat.uq import (
    BetaPosterior,
    GammaPosterior,
    LognormalPosterior,
    NormalPosterior,
    StudentTPosterior,
    UniformPosterior,
    beta_gauss_rule,
    beta_lognormal_sparse_grid_rule,
    beta_recurrence,
    beta_rule_moment_error,
    propagate_beta_lognormal_sparse_grid,
    propagate_sparse_grid,
    sparse_grid_rule,
)

Poly = dict[tuple[int, ...], Fraction]


def beta_moments(alpha: Fraction, beta: Fraction, order: int) -> list[Fraction]:
    """Return the exact moments of ``Beta(alpha, beta)`` on ``[0, 1]``.

    Args:
        alpha: First shape.
        beta: Second shape.
        order: Highest moment.

    Returns:
        ``[E U^0, ..., E U^order]`` from the recursion
        ``E U^(r+1) = E U^r (alpha + r) / (alpha + beta + r)``.

    References:
        [EQ-MEAS-GUM-130]. No mathematical equation is evaluated.

    """
    out = [Fraction(1)]
    for r in range(order):
        out.append(out[-1] * (alpha + r) / (alpha + beta + r))
    return out


def stieltjes(
    moments: list[Fraction], count: int
) -> tuple[list[Fraction], list[Fraction]]:
    """Compute the monic recurrence coefficients from exact moments.

    Args:
        moments: ``[m_0, ..., m_(2 count)]`` of a probability law.
        count: Number of diagonal coefficients.

    Returns:
        ``(a, c)`` with ``x p_k = p_(k+1) + a_k p_k + c_k p_(k-1)`` for
        ``k < count`` (``c_0`` is zero) by the Stieltjes procedure on
        coefficient lists.

    References:
        [EQ-MEAS-GUM-130]. No mathematical equation is evaluated.

    """

    def inner(p: list[Fraction], q: list[Fraction], shift: int) -> Fraction:
        total = Fraction(0)
        for i, pi in enumerate(p):
            for j, qj in enumerate(q):
                total += pi * qj * moments[i + j + shift]
        return total

    prev: list[Fraction] = []
    cur = [Fraction(1)]
    a: list[Fraction] = []
    c: list[Fraction] = [Fraction(0)]
    norm_prev = Fraction(1)
    for k in range(count):
        norm = inner(cur, cur, 0)
        if k:
            c.append(norm / norm_prev)
        a.append(inner(cur, cur, 1) / norm)
        shifted = [Fraction(0), *cur]
        nxt = [
            shifted[i]
            - a[k] * (cur[i] if i < len(cur) else 0)
            - (c[k] * prev[i] if k and i < len(prev) else 0)
            for i in range(len(shifted))
        ]
        prev, cur, norm_prev = cur, nxt, norm
    return a, c


def monomial_moment(post: object, r: int) -> Fraction:
    """Return the exact moment ``E[X^r]`` of an input posterior.

    Args:
        post: A beta, normal, gamma or uniform posterior with dyadic
            parameters (exactly representable floats).
        r: Power.

    Returns:
        The moment as a fraction.

    References:
        [EQ-MEAS-GUM-130], [EQ-MEAS-GUM-132]. No mathematical equation is
        evaluated.

    """
    if isinstance(post, BetaPosterior):
        lo, width = Fraction(post.lower), Fraction(post.upper) - Fraction(post.lower)
        mom = beta_moments(Fraction(post.alpha), Fraction(post.beta), r)
        return sum(
            (math.comb(r, j) * lo ** (r - j) * width**j * mom[j] for j in range(r + 1)),
            Fraction(0),
        )
    if isinstance(post, NormalPosterior):
        m, s2 = Fraction(post.mean), Fraction(post.sd) ** 2
        total = Fraction(0)
        for j in range(0, r + 1, 2):
            double_factorial = math.prod(range(j - 1, 0, -2))
            total += math.comb(r, j) * m ** (r - j) * s2 ** (j // 2) * double_factorial
        return total
    if isinstance(post, GammaPosterior):
        out = Fraction(Fraction(post.scale) ** r)
        for i in range(r):
            out *= Fraction(post.shape) + i
        return out
    if isinstance(post, UniformPosterior):
        lo, hi = Fraction(post.lower), Fraction(post.upper)
        return (hi ** (r + 1) - lo ** (r + 1)) / ((r + 1) * (hi - lo))
    raise TypeError("unsupported input")


def poly_mul(p: Poly, q: Poly) -> Poly:
    """Multiply two polynomials stored as exponent-tuple dictionaries.

    Args:
        p: First polynomial.
        q: Second polynomial.

    Returns:
        The product.

    References:
        [EQ-MEAS-GUM-132]. No mathematical equation is evaluated.

    """
    out: Poly = {}
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            key = tuple(a + b for a, b in zip(e1, e2, strict=True))
            out[key] = out.get(key, Fraction(0)) + c1 * c2
    return out


def poly_mean(p: Poly, posts: list[object]) -> Fraction:
    """Return ``E[p(X)]`` for independent inputs.

    Args:
        p: Polynomial.
        posts: One posterior per variable.

    Returns:
        The exact mean.

    References:
        [EQ-MEAS-GUM-132]. No mathematical equation is evaluated.

    """
    total = Fraction(0)
    for exps, coef in p.items():
        term = coef
        for post, e in zip(posts, exps, strict=True):
            term *= monomial_moment(post, e)
        total += term
    return total


def poly_eval(p: Poly, *x: float) -> float:
    """Evaluate a polynomial at a float point.

    Args:
        p: Polynomial.
        *x: The point.

    Returns:
        The value (coefficients converted to float).

    References:
        [EQ-MEAS-GUM-132]. No mathematical equation is evaluated.

    """
    total = 0.0
    for exps, coef in p.items():
        term = float(coef)
        for xi, e in zip(x, exps, strict=True):
            term *= xi**e
        total += term
    return total


def exponents(d: int, degree: int) -> list[tuple[int, ...]]:
    """List the exponent tuples of ``d`` variables with a given total degree.

    Args:
        d: Number of variables.
        degree: Total degree.

    Returns:
        All tuples of non-negative integers of length ``d`` adding up to
        ``degree``.

    References:
        [EQ-MEAS-GUM-132]. No mathematical equation is evaluated.

    """
    if d == 1:
        return [(degree,)]
    return [
        (first, *rest)
        for first in range(degree + 1)
        for rest in exponents(d - 1, degree - first)
    ]


def rule_integral(
    nodes: tuple[tuple[float, ...], ...],
    weights: tuple[float, ...],
    exps: tuple[int, ...],
) -> float:
    """Integrate a monomial with a multi-dimensional rule.

    Args:
        nodes: The nodes.
        weights: The weights.
        exps: Exponent of each coordinate.

    Returns:
        ``sum_i w_i prod_j x_ij^e_j`` summed with ``math.fsum``.

    References:
        [EQ-MEAS-GUM-132]. No mathematical equation is evaluated.

    """
    return math.fsum(
        w * math.prod(xj**e for xj, e in zip(x, exps, strict=True))
        for x, w in zip(nodes, weights, strict=True)
    )


class BetaRuleTests(unittest.TestCase):
    """The one-dimensional beta rule (EQ-MEAS-GUM-130)."""

    SHAPES = (
        (1.0, 1.0),
        (2.0, 3.0),
        (0.5, 0.5),
        (2.5, 1.75),
        (5.25, 0.75),
        (12.0, 7.5),
    )

    def test_recurrence_matches_stieltjes_on_exact_moments(self) -> None:
        """Closed-form coefficients equal the rational Stieltjes ones (1e-13).

        A wrong constant in any of the three branches (``k = 0``, ``k = 1``,
        ``k >= 2``) of the recurrence would break this at some shape pair.
        """
        count = 9
        for alpha, beta in self.SHAPES:
            moments = beta_moments(Fraction(alpha), Fraction(beta), 2 * count)
            a_exact, c_exact = stieltjes(moments, count)
            a, c = beta_recurrence(count, alpha, beta)
            self.assertEqual(len(a), count)
            self.assertEqual(len(c), count - 1)
            for k in range(count):
                self.assertAlmostEqual(
                    a[k] / float(a_exact[k]), 1.0, delta=1e-13, msg=f"a_{k}"
                )
            for k in range(1, count):
                self.assertAlmostEqual(
                    c[k - 1] / float(c_exact[k]), 1.0, delta=1e-13, msg=f"c_{k}"
                )

    def test_rule_integrates_every_monomial_to_degree_2n_minus_1(self) -> None:
        """Every monomial of degree <= 2 n - 1 is exact (1e-12), 2 n is not (n <= 5).

        Compared with the exact rational moments; the degree ``2 n`` check
        (relative error above 1e-8, measured minimum 1.2e-7 at n = 5) fails
        if the rule were accidentally exact for one more degree. For
        ``n >= 8`` the degree-``2 n`` error is itself near 1e-9 to 1e-15 and
        is not asserted.
        """
        for alpha, beta in self.SHAPES:
            for n in (1, 2, 3, 5, 8, 13):
                nodes, weights = beta_gauss_rule(n, alpha, beta)
                self.assertEqual(len(nodes), n)
                mom = beta_moments(Fraction(alpha), Fraction(beta), 2 * n)
                for r in range(2 * n):
                    got = math.fsum(
                        w * x**r for x, w in zip(nodes, weights, strict=True)
                    )
                    want = float(mom[r])
                    self.assertAlmostEqual(got / want, 1.0, delta=1e-12)
                beyond = math.fsum(
                    w * x ** (2 * n) for x, w in zip(nodes, weights, strict=True)
                )
                if n <= 5:
                    self.assertGreater(abs(beyond / float(mom[2 * n]) - 1.0), 1e-8)

    def test_nodes_and_weights_are_a_probability_rule(self) -> None:
        """Nodes ascend inside (0, 1), weights are positive and add up to one."""
        for alpha, beta in self.SHAPES:
            nodes, weights = beta_gauss_rule(10, alpha, beta)
            self.assertTrue(all(0.0 < x < 1.0 for x in nodes))
            self.assertTrue(all(b > a for a, b in zip(nodes, nodes[1:], strict=False)))
            self.assertTrue(all(w > 0.0 for w in weights))
            self.assertAlmostEqual(math.fsum(weights), 1.0, delta=1e-14)

    def test_two_point_rule_of_the_uniform_law(self) -> None:
        """Beta(1, 1) with two nodes is 1/2 -+ sqrt(3)/6 with weights 1/2 (1e-14)."""
        nodes, weights = beta_gauss_rule(2, 1.0, 1.0)
        h = math.sqrt(3.0) / 6.0
        self.assertAlmostEqual(nodes[0], 0.5 - h, delta=1e-14)
        self.assertAlmostEqual(nodes[1], 0.5 + h, delta=1e-14)
        self.assertAlmostEqual(weights[0], 0.5, delta=1e-14)

    def test_mirror_symmetry_of_swapped_shapes(self) -> None:
        """Swapping the shapes mirrors the nodes about 1/2 (1e-13)."""
        n1, w1 = beta_gauss_rule(7, 2.5, 1.75)
        n2, w2 = beta_gauss_rule(7, 1.75, 2.5)
        for k in range(7):
            self.assertAlmostEqual(n1[k], 1.0 - n2[6 - k], delta=1e-13)
            self.assertAlmostEqual(w1[k], w2[6 - k], delta=1e-13)

    def test_beta_one_one_equals_the_uniform_rule_in_one_dimension(self) -> None:
        """The (L + 1)-point rule of Beta(1, 1) is the Gauss-Legendre rule (1e-13)."""
        for level in range(0, 7):
            beta_rule = beta_lognormal_sparse_grid_rule(
                [BetaPosterior(1, 1, -2, 3)], level
            )
            uniform = sparse_grid_rule([UniformPosterior(-2, 3)], level)
            self.assertEqual(len(beta_rule.nodes), len(uniform.nodes))
            for p, q in zip(beta_rule.nodes, uniform.nodes, strict=True):
                self.assertAlmostEqual(p[0], q[0], delta=1e-13)
            for p, q in zip(beta_rule.weights, uniform.weights, strict=True):
                self.assertAlmostEqual(p, q, delta=1e-13)

    def test_accuracy_diagnostic_inside_the_accepted_range(self) -> None:
        """Moment and variance errors stay below 1e-9 at corners of the range.

        The measured maxima over the full grid are 6.9e-12 and 1.9e-10; the
        window is one decade looser. It is a guard on the accepted range only
        (a regression that makes the rule inaccurate at a corner), not a check
        of the form of the recurrence, whose accuracy is checked by the
        Stieltjes comparison above; swapping the recurrence to the form
        ``k + alpha - 1`` leaves the worst corner error at 1.9e-10, inside the
        window.
        """
        for n in (3, 10, 40):
            for alpha, beta in product((1e-3, 1.0, 1e5), repeat=2):
                raw, central = beta_rule_moment_error(n, alpha, beta)
                self.assertLess(raw, 1e-9, msg=f"{n} {alpha} {beta}")
                self.assertLess(central, 1e-9, msg=f"{n} {alpha} {beta}")

    def test_refusals(self) -> None:
        """Shapes outside (positive, finite, 1e-3 to 1e5) and bad orders raise."""
        for bad in (0.0, -1.0, math.nan, math.inf, 1e-4, 2e5, True):
            with self.assertRaises((ValueError, TypeError)):
                beta_gauss_rule(3, bad, 1.0)  # type: ignore[arg-type]
            with self.assertRaises((ValueError, TypeError)):
                beta_gauss_rule(3, 1.0, bad)  # type: ignore[arg-type]
            with self.assertRaises((ValueError, TypeError)):
                BetaPosterior(bad, 1.0)  # type: ignore[arg-type]
        for order in (0, 41, -1, 2.0, True):
            with self.assertRaises(ValueError):
                beta_gauss_rule(order, 1.0, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BetaPosterior(1.0, 1.0, 2.0, 1.0)
        with self.assertRaises(ValueError):
            LognormalPosterior(0.0, -0.1)
        with self.assertRaises(ValueError):
            LognormalPosterior(math.nan, 0.1)


class BetaPropagationTests(unittest.TestCase):
    """Polynomial models in beta inputs (EQ-MEAS-GUM-132)."""

    def test_cubic_model_of_three_beta_inputs_matches_closed_forms(self) -> None:
        """Mean exact from level 1, variance from level 3 (1e-12), not below.

        The model ``1 + 2 x1 x2 - x3^2 + x1 x2 x3`` has degree 3: the mean
        needs ``2 L + 1 >= 3``; its square has degree 6 so the variance needs
        ``2 L + 1 >= 6``, i.e. level 3. At level 1 the variance must be
        wrong (the window would catch a rule that is exact for too few or too
        many degrees).
        """
        posts = [
            BetaPosterior(2.0, 3.0, 0.0, 2.0),
            BetaPosterior(0.5, 1.5, -1.0, 1.0),
            BetaPosterior(4.0, 1.25, 1.0, 5.0),
        ]
        model: Poly = {
            (0, 0, 0): Fraction(1),
            (1, 1, 0): Fraction(2),
            (0, 0, 2): Fraction(-1),
            (1, 1, 1): Fraction(1),
        }
        mean = poly_mean(model, posts)
        var = poly_mean(poly_mul(model, model), posts) - mean * mean

        def f(a: float, b: float, c: float) -> float:
            return poly_eval(model, a, b, c)

        for level in (1, 2, 3, 4):
            out = propagate_beta_lognormal_sparse_grid(f, posts, level)
            self.assertAlmostEqual(out.mean / float(mean), 1.0, delta=1e-12)
        for level in (3, 4):
            out = propagate_beta_lognormal_sparse_grid(f, posts, level)
            self.assertAlmostEqual(out.variance / float(var), 1.0, delta=1e-12)
        low = propagate_beta_lognormal_sparse_grid(f, posts, 1)
        self.assertGreater(abs(low.variance / float(var) - 1.0), 1e-3)

    def test_every_monomial_of_the_mixed_rule_up_to_degree_2l_plus_1(self) -> None:
        """Beta, normal, gamma and uniform inputs: all monomials exact (1e-12).

        Cases of two to four inputs at levels 2 and 3 against exact moments;
        degree ``2 L + 2`` is not exact for at least one monomial.
        """
        cases = [
            ([BetaPosterior(2.0, 3.0, 0.0, 2.0), NormalPosterior(0.5, 0.25)], 3),
            (
                [
                    BetaPosterior(0.5, 2.5, -1.0, 3.0),
                    GammaPosterior(2.5, 0.5),
                    UniformPosterior(-1.0, 2.0),
                ],
                2,
            ),
            (
                [
                    BetaPosterior(1.5, 1.5, 0.0, 1.0),
                    BetaPosterior(3.0, 0.75, 2.0, 4.0),
                    NormalPosterior(-1.0, 0.5),
                    GammaPosterior(3.0, 0.25),
                ],
                2,
            ),
        ]
        for posts, level in cases:
            rule = beta_lognormal_sparse_grid_rule(posts, level)
            self.assertAlmostEqual(math.fsum(rule.weights), 1.0, delta=1e-13)
            d = len(posts)
            for degree in range(2 * level + 2):
                for exps in exponents(d, degree):
                    want = math.prod(
                        monomial_moment(p, e) for p, e in zip(posts, exps, strict=True)
                    )
                    got = rule_integral(rule.nodes, rule.weights, exps)
                    scale = max(abs(float(want)), 1.0)
                    self.assertLess(abs(got - float(want)) / scale, 1e-12)
            worst = 0.0
            for exps in exponents(d, 2 * level + 2):
                want = math.prod(
                    monomial_moment(p, e) for p, e in zip(posts, exps, strict=True)
                )
                got = rule_integral(rule.nodes, rule.weights, exps)
                worst = max(worst, abs(got - float(want)) / max(abs(float(want)), 1.0))
            self.assertGreater(worst, 1e-6)

    def test_product_of_a_beta_a_normal_and_a_gamma_input(self) -> None:
        """Mean and variance of x1 x2 x3 from independence (1e-12) at level 3."""
        b = BetaPosterior(2.0, 5.0, 0.0, 2.0)
        n = NormalPosterior(1.5, 0.5)
        g = GammaPosterior(3.0, 0.5)
        out = propagate_beta_lognormal_sparse_grid(
            lambda x, y, z: x * y * z, [b, n, g], 3
        )
        mean = [monomial_moment(p, 1) for p in (b, n, g)]
        sec = [monomial_moment(p, 2) for p in (b, n, g)]
        want_mean = float(mean[0] * mean[1] * mean[2])
        want_var = float(sec[0] * sec[1] * sec[2] - (mean[0] * mean[1] * mean[2]) ** 2)
        self.assertAlmostEqual(out.mean / want_mean, 1.0, delta=1e-12)
        self.assertAlmostEqual(out.variance / want_var, 1.0, delta=1e-12)

    def test_beta_one_one_equals_uniform_for_four_inputs(self) -> None:
        """Beta(1, 1) inputs reproduce the uniform sparse grid (1e-12), levels 2, 3.

        A non-polynomial model of four inputs; the beta inputs carry the same
        end points as the uniform ones.
        """
        ends = [(0.0, 1.0), (-1.0, 2.0), (2.0, 3.5), (0.5, 0.75)]

        def f(a: float, b: float, c: float, d: float) -> float:
            return math.exp(0.3 * a - 0.2 * b) * math.cos(c) + math.sqrt(1.0 + d * d)

        for level in (2, 3):
            beta = propagate_beta_lognormal_sparse_grid(
                f, [BetaPosterior(1, 1, lo, hi) for lo, hi in ends], level
            )
            uniform = propagate_sparse_grid(
                f, [UniformPosterior(lo, hi) for lo, hi in ends], level
            )
            self.assertEqual(beta.evaluations, uniform.evaluations)
            self.assertAlmostEqual(beta.mean, uniform.mean, delta=1e-12)
            self.assertAlmostEqual(beta.variance, uniform.variance, delta=1e-12)

    def test_zero_width_beta_is_a_constant(self) -> None:
        """A beta input with equal ends is the constant (mean exact)."""
        out = propagate_beta_lognormal_sparse_grid(
            lambda a, b: a + 2.0 * b,
            [BetaPosterior(2.0, 2.0, 3.0, 3.0), NormalPosterior(1.0, 0.0)],
            2,
        )
        self.assertAlmostEqual(out.mean, 5.0, delta=1e-13)
        self.assertAlmostEqual(out.variance, 0.0, delta=1e-12)


class LognormalTests(unittest.TestCase):
    """Lognormal inputs (EQ-MEAS-GUM-131)."""

    M = 0.3

    def test_moment_errors_fall_with_the_level_and_grow_with_r_s(self) -> None:
        """E[X^r] against exp(r m + r^2 s^2 / 2): the measured error by level.

        Relative errors at levels 0 to 8 for ``r s`` = 0.5 (``r = 1``,
        ``s = 0.5``) and ``r s`` = 1.0 and 2.0 (``r`` = 2 and 4 with
        ``s = 0.5``) are asserted to fall strictly with the level and to be
        larger for the larger ``r s`` at every level; the level-8 values are
        bounded just above the measured ones (1.5e-16, 4.4e-11, 5.2e-6).
        """
        s = 0.5
        errors: dict[int, list[float]] = {}
        for r in (1, 2, 4):
            want = math.exp(r * self.M + r * r * s * s / 2.0)
            row = []
            for level in range(9):
                out = propagate_beta_lognormal_sparse_grid(
                    lambda x, r=r: x**r, [LognormalPosterior(self.M, s)], level
                )
                row.append(abs(out.mean - want) / want)
            errors[r] = row
        for r, row in errors.items():
            for lo, hi in zip(row, row[1:], strict=False):
                if lo > 1e-14:
                    self.assertLess(hi, lo, msg=f"r={r}")
        for level in range(9):
            self.assertLess(errors[1][level], errors[2][level] + 1e-15)
            self.assertLess(errors[2][level], errors[4][level])
        self.assertLess(errors[1][8], 1e-15)
        self.assertLess(errors[2][8], 1e-10)
        self.assertLess(errors[4][8], 1.1e-5)
        self.assertGreater(errors[4][4], 1e-3)
        self.assertGreater(errors[2][0], 0.1)

    def test_relative_error_depends_on_r_times_s_only(self) -> None:
        """The relative error is the same for (r, s) = (1, 1) and (2, 0.5) (1e-12)."""
        for level in (1, 3, 5):
            a = propagate_beta_lognormal_sparse_grid(
                lambda x: x, [LognormalPosterior(0.0, 1.0)], level
            ).mean
            b = propagate_beta_lognormal_sparse_grid(
                lambda x: x * x, [LognormalPosterior(0.7, 0.5)], level
            ).mean
            ea = abs(a - math.exp(0.5)) / math.exp(0.5)
            eb = abs(b - math.exp(1.4 + 0.25 * 2.0)) / math.exp(1.4 + 0.5)
            self.assertAlmostEqual(ea, eb, delta=1e-12)

    def test_polynomials_in_the_log_are_exact(self) -> None:
        """(ln X)^k is exact up to k = 2 L + 1 (1e-12) and not at 2 L + 2.

        The Gaussian moments of ``m + s Z`` are computed in rational
        arithmetic.
        """
        m, s = Fraction(3, 8), Fraction(1, 2)
        for level in (1, 2, 3):
            for k in range(2 * level + 2):
                want = float(monomial_moment(NormalPosterior(float(m), float(s)), k))
                got = propagate_beta_lognormal_sparse_grid(
                    lambda x, k=k: math.log(x) ** k,
                    [LognormalPosterior(float(m), float(s))],
                    level,
                ).mean
                self.assertLess(abs(got - want) / max(abs(want), 1.0), 1e-12)
            k = 2 * level + 2
            want = float(monomial_moment(NormalPosterior(float(m), float(s)), k))
            got = propagate_beta_lognormal_sparse_grid(
                lambda x, k=k: math.log(x) ** k,
                [LognormalPosterior(float(m), float(s))],
                level,
            ).mean
            self.assertGreater(abs(got - want) / max(abs(want), 1.0), 1e-4)

    def test_log_quadratic_form_of_three_lognormal_inputs(self) -> None:
        """Mean and variance of ln x1 ln x2 + (ln x3)^2 by independence (1e-12).

        Level 4 (degree 4 in the logs; the square has degree 8 <= 2 L + 1).
        """
        posts = [
            LognormalPosterior(0.5, 0.25),
            LognormalPosterior(-1.0, 0.5),
            LognormalPosterior(0.25, 0.75),
        ]
        out = propagate_beta_lognormal_sparse_grid(
            lambda a, b, c: math.log(a) * math.log(b) + math.log(c) ** 2, posts, 4
        )
        m = [0.5, -1.0, 0.25]
        s = [0.25, 0.5, 0.75]
        mean = m[0] * m[1] + m[2] ** 2 + s[2] ** 2
        e1 = (m[0] ** 2 + s[0] ** 2) * (m[1] ** 2 + s[1] ** 2)
        e2 = m[2] ** 4 + 6 * m[2] ** 2 * s[2] ** 2 + 3 * s[2] ** 4
        cross = m[0] * m[1] * (m[2] ** 2 + s[2] ** 2)
        second = e1 + 2.0 * cross + e2
        self.assertAlmostEqual(out.mean, mean, delta=1e-12)
        self.assertAlmostEqual(out.variance, second - mean**2, delta=1e-11)

    def test_one_dimension_equals_the_hermite_rule_in_the_log(self) -> None:
        """Level L is the (L + 1)-point Gauss-Hermite rule mapped by exp (1e-13)."""
        for level in (0, 2, 4):
            rule = beta_lognormal_sparse_grid_rule(
                [LognormalPosterior(0.2, 0.6)], level
            )
            normal = sparse_grid_rule([NormalPosterior(0.2, 0.6)], level)
            for p, q in zip(rule.nodes, normal.nodes, strict=True):
                self.assertAlmostEqual(p[0], math.exp(q[0]), delta=1e-13)
            for p, q in zip(rule.weights, normal.weights, strict=True):
                self.assertAlmostEqual(p, q, delta=1e-13)

    def test_zero_log_spread_is_the_constant(self) -> None:
        """log_sd = 0 gives the constant exp(m) (1e-14)."""
        out = propagate_beta_lognormal_sparse_grid(
            lambda x: x, [LognormalPosterior(0.4, 0.0)], 3
        )
        self.assertAlmostEqual(out.mean, math.exp(0.4), delta=1e-14)

    def test_overflowing_node_is_refused(self) -> None:
        """A lognormal node beyond the double range raises ValueError."""
        with self.assertRaises(ValueError):
            beta_lognormal_sparse_grid_rule([LognormalPosterior(700.0, 5.0)], 4)


class MixedAndMonteCarloTests(unittest.TestCase):
    """A non-linear model of four mixed inputs against seeded sampling."""

    @staticmethod
    def model(x1: float, x2: float, x3: float, x4: float) -> float:
        """Return a smooth non-polynomial output of four inputs.

        Args:
            x1: A beta input on [0, 2].
            x2: A lognormal input.
            x3: A gamma input.
            x4: A normal input.

        Returns:
            ``exp(-x1 x2 / 2) sin(x3) + sqrt(1 + x4^2)``.

        References:
            [EQ-MEAS-GUM-132]. No mathematical equation is evaluated.

        """
        return math.exp(-0.5 * x1 * x2) * math.sin(x3) + math.sqrt(1.0 + x4 * x4)

    @staticmethod
    def factorised_truth() -> tuple[float, float]:
        """Return the mean and variance of the model by factorised quadrature.

        With ``u = x1 / 2`` of density ``30 u (1 - u)^4`` and ``x2 =
        exp(0.1 + 0.4 z)``, the model is ``Y = A S + B`` with ``A = exp(-u
        x2)``, ``S = sin x3`` and ``B = sqrt(1 + x4^2)`` independent. Then
        ``E Y = E A E S + E B`` and ``E Y^2 = E A^2 E S^2 + 2 E A E S E B +
        E B^2``. ``E A^p`` is a Simpson sum in ``u`` (400 intervals) of the
        trapezoid sum in ``z`` over ``[-9, 9]`` (step 0.05, spectrally
        accurate for a Gaussian weight); ``E sin X3 = Im (1 - i/2)^-3`` and
        ``E cos 2 X3 = Re (1 - i)^-3`` for the gamma law of shape 3 and scale
        1/2 (the characteristic function ``(1 - i t theta)^-k``, classical);
        ``E B`` is a trapezoid sum on ``[1 - 3, 1 + 3]`` (step 0.005) and
        ``E B^2 = 1 + E x4^2 = 2.09``.

        Returns:
            ``(mean, variance)``.

        References:
            [EQ-MEAS-GUM-132]. No mathematical equation is evaluated beyond
            the quadrature described.

        """
        zs = [-9.0 + 0.05 * k for k in range(361)]
        wz = [math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) * 0.05 for z in zs]
        x2 = [math.exp(0.1 + 0.4 * z) for z in zs]

        def expect(power: float) -> float:
            n = 400
            total = 0.0
            for k in range(n + 1):
                u = k / n
                inner = math.fsum(
                    w * math.exp(-power * u * x) for w, x in zip(wz, x2, strict=True)
                )
                weight = 1.0 if k in (0, n) else (4.0 if k % 2 else 2.0)
                total += weight * 30.0 * u * (1.0 - u) ** 4 * inner
            return total / (3.0 * n)

        e_a, e_a2 = expect(1.0), expect(2.0)
        e_s = ((1.0 - 0.5j) ** -3).imag
        e_s2 = (1.0 - ((1.0 - 1.0j) ** -3).real) / 2.0
        xs = [-2.0 + 0.005 * k for k in range(1201)]
        e_b = math.fsum(
            math.sqrt(1.0 + x * x)
            * math.exp(-0.5 * ((x - 1.0) / 0.3) ** 2)
            / (0.3 * math.sqrt(2.0 * math.pi))
            * 0.005
            for x in xs
        )
        mean = e_a * e_s + e_b
        second = e_a2 * e_s2 + 2.0 * e_a * e_s * e_b + 2.09
        return mean, second - mean * mean

    def test_four_inputs_against_factorised_quadrature(self) -> None:
        """The grid converges to the deterministic truth, level by level.

        The truth is the factorised quadrature of ``factorised_truth``
        (mean 1.945007562 and variance 0.126670909 when reproduced). The
        window asserts that level 8 is within 1e-6 and 3e-5 of it in mean
        and variance (measured 8.7e-11 and 4.4e-6), that the variance error
        falls from level 6 to 7 to 8 (measured 2.8e-4, 7.5e-5, 4.4e-6) and
        that level 0 is far off. A lognormal spread of 0.45 instead of 0.4
        moves the level-8 mean by 1.8e-3 and the variance by 9.3e-4 and fails
        it; against the draws of the Monte Carlo check below that shift is
        only 2.2 and 1.7 standard errors, which that window (four) does not
        see.
        """
        mean, var = self.factorised_truth()
        self.assertAlmostEqual(mean, 1.945007562, delta=2e-9)
        self.assertAlmostEqual(var, 0.126670909, delta=2e-9)
        posts = [
            BetaPosterior(2.0, 5.0, 0.0, 2.0),
            LognormalPosterior(0.1, 0.4),
            GammaPosterior(3.0, 0.5),
            NormalPosterior(1.0, 0.3),
        ]
        errors = []
        for level in (6, 7, 8):
            out = propagate_beta_lognormal_sparse_grid(self.model, posts, level)
            errors.append((abs(out.mean - mean), abs(out.variance - var)))
        self.assertLess(errors[2][0], 1e-6)
        self.assertLess(errors[2][1], 3e-5)
        self.assertLess(errors[1][1], errors[0][1])
        self.assertLess(errors[2][1], errors[1][1])
        zero = propagate_beta_lognormal_sparse_grid(self.model, posts, 0)
        self.assertGreater(abs(zero.mean - mean), 0.1)
        self.assertGreater(abs(zero.variance - var), 0.1)

    def test_four_inputs_against_seeded_monte_carlo(self) -> None:
        """Level 7 mean and variance within 4 standard errors of 200000 draws.

        Seed 20261203. The variance error uses the sample fourth moment. Level
        0 (the model at the means, variance zero) must be more than four
        standard errors away, so the window can fail. The levels 6 and 7
        agree to 1e-4 in the mean.
        """
        posts = [
            BetaPosterior(2.0, 5.0, 0.0, 2.0),
            LognormalPosterior(0.1, 0.4),
            GammaPosterior(3.0, 0.5),
            NormalPosterior(1.0, 0.3),
        ]
        rng = random.Random(20261203)
        n = 200_000
        ys = [
            self.model(
                2.0 * rng.betavariate(2.0, 5.0),
                rng.lognormvariate(0.1, 0.4),
                rng.gammavariate(3.0, 0.5),
                rng.gauss(1.0, 0.3),
            )
            for _ in range(n)
        ]
        mu = math.fsum(ys) / n
        var = math.fsum((y - mu) ** 2 for y in ys) / (n - 1)
        m4 = math.fsum((y - mu) ** 4 for y in ys) / n
        se_mean = math.sqrt(var / n)
        se_var = math.sqrt((m4 - var * var) / n)
        out = propagate_beta_lognormal_sparse_grid(self.model, posts, 7)
        self.assertLess(abs(out.mean - mu), 4.0 * se_mean)
        self.assertLess(abs(out.variance - var), 4.0 * se_var)
        truth_mean, truth_var = self.factorised_truth()
        self.assertLess(abs(truth_mean - mu), 4.0 * se_mean)
        self.assertLess(abs(truth_var - var), 4.0 * se_var)
        previous = propagate_beta_lognormal_sparse_grid(self.model, posts, 6)
        self.assertLess(abs(out.mean - previous.mean), 1e-4)
        zero = propagate_beta_lognormal_sparse_grid(self.model, posts, 0)
        self.assertGreater(abs(zero.mean - mu), 4.0 * se_mean)
        self.assertGreater(abs(zero.variance - var), 4.0 * se_var)

    def test_student_t_input_can_be_mixed_with_beta_and_lognormal(self) -> None:
        """A t input beside beta and lognormal inputs: linear mean exact (1e-13)."""
        posts = [
            BetaPosterior(2.0, 3.0, 0.0, 1.0),
            LognormalPosterior(0.0, 0.0),
            StudentTPosterior(0.5, 0.3, 9.0),
        ]
        out = propagate_beta_lognormal_sparse_grid(lambda a, b, c: a + b + c, posts, 3)
        self.assertAlmostEqual(out.mean, 0.4 + 1.0 + 0.5, delta=1e-13)

    def test_refusals(self) -> None:
        """Input count, level, kind and model values are validated."""
        beta = BetaPosterior(2.0, 2.0)
        with self.assertRaises(ValueError):
            beta_lognormal_sparse_grid_rule([], 2)
        with self.assertRaises(ValueError):
            beta_lognormal_sparse_grid_rule([beta] * 11, 1)
        with self.assertRaises(ValueError):
            beta_lognormal_sparse_grid_rule([beta], 13)
        with self.assertRaises(ValueError):
            beta_lognormal_sparse_grid_rule([beta], -1)
        with self.assertRaises(ValueError):
            beta_lognormal_sparse_grid_rule([beta], True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            beta_lognormal_sparse_grid_rule([1.0], 2)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            beta_lognormal_sparse_grid_rule([StudentTPosterior(0.0, 1.0, 5.0)] * 7, 1)
        with self.assertRaises(ValueError):
            propagate_beta_lognormal_sparse_grid(lambda x: math.nan, [beta], 2)
        with self.assertRaises(ValueError):
            propagate_beta_lognormal_sparse_grid(lambda x: True, [beta], 2)


if __name__ == "__main__":
    unittest.main()
