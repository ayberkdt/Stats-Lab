"""Tests for the Kenward-Roger split-plot analysis and second-order carryover.

The roadmap names no stored fixture for these tools (``fixtures.json`` has no
split-plot, Kenward-Roger or second-order carryover entry), so no test name
carries an ``FX-`` identifier; every expected number is recomputed here by a
route independent of the code under test:

* the classical split-plot analysis of variance, recomputed from plot means
  and observation-level marginal means, is the oracle of the balanced
  layouts (the derived identity ``lambda F = F_ANOVA`` and ``m = df_ANOVA``);
* a dense generalized least-squares fit with the full covariance
  ``V = sigma^2 I + sigma_w^2 Z Z'`` is the oracle of the unbalanced fit;
* the least-squares variance factors of the crossover model are compared
  with a dense Moore-Penrose generalized inverse of the over-parameterized
  one-hot design, and effects are recovered exactly from noise-free data;
* the pair counts are recomputed with ``itertools``;
* the type I error and the variance factors are also checked by seeded
  simulation, within Monte Carlo standard errors (never as an expected value).

References:
    [EQ-MEAS-DOE-050], [EQ-MEAS-DOE-051], [EQ-MEAS-DOE-052],
    [EQ-MEAS-DOE-053], [EQ-LMM-009], [REF-HALEKOH-HOJSGAARD-2014].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction

from uncertis.measurement.design import (
    CrossoverDesign,
    analyze_crossover,
    analyze_crossover_carryover,
    analyze_split_plot_kr,
    classical_split_plot_anova,
    complete_permutation_design,
    extra_period_design,
    lag_balance,
    williams_design,
)
from uncertis.numerics.linalg import inverse_spd, matmul, symmetric_eigen, transpose
from uncertis.stats.inference.testing.sampling_distributions import f_sf


def layout(
    counts: list[int],
    b: int,
    seed: int,
    *,
    sw: float = 1.0,
    se: float = 1.0,
    effect_a: float = 0.0,
    drop: frozenset[tuple[int, int]] = frozenset(),
):
    """Simulate a split-plot layout.

    Args:
        counts: Whole plots per level of A.
        b: Levels of B.
        seed: Random seed.
        sw: Whole-plot standard deviation.
        se: Error standard deviation.
        effect_a: Effect added per level of A.
        drop: ``(whole plot, B level)`` observations removed.

    Returns:
        Whole-plot labels, A levels, B levels and responses.

    References:
        [EQ-MEAS-DOE-050]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    wp, a_levels, b_levels, y = [], [], [], []
    plot = 0
    for i, count in enumerate(counts):
        for _ in range(count):
            u = rng.gauss(0.0, sw)
            for j in range(b):
                if (plot, j) in drop:
                    continue
                wp.append(plot)
                a_levels.append(i)
                b_levels.append(j)
                y.append(10.0 + effect_a * i + 0.5 * j + u + rng.gauss(0.0, se))
            plot += 1
    return wp, a_levels, b_levels, y


def anova_from_means(wp, a_levels, b_levels, y):
    """Return the classical split-plot F statistics and df from plain means.

    A is an ordinary one-way analysis of variance of the whole-plot means; the
    split-plot error is the sum of squares of the observations about the
    additive fit ``plot mean + cell mean - A mean``.

    Args:
        wp: Whole-plot labels.
        a_levels: Levels of A.
        b_levels: Levels of B.
        y: Responses.

    Returns:
        ``{name: (F, numerator df, denominator df)}``.

    References:
        [EQ-MEAS-DOE-051]. The formulae are derived here.

    """
    n = len(y)
    a = len(set(a_levels))
    b = len(set(b_levels))
    plots = sorted(set(wp))
    mean_of = {
        k: math.fsum(v for w, v in zip(wp, y, strict=True) if w == k) / b for k in plots
    }
    level_of = dict(zip(wp, a_levels, strict=True))
    r = len(plots) // a
    plot_means_a = {
        i: [mean_of[k] for k in plots if level_of[k] == i] for i in range(a)
    }
    grand_plot = math.fsum(mean_of.values()) / len(plots)
    mean_a = {i: math.fsum(v) / r for i, v in plot_means_a.items()}
    between = r * math.fsum((m - grand_plot) ** 2 for m in mean_a.values()) / (a - 1)
    within = math.fsum(
        (m - mean_a[i]) ** 2 for i, values in plot_means_a.items() for m in values
    ) / (a * (r - 1))
    cell = {}
    for i, j, v in zip(a_levels, b_levels, y, strict=True):
        cell.setdefault((i, j), []).append(v)
    cell_mean = {key: math.fsum(v) / len(v) for key, v in cell.items()}
    grand = math.fsum(y) / n
    mean_b = [math.fsum(cell_mean[(i, j)] for i in range(a)) / a for j in range(b)]
    sse = math.fsum(
        (v - mean_of[k] - cell_mean[(i, j)] + mean_a[i]) ** 2
        for k, i, j, v in zip(wp, a_levels, b_levels, y, strict=True)
    )
    df_e = a * (r - 1) * (b - 1)
    ms_e = sse / df_e
    ss_b = a * r * math.fsum((m - grand) ** 2 for m in mean_b)
    ss_ab = r * math.fsum(
        (cell_mean[(i, j)] - mean_a[i] - mean_b[j] + grand) ** 2
        for i in range(a)
        for j in range(b)
    )
    return {
        "A": (between / within, a - 1, a * (r - 1)),
        "B": (ss_b / (b - 1) / ms_e, b - 1, df_e),
        "A:B": (ss_ab / ((a - 1) * (b - 1)) / ms_e, (a - 1) * (b - 1), df_e),
    }


class BalancedSplitPlotTests(unittest.TestCase):
    """Balanced layouts: Kenward-Roger equals the classical split-plot ANOVA."""

    def test_balanced_kr_equals_classical_anova(self):
        """The scaled KR F and the df equal the ANOVA F and df at 1e-8."""
        for seed, counts, b in [(3, [3, 3, 3], 4), (11, [4, 4], 3), (5, [3, 3], 2)]:
            wp, a_levels, b_levels, y = layout(counts, b, seed, sw=1.5)
            fit = analyze_split_plot_kr(wp, a_levels, b_levels, y)
            self.assertGreater(fit.whole_plot_variance, 0.0)
            oracle = anova_from_means(wp, a_levels, b_levels, y)
            for test in fit.tests:
                f_value, d1, d2 = oracle[test.name]
                self.assertEqual(test.numerator_df, d1)
                self.assertAlmostEqual(test.denominator_df, d2, delta=1e-8)
                self.assertAlmostEqual(test.scaling, 1.0, delta=1e-8)
                self.assertLess(abs(test.scaled_statistic / f_value - 1.0), 1e-8)
                self.assertLess(abs(test.statistic / f_value - 1.0), 1e-8)
                expected_p = f_sf(f_value, d1, d2)
                self.assertLess(abs(test.p_value / expected_p - 1.0), 1e-7)

    def test_classical_function_equals_independent_anova(self):
        """The module's ANOVA equals the plain-means recomputation at 1e-12."""
        wp, a_levels, b_levels, y = layout([3, 3, 3], 4, 7, sw=1.0)
        oracle = anova_from_means(wp, a_levels, b_levels, y)
        for test in classical_split_plot_anova(wp, a_levels, b_levels, y):
            f_value, d1, d2 = oracle[test.name]
            self.assertEqual((test.numerator_df, test.denominator_df), (d1, d2))
            self.assertLess(abs(test.statistic / f_value - 1.0), 1e-12)

    def test_naive_residual_df_is_n_minus_cells(self):
        """The naive df of a balanced layout is n - cells, far above m."""
        wp, a_levels, b_levels, y = layout([3, 3, 3], 4, 3, sw=1.5)
        fit = analyze_split_plot_kr(wp, a_levels, b_levels, y)
        test = fit.effect("A")
        self.assertEqual(test.naive_df, len(y) - 12)
        self.assertAlmostEqual(test.denominator_df, 6.0, delta=1e-8)
        self.assertGreater(test.naive_df, test.denominator_df)
        # same F, so the naive p-value is the smaller one when F is the same
        self.assertAlmostEqual(test.naive_statistic / test.statistic, 1.0, delta=1e-9)
        self.assertLess(test.naive_p_value, test.p_value)


class UnbalancedSplitPlotTests(unittest.TestCase):
    """Unbalanced layouts: dense GLS oracle and type I error."""

    DROP = frozenset({(0, 1), (3, 0), (5, 2), (7, 1)})
    COUNTS = [2, 4, 3]
    SIM_DROP = frozenset(
        {(0, 1), (3, 0), (5, 2), (6, 1), (2, 2), (4, 0), (1, 3), (4, 3)}
    )
    SIM_COUNTS = [2, 3, 2]

    def test_fit_matches_dense_generalized_least_squares(self):
        """Cell means and the naive F equal a dense GLS with the fitted V."""
        wp, a_levels, b_levels, y = layout(
            self.COUNTS, 3, 21, sw=1.5, effect_a=0.4, drop=self.DROP
        )
        fit = analyze_split_plot_kr(wp, a_levels, b_levels, y)
        n = len(y)
        sw2, se2 = fit.whole_plot_variance, fit.residual_variance
        v = [
            [
                (se2 if i == j else 0.0) + (sw2 if wp[i] == wp[j] else 0.0)
                for j in range(n)
            ]
            for i in range(n)
        ]
        x = tuple(
            tuple(
                1.0 if (a_levels[i], b_levels[i]) == (c // 3, c % 3) else 0.0
                for c in range(9)
            )
            for i in range(n)
        )
        vinv = inverse_spd(tuple(tuple(r) for r in v))
        xt = transpose(x)
        phi = inverse_spd(matmul(matmul(xt, vinv), x))
        rhs = [
            math.fsum(
                xt[c][i] * math.fsum(vinv[i][k] * y[k] for k in range(n))
                for i in range(n)
            )
            for c in range(9)
        ]
        beta = [math.fsum(phi[c][k] * rhs[k] for k in range(9)) for c in range(9)]
        for c in range(9):
            self.assertAlmostEqual(fit.cell_means[c // 3][c % 3], beta[c], delta=1e-8)
        # A: unweighted means over B of level 1 and 2 against level 0
        rows = []
        for i in (1, 2):
            row = [0.0] * 9
            for j in range(3):
                row[3 * i + j] += 1 / 3
                row[j] -= 1 / 3
            rows.append(tuple(row))
        lbeta = [math.fsum(r[c] * beta[c] for c in range(9)) for r in rows]
        middle = inverse_spd(matmul(matmul(tuple(rows), phi), transpose(tuple(rows))))
        f_dense = (
            math.fsum(
                lbeta[i] * middle[i][j] * lbeta[j] for i in range(2) for j in range(2)
            )
            / 2
        )
        test = fit.effect("A")
        self.assertLess(abs(test.naive_statistic / f_dense - 1.0), 1e-6)
        self.assertEqual(test.naive_df, n - 9)
        # whole-plot denominator df lie between the plots-based and residual df
        self.assertGreater(test.denominator_df, 2.0)
        self.assertLess(test.denominator_df, test.naive_df)

    def test_unbalanced_type_i_error_with_mcse(self):
        """KR keeps the nominal 5 % in an unbalanced layout; naive df do not.

        Whole plots (2, 3, 2), four levels of B, eight observations removed,
        ``sigma_w = 3``, ``sigma = 1``, no effect of A, 120 seeded
        replications; replications whose REML whole-plot variance is zero are
        counted and skipped. The naive test refers the same contrast to
        ``F(2, n - cells)``.
        """
        n_rep = 120
        kr_rejects = naive_rejects = skipped = 0
        for s in range(n_rep):
            wp, a_levels, b_levels, y = layout(
                self.SIM_COUNTS, 4, 7000 + s, sw=3.0, se=1.0, drop=self.SIM_DROP
            )
            try:
                fit = analyze_split_plot_kr(
                    wp, a_levels, b_levels, y, effects=("A",), tolerance=1e-5
                )
            except ValueError:
                skipped += 1
                continue
            test = fit.effect("A")
            kr_rejects += test.p_value < 0.05
            naive_rejects += test.naive_p_value < 0.05
        used = n_rep - skipped
        mcse = math.sqrt(0.05 * 0.95 / used)
        kr_share, naive_share = kr_rejects / used, naive_rejects / used
        self.assertLessEqual(skipped, 5)
        self.assertLess(abs(kr_share - 0.05), 3.0 * mcse, msg=(kr_share, mcse))
        self.assertGreater(naive_share, 0.05 + 3.0 * mcse, msg=(naive_share, mcse))
        self.assertGreater(naive_share, kr_share)


class SplitPlotRefusalTests(unittest.TestCase):
    """Invalid layouts are refused."""

    def test_missing_cell_is_refused(self):
        """A cell without observations is refused."""
        wp, a_levels, b_levels, y = layout(
            [2, 2], 2, 1, drop=frozenset({(0, 0), (1, 0)})
        )
        with self.assertRaises(ValueError):
            analyze_split_plot_kr(wp, a_levels, b_levels, y)

    def test_whole_plot_with_two_a_levels_is_refused(self):
        """A whole plot must lie in one level of A."""
        wp, a_levels, b_levels, y = layout([2, 2], 2, 1)
        a_levels[0] = 1
        with self.assertRaises(ValueError):
            analyze_split_plot_kr(wp, a_levels, b_levels, y)

    def test_unknown_effect_is_refused(self):
        """An unknown effect name is refused."""
        wp, a_levels, b_levels, y = layout([2, 2], 2, 1)
        with self.assertRaises(ValueError):
            analyze_split_plot_kr(wp, a_levels, b_levels, y, effects=("C",))

    def test_unbalanced_layout_is_refused_by_classical_anova(self):
        """The classical function needs a balanced layout."""
        wp, a_levels, b_levels, y = layout([2, 3], 2, 1, drop=frozenset({(0, 1)}))
        with self.assertRaises(ValueError):
            classical_split_plot_anova(wp, a_levels, b_levels, y)

    def test_boundary_whole_plot_variance_is_refused(self):
        """Without any whole-plot variation the KR test is refused."""
        wp, a_levels, b_levels, y = [], [], [], []
        rng = random.Random(2)
        for plot in range(6):
            for j in range(3):
                wp.append(plot)
                a_levels.append(plot % 2)
                b_levels.append(j)
                y.append(rng.gauss(0.0, 1.0))
        # remove all whole-plot structure: plot means are equalised exactly
        for plot in range(6):
            idx = [i for i in range(18) if wp[i] == plot]
            mean = math.fsum(y[i] for i in idx) / 3
            for i in idx:
                y[i] -= mean
        with self.assertRaises(ValueError):
            analyze_split_plot_kr(wp, a_levels, b_levels, y)


# ----------------------------------------------------------------------
# Crossover designs with second-order carryover
# ----------------------------------------------------------------------


def one_hot_rows(design: CrossoverDesign):
    """Return the over-parameterized one-hot design of the order-2 model.

    Args:
        design: Crossover design.

    Returns:
        Rows with an intercept and one indicator per subject, period,
        treatment, first-order and second-order carryover level.

    References:
        [EQ-MEAS-DOE-052]. No mathematical equation is evaluated.

    """
    t, n, p = design.treatments, design.subjects, design.periods
    rows = []
    for i, seq in enumerate(design.sequences):
        for j, treatment in enumerate(seq):
            row = [1.0]
            row += [float(i == k) for k in range(n)]
            row += [float(j == k) for k in range(p)]
            row += [float(treatment == k) for k in range(t)]
            row += [float(j >= 1 and seq[j - 1] == k) for k in range(t)]
            row += [float(j >= 2 and seq[j - 2] == k) for k in range(t)]
            rows.append(row)
    return rows


def dense_factor(design: CrossoverDesign):
    """Return a dense Moore-Penrose inverse of ``X'X`` and its rank.

    Args:
        design: Crossover design.

    Returns:
        ``(G, rank)`` with ``G`` from the eigen decomposition of ``X'X``
        keeping eigenvalues above ``1e-9``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 8.5]. No named equation is needed.

    """
    x = tuple(tuple(r) for r in one_hot_rows(design))
    xtx = matmul(transpose(x), x)
    values, vectors = symmetric_eigen(xtx)
    size = len(values)
    keep = [k for k, v in enumerate(values) if v > 1e-9]
    g = [
        [
            math.fsum(vectors[a][k] * vectors[b][k] / values[k] for k in keep)
            for b in range(size)
        ]
        for a in range(size)
    ]
    return g, len(keep)


def contrast_factor(g, offset: int, a: int, b: int) -> float:
    """Return ``c' G c`` for the difference of two columns.

    Args:
        g: Generalized inverse.
        offset: First column of the effect block.
        a: First treatment.
        b: Second treatment.

    Returns:
        ``G_aa + G_bb - 2 G_ab`` on the block.

    References:
        [EQ-MEAS-DOE-052]. No mathematical equation is evaluated.

    """
    i, j = offset + a, offset + b
    return g[i][i] + g[j][j] - 2.0 * g[i][j]


def true_responses(design: CrossoverDesign, tau, lam, nu, noise=None):
    """Return the responses of the order-2 model with given effects.

    Args:
        design: Crossover design.
        tau: Direct effects.
        lam: First-order carryover effects.
        nu: Second-order carryover effects.
        noise: Optional random generator for unit-variance errors.

    Returns:
        One row of responses per subject.

    References:
        [EQ-MEAS-DOE-052]. No mathematical equation is evaluated.

    """
    out = []
    for i, seq in enumerate(design.sequences):
        row = []
        for j, treatment in enumerate(seq):
            value = 3.0 + 0.2 * i + 0.7 * j + tau[treatment]
            if j >= 1:
                value += lam[seq[j - 1]]
            if j >= 2:
                value += nu[seq[j - 2]]
            if noise is not None:
                value += noise.gauss(0.0, 1.0)
            row.append(value)
        out.append(row)
    return out


def centred(values):
    """Return values with their mean removed.

    Args:
        values: Numbers.

    Returns:
        Centred list.

    References:
        [EQ-MEAS-DOE-052]. No mathematical equation is evaluated.

    """
    mean = math.fsum(values) / len(values)
    return [v - mean for v in values]


DESIGNS = {
    "williams3": lambda: williams_design(3),
    "williams3_extra": lambda: extra_period_design(williams_design(3)),
    "williams4_x2_extra": lambda: extra_period_design(williams_design(4, replicates=2)),
    "permutations4": lambda: complete_permutation_design(4),
}


class SecondOrderCarryoverTests(unittest.TestCase):
    """Least squares for direct, first- and second-order carryover."""

    def test_order_one_equals_existing_first_order_fit(self):
        """With max_order = 1 the fit equals ``analyze_crossover`` exactly."""
        design = williams_design(4, replicates=2)
        responses = true_responses(
            design, [0.5, -0.2, 0.1, -0.4], [0.3, 0.0, -0.1, -0.2], [0, 0, 0, 0]
        )
        old = analyze_crossover(design, responses)
        new = analyze_crossover_carryover(design, responses, max_order=1)
        self.assertEqual(new.direct_factor, old.direct_factor)
        self.assertEqual(new.carryover1_factor, old.carryover_factor)
        for u, v in zip(new.direct, old.direct, strict=True):
            self.assertLess(abs(u - v), 1e-12)
        for u, v in zip(new.carryover1, old.carryover, strict=True):
            self.assertLess(abs(u - v), 1e-12)
        self.assertEqual(new.carryover2, ())

    def test_exact_recovery_without_noise(self):
        """Noise-free responses return the centred true effects at 1e-10."""
        tau = [0.9, -0.3, 0.2, -0.8]
        lam = [0.4, -0.1, -0.5, 0.2]
        nu = [-0.3, 0.25, 0.05, 0.0]
        for name in ("williams3_extra", "williams4_x2_extra", "permutations4"):
            design = DESIGNS[name]()
            t = design.treatments
            fit = analyze_crossover_carryover(
                design, true_responses(design, tau[:t], lam[:t], nu[:t]), max_order=2
            )
            for got, want in (
                (fit.direct, centred(tau[:t])),
                (fit.carryover1, centred(lam[:t])),
                (fit.carryover2, centred(nu[:t])),
            ):
                for u, v in zip(got, want, strict=True):
                    self.assertLess(abs(u - v), 1e-10, msg=name)
            for row in fit.residuals:
                for e in row:
                    self.assertLess(abs(e), 1e-10)

    def test_variance_factors_equal_dense_generalized_inverse(self):
        """Exact factors equal c' G c of a dense Moore-Penrose inverse at 1e-9."""
        for name in ("williams3", "williams3_extra", "williams4_x2_extra"):
            design = DESIGNS[name]()
            t, n, p = design.treatments, design.subjects, design.periods
            g, rank = dense_factor(design)
            fit = analyze_crossover_carryover(
                design, true_responses(design, [0.0] * t, [0.0] * t, [0.0] * t)
            )
            self.assertEqual(rank, 1 + (n - 1) + (p - 1) + 3 * (t - 1), msg=name)
            offsets = {
                "direct": 1 + n + p,
                "carryover1": 1 + n + p + t,
                "carryover2": 1 + n + p + 2 * t,
            }
            for kind, offset in offsets.items():
                for a, b in itertools.combinations(range(t), 2):
                    _, factor = fit.difference(kind, a, b)
                    dense = contrast_factor(g, offset, a, b)
                    self.assertLess(
                        abs(float(factor) - dense), 1e-9, msg=(name, kind, a, b)
                    )

    def test_known_exact_factors(self):
        """Exact rational factors of the Williams design with 3 treatments."""
        design = williams_design(3)
        fit = analyze_crossover_carryover(
            design, true_responses(design, [0] * 3, [0] * 3, [0] * 3), max_order=2
        )
        self.assertEqual(fit.df, 4)
        self.assertEqual(fit.difference("direct", 0, 1)[1], Fraction(8, 3))
        self.assertEqual(fit.difference("carryover1", 0, 1)[1], Fraction(7))
        self.assertEqual(fit.difference("carryover2", 0, 1)[1], Fraction(16))

    def test_variance_factor_by_simulation(self):
        """The simulated variance of a difference is within four MCSE."""
        design = williams_design(3)
        tau, lam, nu = [0.5, 0.0, -0.5], [0.2, -0.1, 0.0], [0.1, 0.0, -0.1]
        rng = random.Random(8)
        reps = 300
        draws = {"direct": [], "carryover1": [], "carryover2": []}
        factors = {}
        for _ in range(reps):
            fit = analyze_crossover_carryover(
                design, true_responses(design, tau, lam, nu, noise=rng)
            )
            for kind in draws:
                estimate, factors[kind] = fit.difference(kind, 0, 1)
                draws[kind].append(estimate)
        truth = {"direct": 0.5, "carryover1": 0.3, "carryover2": 0.1}
        for kind, values in draws.items():
            mean = math.fsum(values) / reps
            var = math.fsum((v - mean) ** 2 for v in values) / (reps - 1)
            expected = float(factors[kind])
            mcse = expected * math.sqrt(2.0 / (reps - 1))
            self.assertLess(abs(var - expected), 4.0 * mcse, msg=kind)
            self.assertLess(abs(mean - truth[kind]), 4.0 * math.sqrt(expected / reps))

    def test_saturated_and_singular_designs(self):
        """A saturated design has df 0; a Latin square cannot separate order 2."""
        design = williams_design(4)
        fit = analyze_crossover_carryover(
            design, true_responses(design, [0.0] * 4, [0.0] * 4, [0.0] * 4)
        )
        self.assertEqual(fit.df, 0)
        self.assertIsNone(fit.sigma2)
        square = CrossoverDesign(3, ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
        with self.assertRaises(ValueError):
            analyze_crossover_carryover(
                square, true_responses(square, [0] * 3, [0] * 3, [0] * 3)
            )

    def test_argument_checks(self):
        """Bad orders and shapes are refused."""
        design = williams_design(3)
        ok = true_responses(design, [0] * 3, [0] * 3, [0] * 3)
        with self.assertRaises(ValueError):
            analyze_crossover_carryover(design, ok, max_order=3)
        with self.assertRaises(TypeError):
            analyze_crossover_carryover(design, ok, max_order=1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            analyze_crossover_carryover(design, ok[:-1])
        with self.assertRaises(ValueError):
            analyze_crossover_carryover(design, ok).difference("period", 0, 1)
        with self.assertRaises(ValueError):
            analyze_crossover_carryover(design, ok, max_order=0).difference(
                "carryover1", 0, 1
            )


def pair_counts(design: CrossoverDesign, lag: int):
    """Count ordered pairs ``lag`` periods apart with ``itertools``.

    Args:
        design: Crossover design.
        lag: Distance in periods.

    Returns:
        ``{(a, b): count}`` over all ordered pairs.

    References:
        [EQ-MEAS-DOE-053]. No mathematical equation is evaluated.

    """
    t = design.treatments
    counts = {(a, b): 0 for a in range(t) for b in range(t)}
    for seq in design.sequences:
        for first, second in zip(seq, seq[lag:], strict=False):
            counts[(first, second)] += 1
    return counts


class BalanceCountingTests(unittest.TestCase):
    """Balance of ordered pairs at lag 1 and lag 2 by counting."""

    def test_counts_equal_itertools_enumeration(self):
        """``lag_balance`` equals an independent count for every design."""
        for name, make in DESIGNS.items():
            design = make()
            for lag in (1, 2):
                result = lag_balance(design, lag)
                expected = pair_counts(design, lag)
                for a in range(design.treatments):
                    for b in range(design.treatments):
                        self.assertEqual(result.counts[a][b], expected[(a, b)], name)

    def test_complete_permutation_design_is_balanced_at_every_lag(self):
        """All t! orders give (t - lag)(t - 2)! per ordered pair."""
        for t in (3, 4, 5):
            design = complete_permutation_design(t)
            self.assertEqual(design.subjects, math.factorial(t))
            for lag in range(1, t):
                result = lag_balance(design, lag)
                self.assertTrue(result.balanced)
                self.assertEqual(
                    result.off_diagonal_count, (t - lag) * math.factorial(t - 2)
                )
                self.assertEqual(result.diagonal_counts, (0,) * t)

    def test_extra_period_repeats_last_period(self):
        """The extra period copies the last one and keeps lag-1 balance."""
        base = williams_design(4, replicates=2)
        design = extra_period_design(base)
        self.assertEqual(design.periods, base.periods + 1)
        for old, new in zip(base.sequences, design.sequences, strict=True):
            self.assertEqual(new[:-1], old)
            self.assertEqual(new[-1], old[-1])
        result = lag_balance(design, 1)
        self.assertTrue(result.balanced)
        self.assertEqual(result.off_diagonal_count, 2)
        # a treatment follows itself once per subject whose last treatment it is
        self.assertEqual(result.diagonal_counts, (2, 2, 2, 2))
        # the lag-2 off-diagonal of this extra-period design is not balanced
        self.assertFalse(lag_balance(design, 2).balanced)
        self.assertIsNone(lag_balance(design, 2).off_diagonal_count)

    def test_williams_design_with_three_treatments_is_balanced_at_lag_two(self):
        """The six sequences of three treatments are the six orders."""
        design = williams_design(3)
        self.assertEqual(set(design.sequences), set(itertools.permutations(range(3))))
        self.assertEqual(lag_balance(design, 2).off_diagonal_count, 1)

    def test_argument_checks(self):
        """Bad lags and sizes are refused."""
        design = williams_design(3)
        with self.assertRaises(ValueError):
            lag_balance(design, 0)
        with self.assertRaises(ValueError):
            lag_balance(design, design.periods)
        with self.assertRaises(TypeError):
            lag_balance(design, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            complete_permutation_design(7)
        with self.assertRaises(TypeError):
            complete_permutation_design(3.0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
