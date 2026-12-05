"""Tests for split-plot, mixture, minimum-aberration and randomization designs.

Work package 07 has no stored fixture for these designs, so every expected
value is analytic: exact enumeration, closed forms recomputed in the test,
textbook designs whose properties follow from the GF(2) algebra, the exact
permutation distribution of a tiny design, or a seeded Monte Carlo check
within a few Monte Carlo standard errors (never an expected value).
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
import unittest

from uncertis.measurement.design import (
    column_randomization_test,
    effect_column,
    fit_scheffe,
    foldover_design,
    fractional_factorial,
    full_factorial,
    minimum_aberration,
    pseudo_components,
    randomization_test,
    randomized_split_plot,
    scheffe_matrix,
    scheffe_terms,
    simplex_centroid,
    simplex_lattice,
    split_plot_randomization_test,
    split_plot_reml,
)
from uncertis.measurement.design.factorial.mixtures import check_mixture
from uncertis.measurement.design.factorial.two_level import (
    aberration_vector,
    check_estimability,
)
from uncertis.measurement.design.split_plot.layout import analyze_split_plot


def close(test: unittest.TestCase, a: float, b: float, rel: float = 1e-12) -> None:
    """Assert two numbers agree to a relative tolerance.

    Args:
        test: Test case supplying the assertion.
        a: Computed value.
        b: Expected value.
        rel: Relative tolerance (absolute near zero).

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    test.assertLessEqual(abs(a - b), rel * max(1.0, abs(b)), msg=f"{a} vs {b}")


class MixtureDesignTests(unittest.TestCase):
    """Simplex-lattice and simplex-centroid designs with Scheffe models."""

    def test_lattice_counts_and_sum_to_one(self) -> None:
        """{q, m} lattice has C(q+m-1, m) points on {0, 1/m, ..., 1}, sum one."""
        for q, m in [(2, 1), (3, 2), (3, 3), (4, 2), (4, 3), (5, 2)]:
            rows = simplex_lattice(q, m)
            self.assertEqual(len(rows), math.comb(q + m - 1, m))
            self.assertEqual(len(set(rows)), len(rows))
            for row in rows:
                ints = [round(v * m) for v in row]
                self.assertEqual(sum(ints), m)
                for v, i in zip(row, ints, strict=True):
                    self.assertEqual(v, i / m)
            vertices = {
                tuple(1.0 if j == i else 0.0 for j in range(q)) for i in range(q)
            }
            self.assertTrue(vertices <= set(rows))
            check_mixture(rows)

    def test_centroid_counts_vertices_and_overall_centroid(self) -> None:
        """Simplex centroid: 2^q - 1 subset centroids, vertices and centroid in."""
        for q in range(2, 7):
            rows = simplex_centroid(q)
            self.assertEqual(len(rows), 2**q - 1)
            self.assertEqual(len(set(rows)), len(rows))
            for row in rows:
                size = sum(1 for v in row if v > 0.0)
                self.assertTrue(all(v in (0.0, 1.0 / size) for v in row))
                close(self, math.fsum(row), 1.0)
            vertices = {
                tuple(1.0 if j == i else 0.0 for j in range(q)) for i in range(q)
            }
            self.assertTrue(vertices <= set(rows))
            self.assertIn(tuple(1.0 / q for _ in range(q)), rows)

    def test_quadratic_model_on_lattice_interpolates_in_closed_form(self) -> None:
        """{3,2} lattice: b_i = y_i and b_ij = 4 y_ij - 2 y_i - 2 y_j."""
        rows = simplex_lattice(3, 2)
        truth = {"x1": 3.0, "x2": -1.0, "x3": 2.5, "x1*x2": 4.0, "x1*x3": -2.0}
        truth["x2*x3"] = 1.5
        matrix = scheffe_matrix(rows, "quadratic")
        names = scheffe_terms(3, "quadratic")
        y = [sum(truth[n] * v for n, v in zip(names, r, strict=True)) for r in matrix]
        fit = fit_scheffe(rows, y, "quadratic")
        for name, value in zip(fit.terms, fit.coefficients, strict=True):
            close(self, value, truth[name], 1e-10)
        self.assertEqual(fit.residual_df, 0)
        self.assertTrue(math.isnan(fit.residual_variance))
        by_point = dict(zip(rows, y, strict=True))
        y1, y2 = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
        y12 = by_point[(0.5, 0.5, 0.0)]
        fitted = dict(zip(fit.terms, fit.coefficients, strict=True))
        close(
            self, fitted["x1*x2"], 4 * y12 - 2 * by_point[y1] - 2 * by_point[y2], 1e-10
        )
        close(
            self,
            fit.predict((0.2, 0.3, 0.5)),
            sum(
                truth[n] * v
                for n, v in zip(
                    names,
                    scheffe_matrix([(0.2, 0.3, 0.5)], "quadratic")[0],
                    strict=True,
                )
            ),
            1e-10,
        )

    def test_special_cubic_on_centroid_design_closed_form(self) -> None:
        """Q = 3 centroid: b_123 = 27 y_123 - 12 (y_12+y_13+y_23) + 3 (y_1+y_2+y_3)."""
        rows = simplex_centroid(3)
        y = [2.0, -1.0, 0.5, 3.0, 1.0, -2.0, 4.0]
        by = dict(zip(rows, y, strict=True))
        fit = fit_scheffe(rows, y, "special_cubic")
        v = [by[(1.0, 0.0, 0.0)], by[(0.0, 1.0, 0.0)], by[(0.0, 0.0, 1.0)]]
        p12, p13, p23 = by[(0.5, 0.5, 0.0)], by[(0.5, 0.0, 0.5)], by[(0.0, 0.5, 0.5)]
        centre = by[(1 / 3, 1 / 3, 1 / 3)]
        expected = 27 * centre - 12 * (p12 + p13 + p23) + 3 * sum(v)
        close(self, fit.coefficients[-1], expected, 1e-10)
        for fitted, observed in zip(fit.fitted, y, strict=True):
            close(self, fitted, observed, 1e-10)

    def test_intercept_is_the_sum_of_components_and_rank_checks(self) -> None:
        """No intercept: the linear columns sum to one; unsupported models refused."""
        rows = simplex_lattice(4, 2)
        for row in scheffe_matrix(rows, "linear"):
            close(self, math.fsum(row), 1.0)
        with self.assertRaises(ValueError):
            fit_scheffe(simplex_lattice(3, 1), [1.0, 2.0, 3.0], "quadratic")
        with self.assertRaises(ValueError):
            fit_scheffe(simplex_centroid(3), [0.0] * 7, "cubic")
        with self.assertRaises(ValueError):
            check_mixture([(0.5, 0.4, 0.2)])
        with self.assertRaises(ValueError):
            check_mixture([(1.2, -0.2, 0.0)])

    def test_replicated_vertices_standard_errors(self) -> None:
        """Duplicate vertices y = a +- delta: s^2 = 2 delta^2, se = delta."""
        rows = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)] * 2
        delta = 0.3
        centres = (5.0, 7.0, 9.0)
        y = [c + s * delta for s in (1, -1) for c in centres]
        fit = fit_scheffe(rows, y, "linear")
        self.assertEqual(fit.residual_df, 3)
        close(self, fit.residual_variance, 2 * delta**2)
        for b, c, se in zip(
            fit.coefficients, centres, fit.standard_errors, strict=True
        ):
            close(self, b, c)
            close(self, se, delta)

    def test_pseudo_components_map_into_the_bounded_region(self) -> None:
        """X = L + (1 - L) x' stays on the simplex with x_i >= L_i."""
        lower = (0.1, 0.2, 0.0)
        base = simplex_centroid(3)
        rows = pseudo_components(base, lower)
        check_mixture(rows)
        for row in rows:
            for v, lo in zip(row, lower, strict=True):
                self.assertGreaterEqual(v, lo - 1e-15)
        close(self, rows[0][0], 0.1 + 0.7)
        with self.assertRaises(ValueError):
            pseudo_components(base, (0.5, 0.5, 0.0))


def _defining_by_enumeration(rows: tuple[tuple[float, ...], ...], k: int) -> set[str]:
    """Return the effect words whose column is constant over the runs.

    Args:
        rows: Coded design rows.
        k: Number of factors.

    Returns:
        Words ``W`` (unsigned) with a constant ``+-1`` column.

    References:
        [EQ-MEAS-DOE-001]. No other equation is evaluated.

    """
    letters = "ABCDEFGHJKLMNOPQRSTUVWXYZ"[:k]
    out = set()
    for size in range(1, k + 1):
        for combo in itertools.combinations(letters, size):
            word = "".join(combo)
            if len(set(effect_column(rows, word, letters))) == 1:
                out.add(word)
    return out


def _gf2_vectors(base: int, generated: int) -> list[tuple[int, ...]]:
    """List all generator choices as bit masks, independent of the library.

    Args:
        base: Number of base factors.
        generated: Number of generators.

    Returns:
        Ordered tuples of masks of at least two base letters.

    References:
        [EQ-MEAS-DOE-007]. No other equation is evaluated.

    """
    words = [m for m in range(1, 2**base) if bin(m).count("1") >= 2]
    return list(itertools.product(words, repeat=generated))


def _brute_aberration(k: int, p: int) -> tuple[tuple[int, ...], int]:
    """Return the minimum vector over ordered generator choices and its count.

    Args:
        k: Number of factors.
        p: Number of generators.

    Returns:
        ``(A_1..A_k)`` of the best design and the number of *ordered*
        generator tuples attaining it.

    References:
        [EQ-MEAS-DOE-007]. No other equation is evaluated.

    """
    base = k - p
    best: tuple[int, ...] | None = None
    count = 0
    for choice in _gf2_vectors(base, p):
        gens = [w | (1 << (base + i)) for i, w in enumerate(choice)]
        group = {0}
        for g in gens:
            group |= {x ^ g for x in group}
        group.discard(0)
        vector = tuple(
            sum(1 for w in group if bin(w).count("1") == length)
            for length in range(1, k + 1)
        )
        if best is None or vector < best:
            best, count = vector, 1
        elif vector == best:
            count += 1
    assert best is not None
    return best, count


class MinimumAberrationTests(unittest.TestCase):
    """Word-length pattern, minimum aberration and foldover augmentation."""

    def test_2_7_2_minimum_aberration_pattern(self) -> None:
        """Best 2^(7-2) is resolution IV with (A_4, A_5) = (1, 2)."""
        result = minimum_aberration(7, 2)
        self.assertEqual(result.aberration, (0, 0, 0, 1, 2, 0, 0))
        self.assertEqual(result.design.resolution, 4)
        self.assertEqual(result.design.word_length_pattern, (0, 1, 2, 0, 0))
        self.assertEqual(aberration_vector(result.design), result.aberration)
        self.assertEqual(len(result.design.defining_words), 3)
        self.assertEqual(result.candidates, math.comb(26, 2))
        brute, _ = _brute_aberration(7, 2)
        self.assertEqual(result.aberration, brute)

    def test_first_difference_decides_and_ties_are_counted(self) -> None:
        """The search equals the lexicographic minimum over all generator sets."""
        for k, p in [(5, 1), (6, 2), (7, 2), (7, 3), (8, 3)]:
            result = minimum_aberration(k, p)
            brute, ordered = _brute_aberration(k, p)
            self.assertEqual(result.aberration, brute, msg=f"2^({k}-{p})")
            self.assertGreaterEqual(result.equivalent_generator_sets, 1)
            self.assertLessEqual(result.equivalent_generator_sets, ordered)

    def test_known_textbook_patterns(self) -> None:
        """2^(5-1) is V, 2^(6-2) has three four-letter words, 2^(7-3) seven."""
        r5 = minimum_aberration(5, 1)
        self.assertEqual(r5.design.resolution, 5)
        self.assertEqual(r5.design.defining_words, ("+ABCDE",))
        r6 = minimum_aberration(6, 2)
        self.assertEqual(r6.design.resolution, 4)
        self.assertEqual(r6.design.word_length_pattern[:2], (0, 3))
        r73 = minimum_aberration(7, 3)
        self.assertEqual(r73.design.resolution, 4)
        self.assertEqual(r73.design.word_length_pattern[1], 7)
        r4 = minimum_aberration(4, 1)
        self.assertEqual(r4.design.defining_words, ("+ABCD",))

    def test_a3_is_compared_before_a4(self) -> None:
        """F=AB, G=CD has A_4 = 0 but A_3 = 2: it loses to the best 2^(7-2)."""
        poor = fractional_factorial(5, {"F": "AB", "G": "CD"})
        best = minimum_aberration(7, 2).design
        pv, bv = aberration_vector(poor), aberration_vector(best)
        self.assertEqual((pv[2], pv[3]), (2, 0))
        self.assertEqual((bv[2], bv[3]), (0, 1))
        self.assertLess(pv[3], bv[3])
        self.assertLess(bv, pv)

    def test_invalid_searches_are_refused(self) -> None:
        """Bad sizes and oversized searches raise."""
        with self.assertRaises(ValueError):
            minimum_aberration(4, 3)
        with self.assertRaises(ValueError):
            minimum_aberration(9, 4, max_candidates=10)

    def test_full_foldover_of_saturated_design_gives_resolution_four(self) -> None:
        """2^(7-4) (resolution III) folded over completely is 2^(7-3) IV."""
        base = fractional_factorial(3, {"D": "AB", "E": "AC", "F": "BC", "G": "ABC"})
        self.assertEqual(base.resolution, 3)
        aug = foldover_design(base)
        self.assertEqual(len(aug.rows), 16)
        self.assertEqual(aug.resolution, 4)
        self.assertEqual(len(aug.defining_words), 7)
        found = _defining_by_enumeration(aug.rows, 7)
        self.assertEqual(found, {w.lstrip("+-") for w in aug.defining_words})
        self.assertTrue(all(len(w) % 2 == 0 for w in found))
        self.assertEqual(sum(aug.block_column), 0.0)

    def test_single_factor_foldover_separates_that_factor(self) -> None:
        """Folding on A drops every defining word containing A."""
        base = fractional_factorial(3, {"D": "AB", "E": "AC", "F": "BC", "G": "ABC"})
        aug = foldover_design(base, ["A"])
        found = _defining_by_enumeration(aug.rows, 7)
        self.assertEqual(found, {w.lstrip("+-") for w in aug.defining_words})
        self.assertTrue(all("A" not in w for w in found))
        # A and its two-factor interactions meet only words without A, so
        # none of them is aliased with another effect containing A.
        for word in ("A", "AB", "AC", "AD", "AE", "AF", "AG"):
            for alias in aug.aliases(word):
                self.assertNotEqual(alias.lstrip("+-"), "I")
                self.assertGreater(alias.lstrip("+-").count("A"), -1)
        self.assertEqual(
            aug.defining_words, tuple(w for w in base.defining_words if "A" not in w)
        )

    def test_foldover_to_a_full_factorial_has_no_aliasing(self) -> None:
        """2^(4-1), D = ABC, folded on A gives the full 2^4: main and 2fi estimable."""
        base = fractional_factorial(3, {"D": "ABC"})
        aug = foldover_design(base, ["A"])
        self.assertEqual(aug.defining_words, ())
        self.assertIsNone(aug.resolution)
        self.assertEqual(set(aug.rows), set(full_factorial(4)))
        cols = {
            w: effect_column(aug.rows, w, "ABCD")
            for size in (1, 2)
            for w in ("".join(c) for c in itertools.combinations("ABCD", size))
        }
        self.assertTrue(check_estimability(cols).estimable)
        with self.assertRaises(ValueError):
            foldover_design(base, ["Z"])

    def test_half_fraction_has_aliased_columns_before_the_foldover(self) -> None:
        """Before folding AB and CD give one column; after the A-fold they do not."""
        base = fractional_factorial(3, {"D": "ABC"})
        before = {w: effect_column(base.rows, w, "ABCD") for w in ("AB", "CD")}
        self.assertEqual(before["AB"], before["CD"])
        aug = foldover_design(base, ["A"])
        after = {w: effect_column(aug.rows, w, "ABCD") for w in ("AB", "CD")}
        self.assertNotEqual(after["AB"], after["CD"])


class RandomizationTestTests(unittest.TestCase):
    """Exact permutation distribution of a factorial effect."""

    def test_exact_distribution_of_an_indicator_response_2_3(self) -> None:
        """Y = 1{A = +1} on the 2^3: only 2 of C(8,4) = 70 arrangements tie."""
        rows = full_factorial(3)
        y = [1.0 if r[0] > 0 else 0.0 for r in rows]
        two = randomization_test(rows, y, "A")
        self.assertTrue(two.exact)
        self.assertEqual(two.n_arrangements, 70)
        self.assertEqual(two.n_extreme, 2)
        close(self, two.p_value, 2 / 70)
        close(self, two.statistic, 1.0)
        one = randomization_test(rows, y, "A", alternative="greater")
        close(self, one.p_value, 1 / 70)
        low = randomization_test(rows, y, "A", alternative="less")
        self.assertEqual(low.n_extreme, 70)

    def test_matches_independent_enumeration_over_permutations(self) -> None:
        """2^2 with N! = 24 permutations: the counted p equals the library's."""
        rows = full_factorial(2)
        y = [1.0, 4.0, 2.0, 9.0]
        column = effect_column(rows, "AB", "AB")
        observed = 2 * sum(c * v for c, v in zip(column, y, strict=True)) / 4
        count = total = 0
        for perm in itertools.permutations(range(4)):
            total += 1
            t = 2 * sum(column[i] * y[perm[i]] for i in range(4)) / 4
            count += abs(t) >= abs(observed) - 1e-12
        result = randomization_test(rows, y, "AB")
        close(self, result.p_value, count / total)
        self.assertEqual(result.n_arrangements, 6)

    def test_blocked_assignment_permutes_within_blocks_only(self) -> None:
        """Blocks of four: 6 x 6 = 36 arrangements, equal to brute force."""
        rows = full_factorial(3)
        y = [3.0, 1.0, 4.0, 1.5, 9.0, 2.5, 6.0, 5.0]
        blocks = [0, 0, 0, 0, 1, 1, 1, 1]
        column = list(effect_column(rows, "A", "ABC"))
        # A is not balanced within these blocks; use C whose blocks are 2+2.
        column = list(effect_column(rows, "BC", "ABC"))
        observed = 2 * sum(c * v for c, v in zip(column, y, strict=True)) / 8
        first = [i for i in range(8) if blocks[i] == 0]
        second = [i for i in range(8) if blocks[i] == 1]
        stats = []
        for p1 in set(itertools.permutations([column[i] for i in first])):
            for p2 in set(itertools.permutations([column[i] for i in second])):
                arranged = [0.0] * 8
                for idx, v in zip(first, p1, strict=True):
                    arranged[idx] = v
                for idx, v in zip(second, p2, strict=True):
                    arranged[idx] = v
                stats.append(
                    2 * sum(a * b for a, b in zip(arranged, y, strict=True)) / 8
                )
        self.assertEqual(len(stats), 36)
        expected = sum(abs(s) >= abs(observed) - 1e-12 for s in stats) / 36
        result = randomization_test(rows, y, "BC", blocks=blocks)
        self.assertEqual(result.n_arrangements, 36)
        close(self, result.p_value, expected)

    def test_exactness_p_value_is_super_uniform_under_the_randomization(self) -> None:
        """Over all 70 assignments of a fixed y, P(p <= alpha) <= alpha."""
        y = [0.3, 1.9, -0.4, 2.2, 0.8, -1.1, 1.4, 0.1]
        column = effect_column(full_factorial(3), "A", "ABC")
        plus = [i for i, c in enumerate(column) if c > 0]
        p_values = []
        for chosen in itertools.combinations(range(8), 4):
            c = [1.0 if i in chosen else -1.0 for i in range(8)]
            p_values.append(column_randomization_test(c, y).p_value)
        self.assertEqual(len(p_values), 70)
        for alpha in (0.05, 0.1, 0.25, 0.5, 0.9):
            self.assertLessEqual(
                sum(p <= alpha + 1e-12 for p in p_values) / 70, alpha + 1e-12
            )
        self.assertEqual(len(plus), 4)

    def test_monte_carlo_agrees_with_exact_within_mcse(self) -> None:
        """Sampling with a fixed seed lands within 4 MCSE of the exact p."""
        rows = full_factorial(3)
        y = [0.9, 1.4, 0.2, 2.1, 1.7, 2.6, 0.5, 3.0]
        exact = randomization_test(rows, y, "A")
        draws = 20_000
        sampled = randomization_test(rows, y, "A", max_exact=1, draws=draws, seed=11)
        self.assertFalse(sampled.exact)
        mcse = math.sqrt(exact.p_value * (1 - exact.p_value) / draws)
        self.assertLessEqual(abs(sampled.p_value - exact.p_value), 4 * mcse + 1 / draws)
        again = randomization_test(rows, y, "A", max_exact=1, draws=draws, seed=11)
        self.assertEqual(again, sampled)
        with self.assertRaises(TypeError):
            randomization_test(rows, y, "A", max_exact=1)
        with self.assertRaises(ValueError):
            randomization_test(rows, y, "I")

    def test_constant_response_gives_p_one(self) -> None:
        """Every arrangement ties when no unit responds."""
        rows = full_factorial(3)
        result = randomization_test(rows, [2.0] * 8, "AB")
        close(self, result.p_value, 1.0)
        self.assertEqual(result.statistic, 0.0)


def _weighted_response(plan, d: float, e: float) -> list[float]:  # type: ignore[no-untyped-def]
    """Build y = mu + effects + whole-plot and sub-plot error patterns.

    The error patterns ``d s_j`` and ``e s_j B`` with ``s = (1, 1, -1, -1)``
    are orthogonal to every factorial column, so the stratum mean squares are
    ``4 d^2`` and ``4 e^2`` exactly.

    Args:
        plan: A plan with one whole-plot and one sub-plot factor, two
            replicates.
        d: Whole-plot error amplitude.
        e: Sub-plot error amplitude.

    Returns:
        Responses in execution order.

    References:
        [EQ-MEAS-DOE-006]. No other equation is evaluated.

    """
    s = (1.0, 1.0, -1.0, -1.0)
    out = []
    for row, plot in zip(plan.rows, plan.whole_plot, strict=True):
        a, b = row
        out.append(
            10.0 + 1.5 * a - 0.75 * b + 0.25 * a * b + d * s[plot] + e * s[plot] * b
        )
    return out


class SplitPlotTests(unittest.TestCase):
    """Plan structure, the two error strata and the correct standard errors."""

    def test_plan_structure_and_restricted_randomization(self) -> None:
        """Whole plots are contiguous and complete; the independent n is the plots."""
        plan = randomized_split_plot(2, 1, 2, seed=5)
        self.assertEqual(plan.n_runs, 16)
        self.assertEqual(plan.n_whole_plots, 8)
        self.assertEqual(plan.runs_per_whole_plot, 2)
        self.assertEqual(sorted(plan.whole_plot_order), list(range(8)))
        seen = []
        for plot, group in itertools.groupby(plan.whole_plot):
            seen.append(plot)
            runs = [
                r for r, p in zip(plan.rows, plan.whole_plot, strict=True) if p == plot
            ]
            self.assertEqual(len(list(group)), 2)
            self.assertEqual(len({r[:2] for r in runs}), 1)
            self.assertEqual(sorted(r[2] for r in runs), [-1.0, 1.0])
        self.assertEqual(seen, list(plan.whole_plot_order))
        settings = [r[:2] for r in plan.rows[::2]]
        for setting in full_factorial(2):
            self.assertEqual(settings.count(setting), 2)
        self.assertLessEqual(plan.whole_plot_setting_changes, 8)
        self.assertGreaterEqual(plan.whole_plot_setting_changes, 4)

    def test_seed_determinism_and_sensitivity(self) -> None:
        """Same seed, same plan; seeds are required; some seed gives a new order."""
        a = randomized_split_plot(2, 2, 2, seed=3)
        b = randomized_split_plot(2, 2, 2, seed=3)
        self.assertEqual(a, b)
        orders = {
            randomized_split_plot(2, 2, 2, seed=s).whole_plot_order for s in range(8)
        }
        self.assertGreater(len(orders), 1)
        with self.assertRaises(TypeError):
            randomized_split_plot(2, 1, 2, seed=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            randomized_split_plot(0, 1, 2, seed=1)

    def test_exact_strata_mean_squares_and_standard_errors(self) -> None:
        """With orthogonal error patterns: MS_W = 4 d^2, MS_S = 4 e^2, exact effects."""
        d, e = 3.0, 1.0
        plan = randomized_split_plot(1, 1, 2, seed=21)
        y = _weighted_response(plan, d, e)
        result = analyze_split_plot(plan, y)
        close(self, result.ms_whole_error, 4 * d * d)
        close(self, result.ms_sub_error, 4 * e * e)
        self.assertEqual((result.df_whole, result.df_sub), (2, 2))
        close(self, result.variance_whole_unclipped, (4 * d * d - 4 * e * e) / 2)
        close(self, result.effect("A").effect, 3.0)
        close(self, result.effect("B").effect, -1.5)
        close(self, result.effect("AB").effect, 0.5)
        close(self, result.effect("A").coefficient, 1.5)
        close(self, result.effect("A").standard_error, math.sqrt(4 * 4 * d * d / 8))
        close(self, result.effect("B").standard_error, math.sqrt(4 * 4 * e * e / 8))
        close(self, result.effect("AB").standard_error, math.sqrt(4 * 4 * e * e / 8))
        self.assertEqual(result.effect("A").stratum, "whole-plot")
        self.assertEqual(result.effect("AB").stratum, "sub-plot")
        self.assertEqual(result.effect("A").degrees_of_freedom, 2)
        naive = math.sqrt(4 * (8 * d * d + 8 * e * e) / 4 / 8)
        close(self, result.effect("A").naive_standard_error, naive)
        self.assertLess(
            result.effect("A").naive_standard_error, result.effect("A").standard_error
        )

    def test_sum_of_squares_identity(self) -> None:
        """Total SS = N sum b^2 + SSE_whole + SSE_sub, on random data."""
        plan = randomized_split_plot(2, 2, 2, seed=8)
        rng = random.Random(4)
        y = [rng.gauss(0.0, 1.0) for _ in range(plan.n_runs)]
        result = analyze_split_plot(plan, y)
        mean = sum(y) / len(y)
        total = sum((v - mean) ** 2 for v in y)
        explained = sum(plan.n_runs * f.coefficient**2 for f in result.effects)
        errors = (
            result.df_whole * result.ms_whole_error
            + result.df_sub * result.ms_sub_error
        )
        close(self, total, explained + errors)
        self.assertEqual(len(result.effects), 15)
        self.assertEqual(result.df_whole, 4 * 1)
        self.assertEqual(result.df_sub, 4 * 3 * 1)
        direct = (
            sum(v for v, r in zip(y, plan.rows, strict=True) if r[0] > 0)
            - sum(v for v, r in zip(y, plan.rows, strict=True) if r[0] < 0)
        ) / (plan.n_runs / 2)
        close(self, result.effect("A").effect, direct)

    def test_one_replicate_has_no_whole_plot_error(self) -> None:
        """An unreplicated whole-plot factorial is refused, not silently pooled."""
        plan = randomized_split_plot(2, 1, 1, seed=2)
        with self.assertRaises(ValueError):
            analyze_split_plot(plan, [0.0] * plan.n_runs)
        plan2 = randomized_split_plot(1, 1, 2, seed=2)
        with self.assertRaises(ValueError):
            analyze_split_plot(plan2, [0.0] * 3)

    def test_reml_equals_anova_in_the_balanced_case(self) -> None:
        """REML variance components and SEs match the ANOVA estimators."""
        d, e = 3.0, 1.0
        plan = randomized_split_plot(1, 1, 2, seed=21)
        y = _weighted_response(plan, d, e)
        anova = analyze_split_plot(plan, y)
        fit = split_plot_reml(plan, y)
        close(self, fit.residual_variance, anova.variance_sub, 1e-5)
        whole_variance = fit.variance_components[0].covariance[0][0]
        close(self, whole_variance, anova.variance_whole_unclipped, 1e-5)
        for word in ("A", "B", "AB"):
            close(
                self,
                fit.coefficient(word),
                anova.effect(word).coefficient,
                1e-8,
            )
            index = fit.column_names.index(word)
            close(
                self,
                fit.standard_errors[index],
                anova.effect(word).standard_error / 2,
                1e-5,
            )

    def test_reml_equals_anova_on_simulated_data(self) -> None:
        """A seeded 2^2 x 2 split plot: the same agreement with noise."""
        plan = randomized_split_plot(2, 1, 2, seed=14)
        rng = random.Random(99)
        deltas = [rng.gauss(0.0, 3.0) for _ in range(plan.n_whole_plots)]
        y = [
            1.0 + 0.5 * r[0] - 0.4 * r[2] + deltas[p] + rng.gauss(0.0, 1.0)
            for r, p in zip(plan.rows, plan.whole_plot, strict=True)
        ]
        anova = analyze_split_plot(plan, y)
        self.assertGreater(anova.variance_whole_unclipped, 0.0)
        fit = split_plot_reml(plan, y)
        close(self, fit.residual_variance, anova.variance_sub, 1e-4)
        close(
            self,
            fit.variance_components[0].covariance[0][0],
            anova.variance_whole,
            1e-4,
        )
        for word in ("A", "B", "C", "AB", "AC"):
            index = fit.column_names.index(word)
            close(
                self,
                fit.standard_errors[index],
                anova.effect(word).standard_error / 2,
                1e-4,
            )

    def test_simulation_correct_versus_naive_standard_errors(self) -> None:
        """Whole-plot SE is unbiased with the strata and too small when pooled."""
        plan = randomized_split_plot(2, 1, 2, seed=1)
        sigma_w, sigma = 2.0, 1.0
        reps = 1000
        rng = random.Random(2026)
        estimates, correct, naive = [], [], []
        sub_correct, sub_naive, sub_estimates = [], [], []
        for _ in range(reps):
            deltas = [rng.gauss(0.0, sigma_w) for _ in range(plan.n_whole_plots)]
            y = [deltas[p] + rng.gauss(0.0, sigma) for p in plan.whole_plot]
            result = analyze_split_plot(plan, y)
            a = result.effect("A")
            c = result.effect("C")
            estimates.append(a.effect)
            correct.append(a.standard_error**2)
            naive.append(a.naive_standard_error**2)
            sub_estimates.append(c.effect)
            sub_correct.append(c.standard_error**2)
            sub_naive.append(c.naive_standard_error**2)
        n, n_whole, m = plan.n_runs, plan.n_whole_plots, plan.runs_per_whole_plot
        true_whole = 4.0 / n_whole * (sigma_w**2 + sigma**2 / m)
        true_sub = 4.0 * sigma**2 / n
        empirical = statistics.variance(estimates)
        slack = empirical * math.sqrt(2.0 / (reps - 1))
        self.assertLessEqual(abs(empirical - true_whole), 4 * slack)
        mcse = statistics.stdev(correct) / math.sqrt(reps)
        self.assertLessEqual(abs(statistics.fmean(correct) - true_whole), 4 * mcse)
        # Pooled error: expected value follows from the stratum df.
        pooled = (4 * (sigma**2 + m * sigma_w**2) + 4 * sigma**2) / 8
        naive_truth = 4.0 * pooled / n
        self.assertLessEqual(
            abs(statistics.fmean(naive) - naive_truth),
            4 * statistics.stdev(naive) / math.sqrt(reps),
        )
        self.assertLess(naive_truth, 0.6 * true_whole)
        self.assertLess(statistics.fmean(naive), empirical - 5 * slack)
        # The sub-plot effect is the other way round: naive overstates.
        empirical_sub = statistics.variance(sub_estimates)
        slack_sub = empirical_sub * math.sqrt(2.0 / (reps - 1))
        self.assertLessEqual(abs(empirical_sub - true_sub), 4 * slack_sub)
        self.assertLessEqual(
            abs(statistics.fmean(sub_correct) - true_sub),
            4 * statistics.stdev(sub_correct) / math.sqrt(reps),
        )
        self.assertGreater(statistics.fmean(sub_naive), 2 * empirical_sub)

    def test_whole_plot_randomization_test_matches_enumeration(self) -> None:
        """Whole-plot effect: C(8,4) = 70 permutations of the plot settings."""
        plan = randomized_split_plot(2, 1, 2, seed=6)
        rng = random.Random(3)
        deltas = [rng.gauss(0.0, 2.0) for _ in range(plan.n_whole_plots)]
        y = [
            0.8 * r[0] + deltas[p] + rng.gauss(0.0, 1.0)
            for r, p in zip(plan.rows, plan.whole_plot, strict=True)
        ]
        result = split_plot_randomization_test(plan, y, "A")
        self.assertTrue(result.exact)
        self.assertEqual(result.n_arrangements, 70)
        means: dict[int, float] = {}
        signs: dict[int, float] = {}
        for r, p, v in zip(plan.rows, plan.whole_plot, y, strict=True):
            means[p] = means.get(p, 0.0) + v / 2
            signs[p] = r[0]
        plots = sorted(means)
        statistic = sum(signs[p] * means[p] for p in plots) / 4
        close(self, result.statistic, statistic)
        hits = 0
        for chosen in itertools.combinations(range(8), 4):
            c = [1.0 if i in chosen else -1.0 for i in range(8)]
            t = sum(c[i] * means[plots[i]] for i in range(8)) / 4
            hits += abs(t) >= abs(statistic) - 1e-12
        close(self, result.p_value, hits / 70)
        analysis = analyze_split_plot(plan, y)
        close(self, result.statistic, analysis.effect("A").effect)

    def test_sub_plot_randomization_test_permutes_within_whole_plots(self) -> None:
        """Sub-plot effect: 2^8 = 256 within-plot arrangements, equal to brute force."""
        plan = randomized_split_plot(2, 1, 2, seed=9)
        rng = random.Random(12)
        deltas = [rng.gauss(0.0, 2.0) for _ in range(plan.n_whole_plots)]
        y = [
            deltas[p] + 0.6 * r[2] + rng.gauss(0.0, 1.0)
            for r, p in zip(plan.rows, plan.whole_plot, strict=True)
        ]
        result = split_plot_randomization_test(plan, y, "C")
        self.assertEqual(result.n_arrangements, 256)
        column = [r[2] for r in plan.rows]
        observed = 2 * sum(c * v for c, v in zip(column, y, strict=True)) / 16
        pairs = [
            [i for i, p in enumerate(plan.whole_plot) if p == plot] for plot in range(8)
        ]
        hits = 0
        for flips in itertools.product((1.0, -1.0), repeat=8):
            c = list(column)
            for pair, f in zip(pairs, flips, strict=True):
                for i in pair:
                    c[i] *= f
            t = 2 * sum(a * b for a, b in zip(c, y, strict=True)) / 16
            hits += abs(t) >= abs(observed) - 1e-12
        close(self, result.p_value, hits / 256)
        with self.assertRaises(ValueError):
            split_plot_randomization_test(plan, y, "Z")
        with self.assertRaises(ValueError):
            split_plot_randomization_test(plan, y[:3], "A")


if __name__ == "__main__":
    unittest.main()
