"""Tests for split-plot optimal design and the aberration of two-level designs.

The roadmap fixture ``FX-07-PB12`` (the 12-run cyclic Plackett-Burman design,
interaction columns correlated ``+-1/3`` with the other main effects) is used
for the generalized resolution. Every other oracle is named without the
``FX-`` prefix and is recomputed here by a route independent of the code
under test:

* the split-plot information against a dense generalized-least-squares
  computation ``X' V^-1 X`` with ``V = I + eta Z Z'`` built as an ``n x n``
  matrix and inverted by Gaussian elimination written in this file;
* the criterion at a whole-plot variance of zero against the determinant of
  ``X'X`` by elimination (the completely randomized criterion);
* the coordinate exchange against the brute-force enumeration of every
  design on small candidate grids;
* the J-characteristics, the generalized word-length pattern and the
  resolution of the Plackett-Burman design and of its projections against a
  direct enumeration of column products with exact fractions;
* the pattern of regular fractions against the existing ordinary
  word-length vector of :mod:`uncertis.measurement.design.factorial.two_level`;
* the identity ``sum_S J_S^2 = 2^k sum_g m_g^2`` (``m_g`` the multiplicities
  of the distinct runs), derived in the record of [EQ-MEAS-DOE-085].

References:
    [EQ-MEAS-DOE-080], [EQ-MEAS-DOE-081], [EQ-MEAS-DOE-082],
    [EQ-MEAS-DOE-083], [EQ-MEAS-DOE-084], [EQ-MEAS-DOE-085].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections import Counter
from fractions import Fraction

from uncertis.measurement.design import (
    compare_aberration,
    generalized_word_length_pattern,
    j_characteristic,
    minimum_aberration_index,
    projection_aberration_ranking,
    split_plot_coordinate_exchange,
    split_plot_d_criterion,
    split_plot_information,
    split_plot_model_matrix,
)
from uncertis.measurement.design.factorial.two_level import (
    aberration_vector,
    fractional_factorial,
    minimum_aberration,
    plackett_burman_12,
)

# ----------------------------------------------------------------------
# Independent dense helpers (no call to the code under test)
# ----------------------------------------------------------------------


def gauss_inverse(a: list[list[float]]) -> list[list[float]]:
    """Invert a square matrix by Gauss-Jordan elimination with pivoting.

    Args:
        a: Square matrix.

    Returns:
        The inverse.

    References:
        [EQ-MEAS-DOE-080]. No mathematical equation of the package is used.

    """
    n = len(a)
    m = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        d = m[c][c]
        m[c] = [x / d for x in m[c]]
        for r in range(n):
            if r != c:
                f = m[r][c]
                if f != 0.0:
                    m[r] = [x - f * y for x, y in zip(m[r], m[c], strict=True)]
    return [row[n:] for row in m]


def gauss_logdet(a: list[list[float]]) -> float:
    """Return ``log |det a|`` by elimination with partial pivoting.

    Args:
        a: Square matrix with a positive determinant.

    Returns:
        The log determinant, minus infinity for a singular matrix.

    References:
        [EQ-MEAS-DOE-081]. No mathematical equation of the package is used.

    """
    n = len(a)
    m = [row[:] for row in a]
    total = 0.0
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-13:
            return -math.inf
        m[c], m[piv] = m[piv], m[c]
        total += math.log(abs(m[c][c]))
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            m[r] = [x - f * y for x, y in zip(m[r], m[c], strict=True)]
    return total


def dense_gls_information(
    plots: list[list[list[float]]], eta: float, model: str
) -> list[list[float]]:
    """Return ``X' V^-1 X`` with the full ``n x n`` covariance ``I + eta Z Z'``.

    Args:
        plots: Whole plots of runs.
        eta: Variance ratio.
        model: Model name.

    Returns:
        The dense information matrix.

    References:
        [EQ-MEAS-DOE-080]. No mathematical equation of the package is used.

    """
    runs = [run for plot in plots for run in plot]
    x = split_plot_model_matrix(runs, model)
    owner = [i for i, plot in enumerate(plots) for _ in plot]
    n = len(runs)
    v = [
        [
            (1.0 if a == b else 0.0) + (eta if owner[a] == owner[b] else 0.0)
            for b in range(n)
        ]
        for a in range(n)
    ]
    vinv = gauss_inverse(v)
    p = len(x[0])
    vx = [
        [sum(vinv[a][c] * x[c][j] for c in range(n)) for j in range(p)]
        for a in range(n)
    ]
    return [
        [sum(x[a][i] * vx[a][j] for a in range(n)) for j in range(p)] for i in range(p)
    ]


def random_plots(
    rng: random.Random, sizes: list[int], q: int, levels: tuple[float, ...]
) -> list[list[list[float]]]:
    """Draw a random layout of whole plots.

    Args:
        rng: Random source.
        sizes: Runs per whole plot.
        q: Number of factors.
        levels: Candidate levels.

    Returns:
        Whole plots of runs.

    References:
        [EQ-MEAS-DOE-080]. No mathematical equation is evaluated.

    """
    return [[[rng.choice(levels) for _ in range(q)] for _ in range(s)] for s in sizes]


class SplitPlotInformationTests(unittest.TestCase):
    """The information and the criterion against dense computations."""

    def test_information_equals_dense_gls(self) -> None:
        """EQ-MEAS-DOE-080: Woodbury information equals the dense X'V^-1 X."""
        rng = random.Random(20261203)
        worst = 0.0
        for sizes in ([4, 4, 4], [2, 3, 5, 1], [3, 3, 3, 3, 2]):
            for model in ("main", "interactions", "quadratic"):
                plots = random_plots(rng, sizes, 3, (-1.0, 0.0, 1.0))
                for eta in (0.0, 0.3, 1.0, 5.0, 250.0):
                    fast = split_plot_information(plots, eta, model)
                    dense = dense_gls_information(plots, eta, model)
                    scale = max(abs(x) for row in dense for x in row)
                    gap = max(
                        abs(f - d)
                        for rf, rd in zip(fast, dense, strict=True)
                        for f, d in zip(rf, rd, strict=True)
                    )
                    worst = max(worst, gap / scale)
        self.assertLess(worst, 1e-12)

    def test_information_is_symmetric_and_monotone_in_eta(self) -> None:
        """EQ-MEAS-DOE-081: larger whole-plot variance cannot add information."""
        plots = random_plots(random.Random(5), [3, 3, 4], 2, (-1.0, 1.0))
        info = split_plot_information(plots, 0.7, "interactions")
        for a in range(len(info)):
            for b in range(len(info)):
                self.assertEqual(info[a][b], info[b][a])
        values = [
            split_plot_d_criterion(plots, eta, "main") for eta in (0.0, 0.1, 1.0, 10.0)
        ]
        for lo, hi in zip(values[1:], values[:-1], strict=True):
            self.assertLessEqual(lo, hi + 1e-12)

    def test_criterion_at_zero_variance_is_the_crd_criterion(self) -> None:
        """EQ-MEAS-DOE-081: eta = 0 gives log det X'X of the pooled model."""
        rng = random.Random(77)
        for model in ("main", "interactions", "quadratic"):
            expected = -math.inf
            while math.isinf(expected):
                plots = random_plots(rng, [4, 4, 4, 4], 3, (-1.0, 0.0, 1.0))
                runs = [run for plot in plots for run in plot]
                x = split_plot_model_matrix(runs, model)
                p = len(x[0])
                xtx = [
                    [sum(row[i] * row[j] for row in x) for j in range(p)]
                    for i in range(p)
                ]
                expected = gauss_logdet(xtx)
            got = split_plot_d_criterion(plots, 0.0, model)
            self.assertAlmostEqual(got / expected, 1.0, delta=1e-12)

    def test_singular_information_is_minus_infinity(self) -> None:
        """EQ-MEAS-DOE-081: a design with fewer runs than terms is singular."""
        plots = [[[1.0, 1.0]], [[-1.0, 1.0]]]
        self.assertEqual(split_plot_d_criterion(plots, 1.0, "interactions"), -math.inf)

    def test_input_validation(self) -> None:
        """EQ-MEAS-DOE-080: refused inputs."""
        good = [[[1.0, -1.0], [1.0, 1.0]]]
        with self.assertRaises(ValueError):
            split_plot_information(good, -1.0)
        with self.assertRaises(ValueError):
            split_plot_information(good, 1.0, "cubic")
        with self.assertRaises(ValueError):
            split_plot_information([], 1.0)
        with self.assertRaises(ValueError):
            split_plot_information([[[1.0, 2.0], [1.0]]], 1.0)
        with self.assertRaises(ValueError):
            split_plot_coordinate_exchange([2], 1, 1, 1.0, levels=(1.0, 1.0))
        with self.assertRaises(ValueError):
            split_plot_coordinate_exchange([], 1, 1, 1.0)
        with self.assertRaises(ValueError):
            split_plot_coordinate_exchange([2], 0, 0, 1.0)
        with self.assertRaises(ValueError):
            split_plot_coordinate_exchange([2], 1, 1, 1.0, starts=0)


def enumerate_best(
    sizes: list[int],
    n_hard: int,
    n_easy: int,
    eta: float,
    model: str,
    levels: tuple[float, ...],
    *,
    route: str = "dense",
) -> tuple[float, int, int]:
    """Enumerate every design on the grid and return the best criterion.

    The criterion is evaluated from the dense ``X' V^-1 X`` of this file
    (``route="dense"``), from ``X'X`` of the pooled model (``"crd"``, valid
    at ``eta = 0``) or from the code under test (``"module"``, whose
    agreement with the dense route is checked separately).

    Args:
        sizes: Runs per whole plot.
        n_hard: Number of hard-to-change factors.
        n_easy: Number of easy-to-change factors.
        eta: Variance ratio.
        model: Model name.
        levels: Candidate levels.
        route: How the criterion is evaluated.

    Returns:
        The best log determinant, the number of designs attaining it
        (within 1e-9) and the number of designs.

    References:
        [EQ-MEAS-DOE-082]. No mathematical equation of the package is used.

    """
    hard_settings = list(itertools.product(levels, repeat=n_hard))
    n_runs = sum(sizes)
    easy_settings = list(itertools.product(levels, repeat=n_easy))
    values: list[float] = []
    for hard in itertools.product(hard_settings, repeat=len(sizes)):
        for easy in itertools.product(easy_settings, repeat=n_runs):
            plots = []
            k = 0
            for i, size in enumerate(sizes):
                plots.append([[*hard[i], *easy[k + r]] for r in range(size)])
                k += size
            if route == "dense":
                values.append(gauss_logdet(dense_gls_information(plots, eta, model)))
            elif route == "crd":
                x = split_plot_model_matrix([r for p in plots for r in p], model)
                p_ = len(x[0])
                xtx = [
                    [sum(row[i] * row[j] for row in x) for j in range(p_)]
                    for i in range(p_)
                ]
                values.append(gauss_logdet(xtx))
            else:
                values.append(split_plot_d_criterion(plots, eta, model))
    best = max(values)
    return best, sum(1 for v in values if v > best - 1e-9), len(values)


class SplitPlotExchangeTests(unittest.TestCase):
    """The coordinate exchange against enumeration."""

    def test_exchange_finds_enumerated_optimum_three_levels(self) -> None:
        """EQ-MEAS-DOE-082: three plots of two runs, one hard and one easy factor."""
        for eta in (0.5, 2.0):
            best, count, total = enumerate_best(
                [2, 2, 2],
                1,
                1,
                eta,
                "interactions",
                (-1.0, 0.0, 1.0),
                route="dense" if eta == 0.5 else "module",
            )
            self.assertEqual(total, 27 * 729)
            result = split_plot_coordinate_exchange(
                [2, 2, 2], 1, 1, eta, starts=12, seed=20261203
            )
            self.assertAlmostEqual(result.log_det, best, delta=1e-9)
            self.assertGreater(count, 0)
            self.assertEqual(result.starts, 12)
            self.assertEqual(len(result.start_log_dets), 12)
            self.assertAlmostEqual(
                gauss_logdet(
                    dense_gls_information(
                        [[list(r) for r in p] for p in result.plots],
                        eta,
                        "interactions",
                    )
                ),
                result.log_det,
                delta=1e-9,
            )

    def test_exchange_finds_enumerated_optimum_two_hard_factors(self) -> None:
        """EQ-MEAS-DOE-082: two hard factors and one easy factor, two levels."""
        eta = 1.0
        best, count, total = enumerate_best([2, 2, 2], 2, 1, eta, "main", (-1.0, 1.0))
        self.assertEqual(total, 4096)
        result = split_plot_coordinate_exchange(
            [2, 2, 2], 2, 1, eta, model="main", levels=(-1.0, 1.0), starts=12, seed=3
        )
        self.assertAlmostEqual(result.log_det, best, delta=1e-9)
        self.assertGreater(count, 0)

    def test_exchange_at_zero_variance_equals_crd_optimum(self) -> None:
        """EQ-MEAS-DOE-081: eta = 0 exchange equals the enumerated pooled optimum."""
        best, _, _ = enumerate_best(
            [2, 2, 2], 1, 1, 0.0, "interactions", (-1.0, 0.0, 1.0), route="crd"
        )
        result = split_plot_coordinate_exchange(
            [2, 2, 2], 1, 1, 0.0, starts=12, seed=11
        )
        self.assertAlmostEqual(result.log_det, best, delta=1e-9)

    def test_hard_factor_constant_within_whole_plot(self) -> None:
        """EQ-MEAS-DOE-082: hard-to-change settings are shared in a whole plot."""
        result = split_plot_coordinate_exchange(
            [3, 4, 3, 2], 2, 2, 1.0, model="main", starts=4, seed=9
        )
        for plot in result.plots:
            for run in plot:
                self.assertEqual(run[:2], plot[0][:2])
        self.assertEqual([len(p) for p in result.plots], [3, 4, 3, 2])

    def test_seeded_search_is_reproducible(self) -> None:
        """EQ-MEAS-DOE-082: the same seed gives the same design."""
        first = split_plot_coordinate_exchange([2, 2, 2], 1, 1, 1.0, starts=3, seed=42)
        second = split_plot_coordinate_exchange([2, 2, 2], 1, 1, 1.0, starts=3, seed=42)
        self.assertEqual(first, second)

    def test_quadratic_search_reaches_a_nonsingular_design(self) -> None:
        """EQ-MEAS-DOE-082: 16 runs, 3 factors, second-order model."""
        result = split_plot_coordinate_exchange(
            [4, 4, 4, 4], 1, 2, 1.0, model="quadratic", starts=5, seed=1
        )
        self.assertTrue(math.isfinite(result.log_det))
        self.assertEqual(result.log_det, max(result.start_log_dets))
        dense = gauss_logdet(
            dense_gls_information(
                [[list(r) for r in p] for p in result.plots], 1.0, "quadratic"
            )
        )
        self.assertAlmostEqual(dense, result.log_det, delta=1e-9)


# ----------------------------------------------------------------------
# Aberration of two-level designs
# ----------------------------------------------------------------------

PB12_GENERATOR_FX_07_PB12 = (1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1)


def pb12_from_fixture() -> list[list[int]]:
    """Build the 12-run design from the generator row of FX-07-PB12.

    Returns:
        Twelve rows of eleven signs.

    References:
        [REF-PLACKETT-BURMAN-1946]. No mathematical equation is evaluated.

    """
    g = PB12_GENERATOR_FX_07_PB12
    rows = [[g[(j - i) % 11] for j in range(11)] for i in range(11)]
    rows.append([-1] * 11)
    return rows


def enumerate_pattern(
    rows: list[list[int]],
) -> tuple[tuple[Fraction, ...], list[int], list[int]]:
    """Enumerate the column products of every subset directly.

    Args:
        rows: Rows of signs.

    Returns:
        The pattern ``A_s`` as exact fractions, and the per-size maximum
        ``|J|`` and the per-size count of subsets with ``J != 0``.

    References:
        [EQ-MEAS-DOE-083]. No mathematical equation of the package is used.

    """
    n, k = len(rows), len(rows[0])
    a = [Fraction(0)] * (k + 1)
    peak = [0] * (k + 1)
    nonzero = [0] * (k + 1)
    for size in range(1, k + 1):
        for cols in itertools.combinations(range(k), size):
            j = 0
            for row in rows:
                prod = 1
                for c in cols:
                    prod *= row[c]
                j += prod
            a[size] += Fraction(j * j, n * n)
            peak[size] = max(peak[size], abs(j))
            nonzero[size] += j != 0
    return tuple(a[1:]), peak[1:], nonzero[1:]


class PlackettBurmanAberrationTests(unittest.TestCase):
    """The 12-run design and its projections."""

    def test_fx_07_pb12_matches_the_existing_design(self) -> None:
        """FX-07-PB12: the fixture generator reproduces plackett_burman_12."""
        ours = [[int(x) for x in row] for row in plackett_burman_12()]
        self.assertEqual(ours, pb12_from_fixture())

    def test_fx_07_pb12_gwlp_by_enumeration(self) -> None:
        """FX-07-PB12: the pattern equals direct enumeration of column products."""
        rows = pb12_from_fixture()
        result = generalized_word_length_pattern(rows)
        expected, peak, nonzero = enumerate_pattern(rows)
        self.assertEqual(result.exact_pattern, expected)
        self.assertEqual(list(result.max_abs_j), peak)
        # Columns are balanced and orthogonal: J_1 = J_2 = 0 (strength 2).
        self.assertEqual(peak[:2], [0, 0])
        self.assertEqual(result.strength, 2)
        # Every three columns have |J| in {0, 4}: all 165 triples are 4 (the
        # +-1/3 correlation of an interaction column with a third main effect
        # of FX-07-PB12, times 12 runs).
        self.assertEqual(peak[2], 4)
        self.assertEqual(nonzero[2], math.comb(11, 3))
        self.assertEqual(result.exact_pattern[2], Fraction(165 * 16, 144))
        # Generalized resolution 3 + 1 - 4/12 = 11/3.
        self.assertAlmostEqual(result.resolution, 11.0 / 3.0, delta=1e-14)

    def test_fx_07_pb12_correlation_link(self) -> None:
        """FX-07-PB12: J_{ABC} / n equals the correlation of AB with C."""
        rows = pb12_from_fixture()
        for a, b, c in itertools.combinations(range(11), 3):
            corr = sum(r[a] * r[b] * r[c] for r in rows) / 12.0
            self.assertEqual(abs(corr), 1.0 / 3.0)
            self.assertEqual(j_characteristic(rows, (a, b, c)), round(12 * corr))

    def test_fx_07_pb12_projection_resolutions_by_enumeration(self) -> None:
        """FX-07-PB12: projections onto 3 to 6 columns, ranking against enumeration."""
        rows = pb12_from_fixture()
        for size in (3, 4, 5, 6):
            ranking = projection_aberration_ranking(rows, size)
            self.assertEqual(len(ranking), math.comb(11, size))
            expected_counts: Counter[tuple[Fraction, ...]] = Counter()
            expected_res: dict[tuple[Fraction, ...], float] = {}
            for cols in itertools.combinations(range(11), size):
                sub = [[row[c] for c in cols] for row in rows]
                pattern, peak, _ = enumerate_pattern(sub)
                expected_counts[pattern] += 1
                first = next(s for s in range(size) if peak[s] > 0)
                expected_res[pattern] = (first + 1) + 1.0 - peak[first] / 12.0
            got_counts: Counter[tuple[Fraction, ...]] = Counter(
                item.pattern.exact_pattern for item in ranking
            )
            self.assertEqual(got_counts, expected_counts)
            for item in ranking:
                self.assertAlmostEqual(
                    item.pattern.resolution,
                    expected_res[item.pattern.exact_pattern],
                    delta=1e-14,
                )
            # The ranking is sorted by the exact pattern.
            keys = [item.pattern.exact_pattern for item in ranking]
            self.assertEqual(keys, sorted(keys))
        # Projections onto 3 and 4 columns have one pattern each; those onto
        # 5 columns split into two classes of 396 and 66 projections.
        self.assertEqual(
            sorted(
                Counter(
                    i.pattern.exact_pattern
                    for i in projection_aberration_ranking(rows, 5)
                ).values()
            ),
            [66, 396],
        )

    def test_projection_4_resolution_value(self) -> None:
        """FX-07-PB12: a 4-column projection has A = (0, 0, 4/9, 1/9) and R = 11/3."""
        item = projection_aberration_ranking(pb12_from_fixture(), 4)[0]
        self.assertEqual(
            item.pattern.exact_pattern,
            (Fraction(0), Fraction(0), Fraction(4, 9), Fraction(1, 9)),
        )
        self.assertAlmostEqual(item.pattern.resolution, 11.0 / 3.0, delta=1e-14)

    def test_pattern_invariances(self) -> None:
        """EQ-MEAS-DOE-083: row order and column signs do not change the pattern."""
        rows = pb12_from_fixture()
        base = generalized_word_length_pattern(rows).exact_pattern
        rng = random.Random(8)
        shuffled = rows[:]
        rng.shuffle(shuffled)
        flips = [rng.choice((-1, 1)) for _ in range(11)]
        flipped = [[x * f for x, f in zip(r, flips, strict=True)] for r in shuffled]
        self.assertEqual(generalized_word_length_pattern(flipped).exact_pattern, base)

    def test_total_pattern_identity(self) -> None:
        """EQ-MEAS-DOE-085: sum_S J_S^2 = 2^k sum_g m_g^2 for run multiplicities."""
        designs = {
            "pb12": pb12_from_fixture(),
            "repeated": [
                [1, 1, -1],
                [1, 1, -1],
                [-1, 1, 1],
                [1, -1, 1],
                [1, -1, 1],
                [1, 1, -1],
            ],
            "regular": [
                [int(x) for x in row]
                for row in fractional_factorial(
                    4, {"E": "ABC", "F": "ABD", "G": "ACD"}
                ).rows
            ],
        }
        for name, rows in designs.items():
            k = len(rows[0])
            result = generalized_word_length_pattern(rows)
            total = len(rows) ** 2 + sum(result.j_square_sums)
            groups = Counter(tuple(r) for r in rows)
            self.assertEqual(total, 2**k * sum(m * m for m in groups.values()), name)

    def test_full_factorial_has_infinite_resolution(self) -> None:
        """EQ-MEAS-DOE-084: all nonempty J vanish for a full factorial."""
        rows = [list(r) for r in itertools.product((-1, 1), repeat=4)]
        result = generalized_word_length_pattern(rows)
        self.assertEqual(result.resolution, math.inf)
        self.assertEqual(result.strength, 4)
        self.assertEqual(sum(result.exact_pattern), 0)


class RegularFractionTests(unittest.TestCase):
    """For a regular fraction the pattern is the ordinary word-length vector."""

    def test_regular_fractions_equal_the_ordinary_vector(self) -> None:
        """EQ-MEAS-DOE-085: pattern = aberration_vector and resolution = resolution."""
        cases = [
            (3, {"D": "ABC"}),
            (3, {"D": "-ABC"}),
            (4, {"E": "ABCD"}),
            (4, {"E": "ABC", "F": "ABD"}),
            (5, {"F": "ABC", "G": "ABDE"}),
            (4, {"E": "AB", "F": "-CD"}),
            (4, {"E": "ABC", "F": "ABD", "G": "ACD"}),
        ]
        for base, gens in cases:
            design = fractional_factorial(base, gens)
            result = generalized_word_length_pattern(design.rows)
            ordinary = aberration_vector(design)
            self.assertEqual(
                result.exact_pattern, tuple(Fraction(a) for a in ordinary), (base, gens)
            )
            self.assertEqual(result.resolution, float(design.resolution), (base, gens))

    def test_minimum_aberration_regular_search_agrees(self) -> None:
        """EQ-MEAS-DOE-084: the least aberration among all 2^(5-2) fractions."""
        base = 3
        words = ["AB", "AC", "BC", "ABC"]
        designs = []
        vectors = []
        for d, e in itertools.combinations(words, 2):
            fraction = fractional_factorial(base, {"D": d, "E": e})
            designs.append(fraction.rows)
            vectors.append(aberration_vector(fraction))
        index, ties = minimum_aberration_index(designs)
        best = min(vectors)
        self.assertEqual(vectors[index], best)
        self.assertEqual(ties, vectors.count(best))
        reference = minimum_aberration(5, 2)
        self.assertEqual(vectors[index], reference.aberration)

    def test_nonregular_projection_has_more_aberration_than_regular(self) -> None:
        """EQ-MEAS-DOE-084: a PB12 projection against a 12-run column product design."""
        rows = pb12_from_fixture()
        pb = [[r[0], r[1], r[2], r[3]] for r in rows]
        product = [[r[0], r[1], r[2], r[0] * r[1] * r[2]] for r in rows]
        index, ties = minimum_aberration_index([product, pb])
        self.assertEqual((index, ties), (1, 1))
        self.assertEqual(
            compare_aberration(
                generalized_word_length_pattern(pb),
                generalized_word_length_pattern(product),
            ),
            -1,
        )
        # The product column is unbalanced (|J_1| = 4): 1 + 1 - 4/12 = 5/3.
        self.assertAlmostEqual(
            generalized_word_length_pattern(product).resolution, 5.0 / 3.0, delta=1e-14
        )

    def test_compare_equal_and_errors(self) -> None:
        """EQ-MEAS-DOE-084: ties and refused inputs."""
        rows = pb12_from_fixture()
        one = generalized_word_length_pattern([r[:4] for r in rows])
        two = generalized_word_length_pattern([r[4:8] for r in rows])
        self.assertEqual(compare_aberration(one, two), 0)
        with self.assertRaises(ValueError):
            compare_aberration(one, generalized_word_length_pattern(rows))
        with self.assertRaises(ValueError):
            generalized_word_length_pattern([[1, 0], [1, 1]])
        with self.assertRaises(ValueError):
            generalized_word_length_pattern(rows, max_factors=5)
        with self.assertRaises(ValueError):
            j_characteristic(rows, (1, 1))
        with self.assertRaises(ValueError):
            projection_aberration_ranking(rows, 12)
        with self.assertRaises(ValueError):
            minimum_aberration_index([])


if __name__ == "__main__":
    unittest.main()
