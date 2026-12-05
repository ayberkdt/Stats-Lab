"""Tests for the E-, G- and c-criteria and the split-split-plot exchange.

The roadmap has no stored fixture for this package, so every oracle is named
without the ``FX-`` prefix and is recomputed here by a route independent of
the code under test:

* the information ``X' V^-1 X`` from a dense ``n x n`` covariance
  ``V = I + eta Z Z'`` inverted exactly with rational arithmetic (levels and
  ratios are rational), so that the E criterion is compared with a cyclic
  Jacobi eigenvalue routine written in this file, the c criterion with an
  exact solve and the G criterion with an exhaustive exact scan of the grid;
* the completely randomized criteria at ratio zero from ``X'X`` with plain
  floats, at relative 1e-12;
* the eigenvector of the smallest eigenvalue as the contrast that makes the
  c criterion equal ``1 / lambda_min``, and the prediction contrast ``f(x)``
  that makes the c criterion equal the prediction variance;
* the monotone behaviour of the three criteria in the variance ratio (the
  information decreases in the Loewner order as the ratio grows);
* the split-split-plot exchange against the exhaustive enumeration of every
  layout of four small cases (two and three levels), against the dense
  three-stratum information of the returned layouts, and against the
  existing split-plot exchange when every sub-plot has one run.

References:
    [EQ-MEAS-DOE-110], [EQ-MEAS-DOE-111], [EQ-MEAS-DOE-112],
    [EQ-MEAS-DOE-080], [EQ-MEAS-DOE-093].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Sequence
from fractions import Fraction

from uncertis.measurement.design import (
    region_grid,
    split_plot_a_criterion,
    split_plot_c_criterion,
    split_plot_coordinate_exchange,
    split_plot_d_criterion,
    split_plot_e_criterion,
    split_plot_g_criterion,
    split_plot_information,
    split_plot_model_matrix,
    split_split_plot_d_criterion,
    split_split_plot_exchange,
    split_split_plot_information,
)

Mat = list[list[float]]
Layout = Sequence[Sequence[Sequence[Sequence[float]]]]
ExactMat = list[list[Fraction]]


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [EQ-MEAS-DOE-112]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def exact_inverse(a: ExactMat) -> ExactMat:
    """Invert a square rational matrix by Gauss-Jordan elimination.

    Args:
        a: Square matrix of fractions.

    Returns:
        The exact inverse.

    References:
        [EQ-MEAS-DOE-110]. No mathematical equation of the package is used.

    """
    n = len(a)
    m = [
        row[:] + [Fraction(1 if i == j else 0) for j in range(n)]
        for i, row in enumerate(a)
    ]
    for c in range(n):
        piv = next(r for r in range(c, n) if m[r][c] != 0)
        m[c], m[piv] = m[piv], m[c]
        d = m[c][c]
        m[c] = [v / d for v in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0:
                f = m[r][c]
                m[r] = [v - f * w for v, w in zip(m[r], m[c], strict=True)]
    return [row[n:] for row in m]


def exact_product(a: ExactMat, b: ExactMat) -> ExactMat:
    """Multiply two rational matrices.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        The product.

    References:
        [EQ-MEAS-DOE-110]. No mathematical equation of the package is used.

    """
    bt = list(zip(*b, strict=True))
    return [
        [sum((x * y for x, y in zip(row, col, strict=True)), Fraction(0)) for col in bt]
        for row in a
    ]


def model_rows(runs: list[list[float]], model: str) -> list[list[Fraction]]:
    """Expand runs into exact model rows by an independent formula.

    Args:
        runs: Factor levels of each run (integers).
        model: ``"main"``, ``"interactions"`` or ``"quadratic"``.

    Returns:
        The model matrix with rational entries.

    References:
        [EQ-MEAS-DOE-080]. No mathematical equation of the package is used.

    """
    out = []
    for run in runs:
        x = [Fraction(v) for v in run]
        q = len(x)
        row = [Fraction(1), *x]
        if model != "main":
            row += [x[i] * x[j] for i in range(q) for j in range(i + 1, q)]
        if model == "quadratic":
            row += [v * v for v in x]
        out.append(row)
    return out


def exact_information(
    plot_of: list[int],
    sub_of: list[int] | None,
    runs: list[list[float]],
    eta_w: Fraction,
    eta_s: Fraction,
    model: str,
) -> ExactMat:
    """Return ``X' V^-1 X`` from a dense covariance inverted exactly.

    Args:
        plot_of: Whole-plot index of each run.
        sub_of: Sub-plot index of each run or ``None``.
        runs: Factor levels of each run.
        eta_w: Whole-plot ratio.
        eta_s: Sub-plot ratio.
        model: Model terms.

    Returns:
        The exact information matrix.

    References:
        [EQ-MEAS-DOE-093]. No mathematical equation of the package is used.

    """
    n = len(runs)
    v = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            val = Fraction(1 if i == k else 0)
            if plot_of[i] == plot_of[k]:
                val += eta_w
            if sub_of is not None and sub_of[i] == sub_of[k]:
                val += eta_s
            v[i][k] = val
    x = model_rows(runs, model)
    xt = [list(col) for col in zip(*x, strict=True)]
    return exact_product(xt, exact_product(exact_inverse(v), x))


def flatten(plots: list[list[list[float]]]) -> tuple[list[list[float]], list[int]]:
    """Flatten whole plots into runs and a whole-plot index per run.

    Args:
        plots: Whole plots of runs.

    Returns:
        The runs and the plot index of each.

    References:
        [EQ-MEAS-DOE-080]. No mathematical equation of the package is used.

    """
    runs: list[list[float]] = []
    plot_of: list[int] = []
    for j, plot in enumerate(plots):
        for run in plot:
            runs.append(list(run))
            plot_of.append(j)
    return runs, plot_of


def flatten_layout(
    layout: Layout,
) -> tuple[list[list[float]], list[int], list[int]]:
    """Flatten a three-stratum layout into runs and stratum indices.

    Args:
        layout: Whole plots of sub-plots of runs.

    Returns:
        The runs, the whole-plot index and the globally numbered sub-plot
        index of each run.

    References:
        [EQ-MEAS-DOE-093]. No mathematical equation of the package is used.

    """
    runs: list[list[float]] = []
    plot_of: list[int] = []
    sub_of: list[int] = []
    counter = 0
    for j, plot in enumerate(layout):
        for sub in plot:
            for run in sub:
                runs.append(list(run))
                plot_of.append(j)
                sub_of.append(counter)
            counter += 1
    return runs, plot_of, sub_of


def jacobi_eigen(a: Mat) -> tuple[list[float], Mat]:
    """Return eigenvalues and eigenvectors of a symmetric matrix.

    A textbook cyclic Jacobi iteration written for this test.

    Args:
        a: Symmetric matrix.

    Returns:
        The eigenvalues in ascending order and the matching eigenvectors as
        a list of vectors.

    References:
        [EQ-MEAS-DOE-110]. No mathematical equation of the package is used.

    """
    n = len(a)
    m = [row[:] for row in a]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(100):
        off = sum(m[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off < 1e-30:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(m[p][q]) < 1e-20:
                    continue
                theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q])
                t = math.copysign(1.0, theta) / (abs(theta) + math.sqrt(theta**2 + 1))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    mkp, mkq = m[k][p], m[k][q]
                    m[k][p], m[k][q] = c * mkp - s * mkq, s * mkp + c * mkq
                for k in range(n):
                    mpk, mqk = m[p][k], m[q][k]
                    m[p][k], m[q][k] = c * mpk - s * mqk, s * mpk + c * mqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p], v[k][q] = c * vkp - s * vkq, s * vkp + c * vkq
    order = sorted(range(n), key=lambda i: m[i][i])
    return [m[i][i] for i in order], [[v[k][i] for k in range(n)] for i in order]


def random_plots(
    seed: int, sizes: list[int], n_hard: int, n_easy: int
) -> list[list[list[float]]]:
    """Draw a split-plot design on the levels ``-1, 0, 1``.

    Args:
        seed: Seed of the generator.
        sizes: Runs of every whole plot.
        n_hard: Number of hard-to-change factors.
        n_easy: Number of easy-to-change factors.

    Returns:
        The whole plots.

    References:
        [EQ-MEAS-DOE-080]. No mathematical equation of the package is used.

    """
    rng = random.Random(seed)
    grid = (-1.0, 0.0, 1.0)
    plots = []
    for size in sizes:
        hard = [rng.choice(grid) for _ in range(n_hard)]
        plots.append(
            [[*hard, *(rng.choice(grid) for _ in range(n_easy))] for _ in range(size)]
        )
    return plots


def rel(a: float, b: float) -> float:
    """Return the relative difference of two numbers.

    Args:
        a: First number.
        b: Second number.

    Returns:
        ``|a - b| / max(1, |b|)``.

    References:
        [EQ-MEAS-DOE-110]. No mathematical equation of the package is used.

    """
    return abs(a - b) / max(1.0, abs(b))


CASES = (
    (11, [3, 3, 3, 3], 1, 2, "interactions"),
    (3, [4, 2, 3, 3], 2, 1, "interactions"),
    (12, [3, 3, 3, 3], 1, 2, "quadratic"),
    (14, [3, 4, 3, 2], 1, 1, "main"),
)
RATIOS = (Fraction(0), Fraction(1, 2), Fraction(3, 2), Fraction(7))


class TestERatio(unittest.TestCase):
    """The E criterion against an exact dense information and Jacobi."""

    def test_e_equals_dense_eigenvalue(self) -> None:
        """E equals the smallest Jacobi eigenvalue of the exact ``X'V^-1X``."""
        for seed, sizes, nh, ne, model in CASES:
            plots = random_plots(seed, sizes, nh, ne)
            runs, plot_of = flatten(plots)
            for eta in RATIOS:
                info = exact_information(plot_of, None, runs, eta, Fraction(0), model)
                values, _ = jacobi_eigen([[float(v) for v in row] for row in info])
                got = split_plot_e_criterion(plots, float(eta), model)
                self.assertLess(rel(got, values[0]), 1e-12, (seed, eta, model))
                self.assertGreater(got, 0.0)

    def test_ratio_zero_is_completely_randomized(self) -> None:
        """At ratio zero E, G and c equal the criteria of ``X'X``."""
        for seed, sizes, nh, ne, model in CASES:
            plots = random_plots(seed, sizes, nh, ne)
            runs, _ = flatten(plots)
            x = model_rows(runs, model)
            xtx = [
                [float(sum(r[a] * r[b] for r in x)) for b in range(len(x[0]))]
                for a in range(len(x[0]))
            ]
            values, _ = jacobi_eigen(xtx)
            self.assertLess(
                rel(split_plot_e_criterion(plots, 0.0, model), values[0]), 1e-12
            )
            inv = exact_inverse([[Fraction(v) for v in row] for row in xtx])
            contrast = [1.0 if i % 2 == 0 else -0.5 for i in range(len(xtx))]
            exact_c = sum(
                Fraction(contrast[a]) * inv[a][b] * Fraction(contrast[b])
                for a in range(len(xtx))
                for b in range(len(xtx))
            )
            got_c = split_plot_c_criterion(plots, 0.0, contrast, model)
            self.assertLess(rel(got_c, float(exact_c)), 1e-12)
            top = max(
                sum(
                    Fraction(f[a]) * inv[a][b] * Fraction(f[b])
                    for a in range(len(xtx))
                    for b in range(len(xtx))
                )
                for f in model_rows([list(pt) for pt in region_grid(nh + ne)], model)
            )
            got_g = split_plot_g_criterion(plots, 0.0, model).value
            self.assertLess(rel(got_g, float(top)), 1e-12)

    def test_orthogonal_factorial_eigenvalue(self) -> None:
        """A two-level ``2^2`` factorial has ``lambda_min = 4`` at ratio 0.

        Two whole plots carry the whole-plot factor at ``-1`` and ``+1`` and
        cross the easy factor inside, so the main-effects information at
        ratio zero is ``4 I``; the value at ratio one is compared with the
        exact dense route and equals ``4 / (1 + 2 eta)``.
        """
        plots = [
            [[-1.0, -1.0], [-1.0, 1.0]],
            [[1.0, -1.0], [1.0, 1.0]],
        ]
        self.assertAlmostEqual(split_plot_e_criterion(plots, 0.0, "main"), 4.0, 12)
        runs, plot_of = flatten(plots)
        info = exact_information(plot_of, None, runs, Fraction(1), Fraction(0), "main")
        values, _ = jacobi_eigen([[float(v) for v in row] for row in info])
        self.assertLess(
            rel(split_plot_e_criterion(plots, 1.0, "main"), values[0]), 1e-12
        )
        # closed form: the intercept and the whole-plot factor lose
        # 2 * 4 * eta / (1 + 2 eta) of 4, so lambda_min = 4 / (1 + 2 eta)
        for eta in (0.25, 1.0, 3.0):
            self.assertLess(
                rel(
                    split_plot_e_criterion(plots, eta, "main"), 4.0 / (1.0 + 2.0 * eta)
                ),
                1e-12,
            )


class TestCandG(unittest.TestCase):
    """The c and G criteria against exact solves and an exhaustive scan."""

    def test_c_equals_exact_solve(self) -> None:
        """The c criterion equals ``c' M^-1 c`` from the exact inverse."""
        for seed, sizes, nh, ne, model in CASES:
            plots = random_plots(seed, sizes, nh, ne)
            runs, plot_of = flatten(plots)
            p = len(model_rows([runs[0]], model)[0])
            contrast = [float((i % 3) - 1) + 0.25 for i in range(p)]
            for eta in RATIOS:
                info = exact_information(plot_of, None, runs, eta, Fraction(0), model)
                inv = exact_inverse(info)
                want = sum(
                    Fraction(contrast[a]) * inv[a][b] * Fraction(contrast[b])
                    for a in range(p)
                    for b in range(p)
                )
                got = split_plot_c_criterion(plots, float(eta), contrast, model)
                self.assertLess(rel(got, float(want)), 1e-12, (seed, eta))

    def test_c_of_eigenvector_is_inverse_lambda(self) -> None:
        """The smallest eigenvector as contrast gives ``1 / lambda_min``."""
        plots = random_plots(11, [3, 3, 3, 3], 1, 2)
        for eta in (0.0, 0.5, 2.0):
            info = split_plot_information(plots, eta, "interactions")
            values, vectors = jacobi_eigen(info)
            got = split_plot_c_criterion(plots, eta, vectors[0], "interactions")
            self.assertLess(rel(got, 1.0 / values[0]), 1e-10)
            # any unit contrast has variance at most 1 / lambda_min
            rng = random.Random(3)
            for _ in range(20):
                c = [rng.gauss(0.0, 1.0) for _ in range(len(info))]
                norm = math.sqrt(sum(v * v for v in c))
                c = [v / norm for v in c]
                self.assertLessEqual(
                    split_plot_c_criterion(plots, eta, c, "interactions"),
                    (1.0 + 1e-12) / values[0],
                )

    def test_c_unit_vectors_sum_to_a_criterion(self) -> None:
        """The c criteria of the unit vectors add up to the A criterion."""
        plots = random_plots(3, [4, 2, 3, 3], 2, 1)
        p = len(split_plot_model_matrix([plots[0][0]], "interactions")[0])
        total = math.fsum(
            split_plot_c_criterion(
                plots, 0.7, [1.0 if i == k else 0.0 for i in range(p)], "interactions"
            )
            for k in range(p)
        )
        self.assertLess(
            rel(total, split_plot_a_criterion(plots, 0.7, "interactions")), 1e-12
        )

    def test_g_equals_exhaustive_exact_scan(self) -> None:
        """G is the maximum of the exact ``f' M^-1 f`` over the grid."""
        for seed, sizes, nh, ne, model in CASES:
            plots = random_plots(seed, sizes, nh, ne)
            runs, plot_of = flatten(plots)
            grid = list(itertools.product((-1, 0, 1), repeat=nh + ne))
            f_rows = model_rows([list(pt) for pt in grid], model)
            for eta in RATIOS:
                inv = exact_inverse(
                    exact_information(plot_of, None, runs, eta, Fraction(0), model)
                )
                p = len(inv)
                variances = [
                    sum(f[a] * inv[a][b] * f[b] for a in range(p) for b in range(p))
                    for f in f_rows
                ]
                result = split_plot_g_criterion(plots, float(eta), model)
                self.assertEqual(result.n_points, len(grid))
                self.assertLess(rel(result.value, float(max(variances))), 1e-12)
                self.assertLess(
                    rel(
                        result.mean_value,
                        float(sum(variances) / len(variances)),
                    ),
                    1e-12,
                )
                self.assertEqual(
                    tuple(result.point),
                    tuple(map(float, grid[variances.index(max(variances))])),
                )

    def test_g_is_maximum_of_c_over_prediction_contrasts(self) -> None:
        """G equals the largest c criterion of ``f(x)`` over the region."""
        plots = random_plots(14, [3, 4, 3, 2], 1, 1)
        region = [(a / 2.0, b / 2.0) for a in range(-2, 3) for b in range(-2, 3)]
        result = split_plot_g_criterion(plots, 1.5, "main", region=region)
        best = max(
            split_plot_c_criterion(
                plots, 1.5, split_plot_model_matrix([pt], "main")[0], "main"
            )
            for pt in region
        )
        self.assertLess(rel(result.value, best), 1e-12)
        self.assertEqual(result.n_points, 25)

    def test_g_grid_refinement_never_decreases(self) -> None:
        """A finer grid containing the coarse one has at least its G value."""
        plots = random_plots(11, [3, 3, 3, 3], 1, 2)
        coarse = split_plot_g_criterion(plots, 1.0, levels=(-1.0, 0.0, 1.0))
        fine = split_plot_g_criterion(plots, 1.0, levels=(-1.0, -0.5, 0.0, 0.5, 1.0))
        self.assertGreaterEqual(fine.value, coarse.value - 1e-12)

    def test_singular_information(self) -> None:
        """Too few runs give ``inf`` for c and G and a vanishing E."""
        plots = [[[1.0, 1.0], [1.0, -1.0]]]
        self.assertEqual(
            split_plot_c_criterion(plots, 1.0, [1, 0, 0, 0], "interactions"),
            math.inf,
        )
        self.assertEqual(
            split_plot_g_criterion(plots, 1.0, "interactions").value, math.inf
        )
        self.assertLess(split_plot_e_criterion(plots, 1.0, "interactions"), 1e-12)

    def test_monotone_in_the_ratio(self) -> None:
        """E falls and c and G rise as the ratio grows."""
        plots = random_plots(12, [3, 3, 3, 3], 1, 2)
        ratios = [0.0, 0.25, 1.0, 4.0, 16.0]
        e = [split_plot_e_criterion(plots, r, "quadratic") for r in ratios]
        c = [
            split_plot_c_criterion(plots, r, [1.0] + [0.0] * 9, "quadratic")
            for r in ratios
        ]
        g = [split_plot_g_criterion(plots, r, "quadratic").value for r in ratios]
        for k in range(len(ratios) - 1):
            self.assertLessEqual(e[k + 1], e[k] + 1e-12)
            self.assertGreaterEqual(c[k + 1], c[k] - 1e-12)
            self.assertGreaterEqual(g[k + 1], g[k] - 1e-12)

    def test_refusals(self) -> None:
        """Bad contrasts, regions, ratios and models are refused."""
        plots = random_plots(14, [3, 4, 3, 2], 1, 1)
        with self.assertRaises(ValueError):
            split_plot_c_criterion(plots, 1.0, [1.0, 0.0], "main")
        with self.assertRaises(ValueError):
            split_plot_c_criterion(plots, 1.0, [0.0] * 4, "main")
        with self.assertRaises(ValueError):
            split_plot_c_criterion(plots, 1.0, [1.0, 0.0, 0.0, math.nan], "main")
        with self.assertRaises(ValueError):
            split_plot_g_criterion(plots, 1.0, "main", region=[])
        with self.assertRaises(ValueError):
            split_plot_g_criterion(plots, 1.0, "main", region=[(0.0,)])
        with self.assertRaises(ValueError):
            split_plot_e_criterion(plots, -1.0, "main")
        with self.assertRaises(ValueError):
            split_plot_e_criterion(plots, 1.0, "cubic")
        with self.assertRaises(ValueError):
            region_grid(0)
        with self.assertRaises(ValueError):
            region_grid(2, ())
        self.assertEqual(len(region_grid(3, (-1.0, 1.0))), 8)


def enumerate_optimum(
    sizes: list[list[int]],
    counts: tuple[int, int, int],
    ratios: tuple[float, float],
    model: str,
    levels: tuple[float, ...],
) -> tuple[float, int]:
    """Return the largest ``log det`` over every layout and how often it occurs.

    Args:
        sizes: Runs of every sub-plot of every whole plot.
        counts: Numbers of whole-plot, sub-plot and run factors.
        ratios: The two variance ratios.
        model: Model terms.
        levels: Candidate levels.

    Returns:
        The maximum and the number of layouts within ``1e-9`` of it.

    References:
        [EQ-MEAS-DOE-112]. The criterion of [EQ-MEAS-DOE-093] is evaluated.

    """
    nw, ns, nr = counts
    n_sub = sum(len(p) for p in sizes)
    n_run = sum(sum(p) for p in sizes)
    best, count = -math.inf, 0
    for whole in itertools.product(levels, repeat=len(sizes) * nw):
        for sub in itertools.product(levels, repeat=n_sub * ns):
            for run in itertools.product(levels, repeat=n_run * nr):
                si = ri = 0
                layout = []
                for j, plot_sizes in enumerate(sizes):
                    plot = []
                    for k in plot_sizes:
                        block = []
                        for _ in range(k):
                            block.append(
                                (
                                    *whole[j * nw : (j + 1) * nw],
                                    *sub[si * ns : (si + 1) * ns],
                                    *run[ri * nr : (ri + 1) * nr],
                                )
                            )
                            ri += 1
                        si += 1
                        plot.append(block)
                    layout.append(plot)
                value = split_split_plot_d_criterion(layout, *ratios, model)
                if value > best + 1e-9:
                    best, count = value, 1
                elif abs(value - best) <= 1e-9:
                    count += 1
    return best, count


class TestSplitSplitPlotExchange(unittest.TestCase):
    """The three-stratum exchange against enumeration and the dense route."""

    def check_dense(
        self, layout: Layout, ratios: tuple[float, float], model: str
    ) -> float:
        """Return the dense log determinant of a layout and compare the info.

        Args:
            layout: The layout.
            ratios: The two ratios (binary fractions, exact in floats).
            model: Model terms.

        Returns:
            The log determinant from the exact dense information.

        References:
            [EQ-MEAS-DOE-093]. No mathematical equation of the package is used.

        """
        runs, plot_of, sub_of = flatten_layout(layout)
        info = exact_information(
            plot_of, sub_of, runs, Fraction(ratios[0]), Fraction(ratios[1]), model
        )
        got = split_split_plot_information(layout, *ratios, model)
        for a in range(len(info)):
            for b in range(len(info)):
                self.assertLess(rel(got[a][b], float(info[a][b])), 1e-12)
        values, _ = jacobi_eigen([[float(v) for v in row] for row in info])
        self.assertGreater(values[0], 0.0)
        return math.fsum(math.log(v) for v in values)

    def run_case(
        self,
        sizes: list[list[int]],
        counts: tuple[int, int, int],
        ratios: tuple[float, float],
        model: str,
        levels: tuple[float, ...],
        seed: int,
    ) -> tuple[float, int, int]:
        """Compare the best of ten starts with the enumerated optimum.

        Args:
            sizes: Runs of every sub-plot of every whole plot.
            counts: Numbers of whole-plot, sub-plot and run factors.
            ratios: The two variance ratios.
            model: Model terms.
            levels: Candidate levels.
            seed: Seed of the search.

        Returns:
            The optimum, the number of layouts attaining it and the number of
            starts that reached it.

        References:
            [EQ-MEAS-DOE-112]. The criterion of [EQ-MEAS-DOE-093] is
            evaluated.

        """
        best, count = enumerate_optimum(sizes, counts, ratios, model, levels)
        result = split_split_plot_exchange(
            sizes,
            *counts,
            *ratios,
            model=model,
            levels=levels,
            starts=10,
            seed=seed,
        )
        self.assertLess(rel(result.log_det, best), 1e-12)
        self.assertLess(
            rel(self.check_dense(result.layout, ratios, model), best), 1e-10
        )
        self.assertEqual(len(result.start_log_dets), 10)
        reached = sum(abs(v - best) <= 1e-9 for v in result.start_log_dets)
        self.assertGreaterEqual(reached, 1)
        return best, count, reached

    def test_enumeration_two_levels_main(self) -> None:
        """Whole, sub and run factor, 6 runs: optimum 3.178054 in 64 layouts."""
        best, count, _ = self.run_case(
            [[2, 1], [1, 2]], (1, 1, 1), (1.0, 0.5), "main", (-1.0, 1.0), 20261203
        )
        self.assertAlmostEqual(best, 3.178054, delta=half_unit("3.178054"))
        self.assertEqual(count, 64)

    def test_enumeration_no_subplot_factor(self) -> None:
        """Whole and run factor with sub-plot error, interactions, 8 runs."""
        best, count, _ = self.run_case(
            [[2, 1], [1, 2], [2]],
            (1, 0, 1),
            (0.8, 0.25),
            "interactions",
            (-1.0, 1.0),
            20261203,
        )
        self.assertEqual(count, 128)
        self.assertGreater(best, 0.0)

    def test_enumeration_no_run_factor(self) -> None:
        """Whole and sub-plot factor, interactions, 10 runs, 8 optima."""
        best, count, _ = self.run_case(
            [[2, 2], [2, 1], [1, 2]],
            (1, 1, 0),
            (0.75, 0.25),
            "interactions",
            (-1.0, 1.0),
            20261203,
        )
        self.assertEqual(count, 8)
        self.assertGreater(best, 0.0)

    def test_enumeration_three_levels(self) -> None:
        """Three levels, 4 runs, ratios 2 and 1/2: optimum 0.256910 in 216."""
        best, count, _ = self.run_case(
            [[1, 1], [2]], (1, 1, 1), (2.0, 0.5), "main", (-1.0, 0.0, 1.0), 20261203
        )
        self.assertAlmostEqual(best, 0.256910, delta=half_unit("0.256910"))
        self.assertEqual(count, 216)

    def test_structure_of_the_layout(self) -> None:
        """Each stratum's factors are constant within its unit."""
        sizes = [[2, 3], [1, 2, 2]]
        result = split_split_plot_exchange(
            sizes, 2, 1, 2, 0.8, 0.5, model="main", starts=3, seed=9
        )
        self.assertEqual([[len(sub) for sub in plot] for plot in result.layout], sizes)
        for plot in result.layout:
            whole = {run[:2] for sub in plot for run in sub}
            self.assertEqual(len(whole), 1)
            for sub in plot:
                self.assertEqual(len({run[2:3] for run in sub}), 1)
        self.assertEqual((result.n_whole, result.n_sub, result.n_run), (2, 1, 2))
        self.assertEqual(result.evaluations >= result.starts, True)

    def test_reduction_to_split_plot_search(self) -> None:
        """One run per sub-plot: same layout at eta_s 0, shifted log det else."""
        for ratio_whole, ratio_sub in ((0.0, 0.0), (1.0, 0.0), (1.5, 0.75)):
            for model, p in (("main", 4), ("interactions", 7)):
                for seed in (1, 2):
                    ours = split_split_plot_exchange(
                        [[1, 1, 1]] * 3,
                        1,
                        1,
                        1,
                        ratio_whole,
                        ratio_sub,
                        model=model,
                        starts=5,
                        seed=seed,
                    )
                    theirs = split_plot_coordinate_exchange(
                        [3, 3, 3],
                        1,
                        2,
                        ratio_whole / (1.0 + ratio_sub),
                        model=model,
                        starts=5,
                        seed=seed,
                    )
                    shifted = theirs.log_det - p * math.log(1.0 + ratio_sub)
                    self.assertLess(
                        abs(ours.log_det - shifted), 1e-11, (ratio_whole, ratio_sub)
                    )
                    if ratio_sub == 0.0:
                        flat = [
                            [list(run) for sub in plot for run in sub]
                            for plot in ours.layout
                        ]
                        self.assertEqual(
                            flat, [[list(r) for r in pl] for pl in theirs.plots]
                        )
                        self.assertEqual(ours.evaluations, theirs.evaluations)

    def test_reduction_of_the_criterion_itself(self) -> None:
        """The three-stratum D equals the shifted split-plot D, one run each."""
        plots = random_plots(1, [3, 3, 3], 1, 2)
        layout = [[[run] for run in plot] for plot in plots]
        for eta_w, eta_s in ((0.5, 0.25), (2.0, 1.0)):
            lhs = split_split_plot_d_criterion(layout, eta_w, eta_s, "interactions")
            rhs = split_plot_d_criterion(
                plots, eta_w / (1.0 + eta_s), "interactions"
            ) - 7 * math.log(1.0 + eta_s)
            self.assertLess(abs(lhs - rhs), 1e-11)

    def test_determinism_and_refusals(self) -> None:
        """The same seed gives the same layout; bad inputs are refused."""
        kw = {"model": "main", "starts": 3, "seed": 5}
        a = split_split_plot_exchange([[2, 1]], 1, 1, 1, 0.5, 0.5, **kw)  # type: ignore[arg-type]
        b = split_split_plot_exchange([[2, 1]], 1, 1, 1, 0.5, 0.5, **kw)  # type: ignore[arg-type]
        self.assertEqual(a, b)
        bad: list[dict[str, object]] = [
            {"sizes": []},
            {"sizes": [[]]},
            {"sizes": [[0]]},
            {"n_whole": -1},
            {"n_whole": 0, "n_sub": 0, "n_run": 0},
            {"ratio_sub": -0.1},
            {"ratio_whole": math.inf},
            {"levels": (1.0, 1.0)},
            {"starts": 0},
            {"model": "cubic"},
        ]
        base: dict[str, object] = {
            "sizes": [[2, 1]],
            "n_whole": 1,
            "n_sub": 1,
            "n_run": 1,
            "ratio_whole": 0.5,
            "ratio_sub": 0.5,
        }
        for change in bad:
            args = {**base, **change}
            with self.assertRaises(ValueError, msg=str(change)):
                split_split_plot_exchange(
                    args.pop("sizes"),  # type: ignore[arg-type]
                    args.pop("n_whole"),  # type: ignore[arg-type]
                    args.pop("n_sub"),  # type: ignore[arg-type]
                    args.pop("n_run"),  # type: ignore[arg-type]
                    args.pop("ratio_whole"),  # type: ignore[arg-type]
                    args.pop("ratio_sub"),  # type: ignore[arg-type]
                    **args,  # type: ignore[arg-type]
                )


if __name__ == "__main__":
    unittest.main()
