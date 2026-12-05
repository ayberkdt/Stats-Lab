"""Tests for A- and I-optimal split-plot designs and split-split-plot layouts.

The roadmap has no stored fixture for this package, so every oracle is named
without the ``FX-`` prefix and is recomputed here by a route independent of
the code under test:

* the A and I criteria against a dense generalized-least-squares computation
  ``X' V^-1 X`` with ``V = I + eta Z Z'`` built as an ``n x n`` matrix and
  inverted by Gauss-Jordan elimination written in this file, with the region
  moments from a three-point Gauss-Legendre rule (exact for the degrees used)
  and, separately, a seeded Monte Carlo average of the prediction variance;
* the ratio-zero reduction against ``tr((X'X)^-1)`` of a completely
  randomized design and the monotone growth of the criteria in the ratio;
* the coordinate exchange against the enumeration of every design (up to the
  order of the runs and of the whole plots, under which the criteria are
  invariant, checked on random permutations) of two small cases;
* the three-stratum information, the D criterion and the generalized least
  squares fit against dense ``n x n`` matrices, the reductions to the
  split-plot information, and a seeded simulation of the variance of the
  fixed-effect estimates against the dense ``sigma^2 M^-1``;
* the expected mean squares of the balanced layout against the dense
  expectation of the quadratic forms ``E[y'Py] = tr(PV) + mu'P mu`` with
  ``P`` built from Kronecker products of centering and averaging operators.

References:
    [EQ-MEAS-DOE-090], [EQ-MEAS-DOE-091], [EQ-MEAS-DOE-092],
    [EQ-MEAS-DOE-093], [EQ-MEAS-DOE-094], [EQ-MEAS-DOE-095].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest

from uncertis.measurement.design import (
    balanced_three_stratum_mean_squares,
    model_term_exponents,
    region_moment_matrix,
    split_plot_a_criterion,
    split_plot_coordinate_exchange,
    split_plot_criterion_exchange,
    split_plot_d_criterion,
    split_plot_i_criterion,
    split_plot_information,
    split_plot_model_matrix,
    split_split_plot_d_criterion,
    split_split_plot_gls,
    split_split_plot_information,
)

# ----------------------------------------------------------------------
# Independent dense helpers (no call to the code under test)
# ----------------------------------------------------------------------

Mat = list[list[float]]


def gauss_inverse(a: Mat) -> Mat:
    """Invert a square matrix by Gauss-Jordan elimination with pivoting.

    Args:
        a: Square matrix.

    Returns:
        The inverse.

    References:
        [EQ-MEAS-DOE-090]. No mathematical equation of the package is used.

    """
    n = len(a)
    m = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        d = m[c][c]
        m[c] = [v / d for v in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0.0:
                f = m[r][c]
                m[r] = [v - f * w for v, w in zip(m[r], m[c], strict=True)]
    return [row[n:] for row in m]


def gauss_logdet(a: Mat) -> float:
    """Return ``log det`` of a positive-definite matrix by elimination.

    Args:
        a: Symmetric positive-definite matrix.

    Returns:
        The sum of the logarithms of the pivots.

    References:
        [EQ-MEAS-DOE-093]. No mathematical equation of the package is used.

    """
    n = len(a)
    m = [row[:] for row in a]
    total = 0.0
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        total += math.log(abs(m[c][c]))
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            m[r] = [v - f * w for v, w in zip(m[r], m[c], strict=True)]
    return total


def mat_mul(a: Mat, b: Mat) -> Mat:
    """Multiply two matrices.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        The product.

    References:
        [EQ-MEAS-DOE-090]. No mathematical equation of the package is used.

    """
    bt = list(zip(*b, strict=True))
    return [
        [sum(x * y for x, y in zip(row, col, strict=True)) for col in bt] for row in a
    ]


def transpose(a: Mat) -> Mat:
    """Transpose a matrix.

    Args:
        a: Matrix.

    Returns:
        Its transpose.

    References:
        [EQ-MEAS-DOE-090]. No mathematical equation of the package is used.

    """
    return [list(col) for col in zip(*a, strict=True)]


def trace(a: Mat) -> float:
    """Return the trace of a square matrix.

    Args:
        a: Square matrix.

    Returns:
        The sum of the diagonal.

    References:
        [EQ-MEAS-DOE-090]. No mathematical equation of the package is used.

    """
    return sum(a[i][i] for i in range(len(a)))


def model_rows(runs: list[list[float]], model: str) -> Mat:
    """Expand runs into model rows by an independent formula.

    Args:
        runs: Factor levels of each run.
        model: ``"main"``, ``"interactions"`` or ``"quadratic"``.

    Returns:
        The model matrix.

    References:
        [EQ-MEAS-DOE-091]. No mathematical equation of the package is used.

    """
    out = []
    for x in runs:
        q = len(x)
        row = [1.0, *x]
        if model != "main":
            row += [x[i] * x[j] for i in range(q) for j in range(i + 1, q)]
        if model == "quadratic":
            row += [v * v for v in x]
        out.append(row)
    return out


def dense_covariance(
    plot_of: list[int], sub_of: list[int] | None, eta_w: float, eta_s: float
) -> Mat:
    """Build ``V = I + eta_s Z_s Z_s' + eta_w Z_w Z_w'`` run by run.

    Args:
        plot_of: Whole-plot index of each run.
        sub_of: Subplot index of each run (globally numbered) or ``None``.
        eta_w: Whole-plot ratio.
        eta_s: Subplot ratio.

    Returns:
        The ``n x n`` matrix in units of ``sigma^2``.

    References:
        [EQ-MEAS-DOE-093]. No mathematical equation of the package is used.

    """
    n = len(plot_of)
    v = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            val = 1.0 if i == k else 0.0
            if plot_of[i] == plot_of[k]:
                val += eta_w
            if sub_of is not None and sub_of[i] == sub_of[k]:
                val += eta_s
            v[i][k] = val
    return v


def dense_information(x: Mat, v: Mat) -> Mat:
    """Return ``X' V^-1 X`` by explicit inversion of ``V``.

    Args:
        x: Model matrix.
        v: Covariance in units of ``sigma^2``.

    Returns:
        The information.

    References:
        [EQ-MEAS-DOE-080]. No mathematical equation of the package is used.

    """
    vi = gauss_inverse(v)
    return mat_mul(transpose(x), mat_mul(vi, x))


def flatten_plots(
    plots: list[list[list[float]]],
) -> tuple[list[list[float]], list[int]]:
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
    layout: list[list[list[list[float]]]],
) -> tuple[list[list[float]], list[int], list[int]]:
    """Flatten a three-stratum layout into runs and stratum indices.

    Args:
        layout: Whole plots of subplots of runs.

    Returns:
        The runs, the whole-plot index and the globally numbered subplot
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


_GL_NODES = (-math.sqrt(0.6), 0.0, math.sqrt(0.6))
_GL_WEIGHTS = (5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0)


def gauss_legendre_moments(q: int, model: str) -> Mat:
    """Return the moment matrix over ``[-1, 1]^q`` by a tensor Gauss rule.

    The three-point Gauss-Legendre rule integrates polynomials up to degree
    five exactly in each factor; the products of two model terms have degree
    at most four.

    Args:
        q: Number of factors.
        model: Model terms.

    Returns:
        The mean of ``f f'`` over the cube.

    References:
        [EQ-MEAS-DOE-091]. No mathematical equation of the package is used.

    """
    p = len(model_rows([[0.0] * q], model)[0])
    out = [[0.0] * p for _ in range(p)]
    for idx in itertools.product(range(3), repeat=q):
        x = [_GL_NODES[i] for i in idx]
        w = 1.0
        for i in idx:
            w *= _GL_WEIGHTS[i] / 2.0
        f = model_rows([x], model)[0]
        for a in range(p):
            for b in range(p):
                out[a][b] += w * f[a] * f[b]
    return out


def random_plots(
    rng: random.Random, sizes: tuple[int, ...], n_hard: int, n_easy: int
) -> list[list[list[float]]]:
    """Draw a random three-level split-plot design.

    Args:
        rng: Random generator.
        sizes: Runs of each whole plot.
        n_hard: Hard-to-change factors.
        n_easy: Easy-to-change factors.

    Returns:
        The design.

    References:
        [EQ-MEAS-DOE-092]. No mathematical equation of the package is used.

    """
    grid = (-1.0, 0.0, 1.0)
    plots = []
    for k in sizes:
        hard = [rng.choice(grid) for _ in range(n_hard)]
        plots.append(
            [[*hard, *(rng.choice(grid) for _ in range(n_easy))] for _ in range(k)]
        )
    return plots


def min_pivot(a: Mat) -> float:
    """Return the smallest absolute pivot of Gaussian elimination.

    Args:
        a: Square matrix.

    Returns:
        The smallest pivot magnitude (zero for a singular matrix).

    References:
        [EQ-MEAS-DOE-090]. No mathematical equation of the package is used.

    """
    n = len(a)
    m = [row[:] for row in a]
    smallest = math.inf
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        smallest = min(smallest, abs(m[c][c]))
        if m[c][c] == 0.0:
            return 0.0
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            m[r] = [v - f * w for v, w in zip(m[r], m[c], strict=True)]
    return smallest


def regular_plots(
    rng: random.Random,
    sizes: tuple[int, ...],
    n_hard: int,
    n_easy: int,
    model: str,
) -> list[list[list[float]]]:
    """Draw random three-level designs until the runs are of full rank.

    Args:
        rng: Random generator.
        sizes: Runs of each whole plot.
        n_hard: Hard-to-change factors.
        n_easy: Easy-to-change factors.
        model: Model terms.

    Returns:
        A design whose ``X'X`` has every pivot above ``1e-3``.

    Raises:
        RuntimeError: If no full-rank design appears in 2000 draws.

    References:
        [EQ-MEAS-DOE-092]. No mathematical equation of the package is used.

    """
    for _ in range(2000):
        plots = random_plots(rng, sizes, n_hard, n_easy)
        runs, _ = flatten_plots(plots)
        x = model_rows(runs, model)
        if min_pivot(mat_mul(transpose(x), x)) > 1e-3:
            return plots
    raise RuntimeError("no full-rank design found")


class SplitPlotCriteriaDenseTests(unittest.TestCase):
    """A and I criteria and region moments against dense computations."""

    def test_model_terms_match_model_matrix(self) -> None:
        """The exponent vectors reproduce the model matrix rows (EQ-090)."""
        point = [0.3, -0.7, 1.1]
        for model in ("main", "interactions", "quadratic"):
            terms = model_term_exponents(3, model)
            row = split_plot_model_matrix([point], model)[0]
            self.assertEqual(len(terms), len(row))
            for e, value in zip(terms, row, strict=True):
                mono = 1.0
                for x, power in zip(point, e, strict=True):
                    mono *= x**power
                self.assertAlmostEqual(mono, value, delta=1e-14)

    def test_region_moments_against_gauss_legendre(self) -> None:
        """Exact moments equal the Gauss-Legendre average, 1e-12 (EQ-091)."""
        for q in (1, 2, 3):
            for model in ("main", "interactions", "quadratic"):
                exact = region_moment_matrix(q, model)
                rule = gauss_legendre_moments(q, model)
                for a, b in zip(exact, rule, strict=True):
                    for u, w in zip(a, b, strict=True):
                        self.assertLessEqual(abs(u - w), 1e-12 * max(1.0, abs(w)))

    def test_region_moments_known_values(self) -> None:
        """Mean of x^2 on [-1, 1] is 1/3 and of x^4 is 1/5 (EQ-091)."""
        m = region_moment_matrix(1, "quadratic")
        self.assertAlmostEqual(m[0][0], 1.0, delta=1e-15)
        self.assertAlmostEqual(m[1][1], 1.0 / 3.0, delta=1e-15)
        self.assertAlmostEqual(m[2][2], 1.0 / 5.0, delta=1e-15)
        self.assertAlmostEqual(m[0][2], 1.0 / 3.0, delta=1e-15)
        self.assertAlmostEqual(m[0][1], 0.0, delta=1e-15)
        shifted = region_moment_matrix(1, "main", 0.0, 2.0)
        self.assertAlmostEqual(shifted[0][1], 1.0, delta=1e-15)
        self.assertAlmostEqual(shifted[1][1], 4.0 / 3.0, delta=1e-15)

    def test_orthogonal_factorial_closed_form(self) -> None:
        """Full 2^2 at ratio 0, main model: A = 3/4, I = (1 + 2/3)/4 (EQ-090)."""
        runs = [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
        plots = [[r] for r in runs]
        self.assertAlmostEqual(
            split_plot_a_criterion(plots, 0.0, "main"), 0.75, delta=1e-14
        )
        self.assertAlmostEqual(
            split_plot_i_criterion(plots, 0.0, "main"), 5.0 / 12.0, delta=1e-14
        )

    def test_a_and_i_against_dense_gls(self) -> None:
        """A and I criteria equal the dense GLS computation at 1e-12 (EQ-090)."""
        rng = random.Random(20261203)
        worst = 0.0
        count = 0
        for sizes, n_hard, n_easy in (
            ((3, 3, 3, 3), 1, 2),
            ((2, 3, 5, 1, 2, 2, 3, 2), 2, 1),
            ((3, 3, 3, 3, 2), 1, 2),
        ):
            for model in ("main", "interactions", "quadratic"):
                for eta in (0.0, 0.3, 1.0, 7.0, 250.0):
                    plots = regular_plots(rng, sizes, n_hard, n_easy, model)
                    runs, plot_of = flatten_plots(plots)
                    x = model_rows(runs, model)
                    v = dense_covariance(plot_of, None, eta, 0.0)
                    info = dense_information(x, v)
                    inv = gauss_inverse(info)
                    a_dense = trace(inv)
                    mom = gauss_legendre_moments(n_hard + n_easy, model)
                    i_dense = trace(mat_mul(inv, mom))
                    a_code = split_plot_a_criterion(plots, eta, model)
                    i_code = split_plot_i_criterion(plots, eta, model)
                    count += 1
                    worst = max(
                        worst,
                        abs(a_code - a_dense) / abs(a_dense),
                        abs(i_code - i_dense) / abs(i_dense),
                    )
        self.assertGreater(count, 25)
        self.assertLessEqual(worst, 1e-12)

    def test_ratio_zero_equals_completely_randomized(self) -> None:
        """At ratio 0 both criteria are those of X'X (EQ-090)."""
        rng = random.Random(7)
        for model in ("main", "interactions", "quadratic"):
            plots = regular_plots(rng, (3, 3, 3, 3), 1, 2, model)
            runs, _ = flatten_plots(plots)
            x = model_rows(runs, model)
            inv = gauss_inverse(mat_mul(transpose(x), x))
            mom = gauss_legendre_moments(3, model)
            a0 = split_plot_a_criterion(plots, 0.0, model)
            i0 = split_plot_i_criterion(plots, 0.0, model)
            self.assertLessEqual(abs(a0 - trace(inv)), 1e-12 * trace(inv))
            self.assertLessEqual(
                abs(i0 - trace(mat_mul(inv, mom))), 1e-12 * trace(mat_mul(inv, mom))
            )

    def test_criteria_grow_with_ratio(self) -> None:
        """M(eta) shrinks in the Loewner order, so A and I grow (EQ-090)."""
        rng = random.Random(11)
        plots = regular_plots(rng, (4, 4, 4, 4), 1, 2, "interactions")
        for fn in (split_plot_a_criterion, split_plot_i_criterion):
            vals = [fn(plots, eta, "interactions") for eta in (0.0, 0.1, 1.0, 10.0)]
            for lo, hi in zip(vals, vals[1:], strict=False):
                self.assertLess(lo, hi)

    def test_i_criterion_monte_carlo_check(self) -> None:
        """Average of f'M^-1 f at uniform points agrees within 4 MCSE (EQ-091)."""
        rng = random.Random(99)
        plots = regular_plots(rng, (4, 4, 4), 1, 2, "interactions")
        eta = 0.8
        runs, plot_of = flatten_plots(plots)
        x = model_rows(runs, "interactions")
        inv = gauss_inverse(
            dense_information(x, dense_covariance(plot_of, None, eta, 0))
        )
        draws = []
        for _ in range(20000):
            pt = [rng.uniform(-1.0, 1.0) for _ in range(3)]
            f = model_rows([pt], "interactions")[0]
            fi = [sum(f[a] * inv[a][b] for a in range(len(f))) for b in range(len(f))]
            draws.append(sum(u * w for u, w in zip(fi, f, strict=True)))
        mean = sum(draws) / len(draws)
        var = sum((d - mean) ** 2 for d in draws) / (len(draws) - 1)
        mcse = math.sqrt(var / len(draws))
        exact = split_plot_i_criterion(plots, eta, "interactions")
        self.assertLessEqual(abs(mean - exact), 4.0 * mcse)

    def test_validation(self) -> None:
        """Invalid inputs are refused."""
        plots = [[[-1.0, 1.0]], [[1.0, -1.0]]]
        with self.assertRaises(ValueError):
            split_plot_a_criterion(plots, -0.1, "main")
        with self.assertRaises(ValueError):
            split_plot_i_criterion(plots, 1.0, "cubic")
        with self.assertRaises(ValueError):
            region_moment_matrix(2, "main", 1.0, 1.0)
        with self.assertRaises(ValueError):
            model_term_exponents(0)
        with self.assertRaises(ValueError):
            split_plot_criterion_exchange((2, 2), 1, 1, 1.0, criterion="E")
        with self.assertRaises(ValueError):
            split_plot_criterion_exchange((2, 2), 1, 1, 1.0, levels=(1.0, 1.0))
        with self.assertRaises(ValueError):
            split_plot_criterion_exchange((2, 0), 1, 1, 1.0)
        with self.assertRaises(ValueError):
            split_plot_criterion_exchange((2, 2), 0, 0, 1.0)
        with self.assertRaises(ValueError):
            split_plot_criterion_exchange((2, 2), 1, 1, -1.0)
        self.assertEqual(split_plot_a_criterion(plots, 1.0, "main"), math.inf)


class SplitPlotExchangeEnumerationTests(unittest.TestCase):
    """The exchange against enumeration of every design of two small cases."""

    @staticmethod
    def enumerate_best(
        n_plots: int,
        runs_per_plot: int,
        levels: tuple[float, ...],
        model: str,
        eta: float,
    ) -> dict[str, tuple[float, int]]:
        """Enumerate designs of one hard and one easy factor up to run order.

        Each whole plot is a hard level and an unordered multiset of easy
        levels; whole plots are an unordered multiset of such states. The
        information, hence every criterion, is invariant under both orders.

        Args:
            n_plots: Number of whole plots.
            runs_per_plot: Runs in each whole plot.
            levels: Candidate levels.
            model: Model terms.
            eta: Variance ratio.

        Returns:
            Best value and number of attaining designs for A, I and D.

        References:
            [EQ-MEAS-DOE-092]. No mathematical equation of the package is used.

        """
        states = [
            (h, e)
            for h in levels
            for e in itertools.combinations_with_replacement(levels, runs_per_plot)
        ]
        best: dict[str, list[float]] = {
            "A": [math.inf, 0],
            "I": [math.inf, 0],
            "D": [-math.inf, 0],
        }
        for combo in itertools.combinations_with_replacement(states, n_plots):
            plots = [[[h, x] for x in e] for h, e in combo]
            vals = {
                "A": split_plot_a_criterion(plots, eta, model),
                "I": split_plot_i_criterion(plots, eta, model),
                "D": split_plot_d_criterion(plots, eta, model),
            }
            for key, val in vals.items():
                sign = -1.0 if key == "D" else 1.0
                cur = best[key][0]
                if not math.isfinite(val):
                    continue
                if not math.isfinite(cur) or sign * val < sign * cur - 1e-10:
                    best[key] = [val, 1]
                elif abs(val - cur) <= 1e-10:
                    best[key][1] += 1
        return {k: (v[0], int(v[1])) for k, v in best.items()}

    def test_criteria_invariant_under_permutation(self) -> None:
        """Permuting runs and plots leaves A and I unchanged (EQ-092)."""
        rng = random.Random(5)
        for _ in range(30):
            plots = regular_plots(rng, (2, 2, 2), 1, 1, "interactions")
            shuffled = [[run[:] for run in plot] for plot in plots]
            for plot in shuffled:
                rng.shuffle(plot)
            rng.shuffle(shuffled)
            for eta in (0.0, 0.5, 2.0):
                for fn in (split_plot_a_criterion, split_plot_i_criterion):
                    u = fn(plots, eta, "interactions")
                    w = fn(shuffled, eta, "interactions")
                    self.assertLessEqual(abs(u - w), 1e-12 * abs(u))

    def test_exchange_finds_enumerated_optimum_three_levels(self) -> None:
        """Three plots of two runs, interaction model, levels -1, 0, 1 (EQ-092)."""
        for eta in (0.0, 0.5, 2.0):
            best = self.enumerate_best(3, 2, (-1.0, 0.0, 1.0), "interactions", eta)
            for crit in ("A", "I", "D"):
                res = split_plot_criterion_exchange(
                    (2, 2, 2),
                    1,
                    1,
                    eta,
                    criterion=crit,
                    model="interactions",
                    starts=12,
                    seed=20261203,
                )
                target = best[crit][0]
                self.assertLessEqual(
                    abs(res.value - target), 1e-9 * max(1.0, abs(target)), msg=crit
                )
                self.assertGreater(best[crit][1], 0)
                # the value reported equals the criterion of the design returned
                fn = {
                    "A": split_plot_a_criterion,
                    "I": split_plot_i_criterion,
                    "D": split_plot_d_criterion,
                }[crit]
                again = fn(res.plots, eta, "interactions")
                self.assertLessEqual(
                    abs(again - res.value), 1e-12 * max(1.0, abs(again))
                )

    def test_exchange_finds_enumerated_optimum_two_levels(self) -> None:
        """Four plots of two runs, main model, levels -1, 1 (EQ-092)."""
        for eta in (0.0, 1.0, 4.0):
            best = self.enumerate_best(4, 2, (-1.0, 1.0), "main", eta)
            for crit in ("A", "I"):
                res = split_plot_criterion_exchange(
                    (2, 2, 2, 2),
                    1,
                    1,
                    eta,
                    criterion=crit,
                    model="main",
                    levels=(-1.0, 1.0),
                    starts=8,
                    seed=3,
                )
                target = best[crit][0]
                self.assertLessEqual(
                    abs(res.value - target), 1e-9 * max(1.0, abs(target)), msg=crit
                )

    def test_d_exchange_matches_existing_search(self) -> None:
        """The D option reaches the optimum of the D search of EQ-082."""
        old = split_plot_coordinate_exchange(
            (2, 2, 2), 1, 1, 0.5, starts=12, seed=20261203
        )
        new = split_plot_criterion_exchange(
            (2, 2, 2), 1, 1, 0.5, criterion="D", starts=12, seed=20261203
        )
        self.assertLessEqual(abs(old.log_det - new.value), 1e-9)

    def test_each_exchange_design_is_best_for_its_own_criterion(self) -> None:
        """No criterion's design beats the design found for that criterion.

        On the three-level case at ratio 0.5 the exchange design of A has
        the smallest A and the exchange design of I the smallest I among
        the three designs found (EQ-092).
        """
        designs = {}
        for crit in ("A", "I", "D"):
            designs[crit] = split_plot_criterion_exchange(
                (2, 2, 2),
                1,
                1,
                0.5,
                criterion=crit,
                starts=12,
                seed=20261203,
            ).plots
        a_vals = {c: split_plot_a_criterion(d, 0.5) for c, d in designs.items()}
        i_vals = {c: split_plot_i_criterion(d, 0.5) for c, d in designs.items()}
        self.assertLessEqual(a_vals["A"], min(a_vals.values()) + 1e-12)
        self.assertLessEqual(i_vals["I"], min(i_vals.values()) + 1e-12)


# ----------------------------------------------------------------------
# Three strata
# ----------------------------------------------------------------------


def random_layout(
    rng: random.Random, shape: list[list[int]], n_factors: int
) -> list[list[list[list[float]]]]:
    """Draw a three-level layout with the given subplot sizes.

    Factor 0 is constant in a whole plot, factor 1 constant in a subplot and
    the rest vary by run.

    Args:
        rng: Random generator.
        shape: For each whole plot, the number of runs of each subplot.
        n_factors: Number of factors, at least two.

    Returns:
        The layout.

    References:
        [EQ-MEAS-DOE-093]. No mathematical equation of the package is used.

    """
    grid = (-1.0, 0.0, 1.0)
    layout = []
    for sizes in shape:
        w = rng.choice(grid)
        plot = []
        for k in sizes:
            s_level = rng.choice(grid)
            plot.append(
                [
                    [w, s_level, *(rng.choice(grid) for _ in range(n_factors - 2))]
                    for _ in range(k)
                ]
            )
        layout.append(plot)
    return layout


_SHAPE = [[1, 3], [2, 2], [2], [1, 1, 2], [3, 2]]


class SplitSplitPlotTests(unittest.TestCase):
    """Three-stratum information, D criterion, GLS and reductions."""

    def test_information_against_dense(self) -> None:
        """Closed-form information equals the dense X'V^-1X at 1e-12 (EQ-093)."""
        rng = random.Random(20261203)
        worst = 0.0
        for model in ("main", "interactions", "quadratic"):
            for eta_w, eta_s in (
                (0.0, 0.0),
                (0.5, 0.0),
                (0.0, 0.8),
                (1.5, 0.4),
                (30.0, 12.0),
            ):
                layout = random_layout(rng, _SHAPE, 3)
                runs, plot_of, sub_of = flatten_layout(layout)
                x = model_rows(runs, model)
                dense = dense_information(
                    x, dense_covariance(plot_of, sub_of, eta_w, eta_s)
                )
                code = split_split_plot_information(layout, eta_w, eta_s, model)
                scale = max(abs(v) for row in dense for v in row)
                gap = max(
                    abs(u - w)
                    for a, b in zip(code, dense, strict=True)
                    for u, w in zip(a, b, strict=True)
                )
                worst = max(worst, gap / scale)
        self.assertLessEqual(worst, 1e-12)

    def test_d_criterion_against_dense(self) -> None:
        """Log-determinant equals the elimination value, 1e-12 (EQ-093)."""
        rng = random.Random(4)
        layout = random_layout(rng, _SHAPE, 3)
        runs, plot_of, sub_of = flatten_layout(layout)
        for eta_w, eta_s in ((0.3, 0.9), (4.0, 0.1)):
            x = model_rows(runs, "interactions")
            dense = dense_information(
                x, dense_covariance(plot_of, sub_of, eta_w, eta_s)
            )
            code = split_split_plot_d_criterion(layout, eta_w, eta_s, "interactions")
            ref = gauss_logdet(dense)
            self.assertLessEqual(abs(code - ref), 1e-12 * max(1.0, abs(ref)))

    def test_no_subplot_variance_is_split_plot(self) -> None:
        """With ratio_sub = 0 the information is the split-plot one (EQ-093)."""
        rng = random.Random(8)
        layout = random_layout(rng, _SHAPE, 3)
        merged = [[run for sub in plot for run in sub] for plot in layout]
        for eta_w in (0.0, 0.7, 5.0):
            three = split_split_plot_information(layout, eta_w, 0.0, "interactions")
            two = split_plot_information(merged, eta_w, "interactions")
            gap = max(
                abs(u - w)
                for a, b in zip(three, two, strict=True)
                for u, w in zip(a, b, strict=True)
            )
            self.assertLessEqual(gap, 1e-12 * max(abs(v) for row in two for v in row))
            self.assertLessEqual(
                abs(
                    split_split_plot_d_criterion(layout, eta_w, 0.0, "interactions")
                    - split_plot_d_criterion(merged, eta_w, "interactions")
                ),
                1e-12,
            )

    def test_one_run_per_subplot_is_scaled_split_plot(self) -> None:
        """One run per subplot: M = M_sp(eta_w / (1 + eta_s)) / (1 + eta_s) (EQ-094)."""
        rng = random.Random(9)
        plots = random_plots(rng, (3, 2, 4, 3), 1, 2)
        layout = [[[run] for run in plot] for plot in plots]
        for eta_w, eta_s in ((0.5, 0.0), (0.5, 1.0), (3.0, 2.5)):
            three = split_split_plot_information(layout, eta_w, eta_s, "interactions")
            two = split_plot_information(plots, eta_w / (1.0 + eta_s), "interactions")
            for a, b in zip(three, two, strict=True):
                for u, w in zip(a, b, strict=True):
                    self.assertLessEqual(
                        abs(u - w / (1.0 + eta_s)), 1e-12 * max(1.0, abs(w))
                    )

    def test_gls_against_dense_normal_equations(self) -> None:
        """Estimates and unit covariance equal the dense GLS, 1e-12 (EQ-094)."""
        rng = random.Random(21)
        layout = random_layout(rng, _SHAPE, 3)
        runs, plot_of, sub_of = flatten_layout(layout)
        y = [rng.gauss(0.0, 1.0) for _ in runs]
        pos = 0
        resp = []
        for plot in layout:
            r_plot = []
            for sub in plot:
                r_plot.append(y[pos : pos + len(sub)])
                pos += len(sub)
            resp.append(r_plot)
        eta_w, eta_s = 1.3, 0.6
        x = model_rows(runs, "main")
        vi = gauss_inverse(dense_covariance(plot_of, sub_of, eta_w, eta_s))
        info = mat_mul(transpose(x), mat_mul(vi, x))
        rhs = [
            sum(
                x[i][a] * sum(vi[i][k] * y[k] for k in range(len(y)))
                for i in range(len(y))
            )
            for a in range(len(info))
        ]
        cov = gauss_inverse(info)
        beta = [
            sum(cov[a][b] * rhs[b] for b in range(len(rhs))) for a in range(len(rhs))
        ]
        fit = split_split_plot_gls(layout, resp, eta_w, eta_s, "main")
        for u, w in zip(fit.coefficients, beta, strict=True):
            self.assertLessEqual(abs(u - w), 1e-12 * max(1.0, abs(w)))
        for a, b in zip(fit.unit_covariance, cov, strict=True):
            for u, w in zip(a, b, strict=True):
                self.assertLessEqual(abs(u - w), 1e-12 * max(1.0, abs(w)))
        # noise-free data are recovered exactly
        true = [0.5, 1.0, -2.0, 0.25]
        exact = [
            [
                [
                    sum(t * f for t, f in zip(true, [1.0, *run], strict=True))
                    for run in sub
                ]
                for sub in plot
            ]
            for plot in layout
        ]
        rec = split_split_plot_gls(layout, exact, eta_w, eta_s, "main")
        for u, w in zip(rec.coefficients, true, strict=True):
            self.assertLessEqual(abs(u - w), 1e-12)

    def test_simulated_variance_of_fixed_effects(self) -> None:
        """Sample variance of GLS estimates is sigma^2 M^-1 within 4 MCSE (EQ-094)."""
        rng = random.Random(20261204)
        layout = random_layout(rng, _SHAPE, 3)
        runs, plot_of, sub_of = flatten_layout(layout)
        eta_w, eta_s, sigma = 1.2, 0.5, 1.7
        x = model_rows(runs, "main")
        info = dense_information(x, dense_covariance(plot_of, sub_of, eta_w, eta_s))
        theory = [sigma**2 * v for v in (gauss_inverse(info)[i][i] for i in range(4))]
        beta0 = [1.0, 0.5, -0.5, 2.0]
        mean = [sum(b * f for b, f in zip(beta0, row, strict=True)) for row in x]
        n_rep = 3000
        draws: list[list[float]] = [[] for _ in range(4)]
        n_plot = len(layout)
        for _ in range(n_rep):
            w = [rng.gauss(0.0, sigma * math.sqrt(eta_w)) for _ in range(n_plot)]
            n_sub = max(sub_of) + 1
            u = [rng.gauss(0.0, sigma * math.sqrt(eta_s)) for _ in range(n_sub)]
            y = [
                mean[i] + w[plot_of[i]] + u[sub_of[i]] + rng.gauss(0.0, sigma)
                for i in range(len(runs))
            ]
            pos = 0
            resp = []
            for plot in layout:
                r_plot = []
                for sub in plot:
                    r_plot.append(y[pos : pos + len(sub)])
                    pos += len(sub)
                resp.append(r_plot)
            fit = split_split_plot_gls(layout, resp, eta_w, eta_s, "main")
            for k in range(4):
                draws[k].append(fit.coefficients[k])
        for k in range(4):
            m = sum(draws[k]) / n_rep
            var = sum((d - m) ** 2 for d in draws[k]) / (n_rep - 1)
            mcse = var * math.sqrt(2.0 / (n_rep - 1))
            self.assertLessEqual(abs(var - theory[k]), 4.0 * mcse, msg=f"coef {k}")
            self.assertLessEqual(abs(m - beta0[k]), 4.0 * math.sqrt(var / n_rep))

    def test_validation(self) -> None:
        """Invalid layouts and ratios are refused."""
        good = [[[[0.0, 1.0]], [[1.0, 0.0]]]]
        with self.assertRaises(ValueError):
            split_split_plot_information([], 1.0, 1.0)
        with self.assertRaises(ValueError):
            split_split_plot_information([[]], 1.0, 1.0)
        with self.assertRaises(ValueError):
            split_split_plot_information([[[]]], 1.0, 1.0)
        with self.assertRaises(ValueError):
            split_split_plot_information(good, -1.0, 1.0)
        with self.assertRaises(ValueError):
            split_split_plot_information(good, 1.0, -1.0)
        with self.assertRaises(ValueError):
            split_split_plot_information([[[[0.0, 1.0], [0.0]]]], 1.0, 1.0)
        with self.assertRaises(ValueError):
            split_split_plot_gls(good, [[[1.0], [2.0, 3.0]]], 1.0, 1.0, "main")
        self.assertEqual(
            split_split_plot_d_criterion(good, 1.0, 1.0, "interactions"), -math.inf
        )


# ----------------------------------------------------------------------
# Expected mean squares of the balanced layout
# ----------------------------------------------------------------------


def eye(n: int) -> Mat:
    """Return the identity matrix.

    Args:
        n: Size.

    Returns:
        The identity.

    References:
        [EQ-MEAS-DOE-095]. No mathematical equation of the package is used.

    """
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def avg(n: int) -> Mat:
    """Return the averaging projection ``J / n``.

    Args:
        n: Size.

    Returns:
        The matrix with every entry ``1 / n``.

    References:
        [EQ-MEAS-DOE-095]. No mathematical equation of the package is used.

    """
    return [[1.0 / n] * n for _ in range(n)]


def center(n: int) -> Mat:
    """Return the centering projection ``I - J / n``.

    Args:
        n: Size.

    Returns:
        The centering matrix.

    References:
        [EQ-MEAS-DOE-095]. No mathematical equation of the package is used.

    """
    return [[(1.0 if i == j else 0.0) - 1.0 / n for j in range(n)] for i in range(n)]


def kron(a: Mat, b: Mat) -> Mat:
    """Return the Kronecker product.

    Args:
        a: Left factor.
        b: Right factor.

    Returns:
        ``a (x) b``.

    References:
        [EQ-MEAS-DOE-095]. No mathematical equation of the package is used.

    """
    return [[x * y for x in ra for y in rb] for ra in a for rb in b]


def kron_all(*mats: Mat) -> Mat:
    """Return the Kronecker product of several matrices.

    Args:
        *mats: Factors, left to right.

    Returns:
        Their Kronecker product.

    References:
        [EQ-MEAS-DOE-095]. No mathematical equation of the package is used.

    """
    out = mats[0]
    for m in mats[1:]:
        out = kron(out, m)
    return out


class ExpectedMeanSquaresTests(unittest.TestCase):
    """Closed-form expected mean squares against dense quadratic forms."""

    def dense_ems(
        self,
        dims: tuple[int, int, int, int],
        sigma2: float,
        eta_w: float,
        eta_s: float,
        effects: tuple[list[float], list[float], list[float]],
    ) -> dict[str, tuple[float, float]]:
        """Return ``(df, E[MS])`` of the six contrasts from dense matrices.

        Runs are ordered (A level, replicate, B level, C level).

        Args:
            dims: ``(a, n, s, r)``.
            sigma2: Run-error variance.
            eta_w: Whole-plot ratio.
            eta_s: Subplot ratio.
            effects: Effects of the levels of A, B and C.

        Returns:
            For each contrast name the degrees of freedom and the expected
            mean square ``(tr(PV) + mu'P mu) / df``.

        References:
            [EQ-MEAS-DOE-095]. No mathematical equation of the package is used.

        """
        a, n, s, r = dims
        total = a * n * s * r
        plot_of = [i // (s * r) for i in range(total)]
        sub_of = [i // r for i in range(total)]
        v = [
            [sigma2 * val for val in row]
            for row in dense_covariance(plot_of, sub_of, eta_w, eta_s)
        ]
        ops = {
            "whole": kron_all(eye(a), center(n), avg(s), avg(r)),
            "sub": kron_all(eye(a), center(n), center(s), avg(r)),
            "run": kron_all(eye(a), center(n), eye(s), center(r)),
            "A": kron_all(center(a), avg(n), avg(s), avg(r)),
            "B": kron_all(avg(a), avg(n), center(s), avg(r)),
            "C": kron_all(avg(a), avg(n), avg(s), center(r)),
        }
        ea, eb, ec = effects
        mu = [ea[i // (n * s * r)] + eb[(i // r) % s] + ec[i % r] for i in range(total)]
        out = {}
        for name, proj in ops.items():
            df = trace(proj)
            tr_pv = sum(
                proj[i][k] * v[k][i] for i in range(total) for k in range(total)
            )
            pm = [sum(proj[i][k] * mu[k] for k in range(total)) for i in range(total)]
            quad = sum(mu[i] * pm[i] for i in range(total))
            out[name] = (df, (tr_pv + quad) / df)
        return out

    def test_expected_mean_squares_against_dense(self) -> None:
        """Closed forms equal dense tr(PV) and mu'P mu at 1e-12 (EQ-095)."""
        cases = (
            ((2, 2, 2, 2), 2.5, 0.8, 0.3, ([0.0, 1.0], [0.2, -0.4], [0.5, 0.1])),
            (
                (3, 2, 3, 2),
                0.7,
                2.0,
                1.5,
                ([0.3, -1.0, 0.9], [0.0, 1.0, 0.5], [2.0, -1.0]),
            ),
            ((2, 3, 2, 3), 1.0, 0.0, 0.0, ([0.0, 0.0], [0.0, 0.0], [0.0, 0.0, 0.0])),
        )
        for dims, sigma2, eta_w, eta_s, effects in cases:
            dense = self.dense_ems(dims, sigma2, eta_w, eta_s, effects)
            res = balanced_three_stratum_mean_squares(
                *dims,
                sigma2=sigma2,
                ratio_whole=eta_w,
                ratio_sub=eta_s,
                effects_a=effects[0],
                effects_b=effects[1],
                effects_c=effects[2],
            )
            pairs = {
                "whole": (res.df_whole, res.ems_whole),
                "sub": (res.df_sub, res.ems_sub),
                "run": (res.df_run, res.ems_run),
                "A": (dims[0] - 1, res.ems_a),
                "B": (dims[2] - 1, res.ems_b),
                "C": (dims[3] - 1, res.ems_c),
            }
            for name, (df, ems) in pairs.items():
                d_df, d_ems = dense[name]
                self.assertAlmostEqual(df, d_df, delta=1e-12, msg=name)
                self.assertLessEqual(abs(ems - d_ems), 1e-12 * abs(d_ems), msg=name)

    def test_degrees_of_freedom_add_up(self) -> None:
        """Treatment and error degrees of freedom sum to n - 1 (EQ-095)."""
        a, n, s, r = 3, 2, 4, 2
        res = balanced_three_stratum_mean_squares(a, n, s, r)
        treatments = a * s * r - 1
        self.assertEqual(
            treatments + res.df_whole + res.df_sub + res.df_run, a * n * s * r - 1
        )

    def test_validation(self) -> None:
        """Invalid sizes, variances and effect lists are refused."""
        with self.assertRaises(ValueError):
            balanced_three_stratum_mean_squares(1, 2, 2, 2)
        with self.assertRaises(ValueError):
            balanced_three_stratum_mean_squares(2, 2, 2, 2, sigma2=0.0)
        with self.assertRaises(ValueError):
            balanced_three_stratum_mean_squares(2, 2, 2, 2, ratio_whole=-1.0)
        with self.assertRaises(ValueError):
            balanced_three_stratum_mean_squares(2, 2, 2, 2, effects_a=[1.0])


if __name__ == "__main__":
    unittest.main()
