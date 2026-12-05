"""Tests for the E, G and c exchange search and the continuous G maximum.

The roadmap has no stored fixture for this package, so every oracle is named
without the ``FX-`` prefix and is recomputed here by a route independent of
the code under test. The helpers below build the model row, the dense
``n x n`` covariance ``V = I + eta Z Z'`` and its inverse by Gauss-Jordan
elimination, the eigenvalues by a cyclic Jacobi routine and the solves by
elimination, all in plain floats written in this file.

* ``test_crd_limit_*``: at ratio zero the value of the design returned by the
  search equals the criterion of an ordinary design computed from ``X'X``
  (relative 1e-12), for E, G and c, and equals the existing criteria of
  ``split_plot_further_criteria``.
* ``test_dense_covariance_*``: the same at positive ratios against the dense
  ``X' V^-1 X`` (relative 1e-10).
* ``test_never_worse_*``: every start ends no worse than it began, a design
  improved from a given start is no worse than the start, an optimum is a
  fixed point, and a singular start leaves the singular set.
* ``test_enumeration_*``: 2 factors (one hard, one easy), 8 runs, 4 whole
  plots of 2 runs, the 3 x 3 candidate grid: the criteria of every design are
  enumerated (up to the order of runs within a plot and of the whole plots,
  which the information does not depend on) and the best of the restarts is
  compared with the enumerated optimum.
* ``test_continuous_*``: the continuous maximum of the prediction variance on
  three designs against dense grids (the grid maximum may not exceed the
  reported maximum by more than a stated tolerance), on balls against polar
  grids, a singular design that Cholesky factorizes and the singularity
  threshold.

The Kiefer-Wolfowitz equivalence of the D and G criteria for approximate
designs (classical, not read) is context only and is not asserted anywhere.

References:
    [EQ-MEAS-DOE-110], [EQ-MEAS-DOE-111], [EQ-MEAS-DOE-130],
    [EQ-MEAS-DOE-131], [EQ-MEAS-DOE-080].

"""

from __future__ import annotations

import itertools
import math
import unittest
from collections.abc import Sequence

from uncertis.measurement.design import (
    split_plot_c_criterion,
    split_plot_e_criterion,
    split_plot_egc_exchange,
    split_plot_egc_improve,
    split_plot_g_criterion,
    split_plot_g_maximum,
)
from uncertis.measurement.design.split_plot.egc_exchange import _is_singular

Mat = list[list[float]]
GRID = (-1.0, 0.0, 1.0)


def model_row(point: Sequence[float], model: str) -> list[float]:
    """Return the model terms of a run, written independently of the library."""
    row = [1.0, *point]
    q = len(point)
    if model in ("interactions", "quadratic"):
        for i in range(q):
            for j in range(i + 1, q):
                row.append(point[i] * point[j])
    if model == "quadratic":
        row.extend(x * x for x in point)
    return row


def invert(m: Mat) -> Mat:
    """Invert a matrix by Gauss-Jordan elimination with partial pivoting."""
    n = len(m)
    a = [list(m[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-13:
            raise ValueError("singular")
        a[col], a[piv] = a[piv], a[col]
        d = a[col][col]
        a[col] = [x / d for x in a[col]]
        for r in range(n):
            if r != col:
                f = a[r][col]
                a[r] = [x - f * y for x, y in zip(a[r], a[col], strict=True)]
    return [row[n:] for row in a]


def jacobi_min(m: Mat) -> float:
    """Return the smallest eigenvalue of a symmetric matrix by cyclic Jacobi."""
    n = len(m)
    a = [row[:] for row in m]
    for _ in range(100):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        if off < 1e-15:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-300:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
                if abs(theta) > 1e150:
                    t = 0.5 / theta
                else:
                    t = math.copysign(1.0, theta) / (
                        abs(theta) + math.sqrt(theta * theta + 1.0)
                    )
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
    return min(a[i][i] for i in range(n))


def dense_information(
    plots: Sequence[Sequence[Sequence[float]]], eta: float, model: str
) -> Mat:
    """Return ``X' V^-1 X`` from the dense covariance ``I + eta Z Z'``."""
    runs = [run for plot in plots for run in plot]
    owner = [j for j, plot in enumerate(plots) for _ in plot]
    n = len(runs)
    x = [model_row(run, model) for run in runs]
    v = [
        [
            (1.0 if a == b else 0.0) + (eta if owner[a] == owner[b] else 0.0)
            for b in range(n)
        ]
        for a in range(n)
    ]
    vi = invert(v)
    p = len(x[0])
    return [
        [
            sum(x[a][r] * vi[a][b] * x[b][s] for a in range(n) for b in range(n))
            for s in range(p)
        ]
        for r in range(p)
    ]


def plain_information(plots: Sequence[Sequence[Sequence[float]]], model: str) -> Mat:
    """Return ``X'X`` of an ordinary design with the same runs."""
    x = [model_row(run, model) for plot in plots for run in plot]
    p = len(x[0])
    return [[sum(row[r] * row[s] for row in x) for s in range(p)] for r in range(p)]


def criteria_from(
    info: Mat, model: str, contrast: Sequence[float], region: Sequence[Sequence[float]]
) -> tuple[float, float, float]:
    """Return E, G and c from an information matrix by dense algebra."""
    e = jacobi_min(info)
    inv = invert(info)
    p = len(inv)
    g = max(
        sum(f[a] * inv[a][b] * f[b] for a in range(p) for b in range(p))
        for f in (model_row(pt, model) for pt in region)
    )
    c = sum(contrast[a] * inv[a][b] * contrast[b] for a in range(p) for b in range(p))
    return e, g, c


def grid_points(q: int) -> list[tuple[float, ...]]:
    """Return the grid ``{-1, 0, 1}^q``."""
    return list(itertools.product(GRID, repeat=q))


def dense_value(
    criterion: str, info: Mat, model: str, contrast: Sequence[float], q: int
) -> float:
    """Return one criterion of an information matrix by dense algebra."""
    e, g, c = criteria_from(info, model, contrast, grid_points(q))
    return {"e": e, "g": g, "c": c}[criterion]


class CompletelyRandomizedLimit(unittest.TestCase):
    """At ratio zero the criteria are those of an ordinary design."""

    def test_crd_limit_value_of_returned_design(self) -> None:
        """E, G and c of the returned design equal the plain ``X'X`` route."""
        cases = (
            ([2, 3, 3, 4], 1, 1, (0.0, 1.0, 1.0, -0.5), (1, 2), 4),
            ([3, 3, 3], 1, 2, (0.0, 1.0, 1.0, -0.5, 0.25, 0.0, 0.5), (1,), 2),
        )
        for sizes, n_hard, n_easy, contrast, seeds, starts in cases:
            q = n_hard + n_easy
            for criterion in ("e", "g", "c"):
                for seed in seeds:
                    res = split_plot_egc_exchange(
                        sizes,
                        n_hard,
                        n_easy,
                        0.0,
                        criterion,
                        contrast=contrast if criterion == "c" else None,
                        model="interactions",
                        starts=starts,
                        seed=seed,
                    )
                    info = plain_information(res.plots, "interactions")
                    expected = dict(
                        zip(
                            ("e", "g", "c"),
                            criteria_from(
                                info, "interactions", contrast, grid_points(q)
                            ),
                            strict=True,
                        )
                    )[criterion]
                    self.assertLess(abs(res.value - expected), 1e-12 * abs(expected))

    def test_crd_limit_equals_existing_criteria(self) -> None:
        """The value equals the evaluation functions of the existing module."""
        contrast = (0.0, 1.0, -1.0, 0.5)
        for ratio in (0.0, 1.5):
            for criterion, ref in (
                ("e", lambda p, r: split_plot_e_criterion(p, r, "interactions")),
                ("g", lambda p, r: split_plot_g_criterion(p, r, "interactions").value),
                (
                    "c",
                    lambda p, r: split_plot_c_criterion(p, r, contrast, "interactions"),
                ),
            ):
                res = split_plot_egc_exchange(
                    [2, 2, 2],
                    1,
                    1,
                    ratio,
                    criterion,
                    contrast=contrast if criterion == "c" else None,
                    starts=3,
                    seed=5,
                )
                expected = ref(res.plots, ratio)
                self.assertLess(abs(res.value - expected), 1e-12 * abs(expected))

    def test_dense_covariance_positive_ratios(self) -> None:
        """At ratios 0.5 and 3 the value equals the dense ``X' V^-1 X`` route."""
        contrast = (0.0, 1.0, 1.0, 0.5)
        for ratio in (0.5, 3.0):
            for criterion in ("e", "g", "c"):
                res = split_plot_egc_exchange(
                    [2, 2, 3],
                    1,
                    1,
                    ratio,
                    criterion,
                    contrast=contrast if criterion == "c" else None,
                    starts=4,
                    seed=11,
                )
                info = dense_information(res.plots, ratio, "interactions")
                expected = dense_value(criterion, info, "interactions", contrast, 2)
                self.assertLess(abs(res.value - expected), 1e-10 * abs(expected))


class NeverWorse(unittest.TestCase):
    """The exchange is monotone and an optimum is a fixed point."""

    def test_never_worse_every_start(self) -> None:
        """Each start ends no worse than it began, for all three criteria."""
        contrast = (0.0, 1.0, 1.0, 0.5)
        for criterion in ("e", "g", "c"):
            res = split_plot_egc_exchange(
                [2, 2, 2, 2],
                1,
                1,
                1.0,
                criterion,
                contrast=contrast if criterion == "c" else None,
                starts=8,
                seed=3,
            )
            self.assertEqual(len(res.start_values), 8)
            for before, after in zip(res.start_values, res.final_values, strict=True):
                if criterion == "e":
                    self.assertGreaterEqual(after, before)
                else:
                    self.assertLessEqual(after, before)
            # at least one start was strictly improved by the sweeps
            self.assertTrue(
                any(
                    (a > b if criterion == "e" else a < b)
                    for b, a in zip(res.start_values, res.final_values, strict=True)
                )
            )
            best = max(res.final_values) if criterion == "e" else min(res.final_values)
            self.assertLess(abs(res.value - best), 1e-11 * abs(best))

    def test_never_worse_improve_from_given_design(self) -> None:
        """Improving a given design is no worse, and an optimum is unchanged."""
        contrast = (0.0, 1.0, 1.0, 0.5)
        start = (
            ((-1.0, -1.0), (-1.0, -1.0)),
            ((-1.0, 0.0), (-1.0, -1.0)),
            ((1.0, 1.0), (1.0, 0.0)),
            ((0.0, 1.0), (0.0, 1.0)),
        )
        for criterion in ("e", "g", "c"):
            kwargs = {"contrast": contrast if criterion == "c" else None}
            before = dense_value(
                criterion,
                dense_information(start, 1.0, "interactions"),
                "interactions",
                contrast,
                2,
            )
            res = split_plot_egc_improve(start, 1, 1.0, criterion, **kwargs)
            after = dense_value(
                criterion,
                dense_information(res.plots, 1.0, "interactions"),
                "interactions",
                contrast,
                2,
            )
            self.assertLess(abs(res.start_values[0] - before), 1e-10 * abs(before))
            self.assertLess(abs(res.value - after), 1e-10 * abs(after))
            if criterion == "e":
                self.assertGreater(after, before)
            else:
                self.assertLess(after, before)
            again = split_plot_egc_improve(res.plots, 1, 1.0, criterion, **kwargs)
            self.assertEqual(again.plots, res.plots)
            self.assertEqual(again.value, res.value)

    def test_never_worse_singular_start_leaves_singular_set(self) -> None:
        """A start with equal runs has an infinite G and c value, and moves."""
        start = [[[0.0, 0.0], [0.0, 0.0]] for _ in range(3)]
        for criterion, contrast in (("g", None), ("c", (0.0, 1.0, 1.0, 0.5))):
            res = split_plot_egc_improve(start, 1, 1.0, criterion, contrast=contrast)
            self.assertEqual(res.start_values[0], math.inf)
            self.assertTrue(math.isfinite(res.value))

    def test_singular_threshold_helper(self) -> None:
        """Singular means smallest <= 1e-10 times largest, or no positive one."""
        self.assertTrue(_is_singular((1.0, 1e-10)))
        self.assertTrue(_is_singular((1.0, 0.5e-10)))
        self.assertFalse(_is_singular((1.0, 1.0001e-10)))
        self.assertFalse(_is_singular((7.0, 7.0)))
        self.assertTrue(_is_singular((0.0, 0.0)))
        self.assertFalse(_is_singular((1e8, 1.0001e-2)))
        self.assertTrue(_is_singular((1e8, 1e-2)))

    def test_singular_design_that_cholesky_factorizes(self) -> None:
        """A rank-deficient design with Cholesky success is singular everywhere.

        Here ``x1 = x2`` in every run (equal model columns) and the smallest
        eigenvalue of the information, computed by the Jacobi routine of this
        file, is below ``1e-10`` times the largest, yet the Cholesky inverse
        of the library succeeds: the old rule returned 2^53 for the maximum.
        """
        plots = [
            [(-1.0, -1.0), (1.0, 1.0), (0.5, 0.5)],
            [(0.2, 0.2), (1.0, 1.0)],
            [(-1.0, -1.0), (0.0, 0.0)],
        ]
        info = dense_information(plots, 0.3, "interactions")
        self.assertLess(jacobi_min(info), 1e-10 * max(info[i][i] for i in range(4)))
        res = split_plot_g_maximum(plots, 0.3, "interactions", seed=1, starts=3)
        self.assertEqual(res.value, math.inf)
        for criterion, contrast in (("g", None), ("c", (0.0, 1.0, 1.0, 0.5))):
            got = split_plot_egc_improve(
                plots, 0, 0.3, criterion, contrast=contrast, max_passes=1
            )
            self.assertEqual(got.start_values[0], math.inf)

    def test_truncation_is_reported(self) -> None:
        """A search cut short by ``max_passes`` says so, a converged one not."""
        cut = split_plot_egc_exchange(
            [2, 2, 2, 2], 1, 1, 1.0, "e", starts=8, seed=3, max_passes=1
        )
        full = split_plot_egc_exchange([2, 2, 2, 2], 1, 1, 1.0, "e", starts=8, seed=3)
        self.assertGreaterEqual(cut.truncated_starts, 1)
        self.assertEqual(full.truncated_starts, 0)

    def test_never_worse_seeded_and_deterministic(self) -> None:
        """The same seed gives the same design and record."""
        first = split_plot_egc_exchange([2, 2], 1, 1, 1.0, "e", starts=3, seed=9)
        second = split_plot_egc_exchange([2, 2], 1, 1, 1.0, "e", starts=3, seed=9)
        self.assertEqual(first, second)


def plot_types(
    levels: Sequence[float],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Return the whole plots of two runs up to the order of the runs."""
    types = []
    for h in levels:
        for i, a in enumerate(levels):
            for b in levels[i:]:
                types.append(((h, a), (h, b)))
    return types


def block_information(plot: Sequence[Sequence[float]], eta: float, model: str) -> Mat:
    """Return ``X_j' V_j^-1 X_j`` of one whole plot from its dense block."""
    k = len(plot)
    x = [model_row(run, model) for run in plot]
    v = [[(1.0 if a == b else 0.0) + eta for b in range(k)] for a in range(k)]
    vi = invert(v)
    p = len(x[0])
    return [
        [
            sum(x[a][r] * vi[a][b] * x[b][s] for a in range(k) for b in range(k))
            for s in range(p)
        ]
        for r in range(p)
    ]


class Enumeration(unittest.TestCase):
    """The search against the enumeration of every design of a small case."""

    ETA = 1.0
    MODEL = "interactions"
    CONTRAST = (0.0, 1.0, 1.0, 0.5)

    def test_enumeration_block_sum_equals_dense_information(self) -> None:
        """The block-diagonal sum used to enumerate equals the full dense route."""
        types = plot_types(GRID)
        self.assertEqual(len(types), 18)
        design = (types[0], types[7], types[12], types[17])
        blocks = [block_information(p, self.ETA, self.MODEL) for p in design]
        total = [[sum(b[r][s] for b in blocks) for s in range(4)] for r in range(4)]
        dense = dense_information(design, self.ETA, self.MODEL)
        for r in range(4):
            for s in range(4):
                self.assertLess(abs(total[r][s] - dense[r][s]), 1e-12)

    def test_enumeration_search_reaches_optimum(self) -> None:
        """Best of the restarts equals the enumerated optimum for E, G and c."""
        types = plot_types(GRID)
        blocks = [block_information(p, self.ETA, self.MODEL) for p in types]
        region = grid_points(2)
        best_e = -math.inf
        best_g = best_c = math.inf
        count = 0
        for combo in itertools.combinations_with_replacement(range(len(types)), 4):
            info = [
                [sum(blocks[k][r][s] for k in combo) for s in range(4)]
                for r in range(4)
            ]
            try:
                e, g, c = criteria_from(info, self.MODEL, self.CONTRAST, region)
            except ValueError:
                continue
            count += 1
            best_e = max(best_e, e)
            best_g = min(best_g, g)
            best_c = min(best_c, c)
        self.assertEqual(
            len(list(itertools.combinations_with_replacement(range(18), 4))), 5985
        )
        self.assertEqual(count, 3897)  # nonsingular of the 5985 designs
        for criterion, optimum in (("e", best_e), ("g", best_g), ("c", best_c)):
            res = split_plot_egc_exchange(
                [2, 2, 2, 2],
                1,
                1,
                self.ETA,
                criterion,
                contrast=self.CONTRAST if criterion == "c" else None,
                model=self.MODEL,
                starts=150 if criterion == "g" else 12,
                seed=2,
            )
            hits = sum(
                1 for v in res.final_values if abs(v - optimum) <= 1e-9 * abs(optimum)
            )
            self.assertGreaterEqual(hits, 1, (criterion, optimum, res.final_values))
            self.assertLess(abs(res.value - optimum), 1e-9 * abs(optimum))
            # no restart beats the enumerated optimum (it is the optimum)
            for v in res.final_values:
                if criterion == "e":
                    self.assertLessEqual(v, optimum * (1 + 1e-9))
                else:
                    self.assertGreaterEqual(v, optimum * (1 - 1e-9))
            # the optimum of the returned design from the dense route
            dense = dense_value(
                criterion,
                dense_information(res.plots, self.ETA, self.MODEL),
                self.MODEL,
                self.CONTRAST,
                2,
            )
            self.assertLess(abs(dense - optimum), 1e-9 * abs(optimum))


def box_grid(
    lower: Sequence[float], upper: Sequence[float], n: int
) -> list[tuple[float, ...]]:
    """Return a grid of ``n`` points per factor on a box, ends included."""
    axes = [
        [lo + (hi - lo) * i / (n - 1) for i in range(n)]
        for lo, hi in zip(lower, upper, strict=True)
    ]
    return list(itertools.product(*axes))


def dense_variance(inv: Mat, point: Sequence[float], model: str) -> float:
    """Return ``f(x)' inv f(x)`` by plain loops."""
    f = model_row(point, model)
    p = len(f)
    return sum(f[a] * inv[a][b] * f[b] for a in range(p) for b in range(p))


class ContinuousRegion(unittest.TestCase):
    """The continuous G maximum against dense grids."""

    TOL = 1e-8

    designs: list[tuple[str, tuple, int, float]] = []

    @classmethod
    def setUpClass(cls) -> None:
        """Find the three designs once: G-optimal, three-factor and quadratic."""
        d1 = split_plot_egc_exchange([2, 2, 2, 2], 1, 1, 1.0, "g", starts=5, seed=1)
        d2 = split_plot_egc_exchange(
            [3, 3, 3, 3], 1, 2, 2.0, "e", starts=4, seed=7, model="interactions"
        )
        d3 = split_plot_egc_exchange(
            [3, 3, 3, 3], 1, 1, 1.0, "e", starts=6, seed=3, model="quadratic"
        )
        cls.designs = [
            ("interactions", d1.plots, 2, 1.0),
            ("interactions", d2.plots, 3, 2.0),
            ("quadratic", d3.plots, 2, 1.0),
        ]

    def _designs(self) -> list[tuple[str, tuple, int, float]]:
        """Return the three designs, each as model, plots, factors and ratio."""
        return self.designs

    def test_continuous_box_against_dense_grid(self) -> None:
        """The dense-grid maximum does not exceed the reported one by 1e-8."""
        for (model, plots, q, eta), n in zip(
            self._designs(), (61, 21, 61), strict=True
        ):
            res = split_plot_g_maximum(plots, eta, model, seed=4)
            inv = invert(dense_information(plots, eta, model))
            grid_max = max(
                dense_variance(inv, pt, model)
                for pt in box_grid([-1.0] * q, [1.0] * q, n)
            )
            self.assertLessEqual(grid_max, res.value * (1 + self.TOL))
            self.assertEqual(len(res.point), q)
            self.assertTrue(all(-1.0 <= x <= 1.0 for x in res.point))
            at_point = dense_variance(inv, res.point, model)
            self.assertLess(abs(at_point - res.value), 1e-10 * res.value)
            discrete = split_plot_g_criterion(plots, eta, model).value
            self.assertLessEqual(discrete, res.value * (1 + 1e-12))
            self.assertEqual(res.region, "box")

    def test_continuous_interior_maximum(self) -> None:
        """A quadratic model on one factor has its maximum inside the box.

        Three whole plots of three runs with levels -1 (four runs), 0 (two)
        and 1 (three) and the quadratic model: the prediction variance peaks
        near the centre and not at a grid node, so the grid maximum lies
        below the reported one while the reported value is attained.
        """
        plots = (
            ((-1.0,), (0.0,), (1.0,)),
            ((-1.0,), (1.0,), (-1.0,)),
            ((1.0,), (0.0,), (-1.0,)),
        )
        res = split_plot_g_maximum(plots, 1.0, "quadratic", seed=4)
        inv = invert(dense_information(plots, 1.0, "quadratic"))
        fine = max(
            dense_variance(inv, (-1.0 + k / 200.0,), "quadratic") for k in range(401)
        )
        self.assertLessEqual(fine, res.value * (1 + self.TOL))
        self.assertLess(abs(res.point[0]), 0.1)
        self.assertLess(
            abs(dense_variance(inv, res.point, "quadratic") - res.value), 1e-10
        )
        for shift in (-1e-3, 1e-3):
            self.assertGreaterEqual(
                res.value,
                dense_variance(inv, (res.point[0] + shift,), "quadratic"),
            )
        # the discrete grid {-1, 0, 1} misses the interior maximum
        self.assertGreater(
            res.value, split_plot_g_criterion(plots, 1.0, "quadratic").value
        )

    def test_continuous_box_asymmetric_bounds(self) -> None:
        """A box that is not centred at the origin against its own grid."""
        model, plots, q, eta = self._designs()[0]
        bounds = [(0.0, 1.0), (-1.0, 0.5)]
        res = split_plot_g_maximum(plots, eta, model, bounds=bounds, seed=4)
        inv = invert(dense_information(plots, eta, model))
        grid_max = max(
            dense_variance(inv, pt, model)
            for pt in box_grid([0.0, -1.0], [1.0, 0.5], 61)
        )
        self.assertLessEqual(grid_max, res.value * (1 + self.TOL))
        for x, (lo, hi) in zip(res.point, bounds, strict=True):
            self.assertTrue(lo <= x <= hi)

    def test_continuous_ball_against_polar_grid(self) -> None:
        """On a ball of radius 1.2 the polar-grid maximum is not above it."""
        model, plots, _, eta = self._designs()[0]
        res = split_plot_g_maximum(plots, eta, model, radius=1.2, seed=4)
        inv = invert(dense_information(plots, eta, model))
        grid_max = max(
            dense_variance(
                inv,
                (
                    1.2 * r / 30.0 * math.cos(2 * math.pi * k / 240.0),
                    1.2 * r / 30.0 * math.sin(2 * math.pi * k / 240.0),
                ),
                model,
            )
            for r in range(31)
            for k in range(240)
        )
        self.assertLessEqual(grid_max, res.value * (1 + self.TOL))
        self.assertLessEqual(math.hypot(*res.point), 1.2 * (1 + 1e-12))
        self.assertEqual(res.region, "ball")

    def test_continuous_ball_local_maxima_off_the_axes(self) -> None:
        """A quadratic design on a ball with its maximum off every vertex.

        Ten runs in four whole plots with off-grid levels and ``eta = 0.7``;
        the global maximum on the ball of radius 1.3 is near ``(-1.276,
        -0.250)`` and the polar grid maximum may not exceed the reported one.
        """
        plots = [
            [(-1.0, 0.3)],
            [(0.5, -1.0), (0.5, 1.0), (0.5, 0.0)],
            [(1.0, 1.0), (1.0, -0.6)],
            [(-0.2, -1.0), (-0.2, 1.0), (-0.2, 0.4), (-0.2, -0.3)],
        ]
        res = split_plot_g_maximum(plots, 0.7, "quadratic", radius=1.3, seed=4)
        inv = invert(dense_information(plots, 0.7, "quadratic"))
        grid_max = max(
            dense_variance(
                inv,
                (
                    1.3 * r / 30.0 * math.cos(2 * math.pi * k / 240.0),
                    1.3 * r / 30.0 * math.sin(2 * math.pi * k / 240.0),
                ),
                "quadratic",
            )
            for r in range(31)
            for k in range(240)
        )
        self.assertLessEqual(grid_max, res.value * (1 + self.TOL))
        self.assertLess(abs(res.value - 4.656467), 1e-5)
        self.assertLess(abs(res.point[0] + 1.2757), 1e-3)
        self.assertLess(abs(res.point[1] + 0.2501), 1e-3)
        self.assertEqual(res.truncated_starts, 0)

    def test_continuous_truncation_is_reported(self) -> None:
        """A tiny evaluation limit stops every start and is reported."""
        model, plots, _, eta = self._designs()[0]
        res = split_plot_g_maximum(plots, eta, model, seed=4, max_evaluations=10)
        self.assertEqual(res.truncated_starts, res.starts)

    def test_continuous_refusals(self) -> None:
        """Invalid regions, ratios and counts are refused."""
        model, plots, _, eta = self._designs()[0]
        bad: list[dict[str, object]] = [
            {"bounds": [(0.0, 1.0)]},
            {"bounds": [(1.0, 1.0), (0.0, 1.0)]},
            {"radius": -1.0},
            {"radius": 1.0, "bounds": [(0.0, 1.0), (0.0, 1.0)]},
            {"starts": 0},
            {"tolerance": 0.0},
        ]
        for kwargs in bad:
            with self.assertRaises(ValueError):
                split_plot_g_maximum(plots, eta, model, **kwargs)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            split_plot_g_maximum(plots, -1.0, model)
        with self.assertRaises(ValueError):
            split_plot_g_maximum(plots, eta, "cubic")


class Refusals(unittest.TestCase):
    """Invalid inputs of the exchange."""

    def test_refusals_of_exchange(self) -> None:
        """Wrong criterion, contrast, region, counts and levels are refused."""
        cases: list[dict[str, object]] = [
            {"criterion": "d"},
            {"criterion": "c"},
            {"criterion": "c", "contrast": (1.0, 0.0)},
            {"criterion": "c", "contrast": (0.0, 0.0, 0.0, 0.0)},
            {"criterion": "e", "contrast": (1.0, 0.0, 0.0, 0.0)},
            {"criterion": "g", "region": []},
            {"criterion": "e", "region": [(0.0, 0.0)]},
            {
                "criterion": "c",
                "contrast": (0.0, 1.0, 1.0, 0.5),
                "region": [(0.0, 0.0)],
            },
            {"criterion": "g", "region": [(0.0,)]},
            {"criterion": "e", "levels": (1.0, 1.0)},
            {"criterion": "e", "starts": 0},
            {"criterion": "e", "model": "cubic"},
            {"criterion": "e", "ratio": -1.0},
        ]
        for case in cases:
            kwargs = {"ratio": 1.0, "model": "interactions", **case}
            criterion = kwargs.pop("criterion")
            ratio = kwargs.pop("ratio")
            with self.assertRaises(ValueError, msg=str(case)):
                split_plot_egc_exchange(
                    [2, 2],
                    1,
                    1,
                    ratio,
                    criterion,
                    **kwargs,  # type: ignore[arg-type]
                )
        with self.assertRaises(ValueError):
            split_plot_egc_exchange([], 1, 1, 1.0, "e")
        with self.assertRaises(ValueError):
            split_plot_egc_exchange([2, 0], 1, 1, 1.0, "e")
        with self.assertRaises(ValueError):
            split_plot_egc_exchange([2, 2], 0, 0, 1.0, "e")
        with self.assertRaises(ValueError):
            split_plot_egc_improve(
                [[[0.0, 0.0], [1.0, 0.0]]], 1, 1.0, "e"
            )  # hard factor varies within the plot


if __name__ == "__main__":
    unittest.main()
