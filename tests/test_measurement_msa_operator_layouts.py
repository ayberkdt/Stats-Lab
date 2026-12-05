"""Tests for unbalanced operator layouts and nested layouts of any depth.

No roadmap fixture applies. Every expected number is recomputed by a route
that does not share the code under test:

- the restricted likelihood, score and information of the unbalanced layout
  are compared with the dense ``N x N`` formulas built from the full covariance of the
  readings, the score with central differences, the information with the covariance of
  the score over seeded data sets, the maximum with grids and with the existing
  three-stage REML of :mod:`uncertis.measurement.quality_control.msa_unbalanced_nested`
  for batches nested in operators;
- the ANOVA-type sums of squares and their coefficients are compared with
  dense projection matrices of the full design (``y' A y`` and
  ``tr(A V)``);
- a balanced layout is compared with the moment estimators of
  :func:`uncertis.measurement.destructive_operator_study`;
- the nested layouts of four stages are compared with dense averaging
  matrices (expected mean squares, variances of the component estimators
  and Satterthwaite degrees of freedom as quadratic-form moments), with
  :func:`uncertis.measurement.nested_gauge_study` at three stages and with a
  seeded simulation. Simulation is never an expected value.

References:
    [EQ-MEAS-MSA-060], [EQ-MEAS-MSA-061], [EQ-MEAS-MSA-062],
    [EQ-MEAS-MSA-063], [EQ-MEAS-MSA-064], [EQ-MEAS-MSA-065].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    destructive_operator_study,
    fit_nested_reml,
    fit_unbalanced_operator_reml,
    multistage_expected_mean_squares,
    multistage_nested_study,
    nested_gauge_study,
    simulate_unbalanced_operator_layout,
    unbalanced_operator_anova,
    unbalanced_operator_restricted_loglik,
    unbalanced_operator_score_information,
)
from uncertis.numerics.linalg import inverse_spd, log_det_spd, lu_solve
from uncertis.stats.distributions import ChiSquare

REPORT: dict[str, object] = {}  # numbers of the last run, read by the report script

NAMES = ("operator", "batch", "interaction", "within")
COUNTS = [[2, 3, 1, 2], [1, 2, 2, 0], [3, 0, 2, 2]]  # 0 = cell not run
TRUE_VAR = (1.4, 2.2, 0.9, 1.1)


def rel(a: float, b: float) -> float:
    """Return ``|a - b| / (1 + |b|)``.

    Args:
        a: Computed value.
        b: Reference value.

    Returns:
        The scaled difference.

    References:
        [EQ-MEAS-MSA-060]. No mathematical equation is evaluated.

    """
    return abs(a - b) / (1.0 + abs(b))


def draw(
    counts: list[list[int]], var: tuple[float, ...], rng: random.Random
) -> list[list[list[float]]]:
    """Draw one data set of the operator-by-batch layout.

    Args:
        counts: Readings per cell.
        var: Operator, batch, interaction and within variances.
        rng: Generator.

    Returns:
        ``y[i][j]`` lists of readings.

    References:
        [EQ-MEAS-MSA-065]. No mathematical equation is evaluated.

    """
    sd = [math.sqrt(v) for v in var]
    eo = [rng.gauss(0.0, sd[0]) for _ in counts]
    eb = [rng.gauss(0.0, sd[1]) for _ in counts[0]]
    y = []
    for i, row in enumerate(counts):
        cells = []
        for j, n in enumerate(row):
            shared = 4.0 + eo[i] + eb[j] + rng.gauss(0.0, sd[2])
            cells.append([shared + rng.gauss(0.0, sd[3]) for _ in range(n)])
        y.append(cells)
    return y


def readings(y: list[list[list[float]]]) -> tuple[list[float], list[tuple[int, int]]]:
    """Flatten ``y[i][j]`` into readings and their ``(operator, batch)``.

    Args:
        y: The layout.

    Returns:
        The readings and the cell label of each.

    References:
        [EQ-MEAS-MSA-060]. No mathematical equation is evaluated.

    """
    vals: list[float] = []
    lab: list[tuple[int, int]] = []
    for i, row in enumerate(y):
        for j, cell in enumerate(row):
            for v in cell:
                vals.append(v)
                lab.append((i, j))
    return vals, lab


def structures(lab: list[tuple[int, int]]) -> list[list[list[float]]]:
    """Return the dense structure matrices ``Z_k Z_k'`` of the four effects.

    Args:
        lab: ``(operator, batch)`` of each reading.

    Returns:
        ``K_O``, ``K_B``, ``K_OB`` and ``K_w = I``.

    References:
        [EQ-MEAS-MSA-060]. No mathematical equation is evaluated.

    """
    n = len(lab)
    return [
        [[1.0 if lab[a][0] == lab[c][0] else 0.0 for c in range(n)] for a in range(n)],
        [[1.0 if lab[a][1] == lab[c][1] else 0.0 for c in range(n)] for a in range(n)],
        [[1.0 if lab[a] == lab[c] else 0.0 for c in range(n)] for a in range(n)],
        [[1.0 if a == c else 0.0 for c in range(n)] for a in range(n)],
    ]


def dense_cov(
    ks: list[list[list[float]]], var: tuple[float, ...] | list[float]
) -> list[list[float]]:
    """Return ``V = sum_k var_k K_k``.

    Args:
        ks: Structure matrices.
        var: Variances.

    Returns:
        The covariance matrix of the readings.

    References:
        [EQ-MEAS-MSA-060]. No mathematical equation is evaluated.

    """
    n = len(ks[0])
    return [
        [math.fsum(v * k[a][c] for v, k in zip(var, ks, strict=True)) for c in range(n)]
        for a in range(n)
    ]


def dense_p(v: list[list[float]]) -> tuple[list[list[float]], float]:
    """Return ``P = V^-1 - V^-1 1 1' V^-1 / (1' V^-1 1)`` and ``log|V|``.

    Args:
        v: Dense covariance.

    Returns:
        ``P`` and the log determinant of ``V``.

    References:
        [EQ-MEAS-MSA-060]. No mathematical equation is evaluated.

    """
    t = tuple(tuple(r) for r in v)
    inv = inverse_spd(t)
    w = [math.fsum(r) for r in inv]
    s = math.fsum(w)
    n = len(w)
    p = [[inv[a][c] - w[a] * w[c] / s for c in range(n)] for a in range(n)]
    return p, log_det_spd(t)


def dense_loglik(
    vals: list[float], ks: list[list[list[float]]], var: tuple[float, ...] | list[float]
) -> float:
    """Return the dense restricted log-likelihood with a mean-only model.

    ``-(N-1) log(2 pi)/2 - [log|V| + log(1'V^-1 1) + y'Py] / 2``, the
    likelihood integrated over the mean with a flat prior.

    Args:
        vals: Readings.
        ks: Structure matrices.
        var: Variances.

    Returns:
        The log-likelihood.

    References:
        [EQ-MEAS-MSA-060]. No mathematical equation is evaluated.

    """
    v = dense_cov(ks, var)
    t = tuple(tuple(r) for r in v)
    inv = inverse_spd(t)
    s = math.fsum(math.fsum(r) for r in inv)
    p, logdet = dense_p(v)
    n = len(vals)
    yp = math.fsum(vals[a] * p[a][c] * vals[c] for a in range(n) for c in range(n))
    return -0.5 * (n - 1) * math.log(2 * math.pi) - 0.5 * (logdet + math.log(s) + yp)


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Return the dense product ``a b``.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        The product.

    References:
        [EQ-MEAS-MSA-061]. No mathematical equation is evaluated.

    """
    bt = list(zip(*b, strict=True))
    return [
        [math.fsum(x * y for x, y in zip(r, c, strict=True)) for c in bt] for r in a
    ]


def trace(a: list[list[float]]) -> float:
    """Return the trace.

    Args:
        a: Square matrix.

    Returns:
        ``sum_i a_ii``.

    References:
        [EQ-MEAS-MSA-061]. No mathematical equation is evaluated.

    """
    return math.fsum(a[i][i] for i in range(len(a)))


def dense_score_info(
    vals: list[float], ks: list[list[list[float]]], var: tuple[float, ...] | list[float]
) -> tuple[list[float], list[list[float]]]:
    """Return the dense REML score and expected information.

    Args:
        vals: Readings.
        ks: Structure matrices.
        var: Variances.

    Returns:
        ``(y'P K_k P y - tr(P K_k)) / 2`` and ``tr(P K_k P K_l) / 2``.

    References:
        [EQ-MEAS-MSA-061]. No mathematical equation is evaluated.

    """
    p, _ = dense_p(dense_cov(ks, var))
    n = len(vals)
    py = [math.fsum(p[a][c] * vals[c] for c in range(n)) for a in range(n)]
    pk = [matmul(p, k) for k in ks]
    score = [
        0.5
        * (
            math.fsum(py[a] * k[a][c] * py[c] for a in range(n) for c in range(n))
            - trace(m)
        )
        for k, m in zip(ks, pk, strict=True)
    ]
    info = [[0.5 * trace(matmul(pk[i], pk[j])) for j in range(4)] for i in range(4)]
    return score, info


class UnbalancedLikelihoodTest(unittest.TestCase):
    """Restricted likelihood, score and information against dense forms."""

    def setUp(self) -> None:
        """Draw one unbalanced data set and its dense structures."""
        self.y = draw(COUNTS, TRUE_VAR, random.Random(20261203))
        self.vals, self.lab = readings(self.y)
        self.ks = structures(self.lab)

    def test_restricted_loglik_equals_dense_formula(self) -> None:
        """The cell-mean form equals the ``N x N`` restricted likelihood."""
        worst = 0.0
        for var in [
            TRUE_VAR,
            (0.3, 0.5, 2.0, 0.7),
            (0.0, 1.0, 0.0, 1.0),
            (5.0, 0.2, 0.1, 3.0),
            (1.0, 1.0, 1.0, 1.0),
        ]:
            got = unbalanced_operator_restricted_loglik(self.y, var)
            ref = dense_loglik(self.vals, self.ks, var)
            worst = max(worst, rel(got, ref))
            self.assertLess(rel(got, ref), 1e-11, var)
        REPORT["loglik_dense"] = worst

    def test_score_and_information_equal_dense_formulas(self) -> None:
        """Score and information equal the dense ``P`` expressions."""
        worst_s = worst_i = 0.0
        for var in [TRUE_VAR, (0.3, 0.5, 2.0, 0.7), (4.0, 0.2, 0.1, 3.0)]:
            score, info = unbalanced_operator_score_information(self.y, var)
            ds, di = dense_score_info(self.vals, self.ks, var)
            for k in range(4):
                worst_s = max(worst_s, rel(score[k], ds[k]))
                for m in range(4):
                    worst_i = max(worst_i, rel(info[k][m], di[k][m]))
        REPORT["score_dense"] = worst_s
        REPORT["info_dense"] = worst_i
        self.assertLess(worst_s, 1e-10)
        self.assertLess(worst_i, 1e-10)

    def test_score_equals_central_differences_of_the_likelihood(self) -> None:
        """The analytic score is the gradient of the restricted likelihood."""
        var = [1.0, 1.7, 0.6, 1.3]
        score, _ = unbalanced_operator_score_information(self.y, var)
        worst = 0.0
        for k in range(4):
            h = 1e-5
            up = list(var)
            dn = list(var)
            up[k] += h
            dn[k] -= h
            fd = (
                unbalanced_operator_restricted_loglik(self.y, up)
                - unbalanced_operator_restricted_loglik(self.y, dn)
            ) / (2 * h)
            worst = max(worst, rel(score[k], fd))
        REPORT["score_fd"] = worst
        self.assertLess(worst, 1e-7)

    def test_information_is_the_covariance_of_the_score(self) -> None:
        """Mean zero and covariance equal to the information at the truth."""
        rng = random.Random(77)
        reps = 1200
        sc = [
            unbalanced_operator_score_information(
                draw(COUNTS, TRUE_VAR, rng), TRUE_VAR
            )[0]
            for _ in range(reps)
        ]
        _, info = unbalanced_operator_score_information(
            draw(COUNTS, TRUE_VAR, rng), TRUE_VAR
        )
        worst_mean = 0.0
        worst_cov = 0.0
        for k in range(4):
            col = [s[k] for s in sc]
            m = math.fsum(col) / reps
            sd = math.sqrt(math.fsum((x - m) ** 2 for x in col) / (reps - 1))
            worst_mean = max(worst_mean, abs(m) / (sd / math.sqrt(reps)))
            for lcol in range(k, 4):
                prod = [s[k] * s[lcol] for s in sc]
                pm = math.fsum(prod) / reps
                psd = math.sqrt(math.fsum((x - pm) ** 2 for x in prod) / (reps - 1))
                z = abs(pm - info[k][lcol]) / (psd / math.sqrt(reps))
                worst_cov = max(worst_cov, z)
        REPORT["score_mean_mcse"] = worst_mean
        REPORT["score_cov_mcse"] = worst_cov
        self.assertLess(worst_mean, 4.5)
        self.assertLess(worst_cov, 4.5)


class UnbalancedFitTest(unittest.TestCase):
    """The REML maximizer against grids, boundaries and a nested fit."""

    def test_interior_fit_is_not_beaten_by_a_grid(self) -> None:
        """No point of a 4-D log grid or a stencil exceeds the fit."""
        y = draw(COUNTS, (2.0, 3.0, 1.5, 1.0), random.Random(5))
        fit = fit_unbalanced_operator_reml(y)
        self.assertEqual(fit.boundary, ())
        self.assertTrue(fit.converged)
        est = [fit.estimates[n] for n in NAMES]
        best = unbalanced_operator_restricted_loglik(y, est)
        self.assertAlmostEqual(best, fit.loglik, places=10)
        top = -math.inf
        for a in (0.4, 0.7, 1.0, 1.5, 2.5):
            for b in (0.4, 0.7, 1.0, 1.5, 2.5):
                for c in (0.4, 0.7, 1.0, 1.5, 2.5):
                    for d in (0.4, 0.7, 1.0, 1.5, 2.5):
                        v = unbalanced_operator_restricted_loglik(
                            y, [est[0] * a, est[1] * b, est[2] * c, est[3] * d]
                        )
                        top = max(top, v)
        REPORT["grid_best_minus_fit"] = top - best
        self.assertLessEqual(top, best + 1e-10)
        score, _ = unbalanced_operator_score_information(y, est)
        scaled = max(abs(s * v) for s, v in zip(score, est, strict=True))
        REPORT["fit_scaled_score"] = scaled
        self.assertLess(scaled, 1e-8)
        for k in range(4):
            for sign in (-1.0, 1.0):
                trial = list(est)
                trial[k] *= 1.0 + sign * 1e-4
                self.assertLessEqual(
                    unbalanced_operator_restricted_loglik(y, trial), best + 1e-12
                )

    def test_boundary_fit_satisfies_the_kuhn_tucker_conditions(self) -> None:
        """A zero interaction has a non-positive score and the rest peak."""
        y = draw(COUNTS, (2.0, 3.0, 0.0, 1.0), random.Random(5))
        fit = fit_unbalanced_operator_reml(y)
        self.assertIn("interaction", fit.boundary)
        est = [fit.estimates[n] for n in NAMES]
        self.assertEqual(est[2], 0.0)
        score, _ = unbalanced_operator_score_information(y, est)
        REPORT["boundary_score_interaction"] = score[2]
        self.assertLessEqual(score[2], 1e-9)
        for k in (0, 1, 3):
            self.assertLess(abs(score[k] * est[k]), 1e-8)
        best = unbalanced_operator_restricted_loglik(y, est)
        top = -math.inf
        for a in (0.5, 0.8, 1.0, 1.25, 2.0):
            for b in (0.5, 0.8, 1.0, 1.25, 2.0):
                for d in (0.5, 0.8, 1.0, 1.25, 2.0):
                    top = max(
                        top,
                        unbalanced_operator_restricted_loglik(
                            y, [est[0] * a, est[1] * b, 0.0, est[3] * d]
                        ),
                    )
        self.assertLessEqual(top, best + 1e-10)

    def test_batches_nested_in_operators_equal_the_three_stage_reml(self) -> None:
        """No interaction and disjoint batches give the nested REML."""
        counts = [[2, 3, 0, 0, 0], [0, 0, 2, 4, 0], [0, 0, 0, 0, 3]]
        worst = 0.0
        for seed, var, edge in ((3, 8.0, ()), (31, 3.0, ("operator",))):
            y = draw(counts, (var, 2.0, 0.0, 1.0), random.Random(seed))
            mine = fit_unbalanced_operator_reml(y, include_interaction=False)
            ref = fit_nested_reml([[c for c in row if c] for row in y])
            self.assertEqual(mine.boundary, edge)
            self.assertEqual(len(ref.boundary), len(edge))
            pairs = [
                (mine.estimates["operator"], ref.estimates[0]),
                (mine.estimates["batch"], ref.estimates[1]),
                (mine.estimates["within"], ref.estimates[2]),
            ]
            worst = max(worst, max(rel(a, b) for a, b in pairs))
            self.assertLess(abs(mine.loglik - ref.loglik), 1e-9)
            self.assertLess(abs(mine.total - ref.total), 1e-9 * (1 + ref.total))
        REPORT["nested_vs_three_stage"] = worst
        self.assertLess(worst, 1e-8)

    def test_interval_and_total_are_reported(self) -> None:
        """Wald intervals bracket interior estimates and the total."""
        y = draw(COUNTS, (2.0, 3.0, 1.5, 1.0), random.Random(5))
        fit = fit_unbalanced_operator_reml(y, level=0.9)
        for n in NAMES:
            self.assertLess(fit.lower[n], fit.estimates[n])
            self.assertGreater(fit.upper[n], fit.estimates[n])
        self.assertLess(fit.total_interval[0], fit.total)
        self.assertGreater(fit.total_interval[1], fit.total)
        self.assertEqual(fit.readings, 20)
        self.assertEqual(fit.cells, 10)

    def test_disjoint_batches_with_interaction_are_not_identified(self) -> None:
        """Batch and interaction coincide when every batch has one operator."""
        counts = [[2, 3, 0, 0], [0, 0, 2, 0], [0, 0, 0, 4]]
        y = draw(counts, (1.0, 1.0, 1.0, 1.0), random.Random(3))
        with self.assertRaises(ValueError):
            fit_unbalanced_operator_reml(y)
        fit = fit_unbalanced_operator_reml(y, include_interaction=False)
        self.assertEqual(fit.cells, 4)


class BalancedAgreementTest(unittest.TestCase):
    """A balanced layout reproduces the moment estimators of the module."""

    def setUp(self) -> None:
        """Draw a balanced 3 x 4 x 3 data set with positive components."""
        self.counts = [[3] * 4 for _ in range(3)]
        self.y = draw(self.counts, (4.0, 6.0, 2.0, 1.0), random.Random(8))

    def test_reml_and_anova_equal_the_balanced_moment_estimators(self) -> None:
        """Both estimators equal ``destructive_operator_study`` at 1e-10."""
        ref = destructive_operator_study(self.y).components
        self.assertTrue(all(v > 0.0 for v in ref.values()))
        fit = fit_unbalanced_operator_reml(self.y)
        anova = unbalanced_operator_anova(self.y)
        worst_r = max(rel(fit.estimates[n], ref[n]) for n in NAMES)
        worst_a = max(rel(anova.components[n], ref[n]) for n in NAMES)
        REPORT["balanced_reml"] = worst_r
        REPORT["balanced_anova"] = worst_a
        self.assertLess(worst_r, 1e-10)
        self.assertLess(worst_a, 1e-10)

    def test_balanced_without_interaction_is_the_additive_two_way(self) -> None:
        """Leaving the interaction out pools its sum of squares with error."""
        anova = unbalanced_operator_anova(self.y, include_interaction=False)
        full = unbalanced_operator_anova(self.y)
        pooled = full.sums_of_squares["OB"] + full.sums_of_squares["E"]
        self.assertLess(rel(anova.sums_of_squares["E"], pooled), 1e-12)
        self.assertEqual(anova.degrees_of_freedom["E"], 3 * 4 * 3 - 3 - 4 + 1)
        self.assertEqual(anova.components["interaction"], 0.0)


def design_columns(
    lab: list[tuple[int, int]], terms: tuple[str, ...]
) -> list[list[float]]:
    """Return the full-data columns of a fixed-effects design.

    Args:
        lab: ``(operator, batch)`` of each reading.
        terms: Any of ``"O"``, ``"B"`` and ``"OB"``; an intercept is added.

    Returns:
        The columns.

    References:
        [EQ-MEAS-MSA-062]. No mathematical equation is evaluated.

    """
    n = len(lab)
    cols = [[1.0] * n]
    if "O" in terms:
        for i in sorted({a for a, _ in lab}):
            cols.append([1.0 if a == i else 0.0 for a, _ in lab])
    if "B" in terms:
        for j in sorted({b for _, b in lab}):
            cols.append([1.0 if b == j else 0.0 for _, b in lab])
    if "OB" in terms:
        for cell in sorted(set(lab)):
            cols.append([1.0 if x == cell else 0.0 for x in lab])
    return cols


def projector(cols: list[list[float]]) -> list[list[float]]:
    """Return the orthogonal projector onto the span of the columns.

    Classical Gram-Schmidt on the full-data columns (not the cell reduction
    of the code under test).

    Args:
        cols: Columns of equal length.

    Returns:
        The ``N x N`` projector.

    References:
        [EQ-MEAS-MSA-062]. No mathematical equation is evaluated.

    """
    basis: list[list[float]] = []
    for col in cols:
        v = list(col)
        for q in basis:
            d = math.fsum(a * b for a, b in zip(q, col, strict=True))
            v = [a - d * b for a, b in zip(v, q, strict=True)]
        nrm = math.sqrt(math.fsum(a * a for a in v))
        if nrm > 1e-9 * math.sqrt(math.fsum(a * a for a in col)):
            basis.append([a / nrm for a in v])
    n = len(cols[0])
    return [[math.fsum(q[a] * q[c] for q in basis) for c in range(n)] for a in range(n)]


def msub(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Return ``a - b``.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        The difference.

    References:
        [EQ-MEAS-MSA-062]. No mathematical equation is evaluated.

    """
    return [
        [x - y for x, y in zip(r, s, strict=True)] for r, s in zip(a, b, strict=True)
    ]


class AnovaTypeTest(unittest.TestCase):
    """Sums of squares and expectations of the ANOVA-type estimator."""

    def check(self, include_interaction: bool, seed: int) -> tuple[float, float]:
        """Compare sums of squares and coefficients with dense projectors.

        Args:
            include_interaction: Whether the interaction is in the model.
            seed: Seed of the data.

        Returns:
            Largest relative differences of the sums of squares and of the
            expected-value coefficients.

        References:
            [EQ-MEAS-MSA-062]. No mathematical equation is evaluated.

        """
        y = draw(COUNTS, TRUE_VAR, random.Random(seed))
        vals, lab = readings(y)
        ks = structures(lab)
        n = len(lab)
        ident = [[1.0 if a == c else 0.0 for c in range(n)] for a in range(n)]
        p_ob = projector(design_columns(lab, ("O", "B")))
        p_o = projector(design_columns(lab, ("O",)))
        p_b = projector(design_columns(lab, ("B",)))
        mats = {"O": msub(p_ob, p_b), "B": msub(p_ob, p_o)}
        if include_interaction:
            p_cell = projector(design_columns(lab, ("OB",)))
            mats["OB"] = msub(p_cell, p_ob)
            mats["E"] = msub(ident, p_cell)
        else:
            mats["E"] = msub(ident, p_ob)
        an = unbalanced_operator_anova(y, include_interaction=include_interaction)
        self.assertEqual(set(an.terms), set(mats))
        worst_ss = worst_c = 0.0
        for t, a in mats.items():
            quad = math.fsum(
                vals[i] * a[i][j] * vals[j] for i in range(n) for j in range(n)
            )
            worst_ss = max(worst_ss, rel(an.sums_of_squares[t], quad))
            self.assertEqual(an.degrees_of_freedom[t], round(trace(a)))
            coef = an.coefficients[t]
            names = NAMES if include_interaction else ("operator", "batch", "within")
            for k, name in enumerate(NAMES):
                if name not in names:
                    continue
                ref = trace(matmul(a, ks[k]))
                worst_c = max(worst_c, rel(coef[name], ref))
        return worst_ss, worst_c

    def test_sums_of_squares_and_coefficients_equal_dense_traces(self) -> None:
        """``SS = y' A y`` and ``E(SS) = sum_k sigma_k^2 tr(A K_k)``."""
        for flag in (True, False):
            ss, co = self.check(flag, 91)
            REPORT[f"anova_ss_{flag}"] = ss
            REPORT[f"anova_coef_{flag}"] = co
            self.assertLess(ss, 1e-10)
            self.assertLess(co, 1e-10)

    def test_inserting_the_expectations_returns_the_truth(self) -> None:
        """The linear system is solved by the true components."""
        y = draw(COUNTS, TRUE_VAR, random.Random(91))
        an = unbalanced_operator_anova(y)
        for t in an.terms:
            expected = math.fsum(
                an.coefficients[t][n] * v for n, v in zip(NAMES, TRUE_VAR, strict=True)
            )
            self.assertGreater(expected, 0.0)
        # solve the system with the expected values on the right-hand side
        rows = [[an.coefficients[t][n] for n in NAMES] for t in an.terms]
        rhs = [math.fsum(r[k] * TRUE_VAR[k] for k in range(4)) for r in rows]
        sol = lu_solve(tuple(tuple(r) for r in rows), tuple(rhs))
        for got, want in zip(sol, TRUE_VAR, strict=True):
            self.assertLess(rel(got, want), 1e-10)

    def test_non_estimable_layout_is_refused(self) -> None:
        """Batches read by one operator each make the interaction inestimable."""
        counts = [[2, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 3]]
        y = draw(counts, (1.0, 1.0, 1.0, 1.0), random.Random(1))
        with self.assertRaises(ValueError):
            unbalanced_operator_anova(y)


class UnbalancedSimulationTest(unittest.TestCase):
    """Seeded bias and coverage of both estimators."""

    def test_anova_is_unbiased_and_reml_covers(self) -> None:
        """The ANOVA mean is within 4.5 standard errors of the truth."""
        sim = simulate_unbalanced_operator_layout(
            COUNTS,
            operator=TRUE_VAR[0],
            batch=TRUE_VAR[1],
            interaction=TRUE_VAR[2],
            within=TRUE_VAR[3],
            replications=150,
            seed=20261203,
        )
        REPORT["sim_failures"] = sim.failures
        self.assertEqual(sim.failures, 0)
        for n, v in zip(NAMES, TRUE_VAR, strict=True):
            z = (sim.anova_mean[n] - v) / sim.anova_se[n]
            REPORT[f"sim_anova_z_{n}"] = z
            REPORT[f"sim_reml_z_{n}"] = (sim.reml_mean[n] - v) / sim.reml_se[n]
            REPORT[f"sim_cov_{n}"] = sim.coverage[n]
            self.assertLess(abs(z), 4.5, n)
        REPORT["sim_boundary"] = dict(sim.boundary)
        # the within variance has an exact chi-square interval at the truth
        self.assertGreater(sim.coverage["within"], 0.88)
        for n in NAMES:
            self.assertGreater(sim.coverage[n], 0.80, n)
            self.assertLessEqual(sim.coverage[n], 1.0)

    def test_without_interaction_the_simulation_runs(self) -> None:
        """The additive model is simulated with a zero interaction."""
        sim = simulate_unbalanced_operator_layout(
            COUNTS,
            operator=1.0,
            batch=2.0,
            interaction=0.0,
            within=1.0,
            replications=60,
            seed=4,
            include_interaction=False,
        )
        self.assertNotIn("interaction", sim.reml_mean)
        for n, v in (("operator", 1.0), ("batch", 2.0), ("within", 1.0)):
            self.assertLess(abs(sim.anova_mean[n] - v) / sim.anova_se[n], 4.5)

    def test_simulation_is_deterministic(self) -> None:
        """The same seed gives the same means."""
        kw = {
            "operator": 1.0,
            "batch": 1.0,
            "interaction": 0.5,
            "within": 1.0,
            "replications": 8,
            "seed": 9,
        }
        a = simulate_unbalanced_operator_layout(COUNTS, **kw)  # type: ignore[arg-type]
        b = simulate_unbalanced_operator_layout(COUNTS, **kw)  # type: ignore[arg-type]
        self.assertEqual(a.reml_mean, b.reml_mean)
        self.assertEqual(a.anova_mean, b.anova_mean)


class ValidationTest(unittest.TestCase):
    """Refusals of invalid layouts and arguments."""

    def test_invalid_inputs_are_refused(self) -> None:
        """Small, ragged, non-finite and inconsistent inputs raise."""
        y = draw(COUNTS, TRUE_VAR, random.Random(2))
        with self.assertRaises(ValueError):
            fit_unbalanced_operator_reml(y[:1])
        with self.assertRaises(ValueError):
            fit_unbalanced_operator_reml([r[:1] for r in y])
        with self.assertRaises(ValueError):
            fit_unbalanced_operator_reml([y[0], y[1][:3], y[2]])
        with self.assertRaises(ValueError):
            fit_unbalanced_operator_reml(y, level=1.0)
        with self.assertRaises(ValueError):
            unbalanced_operator_restricted_loglik(y, [1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            unbalanced_operator_restricted_loglik(y, [1.0, -1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            unbalanced_operator_restricted_loglik(y, [1.0, 1.0, 1.0, 0.0])
        bad = [[list(c) for c in r] for r in y]
        bad[0][0][0] = math.nan
        with self.assertRaises(ValueError):
            fit_unbalanced_operator_reml(bad)
        single = draw([[1, 1, 1], [1, 1, 1]], (1.0, 1.0, 1.0, 1.0), random.Random(3))
        with self.assertRaises(ValueError):
            fit_unbalanced_operator_reml(single)
        with self.assertRaises(ValueError):
            unbalanced_operator_anova(single)
        with self.assertRaises(ValueError):
            simulate_unbalanced_operator_layout(
                COUNTS, operator=-1.0, batch=1.0, interaction=1.0, within=1.0
            )
        with self.assertRaises(ValueError):
            simulate_unbalanced_operator_layout(
                COUNTS,
                operator=1.0,
                batch=1.0,
                interaction=1.0,
                within=1.0,
                include_interaction=False,
            )
        same = [[[1.0, 1.0] for _ in range(3)] for _ in range(3)]
        with self.assertRaises(ValueError):
            fit_unbalanced_operator_reml(same)


# ---------------------------------------------------------- nested, any depth

SIZES4 = (3, 2, 2, 2)  # four stages, 24 readings


def stage_labels(sizes: tuple[int, ...]) -> list[tuple[int, ...]]:
    """List the index tuple of every reading in storage order.

    Args:
        sizes: Units at each stage.

    Returns:
        One tuple ``(i_1, ..., i_s)`` per reading.

    References:
        [EQ-MEAS-MSA-063]. No mathematical equation is evaluated.

    """
    out: list[tuple[int, ...]] = [()]
    for a in sizes:
        out = [t + (i,) for t in out for i in range(a)]
    return out


def averaging(labels: list[tuple[int, ...]], depth: int) -> list[list[float]]:
    """Return the matrix averaging readings that share the first ``depth`` indices.

    Args:
        labels: Index tuples of the readings.
        depth: Number of leading indices that define a group.

    Returns:
        The projector onto group-constant vectors.

    References:
        [EQ-MEAS-MSA-063]. No mathematical equation is evaluated.

    """
    keys = [t[:depth] for t in labels]
    size = {k: keys.count(k) for k in set(keys)}
    return [[1.0 / size[a] if a == b else 0.0 for b in keys] for a in keys]


def stage_matrices(sizes: tuple[int, ...]) -> list[list[list[float]]]:
    """Return the dense matrix ``A_l`` of every sum of squares.

    Args:
        sizes: Units at each stage.

    Returns:
        ``M_l - M_(l-1)`` for ``l = 1, ..., s`` with ``M_l`` the averaging
        over the first ``l`` indices and ``M_s = I``.

    References:
        [EQ-MEAS-MSA-063]. No mathematical equation is evaluated.

    """
    labels = stage_labels(sizes)
    ms = [averaging(labels, d) for d in range(len(sizes) + 1)]
    return [msub(ms[d], ms[d - 1]) for d in range(1, len(sizes) + 1)]


def stage_cov(sizes: tuple[int, ...], var: list[float]) -> list[list[float]]:
    """Return the dense covariance of the readings of a nested layout.

    Args:
        sizes: Units at each stage.
        var: One variance per stage; the last is the repeatability.

    Returns:
        ``sum_l var_l [same first l indices]``.

    References:
        [EQ-MEAS-MSA-063]. No mathematical equation is evaluated.

    """
    labels = stage_labels(sizes)
    n = len(labels)
    return [
        [
            math.fsum(
                var[d - 1]
                for d in range(1, len(sizes) + 1)
                if labels[a][:d] == labels[c][:d]
            )
            for c in range(n)
        ]
        for a in range(n)
    ]


def nested_draw(
    sizes: tuple[int, ...], var: list[float], rng: random.Random
) -> list[object]:
    """Draw a balanced nested array with independent normal stage effects.

    Args:
        sizes: Units at each stage.
        var: One variance per stage.
        rng: Generator.

    Returns:
        The nested lists.

    References:
        [EQ-MEAS-MSA-065]. No mathematical equation is evaluated.

    """
    sd = [math.sqrt(v) for v in var]

    def build(depth: int, base: float) -> object:
        """Return the subtree below one unit.

        Args:
            depth: Number of stages already fixed.
            base: Sum of the effects above.

        Returns:
            A list of subtrees or readings.

        References:
            [EQ-MEAS-MSA-065]. No mathematical equation is evaluated.

        """
        out = []
        for _ in range(sizes[depth]):
            value = base + rng.gauss(0.0, sd[depth])
            out.append(value if depth == len(sizes) - 1 else build(depth + 1, value))
        return out

    return build(0, 3.0)  # type: ignore[return-value]


def flatten(node: object) -> list[float]:
    """Flatten a nested array.

    Args:
        node: Nested lists of numbers.

    Returns:
        The numbers in storage order.

    References:
        [EQ-MEAS-MSA-063]. No mathematical equation is evaluated.

    """
    if isinstance(node, list):
        return [v for c in node for v in flatten(c)]
    return [float(node)]  # type: ignore[arg-type]


class MultiStageDenseTest(unittest.TestCase):
    """Four-stage expected mean squares, variances and degrees of freedom."""

    var = [3.0, 1.5, 0.8, 0.5]

    def setUp(self) -> None:
        """Draw a four-stage data set and build the dense matrices."""
        self.y = nested_draw(SIZES4, self.var, random.Random(61))
        self.vals = flatten(self.y)
        self.study = multistage_nested_study(self.y)
        self.mats = stage_matrices(SIZES4)
        self.cov = stage_cov(SIZES4, self.var)

    def test_sizes_and_degrees_of_freedom(self) -> None:
        """Sizes are read from the array and the degrees of freedom add up."""
        self.assertEqual(self.study.sizes, SIZES4)
        self.assertEqual(self.study.degrees_of_freedom, (2, 3, 6, 12))
        self.assertEqual(sum(self.study.degrees_of_freedom), 24 - 1)
        for a, nu in zip(self.mats, self.study.degrees_of_freedom, strict=True):
            self.assertAlmostEqual(trace(a), nu, places=12)

    def test_sums_of_squares_equal_quadratic_forms(self) -> None:
        """``SS_l = y' A_l y`` for the dense averaging matrices."""
        n = len(self.vals)
        worst = 0.0
        for a, ss in zip(self.mats, self.study.sums_of_squares, strict=True):
            q = math.fsum(
                self.vals[i] * a[i][j] * self.vals[j]
                for i in range(n)
                for j in range(n)
            )
            worst = max(worst, rel(ss, q))
        REPORT["stage_ss_dense"] = worst
        self.assertLess(worst, 1e-12)
        mean = math.fsum(self.vals) / n
        total = math.fsum((v - mean) ** 2 for v in self.vals)
        self.assertLess(rel(math.fsum(self.study.sums_of_squares), total), 1e-12)

    def test_expected_mean_squares_equal_dense_traces(self) -> None:
        """``E(MS_l) = tr(A_l V) / nu_l`` for several variance sets."""
        worst = 0.0
        for var in (self.var, [0.2, 4.0, 0.1, 2.0], [1.0, 1.0, 1.0, 1.0]):
            cov = stage_cov(SIZES4, var)
            ems = self.study.expected_mean_squares(var)
            for a, nu, e in zip(
                self.mats, self.study.degrees_of_freedom, ems, strict=True
            ):
                ref = trace(matmul(a, cov)) / nu
                worst = max(worst, rel(e, ref))
            self.assertEqual(ems, multistage_expected_mean_squares(SIZES4, var))
        REPORT["stage_ems_dense"] = worst
        self.assertLess(worst, 1e-12)

    def test_estimators_are_unbiased_for_the_expectations(self) -> None:
        """Replacing mean squares by their expectations returns the variances."""
        ems = self.study.expected_mean_squares(self.var)
        c = self.study.coefficients
        back = [(ems[i] - ems[i + 1]) / c[i] for i in range(3)] + [ems[3]]
        for got, want in zip(back, self.var, strict=True):
            self.assertLess(rel(got, want), 1e-12)

    def test_component_variances_equal_dense_quadratic_form_variances(self) -> None:
        """``Var(L) = 2 tr((A_L V)^2)`` for each component estimator."""
        nu = self.study.degrees_of_freedom
        c = self.study.coefficients
        n = len(self.vals)
        exact = self.study.component_variances(self.var)
        worst = 0.0
        for stage in range(4):
            a_l = [[x / nu[stage] for x in r] for r in self.mats[stage]]
            if stage < 3:
                nxt = self.mats[stage + 1]
                a_l = [
                    [
                        (x - z / nu[stage + 1]) / c[stage]
                        for x, z in zip(r, s, strict=True)
                    ]
                    for r, s in zip(a_l, nxt, strict=True)
                ]
            m = matmul(a_l, self.cov)
            ref = 2.0 * trace(matmul(m, m))
            worst = max(worst, rel(exact[stage], ref))
            self.assertEqual(len(a_l), n)
        REPORT["stage_var_dense"] = worst
        self.assertLess(worst, 1e-10)

    def test_expected_dof_equals_two_mean_squared_over_variance(self) -> None:
        """The Satterthwaite degrees of freedom are ``2 theta^2 / Var``."""
        exact = self.study.component_variances(self.var)
        dof = self.study.expected_dof(self.var)
        worst = 0.0
        for stage in range(4):
            ref = 2.0 * self.var[stage] ** 2 / exact[stage]
            worst = max(worst, rel(dof[stage], ref))
        REPORT["stage_dof_dense"] = worst
        self.assertLess(worst, 1e-10)
        self.assertEqual(dof[3], 12.0)
        zero = self.study.expected_dof([0.0, 1.0, 1.0, 1.0])
        self.assertTrue(math.isnan(zero[0]))

    def test_observed_dof_and_intervals(self) -> None:
        """Observed degrees of freedom follow the plug-in formula."""
        ms = self.study.mean_squares
        nu = self.study.degrees_of_freedom
        for stage in range(3):
            d = ms[stage] - ms[stage + 1]
            if d > 0.0:
                ref = (
                    d
                    * d
                    / (ms[stage] ** 2 / nu[stage] + ms[stage + 1] ** 2 / nu[stage + 1])
                )
                self.assertLess(rel(self.study.satterthwaite_dof[stage], ref), 1e-12)
        self.assertEqual(self.study.satterthwaite_dof[3], 12.0)
        ints = self.study.component_intervals(0.9)
        self.assertEqual(tuple(ints), self.study.names)
        last = ints["repeatability"]
        q = ChiSquare(12.0)
        self.assertLess(rel(last.lower, 12.0 * ms[3] / q.quantile(0.95)), 1e-8)
        self.assertLess(rel(last.upper, 12.0 * ms[3] / q.quantile(0.05)), 1e-8)


class MultiStageAgreementTest(unittest.TestCase):
    """Two and three stages equal the existing closed forms."""

    def test_three_stages_equal_the_nested_gauge_study(self) -> None:
        """Components, mean squares and degrees of freedom at 1e-12."""
        y = nested_draw((4, 3, 2), [2.0, 1.0, 0.7], random.Random(14))
        mine = multistage_nested_study(y)  # type: ignore[arg-type]
        ref = nested_gauge_study(y)  # type: ignore[arg-type]
        worst = 0.0
        pairs = [
            (mine.components[0], ref.components["operator"]),
            (mine.components[1], ref.components["part"]),
            (mine.components[2], ref.components["repeatability"]),
            (mine.mean_squares[0], ref.mean_squares["O"]),
            (mine.mean_squares[1], ref.mean_squares["P(O)"]),
            (mine.mean_squares[2], ref.mean_squares["E"]),
            (mine.sums_of_squares[0], ref.sums_of_squares["O"]),
            (mine.sums_of_squares[1], ref.sums_of_squares["P(O)"]),
            (mine.sums_of_squares[2], ref.sums_of_squares["E"]),
        ]
        for a, b in pairs:
            worst = max(worst, rel(a, b))
        REPORT["three_stage_vs_existing"] = worst
        self.assertLess(worst, 1e-12)
        self.assertEqual(
            mine.degrees_of_freedom,
            (
                ref.degrees_of_freedom["O"],
                ref.degrees_of_freedom["P(O)"],
                ref.degrees_of_freedom["E"],
            ),
        )
        self.assertEqual(
            mine.expected_mean_squares([2.0, 1.0, 0.7]),
            [
                x
                for x in (
                    ref.expected_mean_squares(0.7, 1.0, 2.0)["O"],
                    ref.expected_mean_squares(0.7, 1.0, 2.0)["P(O)"],
                    ref.expected_mean_squares(0.7, 1.0, 2.0)["E"],
                )
            ],
        )
        self.assertLess(rel(mine.total, ref.total_variance), 1e-12)

    def test_two_stages_equal_the_one_way_anova(self) -> None:
        """The first component is ``(MSB - MSW) / n`` of a one-way layout."""
        y = nested_draw((5, 4), [1.5, 0.6], random.Random(3))
        mine = multistage_nested_study(y, names=["group", "error"])  # type: ignore[arg-type]
        rows = y  # type: ignore[assignment]
        means = [math.fsum(r) / 4 for r in rows]  # type: ignore[union-attr]
        grand = math.fsum(means) / 5
        msb = 4 * math.fsum((m - grand) ** 2 for m in means) / 4
        msw = (
            math.fsum(
                (v - m) ** 2
                for r, m in zip(rows, means, strict=True)
                for v in r  # type: ignore[union-attr]
            )
            / 15
        )
        self.assertLess(rel(mine.components[0], (msb - msw) / 4), 1e-12)
        self.assertLess(rel(mine.components[1], msw), 1e-12)
        self.assertEqual(mine.names, ("group", "error"))
        self.assertEqual(mine.degrees_of_freedom, (4, 15))

    def test_five_stages_have_consistent_constants(self) -> None:
        """The coefficients and degrees of freedom of five stages."""
        sizes = (2, 3, 2, 2, 2)
        y = nested_draw(sizes, [1.0, 1.0, 1.0, 1.0, 1.0], random.Random(2))
        study = multistage_nested_study(y)  # type: ignore[arg-type]
        self.assertEqual(study.coefficients, (24, 8, 4, 2, 1))
        self.assertEqual(study.degrees_of_freedom, (1, 4, 6, 12, 24))
        self.assertEqual(sum(study.degrees_of_freedom), 2 * 3 * 2 * 2 * 2 - 1)
        ems = multistage_expected_mean_squares(sizes, [1.0] * 5)
        self.assertEqual(ems, [24 + 8 + 4 + 2 + 1, 8 + 4 + 2 + 1, 4 + 2 + 1, 3, 1])

    def test_negative_component_is_reported_as_computed(self) -> None:
        """Equal group means give a negative first-stage estimate."""
        y = [
            [[1.0, 2.0], [3.0, 4.0]],
            [[1.0, 2.0], [3.0, 4.0]],
            [[1.0, 2.0], [3.0, 4.0]],
        ]
        study = multistage_nested_study(y)
        self.assertEqual(study.sums_of_squares[0], 0.0)
        self.assertLess(study.components[0], 0.0)
        self.assertIn("stage_1", study.negative_components)
        self.assertTrue(math.isnan(study.satterthwaite_dof[0]))

    def test_invalid_arrays_are_refused(self) -> None:
        """Ragged, shallow, mixed-depth and mis-named arrays raise."""
        with self.assertRaises(ValueError):
            multistage_nested_study([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            multistage_nested_study([[1.0, 2.0], [3.0]])
        with self.assertRaises(ValueError):
            multistage_nested_study([[1.0, 2.0], [3.0, 4.0], [5.0, [6.0]]])
        with self.assertRaises(ValueError):
            multistage_nested_study([[1.0, 2.0], [3.0, 4.0]], names=["a"])
        with self.assertRaises(ValueError):
            multistage_nested_study([[1.0, math.inf], [3.0, 4.0]])
        with self.assertRaises(ValueError):
            multistage_nested_study([[1.0], [2.0]])
        with self.assertRaises(ValueError):
            multistage_nested_study([])
        with self.assertRaises(ValueError):
            multistage_expected_mean_squares([2], [1.0])
        with self.assertRaises(ValueError):
            multistage_expected_mean_squares([2, 2], [1.0])
        with self.assertRaises(ValueError):
            multistage_expected_mean_squares([2, 2], [1.0, -1.0])


class MultiStageSimulationTest(unittest.TestCase):
    """Seeded simulation of a four-stage layout."""

    def test_means_variances_and_interval_coverage(self) -> None:
        """Unbiasedness, exact variances and Satterthwaite coverage."""
        var = [3.0, 1.5, 0.8, 0.5]
        rng = random.Random(20261203)
        reps = 1000
        comps: list[list[float]] = [[] for _ in range(4)]
        hit = [0] * 4
        counted = [0] * 4
        template = multistage_nested_study(nested_draw(SIZES4, var, rng))  # type: ignore[arg-type]
        for _ in range(reps):
            study = multistage_nested_study(nested_draw(SIZES4, var, rng))  # type: ignore[arg-type]
            ints = study.component_intervals(0.95)
            for k, name in enumerate(study.names):
                comps[k].append(study.components[k])
                iv = ints[name]
                counted[k] += 1
                if iv.lower <= var[k] <= iv.upper:
                    hit[k] += 1
        exact = template.component_variances(var)
        worst_mean = worst_var = 0.0
        for k in range(4):
            m = math.fsum(comps[k]) / reps
            d2 = [(x - m) ** 2 for x in comps[k]]
            s2 = math.fsum(d2) / (reps - 1)
            worst_mean = max(worst_mean, abs(m - var[k]) / math.sqrt(s2 / reps))
            # standard error of the sample variance from the sample kurtosis
            se2 = math.sqrt(math.fsum((v - s2) ** 2 for v in d2) / (reps - 1) / reps)
            worst_var = max(worst_var, abs(s2 - exact[k]) / se2)
        cover = [h / c for h, c in zip(hit, counted, strict=True)]
        REPORT["stage_sim_mean_z"] = worst_mean
        REPORT["stage_sim_var_z"] = worst_var
        REPORT["stage_sim_cover"] = cover
        self.assertLess(worst_mean, 4.5)
        self.assertLess(worst_var, 4.5)
        self.assertGreater(cover[3], 0.93)
        for c in cover:
            self.assertGreater(c, 0.88)


if __name__ == "__main__":
    unittest.main()
