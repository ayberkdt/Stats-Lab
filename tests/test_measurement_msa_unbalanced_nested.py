"""Tests for REML of unbalanced two-stage and three-stage nested studies.

No roadmap fixture applies (the formulas are derived here), so every expected
number is recomputed by a different route:

- the closed-form restricted log-likelihood against the dense ``N x N``
  restricted likelihood evaluated in exact rational arithmetic (determinant
  and inverse by Gauss-Jordan elimination of fractions);
- the REML score against central differences of the closed form, and the
  score and expected information against the dense ``P`` matrix
  ``P = V^-1 - V^-1 1 1' V^-1 / (1' V^-1 1)`` in exact arithmetic
  (``tr(P K_k P K_l) / 2``);
- the information as the covariance of the score over seeded data sets;
- the balanced ANOVA estimates and their exact variances
  (``2 E_k^2 / nu_k`` combinations) for balanced layouts with interior
  estimates, at 1e-8;
- a likelihood grid, and a boundary case with a closed-form oracle;
- a seeded study of bias and coverage, reported and never an expected value.

References:
    [EQ-MEAS-MSA-040], [EQ-MEAS-MSA-041], [EQ-MEAS-MSA-042].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction
from itertools import product

from probstat.measurement import (
    fit_nested_reml,
    nested_gauge_study,
    nested_reml_study,
    nested_restricted_loglik,
    nested_score_information,
)

REPORT: dict[str, object] = {}  # numbers of the last run, read by the report script

THREE = [[2, 3], [1, 2, 2], [3, 1], [2, 2], [3, 2]]  # readings per cell
TWO = [3, 1, 2, 4, 2, 3]  # readings per group


def draw_three(
    shape: list[list[int]], var: tuple[float, float, float], rng: random.Random
) -> list[list[list[float]]]:
    """Draw a three-stage data set of the given shape.

    Args:
        shape: Readings per cell for each group.
        var: ``(sigma_A^2, sigma_B^2, sigma_e^2)``.
        rng: Random generator.

    Returns:
        ``y[i][j][k]``.

    References:
        [EQ-MEAS-MSA-040]. No mathematical equation is evaluated.

    """
    out = []
    for cells in shape:
        top = rng.gauss(0.0, math.sqrt(var[0]))
        group = []
        for n in cells:
            mid = rng.gauss(0.0, math.sqrt(var[1]))
            group.append(
                [10.0 + top + mid + rng.gauss(0.0, math.sqrt(var[2])) for _ in range(n)]
            )
        out.append(group)
    return out


def draw_two(
    shape: list[int], var: tuple[float, float], rng: random.Random
) -> list[list[float]]:
    """Draw a two-stage data set of the given shape.

    Args:
        shape: Readings per group.
        var: ``(sigma_A^2, sigma_e^2)``.
        rng: Random generator.

    Returns:
        ``y[i][k]``.

    References:
        [EQ-MEAS-MSA-040]. No mathematical equation is evaluated.

    """
    return [
        [10.0 + top + rng.gauss(0.0, math.sqrt(var[1])) for _ in range(n)]
        for n in shape
        for top in [rng.gauss(0.0, math.sqrt(var[0]))]
    ]


# ------------------------------------------------------------ exact algebra


def labels(y: list, stages: int) -> list[tuple[int, int]]:
    """Return ``(group, cell)`` of each reading in storage order.

    Args:
        y: Two-stage or three-stage array.
        stages: 2 or 3.

    Returns:
        One pair per reading.

    References:
        [EQ-MEAS-MSA-040]. No mathematical equation is evaluated.

    """
    out = []
    cell_id = 0
    for gi, g in enumerate(y):
        if stages == 2:
            out += [(gi, cell_id)] * len(g)
            cell_id += 1
        else:
            for c in g:
                out += [(gi, cell_id)] * len(c)
                cell_id += 1
    return out


def readings(y: list, stages: int) -> list[float]:
    """Flatten the readings in storage order.

    Args:
        y: Two-stage or three-stage array.
        stages: 2 or 3.

    Returns:
        A list of readings.

    References:
        [EQ-MEAS-MSA-040]. No mathematical equation is evaluated.

    """
    if stages == 2:
        return [v for g in y for v in g]
    return [v for g in y for c in g for v in c]


def pattern(lab: list[tuple[int, int]], stages: int, k: int) -> list[list[int]]:
    """Return the 0/1 covariance pattern ``K_k`` of component ``k``.

    Args:
        lab: ``(group, cell)`` of each reading.
        stages: 2 or 3.
        k: Component index, the repeatability last.

    Returns:
        The matrix ``Z_k Z_k'``.

    References:
        [EQ-MEAS-MSA-041]. No mathematical equation is evaluated.

    """
    n = len(lab)
    if k == stages - 1:
        return [[1 if a == b else 0 for b in range(n)] for a in range(n)]
    level = 0 if (stages == 3 and k == 0) else 1  # group for the top, else cell
    return [
        [1 if lab[a][level] == lab[b][level] else 0 for b in range(n)] for a in range(n)
    ]


def frac_matrix(rows: list[list[int]] | list[list[float]]) -> list[list[Fraction]]:
    """Convert a matrix to exact fractions.

    Args:
        rows: Matrix of numbers.

    Returns:
        The same matrix of fractions.

    References:
        [EQ-MEAS-MSA-041]. No mathematical equation is evaluated.

    """
    return [[Fraction(x) for x in r] for r in rows]


def inv_det(a: list[list[Fraction]]) -> tuple[list[list[Fraction]], Fraction]:
    """Return the inverse and determinant by Gauss-Jordan elimination.

    Args:
        a: Square matrix of fractions, nonsingular.

    Returns:
        ``(a^-1, det a)`` exactly.

    References:
        [EQ-MEAS-MSA-040]. No mathematical equation is evaluated.

    """
    n = len(a)
    m = [row[:] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(a)]
    det = Fraction(1)
    for c in range(n):
        piv = next(r for r in range(c, n) if m[r][c] != 0)
        if piv != c:
            m[c], m[piv] = m[piv], m[c]
            det = -det
        det *= m[c][c]
        p = m[c][c]
        m[c] = [x / p for x in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0:
                f = m[r][c]
                m[r] = [x - f * z for x, z in zip(m[r], m[c], strict=True)]
    return [row[n:] for row in m], det


def mat_mul(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the product of two matrices of fractions.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        ``a b``.

    References:
        [EQ-MEAS-MSA-041]. No mathematical equation is evaluated.

    """
    cols = list(zip(*b, strict=True))
    return [
        [sum((x * z for x, z in zip(r, c, strict=True)), Fraction(0)) for c in cols]
        for r in a
    ]


def log_fraction(x: Fraction) -> float:
    """Return the natural logarithm of a positive fraction.

    Args:
        x: Positive fraction.

    Returns:
        ``log x`` computed from numerator and denominator.

    References:
        [EQ-MEAS-MSA-040]. No mathematical equation is evaluated.

    """
    return math.log(x.numerator) - math.log(x.denominator)


def dense_model(y: list, var: list[float], stages: int) -> dict[str, object]:
    """Evaluate the dense restricted likelihood, score and information exactly.

    Args:
        y: Two-stage or three-stage array.
        var: Variances, the repeatability last.
        stages: 2 or 3.

    Returns:
        ``loglik`` (float), ``score`` (list) and ``info`` (matrix), computed
        from the full ``N x N`` matrices in exact arithmetic.

    References:
        [EQ-MEAS-MSA-040], [EQ-MEAS-MSA-041]. No mathematical equation is
        evaluated.

    """
    lab = labels(y, stages)
    n = len(lab)
    pats = [frac_matrix(pattern(lab, stages, k)) for k in range(stages)]
    cov = [
        [
            sum((Fraction(var[k]) * pats[k][a][b] for k in range(stages)), Fraction(0))
            for b in range(n)
        ]
        for a in range(n)
    ]
    inv, det = inv_det(cov)
    obs = [Fraction(v) for v in readings(y, stages)]
    w = [sum(row, Fraction(0)) for row in inv]
    s = sum(w, Fraction(0))
    mu = sum((wi * yi for wi, yi in zip(w, obs, strict=True)), Fraction(0)) / s
    res = [yi - mu for yi in obs]
    z = [sum((inv[a][b] * res[b] for b in range(n)), Fraction(0)) for a in range(n)]
    rvr = sum((r * zi for r, zi in zip(res, z, strict=True)), Fraction(0))
    loglik = -0.5 * (n - 1) * math.log(2.0 * math.pi) - 0.5 * (
        log_fraction(det) + log_fraction(s) + float(rvr)
    )
    p_mat = [[inv[a][b] - w[a] * w[b] / s for b in range(n)] for a in range(n)]
    pk = [mat_mul(p_mat, pats[k]) for k in range(stages)]
    py = [sum((p_mat[a][b] * obs[b] for b in range(n)), Fraction(0)) for a in range(n)]
    score = []
    for k in range(stages):
        form = sum(
            (py[a] * pats[k][a][b] * py[b] for a in range(n) for b in range(n)),
            Fraction(0),
        )
        tr = sum((pk[k][a][a] for a in range(n)), Fraction(0))
        score.append(float((form - tr) / 2))
    info = [[0.0] * stages for _ in range(stages)]
    for k in range(stages):
        for m in range(k, stages):
            tr = sum(
                (pk[k][a][b] * pk[m][b][a] for a in range(n) for b in range(n)),
                Fraction(0),
            )
            info[k][m] = info[m][k] = float(tr / 2)
    return {"loglik": loglik, "score": score, "info": info}


class ClosedFormAgainstDenseTest(unittest.TestCase):
    """The group-wise closed forms equal the dense N x N algebra."""

    def setUp(self) -> None:
        """Build one unbalanced data set of each depth."""
        rng = random.Random(41)
        self.three = draw_three(THREE, (2.0, 1.5, 1.0), rng)
        self.two = draw_two(TWO, (2.0, 1.0), rng)

    def cases(self) -> list[tuple[list, int, list[float]]]:
        """Return the data sets with several variance vectors each.

        Returns:
            Triples of data, stages and variances.

        References:
            [EQ-MEAS-MSA-040]. No mathematical equation is evaluated.

        """
        out: list[tuple[list, int, list[float]]] = []
        for var in ([2.0, 1.5, 1.0], [0.3, 0.7, 2.5], [0.0, 1.2, 0.8], [1.0, 0.0, 0.5]):
            out.append((self.three, 3, var))
        for var2 in ([2.0, 1.0], [0.4, 3.0], [0.0, 1.5]):
            out.append((self.two, 2, var2))
        return out

    def test_restricted_loglik_equals_exact_dense(self) -> None:
        """Closed-form restricted log-likelihood equals the dense one (rel 1e-12)."""
        worst = 0.0
        for y, stages, var in self.cases():
            dense = dense_model(y, var, stages)["loglik"]
            got = nested_restricted_loglik(y, var)
            rel = abs(got - dense) / abs(dense)  # type: ignore[operator]
            worst = max(worst, rel)
            self.assertLess(rel, 1e-12, (stages, var))
        REPORT["loglik_worst_rel"] = worst

    def test_score_and_information_equal_exact_dense(self) -> None:
        """Score and expected information equal the dense P-matrix values (1e-10)."""
        worst_s = 0.0
        worst_i = 0.0
        for y, stages, var in self.cases():
            dense = dense_model(y, var, stages)
            score, info = nested_score_information(y, var)
            for k in range(stages):
                ref = dense["score"][k]  # type: ignore[index]
                err = abs(score[k] - ref) / (1.0 + abs(ref))
                worst_s = max(worst_s, err)
                self.assertLess(err, 1e-10, (stages, var, k))
                for m in range(stages):
                    ref_i = dense["info"][k][m]  # type: ignore[index]
                    err_i = abs(info[k][m] - ref_i) / abs(ref_i)
                    worst_i = max(worst_i, err_i)
                    self.assertLess(err_i, 1e-10, (stages, var, k, m))
        REPORT["score_worst"] = worst_s
        REPORT["info_worst"] = worst_i

    def test_score_is_the_gradient_of_the_loglik(self) -> None:
        """The score equals central differences of the log-likelihood (1e-6)."""
        worst = 0.0
        for y, stages, var in self.cases():
            if min(var) == 0.0:
                continue
            score, _ = nested_score_information(y, var)
            for k in range(stages):
                h = 1e-4 * var[k]
                up = list(var)
                dn = list(var)
                up[k] += h
                dn[k] -= h
                num = (
                    nested_restricted_loglik(y, up) - nested_restricted_loglik(y, dn)
                ) / (2.0 * h)
                err = abs(num - score[k]) / (1.0 + abs(score[k]))
                worst = max(worst, err)
                self.assertLess(err, 1e-6, (stages, var, k))
        REPORT["gradient_worst"] = worst

    def test_information_is_the_covariance_of_the_score(self) -> None:
        """Over seeded data the score has mean 0 and covariance equal to the info."""
        var = (2.0, 1.5, 1.0)
        shape = [[2, 2], [1, 3], [2, 1], [3, 2]]
        rng = random.Random(2026)
        draws = 1500
        scores = []
        info = None
        for _ in range(draws):
            y = draw_three(shape, var, rng)
            s, info = nested_score_information(y, var)
            scores.append(s)
        assert info is not None
        rows = []
        for k in range(3):
            mean_k = math.fsum(s[k] for s in scores) / draws
            sd_k = math.sqrt(
                math.fsum((s[k] - mean_k) ** 2 for s in scores) / (draws - 1)
            )
            self.assertLess(abs(mean_k) / (sd_k / math.sqrt(draws)), 4.0)
            for m in range(k, 3):
                prod = [s[k] * s[m] for s in scores]
                mean = math.fsum(prod) / draws
                se = math.sqrt(
                    math.fsum((x - mean) ** 2 for x in prod) / (draws - 1) / draws
                )
                z = (mean - info[k][m]) / se
                rows.append((k, m, info[k][m], mean, se, z))
                self.assertLess(abs(z), 4.0, (k, m))
        REPORT["score_covariance"] = rows


def balanced_three(o: int, b: int, r: int, seed: int) -> list[list[list[float]]]:
    """Draw a balanced three-stage data set with clearly interior components.

    Args:
        o: Groups.
        b: Cells per group.
        r: Readings per cell.
        seed: Seed.

    Returns:
        ``y[i][j][k]``.

    References:
        [EQ-MEAS-MSA-040]. No mathematical equation is evaluated.

    """
    return draw_three([[r] * b for _ in range(o)], (4.0, 2.0, 0.5), random.Random(seed))


class BalancedAnovaTest(unittest.TestCase):
    """Interior REML equals the ANOVA estimates and their exact variances."""

    def test_three_stage_balanced_equals_anova_and_exact_variances(self) -> None:
        """REML equals the ANOVA components at 1e-8; log se equal exact ones."""
        o, b, r = 6, 4, 3
        y = balanced_three(o, b, r, 7)
        anova = nested_gauge_study(y)
        want = [
            anova.components["operator"],
            anova.components["part"],
            anova.components["repeatability"],
        ]
        self.assertTrue(all(w > 0 for w in want))
        fit = fit_nested_reml(y)
        self.assertTrue(fit.converged)
        self.assertEqual(fit.boundary, ())
        for got, ref in zip(fit.estimates, want, strict=True):
            self.assertLess(abs(got - ref) / ref, 1e-8)
        e_e = want[2]
        e_p = e_e + r * want[1]
        e_o = e_p + b * r * want[0]
        nu_e, nu_p, nu_o = o * b * (r - 1), o * (b - 1), o - 1
        var = [
            2.0 / (b * r) ** 2 * (e_o**2 / nu_o + e_p**2 / nu_p),
            2.0 / r**2 * (e_p**2 / nu_p + e_e**2 / nu_e),
            2.0 * e_e**2 / nu_e,
        ]
        rel = []
        for k in range(3):
            exact = math.sqrt(var[k]) / want[k]
            rel.append(abs(fit.log_se[k] - exact) / exact)
            self.assertLess(rel[-1], 1e-8)
        REPORT["balanced3_rel_estimates"] = [
            abs(g - w) / w for g, w in zip(fit.estimates, want, strict=True)
        ]
        REPORT["balanced3_rel_se"] = rel

    def test_two_stage_balanced_equals_one_way_anova(self) -> None:
        """REML equals the one-way ANOVA estimates at 1e-8; log se exact."""
        g, n = 7, 4
        rng = random.Random(5)
        y = draw_two([n] * g, (3.0, 1.0), rng)
        means = [math.fsum(row) / n for row in y]
        grand = math.fsum(means) / g
        ms_a = n * math.fsum((m - grand) ** 2 for m in means) / (g - 1)
        ms_e = math.fsum((v - means[i]) ** 2 for i, r in enumerate(y) for v in r) / (
            g * (n - 1)
        )
        want = [(ms_a - ms_e) / n, ms_e]
        self.assertGreater(want[0], 0.0)
        fit = fit_nested_reml(y)
        self.assertTrue(fit.converged)
        for got, ref in zip(fit.estimates, want, strict=True):
            self.assertLess(abs(got - ref) / ref, 1e-8)
        e_a = ms_e + n * want[0]
        var_a = 2.0 / n**2 * (e_a**2 / (g - 1) + ms_e**2 / (g * (n - 1)))
        exact = math.sqrt(var_a) / want[0]
        self.assertLess(abs(fit.log_se[0] - exact) / exact, 1e-8)
        exact_e = math.sqrt(2.0 / (g * (n - 1)))
        self.assertLess(abs(fit.log_se[1] - exact_e) / exact_e, 1e-8)
        REPORT["balanced2_se"] = (fit.log_se[0], exact, fit.log_se[1], exact_e)


class MaximumTest(unittest.TestCase):
    """The fit is the maximum of the restricted likelihood."""

    def test_three_stage_grid_never_beats_the_fit(self) -> None:
        """No point of a 7 x 7 x 7 log grid beats the fit; the centre is best."""
        y = draw_three(THREE, (2.0, 1.5, 1.0), random.Random(40))
        fit = fit_nested_reml(y)
        self.assertTrue(fit.converged)
        self.assertEqual(fit.boundary, ())
        best = nested_restricted_loglik(y, fit.estimates)
        offsets = [-0.45, -0.3, -0.15, 0.0, 0.15, 0.3, 0.45]
        top = (-math.inf, None)
        for d in product(offsets, repeat=3):
            var = [v * math.exp(x) for v, x in zip(fit.estimates, d, strict=True)]
            value = nested_restricted_loglik(y, var)
            self.assertLessEqual(value, best + 1e-12)
            top = max(top, (value, d), key=lambda t: t[0])
        self.assertEqual(top[1], (0.0, 0.0, 0.0))
        score, _ = nested_score_information(y, fit.estimates)
        scaled = [s * v for s, v in zip(score, fit.estimates, strict=True)]
        self.assertLess(max(abs(x) for x in scaled), 1e-7)
        REPORT["grid3"] = (best, scaled)

    def test_three_stage_boundary_is_a_grid_maximum(self) -> None:
        """A zero group variance is the maximum over a grid and the score is < 0."""
        y = draw_three(THREE, (2.0, 1.5, 1.0), random.Random(41))
        fit = fit_nested_reml(y)
        self.assertEqual(fit.boundary, ("group",))
        self.assertEqual(fit.estimates[0], 0.0)
        best = nested_restricted_loglik(y, fit.estimates)
        offsets = [-0.4, -0.2, 0.0, 0.2, 0.4]
        top = (-math.inf, None)
        for d in product(offsets, offsets):
            var = [
                0.0,
                fit.estimates[1] * math.exp(d[0]),
                fit.estimates[2] * math.exp(d[1]),
            ]
            value = nested_restricted_loglik(y, var)
            top = max(top, (value, d), key=lambda t: t[0])
        self.assertEqual(top[1], (0.0, 0.0))
        self.assertAlmostEqual(top[0], best, delta=1e-12)
        for g in (1e-3, 1e-2, 0.1, 1.0, 3.0):
            var = [g, fit.estimates[1], fit.estimates[2]]
            self.assertLess(nested_restricted_loglik(y, var), best + 1e-12)
        score, _ = nested_score_information(y, [1e-12, *fit.estimates[1:]])
        REPORT["boundary3_score_group"] = score[0]
        self.assertLess(score[0], 0.0)

    def test_two_stage_wide_grid(self) -> None:
        """A 2-D grid over three orders of magnitude peaks next to the fit."""
        y = draw_two(TWO, (2.0, 1.0), random.Random(41))
        fit = fit_nested_reml(y)
        step = 0.05
        points = [(i * step, j * step) for i in range(-60, 61) for j in range(-60, 61)]
        best = max(
            points,
            key=lambda p: nested_restricted_loglik(
                y,
                [fit.estimates[0] * math.exp(p[0]), fit.estimates[1] * math.exp(p[1])],
            ),
        )
        self.assertEqual(best, (0.0, 0.0))

    def test_boundary_estimate_has_a_closed_form(self) -> None:
        """Equal group means give a zero group variance and the pooled variance."""
        y = [
            [10.1, 9.9, 10.0],
            [10.0, 10.2, 9.8],
            [9.9, 10.1],
            [10.15, 9.85, 10.0, 10.0],
        ]
        # every group mean is 10.0, so the between-group mean square is 0
        fit = fit_nested_reml(y)
        self.assertEqual(fit.boundary, ("group",))
        flat_y = [v for g in y for v in g]
        mean = math.fsum(flat_y) / len(flat_y)
        pooled = math.fsum((v - mean) ** 2 for v in flat_y) / (len(flat_y) - 1)
        self.assertEqual(fit.estimates[0], 0.0)
        self.assertLess(abs(fit.estimates[1] - pooled) / pooled, 1e-7)
        self.assertTrue(math.isnan(fit.lower[0]))
        self.assertFalse(math.isnan(fit.lower[1]))
        self.assertTrue(any("boundary" in note for note in fit.notes))
        # the score of the group variance at zero is not positive: KKT holds
        score, _ = nested_score_information(y, [1e-12, fit.estimates[1]])
        self.assertLess(score[0], 1e-8)

    def test_input_validation(self) -> None:
        """Too small, mixed, non-finite and invalid arguments are refused."""
        with self.assertRaises(ValueError):
            fit_nested_reml([[1.0, 2.0]])
        with self.assertRaises(ValueError):
            fit_nested_reml([[1.0], [2.0]])
        with self.assertRaises(ValueError):
            fit_nested_reml([[1.0, 2.0], [[3.0], [4.0]]])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            fit_nested_reml([[1.0, math.nan], [2.0, 3.0]])
        with self.assertRaises(ValueError):
            fit_nested_reml([[1.0, 2.0], [3.0, 4.0]], level=1.0)
        with self.assertRaises(ValueError):
            fit_nested_reml([[[1.0], [2.0]], [[3.0], [4.0]]])
        with self.assertRaises(ValueError):
            fit_nested_reml([[5.0, 5.0], [5.0, 5.0]])
        with self.assertRaises(ValueError):
            nested_restricted_loglik([[1.0, 2.0], [3.0, 4.0]], [1.0])
        with self.assertRaises(ValueError):
            nested_restricted_loglik([[1.0, 2.0], [3.0, 4.0]], [1.0, 0.0])
        with self.assertRaises(ValueError):
            nested_reml_study([2, 2], [1.0, 1.0], replications=1)


class SimulationStudyTest(unittest.TestCase):
    """Seeded bias and coverage of the REML fit and its Wald intervals."""

    def test_two_stage_unbalanced_bias_and_coverage(self) -> None:
        """Bias is small and the Wald coverage is near the nominal 0.95."""
        shape = [3, 1, 2, 4, 2, 3, 2, 5, 1, 3, 2, 4]
        study = nested_reml_study(
            shape, [2.0, 1.0], replications=200, level=0.95, seed=20261203
        )
        REPORT["study2"] = study
        for k in range(2):
            self.assertLess(abs(study.bias[k]) / study.bias_se[k], 4.0, k)
            self.assertGreater(study.coverage[k], 0.85, k)
            self.assertLess(study.coverage[k], 0.995, k)
        self.assertGreater(study.total_coverage, 0.85)

    def test_three_stage_unbalanced_bias_and_coverage(self) -> None:
        """Bias is small and the Wald coverage is reported near 0.95."""
        shape = [
            [2, 3],
            [1, 2, 2],
            [3, 1],
            [2, 2],
            [3, 2, 3],
            [2, 2, 2],
            [3, 2],
            [1, 2],
        ]
        study = nested_reml_study(
            shape, [2.5, 1.5, 1.0], replications=120, level=0.95, seed=20261203
        )
        REPORT["study3"] = study
        for k in range(3):
            self.assertLess(abs(study.bias[k]) / study.bias_se[k], 4.0, k)
            self.assertGreater(study.coverage[k], 0.80, k)
        self.assertGreater(study.total_coverage, 0.85)


if __name__ == "__main__":
    unittest.main()
