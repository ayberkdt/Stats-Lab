"""Tests for R-C gain-estimator studies and R-E structured covariance (ADR-0190).

Research directions R-C and R-E of the measurement roadmap, experimental and
with no novelty claim. Expected numbers come from the fixtures
FX-12-EIG-SCALAR and FX-12-EIG-SHARED-OFFSET of
``docs/research/measurement-roadmap/data/fixtures.json`` (stored values within
half a unit of their last digit) or from formulas recomputed here without the
code under test: the closed-form gain ``0.5 ln(1 + v / r_eff)``, the identity
``mse = bias^2 + variance (R - 1) / R``, a dense Cholesky factorization of the
same matrix, the closed forms of an AR(1) Toeplitz matrix (determinant and
tridiagonal inverse) and the variance of the mean of an AR(1) series. Monte
Carlo is used only as an independent check within a few standard errors with
a fixed seed. Measured slopes and probabilities are checked as measurements at
the stated budgets, never as rate theorems.

References:
    [EQ-MEAS-DES-024], [EQ-MEAS-DES-025], [EQ-MEAS-DES-026],
    [EQ-MEAS-COV-001], [EQ-MEAS-COV-002], [EQ-MEAS-COV-003],
    [EQ-MEAS-COV-004].

"""

from __future__ import annotations

import math
import unittest

from uncertis.measurement import (
    BlockDiagonalMatrix,
    SymmetricToeplitz,
    covariance_trace_estimate,
    diagonal_plus_low_rank,
    exact_trace,
    goal_variance,
)
from uncertis.measurement.design import (
    MeasurementAwareDesignProblem,
    design_ranking_probability,
    eig_budget_study,
    log_log_slope,
)
from uncertis.numerics.linalg import cholesky, cholesky_solve, inverse_spd, log_det_spd


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertions against a stored decimal and a relative tolerance."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )

    def assertRel(self, actual: float, expected: float, rel: float = 1e-12) -> None:
        """Assert a relative agreement.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - expected),
            rel * max(1.0, abs(expected)),
            msg=f"{actual} vs {expected}",
        )

    def assertVectorsClose(
        self, left: tuple[float, ...], right: tuple[float, ...], rel: float = 1e-10
    ) -> None:
        """Assert two vectors agree entrywise relative to the largest entry.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertEqual(len(left), len(right))
        scale = max(1.0, max(abs(v) for v in right))
        for a, b in zip(left, right, strict=True):
            self.assertLessEqual(abs(a - b), rel * scale, msg=f"{a} vs {b}")


def constant_problem() -> MeasurementAwareDesignProblem:
    """Return one candidate with the constant basis (``y = theta + ...``).

    References:
        [EQ-MEAS-DES-024]. No mathematical equation is evaluated.

    """
    return MeasurementAwareDesignProblem(((0.0,),), lambda x: (1.0,))


def offset_gain(n: int) -> float:
    """Return ``0.5 ln(1 + 4 / (1 / n + 0.5))`` of FX-12-EIG-SHARED-OFFSET.

    References:
        [EQ-MEAS-DES-018]. Evaluates the effective-variance form of the gain.

    """
    return 0.5 * math.log(1.0 + 4.0 / (1.0 / n + 0.5))


# ------------------------------------------------------------------ R-C


class EstimatorBudgetTests(StoredValueMixin):
    """Bias, variance and cost-normalized error of the gain estimators."""

    def test_fx_12_eig_scalar_exact_and_laplace(self) -> None:
        """FX-12-EIG-SCALAR: the Laplace value of a linear model is the closed form."""
        study = eig_budget_study(
            constant_problem(),
            [(0.0,)],
            ((4.0,),),
            [(20, 0), (40, 0)],
            method="laplace",
            replications=3,
            seed=1,
        )
        self.assertStored(study.exact, "0.8047189562")
        self.assertRel(study.exact, 0.5 * math.log(1.0 + 4.0 / 1.0))
        for row in study.rows:
            self.assertEqual(row.inner, 0)
            self.assertLess(abs(row.bias), 1e-8)
            self.assertLess(row.mse, 1e-16)
        # The cost is the model evaluations of one run, here 2 p per draw.
        evals = [row.model_evaluations for row in study.rows]
        self.assertEqual(evals[1], 2 * evals[0])

    def test_fx_12_eig_shared_offset_budget_rows(self) -> None:
        """FX-12-EIG-SHARED-OFFSET n = 5: bias, variance and cost per budget."""
        study = eig_budget_study(
            constant_problem(),
            [(0.0,)] * 5,
            ((4.0,),),
            [(40, 1), (40, 4), (40, 16), (160, 4)],
            offset_variance=0.5,
            replications=16,
            seed=7,
        )
        self.assertStored(study.exact, "0.9521187263")
        self.assertRel(study.exact, offset_gain(5))
        self.assertEqual(study.method, "nested")
        rows = study.rows
        self.assertEqual(
            [(r.outer, r.inner) for r in rows], [(40, 1), (40, 4), (40, 16), (160, 4)]
        )
        for row in rows:
            # Identity between the squared error about the closed form, the
            # bias of the mean and the sample variance.
            r = row.replications
            self.assertRel(row.mse, row.bias**2 + row.variance * (r - 1) / r, rel=1e-10)
            self.assertRel(row.cost_normalized_mse, row.mse * row.model_evaluations)
            self.assertRel(row.bias_mcse, math.sqrt(row.variance / r))
        # Evaluations of one run: outer * (1 + inner) * runs.
        self.assertEqual([r.model_evaluations for r in rows], [400, 1000, 3400, 4000])
        # The nested bias is upward, and it falls as the inner sample grows.
        for row in rows[:3]:
            self.assertGreater(row.bias, 2.0 * row.bias_mcse)
        biases = [r.bias for r in rows[:3]]
        self.assertTrue(biases[0] > biases[1] > biases[2])
        # Measured, not a theorem: the log-log slope of the bias in the
        # inner size, over these three budgets only.
        fit = log_log_slope([1.0, 4.0, 16.0], biases)
        self.assertLess(fit.slope, -0.5)
        self.assertGreater(fit.slope, -2.5)
        # Quadrupling the outer sample at fixed inner size cuts the variance.
        self.assertLess(rows[3].variance, rows[1].variance)

    def test_laplace_beats_nested_in_cost_normalized_error(self) -> None:
        """FX-12-EIG-SHARED-OFFSET n = 5: the second comparator at equal inputs."""
        kwargs = {"offset_variance": 0.5, "replications": 4, "seed": 3}
        nested = eig_budget_study(
            constant_problem(), [(0.0,)] * 5, ((4.0,),), [(40, 4)], **kwargs
        )
        laplace = eig_budget_study(
            constant_problem(),
            [(0.0,)] * 5,
            ((4.0,),),
            [(40, 4)],
            method="laplace",
            **kwargs,
        )
        self.assertRel(nested.exact, laplace.exact)
        self.assertLess(
            laplace.rows[0].cost_normalized_mse, nested.rows[0].cost_normalized_mse
        )

    def test_budget_study_is_reproducible(self) -> None:
        """The same seed gives identical rows; another seed does not."""
        args = (constant_problem(), [(0.0,)] * 2, ((4.0,),), [(20, 2)])
        a = eig_budget_study(*args, offset_variance=0.5, replications=3, seed=5)
        b = eig_budget_study(*args, offset_variance=0.5, replications=3, seed=5)
        c = eig_budget_study(*args, offset_variance=0.5, replications=3, seed=6)
        self.assertEqual(a, b)
        self.assertNotEqual(a.rows[0].mean, c.rows[0].mean)

    def test_budget_study_validation(self) -> None:
        """Methods, budgets and replications are checked."""
        args = (constant_problem(), [(0.0,)], ((4.0,),))
        with self.assertRaises(ValueError):
            eig_budget_study(*args, [(10, 2)], method="bound")
        with self.assertRaises(ValueError):
            eig_budget_study(*args, [])
        with self.assertRaises(ValueError):
            eig_budget_study(*args, [(1, 2)])
        with self.assertRaises(ValueError):
            eig_budget_study(*args, [(10, 0)])
        with self.assertRaises(ValueError):
            eig_budget_study(*args, [(10, 2)], replications=1)


class LogLogSlopeTests(StoredValueMixin):
    """Least-squares slope of a measured quantity against a budget."""

    def test_power_law_is_recovered(self) -> None:
        """An exact power law ``y = 3 x^-1.5`` gives slope -1.5 and zero error."""
        x = [1.0, 2.0, 4.0, 8.0, 16.0]
        y = [3.0 * v**-1.5 for v in x]
        fit = log_log_slope(x, y)
        self.assertRel(fit.slope, -1.5, rel=1e-12)
        self.assertRel(math.exp(fit.intercept), 3.0, rel=1e-12)
        self.assertLess(fit.standard_error, 1e-12)
        self.assertEqual(fit.points, 5)

    def test_two_points_have_no_standard_error(self) -> None:
        """Two points fit exactly and report ``nan`` for the standard error."""
        fit = log_log_slope([1.0, 10.0], [1.0, 100.0])
        self.assertRel(fit.slope, 2.0)
        self.assertTrue(math.isnan(fit.standard_error))

    def test_standard_error_of_a_noisy_fit(self) -> None:
        """The standard error is the textbook ``sqrt(rss / (n - 2) / sxx)``."""
        x = [1.0, 2.0, 4.0, 8.0]
        y = [1.0, 0.6, 0.35, 0.1]
        fit = log_log_slope(x, y)
        lx = [math.log(v) for v in x]
        ly = [math.log(v) for v in y]
        mx, my = sum(lx) / 4, sum(ly) / 4
        sxx = sum((a - mx) ** 2 for a in lx)
        slope = sum((a - mx) * (b - my) for a, b in zip(lx, ly, strict=True)) / sxx
        rss = sum((b - my - slope * (a - mx)) ** 2 for a, b in zip(lx, ly, strict=True))
        self.assertRel(fit.slope, slope)
        self.assertRel(fit.standard_error, math.sqrt(rss / 2.0 / sxx))

    def test_validation(self) -> None:
        """Lengths, positivity and a constant ``x`` are refused."""
        with self.assertRaises(ValueError):
            log_log_slope([1.0], [1.0])
        with self.assertRaises(ValueError):
            log_log_slope([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            log_log_slope([1.0, 2.0], [1.0, 0.0])
        with self.assertRaises(ValueError):
            log_log_slope([-1.0, 2.0], [1.0, 1.0])
        with self.assertRaises(ValueError):
            log_log_slope([2.0, 2.0], [1.0, 3.0])


class RankingTests(StoredValueMixin):
    """Probability that an estimator ranks two designs correctly."""

    def test_fx_12_eig_shared_offset_ranking_nested(self) -> None:
        """FX-12-EIG-SHARED-OFFSET n = 1 against n = 5: nested ranking."""
        kwargs = {"outer": 40, "inner": 6, "offset_variance": 0.5, "seed": 11}
        free = design_ranking_probability(
            constant_problem(),
            [(0.0,)],
            [(0.0,)] * 5,
            ((4.0,),),
            replications=60,
            **kwargs,
        )
        coupled = design_ranking_probability(
            constant_problem(),
            [(0.0,)],
            [(0.0,)] * 5,
            ((4.0,),),
            replications=60,
            coupled=True,
            **kwargs,
        )
        self.assertStored(free.exact_a, "0.6496414921")
        self.assertStored(free.exact_b, "0.9521187263")
        self.assertEqual(free.better, "b")
        for study in (free, coupled):
            p = study.probability
            self.assertRel(study.mcse, math.sqrt(p * (1.0 - p) / 60.0))
            self.assertGreater(p, 0.8)
            self.assertLess(study.mean_difference, 0.0)
            self.assertEqual(study.model_evaluations, 40 * 7 * 1 + 40 * 7 * 5)
        # Common random numbers shrink the spread of the estimated difference.
        self.assertTrue(coupled.coupled)
        self.assertFalse(free.coupled)
        self.assertLess(coupled.sd_difference, free.sd_difference)

    def test_laplace_ranks_a_linear_model_without_error(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: the Laplace value orders the designs always."""
        study = design_ranking_probability(
            constant_problem(),
            [(0.0,)] * 5,
            [(0.0,)],
            ((4.0,),),
            method="laplace",
            outer=20,
            offset_variance=0.5,
            replications=10,
            seed=2,
        )
        self.assertEqual(study.better, "a")
        self.assertEqual(study.probability, 1.0)
        self.assertEqual(study.mcse, 0.0)
        self.assertEqual(study.inner, 0)
        self.assertLess(study.sd_difference, 1e-8)
        self.assertRel(study.mean_difference, offset_gain(5) - offset_gain(1), rel=1e-8)

    def test_equal_designs_have_no_correct_order(self) -> None:
        """Two designs with the same closed-form gain are refused."""
        with self.assertRaises(ValueError):
            design_ranking_probability(
                constant_problem(),
                [(0.0,)] * 2,
                [(0.0,)] * 2,
                ((4.0,),),
                outer=10,
                inner=2,
                replications=3,
            )

    def test_validation(self) -> None:
        """Method and replications are checked."""
        args = (constant_problem(), [(0.0,)], [(0.0,)] * 2, ((4.0,),))
        with self.assertRaises(ValueError):
            design_ranking_probability(*args, method="bound")
        with self.assertRaises(ValueError):
            design_ranking_probability(*args, replications=1)


# ------------------------------------------------------------------ R-E


def dense_solve(
    matrix: tuple[tuple[float, ...], ...], b: tuple[float, ...]
) -> tuple[float, ...]:
    """Return ``matrix^-1 b`` by the dense Cholesky factorization.

    References:
        [EQ-MEAS-COV-001]. Evaluates the reference solve of a dense matrix.

    """
    return cholesky_solve(cholesky(matrix), b)


def low_rank_case() -> tuple[
    tuple[float, ...], tuple[tuple[float, ...], ...], tuple[float, ...]
]:
    """Return a diagonal, a 7 x 2 factor and weights.

    References:
        [EQ-MEAS-COV-001]. No mathematical equation is evaluated.

    """
    diagonal = (0.5, 1.0, 0.8, 1.3, 0.6, 0.9, 1.1)
    factor = (
        (1.0, 0.2),
        (0.8, -0.1),
        (0.5, 0.4),
        (0.1, 0.9),
        (-0.3, 0.7),
        (-0.6, 0.3),
        (0.2, -0.5),
    )
    return diagonal, factor, (2.0, 0.5)


def dense_low_rank(
    diagonal: tuple[float, ...],
    factor: tuple[tuple[float, ...], ...],
    weights: tuple[float, ...],
) -> tuple[tuple[float, ...], ...]:
    """Return ``D + F W F'`` written out entry by entry.

    References:
        [EQ-MEAS-COV-001]. Evaluates the defining sum.

    """
    n = len(diagonal)
    return tuple(
        tuple(
            (diagonal[i] if i == j else 0.0)
            + sum(weights[k] * factor[i][k] * factor[j][k] for k in range(len(weights)))
            for j in range(n)
        )
        for i in range(n)
    )


def ar1_column(n: int, sigma2: float, rho: float) -> tuple[float, ...]:
    """Return the AR(1) autocovariance ``sigma2 rho^k / (1 - rho^2)`` lags 0..n-1.

    References:
        [EQ-MEAS-COV-003]. Evaluates the autocovariance of an AR(1) series.

    """
    return tuple(sigma2 * rho**k / (1.0 - rho * rho) for k in range(n))


class DiagonalPlusLowRankTests(StoredValueMixin):
    """Woodbury solve and determinant lemma against a dense Cholesky."""

    def test_against_dense_cholesky(self) -> None:
        """EQ-MEAS-COV-001: solve, log-determinant and product at 1e-10."""
        d, f, w = low_rank_case()
        cov = diagonal_plus_low_rank(d, f, w)
        dense = dense_low_rank(d, f, w)
        b = (1.0, -2.0, 0.5, 3.0, -1.0, 0.25, 2.0)
        self.assertVectorsClose(tuple(cov.solve(b)), dense_solve(dense, b))
        self.assertLess(abs(cov.log_det() - log_det_spd(dense)), 1e-10)
        self.assertVectorsClose(
            tuple(cov.apply(b)),
            tuple(sum(dense[i][j] * b[j] for j in range(7)) for i in range(7)),
        )
        self.assertVectorsClose(
            tuple(cov.diagonal()), tuple(dense[i][i] for i in range(7))
        )
        self.assertEqual(cov.dimension, 7)

    def test_goal_variance_through_the_structure(self) -> None:
        """EQ-MEAS-COV-004: ``g' Sigma g`` equals the dense quadratic form."""
        d, f, w = low_rank_case()
        cov = diagonal_plus_low_rank(d, f, w)
        dense = dense_low_rank(d, f, w)
        g = (0.1, 0.2, 0.3, 0.2, 0.1, 0.05, 0.05)
        expected = sum(g[i] * dense[i][j] * g[j] for i in range(7) for j in range(7))
        self.assertRel(goal_variance(cov, g), expected, rel=1e-10)
        # Independent readings plus one shared source: a mean of ones/n has
        # variance sum(d)/n^2 + w (sum f / n)^2 for a single column.
        single = diagonal_plus_low_rank(
            (1.0, 2.0, 3.0), ((1.0,), (1.0,), (1.0,)), (4.0,)
        )
        self.assertRel(goal_variance(single, (1 / 3,) * 3), 6.0 / 9.0 + 4.0)

    def test_goal_length_is_checked(self) -> None:
        """A goal of the wrong length is refused."""
        d, f, w = low_rank_case()
        with self.assertRaises(ValueError):
            goal_variance(diagonal_plus_low_rank(d, f, w), (1.0, 2.0))


class BlockDiagonalTests(StoredValueMixin):
    """Blockwise Cholesky against the dense matrix."""

    BLOCKS = (
        ((2.0, 0.5), (0.5, 1.0)),
        ((1.5, 0.3, 0.1), (0.3, 1.2, -0.2), (0.1, -0.2, 0.9)),
        ((0.7,),),
    )

    def test_against_dense_cholesky(self) -> None:
        """EQ-MEAS-COV-002: solve, log-determinant, product and dense form."""
        cov = BlockDiagonalMatrix(self.BLOCKS)
        dense = cov.to_dense()
        self.assertEqual(cov.dimension, 6)
        for i in range(6):
            for j in range(6):
                inside = (i < 2 and j < 2) or (2 <= i < 5 and 2 <= j < 5) or i == j == 5
                if not inside:
                    self.assertEqual(dense[i][j], 0.0)
        self.assertEqual(dense[0][1], 0.5)
        self.assertEqual(dense[3][4], -0.2)
        b = (1.0, -2.0, 0.5, 3.0, -1.0, 0.25)
        self.assertVectorsClose(tuple(cov.solve(b)), dense_solve(dense, b))
        self.assertLess(abs(cov.log_det() - log_det_spd(dense)), 1e-10)
        self.assertVectorsClose(
            tuple(cov.apply(b)),
            tuple(sum(dense[i][j] * b[j] for j in range(6)) for i in range(6)),
        )
        self.assertEqual(cov.diagonal(), (2.0, 1.0, 1.5, 1.2, 0.9, 0.7))
        # The determinant factors over the blocks.
        parts = sum(log_det_spd(block) for block in self.BLOCKS)
        self.assertLess(abs(cov.log_det() - parts), 1e-10)

    def test_goal_variance_is_the_sum_over_blocks(self) -> None:
        """EQ-MEAS-COV-004: independent groups add their variances."""
        cov = BlockDiagonalMatrix(self.BLOCKS)
        g = (1.0, 2.0, -1.0, 0.5, 2.0, 3.0)
        expected = (
            1.0 * (2.0 * 1.0 + 0.5 * 2.0)
            + 2.0 * (0.5 * 1.0 + 1.0 * 2.0)
            + (-1.0) * (1.5 * -1.0 + 0.3 * 0.5 + 0.1 * 2.0)
            + 0.5 * (0.3 * -1.0 + 1.2 * 0.5 - 0.2 * 2.0)
            + 2.0 * (0.1 * -1.0 - 0.2 * 0.5 + 0.9 * 2.0)
            + 3.0 * (0.7 * 3.0)
        )
        self.assertRel(goal_variance(cov, g), expected, rel=1e-12)

    def test_invalid_blocks(self) -> None:
        """Empty, non-square, asymmetric and indefinite blocks are refused."""
        with self.assertRaises(ValueError):
            BlockDiagonalMatrix([])
        with self.assertRaises(ValueError):
            BlockDiagonalMatrix([((1.0, 0.0),)])
        with self.assertRaises(ValueError):
            BlockDiagonalMatrix([((1.0, 0.5), (0.0, 1.0))])
        with self.assertRaises(ValueError):
            BlockDiagonalMatrix([((1.0, 2.0), (2.0, 1.0))])


class ToeplitzTests(StoredValueMixin):
    """Levinson solve and log-determinant against dense and closed forms."""

    def test_general_sequence_against_dense_cholesky(self) -> None:
        """EQ-MEAS-COV-003: a damped cosine at 1e-10 against dense Cholesky."""
        column = tuple(
            2.0 * 0.7**k * math.cos(0.9 * k) + (0.5 if k == 0 else 0.0)
            for k in range(9)
        )
        cov = SymmetricToeplitz(column)
        dense = cov.to_dense()
        for i in range(9):
            for j in range(9):
                self.assertEqual(dense[i][j], column[abs(i - j)])
        b = tuple(math.sin(1.0 + k) for k in range(9))
        self.assertVectorsClose(cov.solve(b), dense_solve(dense, b))
        self.assertLess(abs(cov.log_det() - log_det_spd(dense)), 1e-10)
        self.assertVectorsClose(
            cov.apply(b),
            tuple(sum(dense[i][j] * b[j] for j in range(9)) for i in range(9)),
        )
        self.assertEqual(cov.diagonal(), (column[0],) * 9)

    def test_ar1_closed_forms(self) -> None:
        """EQ-MEAS-COV-003: AR(1) determinant and the tridiagonal inverse."""
        n, sigma2, rho = 8, 1.7, 0.6
        cov = SymmetricToeplitz(ar1_column(n, sigma2, rho))
        # det T = (sigma2 / (1 - rho^2))^n (1 - rho^2)^(n - 1).
        gamma0 = sigma2 / (1.0 - rho * rho)
        expected = n * math.log(gamma0) + (n - 1) * math.log(1.0 - rho * rho)
        self.assertLess(abs(cov.log_det() - expected), 1e-12)
        # The inverse is tridiagonal: (1 / sigma2) times 1 + rho^2 inside,
        # 1 at the two corners and -rho off the diagonal.
        for k in range(n):
            e = tuple(1.0 if j == k else 0.0 for j in range(n))
            column = cov.solve(e)
            for i in range(n):
                if i == k:
                    value = 1.0 if k in (0, n - 1) else 1.0 + rho * rho
                elif abs(i - k) == 1:
                    value = -rho
                else:
                    value = 0.0
                self.assertLess(abs(column[i] - value / sigma2), 1e-12)

    def test_goal_variance_of_a_mean(self) -> None:
        """EQ-MEAS-COV-004: variance of the mean of AR(1) values."""
        n, sigma2, rho = 12, 0.8, 0.7
        cov = SymmetricToeplitz(ar1_column(n, sigma2, rho))
        gamma0 = sigma2 / (1.0 - rho * rho)
        expected = (
            gamma0 / n**2 * (n + 2.0 * sum((n - k) * rho**k for k in range(1, n)))
        )
        self.assertRel(goal_variance(cov, (1.0 / n,) * n), expected, rel=1e-12)

    def test_one_by_one(self) -> None:
        """A single value is its own variance."""
        cov = SymmetricToeplitz((2.5,))
        self.assertRel(cov.log_det(), math.log(2.5))
        self.assertEqual(cov.solve((5.0,)), (2.0,))
        self.assertEqual(cov.apply((2.0,)), (5.0,))

    def test_indefinite_and_invalid_sequences(self) -> None:
        """A non-positive-definite Toeplitz matrix is refused, not repaired."""
        with self.assertRaises(ValueError):
            SymmetricToeplitz([1.0, 2.0, 0.0]).solve((1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            SymmetricToeplitz([1.0, 1.0]).log_det()
        with self.assertRaises(ValueError):
            SymmetricToeplitz([])
        with self.assertRaises(ValueError):
            SymmetricToeplitz([0.0, 0.0])
        with self.assertRaises(ValueError):
            SymmetricToeplitz([1.0, math.nan])


class TraceEstimateTests(StoredValueMixin):
    """Hutchinson traces within their sample standard errors."""

    def test_exact_traces_against_dense(self) -> None:
        """EQ-MEAS-COV-004: exact covariance and precision traces."""
        d, f, w = low_rank_case()
        cov = diagonal_plus_low_rank(d, f, w)
        dense = dense_low_rank(d, f, w)
        self.assertRel(exact_trace(cov), sum(dense[i][i] for i in range(7)))
        inverse = inverse_spd(dense)
        self.assertRel(
            exact_trace(cov, kind="precision"),
            sum(inverse[i][i] for i in range(7)),
            rel=1e-10,
        )
        with self.assertRaises(ValueError):
            exact_trace(cov, kind="inverse")

    def test_diagonal_matrix_is_traced_exactly(self) -> None:
        """A diagonal covariance has zero probe variance (rank-zero factor)."""
        cov = diagonal_plus_low_rank((1.0, 2.0, 3.0, 4.0), ((), (), (), ()))
        estimate = covariance_trace_estimate(cov, probes=10, seed=1)
        self.assertRel(estimate.estimate, 10.0)
        self.assertLess(estimate.standard_error, 1e-12)

    def test_trace_of_a_low_rank_covariance_within_mcse(self) -> None:
        """EQ-MEAS-COV-004: ``tr(Sigma)`` within four standard errors."""
        n = 40
        diagonal = tuple(0.5 + 0.01 * i for i in range(n))
        factor = tuple((1.0, math.sin(0.3 * i)) for i in range(n))
        cov = diagonal_plus_low_rank(diagonal, factor, (1.5, 0.8))
        exact = exact_trace(cov)
        estimate = covariance_trace_estimate(cov, probes=400, seed=21)
        self.assertEqual(estimate.probes, 400)
        self.assertLess(abs(estimate.estimate - exact), 4.0 * estimate.standard_error)
        # The Rademacher variance is 2 (||S||_F^2 - sum S_ii^2) / s.
        dense = cov.to_dense()
        off = sum(dense[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        theory = math.sqrt(2.0 * off / 400.0)
        self.assertLess(abs(estimate.standard_error - theory) / theory, 0.25)

    def test_precision_trace_of_a_toeplitz_matrix_within_mcse(self) -> None:
        """EQ-MEAS-COV-004: ``tr(Sigma^-1)`` through the Levinson solve."""
        n = 30
        cov = SymmetricToeplitz(ar1_column(n, 1.0, 0.5))
        # The precision of an AR(1) series with innovation variance 1 has the
        # trace (n - 2) (1 + rho^2) + 2 (corners), recomputed here.
        exact = (n - 2) * (1.0 + 0.25) + 2.0
        self.assertRel(exact_trace(cov, kind="precision"), exact, rel=1e-10)
        estimate = covariance_trace_estimate(cov, kind="precision", probes=300, seed=5)
        self.assertLess(abs(estimate.estimate - exact), 4.0 * estimate.standard_error)

    def test_standard_error_coverage_by_seeded_replication(self) -> None:
        """EQ-MEAS-COV-004: about 95 percent of intervals cover the exact trace."""
        n = 12
        factor = tuple((1.0, math.cos(0.5 * i)) for i in range(n))
        cov = diagonal_plus_low_rank((0.6,) * n, factor, (1.0, 0.7))
        exact = exact_trace(cov)
        covered = 0
        reps = 200
        for r in range(reps):
            est = covariance_trace_estimate(cov, probes=40, seed=1000 + r)
            if abs(est.estimate - exact) <= 2.0227 * est.standard_error:
                covered += 1
        # Student t with 39 degrees of freedom, 97.5 percent point 2.0227.
        p = covered / reps
        self.assertLess(abs(p - 0.95), 4.0 * math.sqrt(0.95 * 0.05 / reps) + 0.02)

    def test_invalid_kind(self) -> None:
        """An unknown trace kind is refused."""
        cov = diagonal_plus_low_rank((1.0, 2.0), ((), ()))
        with self.assertRaises(ValueError):
            covariance_trace_estimate(cov, kind="square")


if __name__ == "__main__":
    unittest.main()
