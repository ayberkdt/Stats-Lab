"""Tests for the deflated Hutchinson trace estimator.

References come from independent routes: exact ``fractions.Fraction`` traces of
integer matrices, closed-form variance of the Hutchinson estimator recomputed
from the dense matrix in this file, matrices built here from reflectors with a
prescribed spectrum, and replicated runs over many seeds. [EQ-LINALG-KRY-013],
[EQ-LINALG-KRY-003].

Statistical rules (all seeds fixed, so each test is deterministic; the stated
false-alarm probability is that of a fresh seed set):

* Unbiasedness. The estimator is unbiased for every subspace, so its total
  variance is ``E[2 (||B||_F^2 - sum B_ii^2) / p] <= 2 ||A||_F^2 / p`` (the
  deflation ``B = (I - P) A (I - P)`` is a Frobenius contraction of ``A``).
  The mean over ``R`` seeds must lie within ``5 sqrt(2 ||A||_F^2 / (p R))`` of
  the exact trace: by Chebyshev the false-alarm probability is at most
  ``1/25 = 0.04`` for any distribution, about ``6e-7`` for a normal mean. A
  second rule uses the measured spread, ``|mean - tr| < 4.5 sd / sqrt(R)``:
  false alarm about ``7e-6`` for a normal mean.
* Variance formula. At rank 0 the estimator is the plain Rademacher
  Hutchinson mean of ``p`` probes, variance ``2 (||A||_F^2 - sum A_ii^2) / p``.
  The sample variance over ``R`` seeds must be within ``4 sqrt((kappa-1)/R)``
  (relative) of it, ``kappa`` the sample kurtosis: false alarm about ``6e-5``.
* Variance ratio. The Hutchinson and the deflated estimates at equal budget
  are replicated over ``R = 150`` seeds each; the ratio of sample variances is
  compared with a threshold far below the measured one. Under equal variances
  ``log(ratio)`` has standard deviation about ``sqrt(4 / 149) = 0.16``, so a
  ratio of 10 or of 0.5 is more than ten standard deviations away.
"""

from __future__ import annotations

import math
import statistics
import unittest
from fractions import Fraction

from probstat.foundations import derive_seed
from probstat.foundations.random_streams import RandomStream
from probstat.linalg import (
    DeflatedTraceEstimate,
    DenseOperator,
    hutchinson_trace,
)
from probstat.linalg import deflated_hutchinson_trace as deflated


def reflector_orthogonal(n, count=4):
    """Return an orthogonal ``n x n`` matrix, a product of Householder reflectors."""
    u = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(count):
        v = [((i * (c + 3) + c * 7) % 11) - 5.0 + 0.5 * c for i in range(n)]
        norm2 = sum(x * x for x in v)
        for r in range(n):
            d = sum(u[r][j] * v[j] for j in range(n))
            for j in range(n):
                u[r][j] -= 2.0 * d * v[j] / norm2
    return u


def with_spectrum(eigenvalues):
    """Return the symmetric matrix ``U diag(lambda) U'`` as rows."""
    n = len(eigenvalues)
    u = reflector_orthogonal(n)
    return [
        [
            math.fsum(u[i][k] * eigenvalues[k] * u[j][k] for k in range(n))
            for j in range(n)
        ]
        for i in range(n)
    ]


def trace_of(matrix):
    """Return the trace with compensated summation."""
    return math.fsum(matrix[i][i] for i in range(len(matrix)))


def frobenius_squared(matrix):
    """Return ``||A||_F^2``."""
    return math.fsum(x * x for row in matrix for x in row)


def hutchinson_variance(matrix, probes):
    """Return ``2 (||A||_F^2 - sum A_ii^2) / p`` for a symmetric matrix."""
    diagonal = math.fsum(matrix[i][i] ** 2 for i in range(len(matrix)))
    return 2.0 * (frobenius_squared(matrix) - diagonal) / probes


N = 40
BUDGET = 30
REPLICATES = 150
POLY = with_spectrum([1.0 / (i + 1) ** 2 for i in range(N)])
GEOMETRIC = with_spectrum([0.7**i for i in range(N)])
FLAT = with_spectrum([1.0 + i / (N - 1) for i in range(N)])


class DeflatedTraceExactnessTests(unittest.TestCase):
    """Cases where the estimator is exact, and the accounting."""

    def test_basis_mode_equals_the_fraction_trace(self):
        """A budget covering the dimension reads the exact diagonal."""
        rows = [[(3 * i - 2 * j + i * j) % 7 - 3 for j in range(6)] for i in range(6)]
        exact = sum(Fraction(rows[i][i]) for i in range(6))
        result = deflated(
            DenseOperator([[float(x) for x in r] for r in rows]), budget=6
        )
        self.assertEqual(result.mode, "basis")
        self.assertEqual(result.estimate, float(exact))
        self.assertEqual(result.stochastic_part, 0.0)
        self.assertEqual(result.probes, 0)
        self.assertEqual(result.counts.forward, 6)
        self.assertEqual(result.counts.transpose, 0)
        larger = deflated(
            DenseOperator([[float(x) for x in r] for r in rows]), budget=50
        )
        self.assertEqual(larger.counts.forward, 6)

    def test_full_rank_subspace_is_exact_for_a_nonsymmetric_matrix(self):
        """With ``k = n`` the deflated operator is zero: the trace is exact."""
        rows = [
            [(5 * i + 3 * j * j - i * j) % 9 - 4 for j in range(7)] for i in range(7)
        ]
        exact = float(sum(Fraction(rows[i][i]) for i in range(7)))
        op = DenseOperator([[float(x) for x in r] for r in rows])
        result = deflated(op, budget=14, deflation_rank=7, seed=3)
        self.assertEqual(result.mode, "deflated")
        self.assertEqual(result.probes, 0)
        self.assertEqual(result.stochastic_part, 0.0)
        self.assertEqual(result.counts.forward, 14)
        # The sum of 7 products q'Aq of unit vectors in a rotated basis: the
        # identity is algebraic, the error is rounding only.
        self.assertLess(abs(result.estimate - exact), 1e-12 * 7 * 9)

    def test_subspace_containing_the_range_leaves_no_stochastic_part(self):
        """A symmetric rank-3 matrix and ``k = 4``: the remainder is zero."""
        n = 30
        vectors = [[(i * (c + 2) + 3 * c) % 5 - 2 for i in range(n)] for c in range(3)]
        weights = [3, 2, 1]
        rows = [
            [
                sum(weights[c] * vectors[c][i] * vectors[c][j] for c in range(3))
                for j in range(n)
            ]
            for i in range(n)
        ]
        exact = float(sum(Fraction(rows[i][i]) for i in range(n)))
        op = DenseOperator([[float(x) for x in r] for r in rows])
        for seed in range(5):
            result = deflated(
                op, budget=12, deflation_rank=4, exact_when_covered=False, seed=seed
            )
            self.assertEqual(result.probes, 4)
            self.assertLess(abs(result.estimate - exact), 1e-9 * exact)
            self.assertLess(abs(result.stochastic_part), 1e-9 * exact)

    def test_zero_operator_and_accounting(self):
        """The zero operator gives 0 with the full count; the split is reported."""
        zero = DenseOperator([[0.0] * 9 for _ in range(9)])
        result = deflated(zero, budget=8, seed=1)
        self.assertEqual(result.estimate, 0.0)
        self.assertEqual(result.deflation_rank, 2)
        self.assertEqual(result.probes, 4)
        self.assertEqual(
            (
                result.sketch_applications,
                result.subspace_applications,
                result.probe_applications,
            ),
            (2, 2, 4),
        )
        self.assertEqual(result.counts.forward, 8)
        big = DenseOperator(POLY)
        for budget in (3, 4, 5, 17, 30, 31):
            r = deflated(big, budget=budget, seed=2)
            k = budget // 3
            self.assertEqual(r.deflation_rank, k)
            self.assertEqual(r.probes, budget - 2 * k)
            self.assertEqual(r.counts.forward, budget)
            self.assertEqual(r.budget, budget)
            self.assertEqual(len(r.samples), r.probes)
            self.assertEqual(r.estimate, r.exact_part + r.stochastic_part)
            self.assertEqual(r.stochastic_part, math.fsum(r.samples) / r.probes)

    def test_rank_zero_is_the_plain_probe_mean(self):
        """Rank 0 spends the whole budget on probes of the operator itself."""
        op = DenseOperator(POLY)
        r = deflated(op, budget=10, deflation_rank=0, seed=4)
        self.assertEqual((r.deflation_rank, r.probes, r.exact_part), (0, 10, 0.0))
        self.assertEqual(r.counts.forward, 10)
        self.assertEqual(r.estimate, r.stochastic_part)
        # Each sample is z'Az with z in {-1, 1}^n: recompute from the sample.
        self.assertTrue(
            all(abs(s) <= sum(abs(x) for row in POLY for x in row) for s in r.samples)
        )

    def test_seed_determinism_and_stream_input(self):
        """The same seed gives the same result; streams and ints are accepted."""
        op = DenseOperator(GEOMETRIC)
        first = deflated(op, budget=21, seed=7)
        second = deflated(op, budget=21, seed=7)
        self.assertEqual(first, second)
        self.assertNotEqual(first.estimate, deflated(op, budget=21, seed=8).estimate)
        stream = RandomStream(derive_seed(11, "deflated-trace-test"))
        a = deflated(op, budget=21, seed=stream)
        b = deflated(op, budget=21, seed=stream)
        self.assertEqual(a, b)
        self.assertIsInstance(a, DeflatedTraceEstimate)

    def test_one_probe_has_no_standard_error(self):
        """With one probe the variance estimate is ``nan``; with none it is 0."""
        op = DenseOperator(POLY)
        one = deflated(op, budget=3, seed=0)
        self.assertEqual(one.probes, 1)
        self.assertTrue(math.isnan(one.standard_error))
        self.assertTrue(math.isnan(one.stochastic_variance))
        two = deflated(op, budget=4, seed=0)
        self.assertEqual(two.probes, 2)
        spread = (two.samples[0] - two.samples[1]) ** 2 / 2.0
        self.assertAlmostEqual(two.stochastic_variance, spread / 2.0, places=15)
        self.assertEqual(two.standard_error, math.sqrt(two.stochastic_variance))
        none = deflated(DenseOperator([[2.0, 1.0], [1.0, 3.0]]), budget=2)
        self.assertEqual((none.standard_error, none.stochastic_variance), (0.0, 0.0))

    def test_refusals(self):
        """Non-square operators, small budgets and bad ranks are refused."""
        square = DenseOperator(POLY)
        with self.assertRaisesRegex(ValueError, "square"):
            deflated(DenseOperator([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), budget=9)
        with self.assertRaisesRegex(ValueError, "budget too small"):
            deflated(square, budget=2)
        with self.assertRaisesRegex(ValueError, "budget must be positive"):
            deflated(square, budget=0)
        with self.assertRaisesRegex(TypeError, "budget"):
            deflated(square, budget=True)
        with self.assertRaisesRegex(TypeError, "budget"):
            deflated(square, budget=9.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "budget too small"):
            deflated(square, budget=8, deflation_rank=4)
        with self.assertRaisesRegex(ValueError, "budget too small"):
            deflated(square, budget=2 * N - 1, deflation_rank=N)
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            deflated(square, budget=500, deflation_rank=N + 1)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            deflated(square, budget=9, deflation_rank=-1)
        with self.assertRaisesRegex(TypeError, "deflation_rank"):
            deflated(square, budget=9, deflation_rank=2.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "deflation_rank"):
            deflated(square, budget=9, deflation_rank=True)
        with self.assertRaisesRegex(TypeError, "LinearOperator"):
            deflated(object(), budget=9)  # type: ignore[arg-type]


class DeflatedTraceStatisticalTests(unittest.TestCase):
    """Replicated runs: unbiasedness, the variance formula, variance ratios."""

    @staticmethod
    def replicate(matrix, budget, count, rank=None):
        """Return the deflated results for seeds ``0 .. count-1``."""
        op = DenseOperator(matrix)
        return [
            deflated(op, budget=budget, deflation_rank=rank, seed=s)
            for s in range(count)
        ]

    def check_unbiased(self, matrix, budget, count):
        """Apply the two stated unbiasedness rules to ``matrix``."""
        results = self.replicate(matrix, budget, count)
        estimates = [r.estimate for r in results]
        exact = trace_of(matrix)
        probes = results[0].probes
        mean = statistics.fmean(estimates)
        bound = 5.0 * math.sqrt(2.0 * frobenius_squared(matrix) / (probes * count))
        self.assertLess(abs(mean - exact), bound)
        spread = statistics.stdev(estimates)
        self.assertLess(abs(mean - exact), 4.5 * spread / math.sqrt(count))

    def test_unbiased_on_decaying_and_flat_spectra(self):
        """Mean over 150 seeds agrees with the exact trace (rules above)."""
        for matrix in (POLY, GEOMETRIC, FLAT):
            self.check_unbiased(matrix, BUDGET, REPLICATES)

    def test_variance_formula_at_rank_zero(self):
        """Sample variance and the reported variance match ``2 (F - D) / p``."""
        probes = 10
        results = self.replicate(POLY, probes, 300, rank=0)
        estimates = [r.estimate for r in results]
        formula = hutchinson_variance(POLY, probes)
        sample = statistics.variance(estimates)
        centred = [(x - statistics.fmean(estimates)) ** 2 for x in estimates]
        kurtosis = (
            statistics.fmean(c * c for c in centred) / statistics.fmean(centred) ** 2
        )
        relative = math.sqrt((kurtosis - 1.0) / len(estimates))
        self.assertLess(abs(sample / formula - 1.0), 4.0 * relative)
        reported = [r.stochastic_variance for r in results]
        reported_mean = statistics.fmean(reported)
        reported_se = statistics.stdev(reported) / math.sqrt(len(reported))
        self.assertLess(abs(reported_mean - formula), 4.0 * reported_se)

    def test_reported_variance_estimates_the_total_variance(self):
        """The mean reported variance matches the spread of the estimates."""
        results = self.replicate(GEOMETRIC, BUDGET, REPLICATES)
        estimates = [r.estimate for r in results]
        sample = statistics.variance(estimates)
        reported = [r.stochastic_variance for r in results]
        reported_mean = statistics.fmean(reported)
        reported_se = statistics.stdev(reported) / math.sqrt(len(reported))
        centred = [(x - statistics.fmean(estimates)) ** 2 for x in estimates]
        kurtosis = (
            statistics.fmean(c * c for c in centred) / statistics.fmean(centred) ** 2
        )
        sample_se = sample * math.sqrt((kurtosis - 1.0) / len(estimates))
        gap = abs(reported_mean - sample)
        self.assertLess(gap, 4.0 * math.hypot(reported_se, sample_se))

    def variance_ratio(self, matrix):
        """Return ``Var(Hutchinson) / Var(deflated)`` at equal budget."""
        op = DenseOperator(matrix)
        plain = [
            hutchinson_trace(op, probes=BUDGET, seed=s).estimate
            for s in range(REPLICATES)
        ]
        deflated_values = [
            deflated(op, budget=BUDGET, seed=s).estimate for s in range(REPLICATES)
        ]
        return statistics.variance(plain) / statistics.variance(deflated_values)

    def test_fast_decay_reduces_the_variance(self):
        """Fast spectral decay: the deflated estimator beats Hutchinson."""
        # Measured (Windows, Python 3.12, 200 seeds): 578 for the inverse
        # squares and 66 for the geometric 0.7; the threshold is far below.
        self.assertGreater(self.variance_ratio(POLY), 10.0)
        self.assertGreater(self.variance_ratio(GEOMETRIC), 10.0)

    def test_flat_spectrum_is_not_improved(self):
        """A flat spectrum: the deflated estimator is worse at equal budget."""
        # Measured about 0.03: deflation removes little and costs 2k probes.
        self.assertLess(self.variance_ratio(FLAT), 0.5)


if __name__ == "__main__":
    unittest.main()
