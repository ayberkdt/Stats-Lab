"""Tests for the deflated Hutchinson trace estimator.

References come from independent routes: exact ``fractions.Fraction`` traces of
integer matrices, closed-form variance of the Hutchinson estimator recomputed
from the dense matrix in this file, matrices built here from reflectors with a
prescribed spectrum, and replicated runs over many seeds. [EQ-LINALG-KRY-013],
[EQ-LINALG-KRY-003].

Statistical rules (all seeds fixed, so each test is deterministic; the stated
false-alarm probability is that of a fresh seed set):

* Unbiasedness (formula bound). The estimator is unbiased for every subspace,
  and its variance is ``V = E_Q[2 (||B||_F^2 - sum_j B_jj^2) / p]`` with ``B``
  the symmetric part of ``(I - P) A (I - P)``. ``V`` is recomputed here from
  50 independent sketches of this file (own Gaussian draws, own Gram-Schmidt,
  closed form of ``||B||_F^2`` from ``||A_s||_F^2``, ``||Q'A_s||_F^2`` and
  ``||Q'A_s Q||_F^2``). The mean over ``R = 150`` seeds must lie within
  ``5 sqrt(V / R)`` of the exact trace: false alarm about ``6e-7`` for a
  normal mean; an error of 30 percent in the estimate of ``V`` changes the
  bound by 15 percent, so the effective false alarm stays below ``1e-4``. A
  second rule uses the measured spread, ``|mean - tr| < 4.5 sd / sqrt(R)``:
  false alarm about ``7e-6``. A bias of ``tr / (p - 1)`` (mean divided by
  ``p - 1``) is more than 100 standard errors away on every test matrix.
* Variance formula. At rank 0 the estimator is the plain Rademacher
  Hutchinson mean of ``p`` probes (the same distribution as
  ``hutchinson_trace``, other draws), variance ``2 (||A||_F^2 - sum A_ii^2) /
  p``. The reported variance is unbiased for it; its mean over 1000 seeds must
  be within 3.5 standard errors (about 9 percent here, so a factor
  ``p / (p - 1) = 1.11`` fails): false alarm about ``5e-4``.
* Variance ratio. The Hutchinson and the deflated estimates at equal budget
  are replicated over ``R = 150`` seeds each and the ratio of sample variances
  is compared with a threshold far below the measured one. ``log`` of a sample
  variance has standard deviation about ``sqrt((kappa - 1) / R)``, ``kappa``
  the kurtosis. With the measured kurtosis (2.6 to 9.3 over the three cases
  and the two estimators) and the 150-seed ratios 544, 70 and 0.035, the
  measured ratios are 22, 7.2 and 18 combined standard deviations (of
  ``log`` ratio) beyond their thresholds of 10, 10 and 0.5.
"""

from __future__ import annotations

import math
import random
import statistics
import unittest
from fractions import Fraction
from functools import cache

from uncertis.core import derive_seed
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics.linalg import (
    DeflatedTraceEstimate,
    DenseOperator,
    hutchinson_trace,
)
from uncertis.numerics.linalg import deflated_hutchinson_trace as deflated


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


def skew_perturbed(matrix):
    """Return ``matrix`` plus an antisymmetric part (same trace, nonsymmetric)."""
    n = len(matrix)
    out = [list(row) for row in matrix]
    for i in range(n):
        for j in range(i):
            w = (((i - j) * (i + j + 1)) % 7 - 3) / 50.0
            out[i][j] += w
            out[j][i] -= w
    return out


def orthonormalize(columns):
    """Return orthonormal columns by Gram-Schmidt run twice (own code)."""
    basis = []
    for column in columns:
        v = list(column)
        for _ in range(2):
            for q in basis:
                c = math.fsum(a * b for a, b in zip(q, v, strict=True))
                v = [x - c * y for x, y in zip(v, q, strict=True)]
        norm = math.sqrt(math.fsum(x * x for x in v))
        basis.append([x / norm for x in v])
    return basis


def total_variance(matrix, rank, probes, sketches=50):
    """Return ``V = E_Q[Var(T | Q)]`` and its Monte Carlo standard error.

    Independent sketches ``Q = orth(A S)`` with Gaussian ``S`` drawn here; the
    conditional variance of ``probes`` Rademacher probes of
    ``(I - QQ') A (I - QQ')`` is ``2 (||B||_F^2 - sum_j B_jj^2) / p`` with ``B``
    the symmetric part. With ``A_s`` the symmetric part of ``A`` and
    ``P = QQ'``: ``||B||_F^2 = ||A_s||_F^2 - 2 ||Q'A_s||_F^2 + ||Q'A_s Q||_F^2``
    and ``B_jj = (A_s)_jj - 2 (P A_s)_jj + (P A_s P)_jj``.
    """
    n = len(matrix)
    sym = [[(matrix[i][j] + matrix[j][i]) / 2.0 for j in range(n)] for i in range(n)]
    total_sym = frobenius_squared(sym)
    values = []
    for m in range(sketches):
        rng = random.Random(9000 + m)
        sketch = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(rank)]
        columns = [
            [math.fsum(matrix[i][j] * s[j] for j in range(n)) for i in range(n)]
            for s in sketch
        ]
        q = orthonormalize(columns)
        qa = [
            [math.fsum(q[c][i] * sym[i][j] for i in range(n)) for j in range(n)]
            for c in range(rank)
        ]
        qaq = [
            [math.fsum(qa[c][j] * q[d][j] for j in range(n)) for d in range(rank)]
            for c in range(rank)
        ]
        norm_b = (
            total_sym
            - 2.0 * math.fsum(x * x for row in qa for x in row)
            + math.fsum(x * x for row in qaq for x in row)
        )
        diag = 0.0
        for j in range(n):
            pa = math.fsum(q[c][j] * qa[c][j] for c in range(rank))
            pap = math.fsum(
                q[c][j] * qaq[c][d] * q[d][j] for c in range(rank) for d in range(rank)
            )
            diag += (sym[j][j] - 2.0 * pa + pap) ** 2
        values.append(2.0 * (norm_b - diag) / probes)
    return statistics.fmean(values), statistics.stdev(values) / math.sqrt(sketches)


N = 40
BUDGET = 30
REPLICATES = 150
POLY = with_spectrum([1.0 / (i + 1) ** 2 for i in range(N)])
GEOMETRIC = with_spectrum([0.7**i for i in range(N)])
FLAT = with_spectrum([1.0 + i / (N - 1) for i in range(N)])
NONSYMMETRIC = skew_perturbed(POLY)
MATRICES = {
    "poly": POLY,
    "geometric": GEOMETRIC,
    "flat": FLAT,
    "nonsymmetric": NONSYMMETRIC,
}


@cache
def deflated_runs(name):
    """Return the deflated results for seeds ``0 .. REPLICATES - 1`` (cached)."""
    op = DenseOperator(MATRICES[name])
    return tuple(deflated(op, budget=BUDGET, seed=s) for s in range(REPLICATES))


@cache
def named_total_variance(name, rank, probes):
    """Return ``total_variance`` of a named matrix (cached)."""
    return total_variance(MATRICES[name], rank, probes)


@cache
def hutchinson_runs(name):
    """Return plain Hutchinson estimates at the same budget (cached)."""
    op = DenseOperator(MATRICES[name])
    return tuple(
        hutchinson_trace(op, probes=BUDGET, seed=s).estimate for s in range(REPLICATES)
    )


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
        # Recompute each sample g'Ag from the seed's Rademacher vector.
        stream = resolve_stream(4)
        n = len(POLY)
        for index, value in enumerate(r.samples):
            generator = stream.child("deflated_trace", "probe", index).generator()
            g = [1.0 if generator.random() < 0.5 else -1.0 for _ in range(n)]
            expected = math.fsum(
                g[i] * POLY[i][j] * g[j] for i in range(n) for j in range(n)
            )
            self.assertLess(abs(value - expected), 1e-12)

    def test_rank_equal_to_dimension_uses_less_than_the_budget(self):
        """An exact subspace (``k = n``) caps the cost at ``2n`` applications."""
        op = DenseOperator(
            [
                [float((i + 2 * j) % 5 + (3 if i == j else 0)) for j in range(5)]
                for i in range(5)
            ]
        )
        exact = float(sum((i + 2 * i) % 5 + 3 for i in range(5)))
        for budget in (15, 20):
            r = deflated(op, budget=budget, exact_when_covered=False, seed=1)
            self.assertEqual((r.deflation_rank, r.probes), (5, 0))
            self.assertEqual(r.counts.forward, 10)
            self.assertLess(abs(r.estimate - exact), 1e-12)
        r = deflated(op, budget=14, exact_when_covered=False, seed=1)
        self.assertEqual((r.deflation_rank, r.probes, r.counts.forward), (4, 6, 14))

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

    def check_unbiased(self, name):
        """Apply the formula bound and the measured-spread bound to ``name``."""
        matrix = MATRICES[name]
        results = deflated_runs(name)
        estimates = [r.estimate for r in results]
        exact = trace_of(matrix)
        rank = results[0].deflation_rank
        variance, _ = named_total_variance(name, rank, results[0].probes)
        count = len(estimates)
        mean = statistics.fmean(estimates)
        self.assertLess(abs(mean - exact), 5.0 * math.sqrt(variance / count))
        spread = statistics.stdev(estimates)
        self.assertLess(abs(mean - exact), 4.5 * spread / math.sqrt(count))

    def test_unbiased_on_decaying_and_flat_spectra(self):
        """Mean over 150 seeds agrees with the exact trace (rules above)."""
        for name in ("poly", "geometric", "flat"):
            self.check_unbiased(name)

    def test_unbiased_and_calibrated_for_a_nonsymmetric_operator(self):
        """Unbiasedness and the reported variance for a nonsymmetric matrix."""
        matrix = NONSYMMETRIC
        self.assertGreater(abs(matrix[3][0] - matrix[0][3]), 0.01)
        self.check_unbiased("nonsymmetric")
        results = deflated_runs("nonsymmetric")
        variance, variance_se = named_total_variance("nonsymmetric", 10, 10)
        reported = [r.stochastic_variance for r in results]
        reported_se = statistics.stdev(reported) / math.sqrt(len(reported))
        gap = abs(statistics.fmean(reported) - variance)
        self.assertLess(gap, 4.0 * math.hypot(reported_se, variance_se))

    def test_variance_formula_at_rank_zero(self):
        """The reported variance is unbiased for ``2 (F - D) / p`` at rank 0."""
        probes = 10
        op = DenseOperator(POLY)
        results = [
            deflated(op, budget=probes, deflation_rank=0, seed=s) for s in range(1000)
        ]
        formula = hutchinson_variance(POLY, probes)
        reported = [r.stochastic_variance for r in results]
        reported_se = statistics.stdev(reported) / math.sqrt(len(reported))
        self.assertLess(abs(statistics.fmean(reported) - formula), 3.5 * reported_se)
        # A factor p / (p - 1) = 1.11 would be outside four standard errors.
        self.assertLess(3.5 * reported_se, 0.1 * formula)
        estimates = [r.estimate for r in results]
        centred = [(x - statistics.fmean(estimates)) ** 2 for x in estimates]
        kurtosis = (
            statistics.fmean(c * c for c in centred) / statistics.fmean(centred) ** 2
        )
        relative = math.sqrt((kurtosis - 1.0) / len(estimates))
        sample = statistics.variance(estimates)
        self.assertLess(abs(sample / formula - 1.0), 4.0 * relative)

    def test_reported_variance_estimates_the_total_variance(self):
        """The mean reported variance matches the spread of the estimates."""
        results = deflated_runs("geometric")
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

    def variance_ratio(self, name):
        """Return ``Var(Hutchinson) / Var(deflated)`` at equal budget."""
        plain = hutchinson_runs(name)
        mixed = [r.estimate for r in deflated_runs(name)]
        return statistics.variance(plain) / statistics.variance(mixed)

    def test_fast_decay_reduces_the_variance(self):
        """Fast spectral decay: the deflated estimator beats Hutchinson."""
        # Measured (Windows, Python 3.12, 200 seeds): 578 for the inverse
        # squares and 66 for the geometric 0.7; the threshold is far below.
        self.assertGreater(self.variance_ratio("poly"), 10.0)
        self.assertGreater(self.variance_ratio("geometric"), 10.0)

    def test_shifted_spectrum_is_not_improved(self):
        """Eigenvalues in [1, 2] (``1.5 I`` plus a part): worse at equal budget."""
        # Measured about 0.036. Most of the loss is the shift: the projected
        # probe is not a sign vector, so ``1.5 |Q'g|^2`` varies.
        self.assertLess(self.variance_ratio("flat"), 0.5)


if __name__ == "__main__":
    unittest.main()
