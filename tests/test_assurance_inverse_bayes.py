"""Accuracy assurance: truncated SVD guard, conjugate update, beta-binomial mass.

* ``truncated_svd`` must refuse a truncation index that keeps a singular value
  at or below ``max(m, n) eps sigma_1``, the same numerical rank as the stacked
  factorization of ``tikhonov`` uses; indices inside the numerical rank are
  accepted.
* ``normal_inverse_gamma_update`` is compared with exact rational arithmetic on
  the float inputs (``fractions.Fraction``), for data far from the origin.
* The beta-binomial log mass and ``beta_binomial_pmf`` are compared with
  ``mpmath`` evaluations (80 digits) of the defining gamma-function formula.

Fixed tolerances (chosen before the fix): posterior parameters within
``NIG_RTOL`` relative to the exact value; the beta-binomial log mass within
``max(LOG_ATOL, LOG_RTOL * |reference|)``.
"""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction

from uncertis.engineering.risk.decision.value_of_information import beta_binomial_pmf
from uncertis.engineering.risk.lot.sequential import (
    _beta_binomial_cdf,
    _log_beta_binomial,
)
from uncertis.inverse.linear.regularization import tikhonov, truncated_svd
from uncertis.uq.bayesian.type_a import (
    NormalInverseGamma,
    normal_inverse_gamma_update,
)

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

_REFERENCE_DIGITS = 80


def setUpModule() -> None:
    """Set the reference precision again when the tests of this module start.

    The precision is one setting of the process, and a module that ran
    earlier may have changed it since this one was imported.
    """
    mpmath.mp.dps = _REFERENCE_DIGITS


mpmath.mp.dps = _REFERENCE_DIGITS

NIG_RTOL = 1e-12
LOG_ATOL = 1e-10
LOG_RTOL = 1e-12
EPS = sys.float_info.epsilon


def _reflector(vector):
    """Return the Householder matrix ``I - 2 v v' / v'v`` of a vector."""
    norm = sum(x * x for x in vector)
    size = len(vector)
    return [
        [
            (1.0 if i == j else 0.0) - 2.0 * vector[i] * vector[j] / norm
            for j in range(size)
        ]
        for i in range(size)
    ]


def _ill_conditioned(size, condition):
    """Return ``Q diag(s) P`` with singular values spread geometrically."""
    q = _reflector([1.0 + 0.37 * i - 0.05 * i * i for i in range(size)])
    p = _reflector([2.0 - 0.21 * i + 0.11 * i * i for i in range(size)])
    values = [condition ** (-i / (size - 1)) for i in range(size)]
    return [
        [
            math.fsum(q[i][k] * values[k] * p[k][j] for k in range(size))
            for j in range(size)
        ]
        for i in range(size)
    ]


class TruncatedSvdRankGuard(unittest.TestCase):
    """The truncation index must stay inside the numerical rank."""

    def test_diagonal_matrix_numerical_rank(self):
        """A diagonal matrix with one tiny value has numerical rank two."""
        operator = [[1.0, 0.0, 0.0], [0.0, 1e-3, 0.0], [0.0, 0.0, 1e-17]]
        data = [2.0, 3.0, 5.0]
        result = truncated_svd(operator, data, 2)
        self.assertAlmostEqual(result.solution[0], 2.0, delta=1e-12)
        self.assertAlmostEqual(result.solution[1], 3000.0, delta=1e-9)
        self.assertAlmostEqual(result.solution[2], 0.0, delta=1e-12)
        with self.assertRaises(ValueError) as context:
            truncated_svd(operator, data, 3)
        self.assertIn("numerical rank 2", str(context.exception))

    def test_condition_1e20_refuses_indices_past_numerical_rank(self):
        """Indices past the numerical rank of a condition 1e20 matrix are refused."""
        operator = _ill_conditioned(8, 1e20)
        data = [1.0 + 0.1 * i for i in range(8)]
        for rank in (1, 3, 6):
            result = truncated_svd(operator, data, rank)
            self.assertEqual(result.rank, rank)
        for rank in (7, 8):
            with self.assertRaises(ValueError) as context:
                truncated_svd(operator, data, rank)
            self.assertIn("numerical rank 6", str(context.exception))

    def test_same_refusal_as_tikhonov_threshold(self):
        """The refusal bound is ``max(m, n) eps sigma_1``."""
        # sigma_2 = 3 * 3 * eps is above, sigma_2 = 3 * eps below the bound
        # max(m, n) eps sigma_1 = 3 eps for sigma_1 = 1 on a 3 x 3 matrix.
        data = [1.0, 1.0, 1.0]
        above = [[1.0, 0.0, 0.0], [0.0, 9.0 * EPS, 0.0], [0.0, 0.0, 9.0 * EPS]]
        self.assertEqual(truncated_svd(above, data, 3).rank, 3)
        at_bound = [[1.0, 0.0, 0.0], [0.0, 3.0 * EPS, 0.0], [0.0, 0.0, 9.0 * EPS]]
        with self.assertRaises(ValueError):
            truncated_svd(at_bound, data, 3)
        with self.assertRaises(ValueError):
            tikhonov([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], data, 0.0)


def _exact_posterior(prior, readings):
    """Return the exact normal-inverse-gamma posterior as four fractions."""
    xs = [Fraction(x) for x in readings]
    n = len(xs)
    xbar = sum(xs) / n
    ss = sum((x - xbar) ** 2 for x in xs)
    m0, k0 = Fraction(prior.mean), Fraction(prior.kappa)
    kappa = k0 + n
    mean = (k0 * m0 + n * xbar) / kappa
    alpha = Fraction(prior.alpha) + Fraction(n, 2)
    beta = Fraction(prior.beta) + ss / 2 + k0 * n * (xbar - m0) ** 2 / (2 * kappa)
    return mean, kappa, alpha, beta


def _relative(value, exact):
    """Return ``|value - exact| / |exact|`` as a float."""
    return float(abs(Fraction(value) - exact) / abs(exact))


class NormalInverseGammaOffset(unittest.TestCase):
    """The update must not lose the spread of readings far from the origin."""

    DEVIATIONS = (0.1, 0.2, -0.1, 0.05, 0.3)

    def test_offsets_and_priors(self):
        """The posterior matches exact arithmetic for offsets up to 1e15."""
        for offset in (0.0, 1e8, 1e12, 1e15):
            readings = [offset + d for d in self.DEVIATIONS]
            for prior in (
                NormalInverseGamma(offset, 1.0, 2.0, 1.0),
                NormalInverseGamma(offset, 1e12, 1.0, 1.0),
                NormalInverseGamma(0.0, 1e-300, 1e-300, 1e-300),
                NormalInverseGamma(offset, 1e-300, 2.0, 1.0),
                NormalInverseGamma(0.0, 0.0, -0.5, 0.0),
            ):
                with self.subTest(offset=offset, prior=prior):
                    mean, kappa, alpha, beta = _exact_posterior(prior, readings)
                    post = normal_inverse_gamma_update(prior, readings)
                    self.assertLessEqual(_relative(post.beta, beta), NIG_RTOL)
                    self.assertLessEqual(_relative(post.kappa, kappa), NIG_RTOL)
                    self.assertLessEqual(_relative(post.alpha, alpha), NIG_RTOL)
                    self.assertLessEqual(_relative(post.mean, mean), NIG_RTOL)

    def test_ordinary_data_unchanged_to_four_ulp(self):
        """Ordinary data keep the exact posterior to four ulp."""
        readings = [9.81, 9.79, 9.80, 9.83, 9.78, 9.82]
        prior = NormalInverseGamma(9.0, 2.0, 3.0, 0.5)
        post = normal_inverse_gamma_update(prior, readings)
        mean, kappa, alpha, beta = _exact_posterior(prior, readings)
        for value, exact in ((post.beta, beta), (post.mean, mean)):
            self.assertLessEqual(abs(value - float(exact)), 4 * math.ulp(float(exact)))


def _reference_log_mass(m, n, a, b):
    """Return ``log BB(m; n, a, b)`` from the gamma-function definition."""
    f = mpmath.loggamma
    a, b = mpmath.mpf(a), mpmath.mpf(b)
    return (
        f(n + 1)
        - f(m + 1)
        - f(n - m + 1)
        + f(m + a)
        + f(n - m + b)
        - f(n + a + b)
        + f(a + b)
        - f(a)
        - f(b)
    )


GRID = (
    (0, 0, 1.0, 1.0),
    (0, 1, 1.0, 1.0),
    (1, 1, 0.5, 2.0),
    (3, 10, 1.0, 1.0),
    (0, 10, 0.5, 0.5),
    (10, 10, 0.5, 0.5),
    (7, 25, 2.0, 30.0),
    (4, 100, 1e-3, 1e-3),
    (50, 100, 3.0, 4.0),
    (10**3, 10**4, 1.0, 9.0),
    (10**6, 10**7, 2.0, 18.0),
    (10**11, 10**12, 1.0, 1.0),
    (0, 10**12, 1e-300, 1e-300),
    (10**12, 10**12, 0.5, 0.5),
    (5 * 10**11, 10**12, 1e-3, 1e-3),
    (5 * 10**11, 10**12, 10.0, 10.0),
    (3 * 10**11, 10**12, 3.0, 7.0),
    (10**9, 10**12, 1e-300, 5.0),
    (10**12 - 3, 10**12, 7.5, 0.25),
    (123456789, 987654321, 1234.5, 98.25),
)

# Shapes far above the counts: the mass tends to the binomial one, and a form
# that is accurate for large counts must not lose it (an intermediate form
# was wrong by 9e-2 at the last point).
LARGE_SHAPE_GRID = (
    (10, 16, 8e5, 7e4),
    (10, 16, 8e8, 7e7),
    (10, 16, 8e11, 7e10),
    (10, 16, 8e14, 7e13),
    (3, 3, 4e10, 450.0),
    (0, 3, 4e10, 450.0),
    (500, 1000, 1e12, 3e12),
    (5, 154, 868638.820271336, 5947.181251813278),
    (1, 2, 1e15, 1e-5),
    (2, 2, 1e-5, 1e15),
    (10**6, 10**7, 3e6, 2e7),
)


class BetaBinomialMass(unittest.TestCase):
    """The log mass must not subtract large log-gamma values."""

    def test_log_mass_against_mpmath(self):
        """The log mass matches the 80-digit reference on the grid."""
        for m, n, a, b in GRID:
            with self.subTest(m=m, n=n, a=a, b=b):
                reference = _reference_log_mass(m, n, a, b)
                value = _log_beta_binomial(m, n, a, b)
                bound = max(LOG_ATOL, LOG_RTOL * abs(float(reference)))
                self.assertLessEqual(abs(value - float(reference)), bound)

    def test_cdf_sums_the_accurate_masses(self):
        """The lot-inspection distribution function keeps the accuracy of the mass.

        With both shapes equal to one every mass is ``1 / (n + 1)``, so the sum
        up to ``k`` is ``(k + 1) / (n + 1)`` exactly; a log-gamma sum would
        carry a relative error of about ``1e-3`` at ``n = 1e12``.
        """
        n = 10**12
        for upto in (0, 1, 7):
            with self.subTest(upto=upto):
                exact = (upto + 1) / (n + 1)
                value = _beta_binomial_cdf(upto, n, 1.0, 1.0)
                self.assertLessEqual(abs(value - exact), 1e-9 * exact)

    def test_shapes_far_above_the_counts(self):
        """The log mass keeps its accuracy when the shapes dwarf the counts."""
        for m, n, a, b in LARGE_SHAPE_GRID:
            with self.subTest(m=m, n=n, a=a, b=b):
                reference = float(_reference_log_mass(m, n, a, b))
                value = _log_beta_binomial(m, n, a, b)
                bound = max(LOG_ATOL, LOG_RTOL * abs(reference))
                self.assertLessEqual(abs(value - reference), bound)

    def test_binomial_limit(self):
        """With shapes of ``1e290`` the mass is the binomial one at ``a/(a+b)``.

        The logarithms of the shapes are near 668, so their rounding leaves
        about ``6e-13`` relative in the mass; the bound is ``1e-11``.
        """
        for m in range(11):
            with self.subTest(m=m):
                expected = math.comb(10, m) / 1024.0
                value = beta_binomial_pmf(1e290, 1e290, 10, m)
                self.assertLessEqual(abs(value - expected), 1e-11 * expected)

    def test_public_pmf_against_mpmath(self):
        """The public mass matches the 80-digit reference on the grid."""
        for m, n, a, b in GRID:
            reference = _reference_log_mass(m, n, a, b)
            if reference < -700.0:
                continue
            with self.subTest(m=m, n=n, a=a, b=b):
                exact = float(mpmath.exp(reference))
                value = beta_binomial_pmf(a, b, n, m)
                self.assertLessEqual(
                    abs(value - exact), max(LOG_ATOL, LOG_RTOL) * exact
                )

    def test_counts_that_are_not_finite_are_refused(self):
        """An infinite or undefined count is a ``ValueError``, not an overflow."""
        for n, m in (
            (math.inf, 0),
            (math.inf, math.inf),
            (-math.inf, 0),
            (math.nan, 0),
            (5, math.nan),
            (5, -math.inf),
        ):
            with self.subTest(n=n, m=m):
                with self.assertRaises(ValueError):
                    beta_binomial_pmf(2.0, 3.0, n, m)
        value = beta_binomial_pmf(2.0, 3.0, 5.0, 2.0)
        self.assertLessEqual(abs(value - 5.0 / 21.0), 1e-15)

    def test_small_counts_all_outcomes(self):
        """Every outcome of small counts matches the reference."""
        for n in (1, 2, 5, 12):
            for a, b in ((1.0, 1.0), (0.3, 2.5), (6.0, 0.1)):
                for m in range(n + 1):
                    with self.subTest(n=n, m=m, a=a, b=b):
                        reference = float(_reference_log_mass(m, n, a, b))
                        value = _log_beta_binomial(m, n, a, b)
                        self.assertLessEqual(
                            abs(value - reference),
                            max(LOG_ATOL, LOG_RTOL * abs(reference)),
                        )


if __name__ == "__main__":
    unittest.main()
