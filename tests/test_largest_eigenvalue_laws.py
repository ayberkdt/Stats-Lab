"""Tests of the laws of Tracy and Widom and of the test for a first component."""

from __future__ import annotations

import math
import random
import unittest

from uncertis.numerics.linalg import symmetric_eigen
from uncertis.stats.multivariate import TracyWidom, largest_eigenvalue_test

# From the equation of Painleve ``q'' = x q + 2 q^3``, integrated with 60 digits from
# ``x = 24``: ``x``, then ``F_1``, ``1 - F_1``, ``F_2``, ``1 - F_2`` and ``F_4`` at
# ``x/sqrt(2)``. The code uses determinants, so nothing is shared.
REFERENCE = (
    (
        -8.0,
        1.8068279211854167e-12,
        0.99999999999819317,
        1.9859004257636575e-19,
        1.0,
        5.4956342237950971e-8,
    ),
    (
        -5.0,
        0.00027791775491679037,
        0.99972208224508321,
        2.1359969847411158e-5,
        0.99997864003015259,
        0.038567539760688424,
    ),
    (
        -3.0,
        0.069600118867369888,
        0.93039988113263011,
        0.080319552939334548,
        0.91968044706066545,
        0.61180735659356216,
    ),
    (
        -1.0,
        0.58378989551973228,
        0.41621010448026772,
        0.80721424199928529,
        0.19278575800071471,
        0.98325175968331026,
    ),
    (
        0.0,
        0.83190806620295193,
        0.16809193379704807,
        0.96937282835526267,
        0.030627171644737332,
        0.99857419735816854,
    ),
    (
        2.0,
        0.98959757108482699,
        0.010402428915173008,
        0.99988755369830917,
        0.00011244630169082707,
        0.99999785985006463,
    ),
    (
        5.0,
        0.99997712848195568,
        2.2871518044320438e-5,
        0.99999999946822067,
        5.3177932633324264e-10,
        0.99999999999566341,
    ),
    (
        10.0,
        0.99999999998291784,
        1.7082158695271068e-11,
        1.0,
        2.938427133604718e-22,
        1.0,
    ),
    (16.0, 1.0, 5.1374250160504342e-21, 1.0, 2.6489934298664847e-41, 1.0),
)

# Mean, variance and skewness as published by Bornemann (2010).
MOMENTS = {
    1: (-1.2065335745820, 1.607781034581, 0.29346452408),
    2: (-1.771086807411, 0.8131947928329, 0.224084203610),
    4: (-2.306884893241, 0.5177237207726, 0.16550949435),
}


class TracyWidomTests(unittest.TestCase):
    """The three laws against another way to compute them."""

    def test_reference_values(self) -> None:
        """All three laws agree with the integrated differential equation."""
        real, unitary, paired = (TracyWidom(beta) for beta in (1, 2, 4))
        for x, one, one_above, two, two_above, four in REFERENCE:
            self.assertAlmostEqual(real.cdf(x), one, delta=5e-15)
            self.assertAlmostEqual(unitary.cdf(x), two, delta=5e-15)
            self.assertAlmostEqual(paired.cdf(x / math.sqrt(2.0)), four, delta=5e-14)
            # Tiny probabilities keep their relative accuracy.
            self.assertAlmostEqual(real.sf(x) / one_above, 1.0, delta=1e-13)
            self.assertAlmostEqual(unitary.sf(x) / two_above, 1.0, delta=1e-13)

    def test_published_moments(self) -> None:
        """Integrals of the densities give the published numbers."""
        for beta, (mean, variance, skewness) in MOMENTS.items():
            law = TracyWidom(beta)
            self.assertAlmostEqual(law.mean, mean, delta=1e-11)
            self.assertAlmostEqual(law.variance, variance, delta=2e-11)
            self.assertAlmostEqual(law.skewness, skewness, delta=1e-10)

    def test_density_is_the_slope(self) -> None:
        """The density comes from a formula of its own."""
        h = 1e-3
        for beta in (1, 2, 4):
            law = TracyWidom(beta)
            for x in (-4.0, -1.5, 0.5, 3.0):
                near = law.cdf(x + h) - law.cdf(x - h)
                far = law.cdf(x + 2.0 * h) - law.cdf(x - 2.0 * h)
                slope = (8.0 * near - far) / (12.0 * h)
                self.assertAlmostEqual(law.pdf(x), slope, delta=1e-11)

    def test_quantiles(self) -> None:
        """Quantiles invert the distribution function."""
        for beta in (1, 2, 4):
            law = TracyWidom(beta)
            for p in (1e-6, 0.05, 0.5, 0.99, 1.0 - 1e-9):
                self.assertAlmostEqual(law.cdf(law.quantile(p)), p, delta=1e-13)
        self.assertAlmostEqual(TracyWidom(1).quantile(0.95), 0.9793, delta=1e-4)

    def test_far_ends(self) -> None:
        """Far outside the law is zero or one."""
        law = TracyWidom(1)
        self.assertEqual(
            (law.cdf(-50.0), law.sf(-50.0), law.pdf(-50.0)), (0.0, 1.0, 0.0)
        )
        self.assertEqual(
            (law.cdf(200.0), law.sf(200.0), law.pdf(200.0)), (1.0, 0.0, 0.0)
        )
        self.assertGreater(law.sf(90.0), 0.0)
        for wrong in (0, 3):
            with self.assertRaises(ValueError):
                TracyWidom(wrong)
        for p in (0.0, 1.0):
            with self.assertRaises(ValueError):
                law.quantile(p)


class LargestEigenvalueTests(unittest.TestCase):
    """The test for a first principal component."""

    @staticmethod
    def largest(rows: list[list[float]]) -> float:
        """Return the largest eigenvalue of the sample covariance."""
        n, p = len(rows), len(rows[0])
        means = [math.fsum(row[j] for row in rows) / n for j in range(p)]
        parts = [[v - m for v, m in zip(row, means, strict=True)] for row in rows]
        covariance = tuple(
            tuple(math.fsum(r[i] * r[j] for r in parts) / (n - 1) for j in range(p))
            for i in range(p)
        )
        return max(symmetric_eigen(covariance)[0])

    def test_level_for_noise(self) -> None:
        """Pure noise exceeds the threshold in about one of twenty cases."""
        rng = random.Random(11)
        runs, above = 1500, 0
        limit = largest_eigenvalue_test(1.0, 25, 4, noise_variance=4.0).threshold
        for _ in range(runs):
            rows = [[rng.gauss(3.0, 2.0) for _ in range(4)] for _ in range(25)]
            above += self.largest(rows) > limit
        # Five standard deviations of a share near 0.05.
        self.assertAlmostEqual(above / runs, 0.047, delta=0.028)

    def test_finds_a_component(self) -> None:
        """A direction with a clearly larger variance is found."""
        rng = random.Random(5)
        rows = []
        for _ in range(60):
            common = rng.gauss(0.0, 1.0)
            rows.append([common + rng.gauss(0.0, 1.0) for _ in range(5)])
        found = largest_eigenvalue_test(self.largest(rows), 60, 5, noise_variance=1.0)
        self.assertLess(found.p_value, 1e-12)
        self.assertGreater(found.p_value, 0.0)

    def test_threshold_and_scale(self) -> None:
        """The p-value at the threshold is 0.05, and units do not matter."""
        limit = largest_eigenvalue_test(1.0, 40, 12, noise_variance=1.0).threshold
        at = largest_eigenvalue_test(limit, 40, 12, noise_variance=1.0)
        self.assertAlmostEqual(at.p_value, 0.05, delta=1e-12)
        other = largest_eigenvalue_test(9.0 * limit, 40, 12, noise_variance=9.0)
        self.assertAlmostEqual(other.statistic, at.statistic, delta=1e-12)

    def test_refusals(self) -> None:
        """Arguments out of range are refused."""
        for arguments, noise in (
            ((1.0, 2, 4), 1.0),
            ((1.0, 20, 1), 1.0),
            ((-1.0, 20, 4), 1.0),
            ((1.0, 20, 4), 0.0),
        ):
            with self.assertRaises(ValueError):
                largest_eigenvalue_test(*arguments, noise_variance=noise)


if __name__ == "__main__":
    unittest.main()
