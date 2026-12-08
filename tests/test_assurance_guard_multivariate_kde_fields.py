"""A kernel density built from its seven fields is the one it always was.

``MultivariateKernelDensity`` is built by ``gaussian_kde_multivariate``, which
also passes the binary exponents of the coordinates. The exponents have a
default, so that a density assembled from the seven fields that the class had
before (the sample, the factor, the covariance, the selection record, the
Cholesky factor, the whitened sample and the log determinant, all in the
units of the data) evaluates as it did.
"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.descriptive.multivariate_density import (
    MultivariateKernelDensity,
    gaussian_kde_multivariate,
)

_POINTS = (
    (0.25, 1.5),
    (1.0, 0.5),
    (1.75, 2.25),
    (2.5, 1.0),
    (3.0, 3.5),
    (4.25, 2.0),
    (5.0, 4.5),
)
_FACTOR = 0.75


def _from_seven_fields() -> MultivariateKernelDensity:
    """Assemble the density from quantities in the units of the data."""
    n = len(_POINTS)
    mean = [math.fsum(p[k] for p in _POINTS) / n for k in range(2)]
    s00 = math.fsum((p[0] - mean[0]) ** 2 for p in _POINTS) / (n - 1)
    s01 = math.fsum((p[0] - mean[0]) * (p[1] - mean[1]) for p in _POINTS) / (n - 1)
    s11 = math.fsum((p[1] - mean[1]) ** 2 for p in _POINTS) / (n - 1)
    l00 = math.sqrt(s00)
    l10 = s01 / l00
    l11 = math.sqrt(s11 - l10 * l10)
    lower = ((l00, 0.0), (l10, l11))
    whitened = tuple((p[0] / l00, (p[1] - l10 * p[0] / l00) / l11) for p in _POINTS)
    log_det = 2.0 * (math.log(l00) + math.log(l11))
    covariance = ((s00, s01), (s01, s11))
    return MultivariateKernelDensity(
        _POINTS, _FACTOR, covariance, None, lower, whitened, log_det
    )


class SevenFieldTests(unittest.TestCase):
    """The exponents are optional and default to no scaling."""

    def test_density_agrees_with_the_fitted_one(self) -> None:
        """Both constructions give the same density and log density."""
        direct = _from_seven_fields()
        fitted = gaussian_kde_multivariate(_POINTS, bandwidth=_FACTOR)
        for point in ((1.0, 1.0), (2.5, 2.0), (4.0, 3.5), (-1.0, 6.0)):
            with self.subTest(point=point):
                self.assertAlmostEqual(
                    direct.pdf(point) / fitted.pdf(point), 1.0, delta=1e-12
                )
                self.assertAlmostEqual(
                    direct.log_pdf(point), fitted.log_pdf(point), delta=1e-12
                )

    def test_density_is_the_kernel_sum(self) -> None:
        """The value is ``(1/N) sum_i phi_2(x - x_i; h^2 R)`` written out."""
        direct = _from_seven_fields()
        (s00, s01), (_, s11) = direct.covariance
        h2 = _FACTOR * _FACTOR
        determinant = h2 * h2 * (s00 * s11 - s01 * s01)
        point = (2.0, 1.75)
        total = 0.0
        for a, b in _POINTS:
            u, v = point[0] - a, point[1] - b
            quadratic = (s11 * u * u - 2.0 * s01 * u * v + s00 * v * v) * h2
            total += math.exp(-0.5 * quadratic / determinant)
        expected = total / (len(_POINTS) * 2.0 * math.pi * math.sqrt(determinant))
        self.assertAlmostEqual(direct.pdf(point) / expected, 1.0, delta=1e-12)

    def test_draws_stay_in_the_units_of_the_data(self) -> None:
        """Samples of the two constructions with one seed agree."""
        direct = _from_seven_fields().draw(5, seed=11)
        fitted = gaussian_kde_multivariate(_POINTS, bandwidth=_FACTOR).draw(5, seed=11)
        for first, second in zip(direct, fitted, strict=True):
            for a, b in zip(first, second, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
