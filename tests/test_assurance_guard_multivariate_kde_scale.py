"""The multivariate kernel density estimate must be equivariant under affine rescaling.

For points ``x_i`` in the plane with sample covariance ``R`` the estimate is
``f(t) = (1/N) sum_i exp(-q_i / (2 h^2)) / (2 pi h^2 sqrt(det R))`` with
``q_i = (t - x_i)' R^-1 (t - x_i)`` and ``h = (4 / (N (d + 2)))^(1/(d + 4))``
(Silverman's factor). If coordinate ``j`` is multiplied by ``s_j``, ``R`` becomes
``D R D`` with ``D = diag(s_j)``, ``q_i`` is unchanged, ``det R`` is multiplied
by ``(s_1 s_2)^2``, and so ``f_s(D t) s_1 s_2 = f_1(t)``. A common shift of a
coordinate changes neither ``R`` nor ``q_i``. The unit-scale density below is
written out from the formula with ``fractions.Fraction`` moments, so it uses
no code of the library. Powers of two are used for the scales, so the scaled
points are exactly ``s_j`` times the unit-scale points.

References:
    [REF-SILVERMAN-1986, Chapter 4].

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.stats.descriptive.multivariate_density import (
    gaussian_kde_multivariate,
    multivariate_kde_factor,
    multivariate_kde_loo_log_likelihood,
)

POINTS = [
    (1.5, 2.0), (-0.25, 0.5), (3.0, 2.5), (2.25, 3.75), (-1.75, -1.0), (0.5, 1.25),
    (2.0, 0.75), (3.5, 4.0), (-0.75, 0.25), (1.0, 1.5), (0.0, 3.0), (2.75, 1.0),
]  # fmt: skip
EVALUATION = ((0.5, 1.0), (2.0, 2.0), (-1.0, 0.0), (3.0, 3.5))
UNIFORM = (0, 66, -66, 200, -200, 332, -332, 500, -500)
EXTREME = (531, -531, 664, -664, 997, -997)
PER_COORDINATE = (
    (400, -400),
    (-400, 400),
    (500, -500),
    (-250, -250),
    (300, 100),
    (0, 900),
    (-900, 0),
    (1000, -1000),
)


def exact_covariance(points: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Return ``(r11, r12, r22)`` with divisor ``N - 1``, from exact fractions."""
    n = len(points)
    xs = [Fraction(p[0]) for p in points]
    ys = [Fraction(p[1]) for p in points]
    mx, my = sum(xs) / n, sum(ys) / n
    r11 = sum((a - mx) ** 2 for a in xs) / (n - 1)
    r12 = sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True)) / (n - 1)
    r22 = sum((b - my) ** 2 for b in ys) / (n - 1)
    return float(r11), float(r12), float(r22)


def reference_pdf(points: list[tuple[float, float]], t: tuple[float, float]) -> float:
    """Return the density at ``t`` from the closed formula of the module docstring."""
    n = len(points)
    r11, r12, r22 = exact_covariance(points)
    det = r11 * r22 - r12 * r12
    h = multivariate_kde_factor(n, 2)
    total = 0.0
    for px, py in points:
        dx, dy = t[0] - px, t[1] - py
        q = (r22 * dx * dx - 2 * r12 * dx * dy + r11 * dy * dy) / det
        total += math.exp(-0.5 * q / (h * h))
    return total / n / (2 * math.pi * h * h * math.sqrt(det))


def scaled(
    points: list[tuple[float, float]],
    k1: int,
    k2: int,
    shift: tuple[float, float] = (0.0, 0.0),
) -> list[tuple[float, float]]:
    """Return the points shifted, then multiplied by ``2**k1`` and ``2**k2``."""
    return [
        (math.ldexp(x + shift[0], k1), math.ldexp(y + shift[1], k2)) for x, y in points
    ]


def _rel(got: float, want: float) -> float:
    """Return ``|got - want| / |want|``."""
    return abs(got - want) / abs(want)


class MultivariateKdeScaleTests(unittest.TestCase):
    """The estimate follows the change of variable under rescaling and shifts."""

    def test_unit_scale_matches_the_closed_formula(self) -> None:
        """At unit scale the density equals the formula with exact moments."""
        kde = gaussian_kde_multivariate(POINTS)
        for t in EVALUATION:
            with self.subTest(t=t):
                self.assertLess(_rel(kde.pdf(t), reference_pdf(POINTS, t)), 1e-12)

    def test_common_scale_sweep(self) -> None:
        """``pdf_s(s t) s^2 = pdf_1(t)`` for common power-of-two scales."""
        for k in UNIFORM:
            with self.subTest(k=k):
                kde = gaussian_kde_multivariate(scaled(POINTS, k, k))
                jacobian = math.ldexp(1.0, 2 * k)
                for t in EVALUATION:
                    got = kde.pdf((math.ldexp(t[0], k), math.ldexp(t[1], k)))
                    self.assertLess(
                        _rel(got * jacobian, reference_pdf(POINTS, t)), 1e-11
                    )

    def test_common_scale_sweep_in_log_form(self) -> None:
        """The log density follows the change of variable where ``pdf`` cannot."""
        for k in UNIFORM + EXTREME:
            with self.subTest(k=k):
                kde = gaussian_kde_multivariate(scaled(POINTS, k, k))
                for t in EVALUATION:
                    got = kde.log_pdf((math.ldexp(t[0], k), math.ldexp(t[1], k)))
                    want = math.log(reference_pdf(POINTS, t)) - 2 * k * math.log(2.0)
                    self.assertLess(abs(got - want), 1e-11 * max(1.0, abs(want)))

    def test_separate_scale_per_coordinate(self) -> None:
        """A different scale for each coordinate gives the same density in log form."""
        for k1, k2 in PER_COORDINATE:
            with self.subTest(k1=k1, k2=k2):
                kde = gaussian_kde_multivariate(scaled(POINTS, k1, k2))
                for t in EVALUATION:
                    got = kde.log_pdf((math.ldexp(t[0], k1), math.ldexp(t[1], k2)))
                    want = math.log(reference_pdf(POINTS, t)) - (k1 + k2) * math.log(
                        2.0
                    )
                    self.assertLess(abs(got - want), 1e-11)

    def test_pdf_where_the_density_is_representable(self) -> None:
        """``pdf`` itself follows ``pdf_s(D t) s_1 s_2 = pdf_1(t)`` for mixed scales."""
        for k1, k2 in ((400, -400), (-250, -250), (300, 100), (0, 900), (-900, 0)):
            with self.subTest(k1=k1, k2=k2):
                kde = gaussian_kde_multivariate(scaled(POINTS, k1, k2))
                t = EVALUATION[1]
                got = kde.pdf((math.ldexp(t[0], k1), math.ldexp(t[1], k2)))
                self.assertLess(
                    _rel(got * math.ldexp(1.0, k1 + k2), reference_pdf(POINTS, t)),
                    1e-11,
                )

    def test_shift_of_each_coordinate(self) -> None:
        """Adding a large common offset to a coordinate does not change the density."""
        for shift in ((2.0**20, 0.0), (0.0, -(2.0**20)), (2.0**24, -(2.0**24))):
            with self.subTest(shift=shift):
                kde = gaussian_kde_multivariate(scaled(POINTS, 0, 0, shift))
                for t in EVALUATION:
                    moved = (t[0] + shift[0], t[1] + shift[1])
                    self.assertLess(
                        _rel(kde.pdf(moved), reference_pdf(POINTS, t)), 1e-9
                    )

    def test_bandwidth_matrix_scales_as_the_product_of_scales(self) -> None:
        """The kernel covariance is ``s_i s_j`` times its unit-scale entries."""
        unit = gaussian_kde_multivariate(POINTS).kernel_covariance
        for k1, k2 in ((300, -200), (-300, -300), (200, 200)):
            with self.subTest(k1=k1, k2=k2):
                kde = gaussian_kde_multivariate(scaled(POINTS, k1, k2))
                shifts = (k1, k2)
                for i in range(2):
                    for j in range(2):
                        want = math.ldexp(unit[i][j], shifts[i] + shifts[j])
                        self.assertLess(_rel(kde.kernel_covariance[i][j], want), 1e-11)
                        self.assertLess(
                            _rel(
                                kde.mixture_covariance[i][j],
                                math.ldexp(
                                    gaussian_kde_multivariate(
                                        POINTS
                                    ).mixture_covariance[i][j],
                                    shifts[i] + shifts[j],
                                ),
                            ),
                            1e-11,
                        )

    def test_mean_and_draws_are_in_data_units(self) -> None:
        """The mean is ``s`` times the unit mean and draws lie on the data scale."""
        unit = gaussian_kde_multivariate(POINTS)
        for k in (-900, 900):
            with self.subTest(k=k):
                kde = gaussian_kde_multivariate(scaled(POINTS, k, k))
                for got, want in zip(kde.mean, unit.mean, strict=True):
                    self.assertLess(_rel(got, math.ldexp(want, k)), 1e-12)
                draws = kde.draw(50, seed=5)
                spread = math.ldexp(10.0, k)
                self.assertTrue(all(abs(c) < spread for point in draws for c in point))

    def test_likelihood_selection_and_criterion_are_scale_free(self) -> None:
        """The factor is unchanged; the criterion shifts by -N (k1+k2) log 2."""
        unit = gaussian_kde_multivariate(POINTS, bandwidth="likelihood")
        for k1, k2 in ((-600, 600), (500, 500), (-400, -300)):
            with self.subTest(k1=k1, k2=k2):
                data = scaled(POINTS, k1, k2)
                kde = gaussian_kde_multivariate(data, bandwidth="likelihood")
                self.assertLess(_rel(kde.factor, unit.factor), 1e-9)
                got = multivariate_kde_loo_log_likelihood(data, 0.7)
                want = multivariate_kde_loo_log_likelihood(POINTS, 0.7) - len(
                    POINTS
                ) * (k1 + k2) * math.log(2.0)
                self.assertLess(abs(got - want), 1e-8)

    def test_density_beyond_the_largest_double_is_refused_by_name(self) -> None:
        """``pdf`` raises a named OverflowError where ``log_pdf`` is still finite."""
        kde = gaussian_kde_multivariate(scaled(POINTS, -600, -600))
        point = (math.ldexp(2.0, -600), math.ldexp(2.0, -600))
        self.assertGreater(kde.log_pdf(point), 710.0)
        with self.assertRaisesRegex(OverflowError, "largest double"):
            kde.pdf(point)

    def test_covariance_beyond_the_range_is_stored_as_infinity(self) -> None:
        """Entries above the largest double are ``inf``, those far below are zero."""
        kde = gaussian_kde_multivariate(scaled(POINTS, 600, -600))
        self.assertEqual(kde.covariance[0][0], math.inf)
        self.assertEqual(kde.covariance[1][1], 0.0)
        self.assertTrue(math.isfinite(kde.covariance[0][1]))
        self.assertEqual(kde.log_pdf((1.0, 1.0)), -math.inf)
        inside = (math.ldexp(2.0, 600), math.ldexp(2.0, -600))
        self.assertTrue(math.isfinite(kde.log_pdf(inside)))

    def test_truly_singular_points_are_still_refused(self) -> None:
        """Collinear or constant points are refused at any scale."""
        for k in (-900, 0, 900):
            with self.subTest(k=k):
                line = [
                    (math.ldexp(float(i), k), math.ldexp(2.0 * i, k)) for i in range(6)
                ]
                with self.assertRaisesRegex(ValueError, "singular"):
                    gaussian_kde_multivariate(line)
                flat = [(math.ldexp(float(i), k), math.ldexp(1.0, k)) for i in range(6)]
                with self.assertRaisesRegex(ValueError, "singular"):
                    gaussian_kde_multivariate(flat)


if __name__ == "__main__":
    unittest.main()
