"""Tests for integrated quantities and the peak of a sampled curve.

The roadmap stores no fixture for the integral or the peak of a curve, so the
expected numbers are analytic closed forms recomputed here at relative 1e-12
(trapezoid and Simpson variances from the weights written out by hand, the
parabolic vertex from the textbook uniform-grid formula, sensitivities by
central differences). FX-02-SHARED-REF supplies the stored covariance
``[[5, 4], [4, 5]]`` for the two-point integral. Monte Carlo runs and
coverage studies are independent checks with fixed seeds within a few Monte
Carlo standard errors, never expected values.

References:
    [EQ-MEAS-GUM-027], [EQ-MEAS-GUM-028], [EQ-MEAS-GUM-029],
    [REF-JCGM-100-2008], [REF-JCGM-102-2011].

"""

from __future__ import annotations

import math
import unittest

from probstat.uq import (
    functional_cross_covariance,
    functional_sample_covariance,
    integral_coverage_study,
    integral_of_curve,
    peak_coverage_study,
    peak_functional_covariance,
    peak_monte_carlo,
    peak_of_curve,
    simpson_weights,
    trapezoid_weights,
)

REL = 1e-12


def _ar(m: int, sigma: float, rho: float) -> list[list[float]]:
    """Return an AR(1)-type covariance ``sigma^2 rho^|i-j|``.

    References:
        [REF-JCGM-102-2011]. No mathematical equation is evaluated.

    """
    return [[sigma**2 * rho ** abs(i - j) for j in range(m)] for i in range(m)]


def _quad(u: list[float], s: list[list[float]], v: list[float]) -> float:
    """Return ``u^T S v`` by an explicit double loop.

    References:
        [REF-JCGM-100-2008, Section 5.2.2]. The bilinear form is evaluated.

    """
    return math.fsum(
        u[i] * s[i][j] * v[j] for i in range(len(u)) for j in range(len(v))
    )


class WeightsTests(unittest.TestCase):
    """Quadrature weights as linear functionals."""

    def test_trapezoid_weights_nonuniform_closed_form(self) -> None:
        """Analytic: ``w_j = (t_{j+1} - t_{j-1}) / 2``, half steps at the ends."""
        t = [0.0, 0.5, 1.5, 2.0, 4.0]
        w = trapezoid_weights(t)
        want = [0.25, 0.75, 0.75, 1.25, 1.0]
        for a, b in zip(w, want, strict=True):
            self.assertAlmostEqual(a, b, delta=REL)
        self.assertAlmostEqual(sum(w), t[-1] - t[0], delta=REL * 4)

    def test_simpson_weights_closed_form(self) -> None:
        """Analytic: ``(h/3)(1, 4, 2, 4, 1)`` with ``h = 0.5``."""
        w = simpson_weights([0.0, 0.5, 1.0, 1.5, 2.0])
        for a, b in zip(w, [1, 4, 2, 4, 1], strict=True):
            self.assertAlmostEqual(a, b * 0.5 / 3.0, delta=REL)

    def test_simpson_refuses_even_points_and_uneven_spacing(self) -> None:
        """Analytic: Simpson needs an even number of equal intervals."""
        with self.assertRaisesRegex(ValueError, "odd number of points"):
            simpson_weights([0.0, 1.0, 2.0, 3.0])
        with self.assertRaisesRegex(ValueError, "equally spaced"):
            simpson_weights([0.0, 1.0, 3.0])

    def test_integral_exactness_degrees(self) -> None:
        """Analytic: trapezoid is exact for lines, Simpson for cubics."""
        t = [0.0, 0.5, 1.0, 1.5, 2.0]
        line = [3.0 + 2.0 * x for x in t]
        self.assertAlmostEqual(
            integral_of_curve(t, line).value, 6.0 + 4.0, delta=REL * 10
        )
        cubic = [x**3 - x for x in t]
        simpson = integral_of_curve(t, cubic, rule="simpson").value
        self.assertAlmostEqual(simpson, 16.0 / 4.0 - 2.0, delta=REL * 10)
        trap = integral_of_curve(t, cubic).value
        self.assertGreater(abs(trap - simpson), 0.1)

    def test_unknown_rule_and_bad_inputs(self) -> None:
        """No equation: input validation."""
        with self.assertRaises(ValueError):
            integral_of_curve([0.0, 1.0], [1.0, 2.0], rule="midpoint")
        with self.assertRaises(ValueError):
            integral_of_curve([0.0, 0.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            integral_of_curve([0.0, 1.0], [1.0])
        with self.assertRaises(ValueError):
            integral_of_curve([0.0, 1.0], [1.0, 2.0], [[1.0, 0.5], [0.4, 1.0]])


class IntegralUncertaintyTests(unittest.TestCase):
    """Variance, cross-covariance and sample covariance of functionals."""

    def test_fx_02_shared_ref_two_point_integral(self) -> None:
        """FX-02-SHARED-REF: cov [[5, 4], [4, 5]] gives 4 * var_mean = 18."""
        q = integral_of_curve([0.0, 2.0], [1.0, 1.0], [[5.0, 4.0], [4.0, 5.0]])
        self.assertAlmostEqual(q.variance or 0.0, 4.0 * 4.5, delta=18 * REL)
        self.assertAlmostEqual(
            q.standard_uncertainty or 0.0, math.sqrt(18.0), delta=REL * 5
        )

    def test_independent_trapezoid_variance_closed_form(self) -> None:
        """Analytic: ``sigma^2 h^2 (m - 3/2)`` for iid noise on a uniform grid."""
        m, h, sigma = 7, 0.4, 0.3
        t = [h * i for i in range(m)]
        s = [[sigma**2 if i == j else 0.0 for j in range(m)] for i in range(m)]
        q = integral_of_curve(t, [0.0] * m, s)
        self.assertAlmostEqual(
            q.variance or 0.0, sigma**2 * h**2 * (m - 1.5), delta=REL * 0.01
        )

    def test_independent_simpson_variance_closed_form(self) -> None:
        """Analytic: ``sigma^2 (h/3)^2 (2 + 16 n_odd + 4 n_even_interior)``."""
        m, h, sigma = 9, 0.25, 0.2
        t = [h * i for i in range(m)]
        s = [[sigma**2 if i == j else 0.0 for j in range(m)] for i in range(m)]
        q = integral_of_curve(t, [0.0] * m, s, rule="simpson")
        # interior odd indices 1, 3, 5, 7 weigh 4; even 2, 4, 6 weigh 2.
        total = 2.0 + 16.0 * 4 + 4.0 * 3
        self.assertAlmostEqual(
            q.variance or 0.0, sigma**2 * (h / 3.0) ** 2 * total, delta=REL * 0.01
        )

    def test_correlated_variance_matches_double_loop(self) -> None:
        """Analytic: ``w^T S w`` against an explicit double loop, both rules."""
        t = [0.3 * i for i in range(9)]
        s = _ar(9, 0.2, 0.7)
        y = [math.sin(x) for x in t]
        for rule in ("trapezoid", "simpson"):
            q = integral_of_curve(t, y, s, rule=rule)
            w = list(q.weights)
            want = _quad(w, s, w)
            self.assertAlmostEqual(q.variance or 0.0, want, delta=want * REL)

    def test_correlation_changes_the_answer(self) -> None:
        """Analytic: positive correlation raises the integral variance."""
        t = [float(i) for i in range(6)]
        y = [1.0] * 6
        iid = integral_of_curve(t, y, _ar(6, 0.1, 0.0)).variance or 0.0
        corr = integral_of_curve(t, y, _ar(6, 0.1, 0.8)).variance or 0.0
        self.assertGreater(corr, 2.0 * iid)

    def test_cross_covariance_trapezoid_simpson(self) -> None:
        """Analytic: ``w_1^T S w_2`` is symmetric and reduces to the variance."""
        t = [0.5 * i for i in range(7)]
        s = _ar(7, 0.3, 0.6)
        w1 = list(trapezoid_weights(t))
        w2 = list(simpson_weights(t))
        c12 = functional_cross_covariance(w1, w2, s)
        c21 = functional_cross_covariance(w2, w1, s)
        self.assertAlmostEqual(c12, _quad(w1, s, w2), delta=abs(c12) * REL)
        self.assertAlmostEqual(c12, c21, delta=abs(c12) * REL)
        v1 = functional_cross_covariance(w1, w1, s)
        q = integral_of_curve(t, [0.0] * 7, s)
        self.assertAlmostEqual(v1, q.variance or 0.0, delta=v1 * REL)
        # Cauchy-Schwarz: |cov| <= sd1 sd2.
        v2 = functional_cross_covariance(w2, w2, s)
        self.assertLessEqual(abs(c12), math.sqrt(v1 * v2) * (1 + REL))

    def test_covariance_with_the_samples(self) -> None:
        """Analytic: ``cov(w^T y, y_j) = (S w)_j`` and ``w^T (S w)`` is var."""
        t = [0.5 * i for i in range(5)]
        s = _ar(5, 0.4, 0.5)
        w = list(trapezoid_weights(t))
        sw = functional_sample_covariance(w, s)
        for j in range(5):
            want = math.fsum(s[j][k] * w[k] for k in range(5))
            self.assertAlmostEqual(sw[j], want, delta=abs(want) * REL)
        self.assertAlmostEqual(
            math.fsum(a * b for a, b in zip(w, sw, strict=True)),
            _quad(w, s, w),
            delta=1e-12,
        )

    def test_indefinite_or_asymmetric_covariance_refused(self) -> None:
        """No equation: a covariance must be symmetric and semidefinite."""
        with self.assertRaises(ValueError):
            functional_cross_covariance(
                [1.0, 1.0], [1.0, 1.0], [[1.0, 2.0], [2.0, 1.0]]
            )
        with self.assertRaises(ValueError):
            functional_cross_covariance([1.0, 1.0], [1.0], [[1.0, 0.0], [0.0, 1.0]])

    def test_monte_carlo_agrees_with_integral_variance(self) -> None:
        """Independent check: seeded coverage of a cubic's exact integral."""
        t = [float(i) for i in range(9)]
        s = _ar(9, 0.4, 0.5)
        res = integral_coverage_study(
            t, lambda x: x**3 - 2 * x, 960.0, s, replications=3000, seed=5
        )
        self.assertEqual(res.evaluated, 3000)
        self.assertLess(abs(res.z), 4.0)


def _uniform_vertex(h: float, ym: float, y0: float, yp: float) -> tuple[float, float]:
    """Return the vertex offset and value for three equally spaced samples.

    References:
        [EQ-MEAS-GUM-028]. The textbook vertex formula is evaluated.

    """
    den = ym - 2.0 * y0 + yp
    return h * (ym - yp) / (2.0 * den), y0 - (yp - ym) ** 2 / (8.0 * den)


class PeakTests(unittest.TestCase):
    """Parabolic peak, flags and first-order uncertainty."""

    def test_exact_parabola_is_recovered(self) -> None:
        """Analytic: a parabola on a nonuniform grid gives its own vertex."""
        t = [0.0, 1.0, 2.5, 3.0, 4.5, 6.0]
        f = lambda x: 7.0 - 0.8 * (x - 2.7) ** 2  # noqa: E731
        pk = peak_of_curve(t, [f(x) for x in t])
        self.assertEqual(pk.index, 2)
        self.assertTrue(pk.interpolated)
        self.assertAlmostEqual(pk.time, 2.7, delta=REL * 10)
        self.assertAlmostEqual(pk.value, 7.0, delta=REL * 10)

    def test_uniform_grid_matches_textbook_vertex(self) -> None:
        """Analytic: ``h (y- - y+) / (2 (y- - 2 y0 + y+))`` on a uniform grid."""
        t = [0.0, 0.5, 1.0, 1.5, 2.0]
        y = [1.0, 2.7, 3.1, 2.2, 0.4]
        pk = peak_of_curve(t, y)
        off, val = _uniform_vertex(0.5, 2.7, 3.1, 2.2)
        self.assertEqual(pk.index, 2)
        self.assertAlmostEqual(pk.time, 1.0 + off, delta=REL * 10)
        self.assertAlmostEqual(pk.value, val, delta=REL * 10)
        self.assertEqual(pk.sample_max, 3.1)
        self.assertEqual(pk.flags, ())

    def test_sensitivities_match_central_differences(self) -> None:
        """Derived here: gradients agree with central differences (nonuniform)."""
        t = [0.0, 1.0, 1.7, 3.0]
        y = [1.0, 2.9, 3.4, 2.0]
        pk = peak_of_curve(t, y, _ar(4, 0.1, 0.3))
        assert pk.sensitivities is not None
        self.assertEqual(pk.index, 2)
        eps = 1e-6
        for pos in range(3):
            lo = list(y)
            hi = list(y)
            lo[1 + pos] -= eps
            hi[1 + pos] += eps
            a = peak_of_curve(t, lo)
            b = peak_of_curve(t, hi)
            self.assertAlmostEqual(
                pk.sensitivities[0][pos], (b.time - a.time) / (2 * eps), delta=1e-6
            )
            self.assertAlmostEqual(
                pk.sensitivities[1][pos], (b.value - a.value) / (2 * eps), delta=1e-6
            )

    def test_uncertainty_is_g_s_gt_with_closed_form_iid(self) -> None:
        """Analytic: iid noise on a uniform grid gives closed-form variances."""
        h, sigma = 1.0, 0.05
        t = [h * i for i in range(5)]
        y = [3.0, 5.5, 6.0, 4.5, 2.0]
        s = [[sigma**2 if i == j else 0.0 for j in range(5)] for i in range(5)]
        pk = peak_of_curve(t, y, s)
        ym, y0, yp = y[1], y[2], y[3]
        den = ym - 2 * y0 + yp
        # s* = h (ym - yp) / (2 den): partials by hand.
        d_ym = h / 2 * (den - (ym - yp)) / den**2
        d_y0 = h / 2 * (2 * (ym - yp)) / den**2
        d_yp = h / 2 * (-den - (ym - yp)) / den**2
        var_t = sigma**2 * (d_ym**2 + d_y0**2 + d_yp**2)
        self.assertAlmostEqual(
            pk.time_uncertainty or 0.0, math.sqrt(var_t), delta=math.sqrt(var_t) * 1e-10
        )
        # p* = y0 - (yp - ym)^2 / (8 den).
        n = yp - ym
        p_ym = n / (4 * den) + n * n / (8 * den**2)
        p_y0 = 1 - n * n / (4 * den**2)
        p_yp = -n / (4 * den) + n * n / (8 * den**2)
        var_p = sigma**2 * (p_ym**2 + p_y0**2 + p_yp**2)
        self.assertAlmostEqual(
            pk.value_uncertainty or 0.0,
            math.sqrt(var_p),
            delta=math.sqrt(var_p) * 1e-10,
        )
        assert pk.covariance is not None
        self.assertAlmostEqual(
            pk.covariance[0][1],
            sigma**2 * (d_ym * p_ym + d_y0 * p_y0 + d_yp * p_yp),
            delta=1e-12,
        )

    def test_symmetric_peak_has_zero_time_sensitivity_to_the_centre(self) -> None:
        """Analytic: a symmetric triplet has ``dt*/dy0 = 0`` and ``dp*/dy0``."""
        pk = peak_of_curve([0.0, 1.0, 2.0], [1.0, 3.0, 1.0])
        assert pk.sensitivities is not None
        self.assertAlmostEqual(pk.time, 1.0, delta=REL)
        self.assertAlmostEqual(pk.value, 3.0, delta=REL)
        self.assertAlmostEqual(pk.sensitivities[0][1], 0.0, delta=REL)
        # dp*/dy0 = 1 - n^2/(4 den^2) = 1 since n = 0; dp*/dy_pm = 0 too.
        self.assertAlmostEqual(pk.sensitivities[1][1], 1.0, delta=REL)
        self.assertAlmostEqual(pk.sensitivities[1][0], 0.0, delta=REL)

    def test_tie_is_flagged_and_interpolation_refused(self) -> None:
        """Analytic: two equal maxima leave the peak time unidentified."""
        pk = peak_of_curve([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 3.0, 1.0])
        self.assertIn("tie", pk.flags)
        self.assertEqual(pk.tie_indices, (1, 2))
        self.assertFalse(pk.interpolated)
        self.assertIn("not identified", pk.reason or "")
        self.assertEqual(pk.time, 1.0)

    def test_tie_tolerance_creates_a_tie(self) -> None:
        """Analytic: a near-equal maximum is a tie only inside ``tie_tol``."""
        t = [0.0, 1.0, 2.0, 3.0]
        y = [1.0, 3.0, 2.95, 1.0]
        self.assertTrue(peak_of_curve(t, y).interpolated)
        self.assertIn("tie", peak_of_curve(t, y, tie_tol=0.1).flags)

    def test_boundary_peak_is_flagged(self) -> None:
        """Analytic: a maximum at either end is not interpolated."""
        for y, k in (([3.0, 2.0, 1.0], 0), ([1.0, 2.0, 3.0], 2)):
            pk = peak_of_curve([0.0, 1.0, 2.0], y)
            self.assertEqual(pk.index, k)
            self.assertIn("boundary", pk.flags)
            self.assertFalse(pk.interpolated)
            self.assertIn("end of the record", pk.reason or "")
            self.assertEqual(pk.value, 3.0)

    def test_non_concave_triplet_is_refused(self) -> None:
        """Analytic: a chosen valley or a flat triplet has no parabola maximum."""
        valley = peak_of_curve([0.0, 1.0, 2.0], [3.0, 1.0, 2.0], index=1)
        self.assertIn("non_concave", valley.flags)
        self.assertIn("not concave", valley.reason or "")
        flat = peak_of_curve([0.0, 1.0, 2.0, 3.0], [2.0, 2.0, 2.0, 2.0], index=1)
        self.assertIn("non_concave", flat.flags)
        self.assertIn("tie", flat.flags)
        self.assertFalse(flat.interpolated)

    def test_refused_peak_still_gives_sample_maximum_uncertainty(self) -> None:
        """Analytic: the sample maximum carries ``sqrt(S_kk)``."""
        s = _ar(3, 0.2, 0.5)
        pk = peak_of_curve([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], s)
        self.assertAlmostEqual(pk.value_uncertainty or 0.0, 0.2, delta=REL)
        self.assertIsNone(pk.time_uncertainty)

    def test_peak_integral_cross_covariance(self) -> None:
        """Derived here: ``cov(p*, w^T y) = g^T (S w)`` against central steps."""
        t = [0.0, 1.0, 2.0, 3.0, 4.0]
        y = [1.0, 3.0, 4.2, 3.1, 0.8]
        s = _ar(5, 0.2, 0.6)
        w = list(trapezoid_weights(t))
        pk = peak_of_curve(t, y, s)
        c_t, c_p = peak_functional_covariance(pk, w, s)
        assert pk.sensitivities is not None
        sw = functional_sample_covariance(w, s)
        want_t = math.fsum(pk.sensitivities[0][i] * sw[1 + i] for i in range(3))
        want_p = math.fsum(pk.sensitivities[1][i] * sw[1 + i] for i in range(3))
        self.assertAlmostEqual(c_t, want_t, delta=1e-14)
        self.assertAlmostEqual(c_p, want_p, delta=1e-14)
        # Central-difference route: first-order covariance of the pair
        # (p*, w^T y) from the full Jacobian and S.
        eps = 1e-6
        row_p = []
        for j in range(5):
            lo = list(y)
            hi = list(y)
            lo[j] -= eps
            hi[j] += eps
            row_p.append(
                (peak_of_curve(t, hi).value - peak_of_curve(t, lo).value) / (2 * eps)
            )
        self.assertAlmostEqual(c_p, _quad(row_p, s, w), delta=1e-6)
        refused = peak_of_curve([0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            peak_functional_covariance(refused, [1.0, 1.0, 1.0], _ar(3, 1.0, 0.0))

    def test_invalid_inputs(self) -> None:
        """No equation: input validation."""
        with self.assertRaises(ValueError):
            peak_of_curve([0.0, 1.0, 2.0], [1.0, 2.0, 1.0], index=3)
        with self.assertRaises(ValueError):
            peak_of_curve([0.0, 1.0, 2.0], [1.0, 2.0, 1.0], tie_tol=-1.0)
        with self.assertRaises(ValueError):
            peak_of_curve([0.0, 1.0, 2.0], [1.0, math.nan, 1.0])


class PeakSimulationTests(unittest.TestCase):
    """Monte Carlo and coverage checks on a known parabola."""

    def setUp(self) -> None:
        """Set up a parabola with peak 10 at 3.7 sampled on 0..8.

        References:
            [EQ-MEAS-GUM-029]. No mathematical equation is evaluated.

        """
        self.t = [float(i) for i in range(9)]
        self.f = lambda x: 10.0 - 0.5 * (x - 3.7) ** 2  # noqa: E731
        self.y = [self.f(x) for x in self.t]

    def test_monte_carlo_agrees_for_small_noise(self) -> None:
        """Independent check: MC standard deviations match first order."""
        s = _ar(9, 0.05, 0.5)
        pk = peak_of_curve(self.t, self.y, s)
        mc = peak_monte_carlo(self.t, self.y, s, draws=20000, seed=3)
        self.assertEqual(mc.n_refused, 0)
        self.assertEqual(mc.index_changed_fraction, 0.0)
        # 4 standard errors of an sd: sd / sqrt(2 N) each.
        for got, want in (
            (mc.time_sd, pk.time_uncertainty),
            (mc.value_sd, pk.value_uncertainty),
        ):
            assert want is not None
            self.assertLess(
                abs(got - want), 4.0 * want / math.sqrt(2 * 20000) + 0.01 * want
            )
        # the vertex is nonlinear in the samples: a second-order bias of a
        # few hundredths of u(t*) is expected and is not a Monte Carlo error.
        self.assertLess(abs(mc.time_mean - 3.7), 0.1 * (pk.time_uncertainty or 0.0))

    def test_monte_carlo_reveals_a_moving_maximum(self) -> None:
        """Independent check: large noise moves the selected index."""
        s = _ar(9, 0.4, 0.5)
        pk = peak_of_curve(self.t, self.y, s)
        mc = peak_monte_carlo(self.t, self.y, s, draws=20000, seed=3)
        self.assertGreater(mc.index_changed_fraction, 0.2)
        self.assertEqual(mc.n_interpolated + mc.n_refused, mc.draws)
        # first-order sd is conditional on the index and differs visibly.
        assert pk.time_uncertainty is not None
        self.assertGreater(abs(mc.time_sd - pk.time_uncertainty), 0.01)

    def test_coverage_of_peak_time_and_value(self) -> None:
        """Independent check: seeded 95 % intervals cover the exact peak."""
        s = _ar(9, 0.05, 0.5)
        ct, cv = peak_coverage_study(
            self.t, self.f, 3.7, 10.0, s, replications=3000, seed=5
        )
        self.assertEqual(ct.evaluated, 3000)
        self.assertLess(abs(ct.z), 4.0)
        self.assertLess(abs(cv.z), 4.0)
        self.assertEqual((ct.truth, cv.truth), (3.7, 10.0))

    def test_bad_study_arguments(self) -> None:
        """No equation: input validation."""
        s = _ar(9, 0.05, 0.5)
        with self.assertRaises(ValueError):
            peak_coverage_study(self.t, self.f, 3.7, 10.0, s, level=1.0)
        with self.assertRaises(ValueError):
            peak_monte_carlo(self.t, self.y, s, draws=1)


if __name__ == "__main__":
    unittest.main()
