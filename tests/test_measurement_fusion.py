"""Tests for fusion, the Kalman baseline and identifiability checks.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name; analytic values are compared at relative 1e-12 with the
formula recomputed here, stored values within half a unit of their last
digit. Monte Carlo runs are independent checks within their standard error,
never expected values.

References:
    [REF-JULIER-UHLMANN-1997], [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001],
    [REF-RAUE-ETAL-2009].

"""

from __future__ import annotations

import math
import unittest

from uncertis.measurement import (
    covariance_intersection,
    fisher_information,
    fuse_independent,
    identifiability_report,
    offset_intercept_jacobian,
    random_walk_riccati,
    random_walk_steady_state,
    simulate_random_walk_filter,
)

Matrix2 = tuple[tuple[float, float], tuple[float, float]]

P1: Matrix2 = ((1.0, 0.0), (0.0, 4.0))
P2: Matrix2 = ((4.0, 0.0), (0.0, 1.0))


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place, scaled for an exponent if present.

    References:
        [REF-JULIER-UHLMANN-1997]. No mathematical equation is evaluated.

    """
    mantissa, _, exponent = text.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


def inverse2(m: Matrix2) -> Matrix2:
    """Invert a 2 x 2 matrix in closed form.

    Args:
        m: Invertible 2 x 2 matrix.

    Returns:
        Its inverse.

    References:
        [REF-JULIER-UHLMANN-1997]. No mathematical equation is evaluated.

    """
    d = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    return ((m[1][1] / d, -m[0][1] / d), (-m[1][0] / d, m[0][0] / d))


class StoredMixin(unittest.TestCase):
    """Comparison of a computed value with a stored decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` agrees with ``text`` within half a unit.

        Args:
            actual: Computed value.
            text: Stored value as written.

        References:
            [REF-JULIER-UHLMANN-1997]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), f"{actual} vs {text}"
        )

    def assertRel(self, actual: float, expected: float) -> None:
        """Assert agreement at relative 1e-12.

        Args:
            actual: Computed value.
            expected: Recomputed analytic value.

        References:
            [REF-JULIER-UHLMANN-1997]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(abs(actual - expected), 1e-12 * abs(expected))


class CovarianceIntersectionTests(StoredMixin):
    """FX-11-COV-INTERSECTION and the weight search."""

    def test_fx_11_cov_intersection_trace(self) -> None:
        """FX-11-COV-INTERSECTION: w = 0.5, P = 1.6 I, independent 0.8 I."""
        ci = covariance_intersection((0.0, 0.0), P1, (1.0, 1.0), P2)
        self.assertLessEqual(abs(ci.weight - 0.5), 1e-12)
        self.assertRel(ci.covariance[0][0], 1.6)
        self.assertRel(ci.covariance[1][1], 1.6)
        self.assertLessEqual(abs(ci.covariance[0][1]), 1e-15)
        self.assertRel(ci.independent[0][0], 0.8)
        self.assertRel(ci.independent[1][1], 0.8)
        self.assertRel(ci.objective_value, 3.2)
        self.assertEqual(ci.objective, "trace")

    def test_fx_11_cov_intersection_logdet_symmetry(self) -> None:
        """FX-11-COV-INTERSECTION: the log-determinant also gives w = 0.5."""
        ci = covariance_intersection((0.0, 0.0), P1, (1.0, 1.0), P2, objective="logdet")
        self.assertLessEqual(abs(ci.weight - 0.5), 1e-12)
        self.assertRel(ci.objective_value, math.log(1.6 * 1.6))

    def test_fx_11_cov_intersection_mean_is_information_weighted(self) -> None:
        """FX-11-COV-INTERSECTION: x = P (w A x1 + (1 - w) B x2) recomputed."""
        x1, x2 = (2.0, -1.0), (3.0, 5.0)
        ci = covariance_intersection(x1, P1, x2, P2)
        for i, (a, b) in enumerate(((1.0, 0.25), (0.25, 1.0))):
            expected = 1.6 * (0.5 * a * x1[i] + 0.5 * b * x2[i])
            self.assertRel(ci.mean[i], expected)

    def test_fx_11_cov_intersection_twice_the_independent_claim(self) -> None:
        """FX-11-COV-INTERSECTION: CI variance is twice the independent one."""
        ci = covariance_intersection((0.0, 0.0), P1, (0.0, 0.0), P2)
        self.assertRel(ci.covariance[0][0] / ci.independent[0][0], 2.0)

    def test_fx_11_cov_intersection_weight_beats_grid(self) -> None:
        """FX-11-COV-INTERSECTION: an asymmetric case, root against a grid."""
        a: Matrix2 = ((2.0, 0.3), (0.3, 1.0))
        b: Matrix2 = ((0.5, -0.1), (-0.1, 3.0))
        ainv, binv = inverse2(a), inverse2(b)
        for objective in ("trace", "logdet"):
            ci = covariance_intersection(
                (0.0, 0.0), a, (0.0, 0.0), b, objective=objective
            )
            self.assertTrue(0.0 < ci.weight < 1.0)
            values = []
            for k in range(1001):
                w = k / 1000
                info: Matrix2 = (
                    (
                        w * ainv[0][0] + (1 - w) * binv[0][0],
                        w * ainv[0][1] + (1 - w) * binv[0][1],
                    ),
                    (
                        w * ainv[1][0] + (1 - w) * binv[1][0],
                        w * ainv[1][1] + (1 - w) * binv[1][1],
                    ),
                )
                p = inverse2(info)
                values.append(
                    p[0][0] + p[1][1]
                    if objective == "trace"
                    else math.log(p[0][0] * p[1][1] - p[0][1] * p[1][0])
                )
            self.assertLessEqual(ci.objective_value, min(values) + 1e-12)

    def test_identical_precision_gives_half_weight_and_precise_wins(self) -> None:
        """Equal scalars share the weight; a far tighter one takes all of it."""
        equal = covariance_intersection((0.0,), ((1.0,),), (1.0,), ((1.0,),))
        self.assertLessEqual(abs(equal.weight - 0.5), 1e-12)
        tight = covariance_intersection((0.0,), ((1e-3,),), (1.0,), ((1.0,),))
        self.assertEqual(tight.weight, 1.0)

    def test_invalid_inputs_are_refused(self) -> None:
        """Unknown objective, non-SPD and mismatched sizes raise."""
        with self.assertRaises(ValueError):
            covariance_intersection((0, 0), P1, (0, 0), P2, objective="det")
        with self.assertRaises(ValueError):
            covariance_intersection((0, 0), ((1.0, 2.0), (2.0, 1.0)), (0, 0), P2)
        with self.assertRaises(ValueError):
            covariance_intersection((0,), ((1.0,),), (0, 0), P2)


class IndependentFusionTests(StoredMixin):
    """Information-form fusion."""

    def test_fx_11_cov_intersection_independent_claim(self) -> None:
        """FX-11-COV-INTERSECTION: independent fusion claims 0.8 I."""
        fused = fuse_independent(((0.0, 0.0), (1.0, 1.0)), (P1, P2))
        self.assertRel(fused.covariance[0][0], 0.8)
        self.assertRel(fused.covariance[1][1], 0.8)
        self.assertEqual(fused.assumption, "independent")
        self.assertRel(fused.mean[0], 0.8 * 0.25)
        self.assertRel(fused.mean[1], 0.8 * 1.0)

    def test_scalar_inverse_variance_weighting(self) -> None:
        """Two scalars combine as 1/(1/a + 1/b), recomputed."""
        fused = fuse_independent(((1.0,), (3.0,)), (((2.0,),), ((6.0,),)))
        self.assertRel(fused.covariance[0][0], 1.0 / (1 / 2 + 1 / 6))
        self.assertRel(fused.mean[0], (1 / 2 * 1 + 1 / 6 * 3) / (1 / 2 + 1 / 6))

    def test_single_estimate_is_refused(self) -> None:
        """Fusion needs at least two estimates."""
        with self.assertRaises(ValueError):
            fuse_independent(((0.0, 0.0),), (P1,))


class KalmanBaselineTests(StoredMixin):
    """FX-11-KF-STEADY."""

    def test_fx_11_kf_steady_closed_form(self) -> None:
        """FX-11-KF-STEADY: closed form and stored 10-digit values."""
        q, r = 0.04, 1.0
        ss = random_walk_steady_state(q, r)
        prior = 0.5 * (q + math.sqrt(q * q + 4 * q * r))
        self.assertRel(ss.prior_variance, prior)
        self.assertLessEqual(
            abs(ss.prior_variance**2 - q * ss.prior_variance - q * r), 1e-15
        )
        self.assertStored(ss.prior_variance, "0.2209975124")
        self.assertStored(ss.gain, "0.1809975124")
        self.assertStored(ss.posterior_variance, "0.1809975124")
        # Gain and posterior variance coincide for r = 1: K = P+/(P+ + r).
        self.assertRel(ss.gain, ss.posterior_variance)
        self.assertEqual(ss.iterations, 0)

    def test_fx_11_kf_steady_roadmap_digits(self) -> None:
        """FX-11-KF-STEADY: the six-digit values of the roadmap text."""
        ss = random_walk_steady_state(0.04, 1.0)
        self.assertStored(ss.gain, "0.180998")
        self.assertStored(ss.posterior_variance, "0.180998")
        self.assertStored(ss.prior_variance, "0.221")

    def test_fx_11_kf_steady_riccati_agrees(self) -> None:
        """FX-11-KF-STEADY: the Riccati iteration reaches the closed form."""
        closed = random_walk_steady_state(0.04, 1.0)
        for start in (0.01, 1.0, 100.0):
            it = random_walk_riccati(0.04, 1.0, initial_variance=start)
            self.assertLessEqual(
                abs(it.posterior_variance - closed.posterior_variance), 1e-12
            )
            self.assertLessEqual(abs(it.gain - closed.gain), 1e-12)
            self.assertGreater(it.iterations, 1)

    def test_fx_11_kf_steady_simulated_filter(self) -> None:
        """FX-11-KF-STEADY: 200000 simulated steps agree within 4 MCSE."""
        sim = simulate_random_walk_filter(0.04, 1.0, 200000, seed=20261202)
        theory = 0.1809975124
        self.assertLessEqual(abs(sim.error_variance - theory), 4.0 * sim.standard_error)
        # The stored empirical value 0.1802 lies in the same band.
        self.assertLessEqual(abs(0.1802 - theory), 4.0 * sim.standard_error)
        self.assertEqual(sim.steps, 200000)

    def test_invalid_arguments_are_refused(self) -> None:
        """Non-positive variances, no convergence and short runs raise."""
        with self.assertRaises(ValueError):
            random_walk_steady_state(0.0, 1.0)
        with self.assertRaises(ValueError):
            random_walk_riccati(0.04, -1.0)
        with self.assertRaises(RuntimeError):
            random_walk_riccati(0.04, 1.0, max_iterations=2)
        with self.assertRaises(ValueError):
            simulate_random_walk_filter(0.04, 1.0, 10, seed=1, batches=50)


class IdentifiabilityTests(StoredMixin):
    """FX-11-OFFSET-CONFOUNDING."""

    def test_fx_11_offset_confounding_without_anchor(self) -> None:
        """FX-11-OFFSET-CONFOUNDING: 3.16228 and a zero singular value, rank 1."""
        rep = identifiability_report(offset_intercept_jacobian(5))
        self.assertStored(rep.singular_values[0], "3.16228")
        self.assertRel(rep.singular_values[0], math.sqrt(10.0))
        # The stored 1.57009e-16 is roundoff; the claim is zero at machine size.
        self.assertLessEqual(rep.singular_values[1], 1e-15)
        self.assertEqual(rep.rank, 1)
        self.assertFalse(rep.identifiable)
        self.assertEqual(rep.scope, "local")

    def test_fx_11_offset_confounding_null_direction(self) -> None:
        """FX-11-OFFSET-CONFOUNDING: null direction (1, -1)/sqrt 2."""
        rep = identifiability_report(offset_intercept_jacobian(5))
        self.assertEqual(len(rep.null_directions), 1)
        v = rep.null_directions[0]
        s = 1.0 / math.sqrt(2.0)
        self.assertStored(v[0], "0.707107")
        self.assertStored(v[1], "-0.707107")
        self.assertLessEqual(abs(v[0] - s), 1e-12)
        self.assertLessEqual(abs(v[1] + s), 1e-12)
        # Offset and intercept moved in opposite directions change no reading.
        for row in offset_intercept_jacobian(5):
            self.assertLessEqual(abs(row[0] * v[0] + row[1] * v[1]), 1e-12)

    def test_fx_11_offset_confounding_with_anchor(self) -> None:
        """FX-11-OFFSET-CONFOUNDING: 3.24422 and 0.689248, rank 2."""
        rep = identifiability_report(offset_intercept_jacobian(5, anchor=True))
        self.assertStored(rep.singular_values[0], "3.24422")
        self.assertStored(rep.singular_values[1], "0.689248")
        # Eigenvalues of J'J = [[5, 5], [5, 6]] in closed form.
        disc = math.sqrt(121.0 - 4.0 * 5.0)
        self.assertRel(rep.singular_values[0], math.sqrt((11.0 + disc) / 2.0))
        self.assertRel(rep.singular_values[1], math.sqrt((11.0 - disc) / 2.0))
        self.assertEqual(rep.rank, 2)
        self.assertTrue(rep.identifiable)
        self.assertEqual(rep.null_directions, ())

    def test_fx_11_offset_confounding_fisher_information(self) -> None:
        """FX-11-OFFSET-CONFOUNDING: J'J = [[5, 5], [5, 6]] with the anchor."""
        jac = offset_intercept_jacobian(5, anchor=True)
        self.assertEqual(fisher_information(jac), ((5.0, 5.0), (5.0, 6.0)))
        variances = (4.0, 1.0, 1.0, 1.0, 1.0, 0.25)
        cov = tuple(
            tuple(variances[i] if i == j else 0.0 for j in range(6)) for i in range(6)
        )
        info = fisher_information(jac, cov)
        self.assertRel(info[0][0], 1 / 4 + 4.0)
        self.assertRel(info[1][1], 1 / 4 + 4.0 + 4.0)

    def test_scales_and_whitening_keep_rank(self) -> None:
        """Column scaling and whitening change values, not the rank."""
        jac = offset_intercept_jacobian(5)
        rep = identifiability_report(jac, parameter_scales=(1000.0, 0.001))
        self.assertEqual(rep.rank, 1)
        cov = tuple(tuple(2.0 if i == j else 0.0 for j in range(5)) for i in range(5))
        white = identifiability_report(jac, cov)
        self.assertRel(white.singular_values[0], math.sqrt(10.0 / 2.0))
        self.assertEqual(white.rank, 1)

    def test_fewer_observations_than_parameters_has_null_space(self) -> None:
        """One reading of two parameters leaves a one-dimensional null space."""
        rep = identifiability_report(((1.0, 1.0),))
        self.assertEqual(rep.rank, 1)
        self.assertEqual(len(rep.null_directions), 1)

    def test_invalid_inputs_are_refused(self) -> None:
        """Bad scales, tolerances and sizes raise."""
        jac = offset_intercept_jacobian(3)
        with self.assertRaises(ValueError):
            identifiability_report(jac, parameter_scales=(1.0, -1.0))
        with self.assertRaises(ValueError):
            identifiability_report(jac, tolerance=1.5)
        with self.assertRaises(ValueError):
            identifiability_report(jac, ((1.0,),))
        with self.assertRaises(ValueError):
            offset_intercept_jacobian(0)


if __name__ == "__main__":
    unittest.main()
