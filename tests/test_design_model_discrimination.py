"""Tests for measurement-aware model discrimination (experimental, ADR-0163).

The expected values are closed forms recomputed in the test (Gaussian KL,
the weighted-least-squares T criterion on a small grid, the Sherman-Morrison
form of a shared offset, code probabilities from the normal CDF); Monte
Carlo is used only as an independent check within four standard errors with
a fixed seed.

References:
    [REF-COVER-THOMAS-2006], [REF-ATKINSON-DONEV-TOBIAS-2007],
    [REF-LINDLEY-1956].

"""

from __future__ import annotations

import math
import unittest
from itertools import combinations_with_replacement
from statistics import NormalDist

from uncertis.measurement.design import (
    DiscriminationModel,
    best_discriminating_design,
    constant_shift_divergence,
    discrimination_score,
    gaussian_selection_probability,
    predictive_law,
    quantized_discrimination,
    simulate_correct_selection,
    t_criterion,
)


def zeros(size: int) -> tuple[tuple[float, ...], ...]:
    """Return the zero covariance of known parameters.

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007]. No mathematical equation is evaluated.

    """
    return tuple(tuple(0.0 for _ in range(size)) for _ in range(size))


def known(name: str, mean_fn):  # type: ignore[no-untyped-def]
    """Return a model with a known mean function ``eta(x)``.

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007]. No mathematical equation is evaluated.

    """
    return DiscriminationModel(name, lambda x: (mean_fn(x),), (1.0,), zeros(1))


def square_law(x: float) -> float:
    """Return ``x^2``.

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007]. Evaluates ``x^2``.

    """
    return x * x


def line_features(x: float) -> tuple[float, float]:
    """Return the features ``(1, x)`` of a straight line.

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007]. No mathematical equation is evaluated.

    """
    return (1.0, x)


class TCriterionTests(unittest.TestCase):
    """EQ-MEAS-DISC-002 on small grids where the fit is known by hand."""

    def test_three_point_grid_closed_form(self) -> None:
        """Line against x^2 on {-1, 0, 1}: fit (2/3, 0), T = 2/9."""
        t = t_criterion(square_law, line_features, [-1, 0, 1], 1.0)
        self.assertAlmostEqual(t.value, 2.0 / 9.0, delta=2.0 / 9.0 * 1e-12)
        self.assertAlmostEqual(t.parameters[0], 2.0 / 3.0, delta=1e-12)
        self.assertAlmostEqual(t.parameters[1], 0.0, delta=1e-12)
        self.assertAlmostEqual(t.residuals[1], -2.0 / 3.0, delta=1e-12)

    def test_four_point_grid_closed_form(self) -> None:
        """On {-1, -1/3, 1/3, 1} the fit is the mean 5/9 and T = 16/81."""
        t = t_criterion(square_law, line_features, [-1, -1 / 3, 1 / 3, 1], 1.0)
        self.assertAlmostEqual(t.value, 16.0 / 81.0, delta=16.0 / 81.0 * 1e-12)
        self.assertAlmostEqual(t.parameters[0], 5.0 / 9.0, delta=1e-12)

    def test_noise_scales_inversely_with_variance(self) -> None:
        """Doubling the noise standard deviation divides T by four."""
        a = t_criterion(square_law, line_features, [-1, 0, 1], 1.0).value
        b = t_criterion(square_law, line_features, [-1, 0, 1], 2.0).value
        self.assertAlmostEqual(b, a / 4.0, delta=a * 1e-12)

    def test_two_distinct_points_cannot_discriminate(self) -> None:
        """A line interpolates two points of x^2 exactly, so T is zero."""
        t = t_criterion(square_law, line_features, [-1, 0, 0], 1.0)
        self.assertAlmostEqual(t.value, 0.0, delta=1e-12)

    def test_weights(self) -> None:
        """Unequal weights recompute from the weighted normal equations."""
        w = (0.5, 0.25, 0.25)
        t = t_criterion(square_law, line_features, [-1, 0, 1], 1.0, weights=w)
        # Weighted normal equations by hand: with points -1, 0, 1.
        s0, s1, s2 = 1.0, 0.25 - 0.5, 0.5 + 0.25  # sum w, w x, w x^2
        r0, r1 = 0.5 * 1.0 + 0.0 + 0.25 * 1.0, -0.5 * 1.0 + 0.25 * 1.0
        det = s0 * s2 - s1 * s1
        a = (r0 * s2 - r1 * s1) / det
        b = (s0 * r1 - s1 * r0) / det
        expected = sum(
            wi * (x * x - a - b * x) ** 2 for wi, x in zip(w, (-1, 0, 1), strict=True)
        )
        self.assertAlmostEqual(t.value, expected, delta=expected * 1e-12)

    def test_refuses_unidentified_rival(self) -> None:
        """A rival that is not identifiable at the points is refused."""
        with self.assertRaises(ValueError):
            t_criterion(square_law, line_features, [0.5, 0.5], 1.0)
        with self.assertRaises(ValueError):
            t_criterion(square_law, line_features, [-1, 0, 1], 1.0, weights=(0.5, 0.5))

    def test_t_is_the_divergence_to_the_best_rival(self) -> None:
        """KL(truth || best line) = n T / 2, through the predictive laws."""
        pts = [-1.0, 0.0, 1.0]
        t = t_criterion(square_law, line_features, pts, 1.0)
        truth = known("quadratic", square_law)
        rival = DiscriminationModel("line", line_features, t.parameters, zeros(2))
        score = discrimination_score(truth, rival, pts, 1.0)
        expected = len(pts) * t.value / 2.0
        self.assertAlmostEqual(score.kl_ab, expected, delta=expected * 1e-12)
        self.assertAlmostEqual(score.kl_ab, 1.0 / 3.0, delta=1e-12)


class KlCriterionTests(unittest.TestCase):
    """EQ-MEAS-DISC-001: expected KL on the predictive laws."""

    def test_known_means_equal_noise(self) -> None:
        """Equal covariances give ``sum (eta_a - eta_b)^2 / (2 s^2)``."""
        a = known("a", square_law)
        b = known("b", lambda x: x)
        pts = [-1.0, 0.5, 1.0]
        score = discrimination_score(a, b, pts, 0.5)
        expected = sum((x * x - x) ** 2 for x in pts) / (2 * 0.25)
        self.assertAlmostEqual(score.kl_ab, expected, delta=expected * 1e-12)
        self.assertAlmostEqual(score.kl_ba, expected, delta=expected * 1e-12)

    def test_one_reading_unequal_variances(self) -> None:
        """One reading, prior variances differ: the univariate KL formula."""
        a = DiscriminationModel("a", lambda x: (1.0,), (0.0,), ((4.0,),))
        b = DiscriminationModel("b", lambda x: (1.0,), (1.0,), ((1.0,),))
        s = 0.5
        score = discrimination_score(a, b, [0.0], s)
        v0, v1 = 4.0 + s * s, 1.0 + s * s
        expected = 0.5 * math.log(v1 / v0) + (v0 + 1.0) / (2.0 * v1) - 0.5
        self.assertAlmostEqual(score.kl_ab, expected, delta=expected * 1e-12)
        back = 0.5 * math.log(v0 / v1) + (v1 + 1.0) / (2.0 * v0) - 0.5
        self.assertAlmostEqual(score.kl_ba, back, delta=back * 1e-12)
        self.assertAlmostEqual(score.symmetric, 0.5 * (expected + back), delta=1e-12)

    def test_predictive_covariance(self) -> None:
        """The covariance is ``F S F' + R + tau^2 1 1'``."""
        m = DiscriminationModel(
            "m", line_features, (0.0, 0.0), ((1.0, 0.0), (0.0, 2.0))
        )
        law = predictive_law(m, [0.0, 2.0], [0.5, 1.0], shared_offset_sd=3.0)
        self.assertEqual(law.mean, (0.0, 0.0))
        self.assertAlmostEqual(law.covariance[0][0], 1.0 + 0.25 + 9.0, delta=1e-12)
        self.assertAlmostEqual(law.covariance[0][1], 1.0 + 9.0, delta=1e-12)
        self.assertAlmostEqual(law.covariance[1][1], 1.0 + 8.0 + 1.0 + 9.0, delta=1e-12)

    def test_invalid_inputs(self) -> None:
        """Bad noise, offset, features and priors are refused."""
        m = known("m", square_law)
        with self.assertRaises(ValueError):
            predictive_law(m, [0.0], 0.0)
        with self.assertRaises(ValueError):
            predictive_law(m, [0.0], 1.0, shared_offset_sd=-1.0)
        with self.assertRaises(ValueError):
            predictive_law(m, [], 1.0)
        with self.assertRaises(ValueError):
            predictive_law(m, [0.0, 1.0], [1.0])
        bad = DiscriminationModel("bad", line_features, (0.0,), ((1.0,),))
        with self.assertRaises(ValueError):
            predictive_law(bad, [0.0], 1.0)
        with self.assertRaises(ValueError):
            DiscriminationModel("neg", line_features, (0.0,), ((-1.0,),))
        with self.assertRaises(ValueError):
            DiscriminationModel(
                "asym", line_features, (0.0, 0.0), ((1.0, 1.0), (0.0, 1.0))
            )


class SharedOffsetTests(unittest.TestCase):
    """EQ-MEAS-DISC-003: a shared offset saturates the discrimination."""

    def test_constant_shift_matches_matrix_form(self) -> None:
        """The closed form equals the multivariate KL of the predictive laws."""
        a = known("a", lambda x: 0.0)
        b = known("b", lambda x: 1.5)
        for n in (1, 3, 8):
            score = discrimination_score(a, b, [0.0] * n, 0.7, shared_offset_sd=0.4)
            expected = constant_shift_divergence(1.5, n, 0.7, 0.4)
            self.assertAlmostEqual(
                score.kl_ab, expected, delta=expected * 1e-10, msg=f"n={n}"
            )
            self.assertAlmostEqual(score.kl_ba, expected, delta=expected * 1e-10)

    def test_saturation_limit(self) -> None:
        """The divergence is bounded by ``delta^2 / (2 tau^2)`` and approaches it."""
        delta, s, tau = 1.0, 1.0, 0.5
        limit = delta * delta / (2.0 * tau * tau)
        values = [
            constant_shift_divergence(delta, n, s, tau) for n in (1, 10, 100, 10**6)
        ]
        self.assertTrue(all(a < b for a, b in zip(values, values[1:], strict=False)))
        self.assertLess(values[-1], limit)
        self.assertAlmostEqual(values[-1], limit, delta=limit * 1e-5)
        no_offset = constant_shift_divergence(delta, 100, s, 0.0)
        self.assertAlmostEqual(no_offset, 100 * delta * delta / (2 * s * s), delta=1e-9)

    def test_offset_changes_the_preferred_design(self) -> None:
        """An offset moves the best design from the widest gap to a mixed one.

        Without an offset the best design repeats the largest gap; with a
        large one it mixes points whose gaps nearly cancel (exhaustive search
        against the Sherman-Morrison form).
        """
        a = known("a", square_law)
        b = known("b", lambda x: x)
        grid = [-1.0, -0.5, 0.0, 0.5, 1.0]
        gap = {x: x * x - x for x in grid}

        def closed_form(pts: tuple[float, ...], tau: float) -> float:
            """Return ``1/2 d'(s^2 I + tau^2 11')^-1 d`` with ``s = 1``.

            References:
                [EQ-MEAS-DISC-003]. Sherman-Morrison inverse.

            """
            d = [gap[x] for x in pts]
            n = len(d)
            quad = sum(v * v for v in d) - tau * tau * sum(d) ** 2 / (
                1.0 + n * tau * tau
            )
            return 0.5 * quad

        for tau, expected_points in ((0.0, (-1.0, -1.0)), (3.0, (-1.0, 0.5))):
            found = best_discriminating_design(
                a, b, grid, 2, 1.0, shared_offset_sd=tau, criterion="ab"
            )
            brute = max(
                combinations_with_replacement(grid, 2),
                key=lambda pts, tau=tau: closed_form(pts, tau),
            )
            self.assertEqual(found.points, expected_points, msg=f"tau={tau}")
            self.assertEqual(found.points, brute)
            self.assertAlmostEqual(
                found.value,
                closed_form(brute, tau),
                delta=closed_form(brute, tau) * 1e-10,
            )
        self.assertEqual(found.n_evaluated, 15)


class DesignSearchTests(unittest.TestCase):
    """The exact search over multisets of candidates."""

    def test_repeats_the_widest_gap(self) -> None:
        """Known means: all runs go to the point with the largest gap."""
        a = known("a", square_law)
        b = known("b", lambda x: x)
        grid = [-1.0, -0.5, 0.0, 0.5, 1.0]
        result = best_discriminating_design(a, b, grid, 3, 1.0)
        self.assertEqual(result.points, (-1.0, -1.0, -1.0))
        self.assertAlmostEqual(result.value, 3 * 4 / 2.0, delta=1e-12)
        self.assertEqual(result.n_evaluated, math.comb(7, 3))

    def test_refusals(self) -> None:
        """Duplicates, zero runs, a bad criterion and huge searches are refused."""
        a = known("a", square_law)
        b = known("b", lambda x: x)
        with self.assertRaises(ValueError):
            best_discriminating_design(a, b, [0.0, 0.0], 1, 1.0)
        with self.assertRaises(ValueError):
            best_discriminating_design(a, b, [0.0, 1.0], 0, 1.0)
        with self.assertRaises(ValueError):
            best_discriminating_design(a, b, [0.0, 1.0], 1, 1.0, criterion="x")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            best_discriminating_design(a, b, [0.0, 1.0], 5, 1.0, max_designs=3)


class SelectionTests(unittest.TestCase):
    """EQ-MEAS-DISC-005: probability of correct selection."""

    def test_closed_form_equal_covariance(self) -> None:
        """``Phi(d / 2)`` with ``d^2`` the squared Mahalanobis distance."""
        p = gaussian_selection_probability(
            (0.0, 0.0), (3.0, 4.0), ((1.0, 0.0), (0.0, 1.0))
        )
        self.assertAlmostEqual(p, NormalDist().cdf(2.5), delta=1e-12)
        self.assertGreaterEqual(
            gaussian_selection_probability((0.0,), (0.0,), ((1.0,),)), 0.5
        )

    def test_simulation_within_mcse(self) -> None:
        """x^2 against x at {-1, 0, 1}: ``d^2 = 2`` and P = Phi(sqrt(2) / 2)."""
        a = known("a", square_law)
        b = known("b", lambda x: 0.0)
        est = simulate_correct_selection(
            a, b, [-1.0, 0.0, 1.0], 1.0, n_simulations=3000, seed=20261202
        )
        exact = NormalDist().cdf(math.sqrt(2.0) / 2.0)
        self.assertLess(abs(est.probability - exact), 4.0 * est.mcse)
        self.assertGreater(est.mcse, 0.0)
        again = simulate_correct_selection(
            a, b, [-1.0, 0.0, 1.0], 1.0, n_simulations=3000, seed=20261202
        )
        self.assertEqual(again, est)

    def test_shared_offset_reduces_selection(self) -> None:
        """A constant shift with a shared offset: ``Phi(sqrt(KL / 2))`` falls."""
        a = known("a", lambda x: 0.0)
        b = known("b", lambda x: 1.0)
        pts = [0.0] * 4
        values = []
        for tau in (0.0, 1.0):
            kl = constant_shift_divergence(1.0, 4, 1.0, tau)
            exact = NormalDist().cdf(math.sqrt(kl / 2.0))
            est = simulate_correct_selection(
                a, b, pts, 1.0, shared_offset_sd=tau, n_simulations=3000, seed=7
            )
            self.assertLess(
                abs(est.probability - exact), 4.0 * est.mcse, msg=f"tau={tau}"
            )
            values.append(exact)
        self.assertGreater(values[0], values[1] + 0.1)

    def test_simulation_refusals(self) -> None:
        """At least one replication is required."""
        a = known("a", square_law)
        with self.assertRaises(ValueError):
            simulate_correct_selection(a, a, [0.0], 1.0, n_simulations=0)


class QuantizationTests(unittest.TestCase):
    """EQ-MEAS-DISC-004: quantization reduces discriminability."""

    @staticmethod
    def direct(mu_a: float, mu_b: float, h: float) -> tuple[float, float]:
        """Return the code KL and selection probability from the normal CDF.

        References:
            [EQ-MEAS-DISC-004]. Sums over the codes of a unit-variance reading.

        """
        cdf = NormalDist().cdf
        kl, best = 0.0, 0.0
        for k in range(-40, 41):
            lo, hi = (k - 0.5) * h, (k + 0.5) * h
            pa = cdf(hi - mu_a) - cdf(lo - mu_a)
            pb = cdf(hi - mu_b) - cdf(lo - mu_b)
            if pa > 0.0 and pb > 0.0:
                kl += pa * math.log(pa / pb)
            best += max(pa, pb)
        return kl, 0.5 * best

    def test_matches_direct_sum(self) -> None:
        """The code divergence and selection probability match a plain sum."""
        for h in (1.0, 0.5, 2.0):
            q = quantized_discrimination(0.0, 1.0, 1.0, h)
            kl, p = self.direct(0.0, 1.0, h)
            self.assertAlmostEqual(q.quantized_kl_ab, kl, delta=kl * 1e-9, msg=f"h={h}")
            self.assertAlmostEqual(q.quantized_correct_selection, p, delta=1e-9)

    def test_data_processing_and_limits(self) -> None:
        """Codes never gain information and the loss vanishes with the step."""
        steps = (4.0, 2.0, 1.0, 0.25, 0.01)
        retained = [
            quantized_discrimination(0.0, 1.0, 1.0, h).retained_fraction for h in steps
        ]
        self.assertTrue(all(r < 1.0 for r in retained))
        self.assertTrue(
            all(a < b for a, b in zip(retained, retained[1:], strict=False))
        )
        self.assertGreater(retained[-1], 0.9999)
        q = quantized_discrimination(0.0, 1.0, 1.0, 2.0)
        self.assertLess(q.quantized_kl_ab, q.analog_kl)
        self.assertLessEqual(
            q.quantized_correct_selection, q.analog_correct_selection + 1e-12
        )

    def test_boundary_at_the_decision_point(self) -> None:
        """With a code edge at the midpoint the Bayes rule loses nothing."""
        q = quantized_discrimination(0.0, 1.0, 1.0, 1.0)
        self.assertAlmostEqual(
            q.analog_correct_selection, NormalDist().cdf(0.5), delta=1e-12
        )
        self.assertAlmostEqual(
            q.quantized_correct_selection, q.analog_correct_selection, delta=1e-12
        )
        self.assertLess(q.quantized_kl_ab, q.analog_kl)

    def test_one_code_discriminates_nothing(self) -> None:
        """A step far wider than the means leaves one code: KL 0, P = 1/2."""
        q = quantized_discrimination(0.0, 1.0, 1.0, 1000.0, tail_sigmas=12.0)
        self.assertAlmostEqual(q.quantized_kl_ab, 0.0, delta=1e-12)
        self.assertAlmostEqual(q.quantized_correct_selection, 0.5, delta=1e-12)
        self.assertEqual(q.retained_fraction, 0.0)

    def test_refusals(self) -> None:
        """Non-positive scales and an empty code range are refused."""
        with self.assertRaises(ValueError):
            quantized_discrimination(0.0, 1.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            quantized_discrimination(0.0, 1.0, 1.0, -1.0)
        with self.assertRaises(ValueError):
            quantized_discrimination(0.0, 1.0, 1.0, 1.0, code_min=3, code_max=2)
        with self.assertRaises(ValueError):
            quantized_discrimination(0.0, 1.0, 1e-9, 1.0e-12)


if __name__ == "__main__":
    unittest.main()
