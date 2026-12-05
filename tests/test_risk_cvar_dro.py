"""Tests of the CVaR optimization forms and the finite-scenario ambiguity sets.

Fixtures MI-49 (conditional value-at-risk with a fractional tail), MI-56
(total-variation ambiguity) and MI-57 (Kullback-Leibler ambiguity) of the
mathematical-infrastructure fixture list. Every expected value comes from an independent
route written in this file: exact ``fractions.Fraction`` arithmetic, exhaustive
enumeration of the probability simplex on a rational grid, a high-precision ``decimal``
bisection that solves for the worst probabilities directly (without the dual), a
golden-section search on the dual, or a finite difference. The conditional value-at-risk
of ``uncertis.engineering.risk.measures.loss_measures`` is the object the new forms must
agree with, so it is used as the reference for agreement only, next to the exact
Fraction route.
"""

from __future__ import annotations

import itertools
import math
import random
import time
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

from uncertis.engineering.risk import (
    TV_CONVENTIONS,
    VARIANCE_CONVENTIONS,
    ZERO_WEIGHT_POLICIES,
    combine_scenario_gradients,
    conditional_value_at_risk,
    cvar_representation,
    cvar_ru_derivative_interval,
    cvar_ru_objective,
    kl_dual_objective,
    mean_variance_objective,
    smoothed_cvar,
    smoothed_cvar_objective,
    worst_case_expectation_kl,
    worst_case_expectation_tv,
)


def cvar_exact(
    losses: list[Fraction], weights: list[Fraction], alpha: Fraction
) -> Fraction:
    """Return the CVaR as the mean of the worst ``1 - alpha`` mass, exactly.

    Args:
        losses: Scenario losses.
        weights: Probabilities summing to one.
        alpha: Level in ``(0, 1)``.

    Returns:
        Average loss over the worst ``1 - alpha`` probability mass, filled from
        the largest loss, with the straddling atom split.

    """
    remaining = 1 - alpha
    total = Fraction(0)
    for loss, weight in sorted(
        zip(losses, weights, strict=True), key=lambda pair: -pair[0]
    ):
        take = min(weight, remaining)
        total += take * loss
        remaining -= take
        if remaining == 0:
            break
    return total / (1 - alpha)


def kl_float(q: list[float], p: list[float]) -> float:
    """Return ``sum q log(q / p)`` directly, skipping ``q = 0``."""
    return math.fsum(a * math.log(a / b) for a, b in zip(q, p, strict=True) if a > 0.0)


def golden_minimum(function, low: float, high: float, steps: int = 200) -> float:
    """Return the minimum of a unimodal function by golden-section search."""
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = low, high
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = function(c), function(d)
    for _ in range(steps):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = function(c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = function(d)
    return min(fc, fd)


class CVaRRepresentationTest(unittest.TestCase):
    """Rockafellar-Uryasev representation and its subgradient (MI-49)."""

    def test_mi49_fractional_tail_value_is_eight(self) -> None:
        """MI-49: losses 0, 1, 4, 10 equally weighted, alpha 0.625, CVaR 8."""
        losses = [0.0, 1.0, 4.0, 10.0]
        exact = cvar_exact(
            [Fraction(v) for v in losses], [Fraction(1, 4)] * 4, Fraction(5, 8)
        )
        self.assertEqual(exact, 8)
        rep = cvar_representation(losses, 0.625)
        self.assertEqual(rep.value, 8.0)
        self.assertEqual(rep.eta, 4.0)
        self.assertEqual(rep.objective_at_eta, 8.0)
        self.assertEqual(rep.tail_mean, 8.0)
        self.assertEqual(rep.representation_gap, 0.0)
        # (0.25 * 10 + 0.125 * 4) / 0.375: the atom at 4 is split in mass 1/8.
        self.assertEqual(rep.tail_weights, (0.0, 0.0, 0.125, 0.25))
        self.assertEqual(rep.loss_subgradient[3], 2.0 / 3.0)
        self.assertAlmostEqual(rep.loss_subgradient[2], 1.0 / 3.0, places=15)
        self.assertFalse(rep.quantile_tie)
        left, right = rep.derivative_interval
        self.assertLessEqual(left, 0.0)
        self.assertGreaterEqual(right, 0.0)
        # The strict-excess average (10 alone) would be 10, not 8.
        self.assertNotEqual(rep.value, 10.0)

    def test_agrees_with_measures_and_exact_on_random_scenarios(self) -> None:
        """The representation reproduces the existing CVaR, ties included."""
        rng = random.Random(4901)
        for _ in range(300):
            n = rng.randint(1, 7)
            losses = [rng.randint(-3, 6) for _ in range(n)]
            ints = [rng.randint(0, 5) for _ in range(n)]
            if sum(ints) == 0:
                ints[0] = 1
            alpha = Fraction(rng.randint(1, 19), 20)
            total = sum(ints)
            exact = cvar_exact(
                [Fraction(v) for v in losses],
                [Fraction(w, total) for w in ints],
                alpha,
            )
            rep = cvar_representation(
                [float(v) for v in losses],
                float(alpha),
                weights=[float(w) for w in ints],
            )
            reference = conditional_value_at_risk(
                [float(v) for v in losses],
                float(alpha),
                weights=[float(w) for w in ints],
            )
            self.assertAlmostEqual(rep.value, float(exact), delta=1e-12)
            self.assertAlmostEqual(rep.value, reference, delta=1e-12)
            self.assertAlmostEqual(rep.tail_mean, float(exact), delta=1e-12)
            self.assertAlmostEqual(rep.objective_at_eta, float(exact), delta=1e-12)
            self.assertAlmostEqual(
                math.fsum(rep.tail_weights), 1.0 - float(alpha), delta=1e-12
            )
            for t, w in zip(rep.tail_weights, ints, strict=True):
                self.assertGreaterEqual(t, 0.0)
                self.assertLessEqual(t, w / total + 1e-15)
            self.assertLessEqual(rep.eta_interval[0], rep.eta_interval[1])
            self.assertEqual(rep.eta, rep.eta_interval[0])

    def test_objective_is_minimized_at_eta_and_flat_on_a_plateau(self) -> None:
        """The minimizer set is the interval between the two quantiles."""
        losses = [0.0, 1.0, 2.0, 3.0]
        rep = cvar_representation(losses, 0.5)
        self.assertEqual(rep.eta_interval, (1.0, 2.0))
        self.assertEqual(rep.value, 2.5)
        for eta in (1.0, 1.25, 1.5, 2.0):
            self.assertAlmostEqual(cvar_ru_objective(eta, losses, 0.5), 2.5, places=14)
        for eta in (0.5, 0.99, 2.01, 3.5):
            self.assertGreater(cvar_ru_objective(eta, losses, 0.5), 2.5 + 1e-3)
        left, right = cvar_ru_derivative_interval(1.0, losses, 0.5)
        self.assertEqual((left, right), (-0.5, 0.0))
        left, right = cvar_ru_derivative_interval(1.5, losses, 0.5)
        self.assertEqual((left, right), (0.0, 0.0))
        left, right = cvar_ru_derivative_interval(2.0, losses, 0.5)
        self.assertEqual((left, right), (0.0, 0.5))
        # Off the plateau the interval excludes zero (strictly one side).
        left, right = cvar_ru_derivative_interval(0.5, losses, 0.5)
        self.assertLess(right, 0.0)
        left, right = cvar_ru_derivative_interval(3.0, losses, 0.5)
        self.assertGreater(left, 0.0)

    def test_quantile_tie_gives_a_valid_but_nonunique_subgradient(self) -> None:
        """Fractional mass on tied scenarios: any split is a subgradient."""
        losses = [5.0, 5.0, 5.0, 1.0]
        rep = cvar_representation(losses, 0.5)
        self.assertTrue(rep.quantile_tie)
        self.assertEqual(rep.value, 5.0)
        self.assertEqual(rep.loss_subgradient, (0.5, 0.5, 0.0, 0.0))
        alternative = (0.0, 0.5, 0.5, 0.0)
        rng = random.Random(77)
        base = conditional_value_at_risk(losses, 0.5)
        for _ in range(200):
            direction = [rng.uniform(-1.0, 1.0) for _ in losses]
            for step in (1e-3, 0.1, 1.0, 3.0):
                moved = conditional_value_at_risk(
                    [v + step * d for v, d in zip(losses, direction, strict=True)], 0.5
                )
                for g in (rep.loss_subgradient, alternative):
                    linear = base + step * math.fsum(
                        a * b for a, b in zip(g, direction, strict=True)
                    )
                    self.assertGreaterEqual(moved, linear - 1e-12)
        # The value is not differentiable here: the two one-sided slopes differ.
        direction = [1.0, 0.0, 0.0, 0.0]
        forward = (conditional_value_at_risk([6.0, 5.0, 5.0, 1.0], 0.5) - base) / 1.0
        backward = (base - conditional_value_at_risk([4.0, 5.0, 5.0, 1.0], 0.5)) / 1.0
        self.assertGreater(forward, backward + 0.1)
        self.assertEqual(len(direction), 4)

    def test_subgradient_is_the_gradient_without_a_tie(self) -> None:
        """With distinct losses the subgradient equals a central difference."""
        rng = random.Random(31)
        for _ in range(40):
            n = rng.randint(3, 8)
            losses = rng.sample(range(-50, 50), n)
            losses = [float(v) for v in losses]
            raw = [rng.randint(1, 9) for _ in range(n)]
            alpha = rng.choice([0.2, 0.55, 0.9])
            rep = cvar_representation(losses, alpha, weights=[float(w) for w in raw])
            self.assertFalse(rep.quantile_tie)
            step = 1e-4
            for i in range(n):
                up = list(losses)
                down = list(losses)
                up[i] += step
                down[i] -= step
                slope = (
                    conditional_value_at_risk(
                        up, alpha, weights=[float(w) for w in raw]
                    )
                    - conditional_value_at_risk(
                        down, alpha, weights=[float(w) for w in raw]
                    )
                ) / (2.0 * step)
                self.assertAlmostEqual(rep.loss_subgradient[i], slope, delta=1e-8)

    def test_alpha_near_one_and_single_scenario(self) -> None:
        """Alpha near one selects the maximum; one scenario returns its loss."""
        losses = [1.0, 7.0, 3.0]
        rep = cvar_representation(losses, 1.0 - 1e-9)
        self.assertAlmostEqual(rep.value, 7.0, places=12)
        self.assertEqual(rep.eta, 7.0)
        single = cvar_representation([2.5], 0.9)
        self.assertEqual(single.value, 2.5)
        self.assertEqual(single.loss_subgradient, (1.0,))
        low = cvar_representation(losses, 1e-9)
        self.assertAlmostEqual(low.value, 11.0 / 3.0, places=7)

    def test_inputs_are_validated_and_not_mutated(self) -> None:
        """Invalid levels, weights and losses are refused; inputs stay intact."""
        losses = [3.0, 1.0, 2.0]
        weights = [1.0, 2.0, 3.0]
        cvar_representation(losses, 0.5, weights=weights)
        self.assertEqual(losses, [3.0, 1.0, 2.0])
        self.assertEqual(weights, [1.0, 2.0, 3.0])
        for alpha in (0.0, 1.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                cvar_representation(losses, alpha)
        with self.assertRaises(ValueError):
            cvar_representation(losses, 0.5, weights=[1.0, 2.0])
        with self.assertRaises(ValueError):
            cvar_representation(losses, 0.5, weights=[1.0, -2.0, 3.0])
        with self.assertRaises(ValueError):
            cvar_representation(losses, 0.5, weights=[0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            cvar_representation([1.0, float("nan")], 0.5)
        with self.assertRaises(ValueError):
            cvar_ru_objective(float("inf"), losses, 0.5)

    def test_minimizing_cvar_over_a_design_with_the_subgradient(self) -> None:
        """A one-variable design: subgradient descent matches a direct search."""
        centers = [-1.0, 0.0, 2.0, 5.0]
        alpha = 0.5

        def risk(x: float) -> float:
            return conditional_value_at_risk([(x - c) ** 2 for c in centers], alpha)

        reference = golden_minimum(risk, -10.0, 10.0)
        x = 0.0
        best = risk(x)
        for k in range(1, 4001):
            rep = cvar_representation([(x - c) ** 2 for c in centers], alpha)
            grad = combine_scenario_gradients(
                rep.loss_subgradient, [[2.0 * (x - c)] for c in centers]
            )[0]
            x -= grad / (5.0 * math.sqrt(k))
            best = min(best, risk(x))
        self.assertAlmostEqual(best, reference, delta=2e-3 * reference)
        self.assertGreaterEqual(best, reference - 1e-9)


class SmoothedCVaRTest(unittest.TestCase):
    """Softplus form: one-sided bias bound and gradient."""

    def test_bias_lies_in_zero_to_the_bound(self) -> None:
        """0 <= smoothed - exact <= tau log 2 / (1 - alpha) on random cases."""
        rng = random.Random(2024)
        for _ in range(120):
            n = rng.randint(1, 8)
            losses = [rng.uniform(-5.0, 20.0) for _ in range(n)]
            weights = [rng.uniform(0.1, 3.0) for _ in range(n)]
            alpha = rng.choice([0.1, 0.5, 0.75, 0.95, 0.999])
            tau = rng.choice([1e-3, 1e-2, 0.3, 2.0])
            result = smoothed_cvar(losses, alpha, tau, weights=weights)
            exact = conditional_value_at_risk(losses, alpha, weights=weights)
            self.assertAlmostEqual(result.exact_value, exact, delta=1e-12)
            self.assertAlmostEqual(
                result.bias_bound, tau * math.log(2.0) / (1.0 - alpha), places=14
            )
            self.assertGreaterEqual(result.bias, -1e-11)
            self.assertLessEqual(result.bias, result.bias_bound + 1e-11)

    def test_bound_is_attained_for_constant_loss_at_alpha_one_half(self) -> None:
        """A constant loss and alpha 1/2 reach the bound: it cannot be improved."""
        for tau in (0.5, 0.01):
            result = smoothed_cvar([3.0, 3.0, 3.0], 0.5, tau)
            self.assertAlmostEqual(result.eta, 3.0, places=12)
            self.assertAlmostEqual(result.bias, tau * math.log(2.0) / 0.5, places=12)
            self.assertAlmostEqual(result.bias, result.bias_bound, places=12)

    def test_value_is_the_minimum_of_the_smooth_function(self) -> None:
        """Independent golden-section minimum of an independent softplus form."""
        losses = [0.0, 1.0, 4.0, 10.0]
        alpha, tau = 0.625, 0.7

        def smooth(eta: float) -> float:
            total = 0.0
            for loss in losses:
                u = (loss - eta) / tau
                total += 0.25 * tau * (math.log1p(math.exp(-abs(u))) + max(u, 0.0))
            return eta + total / (1.0 - alpha)

        result = smoothed_cvar(losses, alpha, tau)
        self.assertAlmostEqual(
            result.value, golden_minimum(smooth, -5.0, 15.0), delta=1e-9
        )
        self.assertAlmostEqual(
            smoothed_cvar_objective(result.eta, losses, alpha, tau),
            result.value,
            delta=1e-13,
        )

    def test_bias_decreases_with_tau_and_vanishes(self) -> None:
        """The smooth minimum is nondecreasing in tau and tends to the CVaR."""
        losses = [0.0, 1.0, 4.0, 10.0]
        biases = [
            smoothed_cvar(losses, 0.625, tau).bias
            for tau in (2.0, 1.0, 0.1, 0.01, 0.001)
        ]
        self.assertEqual(biases, sorted(biases, reverse=True))
        self.assertLess(biases[-1], 1e-3 * math.log(2.0) / 0.375 + 1e-9)

    def test_gradient_sums_to_one_and_matches_finite_differences(self) -> None:
        """Stationarity gives unit mass; the envelope gradient matches differences."""
        losses = [0.0, 1.0, 4.0, 10.0, 6.0]
        weights = [1.0, 2.0, 3.0, 1.0, 2.0]
        alpha, tau = 0.6, 0.8
        result = smoothed_cvar(losses, alpha, tau, weights=weights)
        total = math.fsum(result.loss_gradient)
        self.assertAlmostEqual(total, 1.0, delta=1e-9)
        # Stationarity: sum_i p_i sigmoid(.) = 1 - alpha.
        step = 1e-6
        for i in range(len(losses)):
            up = list(losses)
            down = list(losses)
            up[i] += step
            down[i] -= step
            slope = (
                smoothed_cvar(up, alpha, tau, weights=weights).value
                - smoothed_cvar(down, alpha, tau, weights=weights).value
            ) / (2.0 * step)
            self.assertAlmostEqual(result.loss_gradient[i], slope, delta=1e-7)

    def test_large_losses_and_small_tau_do_not_overflow(self) -> None:
        """The softplus and logistic are evaluated without overflow."""
        result = smoothed_cvar([0.0, 1e6, -1e6], 0.7, 1e-3)
        self.assertTrue(math.isfinite(result.value))
        self.assertGreaterEqual(result.bias, -1e-6)
        self.assertLessEqual(result.bias, result.bias_bound + 1e-6)

    def test_invalid_tau_is_refused(self) -> None:
        """A non-positive or non-finite scale is an error."""
        for tau in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                smoothed_cvar([1.0, 2.0], 0.5, tau)
        with self.assertRaises(ValueError):
            smoothed_cvar([1.0, 2.0], 0.5, 0.1, max_iterations=0)


class MeanVarianceTest(unittest.TestCase):
    """Mean-variance objective and its gradients."""

    def test_values_against_fractions(self) -> None:
        """Mean 15/4, variance 243/16 (law) and 81/4 (sample) for 0, 1, 4, 10."""
        losses = [0.0, 1.0, 4.0, 10.0]
        scenario = mean_variance_objective(losses, 0.5)
        self.assertEqual(scenario.mean, 3.75)
        self.assertEqual(scenario.variance, float(Fraction(243, 16)))
        self.assertEqual(scenario.value, float(Fraction(15, 4) + Fraction(243, 32)))
        sample = mean_variance_objective(losses, 0.5, variance="sample")
        self.assertEqual(sample.variance, 20.25)
        weighted = mean_variance_objective(losses, 1.0, weights=[1.0, 1.0, 2.0, 0.0])
        mean = Fraction(0 + 1 + 8, 4)
        variance = Fraction(1, 4) * (
            (0 - mean) ** 2 + (1 - mean) ** 2 + 2 * (4 - mean) ** 2
        )
        self.assertAlmostEqual(weighted.value, float(mean + variance), delta=1e-13)

    def test_loss_gradient_matches_finite_differences(self) -> None:
        """The gradient with respect to every loss equals a central difference."""
        losses = [0.5, -1.0, 4.0, 2.5]
        weights = [1.0, 3.0, 2.0, 2.0]
        for convention, w in (("scenario", weights), ("sample", None)):
            base = mean_variance_objective(losses, 0.7, weights=w, variance=convention)
            for i in range(len(losses)):
                up = list(losses)
                down = list(losses)
                up[i] += 1e-5
                down[i] -= 1e-5
                slope = (
                    mean_variance_objective(
                        up, 0.7, weights=w, variance=convention
                    ).value
                    - mean_variance_objective(
                        down, 0.7, weights=w, variance=convention
                    ).value
                ) / 2e-5
                self.assertAlmostEqual(base.loss_gradient[i], slope, delta=1e-8)

    def test_design_gradient_by_chain_rule(self) -> None:
        """grad_x = sum_i g_i grad L_i against a difference in the design."""
        xi = [-1.0, 0.5, 2.0, 3.0]

        def value(x: float, y: float) -> float:
            return mean_variance_objective(
                [x * c + y * c * c for c in xi], 0.3, variance="sample"
            ).value

        x0, y0 = 0.7, -0.4
        objective = mean_variance_objective(
            [x0 * c + y0 * c * c for c in xi], 0.3, variance="sample"
        )
        gradient = combine_scenario_gradients(
            objective.loss_gradient, [[c, c * c] for c in xi]
        )
        step = 1e-6
        self.assertAlmostEqual(
            gradient[0],
            (value(x0 + step, y0) - value(x0 - step, y0)) / (2 * step),
            delta=1e-7,
        )
        self.assertAlmostEqual(
            gradient[1],
            (value(x0, y0 + step) - value(x0, y0 - step)) / (2 * step),
            delta=1e-7,
        )

    def test_sample_variance_gradient_is_unbiased_and_plug_in_is_not(self) -> None:
        """Exact enumeration: xi in {-1, 3}, L = (x - xi)^2 / 2, n = 3, x = 3.

        The true gradient of E L + Var L is 9 (x - 1) = 18. The mean over all
        eight equally likely samples of the sample-variance gradient is 18; the
        divisor-n gradient averages (n - 1) / n of the variance part, 38/3.
        """
        x = Fraction(3)
        support = (Fraction(-1), Fraction(3))
        sample_total = Fraction(0)
        plug_total = Fraction(0)
        for draw in itertools.product(support, repeat=3):
            losses = [float((x - s) ** 2 / 2) for s in draw]
            slopes = [[float(x - s)] for s in draw]
            for convention in VARIANCE_CONVENTIONS:
                objective = mean_variance_objective(losses, 1.0, variance=convention)
                gradient = combine_scenario_gradients(objective.loss_gradient, slopes)[
                    0
                ]
                if convention == "sample":
                    sample_total += Fraction(gradient)
                else:
                    plug_total += Fraction(gradient)
        self.assertAlmostEqual(float(sample_total / 8), 18.0, delta=1e-12)
        self.assertAlmostEqual(
            float(plug_total / 8), 2.0 + 16.0 * 2.0 / 3.0, delta=1e-12
        )

    def test_refusals(self) -> None:
        """Negative aversion, unknown convention and unequal sample weights."""
        with self.assertRaises(ValueError):
            mean_variance_objective([1.0, 2.0], -0.1)
        with self.assertRaises(ValueError):
            mean_variance_objective([1.0, 2.0], 0.1, variance="biased")
        with self.assertRaises(ValueError):
            mean_variance_objective(
                [1.0, 2.0], 0.1, weights=[1.0, 2.0], variance="sample"
            )
        with self.assertRaises(ValueError):
            mean_variance_objective([1.0], 0.1, variance="sample")
        with self.assertRaises(ValueError):
            combine_scenario_gradients([1.0, 2.0], [[1.0]])
        with self.assertRaises(ValueError):
            combine_scenario_gradients([1.0, 2.0], [[1.0], [1.0, 2.0]])


def tv_enumeration(
    losses: list[int], weights: list[int], radius: Fraction, grid: int
) -> Fraction:
    """Return the worst expectation over the L1 ball by exhaustive enumeration.

    Probabilities ``k_i / grid`` with ``sum k_i = grid`` are enumerated; with
    nominal probabilities and radius that are multiples of ``1 / (grid / 2)``
    the optimum of the linear program is attained on this grid.
    """
    n = len(losses)
    total = sum(weights)
    p = [Fraction(w, total) for w in weights]
    best = None
    for cut in itertools.combinations(range(grid + n - 1), n - 1):
        ks = [b - a - 1 for a, b in zip((-1, *cut), (*cut, grid + n - 1), strict=True)]
        q = [Fraction(k, grid) for k in ks]
        if sum(abs(a - b) for a, b in zip(q, p, strict=True)) > radius:
            continue
        value = sum(a * b for a, b in zip(q, losses, strict=True))
        if best is None or value > best:
            best = value
    assert best is not None
    return best


class TotalVariationTest(unittest.TestCase):
    """Greedy mass transfer over an L1 ball (MI-56)."""

    def test_mi56_worst_weights_and_value(self) -> None:
        """MI-56: p = (.5, .5), L = (0, 10), L1 radius .4 gives q = (.3, .7), 7."""
        result = worst_case_expectation_tv([0.0, 10.0], [0.5, 0.5], 0.4)
        self.assertAlmostEqual(result.weights[0], 0.3, places=15)
        self.assertAlmostEqual(result.weights[1], 0.7, places=15)
        self.assertAlmostEqual(result.value, 7.0, places=14)
        self.assertEqual(result.nominal_value, 5.0)
        self.assertAlmostEqual(result.moved_mass, 0.2, places=15)
        self.assertAlmostEqual(result.l1_distance, 0.4, places=14)
        self.assertEqual(result.radius_l1, 0.4)
        self.assertEqual(result.radius_tv, 0.2)
        self.assertLessEqual(abs(result.dual_gap), 1e-13)
        self.assertFalse(result.saturated)
        zero = worst_case_expectation_tv([0.0, 10.0], [0.5, 0.5], 0.0)
        self.assertEqual(zero.value, 5.0)
        self.assertEqual(zero.weights, (0.5, 0.5))
        one = worst_case_expectation_tv([0.0, 10.0], [0.5, 0.5], 1.0)
        self.assertEqual(one.value, 10.0)
        self.assertEqual(one.weights, (0.0, 1.0))
        self.assertTrue(one.saturated)

    def test_radius_convention(self) -> None:
        """A total-variation radius of .2 equals an L1 radius of .4."""
        tv = worst_case_expectation_tv([0.0, 10.0], [0.5, 0.5], 0.2, convention="tv")
        l1 = worst_case_expectation_tv([0.0, 10.0], [0.5, 0.5], 0.4, convention="l1")
        self.assertEqual(tv.value, l1.value)
        self.assertEqual(tv.radius_l1, 0.4)
        self.assertEqual(TV_CONVENTIONS, ("l1", "tv"))
        with self.assertRaises(ValueError):
            worst_case_expectation_tv([0.0, 10.0], None, 0.2, convention="half")

    def test_agrees_with_exhaustive_enumeration(self) -> None:
        """Random small cases with ties and zero weights, exact enumeration."""
        rng = random.Random(56)
        grid = 20
        cases = 0
        for _ in range(60):
            n = rng.randint(2, 4)
            losses = [rng.randint(-2, 5) for _ in range(n)]
            cuts = sorted(rng.randint(0, 10) for _ in range(n - 1))
            weights = [b - a for a, b in zip((0, *cuts), (*cuts, 10), strict=True)]
            radius = Fraction(rng.randint(0, 20), 10)
            expected = tv_enumeration(losses, weights, radius, grid)
            result = worst_case_expectation_tv(
                [float(v) for v in losses], [float(w) for w in weights], float(radius)
            )
            self.assertAlmostEqual(
                result.value,
                float(expected),
                delta=1e-12,
                msg=str((losses, weights, radius)),
            )
            self.assertAlmostEqual(math.fsum(result.weights), 1.0, delta=1e-14)
            self.assertTrue(all(q >= 0.0 for q in result.weights))
            self.assertLessEqual(result.l1_distance, float(radius) + 1e-12)
            self.assertLessEqual(abs(result.dual_gap), 1e-12)
            cases += 1
        self.assertEqual(cases, 60)

    def test_matches_the_cvar_form_of_the_worst_case(self) -> None:
        """Value = m max L + (1 - m) CVaR_m(L), m = radius / 2 (derived in the ADR)."""
        rng = random.Random(1)
        for _ in range(100):
            n = rng.randint(2, 8)
            losses = [rng.uniform(-3.0, 9.0) for _ in range(n)]
            weights = [rng.uniform(0.0, 2.0) for _ in range(n)]
            m = rng.uniform(0.01, 0.99)
            result = worst_case_expectation_tv(losses, weights, 2.0 * m)
            expected = m * max(losses) + (1.0 - m) * conditional_value_at_risk(
                losses, m, weights=weights
            )
            self.assertAlmostEqual(result.value, expected, delta=1e-11)

    def test_support_and_ties(self) -> None:
        """Zero-weight top scenario, tied extremes, constant loss, saturation."""
        zero_top = worst_case_expectation_tv([0.0, 10.0, 20.0], [0.5, 0.5, 0.0], 0.4)
        self.assertAlmostEqual(
            zero_top.value, 0.5 * 10.0 + 0.3 * 0.0 + 0.2 * 20.0, places=13
        )
        self.assertAlmostEqual(zero_top.weights[2], 0.2, places=15)
        tied_top = worst_case_expectation_tv([0.0, 7.0, 7.0], [0.5, 0.25, 0.25], 0.6)
        self.assertAlmostEqual(tied_top.value, 0.2 * 0.0 + 0.8 * 7.0, places=13)
        self.assertAlmostEqual(tied_top.weights[1], tied_top.weights[2], places=15)
        tied_low = worst_case_expectation_tv([1.0, 1.0, 9.0], [0.2, 0.2, 0.6], 0.5)
        self.assertAlmostEqual(tied_low.weights[0], tied_low.weights[1], places=15)
        self.assertAlmostEqual(
            tied_low.value, 0.6 * 9.0 + 0.25 * 9.0 + 0.15 * 1.0, places=13
        )
        constant = worst_case_expectation_tv([4.0, 4.0, 4.0], None, 1.5)
        self.assertEqual(constant.value, 4.0)
        self.assertAlmostEqual(constant.l1_distance, 0.0, places=15)
        huge = worst_case_expectation_tv([1.0, 2.0, 3.0], None, 50.0)
        self.assertEqual(huge.value, 3.0)
        self.assertTrue(huge.saturated)
        self.assertAlmostEqual(huge.weights[2], 1.0, places=15)

    def test_monotone_in_the_radius_and_feasible(self) -> None:
        """The worst case never decreases with the radius and stays within bounds."""
        losses = [3.0, -1.0, 8.0, 2.0, 5.0]
        weights = [0.1, 0.3, 0.2, 0.25, 0.15]
        values = [
            worst_case_expectation_tv(losses, weights, r / 10.0).value
            for r in range(0, 21)
        ]
        self.assertEqual(values, sorted(values))
        self.assertAlmostEqual(
            values[0],
            math.fsum(w * v for w, v in zip(weights, losses, strict=True)),
            places=14,
        )
        self.assertEqual(values[-1], 8.0)

    def test_refusals_and_no_mutation(self) -> None:
        """Invalid radius, weights and losses are errors; inputs are untouched."""
        losses = [1.0, 2.0]
        weights = [1.0, 1.0]
        worst_case_expectation_tv(losses, weights, 0.3)
        self.assertEqual((losses, weights), ([1.0, 2.0], [1.0, 1.0]))
        for radius in (-0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                worst_case_expectation_tv(losses, weights, radius)
        with self.assertRaises(ValueError):
            worst_case_expectation_tv(losses, [1.0, -1.0], 0.1)
        with self.assertRaises(ValueError):
            worst_case_expectation_tv([1.0, float("inf")], None, 0.1)


def decimal_two_point(
    p_high: Decimal, rho: Decimal, *, precision: int = 60, steps: int = 120
) -> Decimal:
    """Return ``q`` on the high-loss atom with ``KL(q || p) = rho``, by bisection.

    The divergence ``q ln(q / p) + (1 - q) ln((1 - q) / (1 - p))`` increases in
    ``q`` above ``p``; bisection in ``precision``-digit arithmetic. This solves
    the primal directly and never uses the dual.
    """
    with localcontext() as context:
        context.prec = precision
        low, high = p_high, Decimal(1)
        for _ in range(steps):
            mid = (low + high) / 2
            divergence = (
                mid * (mid / p_high).ln() + (1 - mid) * ((1 - mid) / (1 - p_high)).ln()
            )
            if divergence < rho:
                low = mid
            else:
                high = mid
        return (low + high) / 2


def decimal_kl_vector(q: tuple[float, ...], p: tuple[float, ...]) -> Decimal:
    """Return ``sum p h((q - p) / p)`` in 130-digit arithmetic (exact floats)."""
    with localcontext() as context:
        context.prec = 130
        total = Decimal(0)
        for qi, pi in zip(q, p, strict=True):
            pd, qd = Decimal(pi), Decimal(qi)
            delta = (qd - pd) / pd
            if qd == 0:
                total += pd
            else:
                total += pd * ((1 + delta) * (1 + delta).ln() - delta)
        return total


def decimal_kl_two_point(q: Decimal, p_high: Decimal) -> Decimal:
    """Return the two-point divergence in 60-digit arithmetic."""
    with localcontext() as context:
        context.prec = 60
        return q * (q / p_high).ln() + (1 - q) * ((1 - q) / (1 - p_high)).ln()


class KLTest(unittest.TestCase):
    """Kullback-Leibler ball: dual, worst weights and limits (MI-57)."""

    def test_mi57_two_point_against_decimal_bisection(self) -> None:
        """MI-57: independent high-precision solve for the worst two-point law."""
        for p_high, low_loss, high_loss in (
            (Decimal("0.5"), 0.0, 10.0),
            (Decimal("0.3"), 1.0, 4.0),
            (Decimal("0.9"), -2.0, 2.0),
        ):
            rho_max = -float(p_high.ln())
            for fraction in (1e-6, 0.05, 0.3, 0.7, 0.98):
                rho = fraction * rho_max
                q = decimal_two_point(p_high, Decimal(rho))
                expected = float(q) * high_loss + (1.0 - float(q)) * low_loss
                result = worst_case_expectation_kl(
                    [low_loss, high_loss], [1.0 - float(p_high), float(p_high)], rho
                )
                self.assertEqual(result.regime, "interior")
                self.assertTrue(result.converged)
                self.assertAlmostEqual(result.weights[1], float(q), delta=1e-12)
                self.assertAlmostEqual(result.value, expected, delta=1e-11)
                self.assertLessEqual(result.kl, rho + 1e-15)
                self.assertAlmostEqual(result.kl, rho, delta=1e-12)
                self.assertGreaterEqual(result.dual_gap, -1e-12)
                self.assertLessEqual(result.dual_gap, 1e-10)

    def test_mi57_known_worst_law(self) -> None:
        """Radius chosen as KL((1/4, 3/4) || (1/2, 1/2)) gives q = (1/4, 3/4), 7.5."""
        rho = float(
            decimal_kl_two_point(Decimal(3) / Decimal(4), Decimal(1) / Decimal(2))
        )
        result = worst_case_expectation_kl([0.0, 10.0], [0.5, 0.5], rho)
        self.assertAlmostEqual(result.weights[0], 0.25, delta=1e-12)
        self.assertAlmostEqual(result.weights[1], 0.75, delta=1e-12)
        self.assertAlmostEqual(result.value, 7.5, delta=1e-11)
        self.assertAlmostEqual(result.eta, 10.0 / math.log(3.0), delta=1e-9)

    def test_three_points_are_optimal_against_random_feasible_laws(self) -> None:
        """No feasible law beats the value; the dual bound exceeds all of them."""
        losses = [0.0, 10.0, 3.0]
        p = [0.2, 0.3, 0.5]
        rho = 0.2
        result = worst_case_expectation_kl(losses, p, rho)
        self.assertAlmostEqual(result.kl, rho, delta=1e-12)
        rng = random.Random(57)
        best = -math.inf
        for _ in range(4000):
            raw = [rng.random() ** 3 + 1e-6 for _ in p]
            total = sum(raw)
            target = [r / total for r in raw]
            theta = 1.0
            q = target
            while kl_float(q, p) > rho:
                theta *= 0.97
                q = [a + theta * (b - a) for a, b in zip(p, target, strict=True)]
            best = max(best, math.fsum(a * b for a, b in zip(q, losses, strict=True)))
        self.assertLessEqual(best, result.value + 1e-12)
        self.assertGreater(best, result.value - 0.15)
        self.assertGreaterEqual(result.dual_value, result.value - 1e-12)

    def test_dual_is_an_upper_bound_and_its_minimum_is_the_value(self) -> None:
        """Weak duality for every eta; the dual minimum equals the primal value."""
        losses = [0.0, 10.0, 3.0, 6.0]
        p = [0.1, 0.4, 0.2, 0.3]
        for rho in (0.01, 0.1, 0.5):
            result = worst_case_expectation_kl(losses, p, rho)
            for eta in (0.3, 1.0, 3.0, 10.0, 100.0, 1e4):
                self.assertGreaterEqual(
                    kl_dual_objective(eta, losses, p, rho), result.value - 1e-12
                )
            minimum = golden_minimum(
                lambda t, rho=rho: kl_dual_objective(math.exp(t), losses, p, rho),
                math.log(1e-2),
                math.log(1e5),
            )
            self.assertAlmostEqual(minimum, result.value, delta=1e-8)
            self.assertAlmostEqual(result.dual_value, result.value, delta=1e-9)

    def test_limits_radius_zero_max_loss_and_constant_loss(self) -> None:
        """Radius zero, the max-loss limit, ties at the top and constant loss."""
        zero = worst_case_expectation_kl([0.0, 10.0, 3.0], [0.2, 0.3, 0.5], 0.0)
        self.assertEqual(zero.regime, "nominal")
        self.assertEqual(zero.value, 0.3 * 10.0 + 0.5 * 3.0)
        self.assertEqual(zero.weights, (0.2, 0.3, 0.5))
        self.assertEqual(zero.eta, math.inf)
        limit_radius = -math.log(0.3)
        at = worst_case_expectation_kl([0.0, 10.0, 3.0], [0.2, 0.3, 0.5], limit_radius)
        self.assertAlmostEqual(at.max_loss_radius, limit_radius, places=15)
        self.assertEqual(at.regime, "max_loss_limit")
        self.assertEqual(at.value, 10.0)
        self.assertEqual(at.weights, (0.0, 1.0, 0.0))
        above = worst_case_expectation_kl([0.0, 10.0, 3.0], [0.2, 0.3, 0.5], 50.0)
        self.assertEqual(above.value, 10.0)
        self.assertEqual(above.dual_gap, 0.0)
        near = worst_case_expectation_kl(
            [0.0, 10.0, 3.0], [0.2, 0.3, 0.5], limit_radius - 1e-9
        )
        self.assertEqual(near.regime, "interior")
        self.assertLess(near.value, 10.0)
        self.assertGreater(near.value, 10.0 - 1e-6)
        tied = worst_case_expectation_kl([0.0, 10.0, 10.0], [0.2, 0.3, 0.5], 1.0)
        self.assertEqual(tied.regime, "max_loss_limit")
        self.assertAlmostEqual(tied.max_loss_radius, -math.log(0.8), places=15)
        self.assertAlmostEqual(tied.weights[1], 0.375, places=15)
        self.assertAlmostEqual(tied.weights[2], 0.625, places=15)
        constant = worst_case_expectation_kl([4.0, 4.0, 4.0], [0.2, 0.3, 0.5], 0.7)
        self.assertEqual(constant.regime, "constant_loss")
        self.assertEqual(constant.value, 4.0)
        self.assertEqual(constant.weights, (0.2, 0.3, 0.5))
        self.assertIsNone(constant.eta)

    def test_zero_weights_are_refused_or_removed_explicitly(self) -> None:
        """A zero probability is refused by default; ``restrict`` reports it."""
        losses = [0.0, 10.0, 99.0, 3.0]
        weights = [0.2, 0.3, 0.0, 0.5]
        with self.assertRaises(ValueError) as caught:
            worst_case_expectation_kl(losses, weights, 0.2)
        self.assertIn("[2]", str(caught.exception))
        restricted = worst_case_expectation_kl(
            losses, weights, 0.2, zero_weights="restrict"
        )
        reduced = worst_case_expectation_kl([0.0, 10.0, 3.0], [0.2, 0.3, 0.5], 0.2)
        self.assertEqual(restricted.removed, (2,))
        self.assertEqual(restricted.weights[2], 0.0)
        self.assertAlmostEqual(restricted.value, reduced.value, places=14)
        self.assertEqual(
            (restricted.weights[0], restricted.weights[1], restricted.weights[3]),
            reduced.weights,
        )
        self.assertEqual(ZERO_WEIGHT_POLICIES, ("refuse", "restrict"))
        with self.assertRaises(ValueError):
            worst_case_expectation_kl(losses, weights, 0.2, zero_weights="drop")
        # The L1 ball, by contrast, lets the zero-weight scenario receive mass.
        tv = worst_case_expectation_tv(losses, weights, 0.2)
        self.assertGreater(tv.weights[2], 0.0)

    def test_affine_invariance_and_pinsker_comparison(self) -> None:
        """value(a L + b) = a value(L) + b; the KL ball sits in an L1 ball."""
        losses = [0.0, 10.0, 3.0, 6.0]
        p = [0.1, 0.4, 0.2, 0.3]
        base = worst_case_expectation_kl(losses, p, 0.15)
        shifted = worst_case_expectation_kl([2.5 * v - 7.0 for v in losses], p, 0.15)
        self.assertAlmostEqual(shifted.value, 2.5 * base.value - 7.0, delta=1e-10)
        self.assertEqual(shifted.regime, "interior")
        for i, (a, b) in enumerate(zip(base.weights, shifted.weights, strict=True)):
            self.assertAlmostEqual(a, b, delta=1e-10, msg=str(i))
        # Pinsker's inequality (classical, not read): KL(q || p) <= rho implies
        # ||q - p||_1 <= sqrt(2 rho), so the L1 ball of that radius contains the set.
        for rho in (0.01, 0.1, 0.4):
            kl_value = worst_case_expectation_kl(losses, p, rho).value
            tv_value = worst_case_expectation_tv(losses, p, math.sqrt(2.0 * rho)).value
            self.assertLessEqual(kl_value, tv_value + 1e-12)

    def test_scale_and_overflow_safety(self) -> None:
        """Large losses and a small dual variable do not overflow."""
        value = kl_dual_objective(1e-3, [0.0, 1e6], [0.5, 0.5], 0.1)
        self.assertTrue(math.isfinite(value))
        self.assertGreaterEqual(value, 1e6 - 1.0)
        result = worst_case_expectation_kl([0.0, 1e6, 5e5], [0.5, 0.25, 0.25], 0.05)
        self.assertTrue(math.isfinite(result.value))
        self.assertTrue(result.converged)
        self.assertLess(result.iterations, 120)
        self.assertGreaterEqual(result.dual_gap, -1e-6)
        self.assertLessEqual(result.dual_gap, 1e-5)

    def test_refusals(self) -> None:
        """Negative or nonfinite radius, eta, and loss values are errors."""
        for radius in (-1e-3, float("nan")):
            with self.assertRaises(ValueError):
                worst_case_expectation_kl([1.0, 2.0], None, radius)
        with self.assertRaises(ValueError):
            kl_dual_objective(0.0, [1.0, 2.0], None, 0.1)
        with self.assertRaises(ValueError):
            kl_dual_objective(1.0, [1.0, 2.0], None, -0.1)
        with self.assertRaises(ValueError):
            worst_case_expectation_kl([1.0, float("nan")], None, 0.1)
        with self.assertRaises(TypeError):
            worst_case_expectation_kl([1.0, 2.0], None, 0.1, max_iterations=2.5)  # type: ignore[arg-type]


class KLSmallRadiusTest(unittest.TestCase):
    """Small radii, truncated bisection, overflow (review fixes D1, D2, D6)."""

    def test_small_radii_against_a_high_precision_two_point_solve(self) -> None:
        """MI-57: the bracket stays valid for radii down to 1e-60."""
        for rho in (1e-4, 1e-8, 1e-12, 1e-16, 1e-20, 1e-30, 1e-60):
            truth = (
                10.0
                * float(
                    decimal_two_point(
                        Decimal("0.5"), Decimal(rho), precision=130, steps=500
                    )
                )
                if rho >= 1e-60
                else 5.0
            )
            result = worst_case_expectation_kl([0.0, 10.0], [0.5, 0.5], rho)
            self.assertTrue(result.converged, msg=str(rho))
            self.assertGreaterEqual(result.dual_gap, 0.0, msg=str(rho))
            self.assertGreaterEqual(result.dual_value, result.value)
            # Rounding of the final sums: 1e-12 absolute on losses up to 10.
            self.assertGreaterEqual(result.dual_value, truth - 1e-12, msg=str(rho))
            self.assertAlmostEqual(result.value, truth, delta=1e-9, msg=str(rho))
            self.assertLessEqual(result.kl, rho)
            self.assertLessEqual(
                decimal_kl_vector(result.weights, (0.5, 0.5)),
                Decimal(rho) * (1 + Decimal("1e-9")),
                msg=str(rho),
            )
            # Pinsker and the range bound the answer from above.
            self.assertLessEqual(
                result.value, 5.0 + 10.0 * math.sqrt(rho / 2.0) + 1e-12
            )

    def test_random_problems_keep_a_valid_bracket_over_many_radii(self) -> None:
        """Feasible weights and dual >= value for radii from 1e-40 to 0.5."""
        rng = random.Random(8128)
        for _ in range(150):
            n = rng.randint(2, 6)
            losses = [rng.uniform(-50.0, 900.0) for _ in range(n)]
            weights = [rng.uniform(0.05, 1.0) for _ in range(n)]
            rho = 10.0 ** rng.uniform(-40.0, -0.3)
            result = worst_case_expectation_kl(losses, weights, rho)
            spread = max(losses) - min(losses)
            self.assertLessEqual(result.kl, rho)
            self.assertGreaterEqual(result.dual_gap, 0.0)
            self.assertGreaterEqual(result.value, result.nominal_value - 1e-9)
            self.assertLessEqual(
                result.value,
                result.nominal_value + spread * math.sqrt(rho / 2.0) + 1e-9,
            )
            if result.regime == "interior":
                self.assertTrue(result.converged, msg=str((rho, losses)))
                self.assertLessEqual(result.dual_gap, 1e-9 * spread + 1e-12)

    def test_truncated_bisection_returns_feasible_weights(self) -> None:
        """D2: with any iteration cap the weights are feasible and the bound valid."""
        rho = 1e-4
        truth = 10.0 * float(
            decimal_two_point(Decimal("0.5"), Decimal(rho), precision=60, steps=200)
        )
        for cap in (1, 2, 3, 5, 8, 20):
            result = worst_case_expectation_kl(
                [0.0, 10.0], [0.5, 0.5], rho, max_iterations=cap
            )
            self.assertLessEqual(result.kl, rho, msg=str(cap))
            self.assertGreaterEqual(result.dual_gap, 0.0, msg=str(cap))
            self.assertGreaterEqual(result.dual_value, truth - 1e-12, msg=str(cap))
            self.assertLessEqual(result.value, truth + 1e-12, msg=str(cap))
            if cap <= 3:
                self.assertFalse(result.converged, msg=str(cap))

    def test_overflowing_loss_range_is_refused(self) -> None:
        """D6: a range that overflows is refused with a message about the range."""
        for call in (
            lambda: worst_case_expectation_tv([-1e308, 1e308], [0.5, 0.5], 0.1),
            lambda: worst_case_expectation_kl([-1e308, 1e308], [0.5, 0.5], 0.1),
        ):
            with self.assertRaises(ValueError) as caught:
                call()
            self.assertIn("range", str(caught.exception))
        # A huge but representable range still works.
        huge = worst_case_expectation_tv([-1e307, 1e307], [0.5, 0.5], 0.1)
        self.assertGreaterEqual(huge.dual_gap, -1e292)
        self.assertTrue(math.isfinite(huge.dual_bound))


def exact_tie_and_minimizers(
    losses: list[int], ints: list[int], alpha: Fraction
) -> tuple[bool, int, int]:
    """Return the tie flag and the exact minimizer interval ends (Fractions)."""
    total = sum(ints)
    probs = [Fraction(w, total) for w in ints]
    remaining = 1 - alpha
    take = [Fraction(0)] * len(losses)
    for index in sorted(range(len(losses)), key=lambda i: -losses[i]):
        take[index] = min(probs[index], remaining)
        remaining -= take[index]
        if remaining == 0:
            break
    last = max(
        (i for i in range(len(losses)) if take[i] > 0), key=lambda i: (-losses[i], i)
    )
    group = [i for i in range(len(losses)) if losses[i] == losses[last]]
    tie = len(group) > 1 and any(take[i] < probs[i] for i in group)
    cumulative = Fraction(0)
    lower = upper = None
    for value in sorted(set(losses)):
        cumulative += sum(probs[i] for i in range(len(losses)) if losses[i] == value)
        if lower is None and cumulative >= alpha:
            lower = value
        if upper is None and cumulative > alpha:
            upper = value
    assert lower is not None and upper is not None
    return tie, lower, upper


class QuantileTieAndIntervalTest(unittest.TestCase):
    """Tie flag and minimizer interval against exact arithmetic (D5, item 8)."""

    def test_reviewer_case_has_no_tie(self) -> None:
        """Rounding residue of the tail fill must not set the tie flag."""
        losses = [0.0, 2.0, 4.0, 1.0, -2.0, -2.0, 3.0]
        weights = [1.0, 0.0, 4.0, 2.0, 0.0, 3.0, 2.0]
        rep = cvar_representation(losses, 0.25, weights=weights)
        tie, lower, upper = exact_tie_and_minimizers(
            [0, 2, 4, 1, -2, -2, 3], [1, 0, 4, 2, 0, 3, 2], Fraction(1, 4)
        )
        self.assertFalse(tie)
        self.assertFalse(rep.quantile_tie)
        self.assertEqual(rep.eta_interval, (float(lower), float(upper)))

    def test_tie_at_a_group_edge(self) -> None:
        """A tail ending exactly at a group edge is no tie; one cutting it is."""
        edge = cvar_representation([3.0, 3.0, 1.0, 1.0], 0.5)
        self.assertFalse(edge.quantile_tie)
        cut = cvar_representation([3.0, 3.0, 1.0, 1.0], 0.75)
        self.assertTrue(cut.quantile_tie)
        thirds = cvar_representation([3.0, 3.0, 1.0], 1.0 / 3.0)
        self.assertFalse(thirds.quantile_tie)
        below = cvar_representation([3.0, 3.0, 1.0, 1.0, 1.0], 0.6)
        self.assertFalse(below.quantile_tie)
        inside = cvar_representation([3.0, 3.0, 1.0, 1.0, 1.0], 0.4)
        self.assertTrue(inside.quantile_tie)

    def test_flag_and_interval_against_exact_fractions(self) -> None:
        """2000 random cases with dyadic levels: flag and both interval ends."""
        rng = random.Random(1234)
        for _ in range(2000):
            n = rng.randint(1, 8)
            losses = [rng.randint(-3, 4) for _ in range(n)]
            ints = [rng.randint(0, 4) for _ in range(n)]
            if sum(ints) == 0:
                ints[0] = 1
            alpha = Fraction(rng.randint(1, 15), 16)
            tie, lower, upper = exact_tie_and_minimizers(losses, ints, alpha)
            rep = cvar_representation(
                [float(v) for v in losses],
                float(alpha),
                weights=[float(w) for w in ints],
            )
            self.assertEqual(rep.quantile_tie, tie, msg=str((losses, ints, alpha)))
            self.assertEqual(rep.eta_interval, (float(lower), float(upper)))

    def test_plateau_is_within_the_cumulative_tolerance(self) -> None:
        """A mass of 4e-11 past alpha still counts as a plateau (tolerance 1e-10)."""
        weights = [0.5 + 4e-11, 0.25 - 2e-11, 0.25 - 2e-11]
        rep = cvar_representation([0.0, 1.0, 2.0], 0.5, weights=weights)
        self.assertEqual(rep.eta_interval, (0.0, 1.0))
        # The exact minimizer is {0}: the function is slightly larger at 1.
        left = cvar_ru_objective(0.0, [0.0, 1.0, 2.0], 0.5, weights=weights)
        right = cvar_ru_objective(1.0, [0.0, 1.0, 2.0], 0.5, weights=weights)
        self.assertLess(left, right)
        self.assertLess(right - left, 1e-9)


class SmoothedRobustnessTest(unittest.TestCase):
    """Bracketing, convergence flag and tiny levels (review fixes D3, D4)."""

    def test_tiny_alpha_is_refused_quickly(self) -> None:
        """Alpha below about 1.1e-16 cannot be smoothed: refuse, never loop."""
        for alpha in (5e-17, 1e-17, 1e-300):
            started = time.perf_counter()
            with self.assertRaises(ValueError):
                smoothed_cvar([1.0, 2.0, 3.0], alpha, 1.0)
            self.assertLess(time.perf_counter() - started, 5.0)
        ok = smoothed_cvar([1.0, 2.0, 3.0], 1e-15, 1.0)
        self.assertTrue(ok.converged)
        self.assertGreaterEqual(ok.bias, -1e-9)

    def test_convergence_flag(self) -> None:
        """A truncated solve says so and claims no upper bias bound."""
        full = smoothed_cvar([0.0, 1.0, 4.0, 10.0], 0.625, 0.1)
        self.assertTrue(full.converged)
        cut = smoothed_cvar([0.0, 1.0, 4.0, 10.0], 0.625, 0.1, max_iterations=1)
        self.assertFalse(cut.converged)
        self.assertGreater(cut.bias, cut.bias_bound)
        self.assertGreaterEqual(cut.bias, 0.0)


if __name__ == "__main__":
    unittest.main()
