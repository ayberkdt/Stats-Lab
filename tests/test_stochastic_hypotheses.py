"""Streaming sample means of SAA and checked hypotheses of SVRG and SAGA (ADR-0456).

Expected values come from routes that do not use the code under test: exact
``Fraction`` arithmetic (the sample mean and variance of the losses at the
returned point, the exact ridge optimum, the optimum on a box by enumeration
of the active sets, the eigenvalues of a 2 by 2 matrix from its characteristic
polynomial), the formulas of the two theorems written out again from the text
of the papers, and the numbers of ADR-0437 re-derived by hand. The rows
MR-10-04 and MR-10-02 of the ledger are the targets.

The bound checks compare a mean over several seeds with the bound on an
expectation; they are bound checks, not rate fits, and each has a wide margin
(the observed value is far below the bound).
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import unittest
from fractions import Fraction

from uncertis.core import RandomStream
from uncertis.numerics.optimize import (
    ScenarioProvider,
    ScenarioSet,
    replicated_saa,
    saga_minimize,
    solve_saa,
    svrg_minimize,
)
from uncertis.numerics.optimize.stochastic.variance_reduced import (
    ConvergenceTheoremCheck,
    saga_initial_quantity,
    saga_theorem_check,
    svrg_theorem_check,
)

Vector = tuple[float, ...]


def normal_sampler(stream: RandomStream) -> float:
    """Draw one N(1, 4) realization from the stream (top level for spawn)."""
    return stream.generator().gauss(1.0, 2.0)


def quad_loss(x: Vector, xi: float) -> float:
    """Return ``(x - xi)^2 / 2`` for a scalar decision."""
    return 0.5 * (x[0] - xi) ** 2


def quad_grad(x: Vector, xi: float) -> Vector:
    """Return the derivative ``x - xi`` of :func:`quad_loss`."""
    return (x[0] - xi,)


def exact_quad_losses(x: float, xis: list[float]) -> list[Fraction]:
    """Exact per-scenario losses at the float point ``x`` (independent route)."""
    point = Fraction(x)
    return [(point - Fraction(xi)) ** 2 / 2 for xi in xis]


def exact_weighted_moments(
    losses: list[Fraction], weights: list[Fraction]
) -> tuple[Fraction, Fraction, Fraction]:
    """Weighted mean, reliability-weights variance and effective size, exactly."""
    total = sum(weights, Fraction(0))
    mean = sum((w * v for w, v in zip(weights, losses, strict=True)), Fraction(0))
    mean /= total
    spread = sum(
        (w * (v - mean) ** 2 for w, v in zip(weights, losses, strict=True)),
        Fraction(0),
    )
    squares = sum((w * w for w in weights), Fraction(0))
    return mean, spread / (total - squares / total), total * total / squares


class StreamingSaaTests(unittest.TestCase):
    """MR-10-04: the SAA results report sample moments from the streaming code."""

    def setUp(self) -> None:
        """Draw one fixed batch of 40 scenarios."""
        provider = ScenarioProvider(normal_sampler, 4562026, block_size=16)
        self.batch = provider.draw(40)
        self.xis = [float(s.value) for s in self.batch.scenarios]

    def test_streaming_value_and_variance_match_exact_moments(self) -> None:
        """Mean, variance and standard error at the returned point, in Fraction."""
        res = solve_saa(quad_loss, self.batch, (0.0,), gradient=quad_grad)
        losses = exact_quad_losses(res.x[0], self.xis)
        n = len(losses)
        mean = sum(losses, Fraction(0)) / n
        var = sum(((v - mean) ** 2 for v in losses), Fraction(0)) / (n - 1)
        self.assertAlmostEqual(res.value_streaming, float(mean), delta=1e-13)
        self.assertAlmostEqual(res.loss_variance, float(var), delta=1e-12)
        self.assertAlmostEqual(
            res.value_standard_error, math.sqrt(float(var) / n), delta=1e-13
        )

    def test_value_keeps_the_exactly_rounded_sum(self) -> None:
        """``value`` is still the fsum mean, the streaming mean is a separate field."""
        res = solve_saa(quad_loss, self.batch, (0.0,), gradient=quad_grad)
        fsum_mean = math.fsum(quad_loss(res.x, xi) for xi in self.xis) / len(self.xis)
        self.assertEqual(res.value, fsum_mean)
        self.assertAlmostEqual(res.value_streaming, res.value, delta=1e-13)

    def test_weights_follow_the_reliability_convention(self) -> None:
        """Weighted batch: mean, variance and effective size against Fraction."""
        weights = [Fraction(1 + (i % 4), 2) for i in range(len(self.xis))]
        batch = ScenarioSet.from_values(self.xis, weights=[float(w) for w in weights])
        res = solve_saa(quad_loss, batch, (0.0,), gradient=quad_grad)
        losses = exact_quad_losses(res.x[0], self.xis)
        mean, var, ess = exact_weighted_moments(losses, weights)
        self.assertAlmostEqual(res.value_streaming, float(mean), delta=1e-13)
        self.assertAlmostEqual(res.loss_variance, float(var), delta=1e-12)
        self.assertAlmostEqual(
            res.value_standard_error, math.sqrt(float(var / ess)), delta=1e-13
        )

    def test_no_extra_evaluations_for_the_moments(self) -> None:
        """The loss callback is called exactly as often as the result counts."""
        calls = 0

        def counted(x: Vector, xi: float) -> float:
            nonlocal calls
            calls += 1
            return quad_loss(x, xi)

        res = solve_saa(counted, self.batch, (0.0,), gradient=quad_grad)
        self.assertEqual(calls, res.loss_evaluations)

    def test_exclude_policy_leaves_the_failed_scenario_out(self) -> None:
        """An excluded scenario is not in the streaming moments either."""
        bad = self.xis[7]

        def flaky(x: Vector, xi: float) -> float:
            if xi == bad:
                raise ValueError("simulated failure")
            return quad_loss(x, xi)

        res = solve_saa(
            flaky, self.batch, (0.0,), gradient=quad_grad, failure="exclude"
        )
        kept = [xi for xi in self.xis if xi != bad]
        losses = exact_quad_losses(res.x[0], kept)
        n = len(losses)
        mean = sum(losses, Fraction(0)) / n
        var = sum(((v - mean) ** 2 for v in losses), Fraction(0)) / (n - 1)
        self.assertGreater(res.failed_visits, 0)
        self.assertAlmostEqual(res.value_streaming, float(mean), delta=1e-13)
        self.assertAlmostEqual(res.loss_variance, float(var), delta=1e-12)

    def test_penalty_policy_counts_the_penalty_as_a_loss(self) -> None:
        """A penalised scenario enters the streaming moments with its penalty."""
        bad = self.xis[7]

        def flaky(x: Vector, xi: float) -> float:
            if xi == bad:
                raise ValueError("simulated failure")
            return quad_loss(x, xi)

        res = solve_saa(
            flaky,
            self.batch,
            (0.0,),
            gradient=quad_grad,
            failure="penalty",
            penalty=100.0,
        )
        losses = [
            Fraction(100) if xi == bad else v
            for xi, v in zip(
                self.xis, exact_quad_losses(res.x[0], self.xis), strict=True
            )
        ]
        n = len(losses)
        mean = sum(losses, Fraction(0)) / n
        var = sum(((v - mean) ** 2 for v in losses), Fraction(0)) / (n - 1)
        self.assertAlmostEqual(res.value_streaming, float(mean), delta=1e-12)
        self.assertAlmostEqual(res.loss_variance, float(var), delta=1e-10)

    def test_one_scenario_has_no_variance(self) -> None:
        """A single scenario gives a mean and ``nan`` for variance and error."""
        batch = ScenarioSet.from_values([1.5])
        res = solve_saa(quad_loss, batch, (0.0,), gradient=quad_grad)
        self.assertAlmostEqual(res.value_streaming, res.value, delta=1e-15)
        self.assertTrue(math.isnan(res.loss_variance))
        self.assertTrue(math.isnan(res.value_standard_error))

    def test_replicated_saa_streaming_fields_match_exact_moments(self) -> None:
        """Holdout means and errors and the lower bound, against Fraction."""
        provider = ScenarioProvider(normal_sampler, 91, block_size=16)
        report = replicated_saa(
            quad_loss,
            provider,
            (0.0,),
            n_scenarios=30,
            n_replicates=4,
            n_holdout=50,
            gradient=quad_grad,
        )
        holdout = provider.draw(50, partition="holdout", replicate=0)
        xis = [float(s.value) for s in holdout.scenarios]
        self.assertEqual(len(report.holdout_values_streaming), 4)
        for rep, mean_s, se_s, mean_f, se_f in zip(
            report.replicates,
            report.holdout_values_streaming,
            report.holdout_ses_streaming,
            report.holdout_values,
            report.holdout_ses,
            strict=True,
        ):
            losses = exact_quad_losses(rep.x[0], xis)
            n = len(losses)
            mean = sum(losses, Fraction(0)) / n
            var = sum(((v - mean) ** 2 for v in losses), Fraction(0)) / (n - 1)
            self.assertAlmostEqual(mean_s, float(mean), delta=1e-13)
            self.assertAlmostEqual(se_s, math.sqrt(float(var) / n), delta=1e-13)
            self.assertAlmostEqual(mean_s, mean_f, delta=1e-13)
            self.assertAlmostEqual(se_s, se_f, delta=1e-13)
        values = [Fraction(r.value) for r in report.replicates]
        mean = sum(values, Fraction(0)) / 4
        var = sum(((v - mean) ** 2 for v in values), Fraction(0)) / 3
        self.assertAlmostEqual(report.lower_bound_streaming, float(mean), delta=1e-13)
        self.assertAlmostEqual(
            report.lower_bound_se_streaming, math.sqrt(float(var) / 4), delta=1e-13
        )
        self.assertAlmostEqual(
            report.lower_bound_streaming, report.lower_bound_estimate, delta=1e-13
        )

    def test_single_replicate_has_no_standard_error(self) -> None:
        """One replicate: the streaming standard errors are ``nan`` like the others."""
        provider = ScenarioProvider(normal_sampler, 3, block_size=16)
        report = replicated_saa(
            quad_loss,
            provider,
            (0.0,),
            n_scenarios=20,
            n_replicates=1,
            n_holdout=20,
            gradient=quad_grad,
        )
        self.assertTrue(math.isnan(report.lower_bound_se_streaming))
        self.assertTrue(math.isnan(report.lower_bound_se))
        self.assertTrue(all(math.isfinite(v) for v in report.holdout_ses_streaming))

    def test_no_import_cycle_in_either_order(self) -> None:
        """Layer 1 siblings: both packages import cleanly as the first import."""
        for first, second in (
            ("uncertis.stats.descriptive", "uncertis.numerics.optimize"),
            ("uncertis.numerics.optimize", "uncertis.stats.descriptive"),
        ):
            code = f"import {first}\nimport {second}\n"
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
            done = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                check=False,
                env=env,
            )
            self.assertEqual(done.returncode, 0, done.stderr)


# --------------------------------------------------------------------------
# Ridge least squares with exact constants.
#
# Data: eight rows a_i in Z^2 with A'A = [[11, 4], [4, 17]]. The characteristic
# polynomial of A'A is t^2 - 28 t + 171 = (t - 9)(t - 19), so the eigenvalues
# of G = A'A / 8 are 9/8 and 19/8 exactly (checked in the test below).
# f_i(x) = (a_i.x - b_i)^2 / 2 + (lam / 2) |x|^2 with lam = 1, so that
#   mu    = lam = 1                       (a_i a_i' has a zero eigenvalue),
#   L     = max_i |a_i|^2 + lam = 6       (largest eigenvalue of a_i a_i' + lam),
#   gamma = lambda_min(G) + lam = 17/8    (strong convexity of the average),
#   L_f   = lambda_max(G) + lam = 27/8    (smoothness of the average).
# --------------------------------------------------------------------------

ROWS = [(-1, 1), (1, -1), (0, 2), (0, -2), (1, 2), (-2, -1), (2, 1), (0, 1)]
TARGETS = [3, -1, 2, 4, -2, 1, 0, 5]
LAM = Fraction(1)
N = len(ROWS)
MU = Fraction(1)
L_COMPONENT = Fraction(6)
GAMMA_AVERAGE = Fraction(17, 8)
L_AVERAGE = Fraction(27, 8)
START = (3.0, -3.0)


def component(x: Vector, i: int) -> tuple[float, Vector]:
    """Float loss and gradient of component ``i``."""
    a = ROWS[i]
    r = a[0] * x[0] + a[1] * x[1] - TARGETS[i]
    loss = 0.5 * r * r + 0.5 * float(LAM) * (x[0] * x[0] + x[1] * x[1])
    return loss, (r * a[0] + float(LAM) * x[0], r * a[1] + float(LAM) * x[1])


def exact_value(x: tuple[Fraction, Fraction]) -> Fraction:
    """Exact objective of the ridge problem."""
    total = Fraction(0)
    for a, b in zip(ROWS, TARGETS, strict=True):
        r = a[0] * x[0] + a[1] * x[1] - b
        total += r * r / 2 + LAM / 2 * (x[0] * x[0] + x[1] * x[1])
    return total / N


def exact_gradient(x: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    """Exact gradient of the average."""
    g0 = g1 = Fraction(0)
    for a, b in zip(ROWS, TARGETS, strict=True):
        r = a[0] * x[0] + a[1] * x[1] - b
        g0 += r * a[0] + LAM * x[0]
        g1 += r * a[1] + LAM * x[1]
    return g0 / N, g1 / N


def exact_unconstrained_optimum() -> tuple[Fraction, Fraction]:
    """Solve ``(G + lam I) x = A'b / n`` by Cramer's rule."""
    h00 = Fraction(11, N) + LAM
    h11 = Fraction(17, N) + LAM
    h01 = Fraction(4, N)
    c0 = Fraction(sum(a[0] * b for a, b in zip(ROWS, TARGETS, strict=True)), N)
    c1 = Fraction(sum(a[1] * b for a, b in zip(ROWS, TARGETS, strict=True)), N)
    det = h00 * h11 - h01 * h01
    return (c0 * h11 - h01 * c1) / det, (h00 * c1 - h01 * c0) / det


def exact_box_optimum(low: Fraction, high: Fraction) -> tuple[Fraction, Fraction]:
    """Minimizer on ``[low, high]^2`` by enumerating the active sets."""
    h00 = Fraction(11, N) + LAM
    h11 = Fraction(17, N) + LAM
    h01 = Fraction(4, N)
    c0 = Fraction(sum(a[0] * b for a, b in zip(ROWS, TARGETS, strict=True)), N)
    c1 = Fraction(sum(a[1] * b for a, b in zip(ROWS, TARGETS, strict=True)), N)
    candidates = [exact_unconstrained_optimum()]
    for bound in (low, high):
        candidates.append((bound, (c1 - h01 * bound) / h11))
        candidates.append(((c0 - h01 * bound) / h00, bound))
        for other in (low, high):
            candidates.append((bound, other))
    feasible = [p for p in candidates if low <= p[0] <= high and low <= p[1] <= high]
    return min(feasible, key=exact_value)


def exact_gap(x: Vector, optimum: tuple[Fraction, Fraction]) -> Fraction:
    """Exact ``F(x) - F*`` of a float point."""
    return exact_value((Fraction(x[0]), Fraction(x[1]))) - exact_value(optimum)


def exact_distance_squared(x: Vector, optimum: tuple[Fraction, Fraction]) -> Fraction:
    """Exact squared distance of a float point to the optimum."""
    return (Fraction(x[0]) - optimum[0]) ** 2 + (Fraction(x[1]) - optimum[1]) ** 2


class RidgeFixtureTests(unittest.TestCase):
    """The constants of the ridge fixture are exact, not assumed."""

    def test_eigenvalues_of_the_gram_matrix(self) -> None:
        """9/8 and 19/8 are roots of ``det(G - t I)`` and add up to the trace."""
        s11 = sum(a[0] * a[0] for a in ROWS)
        s22 = sum(a[1] * a[1] for a in ROWS)
        s12 = sum(a[0] * a[1] for a in ROWS)
        self.assertEqual((s11, s22, s12), (11, 17, 4))
        for t in (Fraction(9, 8), Fraction(19, 8)):
            det = (Fraction(s11, N) - t) * (Fraction(s22, N) - t) - Fraction(
                s12, N
            ) ** 2
            self.assertEqual(det, 0)
        self.assertEqual(Fraction(9, 8) + Fraction(19, 8), Fraction(s11 + s22, N))
        self.assertEqual(Fraction(9, 8) + LAM, GAMMA_AVERAGE)
        self.assertEqual(Fraction(19, 8) + LAM, L_AVERAGE)

    def test_component_constants(self) -> None:
        """``L = max |a_i|^2 + lam``; every ``a_i a_i'`` is singular, so mu = lam."""
        self.assertEqual(max(a[0] ** 2 + a[1] ** 2 for a in ROWS) + LAM, L_COMPONENT)
        self.assertEqual(MU, LAM)

    def test_optimum_has_zero_gradient(self) -> None:
        """The exact optimum is stationary."""
        self.assertEqual(exact_gradient(exact_unconstrained_optimum()), (0, 0))

    def test_quadratic_identity_gap_equals_half_form(self) -> None:
        """``F(x) - F* = (x - x*)' H (x - x*) / 2``, so ``<= (L_f / 2) |x - x*|^2``."""
        opt = exact_unconstrained_optimum()
        x = (Fraction(3, 7), Fraction(-5, 3))
        d0, d1 = x[0] - opt[0], x[1] - opt[1]
        h00, h11, h01 = Fraction(11, N) + LAM, Fraction(17, N) + LAM, Fraction(4, N)
        form = (h00 * d0 * d0 + 2 * h01 * d0 * d1 + h11 * d1 * d1) / 2
        self.assertEqual(exact_value(x) - exact_value(opt), form)
        self.assertLessEqual(form, L_AVERAGE / 2 * (d0 * d0 + d1 * d1))


class TheoremCheckTests(unittest.TestCase):
    """MR-10-02: the hypotheses and the factors of the two theorems."""

    def test_svrg_alpha_hand_case(self) -> None:
        """``L = 2, gamma = 1, eta = 1/16, m = 100``: alpha by hand in Fraction."""
        eta = Fraction(1, 16)
        room = 1 - 2 * 2 * eta
        alpha = 1 / (1 * eta * room * 100) + 2 * 2 * eta / room
        self.assertEqual(alpha, Fraction(41, 75))
        check = svrg_theorem_check(
            smoothness=2.0, strong_convexity=1.0, step_size=1 / 16, steps_per_epoch=100
        )
        self.assertTrue(check.applies)
        self.assertIsNotNone(check.factor)
        self.assertAlmostEqual(check.factor or 0.0, float(alpha), delta=1e-15)
        self.assertEqual(check.unit, "stage")
        self.assertEqual(check.reasons, ())
        self.assertAlmostEqual(check.bound(3, 10.0), float(alpha) ** 3 * 10.0)

    def test_adr_0437_setting_is_outside_the_theorem(self) -> None:
        """The ADR-0437 setting has alpha > 1; the least admissible m is 83."""
        eta = 0.1 / 6.0
        base = {"smoothness": 6.0, "strong_convexity": 1.21, "step_size": eta}
        out = svrg_theorem_check(steps_per_epoch=48, **base)
        self.assertFalse(out.applies)
        self.assertIsNone(out.factor)
        self.assertTrue(any("alpha < 1" in r for r in out.reasons))
        # exact least m with alpha < 1 (Fractions, independent of the module)
        e = Fraction(1, 60)
        room = 1 - 2 * 6 * e
        g = Fraction(121, 100)
        least = next(
            m for m in range(1, 1000) if 1 / (g * e * room * m) + 2 * 6 * e / room < 1
        )
        self.assertEqual(least, 83)
        self.assertFalse(svrg_theorem_check(steps_per_epoch=82, **base).applies)
        self.assertTrue(svrg_theorem_check(steps_per_epoch=83, **base).applies)

    def test_svrg_refusals(self) -> None:
        """Option I, a box, a long step, gamma above L and bad input are refused."""
        good = {
            "smoothness": 2.0,
            "strong_convexity": 1.0,
            "step_size": 1 / 16,
            "steps_per_epoch": 100,
        }
        for change, needle in (
            ({"snapshot": "last"}, "option II"),
            ({"bounds": (0.0, 1.0)}, "unconstrained"),
            ({"components_convex": False}, "components convex"),
            ({"step_size": 0.25}, "1 - 2 L eta"),
            ({"step_size": 0.3}, "1 - 2 L eta"),
            ({"strong_convexity": 3.0}, "gamma <= L"),
        ):
            with self.subTest(change=change):
                check = svrg_theorem_check(**{**good, **change})
                self.assertFalse(check.applies)
                self.assertIsNone(check.factor)
                self.assertTrue(any(needle in r for r in check.reasons), check.reasons)
                with self.assertRaises(ValueError):
                    check.bound(1, 1.0)
        for bad in (
            {"smoothness": 0.0},
            {"smoothness": math.nan},
            {"strong_convexity": -1.0},
            {"step_size": math.inf},
            {"steps_per_epoch": 0},
            {"steps_per_epoch": 2.5},
            {"snapshot": "median"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                svrg_theorem_check(**{**good, **bad})
        with self.assertRaises(TypeError):
            svrg_theorem_check(**{**good, "step_size": True})
        with self.assertRaises(TypeError):
            svrg_theorem_check(**{**good, "smoothness": "2"})

    def test_saga_factor_hand_case(self) -> None:
        """``mu = 1, L = 6, n = 8``: step 1/28 and factor 27/28 per step."""
        check = saga_theorem_check(
            n=8, component_strong_convexity=1.0, smoothness=6.0, step_size=1 / 28
        )
        self.assertTrue(check.applies)
        self.assertEqual(check.unit, "step")
        self.assertAlmostEqual(check.factor or 0.0, 27 / 28, delta=1e-15)
        self.assertAlmostEqual(
            saga_initial_quantity(
                n=8,
                component_strong_convexity=1.0,
                smoothness=6.0,
                distance_squared=2.0,
                gap=14.0,
            ),
            2.0 + 8 / 14 * 14.0,
            delta=1e-15,
        )

    def test_adr_0437_saga_step_exceeds_the_theorem_step(self) -> None:
        """With mu = 0.5, n = 24, L = 6 the theorem step is 1/36, not 0.2 / L."""
        theorem_step = Fraction(1, 2 * (Fraction(1, 2) * 24 + 6))
        self.assertEqual(theorem_step, Fraction(1, 36))
        self.assertGreater(Fraction(1, 30), theorem_step)
        check = saga_theorem_check(
            n=24, component_strong_convexity=0.5, smoothness=6.0, step_size=0.2 / 6.0
        )
        self.assertFalse(check.applies)
        self.assertTrue(any("step" in r for r in check.reasons))
        self.assertTrue(
            saga_theorem_check(
                n=24, component_strong_convexity=0.5, smoothness=6.0, step_size=1 / 36
            ).applies
        )

    def test_saga_refusals_and_box(self) -> None:
        """A modulus above L and bad input are refused; a box is a proximal note."""
        with_box = saga_theorem_check(
            n=8,
            component_strong_convexity=1.0,
            smoothness=6.0,
            step_size=1 / 28,
            bounds=(-1.0, 1.0),
        )
        self.assertTrue(with_box.applies)
        self.assertTrue(any(h.name == "proximal form" for h in with_box.hypotheses))
        over = saga_theorem_check(
            n=8, component_strong_convexity=7.0, smoothness=6.0, step_size=1 / 110
        )
        self.assertFalse(over.applies)
        self.assertTrue(any("mu <= L" in r for r in over.reasons))
        for bad in (
            {"n": 0},
            {"n": True},
            {"component_strong_convexity": 0.0},
            {"smoothness": -2.0},
            {"step_size": math.nan},
        ):
            args = {
                "n": 8,
                "component_strong_convexity": 1.0,
                "smoothness": 6.0,
                "step_size": 1 / 28,
            }
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                saga_theorem_check(**{**args, **bad})
        with self.assertRaises(ValueError):
            saga_initial_quantity(
                n=8,
                component_strong_convexity=1.0,
                smoothness=6.0,
                distance_squared=-1.0,
                gap=0.0,
            )
        for kwarg in ("step_size", "smoothness", "component_strong_convexity"):
            with self.subTest(non_real=kwarg), self.assertRaises(TypeError):
                saga_theorem_check(
                    **{
                        "n": 8,
                        "component_strong_convexity": 1.0,
                        "smoothness": 6.0,
                        "step_size": 1 / 28,
                        kwarg: True,
                    }
                )

    def test_saga_declaration_and_step_tolerance(self) -> None:
        """A false strong-convexity declaration fails; the step is not fuzzy."""
        base = {"n": 8, "component_strong_convexity": 1.0, "smoothness": 6.0}
        step = 1 / 28
        declared_false = saga_theorem_check(
            step_size=step, components_strongly_convex=False, **base
        )
        self.assertFalse(declared_false.applies)
        self.assertTrue(
            any("components strongly convex" in r for r in declared_false.reasons)
        )
        self.assertTrue(saga_theorem_check(step_size=step, **base).applies)
        for factor in (1 + 1e-8, 1 - 1e-8):
            with self.subTest(factor=factor):
                self.assertFalse(
                    saga_theorem_check(step_size=step * factor, **base).applies
                )
        self.assertTrue(
            saga_theorem_check(step_size=math.nextafter(step, 1.0), **base).applies
        )

    def test_bound_arguments_are_checked(self) -> None:
        """Counts and initial values that make no sense are refused."""
        check = svrg_theorem_check(
            smoothness=2.0, strong_convexity=1.0, step_size=1 / 16, steps_per_epoch=100
        )
        self.assertIsInstance(check, ConvergenceTheoremCheck)
        for units, initial in (
            (-1, 1.0),
            (True, 1.0),
            (1.5, 1.0),
            (1, -1.0),
            (1, math.nan),
        ):
            with (
                self.subTest(units=units, initial=initial),
                self.assertRaises(ValueError),
            ):
                check.bound(units, initial)  # type: ignore[arg-type]


class RidgeBoundTests(unittest.TestCase):
    """Runs of SVRG option II and SAGA stay below the bounds of the theorems."""

    SEEDS = tuple(range(40))

    def test_svrg_option_two_stays_below_the_bound(self) -> None:
        """Mean exact gap after s stages is below ``alpha^s`` times the initial gap."""
        eta = 1 / (8 * float(L_COMPONENT))
        m = 150
        check = svrg_theorem_check(
            smoothness=float(L_COMPONENT),
            strong_convexity=float(GAMMA_AVERAGE),
            step_size=eta,
            steps_per_epoch=m,
        )
        self.assertTrue(check.applies, check.reasons)
        optimum = exact_unconstrained_optimum()
        gap0 = float(exact_gap(START, optimum))
        self.assertGreater(gap0, 10.0)
        worst = 0.0
        for stages in (1, 2, 3, 4):
            bound = check.bound(stages, gap0)
            total = 0.0
            for seed in self.SEEDS:
                res = svrg_minimize(
                    component,
                    N,
                    START,
                    step_size=eta,
                    epochs=stages,
                    steps_per_epoch=m,
                    snapshot="random",
                    seed=seed,
                )
                self.assertEqual(res.epochs_completed, stages)
                total += float(exact_gap(res.x, optimum))
            mean = total / len(self.SEEDS)
            worst = max(worst, mean / bound)
            self.assertLessEqual(mean, bound, f"stages={stages}")
        self.assertLess(worst, 1.0)

    def test_saga_stays_below_the_bound_on_distance_and_gap(self) -> None:
        """Mean ``|x_k - x*|^2`` is at most the corollary's bound; so is the gap."""
        step = 1 / (2 * (float(MU) * N + float(L_COMPONENT)))
        check = saga_theorem_check(
            n=N,
            component_strong_convexity=float(MU),
            smoothness=float(L_COMPONENT),
            step_size=step,
        )
        self.assertTrue(check.applies, check.reasons)
        optimum = exact_unconstrained_optimum()
        dist0 = exact_distance_squared(START, optimum)
        gap0 = exact_gap(START, optimum)
        initial = saga_initial_quantity(
            n=N,
            component_strong_convexity=float(MU),
            smoothness=float(L_COMPONENT),
            distance_squared=float(dist0),
            gap=float(gap0),
        )
        for epochs in (2, 5, 10):
            steps = epochs * N
            bound = check.bound(steps, initial)
            dist_total = gap_total = 0.0
            for seed in self.SEEDS:
                res = saga_minimize(
                    component, N, START, step_size=step, epochs=epochs, seed=seed
                )
                self.assertEqual(res.iterations, steps)
                dist = exact_distance_squared(res.x, optimum)
                gap = exact_gap(res.x, optimum)
                self.assertLessEqual(gap, L_AVERAGE / 2 * dist)
                dist_total += float(dist)
                gap_total += float(gap)
            self.assertLessEqual(
                dist_total / len(self.SEEDS), bound, f"epochs={epochs}"
            )
            self.assertLessEqual(
                gap_total / len(self.SEEDS),
                float(L_AVERAGE) / 2 * bound,
                f"epochs={epochs}",
            )

    def test_saga_on_a_box_stays_below_the_proximal_bound(self) -> None:
        """Box ``[-1/4, 1/4]^2``: x* is the box optimum and ``f'(x*) != 0``."""
        low, high = Fraction(-1, 4), Fraction(1, 4)
        optimum = exact_box_optimum(low, high)
        self.assertTrue(any(abs(v) == high for v in optimum), optimum)
        grad = exact_gradient(optimum)
        self.assertNotEqual(grad, (0, 0))
        step = 1 / (2 * (float(MU) * N + float(L_COMPONENT)))
        check = saga_theorem_check(
            n=N,
            component_strong_convexity=float(MU),
            smoothness=float(L_COMPONENT),
            step_size=step,
            bounds=(float(low), float(high)),
        )
        self.assertTrue(check.applies, check.reasons)
        x0 = (Fraction(1, 4), Fraction(-1, 4))
        dist0 = exact_distance_squared((0.25, -0.25), optimum)
        linear = grad[0] * (x0[0] - optimum[0]) + grad[1] * (x0[1] - optimum[1])
        gap0 = exact_value(x0) - linear - exact_value(optimum)
        self.assertGreaterEqual(gap0, 0)
        initial = saga_initial_quantity(
            n=N,
            component_strong_convexity=float(MU),
            smoothness=float(L_COMPONENT),
            distance_squared=float(dist0),
            gap=float(gap0),
        )
        for epochs in (2, 5, 10):
            bound = check.bound(epochs * N, initial)
            total = 0.0
            for seed in self.SEEDS:
                res = saga_minimize(
                    component,
                    N,
                    (0.25, -0.25),
                    step_size=step,
                    epochs=epochs,
                    bounds=(float(low), float(high)),
                    seed=seed,
                )
                total += float(exact_distance_squared(res.x, optimum))
            self.assertLessEqual(total / len(self.SEEDS), bound, f"epochs={epochs}")

    def test_bound_is_not_vacuous(self) -> None:
        """The bound after 10 SAGA epochs is below the initial value, and shrinks."""
        check = saga_theorem_check(
            n=N, component_strong_convexity=1.0, smoothness=6.0, step_size=1 / 28
        )
        self.assertLess(check.bound(10 * N, 1.0), 0.1)
        self.assertGreater(check.bound(N, 1.0), check.bound(2 * N, 1.0))


if __name__ == "__main__":
    unittest.main()
