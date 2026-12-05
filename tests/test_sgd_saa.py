"""Tests for SGD, projected SGD, averaging, scenario batches and SAA (ADR-0390).

Expected values come from routes that do not use the code under test: exact
``Fraction`` arithmetic, closed forms derived in the ADR, an independent
rewrite of the seed derivation, and recursions written out in the tests. The
fixtures MI-47, MI-48, MI-50, MI-51 and MI-52 are named in the docstrings.
"""

from __future__ import annotations

import math
import os
import random
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any

from uncertis.foundations import BlockExecutionError, RandomStream
from uncertis.optimization import (
    PowerDecayStep,
    SAAValidationReport,
    SampleAverageObjective,
    SampleFailureError,
    Scenario,
    ScenarioProvider,
    ScenarioSet,
    box_gradient_mapping,
    finite_sum_objective,
    replicated_saa,
    sgd_minimize,
    solve_saa,
    streaming_objective,
)

_M = (1 << 64) - 1


def _mix(state: int) -> int:
    """SplitMix64 finalizer written out again from its definition."""
    z = (state + 0x9E3779B97F4A7C15) & _M
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M
    return z ^ (z >> 31)


def _key(key: int | str) -> int:
    """Encode a path key as the stream rule does (independent rewrite)."""
    if isinstance(key, int):
        return _mix(key & _M)
    state = 0x6A09E667F3BCC909
    for byte in key.encode("utf-8"):
        state = _mix(state ^ byte)
    return state


def _path_seed(root: int, *path: int | str) -> int:
    """Child seed of ``root`` along ``path`` (independent rewrite)."""
    state = _mix(root)
    for key in path:
        state = _mix(state ^ _key(key))
    return state


def _scenario_seed(
    root: int, partition: str, replicate: int, block: int, sample: int
) -> int:
    """Seed of one scenario by the documented lineage, recomputed here."""
    rep_root = _path_seed(root, "scenarios", partition, replicate)
    block_seed = _path_seed(rep_root, "block", block)
    return _path_seed(block_seed, "scenario", sample)


MU, SIGMA = 1.0, 2.0


def normal_sampler(stream: RandomStream) -> float:
    """Draw one N(1, 4) realization from the stream (top level for spawn)."""
    return stream.generator().gauss(MU, SIGMA)


def sign_sampler(stream: RandomStream) -> float:
    """Draw -1 or 3 with equal probability (the fixture MI-47)."""
    return -1.0 if stream.generator().random() < 0.5 else 3.0


def vector_sampler(stream: RandomStream) -> tuple[float, float]:
    """Draw a pair of numbers, to test sequence-valued realizations."""
    rng = stream.generator()
    return (rng.random(), rng.gauss(0.0, 1.0))


def quad_loss(x: tuple[float, ...], xi: float) -> float:
    """Return ``(x - xi)^2 / 2`` for a scalar decision."""
    return 0.5 * (x[0] - xi) ** 2


def quad_grad(x: tuple[float, ...], xi: float) -> tuple[float, ...]:
    """Return the derivative ``x - xi`` of :func:`quad_loss`."""
    return (x[0] - xi,)


class ScenarioLineageTests(unittest.TestCase):
    """MI-52: identifiers, seeds and aggregates do not depend on the workers."""

    def setUp(self) -> None:
        """Create a provider with four blocks of 16 scenarios."""
        self.provider = ScenarioProvider(normal_sampler, 20261204, block_size=16)

    def test_seeds_and_values_follow_the_documented_lineage(self) -> None:
        """Each scenario seed equals an independent derivation of the path."""
        batch = self.provider.draw(50, partition="tuning", replicate=3)
        self.assertEqual(batch.sample_ids, tuple(range(50)))
        for scenario in batch.scenarios:
            sid = scenario.sample_id
            seed = _scenario_seed(20261204, "tuning", 3, sid // 16, sid)
            self.assertEqual(scenario.seed, seed)
            self.assertEqual(scenario.value, random.Random(seed).gauss(MU, SIGMA))

    def test_partitions_and_replicates_use_different_streams(self) -> None:
        """No seed is shared between partitions or replicates of one root."""
        seeds: set[int] = set()
        total = 0
        for partition in ("optimization", "tuning", "holdout"):
            for replicate in (0, 1):
                batch = self.provider.draw(40, partition=partition, replicate=replicate)
                seeds.update(s.seed for s in batch.scenarios if s.seed is not None)
                total += 40
        self.assertEqual(len(seeds), total)

    def test_serial_thread_and_process_agree(self) -> None:
        """MI-52: ids, seeds, values and the digest are identical for 1, 2, 4."""
        reference = self.provider.draw(100)
        cases = [("thread", 1), ("thread", 2), ("thread", 4), ("process", 2)]
        for executor, workers in cases:
            with self.subTest(executor=executor, workers=workers):
                other = self.provider.draw(100, executor=executor, workers=workers)
                self.assertEqual(other.sample_ids, reference.sample_ids)
                self.assertEqual(
                    [s.seed for s in other.scenarios],
                    [s.seed for s in reference.scenarios],
                )
                self.assertEqual(other.values, reference.values)
                self.assertEqual(other.digest(), reference.digest())

    def test_aggregates_are_bitwise_equal_across_workers(self) -> None:
        """MI-52: the sample-average value and gradient do not change by a bit."""
        results = []
        for executor, workers in (("serial", 1), ("thread", 2), ("thread", 4)):
            batch = self.provider.draw(100, executor=executor, workers=workers)
            objective = SampleAverageObjective(batch, quad_loss, quad_grad)
            results.append(objective.value_and_gradient((0.3,)))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])

    def test_aggregate_is_the_exact_rounded_mean(self) -> None:
        """The value equals the mean computed from exact fractions."""
        batch = self.provider.draw(37)
        objective = SampleAverageObjective(batch, quad_loss, quad_grad)
        x = Fraction(3, 8)
        exact = sum((x - Fraction(v)) ** 2 / 2 for v in batch.values) / 37
        self.assertAlmostEqual(objective.value((float(x),)), float(exact), places=14)

    def test_digest_excludes_values_but_not_lineage(self) -> None:
        """The digest changes with the partition and the replicate only."""
        base = self.provider.draw(20)
        self.assertEqual(base.digest(), self.provider.draw(20).digest())
        self.assertNotEqual(base.digest(), self.provider.draw(20, replicate=1).digest())
        self.assertNotEqual(
            base.digest(), self.provider.draw(20, partition="holdout").digest()
        )

    def test_checkpoint_resumes_a_partly_finished_draw(self) -> None:
        """MI-52: a failed draw resumes and equals an uninterrupted one."""

        class Flaky:
            """Sampler that fails for one scenario until it is repaired."""

            broken = True

            def __call__(self, stream: RandomStream) -> tuple[float, float]:
                """Fail for the scenario with identifier 40."""
                if self.broken and stream.seed == target:
                    raise RuntimeError("simulated crash")
                return vector_sampler(stream)

        target = _scenario_seed(7, "optimization", 0, 2, 40)
        flaky = Flaky()
        provider = ScenarioProvider(flaky, 7, block_size=16, config_digest="v1")
        clean = ScenarioProvider(vector_sampler, 7, block_size=16).draw(64)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scenarios.json"
            with self.assertRaises(BlockExecutionError):
                provider.draw(64, checkpoint=path)
            flaky.broken = False
            resumed = provider.draw(64, checkpoint=path)
            self.assertEqual(resumed.blocks_resumed, (0, 1))
            self.assertEqual(resumed.blocks_computed, (2, 3))
            self.assertEqual(resumed.values, clean.values)
            self.assertEqual(resumed.digest(), clean.digest())
            again = provider.draw(64, checkpoint=path)
            self.assertEqual(again.blocks_resumed, (0, 1, 2, 3))
            self.assertEqual(again.values, clean.values)

    def test_invalid_arguments_are_refused(self) -> None:
        """Bad sizes, partitions and a checkpoint without a digest raise."""
        with self.assertRaises(ValueError):
            self.provider.draw(0)
        with self.assertRaises(ValueError):
            self.provider.draw(5, partition="validation")
        with self.assertRaises(ValueError):
            self.provider.draw(5, replicate=-1)
        with self.assertRaises(ValueError):
            self.provider.draw(5, checkpoint="x.json")
        with self.assertRaises(ValueError):
            ScenarioProvider(normal_sampler, 1, block_size=0)
        with self.assertRaises(ValueError):
            ScenarioSet((), None, "user", 0, None, "user")
        dup = (Scenario(0, None, 1.0), Scenario(0, None, 2.0))
        with self.assertRaises(ValueError):
            ScenarioSet(dup, None, "user", 0, None, "user")
        with self.assertRaises(ValueError):
            ScenarioSet.from_values([1.0, 2.0], weights=[1.0])


class Mi47Tests(unittest.TestCase):
    """MI-47: ``xi`` in {-1, 3}, ``f = (x - xi)^2 / 2``."""

    def test_exact_population_objective(self) -> None:
        """F(x) = ((x+1)^2 + (x-3)^2)/4, F* = 2 at x = 1, gradient x - 1."""
        batch = ScenarioSet.from_values([-1.0, 3.0])
        objective = SampleAverageObjective(batch, quad_loss, quad_grad)
        for x in (Fraction(-2), Fraction(0), Fraction(1, 2), Fraction(1), Fraction(5)):
            exact = ((x + 1) ** 2 + (x - 3) ** 2) / 4
            self.assertEqual(objective.value((float(x),)), float(exact))
            self.assertEqual(objective.gradient((float(x),)), (float(x - 1),))
        self.assertEqual(objective.value((1.0,)), 2.0)

    def test_saa_optimum_is_the_sample_mean(self) -> None:
        """The fixed-batch solution equals the exact sample mean."""
        provider = ScenarioProvider(sign_sampler, 47, block_size=32)
        for n in (10, 101):
            batch = provider.draw(n)
            mean = sum(Fraction(v) for v in batch.values) / n
            for gradient in (quad_grad, None):
                result = solve_saa(quad_loss, batch, [0.0], gradient=gradient)
                self.assertTrue(result.converged)
                self.assertEqual(result.status, "converged")
                tolerance = 1e-8 if gradient is not None else 1e-5
                self.assertAlmostEqual(result.x[0], float(mean), delta=tolerance)
                self.assertAlmostEqual(
                    result.value,
                    float(
                        sum((Fraction(v) - mean) ** 2 for v in batch.values) / (2 * n)
                    ),
                    delta=1e-9,
                )

    def test_sgd_with_step_one_over_k_is_the_running_mean(self) -> None:
        """alpha_k = 1/k turns SGD into the running mean of the draws."""
        n = 400
        seed = 11

        def objective(
            x: tuple[float, ...], stream: RandomStream
        ) -> tuple[float, tuple[float, ...]]:
            xi = sign_sampler(stream)
            return quad_loss(x, xi), quad_grad(x, xi)

        result = sgd_minimize(
            objective, [5.0], iterations=n, step_size=PowerDecayStep(1.0), seed=seed
        )
        draws = [
            -1 if random.Random(_path_seed(seed, "sgd", k)).random() < 0.5 else 3
            for k in range(1, n + 1)
        ]
        exact = Fraction(sum(draws), n)
        self.assertAlmostEqual(result.final_iterate[0], float(exact), delta=1e-12)
        self.assertEqual(result.gradient_evaluations, n)
        self.assertEqual(result.iterations, n)
        self.assertEqual(len(result.losses), n)
        # The mean of n draws of variance 4 is within five standard errors of 1.
        self.assertLess(abs(float(exact) - 1.0), 5.0 * 2.0 / math.sqrt(n))

    def test_averaged_sgd_with_a_constant_step_is_near_the_optimum(self) -> None:
        """A constant step leaves noise; the tail average removes most of it."""
        objective = streaming_objective(sign_sampler, quad_loss, quad_grad)
        result = sgd_minimize(
            objective, [4.0], iterations=4000, step_size=0.05, tail_fraction=0.5, seed=3
        )
        self.assertEqual(result.averaged_over, 2000)
        self.assertIsNotNone(result.averaged_iterate)
        self.assertEqual(result.x, result.averaged_iterate)
        self.assertLess(abs(result.x[0] - 1.0), 0.25)
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "max_iterations")


class Mi48Tests(unittest.TestCase):
    """MI-48: ``x`` in [0, 1], ``xi`` in {2, 4}: optimum x = 1."""

    def test_projected_sgd_reaches_the_bound_with_zero_gradient_mapping(self) -> None:
        """Projected SGD ends at x = 1 exactly and the mapping vanishes."""

        def objective(
            x: tuple[float, ...], stream: RandomStream
        ) -> tuple[float, tuple[float, ...]]:
            xi = 2.0 if stream.generator().random() < 0.5 else 4.0
            return quad_loss(x, xi), quad_grad(x, xi)

        result = sgd_minimize(
            objective, [0.5], iterations=60, step_size=0.3, bounds=(0.0, 1.0), seed=8
        )
        self.assertEqual(result.final_iterate, (1.0,))
        self.assertGreater(result.projected_steps, 0)
        for xi in (2.0, 4.0):
            self.assertEqual(
                box_gradient_mapping((1.0,), (1.0 - xi,), 0.0, 1.0), (0.0,)
            )
        # Negative control: the same run without a projection leaves the box.
        free = sgd_minimize(objective, [0.5], iterations=60, step_size=0.3, seed=8)
        self.assertGreater(free.final_iterate[0], 2.0)

    def test_gradient_mapping_is_zero_only_at_kkt_points(self) -> None:
        """Signs of the gradient at the bounds decide stationarity."""
        lo, hi = 0.0, 1.0
        self.assertEqual(box_gradient_mapping((0.0,), (2.0,), lo, hi), (0.0,))
        self.assertEqual(box_gradient_mapping((1.0,), (-2.0,), lo, hi), (0.0,))
        self.assertEqual(box_gradient_mapping((0.5,), (0.0,), lo, hi), (0.0,))
        self.assertNotEqual(box_gradient_mapping((0.0,), (-2.0,), lo, hi), (0.0,))
        self.assertNotEqual(box_gradient_mapping((1.0,), (2.0,), lo, hi), (0.0,))
        self.assertEqual(box_gradient_mapping((0.5,), (2.0,), lo, hi, step=0.1), (2.0,))
        # At x = 0 with g = -2 the trial point 2 is clipped to 1, so G = -1.
        self.assertEqual(box_gradient_mapping((0.0,), (-2.0,), lo, hi), (-1.0,))

    def test_saa_with_bounds_finds_the_bound(self) -> None:
        """A bounded SAA solve gives x = 1, F = 5/2 and a zero mapping."""
        batch = ScenarioSet.from_values([2.0, 4.0])
        result = solve_saa(
            quad_loss, batch, [0.5], gradient=quad_grad, bounds=[(0.0, 1.0)]
        )
        self.assertAlmostEqual(result.x[0], 1.0, delta=1e-6)
        self.assertAlmostEqual(result.value, float(Fraction(5, 2)), delta=1e-6)
        self.assertLess(result.stationarity, 1e-6)
        interior = SampleAverageObjective(batch, quad_loss, quad_grad)
        self.assertEqual(interior.value((1.0,)), 2.5)


class Mi50Tests(unittest.TestCase):
    """MI-50: linear regression, exact mean-loss gradient."""

    def setUp(self) -> None:
        """Build dyadic data so that exact fractions equal the floats."""
        rng = random.Random(50)
        self.rows = [
            tuple(rng.randrange(-64, 65) / 64 for _ in range(3)) for _ in range(40)
        ]
        truth = (0.5, -0.25, 0.75)
        self.targets = [
            sum(a * b for a, b in zip(row, truth, strict=True))
            + rng.randrange(-8, 9) / 64
            for row in self.rows
        ]
        self.batch = ScenarioSet.from_values(
            [(row, y) for row, y in zip(self.rows, self.targets, strict=True)]
        )

    @staticmethod
    def loss(x: tuple[float, ...], xi: Any) -> float:
        """Half squared residual of one observation."""
        row, y = xi
        return 0.5 * (y - sum(a * b for a, b in zip(row, x, strict=True))) ** 2

    @staticmethod
    def grad(x: tuple[float, ...], xi: Any) -> tuple[float, ...]:
        """Gradient of the half squared residual."""
        row, y = xi
        r = y - sum(a * b for a, b in zip(row, x, strict=True))
        return tuple(-r * a for a in row)

    def test_gradient_against_exact_normal_equations_and_differences(self) -> None:
        """The mean gradient equals (A'A b - A'y)/N and a central difference."""
        beta = (0.25, -0.5, 0.75)
        objective = SampleAverageObjective(self.batch, self.loss, self.grad)
        n = len(self.rows)
        fr = [[Fraction(v) for v in row] for row in self.rows]
        fy = [Fraction(v) for v in self.targets]
        fb = [Fraction(v) for v in beta]
        exact = []
        for j in range(3):
            total = sum(
                (sum(r[k] * fb[k] for k in range(3)) - y) * r[j]
                for r, y in zip(fr, fy, strict=True)
            )
            exact.append(total / n)
        got = objective.gradient(beta)
        for g, e in zip(got, exact, strict=True):
            self.assertAlmostEqual(g, float(e), delta=1e-13)
        h = 1e-5
        for j in range(3):
            up = list(beta)
            down = list(beta)
            up[j] += h
            down[j] -= h
            fd = (objective.value(up) - objective.value(down)) / (2 * h)
            self.assertAlmostEqual(fd, got[j], delta=1e-8)

    def test_saa_solution_equals_the_normal_equations(self) -> None:
        """BFGS on the fixed batch reproduces the exact least-squares fit."""
        fr = [[Fraction(v) for v in row] for row in self.rows]
        fy = [Fraction(v) for v in self.targets]
        gram = [[sum(r[i] * r[j] for r in fr) for j in range(3)] for i in range(3)]
        rhs = [sum(r[i] * y for r, y in zip(fr, fy, strict=True)) for i in range(3)]
        for col in range(3):
            pivot = gram[col][col]
            for row in range(col + 1, 3):
                f = gram[row][col] / pivot
                gram[row] = [
                    a - f * b for a, b in zip(gram[row], gram[col], strict=True)
                ]
                rhs[row] -= f * rhs[col]
        sol = [Fraction(0)] * 3
        for row in (2, 1, 0):
            known = sum(gram[row][k] * sol[k] for k in range(row + 1, 3))
            sol[row] = (rhs[row] - known) / gram[row][row]
        result = solve_saa(self.loss, self.batch, [0.0, 0.0, 0.0], gradient=self.grad)
        self.assertTrue(result.converged)
        for got, want in zip(result.x, sol, strict=True):
            self.assertAlmostEqual(got, float(want), delta=1e-7)

    def test_wrong_gradient_is_visible_against_differences(self) -> None:
        """A sign error in the callback breaks the finite-difference check."""

        def bad(x: tuple[float, ...], xi: Any) -> tuple[float, ...]:
            return tuple(-g for g in self.grad(x, xi))

        objective = SampleAverageObjective(self.batch, self.loss, bad)
        beta = (0.25, -0.5, 0.75)
        up = [beta[0] + 1e-5, beta[1], beta[2]]
        down = [beta[0] - 1e-5, beta[1], beta[2]]
        fd = (objective.value(up) - objective.value(down)) / 2e-5
        self.assertGreater(abs(fd - objective.gradient(beta)[0]), 1e-3)

    def test_wrong_gradient_length_is_a_defect_not_a_failed_sample(self) -> None:
        """A gradient of the wrong length raises and is not counted."""
        objective = SampleAverageObjective(
            self.batch, self.loss, lambda x, xi: (0.0,), failure="penalty", penalty=0.0
        )
        with self.assertRaises(TypeError):
            objective.gradient((0.0, 0.0, 0.0))
        self.assertEqual(objective.failed_visits, 0)

    def test_wrong_gradient_length_is_not_swallowed_by_the_line_search(self) -> None:
        """Right length at the start, wrong length at trial points: it raises."""
        batch = ScenarioSet.from_values([1.0, 3.0])

        def bad(x: tuple[float, ...], xi: float) -> tuple[float, ...]:
            return (x[0] - xi,) if x[0] == 0.0 else (x[0] - xi, 0.0)

        for failure, penalty in (("refuse", None), ("penalty", 0.0)):
            with self.assertRaises(TypeError):
                solve_saa(
                    quad_loss,
                    batch,
                    [0.0],
                    gradient=bad,
                    failure=failure,
                    penalty=penalty,
                )

    def test_gradient_is_unavailable_without_a_callback(self) -> None:
        """No finite-difference fallback is used silently."""
        objective = SampleAverageObjective(self.batch, self.loss)
        with self.assertRaises(ValueError):
            objective.gradient((0.0, 0.0, 0.0))
        self.assertFalse(objective.has_gradient)


class Mi51Tests(unittest.TestCase):
    """MI-51: growing noise with nonfinite and failed samples."""

    def setUp(self) -> None:
        """Draw standard-normal base values; the noise scale multiplies them."""
        self.provider = ScenarioProvider(
            lambda s: s.generator().gauss(0.0, 1.0), 51, block_size=25
        )
        self.batch = self.provider.draw(100)
        self.z = [
            random.Random(_scenario_seed(51, "optimization", 0, i // 25, i)).gauss(
                0.0, 1.0
            )
            for i in range(100)
        ]

    def scaled_loss(self, scale: float) -> Any:
        """Loss that raises when the noisy value leaves the model's domain."""

        def loss(x: tuple[float, ...], z: float) -> float:
            xi = scale * z
            if abs(xi) > 3.0:
                raise ValueError("outside the model domain")
            return 0.5 * (x[0] - xi) ** 2

        return loss

    def test_refuse_names_the_first_failed_sample(self) -> None:
        """The default policy raises, naming the first failed identifier."""
        objective = SampleAverageObjective(self.batch, self.scaled_loss(2.5))
        first = next(i for i, z in enumerate(self.z) if abs(2.5 * z) > 3.0)
        with self.assertRaises(SampleFailureError) as caught:
            objective.value((0.0,))
        self.assertEqual(caught.exception.sample_id, first)
        self.assertEqual(objective.failed_visits, 1)

    def test_failure_counts_grow_with_the_noise_scale(self) -> None:
        """Failures are counted, equal an independent count and are monotone."""
        previous = -1
        for scale in (0.5, 1.0, 2.0, 3.0, 5.0):
            objective = SampleAverageObjective(
                self.batch, self.scaled_loss(scale), failure="exclude"
            )
            expected = sum(1 for z in self.z if abs(scale * z) > 3.0)
            if expected == 100:
                continue
            value = objective.value((0.0,))
            self.assertEqual(objective.failed_visits, expected)
            self.assertEqual(objective.visits, 100)
            self.assertEqual(objective.failure_rate, expected / 100)
            self.assertGreaterEqual(expected, previous)
            previous = expected
            kept = [scale * z for z in self.z if abs(scale * z) <= 3.0]
            exact = sum(Fraction(v) ** 2 / 2 for v in kept) / len(kept)
            self.assertAlmostEqual(value, float(exact), delta=1e-12)
        self.assertGreater(previous, 0)

    def test_penalty_replaces_the_loss_by_the_constant(self) -> None:
        """A failed scenario contributes the declared constant and no gradient."""
        scale = 2.5

        def grad(x: tuple[float, ...], z: float) -> tuple[float, ...]:
            return (x[0] - scale * z,)

        objective = SampleAverageObjective(
            self.batch, self.scaled_loss(scale), grad, failure="penalty", penalty=9.0
        )
        failed = [abs(scale * z) > 3.0 for z in self.z]
        self.assertGreater(sum(failed), 0)
        value, gradient = objective.value_and_gradient((0.5,))
        exact_value = Fraction(0)
        exact_grad = Fraction(0)
        for z, bad in zip(self.z, failed, strict=True):
            if bad:
                exact_value += 9
            else:
                xi = Fraction(scale * z)
                exact_value += (Fraction(1, 2) - xi) ** 2 / 2
                exact_grad += Fraction(1, 2) - xi
        self.assertAlmostEqual(value, float(exact_value / 100), delta=1e-12)
        self.assertAlmostEqual(gradient[0], float(exact_grad / 100), delta=1e-12)
        self.assertEqual(objective.failed_visits, sum(failed))

    def test_nonfinite_loss_and_gradient_count_as_failures(self) -> None:
        """NaN and infinite results are failures, never part of an average."""

        def loss(x: tuple[float, ...], z: float) -> float:
            return math.nan if z > 1.0 else (math.inf if z < -1.5 else z * z)

        def grad(x: tuple[float, ...], z: float) -> tuple[float, ...]:
            return (math.nan if -1.5 <= z < -1.0 else 2.0 * z,)

        loss_fails = [z > 1.0 or z < -1.5 for z in self.z]
        grad_fails = [-1.5 <= z < -1.0 for z in self.z]
        n_loss, n_grad = sum(loss_fails), sum(grad_fails)
        self.assertGreater(n_loss, 0)
        self.assertGreater(n_grad, 0)  # failures of the gradient alone exist
        refuse = SampleAverageObjective(self.batch, loss, grad)
        with self.assertRaises(SampleFailureError):
            refuse.value((0.0,))
        # Under "exclude" every method averages the scenarios whose loss and
        # gradient are both usable, so the failure count is the union.
        kept = [
            z
            for z, a, b in zip(self.z, loss_fails, grad_fails, strict=True)
            if not (a or b)
        ]
        union = n_loss + n_grad
        exact_value = sum(Fraction(z) ** 2 for z in kept) / len(kept)
        exact_grad = sum(2 * Fraction(z) for z in kept) / len(kept)
        for method in ("value", "gradient", "value_and_gradient"):
            exclude = SampleAverageObjective(self.batch, loss, grad, failure="exclude")
            out = getattr(exclude, method)((0.0,))
            self.assertEqual(exclude.failed_visits, union, method)
            if method == "value":
                self.assertAlmostEqual(out, float(exact_value), delta=1e-12)
            elif method == "gradient":
                self.assertAlmostEqual(out[0], float(exact_grad), delta=1e-12)
            else:
                self.assertAlmostEqual(out[0], float(exact_value), delta=1e-12)
                self.assertAlmostEqual(out[1][0], float(exact_grad), delta=1e-12)

    def test_loss_only_failures_give_one_scenario_set_through_solve_saa(self) -> None:
        """A loss that fails where its gradient is finite: no inconsistency.

        Batch (-1, 3, 10); the loss raises at 10. The scenarios kept are -1 and
        3, whose sample average has its minimum at x = 1 with a zero gradient.
        """
        batch = ScenarioSet.from_values([-1.0, 3.0, 10.0])

        def loss(x: tuple[float, ...], xi: float) -> float:
            if xi == 10.0:
                raise ValueError("outside the model domain")
            return quad_loss(x, xi)

        for policy, penalty in (("exclude", None), ("penalty", 7.0)):
            with self.subTest(policy=policy):
                objective = SampleAverageObjective(
                    batch, loss, quad_grad, failure=policy, penalty=penalty
                )
                h = 1e-6
                for x in (0.0, 0.7, 2.0):
                    fd = (objective.value((x + h,)) - objective.value((x - h,))) / (
                        2 * h
                    )
                    self.assertAlmostEqual(fd, objective.gradient((x,))[0], delta=1e-6)
                result = solve_saa(
                    loss,
                    batch,
                    [0.0],
                    gradient=quad_grad,
                    failure=policy,
                    penalty=penalty,
                )
                self.assertTrue(result.converged)
                self.assertEqual(result.status, "converged")
                self.assertLess(result.stationarity, 1e-6)
                self.assertAlmostEqual(result.x[0], 1.0, delta=1e-6)
                self.assertGreater(result.failed_visits, 0)

    def test_gradient_only_failures_use_the_same_scenarios(self) -> None:
        """A scenario whose gradient alone fails is dropped by value() as well."""
        batch = ScenarioSet.from_values([2.0, 0.5, 1.1])

        def grad(x: tuple[float, ...], z: float) -> tuple[float, ...]:
            return (math.nan if z == 2.0 else x[0] - z,)

        objective = SampleAverageObjective(batch, quad_loss, grad, failure="exclude")
        self.assertAlmostEqual(
            objective.value((0.0,)), (0.125 + 0.605) / 2.0, places=14
        )
        self.assertAlmostEqual(
            objective.gradient((0.0,))[0], (-0.5 - 1.1) / 2.0, places=14
        )

    def test_all_failed_is_refused_under_every_policy(self) -> None:
        """No average of nothing: an empty usable set raises."""
        batch = ScenarioSet.from_values([1.0, 2.0])

        def always(x: tuple[float, ...], xi: float) -> float:
            raise ZeroDivisionError("division by zero")

        for policy in ("refuse", "exclude"):
            objective = SampleAverageObjective(batch, always, failure=policy)
            with self.assertRaises(SampleFailureError):
                objective.value((0.0,))

    def test_a_failure_inside_a_solver_is_not_swallowed(self) -> None:
        """BFGS line searches catch ValueError; a refusal must pass through."""
        with self.assertRaises(SampleFailureError):
            solve_saa(self.scaled_loss(2.5), self.batch, [0.0])
        result = solve_saa(
            self.scaled_loss(2.5),
            self.batch,
            [0.0],
            failure="penalty",
            penalty=0.0,
        )
        self.assertGreater(result.failed_visits, 0)
        self.assertEqual(result.failure_policy, "penalty")
        self.assertAlmostEqual(
            result.failure_rate, result.failed_visits / result.visits, places=15
        )

    def test_policy_arguments_are_checked(self) -> None:
        """Unknown policies and inconsistent penalties are refused."""
        batch = ScenarioSet.from_values([1.0])
        with self.assertRaises(ValueError):
            SampleAverageObjective(batch, quad_loss, failure="ignore")
        with self.assertRaises(ValueError):
            SampleAverageObjective(batch, quad_loss, failure="penalty")
        with self.assertRaises(ValueError):
            SampleAverageObjective(
                batch, quad_loss, failure="penalty", penalty=math.nan
            )
        with self.assertRaises(ValueError):
            SampleAverageObjective(batch, quad_loss, penalty=1.0)

    def test_sgd_nonfinite_is_refused_or_stops_with_a_status(self) -> None:
        """SGD raises by default and reports the status when told to stop."""

        def objective(
            x: tuple[float, ...], stream: RandomStream
        ) -> tuple[float, tuple[float, ...]]:
            return (math.nan, (1.0,)) if x[0] < -0.25 else (0.0, (1.0,))

        with self.assertRaises(ValueError):
            sgd_minimize(objective, [0.0], iterations=10, step_size=0.1)
        result = sgd_minimize(
            objective, [0.0], iterations=10, step_size=0.1, on_nonfinite="stop"
        )
        self.assertEqual(result.status, "nonfinite")
        self.assertFalse(result.converged)
        self.assertEqual(result.nonfinite_steps, 1)
        self.assertEqual(result.iterations, 3)
        self.assertEqual(result.gradient_evaluations, 4)
        self.assertAlmostEqual(result.final_iterate[0], -0.3, places=12)


class SgdRuleTests(unittest.TestCase):
    """The update rule, momentum, projection and averaging, against recursions."""

    @staticmethod
    def deterministic(
        centre: float,
    ) -> Any:
        """Return the exact gradient ``x - centre`` of ``(x - centre)^2 / 2``."""

        def objective(
            x: tuple[float, ...], stream: RandomStream
        ) -> tuple[float, tuple[float, ...]]:
            return 0.5 * (x[0] - centre) ** 2, (x[0] - centre,)

        return objective

    def test_plain_step_matches_the_geometric_recursion(self) -> None:
        """With mu = 0 and a fixed step the error shrinks by (1 - alpha)."""
        result = sgd_minimize(
            self.deterministic(2.0), [0.0], iterations=5, step_size=0.25
        )
        exact = 2 - 2 * (Fraction(3, 4) ** 5)
        self.assertEqual(result.final_iterate[0], float(exact))

    def test_heavy_ball_matches_the_two_term_recursion(self) -> None:
        """With momentum the iterates follow x_k = x + mu d - alpha g."""
        alpha, mu = Fraction(1, 4), Fraction(1, 2)
        x, d = Fraction(0), Fraction(0)
        trace = []
        for _ in range(8):
            new = x + mu * d - alpha * (x - 2)
            d, x = new - x, new
            trace.append(x)
        result = sgd_minimize(
            self.deterministic(2.0),
            [0.0],
            iterations=8,
            step_size=0.25,
            momentum=0.5,
            tail_fraction=0.5,
        )
        self.assertEqual(result.final_iterate[0], float(trace[-1]))
        self.assertAlmostEqual(
            result.averaged_iterate[0] if result.averaged_iterate else math.nan,
            float(sum(trace[4:], Fraction(0)) / 4),
            delta=1e-15,
        )
        self.assertEqual(result.averaged_over, 4)

    def test_projected_momentum_keeps_the_displacement_as_velocity(self) -> None:
        """A bound blocks the motion it cuts off, so the iterate stays in the box."""
        alpha, mu = Fraction(1, 2), Fraction(1, 2)
        x, d = Fraction(0), Fraction(0)
        for _ in range(6):
            new = min(max(x + mu * d - alpha * (x - 4), Fraction(0)), Fraction(1))
            d, x = new - x, new
        result = sgd_minimize(
            self.deterministic(4.0),
            [0.0],
            iterations=6,
            step_size=0.5,
            momentum=0.5,
            bounds=(0.0, 1.0),
        )
        self.assertEqual(result.final_iterate[0], float(x))
        self.assertEqual(x, 1)

    def test_averaging_everything_is_the_mean_of_the_iterates(self) -> None:
        """tail_fraction = 1 averages all post-update iterates."""
        x = Fraction(0)
        trace = []
        for _ in range(6):
            x -= Fraction(1, 4) * (x - 2)
            trace.append(x)
        result = sgd_minimize(
            self.deterministic(2.0),
            [0.0],
            iterations=6,
            step_size=0.25,
            tail_fraction=1.0,
        )
        self.assertEqual(result.averaged_over, 6)
        self.assertAlmostEqual(
            result.x[0], float(sum(trace, Fraction(0)) / 6), delta=1e-15
        )
        self.assertNotEqual(result.x, result.final_iterate)

    def test_custom_projection_and_start_checks(self) -> None:
        """A projection callback is used and an infeasible start is refused."""

        def to_ball(point: tuple[float, ...]) -> list[float]:
            norm = math.sqrt(sum(v * v for v in point))
            return list(point) if norm <= 1.0 else [v / norm for v in point]

        def objective(
            x: tuple[float, ...], stream: RandomStream
        ) -> tuple[float, tuple[float, ...]]:
            return 0.0, (-1.0, -1.0)

        result = sgd_minimize(
            objective, [0.0, 0.0], iterations=20, step_size=0.5, projection=to_ball
        )
        self.assertAlmostEqual(math.hypot(*result.final_iterate), 1.0, places=12)
        with self.assertRaises(ValueError):
            sgd_minimize(
                objective, [2.0, 0.0], iterations=2, step_size=0.1, projection=to_ball
            )
        with self.assertRaises(ValueError):
            sgd_minimize(
                objective, [2.0, 0.0], iterations=2, step_size=0.1, bounds=(0.0, 1.0)
            )

    def test_step_schedule_values_and_validation(self) -> None:
        """The schedule values are exact and invalid parameters are refused."""
        self.assertEqual(PowerDecayStep(2.0, 1.0, 1.0)(3), 0.5)
        self.assertEqual(PowerDecayStep(1.0, 0.0, 0.5)(4), 0.5)
        self.assertEqual(PowerDecayStep(0.3, 5.0, 0.0)(9), 0.3)
        for bad in ((0.0,), (1.0, -1.0), (1.0, 0.0, 1.5), (math.nan,)):
            with self.assertRaises(ValueError):
                PowerDecayStep(*bad)
        with self.assertRaises(ValueError):
            PowerDecayStep(1.0)(0)
        # Partial sums: the series of steps grows like log k, the squares converge.
        steps = [PowerDecayStep(1.0)(k) for k in range(1, 20001)]
        self.assertGreater(math.fsum(steps), math.log(20001))
        self.assertLess(math.fsum(s * s for s in steps), math.pi**2 / 6)

    def test_option_validation(self) -> None:
        """Invalid settings raise ValueError."""
        objective = self.deterministic(0.0)
        bad_settings: list[dict[str, Any]] = [
            {"iterations": 0},
            {"iterations": 2.0},
            {"step_size": 0.0},
            {"step_size": math.inf},
            {"step_size": lambda k: -1.0},
            {"momentum": 1.0},
            {"tail_fraction": 1.5},
            {"on_nonfinite": "skip"},
            {"bounds": (0.0, 1.0), "projection": lambda p: p},
        ]
        for settings in bad_settings:
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    sgd_minimize(objective, [0.5], **{"iterations": 3, **settings})
        with self.assertRaises(ValueError):
            sgd_minimize(objective, [], iterations=3)
        with self.assertRaises(ValueError):
            sgd_minimize(objective, [math.nan], iterations=3)

        def wrong_length(
            x: tuple[float, ...], stream: RandomStream
        ) -> tuple[float, tuple[float, ...]]:
            return 0.0, (1.0, 2.0)

        with self.assertRaises(ValueError):
            sgd_minimize(wrong_length, [0.0], iterations=2)

    def test_early_nonfinite_stop_leaves_no_average(self) -> None:
        """A stop before the averaging window gives averaged_iterate None."""

        def objective(
            x: tuple[float, ...], stream: RandomStream
        ) -> tuple[float, tuple[float, ...]]:
            return (math.nan, (1.0,)) if x[0] < -0.25 else (0.0, (1.0,))

        result = sgd_minimize(
            objective,
            [0.0],
            iterations=100,
            step_size=0.1,
            tail_fraction=0.5,
            on_nonfinite="stop",
        )
        self.assertEqual(result.status, "nonfinite")
        self.assertIsNone(result.averaged_iterate)
        self.assertEqual(result.x, result.final_iterate)

    def test_run_is_reproducible_and_seed_dependent(self) -> None:
        """The same seed repeats a run bit for bit; another seed does not."""
        objective = streaming_objective(normal_sampler, quad_loss, quad_grad)
        first = sgd_minimize(objective, [0.0], iterations=50, step_size=0.1, seed=1)
        again = sgd_minimize(objective, [0.0], iterations=50, step_size=0.1, seed=1)
        other = sgd_minimize(objective, [0.0], iterations=50, step_size=0.1, seed=2)
        self.assertEqual(first, again)
        self.assertNotEqual(first.final_iterate, other.final_iterate)
        self.assertEqual(first.smoothed_loss(10), math.fsum(first.losses[-10:]) / 10)
        with self.assertRaises(ValueError):
            first.smoothed_loss(0)


class MiniBatchTests(unittest.TestCase):
    """Finite-sum and streaming adapters for SGD."""

    def test_minibatch_estimate_is_unbiased_and_counted(self) -> None:
        """The mean of mini-batch gradients matches the exact F_N gradient."""
        batch = ScenarioProvider(normal_sampler, 9, block_size=8).draw(24)
        objective = SampleAverageObjective(batch, quad_loss, quad_grad)
        draw = finite_sum_objective(objective, batch_size=4)
        x = (0.25,)
        exact = objective.gradient(x)[0]
        before = objective.gradient_evaluations
        samples = [draw(x, RandomStream(5).child("t", j))[1][0] for j in range(600)]
        self.assertEqual(objective.gradient_evaluations - before, 600 * 4)
        mean = math.fsum(samples) / 600
        sd = math.sqrt(math.fsum((s - mean) ** 2 for s in samples) / 599)
        self.assertLess(abs(mean - exact), 5.0 * sd / math.sqrt(600))

    def test_unequal_weights_and_bad_batch_size_are_refused(self) -> None:
        """Uniform sampling needs equal weights."""
        weighted = ScenarioSet.from_values([1.0, 2.0], weights=[1.0, 2.0])
        objective = SampleAverageObjective(weighted, quad_loss, quad_grad)
        with self.assertRaises(ValueError):
            finite_sum_objective(objective)
        with self.assertRaises(ValueError):
            finite_sum_objective(
                SampleAverageObjective(
                    ScenarioSet.from_values([1.0]), quad_loss, quad_grad
                ),
                batch_size=0,
            )
        with self.assertRaises(ValueError):
            streaming_objective(normal_sampler, quad_loss, quad_grad, batch_size=0)

    def test_weights_enter_the_average(self) -> None:
        """A weighted batch gives the weighted mean of the losses."""
        weighted = ScenarioSet.from_values([1.0, 3.0], weights=[1.0, 3.0])
        objective = SampleAverageObjective(weighted, quad_loss, quad_grad)
        self.assertEqual(objective.value((0.0,)), (0.5 * 1 + 3 * 4.5) / 4)
        self.assertEqual(objective.gradient((0.0,)), ((-1.0 + 3 * -3.0) / 4,))

    def test_sgd_on_a_finite_batch_approaches_its_exact_optimum(self) -> None:
        """Averaged mini-batch SGD lands near the sample mean of the batch."""
        batch = ScenarioProvider(normal_sampler, 9, block_size=8).draw(200)
        objective = SampleAverageObjective(batch, quad_loss, quad_grad)
        mean = math.fsum(batch.values) / 200
        result = sgd_minimize(
            finite_sum_objective(objective, batch_size=8),
            [0.0],
            iterations=3000,
            step_size=PowerDecayStep(1.0, 10.0, 0.9),
            tail_fraction=0.5,
            seed=2,
        )
        self.assertLess(abs(result.x[0] - mean), 0.15)
        self.assertEqual(objective.gradient_evaluations, 3000 * 8)


class ReplicatedSaaTests(unittest.TestCase):
    """Replicated SAA against exact formulas for ``f = (x - xi)^2 / 2``."""

    N, R, H = 40, 40, 2000
    provider: ScenarioProvider
    report: SAAValidationReport

    @classmethod
    def setUpClass(cls) -> None:
        """Run the replicated solve once for all the checks below."""
        cls.provider = ScenarioProvider(normal_sampler, 2026, block_size=16)
        cls.report = replicated_saa(
            quad_loss,
            cls.provider,
            [0.0],
            n_scenarios=cls.N,
            n_replicates=cls.R,
            n_holdout=cls.H,
            gradient=quad_grad,
        )

    def draws(self, partition: str, replicate: int, n: int) -> list[float]:
        """Realizations recomputed from the documented lineage."""
        return [
            random.Random(_scenario_seed(2026, partition, replicate, i // 16, i)).gauss(
                MU, SIGMA
            )
            for i in range(n)
        ]

    def test_every_replicate_matches_the_closed_forms(self) -> None:
        """x_hat is the sample mean, v is half the biased variance (exact)."""
        hold = [Fraction(v) for v in self.draws("holdout", 0, self.H)]
        for r, result in enumerate(self.report.replicates):
            xi = [Fraction(v) for v in self.draws("optimization", r, self.N)]
            mean = sum(xi) / self.N
            v = sum((a - mean) ** 2 for a in xi) / (2 * self.N)
            self.assertAlmostEqual(result.x[0], float(mean), delta=1e-7)
            self.assertAlmostEqual(self.report.optimal_values[r], float(v), delta=1e-9)
            held = sum((float(mean) - a) ** 2 for a in hold) / (2 * self.H)
            self.assertAlmostEqual(
                self.report.holdout_values[r], float(held), delta=2e-6
            )
            self.assertEqual(
                result.scenario_digest, self.provider.draw(self.N, replicate=r).digest()
            )

    def test_summary_statistics_follow_their_definitions(self) -> None:
        """Lower bound, gaps, spread and standard errors are recomputed here."""
        report = self.report
        values = list(report.optimal_values)
        mean = math.fsum(values) / self.R
        se = math.sqrt(
            math.fsum((v - mean) ** 2 for v in values) / (self.R - 1) / self.R
        )
        self.assertAlmostEqual(report.lower_bound_estimate, mean, places=14)
        self.assertAlmostEqual(report.lower_bound_se, se, places=14)
        for r in range(self.R):
            self.assertAlmostEqual(
                report.gap_estimates[r], report.holdout_values[r] - mean, places=14
            )
            self.assertAlmostEqual(
                report.gap_ses[r],
                math.hypot(report.holdout_ses[r], se),
                places=14,
            )
        xs = [res.x[0] for res in report.replicates]
        centre = math.fsum(xs) / self.R
        self.assertAlmostEqual(report.decision_mean[0], centre, places=14)
        self.assertAlmostEqual(
            report.decision_std[0],
            math.sqrt(math.fsum((a - centre) ** 2 for a in xs) / (self.R - 1)),
            places=14,
        )
        self.assertAlmostEqual(
            report.decision_spread, max(abs(a - centre) for a in xs), places=14
        )

    def test_lower_bound_estimates_the_expected_optimal_value(self) -> None:
        """E[v] = sigma^2 (N - 1) / (2 N) = 1.95, within five standard errors."""
        expected = SIGMA**2 * (self.N - 1) / (2 * self.N)
        self.assertLess(
            abs(self.report.lower_bound_estimate - expected),
            5.0 * self.report.lower_bound_se,
        )
        self.assertLess(expected, SIGMA**2 / 2)  # below min F, as derived

    def test_gap_estimator_has_the_derived_expectation(self) -> None:
        """E[F(x_r) - L] = sigma^2 / N, twice the expected true gap sigma^2 / (2N).

        Derived here: E F(x_r) = sigma^2/2 + sigma^2/(2N) and
        E L = sigma^2 (N - 1) / (2N). With N = 10 and 150 replicates the mean of
        F(x_r) - L is compared with 0.4 within four standard errors; a gap
        estimator with the wrong sign or a maximum for the mean misses it. The
        holdout values are checked against F(x_r) within their reported errors.
        """
        n, reps = 10, 150
        report = replicated_saa(
            quad_loss,
            ScenarioProvider(normal_sampler, 99, block_size=16),
            [0.0],
            n_scenarios=n,
            n_replicates=reps,
            n_holdout=300,
            gradient=quad_grad,
        )
        true_f = [
            SIGMA**2 / 2 + 0.5 * (res.x[0] - MU) ** 2 for res in report.replicates
        ]
        mean_f = math.fsum(true_f) / reps
        sd_f = math.sqrt(math.fsum((v - mean_f) ** 2 for v in true_f) / (reps - 1))
        se = math.hypot(sd_f / math.sqrt(reps), report.lower_bound_se)
        expected = SIGMA**2 / n
        self.assertLess(abs(mean_f - report.lower_bound_estimate - expected), 4 * se)
        mean_gap = math.fsum(report.gap_estimates) / reps
        mean_hold = math.fsum(report.holdout_ses) / reps
        self.assertLess(
            abs(mean_gap - (mean_f - report.lower_bound_estimate)), 5 * mean_hold
        )
        self.assertGreater(mean_gap, 0.0)

    def test_sampling_and_solver_quantities_are_reported_apart(self) -> None:
        """A one-iteration solver leaves a residual and marks the gap unreliable."""
        crude = replicated_saa(
            quad_loss,
            self.provider,
            [0.0],
            n_scenarios=self.N,
            n_replicates=4,
            n_holdout=100,
            gradient=quad_grad,
            solver_options={"max_iterations": 1, "gradient_tolerance": 1e-14},
        )
        self.assertTrue(self.report.gap_reliable)
        self.assertEqual(self.report.n_unconverged, 0)
        self.assertLess(self.report.max_stationarity, 1e-7)
        # With one iteration most solves stop short: the residual and the count
        # of unconverged solves say so, and the gap is flagged unreliable.
        self.assertGreater(crude.n_unconverged, 0)
        self.assertGreater(crude.max_stationarity, 1e-3)
        self.assertFalse(crude.gap_reliable)
        stopped = [res for res in crude.replicates if not res.converged]
        self.assertTrue(all(res.status == "max_iterations" for res in stopped))
        self.assertTrue(all(res.stationarity > 1e-14 for res in stopped))

    def test_counts_and_notes(self) -> None:
        """Counts add up and the assumptions are stated."""
        report = self.report
        self.assertEqual(report.failed_visits, 0)
        self.assertEqual(report.failure_rate, 0.0)
        self.assertEqual(
            report.visits,
            sum(res.visits for res in report.replicates) + self.R * self.H,
        )
        self.assertEqual(
            report.loss_evaluations,
            sum(r.loss_evaluations for r in report.replicates) + self.R * self.H,
        )
        self.assertTrue(any("global" in note for note in report.notes))
        self.assertEqual(
            report.holdout_digest,
            self.provider.draw(self.H, partition="holdout").digest(),
        )

    def test_failures_make_the_gap_unreliable(self) -> None:
        """Failures under exclude or penalty: bounds refer to a modified objective.

        xi ~ N(1, 4); loss and gradient fail when xi > 2, so the averages
        estimate E[f | xi <= 2] (exclude) or a penalised objective.
        """

        def fragile(x: tuple[float, ...], xi: float) -> float:
            if xi > 2.0:
                raise ValueError("outside the domain")
            return quad_loss(x, xi)

        for policy, penalty in (("exclude", None), ("penalty", 5.0)):
            with self.subTest(policy=policy):
                report = replicated_saa(
                    fragile,
                    self.provider,
                    [0.0],
                    n_scenarios=100,
                    n_replicates=6,
                    n_holdout=1000,
                    gradient=lambda x, xi: (x[0] - xi,),
                    failure=policy,
                    penalty=penalty,
                )
                self.assertGreater(report.failure_rate, 0.2)
                self.assertFalse(report.gap_reliable)
                self.assertTrue(any("modified objective" in n for n in report.notes))
        self.assertTrue(self.report.gap_reliable)
        self.assertFalse(any("modified" in n for n in self.report.notes))

    def test_one_replicate_has_undefined_standard_errors(self) -> None:
        """A single replicate gives nan, not a made-up zero."""
        one = replicated_saa(
            quad_loss,
            self.provider,
            [0.0],
            n_scenarios=20,
            n_replicates=1,
            n_holdout=50,
            gradient=quad_grad,
        )
        self.assertTrue(math.isnan(one.lower_bound_se))
        self.assertTrue(math.isnan(one.decision_std[0]))
        self.assertEqual(one.decision_spread, 0.0)
        with self.assertRaises(ValueError):
            replicated_saa(
                quad_loss,
                self.provider,
                [0.0],
                n_scenarios=5,
                n_replicates=0,
                n_holdout=5,
            )

    def test_refused_failures_stop_the_study(self) -> None:
        """A failed holdout scenario raises under the default policy."""

        def fragile(x: tuple[float, ...], xi: float) -> float:
            if xi > 6.0:
                raise ValueError("outside the domain")
            return quad_loss(x, xi)

        with self.assertRaises(SampleFailureError):
            replicated_saa(
                fragile,
                self.provider,
                [0.0],
                n_scenarios=20,
                n_replicates=3,
                n_holdout=3000,
            )
        report = replicated_saa(
            fragile,
            self.provider,
            [0.0],
            n_scenarios=20,
            n_replicates=3,
            n_holdout=3000,
            failure="exclude",
        )
        self.assertGreater(report.failed_visits, 0)
        self.assertEqual(report.failure_policy, "exclude")
        self.assertEqual(report.failure_rate, report.failed_visits / report.visits)


class SolverOptionTests(unittest.TestCase):
    """Solver choice, statuses and input checks of ``solve_saa``."""

    def test_nelder_mead_and_status_mapping(self) -> None:
        """A derivative-free solve works; an exhausted budget is not success."""
        batch = ScenarioSet.from_values([-1.0, 3.0, 1.0, 1.0])
        good = solve_saa(quad_loss, batch, [0.0], solver="nelder_mead")
        self.assertTrue(good.converged)
        self.assertAlmostEqual(good.x[0], 1.0, delta=1e-4)
        self.assertTrue(math.isnan(good.stationarity))
        capped = solve_saa(
            quad_loss,
            batch,
            [10.0],
            gradient=quad_grad,
            solver_options={"max_iterations": 1, "gradient_tolerance": 1e-16},
        )
        self.assertFalse(capped.converged)
        self.assertIn(capped.status, ("max_iterations", "stagnation"))

    def test_invalid_solver_and_start(self) -> None:
        """Unknown solvers and non-finite starts are refused."""
        batch = ScenarioSet.from_values([1.0, 2.0])
        with self.assertRaises(ValueError):
            solve_saa(quad_loss, batch, [0.0], solver="newton")
        with self.assertRaises(ValueError):
            solve_saa(quad_loss, batch, [math.nan])
        with self.assertRaises(ValueError):
            solve_saa(quad_loss, batch, [])

    def test_counts_are_reported_for_a_gradient_solve(self) -> None:
        """Loss and gradient calls are multiples of the batch size."""
        batch = ScenarioSet.from_values([-1.0, 3.0, 5.0])
        result = solve_saa(quad_loss, batch, [0.0], gradient=quad_grad)
        self.assertEqual(result.loss_evaluations % 3, 0)
        self.assertEqual(result.gradient_evaluations % 3, 0)
        self.assertGreater(result.gradient_evaluations, 0)
        self.assertEqual(result.n_scenarios, 3)
        self.assertEqual(result.failed_visits, 0)


class LargeBatchTests(unittest.TestCase):
    """Large batches are drawn and averaged without any n x n object."""

    n = 10_000

    def test_large_batch_average(self) -> None:
        """The mean of the draws is within five standard errors of mu."""
        n = self.n
        batch = ScenarioProvider(normal_sampler, 31, block_size=5000).draw(n)
        self.assertEqual(batch.n, n)
        self.assertEqual(batch.sample_ids[-1], n - 1)
        objective = SampleAverageObjective(batch, quad_loss, quad_grad)
        gradient = objective.gradient((MU,))[0]
        self.assertLess(abs(gradient), 5.0 * SIGMA / math.sqrt(n))
        self.assertEqual(objective.visits, n)


@unittest.skipUnless(os.environ.get("UNCERTIS_SLOW") == "1", "slow tier")
class SlowLargeBatchTests(LargeBatchTests):
    """The same check at 10^5 scenarios (about 15 s)."""

    n = 100_000


if __name__ == "__main__":
    unittest.main()
