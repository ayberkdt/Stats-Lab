"""Tests for quantized information, nuisance elimination and sequential design.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name; analytic values are compared at relative 1e-12 with the
formula recomputed here, stored values within half a unit of their last
digit. Simulations are independent checks, never expected values.

References:
    [REF-LINDLEY-1956], [REF-PUKELSHEIM-2006], [REF-FEDOROV-1972].

"""

from __future__ import annotations

import itertools
import math
import unittest

from uncertis.measurement import Quantizer
from uncertis.measurement.design import (
    ExactDesign,
    MeasurementAwareDesignProblem,
    budgeted_exchange_design,
    linear_gaussian_information_gain,
    linear_gaussian_posterior_update,
    next_measurement_choice,
    nuisance_information_gain,
    polynomial_basis,
    quantized_gaussian_fisher_information,
    schur_complement_information,
    shared_offset_information_gain,
    shared_offset_joint_information_gain,
    simulate_sequential_design,
)
from uncertis.numerics.linalg import inverse_spd


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place, scaled for an exponent if present.

    References:
        [REF-PUKELSHEIM-2006]. No mathematical equation is evaluated.

    """
    mantissa, _, exponent = text.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


class StoredValueMixin(unittest.TestCase):
    """Compare a value with a stored decimal within half a unit."""

    def assert_stored(self, actual: float, text: str) -> None:
        """Assert agreement with the stored decimal within half a unit.

        Args:
            actual: Computed value.
            text: Stored decimal as written.

        References:
            [REF-PUKELSHEIM-2006]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


def relative(actual: float, expected: float) -> float:
    """Return the relative difference of two numbers.

    References:
        [REF-PUKELSHEIM-2006]. No mathematical equation is evaluated.

    """
    return abs(actual - expected) / max(abs(expected), 1e-300)


class QuantizedInformationTests(StoredValueMixin):
    """Fisher information of a quantized Gaussian reading."""

    def test_fx_04_adc_codes_and_information(self) -> None:
        """FX-04-ADC: five saturating codes, mu = 1.2, sigma = 0.6."""
        result = quantized_gaussian_fisher_information(
            1.2, 0.6, 1.0, code_min=-2, code_max=2
        )
        stored = (
            "3.397673125e-06",
            "0.002299868459",
            "0.1193692384",
            "0.5697899567",
            "0.3085375387",
        )
        self.assertEqual(result.codes, (-2, -1, 0, 1, 2))
        for p, text in zip(result.probabilities, stored, strict=True):
            self.assert_stored(p, text)
        self.assertAlmostEqual(math.fsum(result.probabilities), 1.0, delta=1e-14)
        self.assert_stored(result.information, "2.171342016")
        self.assert_stored(result.analog_information, "2.777777778")
        self.assert_stored(result.ratio, "0.7816831257")
        self.assertLessEqual(relative(result.analog_information, 1 / 0.36), 1e-12)

    def test_fx_04_adc_matches_quantizer_and_differences(self) -> None:
        """FX-04-ADC: equals the measurement quantizer and a difference check."""
        result = quantized_gaussian_fisher_information(
            1.2, 0.6, 1.0, code_min=-2, code_max=2
        )
        quantizer = Quantizer(1.0, 0.0, -2, 2)
        self.assertLessEqual(
            relative(result.information, quantizer.fisher_information(1.2, 0.6)),
            1e-12,
        )
        eps = 1e-6
        up = quantizer.code_probabilities(1.2 + eps, 0.6)
        down = quantizer.code_probabilities(1.2 - eps, 0.6)
        base = quantizer.code_probabilities(1.2, 0.6)
        total = math.fsum(((up[k] - down[k]) / (2 * eps)) ** 2 / base[k] for k in base)
        self.assertLessEqual(relative(result.information, total), 1e-6)

    def test_fx_04_adc_data_processing_inequality(self) -> None:
        """FX-04-ADC: I_q <= 1 / sigma^2 for steps, offsets and means."""
        for step, mu in itertools.product((0.3, 1.0, 2.5), (-0.7, 0.0, 1.2)):
            result = quantized_gaussian_fisher_information(mu, 0.6, step, offset=0.1)
            self.assertLessEqual(result.ratio, 1.0 + 1e-12)
            self.assertGreater(result.ratio, 0.0)

    def test_fx_04_adc_ratio_tends_to_one_as_step_shrinks(self) -> None:
        """FX-04-ADC: 1 - ratio ~ step^2 / (12 sigma^2), the uniform-noise term."""
        for step in (0.1, 0.01):
            result = quantized_gaussian_fisher_information(1.2, 1.0, step)
            loss = 1.0 - result.ratio
            self.assertLessEqual(relative(loss, step * step / 12.0), 0.01)
        fine = quantized_gaussian_fisher_information(1.2, 1.0, 0.001)
        self.assertLess(1.0 - fine.ratio, 1e-6)
        self.assert_stored(1 / 12, "0.08333333333")

    def test_fx_04_adc_coarse_steps_lose_information(self) -> None:
        """FX-04-ADC: the ratio falls as the step grows at mu = 1.2."""
        ratios = [
            quantized_gaussian_fisher_information(1.2, 1.0, step).ratio
            for step in (0.01, 0.1, 0.5, 1.0, 2.0)
        ]
        for finer, coarser in zip(ratios, ratios[1:], strict=False):
            self.assertGreater(finer, coarser)
        self.assertLess(ratios[-1], 0.8)

    def test_invalid_arguments(self) -> None:
        """Non-positive scales and empty code ranges are rejected."""
        with self.assertRaises(ValueError):
            quantized_gaussian_fisher_information(0.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            quantized_gaussian_fisher_information(0.0, 1.0, -1.0)
        with self.assertRaises(ValueError):
            quantized_gaussian_fisher_information(0.0, 1.0, 1.0, code_min=3, code_max=1)
        with self.assertRaises(ValueError):
            quantized_gaussian_fisher_information(0.0, 1.0, 1e-9)


SPD4 = (
    (4.0, 1.0, 0.5, 0.2),
    (1.0, 3.0, 0.3, 0.1),
    (0.5, 0.3, 2.0, 0.4),
    (0.2, 0.1, 0.4, 1.5),
)


class NuisanceTests(StoredValueMixin):
    """Schur complement and joint versus physics-only information gain."""

    def test_schur_complement_equals_inverse_covariance_block(self) -> None:
        """The inverse of the Schur complement is the block of I^-1."""
        full = inverse_spd(SPD4)
        for interest in ((0,), (1, 3), (2, 0), (0, 1, 2)):
            result = schur_complement_information(SPD4, interest)
            for a, i in enumerate(interest):
                for b, j in enumerate(interest):
                    self.assertAlmostEqual(
                        result.marginal_covariance[a][b], full[i][j], delta=1e-12
                    )
            self.assertGreater(result.retained_fraction, 0.0)
            self.assertLessEqual(result.retained_fraction, 1.0 + 1e-12)

    def test_schur_complement_line_with_intercept_nuisance(self) -> None:
        """Runs at 0, 1, 2: slope information 5 shrinks to sum (x - mean)^2 = 2."""
        info = ((3.0, 3.0), (3.0, 5.0))
        result = schur_complement_information(info, (1,))
        self.assertAlmostEqual(
            result.known_nuisance_information[0][0], 5.0, delta=1e-12
        )
        self.assertAlmostEqual(result.effective_information[0][0], 2.0, delta=1e-12)
        self.assertAlmostEqual(result.marginal_covariance[0][0], 0.5, delta=1e-12)
        self.assertAlmostEqual(result.retained_fraction, 0.4, delta=1e-12)
        centred = schur_complement_information(((3.0, 0.0), (0.0, 2.0)), (1,))
        self.assertAlmostEqual(centred.retained_fraction, 1.0, delta=1e-12)

    def test_schur_without_nuisance_and_with_prior(self) -> None:
        """No nuisance returns the matrix; a prior precision makes a block usable."""
        whole = schur_complement_information(SPD4, (0, 1, 2, 3))
        self.assertEqual(whole.nuisance, ())
        self.assertAlmostEqual(whole.retained_fraction, 1.0, delta=1e-12)
        singular = ((2.0, 1.0, 1.0), (1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            schur_complement_information(singular, (0,))
        with self.assertRaises(ValueError):
            schur_complement_information(SPD4, (0, 0))
        prior = ((1.0, 0.0), (0.0, 1.0))
        out = schur_complement_information(
            singular, (0,), nuisance_prior_precision=prior
        )
        self.assertGreater(out.effective_information[0][0], 0.0)
        self.assertLess(out.effective_information[0][0], 2.0)

    def test_fx_12_eig_shared_offset_physics_only_and_joint(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: nuisance offset, v = 4, r = 1, s = 0.5."""
        stored = {1: "0.6496414921", 5: "0.9521187263", 20: "1.056482117"}
        for n, text in stored.items():
            out = nuisance_information_gain(
                [[1.0]] * n, [[1.0]] * n, [[4.0]], [[0.5]], [1.0] * n
            )
            self.assert_stored(out.physics_only, text)
            self.assertLessEqual(
                relative(out.physics_only, 0.5 * math.log(1.0 + 4.0 / (1.0 / n + 0.5))),
                1e-12,
            )
            expected_joint = 0.5 * math.log(1.0 + n * (4.0 + 0.5) / 1.0)
            self.assertLessEqual(relative(out.joint, expected_joint), 1e-12)
            closed = shared_offset_joint_information_gain(4.0, 1.0, 0.5, n)
            self.assertLessEqual(relative(out.joint, closed), 1e-12)
            self.assertGreater(out.nuisance_credit, 0.0)
            self.assertAlmostEqual(
                out.nuisance_credit, out.joint - out.physics_only, delta=1e-15
            )
            single = shared_offset_information_gain(4.0, 1.0, 0.5, n)
            self.assertLessEqual(relative(out.physics_only, single), 1e-12)

    def test_fx_12_eig_shared_offset_joint_grows_without_bound(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: physics-only stays below 1.098612289."""
        limit = 0.5 * math.log(1.0 + 4.0 / 0.5)
        self.assert_stored(limit, "1.098612289")
        joint = shared_offset_joint_information_gain(4.0, 1.0, 0.5, 5000)
        self.assertGreater(joint, limit)
        self.assertLess(shared_offset_information_gain(4.0, 1.0, 0.5, 5000), limit)
        self.assertEqual(shared_offset_joint_information_gain(4.0, 1.0, 0.5, 0), 0.0)

    def test_chain_rule_for_matrix_model(self) -> None:
        """Joint gain = gain about theta + gain about phi given theta."""
        a = [[1.0, 0.5], [0.2, 1.0], [1.0, -1.0], [0.3, 0.3]]
        b = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, -0.5]]
        s_t = [[2.0, 0.3], [0.3, 1.0]]
        s_p = [[0.5, 0.1], [0.1, 0.4]]
        r = [1.0, 0.5, 2.0, 1.5]
        out = nuisance_information_gain(a, b, s_t, s_p, r)
        given_theta = linear_gaussian_information_gain(b, s_p, noise_variances=r)
        self.assertLessEqual(relative(out.joint, out.physics_only + given_theta), 1e-10)
        self.assertGreater(out.physics_only, 0.0)
        with self.assertRaises(ValueError):
            nuisance_information_gain(a, b[:3], s_t, s_p, r)


def quadratic_problem(noise: bool = False) -> MeasurementAwareDesignProblem:
    """Return a quadratic model on 21 points of ``[-1, 1]``.

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007]. No equation is evaluated.

    """
    return MeasurementAwareDesignProblem(
        tuple(-1.0 + i / 10 for i in range(21)),
        polynomial_basis(2),
        (lambda x: 1.0 + 0.5 * x[0] ** 2) if noise else None,
    )


class BudgetedExchangeTests(StoredValueMixin):
    """Constrained exchange with costs and a budget."""

    def test_fx_12_dopt_quadratic_recovered_with_ample_budget(self) -> None:
        """FX-12-DOPT-QUADRATIC: six runs reach thirds at -1, 0, 1, efficiency 1."""
        problem = quadratic_problem()
        out = budgeted_exchange_design(problem, [1.0] * 21, 1e9, 6)
        self.assertEqual(sorted(out.design.points), [(-1.0,), (0.0,), (1.0,)])
        self.assertEqual(out.design.counts, (2, 2, 2))
        self.assertAlmostEqual(math.exp(out.log_det), 4 / 27, delta=1e-12)
        self.assert_stored(math.exp(out.log_det), "0.1481481481")
        self.assertAlmostEqual(out.d_efficiency, 1.0, delta=1e-5)
        self.assertTrue(out.converged)

    def test_budget_is_respected_and_cost_record_adds_up(self) -> None:
        """Total cost within budget; lines sum to the total; never worse than start."""
        problem = quadratic_problem(noise=True)
        costs = [1.0 + 2.0 * abs(x[0]) for x in problem.candidates]
        budget = 9.0
        out = budgeted_exchange_design(problem, costs, budget, 6)
        self.assertLessEqual(out.total_cost, budget + 1e-12)
        lines = math.fsum(line.subtotal for line in out.cost_lines)
        self.assertAlmostEqual(out.total_cost, lines, delta=1e-12)
        self.assertEqual(sum(line.count for line in out.cost_lines), 6)
        for line in out.cost_lines:
            self.assertEqual(line.subtotal, line.count * line.unit_cost)
        self.assertGreaterEqual(out.log_det, out.initial_log_det - 1e-12)
        self.assertGreater(out.d_efficiency, 0.0)
        self.assertLessEqual(out.d_efficiency, 1.0 + 1e-6)
        self.assertLess(out.log_det, out.reference_log_det + 1e-6)

    def test_tight_budget_lowers_efficiency(self) -> None:
        """A cheaper budget cannot beat a larger one, and is below the optimum."""
        problem = quadratic_problem()
        costs = [1.0 + 2.0 * abs(x[0]) for x in problem.candidates]
        tight = budgeted_exchange_design(problem, costs, 9.0, 6)
        loose = budgeted_exchange_design(problem, costs, 1e9, 6)
        self.assertLess(tight.d_efficiency, loose.d_efficiency)
        self.assertLessEqual(tight.total_cost, 9.0 + 1e-12)

    def test_exchange_never_worse_than_given_start(self) -> None:
        """A feasible poor start is improved or kept, never worsened."""
        problem = quadratic_problem()
        costs = [1.0] * 21
        cands = problem.candidates
        start = ExactDesign((cands[8], cands[10], cands[12]), (2, 2, 2))
        out = budgeted_exchange_design(problem, costs, 6.0, 6, start=start)
        self.assertGreaterEqual(out.log_det, out.initial_log_det)
        self.assertGreater(out.swaps, 0)
        self.assertLessEqual(out.total_cost, 6.0 + 1e-12)
        kept = budgeted_exchange_design(problem, costs, 6.0, 6, start=out.design)
        self.assertEqual(kept.swaps, 0)
        self.assertAlmostEqual(kept.log_det, out.log_det, delta=1e-12)

    def test_matches_brute_force_on_a_small_grid(self) -> None:
        """Exhaustive search over multisets bounds the exchange result."""
        points = (-1.0, -0.5, 0.0, 0.5, 1.0)
        problem = MeasurementAwareDesignProblem(points, polynomial_basis(2))
        costs = [3.0, 2.0, 1.0, 2.0, 3.0]
        budget = 9.0
        out = budgeted_exchange_design(problem, costs, budget, 4)
        best = -math.inf
        for combo in itertools.combinations_with_replacement(range(5), 4):
            if sum(costs[i] for i in combo) > budget:
                continue
            rows = [(1.0, points[i], points[i] ** 2) for i in combo]
            m = [
                [math.fsum(r[a] * r[b] for r in rows) for b in range(3)]
                for a in range(3)
            ]
            det = (
                m[0][0] * (m[1][1] * m[2][2] - m[1][2] ** 2)
                - m[0][1] * (m[0][1] * m[2][2] - m[1][2] * m[0][2])
                + m[0][2] * (m[0][1] * m[1][2] - m[1][1] * m[0][2])
            )
            if det > 0.0:
                best = max(best, math.log(det) - 3 * math.log(4))
        self.assertLessEqual(out.log_det, best + 1e-12)
        self.assertAlmostEqual(out.log_det, best, delta=1e-9)

    def test_invalid_budget_and_start(self) -> None:
        """An unaffordable budget, bad costs and infeasible starts are rejected."""
        problem = quadratic_problem()
        with self.assertRaises(ValueError):
            budgeted_exchange_design(problem, [1.0] * 21, 5.0, 6)
        with self.assertRaises(ValueError):
            budgeted_exchange_design(problem, [1.0] * 20, 50.0, 6)
        with self.assertRaises(ValueError):
            budgeted_exchange_design(problem, [-1.0] * 21, 50.0, 6)
        with self.assertRaises(ValueError):
            budgeted_exchange_design(
                problem, [1.0] * 21, 6.0, 6, start=ExactDesign(((0.05,),), (6,))
            )
        with self.assertRaises(ValueError):
            budgeted_exchange_design(
                problem, [1.0] * 21, 5.5, 5, start=ExactDesign(((0.0,),), (6,))
            )


def line_problem() -> MeasurementAwareDesignProblem:
    """Return a straight-line model with condition-dependent noise.

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007]. No equation is evaluated.

    """
    return MeasurementAwareDesignProblem(
        tuple(-1.0 + i / 4 for i in range(9)),
        polynomial_basis(1),
        lambda x: 0.5 + x[0] ** 2,
    )


class SequentialTests(unittest.TestCase):
    """One-step-ahead sequential design for a linear-Gaussian model."""

    def test_choice_equals_brute_force_argmax(self) -> None:
        """The chosen point maximizes the exact gain of a single reading."""
        problem = line_problem()
        for cov in (
            ((4.0, 0.0), (0.0, 1.0)),
            ((1.0, 0.0), (0.0, 9.0)),
            ((2.0, 0.8), (0.8, 3.0)),
        ):
            choice = next_measurement_choice(problem, cov)
            gains = [
                linear_gaussian_information_gain(
                    [problem.basis(p)], cov, noise_variances=[problem.variance_at(p)]
                )
                for p in problem.candidates
            ]
            self.assertEqual(choice.index, gains.index(max(gains)))
            for mine, exact in zip(choice.gains, gains, strict=True):
                self.assertLessEqual(relative(mine, exact), 1e-12)
            self.assertLessEqual(relative(choice.gain, max(gains)), 1e-12)

    def test_scalar_gain_matches_fx_12_eig_scalar(self) -> None:
        """FX-12-EIG-SCALAR: prior variance 4, noise 1 gives 0.8047189562."""
        problem = MeasurementAwareDesignProblem((0.0,), lambda x: (1.0,))
        choice = next_measurement_choice(problem, [[4.0]])
        self.assertLessEqual(relative(choice.gain, 0.5 * math.log(5.0)), 1e-12)
        self.assertLessEqual(abs(choice.gain - 0.8047189562), half_unit("0.8047189562"))

    def test_excluded_candidates(self) -> None:
        """Excluded candidates are skipped; excluding all is an error."""
        problem = line_problem()
        cov = ((4.0, 0.0), (0.0, 1.0))
        first = next_measurement_choice(problem, cov)
        second = next_measurement_choice(problem, cov, excluded=(first.index,))
        self.assertNotEqual(first.index, second.index)
        self.assertLessEqual(second.gain, first.gain)
        with self.assertRaises(ValueError):
            next_measurement_choice(problem, cov, excluded=range(9))

    def test_update_equals_batch_posterior(self) -> None:
        """Rank-one updates equal the batch posterior of the same readings."""
        problem = line_problem()
        prior_mean = (0.5, -0.5)
        prior_cov = ((4.0, 0.5), (0.5, 2.0))
        run = simulate_sequential_design(
            problem, prior_mean, prior_cov, (1.0, 2.0), 6, seed=7
        )
        inv = inverse_spd(prior_cov)
        precision = [list(r) for r in inv]
        shift = [sum(inv[i][j] * prior_mean[j] for j in range(2)) for i in range(2)]
        for step in run.steps:
            row = problem.basis(step.point)
            var = problem.variance_at(step.point)
            for i in range(2):
                shift[i] += row[i] * step.observation / var
                for j in range(2):
                    precision[i][j] += row[i] * row[j] / var
        post = inverse_spd(tuple(tuple(r) for r in precision))
        mean = [sum(post[i][j] * shift[j] for j in range(2)) for i in range(2)]
        last = run.steps[-1]
        for i in range(2):
            self.assertAlmostEqual(last.posterior_mean[i], mean[i], delta=1e-10)
            for j in range(2):
                self.assertAlmostEqual(
                    last.posterior_covariance[i][j], post[i][j], delta=1e-10
                )

    def test_total_gain_is_the_batch_gain_of_the_chosen_rows(self) -> None:
        """Step gains add up to the exact gain of the chosen design."""
        problem = line_problem()
        prior_cov = ((4.0, 0.5), (0.5, 2.0))
        run = simulate_sequential_design(
            problem, (0.0, 0.0), prior_cov, (1.0, 2.0), 8, seed=3
        )
        rows = [problem.basis(s.point) for s in run.steps]
        noise = [problem.variance_at(s.point) for s in run.steps]
        batch = linear_gaussian_information_gain(rows, prior_cov, noise_variances=noise)
        self.assertLessEqual(relative(run.total_gain, batch), 1e-10)
        gains = [s.gain for s in run.steps]
        self.assertTrue(all(g > 0 for g in gains))
        self.assertGreaterEqual(gains[0], gains[-1])

    def test_seed_controls_readings_not_points(self) -> None:
        """The same seed reproduces the run; the points do not depend on it."""
        problem = line_problem()
        cov = ((4.0, 0.0), (0.0, 2.0))
        one = simulate_sequential_design(
            problem, (0.0, 0.0), cov, (1.0, 2.0), 5, seed=11
        )
        again = simulate_sequential_design(
            problem, (0.0, 0.0), cov, (1.0, 2.0), 5, seed=11
        )
        other = simulate_sequential_design(
            problem, (0.0, 0.0), cov, (1.0, 2.0), 5, seed=12
        )
        self.assertEqual(one, again)
        self.assertEqual([s.point for s in one.steps], [s.point for s in other.steps])
        self.assertNotEqual(
            [s.observation for s in one.steps], [s.observation for s in other.steps]
        )

    def test_simulation_recovers_the_truth(self) -> None:
        """With 200 readings the posterior mean is within 4 posterior sd."""
        problem = line_problem()
        truth = (1.0, 2.0)
        run = simulate_sequential_design(
            problem, (0.0, 0.0), ((4.0, 0.0), (0.0, 4.0)), truth, 200, seed=20261202
        )
        last = run.steps[-1]
        for i in range(2):
            sd = math.sqrt(last.posterior_covariance[i][i])
            self.assertLessEqual(abs(last.posterior_mean[i] - truth[i]), 4.0 * sd)

    def test_no_repeats_and_invalid_inputs(self) -> None:
        """Forbidding repeats exhausts the candidates; shapes are checked."""
        problem = line_problem()
        cov = ((4.0, 0.0), (0.0, 1.0))
        run = simulate_sequential_design(
            problem, (0.0, 0.0), cov, (1.0, 1.0), 9, seed=1, allow_repeats=False
        )
        self.assertEqual(len({s.index for s in run.steps}), 9)
        with self.assertRaises(ValueError):
            simulate_sequential_design(
                problem, (0.0, 0.0), cov, (1.0, 1.0), 10, allow_repeats=False
            )
        with self.assertRaises(ValueError):
            simulate_sequential_design(problem, (0.0,), cov, (1.0, 1.0), 2)
        with self.assertRaises(ValueError):
            simulate_sequential_design(problem, (0.0, 0.0), cov, (1.0, 1.0), 0)
        with self.assertRaises(ValueError):
            linear_gaussian_posterior_update([0.0], [[1.0]], [1.0], 0.0, 1.0)


if __name__ == "__main__":
    unittest.main()
