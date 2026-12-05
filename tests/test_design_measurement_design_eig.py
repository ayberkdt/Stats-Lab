"""Tests for gain estimators, goal-oriented design and changeover costs (ADR-0169).

Expected values are the stored fixtures of work package 12 (FX-12-EIG-SCALAR,
FX-12-EIG-SHARED-OFFSET, FX-12-COPT-CALIBRATION) or closed forms recomputed in
the test (a log-determinant ratio of covariances, the Sherman-Morrison form,
the joint posterior covariance block, brute force over run orders). Monte
Carlo is used only as an independent check within a few standard errors with
a fixed seed.

References:
    [REF-LINDLEY-1956], [REF-RAINFORTH-ETAL-2018], [REF-PUKELSHEIM-2006],
    [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018], [REF-ATKINSON-DONEV-TOBIAS-2007].

"""

from __future__ import annotations

import math
import unittest
from itertools import combinations_with_replacement, permutations

from uncertis.measurement.design import (
    ChangeoverCosts,
    ExactDesign,
    MeasurementAwareDesignProblem,
    best_run_order,
    changeover_exchange_design,
    enumerate_changeover_design,
    estimate_design_information_gain,
    exact_design_information_gain,
    goal_oriented_exchange_design,
    goal_oriented_variance,
    inner_budget_study,
    run_order_cost,
    shared_offset_information_gain,
    shared_offset_joint_information_gain,
)
from uncertis.numerics.linalg import inverse_spd, log_det_spd


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )

    def assertRel(self, actual: float, expected: float, rel: float = 1e-12) -> None:
        """Assert a relative agreement.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - expected),
            rel * max(1.0, abs(expected)),
            msg=f"{actual} vs {expected}",
        )


def constant_problem() -> MeasurementAwareDesignProblem:
    """Return one candidate with the constant basis (``y = theta + ...``).

    References:
        [EQ-MEAS-DES-012]. No mathematical equation is evaluated.

    """
    return MeasurementAwareDesignProblem(((0.0,),), lambda x: (1.0,))


def line_problem(
    noise: object = None,
) -> MeasurementAwareDesignProblem:
    """Return a straight-line problem on an 11-point grid of ``[-1, 1]``.

    References:
        [EQ-MEAS-DES-003]. No mathematical equation is evaluated.

    """
    grid = tuple((round(-1.0 + 0.2 * i, 10),) for i in range(11))
    return MeasurementAwareDesignProblem(
        grid,
        lambda x: (1.0, x[0]),
        noise,  # type: ignore[arg-type]
    )


def quadratic_problem() -> MeasurementAwareDesignProblem:
    """Return quadratic regression on five points of ``[-1, 1]``.

    References:
        [EQ-MEAS-DES-003]. No mathematical equation is evaluated.

    """
    return MeasurementAwareDesignProblem(
        tuple((v,) for v in (-1.0, -0.5, 0.0, 0.5, 1.0)),
        lambda x: (1.0, x[0], x[0] ** 2),
    )


def factor_problem() -> MeasurementAwareDesignProblem:
    """Return ``a`` on three levels (quadratic) and ``b`` on two levels.

    References:
        [EQ-MEAS-DES-003]. No mathematical equation is evaluated.

    """
    points = tuple((a, b) for a in (-1.0, 0.0, 1.0) for b in (-1.0, 1.0))
    return MeasurementAwareDesignProblem(points, lambda x: (1.0, x[0], x[0] ** 2, x[1]))


def square_problem() -> MeasurementAwareDesignProblem:
    """Return the main-effects-and-interaction model on a square plus centre.

    References:
        [EQ-MEAS-DES-003]. No mathematical equation is evaluated.

    """
    points = tuple((a, b) for a in (-1.0, 1.0) for b in (-1.0, 1.0)) + ((0.0, 0.0),)
    return MeasurementAwareDesignProblem(
        points, lambda x: (1.0, x[0], x[1], x[0] * x[1])
    )


def log_det(matrix: tuple[tuple[float, ...], ...]) -> float:
    """Return ``log det`` of an SPD matrix.

    References:
        [EQ-LINALG-006]. Evaluates ``log det``.

    """
    return log_det_spd(matrix)


def gaussian_gain(
    rows: tuple[tuple[float, ...], ...],
    prior: tuple[tuple[float, ...], ...],
    noise: tuple[tuple[float, ...], ...],
) -> float:
    """Return ``1/2 (log det(F S F' + C) - log det C)``, the Gaussian gain.

    References:
        [REF-LINDLEY-1956]. Evaluates the mutual information of the Gaussian
        pair ``(theta, y)`` from the covariance of the data.

    """
    n = len(rows)
    total = tuple(
        tuple(
            noise[i][j]
            + sum(
                rows[i][a] * prior[a][b] * rows[j][b]
                for a in range(len(prior))
                for b in range(len(prior))
            )
            for j in range(n)
        )
        for i in range(n)
    )
    return 0.5 * (log_det(total) - log_det(noise))


# ---------------------------------------------------------------- gains


class GainAdapterTests(StoredValueMixin):
    """Closed forms and estimators of a design with a shared offset."""

    def test_fx_12_eig_scalar_closed_form(self) -> None:
        """FX-12-EIG-SCALAR: prior variance 4 and noise variance 1 give 0.804719."""
        gain = exact_design_information_gain(constant_problem(), [(0.0,)], ((4.0,),))
        self.assertRel(gain.physics_only, 0.5 * math.log(1.0 + 4.0 / 1.0))
        self.assertStored(gain.physics_only, "0.8047189562")
        self.assertEqual(gain.joint, gain.physics_only)
        self.assertEqual(gain.nuisance_credit, 0.0)

    def test_fx_12_eig_scalar_estimators(self) -> None:
        """FX-12-EIG-SCALAR: nested, contrastive and Laplace within 4 MCSE."""
        problem = constant_problem()
        for method, bias in (
            ("nested", "upward"),
            ("lower-bound", "downward"),
            ("laplace", "approximation"),
        ):
            est = estimate_design_information_gain(
                problem,
                [(0.0,)],
                ((4.0,),),
                method=method,
                samples=600,
                inner=60,
                seed=3,
            )
            self.assertEqual(est.bias, bias)
            self.assertAlmostEqual(est.exact, 0.8047189562, delta=5e-11)
            if method == "laplace":
                self.assertLess(abs(est.error), 1e-8)
            else:
                self.assertLess(abs(est.error), 4.0 * est.standard_error)

    def test_fx_12_eig_shared_offset_closed_forms(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: 0.649641, 0.952119, 1.05648 and the limit."""
        problem = constant_problem()
        stored = {1: "0.6496414921", 5: "0.9521187263", 20: "1.056482117"}
        for n, text in stored.items():
            gain = exact_design_information_gain(
                problem, [(0.0,)] * n, ((4.0,),), offset_variance=0.5
            )
            self.assertRel(
                gain.physics_only, 0.5 * math.log(1.0 + 4.0 / (1.0 / n + 0.5))
            )
            self.assertRel(
                gain.physics_only, shared_offset_information_gain(4.0, 1.0, 0.5, n)
            )
            self.assertStored(gain.physics_only, text)
            self.assertRel(
                gain.joint, shared_offset_joint_information_gain(4.0, 1.0, 0.5, n)
            )
            self.assertGreater(gain.nuisance_credit, 0.0)
        self.assertStored(0.5 * math.log(1.0 + 4.0 / 0.5), "1.098612289")

    def test_fx_12_eig_shared_offset_estimators(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: joint and physics-only estimates, n = 5."""
        problem = constant_problem()
        design = [(0.0,)] * 5
        seen = {}
        for objective in ("physics-only", "joint"):
            for method in ("nested", "lower-bound", "laplace"):
                est = estimate_design_information_gain(
                    problem,
                    design,
                    ((4.0,),),
                    offset_variance=0.5,
                    objective=objective,
                    method=method,
                    samples=300,
                    inner=80,
                    seed=11,
                )
                seen[objective, method] = est
                if method == "laplace":
                    self.assertLess(abs(est.error), 1e-8)
                else:
                    self.assertLess(abs(est.error), 4.0 * est.standard_error)
        self.assertStored(seen["physics-only", "laplace"].exact, "0.9521187263")
        joint = shared_offset_joint_information_gain(4.0, 1.0, 0.5, 5)
        self.assertRel(seen["joint", "laplace"].exact, joint)
        self.assertGreater(
            seen["joint", "laplace"].value, seen["physics-only", "laplace"].value
        )

    def test_fx_12_eig_shared_offset_laplace_n20(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: 1.05648 for 20 readings by the Laplace route."""
        est = estimate_design_information_gain(
            constant_problem(),
            [(0.0,)] * 20,
            ((4.0,),),
            offset_variance=0.5,
            method="laplace",
            samples=20,
            seed=5,
        )
        self.assertStored(est.value, "1.056482117")

    def test_condition_dependent_noise_matches_gaussian_determinants(self) -> None:
        """Correlated readings with condition-dependent noise: log-determinant form."""
        problem = line_problem(lambda x: 0.5 + x[0] ** 2)
        runs = [(-1.0,), (0.0,), (0.4,), (1.0,)]
        prior = ((2.0, 0.3), (0.3, 1.5))
        s = 0.7
        rows = tuple((1.0, x[0]) for x in runs)
        variances = tuple(0.5 + x[0] ** 2 for x in runs)
        n = len(runs)
        noise = tuple(
            tuple(s + (variances[i] if i == j else 0.0) for j in range(n))
            for i in range(n)
        )
        expected = gaussian_gain(rows, prior, noise)
        gain = exact_design_information_gain(problem, runs, prior, offset_variance=s)
        self.assertRel(gain.physics_only, expected)
        est = estimate_design_information_gain(
            problem,
            runs,
            prior,
            offset_variance=s,
            method="laplace",
            samples=8,
            seed=2,
        )
        self.assertLess(abs(est.value - expected), 1e-8)
        # Joint gain over (theta, b): covariance of the data minus the noise only.
        joint_rows = tuple((*r, 1.0) for r in rows)
        joint_prior = tuple(
            tuple(
                prior[i][j] if i < 2 and j < 2 else (s if i == j else 0.0)
                for j in range(3)
            )
            for i in range(3)
        )
        independent = tuple(
            tuple(variances[i] if i == j else 0.0 for j in range(n)) for i in range(n)
        )
        self.assertRel(gain.joint, gaussian_gain(joint_rows, joint_prior, independent))
        self.assertGreater(gain.joint, gain.physics_only)

    def test_exact_design_accepts_exact_design_object(self) -> None:
        """An ExactDesign is expanded to its runs."""
        problem = line_problem()
        design = ExactDesign(((-1.0,), (1.0,)), (2, 3))
        runs = [(-1.0,)] * 2 + [(1.0,)] * 3
        prior = ((1.0, 0.0), (0.0, 1.0))
        self.assertEqual(
            exact_design_information_gain(problem, design, prior),
            exact_design_information_gain(problem, runs, prior),
        )

    def test_gain_input_validation(self) -> None:
        """Invalid objective, method, prior and design are refused."""
        problem = constant_problem()
        with self.assertRaises(ValueError):
            estimate_design_information_gain(
                problem, [(0.0,)], ((4.0,),), objective="both"
            )
        with self.assertRaises(ValueError):
            estimate_design_information_gain(
                problem, [(0.0,)], ((4.0,),), method="mcmc"
            )
        with self.assertRaises(ValueError):
            exact_design_information_gain(problem, [], ((4.0,),))
        with self.assertRaises(ValueError):
            exact_design_information_gain(problem, [(0.0,)], ((4.0, 0.0), (0.0, 1.0)))
        with self.assertRaises(ValueError):
            exact_design_information_gain(
                problem, [(0.0,)], ((4.0,),), offset_variance=-1.0
            )
        with self.assertRaises(TypeError):
            exact_design_information_gain(object(), [(0.0,)], ((4.0,),))  # type: ignore[arg-type]


class InnerBudgetTests(StoredValueMixin):
    """Seeded study of the nested-estimator bias."""

    def test_fx_12_eig_shared_offset_inner_budget_bias(self) -> None:
        """FX-12-EIG-SHARED-OFFSET n = 5: upward bias that falls as the inner grows."""
        study = inner_budget_study(
            constant_problem(),
            [(0.0,)] * 5,
            ((4.0,),),
            [1, 4, 16, 64],
            offset_variance=0.5,
            outer=100,
            replications=12,
            seed=7,
        )
        self.assertStored(study.exact, "0.9521187263")
        self.assertEqual(study.declared_bias, "upward")
        rows = study.rows
        self.assertEqual([r.inner for r in rows], [1, 4, 16, 64])
        for row in rows[:3]:
            self.assertGreater(row.bias, 3.0 * row.mcse)
            self.assertAlmostEqual(row.bias, row.mean - study.exact, delta=1e-12)
        biases = [r.bias for r in rows]
        self.assertTrue(
            all(a > b for a, b in zip(biases[:-1], biases[1:], strict=True))
        )
        # Order 1/M: a four-fold inner budget cuts the bias by about four.
        self.assertGreater(biases[1] / biases[2], 2.0)
        self.assertLess(biases[1] / biases[2], 12.0)
        # The cost grows with the inner size.
        evals = [r.model_evaluations for r in rows]
        self.assertTrue(all(a < b for a, b in zip(evals[:-1], evals[1:], strict=True)))

    def test_seeded_estimate_is_reproducible(self) -> None:
        """The same seed gives the same estimate; another seed does not."""
        problem = constant_problem()
        args = (problem, [(0.0,)] * 2, ((4.0,),))
        a = estimate_design_information_gain(*args, samples=50, inner=10, seed=4)
        b = estimate_design_information_gain(*args, samples=50, inner=10, seed=4)
        c = estimate_design_information_gain(*args, samples=50, inner=10, seed=5)
        self.assertEqual(a, b)
        self.assertNotEqual(a.value, c.value)

    def test_study_input_validation(self) -> None:
        """Sizes and replications are checked."""
        args = (constant_problem(), [(0.0,)], ((4.0,),))
        with self.assertRaises(ValueError):
            inner_budget_study(*args, [])
        with self.assertRaises(ValueError):
            inner_budget_study(*args, [0, 2])
        with self.assertRaises(ValueError):
            inner_budget_study(*args, [2], replications=1)


# ---------------------------------------------------------------- goal


class GoalOrientedTests(StoredValueMixin):
    """Posterior variance of a linear quantity of interest and its design."""

    def test_fx_12_copt_calibration_variance_factors(self) -> None:
        """FX-12-COPT-CALIBRATION: factors 1.36 and 1 at x0 = 0.6, flat prior."""
        problem = line_problem()
        x0 = 0.6
        n = 10
        equal = [(-1.0,)] * 5 + [(1.0,)] * 5
        c_opt = [(-1.0,)] * 2 + [(1.0,)] * 8
        for runs, m1, text in ((equal, 0.0, "1.36"), (c_opt, 0.6, "1.0")):
            expected = (1.0 - 2.0 * m1 * x0 + x0 * x0) / (1.0 - m1 * m1)
            got = n * goal_oriented_variance(problem, runs, (1.0, x0))
            self.assertRel(got, expected)
            self.assertStored(got, text)
        self.assertStored(8 / 10, "0.8")
        self.assertStored(1.0 - 0.6**2, "0.64")

    def test_variance_equals_joint_posterior_block(self) -> None:
        """With an offset and a prior the variance is the theta block of (theta, b)."""
        problem = line_problem(lambda x: 1.0 + 0.5 * x[0] ** 2)
        runs = [(-1.0,), (-0.2,), (0.6,), (1.0,), (1.0,)]
        prior = ((2.0, 0.2), (0.2, 1.0))
        s = 0.8
        c = (1.0, 0.6)
        got = goal_oriented_variance(
            problem, runs, c, prior_covariance=prior, offset_variance=s
        )
        # Joint precision of (theta, b): prior + J' R^-1 J.
        joint_prior = tuple(
            tuple(
                prior[i][j] if i < 2 and j < 2 else (s if i == j else 0.0)
                for j in range(3)
            )
            for i in range(3)
        )
        precision = [list(row) for row in inverse_spd(joint_prior)]
        for x in runs:
            row = (1.0, x[0], 1.0)
            r = 1.0 + 0.5 * x[0] ** 2
            for i in range(3):
                for j in range(3):
                    precision[i][j] += row[i] * row[j] / r
        covariance = inverse_spd(tuple(tuple(r) for r in precision))
        expected = sum(
            c[i] * covariance[i][j] * c[j] for i in range(2) for j in range(2)
        )
        self.assertRel(got, expected)

    def test_flat_prior_singular_information_is_infinite(self) -> None:
        """A one-point design cannot identify a line; the variance is infinite."""
        self.assertEqual(
            goal_oriented_variance(line_problem(), [(1.0,)] * 3, (1.0, 0.6)), math.inf
        )

    def test_exchange_matches_enumeration_on_the_line(self) -> None:
        """FX-12-COPT-CALIBRATION: exchange reaches the enumerated optimum, factor 1."""
        problem = line_problem()
        c = (1.0, 0.6)
        result = goal_oriented_exchange_design(problem, c, 5)
        best = min(
            goal_oriented_variance(problem, d, c)
            for d in combinations_with_replacement(problem.candidates, 5)
        )
        self.assertRel(result.variance, best)
        self.assertRel(5 * result.variance, 1.0)
        self.assertTrue(result.converged)
        self.assertLessEqual(result.variance, result.initial_variance)
        self.assertEqual(result.design.counts, (1, 4))
        self.assertEqual(result.design.points, ((-1.0,), (1.0,)))

    def test_goal_oriented_design_differs_from_d_optimal(self) -> None:
        """Ten runs on a line: D gives 5/5 (factor 1.36), the goal gives factor 1."""
        problem = line_problem()
        c = (1.0, 0.6)
        result = goal_oriented_exchange_design(problem, c, 10)
        self.assertEqual(result.d_design.points, ((-1.0,), (1.0,)))
        self.assertEqual(result.d_design.counts, (5, 5))
        self.assertFalse(result.same_design)
        self.assertRel(10 * result.d_variance, 1.36)
        self.assertRel(10 * result.variance, 1.0)
        self.assertRel(result.variance_ratio, 1.36)

        # Efficiency from the information determinants of the returned designs.
        def det_m(design: ExactDesign) -> float:
            """Return ``det(sum_i f f')`` of an exact design.

            References:
                [EQ-OED-INFO-001]. Evaluates the determinant of a 2 x 2 matrix.

            """
            runs = design.runs()
            a = float(len(runs))
            b = sum(x[0] for x in runs)
            d = sum(x[0] ** 2 for x in runs)
            return a * d - b * b

        expected = math.sqrt(det_m(result.design) / det_m(result.d_design))
        self.assertRel(result.d_efficiency, expected, 1e-9)
        self.assertLess(result.d_efficiency, 1.0)

    def test_quadratic_goal_differs_from_d_optimal_and_matches_enumeration(
        self,
    ) -> None:
        """Quadratic regression, prediction at 0.6: goal beats D, enumeration agrees."""
        problem = quadratic_problem()
        c = (1.0, 0.6, 0.36)
        result = goal_oriented_exchange_design(problem, c, 6)
        best = min(
            goal_oriented_variance(problem, d, c)
            for d in combinations_with_replacement(problem.candidates, 6)
        )
        self.assertRel(result.variance, best)
        self.assertEqual(result.d_design.points, ((-1.0,), (0.0,), (1.0,)))
        self.assertEqual(result.d_design.counts, (2, 2, 2))
        self.assertLess(result.variance, result.d_variance)
        self.assertFalse(result.same_design)

    def test_prior_and_offset_exchange_matches_enumeration(self) -> None:
        """A proper prior and a shared offset: exchange equals enumeration."""
        problem = quadratic_problem()
        c = (1.0, -0.3, 0.09)
        prior = ((3.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 1.0))
        result = goal_oriented_exchange_design(
            problem, c, 4, prior_covariance=prior, offset_variance=0.5
        )
        best = min(
            goal_oriented_variance(
                problem, d, c, prior_covariance=prior, offset_variance=0.5
            )
            for d in combinations_with_replacement(problem.candidates, 4)
        )
        self.assertRel(result.variance, best)

    def test_restarts_are_deterministic_and_never_worse(self) -> None:
        """Seeded restarts reproduce and do not lose to the single start."""
        problem = quadratic_problem()
        c = (1.0, 0.6, 0.36)
        single = goal_oriented_exchange_design(problem, c, 6)
        a = goal_oriented_exchange_design(problem, c, 6, restarts=3, seed=9)
        b = goal_oriented_exchange_design(problem, c, 6, restarts=3, seed=9)
        self.assertEqual(a, b)
        self.assertLessEqual(a.variance, single.variance * (1.0 + 1e-12))

    def test_start_design_must_fit(self) -> None:
        """A start off the candidates or with the wrong size is refused."""
        problem = line_problem()
        with self.assertRaises(ValueError):
            goal_oriented_exchange_design(
                problem, (1.0, 0.0), 2, start=ExactDesign(((0.3,),), (2,))
            )
        with self.assertRaises(ValueError):
            goal_oriented_exchange_design(
                problem, (1.0, 0.0), 3, start=ExactDesign(((0.2,),), (2,))
            )

    def test_goal_input_validation(self) -> None:
        """Contrast, runs and candidates are checked."""
        problem = line_problem()
        with self.assertRaises(ValueError):
            goal_oriented_variance(problem, [(0.0,)], (0.0, 0.0))
        with self.assertRaises(ValueError):
            goal_oriented_variance(problem, [(0.0,)], (1.0,))
        with self.assertRaises(ValueError):
            goal_oriented_exchange_design(problem, (1.0, 0.0), 0)
        repeated = MeasurementAwareDesignProblem(((0.0,), (0.0,)), lambda x: (1.0,))
        with self.assertRaises(ValueError):
            goal_oriented_exchange_design(repeated, (1.0,), 2)


# ---------------------------------------------------------------- cost


class ChangeoverTests(StoredValueMixin):
    """Run order, cost record and the exchange design with changeover costs."""

    def test_cost_record_of_a_given_order(self) -> None:
        """Setup, run and changeover costs add up; changes are counted per factor."""
        problem = square_problem()
        costs = ChangeoverCosts(
            (5.0, 1.0), run_costs=(1.0, 2.0, 3.0, 4.0, 5.0), setup_cost=2.0
        )
        order = [(-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (0.0, 0.0), (0.0, 0.0)]
        report = run_order_cost(problem, order, costs)
        # runs: indices 0, 1, 3, 4, 4 -> 1 + 2 + 4 + 5 + 5
        self.assertRel(report.run_cost, 17.0)
        # changes: b (-1 -> 1), a (-1 -> 1), then both (1,1) -> (0,0)
        self.assertEqual(report.changes, (2, 2))
        self.assertRel(report.changeover_cost, 2 * 5.0 + 2 * 1.0)
        self.assertRel(report.total_cost, 2.0 + 17.0 + 12.0)
        self.assertEqual(report.run_order, tuple(order))

    def test_initial_levels_charge_the_first_run(self) -> None:
        """With initial levels the first run pays for the factors it changes."""
        problem = square_problem()
        order = [(1.0, -1.0), (1.0, 1.0)]
        free = run_order_cost(problem, order, ChangeoverCosts((5.0, 1.0)))
        charged = run_order_cost(
            problem, order, ChangeoverCosts((5.0, 1.0), initial_levels=(-1.0, -1.0))
        )
        self.assertRel(free.changeover_cost, 1.0)
        self.assertRel(charged.changeover_cost, 5.0 + 1.0)
        self.assertEqual(charged.changes, (1, 1))

    def test_best_run_order_equals_brute_force_over_permutations(self) -> None:
        """The subset dynamic program matches every permutation of six runs."""
        problem = square_problem()
        costs = ChangeoverCosts(
            (5.0, 1.0), run_costs=(1.0, 1.0, 1.0, 1.0, 2.0), initial_levels=(1.0, 1.0)
        )
        for chosen in (
            [(-1.0, -1.0), (1.0, 1.0), (0.0, 0.0), (-1.0, 1.0), (1.0, 1.0), (0.0, 0.0)],
            [
                (1.0, -1.0),
                (1.0, -1.0),
                (-1.0, 1.0),
                (0.0, 0.0),
                (-1.0, -1.0),
                (1.0, 1.0),
            ],
        ):
            best = best_run_order(problem, chosen, costs)
            brute = min(
                run_order_cost(problem, order, costs).total_cost
                for order in set(permutations(chosen))
            )
            self.assertRel(best.total_cost, brute)
            self.assertEqual(sorted(best.run_order), sorted(chosen))
            # Never worse than the order as listed.
            self.assertLessEqual(
                best.total_cost,
                run_order_cost(problem, chosen, costs).total_cost + 1e-12,
            )

    def test_exchange_matches_enumeration_on_a_tiny_grid(self) -> None:
        """Exchange and full enumeration agree for several budgets and trade-offs."""
        problem = factor_problem()
        costs = ChangeoverCosts((6.0, 1.0))
        for budget, tradeoff in (
            (None, 0.0),
            (None, 0.1),
            (15.0, 0.0),
            (14.0, 0.0),
            (13.0, 0.0),
        ):
            exchange = changeover_exchange_design(
                problem, 6, costs, budget=budget, tradeoff=tradeoff
            )
            exact = enumerate_changeover_design(
                problem, 6, costs, budget=budget, tradeoff=tradeoff
            )
            self.assertEqual(exact.method, "enumeration")
            self.assertEqual(exact.evaluations, math.comb(6 + 6 - 1, 6))
            self.assertAlmostEqual(exchange.score, exact.score, delta=1e-9)
            self.assertAlmostEqual(exchange.log_det, exact.log_det, delta=1e-9)
            if budget is not None:
                self.assertLessEqual(exchange.cost.total_cost, budget + 1e-9)
            self.assertTrue(exchange.converged)

    def test_budget_changes_the_design_and_the_cost_is_reported(self) -> None:
        """A tighter budget costs information; the order and total cost are reported."""
        problem = factor_problem()
        costs = ChangeoverCosts((6.0, 1.0))
        free = changeover_exchange_design(problem, 6, costs)
        tight = changeover_exchange_design(problem, 6, costs, budget=14.0)
        self.assertRel(free.cost.total_cost, 15.0)
        self.assertRel(tight.cost.total_cost, 14.0)
        self.assertLess(tight.log_det, free.log_det)
        self.assertEqual(len(tight.cost.run_order), 6)
        self.assertEqual(sorted(tight.cost.run_order), sorted(tight.design.runs()))
        # The reported order is the cheapest one for the design.
        again = best_run_order(problem, tight.design, costs)
        self.assertRel(again.total_cost, tight.cost.total_cost)
        self.assertEqual(tight.cost.changes, again.changes)
        # Total = setup + runs + changeovers by construction.
        self.assertRel(
            tight.cost.total_cost,
            tight.cost.setup_cost + tight.cost.run_cost + tight.cost.changeover_cost,
        )

    def test_exchange_with_run_costs_setup_and_restarts(self) -> None:
        """Run costs and setup enter the total; restarts are reproducible."""
        problem = square_problem()
        costs = ChangeoverCosts(
            (5.0, 1.0), run_costs=(1.0, 1.0, 1.0, 1.0, 3.0), setup_cost=2.0
        )
        a = changeover_exchange_design(
            problem, 5, costs, tradeoff=0.05, restarts=2, seed=3
        )
        b = changeover_exchange_design(
            problem, 5, costs, tradeoff=0.05, restarts=2, seed=3
        )
        exact = enumerate_changeover_design(problem, 5, costs, tradeoff=0.05)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a.score, exact.score, delta=1e-9)
        self.assertRel(
            a.cost.run_cost,
            sum(
                costs.run_costs[problem.candidates.index(p)]  # type: ignore[index]
                for p in a.cost.run_order
            ),
        )

    def test_budget_too_small_and_singular_only(self) -> None:
        """A budget below the cheapest runs is refused; a singular one is flagged."""
        problem = square_problem()
        costs = ChangeoverCosts((5.0, 1.0), run_costs=(1.0,) * 5, setup_cost=2.0)
        with self.assertRaises(ValueError):
            changeover_exchange_design(problem, 6, costs, budget=7.0)
        with self.assertRaises(ValueError):
            enumerate_changeover_design(problem, 6, costs, budget=7.0)
        # 13 pays the four corners but 6 runs and setup cost 2 leave no room.
        singular = changeover_exchange_design(problem, 6, costs, budget=14.0)
        self.assertEqual(singular.log_det, -math.inf)

    def test_cost_input_validation(self) -> None:
        """Negative costs, wrong lengths and off-grid runs are refused."""
        problem = square_problem()
        with self.assertRaises(ValueError):
            ChangeoverCosts((-1.0, 1.0))
        with self.assertRaises(ValueError):
            ChangeoverCosts((1.0, 1.0), setup_cost=-1.0)
        with self.assertRaises(ValueError):
            ChangeoverCosts((1.0, 1.0), initial_levels=(0.0,))
        with self.assertRaises(ValueError):
            run_order_cost(problem, [(0.5, 0.5)], ChangeoverCosts((1.0, 1.0)))
        with self.assertRaises(ValueError):
            run_order_cost(problem, [(0.0, 0.0)], ChangeoverCosts((1.0,)))
        with self.assertRaises(ValueError):
            run_order_cost(
                problem, [(0.0, 0.0)], ChangeoverCosts((1.0, 1.0), run_costs=(1.0,))
            )
        with self.assertRaises(ValueError):
            changeover_exchange_design(problem, 0, ChangeoverCosts((1.0, 1.0)))
        with self.assertRaises(ValueError):
            changeover_exchange_design(
                problem, 3, ChangeoverCosts((1.0, 1.0)), tradeoff=-1.0
            )


if __name__ == "__main__":
    unittest.main()
