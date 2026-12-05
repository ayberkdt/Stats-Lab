"""Tests of integrated case B1 (inverse diffusion parameter estimation).

The reduced profile of ``benchmarks/case_b1_inverse_diffusion.py`` is run once
and its pieces are checked against routes written here:

* the exact-discrete case (``Fraction``): state, value, adjoint and gradient
  against a dense exact elimination and forward-mode dual numbers, both
  written in this file from the finite-volume formulas (not the benchmark's
  model code);
* the float model and its adjoint gradient against the library model, a
  central difference and the Taylor test;
* the three MAP routes against each other, the goal variance against a dense
  solve, the identifiability spectrum against a dense ``n x n`` computation;
* the mesh-refinement order, the train/validation/test discipline, and the
  stored full-profile report.

References:
    [EQ-INV-PDE-001], [EQ-INV-REDUCED-001], [EQ-INV-REDUCED-003],
    [EQ-INV-GOAL-001].

"""

from __future__ import annotations

import inspect
import json
import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import case_b1_inverse_diffusion as bench  # noqa: E402

RESULT = ROOT / "benchmarks" / "results" / "case_b1_inverse_diffusion.json"


class Dual:
    """Forward-mode dual number over ``Fraction`` (value and one tangent)."""

    def __init__(self, value: Fraction, tangent: Fraction = Fraction(0)) -> None:
        """Dual-number arithmetic."""
        self.v = Fraction(value)
        self.d = Fraction(tangent)

    @staticmethod
    def lift(x: object) -> Dual:
        """Return ``x`` as a dual number."""
        return x if isinstance(x, Dual) else Dual(Fraction(x))  # type: ignore[arg-type]

    def __add__(self, o: object) -> Dual:
        """Dual-number arithmetic."""
        o = Dual.lift(o)
        return Dual(self.v + o.v, self.d + o.d)

    __radd__ = __add__

    def __sub__(self, o: object) -> Dual:
        """Dual-number arithmetic."""
        o = Dual.lift(o)
        return Dual(self.v - o.v, self.d - o.d)

    def __rsub__(self, o: object) -> Dual:
        """Dual-number arithmetic."""
        return Dual.lift(o) - self

    def __mul__(self, o: object) -> Dual:
        """Dual-number arithmetic."""
        o = Dual.lift(o)
        return Dual(self.v * o.v, self.v * o.d + self.d * o.v)

    __rmul__ = __mul__

    def __truediv__(self, o: object) -> Dual:
        """Dual-number arithmetic."""
        o = Dual.lift(o)
        return Dual(self.v / o.v, (self.d * o.v - self.v * o.d) / (o.v * o.v))

    def __rtruediv__(self, o: object) -> Dual:
        """Dual-number arithmetic."""
        return Dual.lift(o) / self

    def __neg__(self) -> Dual:
        """Dual-number arithmetic."""
        return Dual(-self.v, -self.d)

    def __pow__(self, e: int) -> Dual:
        """Dual-number arithmetic."""
        out = Dual(Fraction(1))
        for _ in range(e):
            out = out * self
        return out


def exact_value(k: list[object]) -> object:
    """Objective of the Fraction case by dense elimination, from the formulas.

    Three cells of width 1/3, ``q = 1``, zero Dirichlet values. Sensors at 1/3
    (the midpoint of the centres 1/6 and 1/2: weights 1/2, 1/2) and at 5/6 (the
    centre of cell 2). ``sigma = 1/10``, data ``(1/10, 1/7)``, prior mean 1,
    ``P = alpha (beta h I + D'D/h)`` with ``alpha = 1/2``, ``beta = 1/10``.
    """
    h = Fraction(1, 3)
    c = [
        2 * k[0] / h,
        2 * k[0] * k[1] / ((k[0] + k[1]) * h),
        2 * k[1] * k[2] / ((k[1] + k[2]) * h),
        2 * k[2] / h,
    ]
    a = [
        [c[0] + c[1], -c[1], 0],
        [-c[1], c[1] + c[2], -c[2]],
        [0, -c[2], c[2] + c[3]],
    ]
    rhs = [h, h, h]
    n = 3
    for i in range(n):  # Gaussian elimination without pivoting (diagonally dominant)
        for r in range(i + 1, n):
            f = a[r][i] / a[i][i]
            for col in range(i, n):
                a[r][col] = a[r][col] - f * a[i][col]
            rhs[r] = rhs[r] - f * rhs[i]
    u: list[object] = [0, 0, 0]
    for i in range(n - 1, -1, -1):
        s = rhs[i]
        for col in range(i + 1, n):
            s = s - a[i][col] * u[col]
        u[i] = s / a[i][i]
    y = [(u[0] + u[1]) / 2, u[2]]
    data = [Fraction(1, 10), Fraction(1, 7)]
    misfit = sum(
        ((yi - di) / Fraction(1, 10)) ** 2 for yi, di in zip(y, data, strict=True)
    )
    d = [k[i] - 1 for i in range(3)]
    stiff, zero = Fraction(1, 2) / h, Fraction(1, 2) * Fraction(1, 10) * h
    quad = zero * (d[0] ** 2 + d[1] ** 2 + d[2] ** 2) + stiff * (
        (d[1] - d[0]) ** 2 + (d[2] - d[1]) ** 2
    )
    return (misfit + quad) / 2, u


class ExactDiscreteTests(unittest.TestCase):
    """The ``Fraction`` case against exact elimination and dual numbers."""

    def test_state_value_gradient_are_exact(self) -> None:
        """MAP objective of a 3-cell case: every number equals the exact one."""
        report = bench.verify_exact_discrete()
        k = [Fraction(1), Fraction(2), Fraction(3, 2)]
        value, u = exact_value(k)  # type: ignore[misc]
        self.assertEqual(report["value"], str(value))
        self.assertEqual(report["state"], [str(x) for x in u])  # type: ignore[attr-defined]
        gradient = []
        for j in range(3):
            lifted = [
                Dual(k[i], Fraction(1) if i == j else Fraction(0)) for i in range(3)
            ]
            gradient.append(exact_value(lifted)[0].d)  # type: ignore[index, attr-defined]
        self.assertEqual(report["gradient"], [str(g) for g in gradient])
        self.assertTrue(report["exact_types"])
        self.assertEqual(report["status"], "converged")

    def test_wrong_transpose_is_detected(self) -> None:
        """A transposed face derivative changes the gradient (negative control)."""
        model = bench.Diffusion1D(
            3,
            [Fraction(1, 3), Fraction(5, 6)],
            [Fraction(1)] * 3,
            length=Fraction(1),
            log_parameter=False,
        )
        u = model.solve([Fraction(1), Fraction(2), Fraction(3, 2)])
        p = [Fraction(1), Fraction(-2), Fraction(3)]
        m = [Fraction(1), Fraction(2), Fraction(3, 2)]
        good = model.parameter_transpose_product(u, m, p)
        # R_m dm for the unit directions, assembled column by column: R_m' p must
        # equal the transpose of that matrix applied to p.
        columns = [
            model.parameter_product(u, m, [Fraction(int(i == j)) for i in range(3)])
            for j in range(3)
        ]
        by_columns = [sum(columns[j][i] * p[i] for i in range(3)) for j in range(3)]
        self.assertEqual(good, by_columns)
        wrong = [sum(columns[i][j] * p[i] for i in range(3)) for j in range(3)]
        self.assertNotEqual(good, wrong)


class ReducedProfileTests(unittest.TestCase):
    """Checks on one run of the reduced profile."""

    report: dict[str, object]
    studies: dict[str, object]

    @classmethod
    def setUpClass(cls) -> None:
        """Run the reduced profile once."""
        cls.report = bench.run_case("reduced")
        cls.studies = cls.report["studies"]  # type: ignore[assignment]

    def test_own_model_matches_library(self) -> None:
        """Forward map and adjoint gradient agree with ``EllipticDiffusion1D``."""
        for row in self.studies["verification"]["against_library_model"]:  # type: ignore[index]
            self.assertLess(row["forward_max_abs_difference"], 1e-12)
            self.assertLess(row["gradient_max_rel_difference"], 1e-9)

    def test_central_difference_of_the_reduced_gradient(self) -> None:
        """The adjoint gradient equals a central difference to a stated margin."""
        model = bench.Diffusion1D(8, bench.sensor_positions(6), bench.source_term)
        x = [0.2 * math.sin(3 * s) for s in model.centres]
        data = [a + 0.004 for a in model.value(x)]
        prior = bench.SmoothnessPrior(8, model.h, 0.05)
        rf = bench.reduced_functional(model, data, [0.01] * 6, prior, [0.0] * 8)
        g = rf.gradient(x).gradient
        h = 1e-5
        for j in range(8):
            xp = list(x)
            xm = list(x)
            xp[j] += h
            xm[j] -= h
            fd = (rf.value(xp) - rf.value(xm)) / (2 * h)
            self.assertAlmostEqual(g[j], fd, delta=1e-6 * max(1.0, abs(g[j])))

    def test_taylor_test_passes(self) -> None:
        """Every direction shows the second-order remainder."""
        for row in self.studies["taylor_test"]:  # type: ignore[attr-defined]
            for d in row["directions"]:
                self.assertTrue(d["passed"], d)
                self.assertAlmostEqual(d["mean_slope"], 2.0, delta=0.3)
            self.assertEqual(row["adjoint_solves"], len(row["directions"]))

    def test_forward_mesh_refinement_order(self) -> None:
        """The observed order is about two on the fine meshes (margin 0.5)."""
        rows = self.studies["forward_mesh_refinement"]["rows"]  # type: ignore[index]
        orders = [r["observed_order"] for r in rows if r["observed_order"] is not None]
        self.assertGreaterEqual(len(orders), 2)
        for o in orders:
            self.assertTrue(1.5 < o < 2.6, o)
        errors = [r["max_error_to_reference"] for r in rows]
        self.assertTrue(all(a > b for a, b in zip(errors, errors[1:], strict=False)))

    def test_three_routes_reach_one_point(self) -> None:
        """Dense, matrix-free and L-BFGS routes agree in objective and point."""
        routes = self.studies["map_routes"]["routes"]  # type: ignore[index]
        values = [r["objective"] for r in routes.values()]
        self.assertLess((max(values) - min(values)) / max(values), 1e-9)
        for name, r in routes.items():
            self.assertLess(r["gradient_norm"], 1e-5, name)
            self.assertLess(r["max_abs_difference_to_dense"], 1e-6, name)
            self.assertEqual(r["status"], "converged")
            self.assertLess(r["adjoint_residual"], 1e-10)
        lbfgs = routes["lbfgs_reduced_adjoint"]
        self.assertEqual(lbfgs["failed_evaluations"], 0)
        self.assertLess(lbfgs["state_solves"], lbfgs["function_evaluations"] + 1)

    def test_goal_variance_equals_dense_and_beats_prior(self) -> None:
        """CG goal variance equals the dense Cholesky solve; data reduce it."""
        goals = self.studies["goal_posterior"]  # type: ignore[attr-defined]
        self.assertEqual(len(goals), 4)
        for g in goals:
            self.assertLess(g["relative_difference_to_dense"], 1e-8)
            self.assertLess(g["variance_ratio_posterior_to_prior"], 0.5)
            self.assertEqual(g["label"], "gauss_newton_laplace_approximation")

    def test_spectrum_equals_dense_computation(self) -> None:
        """The ``m x m`` spectrum equals the nonzero part of the ``n x n`` one."""
        check = self.studies["spectrum_dense_check"]  # type: ignore[attr-defined]
        self.assertLess(check["max_relative_difference"], 1e-7)
        self.assertLess(abs(check["smallest_dense_eigenvalue_in_the_null_space"]), 1e-9)
        spec = self.studies["identifiability_spectrum"]  # type: ignore[attr-defined]
        values = spec["prior_preconditioned_eigenvalues"]
        self.assertEqual(len(values), spec["sensors"])
        self.assertTrue(all(v > -1e-9 for v in values))
        self.assertLessEqual(spec["count_above_one"], spec["sensors"])

    def test_memory_route_matches_and_is_smaller(self) -> None:
        """The matrix-free variance equals the dense one with a smaller peak."""
        rows = self.studies["memory"]  # type: ignore[attr-defined]
        for r in rows:
            self.assertLess(r["relative_difference_of_variance"], 1e-9)
            self.assertGreater(r["peak_ratio_dense_to_matrix_free"], 1.5)
        self.assertGreater(
            rows[-1]["peak_ratio_dense_to_matrix_free"],
            rows[0]["peak_ratio_dense_to_matrix_free"],
        )

    def test_sensor_layout_changes_uncertainty(self) -> None:
        """A one-sided layout leaves the far goal much less certain."""
        rows = {r["layout"]: r for r in self.studies["sensor_layouts"]}  # type: ignore[attr-defined]
        uniform = rows["uniform"]["goal_posterior_sd"]
        left = rows["left_half"]["goal_posterior_sd"]
        self.assertGreater(left[3], 3.0 * uniform[3])


class DisciplineTests(unittest.TestCase):
    """Train, validation and test data; independence of the noise."""

    def test_selection_has_no_access_to_test_data(self) -> None:
        """The selection function takes training and validation data only."""
        names = list(inspect.signature(bench.select_prior_strength).parameters)
        self.assertEqual(names, ["exp", "alphas", "train", "validation"])
        names = list(inspect.signature(bench.fit_and_score).parameters)
        self.assertNotIn("test", names)

    def test_selection_depends_on_validation_only(self) -> None:
        """Another validation noise changes the scores; the choice is the argmin."""
        exp = bench.Experiment(16, 64, 12, 0.01)
        train = exp.data("train", "fine", bench.noise_stream("train", 0))
        v0 = exp.data("validation", "fine", bench.noise_stream("validation", 0))
        v1 = exp.data("validation", "fine", bench.noise_stream("validation", 1))
        a = bench.select_prior_strength(exp, [1e-2, 1.0], train, v0)
        b = bench.select_prior_strength(exp, [1e-2, 1.0], train, v1)
        scores_a = [r["validation_rms_sigma"] for r in a["rows"]]
        scores_b = [r["validation_rms_sigma"] for r in b["rows"]]
        self.assertNotEqual(scores_a, scores_b)
        for sel, scores in ((a, scores_a), (b, scores_b)):
            self.assertEqual(sel["selected_index"], scores.index(min(scores)))
        # the training fit does not depend on the validation noise
        self.assertEqual(
            [r["train_rms_sigma"] for r in a["rows"]],
            [r["train_rms_sigma"] for r in b["rows"]],
        )

    def test_noise_streams_are_independent_and_reproducible(self) -> None:
        """Roles use different seeds; a stream reproduces; the draws differ."""
        seeds = {bench.noise_stream(role, 0).seed for role in bench.ROLES}
        self.assertEqual(len(seeds), 3)
        a = bench.noise_vector(bench.noise_stream("train", 0), 50, 1.0)
        b = bench.noise_vector(bench.noise_stream("train", 0), 50, 1.0)
        c = bench.noise_vector(bench.noise_stream("test", 0), 50, 1.0)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        mean = sum(a) / 50
        self.assertLess(abs(mean), 0.6)

    def test_roles_cover_the_domain(self) -> None:
        """Each role has sensors in both halves of the domain."""
        exp = bench.Experiment(16, 64, 12, 0.01)
        for role in bench.ROLES:
            pos = [exp.sensors[j] for j in exp.indices(role)]
            self.assertTrue(any(p < 0.5 for p in pos) and any(p > 0.5 for p in pos))
        counts = [len(exp.indices(r)) for r in bench.ROLES]
        self.assertEqual(counts, [8, 2, 2])


class StoredReportTests(unittest.TestCase):
    """The stored full-profile report."""

    def test_report_structure_and_consistency(self) -> None:
        """Required fields exist and internal numbers agree with each other."""
        report = json.loads(RESULT.read_text(encoding="utf-8"))
        self.assertEqual(report["schema_version"], bench.SCHEMA_VERSION)
        self.assertEqual(report["command"], bench.COMMAND)
        self.assertEqual(report["profile"], "full")
        for key in (
            "problem_definition",
            "units",
            "assumptions",
            "derivative_provider",
            "backend",
            "optimizer_settings",
            "linear_solver_settings",
            "model_and_mesh_version",
            "seed_lineage",
            "budgets",
            "failure_handling",
            "objective_history",
            "kkt_or_residual_evidence",
            "validation_plan",
            "unresolved_findings",
        ):
            self.assertIn(key, report)
        s = report["studies"]
        sel = s["prior_selection"]
        self.assertFalse(sel["test_used_for_tuning"])
        self.assertIn(sel["selected_alpha"], report["budgets"]["prior_grid"])
        scores = [r["validation_rms_sigma"] for r in sel["rows"]]
        self.assertEqual(
            sel["rows"][scores.index(min(scores))]["alpha"], sel["selected_alpha"]
        )
        fh = report["failure_handling"]
        self.assertAlmostEqual(
            fh["lbfgs_failure_rate"],
            fh["lbfgs_failed_evaluations"] / fh["lbfgs_function_evaluations"],
        )
        self.assertEqual(len(s["goal_posterior"]), 4)
        for g in s["goal_posterior"]:
            self.assertLess(g["relative_difference_to_dense"], 1e-8)
        for r in s["memory"]:
            self.assertLess(r["relative_difference_of_variance"], 1e-9)
        self.assertEqual(s["replicates"]["count"], 30)
        evidence = report["kkt_or_residual_evidence"]["routes"]
        for r in evidence.values():
            self.assertLess(r["gradient_norm"], 1e-4)
        exact = s["verification"]["exact_discrete_fraction_case"]
        self.assertEqual(exact, bench.verify_exact_discrete())
        self.assertIsNone(json.loads(json.dumps(report, allow_nan=False)).get("nan"))


if __name__ == "__main__":
    unittest.main()
