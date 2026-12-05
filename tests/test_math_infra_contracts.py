"""Contract tests for the mathematical-infrastructure fixtures and variable scaling.

The module checks three things:

* the independent oracle module ``math_infra_oracles`` (MI-01 to MI-58): that it
  is independent of the library, that every fixture exists and verifies its own
  derivation, and that the fixtures the library can already answer agree with
  the library;
* the new variable and constraint scaling (MI-04, [EQ-NUM-SCALE-001] and
  [EQ-NUM-SCALE-002]);
* the contract of the existing operator and derivative interfaces (MI-01, MI-02,
  MI-03, MI-05): exact values, a wrong transpose is detected, a NaN callback is
  never reported as success, and the stale-cache case where a cache exists.

The helpers in ``linalg_helpers`` are tested here too, each with a negative
control: a deliberately wrong variant must fail.
"""

from __future__ import annotations

import ast
import importlib
import math
import os
import random
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import linalg_helpers as helpers
import math_infra_oracles as oracles

import uncertis.numerics.linalg as linalg
from uncertis.engineering.reliability import normal_linear_chance_margin
from uncertis.engineering.risk import conditional_value_at_risk
from uncertis.numerics import (
    ConstraintScaling,
    VariableScaling,
    gradient,
    jacobian_vector_product,
    value_and_hvp,
    value_and_vjp,
)
from uncertis.numerics.linalg import (
    CallbackOperator,
    Convolution1DOperator,
    DenseOperator,
    adjoint_test,
    conjugate_gradient,
    lsqr,
    minres,
)
from uncertis.stats.inference import clopper_pearson_bound

ROOT = Path(__file__).resolve().parent.parent
ORACLE_PATH = Path(oracles.__file__).resolve()
LEDGER = ROOT / "docs" / "research" / "math-infrastructure-progress.md"
SLOW = os.environ.get("UNCERTIS_SLOW") == "1"

ALL_IDS = tuple(f"MI-{n:02d}" for n in range(1, 59))

MATRIX_REFUSALS = (math.nan, math.inf, -math.inf)


def floats(values: object) -> list[float]:
    """Return the float values of a sequence of exact numbers."""
    return [float(v) for v in values]  # type: ignore[attr-defined]


def float_rows(rows: object) -> list[list[float]]:
    """Return the float values of a matrix of exact numbers."""
    return [floats(r) for r in rows]  # type: ignore[attr-defined]


class OracleIndependenceTest(unittest.TestCase):
    """The oracle module depends on nothing of the library."""

    def test_syntax_tree_has_no_library_import(self) -> None:
        """Syntax tree has no library import."""
        tree = ast.parse(ORACLE_PATH.read_text(encoding="utf-8"))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                roots.add((node.module or "").split(".")[0])
        self.assertNotIn("uncertis", roots)
        self.assertLessEqual(
            roots,
            {"__future__", "collections", "decimal", "fractions", "itertools"}
            | {"math", "random", "typing"},
        )

    def test_no_dynamic_evaluation(self) -> None:
        """No dynamic evaluation."""
        tree = ast.parse(ORACLE_PATH.read_text(encoding="utf-8"))
        names = {
            n.func.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        self.assertFalse(names & {"eval", "exec", "compile", "__import__"})

    def test_loads_in_a_clean_interpreter(self) -> None:
        """Loads in a clean interpreter."""
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]);"
            "import math_infra_oracles as o;"
            "assert not [m for m in sys.modules if m.split('.')[0] == 'uncertis'];"
            "assert len(o.FIXTURES) == 58;"
            "print('ok')"
        )
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        done = subprocess.run(  # noqa: S603
            [sys.executable, "-I", "-c", code, str(ORACLE_PATH.parent)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
            timeout=300,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "ok")


class OracleCatalogueTest(unittest.TestCase):
    """Every fixture exists, is fresh per call and carries its own identifier."""

    def test_identifiers_are_exactly_mi_01_to_mi_58(self) -> None:
        """Identifiers are exactly mi 01 to mi 58."""
        self.assertEqual(tuple(sorted(oracles.FIXTURES)), ALL_IDS)

    def test_each_fixture_returns_a_fresh_dict_with_its_identifier(self) -> None:
        """Each fixture returns a fresh dict with its identifier."""
        for identifier in ALL_IDS:
            with self.subTest(identifier):
                first = oracles.fixture(identifier)
                second = oracles.fixture(identifier)
                self.assertEqual(first["id"], identifier)
                self.assertIsNot(first, second)
                first["tampered"] = True
                self.assertNotIn("tampered", oracles.fixture(identifier))

    def test_unknown_identifier_is_refused(self) -> None:
        """Unknown identifier is refused."""
        with self.assertRaises(KeyError):
            oracles.fixture("MI-00")

    def test_seeded_generators_are_reproducible_and_exact(self) -> None:
        """Seeded generators are reproducible and exact."""
        a = oracles.seeded_integer_matrix(7, 3, 4)
        self.assertEqual(a, oracles.seeded_integer_matrix(7, 3, 4))
        self.assertNotEqual(a, oracles.seeded_integer_matrix(8, 3, 4))
        self.assertTrue(all(isinstance(v, Fraction) for r in a for v in r))
        v = oracles.seeded_integer_vector(7, 4)
        self.assertEqual(len(oracles.mat_vec(a, v)), 3)


class ScalingMapTest(unittest.TestCase):
    """MI-04: the scaled quantities against the exact values."""

    def setUp(self) -> None:
        """Prepare the exact fixtures and the objects under test."""
        self.fx = oracles.fixture("MI-04")
        self.scaling = VariableScaling(floats(self.fx["S"]))  # type: ignore[arg-type]
        self.x = floats(self.fx["x"])  # type: ignore[arg-type]

    def assert_close(self, got: object, want: object, rel: float = 1e-13) -> None:
        """Assert the two sequences agree to a relative tolerance."""
        got_list = list(got)  # type: ignore[call-overload]
        want_list = list(want)  # type: ignore[call-overload]
        self.assertEqual(len(got_list), len(want_list))
        for a, b in zip(got_list, want_list, strict=True):
            self.assertAlmostEqual(float(a), float(b), delta=rel * abs(float(b)))

    def test_points_map_both_ways(self) -> None:
        """Points map both ways."""
        z = self.scaling.to_scaled(self.x)
        self.assert_close(z, self.fx["z"])  # type: ignore[arg-type]
        self.assert_close(self.scaling.to_physical(z), self.x)

    def test_gradient_hessian_and_jacobian_maps(self) -> None:
        """Gradient hessian and jacobian maps."""
        q = float_rows(self.fx["Q"])  # type: ignore[arg-type]
        grad = floats(self.fx["gradient_x"])  # type: ignore[arg-type]
        gz = self.scaling.gradient_to_scaled(grad)
        self.assert_close(gz, self.fx["gradient_z"])  # type: ignore[arg-type]
        self.assert_close(self.scaling.gradient_to_physical(gz), grad)
        hz = self.scaling.hessian_to_scaled(q)
        want_h = self.fx["hessian_z"]
        for got_row, want_row in zip(hz, want_h, strict=True):  # type: ignore[arg-type]
            self.assert_close(got_row, want_row)
        for got_row, want_row in zip(
            self.scaling.hessian_to_physical(hz), q, strict=True
        ):
            self.assert_close(got_row, want_row)
        jx = float_rows(self.fx["jacobian_x"])  # type: ignore[arg-type]
        jz = self.scaling.jacobian_to_scaled(jx)
        for got_row, want_row in zip(jz, self.fx["jacobian_z"], strict=True):  # type: ignore[arg-type]
            self.assert_close(got_row, want_row)
        for got_row, want_row in zip(
            self.scaling.jacobian_to_physical(jz), jx, strict=True
        ):
            self.assert_close(got_row, want_row)

    def test_constraint_and_multiplier_maps(self) -> None:
        """Constraint and multiplier maps."""
        row = float(self.fx["row_scale"])  # type: ignore[arg-type]
        cons = ConstraintScaling([row])
        lam = float(self.fx["multiplier"])  # type: ignore[arg-type]
        self.assert_close(
            cons.multipliers_to_scaled([lam]),
            [self.fx["scaled_multiplier"]],  # type: ignore[list-item]
        )
        self.assert_close(
            cons.multipliers_to_physical(cons.multipliers_to_scaled([lam])), [lam]
        )
        omega = float(self.fx["objective_scale"])  # type: ignore[arg-type]
        both = ConstraintScaling([row], objective_scale=omega)
        # Exact: lambda = t * lambda_hat / omega, so lambda_hat = -4 * omega / t.
        self.assert_close(both.multipliers_to_scaled([lam]), [lam * omega / row])
        self.assert_close(
            both.multipliers_to_physical([lam * omega / row]),
            [self.fx["multiplier"]],  # type: ignore[list-item]
        )
        # omega = 5 and t = 10^6: lambda_hat = omega lambda / t = -1/50000, and
        # the back-map of that is the original -4 (the multiplier of the
        # original problem does not depend on the scaling).
        scaled = self.fx["scaled_multiplier_with_scaled_objective"]
        self.assertEqual(scaled, Fraction(-1, 50000))
        self.assertEqual(self.fx["row_scale"] * scaled / self.fx["objective_scale"], -4)  # type: ignore[operator]
        self.assert_close(both.multipliers_to_scaled([lam]), [scaled])  # type: ignore[list-item]
        self.assert_close(both.multipliers_to_physical([float(scaled)]), [-4.0])
        self.assert_close(cons.values_to_scaled([3.0]), [3.0 * row])
        self.assert_close(cons.values_to_physical([3.0 * row]), [3.0])

    def test_scaled_jacobian_with_variables(self) -> None:
        """Scaled jacobian with variables, against exact rational products."""
        rows = [4.0, 0.25]
        cons = ConstraintScaling(rows)
        jx = float_rows(self.fx["jacobian_x"])  # type: ignore[arg-type]
        got = cons.jacobian_to_scaled(jx, self.scaling)
        for i in range(2):
            for j in range(2):
                exact = (
                    Fraction(rows[i])
                    * Fraction(jx[i][j])
                    * Fraction(self.scaling.scales[j])
                )
                self.assertAlmostEqual(
                    got[i][j], float(exact), delta=1e-15 * abs(got[i][j])
                )

    def test_scaled_hessian_is_symmetric_bit_for_bit(self) -> None:
        """A symmetric Hessian stays exactly symmetric in both directions."""
        # Counterexamples of the review: (s_i h) s_j and (s_j h) s_i differ by
        # one ulp for these numbers.
        cases = [
            ([2.6251833548202748, 5.004807362210215], -0.505089352112619),
            ([0.3806400175678625, 8.37407452880671], -0.6723293209494665),
        ]
        rng = random.Random(5)
        for _ in range(2000):
            cases.append(
                ([rng.uniform(0.1, 10.0), rng.uniform(0.1, 10.0)], rng.uniform(-1, 1))
            )
        for scales, h in cases:
            scaling = VariableScaling(scales)
            sym = [[1.0, h], [h, 2.0]]
            to_scaled = scaling.hessian_to_scaled(sym)
            to_physical = scaling.hessian_to_physical(sym)
            self.assertEqual(to_scaled[0][1], to_scaled[1][0])
            self.assertEqual(to_physical[0][1], to_physical[1][0])
        self.assertEqual(
            VariableScaling(cases[0][0]).hessian_to_scaled([[1.0, cases[0][1]]] * 2)[0][
                1
            ],
            (cases[0][0][0] * cases[0][0][1]) * cases[0][1],
        )

    def test_maps_do_not_overflow_on_an_intermediate_product(self) -> None:
        """A finite result is returned although one product of the order is not."""
        big = 1e200
        rows = ConstraintScaling([big], objective_scale=big)
        self.assertEqual(rows.multipliers_to_physical([big]), (big,))
        self.assertEqual(rows.multipliers_to_scaled([big]), (big,))
        scaling = VariableScaling([big, 1 / big])
        hz = scaling.hessian_to_scaled([[0.0, big], [big, 0.0]])
        self.assertEqual(hz[0][1], big)
        self.assertEqual(hz[1][0], big)
        hx = scaling.hessian_to_physical([[0.0, big], [big, 0.0]])
        self.assertEqual(hx[0][1], hx[1][0])
        self.assertEqual(
            ConstraintScaling([big]).jacobian_to_scaled(
                [[big, 0.0]], VariableScaling([1 / big, 1.0])
            ),
            ((big, 0.0),),
        )
        self.assertEqual(
            VariableScaling([big]).stationarity_to_scaled(
                [big], objective_scale=1 / big
            ),
            (big,),
        )
        # A result that really overflows is still refused.
        with self.assertRaises(ValueError):
            ConstraintScaling([1.0], objective_scale=1e-200).multipliers_to_physical(
                [1e200]
            )
        with self.assertRaises(ValueError):
            scaling.hessian_to_scaled([[big, 0.0], [0.0, 0.0]])

    def test_stationarity_residual_scales_with_objective(self) -> None:
        """Stationarity residual scales with objective."""
        residual = [0.5, -2.0]
        got = self.scaling.stationarity_to_scaled(residual, objective_scale=5.0)
        s = self.scaling.scales
        self.assert_close(got, [5.0 * s[0] * 0.5, 5.0 * s[1] * -2.0])

    def test_refusals(self) -> None:
        """Refusals."""
        for bad in ([0.0, 1.0], [-1.0, 1.0], [math.nan, 1.0], [math.inf, 1.0], []):
            with self.subTest(bad), self.assertRaises((ValueError, TypeError)):
                VariableScaling(bad)
        with self.assertRaises(ValueError):
            self.scaling.to_scaled([1.0])
        with self.assertRaises(ValueError):
            self.scaling.gradient_to_scaled([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            self.scaling.hessian_to_scaled([[1.0, 2.0]])
        for bad_value in MATRIX_REFUSALS:
            with self.subTest(bad_value), self.assertRaises(ValueError):
                self.scaling.gradient_to_scaled([bad_value, 1.0])
        for bad_row in ([0.0], [-2.0], [math.nan], []):
            with self.subTest(bad_row), self.assertRaises((ValueError, TypeError)):
                ConstraintScaling(bad_row)
        with self.assertRaises(ValueError):
            ConstraintScaling([1.0], objective_scale=0.0)
        with self.assertRaises(ValueError):
            ConstraintScaling([1.0]).multipliers_to_scaled([1.0, 2.0])
        with self.assertRaises(ValueError):
            self.scaling.stationarity_to_scaled([1.0, 1.0], objective_scale=-1.0)
        with self.assertRaises(ValueError):
            # An overflowing product is refused, not returned as infinity.
            VariableScaling([1e300, 1.0]).gradient_to_scaled([1e300, 1.0])

    def test_frozen(self) -> None:
        """Frozen."""
        with self.assertRaises((AttributeError, TypeError)):
            self.scaling.scales = (1.0, 1.0)  # type: ignore[misc]


class ScalingRouteTest(unittest.TestCase):
    """MI-04 through independent routes: Taylor scan, AD and the exact KKT solve."""

    def setUp(self) -> None:
        """Prepare the exact fixtures and the objects under test."""
        self.fx = oracles.fixture("MI-04")
        self.s = floats(self.fx["S"])  # type: ignore[arg-type]
        self.scaling = VariableScaling(self.s)
        self.q = float_rows(self.fx["Q"])  # type: ignore[arg-type]

    def objective_x(self, x):  # type: ignore[no-untyped-def]
        """Objective x."""
        q = self.q
        return 0.5 * (
            q[0][0] * x[0] * x[0] + 2.0 * q[0][1] * x[0] * x[1] + q[1][1] * x[1] * x[1]
        )

    def objective_z(self, z):  # type: ignore[no-untyped-def]
        """Objective z."""
        return self.objective_x([self.s[0] * z[0], self.s[1] * z[1]])

    def test_taylor_remainder_of_the_scaled_objective(self) -> None:
        """Taylor remainder of the scaled objective."""
        z0 = floats(self.fx["z"])  # type: ignore[arg-type]
        gz = floats(self.fx["gradient_z"])  # type: ignore[arg-type]
        hz = float_rows(self.fx["hessian_z"])  # type: ignore[arg-type]
        v = [0.5, 1.0e-3]
        vhv = sum(v[i] * hz[i][j] * v[j] for i in range(2) for j in range(2))
        scan = helpers.taylor_scan(self.objective_z, z0, v, gz, second_derivative=vhv)
        # Quadratic: the first-order remainder is exactly h^2 v'Hv / 2 (slope 2)
        # and the second-order remainder vanishes to rounding.
        self.assertFalse(scan[1].exact)
        self.assertAlmostEqual(scan[1].window_slope(0, 6), 2.0, delta=0.05)
        self.assertTrue(scan[2].exact)

    def test_wrong_gradient_map_is_caught_by_the_scan(self) -> None:
        """Wrong gradient map is caught by the scan."""
        z0 = floats(self.fx["z"])  # type: ignore[arg-type]
        v = [0.5, 1.0e-3]
        x = floats(self.fx["x"])  # type: ignore[arg-type]
        g = floats(self.fx["gradient_x"])  # type: ignore[arg-type]
        # Negative control: the gradient divided by S instead of multiplied.
        wrong = [g[0] / self.s[0], g[1] / self.s[1]]
        self.assertNotEqual(wrong, floats(self.fx["gradient_z"]))  # type: ignore[arg-type]
        scan = helpers.taylor_scan(self.objective_z, z0, v, wrong)
        self.assertGreater(scan[1].remainders[-1], 1e-6 * scan[1].scale)
        self.assertAlmostEqual(scan[1].window_slope(0, 6), 1.0, delta=0.1)
        # The unscaled gradient is wrong as well.
        scan = helpers.taylor_scan(self.objective_z, z0, v, g)
        self.assertAlmostEqual(scan[1].window_slope(0, 6), 1.0, delta=0.1)
        self.assertEqual(len(x), 2)

    def test_forward_mode_gradient_of_the_scaled_function(self) -> None:
        """Forward mode gradient of the scaled function."""
        z0 = floats(self.fx["z"])  # type: ignore[arg-type]
        got = gradient(self.objective_z, z0)
        for a, b in zip(got, floats(self.fx["gradient_z"]), strict=True):  # type: ignore[arg-type]
            self.assertAlmostEqual(a, b, delta=1e-12 * max(1.0, abs(b)))

    def test_reverse_over_forward_hessian_action_of_the_scaled_function(self) -> None:
        """Reverse over forward hessian action of the scaled function."""
        z0 = floats(self.fx["z"])  # type: ignore[arg-type]
        hz = float_rows(self.fx["hessian_z"])  # type: ignore[arg-type]
        for v in ([1.0, 0.0], [0.0, 1.0], [0.25, -2.0e-4]):
            got = value_and_hvp(self.objective_z, z0, v).product
            want = [sum(hz[i][j] * v[j] for j in range(2)) for i in range(2)]
            for a, b in zip(got, want, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-12 * max(1.0, abs(b)))

    def test_callback_forms_match_the_oracle(self) -> None:
        """Callback forms match the oracle."""
        z0 = floats(self.fx["z"])  # type: ignore[arg-type]
        q = self.q

        def grad_x(x):  # type: ignore[no-untyped-def]
            return tuple(sum(q[i][j] * x[j] for j in range(2)) for i in range(2))

        scaled_grad = self.scaling.gradient_function_to_scaled(grad_x)
        for a, b in zip(
            scaled_grad(z0),
            floats(self.fx["gradient_z"]),
            strict=True,  # type: ignore[arg-type]
        ):
            self.assertAlmostEqual(a, b, delta=1e-13 * max(1.0, abs(b)))
        scaled_value = self.scaling.function_to_scaled(lambda x: self.objective_x(x))
        self.assertAlmostEqual(
            scaled_value(z0), self.objective_x(self.fx["x"]), places=12
        )  # type: ignore[arg-type]
        action = self.scaling.hessian_action_to_scaled(
            lambda x, v: tuple(sum(q[i][j] * v[j] for j in range(2)) for i in range(2))
        )
        hz = float_rows(self.fx["hessian_z"])  # type: ignore[arg-type]
        v = [1.0, 0.0]
        for a, b in zip(action(z0, v), (hz[0][0], hz[1][0]), strict=True):
            self.assertAlmostEqual(a, b, delta=1e-13 * max(1.0, abs(b)))

    def test_jacobian_map_against_forward_mode_directions(self) -> None:
        """Jacobian map against forward mode directions."""
        z0 = floats(self.fx["z"])  # type: ignore[arg-type]
        jx = float_rows(self.fx["jacobian_x"])  # type: ignore[arg-type]
        s = self.s

        def residual_z(z):  # type: ignore[no-untyped-def]
            x = [s[0] * z[0], s[1] * z[1]]
            # Linear map with the Jacobian of MI-04 (constants only).
            return [
                jx[0][0] * x[0] + jx[0][1] * x[1],
                jx[1][0] * x[0] + jx[1][1] * x[1],
            ]

        jz = self.scaling.jacobian_to_scaled(jx)
        for k, direction in enumerate(([1.0, 0.0], [0.0, 1.0])):
            column = jacobian_vector_product(residual_z, z0, direction).product
            for i in range(2):
                self.assertAlmostEqual(column[i], jz[i][k], delta=1e-12 * abs(jz[i][k]))

    def test_vjp_of_the_scaled_map_is_the_transpose_of_the_scaled_jacobian(
        self,
    ) -> None:
        """Vjp of the scaled map is the transpose of the scaled jacobian."""
        z0 = floats(self.fx["z"])  # type: ignore[arg-type]
        jx = float_rows(self.fx["jacobian_x"])  # type: ignore[arg-type]
        s = self.s

        def residual_z(z):  # type: ignore[no-untyped-def]
            x = [s[0] * z[0], s[1] * z[1]]
            return [
                jx[0][0] * x[0] + jx[0][1] * x[1],
                jx[1][0] * x[0] + jx[1][1] * x[1],
            ]

        jz = self.scaling.jacobian_to_scaled(jx)
        w = [1.0, -2.0]
        got = value_and_vjp(residual_z, z0, w).product
        want = [jz[0][j] * w[0] + jz[1][j] * w[1] for j in range(2)]
        for a, b in zip(got, want, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-12 * max(1.0, abs(b)))

    def kkt_solution(self, s_scales, t_scale, omega):  # type: ignore[no-untyped-def]
        """Solve the scaled equality-constrained QP of MI-18 exactly.

        The scaled problem is ``min omega f(S z)`` subject to ``T c(S z) = 0``.
        The scaled data come from the library maps (as floats); the solve is the
        exact ``Fraction`` Gauss elimination of the oracle module.
        """
        fx = oracles.fixture("MI-18")
        variables = VariableScaling(s_scales)
        rows = ConstraintScaling([t_scale], objective_scale=omega)
        hz = variables.hessian_to_scaled(float_rows(fx["H"]))  # type: ignore[arg-type]
        jz = rows.jacobian_to_scaled(float_rows(fx["A"]), variables)  # type: ignore[arg-type]
        rhs_con = rows.values_to_scaled(floats(fx["b"]))  # type: ignore[arg-type]
        n = 2
        kkt = [
            [Fraction(omega) * Fraction(hz[i][j]) for j in range(n)]
            + [Fraction(jz[0][i])]
            for i in range(n)
        ]
        kkt.append([Fraction(jz[0][j]) for j in range(n)] + [Fraction(0)])
        rhs = [Fraction(0), Fraction(0), Fraction(rhs_con[0])]
        sol = oracles.solve(tuple(tuple(r) for r in kkt), tuple(rhs))
        z = [float(sol[0]), float(sol[1])]
        lam_hat = [float(sol[2])]
        return variables.to_physical(z), rows.multipliers_to_physical(lam_hat), sol

    def test_scaled_kkt_solve_maps_back_exactly_with_power_of_two_scales(self) -> None:
        """Scaled kkt solve maps back exactly with power of two scales."""
        fx = oracles.fixture("MI-18")
        want_x = floats(fx["x"])  # type: ignore[arg-type]
        want_lam = float(fx["multiplier"][0])  # type: ignore[index]
        for scales, t_scale in (
            ((2.0**-10, 2.0**10), 2.0**20),
            ((2.0**-10, 2.0**10), 2.0**-20),
            ((2.0**12, 2.0**-12), 1.0),
        ):
            with self.subTest(scales=scales, row=t_scale):
                x, lam, _ = self.kkt_solution(scales, t_scale, 5.0)
                self.assertEqual(list(x), want_x)
                self.assertEqual(lam[0], want_lam)

    def test_scaled_kkt_solve_with_decimal_row_scales(self) -> None:
        """Scaled kkt solve with decimal row scales."""
        fx = oracles.fixture("MI-18")
        want_x = floats(fx["x"])  # type: ignore[arg-type]
        want_lam = float(fx["multiplier"][0])  # type: ignore[index]
        for t_scale in (1e6, 1e-6):
            with self.subTest(row=t_scale):
                x, lam, _ = self.kkt_solution((1e-3, 1e3), t_scale, 1.0)
                for a, b in zip(x, want_x, strict=True):
                    self.assertAlmostEqual(a, b, delta=1e-9 * abs(b))
                self.assertAlmostEqual(lam[0], want_lam, delta=1e-9 * abs(want_lam))

    def test_wrong_multiplier_map_is_caught_by_the_same_check(self) -> None:
        """A multiplier map without the objective factor fails the KKT route."""

        def no_omega(self_: ConstraintScaling, values):  # type: ignore[no-untyped-def]
            return tuple(t * v for t, v in zip(self_.row_scales, values, strict=True))

        want = float(oracles.fixture("MI-18")["multiplier"][0])  # type: ignore[index]
        _, lam, _ = self.kkt_solution((2.0**-10, 2.0**10), 2.0**20, 5.0)
        self.assertEqual(lam[0], want)
        with mock.patch.object(ConstraintScaling, "multipliers_to_physical", no_omega):
            _, wrong, _ = self.kkt_solution((2.0**-10, 2.0**10), 2.0**20, 5.0)
        self.assertNotEqual(wrong[0], want)
        self.assertEqual(wrong[0], want * 5.0)


class ExistingOperatorContractTest(unittest.TestCase):
    """MI-01, MI-05: operator products and the dot-product test."""

    def setUp(self) -> None:
        """Prepare the exact fixtures and the objects under test."""
        self.fx = oracles.fixture("MI-01")
        self.a = float_rows(self.fx["matrix"])  # type: ignore[arg-type]
        self.x = floats(self.fx["x"])  # type: ignore[arg-type]
        self.y = floats(self.fx["y"])  # type: ignore[arg-type]
        self.op = DenseOperator(self.a)

    def test_forward_and_transpose_products_are_exact(self) -> None:
        """Forward and transpose products are exact."""
        self.assertEqual(list(self.op.matvec(self.x)), floats(self.fx["Ax"]))  # type: ignore[arg-type]
        self.assertEqual(list(self.op.rmatvec(self.y)), floats(self.fx["Aty"]))  # type: ignore[arg-type]
        self.assertEqual(self.op.shape, (2, 3))

    def test_dot_product_identity(self) -> None:
        """Dot product identity."""
        result = adjoint_test(self.op, self.x, self.y)
        self.assertTrue(result.passed)
        self.assertEqual(result.forward_inner, float(self.fx["dot"]))  # type: ignore[arg-type]
        self.assertEqual(result.transpose_inner, float(self.fx["dot"]))  # type: ignore[arg-type]

    def test_wrong_transpose_is_detected_with_the_exact_inner_products(self) -> None:
        """Wrong transpose is detected with the exact inner products."""
        fx = oracles.fixture("MI-05")
        wrong_t = float_rows(fx["wrong_transpose"])  # type: ignore[arg-type]

        def wrong_rmatvec(y):  # type: ignore[no-untyped-def]
            return [sum(wrong_t[i][k] * y[k] for k in range(2)) for i in range(3)]

        bad = CallbackOperator((2, 3), lambda v: self.op.matvec(v), wrong_rmatvec)
        result = adjoint_test(bad, self.x, self.y)
        self.assertFalse(result.passed)
        self.assertEqual(result.forward_inner, float(fx["forward_inner"]))  # type: ignore[arg-type]
        self.assertEqual(result.transpose_inner, float(fx["wrong_transpose_inner"]))  # type: ignore[arg-type]
        self.assertAlmostEqual(
            result.relative_error,
            float(fx["relative_error_float"]),
            places=12,  # type: ignore[arg-type]
        )

    def test_probe_helper_passes_the_right_operator_and_fails_the_wrong_one(
        self,
    ) -> None:
        """Probe helper passes the right operator and fails the wrong one."""
        good = helpers.adjoint_probe(self.op)
        self.assertTrue(good.passed)
        self.assertLess(good.worst_relative_error, 1e-12)
        # Negative control: a transpose that is correct except for one sign.
        a = self.a

        def wrong_rmatvec(y):  # type: ignore[no-untyped-def]
            t = [sum(a[k][i] * y[k] for k in range(2)) for i in range(3)]
            t[2] = -t[2]
            return t

        bad = CallbackOperator((2, 3), self.op.matvec, wrong_rmatvec)
        probe = helpers.adjoint_probe(bad, trials=3, seed=1)
        self.assertFalse(probe.passed)
        self.assertGreater(probe.worst_relative_error, 1e-3)
        with self.assertRaises(ValueError):
            helpers.adjoint_probe(self.op, trials=0)

    def test_adjoint_test_refuses_wrong_lengths(self) -> None:
        """Adjoint test refuses wrong lengths."""
        with self.assertRaises(ValueError):
            adjoint_test(self.op, [1.0, 2.0], self.y)
        with self.assertRaises(ValueError):
            adjoint_test(self.op, self.x, [1.0])


class NanNeverSucceedsTest(unittest.TestCase):
    """MI-05: a NaN callback never gives a converged result.

    Every solver tried raises ``ValueError``; the test accepts a returned result
    only with ``converged=False``. The derivative routines are tested with NaN
    inputs only: a NaN-returning objective at a finite point is not refused by
    them (pre-existing behaviour, not covered by this fixture).
    """

    def nan_operator(self, after: int = 0) -> CallbackOperator:
        """Nan operator."""
        calls = {"n": 0}

        def matvec(v):  # type: ignore[no-untyped-def]
            calls["n"] += 1
            if calls["n"] > after:
                return [math.nan, math.nan]
            return [4.0 * v[0] + v[1], v[0] + 3.0 * v[1]]

        return CallbackOperator((2, 2), matvec, matvec)

    def test_solvers_and_the_dot_product_test_refuse_nan(self) -> None:
        """Solvers and the dot product test refuse nan."""
        for after in (0, 2):
            for solver in (conjugate_gradient, minres, lsqr):
                with self.subTest(solver=solver.__name__, after=after):
                    try:
                        result = solver(self.nan_operator(after), [1.0, 2.0])
                    except ValueError:
                        continue
                    self.assertFalse(result.converged, result)
        with self.assertRaises(ValueError):
            adjoint_test(self.nan_operator(), [1.0, 2.0], [1.0, 1.0])

    def test_infinite_callback_is_refused_too(self) -> None:
        """Infinite callback is refused too."""
        op = CallbackOperator(
            (2, 2), lambda v: [math.inf, 0.0], lambda v: [math.inf, 0.0]
        )
        with self.assertRaises(ValueError):
            conjugate_gradient(op, [1.0, 1.0])

    def test_derivative_routes_refuse_nan_data(self) -> None:
        """Derivative routes refuse nan data."""
        with self.assertRaises((ValueError, TypeError)):
            gradient(lambda x: x[0] * x[0], [math.nan])
        with self.assertRaises((ValueError, TypeError)):
            value_and_hvp(lambda x: x[0] * x[0], [1.0], [math.nan])


class ExistingDerivativeContractTest(unittest.TestCase):
    """MI-02, MI-03: exact gradients, Hessian-vector and Jacobian products."""

    def test_quadratic_value_gradient_and_hessian_vector_products(self) -> None:
        """Quadratic value gradient and hessian vector products."""
        fx = oracles.fixture("MI-02")
        x = floats(fx["x"])  # type: ignore[arg-type]
        q = float_rows(fx["Q"])  # type: ignore[arg-type]

        def f(p):  # type: ignore[no-untyped-def]
            return 0.5 * (
                q[0][0] * p[0] * p[0]
                + 2.0 * q[0][1] * p[0] * p[1]
                + q[1][1] * p[1] * p[1]
            )

        self.assertEqual(list(gradient(f, x)), floats(fx["gradient"]))  # type: ignore[arg-type]
        for v, want in zip(
            fx["directions"], fx["hessian_vector_products"], strict=True
        ):  # type: ignore[arg-type]
            product = value_and_hvp(f, x, floats(v))
            self.assertEqual(product.value, float(fx["value"]))  # type: ignore[arg-type]
            self.assertEqual(list(product.product), floats(want))
        # The exact oracle callbacks agree with the Fraction values.
        self.assertEqual(fx["function"](fx["x"]), fx["value"])  # type: ignore[operator]

    def test_taylor_scan_of_a_non_polynomial_function_has_slopes_1_2_3(self) -> None:
        """Taylor scan of a non polynomial function has slopes 1 2 3."""

        def f(p):  # type: ignore[no-untyped-def]
            return math.exp(p[0]) * math.sin(p[1])

        x = [0.3, 0.7]
        v = [1.0, -0.5]
        g = [math.exp(0.3) * math.sin(0.7), math.exp(0.3) * math.cos(0.7)]
        h_vv = (
            math.exp(0.3) * math.sin(0.7) * v[0] * v[0]
            + 2.0 * math.exp(0.3) * math.cos(0.7) * v[0] * v[1]
            - math.exp(0.3) * math.sin(0.7) * v[1] * v[1]
        )
        scan = helpers.taylor_scan(f, x, v, g, second_derivative=h_vv)
        for order, want in ((0, 1.0), (1, 2.0), (2, 3.0)):
            with self.subTest(order=order):
                self.assertAlmostEqual(scan[order].window_slope(2, 6), want, delta=0.05)
                self.assertFalse(scan[order].exact)

    def test_taylor_scan_flags_an_exact_quadratic_instead_of_a_slope(self) -> None:
        """Taylor scan flags an exact quadratic instead of a slope."""
        fx = oracles.fixture("MI-02")
        q = float_rows(fx["Q"])  # type: ignore[arg-type]

        def f(p):  # type: ignore[no-untyped-def]
            return 0.5 * (
                q[0][0] * p[0] * p[0]
                + 2.0 * q[0][1] * p[0] * p[1]
                + q[1][1] * p[1] * p[1]
            )

        v = [1.0, 0.0]
        scan = helpers.taylor_scan(
            f,
            floats(fx["x"]),
            v,
            floats(fx["gradient"]),
            second_derivative=q[0][0],  # type: ignore[arg-type]
        )
        self.assertTrue(scan[2].exact)
        self.assertFalse(scan[1].exact)
        with self.assertRaises(ValueError):
            scan[2].window_slope(0, 3)
        with self.assertRaises(ValueError):
            helpers.taylor_scan(f, [1.0], v, floats(fx["gradient"]))  # type: ignore[arg-type]

    def test_wrong_gradient_negative_control_has_slope_one(self) -> None:
        """Wrong gradient negative control has slope one."""

        def f(p):  # type: ignore[no-untyped-def]
            return math.exp(p[0]) * math.sin(p[1])

        x = [0.3, 0.7]
        v = [1.0, -0.5]
        wrong = [math.exp(0.3) * math.sin(0.7), -math.exp(0.3) * math.cos(0.7)]
        scan = helpers.taylor_scan(f, x, v, wrong)
        self.assertAlmostEqual(scan[1].window_slope(2, 6), 1.0, delta=0.05)

    def test_hessian_vector_scan_slope_two_and_a_wrong_product(self) -> None:
        """Hessian vector scan slope two and a wrong product."""

        def grad(p):  # type: ignore[no-untyped-def]
            return [
                math.exp(p[0]) * math.sin(p[1]),
                math.exp(p[0]) * math.cos(p[1]),
            ]

        x = [0.3, 0.7]
        v = [1.0, -0.5]
        hv = [
            math.exp(0.3) * (math.sin(0.7) * v[0] + math.cos(0.7) * v[1]),
            math.exp(0.3) * (math.cos(0.7) * v[0] - math.sin(0.7) * v[1]),
        ]
        scan = helpers.hessian_vector_scan(grad, x, v, hv)
        self.assertAlmostEqual(scan.window_slope(2, 6), 2.0, delta=0.05)
        wrong = helpers.hessian_vector_scan(grad, x, v, [hv[0], -hv[1]])
        self.assertAlmostEqual(wrong.window_slope(2, 6), 1.0, delta=0.05)

    def test_jacobian_products_are_exact(self) -> None:
        """Jacobian products are exact."""
        fx = oracles.fixture("MI-03")
        x = floats(fx["x"])  # type: ignore[arg-type]

        # Callback whose Jacobian at the point is the oracle matrix.
        def g(p):  # type: ignore[no-untyped-def]
            return [p[0] * p[0] + p[1], p[0] * p[1]]

        self.assertEqual(list(g(x)), floats(fx["value"]))  # type: ignore[arg-type]
        jvp = jacobian_vector_product(g, x, floats(fx["v"]))  # type: ignore[arg-type]
        self.assertEqual(list(jvp.product), floats(fx["jvp"]))  # type: ignore[arg-type]
        vjp = value_and_vjp(g, x, floats(fx["w"]))  # type: ignore[arg-type]
        self.assertEqual(list(vjp.product), floats(fx["vjp"]))  # type: ignore[arg-type]
        # <w, J v> = <J' w, v>.
        left = sum(a * b for a, b in zip(floats(fx["w"]), jvp.product, strict=True))  # type: ignore[arg-type]
        right = sum(a * b for a, b in zip(vjp.product, floats(fx["v"]), strict=True))  # type: ignore[arg-type]
        self.assertEqual(left, right)
        self.assertEqual(left, float(fx["dot"]))  # type: ignore[arg-type]
        self.assertEqual(fx["function"](fx["x"]), fx["value"])  # type: ignore[operator]
        self.assertEqual(
            tuple(
                sum(fx["jacobian"][i][j] * fx["v"][j] for j in range(2))  # type: ignore[index]
                for i in range(2)
            ),
            fx["jvp"],
        )


class StaleCacheTest(unittest.TestCase):
    """MI-05: a result must follow the data it was computed from.

    The cache of ``inverse.benchmark_orbit.TwoBodyRangeModel`` is tested in
    ``tests/test_benchmark_orbit.py`` (``LinearizationCacheTest``), where the
    defect found here (a cache keyed on the point only) was fixed.
    """

    def test_numerics_has_no_evaluation_cache(self) -> None:
        """Numerics has no evaluation cache."""
        # Not applicable as a cache test: the derivative routines in
        # uncertis.numerics keep no state between calls. The check that stands
        # in for it: a closure whose parameter changes gives the new answer.
        state = {"k": 2.0}
        f = lambda p: state["k"] * p[0] * p[0]  # noqa: E731
        self.assertEqual(gradient(f, [3.0])[0], 12.0)
        state["k"] = 5.0
        self.assertEqual(gradient(f, [3.0])[0], 30.0)


class DenseGuardTest(unittest.TestCase):
    """The no-dense guard built on ``materialize``."""

    def setUp(self) -> None:
        """Prepare the exact fixtures and the objects under test."""
        self.op = DenseOperator([[1.0, 2.0], [3.0, 4.0]])

    def test_a_materialize_call_is_refused_and_recorded(self) -> None:
        """A materialize call is refused and recorded."""
        with helpers.no_dense_guard() as record:
            with self.assertRaises(helpers.DenseMaterializationError):
                linalg.materialize(self.op)
        self.assertEqual(record.calls, [(2, 2)])
        self.assertEqual(record.refused, [(2, 2)])

    def test_the_original_function_is_restored_even_after_an_exception(self) -> None:
        """The original function is restored even after an exception."""
        before = linalg.materialize
        try:
            with helpers.no_dense_guard():
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        self.assertIs(linalg.materialize, before)
        self.assertEqual(linalg.materialize(self.op), ((1.0, 2.0), (3.0, 4.0)))

    def test_the_allowance_lets_small_calls_through_and_is_recorded(self) -> None:
        """The allowance lets small calls through and is recorded."""
        with helpers.no_dense_guard(allow_up_to=4) as record:
            self.assertEqual(linalg.materialize(self.op), ((1.0, 2.0), (3.0, 4.0)))
            with self.assertRaises(helpers.DenseMaterializationError):
                linalg.materialize(DenseOperator([[1.0] * 3] * 3))
        self.assertEqual(record.calls, [(2, 2), (3, 3)])
        self.assertEqual(record.refused, [(3, 3)])

    def test_guards_nest_and_restore_in_order(self) -> None:
        """Guards nest and restore in order."""
        with helpers.no_dense_guard(allow_up_to=4), helpers.no_dense_guard():
            with self.assertRaises(helpers.DenseMaterializationError):
                linalg.materialize(self.op)
        self.assertEqual(linalg.materialize(self.op), ((1.0, 2.0), (3.0, 4.0)))

    def test_a_negative_control_that_does_materialize_fails_the_guard(self) -> None:
        """A negative control that does materialize fails the guard."""

        def sloppy(operator: DenseOperator) -> list[float]:
            rows = linalg.materialize(operator)
            return [sum(r) for r in rows]

        with helpers.no_dense_guard():
            with self.assertRaises(helpers.DenseMaterializationError):
                sloppy(self.op)

    def test_matrix_free_least_squares_runs_under_the_guard(self) -> None:
        """Matrix free least squares runs under the guard."""
        op = Convolution1DOperator([0.25, 0.5, 0.25], 400)
        data = [1.0] * op.shape[0]
        with helpers.no_dense_guard() as record:
            result = lsqr(op, data, max_iterations=15)
        self.assertEqual(record.calls, [])
        self.assertGreater(result.counts.forward, 0)

    @unittest.skipUnless(SLOW, "n = 10^5 case; set UNCERTIS_SLOW=1")
    def test_large_matrix_free_least_squares_under_the_guard(self) -> None:
        """Large matrix free least squares under the guard."""
        op = Convolution1DOperator([0.25, 0.5, 0.25], 100_000)
        data = [1.0] * op.shape[0]
        with helpers.no_dense_guard() as record:
            lsqr(op, data, max_iterations=10)
        self.assertEqual(record.calls, [])

    def test_a_module_first_imported_inside_the_block_is_restored(self) -> None:
        """A module that binds the guard inside the block gets the original back."""
        import types

        original = linalg.materialize
        name = "uncertis._guard_probe_module"
        try:
            with helpers.no_dense_guard():
                probe = types.ModuleType(name)
                probe.materialize = linalg.materialize  # type: ignore[attr-defined]
                sys.modules[name] = probe
                self.assertIsNot(probe.materialize, original)  # type: ignore[attr-defined]
            self.assertIs(probe.materialize, original)  # type: ignore[attr-defined]
        finally:
            sys.modules.pop(name, None)

    def test_a_real_module_imported_inside_the_block_in_a_fresh_interpreter(
        self,
    ) -> None:
        """``uncertis.inverse.linear.problem`` imported inside the guard is restored."""
        code = (
            "import sys; sys.path[:0] = sys.argv[1:3];"
            "import uncertis.numerics.linalg as L, linalg_helpers as H;"
            "assert 'uncertis.inverse.linear.problem' not in sys.modules;"
            "g = H.no_dense_guard();"
            "g.__enter__();"
            "import uncertis.inverse.linear.problem as lp;"
            "g.__exit__(None, None, None);"
            "assert lp.materialize is L.materialize, lp.materialize;"
            "L.materialize(L.DenseOperator([[1.0, 2.0], [3.0, 4.0]]));"
            "print('ok')"
        )
        done = subprocess.run(  # noqa: S603
            [sys.executable, "-I", "-c", code, str(ROOT / "src"), str(ROOT / "tests")],
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "ok")


class CallCountTest(unittest.TestCase):
    """The operator-call counts of the solvers."""

    def test_conjugate_gradient_counts_on_the_two_by_two_system(self) -> None:
        """Conjugate gradient counts on the two by two system."""
        fx = oracles.fixture("MI-07")
        wrapper = helpers.counted(DenseOperator(float_rows(fx["matrix"])))  # type: ignore[arg-type]
        result = conjugate_gradient(wrapper, floats(fx["b"]))  # type: ignore[arg-type]
        self.assertTrue(result.converged)
        forward, transpose = helpers.assert_call_budget(
            wrapper, max_forward=8, max_transpose=0
        )
        self.assertEqual(transpose, 0)
        self.assertGreaterEqual(forward, 2)
        self.assertEqual(
            (wrapper.counts.forward, wrapper.counts.transpose), (forward, transpose)
        )

    def test_counts_start_at_zero_and_the_budget_check_can_fail(self) -> None:
        """Counts start at zero and the budget check can fail."""
        wrapper = helpers.counted(DenseOperator([[1.0, 0.0], [0.0, 1.0]]))
        self.assertEqual(helpers.assert_call_budget(wrapper, max_forward=0), (0, 0))
        wrapper.matvec([1.0, 1.0])
        wrapper.rmatvec([1.0, 1.0])
        with self.assertRaises(AssertionError):
            helpers.assert_call_budget(wrapper, max_forward=0)
        with self.assertRaises(AssertionError):
            helpers.assert_call_budget(wrapper, max_transpose=0)
        self.assertEqual(helpers.assert_call_budget(wrapper), (1, 1))

    def test_lsqr_uses_the_transpose(self) -> None:
        """Lsqr uses the transpose."""
        fx = oracles.fixture("MI-10")
        wrapper = helpers.counted(DenseOperator(float_rows(fx["matrix"])))  # type: ignore[arg-type]
        lsqr(wrapper, floats(fx["b"]))  # type: ignore[arg-type]
        self.assertGreater(wrapper.counts.transpose, 0)


class LibraryAgreementTest(unittest.TestCase):
    """Fixtures that the library can already answer, compared with the oracle."""

    def test_mi_07_conjugate_gradient_and_preconditioned_variant(self) -> None:
        """Mi 07 conjugate gradient and preconditioned variant."""
        fx = oracles.fixture("MI-07")
        a = DenseOperator(float_rows(fx["matrix"]))  # type: ignore[arg-type]
        b = floats(fx["b"])  # type: ignore[arg-type]
        want = floats(fx["x"])  # type: ignore[arg-type]
        plain = conjugate_gradient(a, b, tolerance=1e-14)
        self.assertEqual(plain.iterations, len(fx["cg"]["iterates"]) - 1)  # type: ignore[index]
        for got, ref in zip(plain.solution, want, strict=True):
            self.assertAlmostEqual(got, ref, places=13)
        pre = DenseOperator(float_rows(fx["jacobi_inverse"]))  # type: ignore[arg-type]
        precond = conjugate_gradient(a, b, tolerance=1e-14, preconditioner=pre)
        self.assertEqual(precond.iterations, len(fx["pcg"]["iterates"]) - 1)  # type: ignore[index]
        for got, ref in zip(precond.solution, want, strict=True):
            self.assertAlmostEqual(got, ref, places=13)
        zero = conjugate_gradient(a, [0.0, 0.0])
        self.assertEqual(zero.iterations, 0)
        self.assertEqual(tuple(zero.solution), (0.0, 0.0))

    def test_mi_08_minres_on_an_indefinite_system(self) -> None:
        """Mi 08 minres on an indefinite system."""
        fx = oracles.fixture("MI-08")
        a = DenseOperator(float_rows(fx["matrix"]))  # type: ignore[arg-type]
        result = minres(a, floats(fx["b"]), tolerance=1e-14)  # type: ignore[arg-type]
        self.assertTrue(result.converged)
        for got, ref in zip(result.solution, floats(fx["x"]), strict=True):  # type: ignore[arg-type]
            self.assertAlmostEqual(got, ref, places=12)
        self.assertEqual(fx["inertia"], (1, 1, 0))

    def test_mi_10_least_squares_plain_damped_and_rank_deficient(self) -> None:
        """Mi 10 least squares plain damped and rank deficient."""
        fx = oracles.fixture("MI-10")
        a = DenseOperator(float_rows(fx["matrix"]))  # type: ignore[arg-type]
        b = floats(fx["b"])  # type: ignore[arg-type]
        plain = lsqr(a, b, atol=1e-14, btol=1e-14)
        for got, ref in zip(plain.solution, floats(fx["x"]), strict=True):  # type: ignore[arg-type]
            self.assertAlmostEqual(got, ref, places=11)
        self.assertAlmostEqual(
            plain.residual_norm**2,
            float(fx["residual_norm_squared"]),
            places=11,  # type: ignore[arg-type]
        )
        damped = lsqr(a, b, damping=0.5, atol=1e-14, btol=1e-14)
        for got, ref in zip(
            damped.solution, floats(fx["damped_solution"]), strict=True
        ):  # type: ignore[arg-type]
            self.assertAlmostEqual(got, ref, places=11)
        rank_one = lsqr(
            DenseOperator(float_rows(fx["rank_one_matrix"])),  # type: ignore[arg-type]
            floats(fx["rank_one_b"]),  # type: ignore[arg-type]
            atol=1e-14,
            btol=1e-14,
        )
        for got, ref in zip(
            rank_one.solution,
            floats(fx["rank_one_minimum_norm_solution"]),
            strict=True,  # type: ignore[arg-type]
        ):
            self.assertAlmostEqual(got, ref, places=11)

    def test_mi_49_conditional_value_at_risk(self) -> None:
        """Mi 49 conditional value at risk."""
        fx = oracles.fixture("MI-49")
        losses = floats(fx["losses"])  # type: ignore[arg-type]
        got = conditional_value_at_risk(losses, float(fx["alpha"]))  # type: ignore[arg-type]
        self.assertAlmostEqual(got, float(fx["cvar"]), places=12)  # type: ignore[arg-type]
        for alpha, want in fx["cvar_by_alpha"].items():  # type: ignore[attr-defined]
            if not 0 < alpha < 1:
                continue
            with self.subTest(alpha=alpha):
                self.assertAlmostEqual(
                    conditional_value_at_risk(losses, float(alpha)),
                    float(want),
                    places=12,
                )

    def test_mi_54_gaussian_chance_margin(self) -> None:
        """Mi 54 gaussian chance margin."""
        fx = oracles.fixture("MI-54")
        # The library's margin is b - a'mu - z sqrt(a'Sigma a) for P(a'x <= b);
        # the oracle's g = a + b'xi <= 0 is the same with bound -a, so the
        # signs of the two margins are opposite.
        got = normal_linear_chance_margin(
            [float(fx["b"])],
            [float(fx["mu"])],
            [[float(fx["sigma"]) ** 2]],  # type: ignore[arg-type]
            -float(fx["a"]),
            float(fx["epsilon"]),  # type: ignore[arg-type]
        )
        self.assertAlmostEqual(got, -float(fx["margin_float"]), places=12)  # type: ignore[arg-type]
        self.assertTrue(fx["feasible"])
        self.assertGreater(got, 0.0)

    def test_mi_58_zero_failure_sample_size(self) -> None:
        """Mi 58 zero failure sample size."""
        fx = oracles.fixture("MI-58")
        confidence = float(fx["confidence"])  # type: ignore[arg-type]
        eps = float(fx["epsilon"])  # type: ignore[arg-type]
        smallest = int(fx["smallest_n"])  # type: ignore[arg-type]
        self.assertLessEqual(
            clopper_pearson_bound(0, smallest, confidence=confidence), eps
        )
        self.assertGreater(
            clopper_pearson_bound(0, smallest - 1, confidence=confidence), eps
        )
        for n, row in fx["bounds"].items():  # type: ignore[attr-defined]
            self.assertAlmostEqual(
                clopper_pearson_bound(0, n, confidence=confidence),
                row["upper_bound_float"],
                places=15,
            )


class LedgerConsistencyTest(unittest.TestCase):
    """The ledger table lists every fixture once and agrees with this module."""

    def rows(self) -> dict[str, list[str]]:
        """Return the table rows keyed by identifier."""
        found: dict[str, list[str]] = {}
        for line in LEDGER.read_text(encoding="utf-8").splitlines():
            if line.startswith("| MI-"):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                found.setdefault(cells[0], []).append(cells)  # type: ignore[arg-type]
        return found  # type: ignore[return-value]

    def test_every_fixture_appears_exactly_once(self) -> None:
        """Every fixture appears exactly once."""
        found = self.rows()
        self.assertEqual(tuple(sorted(found)), ALL_IDS)
        for identifier, entries in found.items():
            self.assertEqual(len(entries), 1, identifier)

    def resolve(self, name: str) -> list[object]:
        """Return the test methods named by ``[module.]Class[.method]``."""
        parts = name.split(".")
        module = sys.modules[__name__]
        if parts[0].startswith("test_"):
            module = importlib.import_module(parts[0])
            parts = parts[1:]
        cls = getattr(module, parts[0])
        if len(parts) == 2:
            return [getattr(cls, parts[1])]
        found = [getattr(cls, n) for n in dir(cls) if n.startswith("test")]
        self.assertTrue(found, name)
        if getattr(cls, "__unittest_skip__", False):
            found.append(cls)
        return found

    def test_status_matches_what_this_module_checks(self) -> None:
        """A pass names tests that exist, run and are not expected failures."""
        found = self.rows()
        for identifier, (cells,) in found.items():  # type: ignore[misc]
            status, tests = cells[-1], cells[-2]
            with self.subTest(identifier):
                if status == "pass":
                    self.assertNotEqual(tests, "-")
                    for name in tests.split("; "):
                        for method in self.resolve(name.strip("` ")):
                            self.assertFalse(
                                getattr(
                                    method, "__unittest_expecting_failure__", False
                                ),
                                name,
                            )
                            self.assertFalse(
                                getattr(method, "__unittest_skip__", False), name
                            )
                else:
                    self.assertIn(status, {"fail", "partial", "not implemented"})
                    if status == "not implemented":
                        self.assertEqual(tests, "-")

    def test_no_test_of_this_module_is_an_expected_failure(self) -> None:
        """Nothing in this module is recorded as an expected failure."""
        for name in dir(sys.modules[__name__]):
            obj = getattr(sys.modules[__name__], name)
            if isinstance(obj, type) and issubclass(obj, unittest.TestCase):
                for method_name in dir(obj):
                    method = getattr(obj, method_name)
                    self.assertFalse(
                        getattr(method, "__unittest_expecting_failure__", False),
                        f"{name}.{method_name}",
                    )

    def test_requirement_statuses_use_the_agreed_vocabulary(self) -> None:
        """Requirement statuses use the agreed vocabulary."""
        allowed = {"proposed", "partial", "verified", "blocked", "deferred", "rejected"}
        seen = 0
        for line in LEDGER.read_text(encoding="utf-8").splitlines():
            if line.startswith("| MR-"):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                self.assertIn(cells[-1], allowed, line)
                seen += 1
        self.assertGreater(seen, 0)


if __name__ == "__main__":
    unittest.main()
