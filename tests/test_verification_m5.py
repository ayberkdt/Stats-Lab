"""Verification helpers applied (wave M5, ADR-0459; MR-12-04, MR-12-05, MR-12-07).

Three things are checked here:

* MR-12-05: the stale-cache check of ADR-0447 applied to the caches that the
  ledger did not list: ``inverse.adjoint.ode.SimulatorAdapter`` (two defects
  found and fixed: a cache key that ignored the sign of zero, and counters that
  counted a cache hit as an execution of the user callable),
  ``inverse.ReducedFunctional`` (keyed on ``model_version`` by design) and the
  data misfit of ``inverse.linear.proximal`` (a defect, recorded as an expected
  failure because the module belongs to another package).
* MR-12-04: the default mutant list of ``tools/mutation_check.py`` extended with
  one mutant for each of many modules of the first three waves, each killed by a
  named test (``KILLERS``; run in the slow tier), and the link between the text
  mutants and the in-memory defects of ``tests/oracle_mutations.py``
  (``catalogue``).
* MR-12-07: ``tools/benchmark_hot_paths.py --records`` emits one
  ``core.ResourceRecord`` per workload; only the fields and methods of the
  records are asserted, never a time beyond "positive and finite".

Fixture identifiers are not used: the references are hand cases (the sign of a
zero, the number of calls of a counting callable) and the mutants' named tests.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from linalg_helpers import assert_cache_invalidated, stale_cache_check

from uncertis.core import ResourceRecord
from uncertis.inverse import ReducedFunctional, SimulatorAdapter
from uncertis.inverse.adjoint.reduced import ResidualModel, StateObjective
from uncertis.inverse.linear.proximal import _Misfit
from uncertis.numerics.linalg.operators import DiagonalOperator, IdentityOperator

ROOT = Path(__file__).resolve().parents[1]
SLOW = os.environ.get("UNCERTIS_SLOW") == "1"
CRLF, LF = chr(13) + chr(10), chr(10)


def _load_tool(name: str):  # type: ignore[no-untyped-def]
    """Import ``tools/<name>.py`` as a module."""
    spec = importlib.util.spec_from_file_location(
        name + "_m5_under_test", ROOT / "tools" / (name + ".py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mc = _load_tool("mutation_check")
bench = _load_tool("benchmark_hot_paths")


# ---------------------------------------------------------------------------
# MR-12-05: SimulatorAdapter
# ---------------------------------------------------------------------------


class _Gain:
    """A simulator parameter that the adapter's cache key cannot see."""

    def __init__(self) -> None:
        """Start with gain one."""
        self.value = 1.0


class SimulatorAdapterStaleCacheTests(unittest.TestCase):
    """The stale-cache check on the opt-in cache of ``SimulatorAdapter``."""

    @staticmethod
    def _build(cache_size: int):  # type: ignore[no-untyped-def]
        """Return a builder of ``(gain, adapter)`` pairs."""

        def build() -> object:
            """Make a new pair."""
            gain = _Gain()
            adapter = SimulatorAdapter(
                1, 1, lambda x: (gain.value * x[0],), cache_size=cache_size
            )
            return gain, adapter

        return build

    @staticmethod
    def _observe(pair: object) -> object:
        """Return ``G(1.5)`` through the adapter."""
        return pair[1].value((1.5,))  # type: ignore[index]

    @staticmethod
    def _set_gain(pair: object) -> None:
        """Change what the simulator computes, behind the adapter's back."""
        pair[0].value = 2.0  # type: ignore[index]

    @staticmethod
    def _set_gain_and_clear(pair: object) -> None:
        """Change the simulator and empty the cache, as the docstring says."""
        pair[0].value = 2.0  # type: ignore[index]
        pair[1].clear_cache()  # type: ignore[index]

    def test_state_behind_the_callable_is_invisible_by_design(self) -> None:
        """The key is the exact input: a changed simulator is served stale."""
        report = stale_cache_check(
            self._build(4), self._observe, self._set_gain, name="gain"
        )
        self.assertTrue(report.stale)
        self.assertEqual(report.before, (1.5,))
        self.assertEqual(report.after, (1.5,))
        self.assertEqual(report.expected, (3.0,))

    def test_clear_cache_and_the_default_both_repair_it(self) -> None:
        """``clear_cache`` and ``cache_size=0`` give the fresh value."""
        report = assert_cache_invalidated(
            self._build(4), self._observe, self._set_gain_and_clear, name="clear"
        )
        self.assertEqual(report.after, (3.0,))
        off = assert_cache_invalidated(
            self._build(0), self._observe, self._set_gain, name="no cache"
        )
        self.assertEqual(off.after, (3.0,))

    def test_zero_and_negative_zero_are_different_inputs(self) -> None:
        """Regression: ``-0.0`` was answered with the result stored for ``0.0``.

        ``copysign(1, x)`` is ``1`` at ``0.0`` and ``-1`` at ``-0.0``. With the
        floats themselves as the key (``0.0 == -0.0``) the second request hit
        the first entry; the key is now the exact bit pattern, as in
        ``ReducedFunctional``.
        """
        sign = lambda v: (math.copysign(1.0, v[0]),)  # noqa: E731
        adapter = SimulatorAdapter(
            1,
            1,
            lambda x: (math.copysign(1.0, x[0]),),
            jvp=lambda x, v: sign(v),
            vjp=lambda x, w: (math.copysign(1.0, w[0]),),
            cache_size=8,
        )
        self.assertEqual(adapter.value((0.0,)), (1.0,))
        self.assertEqual(adapter.value((-0.0,)), (-1.0,))
        self.assertEqual(adapter.jvp((1.0,), (0.0,)), (1.0,))
        self.assertEqual(adapter.jvp((1.0,), (-0.0,)), (-1.0,))
        self.assertEqual(adapter.vjp((1.0,), (0.0,)), (1.0,))
        self.assertEqual(adapter.vjp((1.0,), (-0.0,)), (-1.0,))
        self.assertEqual(adapter.diagnostics.cache_hits, 0)
        self.assertEqual(adapter.value((-0.0,)), (-1.0,))
        self.assertEqual(adapter.diagnostics.cache_hits, 1)

    def test_counts_are_executions_and_a_hit_is_not_one(self) -> None:
        """Regression: ``jvp`` and ``vjp`` counted a cache hit as a call.

        ``SimulatorDiagnostics`` documents ``jvp_calls`` and ``vjp_calls`` as
        executions of the user callable, and ``value`` already counted that
        way; the number of entries in the list below is the reference.
        """
        executed: list[str] = []

        def forward(x):  # type: ignore[no-untyped-def]
            """Record the call."""
            executed.append("value")
            return (x[0],)

        def jvp(x, v):  # type: ignore[no-untyped-def]
            """Record the call."""
            executed.append("jvp")
            return (v[0],)

        def vjp(x, w):  # type: ignore[no-untyped-def]
            """Record the call."""
            executed.append("vjp")
            return (w[0],)

        adapter = SimulatorAdapter(1, 1, forward, jvp=jvp, vjp=vjp, cache_size=4)
        for _ in range(3):
            adapter.value((1.0,))
            adapter.jvp((1.0,), (2.0,))
            adapter.vjp((1.0,), (3.0,))
        self.assertEqual(executed, ["value", "jvp", "vjp"])
        counts, diag = adapter.counts, adapter.diagnostics
        self.assertEqual((counts.value, counts.jvp, counts.vjp), (1, 1, 1))
        self.assertEqual((diag.value_calls, diag.jvp_calls, diag.vjp_calls), (1, 1, 1))
        self.assertEqual(diag.cache_hits, 6)
        adapter.jvp((1.0,), (5.0,))
        self.assertEqual(adapter.counts.jvp, 2)
        self.assertEqual(executed.count("jvp"), 2)

    def test_finite_difference_counts_follow_the_work_done(self) -> None:
        """A cached central difference costs its forward calls once."""
        forward_calls: list[tuple[float, ...]] = []

        def forward(x):  # type: ignore[no-untyped-def]
            """Record the call."""
            forward_calls.append(tuple(x))
            return (x[0] ** 2 + x[1],)

        adapter = SimulatorAdapter(
            2,
            1,
            forward,
            finite_difference_step=1e-4,
            allow_dense_fd_vjp=True,
            cache_size=4,
        )
        for _ in range(2):
            adapter.jvp((1.0, 2.0), (1.0, 0.0))
        self.assertEqual(len(forward_calls), 2)
        self.assertEqual(adapter.counts.jvp, 1)
        self.assertEqual(adapter.counts.derivative_value, 2)
        for _ in range(2):
            adapter.vjp((1.0, 2.0), (1.0,))
        self.assertEqual(len(forward_calls), 2 + 2 * 2)
        self.assertEqual(adapter.counts.vjp, 1)
        self.assertEqual(adapter.counts.derivative_value, 2 + 4)
        self.assertEqual(adapter.diagnostics.cache_hits, 2)

    def test_without_a_cache_every_request_is_an_execution(self) -> None:
        """The default is unchanged: counts equal requests."""
        adapter = SimulatorAdapter(
            1, 1, lambda x: (x[0],), jvp=lambda x, v: (v[0],), vjp=lambda x, w: (w[0],)
        )
        for _ in range(3):
            adapter.jvp((1.0,), (1.0,))
            adapter.vjp((1.0,), (1.0,))
        self.assertEqual((adapter.counts.jvp, adapter.counts.vjp), (3, 3))
        self.assertEqual(adapter.diagnostics.cache_hits, 0)


# ---------------------------------------------------------------------------
# MR-12-05: other caches
# ---------------------------------------------------------------------------


def _scalar_functional(gain: _Gain) -> ReducedFunctional:
    """Return ``Q(u) = u`` on the state equation ``gain * u - m = 0``."""
    model = ResidualModel(
        state_size=1,
        parameter_size=1,
        residual=lambda u, m: [gain.value * u[0] - m[0]],
        state_solve=lambda u, m, rhs, transpose: [rhs[0] / gain.value],
        state_product=lambda u, m, v, transpose: [gain.value * v[0]],
        parameter_transpose_product=lambda u, m, p: [-p[0]],
    )
    objective = StateObjective(lambda u, m: u[0], lambda u, m: [1.0])
    return ReducedFunctional(model, objective)


class ReducedFunctionalCacheTests(unittest.TestCase):
    """``ReducedFunctional`` is keyed on the point and ``model_version``."""

    @staticmethod
    def _build() -> object:
        """Make ``(gain, functional)``."""
        gain = _Gain()
        return gain, _scalar_functional(gain)

    @staticmethod
    def _observe(pair: object) -> object:
        """Return the value and the gradient at ``m = 3``."""
        record = pair[1].gradient((3.0,))  # type: ignore[index]
        return (pair[1].value((3.0,)), record.gradient)  # type: ignore[index]

    def test_a_changed_model_is_served_stale_until_the_version_changes(self) -> None:
        """Documented: state behind the callbacks needs ``model_version``."""

        def silent(pair: object) -> None:
            """Change the equation without telling the functional."""
            pair[0].value = 2.0  # type: ignore[index]

        def bump(pair: object) -> None:
            """Change it and bump the version."""
            pair[0].value = 2.0  # type: ignore[index]
            pair[1].model_version += 1  # type: ignore[index]

        def invalidate(pair: object) -> None:
            """Change it and drop the cached state."""
            pair[0].value = 2.0  # type: ignore[index]
            pair[1].invalidate()  # type: ignore[index]

        stale = stale_cache_check(self._build, self._observe, silent, name="silent")
        self.assertTrue(stale.stale)
        # u = m / gain: 3 before, 1.5 after; the gradient dQ/dm = 1 / gain.
        self.assertEqual(stale.before, (3.0, (1.0,)))
        self.assertEqual(stale.expected, (1.5, (0.5,)))
        for mutate in (bump, invalidate):
            with self.subTest(mutate.__name__):
                report = assert_cache_invalidated(
                    self._build, self._observe, mutate, name=mutate.__name__
                )
                self.assertEqual(report.after, (1.5, (0.5,)))


class ProximalMisfitCacheTests(unittest.TestCase):
    """The one-entry cache of the data misfit of ``inverse.linear.proximal``."""

    @staticmethod
    def _build() -> _Misfit:
        """Make the misfit of the identity operator and data ``(1, 1)``."""
        return _Misfit(IdentityOperator(2), (1.0, 1.0), None)

    def test_changed_data_is_not_served_stale(self) -> None:
        """Rebinding ``data`` drops the cached residual at a warmed point.

        ``_Misfit.operator`` and ``_Misfit.data`` are public attributes; the
        cache of ``_evaluate`` is keyed on them as well as on the point.
        """
        assert_cache_invalidated(
            self._build,
            lambda m: m.residual((3.0, 4.0)),  # type: ignore[attr-defined]
            lambda m: setattr(m, "data", (0.0, 5.0)),
            name="data",
        )

    def test_changed_operator_is_not_served_stale(self) -> None:
        """Rebinding ``operator`` drops the cached residual too."""
        assert_cache_invalidated(
            self._build,
            lambda m: m.residual((3.0, 4.0)),  # type: ignore[attr-defined]
            lambda m: setattr(m, "operator", DiagonalOperator([2.0, 2.0])),
            name="operator",
        )

    def test_rebinding_gives_the_hand_computed_residual(self) -> None:
        """``A x - y`` by hand after each rebinding, at the warmed point."""
        misfit = self._build()
        self.assertEqual(misfit.residual((3.0, 4.0)), (2.0, 3.0))
        misfit.data = (0.0, 5.0)
        self.assertEqual(misfit.residual((3.0, 4.0)), (3.0, -1.0))
        misfit.operator = DiagonalOperator([2.0, 2.0])
        self.assertEqual(misfit.residual((3.0, 4.0)), (6.0, 3.0))

    def test_the_point_is_the_key(self) -> None:
        """A new point is recomputed: the residual is ``A x - y``."""
        misfit = self._build()
        self.assertEqual(misfit.residual((3.0, 4.0)), (2.0, 3.0))
        self.assertEqual(misfit.residual((3.0, 4.0)), (2.0, 3.0))
        self.assertEqual(misfit.residual((0.0, 0.0)), (-1.0, -1.0))


# ---------------------------------------------------------------------------
# MR-12-04: mutants
# ---------------------------------------------------------------------------

M5_ORIGIN = "wave M5, ADR-0459"

KILLERS = {
    "sparse_rmatvec_dispatch_swapped": (
        "test_linalg_sparse.Mi06FixtureTests."
        "test_mi_06_random_matrices_against_exact_dense"
    ),
    "sparse_scatter_loop_bound_off_by_one": (
        "test_linalg_sparse.Mi06FixtureTests."
        "test_mi_06_random_matrices_against_exact_dense"
    ),
    "gmres_rotation_sign": (
        "test_linalg_gmres.ExactAgreementTests."
        "test_convection_diffusion_small_against_fractions"
    ),
    "kkt_two_by_two_block_inertia": (
        "test_kkt_equality_qp.IndefiniteFactorizationTests."
        "test_two_by_two_pivot_is_indefinite"
    ),
    "equality_qp_residual_multiplier_sign": (
        "test_kkt_equality_qp.EqualityQPTests.test_mi18_wrong_sign_is_detected"
    ),
    "spd_inner_product_denominator": (
        "test_riemannian_spd_trust_region.MI45ScalarAndMatrixGeodesics."
        "test_scalar_distance_and_group_property"
    ),
    "spd_riemannian_gradient_one_sided": (
        "test_riemannian_spd_trust_region.KarcherMeans.test_commuting_diagonal_matrices"
    ),
    "spd_trust_region_actual_reduction_sign": (
        "test_riemannian_spd_trust_region.KarcherMeans.test_commuting_diagonal_matrices"
    ),
    "implicit_kkt_gradient_sign": (
        "test_solution_derivatives.BilevelTests.test_mi_31_value_and_gradient"
    ),
    "implicit_kkt_wrong_transpose": (
        "test_solution_derivatives.MI36NonsymmetricTests."
        "test_mi_36_adjoint_gradient_and_dot_test"
    ),
    "reduced_adjoint_rhs_sign": (
        "test_reduced_functional.ExactNewtonTests."
        "test_a_linear_fraction_model_gives_exact_state_value_and_gradient"
    ),
    "reduced_gradient_term_sign": (
        "test_reduced_functional.ExactNewtonTests."
        "test_a_linear_fraction_model_gives_exact_state_value_and_gradient"
    ),
    "ilu0_elimination_sign": (
        "test_incomplete_factorization.Ilu0Tests."
        "test_action_and_transposed_action_solve_exactly"
    ),
    "ic0_pivot_sign": (
        "test_incomplete_factorization.Ic0Tests."
        "test_indefinite_matrix_gets_a_heavy_reported_shift"
    ),
    "sparse_cholesky_schur_sign": (
        "test_sparse_factorization.ExactCholeskyTests.test_given_permutation"
    ),
    "sparse_cholesky_forward_update_sign": (
        "test_sparse_factorization.ExactCholeskyTests.test_given_permutation"
    ),
    "sparse_lu_transpose_upper_sign": (
        "test_sparse_lu.ConvectionDiffusionTests."
        "test_ten_thousand_unknowns_with_off_diagonal_pivots"
    ),
    "minres_qlp_lanczos_alpha_sign": (
        "test_minres_qlp.DiagonalFixtureTests.test_b_in_range"
    ),
    "sphere_retraction_unnormalised": (
        "test_riemannian.MI42SphereRayleighTests.test_gradient_and_retraction_taylor"
    ),
    "sgd_momentum_sign": (
        "test_sgd_saa.SgdRuleTests.test_heavy_ball_matches_the_two_term_recursion"
    ),
    "box_projection_swapped_bounds": (
        "test_lbfgs_box.BoxReviewRegressionTests.test_budget_in_the_large_box_case"
    ),
    "cvar_ru_excess_side": (
        "test_risk_cvar_dro.CVaRRepresentationTest."
        "test_mi49_fractional_tail_value_is_eight"
    ),
    "qp_active_set_blocking_rate_side": (
        "test_qp_active_set.BoxRowsTests.test_box_qp_against_enumeration"
    ),
    "interior_point_fraction_to_boundary": (
        "test_interior_point.FailureSemanticsTests."
        "test_converged_means_the_original_residual_not_the_barrier"
    ),
    "interior_point_sigma_inverted": (
        "test_interior_point.FailureSemanticsTests."
        "test_converged_means_the_original_residual_not_the_barrier"
    ),
    "sqp_merit_penalty_sign": (
        "test_sqp.ElasticAndShiftTests."
        "test_indefinite_hessian_of_the_lagrangian_with_a_constraint"
    ),
    "implicit_adjoint_term_sign": (
        "test_implicit_derivatives.FiveByFiveTests."
        "test_adjoint_equals_tangent_route_and_finite_differences"
    ),
    "welch_satterthwaite_dof_doubled": (
        "test_uq_gum.InputEvaluationTests.test_fx_03_ws_effective_degrees_of_freedom"
    ),
    "vjp_seed_sign": (
        "test_derivative_products.Af04ExactTests.test_af_04_vector_jacobian_product"
    ),
    "log_det_spd_omitted": (
        "test_engineering_acceptance_fixtures.Af01SpdFactorisationTest."
        "test_af_01_pure_python_cholesky_solve_logdet"
    ),
}

LINKS = {
    "implicit_adjoint_term_sign": "flip-implicit-adjoint",
    "vjp_seed_sign": "flip-vjp",
    "welch_satterthwaite_dof_doubled": "double-welch-satterthwaite-dof",
    "log_det_spd_omitted": "omit-logdet",
}

# Modules of waves 1 to 3 of the stability row that the new mutants reach
# (files below ``src/uncertis``).
M5_MODULES = {
    "numerics/linalg/sparse.py",
    "numerics/linalg/gmres.py",
    "numerics/linalg/kkt.py",
    "numerics/optimize/convex/equality_qp.py",
    "numerics/optimize/manifold/spd.py",
    "numerics/optimize/manifold/trust_region.py",
    "numerics/implicit/kkt.py",
    "inverse/adjoint/reduced.py",
    "numerics/linalg/incomplete_factorization.py",
    "numerics/linalg/sparse_factorization.py",
    "numerics/linalg/sparse_lu.py",
    "numerics/linalg/minres_qlp.py",
    "engineering/risk/measures/cvar_optimization.py",
    "numerics/optimize/manifold/embedded.py",
    "numerics/optimize/stochastic/sgd.py",
    "numerics/optimize/unconstrained/box_projected.py",
    "numerics/optimize/convex/inequality_qp.py",
    "numerics/optimize/constrained/interior_point.py",
    "numerics/optimize/constrained/sqp.py",
}


def _m5_mutants():  # type: ignore[no-untyped-def]
    """Return the mutants this package added to the default list."""
    return [m for m in mc.DEFAULT_MUTANTS if m.origin.startswith(M5_ORIGIN)]


class NewMutantListTests(unittest.TestCase):
    """Shape of the added mutants; anchors are checked by the older module."""

    def test_enough_mutants_over_the_listed_modules(self) -> None:
        """One mutant or more for each module of the table; names are unique."""
        added = _m5_mutants()
        names = [m.name for m in mc.DEFAULT_MUTANTS]
        self.assertEqual(len(names), len(set(names)))
        reached = {m.path.removeprefix("uncertis/") for m in added}
        self.assertTrue(M5_MODULES <= reached, sorted(M5_MODULES - reached))
        self.assertGreaterEqual(len(added), len(M5_MODULES))
        for m in added:
            self.assertTrue(m.meaning and m.tests, m.name)

    def test_every_new_mutant_has_a_named_killing_test_that_exists(self) -> None:
        """``KILLERS`` names one test method per mutant, and the test loads."""
        self.assertEqual(set(KILLERS), {m.name for m in _m5_mutants()})
        loader = unittest.TestLoader()
        for name, test_id in KILLERS.items():
            with self.subTest(name):
                mutant = next(m for m in mc.DEFAULT_MUTANTS if m.name == name)
                self.assertIn(
                    test_id.split(".")[0], {t.split(".")[0] for t in mutant.tests}
                )
                suite = loader.loadTestsFromName(test_id)
                self.assertEqual(suite.countTestCases(), 1)
                self.assertNotIn("_FailedTest", repr(suite))

    def test_each_anchor_occurs_exactly_as_often_as_declared(self) -> None:
        """``old`` occurs ``count`` times in the (LF-normalised) file, once usually."""
        for m in _m5_mutants():
            with self.subTest(m.name):
                text = (ROOT / "src" / m.path).read_bytes().decode("utf-8")
                self.assertEqual(text.replace(CRLF, LF).count(m.old), m.count)
                self.assertNotEqual(m.old, m.new)

    def test_a_quick_mutant_is_killed_and_the_trees_are_untouched(self) -> None:
        """Run a real mutant; the digest of ``src`` and ``tests`` is unchanged."""
        wanted = ("minres_qlp_lanczos_alpha_sign",)
        chosen = [m for m in mc.DEFAULT_MUTANTS if m.name in wanted]
        self.assertEqual(len(chosen), 1)
        before = mc.tree_digest(ROOT / "src", ROOT / "tests")
        with tempfile.TemporaryDirectory() as scratch:
            results = mc.check_mutants(chosen, ROOT, scratch=Path(scratch))
        self.assertEqual(before, mc.tree_digest(ROOT / "src", ROOT / "tests"))
        self.assertEqual([r.verdict for r in results], ["killed"], results)

    @unittest.skipUnless(SLOW, "slow tier: one subprocess per mutant")
    def test_every_new_mutant_is_killed_by_its_named_test(self) -> None:
        """Run each mutant against the one named test; none may survive."""
        with tempfile.TemporaryDirectory() as scratch:
            for name, test_id in KILLERS.items():
                with self.subTest(name):
                    mutant = next(m for m in mc.DEFAULT_MUTANTS if m.name == name)
                    named = dataclasses.replace(mutant, tests=(test_id,))
                    result = mc.run_mutant(named, ROOT, scratch=Path(scratch))
                    self.assertEqual(result.verdict, "killed", result)


class CatalogueTests(unittest.TestCase):
    """The link between the text mutants and ``tests/oracle_mutations.py``."""

    def test_both_lists_appear_in_one_table_with_their_counterparts(self) -> None:
        """Every in-memory defect is a row; a linked text mutant is named in it."""
        import oracle_mutations as om

        rows = mc.catalogue()
        memory = {r.name: r for r in rows if r.kind == "memory"}
        text = {r.name: r for r in rows if r.kind == "text"}
        self.assertEqual(set(memory), {m.key for m in om.MUTATIONS})
        self.assertEqual(len(text), len(mc.DEFAULT_MUTANTS))
        for mutant, key in LINKS.items():
            with self.subTest(mutant):
                self.assertEqual(text[mutant].counterparts, (key,))
                self.assertIn(mutant, memory[key].counterparts)
                self.assertEqual(
                    memory[key].tests,
                    next(m for m in om.MUTATIONS if m.key == key).suites,
                )
        linked = {n for r in memory.values() for n in r.counterparts}
        self.assertEqual(linked, set(LINKS))
        unlinked = {k for k, r in memory.items() if not r.counterparts}
        self.assertEqual(unlinked, set(memory) - set(LINKS.values()))

    def test_an_unknown_registry_key_is_refused(self) -> None:
        """A key that names no in-memory defect is an error, not a silent gap."""
        bad = dataclasses.replace(mc.DEFAULT_MUTANTS[0], registry_key="no-such-defect")
        with self.assertRaises(ValueError):
            mc.catalogue([bad])

    def test_command_line_prints_the_table(self) -> None:
        """``--catalogue`` lists both kinds and the links, and exits with 0."""
        import contextlib
        import io

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = mc.main(["--catalogue"])
        text = out.getvalue()
        self.assertEqual(code, 0)
        self.assertRegex(text, r"memory\s+flip-vjp\s")
        self.assertIn("vjp_seed_sign", text)
        self.assertIn("counterpart: flip-vjp", text)

    def test_the_text_mutant_of_a_linked_defect_catches_what_the_memory_one_does(
        self,
    ) -> None:
        """The linked pairs name the same test modules (a visible overlap)."""
        import oracle_mutations as om

        by_key = {m.key: m for m in om.MUTATIONS}
        for mutant in _m5_mutants():
            if not mutant.registry_key:
                continue
            with self.subTest(mutant.name):
                memory_modules = {
                    s.split(".")[0] for s in by_key[mutant.registry_key].suites
                }
                text_modules = {s.split(".")[0] for s in mutant.tests}
                self.assertTrue(memory_modules & text_modules)


# ---------------------------------------------------------------------------
# MR-12-07: the harness emits resource records
# ---------------------------------------------------------------------------


class HotPathRecordsTests(unittest.TestCase):
    """``tools/benchmark_hot_paths.py`` emits ``core.ResourceRecord`` values."""

    def setUp(self) -> None:
        """Replace the workloads by two tiny ones with a known call count."""
        self.calls: dict[str, int] = {"sum": 0, "squares": 0}

        def total() -> int:
            """Add the first thousand integers."""
            self.calls["sum"] += 1
            return sum(range(1000))

        def squares() -> list[int]:
            """Allocate a list, so that the traced peak is positive."""
            self.calls["squares"] += 1
            return [i * i for i in range(20000)]

        patcher = mock.patch.object(
            bench,
            "build_workloads",
            lambda only=None: {"sum_1000": total, "squares_20000": squares},
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_records_carry_the_fields_methods_and_call_counts(self) -> None:
        """One record per workload; ``warmup`` plus ``repeats`` calls each."""
        records = bench.resource_workloads(3)
        self.assertEqual(list(records), ["sum_1000", "squares_20000"])
        self.assertEqual(self.calls, {"sum": 1 + 3, "squares": 1 + 3})
        for name, record in records.items():
            with self.subTest(name):
                self.assertIsInstance(record, ResourceRecord)
                self.assertEqual(record.label, name)
                self.assertEqual((record.repeats, record.warmup), (3, 1))
                self.assertEqual(len(record.wall_seconds), 3)
                self.assertTrue(
                    all(math.isfinite(t) and t >= 0 for t in record.wall_seconds)
                )
                self.assertEqual(
                    record.wall_spread_seconds,
                    max(record.wall_seconds) - min(record.wall_seconds),
                )
                self.assertEqual(
                    record.wall_median_seconds, sorted(record.wall_seconds)[1]
                )
                self.assertIsNone(record.tracemalloc_peak_bytes)
                methods = dict(record.methods)
                self.assertEqual(set(methods), {"wall", "tracemalloc", "rss"})
                self.assertEqual(methods["tracemalloc"], "off")
                self.assertIn("perf_counter", methods["wall"])
                self.assertRegex(record.digest(), r"^sha256:[0-9a-f]{64}$")
                self.assertEqual(json.loads(record.to_json())["label"], name)

    def test_one_repeat_skips_the_warmup_as_the_timing_mode_does(self) -> None:
        """``repeats == 1`` runs the workload once, like ``time_workloads``."""
        records = bench.resource_workloads(1)
        self.assertEqual(self.calls, {"sum": 1, "squares": 1})
        self.assertEqual(records["sum_1000"].warmup, 0)

    def test_trace_memory_adds_one_run_and_a_positive_peak(self) -> None:
        """The allocating workload has a positive peak; one run more is made."""
        records = bench.resource_workloads(2, trace_memory=True)
        self.assertEqual(self.calls["squares"], 1 + 2 + 1)
        peak = records["squares_20000"].tracemalloc_peak_bytes
        self.assertIsNotNone(peak)
        self.assertGreater(peak, 20000 * 8)
        self.assertNotEqual(
            dict(records["squares_20000"].methods)["tracemalloc"], "off"
        )

    def test_command_line_writes_one_record_per_workload(self) -> None:
        """``--records FILE`` writes the records' plain data and no table."""
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "records.json"
            argv = ["benchmark_hot_paths", "--records", str(target), "--repeats", "2"]
            with mock.patch.object(sys, "argv", argv):
                bench.main()
            data = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual([d["label"] for d in data], ["sum_1000", "squares_20000"])
        for entry in data:
            self.assertEqual(entry["repeats"], 2)
            self.assertEqual(len(entry["wall_seconds"]), 2)
            self.assertEqual(entry["schema_version"], 1)
            self.assertEqual(entry["methods"]["tracemalloc"], "off")


class HotPathRealWorkloadTests(unittest.TestCase):
    """One real workload of the harness (not the stand-ins above)."""

    @unittest.skipUnless(SLOW, "slow tier: the real workloads take a while to build")
    def test_a_real_workload_gives_a_record(self) -> None:
        """``select_outputs_20000`` is timed once and described by a record."""
        records = bench.resource_workloads(1, only="select_outputs")
        record = records["select_outputs_20000"]
        self.assertEqual(record.label, "select_outputs_20000")
        self.assertEqual(len(record.wall_seconds), 1)
        self.assertGreater(record.wall_seconds[0], 0.0)


if __name__ == "__main__":
    unittest.main()
