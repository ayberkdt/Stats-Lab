"""Tests for the observation-model and covariance protocols and the feature matrix.

Expected numbers come from fixture FX-02-SHARED-REF of the measurement
roadmap (read from ``data/fixtures.json``) or are recomputed in the test from
the dense matrix with the formula stated in the registry
(EQ-MEAS-OBS-001 to EQ-MEAS-OBS-004), at relative 1e-12. Protocol
conformance is structural: ``isinstance`` against a ``runtime_checkable``
protocol checks that the member names exist.

References:
    [REF-JCGM-100-2008], [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path

from uncertis.core import (
    CapabilityDeclaring,
    CovarianceLike,
    CovarianceOperator,
    ObservationIdentifiers,
    ObservationLikelihood,
    ObservationModel,
    ObservationSimulator,
    RestrictableObservation,
    ScoredObservationModel,
    SolvableCovariance,
    SubsettableCovariance,
    covariance_capabilities,
    observation_capabilities,
)
from uncertis.inverse import GaussianLaw, PoissonLaw
from uncertis.measurement import GaussianQuantizedChain, Quantizer
from uncertis.numerics.linalg import (
    BlockDiagonalCovariance,
    CovarianceFactorView,
    DenseCovariance,
    DenseMatrixCovariance,
    DiagonalCovariance,
    LowRankPlusDiagonalCovariance,
    ScaledIdentityCovariance,
    as_covariance_like,
    log_det_spd,
    solve_spd,
)
from uncertis.uq import (
    MeasurementSource,
    SourceGraph,
    SourceGraphCovariance,
    SourceObservation,
    SourceScope,
    source_graph_covariance,
)

ROOT = Path(__file__).resolve().parents[1]
RELATIVE = 1e-12


def _load_tool() -> object:
    """Import ``tools/build_measurement_feature_matrix.py`` as a module."""
    path = ROOT / "tools" / "build_measurement_feature_matrix.py"
    spec = importlib.util.spec_from_file_location("build_measurement_matrix", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fixture_outputs(identifier: str) -> dict[str, object]:
    """Return the ``outputs`` object of one fixture of the roadmap."""
    path = ROOT / "docs" / "research" / "measurement-roadmap" / "data" / "fixtures.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for item in data["fixtures"]:
        if item["id"] == identifier:
            return dict(item["outputs"])
    raise KeyError(identifier)


def shared_reference_graph() -> SourceGraph:
    """Return two readings of one reference (FX-02-SHARED-REF: 4 and 1)."""
    return SourceGraph(
        [
            MeasurementSource("ref", 2.0, scope=SourceScope.REFERENCE, unit="K"),
            MeasurementSource("rep", 1.0, scope=SourceScope.OBSERVATION, unit="K"),
        ],
        [
            SourceObservation("y1", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
            SourceObservation("y2", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
        ],
    )


def larger_graph() -> SourceGraph:
    """Four readings: two shared references, one run effect, own noise."""
    return SourceGraph(
        [
            MeasurementSource("ref", 2.0, scope=SourceScope.REFERENCE, unit="K"),
            MeasurementSource("run", 0.7, scope=SourceScope.RUN, unit="K"),
            MeasurementSource("rep", 1.0, scope=SourceScope.OBSERVATION, unit="K"),
        ],
        [
            SourceObservation(
                "a",
                {"ref": 1.0, "run": 0.5, "rep": 1.0},
                {"reference": "R1", "run": "1"},
            ),
            SourceObservation(
                "b",
                {"ref": 1.0, "run": 1.0, "rep": 2.0},
                {"reference": "R1", "run": "1"},
            ),
            SourceObservation(
                "c", {"ref": -1.0, "rep": 1.0}, {"reference": "R2", "run": "2"}
            ),
            SourceObservation(
                "d",
                {"ref": 0.5, "run": 1.0, "rep": 1.0},
                {"reference": "R2", "run": "2"},
            ),
        ],
    )


def low_rank_example() -> LowRankPlusDiagonalCovariance:
    """Return a 4 x 4 covariance with a rank-2 shared part."""
    return LowRankPlusDiagonalCovariance(
        (0.5, 1.5, 2.0, 0.7),
        ((1.0, 0.0), (0.5, 1.0), (-1.0, 2.0), (0.3, -0.4)),
        (2.0, 0.5),
    )


class SeededCase(unittest.TestCase):
    """Relative comparison helper."""

    def assert_close(self, actual: float, expected: float) -> None:
        """Assert agreement at relative 1e-12 (absolute for tiny values)."""
        scale = max(abs(expected), 1.0)
        self.assertLessEqual(abs(actual - expected), RELATIVE * scale)

    def assert_matrix_close(
        self, actual: tuple[tuple[float, ...], ...], expected: object
    ) -> None:
        """Assert two matrices agree entry by entry."""
        rows = list(expected)  # type: ignore[call-overload]
        self.assertEqual(len(actual), len(rows))
        for row_a, row_e in zip(actual, rows, strict=True):
            self.assertEqual(len(row_a), len(row_e))
            for a, e in zip(row_a, row_e, strict=True):
                self.assert_close(a, e)


class CovarianceConformanceTests(unittest.TestCase):
    """Which existing and new classes satisfy which covariance protocol."""

    def test_existing_factors_are_operators_and_solvers_only(self) -> None:
        """Factors give dimension, apply, solve and log_det, not the dense form."""
        factors = (
            DiagonalCovariance([1.0, 2.0]),
            ScaledIdentityCovariance(3, 2.0),
            DenseCovariance([[2.0, 0.5], [0.5, 1.0]]),
            BlockDiagonalCovariance(
                [DiagonalCovariance([1.0]), DiagonalCovariance([4.0])]
            ),
        )
        for factor in factors:
            with self.subTest(type(factor).__name__):
                self.assertIsInstance(factor, CovarianceOperator)
                self.assertIsInstance(factor, SolvableCovariance)
                self.assertNotIsInstance(factor, CovarianceLike)
                self.assertNotIsInstance(factor, SubsettableCovariance)

    def test_adapters_and_new_classes_satisfy_every_covariance_protocol(self) -> None:
        """Views and the new classes are CovarianceLike, solvable and subsettable."""
        objects = (
            CovarianceFactorView(DiagonalCovariance([1.0, 2.0])),
            DenseMatrixCovariance([[2.0, 0.5], [0.5, 1.0]]),
            low_rank_example(),
            source_graph_covariance(shared_reference_graph()),
        )
        for obj in objects:
            with self.subTest(type(obj).__name__):
                flags = covariance_capabilities(obj)
                self.assertTrue(all(flags.values()), flags)
                for proto in (
                    CovarianceOperator,
                    CovarianceLike,
                    SolvableCovariance,
                    SubsettableCovariance,
                ):
                    self.assertIsInstance(obj, proto)

    def test_unrelated_objects_have_no_capability(self) -> None:
        """A number, a list and a source graph are not covariances."""
        for obj in (1.0, [[1.0]], shared_reference_graph()):
            flags = covariance_capabilities(obj)
            self.assertFalse(any(flags.values()), flags)

    def test_semidefinite_flag_is_reported_not_assumed(self) -> None:
        """A singular covariance declares that it is not positive definite."""
        singular = LowRankPlusDiagonalCovariance((0.0, 0.0), ((1.0,), (1.0,)), (4.0,))
        self.assertFalse(
            covariance_capabilities(singular)["declared_positive_definite"]
        )
        self.assertTrue(
            covariance_capabilities(low_rank_example())["declared_positive_definite"]
        )


class ObservationConformanceTests(unittest.TestCase):
    """Which existing observation classes satisfy which model protocol."""

    def test_inverse_laws_are_scored_restrictable_models(self) -> None:
        """Observation laws have every observation capability but declarations."""
        for law in (
            GaussianLaw(DiagonalCovariance([1.0, 2.0])),
            PoissonLaw(),
        ):
            with self.subTest(type(law).__name__):
                for proto in (
                    ObservationLikelihood,
                    ObservationSimulator,
                    ObservationModel,
                    ScoredObservationModel,
                    RestrictableObservation,
                ):
                    self.assertIsInstance(law, proto)
                self.assertNotIsInstance(law, CapabilityDeclaring)
                self.assertNotIsInstance(law, ObservationIdentifiers)

    def test_quantized_chain_is_an_unscored_declaring_model(self) -> None:
        """The chain has a likelihood and simulator and declares exactness."""
        chain = GaussianQuantizedChain.__new__(GaussianQuantizedChain)
        flags = observation_capabilities(chain)
        self.assertTrue(flags["model"])
        self.assertTrue(flags["declares"])
        self.assertFalse(flags["scored"])
        self.assertFalse(flags["restrict"])
        self.assertTrue(flags["declared_exact_likelihood"])
        self.assertFalse(flags["declared_invertible"])
        self.assertFalse(flags["declared_differentiable"])

    def test_quantizer_has_a_likelihood_but_no_simulator(self) -> None:
        """A bare quantizer evaluates a likelihood and is not a full model."""
        quantizer = Quantizer.__new__(Quantizer)
        flags = observation_capabilities(quantizer)
        self.assertTrue(flags["likelihood"])
        self.assertFalse(flags["simulate"])
        self.assertFalse(flags["model"])

    def test_source_graph_carries_identifiers_only(self) -> None:
        """A source graph names its observations and offers no likelihood."""
        flags = observation_capabilities(shared_reference_graph())
        self.assertTrue(flags["identifiers"])
        self.assertFalse(flags["likelihood"] or flags["simulate"] or flags["declares"])

    def test_plain_objects_have_no_capability(self) -> None:
        """Numbers and tuples satisfy nothing."""
        for obj in (1.0, (1.0, 2.0)):
            self.assertFalse(any(observation_capabilities(obj).values()))


class SharedReferenceCovarianceTests(SeededCase):
    """Source-graph covariance in low-rank-plus-diagonal form (FX-02-SHARED-REF)."""

    def test_fx_02_shared_ref_dense_form(self) -> None:
        """FX-02-SHARED-REF: ``D + F W F^T`` equals the stored covariance."""
        out = fixture_outputs("FX-02-SHARED-REF")
        cov = source_graph_covariance(shared_reference_graph())
        self.assert_matrix_close(cov.to_dense(), out["cov"])
        self.assertEqual(cov.diagonal(), (5.0, 5.0))
        self.assertEqual(cov.rank, 1)
        self.assertEqual(cov.observation_ids, ("y1", "y2"))

    def test_fx_02_shared_ref_combination_variances_by_apply(self) -> None:
        """FX-02-SHARED-REF: ``w^T Sigma w`` by ``apply`` for difference and mean."""
        out = fixture_outputs("FX-02-SHARED-REF")
        cov = source_graph_covariance(shared_reference_graph())

        def quadratic(w: tuple[float, ...]) -> float:
            """Return ``w^T (Sigma w)``."""
            return math.fsum(a * b for a, b in zip(w, cov.apply(w), strict=True))

        self.assert_close(quadratic((1.0, -1.0)), float(out["var_difference"]))  # type: ignore[arg-type]
        self.assert_close(quadratic((0.5, 0.5)), float(out["var_mean"]))  # type: ignore[arg-type]

    def test_fx_02_shared_ref_solve_and_logdet(self) -> None:
        """FX-02-SHARED-REF: inverse ``[[5, -4], [-4, 5]] / 9`` and ``log 9``."""
        cov = source_graph_covariance(shared_reference_graph())
        solution = cov.solve((1.0, 2.0))
        self.assert_close(solution[0], (5.0 * 1.0 - 4.0 * 2.0) / 9.0)
        self.assert_close(solution[1], (-4.0 * 1.0 + 5.0 * 2.0) / 9.0)
        self.assert_close(cov.log_det(), math.log(9.0))

    def test_adapter_matches_graph_covariance_on_a_larger_graph(self) -> None:
        """The adapter equals ``SourceGraph.covariance`` for mixed scopes."""
        graph = larger_graph()
        cov = source_graph_covariance(graph)
        self.assert_matrix_close(cov.to_dense(), graph.covariance())
        self.assertEqual(cov.dimension, 4)
        self.assertEqual(cov.rank, 4)  # references R1, R2 and runs 1, 2
        for i, row in enumerate(graph.covariance()):
            self.assert_close(cov.diagonal()[i], row[i])

    def test_fx_02_shared_ref_subset_agrees_with_explicit_dense_calculation(
        self,
    ) -> None:
        """FX-02-SHARED-REF: subset and reorder equal the dense submatrix."""
        graph = larger_graph()
        cov = source_graph_covariance(graph)
        dense = graph.covariance()
        for chosen in ((2, 0), (3,), (1, 3, 0)):
            sub = cov.subset(chosen)
            expected = tuple(tuple(dense[i][j] for j in chosen) for i in chosen)
            self.assert_matrix_close(sub.to_dense(), expected)
            self.assertEqual(sub.observation_ids, tuple("abcd"[i] for i in chosen))
        by_id = cov.subset_by_ids(["d", "a"])
        self.assertEqual(by_id.observation_ids, ("d", "a"))
        self.assert_matrix_close(
            by_id.to_dense(), ((dense[3][3], dense[3][0]), (dense[0][3], dense[0][0]))
        )
        with self.assertRaises(ValueError):
            cov.subset_by_ids(["a", "zz"])

    def test_fx_02_shared_ref_shared_source_stays_shared_after_subset(self) -> None:
        """FX-02-SHARED-REF: dropping ``y1`` keeps the variance 5 of ``y2``."""
        cov = source_graph_covariance(shared_reference_graph()).subset((1,))
        self.assertEqual(cov.to_dense(), ((5.0,),))
        self.assertEqual(cov.rank, 1)

    def test_independent_scope_has_no_low_rank_part(self) -> None:
        """If every source is per observation the covariance is diagonal."""
        independent = SourceGraph(
            [
                MeasurementSource("ref", 2.0, scope=SourceScope.OBSERVATION),
                MeasurementSource("rep", 1.0, scope=SourceScope.OBSERVATION),
            ],
            shared_reference_graph().observations,
        )
        cov = source_graph_covariance(independent)
        self.assertEqual(cov.rank, 0)
        self.assertEqual(cov.to_dense(), ((5.0, 0.0), (0.0, 5.0)))
        self.assertEqual(cov.solve((5.0, 10.0)), (1.0, 2.0))
        self.assert_close(cov.log_det(), 2.0 * math.log(5.0))

    def test_shared_only_graph_is_singular_and_refuses_to_solve(self) -> None:
        """A reference with no own noise gives a rank-one matrix, not an inverse."""
        graph = SourceGraph(
            [MeasurementSource("ref", 2.0, scope=SourceScope.REFERENCE)],
            [
                SourceObservation("y1", {"ref": 1.0}, {"reference": "R1"}),
                SourceObservation("y2", {"ref": 1.0}, {"reference": "R1"}),
            ],
        )
        cov = source_graph_covariance(graph)
        self.assertFalse(cov.is_positive_definite)
        self.assertEqual(cov.to_dense(), ((4.0, 4.0), (4.0, 4.0)))
        self.assertEqual(cov.apply((1.0, -1.0)), (0.0, 0.0))
        with self.assertRaises(ValueError):
            cov.solve((1.0, 0.0))
        with self.assertRaises(ValueError):
            cov.log_det()

    def test_identifier_validation(self) -> None:
        """Identifiers must be unique and match the dimension."""
        with self.assertRaises(ValueError):
            SourceGraphCovariance(("a", "a"), (1.0, 1.0), ((), ()))
        with self.assertRaises(ValueError):
            SourceGraphCovariance(("a",), (1.0, 1.0), ((), ()))


class LowRankPlusDiagonalTests(SeededCase):
    """Product, Woodbury solve and determinant lemma against the dense matrix."""

    def test_to_dense_is_diagonal_plus_low_rank(self) -> None:
        """EQ-MEAS-OBS-001: entries recomputed from the definition."""
        cov = low_rank_example()
        d = (0.5, 1.5, 2.0, 0.7)
        f = ((1.0, 0.0), (0.5, 1.0), (-1.0, 2.0), (0.3, -0.4))
        w = (2.0, 0.5)
        expected = tuple(
            tuple(
                (d[i] if i == j else 0.0)
                + sum(w[k] * f[i][k] * f[j][k] for k in range(2))
                for j in range(4)
            )
            for i in range(4)
        )
        self.assert_matrix_close(cov.to_dense(), expected)
        for i in range(4):
            self.assert_close(cov.diagonal()[i], expected[i][i])

    def test_apply_matches_dense_product(self) -> None:
        """EQ-MEAS-OBS-001: ``D v + F (W (F^T v))`` equals ``Sigma v``."""
        cov = low_rank_example()
        v = (1.0, -2.0, 0.5, 3.0)
        dense = cov.to_dense()
        expected = [sum(row[j] * v[j] for j in range(4)) for row in dense]
        for a, e in zip(cov.apply(v), expected, strict=True):
            self.assert_close(a, e)

    def test_woodbury_solve_matches_dense_solve(self) -> None:
        """EQ-MEAS-OBS-002: the ``r x r`` route equals the ``n x n`` Cholesky solve."""
        cov = low_rank_example()
        v = (1.0, -2.0, 0.5, 3.0)
        expected = solve_spd(cov.to_dense(), v)
        for a, e in zip(cov.solve(v), expected, strict=True):
            self.assert_close(a, e)
        residual = cov.apply(cov.solve(v))
        for a, e in zip(residual, v, strict=True):
            self.assertLessEqual(abs(a - e), 1e-12)

    def test_determinant_lemma_matches_dense_log_det(self) -> None:
        """EQ-MEAS-OBS-003: lemma equals ``2 sum log L_ii`` of the dense matrix."""
        cov = low_rank_example()
        self.assert_close(cov.log_det(), log_det_spd(cov.to_dense()))

    def test_zero_rank_is_a_diagonal(self) -> None:
        """With no columns the covariance is ``D`` and the solve is a division."""
        cov = LowRankPlusDiagonalCovariance((1.0, 4.0), ((), ()))
        self.assertEqual(cov.solve((2.0, 2.0)), (2.0, 0.5))
        self.assert_close(cov.log_det(), math.log(4.0))

    def test_zero_diagonal_entry_falls_back_to_dense_when_still_definite(self) -> None:
        """A zero ``d_i`` with enough columns is positive definite and solvable."""
        cov = LowRankPlusDiagonalCovariance((0.0, 1.0), ((1.0, 0.0), (0.0, 1.0)))
        self.assertTrue(cov.is_positive_definite)
        self.assertEqual(cov.to_dense(), ((1.0, 0.0), (0.0, 2.0)))
        for a, e in zip(cov.solve((1.0, 2.0)), (1.0, 1.0), strict=True):
            self.assert_close(a, e)
        self.assert_close(cov.log_det(), math.log(2.0))

    def test_subset_matches_principal_submatrix_in_order(self) -> None:
        """EQ-MEAS-OBS-004: any order of any subset is the dense submatrix."""
        cov = low_rank_example()
        dense = cov.to_dense()
        for chosen in ((3, 1), (0,), (2, 0, 1)):
            expected = tuple(tuple(dense[i][j] for j in chosen) for i in chosen)
            self.assert_matrix_close(cov.subset(chosen).to_dense(), expected)

    def test_invalid_inputs_are_rejected(self) -> None:
        """Shapes, signs and indices are validated; nothing is repaired."""
        with self.assertRaises(ValueError):
            LowRankPlusDiagonalCovariance((1.0, -1.0), ((1.0,), (1.0,)))
        with self.assertRaises(ValueError):
            LowRankPlusDiagonalCovariance((1.0,), ((1.0,),), (0.0,))
        with self.assertRaises(ValueError):
            LowRankPlusDiagonalCovariance((1.0, 1.0), ((1.0,),))
        with self.assertRaises(ValueError):
            LowRankPlusDiagonalCovariance((1.0, 1.0), ((1.0,), (1.0, 2.0)))
        with self.assertRaises(ValueError):
            LowRankPlusDiagonalCovariance((1.0,), ((math.nan,),))
        cov = low_rank_example()
        for bad in ((4,), (0, 0), (-1,)):
            with self.assertRaises(ValueError):
                cov.subset(bad)
        with self.assertRaises(ValueError):
            cov.apply((1.0, 2.0))


class DenseAndFactorViewTests(SeededCase):
    """Dense semidefinite matrices and views of the existing factors."""

    def test_dense_matrix_accepts_semidefinite_and_refuses_to_invert_it(self) -> None:
        """A rank-one matrix is a valid covariance; solve and log_det raise."""
        cov = DenseMatrixCovariance([[1.0, 1.0], [1.0, 1.0]])
        self.assertFalse(cov.is_positive_definite)
        self.assertEqual(cov.apply((1.0, 1.0)), (2.0, 2.0))
        with self.assertRaises(ValueError):
            cov.solve((1.0, 0.0))
        with self.assertRaises(ValueError):
            cov.log_det()

    def test_dense_matrix_rejects_asymmetric_and_indefinite(self) -> None:
        """Asymmetry and a negative eigenvalue are errors."""
        with self.assertRaises(ValueError):
            DenseMatrixCovariance([[1.0, 0.5], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            DenseMatrixCovariance([[1.0, 2.0], [2.0, 1.0]])

    def test_dense_matrix_solve_log_det_and_subset(self) -> None:
        """EQ-MEAS-OBS-004: a positive definite matrix solves and subsets."""
        matrix = ((4.0, 1.0, 0.5), (1.0, 3.0, 0.2), (0.5, 0.2, 2.0))
        cov = DenseMatrixCovariance(matrix)
        self.assertTrue(cov.is_positive_definite)
        self.assertEqual(cov.diagonal(), (4.0, 3.0, 2.0))
        for a, e in zip(
            cov.solve((1.0, 0.0, 2.0)), solve_spd(matrix, (1.0, 0.0, 2.0)), strict=True
        ):
            self.assert_close(a, e)
        self.assert_close(cov.log_det(), log_det_spd(matrix))
        self.assert_matrix_close(
            cov.subset((2, 0)).to_dense(), ((2.0, 0.5), (0.5, 4.0))
        )

    def test_factor_view_recovers_the_dense_matrix(self) -> None:
        """The view of each factor reproduces the matrix the factor was built from."""
        matrix = ((2.0, 0.5), (0.5, 1.0))
        views = {
            "dense": (CovarianceFactorView(DenseCovariance(matrix)), matrix),
            "diagonal": (
                CovarianceFactorView(DiagonalCovariance([1.0, 4.0])),
                ((1.0, 0.0), (0.0, 4.0)),
            ),
            "scaled": (
                CovarianceFactorView(ScaledIdentityCovariance(2, 3.0)),
                ((3.0, 0.0), (0.0, 3.0)),
            ),
            "block": (
                CovarianceFactorView(
                    BlockDiagonalCovariance(
                        [DenseCovariance(matrix), DiagonalCovariance([9.0])]
                    )
                ),
                ((2.0, 0.5, 0.0), (0.5, 1.0, 0.0), (0.0, 0.0, 9.0)),
            ),
        }
        for name, (view, expected) in views.items():
            with self.subTest(name):
                self.assert_matrix_close(view.to_dense(), expected)
                self.assertEqual(view.dimension, len(expected))
                self.assertTrue(view.is_positive_definite)
                for i, row in enumerate(expected):
                    self.assert_close(view.diagonal()[i], row[i])
                self.assert_close(view.log_det(), log_det_spd(expected))
                self.assert_matrix_close(
                    view.subset((len(expected) - 1,)).to_dense(),
                    ((expected[-1][-1],),),
                )

    def test_factor_view_rejects_non_factors(self) -> None:
        """Only linalg covariance factors are wrapped."""
        with self.assertRaises(TypeError):
            CovarianceFactorView([[1.0]])

    def test_as_covariance_like_dispatch(self) -> None:
        """Protocol objects pass through, factors are viewed, matrices are wrapped."""
        low = low_rank_example()
        self.assertIs(as_covariance_like(low), low)
        self.assertIsInstance(
            as_covariance_like(DiagonalCovariance([1.0])), CovarianceFactorView
        )
        self.assertIsInstance(
            as_covariance_like([[1.0, 0.0], [0.0, 1.0]]), DenseMatrixCovariance
        )
        for bad in (3.0, "text", None):
            with self.assertRaises(TypeError):
                as_covariance_like(bad)


class LayerTests(unittest.TestCase):
    """The protocol module stays at the lowest layer."""

    def test_protocol_module_imports_only_the_standard_library(self) -> None:
        """``core.observation_protocols`` imports no ``uncertis`` layer.

        The only exception is ``uncertis._scimeta``, the citation metadata
        decorators, which import only the standard library themselves.
        """
        path = ROOT / "src" / "uncertis" / "core" / "observation_protocols.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.append(("." * node.level) + (node.module or ""))
        self.assertEqual(
            sorted(set(modules)),
            ["__future__", "collections.abc", "typing", "uncertis._scimeta"],
        )
        scimeta = ast.parse(
            (ROOT / "src" / "uncertis" / "_scimeta.py").read_text(encoding="utf-8")
        )
        self.assertFalse(
            [
                node.module
                for node in ast.walk(scimeta)
                if isinstance(node, ast.ImportFrom)
                and (node.level or (node.module or "").startswith("uncertis"))
            ]
        )

    def test_protocols_are_exported_from_foundations(self) -> None:
        """Every protocol and helper is in ``uncertis.core.__all__``."""
        import uncertis.core as foundations
        import uncertis.core.observation_protocols as module

        for name in module.__all__:
            self.assertIn(name, foundations.__all__)
            self.assertIs(getattr(foundations, name), getattr(module, name))


class FeatureMatrixTests(unittest.TestCase):
    """The committed matrix equals a fresh rendering of the ledger."""

    def test_matrix_is_current(self) -> None:
        """Regenerate with ``python tools/build_measurement_feature_matrix.py``."""
        tool = _load_tool()
        fresh = tool.render()  # type: ignore[attr-defined]
        committed = (
            ROOT / "docs" / "research" / "measurement-feature-matrix.md"
        ).read_text(encoding="utf-8")
        self.assertEqual(
            committed.replace("\r\n", "\n"),
            fresh,
            "docs/research/measurement-feature-matrix.md is stale; run "
            "PYTHONPATH=src python tools/build_measurement_feature_matrix.py",
        )

    def test_every_ledger_row_has_a_section_and_cited_fixtures_exist(self) -> None:
        """Rows, headings and fixture identifiers agree with their sources."""
        tool = _load_tool()
        ledger = (
            ROOT / "docs" / "research" / "measurement-expansion-progress.md"
        ).read_text(encoding="utf-8")
        rows = tool.parse_ledger(ledger)  # type: ignore[attr-defined]
        self.assertEqual([r.key for r in rows[:2]], ["S0", "01"])
        self.assertEqual(rows[-1].key, "18")
        text = tool.render()  # type: ignore[attr-defined]
        fixtures = tool.load_fixtures()  # type: ignore[attr-defined]
        for row in rows:
            self.assertIn(f"### {row.title}\n", text)
            for fx in tool._FIXTURE.findall(row.evidence):  # noqa: SLF001
                self.assertIn(fx, fixtures)

    def test_parse_ledger_on_a_small_table(self) -> None:
        """Header, rule and an empty evidence cell are handled."""
        table = (
            "| Package | Priority | Decision record | Status | Evidence |\n"
            "|---|---|---|---|---|\n"
            "| Slice 0 (vertical) | P0 | ADR-0146 | done | tests/x.py |\n"
            "| 18 Research | P2 | ADR-0163 | not started | |\n"
        )
        tool = _load_tool()
        rows = tool.parse_ledger(table)  # type: ignore[attr-defined]
        self.assertEqual([r.key for r in rows], ["S0", "18"])
        self.assertEqual(rows[0].evidence, "tests/x.py")
        self.assertEqual(rows[1].evidence, "")

    def test_unresolvable_references_stop_the_build(self) -> None:
        """A name that does not import is an error, not a silent omission."""
        tool = _load_tool()
        modules, objects = tool.resolve_targets(  # type: ignore[attr-defined]
            "`measurement.signal.instruments` and `uq.SourceGraph` and `docs.guide`"
        )
        self.assertIn("measurement.signal.instruments", modules)
        self.assertIn(
            "GaussianQuantizedChain", modules["measurement.signal.instruments"]
        )
        self.assertEqual(objects, ("uq.SourceGraph",))
        with self.assertRaises(ValueError):
            tool.resolve_targets("`uq.no_such_name`")  # type: ignore[attr-defined]
        with self.assertRaises(ValueError):
            tool.resolve_targets("`measurement.no_such_module.thing`")  # type: ignore[attr-defined]

    def test_open_items_are_the_clause_before_not_started(self) -> None:
        """The last semicolon clause that ends with ``not started`` is reported."""
        tool = _load_tool()
        self.assertEqual(
            tool._open_items("done; a and b not started"),  # type: ignore[attr-defined]  # noqa: SLF001
            "a and b",
        )
        self.assertEqual(tool._open_items("all done"), "")  # type: ignore[attr-defined]  # noqa: SLF001


if __name__ == "__main__":
    unittest.main()
