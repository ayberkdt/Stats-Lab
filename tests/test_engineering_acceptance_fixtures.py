"""Consumer of the independent acceptance fixtures AF-01 .. AF-15.

The expected values come from ``tests/engineering_oracles.py``, which computes
them from the definitions (exact fractions, closed forms, enumeration) and
imports nothing from ``uncertis``. This module compares the EXISTING public
APIs with that data and adds negative controls (a wrong model that must not
reproduce the target) and refusal checks. It never derives an expected value
from the code under test.

Covered here: AF-01, AF-02, AF-03, AF-05, AF-06, AF-09, AF-10, AF-11, AF-14
and AF-15. AF-04, AF-07, AF-08, AF-12 and AF-13 are not covered here (they need
APIs that other work packages add).

Tolerances. Where the arithmetic of the target is exact and the routine is a
finite sequence of floating-point operations, the comparison is relative with
``rtol = 1e-12`` of the target (scaled by a stated problem scale when the
target is zero). Monte Carlo comparisons use a fixed seed and a window of four
Monte Carlo standard errors.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import math
import random
import re
import subprocess
import sys
import unittest
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from unittest import mock

import engineering_oracles as oracle

from uncertis import inverse, measurement, uq
from uncertis.engineering import aerospace
from uncertis.measurement import design
from uncertis.numerics import linalg
from uncertis.numerics.linalg import covariance_like
from uncertis.stats import descriptive as pstat
from uncertis.stats.multivariate import MultivariateNormal

TESTS_DIR = Path(__file__).resolve().parent
REPOSITORY = TESTS_DIR.parent
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None
RTOL = 1e-12


def as_float(value: object) -> float:
    """Return a ``Fraction`` or number as a float."""
    return float(value)  # type: ignore[arg-type]


class ScaledCase(unittest.TestCase):
    """Base class with scaled comparisons used by every fixture class."""

    def close(
        self,
        actual: float,
        expected: object,
        *,
        rtol: float = RTOL,
        scale: float = 0.0,
        msg: str = "",
    ) -> None:
        """Assert ``|actual - expected| <= rtol * max(|expected|, scale)``."""
        target = as_float(expected)
        bound = rtol * max(abs(target), scale)
        self.assertLessEqual(
            abs(actual - target),
            bound,
            f"{msg} actual={actual!r} expected={target!r} bound={bound!r}",
        )

    def close_vector(
        self,
        actual: Sequence[float],
        expected: Sequence[object],
        *,
        rtol: float = RTOL,
        scale: float = 0.0,
        msg: str = "",
    ) -> None:
        """Assert a vector matches entry by entry."""
        self.assertEqual(len(actual), len(expected), msg)
        for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
            self.close(a, e, rtol=rtol, scale=scale, msg=f"{msg}[{index}]")

    def close_matrix(
        self,
        actual: Sequence[Sequence[float]],
        expected: Sequence[Sequence[object]],
        *,
        rtol: float = RTOL,
        scale: float = 0.0,
        msg: str = "",
    ) -> None:
        """Assert a matrix matches entry by entry."""
        self.assertEqual(len(actual), len(expected), msg)
        for index, (ra, re_) in enumerate(zip(actual, expected, strict=True)):
            self.close_vector(ra, re_, rtol=rtol, scale=scale, msg=f"{msg}[{index}]")


def to_fraction_matrix(rows: Sequence[Sequence[float]]) -> oracle.Mat:
    """Return the exact value of a float matrix as Fractions."""
    return tuple(tuple(Fraction(v) for v in row) for row in rows)


def matrix_product_error(
    lower: Sequence[Sequence[float]], target: Sequence[Sequence[object]]
) -> float:
    """Return the largest ``|(L L')_ij - A_ij|`` computed in exact arithmetic."""
    low = to_fraction_matrix(lower)
    product = oracle.mat_mul(low, oracle.transpose(low))
    return max(
        abs(float(product[i][j] - Fraction(target[i][j])))  # type: ignore[arg-type]
        for i in range(len(low))
        for j in range(len(low))
    )


# ---------------------------------------------------------------------------
# AF-01
# ---------------------------------------------------------------------------


class Af01SpdFactorisationTest(ScaledCase):
    """AF-01: a 2 by 2 SPD factorisation, solve, log-determinant and refusals."""

    def setUp(self) -> None:
        """Load the fixture."""
        self.fx = oracle.fixture("AF-01")
        self.a = tuple(tuple(as_float(v) for v in row) for row in self.fx["matrix"])  # type: ignore[attr-defined]
        self.b = tuple(as_float(v) for v in self.fx["rhs"])  # type: ignore[attr-defined]

    def test_af_01_pure_python_cholesky_solve_logdet(self) -> None:
        """The dependency-free routines reproduce factor, solution and logdet."""
        lower = linalg.cholesky(self.a)
        self.close_matrix(lower, self.fx["cholesky_lower"], scale=1.0)
        self.close_vector(linalg.solve_spd(self.a, self.b), self.fx["solution"])
        self.close(linalg.log_det_spd(self.a), self.fx["logdet"])
        # Exact reconstruction: L L' equals A to rounding of the entries of L.
        self.assertLess(matrix_product_error(lower, self.fx["matrix"]), 1e-15)  # type: ignore[arg-type]

    def _check_backend(self, name: str) -> None:
        """Check factor, solves and inverse of the backend called ``name``."""
        with linalg.use_backend(name) as backend:
            self.assertEqual(backend.name, name)
            factor = backend.factorize(self.a)
            self.assertEqual(factor.jitter, 0.0)
            self.close_matrix(factor.lower, self.fx["cholesky_lower"], scale=1.0)
            self.close_vector(factor.solve(self.b), self.fx["solution"])
            self.close(factor.log_det(), self.fx["logdet"])
            self.close_matrix(factor.inverse(), self.fx["inverse"])
            # Many right-hand sides by looping the retained factor: the
            # solutions of the unit vectors are the columns of the inverse.
            columns = [
                factor.solve(tuple(float(i == j) for i in range(2))) for j in range(2)
            ]
            inverse_exact = self.fx["inverse"]
            for j in range(2):
                self.close_vector(columns[j], [inverse_exact[i][j] for i in range(2)])  # type: ignore[index]
            # Normalised residual of A x = b, evaluated in exact arithmetic.
            x = to_fraction_matrix([factor.solve(self.b)])[0]
            a_exact = to_fraction_matrix(self.a)
            residual = [
                abs(float(r - Fraction(bi)))
                for r, bi in zip(oracle.mat_vec(a_exact, x), self.b, strict=True)
            ]
            self.assertLess(max(residual), 1e-15)

    def test_af_01_python_backend_factorization(self) -> None:
        """The reference backend reproduces the fixture and keeps jitter zero."""
        self._check_backend("python")

    @unittest.skipUnless(HAS_NUMPY, "NumPy is not installed")
    def test_af_01_numpy_backend_factorization(self) -> None:
        """The NumPy backend reproduces the same fixture to 1e-12."""
        self._check_backend("numpy")

    def test_af_01_explicit_jitter_is_the_only_shift(self) -> None:
        """A shift is applied only when requested, and never enlarged."""
        names = ["python"] + (["numpy"] if HAS_NUMPY else [])
        for name in names:
            with self.subTest(backend=name), linalg.use_backend(name) as backend:
                plain = backend.factorize(self.a)
                self.assertEqual(plain.jitter, 0.0)
                self.assertLess(
                    matrix_product_error(plain.lower, self.fx["matrix"]), 1e-15
                )  # type: ignore[arg-type]
                shifted = backend.factorize(self.a, jitter=0.5)
                self.assertEqual(shifted.jitter, 0.5)
                target = [[4.5, 1.0], [1.0, 3.5]]
                self.assertLess(matrix_product_error(shifted.lower, target), 1e-15)
                with self.assertRaises(ValueError):
                    backend.factorize(self.a, jitter=-1.0)

    def test_af_01_indefinite_and_singular_matrices_are_refused(self) -> None:
        """Indefinite and PSD-singular input raises ValueError everywhere."""
        names = ["python"] + (["numpy"] if HAS_NUMPY else [])
        for key in ("indefinite", "singular"):
            bad = tuple(tuple(as_float(v) for v in row) for row in self.fx[key])  # type: ignore[attr-defined]
            rhs = (1.0, 1.0)
            for call in (
                linalg.cholesky,
                lambda m, rhs=rhs: linalg.solve_spd(m, rhs),
                linalg.log_det_spd,
                linalg.DenseCovariance,
            ):
                with self.subTest(case=key, call=getattr(call, "__name__", "lambda")):
                    with self.assertRaises(ValueError):
                        call(bad)
            for name in names:
                with (
                    self.subTest(case=key, backend=name),
                    linalg.use_backend(name) as backend,
                ):
                    with self.assertRaises(ValueError):
                        backend.factorize(bad)
                    with self.assertRaises(ValueError):
                        backend.cholesky(bad)
                    with self.assertRaises(ValueError):
                        backend.log_det_spd(bad)

    def test_af_01_asymmetric_matrix_is_refused_by_dense_covariance(self) -> None:
        """DenseCovariance and ``symmetrize`` refuse A12 = 1, A21 = 2."""
        bad = tuple(tuple(as_float(v) for v in row) for row in self.fx["asymmetric"])  # type: ignore[attr-defined]
        with self.assertRaises(ValueError):
            linalg.DenseCovariance(bad)
        with self.assertRaises(ValueError):
            linalg.symmetrize(bad)

    def test_af_01_cholesky_reads_only_the_lower_triangle(self) -> None:
        """Document current behaviour: asymmetric input is not refused here.

        ``linalg.cholesky`` (and the backend ``cholesky``/``factorize``) read the
        lower triangle only, so the matrix with A12 = 1, A21 = 2 is factored as
        ``[[4, 2], [2, 3]]``. The library documents this ("does not check
        symmetry"); it is recorded here so that a later change to refuse such
        input is a visible, deliberate change of this test and not a surprise.
        The fixture asks for a refusal, which only ``DenseCovariance`` gives.
        """
        reading = self.fx["lower_triangle_reading"]  # type: ignore[index]
        bad = tuple(tuple(as_float(v) for v in row) for row in self.fx["asymmetric"])  # type: ignore[attr-defined]
        self.close_matrix(linalg.cholesky(bad), reading["cholesky_lower"], scale=1.0)  # type: ignore[index]
        names = ["python"] + (["numpy"] if HAS_NUMPY else [])
        for name in names:
            with self.subTest(backend=name), linalg.use_backend(name) as backend:
                self.close_matrix(
                    backend.cholesky(bad), reading["cholesky_lower"], scale=1.0
                )  # type: ignore[index]
                self.close_matrix(
                    backend.factorize(bad).lower, reading["cholesky_lower"], scale=1.0
                )  # type: ignore[index]
        # log_det_spd also accepts it and returns ln det [[4, 2], [2, 3]] = ln 8.
        self.close(linalg.log_det_spd(bad), reading["logdet"])  # type: ignore[index]
        # MultivariateNormal refuses the asymmetric covariance.
        with self.assertRaises(ValueError):
            MultivariateNormal((0.0, 0.0), bad)
        # The solution is that of the lower-triangle matrix, not of A.
        solved = linalg.solve_spd(bad, self.b)
        lower_matrix = ((4.0, 2.0), (2.0, 3.0))
        residual = linalg.matvec(lower_matrix, solved)
        self.close_vector(residual, self.b, scale=1.0)

    def test_af_01_dense_covariance_solves_and_applies(self) -> None:
        """DenseCovariance gives the solution, the logdet and the product."""
        covariance = linalg.DenseCovariance(self.a)
        solution = covariance.solve(self.b)
        self.close_vector(solution, self.fx["solution"])
        self.close(covariance.log_det(), self.fx["logdet"])
        self.close_vector(covariance.apply(solution), self.b)

    @unittest.skipUnless(HAS_SCIPY, "SciPy is not installed")
    def test_af_01_scipy_comparator(self) -> None:
        """Optional comparator: ``scipy.linalg.cho_factor`` agrees to 1e-12."""
        import numpy
        import scipy.linalg

        factor, lower_flag = scipy.linalg.cho_factor(numpy.array(self.a), lower=True)
        self.assertTrue(lower_flag)
        factor_lower = tuple(
            tuple(float(factor[i][j]) if j <= i else 0.0 for j in range(2))
            for i in range(2)
        )
        self.close_matrix(linalg.cholesky(self.a), factor_lower, scale=1.0)
        solved = scipy.linalg.cho_solve((factor, lower_flag), numpy.array(self.b))
        self.close_vector(linalg.solve_spd(self.a, self.b), [float(v) for v in solved])
        log_det = 2.0 * float(numpy.log(numpy.diag(factor)).sum())
        self.close(linalg.log_det_spd(self.a), log_det)


# ---------------------------------------------------------------------------
# AF-02
# ---------------------------------------------------------------------------


def four_reading_graph(*, campaign_offset: bool = True) -> uq.SourceGraph:
    """Return the AF-02 graph: a campaign offset and per-observation noise."""
    sources = [
        uq.MeasurementSource("noise", 1.0, scope=uq.SourceScope.OBSERVATION),
    ]
    sensitivities: dict[str, float] = {"noise": 1.0}
    if campaign_offset:
        sources.insert(
            0, uq.MeasurementSource("offset", 2.0, scope=uq.SourceScope.CAMPAIGN)
        )
        sensitivities["offset"] = 1.0
    observations = [
        uq.SourceObservation(f"o{i}", dict(sensitivities)) for i in range(4)
    ]
    return uq.SourceGraph(sources, observations)


def two_session_graph(*, campaign_offset: bool = False) -> uq.SourceGraph:
    """Return a graph with a session offset (and optionally a campaign one)."""
    sources = [
        uq.MeasurementSource("session_offset", 2.0, scope=uq.SourceScope.SESSION),
        uq.MeasurementSource("noise", 1.0, scope=uq.SourceScope.OBSERVATION),
    ]
    if campaign_offset:
        sources.append(
            uq.MeasurementSource("campaign_offset", 2.0, scope=uq.SourceScope.CAMPAIGN)
        )
    observations = []
    for i in range(4):
        sens = {"session_offset": 1.0, "noise": 1.0}
        if campaign_offset:
            sens["campaign_offset"] = 1.0
        observations.append(
            uq.SourceObservation(f"o{i}", sens, {"session": "A" if i < 2 else "B"})
        )
    return uq.SourceGraph(sources, observations)


class Af02SharedCalibrationCovarianceTest(ScaledCase):
    """AF-02: four readings that share one calibration offset."""

    def setUp(self) -> None:
        """Load the fixture and build the graph."""
        self.fx = oracle.fixture("AF-02")
        self.graph = four_reading_graph()
        self.ones = (1.0, 1.0, 1.0, 1.0)

    def test_af_02_graph_covariance_matches_the_fixture(self) -> None:
        """The dense graph covariance is I + 4 11' (exact in binary64)."""
        cov = self.graph.covariance()
        self.assertEqual(
            cov,
            tuple(tuple(as_float(v) for v in row) for row in self.fx["covariance"]),  # type: ignore[attr-defined]
        )

    def test_af_02_structured_woodbury_solve_and_logdet(self) -> None:
        """The structured covariance solves R x = 1 and gives ln 17."""
        structured = uq.source_graph_covariance(self.graph)
        self.assertEqual(structured.rank, 1)
        self.assertEqual(structured.dimension, 4)
        self.close_vector(structured.solve(self.ones), self.fx["solve_ones"])  # type: ignore[arg-type]
        self.close(structured.log_det(), self.fx["logdet"])
        self.close_matrix(structured.to_dense(), self.fx["covariance"])  # type: ignore[arg-type]
        # The inverse column by column: R^-1 = I - (4/17) 11'.
        for j in range(4):
            unit = tuple(float(i == j) for i in range(4))
            self.close_vector(
                structured.solve(unit),
                [self.fx["inverse"][i][j] for i in range(4)],  # type: ignore[index]
            )

    def test_af_02_woodbury_agrees_with_the_direct_dense_route(self) -> None:
        """Woodbury and a dense Cholesky agree on solve, logdet and apply."""
        structured = uq.source_graph_covariance(self.graph)
        direct = linalg.DenseCovariance(self.graph.covariance())
        probe = (1.0, -2.0, 0.5, 3.0)
        self.close_vector(structured.solve(probe), direct.solve(probe), scale=1.0)
        self.close(structured.log_det(), direct.log_det())
        self.close_vector(structured.apply(probe), direct.apply(probe), scale=1.0)

    def test_af_02_structured_route_never_forms_the_dense_matrix(self) -> None:
        """No dense path, checked on every dense entry point of the structured route.

        After the structured covariance is built, assembling the dense graph
        covariance, the design matrix or ``to_dense`` raises, and every matrix
        handed to the dense Cholesky and SPD-solve helpers used by
        ``uncertis.numerics.linalg.covariance_like`` is recorded: the largest must not
        exceed the rank of the shared part (here 1), far below the 4 readings.
        This guards the entry points named here; it is not a proof for code
        that builds a dense matrix by another route.
        """
        structured = uq.source_graph_covariance(self.graph)
        sizes: list[int] = []

        def refuse(*_args: object, **_kwargs: object) -> None:
            """Fail if a dense matrix is assembled."""
            raise AssertionError("a dense covariance was assembled")

        def recording(function: object) -> object:
            """Wrap a dense helper so that the order of its matrix is recorded."""

            def wrapper(
                matrix: Sequence[Sequence[float]], *args: object, **kw: object
            ) -> object:
                """Record ``len(matrix)`` and call the helper."""
                sizes.append(len(matrix))
                return function(matrix, *args, **kw)  # type: ignore[operator]

            return wrapper

        with (
            mock.patch.object(uq.SourceGraph, "covariance", refuse),
            mock.patch.object(uq.SourceGraph, "design_matrix", refuse),
            mock.patch.object(linalg.LowRankPlusDiagonalCovariance, "to_dense", refuse),
            mock.patch.object(
                covariance_like, "solve_spd", recording(covariance_like.solve_spd)
            ),
            mock.patch.object(
                covariance_like, "cholesky", recording(covariance_like.cholesky)
            ),
            mock.patch.object(
                covariance_like,
                "cholesky_semidefinite",
                recording(covariance_like.cholesky_semidefinite),
            ),
        ):
            self.close_vector(structured.solve(self.ones), self.fx["solve_ones"])  # type: ignore[arg-type]
            self.close(structured.log_det(), self.fx["logdet"])
            self.close_vector(structured.apply(self.ones), [17.0] * 4)
            part = structured.subset([3, 0])
            self.close(part.log_det(), oracle.log_fraction(Fraction(9)))
            self.close_vector(part.solve((1.0, 1.0)), [Fraction(1, 9)] * 2)
        self.assertTrue(sizes, "the guard recorded no dense helper call")
        self.assertLessEqual(max(sizes), structured.rank)

    def test_af_02_variance_of_the_mean(self) -> None:
        """Var(mean) is 17/4, and the diagonal-only model is wrong (5/4)."""
        weights = [0.25] * 4
        self.assertEqual(
            self.graph.combination_variance(weights),
            as_float(self.fx["variance_of_mean"]),
        )
        structured = uq.source_graph_covariance(self.graph)
        applied = structured.apply(tuple(weights))
        quad = sum(w * a for w, a in zip(weights, applied, strict=True))
        self.close(quad, self.fx["variance_of_mean"])
        # Negative control: dropping the off-diagonal terms gives 5/4, which
        # is not 17/4. The fixture value is distinct from the wrong one.
        dense = self.graph.covariance()
        wrong = sum(w * w * dense[i][i] for i, w in enumerate(weights))
        self.close(wrong, self.fx["diagonal_only_variance_of_mean"])
        self.assertEqual(abs(wrong - as_float(self.fx["variance_of_mean"])), 3.0)

    def test_af_02_subset_keeps_the_requested_order(self) -> None:
        """subset([3, 0]) and subset_by_ids give [[5, 4], [4, 5]] in order."""
        structured = uq.source_graph_covariance(self.graph)
        by_index = structured.subset(list(self.fx["subset_indices"]))  # type: ignore[call-overload]
        by_id = structured.subset_by_ids(["o3", "o0"])
        for part in (by_index, by_id):
            self.assertEqual(part.observation_ids, ("o3", "o0"))
            self.close_matrix(part.to_dense(), self.fx["subset_covariance"])  # type: ignore[arg-type]
        graph_part = self.graph.subset(["o3", "o0"])
        self.assertEqual(graph_part.observation_ids, ("o3", "o0"))
        self.close_matrix(graph_part.covariance(), self.fx["subset_covariance"])  # type: ignore[arg-type]

    def test_af_02_subset_order_is_visible_with_unequal_loadings(self) -> None:
        """With loadings (1, 2, 3, 4) rows [3, 0] give [[65, 16], [16, 5]]."""
        loaded = self.fx["loaded"]  # type: ignore[index]
        graph = uq.SourceGraph(
            [
                uq.MeasurementSource("offset", 2.0, scope=uq.SourceScope.CAMPAIGN),
                uq.MeasurementSource("noise", 1.0, scope=uq.SourceScope.OBSERVATION),
            ],
            [
                uq.SourceObservation(f"o{i}", {"offset": c, "noise": 1.0})
                for i, c in enumerate(as_float(v) for v in loaded["loadings"])  # type: ignore[index]
            ],
        )
        structured = uq.source_graph_covariance(graph)
        self.close_matrix(structured.to_dense(), loaded["covariance"])  # type: ignore[index]
        self.close_matrix(
            structured.subset([3, 0]).to_dense(), loaded["subset_covariance"]
        )  # type: ignore[index]
        self.close_matrix(
            structured.subset_by_ids(["o3", "o0"]).to_dense(),
            loaded["subset_covariance"],
        )  # type: ignore[index]
        self.close_matrix(
            graph.subset(["o3", "o0"]).covariance(), loaded["subset_covariance"]
        )  # type: ignore[index]
        # Reading the order the other way gives the swapped matrix: not equal.
        swapped = structured.subset([0, 3]).to_dense()
        self.assertNotEqual(swapped, structured.subset([3, 0]).to_dense())

    def test_af_02_two_sessions_are_block_diagonal(self) -> None:
        """A session offset without a campaign offset gives zero cross-blocks."""
        graph = two_session_graph()
        expected = self.fx["two_sessions_covariance"]
        self.assertEqual(
            graph.covariance(),
            tuple(tuple(as_float(v) for v in row) for row in expected),  # type: ignore[attr-defined]
        )
        structured = uq.source_graph_covariance(graph)
        self.assertEqual(structured.rank, 2)
        self.close_matrix(structured.to_dense(), expected)  # type: ignore[arg-type]
        self.close(structured.log_det(), self.fx["two_sessions_logdet"])
        # Negative control: adding a campaign offset couples the sessions.
        coupled = two_session_graph(campaign_offset=True).covariance()
        self.assertEqual(coupled[0][2], 4.0)
        self.assertEqual(coupled[1][3], 4.0)
        self.assertNotEqual(coupled, graph.covariance())

    def test_af_02_sampling_shares_the_latent_across_rows(self) -> None:
        """One offset draw per realization: every row moves together."""
        only_offset = uq.SourceGraph(
            [uq.MeasurementSource("offset", 2.0, scope=uq.SourceScope.CAMPAIGN)],
            [uq.SourceObservation(f"o{i}", {"offset": 1.0}) for i in range(4)],
        )
        for draw in only_offset.sample(50, 20261203):
            self.assertEqual(len(set(draw)), 1)
        # Full graph: the variance of the mean of the rows is 17/4 within
        # four Monte Carlo standard errors (the mean is zero by construction,
        # so the sample variance is the mean of squares, SE = sqrt(2/N) * v).
        n = 20000
        draws = self.graph.sample(n, 20261203)
        means = [math.fsum(d) / 4.0 for d in draws]
        estimate = math.fsum(m * m for m in means) / n
        target = as_float(self.fx["variance_of_mean"])
        mcse = math.sqrt(2.0 / n) * target
        self.assertLess(abs(estimate - target), 4.0 * mcse)
        # The diagonal-only value 5/4 is far outside that window.
        wrong = as_float(self.fx["diagonal_only_variance_of_mean"])
        self.assertGreater(abs(estimate - wrong), 50.0 * mcse)
        cross = math.fsum(d[0] * d[1] for d in draws) / n
        # Var(X0 X1) = 5 * 5 + 4 ** 2 = 41 for a zero-mean bivariate normal.
        self.assertLess(abs(cross - 4.0), 4.0 * math.sqrt(41.0 / n))


# ---------------------------------------------------------------------------
# AF-03 and AF-10
# ---------------------------------------------------------------------------


def nuisance_model() -> design.SharedNuisanceModel:
    """Return the AF-03 model with its calibration variance."""
    return design.SharedNuisanceModel(
        prior_variance=1.0,
        repeat_variance=1.0,
        offset_variance=0.25,
        calibration_variance=0.25,
    )


def allocation_graph(readings: int, calibrations: int) -> uq.SourceGraph:
    """Return a source graph for ``n`` science and ``k`` calibration readings.

    A science reading is ``theta + b + e`` and a calibration reading is
    ``b + d`` with ``b`` the campaign offset (u = 1/2), ``e`` of u = 1 and ``d``
    of u = 1/2; the graph carries the error covariance of the data vector.
    """
    sources = [
        uq.MeasurementSource("offset", 0.5, scope=uq.SourceScope.CAMPAIGN),
        uq.MeasurementSource("science_noise", 1.0, scope=uq.SourceScope.OBSERVATION),
        uq.MeasurementSource(
            "calibration_noise", 0.5, scope=uq.SourceScope.OBSERVATION
        ),
    ]
    observations = [
        uq.SourceObservation(f"s{i}", {"offset": 1.0, "science_noise": 1.0})
        for i in range(readings)
    ] + [
        uq.SourceObservation(f"c{j}", {"offset": 1.0, "calibration_noise": 1.0})
        for j in range(calibrations)
    ]
    return uq.SourceGraph(sources, observations)


def gain_from_error_covariance(readings: int, calibrations: int) -> float:
    """Return ``1/2 ln(1 + H' R^-1 H)`` with R taken from the source graph."""
    graph = allocation_graph(readings, calibrations)
    h = [1.0] * readings + [0.0] * calibrations
    solved = linalg.solve_spd(graph.covariance(), tuple(h))
    information = math.fsum(a * b for a, b in zip(h, solved, strict=True))
    return 0.5 * math.log1p(information)


class Af03RepeatedMeasurementFloorTest(ScaledCase):
    """AF-03: repeated readings that share an offset saturate; calibration helps."""

    def setUp(self) -> None:
        """Load the fixture and the model."""
        self.fx = oracle.fixture("AF-03")
        self.model = nuisance_model()

    def test_af_03_four_readings_without_calibration(self) -> None:
        """r_eff = 1/2, posterior variance 1/3, gain ln(3)/2."""
        expected = self.fx["n4_k0"]  # type: ignore[index]
        info = design.design_information(self.model, 4, 0)
        self.close(info.effective_variance, expected["effective_variance"])  # type: ignore[index]
        self.close(info.goal_variance, expected["posterior_variance"])  # type: ignore[index]
        self.close(info.information_gain, expected["gain"])  # type: ignore[index]
        self.close(
            design.design_effective_variance(self.model, 4, 0),
            expected["effective_variance"],
        )  # type: ignore[index]
        self.close(
            design.shared_offset_information_gain(1.0, 1.0, 0.25, 4), expected["gain"]
        )  # type: ignore[index]
        self.close(
            design.calibration_information_gain(1.0, 0.25, 1.0, 4, 0.25, 0),
            expected["gain"],  # type: ignore[index]
        )

    def test_af_03_the_floor_as_readings_grow(self) -> None:
        """The gain tends to ln(5)/2 and r_eff to 1/4, never beyond."""
        limit = self.fx["limit"]  # type: ignore[index]
        self.close(design.shared_offset_information_limit(1.0, 0.25), limit["gain"])  # type: ignore[index]
        info = design.design_information(self.model, 4, 0)
        self.close(info.information_limit, limit["gain"])  # type: ignore[index]
        many = 10**9
        value = design.shared_offset_information_gain(1.0, 1.0, 0.25, many)
        self.assertLess(value, as_float(limit["gain"]))  # type: ignore[index]
        # The gap is about 1.6 / n in the gain (derivative -1/(2 r(r+1)) at 1/4).
        self.close(value, limit["gain"], rtol=1e-8)  # type: ignore[index]
        large = design.design_information(self.model, many, 0)
        self.close(large.effective_variance, limit["effective_variance"], rtol=1e-8)  # type: ignore[index]

    def test_af_03_one_calibration_reading(self) -> None:
        """K = 1: nuisance variance 1/8, r_eff 3/8, variance 3/11, ln(11/3)/2."""
        expected = self.fx["n4_k1"]  # type: ignore[index]
        self.close(
            design.calibrated_offset_variance(self.model, 1),
            expected["offset_posterior_variance"],
        )  # type: ignore[index]
        info = design.design_information(self.model, 4, 1)
        self.close(info.effective_variance, expected["effective_variance"])  # type: ignore[index]
        self.close(info.goal_variance, expected["posterior_variance"])  # type: ignore[index]
        self.close(info.information_gain, expected["gain"])  # type: ignore[index]
        # The two-parameter posterior of (theta, b) is a second route.
        self.close(
            design.calibration_information_gain(1.0, 0.25, 1.0, 4, 0.25, 1),
            expected["gain"],  # type: ignore[index]
        )

    def test_af_03_calibration_alone_has_zero_information(self) -> None:
        """With no science reading theta and b are independent: gain is 0."""
        for k in range(0, 6):
            value = design.calibration_information_gain(1.0, 0.25, 1.0, 0, 0.25, k)
            self.assertLess(abs(value), 1e-14, f"k={k}")
        with self.assertRaises(ValueError):
            design.design_information(self.model, 0, 1)

    def test_af_03_calibration_is_not_submodular(self) -> None:
        """A calibration reading adds nothing alone but something after a reading."""
        counter = self.fx["submodularity_counterexample"]  # type: ignore[index]
        gain = design.calibration_information_gain
        on_empty = gain(1.0, 0.25, 1.0, 0, 0.25, 1) - gain(1.0, 0.25, 1.0, 0, 0.25, 0)
        after_reading = gain(1.0, 0.25, 1.0, 1, 0.25, 1) - gain(
            1.0, 0.25, 1.0, 1, 0.25, 0
        )
        self.assertLess(
            abs(
                on_empty
                - as_float(counter["marginal_gain_of_calibration_on_empty_set"])
            ),
            1e-14,
        )  # type: ignore[index]
        self.close(after_reading, counter["marginal_gain_after_science_reading"])  # type: ignore[index]
        # Diminishing returns would require on_empty >= after_reading.
        self.assertLess(on_empty, after_reading)
        # The exact ratios behind it: 17/9 > 9/5.
        self.assertGreater(
            counter["ratio_after_science_and_calibration"],
            counter["ratio_after_science_only"],
        )  # type: ignore[index]

    def test_af_03_design_and_likelihood_use_one_error_covariance(self) -> None:
        """The gain from the source-graph covariance equals the design gain."""
        for n, k in ((4, 0), (4, 1), (3, 1), (2, 2), (1, 3)):
            with self.subTest(n=n, k=k):
                from_graph = gain_from_error_covariance(n, k)
                self.close(from_graph, oracle.expected_information_gain(n, k))
                self.close(
                    from_graph,
                    design.calibration_information_gain(1.0, 0.25, 1.0, n, 0.25, k),
                )


class Af10CostAwareAllocationTest(ScaledCase):
    """AF-10: exhaustive allocation of a budget of 4 (readings and calibration)."""

    def setUp(self) -> None:
        """Load the fixture and run the search."""
        self.fx = oracle.fixture("AF-10")
        self.kwargs = {
            "prior_variance": 1.0,
            "offset_variance": 0.25,
            "noise_variance": 1.0,
            "calibration_variance": 0.25,
        }
        self.search = design.search_calibration_allocation(4.0, 1.0, 1.0, **self.kwargs)

    def test_af_10_full_enumeration_table(self) -> None:
        """Every feasible (n, k) has the producer's effective variance and gain."""
        model = nuisance_model()
        scored = {(s.readings, s.calibrations): s for s in self.search.scored}
        table = self.fx["table"]  # type: ignore[index]
        self.assertEqual(len(scored), len(table))  # type: ignore[arg-type]
        for row in table:  # type: ignore[attr-defined]
            key = (row["readings"], row["calibrations"])
            with self.subTest(allocation=key):
                self.assertIn(key, scored)
                self.close(scored[key].information_gain, row["gain"])
                self.assertEqual(scored[key].cost, float(row["cost"]))
                self.close(
                    design.design_effective_variance(model, *key),
                    row["effective_variance"],
                )

    def test_af_10_best_allocation_and_counts(self) -> None:
        """The optimum is (3, 1) with gain ln(35/11)/2; counts match."""
        best = self.search.best
        self.assertEqual((best.readings, best.calibrations), self.fx["best"])
        self.assertEqual(best.cost, 4.0)
        self.close(best.information_gain, self.fx["best_gain"])
        # Documented search space: n in 1..4 and k in 0..4 (caps budget / cost),
        # 20 pairs of which those above the budget are counted as rejected.
        self.assertEqual(
            self.fx["search_grid"], [(n, k) for n in range(1, 5) for k in range(5)]
        )  # type: ignore[arg-type]
        self.assertEqual(self.search.rejected, self.fx["rejected_count"])
        self.assertEqual(len(self.search.scored), self.fx["feasible_count"])
        self.assertEqual(
            [(s.readings, s.calibrations) for s in self.search.ties], [self.fx["best"]]
        )
        for key, exact in self.fx["full_budget_effective_variance"].items():  # type: ignore[attr-defined]
            self.close(design.design_effective_variance(nuisance_model(), *key), exact)

    def test_af_10_exact_utility_tie_at_different_cost(self) -> None:
        """(3, 0) and (2, 2) tie exactly (7/12) but cost 3 and 4."""
        first, second, shared = self.fx["exact_tie"]  # type: ignore[misc]
        scored = {(s.readings, s.calibrations): s for s in self.search.scored}
        self.assertEqual(scored[first].cost, 3.0)
        self.assertEqual(scored[second].cost, 4.0)
        self.close(scored[first].information_gain, scored[second].information_gain)
        self.close(design.design_effective_variance(nuisance_model(), *first), shared)
        self.close(design.design_effective_variance(nuisance_model(), *second), shared)

    def test_af_10_tie_tolerance_chooses_the_cheapest_tied_design(self) -> None:
        """With tolerance 0.1 four designs tie; the cheapest one is the pick."""
        expected = self.fx["ties_tolerance_0_1"]  # type: ignore[index]
        wide = design.search_calibration_allocation(
            4.0, 1.0, 1.0, tie_tolerance=0.1, **self.kwargs
        )
        self.assertEqual(
            {(s.readings, s.calibrations) for s in wide.ties},
            set(expected["tied"]),  # type: ignore[index]
        )
        self.assertEqual((wide.best.readings, wide.best.calibrations), expected["pick"])  # type: ignore[index]
        # The reported utility is that of the picked design, not the maximum.
        self.assertLess(wide.best.information_gain, self.search.best.information_gain)
        self.assertEqual(wide.best.cost, 3.0)

    def test_af_10_unequal_costs_change_the_discrete_cost_and_the_optimum(self) -> None:
        """Calibration at cost 2: the feasible set and the optimum follow."""
        search = design.search_calibration_allocation(4.0, 1.0, 2.0, **self.kwargs)
        feasible = [(n, k) for n in range(1, 5) for k in range(0, 3) if n + 2 * k <= 4]
        self.assertEqual(
            {(s.readings, s.calibrations) for s in search.scored}, set(feasible)
        )
        top = max(oracle.information_ratio(n, k) for n, k in feasible)
        best_keys = [key for key in feasible if oracle.information_ratio(*key) == top]
        cheapest = min(best_keys, key=lambda key: (key[0] + 2 * key[1], key[1]))
        self.assertEqual((search.best.readings, search.best.calibrations), cheapest)
        self.assertEqual(search.best.cost, float(cheapest[0] + 2 * cheapest[1]))
        self.close(search.best.information_gain, 0.5 * oracle.log_fraction(top))

    def test_af_10_infeasible_budgets_are_refused(self) -> None:
        """A budget that cannot buy one reading raises ValueError."""
        with self.assertRaises(ValueError):
            design.search_calibration_allocation(
                float(self.fx["infeasible_budget"]),
                1.0,
                1.0,
                **self.kwargs,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            design.search_calibration_allocation(1.0, 2.0, 1.0, **self.kwargs)
        with self.assertRaises(ValueError):
            design.search_calibration_allocation(0.0, 1.0, 1.0, **self.kwargs)

    def test_af_10_calibration_complementarity_breaks_the_greedy_guarantee(
        self,
    ) -> None:
        """A greedy rule on marginal gain never buys calibration first.

        The marginal gain of a calibration reading on the empty design is
        zero, so a greedy choice among {reading, calibration} picks the reading
        first; the optimum of the budget of 4 contains calibration, which the
        marginal rule can only reach after a reading. The set function is not
        submodular (AF-03), so no greedy guarantee is claimed.
        """
        gain = design.calibration_information_gain
        first_reading = gain(1.0, 0.25, 1.0, 1, 0.25, 0)
        first_calibration = gain(1.0, 0.25, 1.0, 0, 0.25, 1)
        self.assertGreater(first_reading, first_calibration)
        self.assertEqual(self.search.best.calibrations, 1)


# ---------------------------------------------------------------------------
# AF-05
# ---------------------------------------------------------------------------


def af05_likelihood() -> uq.SourceLikelihood:
    """Return the AF-05 likelihood: shared source u = 1 plus independent u = 1."""
    graph = uq.SourceGraph(
        [
            uq.MeasurementSource("shared", 1.0, scope=uq.SourceScope.CAMPAIGN),
            uq.MeasurementSource("independent", 1.0, scope=uq.SourceScope.OBSERVATION),
        ],
        [
            uq.SourceObservation(f"o{i}", {"shared": 1.0, "independent": 1.0})
            for i in range(2)
        ],
    )
    mean_model = uq.Transformation(
        "af05-forward",
        1,
        lambda theta: (theta[0], theta[0]),
        lambda theta: ((1.0, 0.0), (1.0, 0.0)),
        input_dim=2,
        output_dim=2,
    )
    return uq.SourceLikelihood(graph, mean_model)


class Af05LinearGaussianPosteriorTest(ScaledCase):
    """AF-05: exact linear Gaussian posterior with a shared source."""

    def setUp(self) -> None:
        """Load the fixture."""
        self.fx = oracle.fixture("AF-05")
        self.a = tuple(tuple(as_float(v) for v in row) for row in self.fx["design"])  # type: ignore[attr-defined]
        self.y = tuple(as_float(v) for v in self.fx["data"])  # type: ignore[attr-defined]
        self.r = tuple(
            tuple(as_float(v) for v in row) for row in self.fx["noise_covariance"]
        )  # type: ignore[attr-defined]

    def posterior(self, method: str) -> inverse.GaussianLinearPosterior:
        """Return the posterior of the fixture with a standard normal prior."""
        return inverse.linear_gaussian_posterior(
            self.a,
            self.y,
            noise=linalg.DenseCovariance(self.r),
            prior_covariance=linalg.DenseCovariance(((1.0, 0.0), (0.0, 1.0))),
            method=method,  # type: ignore[arg-type]
        )

    def test_af_05_posterior_mean_and_covariance(self) -> None:
        """Mean (3/5, 0), covariance diag(3/5, 1), by both solver spaces."""
        for method in ("data_space", "parameter_space"):
            with self.subTest(method=method):
                post = self.posterior(method)
                self.close_vector(post.mean, self.fx["posterior_mean"], scale=1.0)  # type: ignore[arg-type]
                columns = [
                    post.covariance_action(tuple(float(i == j) for i in range(2)))
                    for j in range(2)
                ]
                self.close_matrix(
                    tuple(tuple(columns[j][i] for j in range(2)) for i in range(2)),
                    self.fx["posterior_covariance"],  # type: ignore[arg-type]
                    scale=1.0,
                )

    def test_af_05_evidence_matches_the_marginal_gaussian(self) -> None:
        """The log evidence is the log-density of y under N(0, A A' + R)."""
        for method in ("data_space", "parameter_space"):
            with self.subTest(method=method):
                self.close(self.posterior(method).log_evidence, self.fx["log_evidence"])
        marginal = MultivariateNormal((0.0, 0.0), ((3.0, 2.0), (2.0, 3.0)))
        self.close(marginal.log_pdf(self.y), self.fx["log_evidence"])

    def test_af_05_goal_variances_and_information_gain(self) -> None:
        """Goal variances 0.6, 1, 1.6; theta2 is not shrunk and has zero gain."""
        post = self.posterior("data_space")
        goals = {"theta1": (1.0, 0.0), "theta2": (0.0, 1.0), "sum": (1.0, 1.0)}
        for name, c in goals.items():
            with self.subTest(goal=name):
                action = post.covariance_action(c)
                variance = sum(ci * ai for ci, ai in zip(c, action, strict=True))
                self.close(variance, self.fx["goal_variances"][name])  # type: ignore[index]
                prior = sum(ci * ci for ci in c)
                self.close(prior, self.fx["goal_prior_variances"][name])  # type: ignore[index]
                gain = 0.5 * math.log(prior / variance)
                self.close(
                    gain,
                    self.fx["goal_information_gain"][name],
                    scale=1.0,  # type: ignore[index]
                )
        # The data do not depend on theta2: its variance stays exactly 1.
        self.assertEqual(post.covariance_action((0.0, 1.0)), (0.0, 1.0))

    def test_af_05_dense_multivariate_normal_log_likelihood(self) -> None:
        """MultivariateNormal.log_pdf at theta = 0 and at a second point."""
        zero = MultivariateNormal((0.0, 0.0), self.r)
        self.close(zero.log_pdf(self.y), self.fx["log_likelihood_at_zero"])
        second = self.fx["second_point"]  # type: ignore[index]
        theta = tuple(as_float(v) for v in second["theta"])  # type: ignore[index]
        mean = linalg.matvec(self.a, theta)
        self.close(
            MultivariateNormal(mean, self.r).log_pdf(self.y), second["log_likelihood"]
        )  # type: ignore[index]

    def test_af_05_source_likelihood_matches_value_score_and_information(self) -> None:
        """SourceLikelihood on the source graph gives the same value and score."""
        like = af05_likelihood()
        self.close_matrix(like.noise_matrix(), self.fx["noise_covariance"])  # type: ignore[arg-type]
        zero = (0.0, 0.0)
        self.close(like.log_likelihood(zero, self.y), self.fx["log_likelihood_at_zero"])
        self.close_vector(
            like.gradient(zero, self.y), self.fx["score_at_zero"], scale=1.0
        )  # type: ignore[arg-type]
        self.close_matrix(
            like.information(zero), self.fx["fisher_information"], scale=1.0
        )  # type: ignore[arg-type]
        second = self.fx["second_point"]  # type: ignore[index]
        theta = tuple(as_float(v) for v in second["theta"])  # type: ignore[index]
        self.close(like.log_likelihood(theta, self.y), second["log_likelihood"])  # type: ignore[index]
        self.close_vector(like.gradient(theta, self.y), second["score"], scale=1.0)  # type: ignore[index]

    def test_af_05_score_is_the_gradient_of_the_log_likelihood(self) -> None:
        """A central difference of the log-likelihood reproduces the score."""
        like = af05_likelihood()
        theta = (0.5, -1.0)
        step = 1e-5
        for i in range(2):
            up = list(theta)
            down = list(theta)
            up[i] += step
            down[i] -= step
            numeric = (
                like.log_likelihood(up, self.y) - like.log_likelihood(down, self.y)
            ) / (2.0 * step)
            self.close(
                numeric, self.fx["second_point"]["score"][i], rtol=1e-8, scale=1.0
            )  # type: ignore[index]

    def test_af_05_posterior_from_the_source_graph_noise_matches(self) -> None:
        """The noise matrix of the graph, used as the posterior noise, agrees."""
        like = af05_likelihood()
        post = inverse.linear_gaussian_posterior(
            self.a,
            self.y,
            noise=linalg.DenseCovariance(like.noise_matrix()),
            prior_covariance=linalg.DenseCovariance(((1.0, 0.0), (0.0, 1.0))),
        )
        self.close_vector(post.mean, self.fx["posterior_mean"], scale=1.0)  # type: ignore[arg-type]

    def test_af_05_negative_control_independent_noise_is_wrong(self) -> None:
        """Ignoring the shared source gives mean 3/4 and variance 1/2, not 3/5."""
        diagonal = linalg.DenseCovariance(((2.0, 0.0), (0.0, 2.0)))
        post = inverse.linear_gaussian_posterior(
            self.a,
            self.y,
            noise=diagonal,
            prior_covariance=linalg.DenseCovariance(((1.0, 0.0), (0.0, 1.0))),
        )
        # Exact values of this wrong model: precision 1 + (1/2 + 1/2) = 2 and
        # right-hand side (1 + 2) / 2 = 3/2, so mean 3/4 and variance 1/2.
        self.close(post.mean[0], Fraction(3, 4))
        self.close(post.covariance_action((1.0, 0.0))[0], Fraction(1, 2))
        self.assertGreater(abs(post.mean[0] - 0.6), 0.1)


# ---------------------------------------------------------------------------
# AF-06
# ---------------------------------------------------------------------------


def fold_left(parts: Sequence[object]) -> object:
    """Merge accumulators from left to right."""
    result = parts[0]
    for part in parts[1:]:
        result = result.merge(part)  # type: ignore[attr-defined]
    return result


def fold_right(parts: Sequence[object]) -> object:
    """Merge accumulators from right to left."""
    result = parts[-1]
    for part in reversed(parts[:-1]):
        result = part.merge(result)  # type: ignore[attr-defined]
    return result


def fold_balanced(parts: Sequence[object]) -> object:
    """Merge accumulators as a balanced binary tree."""
    if len(parts) == 1:
        return parts[0]
    middle = len(parts) // 2
    return fold_balanced(parts[:middle]).merge(fold_balanced(parts[middle:]))  # type: ignore[attr-defined]


FOLDS = {"left": fold_left, "right": fold_right, "balanced": fold_balanced}


def blocks_of(values: Sequence[object], sizes: Sequence[int]) -> list[list[object]]:
    """Cut ``values`` into consecutive blocks of the given sizes."""
    out, start = [], 0
    for size in sizes:
        out.append(list(values[start : start + size]))
        start += size
    return out


def with_empty_blocks(
    parts: list[object], factory: object, pattern: str
) -> list[object]:
    """Insert empty accumulators according to ``pattern``."""
    empty = factory()  # type: ignore[operator]
    if pattern == "none":
        return parts
    if pattern == "leading":
        return [empty, *parts]
    if pattern == "trailing":
        return [*parts, empty]
    out: list[object] = [empty]
    for part in parts:
        out.extend([part, factory()])  # type: ignore[operator]
    return out


class Af06StreamingMomentsTest(ScaledCase):
    """AF-06: streaming moments of data centred at 10**12."""

    PATTERNS = ("none", "leading", "trailing", "between")

    def setUp(self) -> None:
        """Load the fixture."""
        self.fx = oracle.fixture("AF-06")
        self.x = tuple(self.fx["x"])  # type: ignore[arg-type]
        self.y = tuple(self.fx["y"])  # type: ignore[arg-type]
        # One unit in the last place of the mean 1e12 + 2.5. Inputs are
        # integers below 2**53, so every difference of data is exact; the
        # mean has spacing 2**-13 here and the target 1e12 + 2.5 is itself
        # representable, so one ulp of the mean is the honest absolute
        # allowance for the mean and no relative 1e-12 of 1e12 (which would be
        # 1.0, as large as the variance) is used anywhere.
        self.mean_tolerance = math.ulp(1.0e12 + 2.5)

    def check_moments(self, moments: pstat.RunningMoments, label: str) -> None:
        """Check count, mean, M2 and both variances against the fixture."""
        self.assertEqual(moments.count, 4, label)
        self.assertLessEqual(
            abs(moments.mean - as_float(self.fx["mean_x"])), self.mean_tolerance, label
        )
        self.close(moments.sum_of_squared_deviations, self.fx["m2_x"], msg=label)
        self.close(moments.variance(ddof=1), self.fx["variance_sample"], msg=label)
        self.close(moments.variance(), self.fx["variance_population"], msg=label)

    def test_af_06_every_contiguous_partition_and_merge_order(self) -> None:
        """All 8 splits, 3 merge orders and 4 empty-block patterns agree."""
        self.assertEqual(len(self.fx["splits"]), 8)  # type: ignore[arg-type]
        for sizes in self.fx["splits"]:  # type: ignore[attr-defined]
            for order, fold in FOLDS.items():
                for pattern in self.PATTERNS:
                    label = f"{sizes}/{order}/{pattern}"
                    parts = [pstat.RunningMoments(b) for b in blocks_of(self.x, sizes)]  # type: ignore[arg-type]
                    parts = with_empty_blocks(parts, pstat.RunningMoments, pattern)
                    self.check_moments(fold(parts), label)  # type: ignore[arg-type]

    def test_af_06_single_pass_and_extend_agree(self) -> None:
        """One pass over the data gives the fixture values."""
        self.check_moments(pstat.RunningMoments(self.x), "constructor")
        one = pstat.RunningMoments()
        one.extend(self.x)
        self.check_moments(one, "extend")

    def test_af_06_empty_accumulators_are_neutral(self) -> None:
        """Merging only-empty accumulators stays empty and keeps count zero."""
        merged = pstat.RunningMoments().merge(pstat.RunningMoments())
        self.assertEqual(merged.count, 0)
        with self.assertRaises(ValueError):
            _ = merged.mean
        full = pstat.RunningMoments(self.x)
        self.check_moments(full.merge(pstat.RunningMoments()), "full+empty")
        self.check_moments(pstat.RunningMoments().merge(full), "empty+full")

    def test_af_06_naive_sum_of_squares_is_wrong(self) -> None:
        """Negative control: E[x^2] - E[x]^2 in binary64 loses the variance."""
        n = len(self.x)
        naive = math.fsum(v * v for v in self.x) / n - (math.fsum(self.x) / n) ** 2
        target = as_float(self.fx["variance_population"])
        # The squares are near 1e24 where one unit in the last place is 2**27,
        # so the result carries no digit of the variance 5/4.
        self.assertGreater(abs(naive - target), 1.0)
        # The streaming result is accurate to 1e-12 relative on the same data.
        streaming = pstat.RunningMoments(self.x).variance()
        self.close(streaming, target)

    def test_af_06_running_covariance_all_partitions_and_orders(self) -> None:
        """cov(x, y) = 10/3 for every partition, merge order and empty block."""
        pairs = list(zip(self.x, self.y, strict=True))

        def make(block: Sequence[tuple[float, float]] = ()) -> pstat.RunningCovariance:
            """Return a 2-D accumulator filled with ``block``."""
            acc = pstat.RunningCovariance(2)
            acc.extend(block)
            return acc

        expected_matrix = [
            [self.fx["variance_sample"], self.fx["covariance_sample"]],
            [self.fx["covariance_sample"], self.fx["variance_y_sample"]],
        ]
        for sizes in self.fx["splits"]:  # type: ignore[attr-defined]
            for order, fold in FOLDS.items():
                for pattern in self.PATTERNS:
                    label = f"{sizes}/{order}/{pattern}"
                    parts = [make(b) for b in blocks_of(pairs, sizes)]  # type: ignore[arg-type]
                    parts = with_empty_blocks(parts, make, pattern)
                    merged = fold(parts)
                    self.assertEqual(merged.count, 4, label)  # type: ignore[attr-defined]
                    self.close(
                        merged.covariance(0, 1, ddof=1),
                        self.fx["covariance_sample"],
                        msg=label,
                    )  # type: ignore[attr-defined]
                    self.close(
                        merged.covariance(0, 1),
                        self.fx["covariance_population"],
                        msg=label,
                    )  # type: ignore[attr-defined]
                    self.close_matrix(
                        merged.covariance_matrix(ddof=1), expected_matrix, msg=label
                    )  # type: ignore[attr-defined]
                    mean = merged.mean  # type: ignore[attr-defined]
                    self.assertLessEqual(
                        abs(mean[0] - as_float(self.fx["mean_x"])),
                        self.mean_tolerance,
                        label,
                    )
                    self.close(mean[1], self.fx["mean_y"], msg=label)

    def test_af_06_integer_weights_equal_replication(self) -> None:
        """Frequency weights (1, 2, 3, 4) reproduce the replicated sample."""
        weights = self.fx["weights"]  # type: ignore[index]
        pairs = list(zip(self.x, (float(w) for w in weights), strict=True))  # type: ignore[arg-type]
        replicated = pstat.RunningMoments(self.fx["replicated_x"])  # type: ignore[arg-type]
        for sizes in self.fx["splits"]:  # type: ignore[attr-defined]
            for order, fold in FOLDS.items():
                for pattern in self.PATTERNS:
                    label = f"{sizes}/{order}/{pattern}"
                    parts = [
                        pstat.WeightedRunningMoments(b)  # type: ignore[arg-type]
                        for b in blocks_of(pairs, sizes)
                    ]
                    parts = with_empty_blocks(
                        parts, pstat.WeightedRunningMoments, pattern
                    )
                    merged = fold(parts)
                    self.assertLessEqual(
                        abs(merged.mean - as_float(self.fx["weighted_mean"])),  # type: ignore[attr-defined]
                        self.mean_tolerance,
                        label,
                    )
                    self.close(
                        merged.total_weight, self.fx["weighted_total"], msg=label
                    )  # type: ignore[attr-defined]
                    self.close(
                        merged.variance(),
                        self.fx["weighted_population_variance"],
                        msg=label,
                    )  # type: ignore[attr-defined]
                    self.close(
                        merged.variance(kind="frequency"),
                        self.fx["weighted_frequency_variance"],
                        msg=label,
                    )  # type: ignore[attr-defined]
                    self.close(
                        merged.effective_sample_size,
                        self.fx["weighted_effective_sample_size"],
                        msg=label,
                    )  # type: ignore[attr-defined]
        # Replication in the unweighted accumulator gives the same numbers.
        self.assertEqual(replicated.count, 10)
        self.close(replicated.variance(), self.fx["weighted_population_variance"])
        self.close(replicated.variance(ddof=1), self.fx["weighted_frequency_variance"])
        self.assertLessEqual(
            abs(replicated.mean - as_float(self.fx["weighted_mean"])),
            self.mean_tolerance,
        )

    def test_af_06_zero_weight_leaves_the_moments_unchanged(self) -> None:
        """A zero-weight observation counts but changes no moment."""
        weights = self.fx["weights"]  # type: ignore[index]
        pairs = list(zip(self.x, (float(w) for w in weights), strict=True))  # type: ignore[arg-type]
        plain = pstat.WeightedRunningMoments(pairs)  # type: ignore[arg-type]
        padded = pstat.WeightedRunningMoments([(5.0e12, 0.0), *pairs, (-3.0, 0.0)])  # type: ignore[list-item]
        self.assertEqual(padded.count, 6)
        self.assertEqual(padded.mean, plain.mean)
        self.assertEqual(padded.variance(), plain.variance())
        self.assertEqual(padded.total_weight, plain.total_weight)


# ---------------------------------------------------------------------------
# AF-09
# ---------------------------------------------------------------------------


def draw_quadratic_replicates(
    shift: float, replicates: int, size: int, seed: int
) -> tuple[list[float], list[float]]:
    """Return per-replicate means and variances of ``(X + shift)^2``."""
    means: list[float] = []
    variances: list[float] = []
    for r in range(replicates):
        rng = random.Random(seed + r)
        values = [(rng.gauss(0.0, 1.0) + shift) ** 2 for _ in range(size)]
        m = math.fsum(values) / size
        means.append(m)
        variances.append(math.fsum((v - m) ** 2 for v in values) / (size - 1))
    return means, variances


class Af09SecondOrderGaussianTest(ScaledCase):
    """AF-09: Gaussian quantities of interest, exact and first-order moments."""

    def setUp(self) -> None:
        """Load the fixture."""
        self.fx = oracle.fixture("AF-09")
        self.scalar = self.fx["scalar"]  # type: ignore[index]

    def test_af_09_exact_gaussian_quadratic_moments(self) -> None:
        """X^2 has mean 1 and variance 2; (X + 2)^2 has mean 5 and variance 18."""
        square = uq.gaussian_quadratic_moments([[1.0]], [0.0], 0.0, [0.0], [[1.0]])
        self.close(square.mean, self.scalar["x_squared"]["mean"])  # type: ignore[index]
        self.close(square.variance, self.scalar["x_squared"]["variance"])  # type: ignore[index]
        shifted = uq.gaussian_quadratic_moments([[1.0]], [4.0], 4.0, [0.0], [[1.0]])
        self.close(shifted.mean, self.scalar["x_plus_2_squared"]["mean"])  # type: ignore[index]
        self.close(shifted.variance, self.scalar["x_plus_2_squared"]["variance"])  # type: ignore[index]

    def test_af_09_first_order_propagation_at_the_stationary_point(self) -> None:
        """order=1 gives mean 0 and variance 0 for X^2 at 0: it misses the curvature."""
        result = uq.propagate_gum(lambda x: x[0] ** 2, [0.0], [[1.0]], order=1)
        entry = self.scalar["x_squared"]  # type: ignore[index]
        self.assertEqual(result.jacobian, ((0.0,),))
        self.close(result.estimate[0], entry["first_order_mean"], scale=1.0)  # type: ignore[index]
        self.close(result.covariance[0][0], entry["first_order_variance"], scale=1.0)  # type: ignore[index]
        # Bias against the exact moments: -1 in the mean, -2 in the variance.
        exact = uq.gaussian_quadratic_moments([[1.0]], [0.0], 0.0, [0.0], [[1.0]])
        self.close(exact.mean - result.estimate[0], 1.0)
        self.close(exact.variance - result.covariance[0][0], 2.0)

    def test_af_09_first_order_bias_of_the_shifted_quadratic(self) -> None:
        """For (X + 2)^2 first order gives 4 and 16 against the exact 5 and 18."""
        result = uq.propagate_gum(lambda x: (x[0] + 2.0) ** 2, [0.0], [[1.0]], order=1)
        entry = self.scalar["x_plus_2_squared"]  # type: ignore[index]
        self.close(result.estimate[0], entry["first_order_mean"])  # type: ignore[index]
        self.close(result.covariance[0][0], entry["first_order_variance"])  # type: ignore[index]
        self.close(entry["mean"] - Fraction(result.estimate[0]), 1.0)  # type: ignore[index]
        self.close(entry["variance"] - Fraction(result.covariance[0][0]), 2.0)  # type: ignore[index]

    def test_af_09_second_order_behaviour_is_exact_for_these_polynomials(self) -> None:
        """Observed behaviour of order=2: exact mean and variance for both cases.

        This documents what the routine does on a quadratic model (the third
        derivatives it estimates by differences of the Hessian are zero); it is
        no statement about order=2 for a general nonlinear model.
        """
        for name, model in (
            ("x_squared", lambda x: x[0] ** 2),
            ("x_plus_2_squared", lambda x: (x[0] + 2.0) ** 2),
        ):
            with self.subTest(case=name):
                result = uq.propagate_gum(model, [0.0], [[1.0]], order=2)
                self.close(result.estimate[0], self.scalar[name]["mean"])  # type: ignore[index]
                self.close(
                    result.covariance[0][0], self.scalar[name]["second_order_variance"]
                )  # type: ignore[index]
                self.close(result.covariance[0][0], self.scalar[name]["variance"])  # type: ignore[index]

    def test_af_09_independent_replicates_show_the_first_order_bias(self) -> None:
        """Producer self-check: 40 replicates of 5000 draws, exact moments inside.

        The draws use only the standard library and exercise no uncertis API;
        this cross-checks the exact moments of the fixture and shows the size
        of the first-order bias. The library calls are in the tests above.
        """
        for name, shift in (("x_squared", 0.0), ("x_plus_2_squared", 2.0)):
            with self.subTest(case=name):
                means, variances = draw_quadratic_replicates(shift, 40, 5000, 20261204)
                r = len(means)
                grand_mean = math.fsum(means) / r
                grand_var = math.fsum(variances) / r
                se_mean = math.sqrt(
                    math.fsum((m - grand_mean) ** 2 for m in means) / (r - 1) / r
                )
                se_var = math.sqrt(
                    math.fsum((v - grand_var) ** 2 for v in variances) / (r - 1) / r
                )
                exact = self.scalar[name]  # type: ignore[index]
                self.assertLess(
                    abs(grand_mean - as_float(exact["mean"])), 4.0 * se_mean
                )  # type: ignore[index]
                self.assertLess(
                    abs(grand_var - as_float(exact["variance"])), 4.0 * se_var
                )  # type: ignore[index]
                # The first-order mean is the mean of the model at the mean of X
                # and sits many standard errors away from the simulated mean.
                self.assertGreater(
                    abs(grand_mean - as_float(exact["first_order_mean"])),
                    20.0 * se_mean,
                )  # type: ignore[index]

    def test_af_09_vector_quadratic_by_wick_pairings(self) -> None:
        """X'x for x ~ N(0, S) and a shifted mean: 5, 30 and 6, 38."""
        sigma = tuple(
            tuple(as_float(v) for v in row) for row in self.fx["vector_covariance"]
        )  # type: ignore[attr-defined]
        identity = ((1.0, 0.0), (0.0, 1.0))
        zero = uq.gaussian_quadratic_moments(
            identity, [0.0, 0.0], 0.0, [0.0, 0.0], sigma
        )
        self.close(zero.mean, self.fx["vector_zero_mean"]["mean"])  # type: ignore[index]
        self.close(zero.variance, self.fx["vector_zero_mean"]["variance"])  # type: ignore[index]
        mu = [as_float(v) for v in self.fx["vector_shifted_mean"]]  # type: ignore[attr-defined]
        shifted = uq.gaussian_quadratic_moments(identity, [0.0, 0.0], 0.0, mu, sigma)
        self.close(shifted.mean, self.fx["vector_shifted"]["mean"])  # type: ignore[index]
        self.close(shifted.variance, self.fx["vector_shifted"]["variance"])  # type: ignore[index]
        # First-order propagation at the origin sees a zero gradient.
        first = uq.propagate_gum(
            lambda x: x[0] ** 2 + x[1] ** 2, [0.0, 0.0], sigma, order=1
        )
        self.assertEqual(first.covariance, ((0.0,),))


# ---------------------------------------------------------------------------
# AF-11
# ---------------------------------------------------------------------------


def isotropic_geometry(
    sigma: float, radius: float, miss: tuple[float, float] = (0.0, 0.0)
) -> aerospace.EncounterGeometry:
    """Return a planar geometry with covariance ``sigma^2 I``."""
    return aerospace.plane_encounter(
        miss, ((sigma * sigma, 0.0), (0.0, sigma * sigma)), radius
    )


def rotate(angle: float, vector: tuple[float, float]) -> tuple[float, float]:
    """Return the vector rotated by ``angle``."""
    c, s = math.cos(angle), math.sin(angle)
    return (c * vector[0] - s * vector[1], s * vector[0] + c * vector[1])


def rotate_covariance(
    angle: float, cov: tuple[tuple[float, float], tuple[float, float]]
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return ``R C R'`` for a plane rotation ``R``."""
    c, s = math.cos(angle), math.sin(angle)
    rot = ((c, -s), (s, c))
    first = linalg.matmul(rot, cov)
    out = linalg.matmul(first, linalg.transpose(rot))
    return ((out[0][0], out[0][1]), (out[1][0], out[1][1]))


class Af11CentredIsotropicCollisionTest(ScaledCase):
    """AF-11: the probability that a centred isotropic Gaussian lies in a disc."""

    def setUp(self) -> None:
        """Load the fixture."""
        self.fx = oracle.fixture("AF-11")
        self.sigma = as_float(self.fx["sigma"])
        self.radius = as_float(self.fx["hard_body_radius"])

    def test_af_11_series_and_collision_probability_equal_expm1(self) -> None:
        """Pc = -expm1(-0.005) from Chan's series and from the exact quadrature."""
        expected = self.fx["probability"]
        self.close(-math.expm1(-0.005), expected, rtol=1e-15)
        chan = aerospace.chan_series_probability(0.0, self.sigma, self.radius)
        self.close(chan.probability, expected)
        self.assertTrue(chan.converged)
        geometry = isotropic_geometry(self.sigma, self.radius)
        for method in ("exact", "foster", "chan"):
            with self.subTest(method=method):
                result = aerospace.collision_probability(geometry, method=method)
                # Observed 4.4e-16. The quadrature methods stop at a default
                # relative tolerance of 1e-11, which bounds what may be claimed.
                self.close(
                    result.probability,
                    expected,
                    rtol=1e-12 if method == "chan" else 1e-10,
                )

    def test_af_11_small_probability_keeps_its_relative_accuracy(self) -> None:
        """For R / sigma = 1e-3 the result 5e-7 is correct to 1e-10 relative."""
        tiny = self.fx["tiny_case"]  # type: ignore[index]
        self.close(
            aerospace.chan_series_probability(
                0.0, tiny["sigma"], tiny["hard_body_radius"]
            ).probability,  # type: ignore[index]
            tiny["probability"],  # type: ignore[index]
        )
        geometry = isotropic_geometry(tiny["sigma"], tiny["hard_body_radius"])  # type: ignore[index]
        # The "exact" quadrature stops at a relative tolerance of 1e-11.
        self.close(
            aerospace.collision_probability(geometry).probability,
            tiny["probability"],
            rtol=1e-10,  # quadrature default tolerance 1e-11; observed 1.5e-14
        )  # type: ignore[index]

    def test_af_11_scaling_sigma_and_radius_together_changes_nothing(self) -> None:
        """P depends on R / sigma only."""
        for k in self.fx["scale_factors"]:  # type: ignore[attr-defined]
            with self.subTest(scale=k):
                self.close(
                    aerospace.chan_series_probability(
                        0.0, k * self.sigma, k * self.radius
                    ).probability,
                    self.fx["probability"],
                )
                geometry = isotropic_geometry(k * self.sigma, k * self.radius)
                self.close(
                    aerospace.collision_probability(geometry).probability,
                    self.fx["probability"],
                    rtol=1e-10,
                )

    def test_af_11_rotation_leaves_the_probability_unchanged(self) -> None:
        """Rotating the plane (isotropic centred, then a general Gaussian)."""
        for angle in self.fx["rotation_angles"]:  # type: ignore[attr-defined]
            with self.subTest(angle=angle):
                cov = ((self.sigma**2, 0.0), (0.0, self.sigma**2))
                rotated = rotate_covariance(angle, cov)
                geometry = aerospace.plane_encounter((0.0, 0.0), rotated, self.radius)
                self.close(
                    aerospace.collision_probability(geometry).probability,
                    self.fx["probability"],
                    rtol=1e-10,
                )
        # A general off-centre, correlated Gaussian: rotate mean and covariance.
        miss = (30.0, -20.0)
        cov = ((400.0, 150.0), (150.0, 200.0))
        base = aerospace.collision_probability(
            aerospace.plane_encounter(miss, cov, 25.0)
        ).probability
        self.assertGreater(base, 1e-4)
        for angle in self.fx["rotation_angles"]:  # type: ignore[attr-defined]
            with self.subTest(general_angle=angle):
                moved = aerospace.plane_encounter(
                    rotate(angle, miss), rotate_covariance(angle, cov), 25.0
                )
                self.close(
                    aerospace.collision_probability(moved).probability, base, rtol=1e-10
                )

    def test_af_11_off_centre_isotropic_case_against_rice_quadrature(self) -> None:
        """Chan's series and the exact method agree with a Rice-density Simpson sum."""
        case = self.fx["offset_case"]  # type: ignore[index]
        chan = aerospace.chan_series_probability(
            case["miss_distance"],
            case["sigma"],
            case["hard_body_radius"],  # type: ignore[index]
        )
        self.close(chan.probability, case["probability"], rtol=1e-12)  # type: ignore[index]
        geometry = isotropic_geometry(
            case["sigma"],
            case["hard_body_radius"],
            (case["miss_distance"], 0.0),  # type: ignore[index]
        )
        self.close(
            aerospace.collision_probability(geometry).probability,
            case["probability"],
            rtol=1e-10,
        )  # type: ignore[index]

    def test_af_11_monte_carlo_within_binomial_uncertainty(self) -> None:
        """Producer self-check: 200000 draws, hits within four binomial errors.

        Standard library only; it checks the closed-form target and exercises
        no uncertis API.
        """
        n = 200000
        p = as_float(self.fx["probability"])
        rng = random.Random(20261203)
        hits = sum(
            1
            for _ in range(n)
            if rng.gauss(0.0, self.sigma) ** 2 + rng.gauss(0.0, self.sigma) ** 2
            <= self.radius**2
        )
        se = math.sqrt(n * p * (1.0 - p))
        self.assertLess(abs(hits - n * p), 4.0 * se)

    def test_af_11_invalid_inputs_are_refused(self) -> None:
        """Negative or zero radius, bad sigma, negative miss and singular covariance."""
        with self.assertRaises(ValueError):
            aerospace.plane_encounter((0.0, 0.0), ((100.0, 0.0), (0.0, 100.0)), -1.0)
        with self.assertRaises(ValueError):
            aerospace.plane_encounter((0.0, 0.0), ((100.0, 0.0), (0.0, 100.0)), 0.0)
        with self.assertRaises(ValueError):
            aerospace.chan_series_probability(0.0, 10.0, -1.0)
        with self.assertRaises(ValueError):
            aerospace.chan_series_probability(0.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            aerospace.chan_series_probability(-1.0, 10.0, 1.0)
        with self.assertRaises(ValueError):
            aerospace.plane_encounter((0.0, 0.0), ((1.0, 1.0), (1.0, 1.0)), 1.0)

    def test_af_11_small_object_method_is_only_a_first_order_value(self) -> None:
        """Negative control: the small-object approximation misses 1e-12 by far.

        It evaluates ``pi R^2 f(0)``; here it is about 0.25% above the exact
        probability, and that excess equals the reported error estimate (the
        first neglected term), so it is a labelled approximation and not a
        value that reproduces the fixture to the fixture tolerance.
        """
        result = aerospace.collision_probability(
            isotropic_geometry(self.sigma, self.radius), method="small-object"
        )
        exact = as_float(self.fx["probability"])
        excess = result.probability - exact
        self.assertGreater(excess / exact, 1e-3)
        self.assertLess(excess / exact, 1e-2)
        self.assertLess(
            abs(excess - result.error_estimate), 0.05 * result.error_estimate
        )


# ---------------------------------------------------------------------------
# AF-14
# ---------------------------------------------------------------------------


def af14_model(
    *, exact_derivatives: bool, covariance_derivative: bool = True
) -> design.ParameterGaussianModel:
    """Return the model Y ~ N(theta, exp(2 theta)) with optional exact derivatives."""
    if not exact_derivatives:
        return design.ParameterGaussianModel(
            lambda t: (t[0],), lambda t: ((math.exp(2.0 * t[0]),),), 1
        )
    scale = 2.0 if covariance_derivative else 0.0
    return design.ParameterGaussianModel(
        lambda t: (t[0],),
        lambda t: ((math.exp(2.0 * t[0]),),),
        1,
        mean_jacobian=lambda t: ((1.0,),),
        covariance_derivatives=lambda t: (((scale * math.exp(2.0 * t[0]),),),),
    )


class Af14ParameterDependentGaussianTest(ScaledCase):
    """AF-14: a Gaussian whose variance depends on the parameter."""

    def setUp(self) -> None:
        """Load the fixture."""
        self.fx = oracle.fixture("AF-14")
        self.theta = (as_float(self.fx["theta"]),)
        self.y = (as_float(self.fx["observation"]),)

    def test_af_14_mean_variance_information_and_score(self) -> None:
        """With and without supplied derivatives: I = 3 and score(y = 2) = 5."""
        for exact in (True, False):
            with self.subTest(exact_derivatives=exact):
                model = af14_model(exact_derivatives=exact)
                self.assertEqual(model.mean(self.theta), (0.0,))
                self.assertEqual(model.covariance(self.theta), ((1.0,),))
                # Central differences with step 1e-6 are good to about 1e-8.
                rtol = 1e-14 if exact else 1e-8
                self.close_matrix(
                    model.information(self.theta), [[self.fx["fisher"]]], rtol=rtol
                )
                self.close_vector(
                    model.score(self.theta, self.y), [self.fx["score"]], rtol=rtol
                )
                self.assertTrue(model.depends_on_parameters(self.theta))

    def test_af_14_information_splits_into_mean_and_variance_terms(self) -> None:
        """The decomposition is 1 (mean) + 2 (variance), and omitting R' leaves 1."""
        full = design.gaussian_fisher_information([(1.0,)], ((1.0,),), [((2.0,),)])
        self.close_matrix(full.mean_term, [[self.fx["fisher_mean_term"]]])
        self.close_matrix(full.variance_term, [[self.fx["fisher_variance_term"]]])
        self.close_matrix(full.total, [[self.fx["fisher"]]])
        omitted = design.gaussian_fisher_information([(1.0,)], ((1.0,),))
        self.close_matrix(
            omitted.total, [[self.fx["fisher_without_covariance_derivative"]]]
        )

    def test_af_14_negative_control_without_the_covariance_derivative(self) -> None:
        """Zero R': information 1 and score 2 are not the fixture values 3 and 5."""
        model = af14_model(exact_derivatives=True, covariance_derivative=False)
        self.close_matrix(
            model.information(self.theta),
            [[self.fx["fisher_without_covariance_derivative"]]],
        )
        self.close_vector(
            model.score(self.theta, self.y),
            [self.fx["score_without_covariance_derivative"]],
        )
        self.assertFalse(model.depends_on_parameters(self.theta))
        self.assertGreater(abs(model.information(self.theta)[0][0] - 3.0), 1.9)

    def test_af_14_score_is_the_derivative_of_an_independent_log_density(self) -> None:
        """The score equals a central difference of the density written out here."""
        model = af14_model(exact_derivatives=True)
        independent = oracle.central_difference_score(0.0, 2.0)
        self.close(independent, self.fx["score"], rtol=1e-8)
        self.close(model.score(self.theta, self.y)[0], independent, rtol=1e-8)
        # The normalised log-likelihood at the fixture point (ln det R = 0
        # there, so the log-determinant is tested off this point below).
        self.close(model.log_likelihood(self.theta, self.y), self.fx["log_likelihood"])
        self.close(
            -model.score(self.theta, self.y)[0],
            self.fx["negative_log_likelihood_gradient"],
        )
        # The same agreement away from the fixture point.
        for theta, y in ((0.4, -0.7), (-0.3, 1.9)):
            with self.subTest(theta=theta, y=y):
                numeric = oracle.central_difference_score(theta, y)
                self.close(model.score((theta,), (y,))[0], numeric, rtol=1e-8)
                # ln det R = 2 theta is nonzero here, so a dropped log-determinant
                # term changes this value.
                self.close(
                    model.log_likelihood((theta,), (y,)),
                    oracle.log_density_af_14(theta, y),
                )

    def test_af_14_simulated_scores_have_mean_zero_and_second_moment_I(self) -> None:
        """20000 simulated scores: mean 0 and mean square 3 within four MCSE."""
        model = af14_model(exact_derivatives=True)
        rng = random.Random(20261203)
        n = 20000
        scores = [
            model.score(self.theta, model.simulate(self.theta, rng))[0]
            for _ in range(n)
        ]
        mean = math.fsum(scores) / n
        squares = [s * s for s in scores]
        mean_square = math.fsum(squares) / n
        se_mean = math.sqrt(math.fsum((s - mean) ** 2 for s in scores) / (n - 1) / n)
        se_square = math.sqrt(
            math.fsum((q - mean_square) ** 2 for q in squares) / (n - 1) / n
        )
        self.assertEqual(self.fx["expected_score"], 0)
        self.assertLess(abs(mean - as_float(self.fx["expected_score"])), 4.0 * se_mean)
        self.assertLess(
            abs(mean_square - as_float(self.fx["expected_score_square"])),
            4.0 * se_square,
        )


# ---------------------------------------------------------------------------
# AF-15
# ---------------------------------------------------------------------------


class Af15FirPropagationTest(ScaledCase):
    """AF-15: covariance of the valid outputs of a two-tap FIR filter."""

    def setUp(self) -> None:
        """Load the fixture."""
        self.fx = oracle.fixture("AF-15")
        self.h = tuple(tuple(as_float(v) for v in row) for row in self.fx["design"])  # type: ignore[attr-defined]

    def test_af_15_sandwich_independent_and_shared_offset(self) -> None:
        """H R H' for R = I and R = I + 11' (a common offset of variance 1)."""
        unit = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        self.close_matrix(linalg.sandwich(self.h, unit), self.fx["independent"])  # type: ignore[arg-type]
        shared = ((2.0, 1.0, 1.0), (1.0, 2.0, 1.0), (1.0, 1.0, 2.0))
        self.close_matrix(linalg.sandwich(self.h, shared), self.fx["shared_offset"])  # type: ignore[arg-type]
        # The shared offset adds 9/4 to every entry, off-diagonals included.
        independent = linalg.sandwich(self.h, unit)
        combined = linalg.sandwich(self.h, shared)
        for i in range(2):
            for j in range(2):
                self.close(
                    combined[i][j] - independent[i][j],
                    self.fx["shared_offset_increment"],
                )

    def test_af_15_dropping_the_off_diagonal_input_terms_is_wrong(self) -> None:
        """Negative control: a diagonal-only input covariance misses the 9/4."""
        diagonal_only = ((2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 2.0))
        wrong = linalg.sandwich(self.h, diagonal_only)
        correct = self.fx["shared_offset"]
        self.assertGreater(abs(wrong[0][1] - as_float(correct[0][1])), 1.0)  # type: ignore[index]

    def test_af_15_fir_filter_covariance_on_the_reversed_causal_setup(self) -> None:
        """fir_filter_covariance reproduces the fixture on the reversed input.

        Mapping. The library filter is causal: ``y_n = b_0 u_n + b_1 u_(n-1)``
        with taps ``(1, 1/2)`` and ``mode="valid"`` keeps ``n = 1, 2``. With the
        input reversed in time, ``u = (x2, x1, x0)``, those outputs are
        ``(x1 + x2/2, x0 + x1/2)``, the two fixture outputs in the opposite
        order; the filter matrix is the fixture matrix with its columns and
        rows reversed. The covariance of the library route is therefore the
        fixture covariance with rows and columns swapped.
        """
        taps = tuple(self.fx["taps"])  # type: ignore[arg-type]
        zeros = (0.0, 0.0, 0.0)
        unit = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        result = measurement.fir_filter_covariance(taps, zeros, unit, mode="valid")
        self.close_matrix(result.filter_matrix, ((0.5, 1.0, 0.0), (0.0, 0.5, 1.0)))
        # The symmetric unit case cannot tell the two orders apart.
        self.close_matrix(result.covariance, self.fx["independent"])  # type: ignore[arg-type]
        shared = ((2.0, 1.0, 1.0), (1.0, 2.0, 1.0), (1.0, 1.0, 2.0))
        shared_result = measurement.fir_filter_covariance(
            taps, zeros, shared, mode="valid"
        )
        self.close_matrix(shared_result.covariance, self.fx["shared_offset"])  # type: ignore[arg-type]
        # Unequal variances separate the orders: x has variances (1, 2, 4), so
        # the reversed input u has variances (4, 2, 1).
        reversed_variances = tuple(
            as_float(v) for v in reversed(self.fx["heterogeneous_variances"])
        )  # type: ignore[call-overload]
        diagonal = tuple(
            tuple(reversed_variances[i] if i == j else 0.0 for j in range(3))
            for i in range(3)
        )
        causal = measurement.fir_filter_covariance(taps, zeros, diagonal, mode="valid")
        self.close_matrix(causal.covariance, self.fx["heterogeneous_causal_order"])  # type: ignore[arg-type]
        in_fixture_order = linalg.sandwich(
            self.h,
            tuple(
                tuple(
                    as_float(self.fx["heterogeneous_variances"][i]) if i == j else 0.0
                    for j in range(3)
                )  # type: ignore[index]
                for i in range(3)
            ),
        )
        self.close_matrix(in_fixture_order, self.fx["heterogeneous"])  # type: ignore[arg-type]
        self.assertGreater(abs(in_fixture_order[0][0] - causal.covariance[0][0]), 1.0)


# ---------------------------------------------------------------------------
# Meta tests: independence of the producer and consistency of the registry
# ---------------------------------------------------------------------------

COVERED = (
    "AF-01",
    "AF-02",
    "AF-03",
    "AF-05",
    "AF-06",
    "AF-09",
    "AF-10",
    "AF-11",
    "AF-14",
    "AF-15",
)
NOT_COVERED = ("AF-04", "AF-07", "AF-08", "AF-12", "AF-13")
DOCUMENT = REPOSITORY / "docs" / "research" / "engineering-acceptance-fixtures.md"


class ProducerIndependenceTest(unittest.TestCase):
    """The producer must not import or call the code it checks."""

    def test_producer_has_no_uncertis_import_by_syntax_tree(self) -> None:
        """No import of uncertis, no dynamic import, eval or exec in the producer."""
        tree = ast.parse(
            (TESTS_DIR / "engineering_oracles.py").read_text(encoding="utf-8")
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.split(".")[0] == "uncertis", alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                self.assertEqual(node.level, 0, "relative import in the producer")
                self.assertFalse(module.split(".")[0] == "uncertis", module)
            elif isinstance(node, ast.Call):
                name = getattr(node.func, "id", getattr(node.func, "attr", ""))
                self.assertNotIn(name, {"__import__", "import_module", "eval", "exec"})
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.assertFalse(node.value.startswith("uncertis"), node.value)

    def test_importing_the_producer_loads_no_uncertis_module(self) -> None:
        """A clean interpreter that imports only the producer has no uncertis."""
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import engineering_oracles; "
            "bad = [m for m in sys.modules if m.split('.')[0] == 'uncertis']; "
            "assert not bad, bad; "
            "[f() for f in engineering_oracles.FIXTURES.values()]; "
            "bad = [m for m in sys.modules if m.split('.')[0] == 'uncertis']; "
            "assert not bad, bad"
        )
        completed = subprocess.run(
            [sys.executable, "-I", "-c", code, str(TESTS_DIR)],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_producer_does_not_import_numpy_or_scipy(self) -> None:
        """The producer is standard library only."""
        tree = ast.parse(
            (TESTS_DIR / "engineering_oracles.py").read_text(encoding="utf-8")
        )
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                roots.add((node.module or "").split(".")[0])
        self.assertFalse(roots & {"numpy", "scipy", "mpmath", "sympy"}, roots)


class FixtureRegistryTest(unittest.TestCase):
    """Identifiers, tests and the documentation table stay consistent."""

    def test_the_producer_covers_exactly_the_declared_identifiers(self) -> None:
        """The registry has the ten identifiers and rejects the others."""
        self.assertEqual(tuple(oracle.FIXTURES), COVERED)
        for identifier in COVERED:
            self.assertEqual(oracle.fixture(identifier)["id"], identifier)
        for identifier in NOT_COVERED:
            with self.assertRaises(KeyError):
                oracle.fixture(identifier)

    def test_every_covered_fixture_has_a_test_carrying_its_identifier(self) -> None:
        """Each covered identifier appears in at least one test method name."""
        module = sys.modules[__name__]
        names = [
            name
            for _, cls in inspect.getmembers(module, inspect.isclass)
            if issubclass(cls, unittest.TestCase)
            for name, _ in inspect.getmembers(cls, inspect.isfunction)
            if name.startswith("test_af_")
        ]
        for identifier in COVERED:
            prefix = "test_af_" + identifier[3:] + "_"
            self.assertTrue(any(n.startswith(prefix) for n in names), identifier)
        for identifier in NOT_COVERED:
            prefix = "test_af_" + identifier[3:] + "_"
            self.assertFalse(any(n.startswith(prefix) for n in names), identifier)

    def test_documentation_table_lists_all_fifteen_fixtures_once(self) -> None:
        """The table has one row per identifier and the right status wording."""
        text = DOCUMENT.read_text(encoding="utf-8")
        rows = {
            match.group(1): line
            for line in text.splitlines()
            if (match := re.match(r"\|\s*(AF-\d\d)\s*\|", line))
        }
        self.assertEqual(sorted(rows), [f"AF-{i:02d}" for i in range(1, 16)])
        for identifier in COVERED:
            self.assertIn("reproduced", rows[identifier], identifier)
            producer_names = re.findall(r"`(af_\d\d)`", rows[identifier])
            self.assertEqual(producer_names, ["af_" + identifier[3:]], identifier)
            for name in re.findall(r"`(test_af_\d\d_\w+)`", rows[identifier]):
                self.assertTrue(
                    any(
                        hasattr(cls, name)
                        for _, cls in inspect.getmembers(
                            sys.modules[__name__], inspect.isclass
                        )
                    ),
                    f"{identifier}: unknown test {name}",
                )
        for identifier in NOT_COVERED:
            # Reproduced by the consumer test module that the row names.
            self.assertIn("in the consumer test", rows[identifier], identifier)
            self.assertIn("reproduced", rows[identifier], identifier)
            modules = re.findall(r"`(tests/test_\w+\.py)`", rows[identifier])
            self.assertEqual(len(modules), 1, identifier)
            self.assertTrue((REPOSITORY / modules[0]).is_file(), identifier)


if __name__ == "__main__":
    unittest.main()
