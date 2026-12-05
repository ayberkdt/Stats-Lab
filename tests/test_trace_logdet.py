"""Tests of stochastic Lanczos log-determinants, the trace estimator audit and CG.

Reference values come from closed forms recomputed here: the eigenvalues
``2 - 2 cos(k pi / (n + 1))`` of ``tridiag(-1, 2, -1)`` (trace ``2 n``,
determinant ``n + 1``), the cosine eigenvectors of that matrix for the
per-probe quadratic form ``z' log(M) z``, an orthonormal low-rank-plus-identity
operator and a diagonal operator. The Gauss rule of a tridiagonal matrix is
checked against the first components of the eigenvectors of the existing
Jacobi routine and against the closed-form Laplacian. Conjugate gradients are
pinned by float literals recorded from the module as it was before the
``verify_residual`` and ``raise_on_breakdown`` options, so every existing
result stays bit identical (the operators use integers, so no value depends on
the C library). A fast seeded coverage check has a tolerance written before
it was run. The last group checks the stored result file of
``benchmarks/trace_logdet.py`` against the protocol digest written out here.

References:
    [EQ-LINALG-KRY-003], [EQ-LINALG-KRY-004], [EQ-LINALG-KRY-010],
    [REF-WILSON-1927].

"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import trace_logdet as bench  # noqa: E402
from uncertis.core import RandomStream  # noqa: E402
from uncertis.numerics.linalg import (  # noqa: E402
    CallbackOperator,
    LogDetEstimate,
    conjugate_gradient,
    hutchinson_trace,
    stochastic_lanczos_logdet,
    symmetric_eigen,
)
from uncertis.numerics.linalg.stochastic_quadrature import (  # noqa: E402
    _tridiagonal_quadrature,
)

RESULTS = ROOT / "benchmarks" / "results"


def _laplacian(n: int) -> CallbackOperator:
    """Return ``tridiag(-1, 2, -1)`` as an operator.

    References:
        [EQ-LINALG-OP-001].

    """

    def apply(v: tuple[float, ...] | list[float]) -> tuple[float, ...]:
        """Apply the matrix.

        References:
            [EQ-LINALG-OP-001].

        """
        return tuple(
            2.0 * v[i] - (v[i - 1] if i > 0 else 0.0) - (v[i + 1] if i < n - 1 else 0.0)
            for i in range(n)
        )

    return CallbackOperator((n, n), apply, apply, name="laplacian")


def _diagonal(entries: list[float]) -> CallbackOperator:
    """Return ``diag(entries)`` as an operator.

    References:
        [EQ-LINALG-OP-001].

    """

    def apply(v: tuple[float, ...] | list[float]) -> tuple[float, ...]:
        """Apply the matrix.

        References:
            [EQ-LINALG-OP-001].

        """
        return tuple(a * b for a, b in zip(entries, v, strict=True))

    return CallbackOperator((len(entries), len(entries)), apply, apply, name="diag")


def _lowrank(n: int, gains: tuple[float, ...]) -> CallbackOperator:
    """Return ``I + sum g_k u_k u_k'`` with orthonormal cosine vectors.

    References:
        [EQ-LINALG-OP-001].

    """
    vectors = [
        [
            math.sqrt(2.0 / n) * math.cos(math.pi * (j + 0.5) * (k + 1) / n)
            for j in range(n)
        ]
        for k in range(len(gains))
    ]

    def apply(v: tuple[float, ...] | list[float]) -> tuple[float, ...]:
        """Apply the matrix.

        References:
            [EQ-LINALG-OP-001].

        """
        out = list(v)
        for gain, u in zip(gains, vectors, strict=True):
            weight = gain * math.fsum(a * b for a, b in zip(u, v, strict=True))
            for j in range(n):
                out[j] += weight * u[j]
        return tuple(out)

    return CallbackOperator((n, n), apply, apply, name="lowrank")


def _laplacian_eigenvalue(n: int, k: int) -> float:
    """Return ``2 - 2 cos(k pi / (n + 1))``.

    References:
        Closed form of the tridiagonal Toeplitz eigenvalues; no registry key.

    """
    return 2.0 - 2.0 * math.cos(k * math.pi / (n + 1))


def _probe(seed: int, index: int, n: int) -> list[float]:
    """Return the Rademacher probe of ``(seed, index)`` as the library draws it.

    References:
        [EQ-LINALG-KRY-003].

    """
    generator = RandomStream(seed).child("slq", index).generator()
    return [1.0 if generator.random() < 0.5 else -1.0 for _ in range(n)]


def _wilson(hits: int, n: int) -> tuple[float, float]:
    """Return the 95 percent Wilson limits, written out here.

    References:
        [REF-WILSON-1927]. The formula is rewritten, not imported.

    """
    z = 1.959963984540054
    share = hits / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = (
        z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    )
    return max(0.0, centre - half), min(1.0, centre + half)


class StabilityLabelTests(unittest.TestCase):
    """The new module is experimental; the Krylov names keep their label."""

    def test_labels(self) -> None:
        """Only the quadrature module is registered as experimental."""
        from uncertis.core.stability import package_stability

        self.assertEqual(
            package_stability("numerics.linalg.stochastic_quadrature"), "experimental"
        )
        self.assertEqual(package_stability("numerics.linalg.krylov"), "stable")


class TridiagonalQuadratureTests(unittest.TestCase):
    """The first-row QL iteration gives the Gauss rule of a Jacobi matrix."""

    def test_laplacian_nodes_and_weights_match_the_closed_form(self) -> None:
        """Nodes ``2 - 2 cos`` and weights ``2/(k+1) sin^2`` are reproduced."""
        for size in (1, 2, 7, 25):
            nodes, weights = _tridiagonal_quadrature([2.0] * size, [-1.0] * (size - 1))
            pairs = sorted(zip(nodes, weights, strict=True))
            for j, (node, weight) in enumerate(pairs, start=1):
                self.assertAlmostEqual(node, _laplacian_eigenvalue(size, j), places=12)
                # The first component of eigenvector j is sqrt(2/(n+1)) sin(j pi/(n+1)).
                expected = 2.0 / (size + 1) * math.sin(j * math.pi / (size + 1)) ** 2
                self.assertAlmostEqual(weight, expected, places=12)

    def test_random_tridiagonals_match_a_dense_solve(self) -> None:
        """Nodes and moments equal those of ``symmetric_eigen`` on 120 matrices.

        The battery includes graded diagonals, a constant diagonal with
        random couplings (clustered nodes), and couplings of size ``1e-9``
        that deflate the matrix. Nodes are compared to ``1e-12`` times the
        norm; the weights through the moments ``e_1' T^j e_1`` (``j <= 4``)
        of the dense eigen-decomposition, since the weight of a node inside
        a cluster is not individually well defined.
        """
        state = 20261204

        def uniform() -> float:
            nonlocal state
            state = (1103515245 * state + 12345) % 2**31
            return state / 2**31

        for trial in range(120):
            size = 1 + int(uniform() * 24)
            diagonal = [0.5 + 2.5 * uniform() for _ in range(size)]
            if trial % 3 == 0:
                diagonal = [d * 10.0 ** (-4.0 * uniform()) for d in diagonal]
            if trial % 7 == 0:
                diagonal = [2.0] * size
            off = [0.1 + uniform() for _ in range(size - 1)]
            if trial % 5 == 0:
                off = [x * (1e-9 if i % 2 else 1.0) for i, x in enumerate(off)]
            matrix = [[0.0] * size for _ in range(size)]
            for i in range(size):
                matrix[i][i] = diagonal[i]
                if i < size - 1:
                    matrix[i][i + 1] = matrix[i + 1][i] = off[i]
            eigenvalues, vectors = symmetric_eigen(tuple(map(tuple, matrix)))
            norm = max(abs(v) for v in eigenvalues)
            nodes, weights = _tridiagonal_quadrature(diagonal, off)
            self.assertAlmostEqual(math.fsum(weights), 1.0, places=11)
            for got, want in zip(sorted(nodes), eigenvalues, strict=True):
                self.assertLessEqual(abs(got - want), 1e-12 * norm, msg=trial)
            for power in range(1, 5):
                mine = math.fsum(
                    w * v**power for w, v in zip(weights, nodes, strict=True)
                )
                dense = math.fsum(
                    vectors[0][c] ** 2 * eigenvalues[c] ** power for c in range(size)
                )
                self.assertLessEqual(
                    abs(mine - dense), 1e-10 * max(1.0, abs(dense)), msg=trial
                )


class StochasticLogDetTests(unittest.TestCase):
    """Per-probe values, closed forms, determinism and refusals."""

    def test_per_probe_values_equal_the_dense_quadratic_form(self) -> None:
        """Full Lanczos gives ``z' log(M) z`` for the Laplacian, probe by probe."""
        n = 12
        result = stochastic_lanczos_logdet(_laplacian(n), probes=6, steps=n, seed=4)
        for k, value in enumerate(result.samples):
            z = _probe(4, k, n)
            expected = 0.0
            for j in range(1, n + 1):
                projection = math.sqrt(2.0 / (n + 1)) * math.fsum(
                    math.sin(i * j * math.pi / (n + 1)) * z[i - 1]
                    for i in range(1, n + 1)
                )
                expected += math.log(_laplacian_eigenvalue(n, j)) * projection**2
            self.assertAlmostEqual(value, expected, places=9)

    def test_diagonal_with_few_distinct_values_is_exact(self) -> None:
        """A rule with ``m`` nodes is exact when ``M`` has ``m`` distinct values."""
        entries = [1.0, 2.0, 4.0, 8.0] * 10
        result = stochastic_lanczos_logdet(
            _diagonal(entries), probes=5, steps=8, seed=1
        )
        exact = 10.0 * (math.log(1.0) + math.log(2.0) + math.log(4.0) + math.log(8.0))
        self.assertAlmostEqual(result.estimate, exact, places=10)
        self.assertLess(result.standard_error, 1e-10)
        self.assertEqual(set(result.steps_used), {4})
        self.assertEqual(result.truncation_indicator, 0.0)
        self.assertEqual(result.counts.forward, 5 * 4)

    def test_identity_stops_after_one_step(self) -> None:
        """A probe is an eigenvector of ``I``: one step, estimate exactly 0."""
        result = stochastic_lanczos_logdet(_diagonal([1.0] * 9), probes=3, steps=5)
        self.assertEqual(result.steps_used, (1, 1, 1))
        self.assertEqual(result.estimate, 0.0)

    def test_mean_is_within_four_standard_errors_of_the_log_determinant(self) -> None:
        """Laplacian ``log(n + 1)`` and the low-rank closed form."""
        n = 30
        result = stochastic_lanczos_logdet(_laplacian(n), probes=300, steps=n, seed=2)
        self.assertLess(
            abs(result.estimate - math.log(n + 1.0)), 4.0 * result.standard_error
        )
        low = stochastic_lanczos_logdet(
            _lowrank(50, (10.0, 5.0, 2.0)), probes=100, steps=6, seed=3
        )
        exact = math.log(11.0) + math.log(6.0) + math.log(3.0)
        self.assertLess(abs(low.estimate - exact), 4.0 * low.standard_error)

    def test_determinism_prefix_and_standard_error(self) -> None:
        """Same seed, same result; the first probes of a longer run are the run."""
        op = _laplacian(20)
        a = stochastic_lanczos_logdet(op, probes=16, steps=10, seed=7)
        b = stochastic_lanczos_logdet(op, probes=16, steps=10, seed=7)
        c = stochastic_lanczos_logdet(op, probes=16, steps=10, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual(a.samples, c.samples)
        short = stochastic_lanczos_logdet(op, probes=5, steps=10, seed=7)
        self.assertEqual(short.samples, a.samples[:5])
        mean = math.fsum(a.samples) / 16
        variance = math.fsum((v - mean) ** 2 for v in a.samples) / 15
        self.assertAlmostEqual(a.estimate, mean, places=12)
        self.assertAlmostEqual(a.standard_error, math.sqrt(variance / 16), places=12)
        single = stochastic_lanczos_logdet(op, probes=1, steps=10, seed=7)
        self.assertTrue(math.isnan(single.standard_error))
        self.assertIsInstance(a, LogDetEstimate)

    def test_counts_and_the_half_step_estimate(self) -> None:
        """One product per step; the half-step value equals a run with fewer steps."""
        op = _laplacian(40)
        full = stochastic_lanczos_logdet(op, probes=8, steps=12, seed=5)
        half = stochastic_lanczos_logdet(op, probes=8, steps=6, seed=5)
        self.assertEqual(full.counts.forward, 8 * 12)
        self.assertEqual(full.half_steps, 6)
        self.assertAlmostEqual(full.half_step_estimate, half.estimate, places=10)
        self.assertAlmostEqual(
            full.truncation_indicator, abs(full.estimate - half.estimate), places=10
        )
        one = stochastic_lanczos_logdet(op, probes=2, steps=1, seed=5)
        self.assertTrue(math.isnan(one.truncation_indicator))

    def test_truncation_indicator_falls_with_more_steps(self) -> None:
        """On an ill-conditioned operator the indicator is large, then small."""
        op = _laplacian(60)
        few = stochastic_lanczos_logdet(op, probes=10, steps=6, seed=9)
        many = stochastic_lanczos_logdet(op, probes=10, steps=60, seed=9)
        self.assertGreater(few.truncation_indicator, 10.0 * many.truncation_indicator)
        self.assertLess(many.truncation_indicator, 1.0)

    def test_non_spd_operators_are_refused(self) -> None:
        """Negative, zero and numerically singular spectra raise."""
        with self.assertRaises(ValueError):
            stochastic_lanczos_logdet(
                _diagonal([2.0, 1.0, -1.0, 3.0]), probes=3, steps=4
            )
        with self.assertRaises(ValueError):
            stochastic_lanczos_logdet(
                _diagonal([2.0, 0.0, 1.0, 3.0]), probes=3, steps=4
            )
        shifted = _laplacian(20)

        def indefinite(v: tuple[float, ...] | list[float]) -> tuple[float, ...]:
            """Return ``(L - 0.5 I) v``, which has a negative eigenvalue.

            References:
                [EQ-LINALG-OP-001].

            """
            return tuple(a - 0.5 * b for a, b in zip(shifted.matvec(v), v, strict=True))

        with self.assertRaises(ValueError):
            stochastic_lanczos_logdet(
                CallbackOperator((20, 20), indefinite, indefinite), probes=2, steps=20
            )
        with self.assertRaises(ValueError):
            stochastic_lanczos_logdet(
                _diagonal([1.0, 2.0, 1e-300, 3.0]), probes=2, steps=4
            )

    def test_argument_refusals(self) -> None:
        """Shape, probes, steps and non-finite products are refused."""
        square = _laplacian(5)
        rectangular = CallbackOperator(
            (3, 4), lambda v: (0.0,) * 3, lambda v: (0.0,) * 4
        )
        with self.assertRaises(ValueError):
            stochastic_lanczos_logdet(rectangular)
        with self.assertRaises(ValueError):
            stochastic_lanczos_logdet(square, probes=0)
        with self.assertRaises(TypeError):
            stochastic_lanczos_logdet(square, probes=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            stochastic_lanczos_logdet(square, steps=6)
        with self.assertRaises(TypeError):
            stochastic_lanczos_logdet(square, steps=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            stochastic_lanczos_logdet(
                CallbackOperator(
                    (3, 3), lambda v: (math.nan,) * 3, lambda v: (math.nan,) * 3
                )
            )


class HutchinsonAuditTests(unittest.TestCase):
    """The existing trace estimator against closed forms."""

    def test_diagonal_trace_is_exact(self) -> None:
        """``tr(diag(d))`` has zero variance under Rademacher probes."""
        n = 100
        entries = [1.0 + 9.0 * i / (n - 1) for i in range(n)]
        result = hutchinson_trace(_diagonal(entries), probes=5, seed=3)
        self.assertAlmostEqual(result.estimate, 5.5 * n, places=9)
        self.assertLess(result.standard_error, 1e-9)

    def test_laplacian_probe_distribution_is_known(self) -> None:
        """``z'Lz = 2n - 2 sum z_i z_(i+1)``: mean ``2n``, sd ``2 sqrt(n - 1)``."""
        n = 100
        result = hutchinson_trace(_laplacian(n), probes=2000, seed=11)
        self.assertLess(abs(result.estimate - 2.0 * n), 4.0 * result.standard_error)
        mean = math.fsum(result.samples) / 2000
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in result.samples) / 1999)
        self.assertLess(abs(sd / (2.0 * math.sqrt(n - 1.0)) - 1.0), 0.08)

    def test_low_rank_plus_identity_trace(self) -> None:
        """The trace ``n + sum g`` is within four standard errors."""
        result = hutchinson_trace(_lowrank(60, (10.0, 5.0, 2.0)), probes=300, seed=6)
        self.assertLess(abs(result.estimate - (60 + 17.0)), 4.0 * result.standard_error)


class FastCoverageTests(unittest.TestCase):
    """A seeded coverage check; the tolerance was written before the run.

    The interval ``estimate +/- 2 SE`` has nominal coverage near 0.95. The
    rule is that the Wilson upper limit of the coverage is at least 0.92. Power,
    from the binomial distribution of the number of hits (computed exactly):
    a true coverage of 0.85 passes with probability 0.5 percent for 400
    replicates and 9.6 percent for 200; 0.90 passes with 67 and 80 percent
    (not reliably rejected); 0.94 passes with 99.98 and 99.9 percent. The full
    sweep with the verdicts is ``benchmarks/trace_logdet.py``.
    """

    def test_hutchinson_coverage_on_the_laplacian(self) -> None:
        """Coverage of ``tr(L) = 2n`` for ``n = 40``, 16 probes, 400 seeds."""
        op = _laplacian(40)
        hits = 0
        for seed in range(400):
            result = hutchinson_trace(op, probes=16, seed=1000 + seed)
            hits += abs(result.estimate - 80.0) <= 2.0 * result.standard_error
        self.assertGreaterEqual(_wilson(hits, 400)[1], 0.92)

    def test_logdet_coverage_on_a_low_rank_operator(self) -> None:
        """Coverage with an exact quadrature (probe sampling only), 200 seeds.

        Four distinct eigenvalues and eight steps make every per-probe value
        exact, so this tests the probe standard error and not the truncation;
        the benchmark shows the truncation failure on the Laplacian.
        """
        op = _lowrank(60, (10.0, 5.0, 2.0))
        exact = math.log(11.0) + math.log(6.0) + math.log(3.0)
        hits = 0
        for seed in range(200):
            result = stochastic_lanczos_logdet(op, probes=32, steps=8, seed=2000 + seed)
            hits += abs(result.estimate - exact) <= 2.0 * result.standard_error
        self.assertGreaterEqual(_wilson(hits, 200)[1], 0.92)


#: Results recorded from the module before the two CG options were added; all
#: operators have integer entries, so nothing depends on the C library. The
#: ``converged`` flag of the ``callback`` case was re-recorded as False when a
#: callback stop stopped counting as convergence.
_CG_GOLDEN = {
    "lap30": (
        15,
        "residual_tolerance",
        True,
        "0x1.b9d15ad68e1c1p-50",
        "0x1.4000000000000p-47",
        "0x1.3600000000000p+11",
        "0x1.e000000000000p+3",
        "0x1.e000000000001p+3",
        17,
        16,
        "0x1.46c8bdf53b6c7p+7",
    ),
    "lap30_init": (
        30,
        "residual_tolerance",
        True,
        "0x1.c6688ad34e1b1p-50",
        "0x1.b364e20ee48f5p-42",
        "0x1.3600000000002p+12",
        "0x1.c108421084215p+4",
        "0x1.fef7bdef7bdf2p+4",
        32,
        31,
        "0x1.4171f0d180a1ap+8",
    ),
    # The recursive residual met 1e-15 ||b|| but the true residual is about 88
    # times that bound: since ADR-0440 the default run does not call it success.
    "diag5_tol1e-15": (
        236,
        "true_residual_check",
        False,
        "0x1.436f3149d5c73p-48",
        "0x1.3a3643df1a0adp-41",
        "0x1.0974175dc2873p+0",
        "0x1.0000000000001p+0",
        "0x1.4f8b588e35c9fp-27",
        238,
        237,
        "0x1.89b98349c19d4p+13",
    ),
    "diag5_default": (
        80,
        "max_iterations",
        False,
        "0x1.2f86b0909fcffp+2",
        "0x1.2f86b0909fcdap+2",
        "0x1.a1950fddb387dp-5",
        "0x1.3a6cd1675ca96p-6",
        "0x1.4f8b56fa9e3a7p-27",
        82,
        81,
        "0x1.86b00db60308ep+11",
    ),
    "diag7": (
        340,
        "residual_tolerance",
        True,
        "0x1.fad01c722352cp-33",
        "0x1.f579cfbb90a3ap-33",
        "0x1.02232da123789p+0",
        "0x1.fffffffffffeep-1",
        "0x1.ad7f29abd9aa4p-38",
        342,
        341,
        "0x1.8eeaf770bb069p+17",
    ),
    "indef": (
        1,
        "breakdown",
        False,
        "0x1.2ee73dadc9b58p+1",
        "0x1.2ee73dadc9b58p+1",
        "0x1.999999999999ap+1",
        "0x1.999999999999ap-1",
        "0x1.999999999999ap-1",
        4,
        2,
        "0x1.17739ed6e4dacp+2",
    ),
    "zero": (
        0,
        "zero_rhs",
        True,
        "0x0.0p+0",
        "0x0.0p+0",
        "0x0.0p+0",
        "0x0.0p+0",
        "0x0.0p+0",
        2,
        1,
        "0x0.0p+0",
    ),
    "exact": (
        0,
        "exact",
        True,
        "0x0.0p+0",
        "0x0.0p+0",
        "0x1.4000000000000p+2",
        "0x1.0000000000000p+0",
        "0x1.0000000000000p+0",
        2,
        1,
        "0x0.0p+0",
    ),
    "callback": (
        7,
        "callback",
        False,
        "0x1.8000000000000p+3",
        "0x1.8000000000000p+3",
        "0x1.0300000000000p+11",
        "0x1.e000000000000p+3",
        "0x1.e000000000001p+3",
        9,
        8,
        "0x1.dcd75cb047b85p+6",
    ),
}


def _fingerprint(result: object) -> tuple[object, ...]:
    """Return the compared fields of a CG result, floats as hex strings.

    References:
        [EQ-LINALG-KRY-004].

    """
    r = result  # a KrylovResult
    return (
        r.iterations,  # type: ignore[attr-defined]
        r.stop_reason,  # type: ignore[attr-defined]
        r.converged,  # type: ignore[attr-defined]
        r.residual_norm.hex(),  # type: ignore[attr-defined]
        r.true_residual_norm.hex(),  # type: ignore[attr-defined]
        math.fsum(r.solution).hex(),  # type: ignore[attr-defined]
        r.solution[0].hex(),  # type: ignore[attr-defined]
        r.solution[-1].hex(),  # type: ignore[attr-defined]
        r.counts.forward,  # type: ignore[attr-defined]
        len(r.residual_history),  # type: ignore[attr-defined]
        math.fsum(r.residual_history).hex(),  # type: ignore[attr-defined]
    )


def _cg_cases() -> dict[str, tuple[CallbackOperator, list[float], dict[str, object]]]:
    """Return the operators, right-hand sides and options of the golden cases.

    References:
        [EQ-LINALG-KRY-004].

    """
    n = 40
    d5 = [float((i + 1) ** 5) for i in range(n)]
    d7 = [float((i + 1) ** 7) for i in range(n)]
    return {
        "lap30": (_laplacian(30), [1.0] * 30, {}),
        "lap30_init": (
            _laplacian(30),
            [float(i % 5) for i in range(30)],
            {"initial": [0.5] * 30, "tolerance": 1e-6},
        ),
        "diag5_tol1e-15": (
            _diagonal(d5),
            [1.0] * n,
            {"tolerance": 1e-15, "max_iterations": 800},
        ),
        "diag5_default": (_diagonal(d5), [1.0] * n, {}),
        "diag7": (_diagonal(d7), [1.0] * n, {"max_iterations": 400}),
        "indef": (_diagonal([2.0, 1.0, -1.0, 3.0]), [1.0] * 4, {}),
        "zero": (_laplacian(5), [0.0] * 5, {}),
        "exact": (_laplacian(5), [1.0, 0.0, 0.0, 0.0, 1.0], {"initial": [1.0] * 5}),
        "callback": (
            _laplacian(30),
            [1.0] * 30,
            {"callback": lambda k, x, rn: k >= 7},
        ),
    }


class ConjugateGradientAuditTests(unittest.TestCase):
    """Audit of the stopping test and the curvature check of CG."""

    def test_existing_results_are_bit_identical_to_the_base_module(self) -> None:
        """Default options reproduce the recorded floats exactly."""
        for name, (op, b, options) in _cg_cases().items():
            result = conjugate_gradient(op, b, **options)  # type: ignore[arg-type]
            got = _fingerprint(result)
            want = _CG_GOLDEN[name]
            self.assertEqual(got, want, msg=name)
            explicit = conjugate_gradient(
                op,
                b,
                verify_residual=False,
                raise_on_breakdown=False,
                **options,  # type: ignore[arg-type]
            )
            self.assertEqual(_fingerprint(explicit), got, msg=name)

    def test_manufactured_solution_on_the_laplacian(self) -> None:
        """Residual and forward error obey the condition-number bound."""
        n = 50
        op = _laplacian(n)
        truth = [(j + 1) * (n - j) / n**2 + 0.1 * math.sin(3.0 * j) for j in range(n)]
        b = list(op.matvec(truth))
        bnorm = math.hypot(*b)
        kappa = _laplacian_eigenvalue(n, n) / _laplacian_eigenvalue(n, 1)
        for tolerance in (1e-4, 1e-8, 1e-12):
            result = conjugate_gradient(
                op, b, tolerance=tolerance, verify_residual=True
            )
            self.assertTrue(result.converged)
            relative = result.true_residual_norm / bnorm
            self.assertLessEqual(relative, tolerance)
            if tolerance <= 1e-8:
                # Not an eigenvector: CG needs many iterations.
                self.assertGreater(result.iterations, 20)
            error = math.hypot(
                *(a - t for a, t in zip(result.solution, truth, strict=True))
            )
            # ||e|| <= ||A^-1|| ||r|| and ||b|| <= ||A|| ||x||, so the relative
            # forward error is at most kappa times the relative residual.
            self.assertLessEqual(error / math.hypot(*truth), kappa * (relative + 4e-16))

    def test_recursive_residual_drifts_below_the_true_residual(self) -> None:
        """The default test declares convergence the true residual does not meet."""
        n = 40
        op = _diagonal([float((i + 1) ** 5) for i in range(n)])
        b = [1.0] * n
        bound = 1e-13 * math.sqrt(n)
        plain = conjugate_gradient(op, b, tolerance=1e-13, max_iterations=800)
        self.assertEqual(plain.stop_reason, "residual_tolerance")
        self.assertTrue(plain.converged)
        self.assertLessEqual(plain.residual_norm, bound)
        self.assertGreater(plain.true_residual_norm, bound)
        checked = conjugate_gradient(
            op, b, tolerance=1e-13, max_iterations=800, verify_residual=True
        )
        self.assertEqual(checked.stop_reason, "residual_tolerance")
        self.assertLessEqual(checked.true_residual_norm, bound)
        self.assertEqual(checked.residual_norm, checked.true_residual_norm)
        self.assertGreater(checked.iterations, plain.iterations)
        self.assertGreater(checked.counts.forward, plain.counts.forward)

    def test_unreachable_tolerance_reports_stagnation(self) -> None:
        """Below the attainable accuracy the verified run stops, not converged."""
        n = 40
        op = _diagonal([float((i + 1) ** 5) for i in range(n)])
        result = conjugate_gradient(
            op, [1.0] * n, tolerance=1e-19, max_iterations=2000, verify_residual=True
        )
        self.assertEqual(result.stop_reason, "stagnation")
        self.assertFalse(result.converged)
        self.assertLess(result.iterations, 2000)
        # The iterate returned is the best checked one (relative 3.51e-17 at
        # the earlier check of this recorded run), not the latest.
        self.assertLess(result.true_residual_norm / math.sqrt(n), 3.6e-17)
        self.assertEqual(result.residual_norm, result.true_residual_norm)

    def test_indefinite_operator_is_flagged_and_can_raise(self) -> None:
        """Non-positive curvature stops by default and raises on request."""
        op = _diagonal([2.0, 1.0, -1.0, 3.0])
        plain = conjugate_gradient(op, [1.0] * 4)
        self.assertEqual(plain.stop_reason, "breakdown")
        self.assertFalse(plain.converged)
        with self.assertRaises(ValueError):
            conjugate_gradient(op, [1.0] * 4, raise_on_breakdown=True)
        # A positive-definite system does not raise with the option on.
        ok = conjugate_gradient(_laplacian(8), [1.0] * 8, raise_on_breakdown=True)
        self.assertTrue(ok.converged)

    def test_option_types_are_checked(self) -> None:
        """The two options must be bool."""
        with self.assertRaises(TypeError):
            conjugate_gradient(_laplacian(3), [1.0] * 3, verify_residual=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            conjugate_gradient(_laplacian(3), [1.0] * 3, raise_on_breakdown="yes")  # type: ignore[arg-type]


#: The protocol of ``benchmarks/trace_logdet.py`` written out here.
_LITERAL_PAYLOAD = {
    "cases": [
        {"name": f"{family}-{n}", "family": family, "n": n, "number": 3 * f + k}
        for f, family in enumerate(("diag", "lap", "lowrank"))
        for k, n in enumerate((10, 100, 1000))
    ],
    "bases": {"development": 4000000, "validation": 8000000},
    "block": 10000,
    "s_max": 64,
    "probe_grid": [4, 16, 64],
    "steps": 20,
    "reorthogonalize": False,
    "replicates": {"10": 400, "100": 200, "1000": 60},
    "z_se": 2.0,
    "slack": 1e-12,
    "nominal": 0.95,
    "lowrank_gains": [10.0, 5.0, 2.0],
    "diag": "1 + 9 i / (n - 1)",
    "estimators": ["hutchinson", "slq"],
    "verdict_rule": "wilson upper limit below nominal is below 0.95",
}


def _exact(family: str, n: int) -> tuple[float, float]:
    """Return the exact trace and log-determinant of a benchmark case.

    References:
        Closed forms of the protocol; no registry key.

    """
    if family == "diag":
        return 5.5 * n, math.fsum(math.log(1.0 + 9.0 * i / (n - 1)) for i in range(n))
    if family == "lap":
        # Both the determinant n + 1 and the eigenvalue product agree.
        return 2.0 * n, math.fsum(
            math.log(_laplacian_eigenvalue(n, k)) for k in range(1, n + 1)
        )
    return n + 17.0, math.log(11.0 * 6.0 * 3.0)


class StoredResultTests(unittest.TestCase):
    """The committed validation record is consistent with the protocol."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the stored summary and replicate files.

        References:
            No mathematical equation is evaluated.

        """
        cls.summary = json.loads(
            (RESULTS / "trace-logdet-validation-summary.json").read_text(
                encoding="utf-8"
            )
        )
        cls.replicates = json.loads(
            (RESULTS / "trace-logdet-validation-replicates.json").read_text(
                encoding="utf-8"
            )
        )

    def test_digest_matches_the_literal_payload_and_the_module(self) -> None:
        """The stored digest is that of the literal protocol."""
        text = json.dumps(_LITERAL_PAYLOAD, sort_keys=True)
        expected = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self.assertEqual(bench.protocol_fingerprint(), expected)
        self.assertEqual(self.summary["protocol_sha256"], expected)
        self.assertEqual(self.replicates["protocol_sha256"], expected)
        self.assertEqual(self.summary["partition"], "validation")
        self.assertEqual(self.summary["scale"], 1.0)

    def test_closed_forms_agree_and_seed_blocks_are_disjoint(self) -> None:
        """The determinant ``n + 1`` equals the eigenvalue product; seeds disjoint."""
        for n in (10, 100, 1000):
            self.assertAlmostEqual(_exact("lap", n)[1], math.log(n + 1.0), places=9)
            self.assertEqual(bench.exact_values("lap", n)[0], 2.0 * n)
        bench.assert_disjoint_partitions()
        with self.assertRaises(ValueError):
            bench.seed_block(bench.CASES[0], "validation", bench.BLOCK + 1)

    def test_stored_coverage_and_errors_follow_from_the_columns(self) -> None:
        """Hits, Wilson limits and the root-mean-square error are recomputed."""
        rows = self.summary["cases"]
        self.assertEqual(len(rows), 18)
        for row in rows:
            trace_exact, logdet_exact = _exact(row["family"], row["n"])
            exact = trace_exact if row["estimator"] == "hutchinson" else logdet_exact
            cols = self.replicates["replicates_by_case"][row["case"]][row["estimator"]]
            m = row["replicates"]
            self.assertEqual(m, {10: 400, 100: 200, 1000: 60}[row["n"]])
            for entry in row["by_probes"]:
                key = str(entry["probes"])
                estimates = cols["estimate_by_probes"][key]
                errors = cols["standard_error_by_probes"][key]
                self.assertEqual(len(estimates), m)
                hits = sum(
                    1
                    for e, se in zip(estimates, errors, strict=True)
                    if abs(e - exact) <= 2.0 * se + 1e-12 * abs(exact)
                )
                self.assertAlmostEqual(entry["coverage"], hits / m, places=12)
                lower, upper = _wilson(hits, m)
                self.assertAlmostEqual(entry["coverage_wilson_lower"], lower, places=9)
                self.assertAlmostEqual(entry["coverage_wilson_upper"], upper, places=9)
                verdict = "below 0.95" if upper < 0.95 else "consistent with >= 0.95"
                self.assertEqual(entry["verdict"], verdict)
                rmse = math.sqrt(math.fsum((e - exact) ** 2 for e in estimates) / m)
                self.assertAlmostEqual(entry["rmse"], rmse, delta=1e-9 * max(1.0, rmse))

    def test_stored_replicates_reproduce_from_their_seeds(self) -> None:
        """Rerun replicates of the smallest cases and compare with the file."""
        for name, family in (("lap-10", "lap"), ("lowrank-10", "lowrank")):
            spec = next(c for c in bench.CASES if c.name == name)
            self.assertEqual(spec.family, family)
            for estimator in bench.ESTIMATORS:
                runs = bench.run_replicates(estimator, spec, "validation", 3)
                cols = self.replicates["replicates_by_case"][name][estimator]
                for i, run in enumerate(runs):
                    mean, se = bench.prefix_summary(run.samples, 16)
                    self.assertAlmostEqual(
                        mean,
                        cols["estimate_by_probes"]["16"][i],
                        delta=1e-9 * max(1.0, abs(mean)),
                    )
                    self.assertAlmostEqual(
                        se,
                        cols["standard_error_by_probes"]["16"][i],
                        delta=1e-9 * max(1.0, se),
                    )


if __name__ == "__main__":
    unittest.main()
