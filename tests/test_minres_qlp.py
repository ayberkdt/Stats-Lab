"""Tests for MINRES-QLP on singular symmetric systems (MR-03-12).

Every reference value comes from an independent exact route written in this
file: the pseudo-inverse solution in ``fractions.Fraction`` arithmetic, either
from a rational eigendecomposition (rows of a Hadamard matrix are rational
orthogonal eigenvectors) or from a rank-revealing elimination of the normal
system ``(A^2 + P_N) x = A b`` with ``P_N`` the projector on the null space.
The module under test is never used to make an expected value.
[EQ-LINALG-QLP-001], [EQ-LINALG-KRY-012].
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from linalg_helpers import no_dense_guard

from probstat.linalg import (
    CallbackOperator,
    DenseOperator,
    DiagonalOperator,
    KrylovResult,
    MinresQlpResult,
    minres,
    minres_qlp,
)

# ---------------------------------------------------------------- oracles


def _rref(rows, ncols):
    """Reduced row echelon form of a Fraction matrix; returns (rows, pivots)."""
    m = [list(r) for r in rows]
    pivots = []
    r = 0
    for c in range(ncols):
        piv = next((i for i in range(r, len(m)) if m[i][c] != 0), None)
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        lead = m[r][c]
        m[r] = [v / lead for v in m[r]]
        for i in range(len(m)):
            if i != r and m[i][c] != 0:
                f = m[i][c]
                m[i] = [a - f * b for a, b in zip(m[i], m[r], strict=True)]
        pivots.append(c)
        r += 1
        if r == len(m):
            break
    return m, pivots


def _solve(a, rhs):
    """Solve a nonsingular Fraction system by elimination."""
    n = len(rhs)
    aug = [list(a[i]) + [rhs[i]] for i in range(n)]
    red, piv = _rref(aug, n)
    assert piv == list(range(n))
    return [red[i][n] for i in range(n)]


def null_basis(a):
    """Exact basis of the null space of a Fraction matrix."""
    n = len(a)
    red, piv = _rref(a, n)
    free = [c for c in range(n) if c not in piv]
    basis = []
    for f in free:
        v = [Fraction(0)] * n
        v[f] = Fraction(1)
        for row, c in zip(red, piv, strict=False):
            v[c] = -row[f]
        basis.append(v)
    return basis


def pinv_solve(a, b):
    """Minimum-length least-squares solution ``A^+ b`` of a symmetric ``A``.

    ``x = A^+ b`` is the unique solution of ``(A^2 + P_N) x = A b`` where
    ``P_N`` projects on the null space: applying ``P_N`` to the equation gives
    ``P_N x = 0`` and then ``A^2 x = A b``.
    """
    n = len(b)
    a = [[Fraction(v) for v in row] for row in a]
    b = [Fraction(v) for v in b]
    a2 = [
        [sum(a[i][k] * a[k][j] for k in range(n)) for j in range(n)] for i in range(n)
    ]
    nb = null_basis(a)
    if nb:
        gram = [[sum(u * v for u, v in zip(p, q, strict=True)) for q in nb] for p in nb]
        # P_N = N G^-1 N'
        ginv_cols = [
            _solve(gram, [Fraction(int(i == j)) for i in range(len(nb))])
            for j in range(len(nb))
        ]
        for i in range(n):
            for j in range(n):
                a2[i][j] += sum(
                    nb[p][i] * ginv_cols[q][p] * nb[q][j]
                    for p in range(len(nb))
                    for q in range(len(nb))
                )
    ab = [sum(a[i][k] * b[k] for k in range(n)) for i in range(n)]
    return _solve(a2, ab)


def hadamard4_matrix(spectrum):
    """Rational symmetric matrix ``H diag(d) H' / 4`` with ``H`` Hadamard."""
    h = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    return [
        [
            sum(Fraction(spectrum[k] * h[k][i] * h[k][j], 4) for k in range(4))
            for j in range(4)
        ]
        for i in range(4)
    ]


def hadamard4_pinv(spectrum, b):
    """Eigendecomposition pseudo-inverse: ``sum_{d != 0} (h'b / (4 d)) h``."""
    h = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    x = [Fraction(0)] * 4
    for k in range(4):
        if spectrum[k] == 0:
            continue
        coef = Fraction(sum(h[k][i] * b[i] for i in range(4)), 4 * spectrum[k])
        for i in range(4):
            x[i] += coef * h[k][i]
    return x


def neumann(n):
    """1-D Neumann Laplacian (null space: the constant vector)."""
    a = [[0] * n for _ in range(n)]
    for i in range(n):
        a[i][i] = 2
        if i:
            a[i][i - 1] = -1
        if i < n - 1:
            a[i][i + 1] = -1
    a[0][0] = 1
    a[n - 1][n - 1] = 1
    return a


def fnorm(v):
    """Check: fnorm."""
    return math.sqrt(math.fsum(float(t) ** 2 for t in v))


def dist(x, y):
    """Check: dist."""
    return fnorm([float(p) - float(q) for p, q in zip(x, y, strict=True)])


def op(a):
    """Check: op."""
    return DenseOperator([[float(v) for v in row] for row in a])


def run(a, b, **kw):
    """Check: run."""
    return minres_qlp(op(a), [float(v) for v in b], **kw)


# ---------------------------------------------------------------- oracle self checks


class OracleTests(unittest.TestCase):
    """The exact oracle satisfies the four Penrose-type properties."""

    def test_pinv_properties_on_neumann(self):
        """Check: pinv properties on neumann."""
        a = neumann(5)
        b = [1, 0, 0, 0, 0]
        x = pinv_solve(a, b)
        ones = [Fraction(1)] * 5
        self.assertEqual(sum(x), 0)  # orthogonal to the null space
        res = [bi - sum(a[i][k] * x[k] for k in range(5)) for i, bi in enumerate(b)]
        self.assertEqual(sum(res), sum(Fraction(v) for v in b))  # r has the null part
        ar = [sum(a[i][k] * res[k] for k in range(5)) for i in range(5)]
        self.assertEqual(ar, [0] * 5)  # A r = 0: least squares
        self.assertEqual(sum(ones), 5)

    def test_two_oracles_agree_on_hadamard_matrices(self):
        """Check: two oracles agree on hadamard matrices."""
        for spectrum in ((3, -2, 1, 0), (2, 0, 0, -1), (5, 1, -1, 2)):
            a = hadamard4_matrix(spectrum)
            for b in ([1, 2, 3, 5], [1, 1, 1, 1], [0, 0, 1, 0]):
                self.assertEqual(pinv_solve(a, b), hadamard4_pinv(spectrum, b))


# ---------------------------------------------------------------- fixtures


class DiagonalFixtureTests(unittest.TestCase):
    """MI fixture ``diag(1, 2, 0)``, ``b`` in and outside the range."""

    A = [[1, 0, 0], [0, 2, 0], [0, 0, 0]]

    def test_b_in_range(self):
        """Check: b in range."""
        b = [1, 1, 0]
        r = run(self.A, b)
        expected = pinv_solve(self.A, b)
        self.assertEqual(expected, [1, Fraction(1, 2), 0])
        self.assertLess(dist(r.solution, expected), 1e-12)
        self.assertEqual(r.stop_reason, "residual_tolerance")
        self.assertTrue(r.converged)
        self.assertEqual(r.status, "converged")
        self.assertLess(r.true_residual_norm, 1e-12)

    def test_b_outside_range(self):
        """Check: b outside range."""
        b = [1, 1, 1]
        r = run(self.A, b)
        expected = pinv_solve(self.A, b)
        self.assertEqual(expected, [1, Fraction(1, 2), 0])
        self.assertLess(dist(r.solution, expected), 1e-12)
        self.assertEqual(r.stop_reason, "normal_tolerance")
        self.assertTrue(r.converged)
        self.assertTrue(r.rank_deficient)
        # residual is the null component of b, ||A r|| = 0
        self.assertAlmostEqual(r.true_residual_norm, 1.0, places=12)
        self.assertLess(r.normal_residual_norm, 1e-12)

    def test_plain_minres_contrast_on_diagonal_incompatible(self):
        """Check: plain minres contrast on diagonal incompatible."""
        b = [1.0, 1.0, 1.0]
        plain = minres(op(self.A), b, symmetry_tolerance=None)
        expected = pinv_solve(self.A, b)
        # The plain method stops with a breakdown and a solution that is not
        # the minimum-length one: its third component is 3/2, not 0.
        self.assertFalse(plain.converged)
        self.assertGreater(dist(plain.solution, expected), 1.0)


class NeumannFixtureTests(unittest.TestCase):
    """Singular 1-D Neumann Laplacian, compatible and incompatible data."""

    def test_compatible(self):
        """Check: compatible."""
        for n in (4, 5, 6, 8):
            a = neumann(n)
            b = [1] + [0] * (n - 2) + [-1]  # sums to zero: compatible
            r = run(a, b)
            expected = pinv_solve(a, b)
            self.assertLess(dist(r.solution, expected), 1e-10, n)
            self.assertTrue(r.converged)
            self.assertEqual(r.stop_reason, "residual_tolerance")
            self.assertAlmostEqual(math.fsum(r.solution), 0.0, places=10)

    def test_incompatible(self):
        """Check: incompatible."""
        for n in (4, 5, 6, 8):
            a = neumann(n)
            b = [1] + [0] * (n - 1)  # sum 1: incompatible
            r = run(a, b)
            expected = pinv_solve(a, b)
            self.assertLess(dist(r.solution, expected), 1e-10, n)
            self.assertEqual(r.stop_reason, "normal_tolerance")
            self.assertTrue(r.converged)
            # the residual of the least-squares solution is (1/n) * ones
            self.assertAlmostEqual(r.true_residual_norm, 1.0 / math.sqrt(n), places=10)
            self.assertLess(r.normal_residual_norm, 1e-10)
            self.assertAlmostEqual(math.fsum(r.solution), 0.0, places=10)

    def test_plain_minres_is_not_minimum_length_when_incompatible(self):
        """Documented contrast with a margin.

        The plain solver's iterate is far from the minimum-length
        least-squares solution and it does not report convergence; MINRES-QLP
        is within 1e-10 of it.
        """
        for n in (4, 6):
            a = neumann(n)
            b = [1.0] + [0.0] * (n - 1)
            expected = pinv_solve(a, b)
            plain = minres(op(a), b, max_iterations=2 * n, symmetry_tolerance=None)
            qlp = run(a, b)
            self.assertGreater(dist(plain.solution, expected), 1.0)
            self.assertFalse(plain.converged)
            self.assertLess(dist(qlp.solution, expected), 1e-10)
            self.assertTrue(qlp.converged)

    def test_matrix_free_no_dense_storage(self):
        """Check: matrix free no dense storage."""
        n = 30
        a = neumann(n)

        def action(v):
            """Check: action."""
            out = [2.0 * t for t in v]
            for i in range(n - 1):
                out[i] -= v[i + 1]
                out[i + 1] -= v[i]
            out[0] -= v[0]
            out[n - 1] -= v[n - 1]
            return out

        operator = CallbackOperator((n, n), action, action)
        b = [1.0] + [0.0] * (n - 2) + [-1.0]
        with no_dense_guard():
            r = minres_qlp(operator, b)
        self.assertTrue(r.converged, r.stop_reason)
        self.assertLess(r.true_residual_norm, 1e-8)
        self.assertEqual(r.counts.transpose, 0)
        # forward products: 2 symmetry probes, one per iteration, the true
        # residual and the final A r check
        self.assertEqual(r.counts.forward, r.iterations + 4)
        _ = a


class HadamardSpectrumTests(unittest.TestCase):
    """Rational eigenvectors: rank 4, 3, 2, 1, indefinite, and null data."""

    def test_spectra(self):
        """Check: spectra."""
        cases = [
            ((3, -2, 1, 0), [1, 2, 3, 5]),
            ((3, -2, 1, 0), [4, 0, 0, 0]),
            ((2, 0, 0, -1), [1, 1, 1, 1]),
            ((2, 0, 0, -1), [3, 1, 3, 1]),
            ((5, 1, -1, 2), [1, 2, 3, 5]),
            ((0, 0, 0, 7), [1, -1, 1, -1]),
            ((0, 4, 0, 0), [1, 1, 1, 1]),
        ]
        for spectrum, b in cases:
            a = hadamard4_matrix(spectrum)
            r = run(a, b)
            expected = hadamard4_pinv(spectrum, b)
            self.assertLess(
                dist(r.solution, expected), 1e-10, (spectrum, b, r.stop_reason)
            )
            self.assertTrue(r.converged, (spectrum, b, r.stop_reason))
            # the result agrees with the second exact route as well
            self.assertEqual(pinv_solve(a, b), expected)


class NonsingularAgreementTests(unittest.TestCase):
    """On a nonsingular system the result agrees with ``linalg.minres``."""

    A = [[4, 1, 0, 2], [1, -3, 1, 0], [0, 1, 2, 1], [2, 0, 1, 5]]

    def test_matches_minres_and_exact_solution(self):
        """Check: matches minres and exact solution."""
        b = [1.0, 2.0, 3.0, 4.0]
        qlp = run(self.A, b)
        plain = minres(op(self.A), b, tolerance=1e-12)
        expected = _solve(
            [[Fraction(v) for v in row] for row in self.A], [Fraction(v) for v in b]
        )
        self.assertTrue(qlp.converged and plain.converged)
        self.assertLess(dist(qlp.solution, plain.solution), 1e-9)
        self.assertLess(dist(qlp.solution, expected), 1e-10)
        self.assertFalse(qlp.rank_deficient)
        self.assertLessEqual(qlp.iterations, 4)

    def test_norm_and_condition_estimates(self):
        """Check: norm and condition estimates."""
        b = [1.0, 2.0, 3.0, 4.0]
        r = run(self.A, b)
        frob = math.sqrt(sum(v * v for row in self.A for v in row))
        self.assertGreater(r.operator_norm_estimate, 0.0)
        self.assertLessEqual(r.operator_norm_estimate, frob * (1 + 1e-12))
        self.assertGreaterEqual(r.condition_estimate, 1.0)
        self.assertTrue(math.isfinite(r.condition_estimate))

    def test_diagonal_ill_conditioned_switch_iteration(self):
        """Check: diagonal ill conditioned switch iteration."""
        d = [1.0, 1e-3, 1e-6, 2.0, 3.0]
        operator = DiagonalOperator(d)
        r = minres_qlp(operator, [1.0] * 5, transfer_condition=1e3)
        self.assertTrue(r.converged)
        self.assertIsNotNone(r.qlp_switch_iteration)
        self.assertLessEqual(r.qlp_switch_iteration, r.iterations)
        none = minres_qlp(operator, [1.0] * 5, transfer_condition=1e30)
        self.assertIsNone(none.qlp_switch_iteration)


class PreconditionerTests(unittest.TestCase):
    """Section 7 of the paper: preconditioning loses the minimum length."""

    def test_nonsingular_spd_preconditioner(self):
        """Check: nonsingular spd preconditioner."""
        a = [[4, 1, 0], [1, 3, 1], [0, 1, 2]]
        b = [1.0, 2.0, 3.0]
        expected = _solve(
            [[Fraction(v) for v in row] for row in a], [Fraction(v) for v in b]
        )
        pre = DiagonalOperator([1 / 4, 1 / 3, 1 / 2])
        r = minres_qlp(op(a), b, preconditioner=pre)
        self.assertTrue(r.converged)
        self.assertLess(dist(r.solution, expected), 1e-10)
        self.assertGreater(r.preconditioner_applications, 0)
        self.assertEqual(minres_qlp(op(a), b).preconditioner_applications, 0)

    def test_singular_compatible_not_minimum_length(self):
        """Check: singular compatible not minimum length."""
        # Example 7.1 of the paper (matrix and data as printed there): rank 3,
        # compatible, minimum-length solution (2, 4, 3, 2); the rank and the
        # solution are recomputed here in exact arithmetic.
        a = [[1, 1, 0, 0], [1, 1, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]]
        b = [6.0, 9.0, 6.0, 3.0]
        self.assertEqual(len(null_basis([[Fraction(v) for v in r] for r in a])), 1)
        expected = pinv_solve(a, b)
        self.assertEqual(expected, [2, 4, 3, 2])
        plain = run(a, b)
        self.assertLess(dist(plain.solution, expected), 1e-10)
        # M^-1 = diag(4, 1, 1, 1): a solution of A x = b, in the M-norm
        # minimum-length sense, but not the Euclidean minimum-length one.
        pre = DiagonalOperator([4.0, 1.0, 1.0, 1.0])
        scaled = minres_qlp(op(a), b, preconditioner=pre)
        self.assertLess(scaled.true_residual_norm, 1e-8)
        self.assertGreater(dist(scaled.solution, expected), 0.1)


class StatusAndRefusalTests(unittest.TestCase):
    """Vocabulary, refusals and failure handling."""

    def test_zero_rhs(self):
        """Check: zero rhs."""
        r = run([[1, 0], [0, 0]], [0, 0])
        self.assertEqual(r.stop_reason, "zero_rhs")
        self.assertEqual(r.solution, (0.0, 0.0))
        self.assertTrue(r.converged)

    def test_result_type_and_method(self):
        """Check: result type and method."""
        r = run([[2, 0], [0, 1]], [1, 1])
        self.assertIsInstance(r, MinresQlpResult)
        self.assertIsInstance(r, KrylovResult)
        self.assertEqual(r.method, "minres_qlp")

    def test_callback_stop_is_not_converged(self):
        """Check: callback stop is not converged."""
        a = neumann(8)
        r = run(a, [1] + [0] * 7, callback=lambda k, x, rn: k >= 2)
        self.assertEqual(r.stop_reason, "callback")
        self.assertFalse(r.converged)
        self.assertEqual(r.status, "cancelled")
        self.assertEqual(r.iterations, 2)

    def test_max_iterations_is_not_converged(self):
        """Check: max iterations is not converged."""
        r = run(neumann(8), [1] + [0] * 7, max_iterations=2)
        self.assertEqual(r.stop_reason, "max_iterations")
        self.assertFalse(r.converged)
        self.assertEqual(r.status, "max_iterations")

    def test_unknown_reason_never_succeeds(self):
        """Check: unknown reason never succeeds."""
        r = run([[2, 0], [0, 1]], [1, 1])
        fake = MinresQlpResult(
            **{f: getattr(r, f) for f in r.__dataclass_fields__ if f != "stop_reason"},
            stop_reason="something_new",
        )
        self.assertEqual(fake.status, "unsupported")

    def test_nonsymmetric_operator_refused(self):
        """Check: nonsymmetric operator refused."""
        with self.assertRaises(ValueError):
            minres_qlp(op([[1, 2], [0, 1]]), [1.0, 1.0])

    def test_argument_refusals(self):
        """Check: argument refusals."""
        a = op([[2, 0], [0, 1]])
        with self.assertRaises(ValueError):
            minres_qlp(a, [1.0])
        with self.assertRaises(ValueError):
            minres_qlp(a, [1.0, 1.0], tolerance=-1.0)
        with self.assertRaises(ValueError):
            minres_qlp(a, [1.0, 1.0], max_iterations=0)
        with self.assertRaises(ValueError):
            minres_qlp(op([[1, 0, 0], [0, 1, 0]]), [1.0, 1.0])
        with self.assertRaises(ValueError):
            minres_qlp(a, [1.0, 1.0], preconditioner=DiagonalOperator([1.0]))

    def test_nan_callback_never_succeeds(self):
        """Check: nan callback never succeeds."""

        def bad(v):
            """Check: bad."""
            return [math.nan for _ in v]

        operator = CallbackOperator((2, 2), bad, bad)
        with self.assertRaises(ValueError):
            minres_qlp(operator, [1.0, 1.0], symmetry_tolerance=None)

    def test_indefinite_preconditioner_breakdown(self):
        """Check: indefinite preconditioner breakdown."""
        pre = DiagonalOperator([1.0, -1.0])
        r = minres_qlp(
            op([[2, 0], [0, 1]]),
            [1.0, 1.0],
            preconditioner=pre,
            symmetry_tolerance=None,
        )
        self.assertFalse(r.converged)
        self.assertEqual(r.status, "breakdown")


if __name__ == "__main__":
    unittest.main()
