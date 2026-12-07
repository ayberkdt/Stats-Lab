"""Scale invariance of ``symmetric_eigen`` and ``parseval_residual``.

References are closed forms (``2 - 2 cos(k pi / 5)`` for the second-difference
matrix, ``[1, 3]`` for ``[[2, 1], [1, 2]]``) or 50-digit mpmath eigen
decompositions of the exact float entries. A power-of-two multiple of a matrix
has the eigenvalues multiplied by the same power of two and identical
eigenvectors; the spectrum of the signal ``s x`` has the energy ``s^2`` times
that of ``x``.
"""

from __future__ import annotations

import math
import unittest

from uncertis.measurement.signal import signal as _signal
from uncertis.measurement.signal.signal import dft, parseval_residual
from uncertis.numerics.linalg import symmetric_eigen
from uncertis.uq.bayesian.correlated import gaussian_joint_posterior
from uncertis.uq.sparse_grid.correlated import correlated_sparse_grid_rule

try:
    import mpmath as mp
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

_REFERENCE_DIGITS = 50


def setUpModule() -> None:
    """Set the reference precision again when the tests of this module start.

    The precision is one setting of the process, and a module that ran
    earlier may have changed it since this one was imported.
    """
    mp.mp.dps = _REFERENCE_DIGITS


mp.mp.dps = _REFERENCE_DIGITS

_TOL = 1e-13
_POWERS = tuple(10.0**k for k in range(-300, 301, 25)) + (1e-300, 1e300)
_SUBNORMAL = 5e-324 * 2**10
_GRID = 5e-324 * 4  # a few units of the subnormal grid: results cannot be finer


def _scaled(rows, s):
    """Return the matrix ``s * rows`` as a tuple of float tuples."""
    return tuple(tuple(s * v for v in row) for row in rows)


def _graded():
    """Return a 4x4 symmetric matrix with a graded diagonal."""
    d = (1.0, 1e-2, 1e-4, 1e-6)
    return tuple(
        tuple(d[i] if i == j else 0.3 * math.sqrt(d[i] * d[j]) for j in range(4))
        for i in range(4)
    )


_TWO = ((2.0, 1.0), (1.0, 2.0))
_SECOND_DIFFERENCE = tuple(
    tuple(2.0 if i == j else (-1.0 if abs(i - j) == 1 else 0.0) for j in range(4))
    for i in range(4)
)


def _mp_eigen(matrix):
    """Return sorted 50-digit eigenvalues of the exact float entries."""
    values = mp.eigsy(mp.matrix([[mp.mpf(v) for v in row] for row in matrix]))[0]
    return sorted(values[i] for i in range(len(matrix)))


def _check(case, matrix, reference, relative_to_largest):
    """Assert eigenvalues, residuals and orthonormality of one solve."""
    values, vectors = symmetric_eigen(matrix)
    n = len(matrix)
    top = max(abs(r) for r in reference)
    for got, ref in zip(values, reference, strict=True):
        denominator = top if relative_to_largest else abs(ref)
        case.assertLessEqual(abs(mp.mpf(got) - ref), max(_TOL * denominator, _GRID))
    a = mp.matrix([[mp.mpf(v) for v in row] for row in matrix])
    norm = mp.sqrt(sum(a[i, j] ** 2 for i in range(n) for j in range(n)))
    for k in range(n):
        v = mp.matrix([mp.mpf(vectors[i][k]) for i in range(n)])
        r = a * v - mp.mpf(values[k]) * v
        case.assertLessEqual(mp.norm(r), max(_TOL * norm, _GRID))
        for m in range(n):
            dot = sum(mp.mpf(vectors[i][k]) * mp.mpf(vectors[i][m]) for i in range(n))
            case.assertLessEqual(abs(dot - (1 if k == m else 0)), _TOL)


class SymmetricEigenScaleTests(unittest.TestCase):
    """Eigenpairs are correct at every scale of the matrix."""

    def test_two_by_two_closed_form(self):
        """``s [[2, 1], [1, 2]]`` has eigenvalues ``s`` and ``3 s``."""
        for s in _POWERS + (_SUBNORMAL,):
            with self.subTest(s=s):
                values, _ = symmetric_eigen(_scaled(_TWO, s))
                self.assertAlmostEqual(values[0] / s, 1.0, delta=_TOL)
                self.assertAlmostEqual(values[1] / s, 3.0, delta=3 * _TOL)

    def test_second_difference_closed_form(self):
        """Eigenvalues ``s (2 - 2 cos(k pi / 5))`` and eigenpair residuals."""
        for s in _POWERS + (_SUBNORMAL,):
            with self.subTest(s=s):
                reference = [
                    mp.mpf(s) * (2 - 2 * mp.cos(k * mp.pi / 5)) for k in range(1, 5)
                ]
                _check(self, _scaled(_SECOND_DIFFERENCE, s), reference, False)

    def test_two_by_two_eigenpairs(self):
        """Residual and orthonormality for the 2x2 matrix at every scale."""
        for s in _POWERS + (_SUBNORMAL,):
            with self.subTest(s=s):
                matrix = _scaled(_TWO, s)
                _check(self, matrix, _mp_eigen(matrix), False)

    def test_graded_matrix(self):
        """A graded matrix is accurate relative to its largest eigenvalue."""
        for s in _POWERS + (_SUBNORMAL,):
            with self.subTest(s=s):
                matrix = _scaled(_graded(), s)
                _check(self, matrix, _mp_eigen(matrix), True)

    def test_scaling_equivariance_is_bitwise(self):
        """``(2^k A)`` has eigenvalues ``2^k`` times those of ``A``, same vectors."""
        a = (
            (4.0, 1.0, 0.5, 0.1),
            (1.0, 3.0, 0.25, 0.2),
            (0.5, 0.25, 2.0, 0.3),
            (0.1, 0.2, 0.3, 1.0),
        )
        base_values, base_vectors = symmetric_eigen(a)
        for k in (-900, -500, 0, 500, 900):
            with self.subTest(k=k):
                values, vectors = symmetric_eigen(
                    tuple(tuple(math.ldexp(v, k) for v in row) for row in a)
                )
                self.assertEqual(values, tuple(math.ldexp(v, k) for v in base_values))
                self.assertEqual(vectors, base_vectors)

    def test_zero_and_one_by_one(self):
        """The zero matrix gives zeros and the identity; a 1x1 matrix is itself."""
        values, vectors = symmetric_eigen(((0.0, 0.0), (0.0, 0.0)))
        self.assertEqual(values, (0.0, 0.0))
        self.assertEqual(vectors, ((1.0, 0.0), (0.0, 1.0)))
        for x in (3.5e-310, -2.0, 1e300):
            values, vectors = symmetric_eigen(((x,),))
            self.assertEqual(values, (x,))
            self.assertEqual(vectors, ((1.0,),))

    def test_non_finite_is_refused(self):
        """NaN and infinity raise ``ValueError``."""
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                symmetric_eigen(((1.0, bad), (bad, 1.0)))

    def test_eigenvalue_overflow_is_a_value_error(self):
        """An eigenvalue above the float range is refused, not returned as inf."""
        m = 1.7e308
        with self.assertRaises(ValueError) as caught:
            symmetric_eigen(((m, m), (m, m)))
        self.assertNotIsInstance(caught.exception, OverflowError)
        self.assertIn("overflow", str(caught.exception))
        values, _ = symmetric_eigen(((m, 0.0), (0.0, m)))
        self.assertEqual(values, (m, m))

    def test_sparse_grid_rule_with_huge_standard_deviation(self):
        """The ``sqrt`` factor rule reproduces a covariance of order 1e200."""
        corr = [[1, 0.5, 0.2], [0.5, 1, 0.3], [0.2, 0.3, 1]]
        means = [1.0, -2.0, 3.0]
        joint = gaussian_joint_posterior(
            means, uncertainties=[1e100, 2e100, 0.5e100], correlation=corr
        )
        rule = correlated_sparse_grid_rule(joint, 3, "sqrt")
        cov = joint.covariance
        top = max(abs(v) for row in cov for v in row)
        for i in range(3):
            for j in range(3):
                got = math.fsum(
                    w * (x[i] - means[i]) * (x[j] - means[j])
                    for x, w in zip(rule.nodes, rule.weights, strict=True)
                )
                self.assertLessEqual(abs(got - cov[i][j]) / top, 1e-12)


class ParsevalScaleTests(unittest.TestCase):
    """The Parseval residual is meaningful at every signal scale."""

    _X = (1.0, -2.0, 3.0, 0.5, 0.7, -1.1, 2.3, 0.1)

    def _relative(self, x):
        """Return the relative residual from the scaled computation."""
        residual, energy, _ = _signal._parseval_scaled(x)
        return residual / energy

    def test_relative_residual_is_scale_free(self):
        """``s x`` gives the residual of ``x`` for ``s`` from 1e-300 to 1e300."""
        base = self._relative(self._X)
        self.assertLess(abs(base), 1e-15)
        for s in (1e-300, 1e-160, 1.0, 1e150, 1e300):
            with self.subTest(s=s):
                got = self._relative([s * v for v in self._X])
                self.assertLessEqual(abs(got - base), 1e-12)

    def test_wrong_spectrum_is_detected_at_every_scale(self):
        """Negative control: one doubled bin gives a clearly non-zero residual."""
        for s in (1e-300, 1e-160, 1.0, 1e150, 1e300):
            with self.subTest(s=s):
                x = [s * v for v in self._X]
                spectrum = list(dft(x))
                spectrum[1] *= 2.0
                spectrum[-1] = spectrum[1].conjugate()
                residual, energy, _ = _signal._parseval_scaled(x, spectrum=spectrum)
                self.assertGreater(abs(residual / energy), 1e-3)

    def test_public_residual_where_energy_is_representable(self):
        """The absolute residual is the scaled one times ``s^2``."""
        base = parseval_residual(self._X)
        self.assertLess(abs(base), 1e-13)
        got = parseval_residual([1e150 * v for v in self._X])
        self.assertLessEqual(abs(got), 1e-13 * 1e300 * sum(v * v for v in self._X))

    def test_public_residual_refuses_unrepresentable_energy(self):
        """No zero is returned when the energy underflows or overflows."""
        for s in (1e-300, 1e-160, 1e300):
            with self.subTest(s=s), self.assertRaises(ValueError) as caught:
                parseval_residual([s * v for v in self._X])
            self.assertIn("representable", str(caught.exception))

    def test_zero_signal_and_non_finite(self):
        """A zero signal has residual zero; non-finite input is refused."""
        self.assertEqual(parseval_residual([0.0, 0.0, 0.0]), 0.0)
        for bad in (math.nan, math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parseval_residual([1.0, bad])


if __name__ == "__main__":
    unittest.main()
