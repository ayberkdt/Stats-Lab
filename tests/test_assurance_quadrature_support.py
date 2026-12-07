"""Support evidence of the error-controlled quadrature rules.

An integrand that is exactly zero at every sampled node has an estimate of
zero with a zero error estimate, which satisfies ``error <= max(0, 0)``
vacuously. These tests require that such a run is not reported as converged
under a pure relative tolerance, that ``nonzero_samples`` exposes the lack of
mass, and that ordinary integrals keep their converged status and accuracy.
References are closed forms or mpmath at 50 digits.
"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable

from uncertis.numerics.quadrature.gauss_kronrod import gauss_kronrod
from uncertis.numerics.quadrature.integration import integrate
from uncertis.numerics.quadrature.result import IntegrationResult
from uncertis.numerics.quadrature.transforms import (
    exp_sinh,
    sinh_sinh,
    tanh_sinh_interval,
)

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

_REFERENCE_DIGITS = 50


def setUpModule() -> None:
    """Set the reference precision again when the tests of this module start.

    The precision is one setting of the process, and a module that ran
    earlier may have changed it since this one was imported.
    """
    mpmath.mp.dps = _REFERENCE_DIGITS


mpmath.mp.dps = _REFERENCE_DIGITS

_METHODS = ("auto", "double-exponential", "gauss-kronrod")
_SQRT_PI = math.sqrt(math.pi)


def _gaussian(centre: float, width: float) -> Callable[[float], float]:
    """Return ``exp(-((x - centre)/width)^2)``."""

    def function(x: float) -> float:
        return math.exp(-(((x - centre) / width) ** 2))

    return function


def _gaussian_integral(
    centre: float, width: float, lower: float, upper: float
) -> float:
    """Return the exact integral of the Gaussian bump over ``[lower, upper]``."""
    c = mpmath.mpf(centre)
    w = mpmath.mpf(width)
    hi = mpmath.inf if upper == math.inf else mpmath.mpf(upper)
    lo = -mpmath.inf if lower == -math.inf else mpmath.mpf(lower)
    upper_part = mpmath.erf((hi - c) / w) if hi != mpmath.inf else mpmath.mpf(1)
    lower_part = mpmath.erf((lo - c) / w) if lo != -mpmath.inf else mpmath.mpf(-1)
    return float(w * mpmath.sqrt(mpmath.pi) / 2 * (upper_part - lower_part))


class AllZeroSamplesTest(unittest.TestCase):
    """A run that saw no mass is not a certificate under ``abs_tol = 0``."""

    def assert_unsupported(self, result: IntegrationResult) -> None:
        """Require a non-converged result that saw no non-zero sample."""
        self.assertFalse(result.converged)
        self.assertEqual(result.nonzero_samples, 0)

    def test_narrow_peak_between_nodes(self) -> None:
        """A peak of width 1e-4 at 0.3 is either found or not certified."""
        function = _gaussian(0.3, 1e-4)
        for method in _METHODS:
            with self.subTest(method=method):
                result = integrate(function, 0.0, 1.0, method=method)
                if result.nonzero_samples == 0:
                    self.assertFalse(result.converged)
                    self.assertEqual(result.value, 0.0)
                else:
                    exact = _SQRT_PI * 1e-4
                    self.assertTrue(
                        not result.converged
                        or abs(result.value - exact)
                        <= max(result.error_estimate, 1e-8 * exact)
                    )

    def test_peak_far_on_half_line(self) -> None:
        """A unit-width peak at 1e4 on a half-line is not certified when unseen."""
        result = integrate(
            lambda x: math.exp(-((x - 1e4) ** 2)), 0.0, math.inf, method="auto"
        )
        self.assertFalse(result.converged)
        for method in ("double-exponential", "gauss-kronrod"):
            with self.subTest(method=method):
                single = integrate(
                    lambda x: math.exp(-((x - 1e4) ** 2)),
                    0.0,
                    math.inf,
                    method=method,
                )
                self.assertTrue(
                    not single.converged or abs(single.value - _SQRT_PI) < 1e-6
                )
                if single.nonzero_samples == 0:
                    self.assertFalse(single.converged)

    def test_peak_far_on_whole_line(self) -> None:
        """A unit-width peak at 1e3 on the line is not certified when unseen."""
        for method in _METHODS:
            with self.subTest(method=method):
                result = integrate(
                    lambda x: math.exp(-((x - 1e3) ** 2)),
                    -math.inf,
                    math.inf,
                    method=method,
                )
                self.assertTrue(
                    not result.converged or abs(result.value - _SQRT_PI) < 1e-6
                )
                if result.nonzero_samples == 0:
                    self.assertFalse(result.converged)

    def test_huge_range_exponential(self) -> None:
        """exp(-x) on [0, 1e308] is not certified when every node is zero."""
        for method in ("auto", "gauss-kronrod"):
            with self.subTest(method=method):
                result = integrate(lambda x: math.exp(-x), 0.0, 1e308, method=method)
                self.assertTrue(not result.converged or abs(result.value - 1.0) < 1e-6)
                if result.nonzero_samples == 0:
                    self.assertFalse(result.converged)

    def test_gauss_kronrod_alone_on_narrow_peak(self) -> None:
        """Gauss-Kronrod on a peak of width 1e-3 at 0.9 is right or not certified."""
        function = _gaussian(0.9, 1e-3)
        exact = _SQRT_PI * 1e-3
        result = gauss_kronrod(function, 0.0, 1.0)
        self.assertTrue(
            not result.converged
            or abs(result.value - exact) <= max(result.error_estimate, 1e-8 * exact)
        )
        if result.nonzero_samples == 0:
            self.assertFalse(result.converged)

    def test_zero_peak_counts_for_every_rule(self) -> None:
        """Every rule reports zero non-zero samples and no convergence."""

        def peak_unseen(x: float) -> float:
            return math.exp(-(((x - 1e4) / 1e-3) ** 2))

        self.assert_unsupported(gauss_kronrod(peak_unseen, 0.0, 1.0))
        self.assert_unsupported(tanh_sinh_interval(peak_unseen, 0.0, 1.0))
        self.assert_unsupported(exp_sinh(peak_unseen, 0.0, math.inf))
        self.assert_unsupported(sinh_sinh(lambda x: 0.0))

    def test_unseen_peak_with_absolute_tolerance_converges(self) -> None:
        """With abs_tol > 0 an all-zero run converges and reports no support."""

        def peak_unseen(x: float) -> float:
            return math.exp(-(((x - 0.3) / 1e-30) ** 2))

        for method in _METHODS:
            with self.subTest(method=method):
                result = integrate(peak_unseen, 0.0, 1.0, method=method, abs_tol=1e-3)
                self.assertTrue(result.converged)
                self.assertEqual(result.nonzero_samples, 0)

    def test_identically_zero_integrand(self) -> None:
        """The zero integrand converges only with a positive absolute tolerance."""
        for method in _METHODS:
            with self.subTest(method=method):
                bare = integrate(lambda x: 0.0, 0.0, 1.0, method=method)
                self.assertFalse(bare.converged)
                self.assertEqual(bare.value, 0.0)
                self.assertEqual(bare.nonzero_samples, 0)
                scaled = integrate(
                    lambda x: 0.0, 0.0, 1.0, method=method, abs_tol=1e-12
                )
                self.assertTrue(scaled.converged)
                self.assertEqual(scaled.nonzero_samples, 0)


class RegularIntegralTest(unittest.TestCase):
    """Ordinary integrals stay converged, accurate and supported."""

    def check(
        self,
        function: Callable[[float], float],
        lower: float,
        upper: float,
        exact: float,
    ) -> None:
        """Require converged, positive support and a value near ``exact``."""
        for method in _METHODS:
            with self.subTest(method=method):
                result = integrate(function, lower, upper, method=method)
                self.assertTrue(result.converged)
                self.assertGreater(result.nonzero_samples, 0)
                self.assertLessEqual(result.nonzero_samples, result.evaluations)
                self.assertAlmostEqual(result.value / exact, 1.0, delta=1e-8)

    def test_exponential_on_unit_interval(self) -> None:
        """The integral of exp over [0, 1] is e - 1."""
        self.check(math.exp, 0.0, 1.0, math.e - 1.0)

    def test_inverse_square_root(self) -> None:
        """The integral of x^-1/2 over [0, 1] is 2."""
        self.check(lambda x: x**-0.5, 0.0, 1.0, 2.0)

    def test_exponential_on_half_line(self) -> None:
        """The integral of exp(-x) over [0, inf) is 1."""
        self.check(lambda x: math.exp(-x), 0.0, math.inf, 1.0)

    def test_gaussian_on_line(self) -> None:
        """The integral of exp(-x^2) over the line is sqrt(pi)."""
        self.check(lambda x: math.exp(-x * x), -math.inf, math.inf, _SQRT_PI)

    def test_cauchy_on_line(self) -> None:
        """The integral of 1/(1 + x^2) over the line is pi."""
        self.check(lambda x: 1.0 / (1.0 + x * x), -math.inf, math.inf, math.pi)

    def test_narrow_peak_found_by_auto(self) -> None:
        """The auto rule resolves a peak of width 1e-3 at 0.9 within its estimate."""
        result = integrate(_gaussian(0.9, 1e-3), 0.0, 1.0, method="auto")
        exact = _gaussian_integral(0.9, 1e-3, 0.0, 1.0)
        self.assertGreater(result.nonzero_samples, 0)
        self.assertLessEqual(
            abs(result.value - exact), max(result.error_estimate, 1e-8 * exact)
        )
        self.assertAlmostEqual(result.value, 1.7724538509e-3, delta=1e-12)


class BlindBranchTest(unittest.TestCase):
    """The auto rule does not prefer a double-exponential value without digits."""

    def test_logarithmic_endpoint_with_sentinel(self) -> None:
        """log(1 - x) with a sentinel at x = 1 gives about -1 and is not converged."""

        def function(x: float) -> float:
            return math.log(1.0 - x) if x < 1.0 else -1e300

        result = integrate(function, 0.0, 1.0, method="auto")
        self.assertFalse(result.converged)
        self.assertAlmostEqual(result.value, -1.0, delta=1e-6)


class PeakSweepTest(unittest.TestCase):
    """No narrow Gaussian is certified with a true error above its estimate."""

    def test_sweep(self) -> None:
        """No Gaussian bump is certified with a true error above its estimate."""
        widths = (1e-1, 1e-2, 1e-3, 3e-4, 1e-4, 1e-5)
        centres = (0.0, 0.1, 0.3, 0.5, 0.9, 1.0)
        for width in widths:
            for centre in centres:
                exact = _gaussian_integral(centre, width, 0.0, 1.0)
                function = _gaussian(centre, width)
                for method in _METHODS:
                    result = integrate(function, 0.0, 1.0, method=method)
                    if not result.converged:
                        continue
                    allowed = max(result.error_estimate, 1e-8 * exact)
                    with self.subTest(width=width, centre=centre, method=method):
                        self.assertLessEqual(abs(result.value - exact), allowed)


if __name__ == "__main__":
    unittest.main()
