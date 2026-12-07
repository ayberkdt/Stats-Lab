"""Accuracy and argument assurance for the Gauss quadrature rule builders.

``gauss_hermite`` must keep relative accuracy in the tail weights for every
documented order (1 to 80); the references are the closed-form weight
``n! / (n^2 He_{n-1}(x_i)^2)`` of the probabilists' polynomials at nodes refined
by Newton's method in 60-digit ``mpmath`` arithmetic, and the normal moments
``E[Z^k] = (k-1)!!``. The private Gauss-Legendre builders must refuse orders
below one and non-integer orders like the public builders do.

Fixed tolerances (chosen before the fix): ``NODE_TOL`` (times ``max(1, |x|)``)
and ``WEIGHT_RTOL`` for the rule against the reference, ``MOMENT_RTOL`` for
moments and the normal moment generating function, ``SUM_TOL`` for the weight
sum.
"""

from __future__ import annotations

import math
import unittest

from uncertis.inverse.benchmarks._shared import gauss_legendre as benchmark_rule
from uncertis.stats.inference.testing._shared import gauss_legendre_rule as stats_rule
from uncertis.uq.modeling import gauss_hermite

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

NODE_TOL = 1e-13
WEIGHT_RTOL = 1e-12
MOMENT_RTOL = 1e-10
SUM_TOL = 1e-14
DIGITS = 60


def _hermite(degree: int, x):
    """Return the probabilists' ``He_degree(x)``, ``He_{k+1} = x He_k - k He_{k-1}``."""
    previous, current = mpmath.mpf(1), mpmath.mpf(x)
    if degree == 0:
        return previous
    for k in range(1, degree):
        previous, current = current, x * current - k * previous
    return current


def _reference_rule(order: int, start: tuple[float, ...]):
    """Newton-refined nodes and weights ``n!/(n^2 He_{n-1}^2)`` in mpmath."""
    with mpmath.workdps(DIGITS):
        factorial = mpmath.factorial(order)
        nodes = []
        weights = []
        for guess in start:
            x = mpmath.mpf(guess)
            for _ in range(8):
                # He_n' = n He_{n-1}
                x = x - _hermite(order, x) / (order * _hermite(order - 1, x))
            nodes.append(x)
            weights.append(factorial / (order * order * _hermite(order - 1, x) ** 2))
        return nodes, weights


def _double_factorial_even_moment(k: int) -> mpmath.mpf:
    """Return ``E[Z^k] = (k-1)!!`` for even ``k``."""
    value = 1
    for j in range(k - 1, 0, -2):
        value *= j
    return mpmath.mpf(value)


def _max_moment_error(
    nodes: tuple[float, ...], weights: tuple[float, ...], order: int
) -> float:
    """Largest relative error of the even moments up to degree ``2 order - 2``."""
    worst = 0.0
    for k in range(0, 2 * order - 1, 2):
        exact = _double_factorial_even_moment(k)
        total = math.fsum(w * x**k for x, w in zip(nodes, weights, strict=True))
        worst = max(worst, float(abs(mpmath.mpf(total) - exact) / exact))
    return worst


class GaussHermiteReferenceTests(unittest.TestCase):
    """Nodes and weights against the 60-digit probabilists' reference."""

    def _check(self, order: int) -> None:
        nodes, weights = gauss_hermite(order)
        ref_nodes, ref_weights = _reference_rule(order, nodes)
        worst_node = 0.0
        worst_weight = 0.0
        for x, w, rx, rw in zip(nodes, weights, ref_nodes, ref_weights, strict=True):
            worst_node = max(
                worst_node, float(abs(mpmath.mpf(x) - rx)) / max(1.0, abs(x))
            )
            worst_weight = max(worst_weight, float(abs(mpmath.mpf(w) - rw) / rw))
        self.assertLessEqual(worst_node, NODE_TOL, f"order {order} node error")
        self.assertLessEqual(worst_weight, WEIGHT_RTOL, f"order {order} weight error")

    def test_small_orders_match_reference(self) -> None:
        """Orders 1 to 30 match the 60-digit reference."""
        for order in range(1, 31):
            with self.subTest(order=order):
                self._check(order)

    def test_large_orders_match_reference(self) -> None:
        """Orders 40, 50, 64 and 80 match the 60-digit reference."""
        for order in (40, 50, 64, 80):
            with self.subTest(order=order):
                self._check(order)

    def test_structure(self) -> None:
        """Nodes ascend, weights are positive, sum to one and mirror exactly."""
        for order in (1, 2, 3, 10, 21, 40, 79, 80):
            with self.subTest(order=order):
                nodes, weights = gauss_hermite(order)
                self.assertEqual(len(nodes), order)
                self.assertEqual(len(weights), order)
                self.assertTrue(
                    all(a < b for a, b in zip(nodes, nodes[1:], strict=False))
                )
                self.assertTrue(all(w > 0.0 for w in weights))
                self.assertAlmostEqual(math.fsum(weights), 1.0, delta=SUM_TOL)
                for i in range(order):
                    self.assertEqual(weights[i], weights[order - 1 - i])
                    self.assertEqual(nodes[i], -nodes[order - 1 - i])
                if order % 2:
                    self.assertEqual(nodes[order // 2], 0.0)


class GaussHermiteMomentTests(unittest.TestCase):
    """Moments and the moment generating function of the standard normal."""

    def test_even_moments_are_double_factorials(self) -> None:
        """Even moments up to degree 2n - 2 equal (k - 1)!!."""
        for order in (5, 10, 20, 40, 80):
            with self.subTest(order=order):
                nodes, weights = gauss_hermite(order)
                self.assertLessEqual(
                    _max_moment_error(nodes, weights, order), MOMENT_RTOL
                )

    def test_odd_moments_vanish_exactly(self) -> None:
        """Odd moments are exactly zero by symmetry."""
        for order in (5, 10, 20, 40, 80):
            with self.subTest(order=order):
                nodes, weights = gauss_hermite(order)
                for k in range(1, 2 * order, 2):
                    total = math.fsum(
                        w * x**k for x, w in zip(nodes, weights, strict=True)
                    )
                    self.assertEqual(total, 0.0)

    def test_moment_generating_function(self) -> None:
        """E[exp(a Z)] equals exp(a^2 / 2) for a in (1, 5)."""
        for order in (40, 80):
            nodes, weights = gauss_hermite(order)
            for a in (1.0, 5.0):
                with self.subTest(order=order, a=a):
                    total = math.fsum(
                        w * math.exp(a * x) for x, w in zip(nodes, weights, strict=True)
                    )
                    exact = math.exp(0.5 * a * a)
                    self.assertLessEqual(abs(total - exact) / exact, MOMENT_RTOL)

    def test_negative_control_swapped_weights_fail(self) -> None:
        """A rule with two weights swapped fails the moment check."""
        nodes, weights = gauss_hermite(20)
        swapped = list(weights)
        swapped[0], swapped[7] = swapped[7], swapped[0]
        self.assertGreater(_max_moment_error(nodes, tuple(swapped), 20), 1e-3)
        self.assertLessEqual(_max_moment_error(nodes, weights, 20), MOMENT_RTOL)


class GaussHermiteArgumentTests(unittest.TestCase):
    """The documented order range is enforced."""

    def test_refusals(self) -> None:
        """Orders outside the documented range or of the wrong type are refused."""
        for bad in (0, -1, 81, True, 2.0, "3", None):
            with self.subTest(order=bad), self.assertRaises(ValueError):
                gauss_hermite(bad)  # type: ignore[arg-type]


class PrivateLegendreBuilderTests(unittest.TestCase):
    """Private Gauss-Legendre builders refuse orders below one."""

    def test_refusals(self) -> None:
        """Orders outside the documented range or of the wrong type are refused."""
        for builder in (stats_rule, benchmark_rule):
            for bad in (0, -1, True, False, 2.0, 1.5, "3", None):
                with (
                    self.subTest(builder=builder.__module__, order=bad),
                    self.assertRaisesRegex(ValueError, "order"),
                ):
                    builder(bad)  # type: ignore[arg-type]

    def test_valid_orders_unchanged(self) -> None:
        """Orders 1 and 10 still return a rule that sums to two."""
        for builder in (stats_rule, benchmark_rule):
            nodes, weights = builder(1)
            self.assertEqual(nodes, (0.0,))
            self.assertAlmostEqual(weights[0], 2.0, delta=1e-15)
            nodes, weights = builder(10)
            self.assertEqual(len(nodes), 10)
            self.assertAlmostEqual(math.fsum(weights), 2.0, delta=1e-14)


if __name__ == "__main__":
    unittest.main()
