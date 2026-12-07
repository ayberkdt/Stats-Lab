"""Jets and the Hamiltonian sampler must refuse bad input by naming the reason.

The jet checks compare ``admath.log`` and ``admath.log1p`` of a Laplacian jet
with the same call on a float at points outside the domain (a float raises
``ValueError``), and with the closed forms ``(ln u, 1/u, -1/u^2)`` and
``(ln(1 + u), 1/(1 + u), -1/(1 + u)^2)`` inside it.

References:
    [EQ-GEN-EBM-005], [REF-GRIEWANK-WALTHER-2008, Chapter 13].

"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics import admath
from uncertis.stats.generative._jet import LaplacianJet


def seed(value: float) -> LaplacianJet:
    """Return the jet of the identity at ``value`` with a Laplacian."""
    return LaplacianJet.seeds((value,), laplacian=True)[0]


class JetLogarithmDomain(unittest.TestCase):
    """The logarithms of a jet raise ``ValueError`` outside their domain."""

    def test_log_outside_the_domain(self) -> None:
        """Zero and negative values raise ValueError like the float call."""
        for value in (0.0, -0.0, -1e-300, -1.0, -5.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    admath.log(value)
                with self.assertRaises(ValueError):
                    admath.log(seed(value))

    def test_log1p_outside_the_domain(self) -> None:
        """Values at or below -1 raise ValueError like the float call."""
        for value in (-1.0, -1.5, -10.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    admath.log1p(value)
                with self.assertRaises(ValueError):
                    admath.log1p(seed(value))

    def test_inside_the_domain_keeps_the_closed_forms(self) -> None:
        """The derivatives are 1/u and -1/u^2 (shifted by one for log1p)."""
        for value in (1e-3, 0.25, 1.0, 40.0):
            with self.subTest(value=value):
                jet = admath.log(seed(value))
                self.assertAlmostEqual(jet.value, math.log(value), delta=1e-15)
                self.assertAlmostEqual(jet.gradient[0] * value, 1.0, delta=1e-15)
                self.assertAlmostEqual(jet.laplacian * value * value, -1.0, delta=1e-15)
        for value in (-0.999, -0.5, 0.0, 3.0):
            with self.subTest(value=value):
                jet = admath.log1p(seed(value))
                self.assertAlmostEqual(jet.value, math.log1p(value), delta=1e-15)
                self.assertAlmostEqual(
                    jet.gradient[0] * (1.0 + value), 1.0, delta=1e-12
                )
                self.assertAlmostEqual(
                    jet.laplacian * (1.0 + value) ** 2, -1.0, delta=1e-12
                )


if __name__ == "__main__":
    unittest.main()
