"""Tests of the proved slowest rate of diffusions on a line."""

from __future__ import annotations

import math
import unittest
from typing import Any

from uncertis.dynamics.operators import RelaxationRate, relaxation_rate
from uncertis.dynamics.operators.relaxation import _Diffusion, _program
from uncertis.numerics import admath


class ClosedFormTests(unittest.TestCase):
    """The bounds contain rates that are known."""

    def contains(self, found: RelaxationRate, exact: float, width: float) -> None:
        """Check both bounds and their relative distance."""
        self.assertLessEqual(found.lower, exact)
        self.assertGreaterEqual(found.upper, exact)
        self.assertLess(found.upper - found.lower, width * exact)

    def test_normal_law(self) -> None:
        """The rate of Ornstein and Uhlenbeck is the coefficient of the drift."""
        for rate, spread, reach in ((1.5, 0.32, 3.5), (0.1, 2.0, 32.0)):
            found = relaxation_rate(
                lambda x, k=rate: -k * x, spread, (-reach, 1.1 * reach)
            )
            self.contains(found, rate, 1e-7)

    def test_reflecting_ends(self) -> None:
        """Brownian motion in a box, and half of a normal law."""
        found = relaxation_rate(
            lambda x: 0.0 * x, 0.7, (1.0, 3.0), ends=("reflecting", "reflecting")
        )
        self.contains(found, 0.7 * math.pi**2 / 4.0, 1e-8)
        half = relaxation_rate(
            lambda x: -x, 1.0, (0.0, 8.0), ends=("reflecting", "open")
        )
        self.contains(half, 2.0, 1e-8)

    def test_ends_without_diffusion(self) -> None:
        """Legendre polynomials and the process of Cox, Ingersoll and Ross."""
        found = relaxation_rate(
            lambda x: -2.0 * x,
            lambda x: 1.0 - x * x,
            (-0.9999, 0.9999),
            support=(-1.0, 1.0),
        )
        self.contains(found, 2.0, 1e-3)
        root = relaxation_rate(
            lambda x: 0.8 * (1.5 - x),
            lambda x: 0.2 * x,
            (0.05, 14.0),
            support=(0.0, math.inf),
        )
        self.contains(root, 0.8, 1e-3)

    def test_tails_without_curvature(self) -> None:
        """``b = -5 tanh x`` has the rate four; outside a constant slope is needed."""
        found = relaxation_rate(lambda x: -5.0 * admath.tanh(x), 1.0, (-12.0, 12.0))
        self.contains(found, 4.0, 1e-6)

    def test_two_wells(self) -> None:
        """Numbers from a matrix in the basis of an oscillator with 40 digits.

        ``H = -T d^2/dx^2 + b^2/(4 T) + b'/2`` has the same eigenvalues; 180 and 200
        functions agree in 20 digits.
        """

        def drift(x: Any, tilt: float = 0.0) -> Any:
            """Return the drift of a double well."""
            return x - x**3 + tilt

        self.contains(
            relaxation_rate(drift, 0.5, (-4.0, 4.0)), 0.42294464539775721708, 1e-8
        )
        self.contains(
            relaxation_rate(drift, 0.05, (-2.5, 2.5)), 0.00277614063657272552, 1e-8
        )
        self.contains(
            relaxation_rate(lambda x: drift(x, 0.2), 0.05, (-2.5, 2.5)),
            0.0308129042067824036,
            1e-8,
        )

    def test_rare_switching(self) -> None:
        """An exponentially small rate has bounds with the same relative width."""
        noise = 0.004
        found = relaxation_rate(lambda x: x - x**3, noise, (-1.5, 1.5))
        # The law of Eyring and Kramers with its first correction, 1 - (9/4 + ...) T.
        law = math.sqrt(2.0) / math.pi * math.exp(-0.25 / noise)
        self.assertLess(found.upper, 1e-27)
        self.assertLess(found.upper - found.lower, 1e-7 * found.lower)
        self.assertLess(abs(found.lower / law - 1.0), 5.0 * noise)
        self.assertAlmostEqual(found.bottleneck, 0.0, delta=0.05)


class InterfaceTests(unittest.TestCase):
    """Derived times, invariance and refusals."""

    def test_time(self) -> None:
        """The time to forget follows from both bounds."""
        found = relaxation_rate(lambda x: -x, 1.0, (-7.0, 7.0))
        low, high = found.time_to(0.01)
        self.assertLessEqual(low, math.log(100.0))
        self.assertGreaterEqual(high, math.log(100.0))
        with self.assertRaises(ValueError):
            found.time_to(1.0)

    def test_units(self) -> None:
        """A change of the unit of length does not change the rate."""
        first = relaxation_rate(lambda x: x - x**3, 0.2, (-3.0, 3.0))
        second = relaxation_rate(
            lambda x: 1e3 * (x / 1e3 - (x / 1e3) ** 3), 0.2e6, (-3e3, 3e3)
        )
        self.assertLessEqual(first.lower, second.upper)
        self.assertLessEqual(second.lower, first.upper)

    def test_short_interval(self) -> None:
        """A short interval gives a wide enclosure or an error, not a wrong one."""
        found = relaxation_rate(lambda x: -x, 1.0, (-2.0, 2.0))
        self.assertLessEqual(found.lower, 1.0)
        self.assertGreater(found.upper, 1.1)
        with self.assertRaises(ValueError):
            # Outside of these points the drift still goes to the other well.
            relaxation_rate(lambda x: x - x**3, 0.05, (-0.4, 0.4))
        with self.assertRaises(ValueError):
            # Two more wells lie at five and at minus five.
            relaxation_rate(
                lambda x: -x * (x * x - 9.0) * (x * x - 25.0) / 225.0, 0.5, (-2.0, 2.0)
            )

    def test_no_proof_above_the_rate(self) -> None:
        """The proof fails for every number that is larger than the rate."""
        for drift, exact in (
            (lambda x: -1.0 * x, 1.0),
            (lambda x: x - x**3, 0.42294464539775721708),
        ):
            search = _Diffusion(
                _program(drift, "drift"),
                _program(1.0 if exact == 1.0 else 0.5, "diffusivity"),
                (-5.0, 5.0),
                (-math.inf, math.inf),
                ("open", "open"),
            )
            for share in (1.0 - 1e-6, 0.9):
                proved = search.proof(share * exact)
                assert proved is not None
                self.assertLessEqual(proved[0], exact)
                self.assertGreater(proved[0], 0.99 * share * exact)
            for share in (1.0 + 1e-6, 1.1):
                self.assertIsNone(search.proof(share * exact))

    def test_refusals(self) -> None:
        """Arguments out of range."""
        with self.assertRaises(ValueError):
            relaxation_rate(lambda x: -x, 1.0, (1.0, 0.0))
        with self.assertRaises(ValueError):
            relaxation_rate(lambda x: -x, 1.0, (-1.0, 1.0), support=(0.0, 2.0))
        with self.assertRaises(ValueError):
            relaxation_rate(lambda x: -x, 1.0, (-1.0, 1.0), ends=("open", "closed"))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            relaxation_rate(lambda x: -x, lambda x: x, (-1.0, 1.0))
        with self.assertRaises(ValueError):
            relaxation_rate(lambda x: -x, math.inf, (-1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
