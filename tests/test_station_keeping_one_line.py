"""Checks of the one-line rule of station keeping and of the joint floor."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

# CI collects with unittest, without SciPy.
try:
    import numpy as np
    import scipy  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest(f"needs NumPy and SciPy: {error}") from error

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCHMARKS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


one_line = _load("station_keeping_one_line")
joint_floor = _load("station_keeping_joint_floor")


class OneLineTest(unittest.TestCase):
    """Fuel and cut with one burn chance every ``x`` e-folds."""

    def test_fuel_and_cut(self) -> None:
        """Three spacings reproduce the fuel and the best cut."""
        for x, fuel, cut in (
            (0.4, 0.58740, 0.77475),
            (0.7834, 1.30749, 0.54768),
            (1.2, 2.34908, 0.36979),
        ):
            with self.subTest(x=x):
                c, t = one_line.best_cut(x)
                self.assertAlmostEqual(c, fuel, delta=6e-6)
                self.assertAlmostEqual(t, cut, delta=6e-6)

    def test_slope_of_the_factor_for_frequent_chances(self) -> None:
        """``(F - 1) / x`` at a small spacing."""
        x = 0.01
        factor = one_line.best_cut(x)[0] / (one_line.K * x)
        self.assertAlmostEqual((factor - 1.0) / x, 0.25565, delta=6e-6)


class JointFloorTest(unittest.TestCase):
    """The certificate of ``fuel * sqrt(information)`` tested in rational numbers."""

    def test_smallest_certificate(self) -> None:
        """The smallest spline size already gives ``kappa >= 1.499``."""
        found = joint_floor.certify(9, 10)["exact"]
        self.assertTrue(found["holds"])
        self.assertGreaterEqual(found["kappa"], 1.499)

    def test_a_bound_that_is_too_large_fails(self) -> None:
        """The rational test rejects a larger ``rho`` for the same function."""
        ks = joint_floor.knots(-1.0, 3.0, 6, 1.0)
        kr = joint_floor.knots(0.0, 5.0, 6, joint_floor.CROWD)
        flat = joint_floor.exact(np.zeros((6, 6)), ks, kr, Fraction(1, 10), 1)
        self.assertFalse(flat["holds"])

    def test_lower_bound_of_the_exponential(self) -> None:
        """The rational bound lies below the exponential and close to it."""
        for x in (-3.0, -0.25, 0.0, 0.5, 3.0):
            with self.subTest(x=x):
                low = joint_floor.exp_low(Fraction(x))
                with localcontext() as context:
                    context.prec = 40
                    exact = Decimal(x).exp()
                    gap = exact - Decimal(low.numerator) / Decimal(low.denominator)
                self.assertGreaterEqual(gap, Decimal("-1e-38"))
                self.assertLess(gap, Decimal("1e-15"))


if __name__ == "__main__":
    unittest.main()
