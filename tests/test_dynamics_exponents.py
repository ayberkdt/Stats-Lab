"""Tests of Lyapunov exponents, FTLE fields and ensembles (ADR-0620).

References: eigenvalues of linear systems, the logistic map with the exponent
``log 2``, trace identities that hold exactly for every run, closed forms of the
derivative of a flow, and the separatrix of the pendulum.
"""

from __future__ import annotations

import math
import unittest

from uncertis.dynamics import (
    PoincareMap,
    ftle_field,
    lyapunov_spectrum,
    map_lyapunov_spectrum,
)
from uncertis.numerics import TaylorFlow, admath

try:
    import numpy
except ImportError:  # pragma: no cover - numpy is an optional extra
    numpy = None


def _lorenz(t, x):
    return (
        10 * (x[1] - x[0]),
        x[0] * (28 - x[2]) - x[1],
        x[0] * x[1] - 8 * x[2] / 3,
    )


class Spectra(unittest.TestCase):
    """Exponents of flows and maps."""

    def test_linear_flow(self) -> None:
        """The exponents are the real parts of the eigenvalues."""
        flow = TaylorFlow(
            lambda t, x: (0.3 * x[0] - 2 * x[1], 2 * x[0] + 0.3 * x[1], -x[2]), 3
        )
        result = lyapunov_spectrum(flow, [1.0, 0.0, 1.0], 40.0)
        for got, want in zip(result.exponents, (0.3, 0.3, -1.0), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)

    def test_lorenz_attractor(self) -> None:
        """The sum is the trace exactly; one exponent is zero."""
        flow = TaylorFlow(_lorenz, 3)
        result = lyapunov_spectrum(flow, [1.0, 1.0, 1.0], 200.0, transient=20.0)
        self.assertAlmostEqual(sum(result.exponents), -41.0 / 3.0, delta=1e-11)
        # Values of the literature: 0.906, 0, -14.572; dimension 2.062.
        for got, want, error in zip(
            result.exponents, (0.906, 0.0, -14.572), result.standard_errors, strict=True
        ):
            self.assertLess(abs(got - want), 5 * error)
        self.assertAlmostEqual(result.kaplan_yorke_dimension, 2.062, delta=0.01)

    def test_largest_exponent_alone(self) -> None:
        """One tangent vector gives the same first exponent."""
        flow = TaylorFlow(_lorenz, 3)
        full = lyapunov_spectrum(flow, [1.0, 1.0, 1.0], 20.0)
        first = lyapunov_spectrum(flow, [1.0, 1.0, 1.0], 20.0, count=1)
        self.assertEqual(len(first.exponents), 1)
        # Another step selection perturbs a chaotic run, so only roughly.
        self.assertLess(abs(first.exponents[0] - full.exponents[0]), 0.2)

    def test_logistic_map(self) -> None:
        """The map ``4 x (1 - x)`` has the exponent ``log 2``."""
        result = map_lyapunov_spectrum(
            lambda x: (4 * x[0] * (1 - x[0]),), [0.3], 20_000, transient=100
        )
        self.assertLess(abs(result.exponents[0] - math.log(2)), 0.01)
        self.assertLess(result.standard_errors[0], 0.01)

    def test_henon_map(self) -> None:
        """The sum is ``log 0.3`` exactly; the first is 0.419."""
        result = map_lyapunov_spectrum(
            lambda x: (1 - 1.4 * x[0] ** 2 + x[1], 0.3 * x[0]),
            [0.1, 0.1],
            20_000,
            transient=100,
        )
        self.assertAlmostEqual(sum(result.exponents), math.log(0.3), delta=1e-12)
        self.assertLess(abs(result.exponents[0] - 0.4192), 0.012)

    def test_dimension(self) -> None:
        """All sums positive give the full dimension; none gives zero."""
        flow = TaylorFlow(lambda t, x: (x[0], -2 * x[1]), 2)
        result = lyapunov_spectrum(flow, [0.0, 0.0], 5.0)
        self.assertAlmostEqual(result.kaplan_yorke_dimension, 1.5, delta=1e-12)
        flow = TaylorFlow(lambda t, x: (-x[0],), 1)
        result = lyapunov_spectrum(flow, [1.0], 5.0)
        self.assertEqual(result.kaplan_yorke_dimension, 0.0)

    def test_bad_arguments(self) -> None:
        """Too many exponents and a diverging map are refused."""
        flow = TaylorFlow(_lorenz, 3)
        with self.assertRaises(ValueError):
            lyapunov_spectrum(flow, [1.0, 1.0, 1.0], 1.0, count=4)
        with self.assertRaises(ArithmeticError):
            map_lyapunov_spectrum(lambda x: (x[0] ** 2,), [2.0], 100)


class Transport(unittest.TestCase):
    """Finite-time exponents, their ridges, and return maps."""

    def test_linear_saddle(self) -> None:
        """``x' = a x, y' = -b y`` has the exponent ``a`` everywhere."""
        flow = TaylorFlow(lambda t, x: (0.7 * x[0], -0.4 * x[1]), 2)
        for span, rate, angle in ((3.0, 0.7, 0.0), (-3.0, 0.4, 0.5 * math.pi)):
            field = ftle_field(flow, [0.0, 1.0], [0.0, 2.0], span)
            for row, turned in zip(field.values, field.angles, strict=True):
                for value, direction in zip(row, turned, strict=True):
                    self.assertAlmostEqual(value, rate, delta=1e-13)
                    self.assertAlmostEqual(abs(direction), angle, delta=1e-12)

    def test_ridge_is_the_separatrix(self) -> None:
        """The ridge of the pendulum lies on the stable manifold."""
        flow = TaylorFlow(lambda t, x: (x[1], -admath.sin(x[0])), 2)
        x = [-1.0 + 0.1 * k for k in range(21)]
        y = [1.4 + 0.05 * k for k in range(17)]
        field = ftle_field(flow, x, y, 8.0)
        ridge = field.ridges(0.55)
        self.assertGreater(len(ridge), 12)
        for a, b, value in ridge:
            self.assertGreater(value, 0.55)
            # The solutions with y = 2 cos(x/2) reach the upper equilibrium.
            self.assertLess(abs(b - 2 * math.cos(0.5 * a)), 0.05)

    def test_slice_of_a_larger_system(self) -> None:
        """Derivatives are taken along the slice only."""
        flow = TaylorFlow(lambda t, x: (x[0], 0 * x[1], 5 * x[2]), 3)
        field = ftle_field(
            flow, [0.0, 1.0], [0.0, 1.0], 1.0, embed=lambda u, v: (u, v, 0 * u)
        )
        self.assertAlmostEqual(field.values[0][0], 1.0, delta=1e-13)

    def test_return_map(self) -> None:
        """The crossings of a circle map repeat with the period."""
        flow = TaylorFlow(lambda t, x: (x[1], -x[0]), 2)
        section = PoincareMap(flow, lambda x: x[0], horizon=10.0, direction=1)
        hits = section.iterate([1.0, 0.0], 4)
        for k, hit in enumerate(hits):
            self.assertAlmostEqual(hit.time, (1.5 + 2 * k) * math.pi, delta=1e-13)
            self.assertAlmostEqual(hit.state[1], 1.0, delta=1e-13)

    def test_early_end_gives_nan(self) -> None:
        """A grid point whose solution ends has no value."""
        flow = TaylorFlow(lambda t, x: (x[0] ** 2, 0 * x[1]), 2)
        field = ftle_field(flow, [0.1, 2.0], [0.0, 1.0], 1.0)
        self.assertTrue(math.isfinite(field.values[0][0]))
        self.assertTrue(math.isnan(field.values[0][1]))
        with self.assertRaises(ValueError):
            ftle_field(flow, [0.1, 2.0], [0.0, 1.0], 0.0)


@unittest.skipIf(numpy is None, "NumPy is not installed")
class Ensembles(unittest.TestCase):
    """Many trajectories at once."""

    def test_same_result_as_one_by_one(self) -> None:
        """Every trajectory equals its own integration."""
        from uncertis.numerics.ode.ensemble import integrate_ensemble

        def field(t, x, p):
            return (
                x[1],
                -p[0] * admath.sin(x[0]) - 0.1 * x[1] + admath.exp(-t) * admath.cos(t),
            )

        flow = TaylorFlow(field, 2, parameters=1)
        rng = numpy.random.default_rng(3)
        states = rng.normal(size=(40, 2))
        parameters = 1.0 + rng.random((40, 1))
        spans = rng.uniform(1.0, 6.0, 40) * rng.choice([-1.0, 1.0], 40)
        result = integrate_ensemble(
            flow, states, spans, parameters=parameters, derivative=True
        )
        self.assertTrue(result.completed.all())
        for k in range(40):
            single = flow.integrate(
                states[k], spans[k], parameters=parameters[k], derivative=True
            )
            scale = max(1.0, *(abs(v) for v in single.final))
            for a, b in zip(result.final[k], single.final, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-12 * scale)
            for a, b in zip(
                result.derivative[k].ravel(),
                [v for row in single.derivative for v in row],
                strict=True,
            ):
                self.assertAlmostEqual(a, b, delta=1e-11 * max(1.0, abs(b)))

    def test_a_singular_trajectory_does_not_stop_the_others(self) -> None:
        """The ended solution is marked, the others arrive."""
        from uncertis.numerics.ode.ensemble import integrate_ensemble

        flow = TaylorFlow(lambda t, x: (x[0] ** 2,), 1)
        result = integrate_ensemble(flow, [[0.5], [2.0], [-1.0]], 1.0)
        self.assertEqual(list(result.completed), [True, False, True])
        self.assertAlmostEqual(result.final[0, 0], 1.0, delta=1e-13)
        self.assertAlmostEqual(result.final[2, 0], -0.5, delta=1e-13)
        self.assertTrue(math.isnan(result.final[1, 0]))

    def test_batch_field_equals_the_single_one(self) -> None:
        """Both ways to compute a field agree."""
        flow = TaylorFlow(lambda t, x: (x[1], -admath.sin(x[0]) * (1 + 0.1 * t)), 2)
        x, y = [0.1, 0.5, 1.0], [0.0, 1.0]
        one = ftle_field(flow, x, y, 4.0)
        many = ftle_field(flow, x, y, 4.0, batch=True)
        for a, b in zip(one.values, many.values, strict=True):
            for u, v in zip(a, b, strict=True):
                self.assertAlmostEqual(u, v, delta=1e-13)

    def test_shapes(self) -> None:
        """Wrong shapes and missing parameters are refused."""
        from uncertis.numerics.ode.ensemble import integrate_ensemble

        flow = TaylorFlow(lambda t, x, p: (p[0] * x[0],), 1, parameters=1)
        with self.assertRaises(ValueError):
            integrate_ensemble(flow, [1.0, 2.0], 1.0)
        with self.assertRaises(ValueError):
            integrate_ensemble(flow, [[1.0]], 1.0)


if __name__ == "__main__":
    unittest.main()
