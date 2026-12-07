"""Jets and the Hamiltonian sampler must refuse bad input by naming the reason.

The sampler checks use a standard normal target, ``log p(x) = -|x|^2/2`` with
gradient ``-x``, so that a start at the origin is valid and only the gradient
callback is at fault; the expected text is the error the callback raises.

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
from uncertis.stats.inference.mcmc.hamiltonian import (
    hamiltonian_monte_carlo,
    leapfrog,
    no_u_turn_sampler,
)

SAMPLERS = (hamiltonian_monte_carlo, no_u_turn_sampler)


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


def log_density(x: tuple[float, ...]) -> float:
    """Return the standard normal log-density up to a constant."""
    return -0.5 * sum(v * v for v in x)


def run(sampler, gradient, **extra):
    """Call ``sampler`` on the standard normal target with a short run."""
    return sampler(
        log_density,
        [0.0, 0.0],
        gradient=gradient,
        draws=5,
        warmup=5,
        chains=1,
        seed=1,
        check_convergence=False,
        **extra,
    )


class GradientCallbackFailures(unittest.TestCase):
    """A gradient that cannot be evaluated is reported with its real cause."""

    def test_callback_that_raises(self) -> None:
        """A ZeroDivisionError of the callback is named."""
        for sampler in SAMPLERS:
            with self.subTest(sampler=sampler.__name__):
                with self.assertRaises(ValueError) as caught:
                    run(sampler, lambda x: [1 / 0, 0.0])
                text = str(caught.exception)
                self.assertIn("ZeroDivisionError", text)
                self.assertIn("initial point", text)

    def test_wrong_length(self) -> None:
        """A gradient of the wrong length is reported by its dimension error."""
        for sampler in SAMPLERS:
            with self.subTest(sampler=sampler.__name__):
                with self.assertRaises(ValueError) as caught:
                    run(sampler, lambda x: [1.0])
                self.assertNotIn("not finite", str(caught.exception))
                self.assertIn("state dimension", str(caught.exception))

    def test_non_numeric_return(self) -> None:
        """A gradient that returns a string names the conversion error."""
        for sampler in SAMPLERS:
            with self.subTest(sampler=sampler.__name__):
                with self.assertRaises(ValueError) as caught:
                    run(sampler, lambda x: "ab")
                self.assertIn("could not convert", str(caught.exception))

    def test_non_finite_gradient_keeps_its_message(self) -> None:
        """A NaN gradient is still reported as not finite."""
        for sampler in SAMPLERS:
            with self.subTest(sampler=sampler.__name__):
                with self.assertRaises(ValueError) as caught:
                    run(sampler, lambda x: [math.nan, 0.0])
                self.assertIn("not finite", str(caught.exception))

    def test_leapfrog_utility(self) -> None:
        """The leapfrog utility names a callback error at the start and later."""
        with self.assertRaises(ValueError) as caught:
            leapfrog(
                lambda x: [1 / 0, 0.0],
                [0.0, 0.0],
                [1.0, 1.0],
                step_size=0.1,
                steps=3,
            )
        self.assertIn("ZeroDivisionError", str(caught.exception))
        calls = []

        def fails_on_second_call(x):
            """Return ``-x`` once, then raise."""
            calls.append(x)
            if len(calls) > 1:
                raise ZeroDivisionError("second call")
            return [-v for v in x]

        with self.assertRaises(ValueError) as caught:
            leapfrog(
                fails_on_second_call, [0.0, 0.0], [1.0, 1.0], step_size=0.1, steps=3
            )
        self.assertIn("second call", str(caught.exception))

    def test_working_gradient_still_runs(self) -> None:
        """The same target with a correct gradient samples."""
        for sampler in SAMPLERS:
            with self.subTest(sampler=sampler.__name__):
                result = run(sampler, lambda x: [-v for v in x])
                self.assertEqual(len(result.mean()), 2)


class UnitMetricWithInitialInverseMetric(unittest.TestCase):
    """``initial_inverse_metric`` has no meaning for ``metric='unit'``."""

    def test_combination_is_refused(self) -> None:
        """The pair is refused by name, for any value of the matrix."""
        for sampler in SAMPLERS:
            with self.subTest(sampler=sampler.__name__):
                with self.assertRaises(ValueError) as caught:
                    run(
                        sampler,
                        lambda x: [-v for v in x],
                        metric="unit",
                        initial_inverse_metric=[[4.0, 0.0], [0.0, 4.0]],
                    )
                self.assertIn("initial_inverse_metric", str(caught.exception))

    def test_other_metrics_still_accept_it(self) -> None:
        """A diagonal or dense metric with a starting matrix still runs."""
        for metric in ("diag", "dense"):
            with self.subTest(metric=metric):
                result = run(
                    hamiltonian_monte_carlo,
                    lambda x: [-v for v in x],
                    metric=metric,
                    initial_inverse_metric=[[4.0, 0.0], [0.0, 4.0]],
                )
                self.assertEqual(len(result.mean()), 2)

    def test_unit_without_a_matrix_runs(self) -> None:
        """The unit metric alone is unchanged."""
        result = run(hamiltonian_monte_carlo, lambda x: [-v for v in x], metric="unit")
        self.assertEqual(len(result.mean()), 2)


if __name__ == "__main__":
    unittest.main()
