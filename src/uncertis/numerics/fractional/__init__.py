"""Memory: integrals, derivatives and equations of fractional order.

Main entry points:
    ``fractional_integral``, ``fractional_derivative``: of a function, with the
        derivative of Caputo or that of Riemann and Liouville.
    ``sampled_derivative``: of a series of samples, with its amplification of noise.
    ``mittag_leffler``: the function that takes the place of the exponential.
    ``solve_fractional``: systems of equations, each component with its own order.

Assumptions:
    The memory begins at one known time. Functions are smooth after it.

Common pitfalls:
    - The two derivatives differ by a term that is infinite at the start. An equation
      with ordinary starting values needs the one of Caputo.
    - The past never ends. An equation cannot be restarted in the middle from its value
      alone; the whole history belongs to its state.
    - A few hundred steps of a slow method are cheap, a million are not, because every
      step needs all earlier ones. ``dynamics.reduction.memory_states`` turns the
      memory into ordinary states.

Guide: docs/foundations/memory-and-fractional-derivatives.md

References:
    [EQ-FRAC-DEF-001], [EQ-FRAC-DEF-002], [EQ-FRAC-ML-001], [EQ-FRAC-IVP-001],
    [REF-DIETHELM-2010].

"""

from uncertis.numerics.fractional.derivatives import (
    SampledDerivative,
    fractional_derivative,
    fractional_integral,
    sampled_derivative,
)
from uncertis.numerics.fractional.equations import FractionalSolution, solve_fractional
from uncertis.numerics.fractional.mittag_leffler import mittag_leffler

__all__ = [
    "FractionalSolution",
    "SampledDerivative",
    "fractional_derivative",
    "fractional_integral",
    "mittag_leffler",
    "sampled_derivative",
    "solve_fractional",
]
