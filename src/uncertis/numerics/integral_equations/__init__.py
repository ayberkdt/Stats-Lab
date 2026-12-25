"""Integral equations: a function that is known only through its integrals.

Guide: docs/foundations/integral-equations.md. The decisions are recorded in ADR-0653
and ADR-0654.

Main entry points:
    ``SmoothKernel``: solutions, determinants and eigenvalues for smooth kernels, each
        with a proved error.
    ``MemoryKernel``: equations whose integral ends at the present, with a proved error.
    ``SampledKernel``: kernels with a kink, with estimated errors.
    ``solve_volterra``: equations with a memory whose kernel may be infinite at the end
        of the integral, with estimated errors.

Assumptions:
    ``SmoothKernel`` and ``MemoryKernel`` need a kernel that is written with operators
    and ``admath``. The estimates of the other two come from a second, coarser solution.

Common pitfalls:
    - A kernel with a kink where both arguments are equal, such as ``exp(-|x - t|)``,
      needs ``SampledKernel(..., split=True)``. Without it the error falls slowly.
    - ``solve_volterra`` takes the power of the distance as a separate argument. A
      kernel that already contains it makes the result wrong.
    - Equations of the first kind, without the unknown outside of the integral, are not
      solved here. They need the regularization of :mod:`uncertis.inverse.linear`.

References:
    [EQ-INTEQ-DEG-001], [EQ-INTEQ-VOLT-001], [EQ-INTEQ-NYS-001], [EQ-INTEQ-VOLT-002],
    [REF-ATKINSON-1997], [REF-KRESS-2014], [REF-BRUNNER-2004].

"""

from uncertis.numerics.integral_equations.kernels import EnclosedSolution, SmoothKernel
from uncertis.numerics.integral_equations.memory import MemoryKernel
from uncertis.numerics.integral_equations.sampled import SampledKernel, SampledSolution
from uncertis.numerics.integral_equations.volterra import solve_volterra

__all__ = [
    "EnclosedSolution",
    "MemoryKernel",
    "SampledKernel",
    "SampledSolution",
    "SmoothKernel",
    "solve_volterra",
]
