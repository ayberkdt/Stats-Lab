"""The unit in which an optimizer measures its objective.

Multiplying an objective by a positive number does not move its minimiser, but
it changes every quantity that a stopping test compares with a fixed number.
With an absolute tolerance, ``1e-12 f`` therefore looks converged at any start.
This module removes that dependence once for all solvers.

At the start each solver measures the size of the objective [EQ-OPT-UNIT-001].
When that size is below one, the run uses the objective multiplied by a power
of two that brings the size into ``[1, 2)``. A power of two changes only the
exponent of a double, so the scaled run rounds exactly as the original one, and
an objective multiplied by ``2^k`` gives the same iterates for every ``k``.
Tolerances, first steps and rounding guards then keep the meaning they have for
an objective of order one, and the result is returned in the caller's unit.

An objective of size one or more is left alone: its tolerance stays absolute,
as documented, and its iterates are unchanged.

References:
    [EQ-OPT-UNIT-001], [REF-DENNIS-SCHNABEL-1996, Section 7.2].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import Matrix, Vector

# The factor 2^k itself has to be a double.
_LARGEST_EXPONENT = 1022
# The relative gradient that Dennis and Schnabel suggest as a stopping test.
_RELATIVE_GRADIENT = (2.0**-52) ** (1.0 / 3.0)


@_equation("EQ-OPT-UNIT-001")
@_source("REF-DENNIS-SCHNABEL-1996", where="Section 7.2", relation="background")
def objective_size(
    value: float, gradient: Sequence[float], x: Sequence[float]
) -> float:
    """Return ``max(|f|, max_i |g_i| X_i)`` with ``X_i = |x_i|``, or one at zero.

    The second term is the change of ``f`` that the gradient predicts over a
    typical change of one variable. Dennis and Schnabel divide it by a typical
    value of ``f`` in their relative gradient.

    Args:
        value: ``f(x)``.
        gradient: ``grad f(x)``.
        x: The point.

    Returns:
        The size, zero when ``f`` and its gradient vanish.

    Equation:
        [EQ-OPT-UNIT-001].

    References:
        [REF-DENNIS-SCHNABEL-1996, Section 7.2].

    """
    return max(
        abs(value),
        max(
            (
                abs(gi) * (abs(xi) if xi != 0.0 else 1.0)
                for gi, xi in zip(gradient, x, strict=True)
            ),
            default=0.0,
        ),
    )


@dataclass(frozen=True, slots=True)
class ObjectiveUnit:
    """A power-of-two unit ``2^-exponent`` for objective values.

    Args:
        exponent: ``k``; the run uses ``2^k f``. Zero leaves ``f`` unchanged.

    References:
        [EQ-OPT-UNIT-001].

    """

    exponent: int = 0

    @classmethod
    @_equation("EQ-OPT-UNIT-001")
    def of(cls, size: float) -> ObjectiveUnit:
        """Return the unit for an objective of the given size.

        Args:
            size: A value of :func:`objective_size`.

        Returns:
            The unit that brings ``size`` into ``[1, 2)`` when it is below
            one (with a factor of at most ``2^1022``); the unit one for a size
            of zero, of at least one, or that is not finite.

        Equation:
            [EQ-OPT-UNIT-001].

        References:
            [EQ-OPT-UNIT-001].

        """
        if not 0.0 < size < 1.0:
            return UNIT_ONE
        return cls(min(1 - math.frexp(size)[1], _LARGEST_EXPONENT))

    @classmethod
    @_equation("EQ-OPT-UNIT-001")
    def at_start(
        cls, value: float, gradient: Sequence[float], x: Sequence[float]
    ) -> ObjectiveUnit:
        """Return the unit measured at the starting point.

        References:
            [EQ-OPT-UNIT-001].

        """
        return cls.of(objective_size(value, gradient, x))

    @property
    @_equation("EQ-OPT-UNIT-001")
    def factor(self) -> float:
        """Return ``2^k``, the number the objective is multiplied by.

        References:
            [EQ-OPT-UNIT-001].

        """
        return math.ldexp(1.0, self.exponent)

    @_equation("EQ-OPT-UNIT-001")
    def scaled(self, value: float) -> float:
        """Return ``2^k value``, ``+-inf`` when it exceeds the double range.

        References:
            [EQ-OPT-UNIT-001].

        """
        if self.exponent == 0:
            return value
        try:
            return math.ldexp(value, self.exponent)
        except OverflowError:
            return math.copysign(math.inf, value)

    @_equation("EQ-OPT-UNIT-001")
    def scaled_vector(self, values: Sequence[float]) -> Vector:
        """Return ``2^k`` times a gradient or a multiplier vector.

        References:
            [EQ-OPT-UNIT-001].

        """
        return tuple(self.scaled(v) for v in values)

    @_equation("EQ-OPT-UNIT-001")
    def scaled_matrix(self, rows: Sequence[Sequence[float]]) -> Matrix:
        """Return ``2^k`` times a second-derivative matrix.

        References:
            [EQ-OPT-UNIT-001].

        """
        return tuple(self.scaled_vector(row) for row in rows)

    @_equation("EQ-OPT-UNIT-001")
    def physical(self, value: float) -> float:
        """Return ``2^-k value``: a scaled quantity in the caller's unit.

        References:
            [EQ-OPT-UNIT-001].

        """
        return value if self.exponent == 0 else math.ldexp(value, -self.exponent)

    @_equation("EQ-OPT-UNIT-001")
    def physical_vector(self, values: Sequence[float]) -> Vector:
        """Return ``2^-k`` times a scaled gradient or multiplier vector.

        References:
            [EQ-OPT-UNIT-001].

        """
        return tuple(self.physical(v) for v in values)

    @_equation("EQ-OPT-UNIT-001")
    def physical_matrix(self, rows: Matrix) -> Matrix:
        """Return ``2^-k`` times a scaled second-derivative matrix.

        References:
            [EQ-OPT-UNIT-001].

        """
        return tuple(self.physical_vector(row) for row in rows)

    @_equation("EQ-OPT-UNIT-001")
    @_source("REF-DENNIS-SCHNABEL-1996", where="Section 7.2", relation="background")
    def stall_tolerance(self, tolerance: float) -> float:
        """Return the scaled gradient norm at which a stalled run is accepted.

        A start very close to the minimiser makes the size of the objective
        small, and rounding of ``x`` can then keep the scaled gradient above
        the tolerance for good. When no step lowers the objective any more, the
        point is accepted if its gradient meets the caller's tolerance in the
        caller's unit and the relative gradient ``eps^(1/3)`` in this unit.

        Args:
            tolerance: The caller's tolerance on the gradient norm.

        Returns:
            The bound for the scaled gradient norm; ``tolerance`` itself for
            the unit one, where the stopping test has already applied it.

        References:
            [EQ-OPT-UNIT-001], [REF-DENNIS-SCHNABEL-1996, Section 7.2].

        """
        return max(tolerance, min(self.scaled(tolerance), _RELATIVE_GRADIENT))

    @_equation("EQ-OPT-UNIT-001")
    def note(self, message: str) -> str:
        """Return ``message`` with the unit its numbers are given in.

        References:
            [EQ-OPT-UNIT-001].

        """
        if self.exponent == 0:
            return message
        return f"{message} [objective measured in units of 2^-{self.exponent}]"


STALL_NOTE: Final = (
    "no step lowers the objective, and its gradient meets the tolerance in the "
    "caller's unit"
)
UNIT_ONE: Final = ObjectiveUnit()
