"""Reusable immutable parameter constraints for probability distributions."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_finite_real,
    require_probability,
)
from uncertis.stats.distributions._autodiff import admath, is_variable, primal


@dataclass(frozen=True, slots=True)
class RealIntervalConstraint:
    """A finite-real interval used to validate scalar parameters.

    Args:
        lower: Optional finite lower bound.
        upper: Optional finite upper bound.
        lower_closed: Whether ``lower`` is included.
        upper_closed: Whether ``upper`` is included.

    References:
        [REF-CASELLA-BERGER-2002, Chapter 3].

    """

    lower: float | None = None
    upper: float | None = None
    lower_closed: bool = True
    upper_closed: bool = True

    @_source("REF-PYTHON-MATH", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate that the configured interval is non-empty.

        Raises:
            ValueError: If a bound is non-finite, reversed, or defines an empty
                interval.

        References:
            [REF-PYTHON-MATH]. This validates a software constraint and evaluates
            no probability equation.

        """
        lower = (
            None
            if self.lower is None
            else require_finite_real(self.lower, name="lower")
        )
        upper = (
            None
            if self.upper is None
            else require_finite_real(self.upper, name="upper")
        )
        if lower is not None and upper is not None:
            if lower > upper:
                raise ValueError("lower must not exceed upper")
            if lower == upper and not (self.lower_closed and self.upper_closed):
                raise ValueError("an interval with equal bounds must be closed")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @_source("REF-CASELLA-BERGER-2002", where="Chapter 3", relation="background")
    def contains(self, value: object) -> bool:
        """Return whether ``value`` satisfies the interval constraint.

        Args:
            value: Candidate scalar.

        Returns:
            ``False`` for invalid or out-of-interval values.

        References:
            [REF-CASELLA-BERGER-2002, Chapter 3]. No equation is evaluated.

        """
        try:
            numeric = require_finite_real(value, name="value")
        except (TypeError, ValueError):
            return False
        if self.lower is not None:
            if numeric < self.lower or (
                numeric == self.lower and not self.lower_closed
            ):
                return False
        if self.upper is not None:
            if numeric > self.upper or (
                numeric == self.upper and not self.upper_closed
            ):
                return False
        return True

    @_source("REF-CASELLA-BERGER-2002", where="Chapter 3", relation="background")
    def validate(self, value: object, *, name: str) -> float:
        """Return a valid scalar or raise a parameter-specific error.

        Args:
            value: Candidate scalar.
            name: Parameter name used in error messages.

        Returns:
            The validated finite float.

        Raises:
            TypeError: If ``value`` is not real.
            ValueError: If ``value`` is non-finite or outside the interval.

        References:
            [REF-CASELLA-BERGER-2002, Chapter 3]. No equation is evaluated.

        """
        numeric = require_finite_real(value, name=name)
        if not self.contains(numeric):
            raise ValueError(f"{name} lies outside {self!r}")
        return numeric

    @_source("REF-CASELLA-BERGER-2002", where="Chapter 3", relation="background")
    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def validate_parameter(self, value: object, *, name: str) -> float:
        """Validate a distribution parameter that may carry derivatives.

        A dual number or reverse-mode variable is checked on its primal
        value and returned unchanged, so a log-density built from it is
        differentiable (ADR-0090); any other value is handled exactly as by
        :meth:`validate`.

        Args:
            value: Candidate scalar, dual, or reverse-mode variable.
            name: Parameter name used in error messages.

        Returns:
            The validated float, or the variable itself.

        Raises:
            TypeError: If ``value`` is not real.
            ValueError: If its (primal) value is non-finite or outside the
                interval.

        References:
            [REF-CASELLA-BERGER-2002, Chapter 3],
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        if is_variable(value):
            self.validate(primal(value), name=name)
            return cast(float, value)
        return self.validate(value, name=name)


@dataclass(frozen=True, slots=True)
class IntegerIntervalConstraint:
    """An integer interval used to validate count parameters.

    Args:
        lower: Optional inclusive lower bound.
        upper: Optional inclusive upper bound.

    References:
        [REF-ROSS-2019, Chapters 1 and 4].

    """

    lower: int | None = None
    upper: int | None = None

    @_source("REF-ROSS-2019", where="Chapters 1 and 4", relation="background")
    def __post_init__(self) -> None:
        """Validate integer bounds and their ordering.

        Raises:
            TypeError: If a bound is not an integer.
            ValueError: If the lower bound exceeds the upper bound.

        References:
            [REF-ROSS-2019, Chapters 1 and 4]. No equation is evaluated.

        """
        for name, bound in (("lower", self.lower), ("upper", self.upper)):
            if bound is not None and (
                isinstance(bound, bool) or not isinstance(bound, int)
            ):
                raise TypeError(f"{name} must be an integer or None")
        if self.lower is not None and self.upper is not None:
            if self.lower > self.upper:
                raise ValueError("lower must not exceed upper")

    @_source("REF-ROSS-2019", where="Chapters 1 and 4", relation="background")
    def contains(self, value: object) -> bool:
        """Return whether ``value`` is an integer inside the interval.

        Args:
            value: Candidate integer.

        Returns:
            ``False`` for non-integers and out-of-range integers.

        References:
            [REF-ROSS-2019, Chapters 1 and 4]. No equation is evaluated.

        """
        if isinstance(value, bool) or not isinstance(value, int):
            return False
        if self.lower is not None and value < self.lower:
            return False
        return self.upper is None or value <= self.upper

    @_source("REF-ROSS-2019", where="Chapters 1 and 4", relation="background")
    def validate(self, value: object, *, name: str) -> int:
        """Return a valid integer or raise a parameter-specific error.

        Args:
            value: Candidate integer.
            name: Parameter name used in error messages.

        Returns:
            The validated integer.

        Raises:
            TypeError: If ``value`` is not an integer.
            ValueError: If ``value`` lies outside the interval.

        References:
            [REF-ROSS-2019, Chapters 1 and 4]. No equation is evaluated.

        """
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if not self.contains(value):
            raise ValueError(f"{name} lies outside {self!r}")
        return value


@dataclass(frozen=True, slots=True)
class ProbabilitySimplexConstraint:
    """A non-empty probability-vector constraint with unit-sum tolerance.

    Args:
        tolerance: Finite non-negative absolute tolerance for the unit sum.

    References:
        [EQ-DIST-CAT-001], [REF-ROSS-2019, Section 4.6].

    """

    tolerance: float = 1e-12

    @_source("REF-PYTHON-MATH", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate and normalize the configured comparison tolerance.

        Raises:
            TypeError: If ``tolerance`` is not real.
            ValueError: If ``tolerance`` is negative or non-finite.

        References:
            [REF-PYTHON-MATH]. This validates a software constraint and evaluates
            no probability equation.

        """
        checked = require_non_negative_finite_real(
            self.tolerance, name="tolerance"
        )
        object.__setattr__(self, "tolerance", checked)

    @_equation("EQ-DIST-CAT-001")
    @_source("REF-ROSS-2019", where="Section 4.6", relation="background")
    def validate(self, values: Iterable[object], *, name: str) -> tuple[float, ...]:
        """Validate and return a normalized non-empty probability vector.

        Args:
            values: Candidate probabilities.
            name: Parameter name used in indexed error messages.

        Returns:
            Probabilities divided by their near-unit computed total.

        Raises:
            TypeError: If an element is not real.
            ValueError: If the vector is empty, an element is outside ``[0,1]``,
                or its total differs from one beyond ``tolerance``.

        Equation:
            [EQ-DIST-CAT-001].

        References:
            [REF-ROSS-2019, Section 4.6].

        """
        checked = tuple(
            require_probability(value, name=f"{name}[{index}]")
            for index, value in enumerate(values)
        )
        if not checked:
            raise ValueError(f"{name} must contain at least one probability")
        total = math.fsum(checked)
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=self.tolerance):
            raise ValueError(f"{name} must sum to one; received {total!r}")
        return tuple(value / total for value in checked)

    @_equation("EQ-DIST-CAT-001")
    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    @_source("REF-ROSS-2019", where="Section 4.6", relation="background")
    def validate_parameter(
        self, values: Iterable[object], *, name: str
    ) -> tuple[float, ...]:
        """Validate a probability vector whose entries may carry derivatives.

        Without dual numbers or reverse-mode variables this is exactly
        :meth:`validate`. Otherwise the primal values are validated and the
        entries are divided by their (differentiable) sum, so the returned
        vector is the normalized function of the inputs (ADR-0090).

        Args:
            values: Candidate probabilities (reals or variables).
            name: Parameter name used in indexed error messages.

        Returns:
            Normalized probabilities.

        Raises:
            TypeError: If an element is not real.
            ValueError: If the primal vector is not a probability vector.

        Equation:
            [EQ-DIST-CAT-001].

        References:
            [REF-ROSS-2019, Section 4.6], [REF-GRIEWANK-WALTHER-2008, Chapter 3].

        """
        entries = tuple(values)
        if not any(is_variable(value) for value in entries):
            return self.validate(entries, name=name)
        self.validate((primal(v) if is_variable(v) else v for v in entries), name=name)
        total = admath.fsum(cast(tuple[float, ...], entries))
        return tuple(cast(float, value) / total for value in entries)


FINITE_REAL = RealIntervalConstraint()
PROBABILITY = RealIntervalConstraint(0.0, 1.0)
NON_NEGATIVE_FINITE = RealIntervalConstraint(0.0, None)
POSITIVE_FINITE = RealIntervalConstraint(0.0, None, lower_closed=False)
NON_NEGATIVE_INTEGER = IntegerIntervalConstraint(0, None)
POSITIVE_INTEGER = IntegerIntervalConstraint(1, None)
SIMPLEX = ProbabilitySimplexConstraint()

