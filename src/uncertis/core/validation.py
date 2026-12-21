"""Shared input validation with no upward package dependencies."""

from __future__ import annotations

import math
from collections.abc import Iterable
from numbers import Complex, Real

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source


@_source(
    "REF-PYTHON-DATAMODEL",
    where="Python 3.12 Data Model, Section 3.2.4.1",
    review="locator_checked",
    relation="background",
)
def require_non_negative_integer(value: object, *, name: str) -> int:
    """Validate and return a non-negative integer.

    Args:
        value: Candidate integer. Boolean values are rejected even though
            ``bool`` is an ``int`` subclass in Python.
        name: Parameter name used in an error message.

    Returns:
        The validated integer.

    Raises:
        TypeError: If ``value`` is not an integer.
        ValueError: If ``value`` is negative.

    References:
        [REF-PYTHON-DATAMODEL]. This is a software-domain validator and does
        not evaluate a mathematical equation.

    """
    if type(value) is int and value >= 0:
        return value  # fast path: an exact non-negative ``int``
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


@_equation("EQ-PROB-001")
@_source("REF-KOLMOGOROV-1956", where="Chapter I, Section 2", relation="background")
def require_probability(value: object, *, name: str = "p") -> float:
    """Validate and return a finite probability in the closed unit interval.

    Args:
        value: Candidate real number.
        name: Parameter name used in an error message.

    Returns:
        The probability as a ``float``.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If ``value`` is non-finite or lies outside ``[0, 1]``.

    References:
        [EQ-PROB-001], [REF-KOLMOGOROV-1956].

    """
    if type(value) is float and 0.0 <= value <= 1.0:
        # Fast path: the comparison is False for NaN and for values outside [0, 1].
        return value
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be finite and lie in [0, 1]")
    return result


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.isfinite",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
@_scientific_method(
    "uncertis.require_finite_real", operation="numerics.validation.finite_real"
)
def require_finite_real(value: object, *, name: str) -> float:
    """Validate and return a finite real number.

    Args:
        value: Candidate real number. Boolean values are rejected.
        name: Parameter name used in an error message.

    Returns:
        The finite value as a ``float``.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If ``value`` is NaN or infinite.

    References:
        [REF-PYTHON-MATH]. This is a numerical-domain validator and evaluates no
        mathematical equation.

    """
    if type(value) is float and math.isfinite(value):
        # Fast path for the common case; the ABC check below is slow.
        return value
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@_source(
    "REF-PYTHON-CMATH",
    where='Section "Classification functions": cmath.isfinite',
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (docs.python.org).",
)
def require_finite_complex(value: object, *, name: str) -> complex:
    """Validate and return a finite complex number.

    Args:
        value: Candidate real or complex number. Boolean values are rejected.
        name: Parameter name used in an error message.

    Returns:
        The value as a built-in ``complex`` with finite components.

    Raises:
        TypeError: If ``value`` is not a complex-number instance.
        ValueError: If its real or imaginary component is NaN or infinite.

    References:
        [REF-PYTHON-CMATH, Section "Classification functions": cmath.isfinite]. This is
        a numerical-domain validator and evaluates no mathematical equation.

    """
    if isinstance(value, bool) or not isinstance(value, Complex):
        raise TypeError(f"{name} must be a real or complex number")
    result = complex(value)
    if not math.isfinite(result.real) or not math.isfinite(result.imag):
        raise ValueError(f"{name} must have finite real and imaginary parts")
    return result


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.isfinite",
    review="locator_checked",
    relation="background",
)
def require_non_negative_finite_real(value: object, *, name: str) -> float:
    """Validate and return a finite non-negative real number.

    Args:
        value: Candidate real number. Boolean values are rejected.
        name: Parameter name used in an error message.

    Returns:
        The finite non-negative value as a ``float``.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If ``value`` is negative, NaN, or infinite.

    References:
        [REF-PYTHON-MATH]. This is a numerical-domain validator and evaluates no
        mathematical equation.

    """
    result = require_finite_real(value, name=name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


@_source(
    "REF-NIST-EDA",
    where=None,
    review="pending",
    relation="background",
    note=(
        "Sections on EDA techniques assume numeric observations but do not "
        "specify the finite-number coercion, empty-input behavior, or callable "
        "input contract."
    ),
)
def coerce_finite_sample(
    values: Iterable[object], *, name: str = "values"
) -> tuple[float, ...]:
    """Materialize a non-empty iterable of finite real observations.

    Args:
        values: Observations to validate and materialize once.
        name: Parameter name used in an error message.

    Returns:
        An immutable tuple of finite floating-point observations.

    Raises:
        TypeError: If an observation is not a real number.
        ValueError: If the sample is empty or contains a non-finite value.

    References:
        [REF-NIST-EDA]. This validator establishes the finite-sample domain and
        does not itself evaluate a statistical equation.

    """
    result: list[float] = []
    isfinite = math.isfinite
    for index, value in enumerate(values):
        if type(value) is float and isfinite(value):
            result.append(value)  # fast path: exact finite float
            continue
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name}[{index}] must be a real number")
        observation = float(value)
        if not math.isfinite(observation):
            raise ValueError(f"{name}[{index}] must be finite")
        result.append(observation)
    if not result:
        raise ValueError(f"{name} must contain at least one observation")
    return tuple(result)
