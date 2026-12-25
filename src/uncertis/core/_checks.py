"""Argument checks shared by modules in several domains."""

from __future__ import annotations

import cmath
import contextlib
import math
import random
from collections.abc import Iterable, Sequence
from numbers import Real

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
    require_probability,
)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def bounded_real(
    value: object, name: str, *, minimum: float = 0.0, strict: bool = False
) -> float:
    """Validate a finite real bounded below.

    Args:
        value: Candidate.
        name: Name used in messages.
        minimum: Lower bound.
        strict: Whether the bound is strict.

    Returns:
        The float.

    Raises:
        TypeError: If ``value`` is not real.
        ValueError: If non-finite or below the bound.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if result < minimum or (strict and result == minimum):
        relation = ">" if strict else ">="
        raise ValueError(f"{name} must be {relation} {minimum}")
    return result


@_source("REF-NIST-DLMF-GAMMA", where=None, relation="background")
def clamp_probability(value: float) -> float:
    """Clamp a nearly valid computed probability to the unit interval.

    Args:
        value: Floating result from a converged special-function expansion.

    Returns:
        ``value`` restricted to ``[0, 1]``.

    References:
        [REF-NIST-DLMF-GAMMA]. This is a roundoff guard and introduces no new
        mathematical equation.

    """
    return max(0.0, min(1.0, value))


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def confidence_level(confidence: float) -> float:
    """Return a confidence strictly inside ``(0, 1)``.

    Raises:
        TypeError: If the value is not real.
        ValueError: If it is outside ``(0, 1)``.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    level = require_finite_real(confidence, name="confidence")
    if not 0.0 < level < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    return level


@_source("REF-CASELLA-BERGER-2002", where="Chapter 9", relation="background")
def confidence_probability(value: float) -> float:
    """Validate a confidence level strictly between zero and one.

    Args:
        value: Candidate confidence level.

    Returns:
        Validated float confidence level.

    Raises:
        TypeError: If ``value`` is not real.
        ValueError: If ``value`` is non-finite or outside ``(0, 1)``.

    References:
        [REF-CASELLA-BERGER-2002, Chapter 9]. No equation is evaluated.

    """
    confidence = require_probability(value, name="confidence")
    if confidence in (0.0, 1.0):
        raise ValueError("confidence must be strictly between zero and one")
    return confidence


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def count_at_least(value: object, name: str, minimum: int = 1) -> int:
    """Validate an integer count with a lower limit.

    Args:
        value: Candidate count.
        name: Argument name used in error messages.
        minimum: Smallest admissible value.

    Returns:
        The count.

    Raises:
        ValueError: If ``value`` is not an integer of at least ``minimum``.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def finite_entries(values: Iterable[object], name: str) -> None:
    """Refuse a sequence with an entry that is infinite or not a number.

    Lists, tuples and arrays inside of the sequence are searched too. Only floats and
    complex numbers can be infinite. Fractions, dual numbers, intervals and other
    objects pass, so functions that are differentiated or enclosed can use this check.

    Args:
        values: The entries.
        name: Name used in the message.

    Raises:
        ValueError: If an entry is not finite.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(values, (list, tuple)):  # quick answer for plain numbers
        with contextlib.suppress(TypeError, ValueError, OverflowError):
            if all(map(math.isfinite, values)):
                return
    for value in values:
        if isinstance(value, (float, complex)):
            if not cmath.isfinite(value):
                raise ValueError(f"{name} must be finite")
        elif isinstance(value, (list, tuple)):
            finite_entries(value, name)
        elif hasattr(value, "tolist"):  # arrays and single numbers of NumPy
            plain = value.tolist()
            finite_entries(plain if isinstance(plain, list) else (plain,), name)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def finite_real(value: object, name: str) -> float:
    """Return a finite float or raise.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def finite_value(value: object, name: str) -> float:
    """Validate one finite objective or residual value.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    return require_finite_real(value, name=name)


@_equation("EQ-AERO-RECON-001")
def integer_at_least(value: object, name: str, minimum: int = 1) -> int:
    """Return an integer at least ``minimum``.

    Args:
        value: Candidate integer.
        name: Name used in error messages.
        minimum: Smallest allowed value.

    Returns:
        The value.

    Raises:
        TypeError: If ``value`` is not an ``int`` (``bool`` is rejected).
        ValueError: If it is smaller than ``minimum``.

    References:
        [EQ-AERO-RECON-001]. No equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def integer_at_least_one(value: object, *, name: str) -> int:
    """Validate a positive integer unit number.

    Args:
        value: Candidate integer.
        name: Field name for error messages.

    Returns:
        The integer.

    Raises:
        TypeError: If ``value`` is not an integer (booleans are rejected).
        ValueError: If it is below one.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be at least one")
    return value


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def interval_ends(interval: Sequence[object], name: str) -> tuple[float, float]:
    """Return the two ends of an interval, finite and in ascending order.

    Raises:
        TypeError: If an end is not a real number.
        ValueError: If there are not two finite ends or they do not ascend.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    ends = [finite_real(value, name) for value in interval]
    if len(ends) != 2 or not ends[0] < ends[1]:
        raise ValueError(f"{name} must have two increasing ends")
    return ends[0], ends[1]


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def known_labels(labels: Iterable[object] | None, name: str) -> None:
    """Refuse a missing label in a list of groups, categories or symbols.

    A value that is not a number is different from itself. As a label it opens a group
    of its own for one reading, and counts, degrees of freedom and variances change
    without a word. ``None`` is an ordinary label here.

    Args:
        labels: The labels, or ``None`` where the argument was left out.
        name: Name used in the message.

    Raises:
        ValueError: If a label, or a part of a label that is a tuple, is not equal to
            itself.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    for label in labels or ():
        if isinstance(label, tuple):
            known_labels(label, name)
        elif label != label:
            raise ValueError(f"{name} must not hold NaN as a label")


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def known_number(value: object, name: str) -> float:
    """Return a real number that may be infinite but is not missing.

    Every comparison with NaN is false. A limit, a time or the argument of a
    distribution function that is missing would therefore give 0, 1 or "no" instead of
    an error. Infinite values have a meaning in these places.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If it is NaN.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if type(value) is float and value == value:  # quick answer for the usual case
        return value
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if math.isnan(number):
        raise ValueError(f"{name} must not be NaN")
    return number


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def largest_error(values: Iterable[float]) -> float:
    """Return the largest absolute value, and ``inf`` if one is not a number.

    ``max`` passes over entries that are not numbers unless they come first. A failed
    calculation would then look like one with a small error.

    Args:
        values: Differences or residuals; the result is zero without any.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    largest = 0.0
    for value in values:
        size = abs(value)
        if not size <= largest:
            largest = math.inf if math.isnan(size) else size
    return largest


@_source("REF-CURTIS-2014", where=None, relation="background")
def non_negative_real(value: object, name: str) -> float:
    """Return a finite non-negative real.

    Args:
        value: Candidate number.
        name: Name used in error messages.

    Returns:
        The value as ``float``.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If it is not finite and non-negative.

    References:
        [REF-CURTIS-2014]. No equation is evaluated.

    """
    result = require_finite_real(value, name=name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def nonblank_string(value: object, *, name: str) -> str:
    """Validate non-empty text.

    Args:
        value: Candidate text.
        name: Field name for error messages.

    Returns:
        The text.

    Raises:
        TypeError: If ``value`` is not a string.
        ValueError: If it is blank.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must not be empty")
    return value


@_equation("EQ-MEAS-OBS-005")
def nonempty_text(value: object, name: str) -> str:
    """Return a nonempty text value.

    Args:
        value: Candidate text.
        name: Field name for the message.

    Returns:
        The stripped text.

    Raises:
        ValueError: If the value is not nonempty text.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def nonzero_count(value: object, *, name: str) -> int:
    """Validate a positive integer.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    number = require_non_negative_integer(value, name=name)
    if number == 0:
        raise ValueError(f"{name} must be positive")
    return number


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def open_level(value: float, name: str = "level") -> float:
    """Return a finite level strictly inside ``(0, 1)``.

    Raises:
        TypeError: If the value is not real.
        ValueError: If the value is outside ``(0, 1)``.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    level = require_finite_real(value, name=name)
    if not 0.0 < level < 1.0:
        raise ValueError(f"{name} must lie strictly between zero and one")
    return level


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def positive_float(value: float, name: str) -> float:
    """Return a finite positive float.

    Raises:
        ValueError: If ``value`` is not finite and positive.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is
        evaluated.

    """
    number = float(value)
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return number


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def positive_int(value: object, name: str) -> int:
    """Return ``value`` as a positive integer or raise.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def positive_integer(value: object, name: str) -> int:
    """Return ``value`` if it is a positive integer.

    Raises:
        ValueError: Otherwise.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@_source(
    "REF-PYTHON-DATAMODEL",
    where="Python 3.12 Data Model, Sections 3.2.4.1–3.2.4.2",
    review="locator_checked",
    relation="background",
)
def positive_real(value: object, name: str) -> float:
    """Return a finite strictly positive real.

    Args:
        value: Candidate number.
        name: Argument name for messages.

    Returns:
        The value as a float.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If ``value`` is not finite and positive.

    References:
        [REF-PYTHON-DATAMODEL]. A software validator; no equation.

    """
    number = require_finite_real(value, name=name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


@_source("REF-MATSUMOTO-NISHIMURA-1998", where=None, relation="background")
def integer_seed(seed: object) -> int:
    """Return a seed if it is an integer.

    Raises:
        TypeError: Otherwise.

    References:
        [REF-MATSUMOTO-NISHIMURA-1998]. No equation is evaluated.

    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    return seed


@_source("REF-MATSUMOTO-NISHIMURA-1998", where=None, relation="background")
def seeded_generator(seed: int | None) -> random.Random:
    """Return ``random.Random(seed)`` for an integer seed or ``None``.

    ``random.Random`` also takes a float. A seed that is no number then gives other
    draws in every run without a word, because the hash of ``nan`` depends on the
    object.

    Args:
        seed: Integer seed; ``None`` draws fresh entropy from the system.

    Returns:
        A new generator.

    Raises:
        TypeError: If ``seed`` is neither an integer nor ``None``.

    References:
        [REF-MATSUMOTO-NISHIMURA-1998]. No equation is evaluated.

    """
    return random.Random(None if seed is None else integer_seed(seed))


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def strict_positive_real(value: object, name: str) -> float:
    """Validate a finite positive real number.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result
