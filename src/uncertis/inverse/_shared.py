"""Private helpers shared by modules of ``uncertis.inverse``."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg.dense import Vector


@_equation("EQ-INV-PDE2-001")
def int_at_least(name: str, value: object, minimum: int) -> int:
    """Validate an integer lower bound.

    Args:
        name: Argument name.
        value: Candidate.
        minimum: Smallest allowed value.

    Returns:
        The integer.

    Raises:
        TypeError: If ``value`` is not an integer.
        ValueError: If ``value < minimum``.

    References:
        [EQ-INV-PDE2-001]. Input validation only.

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
def is_finite(values: Sequence[float]) -> bool:
    """Return whether every entry is finite.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].

    """
    return all(math.isfinite(v) for v in values)


@_equation("EQ-MEAS-DES-063")
def matvec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float]:
    """Return ``A x``.

    Args:
        matrix: Rectangular matrix.
        vector: Vector with one entry per column.

    Returns:
        The product.

    References:
        [EQ-MEAS-DES-063]. The matrix-vector product.

    """
    return [
        math.fsum(a * b for a, b in zip(row, vector, strict=True)) for row in matrix
    ]


@_equation("EQ-INV-LG-008")
def normals(generator: random.Random, size: int) -> Vector:
    """Return ``size`` independent standard normal draws.

    References:
        [EQ-INV-LG-008].

    """
    return tuple(generator.gauss(0.0, 1.0) for _ in range(size))
