"""Private helpers shared by modules of ``uncertis.measurement.design.metrology``."""

from __future__ import annotations

from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real
from uncertis.core.validation import require_non_negative_integer
from uncertis.numerics.linalg.dense import Matrix, Vector


@_equation("EQ-MEAS-DES-008")
def block(matrix: Matrix, rows: Sequence[int], cols: Sequence[int]) -> Matrix:
    """Return the submatrix with the given rows and columns.

    References:
        [EQ-MEAS-DES-008]. No equation is evaluated.

    """
    return tuple(tuple(matrix[i][j] for j in cols) for i in rows)


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
def count(value: int, name: str, *, minimum: int) -> int:
    """Return an integer count of at least ``minimum``.

    References:
        Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

    """
    number = require_non_negative_integer(value, name=name)
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return number


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
def point(value: object) -> Vector:
    """Normalize a scalar or a sequence into a design-point vector.

    References:
        Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

    """
    if isinstance(value, Sequence) and not isinstance(value, str):
        return tuple(finite_real(x, "design point") for x in value)
    return (finite_real(value, "design point"),)
