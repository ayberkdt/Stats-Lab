"""Proved rates of decay for large sparse systems.

References:
    [REF-RUMP-2006].

"""

from __future__ import annotations

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import CSRMatrix, sparse_add
from uncertis.numerics.matrix_equations._definite import smallest_ratio
from uncertis.numerics.matrix_equations.shifted import Rows, ShiftedSystem, Sparse


@_equation("EQ-MATEQ-DECAY-001")
@_source("REF-RUMP-2006", where=None, relation="background")
def decay_rate(
    state: Rows | Sparse | ShiftedSystem, mass: Rows | Sparse | None = None
) -> float:
    """Return a number ``a > 0`` with ``x' A x <= -a x' M x`` for all ``x``.

    Every solution of ``M x' = A x`` then falls at least as fast as ``exp(-a t)`` in the
    norm ``(x' M x)^(1/2)``.

    Args:
        state: The matrix ``A``, sparse or as rows.
        mass: The symmetric positive definite matrix ``M``; one if it is left out.

    Raises:
        ValueError: If there is no such number. The system may be stable all the same;
            then its energy grows for some starts before it falls.

    References:
        [EQ-MATEQ-DECAY-001], [REF-RUMP-2006]. No other equation is evaluated.

    """
    system = state if isinstance(state, ShiftedSystem) else ShiftedSystem(state, mass)
    if system.rate is None:
        try:
            system.rate = smallest_ratio(even_part(system.state), system.mass)
        except ValueError:
            raise ValueError("the energy of the system can grow") from None
    return system.rate


@_equation("EQ-MATEQ-DECAY-001")
@_source("REF-RUMP-2006", where=None, relation="background")
def even_part(state: CSRMatrix) -> CSRMatrix:
    """Return ``-(A + A')/2``.

    References:
        [EQ-MATEQ-DECAY-001], [REF-RUMP-2006]. No other equation is evaluated.

    """
    if state.symmetry_report().symmetric:
        return state.scale(-1.0)
    turned = state.transpose()
    return sparse_add(state, turned, alpha=-0.5, beta=-0.5)
