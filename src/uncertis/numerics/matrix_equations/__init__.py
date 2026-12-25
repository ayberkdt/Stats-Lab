"""Equations whose unknown is a matrix, for full and for large sparse matrices.

Guide: docs/foundations/large-linear-systems.md. The decisions are recorded in ADR-0650
and ADR-0651.

Main entry points:
    ``solve_sylvester``, ``solve_stein``: ``A X + X B = C`` and ``X - A X B = C``, with
        the separation that tells how much a change of ``C`` can do.
    ``lyapunov_factor``, ``StableForm``: a triangular factor of a covariance, computed
        without the covariance.
    ``low_rank_lyapunov``, ``low_rank_riccati``: covariances and feedback for systems
        with thousands of states and a few inputs or outputs, with a bound of the error.
    ``decay_rate``: a proved rate at which the energy of every solution falls.
    ``ShiftedSystem``: linear systems ``(A + p M) x = b`` for several numbers ``p``.

Assumptions:
    The low-rank functions need a stable system. Their bounds need a system whose energy
    falls from every start, which is more than stability.

Common pitfalls:
    - The approximation of low rank lies below the solution, so a variance from the
      factor alone is too small. ``LowRankSolution.quadratic`` gives both bounds.

References:
    [EQ-MATEQ-SYL-001], [EQ-MATEQ-LYAP-001], [EQ-MATEQ-ADI-001], [EQ-MATEQ-ADI-003],
    [REF-SIMONCINI-2016].

"""

from uncertis.numerics.matrix_equations.coercivity import decay_rate
from uncertis.numerics.matrix_equations.dense import (
    MatrixSolution,
    StableForm,
    lyapunov_factor,
    solve_stein,
    solve_sylvester,
)
from uncertis.numerics.matrix_equations.low_rank import (
    LowRankSolution,
    low_rank_lyapunov,
    low_rank_riccati,
)
from uncertis.numerics.matrix_equations.shifted import ShiftedSystem

__all__ = [
    "LowRankSolution",
    "MatrixSolution",
    "ShiftedSystem",
    "StableForm",
    "decay_rate",
    "low_rank_lyapunov",
    "low_rank_riccati",
    "lyapunov_factor",
    "solve_stein",
    "solve_sylvester",
]
