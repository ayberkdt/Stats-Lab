"""Stability of linear systems with random coefficients.

A stable machine can lose its stability to noise in a stiffness or in a gain, and
an unstable one can gain it. For ``dX = A X dt + sum_j B_j X dW_j`` there are two
answers, and they differ. The mean square may grow while almost every path decays,
because rare paths grow very large. ``mean_square_rate`` gives the growth of
``E|X|^2`` ([EQ-SDE-STAB-001]) and ``almost_sure_rate`` the growth of a typical
path, the largest exponent of Lyapunov ([EQ-SDE-STAB-002]).

Main entry points:
    ``mean_square_rate``: any number of states.
    ``almost_sure_rate``: two states.

Assumptions:
    White noise. A noise with a memory is added as a further state.

Common pitfalls:
    - A design for safety uses the mean square. The rate of a typical path says
      nothing about the rare ones.
    - For a noise that is a limit of physical noises the calculus is that of
      Stratonovich, and the two calculi give different rates.

References:
    [EQ-SDE-STAB-001], [EQ-SDE-STAB-002], [REF-KHASMINSKII-2012].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.dynamics.control.riccati import plus, times, transposed
from uncertis.dynamics.stochastic.grid import DiffusionGrid
from uncertis.dynamics.stochastic.process import DiffusionProcess
from uncertis.numerics import admath
from uncertis.numerics.linalg import as_matrix
from uncertis.numerics.linalg.nonsymmetric import eigen_nonsymmetric

__all__ = ["almost_sure_rate", "mean_square_rate"]

Matrix = tuple[tuple[float, ...], ...]
Rows = Sequence[Sequence[float]]


@_equation("EQ-SDE-STAB-001")
def _system(
    matrix: Rows, noises: Sequence[Rows], calculus: str
) -> tuple[Matrix, list[Matrix]]:
    """Return the checked matrices in the calculus of Ito.

    Raises:
        ValueError: If shapes do not fit or the calculus is unknown.

    References:
        [EQ-SDE-STAB-001]. The calculus of Stratonovich adds half of the squared
        noise matrices to the drift.

    """
    if calculus not in ("ito", "stratonovich"):
        raise ValueError("calculus must be 'ito' or 'stratonovich'")
    a: Matrix = as_matrix(matrix, name="matrix", square=True)
    parts: list[Matrix] = [as_matrix(b, name="noise", square=True) for b in noises]
    if any(len(b) != len(a) for b in parts):
        raise ValueError("every noise matrix needs the size of the system")
    if calculus == "stratonovich":
        for b in parts:
            a = plus(a, times(b, b), 0.5)
    return a, parts


@_equation("EQ-SDE-STAB-001")
@_source("REF-KHASMINSKII-2012", where=None, relation="background")
def mean_square_rate(
    matrix: Rows,
    noises: Sequence[Rows],
    *,
    calculus: Literal["ito", "stratonovich"] = "ito",
) -> float:
    """Return the rate with which the mean square of the state grows.

    Args:
        matrix: ``A``.
        noises: The matrices ``B_j``.
        calculus: ``"ito"`` or ``"stratonovich"``.

    Returns:
        ``lim log(E|X_t|^2) / t``. The system is stable in the mean square exactly
        if the rate is negative.

    Raises:
        ValueError: If the shapes do not fit.

    Equation:
        [EQ-SDE-STAB-001].

    References:
        [EQ-SDE-STAB-001], [REF-KHASMINSKII-2012].

    """
    a, parts = _system(matrix, noises, calculus)
    n = len(a)
    pairs = [(i, j) for i in range(n) for j in range(i + 1)]
    columns = []
    for p, q in pairs:
        unit = tuple(
            tuple(1.0 if (i, j) in ((p, q), (q, p)) else 0.0 for j in range(n))
            for i in range(n)
        )
        image = times(a, unit)
        total = plus(image, transposed(image))
        for b in parts:
            total = plus(total, times(times(b, unit), transposed(b)))
        columns.append([total[i][j] for i, j in pairs])
    values, _ = eigen_nonsymmetric(transposed(columns))
    return max(v.real for v in values)


@_equation("EQ-SDE-STAB-002")
@_source("REF-KHASMINSKII-2012", where=None, relation="background")
def almost_sure_rate(
    matrix: Rows,
    noises: Sequence[Rows],
    *,
    calculus: Literal["ito", "stratonovich"] = "ito",
    cells: int = 720,
) -> float:
    """Return the largest exponent of Lyapunov of a system with two states.

    The angle of the state is itself a diffusion on a circle. Its equilibrium
    weights the momentary growth ([EQ-SDE-STAB-002]), so that no simulation is
    needed.

    Args:
        matrix: ``A``.
        noises: The matrices ``B_j``.
        calculus: ``"ito"`` or ``"stratonovich"``.
        cells: Number of cells for the angle.

    Returns:
        ``lim log|X_t| / t``, the same for almost every path.

    Raises:
        ValueError: If the system does not have two states.
        ArithmeticError: If the angle has more than one equilibrium.

    Equation:
        [EQ-SDE-STAB-002].

    References:
        [EQ-SDE-STAB-002], [REF-KHASMINSKII-2012].

    """
    a, parts = _system(matrix, noises, calculus)
    if len(a) != 2:
        raise ValueError("the angle is a single number only for two states")
    integer_at_least(cells, "cells", minimum=8)

    @_equation("EQ-SDE-STAB-002")
    def seen(m: Matrix, left: Sequence[Any], right: Sequence[Any]) -> Any:
        """Return ``left' M right``.

        References:
            [EQ-SDE-STAB-002]. A product with two entries.

        """
        return sum(
            m[i][j] * left[i] * right[j] for i in range(2) for j in range(2) if m[i][j]
        )

    @_equation("EQ-SDE-STAB-002")
    def frame(angle: Any) -> tuple[list[Any], list[Any]]:
        """Return the direction of the state and the one across.

        References:
            [EQ-SDE-STAB-002]. Two unit vectors.

        """
        c, s = admath.cos(angle), admath.sin(angle)
        return [c, s], [-s, c]

    @_equation("EQ-SDE-STAB-002")
    def drift(t: Any, x: Sequence[Any]) -> list[Any]:
        """Return the drift of the angle.

        References:
            [EQ-SDE-STAB-002]. The second term is the correction of Ito.

        """
        u, v = frame(x[0])
        return [seen(a, v, u) - sum(seen(b, u, u) * seen(b, v, u) for b in parts)]

    @_equation("EQ-SDE-STAB-002")
    def noise(t: Any, x: Sequence[Any]) -> list[list[Any]]:
        """Return the noise of the angle.

        References:
            [EQ-SDE-STAB-002]. One entry per noise matrix.

        """
        u, v = frame(x[0])
        return [[seen(b, v, u) for b in parts] or [0.0]]

    @_equation("EQ-SDE-STAB-002")
    def growth(angle: float) -> float:
        """Return the mean growth of ``log|X|`` at an angle.

        References:
            [EQ-SDE-STAB-002]. The formula of Ito for the logarithm.

        """
        u, v = frame(angle)
        return float(seen(a, u, u)) + 0.5 * math.fsum(
            float(seen(b, v, u)) ** 2 - float(seen(b, u, u)) ** 2 for b in parts
        )

    grid = DiffusionGrid(
        DiffusionProcess(drift, noise, 1), [(0.0, math.pi, cells)], edges="periodic"
    )
    density = grid.stationary()
    return grid.volume * math.fsum(
        p * growth(x[0]) for p, x in zip(density, grid.centers, strict=True)
    )
