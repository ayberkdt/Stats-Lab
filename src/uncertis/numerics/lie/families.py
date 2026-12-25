"""Lie algebras by name, each with exact matrices.

The names follow the usual tables. The basis of the algebras of motions starts with the
rotations, then come velocities, positions and time.

====================  =========================================================
``gl(n)``, ``sl(n)``  all matrices, matrices with trace zero
``so(n)``             skew-symmetric matrices, the rotations
``so(p,q)``           generators that keep ``p`` squares minus ``q`` squares
``su(n)``             skew-Hermitian matrices with trace zero, written with real blocks
``sp(2n)``            linear Hamiltonian systems with ``n`` degrees of freedom
``se(n)``             motions of a rigid body: rotations and translations
``se_k(n)``           rotations and ``k`` vectors; ``se_2(3)`` has velocity and position
``gal(3)``            changes of the inertial frame: ``se_2(3)`` and time
``aff(n)``            all linear maps and translations
``t(n)``, ``n(n)``    upper triangular matrices, with and without diagonal
``heis(n)``           ``n`` pairs ``[q_i, p_i] = z``
``r(n)``              vectors that commute
====================  =========================================================

Main entry points:
    ``named_algebra``: the algebra with a name of this table.

Assumptions:
    All algebras are algebras over the real numbers.

Common pitfalls:
    - ``so(3)`` has the brackets ``[r1, r2] = r3``; in larger algebras ``rij`` turns the
      axis ``j`` towards the axis ``i``.

References:
    [EQ-LIE-ALG-001], [REF-HALL-2015].

"""

from __future__ import annotations

import itertools
import re

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.lie.algebra import LieAlgebra

__all__ = ["named_algebra"]

Grid = list[list[int]]

_NAME = re.compile(r"([a-z]+)(?:_(\d+))?\((\d+)(?:,(\d+))?\)")


@_equation("EQ-LIE-ALG-001")
@_source("REF-HALL-2015", where=None, relation="background")
def named_algebra(name: str) -> LieAlgebra:
    """Return a Lie algebra of the table of this module.

    Args:
        name: For example ``"so(3)"``, ``"se(3)"``, ``"so(3,1)"`` or ``"se_2(3)"``.

    Raises:
        ValueError: If the name is unknown or a number does not fit.

    References:
        [EQ-LIE-ALG-001], [REF-HALL-2015].

    """
    found = _NAME.fullmatch(name.replace(" ", "").lower())
    if found is None:
        raise ValueError(f"unknown Lie algebra {name!r}")
    kind, copies, first, second = found.groups()
    n, q = int(first), int(second or 0)
    if second and kind != "so":
        raise ValueError(f"unknown Lie algebra {name!r}")
    if copies and kind != "se":
        raise ValueError(f"unknown Lie algebra {name!r}")
    if n < 1:
        raise ValueError(f"{name!r} is empty")
    if kind == "so":
        parts = _orthogonal(n, q)
    elif kind == "se":
        parts = _motions(n, int(copies or 1))
    elif kind in _MAKERS:
        parts = _MAKERS[kind](n)
    else:
        raise ValueError(f"unknown Lie algebra {name!r}")
    if not parts:
        raise ValueError(f"{name!r} is empty")
    if kind == "r":
        return LieAlgebra(tuple(parts), {})
    return LieAlgebra.from_matrices(list(parts.values()), list(parts))


@_source("REF-HALL-2015", where=None, relation="background")
def _zero(size: int) -> Grid:
    """Return a matrix of zeros.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    return [[0] * size for _ in range(size)]


@_source("REF-HALL-2015", where=None, relation="background")
def _unit(size: int, *entries: tuple[int, int, int]) -> Grid:
    """Return a matrix with a few entries ``(row, column, value)``.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    matrix = _zero(size)
    for i, j, v in entries:
        matrix[i][j] += v
    return matrix


@_source("REF-HALL-2015", where=None, relation="background")
def _general(n: int) -> dict[str, Grid]:
    """Return the basis of all matrices.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    return {
        f"e{i + 1}{j + 1}": _unit(n, (i, j, 1))
        for i, j in itertools.product(range(n), repeat=2)
    }


@_source("REF-HALL-2015", where=None, relation="background")
def _special(n: int) -> dict[str, Grid]:
    """Return a basis of the matrices with trace zero.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    parts = {f"h{i + 1}": _unit(n, (i, i, 1), (i + 1, i + 1, -1)) for i in range(n - 1)}
    parts.update((k, m) for k, m in _general(n).items() if k[1] != k[2])
    return parts


@_source("REF-HALL-2015", where=None, relation="background")
def _orthogonal(p: int, q: int, size: int = 0) -> dict[str, Grid]:
    """Return the generators that keep ``p`` squares minus ``q`` squares.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    size = size or p + q
    if (p, q) == (3, 0):
        return {
            f"r{i + 1}": _unit(size, (k, j, 1), (j, k, -1))
            for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        }
    parts = {}
    for i, j in itertools.combinations(range(p + q), 2):
        # Both axes have the same sign, or the generator is symmetric (a boost).
        sign = -1 if (i < p) == (j < p) else 1
        parts[f"r{i + 1}{j + 1}"] = _unit(size, (i, j, sign), (j, i, 1))
    return parts


@_source("REF-HALL-2015", where=None, relation="background")
def _unitary(n: int) -> dict[str, Grid]:
    """Return a basis of the skew-Hermitian matrices with trace zero, with real blocks.

    A complex entry ``a + b i`` becomes the block ``[[a, -b], [b, a]]``.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    parts = {}
    for i, j in itertools.combinations(range(n), 2):
        a, b, c, d = 2 * i, 2 * i + 1, 2 * j, 2 * j + 1
        parts[f"a{i + 1}{j + 1}"] = _unit(
            2 * n, (a, c, 1), (b, d, 1), (c, a, -1), (d, b, -1)
        )
        parts[f"s{i + 1}{j + 1}"] = _unit(
            2 * n, (a, d, -1), (b, c, 1), (c, b, -1), (d, a, 1)
        )
    for i in range(n - 1):
        a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        parts[f"d{i + 1}"] = _unit(2 * n, (a, b, -1), (b, a, 1), (c, d, 1), (d, c, -1))
    return parts


@_source("REF-HALL-2015", where=None, relation="background")
def _symplectic(size: int) -> dict[str, Grid]:
    """Return a basis of the matrices of linear Hamiltonian systems.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    if size % 2:
        raise ValueError("sp(2n) needs an even number")
    n = size // 2
    parts = {
        f"a{i + 1}{j + 1}": _unit(size, (i, j, 1), (n + j, n + i, -1))
        for i, j in itertools.product(range(n), repeat=2)
    }
    for i, j in itertools.combinations_with_replacement(range(n), 2):
        more = () if i == j else ((j, n + i, 1),)
        parts[f"b{i + 1}{j + 1}"] = _unit(size, (i, n + j, 1), *more)
        more = () if i == j else ((n + j, i, 1),)
        parts[f"c{i + 1}{j + 1}"] = _unit(size, (n + i, j, 1), *more)
    return parts


@_source("REF-HALL-2015", where=None, relation="background")
@_source("REF-BARRAU-BONNABEL-2017", where=None, relation="background")
def _motions(n: int, copies: int) -> dict[str, Grid]:
    """Return rotations and ``copies`` vectors.

    References:
        [REF-HALL-2015], [REF-BARRAU-BONNABEL-2017]. No numbered equation is evaluated.

    """
    if copies < 1:
        raise ValueError("se_k(n) needs at least one vector")
    size = n + copies
    parts = _orthogonal(n, 0, size) if n > 1 else {}
    letters = {1: ("p",), 2: ("v", "p")}.get(
        copies, tuple(f"v{c + 1}_" for c in range(copies))
    )
    for c, letter in enumerate(letters):
        for i in range(n):
            parts[f"{letter}{i + 1}"] = _unit(size, (i, n + c, 1))
    return parts


@_source("REF-HALL-2015", where=None, relation="background")
def _galilei(n: int) -> dict[str, Grid]:
    """Return rotations, changes of the velocity, translations and time.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    parts = _motions(n, 2)
    parts["t"] = _unit(n + 2, (n, n + 1, 1))
    return parts


@_source("REF-HALL-2015", where=None, relation="background")
def _affine(n: int) -> dict[str, Grid]:
    """Return all linear maps and translations.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    parts = {
        f"e{i + 1}{j + 1}": _unit(n + 1, (i, j, 1))
        for i, j in itertools.product(range(n), repeat=2)
    }
    parts.update((f"p{i + 1}", _unit(n + 1, (i, n, 1))) for i in range(n))
    return parts


@_source("REF-HALL-2015", where=None, relation="background")
def _triangular(n: int) -> dict[str, Grid]:
    """Return the upper triangular matrices.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    return {k: m for k, m in _general(n).items() if k[1] <= k[2]}


@_source("REF-HALL-2015", where=None, relation="background")
def _strictly_triangular(n: int) -> dict[str, Grid]:
    """Return the upper triangular matrices without diagonal.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    return {k: m for k, m in _general(n).items() if k[1] < k[2]}


@_source("REF-HALL-2015", where=None, relation="background")
def _heisenberg(n: int) -> dict[str, Grid]:
    """Return ``n`` pairs of vectors and the center.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    parts = {f"q{i + 1}": _unit(n + 2, (0, i + 1, 1)) for i in range(n)}
    parts.update((f"p{i + 1}", _unit(n + 2, (i + 1, n + 1, 1))) for i in range(n))
    parts["z"] = _unit(n + 2, (0, n + 1, 1))
    return parts


@_source("REF-HALL-2015", where=None, relation="background")
def _commuting(n: int) -> dict[str, Grid]:
    """Return names of vectors that commute; no matrices are needed.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    return {f"e{i + 1}": [] for i in range(n)}


_MAKERS = {
    "gl": _general,
    "sl": _special,
    "su": _unitary,
    "sp": _symplectic,
    "gal": _galilei,
    "aff": _affine,
    "t": _triangular,
    "n": _strictly_triangular,
    "heis": _heisenberg,
    "r": _commuting,
}
