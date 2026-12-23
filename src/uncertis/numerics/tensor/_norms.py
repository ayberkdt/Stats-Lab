"""Bounds of the spectral norm of a matrix in train form.

The spectral norm of a matrix with ``10^20`` rows cannot be computed by a
factorization. The cores give bounds from both sides: the triangle inequality for the
sum over the bonds from above, the image of any table from below.

Main entry points:
    ``product_bound``: upper bounds from the norms of the blocks of the cores.
    ``best_product``: a table of rank one with a large image.

Assumptions:
    The numbers are finite.

Common pitfalls:
    - The upper bound depends on the representation. A sum of products whose cores
      were rounded can have a larger bound than before.

References:
    [EQ-TEN-MPO-002].

"""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis.numerics.tensor._acting import MatrixCore
from uncertis.numerics.tensor._kernels import active_kernels
from uncertis.numerics.tensor.train import TensorTrain

__all__ = ["best_product", "product_bound"]

Rows = Sequence[Sequence[float]]


@_equation("EQ-TEN-MPO-002")
def product_bound(cores: Sequence[MatrixCore], kind: str) -> float:
    """Return the product of the matrices of the norms of all blocks.

    Args:
        cores: The cores.
        kind: ``"spectral"``, or ``"rows"`` and ``"columns"`` for the largest sum of
            absolute values in a row or a column.

    Returns:
        An upper bound of the same norm of the whole matrix.

    References:
        [EQ-TEN-MPO-002]. The triangle inequality for the sum over the bonds.

    """
    state, exponent = [1.0], 0
    for core in cores:
        before, after = len(core[0][0]), len(core[0][0][0])
        sizes = [
            [_block_norm(core, a, b, kind) for b in range(after)] for a in range(before)
        ]
        state = [
            math.fsum(s * line[b] for s, line in zip(state, sizes, strict=True))
            for b in range(after)
        ]
        top = max(state)
        if not top:
            return 0.0
        shift = math.frexp(top)[1]
        state = [math.ldexp(v, -shift) for v in state]
        exponent += shift
    return math.ldexp(state[0], exponent)


@_equation("EQ-TEN-MPO-002")
def _block_norm(core: MatrixCore, a: int, b: int, kind: str) -> float:
    """Return a norm of the matrix with the entries ``core[i][j][a][b]``.

    References:
        [EQ-TEN-MPO-002]. No equation of its own is evaluated.

    """
    part = [[m[a][b] for m in line] for line in core]
    if kind == "columns":
        part = [list(c) for c in zip(*part, strict=True)]
    if kind != "spectral":
        return max(math.fsum(map(abs, row)) for row in part)
    flat = [v for row in part for v in row]
    if not any(flat):
        return 0.0
    kernels = active_kernels()
    return kernels.svd(kernels.matrix(flat, len(part)))[1][0]


@_equation("EQ-TEN-MPO-002")
def best_product(cores: Sequence[MatrixCore], sweeps: int) -> TensorTrain:
    """Return a table ``x`` of rank one for which ``|A x| / |x|`` is large.

    Args:
        cores: The cores of ``A``.
        sweeps: Number of passes over all factors.

    References:
        [EQ-TEN-MPO-002]. For fixed other factors the best factor is an eigenvector
        of a small matrix.

    """
    kernels = active_kernels()
    # Factors that are neither constant nor of one sign see most directions.
    x = [
        [1.0 + 0.5 * math.cos(1.0 + 2.4 * j * (k + 1)) for j in range(len(core[0]))]
        for k, core in enumerate(cores)
    ]
    x = [[v / math.hypot(*line) for v in line] for line in x]
    images = [_image(core, v) for core, v in zip(cores, x, strict=True)]
    d = len(x)
    for _ in range(sweeps):
        right: list[list[list[float]]] = [[[1.0]]] * (d + 1)
        for k in range(d - 1, 0, -1):
            right[k] = _side(images[k], right[k + 1])
        left = [[1.0]]
        for k in range(d):
            form = _form(cores[k], left, right[k + 1])
            n = len(form)
            values, vectors = kernels.eigh(
                kernels.matrix([v for row in form for v in row], n)
            )
            best = max(range(n), key=values.__getitem__)
            x[k] = kernels.numbers(vectors)[best::n]
            images[k] = _image(cores[k], x[k])
            left = _side([list(zip(*m, strict=True)) for m in images[k]], left)
    return TensorTrain.from_vectors(x)


@_equation("EQ-TEN-MPO-002")
def _image(core: MatrixCore, x: Sequence[float]) -> list[list[list[float]]]:
    """Return ``sum_j A[i][j] x_j`` for every row ``i`` of a core.

    References:
        [EQ-TEN-MPO-002]. One index is summed.

    """
    return [
        [
            [math.fsum(v * m[a][b] for v, m in zip(x, line, strict=True)) for b in span]
            for a in range(len(line[0]))
        ]
        for line in core
        for span in (range(len(line[0][0])),)
    ]


@_equation("EQ-TEN-MPO-002")
def _times(a: Rows, b: Rows) -> list[list[float]]:
    """Return the product ``a b'`` of two small matrices.

    References:
        [EQ-TEN-MPO-002]. No equation of its own is evaluated.

    """
    return [[sum(p * q for p, q in zip(r, s, strict=True)) for s in b] for r in a]


@_equation("EQ-TEN-MPO-002")
def _side(image: Sequence[Rows], interface: Rows) -> list[list[float]]:
    """Return ``sum_i m_i S m_i'``, scaled to entries of size one.

    References:
        [EQ-TEN-MPO-002]. The interface of ``|A x|^2`` at the next bond.

    """
    n = len(image[0])
    total = [[0.0] * n for _ in range(n)]
    for m in image:
        # The interface is symmetric.
        for line, row in zip(total, _times(_times(m, interface), m), strict=True):
            for j, v in enumerate(row):
                line[j] += v
    top = max(max(map(abs, row)) for row in total) or 1.0
    return [[v / top for v in row] for row in total]


@_equation("EQ-TEN-MPO-002")
def _form(core: MatrixCore, left: Rows, right: Rows) -> list[list[float]]:
    """Return the quadratic form of ``|A x|^2`` in one factor of ``x``.

    References:
        [EQ-TEN-MPO-002]. The other factors are contained in the interfaces.

    """
    n = len(core[0])
    total = [[0.0] * n for _ in range(n)]
    for line in core:
        flat = [[v for row in m for v in row] for m in line]
        turned = [list(zip(*m, strict=True)) for m in line]
        # left * m * right, for every column
        parts = [_times(_times(left, m), right) for m in turned]
        weighted = [[v for row in part for v in row] for part in parts]
        for i, row in enumerate(_times(weighted, flat)):
            for j, v in enumerate(row):
                total[i][j] += v
    return total
