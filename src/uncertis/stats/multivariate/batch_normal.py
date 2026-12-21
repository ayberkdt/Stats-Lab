"""Batch log density of one multivariate normal law with one factorization.

``MultivariateNormal.log_pdf`` evaluates one point per call. Callers with a
sample or a design of ``n`` points pay Python call overhead and validation
``n`` times and, if they rebuild the law for every point, ``n`` Cholesky
factorizations. :func:`batch_log_pdf` reuses the factor that the law retained
at construction, whitens the centred points in blocks, and adds the squared
whitened components of each point with a compensated sum. No ``(n, d, d)``
array is formed: the largest intermediate holds ``max_block * d`` numbers.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import islice

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import (
    CholeskyFactorization,
    Vector,
    WhiteningCholeskyFactorization,
    as_vector,
)
from uncertis.stats.distributions._autodiff import any_variable
from uncertis.stats.multivariate.normal import MultivariateNormal

DEFAULT_MAX_BLOCK = 1024
"""Largest number of points whitened in one block unless the caller sets it."""


@dataclass(frozen=True, slots=True)
class BatchLogDensity:
    """Log densities of a batch of points, in the order the points were given.

    Attributes:
        values: ``log p(x_i)`` for every point, in input order.
        labels: Caller-supplied row labels in the same order, or ``None``.
        blocks: Number of blocks the points were processed in.
        max_block: Largest number of points per block that was allowed.

    References:
        [EQ-DIST-MVN-008].

    """

    values: tuple[float, ...]
    labels: tuple[Hashable, ...] | None
    blocks: int
    max_block: int

    @_source(
        "REF-UNCERTIS-API",
        where="docs/references.md#ref-uncertis-api",
        relation="background",
    )
    def __len__(self) -> int:
        """Return the number of points.

        References:
            Project API policy [REF-UNCERTIS-API].
            No mathematical equation is evaluated.

        """
        return len(self.values)

    @_source(
        "REF-UNCERTIS-API",
        where="docs/references.md#ref-uncertis-api",
        relation="background",
    )
    def labelled(self) -> tuple[tuple[Hashable, float], ...]:
        """Return ``(label, value)`` pairs, or ``(index, value)`` without labels.

        Returns:
            One pair per point, in input order.

        References:
            Project API policy [REF-UNCERTIS-API].
            No mathematical equation is evaluated.

        """
        keys: Sequence[Hashable] = (
            self.labels if self.labels is not None else range(len(self.values))
        )
        return tuple(zip(keys, self.values, strict=True))


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
def _blocks(
    points: Iterable[Iterable[float]], size: int
) -> Iterator[list[Iterable[float]]]:
    """Yield the points in lists of at most ``size`` raw rows.

    Args:
        points: Iterable of point-like rows (consumed once).
        size: Largest list length.

    Yields:
        Non-empty lists of the unvalidated rows, in order.

    References:
        Project API policy [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    iterator = iter(points)
    while True:
        chunk = list(islice(iterator, size))
        if not chunk:
            return
        yield chunk


@_equation("EQ-DIST-MVN-001")
@_equation("EQ-DIST-MVN-008")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 4.2, Theorem 4.2.7; Section 3.1",
    review="locator_checked",
    relation="background",
    note=(
        "Supports the factor and solve computations reused across observations. "
        "The Gaussian density itself has separate attribution."
    ),
)
@_source("REF-MARDIA-KENT-BIBBY-1979", where="Chapter 1", relation="background")
@_scientific_method(
    "uncertis.batch_log_pdf", operation="stats.distribution.batch_log_density"
)
def batch_log_pdf(
    law: MultivariateNormal,
    points: Iterable[Iterable[float]],
    *,
    labels: Iterable[Hashable] | None = None,
    max_block: int = DEFAULT_MAX_BLOCK,
) -> BatchLogDensity:
    """Evaluate the log density of ``law`` at many points with one factor.

    The constant ``d log(2 pi) + log det Sigma`` is formed once from the
    factor retained by ``law``. The points are consumed in blocks of at most
    ``max_block``; a block is centred, whitened against ``L`` and each point
    reduced to ``|L^-1 (x - mu)|^2`` with a compensated sum. A generator of
    points is accepted and never held in full.

    Agreement with :meth:`MultivariateNormal.log_pdf`: under the default
    ``"python"`` backend a single point gives the same float bit for bit,
    because both routes evaluate the same operations in the same order
    (tested). Under the NumPy backend the block sweep sums the products of
    each substitution row in a different order than the single-vector sweep,
    so the two differ by rounding only; the tests bound the relative
    difference by ``1e-13`` and the benchmark records the observed value.
    ``log_pdf`` itself is unchanged.

    Block size: under the Python backend the values do not depend on
    ``max_block`` (bit for bit). Under the NumPy backend they also depend on
    ``max_block`` by rounding, because the matrix-vector products of the block
    sweep sum in an order that depends on the number of columns; observed
    relative differences were at most 5e-14 up to condition number 1e14
    (2e-16 when well conditioned), and the tests bound them by ``1e-13``.

    Overflow: a single huge component whose square overflows gives ``-inf``;
    finite squares whose sum overflows make ``math.fsum`` raise
    ``OverflowError``; an overflow inside the forward solve gives ``nan``
    (with a ``RuntimeWarning`` under NumPy). ``log_pdf`` behaves the same.

    Args:
        law: Non-degenerate multivariate normal; its covariance was already
            checked symmetric positive definite and factored at construction.
        points: Iterable of ``n >= 1`` finite vectors of the law's dimension.
        labels: Optional row labels, one per point, returned in the same order.
        max_block: Largest number of points whitened at once (``>= 1``).

    Returns:
        The log densities in input order with the block count.

    Raises:
        TypeError: If ``law`` is not a :class:`MultivariateNormal`, if its
            mean carries derivative variables, or if a row is not an iterable
            of finite reals.
        ValueError: If there is no point, a point has the wrong dimension or a
            non-finite entry, ``max_block`` is not a positive integer, or the
            number of labels differs from the number of points.

    Equation:
        [EQ-DIST-MVN-001], [EQ-DIST-MVN-008].

    References:
        [REF-MARDIA-KENT-BIBBY-1979, Chapter 1],
        [REF-GOLUB-VANLOAN-2013, Section 4.2].

    """
    try:
        points = iter(points)
    except TypeError as error:
        raise TypeError("points must be an iterable of vectors") from error
    if labels is not None:
        try:
            labels = iter(labels)
        except TypeError as error:
            raise TypeError("labels must be an iterable") from error
    if not isinstance(law, MultivariateNormal):
        raise TypeError("law must be a MultivariateNormal")
    if isinstance(max_block, bool) or not isinstance(max_block, int):
        raise ValueError("max_block must be a positive integer")
    if max_block < 1:
        raise ValueError("max_block must be a positive integer")
    if any_variable(*law.mean):
        raise TypeError("the batch path needs a mean of plain floats")
    dimension = law.dimension
    mean = law.mean
    factor = law._factor
    constant = dimension * math.log(2.0 * math.pi) + factor.log_det()

    values: list[float] = []
    block_count = 0
    for block in _blocks(points, max_block):
        block_count += 1
        centered: list[Vector] = []
        for row in block:
            index = len(values) + len(centered)
            point = as_vector(row, name=f"points[{index}]")
            if len(point) != dimension:
                raise ValueError(
                    f"points[{index}] has {len(point)} components; expected {dimension}"
                )
            centered.append(
                tuple(
                    coordinate - location
                    for coordinate, location in zip(point, mean, strict=True)
                )
            )
        for quadratic in _squared_norms(factor, centered):
            values.append(-0.5 * (constant + quadratic))
    if not values:
        raise ValueError("points must contain at least one point")
    row_labels: tuple[Hashable, ...] | None = None
    if labels is not None:
        row_labels = tuple(labels)
        if len(row_labels) != len(values):
            raise ValueError(
                f"labels has {len(row_labels)} entries for {len(values)} points"
            )
    return BatchLogDensity(
        values=tuple(values),
        labels=row_labels,
        blocks=block_count,
        max_block=max_block,
    )


@_equation("EQ-DIST-MVN-008")
@_equation("EQ-LINALG-002")
def _squared_norms(
    factor: CholeskyFactorization, centered: Sequence[Vector]
) -> tuple[float, ...]:
    """Return ``|L^-1 c_j|^2`` for the centred rows with the factor's best route.

    A factorization with ``whitened_squared_norms`` handles the block in one
    call; any other :class:`~uncertis.numerics.linalg.CholeskyFactorization` is applied
    one row at a time with ``solve_lower`` and an exactly rounded sum.

    Args:
        factor: The factorization retained by the law.
        centered: Non-empty block of centred points.

    Returns:
        One non-negative squared norm per row.

    Equation:
        [EQ-DIST-MVN-008].

    References:
        [EQ-LINALG-002].

    """
    if isinstance(factor, WhiteningCholeskyFactorization):
        return factor.whitened_squared_norms(centered)
    return tuple(
        math.fsum(component * component for component in factor.solve_lower(row))
        for row in centered
    )
