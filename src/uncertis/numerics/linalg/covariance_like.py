"""Covariance representations that satisfy the ``CovarianceLike`` protocols.

The factors of :mod:`uncertis.numerics.linalg.covariance_operators` are symmetric
positive *definite* by construction and expose ``apply``, ``solve`` and
``log_det`` but not the diagonal or the dense matrix. Error models of
physical measurements are often only positive *semidefinite* (a shared
reference standard shared by many readings) and are given as a low-rank
update of a diagonal. This module adds

- :class:`DenseMatrixCovariance`: a symmetric positive semidefinite matrix;
- :class:`LowRankPlusDiagonalCovariance`: ``Sigma = D + F W F^T`` with
  ``D`` diagonal and non-negative, ``W`` diagonal and positive, with an
  ``O(n r)`` product and, when ``D`` is positive, a Woodbury solve and a
  determinant-lemma log-determinant [EQ-MEAS-OBS-001], [EQ-MEAS-OBS-002],
  [EQ-MEAS-OBS-003];
- :class:`CovarianceFactorView`: the diagonal, dense form and subsetting of
  an existing covariance factor;
- :func:`as_covariance_like`: the adapter that accepts a protocol object, a
  factor or a nested sequence.

A singular covariance is never regularized: ``solve`` and ``log_det`` raise
``ValueError`` and ``is_positive_definite`` tells beforehand. Subsetting
takes the principal submatrix [EQ-MEAS-OBS-004], which is exact for the
marginal covariance of the listed components, and never a sub-selection of
the precision.

Experimental (unreleased; ADR-0146).

References:
    [REF-GOLUB-VANLOAN-2013], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.observation_protocols import CovarianceLike
from uncertis.numerics.linalg.covariance_operators import is_covariance_factor
from uncertis.numerics.linalg.dense import (
    Matrix,
    Vector,
    cholesky,
    cholesky_semidefinite,
    log_det_spd,
    solve_spd,
    symmetrize,
)


@_equation("EQ-MEAS-OBS-004")
def _indices(indices: Sequence[int], size: int) -> tuple[int, ...]:
    """Validate a list of distinct component indices.

    Args:
        indices: Candidate zero-based indices.
        size: Number of components available.

    Returns:
        The indices as a tuple.

    Raises:
        ValueError: If an index is not an integer in range or repeats.

    References:
        [EQ-MEAS-OBS-004]. No mathematical equation is evaluated.

    """
    chosen = tuple(indices)
    for i in chosen:
        if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < size:
            raise ValueError(f"index {i!r} is not an integer in [0, {size})")
    if len(set(chosen)) != len(chosen):
        raise ValueError("indices must be distinct")
    return chosen


@_equation("EQ-MEAS-OBS-001")
def _vector(vector: Sequence[float], size: int) -> Vector:
    """Return a finite float vector of the expected length.

    Args:
        vector: Candidate vector.
        size: Required length.

    Returns:
        The vector as a tuple of floats.

    Raises:
        ValueError: If the length is wrong or an entry is not finite.

    References:
        [EQ-MEAS-OBS-001]. No mathematical equation is evaluated.

    """
    values = tuple(float(x) for x in vector)
    if len(values) != size:
        raise ValueError(f"vector must have length {size}, got {len(values)}")
    if not all(math.isfinite(x) for x in values):
        raise ValueError("vector entries must be finite")
    return values


class DenseMatrixCovariance:
    """A symmetric positive semidefinite covariance matrix.

    Args:
        matrix: Square matrix as rows; symmetric to ``tolerance`` and
            positive semidefinite to the same relative pivot tolerance.
        tolerance: Relative tolerance of the symmetry and semidefinite checks.

    Raises:
        ValueError: If the matrix is not square, symmetric and positive
            semidefinite.

    References:
        [EQ-MEAS-OBS-004], [REF-GOLUB-VANLOAN-2013].

    """

    @_equation("EQ-MEAS-OBS-004")
    def __init__(
        self, matrix: Sequence[Sequence[float]], *, tolerance: float = 1e-12
    ) -> None:
        """Validate and store the matrix.

        References:
            [EQ-MEAS-OBS-004]. No mathematical equation is evaluated.

        """
        self._matrix: Matrix = symmetrize(
            matrix, name="covariance", relative_tolerance=tolerance
        )
        cholesky_semidefinite(self._matrix, tolerance=tolerance)
        self._positive_definite: bool | None = None

    @property
    @_equation("EQ-MEAS-OBS-004")
    def dimension(self) -> int:
        """Return the number of components.

        References:
            [EQ-MEAS-OBS-004]. No mathematical equation is evaluated.

        """
        return len(self._matrix)

    @property
    @_source(
        "REF-GOLUB-VANLOAN-2013",
        where="Section 4.2.6, pp. 164–165",
        review="locator_checked",
        relation="background",
    )
    def is_positive_definite(self) -> bool:
        """Return whether the Cholesky factorization succeeds.

        References:
            [REF-GOLUB-VANLOAN-2013]. No mathematical equation is evaluated.

        """
        if self._positive_definite is None:
            try:
                cholesky(self._matrix)
            except ValueError:
                self._positive_definite = False
            else:
                self._positive_definite = True
        return self._positive_definite

    @_equation("EQ-MEAS-OBS-004")
    def apply(self, vector: Sequence[float]) -> Vector:
        """Return ``Sigma v``.

        Args:
            vector: Finite vector of length ``n``.

        Returns:
            The product.

        References:
            [EQ-MEAS-OBS-004]. No mathematical equation is evaluated.

        """
        v = _vector(vector, self.dimension)
        return tuple(
            math.fsum(a * b for a, b in zip(row, v, strict=True))
            for row in self._matrix
        )

    @_equation("EQ-MEAS-OBS-004")
    def diagonal(self) -> Vector:
        """Return the variances.

        References:
            [EQ-MEAS-OBS-004]. No mathematical equation is evaluated.

        """
        return tuple(self._matrix[i][i] for i in range(self.dimension))

    @_equation("EQ-MEAS-OBS-004")
    def to_dense(self) -> Matrix:
        """Return the matrix.

        References:
            [EQ-MEAS-OBS-004]. No mathematical equation is evaluated.

        """
        return self._matrix

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def solve(self, vector: Sequence[float]) -> Vector:
        """Return ``Sigma^-1 v``.

        Args:
            vector: Finite vector of length ``n``.

        Returns:
            The solution.

        Raises:
            ValueError: If the matrix is singular.

        References:
            [REF-GOLUB-VANLOAN-2013]. No mathematical equation is evaluated.

        """
        return solve_spd(self._matrix, _vector(vector, self.dimension))

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def log_det(self) -> float:
        """Return ``log det Sigma``.

        Raises:
            ValueError: If the matrix is singular.

        References:
            [REF-GOLUB-VANLOAN-2013]. No mathematical equation is evaluated.

        """
        return log_det_spd(self._matrix)

    @_equation("EQ-MEAS-OBS-004")
    def subset(self, indices: Sequence[int]) -> DenseMatrixCovariance:
        """Return the principal submatrix for ``indices``, in that order.

        Args:
            indices: Distinct zero-based indices.

        Returns:
            The covariance of the listed components.

        References:
            [EQ-MEAS-OBS-004].

        """
        chosen = _indices(indices, self.dimension)
        return DenseMatrixCovariance(
            tuple(tuple(self._matrix[i][j] for j in chosen) for i in chosen)
        )


class LowRankPlusDiagonalCovariance:
    """A covariance ``Sigma = D + F W F^T`` with diagonal ``D`` and ``W``.

    Args:
        diagonal: The ``n`` entries of ``D``, finite and non-negative.
        factor: The ``n x r`` matrix ``F`` as rows (``r`` may be zero).
        weights: The ``r`` positive entries of ``W``; ones by default.

    Raises:
        ValueError: If the shapes disagree, an entry is not finite, a
            diagonal entry is negative or a weight is not positive.

    References:
        [EQ-MEAS-OBS-001], [EQ-MEAS-OBS-002], [EQ-MEAS-OBS-003].

    """

    @_equation("EQ-MEAS-OBS-001")
    def __init__(
        self,
        diagonal: Sequence[float],
        factor: Sequence[Sequence[float]],
        weights: Sequence[float] | None = None,
    ) -> None:
        """Validate and store ``D``, ``F`` and ``W``.

        References:
            [EQ-MEAS-OBS-001]. No mathematical equation is evaluated.

        """
        d = tuple(float(x) for x in diagonal)
        rows = tuple(tuple(float(x) for x in row) for row in factor)
        if len(rows) != len(d):
            raise ValueError("factor must have one row per diagonal entry")
        rank = len(rows[0]) if rows else 0
        if any(len(row) != rank for row in rows):
            raise ValueError("factor rows must have equal length")
        w = (1.0,) * rank if weights is None else tuple(float(x) for x in weights)
        if len(w) != rank:
            raise ValueError("weights must have one entry per factor column")
        if not all(math.isfinite(x) and x >= 0.0 for x in d):
            raise ValueError("diagonal entries must be finite and non-negative")
        if not all(math.isfinite(x) and x > 0.0 for x in w):
            raise ValueError("weights must be finite and positive")
        if not all(math.isfinite(x) for row in rows for x in row):
            raise ValueError("factor entries must be finite")
        self._d = d
        self._f = rows
        self._w = w
        self._rank = rank
        self._dense: Matrix | None = None
        self._positive_definite: bool | None = None

    @property
    @_equation("EQ-MEAS-OBS-001")
    def dimension(self) -> int:
        """Return the number of components ``n``.

        References:
            [EQ-MEAS-OBS-001]. No mathematical equation is evaluated.

        """
        return len(self._d)

    @property
    @_equation("EQ-MEAS-OBS-001")
    def rank(self) -> int:
        """Return the number of columns ``r`` of ``F``.

        References:
            [EQ-MEAS-OBS-001]. No mathematical equation is evaluated.

        """
        return self._rank

    @property
    @_equation("EQ-MEAS-OBS-002")
    def is_positive_definite(self) -> bool:
        """Return whether ``Sigma`` is positive definite.

        It is whenever every ``d_i`` is positive; otherwise the dense matrix
        is factorized once.

        References:
            [EQ-MEAS-OBS-002]. No mathematical equation is evaluated.

        """
        if self._positive_definite is None:
            if all(x > 0.0 for x in self._d):
                self._positive_definite = True
            else:
                try:
                    cholesky(self.to_dense())
                except ValueError:
                    self._positive_definite = False
                else:
                    self._positive_definite = True
        return self._positive_definite

    @_equation("EQ-MEAS-OBS-001")
    @_scientific_method(
        "uncertis.low_rank_plus_diagonal_covariance.apply",
        operation="measurement.covariance.apply_matrix",
    )
    def apply(self, vector: Sequence[float]) -> Vector:
        """Return ``Sigma v = D v + F (W (F^T v))`` in ``O(n r)``.

        Args:
            vector: Finite vector of length ``n``.

        Returns:
            The product.

        References:
            [EQ-MEAS-OBS-001].

        """
        v = _vector(vector, self.dimension)
        t = [
            self._w[k] * math.fsum(self._f[i][k] * v[i] for i in range(len(v)))
            for k in range(self._rank)
        ]
        return tuple(
            self._d[i] * v[i]
            + math.fsum(self._f[i][k] * t[k] for k in range(self._rank))
            for i in range(len(v))
        )

    @_equation("EQ-MEAS-OBS-001")
    def diagonal(self) -> Vector:
        """Return the variances ``d_i + sum_k w_k F_ik^2``.

        References:
            [EQ-MEAS-OBS-001].

        """
        return tuple(
            self._d[i]
            + math.fsum(self._w[k] * self._f[i][k] ** 2 for k in range(self._rank))
            for i in range(self.dimension)
        )

    @_equation("EQ-MEAS-OBS-001")
    @_scientific_method(
        "uncertis.low_rank_plus_diagonal_covariance.to_dense",
        operation="measurement.covariance.dense_matrix",
    )
    def to_dense(self) -> Matrix:
        """Return the full matrix ``D + F W F^T``.

        References:
            [EQ-MEAS-OBS-001].

        """
        if self._dense is None:
            n = self.dimension
            self._dense = tuple(
                tuple(
                    (self._d[i] if i == j else 0.0)
                    + math.fsum(
                        self._w[k] * self._f[i][k] * self._f[j][k]
                        for k in range(self._rank)
                    )
                    for j in range(n)
                )
                for i in range(n)
            )
        return self._dense

    @_equation("EQ-MEAS-OBS-002")
    @_scientific_method(
        "uncertis.low_rank_plus_diagonal_covariance.solve",
        operation="measurement.covariance.solve_linear_system",
    )
    def solve(self, vector: Sequence[float]) -> Vector:
        """Return ``Sigma^-1 v``.

        With every ``d_i`` positive the Woodbury identity gives the answer
        from an ``r x r`` system [EQ-MEAS-OBS-002]; with a zero ``d_i`` the
        dense matrix is solved instead.

        Args:
            vector: Finite vector of length ``n``.

        Returns:
            The solution.

        Raises:
            ValueError: If ``Sigma`` is singular.

        References:
            [EQ-MEAS-OBS-002].

        """
        v = _vector(vector, self.dimension)
        if not all(x > 0.0 for x in self._d):
            return solve_spd(self.to_dense(), v)
        if self._rank == 0:
            return tuple(v[i] / self._d[i] for i in range(len(v)))
        u = [v[i] / self._d[i] for i in range(len(v))]
        t = tuple(
            math.fsum(self._f[i][k] * u[i] for i in range(len(u)))
            for k in range(self._rank)
        )
        s = solve_spd(self._capacitance(), t)
        return tuple(
            u[i]
            - math.fsum(self._f[i][k] * s[k] for k in range(self._rank)) / self._d[i]
            for i in range(len(u))
        )

    @_equation("EQ-MEAS-OBS-002")
    def _capacitance(self) -> Matrix:
        """Return ``W^-1 + F^T D^-1 F`` for positive ``D``.

        Returns:
            The ``r x r`` symmetric positive definite matrix.

        References:
            [EQ-MEAS-OBS-002]. No mathematical equation is evaluated.

        """
        r = self._rank
        return tuple(
            tuple(
                (1.0 / self._w[a] if a == b else 0.0)
                + math.fsum(
                    self._f[i][a] * self._f[i][b] / self._d[i]
                    for i in range(self.dimension)
                )
                for b in range(r)
            )
            for a in range(r)
        )

    @_equation("EQ-MEAS-OBS-003")
    @_scientific_method(
        "uncertis.low_rank_plus_diagonal_covariance.log_det",
        operation="measurement.covariance.log_determinant",
    )
    def log_det(self) -> float:
        """Return ``log det Sigma``.

        With every ``d_i`` positive the matrix determinant lemma gives
        ``sum log d_i + sum log w_k + log det(W^-1 + F^T D^-1 F)``
        [EQ-MEAS-OBS-003]; with a zero ``d_i`` the dense matrix is used.

        Raises:
            ValueError: If ``Sigma`` is singular.

        References:
            [EQ-MEAS-OBS-003].

        """
        if not all(x > 0.0 for x in self._d):
            return log_det_spd(self.to_dense())
        total = math.fsum(math.log(x) for x in self._d)
        if self._rank:
            total += math.fsum(math.log(x) for x in self._w)
            total += log_det_spd(self._capacitance())
        return total

    @_equation("EQ-MEAS-OBS-004")
    def subset(self, indices: Sequence[int]) -> LowRankPlusDiagonalCovariance:
        """Return the covariance of the listed components, in that order.

        Args:
            indices: Distinct zero-based indices.

        Returns:
            ``D_I + F_I W F_I^T``, again of low-rank-plus-diagonal form.

        References:
            [EQ-MEAS-OBS-004].

        """
        chosen = _indices(indices, self.dimension)
        return LowRankPlusDiagonalCovariance(
            tuple(self._d[i] for i in chosen),
            tuple(self._f[i] for i in chosen),
            self._w,
        )


class CovarianceFactorView:
    """The ``CovarianceLike`` view of a ``uncertis.numerics.linalg`` covariance factor.

    The diagonal and the dense matrix are computed by applying the factor to
    unit vectors (``O(n)`` applications); ``apply``, ``solve`` and
    ``log_det`` are delegated. A factor is positive definite by construction.

    Args:
        factor: A :class:`~uncertis.numerics.linalg.DiagonalCovariance`,
            :class:`~uncertis.numerics.linalg.DenseCovariance` or
            :class:`~uncertis.numerics.linalg.BlockDiagonalCovariance`.

    Raises:
        TypeError: If ``factor`` is not a covariance factor.

    References:
        [EQ-LINALG-COV-001], [EQ-MEAS-OBS-004].

    """

    is_positive_definite = True

    @_equation("EQ-LINALG-COV-001")
    def __init__(self, factor: object) -> None:
        """Store the factor.

        References:
            [EQ-LINALG-COV-001]. No mathematical equation is evaluated.

        """
        if not is_covariance_factor(factor):
            raise TypeError(
                "factor must be a uncertis.numerics.linalg covariance factor"
            )
        self.factor = factor

    @property
    @_equation("EQ-LINALG-COV-001")
    def dimension(self) -> int:
        """Return the number of components.

        References:
            [EQ-LINALG-COV-001]. No mathematical equation is evaluated.

        """
        return self.factor.dimension  # type: ignore[attr-defined, no-any-return]

    @_equation("EQ-LINALG-COV-001")
    def apply(self, vector: Sequence[float]) -> Vector:
        """Return ``Sigma v``.

        References:
            [EQ-LINALG-COV-001]. No mathematical equation is evaluated.

        """
        return self.factor.apply(vector)  # type: ignore[attr-defined, no-any-return]

    @_equation("EQ-LINALG-COV-001")
    def solve(self, vector: Sequence[float]) -> Vector:
        """Return ``Sigma^-1 v``.

        References:
            [EQ-LINALG-COV-001]. No mathematical equation is evaluated.

        """
        return self.factor.solve(vector)  # type: ignore[attr-defined, no-any-return]

    @_equation("EQ-LINALG-COV-001")
    def log_det(self) -> float:
        """Return ``log det Sigma``.

        References:
            [EQ-LINALG-COV-001]. No mathematical equation is evaluated.

        """
        return self.factor.log_det()  # type: ignore[attr-defined, no-any-return]

    @_equation("EQ-LINALG-COV-001")
    def to_dense(self) -> Matrix:
        """Return the matrix, column by column from unit vectors.

        References:
            [EQ-LINALG-COV-001]. No mathematical equation is evaluated.

        """
        n = self.dimension
        columns = [
            self.apply(tuple(1.0 if i == j else 0.0 for i in range(n)))
            for j in range(n)
        ]
        return tuple(tuple(columns[j][i] for j in range(n)) for i in range(n))

    @_equation("EQ-LINALG-COV-001")
    def diagonal(self) -> Vector:
        """Return the variances.

        References:
            [EQ-LINALG-COV-001]. No mathematical equation is evaluated.

        """
        dense = self.to_dense()
        return tuple(dense[i][i] for i in range(len(dense)))

    @_equation("EQ-MEAS-OBS-004")
    def subset(self, indices: Sequence[int]) -> DenseMatrixCovariance:
        """Return the principal submatrix for ``indices``, in that order.

        Args:
            indices: Distinct zero-based indices.

        Returns:
            A dense covariance of the listed components.

        References:
            [EQ-MEAS-OBS-004].

        """
        return DenseMatrixCovariance(self.to_dense()).subset(indices)


@_equation("EQ-MEAS-OBS-004")
@_scientific_method(
    "uncertis.as_covariance_like", operation="numerics.covariance.coerce_covariance"
)
def as_covariance_like(value: object) -> CovarianceLike:
    """Return a ``CovarianceLike`` object for ``value``.

    Args:
        value: An object that already has ``dimension``, ``apply``,
            ``diagonal`` and ``to_dense`` (returned unchanged), a
            ``uncertis.numerics.linalg`` covariance factor, or a square nested
            sequence of numbers.

    Returns:
        ``value`` itself, a :class:`CovarianceFactorView` or a
        :class:`DenseMatrixCovariance`.

    Raises:
        TypeError: If ``value`` is none of these.

    References:
        [EQ-MEAS-OBS-004]. No mathematical equation is evaluated.

    """
    if all(
        hasattr(value, name) for name in ("dimension", "apply", "diagonal", "to_dense")
    ):
        return cast(CovarianceLike, value)
    if is_covariance_factor(value):
        return CovarianceFactorView(value)
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return DenseMatrixCovariance(value)
    raise TypeError(
        "value must be CovarianceLike, a covariance factor or a nested sequence"
    )


__all__ = [
    "CovarianceFactorView",
    "DenseMatrixCovariance",
    "LowRankPlusDiagonalCovariance",
    "as_covariance_like",
]
