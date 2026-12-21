"""Structured covariance of a correlated functional measurement (experimental).

Status: experimental (research direction R-E of the measurement roadmap,
ADR-0190). The module does not claim a new method: it puts three classical
structures behind one interface, checks each against a dense Cholesky
factorization, and adds a randomized trace estimate with its standard error.

A measured curve, a time history or a field has ``n`` correlated values. A
dense ``n x n`` covariance costs ``O(n^2)`` memory and ``O(n^3)`` to factor.
Three structures keep ``apply``, ``solve`` and ``log_det`` cheaper
(EQ-MEAS-COV-001 to EQ-MEAS-COV-003):

- **diagonal plus low rank**, ``Sigma = D + F W F'`` (a shared reference
  standard or a few common error sources on top of independent noise). The
  solve is the Woodbury identity and the determinant is the matrix
  determinant lemma, both through an ``r x r`` capacitance matrix. They are
  implemented in :class:`uncertis.numerics.linalg.LowRankPlusDiagonalCovariance`,
  which this module reuses through :func:`diagonal_plus_low_rank`;
- **block diagonal**, independent groups of readings. Solve and determinant
  are blockwise;
- **symmetric Toeplitz**, ``T_ij = t_|i-j|`` (a stationary series on a
  regular grid). The solve is the Levinson recursion in ``O(n^2)`` and the
  determinant is the product of the prediction-error variances that the
  recursion produces; the product is a convolution, ``O(n log n)`` by
  :class:`uncertis.numerics.transforms.ToeplitzOperator`.

A linear goal ``g' theta`` of the readings has variance ``g' Sigma g``
(:func:`goal_variance`), which needs only ``apply``. The trace of ``Sigma`` or
of ``Sigma^-1`` can be estimated without forming the matrix by Hutchinson's
estimator with Rademacher probes; :func:`covariance_trace_estimate` returns
the estimate and its sample standard error (EQ-MEAS-COV-004), and
:func:`exact_trace` gives the dense answer for a small case.

Main entry points:
    ``diagonal_plus_low_rank``, ``BlockDiagonalMatrix``, ``SymmetricToeplitz``:
        the three structures, each with ``apply``, ``solve``, ``log_det``,
        ``diagonal`` and ``to_dense``.
    ``goal_variance``: ``g' Sigma g`` through the structure.
    ``covariance_trace_estimate``, ``exact_trace``: the randomized trace of
        ``Sigma`` or ``Sigma^-1`` and the exact value for a small case.

Assumptions:
    Real symmetric positive definite matrices. A matrix that is singular, not
    symmetric (blocks) or not positive definite (a Toeplitz sequence whose
    Levinson reflection coefficient reaches one in magnitude) is refused, and
    nothing is regularized.

Common pitfalls:
    - A Toeplitz sequence must be a valid autocovariance. A sequence that is
      positive at lag zero can still define an indefinite matrix; the
      recursion detects this and raises.
    - The Hutchinson standard error is a sampling error of the probes. It
      does not include any approximation made by the structure itself.
    - ``exact_trace`` of the precision solves ``n`` systems; use it only to
      check a small case.

References:
    [REF-GOLUB-VANLOAN-2013], [REF-HUTCHINSON-1989], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream
from uncertis.numerics.linalg import (
    CallbackOperator,
    LowRankPlusDiagonalCovariance,
    Matrix,
    TraceEstimate,
    Vector,
    cholesky,
    cholesky_solve,
    hutchinson_trace,
)
from uncertis.numerics.transforms import ToeplitzOperator

__all__ = [
    "BlockDiagonalMatrix",
    "StructuredCovariance",
    "SymmetricToeplitz",
    "covariance_trace_estimate",
    "diagonal_plus_low_rank",
    "exact_trace",
    "goal_variance",
]

_TRACE_KINDS = ("covariance", "precision")
_PD_TOLERANCE = 1e-14


class StructuredCovariance(Protocol):
    """Interface shared by the structured covariance matrices.

    References:
        [EQ-MEAS-COV-001]. No mathematical equation is evaluated.

    """

    @property
    @_equation("EQ-MEAS-COV-001")
    def dimension(self) -> int:
        """Return the order ``n`` of the matrix.

        References:
            [EQ-MEAS-COV-001]. No mathematical equation is evaluated.

        """
        ...

    @_equation("EQ-MEAS-COV-001")
    def apply(self, vector: Sequence[float]) -> Vector:
        """Return ``Sigma v``.

        References:
            [EQ-MEAS-COV-001].

        """
        ...

    @_equation("EQ-MEAS-COV-001")
    def solve(self, vector: Sequence[float]) -> Vector:
        """Return ``Sigma^-1 v``.

        References:
            [EQ-MEAS-COV-001].

        """
        ...

    @_equation("EQ-MEAS-COV-001")
    def log_det(self) -> float:
        """Return ``log det Sigma``.

        References:
            [EQ-MEAS-COV-001].

        """
        ...

    @_equation("EQ-MEAS-COV-001")
    def diagonal(self) -> Vector:
        """Return the diagonal of ``Sigma``.

        References:
            [EQ-MEAS-COV-001]. No mathematical equation is evaluated.

        """
        ...

    @_equation("EQ-MEAS-COV-001")
    def to_dense(self) -> Matrix:
        """Return the dense matrix.

        References:
            [EQ-MEAS-COV-001]. No mathematical equation is evaluated.

        """
        ...


@_equation("EQ-MEAS-COV-001")
def _vector(vector: Sequence[float], size: int, name: str) -> Vector:
    """Return a finite vector of the stated length.

    Args:
        vector: Candidate values.
        size: Required length.
        name: Argument name for the error message.

    Returns:
        The values as a tuple of floats.

    Raises:
        ValueError: For a wrong length or a non-finite entry.

    References:
        [EQ-MEAS-COV-001]. No mathematical equation is evaluated.

    """
    values = tuple(float(x) for x in vector)
    if len(values) != size:
        raise ValueError(f"{name} must have length {size}")
    if not all(math.isfinite(x) for x in values):
        raise ValueError(f"{name} must be finite")
    return values


@_equation("EQ-MEAS-COV-001")
@_equation("EQ-MEAS-OBS-002")
@_equation("EQ-MEAS-OBS-003")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 2.1.4, p. 65",
    review="equation_read",
    relation="background",
    note=(
        "Gives Sherman-Morrison-Woodbury applied to the diagonal base and "
        "low-rank covariance update."
    ),
)
@_scientific_method(
    "uncertis.diagonal_plus_low_rank",
    operation="measurement.covariance.structured_covariance",
)
def diagonal_plus_low_rank(
    diagonal: Sequence[float],
    factor: Sequence[Sequence[float]],
    weights: Sequence[float] | None = None,
) -> LowRankPlusDiagonalCovariance:
    """Return ``Sigma = D + F W F'`` with the Woodbury solve and the lemma.

    This is :class:`uncertis.numerics.linalg.LowRankPlusDiagonalCovariance`; the
    function exists so that the three structures are built the same way. With
    every ``d_i`` positive, ``solve`` is the Woodbury identity and
    ``log_det`` the matrix determinant lemma (EQ-MEAS-COV-001).

    Args:
        diagonal: The ``n`` entries of ``D``, finite and non-negative.
        factor: The ``n x r`` matrix ``F`` as rows.
        weights: The ``r`` positive weights ``W`` (ones by default).

    Returns:
        The covariance object.

    Raises:
        ValueError: If the shapes disagree or an entry is out of range.

    Equation:
        [EQ-MEAS-COV-001], [EQ-MEAS-OBS-002], [EQ-MEAS-OBS-003].

    References:
        [REF-GOLUB-VANLOAN-2013].

    """
    return LowRankPlusDiagonalCovariance(diagonal, factor, weights)


class BlockDiagonalMatrix:
    """Block-diagonal covariance ``diag(B_1, ..., B_k)`` of independent groups.

    Each block is symmetric positive definite and is factored once by the
    dense Cholesky factorization; ``apply``, ``solve`` and ``log_det`` act on
    the blocks separately (EQ-MEAS-COV-002).

    Args:
        blocks: Non-empty symmetric positive definite square matrices.

    Raises:
        ValueError: If there is no block, a block is not square, not
            symmetric to ``1e-12`` relative to its largest entry, or not
            positive definite.

    Equation:
        [EQ-MEAS-COV-002].

    References:
        [REF-GOLUB-VANLOAN-2013].

    """

    @_equation("EQ-MEAS-COV-002")
    def __init__(self, blocks: Sequence[Sequence[Sequence[float]]]) -> None:
        """Validate and factor the blocks.

        References:
            [EQ-MEAS-COV-002].

        """
        checked = tuple(
            tuple(tuple(float(x) for x in row) for row in block) for block in blocks
        )
        if not checked:
            raise ValueError("blocks must not be empty")
        lowers = []
        offsets = [0]
        for block in checked:
            m = len(block)
            if m == 0 or any(len(row) != m for row in block):
                raise ValueError("every block must be square and non-empty")
            if not all(math.isfinite(x) for row in block for x in row):
                raise ValueError("block entries must be finite")
            scale = max(abs(x) for row in block for x in row)
            if any(
                abs(block[i][j] - block[j][i]) > 1e-12 * max(scale, 1.0)
                for i in range(m)
                for j in range(i)
            ):
                raise ValueError("every block must be symmetric")
            lowers.append(cholesky(block))
            offsets.append(offsets[-1] + m)
        self._blocks = checked
        self._lowers = tuple(lowers)
        self._offsets = tuple(offsets)

    @property
    @_equation("EQ-MEAS-COV-002")
    def dimension(self) -> int:
        """Return the order ``n`` (the sum of the block orders).

        References:
            [EQ-MEAS-COV-002]. No mathematical equation is evaluated.

        """
        return self._offsets[-1]

    @_equation("EQ-MEAS-COV-002")
    def apply(self, vector: Sequence[float]) -> Vector:
        """Return ``Sigma v`` blockwise.

        Args:
            vector: Finite vector of length ``n``.

        Returns:
            The product.

        References:
            [EQ-MEAS-COV-002].

        """
        v = _vector(vector, self.dimension, "vector")
        out: list[float] = []
        for block, start in zip(self._blocks, self._offsets, strict=False):
            part = v[start : start + len(block)]
            out.extend(
                math.fsum(row[j] * part[j] for j in range(len(part))) for row in block
            )
        return tuple(out)

    @_equation("EQ-MEAS-COV-002")
    def solve(self, vector: Sequence[float]) -> Vector:
        """Return ``Sigma^-1 v`` blockwise by the Cholesky factors.

        Args:
            vector: Finite vector of length ``n``.

        Returns:
            The solution.

        References:
            [EQ-MEAS-COV-002].

        """
        v = _vector(vector, self.dimension, "vector")
        out: list[float] = []
        for lower, start in zip(self._lowers, self._offsets, strict=False):
            out.extend(cholesky_solve(lower, v[start : start + len(lower)]))
        return tuple(out)

    @_equation("EQ-MEAS-COV-002")
    def log_det(self) -> float:
        """Return ``log det Sigma = sum_k log det B_k``.

        References:
            [EQ-MEAS-COV-002].

        """
        return math.fsum(
            2.0 * math.log(lower[i][i])
            for lower in self._lowers
            for i in range(len(lower))
        )

    @_equation("EQ-MEAS-COV-002")
    def diagonal(self) -> Vector:
        """Return the diagonal of ``Sigma``.

        References:
            [EQ-MEAS-COV-002]. No mathematical equation is evaluated.

        """
        return tuple(block[i][i] for block in self._blocks for i in range(len(block)))

    @_equation("EQ-MEAS-COV-002")
    def to_dense(self) -> Matrix:
        """Return the dense block-diagonal matrix.

        References:
            [EQ-MEAS-COV-002]. No mathematical equation is evaluated.

        """
        n = self.dimension
        rows = [[0.0] * n for _ in range(n)]
        for block, start in zip(self._blocks, self._offsets, strict=False):
            for i, row in enumerate(block):
                for j, value in enumerate(row):
                    rows[start + i][start + j] = value
        return tuple(tuple(row) for row in rows)


class SymmetricToeplitz:
    """Symmetric Toeplitz covariance ``T_ij = t_|i-j|`` with a Levinson solve.

    The Levinson recursion solves ``T x = b`` in ``O(n^2)`` operations and
    produces the prediction-error variances ``v_0 = 1, v_k = v_{k-1} (1 -
    a_k^2)`` of the normalized sequence, so that ``log det T = n log t_0 +
    sum_k log v_k`` (EQ-MEAS-COV-003). The matrix is never formed by the
    solve or the determinant.

    Args:
        first_column: ``t_0, ..., t_{n-1}`` with ``t_0 > 0``.

    Raises:
        ValueError: If the sequence is empty or not finite, ``t_0`` is not
            positive, or (at ``solve`` or ``log_det``) the matrix is not
            positive definite.

    Equation:
        [EQ-MEAS-COV-003].

    References:
        [REF-GOLUB-VANLOAN-2013].

    """

    @_equation("EQ-MEAS-COV-003")
    def __init__(self, first_column: Sequence[float]) -> None:
        """Validate the first column.

        References:
            [EQ-MEAS-COV-003].

        """
        column = tuple(float(x) for x in first_column)
        if not column:
            raise ValueError("first_column must not be empty")
        if not all(math.isfinite(x) for x in column):
            raise ValueError("first_column must be finite")
        if column[0] <= 0.0:
            raise ValueError("first_column[0] must be positive")
        self._t = column
        self._cache: float | None = None
        self._operator: ToeplitzOperator | None = None

    @property
    @_equation("EQ-MEAS-COV-003")
    def dimension(self) -> int:
        """Return the order ``n``.

        References:
            [EQ-MEAS-COV-003]. No mathematical equation is evaluated.

        """
        return len(self._t)

    @_equation("EQ-MEAS-COV-003")
    @_equation("EQ-NUM-TOEP-001")
    def apply(self, vector: Sequence[float]) -> Vector:
        """Return ``T v`` without forming ``T``.

        The product is that of
        :class:`uncertis.numerics.transforms.ToeplitzOperator`: at small
        orders the defining sum, each row summed by ``math.fsum``; above
        them a circular convolution of a length at least ``2 n - 1``, which
        costs ``O(n log n)`` and whose rounding error is of the order of the
        unit roundoff times ``||t||_2 ||v||_2`` in every entry, instead of
        times the products of that row. The transform of the sequence is
        kept between calls.

        Args:
            vector: Finite vector of length ``n``.

        Returns:
            The product.

        Raises:
            ValueError: If the vector has the wrong length or is not finite.
            OverflowError: If an entry of the product is not representable
                in binary64.

        References:
            [EQ-MEAS-COV-003], [EQ-NUM-TOEP-001].

        """
        v = _vector(vector, self.dimension, "vector")
        if self._operator is None:
            self._operator = ToeplitzOperator(self._t)
        return tuple(self._operator.matvec(v))

    @_equation("EQ-MEAS-COV-003")
    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def _levinson(self, b: Vector) -> tuple[Vector, float]:
        """Run the Levinson recursion for ``T x = b``.

        Args:
            b: Right-hand side of length ``n``.

        Returns:
            The solution and ``sum_k log v_k`` of the normalized sequence.

        Raises:
            ValueError: If a reflection coefficient reaches one in
                magnitude, so the matrix is not positive definite.

        References:
            [EQ-MEAS-COV-003], [REF-GOLUB-VANLOAN-2013].

        """
        n = len(self._t)
        t0 = self._t[0]
        r = [value / t0 for value in self._t]
        x = [b[0] / t0]
        log_v = 0.0
        if n == 1:
            return tuple(x), log_v
        y = [-r[1]]
        alpha = -r[1]
        beta = 1.0
        for k in range(1, n):
            if abs(alpha) >= 1.0 - _PD_TOLERANCE:
                raise ValueError("the Toeplitz matrix is not positive definite")
            beta *= 1.0 - alpha * alpha
            log_v += math.log(beta)
            mu = (
                b[k] / t0 - math.fsum(r[j + 1] * x[k - 1 - j] for j in range(k))
            ) / beta
            x = [x[j] + mu * y[k - 1 - j] for j in range(k)] + [mu]
            if k < n - 1:
                alpha = (
                    -(r[k + 1] + math.fsum(r[j + 1] * y[k - 1 - j] for j in range(k)))
                    / beta
                )
                y = [y[j] + alpha * y[k - 1 - j] for j in range(k)] + [alpha]
        return tuple(x), log_v

    @_equation("EQ-MEAS-COV-003")
    def solve(self, vector: Sequence[float]) -> Vector:
        """Return ``T^-1 v`` by the Levinson recursion.

        Args:
            vector: Finite vector of length ``n``.

        Returns:
            The solution.

        Raises:
            ValueError: If the matrix is not positive definite.

        References:
            [EQ-MEAS-COV-003].

        """
        return self._levinson(_vector(vector, self.dimension, "vector"))[0]

    @_equation("EQ-MEAS-COV-003")
    def log_det(self) -> float:
        """Return ``log det T`` from the Levinson prediction-error variances.

        Raises:
            ValueError: If the matrix is not positive definite.

        References:
            [EQ-MEAS-COV-003].

        """
        if self._cache is None:
            n = self.dimension
            log_v = self._levinson((0.0,) * n)[1]
            self._cache = n * math.log(self._t[0]) + log_v
        return self._cache

    @_equation("EQ-MEAS-COV-003")
    def diagonal(self) -> Vector:
        """Return the diagonal of ``T`` (``t_0`` repeated).

        References:
            [EQ-MEAS-COV-003]. No mathematical equation is evaluated.

        """
        return (self._t[0],) * self.dimension

    @_equation("EQ-MEAS-COV-003")
    def to_dense(self) -> Matrix:
        """Return the dense Toeplitz matrix.

        References:
            [EQ-MEAS-COV-003]. No mathematical equation is evaluated.

        """
        n = self.dimension
        return tuple(tuple(self._t[abs(i - j)] for j in range(n)) for i in range(n))


@_equation("EQ-MEAS-COV-004")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (16)",
    review="equation_read",
    relation="background",
    note=(
        "The linear goal variance is the correlated-input uncertainty sum in "
        "quadratic-form notation."
    ),
)
@_scientific_method(
    "uncertis.goal_variance", operation="measurement.covariance.linear_goal_variance"
)
def goal_variance(covariance: StructuredCovariance, goal: Sequence[float]) -> float:
    """Return the variance ``g' Sigma g`` of the linear goal ``g' theta``.

    The product ``Sigma g`` is taken through the structure, so the dense
    matrix is not formed (EQ-MEAS-COV-004). For the first-order propagation
    of a functional ``g' y`` of correlated readings this is the standard
    uncertainty squared of the goal.

    Args:
        covariance: A structured covariance matrix.
        goal: Finite coefficient vector of length ``n``.

    Returns:
        ``g' Sigma g``.

    Raises:
        ValueError: If the goal has the wrong length or is not finite.

    Equation:
        [EQ-MEAS-COV-004].

    References:
        [REF-JCGM-100-2008].

    """
    g = _vector(goal, covariance.dimension, "goal")
    product = covariance.apply(g)
    return math.fsum(a * b for a, b in zip(g, product, strict=True))


@_equation("EQ-MEAS-COV-004")
@_source("REF-HUTCHINSON-1989", where=None, relation="background")
@_scientific_method(
    "uncertis.covariance_trace_estimate", operation="numerics.linalg.trace_estimate"
)
def covariance_trace_estimate(
    covariance: StructuredCovariance,
    *,
    kind: str = "covariance",
    probes: int = 100,
    seed: int | RandomStream | None = 0,
) -> TraceEstimate:
    """Estimate ``tr(Sigma)`` or ``tr(Sigma^-1)`` with Rademacher probes.

    Hutchinson's estimator ``(1/s) sum_k z_k' M z_k`` with ``z_k`` uniform on
    ``{-1, 1}^n`` is unbiased for ``tr(M)``. The operator ``M`` is the
    structure's ``apply`` or ``solve``, so the matrix is never formed. The
    returned standard error is the sample standard deviation of the probe
    values over ``sqrt(s)``; it covers the probe sampling only
    (EQ-MEAS-COV-004).

    Args:
        covariance: A structured covariance matrix.
        kind: ``"covariance"`` for ``tr(Sigma)`` or ``"precision"`` for
            ``tr(Sigma^-1)``.
        probes: Number of probes ``s`` (at least 2 for a standard error).
        seed: Integer seed or stream.

    Returns:
        :class:`uncertis.numerics.linalg.TraceEstimate` with the estimate and its
        standard error.

    Raises:
        ValueError: For an unknown kind or a non-positive probe count.

    Equation:
        [EQ-MEAS-COV-004].

    References:
        [REF-HUTCHINSON-1989].

    """
    if kind not in _TRACE_KINDS:
        raise ValueError(f"kind must be one of {_TRACE_KINDS}")
    n = covariance.dimension
    action = covariance.apply if kind == "covariance" else covariance.solve
    operator = CallbackOperator((n, n), action, action, name=f"trace-{kind}")
    return hutchinson_trace(operator, probes=probes, seed=seed)


@_equation("EQ-MEAS-COV-004")
@_source("REF-HUTCHINSON-1989", where=None, relation="background")
@_scientific_method(
    "uncertis.exact_trace", operation="measurement.covariance.matrix_trace"
)
def exact_trace(covariance: StructuredCovariance, *, kind: str = "covariance") -> float:
    """Return ``tr(Sigma)`` from the diagonal or ``tr(Sigma^-1)`` by ``n`` solves.

    Args:
        covariance: A structured covariance matrix.
        kind: ``"covariance"`` or ``"precision"``.

    Returns:
        The trace.

    Raises:
        ValueError: For an unknown kind.

    Equation:
        [EQ-MEAS-COV-004].

    References:
        [REF-HUTCHINSON-1989]. The exact value is the sum of the diagonal of
        ``Sigma`` or of the solved unit vectors.

    """
    if kind not in _TRACE_KINDS:
        raise ValueError(f"kind must be one of {_TRACE_KINDS}")
    if kind == "covariance":
        return math.fsum(covariance.diagonal())
    n = covariance.dimension
    return math.fsum(
        covariance.solve(tuple(1.0 if j == i else 0.0 for j in range(n)))[i]
        for i in range(n)
    )
