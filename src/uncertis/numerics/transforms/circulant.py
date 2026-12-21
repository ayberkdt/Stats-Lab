"""Circulant matrices: products, eigenvalues, solves and a covariance factor.

A circulant matrix is fixed by its first column: ``C_ij = c_((i-j) mod n)``.
The discrete Fourier transform diagonalizes every circulant matrix of order
``n`` [EQ-NUM-CIRC-001]: the eigenvalues are the transform of the first
column, ``lambda_k = sum_j c_j exp(-2 pi i j k / n)``, and a product, a solve
or a function of the matrix costs two transforms of length ``n``.

This is a statement about circulant matrices only. A Toeplitz matrix
``T_ij = t_(i-j)`` has no such eigenvalues; the transform of its first
column is not its spectrum and :class:`CirculantOperator` does not accept it
as if it were. A Toeplitz matrix is multiplied through an embedding
(:class:`uncertis.numerics.transforms.ToeplitzOperator`) and approximated,
not replaced, by a circulant (:func:`strang_circulant`,
:func:`chan_circulant`).

:class:`CirculantCovariance` is the covariance of a stationary process on a
ring of ``n`` equally spaced points, or one period of a periodic one. It has
the interface of the covariance factors of
:mod:`uncertis.numerics.linalg`, with the symmetric square root
``F^-1 diag(sqrt(lambda)) F`` as its factor, so whitening, sampling, the
quadratic form and the log-determinant are exact up to rounding
[EQ-NUM-CIRC-002]. Positive definiteness is tested on the computed
eigenvalues with a margin for their rounding; a matrix that does not pass is
refused and nothing is added to its diagonal.

References:
    [EQ-NUM-CIRC-001], [EQ-NUM-CIRC-002], [REF-GOLUB-VANLOAN-2013]
    (circulant systems), [REF-CHAN-NG-1996] (circulant approximations of
    Toeplitz matrices).

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg.covariance_operators import _CovarianceBase
from uncertis.numerics.linalg.dense import Vector
from uncertis.numerics.linalg.operators import OperatorBase, _vector
from uncertis.numerics.transforms.convolution import (
    CIRCULAR_METHODS,
    _direct_circular,
    _engine,
    _peak_exponent,
    _rescaled,
    _restore_all,
    circular_method,
)
from uncertis.numerics.transforms.planning import BACKENDS, _check_choice

_EPSILON = 2.220446049250313e-16


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _column(values: object, name: str) -> list[float]:
    """Return a non-empty finite real sequence as a list of ``float``.

    Args:
        values: Candidate first column.
        name: Argument name for the message.

    Returns:
        The entries.

    Raises:
        TypeError: If it is not a sequence of real numbers.
        ValueError: If it is empty or an entry is not finite.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a sequence of real numbers")
    try:
        entries: tuple[Any, ...] = tuple(values)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"{name} must be a sequence of real numbers") from None
    if not entries:
        raise ValueError(f"{name} must be non-empty")
    return list(_vector(entries, len(entries), name, allow_text=False))


@_equation("EQ-NUM-CIRC-001")
@_source("REF-HIGHAM-2002", where=None, relation="background")
def _eigenvalue_margin(column: Sequence[float]) -> float:
    """Return the level below which a computed eigenvalue is not resolved.

    Args:
        column: First column of the circulant matrix.

    Returns:
        ``4 eps (floor(log2 n) + 2) sum_j |c_j|``. Every eigenvalue is at
        most ``sum_j |c_j|`` in modulus, and the rounding error of a fast
        transform grows with the logarithm of its length. The factor is a
        margin chosen above the errors observed, not a proved bound.

    Equation:
        [EQ-NUM-CIRC-001].

    References:
        [EQ-NUM-CIRC-001], [REF-HIGHAM-2002].

    """
    weight = math.fsum(map(abs, column))
    return 4.0 * _EPSILON * (len(column).bit_length() + 1) * weight


@_equation("EQ-NUM-CIRC-001")
def _half_spectrum(column: list[float], backend: str) -> tuple[list[complex], int]:
    """Return bins ``0 .. n // 2`` of the transform of a column, and its scale.

    Args:
        column: First column, finite.
        backend: ``"python"`` or ``"numpy"``.

    Returns:
        ``(spectrum, shift)`` with the spectrum of ``column 2^-shift``. For
        a symmetric column, ``c_j = c_(n-j)``, the eigenvalues are real and
        the imaginary parts, which are rounding only, are set to zero.

    Equation:
        [EQ-NUM-CIRC-001].

    References:
        [EQ-NUM-CIRC-001].

    """
    n = len(column)
    exponent = _peak_exponent(column, True)
    if exponent is None:
        return [0j] * (n // 2 + 1), 0
    scaled, shift = _rescaled(column, True, exponent)
    spectrum = _engine(n, True, backend)[0](scaled)
    if _is_symmetric(column):
        spectrum = [complex(value.real, 0.0) for value in spectrum]
    return spectrum, shift


@_equation("EQ-NUM-CIRC-001")
def _is_symmetric(column: Sequence[float]) -> bool:
    """Return whether a first column defines a symmetric circulant matrix.

    Args:
        column: First column.

    Returns:
        ``True`` when ``c_j == c_(n-j)`` for every ``j``, compared exactly.

    References:
        [EQ-NUM-CIRC-001]. No equation is evaluated.

    """
    return list(column[1:]) == list(column[:0:-1])


@_equation("EQ-NUM-CIRC-001")
def _filtered(
    vector: Sequence[float],
    weights: Sequence[Any],
    backend: str,
    shift: int = 0,
) -> list[float]:
    """Return ``F^-1 diag(w) F v`` for a real vector and Hermitian weights.

    Args:
        vector: Finite real vector of length ``n``.
        weights: Bins ``0 .. n // 2`` of the weights; the remaining ones are
            their conjugates, so the result is real.
        backend: ``"python"`` or ``"numpy"``.
        shift: Binary exponent to add to the result (the scale removed from
            the weights).

    Returns:
        The filtered vector.

    Raises:
        OverflowError: If an entry is not representable in binary64.

    Equation:
        [EQ-NUM-CIRC-001].

    References:
        [EQ-NUM-CIRC-001].

    """
    n = len(vector)
    data = list(vector)
    exponent = _peak_exponent(data, True)
    if exponent is None:
        return [0.0] * n
    data, own = _rescaled(data, True, exponent)
    forward, inverse_sum = _engine(n, True, backend)
    spectrum = forward(data)
    summed = inverse_sum(
        [w * value for w, value in zip(weights, spectrum, strict=True)]
    )
    return _restore_all([value / n for value in summed], True, own + shift)


class CirculantOperator(OperatorBase):
    """The circulant matrix ``C_ij = c_((i-j) mod n)`` as a linear operator.

    ``matvec`` is the circular convolution of the first column with the
    vector and ``rmatvec`` applies the transpose, whose first column is
    ``c_((-j) mod n)``. Storage is ``O(n)``; the matrix is never formed.

    Attributes:
        first_column: The entries ``c_0 .. c_(n-1)``.
        method: The algorithm of a product: ``"direct"`` (``n^2`` products
            summed by ``math.fsum``) or ``"fft"`` (two transforms).
        backend: ``"python"`` or ``"numpy"``.

    References:
        [EQ-NUM-CIRC-001].

    """

    __slots__ = ("_flipped", "_shift", "_spectrum", "backend", "first_column", "method")

    @_equation("EQ-NUM-CIRC-001")
    def __init__(
        self,
        first_column: Sequence[float],
        *,
        method: str = "auto",
        backend: str = "python",
    ) -> None:
        """Store the first column and its transform.

        Args:
            first_column: ``c_0 .. c_(n-1)``, finite and non-empty.
            method: ``"auto"``, ``"direct"`` or ``"fft"`` for the products;
                solves and eigenvalues always use the transform.
            backend: ``"python"`` or ``"numpy"``.

        Raises:
            TypeError: If the column is not a sequence of real numbers.
            ValueError: If it is empty or not finite, or an option is
                unknown.
            ImportError: If the NumPy backend is requested and NumPy is
                absent.

        Equation:
            [EQ-NUM-CIRC-001].

        References:
            [EQ-NUM-CIRC-001].

        """
        _check_choice(method, CIRCULAR_METHODS, "method")
        _check_choice(backend, BACKENDS, "backend")
        column = _column(first_column, "first_column")
        n = len(column)
        self.first_column = tuple(column)
        self.backend = backend
        self.method = circular_method(n, real=True, method=method)
        self._flipped = [column[0]] + column[:0:-1]
        self._spectrum, self._shift = _half_spectrum(column, backend)
        super().__init__(n, n, name="circulant")

    @property
    @_equation("EQ-NUM-CIRC-001")
    def is_symmetric(self) -> bool:
        """Return whether ``c_j == c_(n-j)`` for every ``j``, exactly.

        Returns:
            ``True`` for a symmetric matrix, whose eigenvalues are real.

        References:
            [EQ-NUM-CIRC-001]. No equation is evaluated.

        """
        return _is_symmetric(self.first_column)

    @_equation("EQ-NUM-CIRC-001")
    @_scientific_method(
        "uncertis.circulant_operator.eigenvalues",
        operation="numerics.transform.circulant_spectrum",
    )
    def eigenvalues(self) -> tuple[complex, ...]:
        """Return ``lambda_k = sum_j c_j exp(-2 pi i j k / n)``, ``k = 0 .. n - 1``.

        The eigenvector of ``lambda_k`` has the entries
        ``exp(+2 pi i j k / n) / sqrt(n)``. For a symmetric matrix the
        values are real (zero imaginary part) and ``lambda_k =
        lambda_(n-k)``.

        Returns:
            The ``n`` eigenvalues in the order of the transform bins, each
            with the rounding error of a fast transform of length ``n``.

        Raises:
            OverflowError: If an eigenvalue is not representable in
                binary64.

        Equation:
            [EQ-NUM-CIRC-001].

        References:
            [EQ-NUM-CIRC-001].

        """
        n = self._shape[0]
        half = _restore_all(list(self._spectrum), False, self._shift)
        tail = [value.conjugate() for value in half[(n - 1) // 2 : 0 : -1]]
        return tuple(half + tail)

    @_equation("EQ-NUM-CIRC-001")
    def _forward(self, vector: Vector) -> Sequence[float]:
        """Return ``C x``.

        References:
            [EQ-NUM-CIRC-001].

        """
        if self.method == "direct":
            return _direct_circular(list(self.first_column), list(vector), True)
        return _filtered(vector, self._spectrum, self.backend, self._shift)

    @_equation("EQ-NUM-CIRC-001")
    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Return ``C'y``, the product with the circulant of ``c_((-j) mod n)``.

        References:
            [EQ-NUM-CIRC-001].

        """
        if self.method == "direct":
            return _direct_circular(self._flipped, list(vector), True)
        conjugated = [value.conjugate() for value in self._spectrum]
        return _filtered(vector, conjugated, self.backend, self._shift)

    @_equation("EQ-NUM-CIRC-001")
    @_source("REF-HANSEN-2008", where=None, relation="background")
    def _solve_weights(self, regularization: float) -> tuple[list[complex], int]:
        """Return the spectral weights of a solve and the exponent they carry.

        Args:
            regularization: Tikhonov parameter ``alpha >= 0``, in the units
                of the matrix entries.

        Returns:
            ``(w, shift)`` with ``w_k = conj(mu_k) / (|mu_k|^2 + a^2)`` for
            the scaled eigenvalues ``mu = lambda 2^-s`` and ``a = alpha
            2^-s``, and ``shift = -s``.

        Raises:
            ValueError: If ``alpha`` is not a finite non-negative number, or
                ``alpha = 0`` and an eigenvalue is zero to working
                precision.

        Equation:
            [EQ-NUM-CIRC-001].

        References:
            [EQ-NUM-CIRC-001], [REF-HANSEN-2008].

        """
        if (
            isinstance(regularization, bool)
            or not isinstance(regularization, (int, float))
            or not math.isfinite(regularization)
            or regularization < 0.0
        ):
            raise ValueError("regularization must be a finite non-negative number")
        scale = self._shift
        alpha = math.ldexp(float(regularization), -scale)
        if alpha == 0.0:
            if regularization > 0.0:
                raise ValueError(
                    "regularization is too small relative to the matrix to "
                    "have an effect; use 0 or a larger value"
                )
            margin = _eigenvalue_margin(
                [math.ldexp(value, -scale) for value in self.first_column]
            )
            smallest = min(abs(value) for value in self._spectrum)
            if smallest <= margin:
                raise ValueError(
                    "the circulant matrix is singular to working precision "
                    f"(smallest |eigenvalue| {math.ldexp(smallest, scale):.3e}, "
                    f"resolution {math.ldexp(margin, scale):.3e}); pass a "
                    "positive regularization to solve it in the Tikhonov sense"
                )
            return [1.0 / value for value in self._spectrum], -scale
        square = alpha * alpha
        return [
            value.conjugate()
            / (value.real * value.real + value.imag * value.imag + square)
            for value in self._spectrum
        ], -scale

    @_equation("EQ-NUM-CIRC-001")
    def solve(self, vector: Sequence[float], *, regularization: float = 0.0) -> Vector:
        """Return the solution of ``C x = b``, or its Tikhonov regularization.

        With ``regularization = alpha > 0`` the result minimizes
        ``||C x - b||^2 + alpha^2 ||x||^2``, that is
        ``x = (C'C + alpha^2 I)^-1 C'b``; in the transform domain every
        component is multiplied by ``conj(lambda) / (|lambda|^2 + alpha^2)``.

        Args:
            vector: Right-hand side ``b``, finite, of length ``n``.
            regularization: ``alpha >= 0``. Zero asks for the exact solve
                and refuses a singular matrix.

        Returns:
            The solution as a tuple of ``n`` floats.

        Raises:
            TypeError: If an entry of the vector is not real.
            ValueError: If the vector has the wrong length or is not finite,
                ``regularization`` is invalid, or the matrix is singular to
                working precision and ``regularization`` is zero.
            OverflowError: If an entry of the solution is not representable
                in binary64.

        Equation:
            [EQ-NUM-CIRC-001].

        References:
            [EQ-NUM-CIRC-001].

        """
        n = self._shape[0]
        checked = _vector(vector, n, "vector")
        weights, shift = self._solve_weights(regularization)
        return tuple(_filtered(checked, weights, self.backend, shift))

    @_equation("EQ-NUM-CIRC-001")
    def inverse(self, *, regularization: float = 0.0) -> CirculantOperator:
        """Return the inverse, itself a circulant matrix, as an operator.

        The inverse of a circulant matrix is the circulant matrix whose
        eigenvalues are the reciprocals; its first column is the solution of
        ``C x = e_0``. The returned operator is what a Krylov solver takes
        as a preconditioner. The inverse of a symmetric matrix is symmetric;
        the computed column is symmetric up to rounding only, so its two
        halves are averaged and the returned operator is exactly symmetric.

        Args:
            regularization: As for :meth:`solve`.

        Returns:
            A :class:`CirculantOperator` with the same backend.

        Raises:
            ValueError: As for :meth:`solve`.
            OverflowError: If an entry of the inverse is not representable
                in binary64.

        Equation:
            [EQ-NUM-CIRC-001].

        References:
            [EQ-NUM-CIRC-001].

        """
        n = self._shape[0]
        unit = (1.0,) + (0.0,) * (n - 1)
        column = list(self.solve(unit, regularization=regularization))
        if self.is_symmetric:
            for j in range(1, (n + 1) // 2):
                mean = 0.5 * column[j] + 0.5 * column[n - j]
                column[j] = column[n - j] = mean
        return CirculantOperator(column, method="fft", backend=self.backend)


class CirculantCovariance(_CovarianceBase):
    """A symmetric positive definite circulant covariance and its factor.

    ``Gamma_ij = c_((i-j) mod n)`` with ``c_j = c_(n-j)``: the covariance of
    a stationary process on ``n`` equally spaced points of a ring. With the
    eigenvalues ``lambda_k > 0`` the factor is the symmetric square root
    ``C = F^-1 diag(sqrt(lambda)) F``, so ``whiten`` and ``whiten_transpose``
    are the same map, and so are ``unwhiten`` and ``unwhiten_transpose``.
    ``unwhiten(z)`` with independent standard normal ``z`` is a draw from
    ``N(0, Gamma)``.

    Attributes:
        first_column: The entries ``c_0 .. c_(n-1)``.
        backend: ``"python"`` or ``"numpy"``.

    References:
        [EQ-NUM-CIRC-002].

    """

    __slots__ = ("_half", "_root", "_shift", "backend", "first_column")

    @_equation("EQ-NUM-CIRC-002")
    def __init__(
        self, first_column: Sequence[float], *, backend: str = "python"
    ) -> None:
        """Store the first column after checking symmetry and definiteness.

        Args:
            first_column: ``c_0 .. c_(n-1)`` with ``c_j == c_(n-j)``.
            backend: ``"python"`` or ``"numpy"``.

        Raises:
            TypeError: If the column is not a sequence of real numbers.
            ValueError: If it is empty or not finite, not symmetric, or an
                eigenvalue is not positive beyond the resolution of the
                computed eigenvalues. Nothing is added to the diagonal.
            ImportError: If the NumPy backend is requested and NumPy is
                absent.

        Equation:
            [EQ-NUM-CIRC-002].

        References:
            [EQ-NUM-CIRC-002].

        """
        _check_choice(backend, BACKENDS, "backend")
        column = _column(first_column, "first_column")
        if not _is_symmetric(column):
            raise ValueError(
                "first_column must satisfy c[j] == c[n - j]: a circulant "
                "covariance is symmetric"
            )
        spectrum, shift = _half_spectrum(column, backend)
        half = [value.real for value in spectrum]
        margin = _eigenvalue_margin([math.ldexp(value, -shift) for value in column])
        smallest = min(half)
        if not smallest > margin:
            raise ValueError(
                "the circulant matrix is not positive definite to working "
                f"precision (smallest eigenvalue {math.ldexp(smallest, shift):.3e}, "
                f"resolution {math.ldexp(margin, shift):.3e})"
            )
        self.first_column = tuple(column)
        self.backend = backend
        self._half = half
        self._shift = shift
        self._root = [math.sqrt(value) for value in half]

    @property
    @_equation("EQ-NUM-CIRC-002")
    def dimension(self) -> int:
        """Return ``n``.

        References:
            [EQ-NUM-CIRC-002]. No equation is evaluated.

        """
        return len(self.first_column)

    @_equation("EQ-NUM-CIRC-001")
    @_equation("EQ-NUM-CIRC-002")
    def eigenvalues(self) -> Vector:
        """Return the ``n`` eigenvalues in the order of the transform bins.

        Returns:
            ``lambda_k = sum_j c_j cos(2 pi j k / n)``, all positive, with
            ``lambda_k = lambda_(n-k)``.

        Raises:
            OverflowError: If an eigenvalue is not representable in
                binary64.

        Equation:
            [EQ-NUM-CIRC-002].

        References:
            [EQ-NUM-CIRC-001], [EQ-NUM-CIRC-002].

        """
        n = self.dimension
        half = _restore_all(list(self._half), True, self._shift)
        return tuple(half + half[(n - 1) // 2 : 0 : -1])

    @_equation("EQ-NUM-CIRC-002")
    def _root_shift(self) -> tuple[list[float], int]:
        """Return the weights of the factor with an even exponent removed.

        Returns:
            ``(w, s)`` with ``sqrt(lambda_k) = w_k 2^s``. The exponent of
            the eigenvalues is halved exactly when it is even; an odd one is
            made even by moving a factor ``sqrt(2)`` into the weights.

        Equation:
            [EQ-NUM-CIRC-002].

        References:
            [EQ-NUM-CIRC-002].

        """
        if self._shift % 2 == 0:
            return self._root, self._shift // 2
        root_two = math.sqrt(2.0)
        return [value * root_two for value in self._root], (self._shift - 1) // 2

    @_equation("EQ-NUM-CIRC-002")
    def whiten(self, vector: Sequence[float]) -> Vector:
        """Return ``C^-1 r = F^-1 diag(lambda^(-1/2)) F r``.

        References:
            [EQ-NUM-CIRC-002].

        """
        checked = _vector(vector, self.dimension, "vector")
        weights, shift = self._root_shift()
        inverse = [1.0 / value for value in weights]
        return tuple(_filtered(checked, inverse, self.backend, -shift))

    @_equation("EQ-NUM-CIRC-002")
    def whiten_transpose(self, vector: Sequence[float]) -> Vector:
        """Return ``C^-T v``; the factor is symmetric.

        References:
            [EQ-NUM-CIRC-002].

        """
        return self.whiten(vector)

    @_equation("EQ-NUM-CIRC-002")
    def unwhiten(self, vector: Sequence[float]) -> Vector:
        """Return ``C z = F^-1 diag(lambda^(1/2)) F z``.

        References:
            [EQ-NUM-CIRC-002].

        """
        checked = _vector(vector, self.dimension, "vector")
        weights, shift = self._root_shift()
        return tuple(_filtered(checked, weights, self.backend, shift))

    @_equation("EQ-NUM-CIRC-002")
    def unwhiten_transpose(self, vector: Sequence[float]) -> Vector:
        """Return ``C'v``; the factor is symmetric.

        References:
            [EQ-NUM-CIRC-002].

        """
        return self.unwhiten(vector)

    @_equation("EQ-NUM-CIRC-002")
    def apply(self, vector: Sequence[float]) -> Vector:
        """Return ``Gamma v`` by one pair of transforms.

        Args:
            vector: Finite vector of length ``n``.

        Returns:
            ``F^-1 diag(lambda) F v``.

        References:
            [EQ-NUM-CIRC-002].

        """
        checked = _vector(vector, self.dimension, "vector")
        return tuple(_filtered(checked, self._half, self.backend, self._shift))

    @_equation("EQ-NUM-CIRC-002")
    def solve(self, vector: Sequence[float]) -> Vector:
        """Return ``Gamma^-1 v`` by one pair of transforms.

        Args:
            vector: Finite vector of length ``n``.

        Returns:
            ``F^-1 diag(1 / lambda) F v``.

        References:
            [EQ-NUM-CIRC-002].

        """
        checked = _vector(vector, self.dimension, "vector")
        inverse = [1.0 / value for value in self._half]
        return tuple(_filtered(checked, inverse, self.backend, -self._shift))

    @_equation("EQ-NUM-CIRC-002")
    def log_det(self) -> float:
        """Return ``log det Gamma = sum_k log lambda_k``.

        Returns:
            The sum over the ``n`` eigenvalues, by ``math.fsum``.

        Equation:
            [EQ-NUM-CIRC-002].

        References:
            [EQ-NUM-CIRC-002].

        """
        n = self.dimension
        logs = [math.log(value) for value in self._half]
        doubled = logs[1 : (n + 1) // 2]
        total = math.fsum(logs) + math.fsum(doubled)
        return total + n * self._shift * math.log(2.0)
