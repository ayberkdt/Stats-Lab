"""Toeplitz matrices as operators, and their circulant approximations.

A Toeplitz matrix has constant diagonals: ``T_ij = t_(i-j)``. An ``m x n``
matrix is fixed by its first column ``t_0 .. t_(m-1)`` and its first row
``t_0, t_(-1) .. t_(-(n-1))``, that is by ``m + n - 1`` numbers.
:class:`ToeplitzOperator` stores those numbers and multiplies without
forming the matrix [EQ-NUM-TOEP-001]:

- the product ``T x`` is the part of the convolution of the generating
  sequence ``(t_(-(n-1)) .. t_(m-1))`` with ``x`` in which the two overlap
  completely;
- it is computed either directly (``m n`` products, each row summed by
  ``math.fsum``) or by a circular convolution of a length at least
  ``m + n - 1``, with the transform of the generating sequence kept from one
  product to the next, so a product costs two transforms.

A fast product is not a fast solve. An iterative solver needs a number of
products that depends on the spectrum of the matrix, and a statement about
the cost of a solve has to include that number. A Toeplitz matrix is also
not diagonalized by the transform; that is true of circulant matrices only.
What the transform gives for a Toeplitz system is a preconditioner:
:func:`strang_circulant` and :func:`chan_circulant` return circulant
matrices close to a square Toeplitz matrix [EQ-NUM-TOEP-002], and the
``inverse()`` of either is an operator that
:func:`uncertis.numerics.linalg.conjugate_gradient` accepts as
``preconditioner``. Whether it helps is decided by the iteration counts the
solver reports, not assumed.

References:
    [EQ-NUM-TOEP-001], [EQ-NUM-TOEP-002], [REF-STRANG-1986],
    [REF-CHAN-1988], [REF-CHAN-NG-1996], [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg.dense import Vector
from uncertis.numerics.linalg.operators import OperatorBase
from uncertis.numerics.transforms.circulant import CirculantOperator, _column
from uncertis.numerics.transforms.convolution import (
    CIRCULAR_METHODS,
    _direct_range,
    _direct_work,
    _engine,
    _padded_length,
    _peak_exponent,
    _rescaled,
    _restore_all,
    _single_work,
)
from uncertis.numerics.transforms.planning import BACKENDS, _check_choice


class ToeplitzOperator(OperatorBase):
    """The ``m x n`` Toeplitz matrix ``T_ij = t_(i-j)`` as a linear operator.

    Attributes:
        first_column: ``t_0 .. t_(m-1)``.
        first_row: ``t_0, t_(-1) .. t_(-(n-1))``.
        method: The algorithm of a product: ``"direct"`` or ``"fft"``.
        backend: ``"python"`` or ``"numpy"``.
        transform_length: Length of the transforms of the ``"fft"`` method;
            ``None`` for ``"direct"``.

    References:
        [EQ-NUM-TOEP-001].

    """

    __slots__ = (
        "_generator",
        "_reversed",
        "_shift",
        "_spectrum",
        "backend",
        "first_column",
        "first_row",
        "method",
        "transform_length",
    )

    @_equation("EQ-NUM-CONV-005")
    @_equation("EQ-NUM-TOEP-001")
    def __init__(
        self,
        first_column: Sequence[float],
        first_row: Sequence[float] | None = None,
        *,
        method: str = "auto",
        backend: str = "python",
    ) -> None:
        """Store the generating sequence and, for ``"fft"``, its transform.

        Args:
            first_column: ``t_0 .. t_(m-1)``, finite and non-empty.
            first_row: ``t_0, t_(-1) .. t_(-(n-1))``; its first entry must
                equal that of the column. ``None`` takes the column, which
                gives the symmetric matrix ``T_ij = t_|i-j|``.
            method: ``"auto"`` (the cheaper by the work model of
                [EQ-NUM-CONV-005]), ``"direct"`` or ``"fft"``.
            backend: ``"python"`` or ``"numpy"``.

        Raises:
            TypeError: If the column or the row is not a sequence of real
                numbers.
            ValueError: If one of them is empty or not finite, their first
                entries differ, or an option is unknown.
            ImportError: If the NumPy backend is requested and NumPy is
                absent.

        Equation:
            [EQ-NUM-TOEP-001].

        References:
            [EQ-NUM-TOEP-001].

        """
        _check_choice(method, CIRCULAR_METHODS, "method")
        _check_choice(backend, BACKENDS, "backend")
        column = _column(first_column, "first_column")
        row = column if first_row is None else _column(first_row, "first_row")
        if row[0] != column[0]:
            raise ValueError(
                "first_row[0] must equal first_column[0]: both are the diagonal"
            )
        rows, columns = len(column), len(row)
        generator = row[:0:-1] + column
        size = _padded_length(rows + columns - 1, True)
        if method == "auto":
            direct = _direct_work(
                rows + columns - 1, columns, columns - 1, rows + columns - 1, True
            )
            method = (
                "fft" if _single_work(size, True, transforms=2) < direct else "direct"
            )
        self.first_column = tuple(column)
        self.first_row = tuple(row)
        self.method = method
        self.backend = backend
        self._generator = generator
        self._reversed = generator[::-1]
        self._shift = 0
        self._spectrum: list[complex] | None = None
        self.transform_length: int | None = None
        if method == "fft":
            self.transform_length = size
            exponent = _peak_exponent(generator, True)
            scaled = generator
            if exponent is not None:
                scaled, self._shift = _rescaled(generator, True, exponent)
            forward = _engine(size, True, backend)[0]
            self._spectrum = forward(scaled + [0.0] * (size - len(scaled)))
        super().__init__(rows, columns, name="Toeplitz")

    @property
    @_equation("EQ-NUM-TOEP-001")
    def is_symmetric(self) -> bool:
        """Return whether the matrix is square with ``t_(-k) == t_k``, exactly.

        Returns:
            ``True`` for a symmetric matrix.

        References:
            [EQ-NUM-TOEP-001]. No equation is evaluated.

        """
        return self.first_column == self.first_row

    @_equation("EQ-NUM-CONV-002")
    @_equation("EQ-NUM-TOEP-001")
    def _transformed(self, vector: Vector, conjugate: bool) -> list[float]:
        """Return the circular convolution or correlation with the generator.

        Args:
            vector: Validated vector, shorter than the transform length.
            conjugate: ``False`` for the convolution used by ``T x``,
                ``True`` for the correlation used by ``T'y``.

        Returns:
            The ``transform_length`` values at the scale of the input.

        Raises:
            OverflowError: If a value is not representable in binary64.

        Equation:
            [EQ-NUM-TOEP-001].

        References:
            [EQ-NUM-TOEP-001], [EQ-NUM-CONV-002].

        """
        size = self.transform_length
        spectrum = self._spectrum
        assert size is not None and spectrum is not None  # the "fft" method
        data = list(vector)
        exponent = _peak_exponent(data, True)
        if exponent is None:
            return [0.0] * size
        data, own = _rescaled(data, True, exponent)
        forward, inverse_sum = _engine(size, True, self.backend)
        other = forward(data + [0.0] * (size - len(data)))
        if conjugate:
            product = [g.conjugate() * v for g, v in zip(spectrum, other, strict=True)]
        else:
            product = [g * v for g, v in zip(spectrum, other, strict=True)]
        values = [value / size for value in inverse_sum(product)]
        return _restore_all(values, True, own + self._shift)

    @_equation("EQ-NUM-TOEP-001")
    def _forward(self, vector: Vector) -> Sequence[float]:
        """Return ``T x``, rows ``n - 1 .. m + n - 2`` of the convolution.

        References:
            [EQ-NUM-TOEP-001].

        """
        rows, columns = self._shape
        if self.method == "direct":
            return _direct_range(
                self._generator, list(vector), True, columns - 1, rows + columns - 1
            )
        return self._transformed(vector, False)[columns - 1 : rows + columns - 1]

    @_equation("EQ-NUM-TOEP-001")
    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Return ``T'y``, the correlation of the generator with ``y``.

        References:
            [EQ-NUM-TOEP-001].

        """
        rows, columns = self._shape
        if self.method == "direct":
            return _direct_range(
                self._reversed, list(vector), True, rows - 1, rows + columns - 1
            )
        values = self._transformed(vector, True)
        if columns == 1:
            return values[:1]
        return values[-(columns - 1) :] + values[:1]


@_equation("EQ-NUM-TOEP-002")
def _square_generators(operator: ToeplitzOperator) -> tuple[list[float], list[float]]:
    """Return the two generating halves of a square Toeplitz operator.

    Args:
        operator: Candidate operator.

    Returns:
        ``(lower, upper)`` with ``lower[j] = t_j`` and ``upper[j] = t_(-j)``
        for ``j = 0 .. n - 1``.

    Raises:
        TypeError: If the argument is not a :class:`ToeplitzOperator`.
        ValueError: If the operator is not square.

    References:
        [EQ-NUM-TOEP-002]. No equation is evaluated.

    """
    if not isinstance(operator, ToeplitzOperator):
        raise TypeError("operator must be a ToeplitzOperator")
    rows, columns = operator.shape
    if rows != columns:
        raise ValueError(
            f"a circulant approximation needs a square matrix; got {rows} x {columns}"
        )
    return list(operator.first_column), list(operator.first_row)


@_equation("EQ-NUM-TOEP-002")
@_source("REF-CHAN-NG-1996", where=None, relation="background")
@_source("REF-STRANG-1986", where=None, relation="background")
@_scientific_method(
    "uncertis.strang_circulant", operation="numerics.transforms.circulant_approximation"
)
def strang_circulant(operator: ToeplitzOperator) -> CirculantOperator:
    """Return Strang's circulant approximation of a square Toeplitz matrix.

    The central diagonals of the Toeplitz matrix are copied and wrapped
    around: the first column of the circulant is ``s_j = t_j`` for
    ``0 <= j <= n // 2`` and ``s_j = t_(j-n)`` for ``n // 2 < j < n``.

    The result is a circulant matrix, not the Toeplitz matrix: it differs
    from it in the corners, by the diagonals that were not copied. It is not
    guaranteed to be positive definite, nor nonsingular, when the Toeplitz
    matrix is; ``inverse()`` refuses a singular one.

    Args:
        operator: A square :class:`ToeplitzOperator`.

    Returns:
        The :class:`CirculantOperator` with the backend of ``operator``.

    Raises:
        TypeError: If the argument is not a :class:`ToeplitzOperator`.
        ValueError: If it is not square.

    Equation:
        [EQ-NUM-TOEP-002].

    References:
        [EQ-NUM-TOEP-002], [REF-STRANG-1986], [REF-CHAN-NG-1996].

    """
    lower, upper = _square_generators(operator)
    n = len(lower)
    half = n // 2
    column = lower[: half + 1] + [upper[n - j] for j in range(half + 1, n)]
    return CirculantOperator(column, backend=operator.backend)


@_equation("EQ-NUM-TOEP-002")
@_source("REF-CHAN-1988", where=None, relation="background")
@_source("REF-CHAN-NG-1996", where=None, relation="background")
@_scientific_method(
    "uncertis.chan_circulant", operation="numerics.transforms.circulant_approximation"
)
def chan_circulant(operator: ToeplitzOperator) -> CirculantOperator:
    """Return T. Chan's circulant approximation of a square Toeplitz matrix.

    Among all circulant matrices it is the nearest to the Toeplitz matrix in
    the Frobenius norm. Entry ``c_j`` of its first column fills ``n - j``
    places on diagonal ``j`` of the Toeplitz matrix and ``j`` places on
    diagonal ``j - n``, so the minimizer is their mean:
    ``c_j = ((n - j) t_j + j t_(j-n)) / n``.

    For a symmetric positive definite Toeplitz matrix the result is
    symmetric positive definite as well, since its eigenvalues are Rayleigh
    quotients of the Toeplitz matrix with the Fourier vectors.

    Args:
        operator: A square :class:`ToeplitzOperator`.

    Returns:
        The :class:`CirculantOperator` with the backend of ``operator``.

    Raises:
        TypeError: If the argument is not a :class:`ToeplitzOperator`.
        ValueError: If it is not square.

    Equation:
        [EQ-NUM-TOEP-002].

    References:
        [EQ-NUM-TOEP-002], [REF-CHAN-1988], [REF-CHAN-NG-1996].

    """
    lower, upper = _square_generators(operator)
    n = len(lower)
    column = [lower[0]] + [
        ((n - j) / n) * lower[j] + (j / n) * upper[n - j] for j in range(1, n)
    ]
    return CirculantOperator(column, backend=operator.backend)
