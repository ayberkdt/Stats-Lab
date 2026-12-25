"""Truncated multivariate power series: the arithmetic of local maps.

A :class:`TruncatedSeries` stands for a function near an expansion point
``x0``, written in the displacement ``dx = x - x0`` as
``f(x0 + dx) = sum_alpha c_alpha dx^alpha + R`` with the multi-indices of a
:class:`~uncertis.numerics.differential_algebra.MonomialBasis`
([EQ-DA-SERIES-001]). The stored numbers are **Taylor coefficients**
``c_alpha = (1/alpha!) d^alpha f(x0)``; the raw partial derivative is
``alpha! c_alpha`` and is returned only by the methods whose name says
"derivative". Sums, products, quotients and elementary functions of series
are again series, each computed coefficient by coefficient with every term
above the truncation discarded, which is exact arithmetic in the quotient
ring of [EQ-DA-PRODUCT-001] and commutes with composition: the series of
``g(f(x))`` is the composition of the series of ``g`` and ``f``. Evaluating a
program on the series ``x0_i + dx_i`` therefore returns the Taylor polynomial
of the program, with all mixed partial derivatives up to the order, at the
cost of one evaluation in this arithmetic. The construction is the classical
one of differential algebra and of Taylor-mode automatic differentiation; the
rules used here are derived in the equation registry and checked against
exact rational arithmetic, not taken from a text.

A series subclasses the tape operand of
:mod:`uncertis.numerics.autodiff.forward`, so every program written with the
arithmetic operators, comparisons, ``abs`` and
:class:`~uncertis.numerics.admath` runs on series unchanged.

Main entry points:
    ``series_variables``: the series ``x0_i + dx_i`` of an expansion point.
    ``TruncatedSeries``: arithmetic, ``taylor_coefficient`` and
        ``partial_derivative``, ``gradient``, ``hessian``,
        ``derivative_tensor``, ``directional_derivative``, ``evaluate``,
        ``differentiate``, ``integrate``, ``substitute``, ``truncate`` and
        the conversions ``to_exact`` and ``to_float``.

Assumptions:
    Coefficients are finite ``float`` values or, in an exact series,
    ``fractions.Fraction`` values; the two kinds are never mixed silently.
    An exact series supports the ring and field operations only; a
    transcendental function of it is refused, because its coefficients are
    not rational. A coefficient that is exactly zero is not stored; a small
    coefficient is never discarded. A float coefficient that overflows or
    becomes NaN raises ``OverflowError`` instead of being stored.

Common pitfalls:
    - ``taylor_coefficient((2, 0))`` is half of the second derivative;
      ``partial_derivative((2, 0))`` is the second derivative.
    - The truncation error ``R`` is not estimated here: a series is the
      Taylor polynomial of the program, not a bound on the function.
    - Comparisons, ``bool`` and ``==`` read the constant term, as dual
      numbers do, so a branch selects one piece of a piecewise function and
      the series of that piece is returned. Use ``same_terms`` to compare
      two series coefficient by coefficient.
    - ``abs`` at 0, ``sqrt`` at 0, ``asin`` and ``acos`` at +-1 and
      ``hypot`` at the origin have no Taylor expansion and raise
      ``NonDifferentiableError`` for every order above 0.
    - ``differentiate`` lowers the order by one: the coefficients of the
      highest degree of a derivative are not known.

Experimental (unreleased; ADR-0560).

References:
    [EQ-DA-SERIES-001], [EQ-DA-PRODUCT-001], [EQ-DA-QUOTIENT-001],
    [EQ-DA-FUNCTION-001], [EQ-DA-RADIAL-001], [EQ-DA-DERIVATIVE-001],
    [REF-BERZ-1999], [REF-GRIEWANK-WALTHER-2008],
    [REF-NEIDINGER-2013].

"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from fractions import Fraction
from numbers import Real
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.autodiff._kink_policy import NonDifferentiableError
from uncertis.numerics.autodiff.forward import (
    AutodiffUnsupportedError,
    Dual,
    _TapeOperand,
    _unsupported,
)
from uncertis.numerics.differential_algebra.monomials import (
    DEFAULT_MAX_COEFFICIENTS,
    MonomialBasis,
    MultiIndex,
    monomial_basis,
)

__all__ = [
    "Coefficient",
    "TruncatedSeries",
    "series_variables",
]

Coefficient = float | Fraction

_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)
_LOG_TWO = math.log(2.0)
_LOG_TEN = math.log(10.0)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _is_scalar(value: object) -> bool:
    """Return whether ``value`` is a plain real number (not a ``bool``).

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    return isinstance(value, Real) and not isinstance(value, bool)


@_source(
    "REF-PYTHON-FRACTIONS",
    where="Python 3.12 fractions: fractions.Fraction",
    review="locator_checked",
    relation="background",
)
@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _to_coefficient(value: object, exact: bool, name: str = "value") -> Coefficient:
    """Convert a real number to a coefficient of the requested kind.

    A float entering an exact series is converted to the rational number it
    stores, without rounding.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If it is not finite.

    References:
        [REF-PYTHON-FRACTIONS], project validation policy
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if not _is_scalar(value):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if exact:
        if isinstance(value, Fraction):
            return value
        if isinstance(value, int):
            return Fraction(value)
        number = float(cast(float, value))
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite, got {number}")
        return Fraction(number)
    number = float(cast(float, value))
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}")
    return number


@_equation("EQ-DA-SERIES-001")
def _make(
    basis: MonomialBasis,
    positions: tuple[int, ...],
    values: tuple[Coefficient, ...],
    exact: bool,
) -> TruncatedSeries:
    """Build a series from sorted positions and nonzero values.

    Raises:
        OverflowError: If a float coefficient is infinite or NaN.

    References:
        [EQ-DA-SERIES-001]. No equation is evaluated.

    """
    if not exact and not all(map(math.isfinite, values)):
        raise OverflowError(
            "a coefficient of the truncated series is not finite (overflow or an "
            "invalid operation); no series is returned"
        )
    result: TruncatedSeries = object.__new__(TruncatedSeries)
    result._basis = basis
    result._positions = positions
    result._values = values
    result._exact = exact
    if positions and positions[0] == 0:
        result.value = cast(float, values[0])
    else:
        result.value = cast(float, Fraction(0)) if exact else 0.0
    return result


@_equation("EQ-DA-SERIES-001")
def _from_dense(
    basis: MonomialBasis, dense: Sequence[Coefficient | int], exact: bool
) -> TruncatedSeries:
    """Build a series from one entry per monomial, dropping exact zeros.

    References:
        [EQ-DA-SERIES-001]. No equation is evaluated.

    """
    positions = tuple([k for k, value in enumerate(dense) if value != 0])
    values = tuple([cast(Coefficient, dense[k]) for k in positions])
    return _make(basis, positions, values, exact)


@_equation("EQ-DA-SERIES-001")
def _from_mapping(
    basis: MonomialBasis, terms: Mapping[int, Coefficient | int], exact: bool
) -> TruncatedSeries:
    """Build a series from a position-to-value mapping, dropping exact zeros.

    References:
        [EQ-DA-SERIES-001]. No equation is evaluated.

    """
    positions = tuple(sorted(k for k, value in terms.items() if value != 0))
    values = tuple([cast(Coefficient, terms[k]) for k in positions])
    return _make(basis, positions, values, exact)


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _foreign(other: object) -> object:
    """Refuse a dual or a tape variable; return ``NotImplemented`` otherwise.

    Raises:
        AutodiffUnsupportedError: If ``other`` is a dual number or a
            reverse-mode variable.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

    """
    if isinstance(other, Dual | _TapeOperand):
        raise AutodiffUnsupportedError(
            "a TruncatedSeries cannot be combined with a Dual or a reverse-mode "
            "variable; expand the whole program in series instead"
        )
    return NotImplemented


class TruncatedSeries(_TapeOperand):
    """A truncated multivariate power series with Taylor coefficients.

    Args:
        basis: The monomials of the truncation.
        coefficients: Taylor coefficients by multi-index; monomials not
            named are zero.
        exact: Store ``Fraction`` coefficients and compute exactly.

    Raises:
        TypeError: If a coefficient is not a real number.
        ValueError: If a multi-index lies outside the basis or a coefficient
            is not finite.

    Equation:
        [EQ-DA-SERIES-001].

    References:
        [REF-BERZ-1999], [REF-GRIEWANK-WALTHER-2008].

    """

    __slots__ = ("_basis", "_exact", "_positions", "_values", "value")

    _basis: MonomialBasis
    _positions: tuple[int, ...]
    _values: tuple[Coefficient, ...]
    _exact: bool

    @_equation("EQ-DA-SERIES-001")
    def __init__(
        self,
        basis: MonomialBasis,
        coefficients: Mapping[Sequence[int], float | Fraction] | None = None,
        *,
        exact: bool = False,
    ) -> None:
        """Validate and store the coefficients.

        References:
            [EQ-DA-SERIES-001].

        """
        if not isinstance(basis, MonomialBasis):
            raise TypeError("basis must be a MonomialBasis")
        terms: dict[int, Coefficient] = {}
        for alpha, value in (coefficients or {}).items():
            position = basis.position(alpha)
            terms[position] = _to_coefficient(
                value, bool(exact), f"coefficient of {tuple(alpha)}"
            )
        built = _from_mapping(basis, terms, bool(exact))
        self._basis = built._basis
        self._positions = built._positions
        self._values = built._values
        self._exact = built._exact
        self.value = built.value

    # -- construction ------------------------------------------------------

    @classmethod
    @_equation("EQ-DA-SERIES-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def constant(
        cls, basis: MonomialBasis, value: float | Fraction, *, exact: bool = False
    ) -> TruncatedSeries:
        """Return the series of a constant.

        Args:
            basis: The monomials of the truncation.
            value: The constant.
            exact: Store a ``Fraction``.

        Returns:
            The series with the single coefficient ``c_0 = value``.

        Equation:
            [EQ-DA-SERIES-001].

        References:
            [REF-BERZ-1999].

        """
        return cls(basis, {(0,) * basis.dimension: value}, exact=exact)

    @classmethod
    @_equation("EQ-DA-SERIES-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def variable(
        cls,
        basis: MonomialBasis,
        index: int,
        center: float | Fraction = 0.0,
        *,
        exact: bool = False,
    ) -> TruncatedSeries:
        """Return the series ``center + dx_index`` of one coordinate.

        Args:
            basis: The monomials of the truncation.
            index: Which variable, ``0 <= index < dimension``.
            center: Value of the coordinate at the expansion point.
            exact: Store ``Fraction`` coefficients.

        Returns:
            The series with constant term ``center`` and unit coefficient of
            ``dx_index`` (the linear term is absent for a basis of order 0 or
            a box that forbids it).

        Raises:
            ValueError: If ``index`` is out of range.

        Equation:
            [EQ-DA-SERIES-001].

        References:
            [REF-BERZ-1999].

        """
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("index must be an integer")
        if not 0 <= index < basis.dimension:
            raise ValueError(f"index must lie in [0, {basis.dimension}), got {index}")
        unit = tuple(1 if j == index else 0 for j in range(basis.dimension))
        terms: dict[Sequence[int], float | Fraction] = {(0,) * basis.dimension: center}
        if basis.contains(unit):
            terms[unit] = 1
        return cls(basis, terms, exact=exact)

    # -- description -------------------------------------------------------

    @property
    @_equation("EQ-DA-BASIS-001")
    def basis(self) -> MonomialBasis:
        """Return the monomial basis of the truncation.

        References:
            [EQ-DA-BASIS-001]. No equation is evaluated.

        """
        return self._basis

    @property
    @_equation("EQ-DA-BASIS-001")
    def order(self) -> int:
        """Return the truncation order.

        References:
            [EQ-DA-BASIS-001]. No equation is evaluated.

        """
        return self._basis.order

    @property
    @_equation("EQ-DA-BASIS-001")
    def dimension(self) -> int:
        """Return the number of variables.

        References:
            [EQ-DA-BASIS-001]. No equation is evaluated.

        """
        return self._basis.dimension

    @property
    @_source("REF-PYTHON-FRACTIONS", where=None, relation="background")
    def exact(self) -> bool:
        """Return whether the coefficients are exact rational numbers.

        References:
            [REF-PYTHON-FRACTIONS]. No equation is evaluated.

        """
        return self._exact

    @property
    @_equation("EQ-DA-SERIES-001")
    def stored_terms(self) -> int:
        """Return the number of stored (nonzero) coefficients.

        References:
            [EQ-DA-SERIES-001]. No equation is evaluated.

        """
        return len(self._positions)

    @_equation("EQ-DA-SERIES-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def coefficients(self) -> dict[MultiIndex, Coefficient]:
        """Return the stored Taylor coefficients by multi-index.

        Returns:
            A new dictionary in basis order; absent monomials are zero.

        Equation:
            [EQ-DA-SERIES-001].

        References:
            [REF-BERZ-1999].

        """
        exponents = self._basis.exponents
        return {
            exponents[k]: value
            for k, value in zip(self._positions, self._values, strict=True)
        }

    @_equation("EQ-DA-SERIES-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def dense_coefficients(self) -> tuple[Coefficient, ...]:
        """Return one Taylor coefficient per monomial, zeros included.

        Returns:
            A tuple of length ``basis.size`` in basis order.

        Equation:
            [EQ-DA-SERIES-001].

        References:
            [REF-BERZ-1999].

        """
        zero: Coefficient = Fraction(0) if self._exact else 0.0
        dense = [zero] * self._basis.size
        for k, value in zip(self._positions, self._values, strict=True):
            dense[k] = value
        return tuple(dense)

    @_equation("EQ-DA-SERIES-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def taylor_coefficient(self, exponents: Sequence[int]) -> Coefficient:
        """Return the Taylor coefficient ``c_alpha`` of one monomial.

        Args:
            exponents: The multi-index ``alpha``.

        Returns:
            ``c_alpha = (1/alpha!) d^alpha f(x0)``, zero when not stored.

        Raises:
            ValueError: If the monomial lies outside the truncation (its
                coefficient is unknown, not zero).

        Equation:
            [EQ-DA-SERIES-001].

        References:
            [REF-BERZ-1999].

        """
        position = self._basis.position(exponents)
        found = bisect_left(self._positions, position)
        if found < len(self._positions) and self._positions[found] == position:
            return self._values[found]
        return Fraction(0) if self._exact else 0.0

    @_equation("EQ-DA-DERIVATIVE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 13.3",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def partial_derivative(self, exponents: Sequence[int]) -> Coefficient:
        """Return the raw partial derivative ``d^alpha f(x0)``.

        Args:
            exponents: The multi-index ``alpha`` (how often each variable is
                differentiated).

        Returns:
            ``alpha! c_alpha``.

        Raises:
            ValueError: If the derivative order exceeds the truncation.

        Equation:
            [EQ-DA-DERIVATIVE-001].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 13.3].

        """
        coefficient = self.taylor_coefficient(exponents)
        factor = math.prod(math.factorial(a) for a in exponents)
        return coefficient * factor

    @_equation("EQ-DA-DERIVATIVE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 13.2",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def gradient(self) -> tuple[Coefficient, ...]:
        """Return the first partial derivatives at the expansion point.

        Raises:
            ValueError: If the truncation holds no first-order term of a
                variable.

        Equation:
            [EQ-DA-DERIVATIVE-001].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 13.2].

        """
        d = self._basis.dimension
        return tuple(
            self.taylor_coefficient(tuple(1 if j == i else 0 for j in range(d)))
            for i in range(d)
        )

    @_equation("EQ-DA-DERIVATIVE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 13.3",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def hessian(self) -> tuple[tuple[Coefficient, ...], ...]:
        """Return the matrix of second partial derivatives.

        The entry ``(i, j)`` is ``d^2 f / dx_i dx_j``: twice the Taylor
        coefficient on the diagonal and the Taylor coefficient itself off the
        diagonal. The matrix is symmetric by construction, because a series
        stores one coefficient per multi-index.

        Raises:
            ValueError: If the truncation holds no second-order term.

        Equation:
            [EQ-DA-DERIVATIVE-001].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 13.3].

        """
        d = self._basis.dimension
        rows: list[tuple[Coefficient, ...]] = []
        for i in range(d):
            row: list[Coefficient] = []
            for j in range(d):
                alpha = [0] * d
                alpha[i] += 1
                alpha[j] += 1
                row.append(self.partial_derivative(alpha))
            rows.append(tuple(row))
        return tuple(rows)

    @_equation("EQ-DA-DERIVATIVE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 13.3",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def derivative_tensor(self, order: int) -> dict[tuple[int, ...], Coefficient]:
        """Return the nonzero partial derivatives of one order.

        The derivative tensor of order ``k`` is symmetric; only one entry per
        set of equal entries is returned, keyed by the variable indices in
        nondecreasing order: ``(0, 0, 2)`` is ``d^3 f / dx_0^2 dx_2``.

        Args:
            order: Derivative order ``k``, between 0 and the truncation order.

        Returns:
            Raw partial derivatives ``alpha! c_alpha`` of the stored terms of
            total degree ``k``.

        Raises:
            ValueError: If ``order`` is outside the truncation.

        Equation:
            [EQ-DA-DERIVATIVE-001].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 13.3].

        """
        if isinstance(order, bool) or not isinstance(order, int):
            raise TypeError("order must be an integer")
        if not 0 <= order <= self._basis.order:
            raise ValueError(f"order must lie in [0, {self._basis.order}], got {order}")
        offsets = self._basis.degree_offsets
        low, high = offsets[order], offsets[order + 1]
        exponents = self._basis.exponents
        tensor: dict[tuple[int, ...], Coefficient] = {}
        for k, value in zip(self._positions, self._values, strict=True):
            if low <= k < high:
                alpha = exponents[k]
                key = tuple(i for i, a in enumerate(alpha) for _ in range(a))
                tensor[key] = value * math.prod(math.factorial(a) for a in alpha)
        return tensor

    @_equation("EQ-DA-DERIVATIVE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 13.1",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def directional_derivative(
        self, direction: Sequence[float | Fraction], order: int = 1
    ) -> Coefficient:
        """Return the ``k``-th derivative along a direction.

        ``d^k/dt^k f(x0 + t v) at t = 0`` equals
        ``k! sum_(|alpha| = k) c_alpha v^alpha``.

        Args:
            direction: The vector ``v``, one entry per variable.
            order: The derivative order ``k``.

        Returns:
            The directional derivative.

        Raises:
            ValueError: If the length is wrong or ``order`` is outside the
                truncation.

        Equation:
            [EQ-DA-DERIVATIVE-001].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 13.1].

        """
        if isinstance(order, bool) or not isinstance(order, int):
            raise TypeError("order must be an integer")
        if not 0 <= order <= self._basis.order:
            raise ValueError(f"order must lie in [0, {self._basis.order}], got {order}")
        vector = self._point(direction, "direction")
        offsets = self._basis.degree_offsets
        low, high = offsets[order], offsets[order + 1]
        exponents = self._basis.exponents
        terms: list[Coefficient] = []
        for k, value in zip(self._positions, self._values, strict=True):
            if low <= k < high:
                monomial: Coefficient = value
                for v, a in zip(vector, exponents[k], strict=True):
                    if a:
                        monomial = monomial * v**a
                terms.append(monomial)
        total = self._sum(terms)
        return total * math.factorial(order)

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def _point(
        self, values: Sequence[float | Fraction], name: str
    ) -> tuple[Coefficient, ...]:
        """Validate one number per variable.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
            evaluated.

        """
        if isinstance(values, str | bytes) or not isinstance(values, Sequence):
            raise TypeError(f"{name} must be a sequence of real numbers")
        point = tuple(
            _to_coefficient(v, self._exact, f"{name}[{i}]")
            for i, v in enumerate(values)
        )
        if len(point) != self._basis.dimension:
            raise ValueError(
                f"{name} must have {self._basis.dimension} entries, got {len(point)}"
            )
        return point

    @_source(
        "REF-PYTHON-MATH",
        where="Python 3.12 math: math.fsum",
        review="locator_checked",
        relation="background",
        note="Documented behavior of directly called math primitives.",
    )
    def _sum(self, terms: Sequence[Coefficient]) -> Coefficient:
        """Sum coefficients: exactly for fractions, with ``fsum`` for floats.

        References:
            [REF-PYTHON-MATH]. No equation is evaluated.

        """
        if self._exact:
            return sum(terms, Fraction(0))
        return math.fsum(cast(Sequence[float], terms))

    @_equation("EQ-DA-SERIES-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def evaluate(self, displacement: Sequence[float | Fraction]) -> Coefficient:
        """Evaluate the polynomial at a displacement from the expansion point.

        Args:
            displacement: ``dx``, one entry per variable.

        Returns:
            ``sum_alpha c_alpha dx^alpha``. For floats the terms are added
            with a correctly rounded sum; each term carries the rounding of
            its own products.

        Raises:
            ValueError: If the length is wrong or an entry is not finite.

        Equation:
            [EQ-DA-SERIES-001].

        References:
            [REF-BERZ-1999].

        """
        point = self._point(displacement, "displacement")
        exponents = self._basis.exponents
        one: Coefficient = Fraction(1) if self._exact else 1.0
        powers: list[list[Coefficient]] = []
        for i, v in enumerate(point):
            cap = self._basis.order
            if self._basis.max_degrees is not None:
                cap = self._basis.max_degrees[i]
            column = [one]
            for _ in range(cap):
                column.append(column[-1] * v)
            powers.append(column)
        terms: list[Coefficient] = []
        for k, value in zip(self._positions, self._values, strict=True):
            monomial: Coefficient = value
            for i, a in enumerate(exponents[k]):
                if a:
                    monomial = monomial * powers[i][a]
            terms.append(monomial)
        result = self._sum(terms)
        if not self._exact and not math.isfinite(result):
            raise OverflowError("the value of the series is not finite")
        return result

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Section 3.3.1",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (docs.python.org).",
    )
    def same_terms(self, other: object) -> bool:
        """Return whether two series have the same basis and coefficients.

        ``==`` compares constant terms only (as dual numbers do); this is the
        coefficient-by-coefficient comparison.

        References:
            [REF-PYTHON-DATAMODEL, Section 3.3.1]. No equation is evaluated.

        """
        return (
            isinstance(other, TruncatedSeries)
            and self._basis == other._basis
            and self._exact == other._exact
            and self._positions == other._positions
            and self._values == other._values
        )

    @_source(
        "REF-PYTHON-FRACTIONS",
        where="Python 3.12 fractions: fractions.Fraction",
        review="locator_checked",
        relation="background",
    )
    def to_exact(self) -> TruncatedSeries:
        """Return the series with each float replaced by the rational it stores.

        References:
            [REF-PYTHON-FRACTIONS]. No equation is evaluated.

        """
        if self._exact:
            return self
        values = tuple([Fraction(v) for v in self._values])
        return _make(self._basis, self._positions, values, True)

    @_source("REF-PYTHON-FRACTIONS", where=None, relation="background")
    def to_float(self) -> TruncatedSeries:
        """Return the series with each coefficient rounded to a float.

        A coefficient that rounds to zero is dropped.

        Raises:
            OverflowError: If a coefficient is too large for a float.

        References:
            [REF-PYTHON-FRACTIONS]. No equation is evaluated.

        """
        if not self._exact:
            return self
        terms = {
            k: float(v) for k, v in zip(self._positions, self._values, strict=True)
        }
        return _from_mapping(self._basis, terms, False)

    @_equation("EQ-DA-BASIS-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def truncate(
        self, order: int, *, max_degrees: Sequence[int] | None = None
    ) -> TruncatedSeries:
        """Return the series restricted to a lower truncation.

        Args:
            order: New order, at most the present one.
            max_degrees: Optional new box of largest exponents.

        Returns:
            The series in the basis of ``order`` (and the smaller of the two
            boxes), without the monomials outside it.

        Raises:
            ValueError: If ``order`` exceeds the present order.

        Equation:
            [EQ-DA-BASIS-001].

        References:
            [REF-BERZ-1999].

        """
        if isinstance(order, bool) or not isinstance(order, int):
            raise TypeError("order must be an integer")
        if not 0 <= order <= self._basis.order:
            raise ValueError(f"order must lie in [0, {self._basis.order}], got {order}")
        target = monomial_basis(self._basis.dimension, order, max_degrees)
        return self._restricted(self._basis.meet(target))

    @_equation("EQ-DA-BASIS-001")
    def _restricted(self, basis: MonomialBasis) -> TruncatedSeries:
        """Return the series in a basis contained in its own.

        References:
            [EQ-DA-BASIS-001]. No equation is evaluated.

        """
        if basis is self._basis or basis == self._basis:
            return self
        exponents = self._basis.exponents
        positions: list[int] = []
        values: list[Coefficient] = []
        lookup = basis._positions
        for k, value in zip(self._positions, self._values, strict=True):
            found = lookup.get(exponents[k])
            if found is not None:
                positions.append(found)
                values.append(value)
        return _make(basis, tuple(positions), tuple(values), self._exact)

    @_equation("EQ-DA-FUNCTION-001")
    def _nilpotent(self) -> TruncatedSeries:
        """Return the series without its constant term.

        References:
            [EQ-DA-FUNCTION-001]. No equation is evaluated.

        """
        if self._positions and self._positions[0] == 0:
            return _make(
                self._basis, self._positions[1:], self._values[1:], self._exact
            )
        return self

    @_equation("EQ-DA-SERIES-001")
    def _with_constant(self, value: Coefficient) -> TruncatedSeries:
        """Return the series with its constant term replaced.

        References:
            [EQ-DA-SERIES-001]. No equation is evaluated.

        """
        rest = self._nilpotent()
        if value == 0:
            return rest
        return _make(
            self._basis, (0, *rest._positions), (value, *rest._values), self._exact
        )

    # -- conversions that would lose the series ----------------------------

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __float__(self) -> float:
        """Refuse conversion to ``float`` (it would drop every derivative).

        References:
            [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

        """
        raise _unsupported("float() or a math.* function")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __int__(self) -> int:
        """Refuse conversion to ``int``.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

        """
        raise _unsupported("int()")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __index__(self) -> int:
        """Refuse use as an index.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

        """
        raise _unsupported("use as an integer index")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __complex__(self) -> complex:
        """Refuse conversion to ``complex``.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

        """
        raise _unsupported("complex()")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __round__(self, ndigits: int | None = None) -> float:
        """Refuse rounding (piecewise constant, derivatives discarded).

        References:
            [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

        """
        raise _unsupported("round()")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __trunc__(self) -> int:
        """Refuse truncation to an integer.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

        """
        raise _unsupported("math.trunc()")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __floor__(self) -> int:
        """Refuse ``math.floor``.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

        """
        raise _unsupported("math.floor()")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __ceil__(self) -> int:
        """Refuse ``math.ceil``.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

        """
        raise _unsupported("math.ceil()")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __floordiv__(self, other: object) -> TruncatedSeries:
        """Refuse floor division.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

        """
        raise _unsupported("floor division")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __rfloordiv__(self, other: object) -> TruncatedSeries:
        """Refuse floor division.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

        """
        raise _unsupported("floor division")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __mod__(self, other: object) -> TruncatedSeries:
        """Refuse the modulo operation.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

        """
        raise _unsupported("the modulo operation")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __rmod__(self, other: object) -> TruncatedSeries:
        """Refuse the modulo operation.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

        """
        raise _unsupported("the modulo operation")

    # -- representation and comparisons on the constant term ---------------

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__repr__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __repr__(self) -> str:
        """Return the stored terms and the basis.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        kind = ", exact=True" if self._exact else ""
        return f"TruncatedSeries({self._basis!r}, {self.coefficients()!r}{kind})"

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__bool__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __bool__(self) -> bool:
        """Return whether the constant term is nonzero.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return bool(self.value)

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__hash__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __hash__(self) -> int:
        """Hash the constant term (consistent with ``==``).

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return hash(self.value)

    @staticmethod
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def _constant_of(other: object) -> object:
        """Return the constant term of a series or the number itself.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return other.value if isinstance(other, TruncatedSeries) else other

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__eq__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __eq__(self, other: object) -> bool:
        """Compare constant terms (higher coefficients are ignored).

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        if not (isinstance(other, TruncatedSeries) or _is_scalar(other)):
            return NotImplemented
        return bool(self.value == self._constant_of(other))

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__ne__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __ne__(self, other: object) -> bool:
        """Compare constant terms (higher coefficients are ignored).

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        if not (isinstance(other, TruncatedSeries) or _is_scalar(other)):
            return NotImplemented
        return bool(self.value != self._constant_of(other))

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__lt__",
        review="locator_checked",
        relation="background",
    )
    def __lt__(self, other: float | TruncatedSeries) -> bool:  # type: ignore[has-type, unused-ignore]
        """Compare constant terms.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return bool(self.value < cast(float, self._constant_of(other)))

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__le__",
        review="locator_checked",
        relation="background",
    )
    def __le__(self, other: float | TruncatedSeries) -> bool:  # type: ignore[has-type, unused-ignore]
        """Compare constant terms.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return bool(self.value <= cast(float, self._constant_of(other)))

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__gt__",
        review="locator_checked",
        relation="background",
    )
    def __gt__(self, other: float | TruncatedSeries) -> bool:
        """Compare constant terms.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return bool(self.value > cast(float, self._constant_of(other)))

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__ge__",
        review="locator_checked",
        relation="background",
    )
    def __ge__(self, other: float | TruncatedSeries) -> bool:
        """Compare constant terms.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return bool(self.value >= cast(float, self._constant_of(other)))

    # -- ring operations ---------------------------------------------------

    @_equation("EQ-DA-BASIS-001")
    def _partner(
        self, other: TruncatedSeries
    ) -> tuple[TruncatedSeries, TruncatedSeries, MonomialBasis]:
        """Return both operands restricted to their common truncation.

        Raises:
            TypeError: If one series is exact and the other is not.
            ValueError: If the dimensions differ.

        References:
            [EQ-DA-BASIS-001]. No equation is evaluated.

        """
        if self._exact != other._exact:
            raise TypeError(
                "an exact series and a float series cannot be combined; convert "
                "one with to_exact() or to_float()"
            )
        basis = self._basis.meet(other._basis)
        return self._restricted(basis), other._restricted(basis), basis

    @_source("REF-PYTHON-FRACTIONS", where=None, relation="background")
    def _scalar(self, other: object) -> Coefficient:
        """Convert a real operand to this series' kind of coefficient.

        References:
            [REF-PYTHON-FRACTIONS]. No equation is evaluated.

        """
        return _to_coefficient(other, self._exact, "operand")

    @_equation("EQ-DA-SERIES-001")
    def __pos__(self) -> TruncatedSeries:
        """Return the series unchanged.

        References:
            [EQ-DA-SERIES-001]. No equation is evaluated.

        """
        return self

    @_equation("EQ-DA-SERIES-001")
    def __neg__(self) -> TruncatedSeries:
        """Return the series with every coefficient negated.

        References:
            [EQ-DA-SERIES-001].

        """
        return _make(
            self._basis, self._positions, tuple([-v for v in self._values]), self._exact
        )

    @_equation("EQ-DA-FUNCTION-001")
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __abs__(self) -> TruncatedSeries:
        """Return ``|f|`` away from a zero of the constant term.

        Raises:
            NonDifferentiableError: If the constant term is zero and the
                order is at least 1 (``|x|`` has no Taylor expansion at 0).

        References:
            [EQ-DA-FUNCTION-001], [REF-GRIEWANK-WALTHER-2008].

        """
        if self.value > 0:
            return self
        if self.value < 0:
            return -self
        if self._basis.order == 0 or not self._positions:
            return self
        raise NonDifferentiableError(
            "abs has a kink at 0: no Taylor expansion exists there, so no series "
            "is returned"
        )

    @_equation("EQ-DA-SERIES-001")
    def _add_scalar(self, scalar: Coefficient) -> TruncatedSeries:
        """Return the series with ``scalar`` added to the constant term.

        References:
            [EQ-DA-SERIES-001].

        """
        if scalar == 0:
            return self
        return self._with_constant(cast(Coefficient, self.value) + scalar)

    @_equation("EQ-DA-SERIES-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def __add__(self, other: object) -> TruncatedSeries:
        """Return the coefficientwise sum.

        References:
            [EQ-DA-SERIES-001], [REF-BERZ-1999].

        """
        if isinstance(other, TruncatedSeries):
            left, right, basis = self._partner(other)
            if left._positions == right._positions:
                values = [
                    a + b for a, b in zip(left._values, right._values, strict=True)
                ]
                if all(values):
                    return _make(basis, left._positions, tuple(values), self._exact)
                terms = dict(zip(left._positions, values, strict=True))
                return _from_mapping(basis, terms, self._exact)
            terms = dict(zip(left._positions, left._values, strict=True))
            for k, value in zip(right._positions, right._values, strict=True):
                terms[k] = terms.get(k, 0) + value
            return _from_mapping(basis, terms, self._exact)
        if _is_scalar(other):
            return self._add_scalar(self._scalar(other))
        return cast(TruncatedSeries, _foreign(other))

    @_equation("EQ-DA-SERIES-001")
    def __radd__(self, other: object) -> TruncatedSeries:
        """Return ``other + self`` for a real ``other``.

        References:
            [EQ-DA-SERIES-001].

        """
        if _is_scalar(other):
            return self._add_scalar(self._scalar(other))
        return cast(TruncatedSeries, _foreign(other))

    @_equation("EQ-DA-SERIES-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def __sub__(self, other: object) -> TruncatedSeries:
        """Return the coefficientwise difference.

        References:
            [EQ-DA-SERIES-001], [REF-BERZ-1999].

        """
        if isinstance(other, TruncatedSeries):
            return self + (-other)
        if _is_scalar(other):
            return self._add_scalar(-self._scalar(other))
        return cast(TruncatedSeries, _foreign(other))

    @_equation("EQ-DA-SERIES-001")
    def __rsub__(self, other: object) -> TruncatedSeries:
        """Return ``other - self`` for a real ``other``.

        References:
            [EQ-DA-SERIES-001].

        """
        if _is_scalar(other):
            return (-self)._add_scalar(self._scalar(other))
        return cast(TruncatedSeries, _foreign(other))

    @_equation("EQ-DA-SERIES-001")
    def _scale(self, factor: Coefficient) -> TruncatedSeries:
        """Return the series with every coefficient multiplied by a number.

        References:
            [EQ-DA-SERIES-001].

        """
        terms = {
            k: value * factor
            for k, value in zip(self._positions, self._values, strict=True)
        }
        return _from_mapping(self._basis, terms, self._exact)

    @_equation("EQ-DA-PRODUCT-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 13.2, Table 13.1",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def __mul__(self, other: object) -> TruncatedSeries:
        """Return the truncated product.

        The coefficient of ``dx^gamma`` is the sum of ``a_alpha b_beta`` over
        ``alpha + beta = gamma``; pairs whose sum lies outside the truncation
        are discarded.

        Equation:
            [EQ-DA-PRODUCT-001].

        References:
            [REF-BERZ-1999], [REF-GRIEWANK-WALTHER-2008, Section 13.2, Table 13.1].

        """
        if isinstance(other, TruncatedSeries):
            left, right, basis = self._partner(other)
            if len(left._positions) > len(right._positions):
                left, right = right, left
            return _multiply(basis, left, right, self._exact)
        if _is_scalar(other):
            return self._scale(self._scalar(other))
        return cast(TruncatedSeries, _foreign(other))

    @_equation("EQ-DA-SERIES-001")
    def __rmul__(self, other: object) -> TruncatedSeries:
        """Return ``other * self`` for a real ``other``.

        References:
            [EQ-DA-SERIES-001].

        """
        if _is_scalar(other):
            return self._scale(self._scalar(other))
        return cast(TruncatedSeries, _foreign(other))

    @_equation("EQ-DA-QUOTIENT-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 13.2, Table 13.1",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    @_source(
        "REF-NEIDINGER-2013",
        where="Section 2.1, Eq. (4)",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.aimsciences.org).",
    )
    def __truediv__(self, other: object) -> TruncatedSeries:
        """Return the truncated quotient.

        The quotient ``q`` solves ``q b = a`` coefficient by coefficient in
        increasing degree, which needs only a nonzero constant term of ``b``.

        Raises:
            ZeroDivisionError: If the divisor (or its constant term) is zero.

        Equation:
            [EQ-DA-QUOTIENT-001].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 13.2, Table 13.1],
            [REF-NEIDINGER-2013, Section 2.1, Eq. (4)].

        """
        if isinstance(other, TruncatedSeries):
            left, right, basis = self._partner(other)
            return _divide(basis, left, right, self._exact)
        if _is_scalar(other):
            divisor = self._scalar(other)
            if divisor == 0:
                raise ZeroDivisionError("division of a series by zero")
            terms = {
                k: value / divisor
                for k, value in zip(self._positions, self._values, strict=True)
            }
            return _from_mapping(self._basis, terms, self._exact)
        return cast(TruncatedSeries, _foreign(other))

    @_equation("EQ-DA-QUOTIENT-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 13.2, Table 13.1",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def __rtruediv__(self, other: object) -> TruncatedSeries:
        """Return ``other / self`` for a real ``other``.

        Raises:
            ZeroDivisionError: If the constant term of the series is zero.

        Equation:
            [EQ-DA-QUOTIENT-001].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 13.2, Table 13.1].

        """
        if _is_scalar(other):
            numerator = TruncatedSeries.constant(
                self._basis, self._scalar(other), exact=self._exact
            )
            return _divide(self._basis, numerator, self, self._exact)
        return cast(TruncatedSeries, _foreign(other))

    @_equation("EQ-DA-PRODUCT-001")
    @_equation("EQ-DA-QUOTIENT-001")
    def _integer_power(self, exponent: int) -> TruncatedSeries:
        """Return ``self ** exponent`` for an integer by repeated squaring.

        Raises:
            ZeroDivisionError: For a negative exponent and a zero constant
                term.

        References:
            [EQ-DA-PRODUCT-001], [EQ-DA-QUOTIENT-001].

        """
        if exponent < 0:
            return 1 / self._integer_power(-exponent)
        result = TruncatedSeries.constant(self._basis, 1, exact=self._exact)
        base = self
        remaining = exponent
        while remaining:
            if remaining & 1:
                result = result * base
            remaining >>= 1
            if remaining:
                base = base * base
        return result

    @_equation("EQ-DA-FUNCTION-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 13.2, Table 13.2",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def __pow__(self, other: object) -> TruncatedSeries:
        """Return a power of the series.

        An integer exponent (also an integral float such as ``2.0``) uses
        repeated multiplication and is valid for every constant term. A
        non-integer real exponent uses the binomial series and needs a
        positive constant term. A series exponent uses ``exp(b log a)``.

        Raises:
            ValueError: For a non-integer exponent of a negative constant
                term.
            NonDifferentiableError: For a non-integer exponent of a zero
                constant term at an order above 0.
            TypeError: For a non-integer exponent of an exact series.

        Equation:
            [EQ-DA-FUNCTION-001].

        References:
            [REF-BERZ-1999], [REF-GRIEWANK-WALTHER-2008, Section 13.2, Table 13.2].

        """
        if isinstance(other, TruncatedSeries):
            self._require_float("a series exponent")
            return _exp(other * _log(self))
        if not _is_scalar(other):
            return cast(TruncatedSeries, _foreign(other))
        if isinstance(other, int):
            return self._integer_power(other)
        if isinstance(other, Fraction) and other.denominator == 1:
            return self._integer_power(other.numerator)
        exponent = float(cast(float, other))
        if not math.isfinite(exponent):
            raise ValueError("the exponent must be finite")
        if exponent == math.floor(exponent) and abs(exponent) <= 2.0**53:
            return self._integer_power(int(exponent))
        self._require_float("a non-integer power")
        return _real_power(self, exponent)

    @_equation("EQ-DA-FUNCTION-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def __rpow__(self, other: object) -> TruncatedSeries:
        """Return ``other ** self`` for a real base.

        Raises:
            ValueError: For a negative base, or a zero base with a
                nonpositive constant term of the exponent.

        Equation:
            [EQ-DA-FUNCTION-001].

        References:
            [REF-BERZ-1999].

        """
        if not _is_scalar(other):
            return cast(TruncatedSeries, _foreign(other))
        self._require_float("a series exponent")
        base = float(cast(float, other))
        if base > 0.0:
            return _exp(self * math.log(base))
        if base == 0.0 and self.value > 0:
            return _make(self._basis, (), (), False)
        raise ValueError(
            "a real base raised to a series needs a positive base (or the base 0 "
            "with a positive constant term of the exponent)"
        )

    @_source("REF-PYTHON-FRACTIONS", where=None, relation="background")
    def _require_float(self, what: str) -> None:
        """Refuse an operation that leaves the rational numbers.

        Raises:
            TypeError: For an exact series.

        References:
            [REF-PYTHON-FRACTIONS]. No equation is evaluated.

        """
        if self._exact:
            raise TypeError(
                f"{what} of an exact series does not have rational coefficients; "
                "convert with to_float() first"
            )

    # -- calculus ----------------------------------------------------------

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def _variable(self, variable: int) -> int:
        """Validate a variable index.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
            evaluated.

        """
        if isinstance(variable, bool) or not isinstance(variable, int):
            raise TypeError("variable must be an integer")
        if not 0 <= variable < self._basis.dimension:
            raise ValueError(
                f"variable must lie in [0, {self._basis.dimension}), got {variable}"
            )
        return variable

    @_equation("EQ-DA-DERIVATIVE-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def differentiate(self, variable: int) -> TruncatedSeries:
        """Return the series of the partial derivative ``d f / d x_variable``.

        The coefficient of ``dx^alpha`` in the derivative is
        ``(alpha_i + 1) c_(alpha + e_i)``. The result has the order lowered
        by one (and the box of the variable lowered by one), because the
        coefficients beyond that are not determined by the truncated series.

        Args:
            variable: Index ``i`` of the variable.

        Returns:
            The derivative, a series of order ``p - 1``.

        Raises:
            ValueError: If the series has order 0, or a box that leaves no
                power of the variable.

        Equation:
            [EQ-DA-DERIVATIVE-001].

        References:
            [REF-BERZ-1999].

        """
        i = self._variable(variable)
        basis = self._basis
        if basis.order == 0:
            raise ValueError("a series of order 0 has no derivative information")
        caps = basis.max_degrees
        if caps is not None:
            if caps[i] == 0:
                raise ValueError(
                    f"the truncation holds no power of variable {i}; its "
                    "derivative is unknown"
                )
            caps = tuple(c - 1 if j == i else c for j, c in enumerate(caps))
        target = monomial_basis(basis.dimension, basis.order - 1, caps)
        exponents = basis.exponents
        lookup = target._positions
        positions: list[int] = []
        values: list[Coefficient] = []
        for k, value in zip(self._positions, self._values, strict=True):
            alpha = exponents[k]
            if alpha[i]:
                lowered = (*alpha[:i], alpha[i] - 1, *alpha[i + 1 :])
                positions.append(lookup[lowered])
                values.append(value * alpha[i])
        return _make(target, tuple(positions), tuple(values), self._exact)

    @_equation("EQ-DA-DERIVATIVE-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def integrate(self, variable: int) -> TruncatedSeries:
        """Return the antiderivative in one variable that vanishes at ``dx_i = 0``.

        The coefficient of ``dx^(alpha + e_i)`` is ``c_alpha / (alpha_i + 1)``;
        terms that would leave the truncation are discarded, so the result
        equals the antiderivative up to the order of the series.

        Args:
            variable: Index ``i`` of the variable.

        Returns:
            The antiderivative in the same basis.

        Equation:
            [EQ-DA-DERIVATIVE-001].

        References:
            [REF-BERZ-1999].

        """
        i = self._variable(variable)
        exponents = self._basis.exponents
        lookup = self._basis._positions
        positions: list[int] = []
        values: list[Coefficient] = []
        for k, value in zip(self._positions, self._values, strict=True):
            alpha = exponents[k]
            raised = (*alpha[:i], alpha[i] + 1, *alpha[i + 1 :])
            found = lookup.get(raised)
            if found is not None:
                positions.append(found)
                values.append(value / (alpha[i] + 1))
        return _make(self._basis, tuple(positions), tuple(values), self._exact)

    @_equation("EQ-DA-RADIAL-001")
    def _euler(self) -> TruncatedSeries:
        """Return ``sum_i dx_i d f / d x_i``: each term times its degree.

        References:
            [EQ-DA-RADIAL-001].

        """
        degrees = self._basis.degrees
        terms = {
            k: value * degrees[k]
            for k, value in zip(self._positions, self._values, strict=True)
            if k
        }
        return _from_mapping(self._basis, terms, self._exact)

    @_equation("EQ-DA-RADIAL-001")
    def _radial_integral(self) -> TruncatedSeries:
        """Return the series whose Euler derivative is ``self``.

        Each term of degree ``m >= 1`` is divided by ``m``; a constant term
        has no preimage and is ignored.

        References:
            [EQ-DA-RADIAL-001].

        """
        degrees = self._basis.degrees
        terms = {
            k: value / degrees[k]
            for k, value in zip(self._positions, self._values, strict=True)
            if k
        }
        return _from_mapping(self._basis, terms, self._exact)

    @_equation("EQ-DA-COMPOSE-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def substitute(
        self, arguments: Sequence[TruncatedSeries | float | Fraction]
    ) -> TruncatedSeries:
        """Evaluate the polynomial of this series at series arguments.

        ``dx_i`` is replaced by ``arguments[i]`` and the result is truncated
        in the common basis of the arguments. This is polynomial evaluation:
        it equals the truncated composition of the two underlying functions
        only when every argument has a zero constant term (the map sends the
        new expansion point to this series' expansion point); use
        :meth:`TaylorMap.compose
        <uncertis.numerics.differential_algebra.TaylorMap.compose>` for a
        checked composition.

        Args:
            arguments: One series or real number per variable; at least one
                must be a series (use :meth:`evaluate` for numbers only).

        Returns:
            ``sum_alpha c_alpha prod_i arguments[i]^alpha_i``, truncated.

        Raises:
            ValueError: If the number of arguments is wrong or none is a
                series.
            TypeError: If exact and float series are mixed.

        Equation:
            [EQ-DA-COMPOSE-001].

        References:
            [REF-BERZ-1999].

        """
        if isinstance(arguments, str | bytes) or not isinstance(arguments, Sequence):
            raise TypeError("arguments must be a sequence")
        if len(arguments) != self._basis.dimension:
            raise ValueError(
                f"substitute needs {self._basis.dimension} arguments, got "
                f"{len(arguments)}"
            )
        target: MonomialBasis | None = None
        for item in arguments:
            if isinstance(item, TruncatedSeries):
                if item._exact != self._exact:
                    raise TypeError(
                        "an exact series and a float series cannot be combined; "
                        "convert one with to_exact() or to_float()"
                    )
                target = item._basis if target is None else target.meet(item._basis)
        if target is None:
            raise ValueError(
                "substitute needs at least one series argument; use evaluate for "
                "numbers"
            )
        inner = [
            item._restricted(target)
            if isinstance(item, TruncatedSeries)
            else TruncatedSeries.constant(target, self._scalar(item), exact=self._exact)
            for item in arguments
        ]
        return _substitute(self, inner, target)

    # -- elementary functions (hook of uncertis.numerics.admath) -----------

    @_equation("EQ-DA-FUNCTION-001")
    @_equation("EQ-DA-RADIAL-001")
    def _admath(self, name: str, arguments: tuple[object, ...]) -> float | Dual:
        """Evaluate ``admath.<name>(*arguments)`` in series arithmetic.

        Raises:
            AutodiffUnsupportedError: For a function without a series rule
                (``lgamma``, ``digamma``, ``trigamma``).

        References:
            [EQ-DA-FUNCTION-001], [EQ-DA-RADIAL-001].

        """
        if name == "atan2":
            return cast(float, _atan2(arguments[0], arguments[1]))
        if name == "hypot":
            return cast(float, _hypot(arguments))
        if name == "fsum":
            return cast(float, _fsum(arguments))
        rule = _UNARY_RULES.get(name)
        if rule is None:
            raise _unsupported(f"admath.{name} of a TruncatedSeries")
        if self._exact:
            rational = _exact_function(name, self)
            if rational is not None:
                return cast(float, rational)
        self._require_float(f"admath.{name}")
        return cast(float, rule(self))


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


@_equation("EQ-DA-PRODUCT-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _multiply(
    basis: MonomialBasis, small: TruncatedSeries, large: TruncatedSeries, exact: bool
) -> TruncatedSeries:
    """Return the truncated product of two series of one basis.

    The outer loop runs over the operand with fewer stored terms. For each
    of its monomials the admissible partners are a prefix of the basis order
    (all monomials of degree at most ``order - |alpha|``), so no pair that is
    truncated is ever visited.

    Equation:
        [EQ-DA-PRODUCT-001].

    References:
        [REF-BERZ-1999].

    """
    if not small._positions:
        return small
    positions = large._positions
    values = large._values
    boxed = basis.max_degrees is not None
    work = len(small._positions) * len(positions)
    if 4 * work >= basis.size:
        dense: list[Coefficient | int] = [0] * basis.size
        for i, a in zip(small._positions, small._values, strict=True):
            row = basis.product_row(i)
            cut = bisect_left(positions, len(row))
            if boxed:
                for t in range(cut):
                    k = row[positions[t]]
                    if k >= 0:
                        dense[k] += a * values[t]
            else:
                for t in range(cut):
                    dense[row[positions[t]]] += a * values[t]
        return _from_dense(basis, dense, exact)
    terms: dict[int, Coefficient | int] = {}
    for i, a in zip(small._positions, small._values, strict=True):
        row = basis.product_row(i)
        cut = bisect_left(positions, len(row))
        for t in range(cut):
            k = row[positions[t]]
            if k >= 0:
                terms[k] = terms.get(k, 0) + a * values[t]
    return _from_mapping(basis, terms, exact)


@_equation("EQ-DA-QUOTIENT-001")
@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
@_source(
    "REF-NEIDINGER-2013",
    where="Section 3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.aimsciences.org).",
)
def _divide(
    basis: MonomialBasis,
    numerator: TruncatedSeries,
    denominator: TruncatedSeries,
    exact: bool,
) -> TruncatedSeries:
    """Return the truncated quotient by forward substitution in the degree.

    With ``b_0`` the constant term of the denominator, the quotient obeys
    ``q_gamma = (a_gamma - sum_(beta != 0) q_(gamma - beta) b_beta) / b_0``.
    Monomials are visited in basis order; once ``q_i`` is final its
    contributions ``q_i b_beta`` are subtracted from the monomials
    ``alpha_i + beta`` of higher degree.

    Raises:
        ZeroDivisionError: If the constant term of the denominator is zero.

    Equation:
        [EQ-DA-QUOTIENT-001].

    References:
        [REF-GRIEWANK-WALTHER-2008], [REF-NEIDINGER-2013, Section 3].

    """
    if not denominator._positions or denominator._positions[0] != 0:
        raise ZeroDivisionError(
            "division by a series whose constant term is zero (the quotient is "
            "not a power series)"
        )
    pivot = denominator._values[0]
    positions = denominator._positions
    values = denominator._values
    remainder: list[Coefficient | int] = [0] * basis.size
    for k, value in zip(numerator._positions, numerator._values, strict=True):
        remainder[k] = value
    quotient: list[Coefficient | int] = [0] * basis.size
    count = len(positions)
    for i in range(basis.size):
        entry = remainder[i]
        if entry == 0:
            continue
        q = entry / pivot
        quotient[i] = q
        if count > 1:
            row = basis.product_row(i)
            cut = bisect_left(positions, len(row))
            for t in range(1, cut):
                k = row[positions[t]]
                if k >= 0:
                    remainder[k] -= q * values[t]
    return _from_dense(basis, quotient, exact)


@_equation("EQ-DA-FUNCTION-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _horner(series: TruncatedSeries, taylor: Sequence[float]) -> TruncatedSeries:
    """Return ``sum_k taylor[k] n^k`` for the nilpotent part ``n`` of a series.

    ``n`` has no constant term, so ``n^k`` vanishes above the order and the
    finite sum is the exact truncated series of a function whose univariate
    Taylor coefficients at the constant term are ``taylor``.

    Equation:
        [EQ-DA-FUNCTION-001].

    References:
        [REF-BERZ-1999].

    """
    basis = series._basis
    nilpotent = series._nilpotent()
    result = TruncatedSeries.constant(basis, taylor[-1])
    for coefficient in reversed(taylor[:-1]):
        result = result * nilpotent + coefficient
    return result


@_equation("EQ-DA-FUNCTION-001")
def _exact_function(name: str, x: TruncatedSeries) -> TruncatedSeries | None:
    """Return a function of an exact series if its coefficients are rational.

    That is the case for ``exp``, ``sin`` and similar functions at zero, for ``log`` at
    one and for ``sqrt`` at squares of rational numbers. Elsewhere the result is
    ``None``.

    References:
        [EQ-DA-FUNCTION-001]. No other equation is evaluated.

    """
    has_start = bool(x._positions) and x._positions[0] == 0
    start = Fraction(x._values[0]) if has_start else Fraction(0)
    degrees = range(x._basis.order + 1)
    if name == "sqrt":
        root = _rational_root(start)
        if root is None:
            return None
        taylor = [root]
        for k in degrees[1:]:
            taylor.append(taylor[-1] * Fraction(3 - 2 * k, 2 * k) / start)
    elif name in ("log", "log1p"):
        if start != (1 if name == "log" else 0):
            return None
        taylor = [Fraction(0)] + [Fraction((-1) ** (k + 1), k) for k in degrees[1:]]
    elif start:
        return None
    elif name in ("tan", "tanh"):
        parts = ("sin", "cos") if name == "tan" else ("sinh", "cosh")
        upper, lower = (_exact_function(part, x) for part in parts)
        assert upper is not None and lower is not None
        return upper / lower
    elif name in _RATIONAL_AT_ZERO:
        taylor = [_RATIONAL_AT_ZERO[name](k) for k in degrees]
    else:
        return None
    nilpotent = x._nilpotent()
    result = TruncatedSeries.constant(x._basis, taylor[-1], exact=True)
    for coefficient in reversed(taylor[:-1]):
        result = result * nilpotent + coefficient
    return result


@_equation("EQ-DA-FUNCTION-001")
def _rational_root(value: Fraction) -> Fraction | None:
    """Return the square root of a positive rational number if it is rational.

    References:
        [EQ-DA-FUNCTION-001]. No other equation is evaluated.

    """
    if value <= 0:
        return None
    upper, lower = math.isqrt(value.numerator), math.isqrt(value.denominator)
    if upper**2 != value.numerator or lower**2 != value.denominator:
        return None
    return Fraction(upper, lower)


@_equation("EQ-DA-FUNCTION-001")
def _alternating(k: int, first: int) -> Fraction:
    """Return ``(-1)^j / k!`` for ``k = 2 j + first`` and zero for other ``k``.

    References:
        [EQ-DA-FUNCTION-001]. No other equation is evaluated.

    """
    if (k - first) % 2:
        return Fraction(0)
    return Fraction((-1) ** ((k - first) // 2), math.factorial(k))


#: Taylor coefficients at zero of the functions for which they are rational.
_RATIONAL_AT_ZERO: dict[str, Callable[[int], Fraction]] = {
    "exp": lambda k: Fraction(1, math.factorial(k)),
    "expm1": lambda k: Fraction(1 if k else 0, math.factorial(k)),
    "sin": lambda k: _alternating(k, 1),
    "cos": lambda k: _alternating(k, 0),
    "sinh": lambda k: abs(_alternating(k, 1)),
    "cosh": lambda k: abs(_alternating(k, 0)),
    "atan": lambda k: Fraction((-1) ** (k // 2), k) if k % 2 else Fraction(0),
    "asin": lambda k: (
        Fraction(math.comb(k - 1, k // 2), 2 ** (k - 1) * k) if k % 2 else Fraction(0)
    ),
}


@_equation("EQ-DA-FUNCTION-001")
def _scaled_nilpotent(series: TruncatedSeries) -> TruncatedSeries:
    """Return ``(f - f_0) / f_0``, the relative nilpotent part.

    References:
        [EQ-DA-FUNCTION-001]. No new equation is introduced.

    """
    return series._nilpotent() / series.value


@_equation("EQ-DA-FUNCTION-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _exp(x: TruncatedSeries) -> TruncatedSeries:
    """Return ``exp`` of a series: ``e^(f_0) sum_k n^k / k!``.

    References:
        [EQ-DA-FUNCTION-001], [REF-BERZ-1999].

    """
    order = x._basis.order
    taylor = [math.exp(x.value)]
    for k in range(1, order + 1):
        taylor.append(taylor[-1] / k)
    return _horner(x, taylor)


@_equation("EQ-DA-FUNCTION-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.expm1",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _expm1(x: TruncatedSeries) -> TruncatedSeries:
    """Return ``exp(f) - 1`` with an accurately rounded constant term.

    References:
        [EQ-DA-FUNCTION-001], [REF-PYTHON-MATH].

    """
    return _exp(x)._with_constant(math.expm1(x.value))


@_equation("EQ-DA-FUNCTION-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _log_series(x: TruncatedSeries, shifted: float, constant: float) -> TruncatedSeries:
    """Return ``constant + sum_k (-1)^(k+1) m^k / k`` with ``m = n / shifted``.

    References:
        [EQ-DA-FUNCTION-001], [REF-BERZ-1999].

    """
    order = x._basis.order
    relative = x._nilpotent() / shifted
    taylor = [constant] + [(1.0 if k % 2 else -1.0) / k for k in range(1, order + 1)]
    return _horner_plain(relative, taylor)


@_equation("EQ-DA-FUNCTION-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _horner_plain(
    nilpotent: TruncatedSeries, taylor: Sequence[float]
) -> TruncatedSeries:
    """Return ``sum_k taylor[k] n^k`` for a series ``n`` without constant term.

    Equation:
        [EQ-DA-FUNCTION-001].

    References:
        [REF-BERZ-1999].

    """
    result = TruncatedSeries.constant(nilpotent._basis, taylor[-1])
    for coefficient in reversed(taylor[:-1]):
        result = result * nilpotent + coefficient
    return result


@_equation("EQ-DA-FUNCTION-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _log(x: TruncatedSeries) -> TruncatedSeries:
    """Return the natural logarithm of a series (positive constant term).

    Raises:
        ValueError: If the constant term is not positive.

    References:
        [EQ-DA-FUNCTION-001], [REF-BERZ-1999].

    """
    value = cast(float, x.value)
    return _log_series(x, value, math.log(value))


@_equation("EQ-DA-FUNCTION-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.log1p",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _log1p(x: TruncatedSeries) -> TruncatedSeries:
    """Return ``log(1 + f)`` with an accurately rounded constant term.

    Raises:
        ValueError: If ``1 + f_0`` is not positive.

    References:
        [EQ-DA-FUNCTION-001], [REF-PYTHON-MATH].

    """
    value = cast(float, x.value)
    return _log_series(x, 1.0 + value, math.log1p(value))


@_equation("EQ-DA-FUNCTION-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.log2",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _log2(x: TruncatedSeries) -> TruncatedSeries:
    """Return the base-2 logarithm of a series.

    References:
        [EQ-DA-FUNCTION-001], [REF-PYTHON-MATH].

    """
    return (_log(x) / _LOG_TWO)._with_constant(math.log2(x.value))


@_equation("EQ-DA-FUNCTION-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.log10",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _log10(x: TruncatedSeries) -> TruncatedSeries:
    """Return the base-10 logarithm of a series.

    References:
        [EQ-DA-FUNCTION-001], [REF-PYTHON-MATH].

    """
    return (_log(x) / _LOG_TEN)._with_constant(math.log10(x.value))


@_equation("EQ-DA-FUNCTION-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _binomial_series(
    x: TruncatedSeries, exponent: float, constant: float
) -> TruncatedSeries:
    """Return ``constant * sum_k C(exponent, k) m^k`` with ``m = n / f_0``.

    References:
        [EQ-DA-FUNCTION-001], [REF-BERZ-1999].

    """
    order = x._basis.order
    taylor = [1.0]
    for k in range(1, order + 1):
        taylor.append(taylor[-1] * (exponent - k + 1) / k)
    return _horner_plain(_scaled_nilpotent(x), taylor) * constant


@_equation("EQ-DA-FUNCTION-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _real_power(x: TruncatedSeries, exponent: float) -> TruncatedSeries:
    """Return a non-integer real power of a series.

    Raises:
        ValueError: If the constant term is negative.
        NonDifferentiableError: If it is zero and the order is above 0.

    References:
        [EQ-DA-FUNCTION-001], [REF-BERZ-1999].

    """
    constant = math.pow(x.value, exponent)
    if x.value == 0.0:
        if x._basis.order == 0:
            return TruncatedSeries.constant(x._basis, constant)
        raise NonDifferentiableError(
            f"a power with the non-integer exponent {exponent!r} has no Taylor "
            "expansion at 0"
        )
    return _binomial_series(x, exponent, constant)


@_equation("EQ-DA-FUNCTION-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _sqrt(x: TruncatedSeries) -> TruncatedSeries:
    """Return the square root of a series (positive constant term).

    Raises:
        ValueError: If the constant term is negative.
        NonDifferentiableError: If it is zero and the order is above 0.

    References:
        [EQ-DA-FUNCTION-001], [REF-BERZ-1999].

    """
    constant = math.sqrt(x.value)
    if x.value == 0.0:
        if x._basis.order == 0:
            return TruncatedSeries.constant(x._basis, 0.0)
        raise NonDifferentiableError("sqrt has no Taylor expansion at 0")
    return _binomial_series(x, 0.5, constant)


@_equation("EQ-DA-FUNCTION-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _cycle(x: TruncatedSeries, pattern: Sequence[float]) -> TruncatedSeries:
    """Return the series with univariate derivatives ``pattern`` repeated.

    ``pattern[k mod len(pattern)]`` is the ``k``-th derivative at the
    constant term (four entries for the circular functions, two for the
    hyperbolic ones).

    References:
        [EQ-DA-FUNCTION-001], [REF-BERZ-1999].

    """
    order = x._basis.order
    taylor: list[float] = []
    factorial = 1.0
    for k in range(order + 1):
        if k:
            factorial *= k
        taylor.append(pattern[k % len(pattern)] / factorial)
    return _horner(x, taylor)


@_equation("EQ-DA-FUNCTION-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _sin(x: TruncatedSeries) -> TruncatedSeries:
    """Return the sine of a series.

    References:
        [EQ-DA-FUNCTION-001], [REF-BERZ-1999].

    """
    s, c = math.sin(x.value), math.cos(x.value)
    return _cycle(x, (s, c, -s, -c))


@_equation("EQ-DA-FUNCTION-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _cos(x: TruncatedSeries) -> TruncatedSeries:
    """Return the cosine of a series.

    References:
        [EQ-DA-FUNCTION-001], [REF-BERZ-1999].

    """
    s, c = math.sin(x.value), math.cos(x.value)
    return _cycle(x, (c, -s, -c, s))


@_equation("EQ-DA-FUNCTION-001")
@_equation("EQ-DA-QUOTIENT-001")
def _tan(x: TruncatedSeries) -> TruncatedSeries:
    """Return the tangent of a series as ``sin / cos``.

    References:
        [EQ-DA-FUNCTION-001], [EQ-DA-QUOTIENT-001].

    """
    return (_sin(x) / _cos(x))._with_constant(math.tan(x.value))


@_equation("EQ-DA-FUNCTION-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _sinh(x: TruncatedSeries) -> TruncatedSeries:
    """Return the hyperbolic sine of a series.

    References:
        [EQ-DA-FUNCTION-001], [REF-BERZ-1999].

    """
    s, c = math.sinh(x.value), math.cosh(x.value)
    return _cycle(x, (s, c))


@_equation("EQ-DA-FUNCTION-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _cosh(x: TruncatedSeries) -> TruncatedSeries:
    """Return the hyperbolic cosine of a series.

    References:
        [EQ-DA-FUNCTION-001], [REF-BERZ-1999].

    """
    s, c = math.sinh(x.value), math.cosh(x.value)
    return _cycle(x, (c, s))


@_equation("EQ-DA-FUNCTION-001")
@_equation("EQ-DA-QUOTIENT-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.tanh",
    review="locator_checked",
    relation="background",
)
def _tanh(x: TruncatedSeries) -> TruncatedSeries:
    """Return the hyperbolic tangent of a series without overflow.

    For a nonpositive constant term ``tanh f = e / (e + 2)`` with
    ``e = expm1(2 f)``, which neither overflows nor cancels; a positive
    constant term uses ``tanh f = -tanh(-f)``.

    References:
        [EQ-DA-FUNCTION-001], [EQ-DA-QUOTIENT-001], [REF-PYTHON-MATH].

    """
    if x.value > 0.0:
        return -_tanh(-x)
    e = _expm1(x * 2.0)
    return (e / (e + 2.0))._with_constant(math.tanh(x.value))


@_equation("EQ-DA-RADIAL-001")
@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
@_source(
    "REF-NEIDINGER-2013",
    where="Section 2.2, Theorem 2.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.aimsciences.org).",
)
def _radial(
    x: TruncatedSeries, constant: float, slope: TruncatedSeries
) -> TruncatedSeries:
    """Return ``g(f)`` from its value and the series of ``g'(f)``.

    The Euler operator ``E = sum_i dx_i d/dx_i`` multiplies a term of degree
    ``m`` by ``m`` and obeys the chain rule ``E g(f) = g'(f) E f``, so the
    terms of degree ``m >= 1`` of ``g(f)`` are those of ``g'(f) E f``
    divided by ``m``.

    Equation:
        [EQ-DA-RADIAL-001].

    References:
        [REF-NEIDINGER-2013, Section 2.2, Theorem 2.1], [REF-GRIEWANK-WALTHER-2008].

    """
    return (slope * x._euler())._radial_integral()._with_constant(constant)


@_equation("EQ-DA-RADIAL-001")
@_source(
    "REF-NEIDINGER-2013",
    where="Section 2.3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.aimsciences.org).",
)
def _atan(x: TruncatedSeries) -> TruncatedSeries:
    """Return the arctangent of a series; ``g' = 1 / (1 + f^2)``.

    References:
        [EQ-DA-RADIAL-001], [REF-NEIDINGER-2013, Section 2.3].

    """
    return _radial(x, math.atan(x.value), 1.0 / (x * x + 1.0))


@_equation("EQ-DA-RADIAL-001")
def _asin_slope(x: TruncatedSeries, name: str) -> TruncatedSeries:
    """Return ``1 / sqrt((1 - f)(1 + f))`` for ``asin`` and ``acos``.

    Raises:
        NonDifferentiableError: At a constant term of ``+-1`` for an order
            above 0.

    References:
        [EQ-DA-RADIAL-001]. No new equation is introduced.

    """
    if abs(x.value) == 1.0 and x._basis.order > 0:
        raise NonDifferentiableError(f"{name} has no Taylor expansion at +-1")
    if x._basis.order == 0:
        return TruncatedSeries.constant(x._basis, 0.0)
    return 1.0 / _sqrt((1.0 - x) * (1.0 + x))


@_equation("EQ-DA-RADIAL-001")
@_source(
    "REF-NEIDINGER-2013",
    where="Section 2.3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.aimsciences.org).",
)
def _asin(x: TruncatedSeries) -> TruncatedSeries:
    """Return the arcsine of a series; ``g' = 1 / sqrt(1 - f^2)``.

    Raises:
        ValueError: If the constant term lies outside ``[-1, 1]``.
        NonDifferentiableError: At ``+-1`` for an order above 0.

    References:
        [EQ-DA-RADIAL-001], [REF-NEIDINGER-2013, Section 2.3].

    """
    constant = math.asin(x.value)
    return _radial(x, constant, _asin_slope(x, "asin"))


@_equation("EQ-DA-RADIAL-001")
@_source(
    "REF-NEIDINGER-2013",
    where='Section "TAYLOR RECURRENCE RELATIONS"',
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.aimsciences.org).",
)
def _acos(x: TruncatedSeries) -> TruncatedSeries:
    """Return the arccosine of a series; ``g' = -1 / sqrt(1 - f^2)``.

    Raises:
        ValueError: If the constant term lies outside ``[-1, 1]``.
        NonDifferentiableError: At ``+-1`` for an order above 0.

    References:
        [EQ-DA-RADIAL-001], [REF-NEIDINGER-2013, Section "TAYLOR RECURRENCE RELATIONS"].

    """
    constant = math.acos(x.value)
    return _radial(x, constant, -_asin_slope(x, "acos"))


@_equation("EQ-DA-RADIAL-001")
@_source("REF-NIST-DLMF", where="Section 7.10", relation="background")
def _erf(x: TruncatedSeries) -> TruncatedSeries:
    """Return the error function of a series; ``g' = 2 exp(-f^2) / sqrt(pi)``.

    References:
        [EQ-DA-RADIAL-001], [REF-NIST-DLMF, Section 7.10].

    """
    return _radial(x, math.erf(x.value), _exp(-(x * x)) * _TWO_OVER_SQRT_PI)


@_equation("EQ-DA-RADIAL-001")
@_source("REF-NIST-DLMF", where="Section 7.10", relation="background")
def _erfc(x: TruncatedSeries) -> TruncatedSeries:
    """Return the complementary error function of a series.

    References:
        [EQ-DA-RADIAL-001], [REF-NIST-DLMF, Section 7.10].

    """
    return _radial(x, math.erfc(x.value), _exp(-(x * x)) * -_TWO_OVER_SQRT_PI)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _owner(arguments: Iterable[object]) -> TruncatedSeries:
    """Return the first series among the arguments.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    for argument in arguments:
        if isinstance(argument, TruncatedSeries):
            return argument
    raise TypeError("no TruncatedSeries among the arguments")


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _lift(value: object, like: TruncatedSeries) -> TruncatedSeries:
    """Return a series for a series or a real number, refusing anything else.

    Raises:
        AutodiffUnsupportedError: For a dual or a reverse-mode variable.
        TypeError: For any other type.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    if isinstance(value, TruncatedSeries):
        return value
    if _is_scalar(value):
        return TruncatedSeries.constant(
            like._basis, cast(float, value), exact=like._exact
        )
    _foreign(value)
    raise TypeError(f"unsupported operand of type {type(value).__name__}")


@_equation("EQ-DA-RADIAL-001")
@_source("REF-NEIDINGER-2013", where=None, relation="background")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.atan2",
    review="locator_checked",
    relation="background",
)
def _atan2(y: object, x: object) -> TruncatedSeries:
    """Return ``atan2(y, x)`` of series or numbers.

    ``E atan2(y, x) = (x E y - y E x) / (x^2 + y^2)``.

    Raises:
        ZeroDivisionError: At the origin.

    Equation:
        [EQ-DA-RADIAL-001].

    References:
        [REF-NEIDINGER-2013], [REF-PYTHON-MATH].

    """
    owner = _owner((y, x))
    owner._require_float("admath.atan2")
    ys, xs = _lift(y, owner), _lift(x, owner)
    constant = math.atan2(ys.value, xs.value)
    numerator = xs * ys._euler() - ys * xs._euler()
    return (numerator / (xs * xs + ys * ys))._radial_integral()._with_constant(constant)


@_equation("EQ-DA-FUNCTION-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.hypot",
    review="locator_checked",
    relation="background",
)
def _hypot(coordinates: Sequence[object]) -> TruncatedSeries:
    """Return the Euclidean norm of series or numbers.

    The coordinates are divided by the norm of their constant terms before
    squaring, so the squares neither overflow nor underflow.

    Raises:
        NonDifferentiableError: At the origin for an order above 0.

    References:
        [EQ-DA-FUNCTION-001], [REF-PYTHON-MATH].

    """
    owner = _owner(coordinates)
    owner._require_float("admath.hypot")
    parts = [_lift(c, owner) for c in coordinates]
    scale = math.hypot(*(p.value for p in parts))
    basis = parts[0]._basis
    for part in parts[1:]:
        basis = basis.meet(part._basis)
    if scale == 0.0:
        if basis.order == 0:
            return TruncatedSeries.constant(basis, 0.0)
        raise NonDifferentiableError(
            "hypot has a kink at the origin: no Taylor expansion exists there"
        )
    total = TruncatedSeries.constant(basis, 0.0)
    for part in parts:
        scaled = part / scale
        total = total + scaled * scaled
    return (_sqrt(total) * scale)._with_constant(scale)


@_equation("EQ-DA-SERIES-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.fsum",
    review="locator_checked",
    relation="background",
)
def _fsum(items: Sequence[object]) -> TruncatedSeries:
    """Return the sum of series and numbers with correctly rounded floats.

    Each coefficient of the result is ``math.fsum`` of the corresponding
    coefficients of the operands (an exact sum for exact series).

    References:
        [EQ-DA-SERIES-001], [REF-PYTHON-MATH].

    """
    owner = _owner(items)
    parts = [_lift(item, owner) for item in items]
    basis = parts[0]._basis
    for part in parts[1:]:
        if part._exact != owner._exact:
            raise TypeError(
                "an exact series and a float series cannot be combined; convert "
                "one with to_exact() or to_float()"
            )
        basis = basis.meet(part._basis)
    columns: dict[int, list[Coefficient]] = {}
    for part in parts:
        restricted = part._restricted(basis)
        for k, value in zip(restricted._positions, restricted._values, strict=True):
            columns.setdefault(k, []).append(value)
    terms: dict[int, Coefficient] = {
        k: owner._sum(values) for k, values in columns.items()
    }
    return _from_mapping(basis, terms, owner._exact)


@_equation("EQ-DA-COMPOSE-001")
@_source("REF-BERZ-1999", where=None, relation="background")
def _substitute(
    outer: TruncatedSeries, inner: Sequence[TruncatedSeries], basis: MonomialBasis
) -> TruncatedSeries:
    """Return ``sum_alpha c_alpha prod_i inner[i]^alpha_i`` truncated.

    The products of the arguments are built monomial by monomial, each from
    the product for a multi-index with one unit less in its last nonzero
    position, and shared between the terms.

    Equation:
        [EQ-DA-COMPOSE-001].

    References:
        [REF-BERZ-1999].

    """
    exact = outer._exact
    exponents = outer._basis.exponents
    dimension = outer._basis.dimension
    cache: dict[MultiIndex, TruncatedSeries] = {
        (0,) * dimension: TruncatedSeries.constant(basis, 1, exact=exact)
    }

    def monomial(alpha: MultiIndex) -> TruncatedSeries:
        """Return the product of the arguments with exponents ``alpha``.

        References:
            [EQ-DA-COMPOSE-001]. No new equation is introduced.

        """
        pending: list[MultiIndex] = []
        current = alpha
        while current not in cache:
            pending.append(current)
            last = max(i for i, a in enumerate(current) if a)
            current = (*current[:last], current[last] - 1, *current[last + 1 :])
        for target in reversed(pending):
            last = max(i for i, a in enumerate(target) if a)
            parent = (*target[:last], target[last] - 1, *target[last + 1 :])
            cache[target] = cache[parent] * inner[last]
        return cache[alpha]

    total = _make(basis, (), (), exact)
    for k, value in zip(outer._positions, outer._values, strict=True):
        total = total + monomial(exponents[k]) * value
    return total


_UNARY_RULES: dict[str, Callable[[TruncatedSeries], TruncatedSeries]] = {
    "exp": _exp,
    "expm1": _expm1,
    "log": _log,
    "log1p": _log1p,
    "log2": _log2,
    "log10": _log10,
    "sqrt": _sqrt,
    "sin": _sin,
    "cos": _cos,
    "tan": _tan,
    "asin": _asin,
    "acos": _acos,
    "atan": _atan,
    "sinh": _sinh,
    "cosh": _cosh,
    "tanh": _tanh,
    "erf": _erf,
    "erfc": _erfc,
}


@_equation("EQ-DA-SERIES-001")
@_source("REF-BERZ-1999", where=None, relation="background")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 13.2, Eq. (13.4)",
    review="locator_checked",
    relation="background",
    note=(
        "The available chapter preview did not expose the initialization and "
        "truncation convention for independent expansion variables. Locator read in "
        "the archived copy saved by hand."
    ),
)
def series_variables(
    center: Sequence[float | Fraction],
    order: int,
    *,
    max_degrees: Sequence[int] | None = None,
    exact: bool = False,
    max_coefficients: int = DEFAULT_MAX_COEFFICIENTS,
) -> tuple[TruncatedSeries, ...]:
    """Return the series ``x0_i + dx_i`` of an expansion point.

    Evaluating a program on these variables returns the truncated Taylor
    expansion of the program around ``center``.

    Args:
        center: The expansion point ``x0``, one finite number per variable.
        order: Truncation order ``p >= 0``.
        max_degrees: Optional largest exponent of each variable.
        exact: Use exact rational coefficients (a float entry of ``center``
            is taken as the rational number it stores).
        max_coefficients: Largest admissible number of coefficients per
            series.

    Returns:
        One series per coordinate, sharing one basis.

    Raises:
        TypeError: If ``center`` is not a sequence of real numbers.
        ValueError: If ``center`` is empty or holds a nonfinite number.
        SeriesSizeError: If the basis would exceed ``max_coefficients``.

    Equation:
        [EQ-DA-SERIES-001].

    References:
        [REF-BERZ-1999], [REF-GRIEWANK-WALTHER-2008, Section 13.2, Eq. (13.4)].

    """
    if isinstance(center, str | bytes) or not isinstance(center, Sequence):
        raise TypeError("center must be a sequence of real numbers")
    point = [
        _to_coefficient(v, bool(exact), f"center[{i}]") for i, v in enumerate(center)
    ]
    if not point:
        raise ValueError("center must be non-empty")
    basis = monomial_basis(
        len(point), order, max_degrees, max_coefficients=max_coefficients
    )
    return tuple(
        TruncatedSeries.variable(basis, i, value, exact=bool(exact))
        for i, value in enumerate(point)
    )
