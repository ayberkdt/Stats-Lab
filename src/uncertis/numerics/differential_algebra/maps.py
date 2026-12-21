"""Truncated Taylor maps: a vector function near a point, as polynomials.

A :class:`TaylorMap` holds the truncated series of the components of a map
``F: R^d -> R^m`` around a centre ``x0``, so that
``F(x0 + dx) = P(dx) + R`` with one polynomial per component
([EQ-DA-MAP-001]). :func:`taylor_expand` builds it by running a program once
on the series ``x0_i + dx_i``: the program may use the arithmetic operators,
comparisons, ``abs`` and :class:`~uncertis.numerics.admath`, exactly as for
the dual numbers of forward mode, and every mixed partial derivative up to
the order is obtained from that single run.

Composition is the operation that makes a map more than a table of
derivatives. If ``G`` is expanded around ``y0 = F(x0)``, the series of
``G(F(x))`` around ``x0`` is the polynomial of ``G`` evaluated at the
polynomial of ``F`` without its constant term, truncated
([EQ-DA-COMPOSE-001]). The condition ``y0 = F(x0)`` is part of the
statement: substituting a map whose image point is not the centre of the
outer map gives the composition of two polynomials, which is not the Taylor
polynomial of the composed functions. :meth:`TaylorMap.compose` checks it.

Main entry points:
    ``taylor_expand``: the Taylor map of a program at a point.
    ``TaylorMap``: ``evaluate``, ``evaluate_displacement``, ``jacobian``,
        ``derivative_tensor``, ``compose``, ``truncate`` and the components.

Assumptions:
    The program is smooth at the centre along the branch it takes and is
    written with operations that accept series. The map states nothing
    about the size of the remainder ``R``; the distance at which the
    polynomial is accurate depends on the function and is not estimated.

Common pitfalls:
    - ``jacobian()`` and ``derivative_tensor(k)`` return raw partial
      derivatives; the coefficients of the components are Taylor
      coefficients (divided by ``alpha!``).
    - ``evaluate(x)`` takes a point; ``evaluate_displacement(dx)`` takes the
      offset from the centre.
    - ``compose`` refuses maps whose centres do not meet. Re-expand the
      outer map at the image point of the inner one instead of shifting a
      truncated polynomial.
    - A map of order ``p`` composed with a map of order ``q`` is known to
      order ``min(p, q)`` only.

Experimental (unreleased; ADR-0560).

References:
    [EQ-DA-MAP-001], [EQ-DA-COMPOSE-001], [EQ-DA-DERIVATIVE-001],
    [REF-BERZ-1999], [REF-GRIEWANK-WALTHER-2008].

"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.differential_algebra.monomials import (
    DEFAULT_MAX_COEFFICIENTS,
    MonomialBasis,
)
from uncertis.numerics.differential_algebra.series import (
    Coefficient,
    TruncatedSeries,
    _is_scalar,
    _substitute,
    _to_coefficient,
    series_variables,
)

__all__ = [
    "TaylorMap",
    "taylor_expand",
]


class TaylorMap:
    """The truncated Taylor expansion of a vector function around a centre.

    Args:
        center: The expansion point ``x0`` in the domain.
        components: One series per output, all in one basis whose dimension
            is ``len(center)`` and all of one kind (float or exact).

    Raises:
        TypeError: If a component is not a series or the kinds differ.
        ValueError: If there is no component, the bases differ or the
            dimension does not match the centre.

    Equation:
        [EQ-DA-MAP-001].

    References:
        [REF-BERZ-1999].

    """

    __slots__ = ("_center", "_components")

    @_equation("EQ-DA-MAP-001")
    def __init__(
        self,
        center: Sequence[float | Fraction],
        components: Sequence[TruncatedSeries],
    ) -> None:
        """Validate and store the centre and the component series.

        References:
            [EQ-DA-MAP-001].

        """
        if isinstance(components, str | bytes) or not isinstance(components, Sequence):
            raise TypeError("components must be a sequence of TruncatedSeries")
        parts = tuple(components)
        if not parts:
            raise ValueError("a Taylor map needs at least one component")
        for index, part in enumerate(parts):
            if not isinstance(part, TruncatedSeries):
                raise TypeError(
                    f"components[{index}] must be a TruncatedSeries, got "
                    f"{type(part).__name__}"
                )
        first = parts[0]
        for index, part in enumerate(parts[1:], start=1):
            if part.basis != first.basis:
                raise ValueError(
                    f"components[{index}] has the basis {part.basis!r}, "
                    f"components[0] has {first.basis!r}; truncate them to one basis"
                )
            if part.exact != first.exact:
                raise TypeError("exact and float components cannot be mixed")
        if isinstance(center, str | bytes) or not isinstance(center, Sequence):
            raise TypeError("center must be a sequence of real numbers")
        point = tuple(
            _to_coefficient(v, first.exact, f"center[{i}]")
            for i, v in enumerate(center)
        )
        if len(point) != first.dimension:
            raise ValueError(
                f"center has {len(point)} entries but the series have "
                f"{first.dimension} variables"
            )
        self._center = point
        self._components = parts

    # -- description -------------------------------------------------------

    @property
    @_equation("EQ-DA-MAP-001")
    def center(self) -> tuple[Coefficient, ...]:
        """Return the expansion point ``x0``.

        References:
            [EQ-DA-MAP-001]. No equation is evaluated.

        """
        return self._center

    @property
    @_equation("EQ-DA-MAP-001")
    def components(self) -> tuple[TruncatedSeries, ...]:
        """Return the series of the outputs.

        References:
            [EQ-DA-MAP-001]. No equation is evaluated.

        """
        return self._components

    @property
    @_equation("EQ-DA-BASIS-001")
    def basis(self) -> MonomialBasis:
        """Return the common basis of the components.

        References:
            [EQ-DA-BASIS-001]. No equation is evaluated.

        """
        return self._components[0].basis

    @property
    @_equation("EQ-DA-BASIS-001")
    def order(self) -> int:
        """Return the truncation order.

        References:
            [EQ-DA-BASIS-001]. No equation is evaluated.

        """
        return self._components[0].order

    @property
    @_equation("EQ-DA-MAP-001")
    def input_dimension(self) -> int:
        """Return the number of variables ``d``.

        References:
            [EQ-DA-MAP-001]. No equation is evaluated.

        """
        return self._components[0].dimension

    @property
    @_equation("EQ-DA-MAP-001")
    def output_dimension(self) -> int:
        """Return the number of components ``m``.

        References:
            [EQ-DA-MAP-001]. No equation is evaluated.

        """
        return len(self._components)

    @property
    @_source("REF-PYTHON-FRACTIONS", where=None, relation="background")
    def exact(self) -> bool:
        """Return whether the coefficients are exact rational numbers.

        References:
            [REF-PYTHON-FRACTIONS]. No equation is evaluated.

        """
        return self._components[0].exact

    @property
    @_equation("EQ-DA-MAP-001")
    def image(self) -> tuple[Coefficient, ...]:
        """Return ``F(x0)``, the constant terms of the components.

        References:
            [EQ-DA-MAP-001].

        """
        return tuple(cast(Coefficient, part.value) for part in self._components)

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__len__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __len__(self) -> int:
        """Return the number of components.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return len(self._components)

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__getitem__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __getitem__(self, index: int) -> TruncatedSeries:
        """Return one component series.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return self._components[index]

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__repr__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __repr__(self) -> str:
        """Return the centre, the dimensions and the order.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return (
            f"TaylorMap(center={self._center!r}, outputs={len(self._components)}, "
            f"order={self.order})"
        )

    # -- evaluation --------------------------------------------------------

    @_equation("EQ-DA-MAP-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def evaluate_displacement(
        self, displacement: Sequence[float | Fraction]
    ) -> tuple[Coefficient, ...]:
        """Evaluate the polynomials at an offset from the centre.

        Args:
            displacement: ``dx``, one entry per variable.

        Returns:
            ``P(dx)``, one value per component. Nothing is said about the
            distance from ``F(x0 + dx)``.

        Raises:
            ValueError: If the length is wrong or an entry is not finite.

        Equation:
            [EQ-DA-MAP-001].

        References:
            [REF-BERZ-1999].

        """
        return tuple(part.evaluate(displacement) for part in self._components)

    @_equation("EQ-DA-MAP-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def evaluate(self, point: Sequence[float | Fraction]) -> tuple[Coefficient, ...]:
        """Evaluate the polynomials at a point of the domain.

        Args:
            point: ``x``; the offset used is ``x - x0``.

        Returns:
            ``P(x - x0)``, one value per component.

        Raises:
            ValueError: If the length is wrong or an entry is not finite.

        Equation:
            [EQ-DA-MAP-001].

        References:
            [REF-BERZ-1999].

        """
        if isinstance(point, str | bytes) or not isinstance(point, Sequence):
            raise TypeError("point must be a sequence of real numbers")
        if len(point) != len(self._center):
            raise ValueError(
                f"point must have {len(self._center)} entries, got {len(point)}"
            )
        offset = [
            _to_coefficient(v, self.exact, f"point[{i}]") - c
            for i, (v, c) in enumerate(zip(point, self._center, strict=True))
        ]
        return self.evaluate_displacement(offset)

    # -- derivatives -------------------------------------------------------

    @_equation("EQ-DA-DERIVATIVE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 13.2",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def jacobian(self) -> tuple[tuple[Coefficient, ...], ...]:
        """Return the Jacobian ``d F_i / d x_j`` at the centre.

        Raises:
            ValueError: If the truncation holds no first-order term of a
                variable.

        Equation:
            [EQ-DA-DERIVATIVE-001].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 13.2].

        """
        return tuple(part.gradient() for part in self._components)

    @_equation("EQ-DA-DERIVATIVE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 13.3",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def derivative_tensor(
        self, order: int
    ) -> tuple[dict[tuple[int, ...], Coefficient], ...]:
        """Return the nonzero partial derivatives of one order per component.

        Entry ``i`` maps a nondecreasing tuple of variable indices to the raw
        partial derivative of component ``i``: ``(0, 2)`` is
        ``d^2 F_i / dx_0 dx_2``. Each symmetric entry is stored once.

        Args:
            order: Derivative order between 0 and the truncation order.

        Returns:
            One dictionary per component.

        Raises:
            ValueError: If ``order`` is outside the truncation.

        Equation:
            [EQ-DA-DERIVATIVE-001].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 13.3].

        """
        return tuple(part.derivative_tensor(order) for part in self._components)

    # -- algebra of maps ---------------------------------------------------

    @_equation("EQ-DA-BASIS-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def truncate(self, order: int) -> TaylorMap:
        """Return the map with every component truncated to a lower order.

        Args:
            order: New order, at most the present one.

        Returns:
            The truncated map with the same centre.

        Raises:
            ValueError: If ``order`` exceeds the present order.

        Equation:
            [EQ-DA-BASIS-001].

        References:
            [REF-BERZ-1999].

        """
        return TaylorMap(
            self._center, tuple(part.truncate(order) for part in self._components)
        )

    @_equation("EQ-DA-COMPOSE-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def compose(self, inner: TaylorMap, *, tolerance: float = 0.0) -> TaylorMap:
        """Return the Taylor map of ``self(inner(x))`` around the inner centre.

        The polynomials of this map are evaluated at the polynomials of
        ``inner`` without their constant terms. The result is the Taylor
        polynomial of the composed functions, to the lower of the two
        orders, exactly when the image point of ``inner`` is the centre of
        this map; that is checked.

        Args:
            inner: Map whose number of components is this map's number of
                variables.
            tolerance: Largest accepted absolute difference between
                ``inner.image`` and ``self.center`` in each coordinate. The
                default demands equality. A positive tolerance accepts a
                centre mismatch and with it an error of the composition of
                that size times the derivative of this map, which is not
                reported.

        Returns:
            The composed map, centred at ``inner.center``.

        Raises:
            ValueError: If the dimensions do not fit, the centres do not
                meet, or ``tolerance`` is negative.
            TypeError: If one map is exact and the other is not.

        Equation:
            [EQ-DA-COMPOSE-001].

        References:
            [REF-BERZ-1999].

        """
        if not isinstance(inner, TaylorMap):
            raise TypeError("inner must be a TaylorMap")
        if inner.exact != self.exact:
            raise TypeError(
                "an exact map and a float map cannot be composed; convert one first"
            )
        if inner.output_dimension != self.input_dimension:
            raise ValueError(
                f"the inner map has {inner.output_dimension} components but the "
                f"outer map has {self.input_dimension} variables"
            )
        if not _is_scalar(tolerance) or not tolerance >= 0:
            raise ValueError("tolerance must be a nonnegative real number")
        for index, (image, center) in enumerate(
            zip(inner.image, self._center, strict=True)
        ):
            if cast(float, abs(image - center)) > tolerance:
                raise ValueError(
                    f"the inner map sends its centre to {image!r} in coordinate "
                    f"{index}, but the outer map is expanded around {center!r}; "
                    "the composition of the two polynomials would not be the "
                    "Taylor polynomial of the composed functions. Expand the "
                    "outer map at the image point of the inner map"
                )
        arguments = [part._nilpotent() for part in inner.components]
        target = inner.basis
        composed = tuple(
            _substitute(part, arguments, target) for part in self._components
        )
        order = min(self.order, inner.order)
        if order < inner.order:
            composed = tuple(part.truncate(order) for part in composed)
        return TaylorMap(inner.center, composed)


@_equation("EQ-DA-MAP-001")
@_source("REF-BERZ-1999", where=None, relation="background")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 13.2, Eq. (13.5)",
    review="locator_checked",
    relation="background",
    note=(
        "The publisher confirms a section on Taylor polynomial propagation. The "
        "available chapter preview did not expose the recurrence for comparison with "
        "this implementation. Locator read in the archived copy saved by hand."
    ),
)
@_scientific_method(
    "uncertis.taylor_expand", operation="numerics.differential_algebra.taylor_expansion"
)
def taylor_expand(
    function: Callable[[tuple[TruncatedSeries, ...]], object],
    center: Sequence[float | Fraction],
    order: int,
    *,
    max_degrees: Sequence[int] | None = None,
    exact: bool = False,
    max_coefficients: int = DEFAULT_MAX_COEFFICIENTS,
) -> TaylorMap:
    """Return the truncated Taylor expansion of a program around a point.

    The function is called once with the series ``x0_i + dx_i``. A scalar
    result gives a map with one component; a sequence gives one component
    per entry. A component that does not depend on the variables (a plain
    number) becomes a constant series.

    Args:
        function: Function of a tuple of numbers written with arithmetic
            operators, comparisons, ``abs`` and
            :class:`~uncertis.numerics.admath`.
        center: Expansion point ``x0``.
        order: Truncation order ``p >= 0``.
        max_degrees: Optional largest exponent of each variable.
        exact: Use exact rational coefficients (ring and field operations
            only).
        max_coefficients: Largest admissible number of coefficients per
            series.

    Returns:
        The Taylor map of order ``p`` centred at ``center`` (of the lowest
        order among the outputs when the program lowers the truncation
        itself, for example by differentiating a series).

    Raises:
        AutodiffUnsupportedError: If the program converts a series to
            ``float`` (for example through ``math.exp``) or uses a function
            without a series rule.
        NonDifferentiableError: If the program evaluates a function at a
            point where it has no Taylor expansion.
        SeriesSizeError: If the series would exceed ``max_coefficients``.
        TypeError: If the program returns something that is neither a
            number, a series nor a sequence of them.

    Equation:
        [EQ-DA-MAP-001].

    References:
        [REF-BERZ-1999], [REF-GRIEWANK-WALTHER-2008, Section 13.2, Eq. (13.5)].

    """
    variables = series_variables(
        center,
        order,
        max_degrees=max_degrees,
        exact=exact,
        max_coefficients=max_coefficients,
    )
    basis = variables[0].basis
    output = function(variables)
    if isinstance(output, TruncatedSeries) or _is_scalar(output):
        items: Sequence[object] = (output,)
    elif isinstance(output, Sequence) and not isinstance(output, str | bytes):
        items = output
    else:
        raise TypeError(
            "function must return a number, a TruncatedSeries or a sequence of "
            f"them, got {type(output).__name__}"
        )
    for item in items:
        if isinstance(item, TruncatedSeries):
            # A program may lower the truncation itself (a derivative of a
            # series); the map is then known to the lowest common truncation.
            basis = basis.meet(item.basis)
    components: list[TruncatedSeries] = []
    for index, item in enumerate(items):
        if isinstance(item, TruncatedSeries):
            components.append(item._restricted(basis))
        elif _is_scalar(item):
            components.append(
                TruncatedSeries.constant(
                    basis,
                    _to_coefficient(item, bool(exact), f"output {index}"),
                    exact=bool(exact),
                )
            )
        else:
            raise TypeError(
                f"output {index} must be a number or a TruncatedSeries, got "
                f"{type(item).__name__}"
            )
    return TaylorMap([cast(Coefficient, v.value) for v in variables], components)
