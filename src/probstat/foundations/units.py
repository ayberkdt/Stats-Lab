"""Units, dimensions and quantity kinds as immutable metadata.

A :class:`Unit` carries a symbol, its SI :class:`Dimension`, its quantity
kind and the affine map ``x_SI = scale * x + offset`` to the coherent SI unit
of that kind. Conversion is explicit (:func:`convert_value`,
:func:`convert_covariance`); there is no operator overloading and no
implicit conversion. Two units convert into each other only when both the
dimension and the kind agree: torque and energy share the dimension
``m^2 kg s^-2`` but are different kinds, and so are hertz and becquerel.

An absolute temperature and a temperature difference are different kinds.
The degree Celsius has an offset; its difference unit does not. Covariances
transform with the scales only, ``Sigma' = D Sigma D^T``, because an offset
shifts every value by the same amount.

References:
    [REF-JCGM-200-2012, entries 1.1, 1.2, 1.9 and 1.19],
    [REF-BIPM-SI-2019]. Equations [EQ-MEAS-UNIT-001]
    and [EQ-MEAS-UNIT-002].

"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from probstat.foundations.validation import require_finite_real

BASE_DIMENSIONS: tuple[str, ...] = ("L", "M", "T", "I", "Theta", "N", "J")
"""Symbols of the seven SI base dimensions, in SI Brochure order."""


def _exponent(value: object) -> Fraction:
    """Return a rational dimension exponent.

    Args:
        value: Integer, :class:`~fractions.Fraction` or a string such as
            ``"1/2"``.

    Returns:
        The exponent as a fraction.

    Raises:
        TypeError: If the value is a boolean, a float or another type.

    References:
        [REF-BIPM-SI-2019]. No mathematical equation is
        evaluated.

    """
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError("dimension exponents must be integers or fractions")
    if isinstance(value, int | Fraction | str):
        return Fraction(value)
    raise TypeError("dimension exponents must be integers or fractions")


@dataclass(frozen=True)
class Dimension:
    """Rational exponents of the seven SI base dimensions.

    Args:
        exponents: Seven exponents in the order of :data:`BASE_DIMENSIONS`
            (length, mass, time, electric current, thermodynamic
            temperature, amount of substance, luminous intensity).

    Raises:
        ValueError: If there are not seven exponents.
        TypeError: If an exponent is not an integer or a fraction.

    References:
        [REF-BIPM-SI-2019], [REF-JCGM-200-2012].
        No mathematical equation is evaluated.

    """

    exponents: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        """Validate and normalise the exponents.

        Raises:
            ValueError: If there are not seven exponents.
            TypeError: If an exponent is not an integer or a fraction.

        References:
            [REF-BIPM-SI-2019]. No mathematical equation is
            evaluated.

        """
        values = tuple(_exponent(v) for v in self.exponents)
        if len(values) != len(BASE_DIMENSIONS):
            raise ValueError("a dimension needs exactly seven exponents")
        object.__setattr__(self, "exponents", values)

    @classmethod
    def of(cls, **powers: int | Fraction | str) -> Dimension:
        """Build a dimension from named base exponents.

        Args:
            **powers: Exponents keyed by the symbols of
                :data:`BASE_DIMENSIONS`; missing symbols are zero.

        Returns:
            The dimension.

        Raises:
            ValueError: If a key is not a base-dimension symbol.

        References:
            [REF-BIPM-SI-2019]. No mathematical equation is
            evaluated.

        """
        unknown = set(powers) - set(BASE_DIMENSIONS)
        if unknown:
            raise ValueError(f"unknown base dimensions: {sorted(unknown)}")
        return cls(tuple(_exponent(powers.get(k, 0)) for k in BASE_DIMENSIONS))

    @property
    def is_dimensionless(self) -> bool:
        """Return whether every exponent is zero.

        References:
            [REF-BIPM-SI-2019]. No mathematical equation is
            evaluated.

        """
        return all(e == 0 for e in self.exponents)

    def multiply(self, other: Dimension) -> Dimension:
        """Return the dimension of a product of quantities.

        Args:
            other: Dimension of the second factor.

        Returns:
            The exponent-wise sum.

        References:
            [REF-BIPM-SI-2019]. No mathematical equation is
            evaluated.

        """
        return Dimension(
            tuple(a + b for a, b in zip(self.exponents, other.exponents, strict=True))
        )

    def divide(self, other: Dimension) -> Dimension:
        """Return the dimension of a quotient of quantities.

        Args:
            other: Dimension of the divisor.

        Returns:
            The exponent-wise difference.

        References:
            [REF-BIPM-SI-2019]. No mathematical equation is
            evaluated.

        """
        return Dimension(
            tuple(a - b for a, b in zip(self.exponents, other.exponents, strict=True))
        )

    def power(self, exponent: int | Fraction) -> Dimension:
        """Return the dimension of a quantity raised to a rational power.

        Args:
            exponent: Integer or fraction.

        Returns:
            Every exponent multiplied by ``exponent``.

        References:
            [REF-BIPM-SI-2019]. No mathematical equation is
            evaluated.

        """
        p = _exponent(exponent)
        return Dimension(tuple(a * p for a in self.exponents))

    def __str__(self) -> str:
        """Return a readable product of base symbols, ``"1"`` if dimensionless.

        References:
            [REF-BIPM-SI-2019]. No mathematical equation is
            evaluated.

        """
        parts = [
            name if e == 1 else f"{name}^{e}"
            for name, e in zip(BASE_DIMENSIONS, self.exponents, strict=True)
            if e != 0
        ]
        return " ".join(parts) if parts else "1"


@dataclass(frozen=True)
class Unit:
    """A measurement unit with its kind and its affine map to SI.

    The value in the coherent SI unit of the kind is
    ``x_SI = scale * x + offset`` [EQ-MEAS-UNIT-001].

    Args:
        symbol: Unique symbol, for example ``"kPa"`` or ``"degC"``.
        dimension: SI dimension of the kind.
        kind: Name of the quantity kind, for example ``"pressure"``.
        scale: Positive finite factor to the coherent SI unit.
        offset: Finite offset in SI units; non-zero only for units of
            point-like kinds such as Celsius temperature.
        name: Optional long name.

    Raises:
        ValueError: If the symbol or kind is empty, the scale is not
            positive, or a value is not finite.

    References:
        [REF-JCGM-200-2012, entries 1.2 and 1.9], [REF-BIPM-SI-2019]. Equation
        [EQ-MEAS-UNIT-001].

    """

    symbol: str
    dimension: Dimension
    kind: str
    scale: float = 1.0
    offset: float = 0.0
    name: str = ""

    def __post_init__(self) -> None:
        """Validate the unit fields.

        Raises:
            ValueError: If the symbol or kind is empty, the scale is not
                positive, or a value is not finite.
            TypeError: If the dimension is not a :class:`Dimension`.

        References:
            [REF-JCGM-200-2012, entry 1.9]. No mathematical equation is
            evaluated.

        """
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("a unit needs a non-empty symbol")
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("a unit needs a quantity kind")
        if not isinstance(self.dimension, Dimension):
            raise TypeError("dimension must be a Dimension")
        scale = require_finite_real(self.scale, name="scale")
        if scale <= 0.0:
            raise ValueError("scale must be positive")
        object.__setattr__(self, "scale", scale)
        object.__setattr__(
            self, "offset", require_finite_real(self.offset, name="offset")
        )

    @property
    def is_affine(self) -> bool:
        """Return whether the unit has a non-zero offset.

        References:
            [REF-BIPM-SI-2019]. No mathematical equation is
            evaluated.

        """
        return self.offset != 0.0

    def to_si(self, value: float) -> float:
        """Express a value of this unit in the coherent SI unit of its kind.

        Args:
            value: Finite value in this unit.

        Returns:
            ``scale * value + offset``.

        References:
            [EQ-MEAS-UNIT-001], [REF-BIPM-SI-2019].

        """
        return self.scale * require_finite_real(value, name="value") + self.offset

    def from_si(self, value: float) -> float:
        """Express a coherent SI value in this unit.

        Args:
            value: Finite value in the coherent SI unit of the kind.

        Returns:
            ``(value - offset) / scale``.

        References:
            [EQ-MEAS-UNIT-001], [REF-BIPM-SI-2019].

        """
        return (require_finite_real(value, name="value") - self.offset) / self.scale


TEMPERATURE = "thermodynamic temperature"
TEMPERATURE_DIFFERENCE = "temperature difference"
_POINT_KINDS = frozenset({TEMPERATURE})
_DIFFERENCE_KIND: Mapping[str, str] = {TEMPERATURE: TEMPERATURE_DIFFERENCE}


def _d(**powers: int) -> Dimension:
    """Return ``Dimension.of(**powers)``.

    Args:
        **powers: Base exponents.

    Returns:
        The dimension.

    References:
        [REF-BIPM-SI-2019]. No mathematical equation is
        evaluated.

    """
    return Dimension.of(**powers)


_ONE = _d()
_ENERGY = _d(L=2, M=1, T=-2)
_PER_SECOND = _d(T=-1)
_PRESSURE = _d(L=-1, M=1, T=-2)
_VOLTAGE = _d(L=2, M=1, T=-3, I=-1)
_RESISTANCE = _d(L=2, M=1, T=-3, I=-2)

_TABLE: tuple[tuple[str, Dimension, str, float, float, str], ...] = (
    ("m", _d(L=1), "length", 1.0, 0.0, "metre"),
    ("mm", _d(L=1), "length", 1e-3, 0.0, "millimetre"),
    ("um", _d(L=1), "length", 1e-6, 0.0, "micrometre"),
    ("km", _d(L=1), "length", 1e3, 0.0, "kilometre"),
    ("kg", _d(M=1), "mass", 1.0, 0.0, "kilogram"),
    ("g", _d(M=1), "mass", 1e-3, 0.0, "gram"),
    ("mg", _d(M=1), "mass", 1e-6, 0.0, "milligram"),
    ("s", _d(T=1), "time", 1.0, 0.0, "second"),
    ("ms", _d(T=1), "time", 1e-3, 0.0, "millisecond"),
    ("min", _d(T=1), "time", 60.0, 0.0, "minute"),
    ("h", _d(T=1), "time", 3600.0, 0.0, "hour"),
    ("A", _d(I=1), "electric current", 1.0, 0.0, "ampere"),
    ("mA", _d(I=1), "electric current", 1e-3, 0.0, "milliampere"),
    ("K", _d(Theta=1), TEMPERATURE, 1.0, 0.0, "kelvin"),
    ("degC", _d(Theta=1), TEMPERATURE, 1.0, 273.15, "degree Celsius"),
    ("K_diff", _d(Theta=1), TEMPERATURE_DIFFERENCE, 1.0, 0.0, "kelvin (difference)"),
    (
        "degC_diff",
        _d(Theta=1),
        TEMPERATURE_DIFFERENCE,
        1.0,
        0.0,
        "degree Celsius (difference)",
    ),
    ("mol", _d(N=1), "amount of substance", 1.0, 0.0, "mole"),
    ("cd", _d(J=1), "luminous intensity", 1.0, 0.0, "candela"),
    ("Pa", _PRESSURE, "pressure", 1.0, 0.0, "pascal"),
    ("hPa", _PRESSURE, "pressure", 1e2, 0.0, "hectopascal"),
    ("kPa", _PRESSURE, "pressure", 1e3, 0.0, "kilopascal"),
    ("MPa", _PRESSURE, "pressure", 1e6, 0.0, "megapascal"),
    ("bar", _PRESSURE, "pressure", 1e5, 0.0, "bar"),
    ("J", _ENERGY, "energy", 1.0, 0.0, "joule"),
    ("N*m", _ENERGY, "torque", 1.0, 0.0, "newton metre"),
    ("N", _d(L=1, M=1, T=-2), "force", 1.0, 0.0, "newton"),
    ("kN", _d(L=1, M=1, T=-2), "force", 1e3, 0.0, "kilonewton"),
    ("W", _d(L=2, M=1, T=-3), "power", 1.0, 0.0, "watt"),
    ("Hz", _PER_SECOND, "frequency", 1.0, 0.0, "hertz"),
    ("Bq", _PER_SECOND, "activity", 1.0, 0.0, "becquerel"),
    ("rad/s", _PER_SECOND, "angular velocity", 1.0, 0.0, "radian per second"),
    ("rad", _ONE, "plane angle", 1.0, 0.0, "radian"),
    ("deg", _ONE, "plane angle", math.pi / 180.0, 0.0, "degree"),
    ("sr", _ONE, "solid angle", 1.0, 0.0, "steradian"),
    ("V", _VOLTAGE, "electric potential difference", 1.0, 0.0, "volt"),
    ("mV", _VOLTAGE, "electric potential difference", 1e-3, 0.0, "millivolt"),
    ("ohm", _RESISTANCE, "electric resistance", 1.0, 0.0, "ohm"),
    ("mohm", _RESISTANCE, "electric resistance", 1e-3, 0.0, "milliohm"),
    ("kohm", _RESISTANCE, "electric resistance", 1e3, 0.0, "kilohm"),
    ("1", _ONE, "count", 1.0, 0.0, "one (count)"),
)

UNIT_REGISTRY: Mapping[str, Unit] = {
    row[0]: Unit(row[0], row[1], row[2], row[3], row[4], row[5]) for row in _TABLE
}
"""Registered units keyed by symbol (read-only by convention)."""


def unit(symbol: str) -> Unit:
    """Return a registered unit by its exact symbol.

    Args:
        symbol: Registered symbol, for example ``"kPa"``.

    Returns:
        The unit.

    Raises:
        KeyError: If the symbol is not registered; logarithmic units such
            as ``"dB"`` are deliberately absent.

    References:
        [REF-BIPM-SI-2019]. No mathematical equation is
        evaluated.

    """
    try:
        return UNIT_REGISTRY[symbol]
    except KeyError:
        raise KeyError(f"unit {symbol!r} is not registered") from None


def _resolve(value: Unit | str) -> Unit:
    """Return a :class:`Unit` from a unit or a registered symbol.

    Args:
        value: Unit or symbol.

    Returns:
        The unit.

    Raises:
        TypeError: If the value is neither.

    References:
        [REF-JCGM-200-2012, entry 1.9]. No mathematical equation is
        evaluated.

    """
    if isinstance(value, Unit):
        return value
    if isinstance(value, str):
        return unit(value)
    raise TypeError("expected a Unit or a registered unit symbol")


def check_compatible(source: Unit | str, target: Unit | str) -> tuple[Unit, Unit]:
    """Require that two units measure the same kind of quantity.

    Args:
        source: Unit or symbol.
        target: Unit or symbol.

    Returns:
        Both units.

    Raises:
        ValueError: If the dimensions differ, or the dimensions agree but
            the kinds differ (for example torque and energy).

    References:
        [REF-JCGM-200-2012, entry 1.2], [REF-BIPM-SI-2019].
        No mathematical equation is evaluated.

    """
    a, b = _resolve(source), _resolve(target)
    if a.dimension != b.dimension:
        raise ValueError(
            f"incompatible dimensions: {a.symbol} [{a.dimension}] and "
            f"{b.symbol} [{b.dimension}]"
        )
    if a.kind != b.kind:
        raise ValueError(
            f"{a.symbol} ({a.kind}) and {b.symbol} ({b.kind}) share a dimension "
            "but are different kinds of quantity"
        )
    return a, b


def conversion_map(source: Unit | str, target: Unit | str) -> tuple[float, float]:
    """Return ``(a, b)`` such that a value converts as ``x_target = a x + b``.

    Args:
        source: Unit or symbol of the given value.
        target: Unit or symbol of the result.

    Returns:
        Scale ``a > 0`` and offset ``b`` of the affine map.

    Raises:
        ValueError: If the units are not compatible.

    References:
        [EQ-MEAS-UNIT-001], [REF-BIPM-SI-2019].

    """
    a, b = check_compatible(source, target)
    return a.scale / b.scale, (a.offset - b.offset) / b.scale


def convert_value(value: float, source: Unit | str, target: Unit | str) -> float:
    """Convert a value between compatible units.

    Args:
        value: Finite value in ``source``.
        source: Unit or symbol of the value.
        target: Unit or symbol of the result.

    Returns:
        The value in ``target``.

    Raises:
        ValueError: If the units are not compatible or the value is not
            finite.

    References:
        [EQ-MEAS-UNIT-001], [REF-BIPM-SI-2019].

    """
    a, b = conversion_map(source, target)
    return a * require_finite_real(value, name="value") + b


def convert_covariance(
    covariance: Sequence[Sequence[float]],
    sources: Sequence[Unit | str],
    targets: Sequence[Unit | str],
) -> tuple[tuple[float, ...], ...]:
    """Transform a covariance matrix to new units, ``D Sigma D^T``.

    ``D`` is diagonal with the conversion scales; offsets do not enter
    because they shift every realization by the same constant.

    Args:
        covariance: Square matrix of finite values in the source units.
        sources: Unit of each row.
        targets: Unit of each row after conversion.

    Returns:
        The transformed covariance.

    Raises:
        ValueError: If shapes disagree, a unit pair is incompatible, or an
            entry is not finite.

    References:
        [EQ-MEAS-UNIT-002], [REF-JCGM-100-2008],
        [REF-BIPM-SI-2019].

    """
    rows = [
        tuple(require_finite_real(v, name="covariance") for v in r) for r in covariance
    ]
    n = len(rows)
    if any(len(r) != n for r in rows):
        raise ValueError("covariance must be square")
    if len(sources) != n or len(targets) != n:
        raise ValueError("one source and one target unit per row are required")
    scales = [conversion_map(s, t)[0] for s, t in zip(sources, targets, strict=True)]
    return tuple(
        tuple(scales[i] * rows[i][j] * scales[j] for j in range(n)) for i in range(n)
    )


@dataclass(frozen=True)
class QuantityValue:
    """A number together with its unit (VIM 1.19).

    Args:
        value: Finite number.
        unit: Unit or registered symbol.

    References:
        [REF-JCGM-200-2012, entry 1.19]. No mathematical equation is
        evaluated.

    """

    value: float
    unit: Unit

    def __post_init__(self) -> None:
        """Validate the value and resolve the unit.

        Raises:
            ValueError: If the value is not finite.
            KeyError: If a unit symbol is not registered.

        References:
            [REF-JCGM-200-2012, entry 1.19]. No mathematical equation is
            evaluated.

        """
        object.__setattr__(self, "value", require_finite_real(self.value, name="value"))
        object.__setattr__(self, "unit", _resolve(self.unit))

    def to(self, target: Unit | str) -> QuantityValue:
        """Return the same quantity expressed in another compatible unit.

        Args:
            target: Unit or symbol.

        Returns:
            The converted quantity value.

        Raises:
            ValueError: If the units are not compatible.

        References:
            [EQ-MEAS-UNIT-001], [REF-BIPM-SI-2019].

        """
        goal = _resolve(target)
        return QuantityValue(convert_value(self.value, self.unit, goal), goal)


def difference_unit(source: Unit | str) -> Unit:
    """Return the unit of a difference of two values of ``source``.

    For a point-like kind (absolute temperature) the difference has its own
    kind and no offset; for any other kind it is the unit itself.

    Args:
        source: Unit or symbol.

    Returns:
        The difference unit.

    References:
        [REF-BIPM-SI-2019]. No mathematical equation is
        evaluated.

    """
    u = _resolve(source)
    if u.kind not in _POINT_KINDS:
        return u
    kind = _DIFFERENCE_KIND[u.kind]
    for candidate in UNIT_REGISTRY.values():
        if candidate.kind == kind and candidate.scale == u.scale:
            if candidate.symbol.startswith(u.symbol):
                return candidate
    return Unit(f"{u.symbol}_diff", u.dimension, kind, u.scale, 0.0)


def quantity_difference(first: QuantityValue, second: QuantityValue) -> QuantityValue:
    """Return ``first - second`` in the difference unit of ``first``.

    Args:
        first: Minuend.
        second: Subtrahend of the same kind; converted to ``first``'s unit.

    Returns:
        The difference; for absolute temperatures it is a temperature
        difference.

    Raises:
        ValueError: If the kinds or dimensions differ.

    References:
        [REF-BIPM-SI-2019]. No mathematical equation is
        evaluated.

    """
    other = second.to(first.unit)
    return QuantityValue(first.value - other.value, difference_unit(first.unit))


def quantity_sum(first: QuantityValue, second: QuantityValue) -> QuantityValue:
    """Return ``first + second`` for two quantities of one additive kind.

    Args:
        first: First term; the result uses its unit.
        second: Second term; converted to ``first``'s unit, or added as a
            difference when ``first`` is an absolute temperature and
            ``second`` a temperature difference.

    Returns:
        The sum.

    Raises:
        ValueError: If both terms are absolute temperatures (adding two
            absolute temperatures is not a physical operation), or the
            kinds are otherwise incompatible.

    References:
        [REF-BIPM-SI-2019], [REF-JCGM-200-2012, entry 1.2].
        No mathematical equation is evaluated.

    """
    a, b = first.unit, second.unit
    if a.kind in _POINT_KINDS and b.kind in _POINT_KINDS:
        raise ValueError(
            f"adding two values of {a.kind} needs an explicit physical operation"
        )
    if a.kind in _POINT_KINDS and b.kind == _DIFFERENCE_KIND[a.kind]:
        step = convert_value(second.value, b, difference_unit(a))
        return QuantityValue(first.value + step, a)
    if b.kind in _POINT_KINDS:
        raise ValueError(f"cannot add {b.kind} to {a.kind}")
    return QuantityValue(first.value + second.to(a).value, a)
