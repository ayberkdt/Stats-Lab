"""A registry of named, versioned transformations with their Jacobians.

A measurement model often maps a parameter vector, or an observed vector,
through a change of variables: a logarithm, a decibel level, a polar to
Cartesian map. A record that must be reproduced later cannot store a Python
function; it stores an identifier. This module keeps the other half of that
contract: a :class:`TransformationRegistry` maps an identifier of the form
``"<name>@<version>"`` to one :class:`Transformation`, which carries the map
and its Jacobian matrix [EQ-MEAS-SRC-013].

The registry refuses a duplicate identifier and an unknown identifier. A
version is never replaced: a changed formula is a new version. The
identifiers, versions and descriptions (not the callables) have a SHA-256
fingerprint, so that a record can state which catalogue it was written
against. No executable text is ever deserialised: a record names an
identifier and the registry must already hold it.

The Jacobians of the built-in catalogue are textbook derivatives, derived
here and checked against central differences in the tests.

Layer: ``uq`` (2), so that ``inverse``, ``design`` and ``measurement`` can
use the registry.

References:
    [REF-JCGM-102-2011], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real

__all__ = [
    "Transformation",
    "TransformationRegistry",
    "default_transformations",
]

_NAME = re.compile(r"[a-z][a-z0-9_.-]*")

Vector = tuple[float, ...]
Matrix = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class Transformation:
    """A named, versioned map ``y = f(x)`` with its Jacobian.

    Args:
        name: Lower-case identifier, letters, digits, ``_``, ``.`` and ``-``.
        version: Positive integer; a changed formula is a new version.
        function: Maps a vector to a vector of finite floats.
        jacobian: Maps a vector to the matrix ``df_i/dx_j`` (rows are
            outputs).
        input_dim: Length of the input, or ``None`` for an elementwise map
            that accepts any positive length and returns the same length.
        output_dim: Length of the output; ``None`` if and only if
            ``input_dim`` is ``None``.
        description: Free text, part of the registry fingerprint.

    Raises:
        ValueError: If the name or version is invalid or the dimensions are
            inconsistent.

    References:
        [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

    """

    name: str
    version: int
    function: Callable[[Sequence[float]], Sequence[float]]
    jacobian: Callable[[Sequence[float]], Sequence[Sequence[float]]]
    input_dim: int | None = None
    output_dim: int | None = None
    description: str = ""

    @_equation("EQ-MEAS-SRC-013")
    def __post_init__(self) -> None:
        """Validate the identifier and the declared dimensions.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

        """
        if not isinstance(self.name, str) or not _NAME.fullmatch(self.name):
            raise ValueError(f"invalid transformation name {self.name!r}")
        if (
            isinstance(self.version, bool)
            or not isinstance(self.version, int)
            or self.version < 1
        ):
            raise ValueError("version must be a positive integer")
        if (self.input_dim is None) != (self.output_dim is None):
            raise ValueError(
                "input_dim and output_dim are both None (elementwise) or both set"
            )
        for dim in (self.input_dim, self.output_dim):
            if dim is not None and (
                isinstance(dim, bool) or not isinstance(dim, int) or dim < 1
            ):
                raise ValueError("dimensions must be positive integers")

    @property
    @_equation("EQ-MEAS-SRC-013")
    def identifier(self) -> str:
        """Return ``"<name>@<version>"``.

        Returns:
            The registry key.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

        """
        return f"{self.name}@{self.version}"

    @_equation("EQ-MEAS-SRC-013")
    def _check_input(self, x: Sequence[float]) -> Vector:
        """Validate an input vector against the declared dimension.

        Args:
            x: Candidate input.

        Returns:
            The input as a tuple of finite floats.

        Raises:
            ValueError: If the length disagrees with ``input_dim`` or the
                vector is empty.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

        """
        values = tuple(require_finite_real(v, name="x") for v in x)
        if not values:
            raise ValueError("the input must not be empty")
        if self.input_dim is not None and len(values) != self.input_dim:
            raise ValueError(
                f"{self.identifier} needs {self.input_dim} inputs, got {len(values)}"
            )
        return values

    @_equation("EQ-MEAS-SRC-013")
    def __call__(self, x: Sequence[float]) -> Vector:
        """Evaluate the map.

        Args:
            x: Input vector.

        Returns:
            The finite output vector.

        Raises:
            ValueError: If the input or the output has the wrong length or
                the output is not finite.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated here;
            the map is the caller's.

        """
        values = self._check_input(x)
        out = tuple(
            require_finite_real(v, name="output") for v in self.function(values)
        )
        expected = len(values) if self.output_dim is None else self.output_dim
        if len(out) != expected:
            raise ValueError(
                f"{self.identifier} returned {len(out)} outputs, expected {expected}"
            )
        return out

    @_equation("EQ-MEAS-SRC-013")
    def jacobian_at(self, x: Sequence[float]) -> Matrix:
        """Evaluate the Jacobian matrix ``J[i][j] = df_i/dx_j``.

        Args:
            x: Input vector.

        Returns:
            Rows are outputs, columns are inputs.

        Raises:
            ValueError: If the shape or a value is invalid.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated here;
            the Jacobian is the caller's.

        """
        values = self._check_input(x)
        rows = tuple(
            tuple(require_finite_real(v, name="jacobian") for v in row)
            for row in self.jacobian(values)
        )
        n_out = len(values) if self.output_dim is None else self.output_dim
        if len(rows) != n_out or any(len(r) != len(values) for r in rows):
            raise ValueError(
                f"{self.identifier} Jacobian must be {n_out} by {len(values)}"
            )
        return rows


class TransformationRegistry:
    """A mutable catalogue of :class:`Transformation` keyed by identifier.

    References:
        [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

    """

    @_equation("EQ-MEAS-SRC-013")
    def __init__(self) -> None:
        """Create an empty registry.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

        """
        self._items: dict[str, Transformation] = {}

    @_equation("EQ-MEAS-SRC-013")
    def register(self, transformation: Transformation) -> Transformation:
        """Add a transformation.

        Args:
            transformation: The transformation to add.

        Returns:
            The same transformation.

        Raises:
            ValueError: If its identifier is already registered; a version
                is never replaced.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

        """
        key = transformation.identifier
        if key in self._items:
            raise ValueError(
                f"transformation {key!r} is already registered; "
                "a changed formula needs a new version"
            )
        self._items[key] = transformation
        return transformation

    @_equation("EQ-MEAS-SRC-013")
    def get(self, identifier: str) -> Transformation:
        """Return the transformation of an identifier.

        Args:
            identifier: ``"<name>@<version>"``.

        Returns:
            The registered transformation.

        Raises:
            ValueError: If the identifier is not registered.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

        """
        try:
            return self._items[identifier]
        except (KeyError, TypeError):
            known = ", ".join(sorted(self._items)) or "none"
            raise ValueError(
                f"unknown transformation identifier {identifier!r}; known: {known}"
            ) from None

    @_equation("EQ-MEAS-SRC-013")
    def __contains__(self, identifier: object) -> bool:
        """Return whether an identifier is registered.

        Args:
            identifier: Candidate identifier.

        Returns:
            ``True`` if registered.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

        """
        return identifier in self._items

    @_equation("EQ-MEAS-SRC-013")
    def __len__(self) -> int:
        """Return the number of registered transformations.

        Returns:
            The count.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

        """
        return len(self._items)

    @_equation("EQ-MEAS-SRC-013")
    def identifiers(self) -> tuple[str, ...]:
        """Return the registered identifiers in sorted order.

        Returns:
            Sorted identifiers.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

        """
        return tuple(sorted(self._items))

    @_equation("EQ-MEAS-SRC-013")
    def latest(self, name: str) -> Transformation:
        """Return the highest registered version of a name.

        Args:
            name: Transformation name without version.

        Returns:
            The transformation with the largest version.

        Raises:
            ValueError: If no version of the name is registered.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

        """
        versions = [t for t in self._items.values() if t.name == name]
        if not versions:
            raise ValueError(f"unknown transformation name {name!r}")
        return max(versions, key=lambda t: t.version)

    @_equation("EQ-MEAS-SRC-013")
    def catalogue(self) -> list[dict[str, object]]:
        """Return the serialisable catalogue: identifier, shape, description.

        Returns:
            One dictionary per transformation in identifier order; the
            callables are not part of it.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

        """
        return [
            {
                "identifier": key,
                "input_dim": self._items[key].input_dim,
                "output_dim": self._items[key].output_dim,
                "description": self._items[key].description,
            }
            for key in sorted(self._items)
        ]

    @_equation("EQ-MEAS-SRC-013")
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def fingerprint(self) -> str:
        """Return the SHA-256 of the canonical catalogue text.

        Returns:
            Hexadecimal digest; it changes when an identifier, a dimension
            or a description is added or changed.

        References:
            [EQ-MEAS-SRC-013], [REF-NIST-FIPS-180-4]. No mathematical
            equation is evaluated.

        """
        text = json.dumps(
            self.catalogue(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


@_equation("EQ-MEAS-SRC-013")
def _positive(x: Sequence[float], name: str) -> None:
    """Refuse a non-positive component.

    Args:
        x: Input vector.
        name: Transformation name for the message.

    Raises:
        ValueError: If a component is not positive.

    References:
        [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

    """
    if any(v <= 0.0 for v in x):
        raise ValueError(f"{name} needs positive inputs")


@_equation("EQ-MEAS-SRC-013")
def _diag(values: Sequence[float]) -> Matrix:
    """Return a diagonal matrix.

    Args:
        values: Diagonal entries.

    Returns:
        Square matrix with the entries on the diagonal.

    References:
        [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

    """
    n = len(values)
    return tuple(
        tuple(values[i] if i == j else 0.0 for j in range(n)) for i in range(n)
    )


@_equation("EQ-MEAS-SRC-013")
@_source(
    "REF-JCGM-102-2011",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The publication supplies measurement models and propagation rules; "
        "this software registry is a local API design."
    ),
)
@_scientific_method(
    "uncertis.default_transformations", operation="uq.sources.builtin_transformations"
)
def default_transformations() -> TransformationRegistry:
    """Return a new registry holding the built-in catalogue (derived here).

    The catalogue: ``identity@1``, ``log@1``, ``exp@1``, ``sqrt@1``,
    ``reciprocal@1``, ``logit@1``, ``decibel_power@1`` (``10 log10 x``) and
    ``polar_to_cartesian@1`` (``(r, a) -> (r cos a, r sin a)``). The first
    seven are elementwise.

    Returns:
        A fresh registry; the caller may register more identifiers.

    References:
        [EQ-MEAS-SRC-013], [REF-JCGM-102-2011]. The derivatives are textbook
        calculus, checked against central differences in the tests.

    """
    registry = TransformationRegistry()
    ln10 = math.log(10.0)

    def identity(x: Sequence[float]) -> Vector:
        """Return the input.

        Args:
            x: Input.

        Returns:
            ``x``.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

        """
        return tuple(x)

    def identity_jac(x: Sequence[float]) -> Matrix:
        """Return the identity matrix.

        Args:
            x: Input.

        Returns:
            Identity of the input length.

        References:
            [EQ-MEAS-SRC-013]. No mathematical equation is evaluated.

        """
        return _diag([1.0] * len(x))

    def log(x: Sequence[float]) -> Vector:
        """Return ``ln x`` componentwise.

        Args:
            x: Positive input.

        Returns:
            ``ln x_i``.

        References:
            [EQ-MEAS-SRC-013].

        """
        _positive(x, "log")
        return tuple(math.log(v) for v in x)

    def log_jac(x: Sequence[float]) -> Matrix:
        """Return ``diag(1 / x)``.

        Args:
            x: Positive input.

        Returns:
            The diagonal Jacobian.

        References:
            [EQ-MEAS-SRC-013].

        """
        return _diag([1.0 / v for v in x])

    def exp(x: Sequence[float]) -> Vector:
        """Return ``exp x`` componentwise.

        Args:
            x: Input.

        Returns:
            ``exp(x_i)``.

        References:
            [EQ-MEAS-SRC-013].

        """
        return tuple(math.exp(v) for v in x)

    def exp_jac(x: Sequence[float]) -> Matrix:
        """Return ``diag(exp x)``.

        Args:
            x: Input.

        Returns:
            The diagonal Jacobian.

        References:
            [EQ-MEAS-SRC-013].

        """
        return _diag([math.exp(v) for v in x])

    def sqrt(x: Sequence[float]) -> Vector:
        """Return ``sqrt x`` componentwise.

        Args:
            x: Positive input.

        Returns:
            ``sqrt(x_i)``.

        References:
            [EQ-MEAS-SRC-013].

        """
        _positive(x, "sqrt")
        return tuple(math.sqrt(v) for v in x)

    def sqrt_jac(x: Sequence[float]) -> Matrix:
        """Return ``diag(1 / (2 sqrt x))``.

        Args:
            x: Positive input.

        Returns:
            The diagonal Jacobian.

        References:
            [EQ-MEAS-SRC-013].

        """
        return _diag([0.5 / math.sqrt(v) for v in x])

    def reciprocal(x: Sequence[float]) -> Vector:
        """Return ``1 / x`` componentwise.

        Args:
            x: Non-zero input.

        Returns:
            ``1 / x_i``.

        Raises:
            ValueError: If a component is zero.

        References:
            [EQ-MEAS-SRC-013].

        """
        if any(v == 0.0 for v in x):
            raise ValueError("reciprocal needs non-zero inputs")
        return tuple(1.0 / v for v in x)

    def reciprocal_jac(x: Sequence[float]) -> Matrix:
        """Return ``diag(-1 / x^2)``.

        Args:
            x: Non-zero input.

        Returns:
            The diagonal Jacobian.

        References:
            [EQ-MEAS-SRC-013].

        """
        return _diag([-1.0 / (v * v) for v in x])

    def logit(x: Sequence[float]) -> Vector:
        """Return ``ln(x / (1 - x))`` componentwise.

        Args:
            x: Input in the open interval ``(0, 1)``.

        Returns:
            The log odds.

        Raises:
            ValueError: If a component is outside ``(0, 1)``.

        References:
            [EQ-MEAS-SRC-013].

        """
        if any(not 0.0 < v < 1.0 for v in x):
            raise ValueError("logit needs inputs in (0, 1)")
        return tuple(math.log(v / (1.0 - v)) for v in x)

    def logit_jac(x: Sequence[float]) -> Matrix:
        """Return ``diag(1 / (x (1 - x)))``.

        Args:
            x: Input in ``(0, 1)``.

        Returns:
            The diagonal Jacobian.

        References:
            [EQ-MEAS-SRC-013].

        """
        return _diag([1.0 / (v * (1.0 - v)) for v in x])

    def decibel(x: Sequence[float]) -> Vector:
        """Return ``10 log10 x`` componentwise.

        Args:
            x: Positive power ratio.

        Returns:
            The level in decibel.

        References:
            [EQ-MEAS-SRC-013].

        """
        _positive(x, "decibel_power")
        return tuple(10.0 * math.log10(v) for v in x)

    def decibel_jac(x: Sequence[float]) -> Matrix:
        """Return ``diag(10 / (x ln 10))``.

        Args:
            x: Positive power ratio.

        Returns:
            The diagonal Jacobian.

        References:
            [EQ-MEAS-SRC-013].

        """
        return _diag([10.0 / (v * ln10) for v in x])

    def polar(x: Sequence[float]) -> Vector:
        """Return ``(r cos a, r sin a)``.

        Args:
            x: ``(r, a)`` with the angle in radian.

        Returns:
            The Cartesian pair.

        References:
            [EQ-MEAS-SRC-013].

        """
        r, a = x
        return (r * math.cos(a), r * math.sin(a))

    def polar_jac(x: Sequence[float]) -> Matrix:
        """Return the Jacobian of the polar to Cartesian map.

        Args:
            x: ``(r, a)``.

        Returns:
            ``[[cos a, -r sin a], [sin a, r cos a]]``, determinant ``r``.

        References:
            [EQ-MEAS-SRC-013].

        """
        r, a = x
        return (
            (math.cos(a), -r * math.sin(a)),
            (math.sin(a), r * math.cos(a)),
        )

    elementwise: list[tuple[str, object, object, str]] = [
        ("identity", identity, identity_jac, "y = x"),
        ("log", log, log_jac, "y = ln x, x > 0"),
        ("exp", exp, exp_jac, "y = exp x"),
        ("sqrt", sqrt, sqrt_jac, "y = sqrt x, x > 0"),
        ("reciprocal", reciprocal, reciprocal_jac, "y = 1 / x, x != 0"),
        ("logit", logit, logit_jac, "y = ln(x / (1 - x)), 0 < x < 1"),
        ("decibel_power", decibel, decibel_jac, "y = 10 log10 x, x > 0"),
    ]
    for name, fn, jac, text in elementwise:
        registry.register(
            Transformation(name, 1, fn, jac, description=text)  # type: ignore[arg-type]
        )
    registry.register(
        Transformation(
            "polar_to_cartesian",
            1,
            polar,
            polar_jac,
            input_dim=2,
            output_dim=2,
            description="(r, a) -> (r cos a, r sin a), a in radian",
        )
    )
    return registry
