"""Numerical evidence: what a computed number is known to satisfy (provisional).

A solver returns a number and a ``converged`` flag. The flag says that the
solver's own stopping test passed; it does not say how far the number can be
from the quantity it stands for. :class:`NumericalEvidence` is one small
immutable record that separates the two situations, so a caller can tell a
result whose error is *proved* small from one that merely passed a check.

This interface is provisional and opt-in. No existing function returns it and
no default of an existing function depends on it; the pilots that fill it are
in :mod:`uncertis.numerics.checked`.

Error kinds (``error_kind``):

``"rigorous_bound"``
    ``error_value`` is a proved upper bound of the absolute error of the
    returned value for the binary64 inputs exactly as given, under the
    assumptions listed in ``assumptions_checked``.
``"estimated"``
    ``error_value`` is an estimate from a formula or from the observed
    behaviour of an iteration. It is not a bound.
``"empirical"``
    ``error_value`` is a difference between the value and an independent
    recomputation of lower quality than a proof. It is not a bound.
``"not_available"``
    Nothing is claimed; ``error_value`` is ``None``.

Statuses (``status``):

======================  ====================================================
``"bounded"``           ``error_kind == "rigorous_bound"`` and ``error_value``
                        is at most the requested tolerance times
                        ``output_scale`` (or no tolerance was requested).
``"checked"``           An independent recomputation, not the solver's own
                        stopping test, met the requested tolerance; nothing
                        is proved. ``error_kind`` is ``"estimated"`` or
                        ``"empirical"``.
``"estimated"``         An error estimate exists and no tolerance was
                        requested, or the evidence is the solver's own
                        diagnostics only.
``"limit_reached"``     The requested tolerance was not shown to be met within
                        the budget. The value returned is the best one found;
                        ``error_value`` says what is known (it may still be a
                        rigorous bound, larger than requested) and
                        ``warnings`` says why.
======================  ====================================================

A missing diagnostic is ``None``, never ``0.0``. A residual check is not an
error bound and is never labelled as one.

References:
    [REF-HIGHAM-2002] (forward error against backward error and residuals),
    [REF-PYTHON-DATAMODEL] (immutable records). No equation is evaluated.

"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any

from uncertis._scimeta import source as _source

ERROR_KINDS = ("rigorous_bound", "estimated", "empirical", "not_available")
EVIDENCE_STATUSES = ("bounded", "checked", "estimated", "limit_reached")
EVIDENCE_SCHEMA_VERSION = 1


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.isinf, math.isnan",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _real_or_none(
    value: object, *, name: str, allow_infinity: bool = False
) -> float | None:
    """Return ``value`` as a float, or ``None``, refusing NaN and bad types.

    Args:
        value: ``None`` or a real number (not a bool).
        name: Field name used in the error message.
        allow_infinity: Whether an infinite value is accepted.

    Returns:
        The float, or ``None``.

    Raises:
        ValueError: If the value is not a real number, is NaN, or is infinite
            where infinity is not allowed.

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number or None")
    number = float(value)
    if math.isnan(number):
        raise ValueError(f"{name} must not be NaN")
    if math.isinf(number) and not allow_infinity:
        raise ValueError(f"{name} must be finite")
    return number


@_source("REF-HIGHAM-2002", where=None, relation="background")
def _require_kind_consistency(
    kind: str, value: float | None, *, name: str, label: str
) -> None:
    """Refuse an error kind that disagrees with the presence of its value.

    Args:
        kind: One of :data:`ERROR_KINDS`.
        value: The error value or ``None``.
        name: Field name used in the error message.
        label: Name of the kind field used in the error message.

    Raises:
        ValueError: If ``kind`` is ``"not_available"`` with a value, or any
            other kind without one, or the value is negative.

    References:
        [REF-HIGHAM-2002]. No equation is evaluated.

    """
    if kind == "not_available":
        if value is not None:
            raise ValueError(f"{name} must be None when {label} is 'not_available'")
    elif value is None:
        raise ValueError(f"{name} must not be None when {label} is {kind!r}")
    if value is not None and value < 0.0:
        raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class PrecisionStep:
    """One rung of a precision or refinement history.

    Args:
        label: What the step did, for example ``"binary64"``,
            ``"exact rational residual"`` or ``"decimal 40 digits"``.
        digits: Decimal digits of the working arithmetic; ``None`` for exact
            rational arithmetic.
        error_value: Error measure after the step (absolute, in the units of
            the output) or ``None``.
        error_kind: One of :data:`ERROR_KINDS`, for ``error_value``.
        improved: ``False`` when the step did not reduce the error measure.

    References:
        [REF-HIGHAM-2002]. No equation is evaluated.

    """

    label: str
    digits: int | None
    error_value: float | None
    error_kind: str
    improved: bool

    @_source("REF-HIGHAM-2002", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate and normalise the fields.

        Raises:
            ValueError: If the label is not text, the digits are not a
                positive integer, the error kind is unknown or disagrees with
                the error value, or the error value is NaN, infinite or
                negative.

        References:
            [REF-HIGHAM-2002]. No equation is evaluated.

        """
        if not isinstance(self.label, str):
            raise ValueError("label must be a string")
        if self.digits is not None and (
            isinstance(self.digits, bool)
            or not isinstance(self.digits, int)
            or self.digits < 1
        ):
            raise ValueError("digits must be a positive integer or None")
        if self.error_kind not in ERROR_KINDS:
            raise ValueError(f"error_kind must be one of {ERROR_KINDS}")
        value = _real_or_none(self.error_value, name="error_value")
        object.__setattr__(self, "error_value", value)
        _require_kind_consistency(
            self.error_kind, value, name="error_value", label="error_kind"
        )
        if not isinstance(self.improved, bool):
            raise ValueError("improved must be a bool")


@dataclass(frozen=True)
class NumericalEvidence:
    """What is known about the error of one computed result (provisional).

    Args:
        method: Name of the algorithm and of the check applied to it.
        implementation: Dotted name of the function that produced the value.
        dtype: Working type of the returned value, ``"binary64"``.
        requested_tolerance: Relative tolerance the caller asked for, or
            ``None``.
        output_scale: The scale the tolerance is relative to, or ``None``.
        assumptions_checked: What was verified and holds; the statement of
            ``error_value`` is conditional on exactly these items.
        status: One of :data:`EVIDENCE_STATUSES`.
        error_kind: One of :data:`ERROR_KINDS`.
        error_value: Absolute error bound or estimate, in the units of the
            output; ``None`` when nothing is claimed.
        residual: A residual measure of the result, or ``None``. A residual is
            a backward-error quantity; it does not bound the error.
        condition_estimate: Condition number estimate, possibly infinite, or
            ``None``.
        rank: Numerical rank where one is defined, or ``None``.
        convergence_reason: The solver's own stopping reason, or ``None``.
        precision_history: The steps taken, in order.
        fallback: Name of the method used instead of the default, or ``None``.
        counts: Named non-negative counts (evaluations, solves); stored as a
            read-only mapping with sorted keys.
        warnings: Human-readable reasons for a weaker status.
        scope: One sentence on what the statement covers and what it does not.
        schema_version: Version of the serialised layout.

    References:
        [REF-HIGHAM-2002]. No equation is evaluated.

    """

    method: str
    implementation: str
    dtype: str
    requested_tolerance: float | None
    output_scale: float | None
    assumptions_checked: tuple[str, ...]
    status: str
    error_kind: str
    error_value: float | None
    residual: float | None
    condition_estimate: float | None
    rank: int | None
    convergence_reason: str | None
    precision_history: tuple[PrecisionStep, ...]
    fallback: str | None
    counts: Mapping[str, int]
    warnings: tuple[str, ...]
    scope: str
    schema_version: int = EVIDENCE_SCHEMA_VERSION

    @_source("REF-HIGHAM-2002", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate the fields and normalise the containers.

        Raises:
            ValueError: If the status or error kind is unknown; a ``bounded``
                record is not a rigorous bound, has a missing, negative or
                non-finite value, has no checked assumption, or exceeds the
                requested tolerance times the scale; the error kind and value
                disagree; a numeric field is negative or NaN (infinity is
                allowed only for ``condition_estimate``); or a field has the
                wrong type.

        References:
            [REF-HIGHAM-2002]. No equation is evaluated.

        """
        for name in ("method", "implementation", "dtype", "scope"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be a string")
        for name in ("convergence_reason", "fallback"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{name} must be a string or None")
        if self.status not in EVIDENCE_STATUSES:
            raise ValueError(f"status must be one of {EVIDENCE_STATUSES}")
        if self.error_kind not in ERROR_KINDS:
            raise ValueError(f"error_kind must be one of {ERROR_KINDS}")
        for name in ("requested_tolerance", "output_scale", "error_value", "residual"):
            object.__setattr__(
                self, name, _real_or_none(getattr(self, name), name=name)
            )
        object.__setattr__(
            self,
            "condition_estimate",
            _real_or_none(
                self.condition_estimate, name="condition_estimate", allow_infinity=True
            ),
        )
        if self.requested_tolerance is not None and self.requested_tolerance <= 0.0:
            raise ValueError("requested_tolerance must be positive")
        for name in ("output_scale", "residual", "condition_estimate"):
            value = getattr(self, name)
            if value is not None and value < 0.0:
                raise ValueError(f"{name} must be non-negative")
        _require_kind_consistency(
            self.error_kind, self.error_value, name="error_value", label="error_kind"
        )
        if self.rank is not None and (
            isinstance(self.rank, bool)
            or not isinstance(self.rank, int)
            or self.rank < 0
        ):
            raise ValueError("rank must be a non-negative integer or None")
        if isinstance(self.schema_version, bool) or not isinstance(
            self.schema_version, int
        ):
            raise ValueError("schema_version must be an integer")
        object.__setattr__(
            self,
            "assumptions_checked",
            _text_tuple(self.assumptions_checked, "assumptions_checked"),
        )
        object.__setattr__(self, "warnings", _text_tuple(self.warnings, "warnings"))
        history = tuple(self.precision_history)
        if not all(isinstance(step, PrecisionStep) for step in history):
            raise ValueError("precision_history must contain PrecisionStep items")
        object.__setattr__(self, "precision_history", history)
        object.__setattr__(self, "counts", _frozen_counts(self.counts))
        if self.status == "bounded":
            self._require_bounded()

    @_source("REF-HIGHAM-2002", where=None, relation="background")
    def _require_bounded(self) -> None:
        """Refuse a ``bounded`` record that does not carry a proved bound.

        Raises:
            ValueError: If the kind is not ``rigorous_bound``, the value is
                missing, negative or non-finite, no assumption is listed, or
                the value exceeds the requested tolerance times the scale.

        References:
            [REF-HIGHAM-2002]. No equation is evaluated.

        """
        if self.error_kind != "rigorous_bound":
            raise ValueError("status 'bounded' requires error_kind 'rigorous_bound'")
        value = self.error_value
        if value is None or value < 0.0 or not math.isfinite(value):
            raise ValueError(
                "status 'bounded' requires a finite non-negative error_value"
            )
        if not self.assumptions_checked:
            raise ValueError("status 'bounded' requires assumptions_checked")
        if (
            self.requested_tolerance is not None
            and self.output_scale is not None
            and value > self.requested_tolerance * self.output_scale
        ):
            raise ValueError(
                "status 'bounded' requires error_value <= requested_tolerance "
                "* output_scale"
            )

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__hash__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __hash__(self) -> int:
        """Hash the record, treating ``counts`` as sorted items.

        Returns:
            A hash that agrees with equality.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        values = tuple(
            tuple(sorted(self.counts.items()))
            if field.name == "counts"
            else getattr(self, field.name)
            for field in fields(self)
        )
        return hash(values)

    @_source("REF-PYTHON-MATH", where=None, relation="background")
    def to_dict(self) -> dict[str, Any]:
        """Return the record as plain JSON types with sorted keys.

        Floats are written as ``{"hex": float.hex(), "repr": repr()}`` so a
        reader recovers the exact double; an infinite float is written as
        ``{"nonfinite": "inf"}`` or ``{"nonfinite": "-inf"}``.

        Returns:
            A dictionary of dictionaries, lists, strings, integers, booleans
            and ``None`` only.

        References:
            [REF-PYTHON-MATH] (``float.hex``). No equation is evaluated.

        """
        out: dict[str, Any] = {}
        float_fields = {
            "requested_tolerance",
            "output_scale",
            "error_value",
            "residual",
            "condition_estimate",
        }
        for field in sorted(fields(self), key=lambda f: f.name):
            value = getattr(self, field.name)
            if field.name in float_fields:
                out[field.name] = _encode_float(value)
            elif field.name == "precision_history":
                out[field.name] = [_encode_step(step) for step in value]
            elif field.name == "counts":
                out[field.name] = {key: value[key] for key in sorted(value)}
            elif field.name in ("assumptions_checked", "warnings"):
                out[field.name] = list(value)
            else:
                out[field.name] = value
        return out

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def to_json(self) -> str:
        """Return a canonical JSON text of :meth:`to_dict`.

        Returns:
            Compact JSON with sorted keys and no ``NaN`` or ``Infinity``
            token; equal records give identical text.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    @classmethod
    @_source("REF-PYTHON-MATH", where=None, relation="background")
    def from_dict(cls, data: Mapping[str, Any]) -> NumericalEvidence:
        """Rebuild a record from :meth:`to_dict` output.

        Args:
            data: A mapping produced by :meth:`to_dict` (or parsed from
                :meth:`to_json`).

        Returns:
            The record; ``from_dict(e.to_dict()) == e`` holds.

        Raises:
            ValueError: If a key is unknown or missing, the schema version
                differs from :data:`EVIDENCE_SCHEMA_VERSION`, a value has the
                wrong shape, or the rebuilt record violates the rules of the
                constructor.

        References:
            [REF-PYTHON-MATH] (``float.fromhex``). No equation is evaluated.

        """
        if not isinstance(data, Mapping):
            raise ValueError("data must be a mapping")
        names = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ValueError(f"unknown keys: {unknown}")
        missing = sorted(names - set(data))
        if missing:
            raise ValueError(f"missing keys: {missing}")
        if data["schema_version"] != EVIDENCE_SCHEMA_VERSION or isinstance(
            data["schema_version"], bool
        ):
            raise ValueError(
                f"unsupported schema_version {data['schema_version']!r}; "
                f"expected {EVIDENCE_SCHEMA_VERSION}"
            )
        values: dict[str, Any] = dict(data)
        for name in (
            "requested_tolerance",
            "output_scale",
            "error_value",
            "residual",
            "condition_estimate",
        ):
            values[name] = _decode_float(data[name], name)
        history = data["precision_history"]
        if not isinstance(history, (list, tuple)):
            raise ValueError("precision_history must be a list")
        values["precision_history"] = tuple(_decode_step(item) for item in history)
        for name in ("assumptions_checked", "warnings"):
            if not isinstance(data[name], (list, tuple)):
                raise ValueError(f"{name} must be a list")
            values[name] = tuple(data[name])
        if not isinstance(data["counts"], Mapping):
            raise ValueError("counts must be a mapping")
        values["counts"] = dict(data["counts"])
        return cls(**values)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _text_tuple(values: object, name: str) -> tuple[str, ...]:
    """Return a tuple of strings, refusing any other item.

    Args:
        values: An iterable of strings.
        name: Field name used in the error message.

    Returns:
        The strings as a tuple.

    Raises:
        ValueError: If ``values`` is a bare string, not iterable, or holds a
            non-string.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    if isinstance(values, str) or not hasattr(values, "__iter__"):
        raise ValueError(f"{name} must be a sequence of strings")
    items = tuple(values)
    if not all(isinstance(item, str) for item in items):
        raise ValueError(f"{name} must contain only strings")
    return items


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _frozen_counts(counts: object) -> Mapping[str, int]:
    """Return a read-only, key-sorted copy of a mapping of counts.

    Args:
        counts: Mapping of names to non-negative integers.

    Returns:
        A ``MappingProxyType`` over a dictionary with sorted keys.

    Raises:
        ValueError: If ``counts`` is not a mapping, a key is not a string, or
            a count is not a non-negative integer.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    if not isinstance(counts, Mapping):
        raise ValueError("counts must be a mapping")
    items: dict[str, int] = {}
    for key in sorted(counts, key=str):
        count = counts[key]
        if not isinstance(key, str):
            raise ValueError("count names must be strings")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"count {key!r} must be a non-negative integer")
        items[key] = count
    return MappingProxyType(items)


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.isinf",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _encode_float(value: float | None) -> dict[str, str] | None:
    """Encode a float for JSON without losing a bit.

    Args:
        value: A float, possibly infinite, or ``None``.

    Returns:
        ``None``, ``{"nonfinite": "inf" | "-inf"}`` or
        ``{"hex": ..., "repr": ...}``.

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    if value is None:
        return None
    if math.isinf(value):
        return {"nonfinite": "inf" if value > 0 else "-inf"}
    return {"hex": value.hex(), "repr": repr(value)}


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.inf",
    review="locator_checked",
    relation="background",
)
def _decode_float(item: object, name: str) -> float | None:
    """Invert :func:`_encode_float`.

    Args:
        item: The encoded form.
        name: Field name used in the error message.

    Returns:
        The float or ``None``.

    Raises:
        ValueError: If the encoding is malformed or ``hex`` and ``repr``
            disagree.

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    if item is None:
        return None
    if not isinstance(item, Mapping):
        raise ValueError(f"{name} must be null or an encoded float")
    if set(item) == {"nonfinite"}:
        if item["nonfinite"] == "inf":
            return math.inf
        if item["nonfinite"] == "-inf":
            return -math.inf
        raise ValueError(f"{name} has an unknown nonfinite marker")
    if set(item) != {"hex", "repr"}:
        raise ValueError(f"{name} must hold exactly 'hex' and 'repr'")
    try:
        number = float.fromhex(item["hex"])
        same = float(item["repr"]) == number
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} holds an unreadable float") from error
    if not same:
        raise ValueError(f"{name}: 'hex' and 'repr' disagree")
    return number


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _encode_step(step: PrecisionStep) -> dict[str, Any]:
    """Encode one :class:`PrecisionStep` with sorted keys.

    Args:
        step: The step.

    Returns:
        A dictionary of JSON types.

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    return {
        "digits": step.digits,
        "error_kind": step.error_kind,
        "error_value": _encode_float(step.error_value),
        "improved": step.improved,
        "label": step.label,
    }


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _decode_step(item: object) -> PrecisionStep:
    """Invert :func:`_encode_step`.

    Args:
        item: The encoded step.

    Returns:
        The step.

    Raises:
        ValueError: If a key is unknown or missing or a value is malformed.

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    expected = {"digits", "error_kind", "error_value", "improved", "label"}
    if not isinstance(item, Mapping) or set(item) != expected:
        raise ValueError(
            f"a precision step must hold exactly the keys {sorted(expected)}"
        )
    return PrecisionStep(
        label=item["label"],
        digits=item["digits"],
        error_value=_decode_float(item["error_value"], "error_value"),
        error_kind=item["error_kind"],
        improved=item["improved"],
    )
