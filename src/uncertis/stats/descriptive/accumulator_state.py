"""Reading and checking the versioned JSON state of a streaming accumulator.

Each mergeable accumulator of :mod:`uncertis.stats.descriptive` writes its state with
``to_state()`` as plain JSON data (dictionaries, lists, strings, integers and
``None``; no pickle) and rebuilds itself with ``from_state(state)``. This
module holds what the accumulators share: the schema version, the exception
that every refusal raises, the exact text form of a double, and a reader that
checks the type tag, the version, the field set and the field types and names
the offending field in its message.

A double is written as the string of :meth:`float.hex`, for example
``"0x1.8000000000000p+1"`` for 3. That text is exact, so a restored
accumulator has the very bits of the saved one (the sign of zero included),
and an accumulator that was restored and then updated gives the same bits as
one that was never saved. The reader accepts only that canonical text: a
decimal string such as ``"1.5"`` is refused, because
:meth:`float.fromhex` would read it as a hexadecimal number. Counts are JSON
integers.

The state is not a signature. It carries no checksum and nothing in it proves
who wrote it; a hand-edited state that passes every check is accepted. The
checks catch a wrong type, version or shape and a state that no sequence of
pushes and merges can produce, which is what a truncated, mixed-up or
corrupted file usually looks like.

This module is experimental: names and signatures may change in a minor
release.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

from uncertis._scimeta import equation as _equation

__all__ = [
    "ACCUMULATOR_STATE_VERSION",
    "MAX_STATE_COUNT",
    "AccumulatorStateError",
    "StateReader",
    "decode_float",
    "encode_float",
]

ACCUMULATOR_STATE_VERSION = 1
#: Largest count a state may hold; a larger one is refused with the field name.
MAX_STATE_COUNT = 2**63

_NONFINITE_TEXTS = ("inf", "-inf", "nan")
_HEX_FLOAT = re.compile(r"^-?0x[01]\.([0-9a-f]{13}|0)p[+-][0-9]+$")


class AccumulatorStateError(ValueError):
    """A saved accumulator state is of the wrong type, version or shape.

    The message names the field that failed, for example
    ``state['count'] must be a non-negative integer, got -3``.

    References:
        [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

    """


@_equation("EQ-STAT-STREAM-012")
def encode_float(value: float) -> str:
    """Return the exact text of a double, the string of :meth:`float.hex`.

    Args:
        value: A double; NaN and infinities give ``"nan"``, ``"inf"`` and
            ``"-inf"``, which :func:`decode_float` refuses.

    Returns:
        Hexadecimal text such as ``"0x1.8000000000000p+1"``.

    References:
        [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

    """
    return float(value).hex()


@_equation("EQ-STAT-STREAM-012")
def decode_float(text: object, *, name: str, allow_nonfinite: bool = False) -> float:
    """Return the double that a canonical hexadecimal text names.

    Args:
        text: Text written by :func:`encode_float`.
        name: Field description for an error message.
        allow_nonfinite: Also accept the texts ``"inf"``, ``"-inf"`` and
            ``"nan"``, for the fields of a moment sum that pushes and merges
            can overflow. A restored NaN is the default NaN: its sign and
            payload bits are not preserved.

    Returns:
        The double, with the bits that were written.

    Raises:
        AccumulatorStateError: If ``text`` is not a string, is not the
            canonical text of a double (a decimal string, an abbreviated
            hexadecimal string, and ``"nan"`` or ``"inf"`` unless
            ``allow_nonfinite``), or does not read back to itself.

    References:
        [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

    """
    if not isinstance(text, str):
        raise AccumulatorStateError(
            f"{name} must be a hexadecimal float string, got {type(text).__name__}"
        )
    if allow_nonfinite and text in _NONFINITE_TEXTS:
        return float(text)
    if _HEX_FLOAT.fullmatch(text) is None:
        raise AccumulatorStateError(
            f"{name} must be a finite hexadecimal float string such as "
            f"'0x1.8000000000000p+1', got {text!r}"
        )
    try:
        value = float.fromhex(text)
    except (OverflowError, ValueError) as exc:
        raise AccumulatorStateError(
            f"{name} is not a finite double, got {text!r}"
        ) from exc
    if not math.isfinite(value) or value.hex() != text:
        raise AccumulatorStateError(f"{name} is not a finite double, got {text!r}")
    return value


class StateReader:
    """Checked, field-by-field access to one level of a saved state.

    Building a reader checks that the state is a mapping with exactly the
    expected keys and, for a top-level state, the type tag and the schema
    version. The accessors then check the type of one field each. A nested
    mapping is read through :meth:`section`, a list through :meth:`reals` or
    :meth:`items`. Every failure raises :class:`AccumulatorStateError` naming
    the path of the field.

    Args:
        state: The saved state, usually from :func:`json.loads`.
        fields: The field names the mapping must have, besides the header.
        type_name: Type tag of a top-level state; ``None`` for a nested one,
            which has no header.
        path: Description of the state for messages.

    Raises:
        AccumulatorStateError: If the state is not a mapping, has the wrong
            type tag or version, lacks a field or has an unexpected one.

    References:
        [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

    """

    @_equation("EQ-STAT-STREAM-012")
    def __init__(
        self,
        state: object,
        fields: Sequence[str],
        *,
        type_name: str | None = None,
        path: str = "state",
    ) -> None:
        """Check the header and the key set of one level of a state.

        Args:
            state: The saved state or one nested mapping of it.
            fields: Names the mapping must have, besides the header.
            type_name: Type tag expected at the top level, else ``None``.
            path: Description of the state for messages.

        Raises:
            AccumulatorStateError: If the state is not of the expected shape.

        References:
            [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

        """
        if not isinstance(state, Mapping):
            raise AccumulatorStateError(
                f"{path} must be a mapping, got {type(state).__name__}"
            )
        expected = list(fields)
        if type_name is not None:
            if "type" not in state:
                raise AccumulatorStateError(f"{path} lacks the field 'type'")
            tag = state["type"]
            if tag != type_name:
                raise AccumulatorStateError(
                    f"{path}['type'] must be {type_name!r}, got {tag!r}"
                )
            if "schema_version" not in state:
                raise AccumulatorStateError(f"{path} lacks the field 'schema_version'")
            version = state["schema_version"]
            if type(version) is not int or version != ACCUMULATOR_STATE_VERSION:
                raise AccumulatorStateError(
                    f"{path}['schema_version'] must be {ACCUMULATOR_STATE_VERSION} "
                    f"(the version this build reads), got {version!r}"
                )
            expected = ["schema_version", "type", *expected]
        for key in expected:
            if key not in state:
                raise AccumulatorStateError(f"{path} lacks the field {key!r}")
        for key in state:
            if key not in expected:
                raise AccumulatorStateError(f"{path} has the unexpected field {key!r}")
        self._state = state
        self._path = path

    @_equation("EQ-STAT-STREAM-012")
    def refuse(self, name: str, message: str) -> AccumulatorStateError:
        """Return the error for a field that violates a consistency rule.

        Args:
            name: Field name.
            message: What is wrong, for example ``"must be non-negative"``.

        Returns:
            An exception that the caller raises.

        References:
            [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

        """
        return AccumulatorStateError(f"{self._path}[{name!r}] {message}")

    @_equation("EQ-STAT-STREAM-012")
    def integer(self, name: str, *, minimum: int = 0) -> int:
        """Return an integer field between ``minimum`` and ``2**63``.

        Args:
            name: Field name.
            minimum: Smallest allowed value.

        Returns:
            The integer.

        Raises:
            AccumulatorStateError: If the field is not an ``int`` (a boolean
                is not), is below ``minimum`` or above ``MAX_STATE_COUNT``
                (``2**63``; a larger count cannot come from pushes and would
                overflow later arithmetic).

        References:
            [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

        """
        value = self._state[name]
        if type(value) is not int:
            raise self.refuse(
                name, f"must be an integer, got {type(value).__name__} {value!r}"
            )
        if value < minimum:
            raise self.refuse(name, f"must be at least {minimum}, got {value}")
        if value > MAX_STATE_COUNT:
            raise self.refuse(
                name, f"must be at most 2**63 = {MAX_STATE_COUNT}, got {value}"
            )
        return value

    @_equation("EQ-STAT-STREAM-012")
    def text(self, name: str, choices: Sequence[str]) -> str:
        """Return a string field that is one of ``choices``.

        Args:
            name: Field name.
            choices: Allowed values.

        Returns:
            The string.

        Raises:
            AccumulatorStateError: If the field is not one of the choices.

        References:
            [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

        """
        value = self._state[name]
        if not isinstance(value, str) or value not in choices:
            raise self.refuse(name, f"must be one of {list(choices)}, got {value!r}")
        return value

    @_equation("EQ-STAT-STREAM-012")
    def real(self, name: str, *, allow_nonfinite: bool = False) -> float:
        """Return a finite double field written by :func:`encode_float`.

        Args:
            name: Field name.
            allow_nonfinite: Also accept ``"inf"``, ``"-inf"`` and ``"nan"``.

        Returns:
            The double.

        Raises:
            AccumulatorStateError: If the field is not a canonical hexadecimal
                string of a finite double.

        References:
            [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

        """
        return decode_float(
            self._state[name],
            name=f"{self._path}[{name!r}]",
            allow_nonfinite=allow_nonfinite,
        )

    @_equation("EQ-STAT-STREAM-012")
    def maybe_real(self, name: str) -> float | None:
        """Return a finite double field, or ``None`` if the field is ``null``.

        Args:
            name: Field name.

        Returns:
            The double or ``None``.

        Raises:
            AccumulatorStateError: If the field is neither ``null`` nor a
                canonical hexadecimal string of a finite double.

        References:
            [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

        """
        if self._state[name] is None:
            return None
        return self.real(name)

    @_equation("EQ-STAT-STREAM-012")
    def items(self, name: str, length: int | None = None) -> list[object]:
        """Return a list field, optionally of an exact length.

        Args:
            name: Field name.
            length: Required length, or ``None`` for any.

        Returns:
            The items (a list or tuple is accepted).

        Raises:
            AccumulatorStateError: If the field is not a list or has the wrong
                length.

        References:
            [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

        """
        value = self._state[name]
        if isinstance(value, str | bytes) or not isinstance(value, Sequence):
            raise self.refuse(name, f"must be a list, got {type(value).__name__}")
        if length is not None and len(value) != length:
            raise self.refuse(name, f"must have {length} entries, got {len(value)}")
        return list(value)

    @_equation("EQ-STAT-STREAM-012")
    def reals(
        self, name: str, length: int, *, allow_nonfinite: bool = False
    ) -> list[float]:
        """Return a list field of finite doubles of an exact length.

        Args:
            name: Field name.
            length: Required length.
            allow_nonfinite: Also accept ``"inf"``, ``"-inf"`` and ``"nan"``.

        Returns:
            The doubles.

        Raises:
            AccumulatorStateError: If the field is not a list of that length of
                canonical hexadecimal strings of finite doubles.

        References:
            [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

        """
        return [
            decode_float(
                item,
                name=f"{self._path}[{name!r}][{index}]",
                allow_nonfinite=allow_nonfinite,
            )
            for index, item in enumerate(self.items(name, length))
        ]

    @_equation("EQ-STAT-STREAM-012")
    def maybe_reals(self, name: str, length: int) -> list[float] | None:
        """Return a list of finite doubles, or ``None`` if the field is ``null``.

        Args:
            name: Field name.
            length: Required length of a list.

        Returns:
            The doubles or ``None``.

        Raises:
            AccumulatorStateError: If the field is neither ``null`` nor such a
                list.

        References:
            [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

        """
        if self._state[name] is None:
            return None
        return self.reals(name, length)

    @_equation("EQ-STAT-STREAM-012")
    def matrix(
        self, name: str, size: int, *, allow_nonfinite: bool = False
    ) -> list[list[float]]:
        """Return a square list-of-lists field of finite doubles.

        Args:
            name: Field name.
            size: Number of rows and of columns.
            allow_nonfinite: Also accept ``"inf"``, ``"-inf"`` and ``"nan"``.

        Returns:
            The rows.

        Raises:
            AccumulatorStateError: If the field is not a ``size`` by ``size``
                list of canonical hexadecimal strings of finite doubles.

        References:
            [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

        """
        rows: list[list[float]] = []
        for i, row in enumerate(self.items(name, size)):
            if isinstance(row, str | bytes) or not isinstance(row, Sequence):
                raise self.refuse(
                    name, f"row {i} must be a list, got {type(row).__name__}"
                )
            if len(row) != size:
                raise self.refuse(
                    name, f"row {i} must have {size} entries, got {len(row)}"
                )
            rows.append(
                [
                    decode_float(
                        item,
                        name=f"{self._path}[{name!r}][{i}][{j}]",
                        allow_nonfinite=allow_nonfinite,
                    )
                    for j, item in enumerate(row)
                ]
            )
        return rows

    @_equation("EQ-STAT-STREAM-012")
    def section(self, name: str, fields: Sequence[str]) -> StateReader:
        """Return a reader for a nested mapping field.

        Args:
            name: Field name.
            fields: Names the nested mapping must have.

        Returns:
            A reader whose messages name ``state['name']`` as the path.

        Raises:
            AccumulatorStateError: If the field is not a mapping with exactly
                those keys.

        References:
            [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

        """
        return StateReader(self._state[name], fields, path=f"{self._path}[{name!r}]")
