"""Resource limits for reading untrusted CSV and JSON files.

A measurement file from outside the laboratory may be huge, deeply nested or
malformed on purpose. :class:`ResourceLimits` bounds the size of the input in
bytes, the number of rows, the number of columns (keys of an object), the
length of a single field and the nesting depth. Every reader here checks a
limit *before* it commits memory to the rest of the input and raises
:class:`ResourceLimitError`, a dedicated :class:`ValueError`, instead of
reading everything. Only data is parsed: no object construction from the
input, no code execution, no ``NaN`` or ``Infinity`` constants and no
repeated object keys [EQ-MEAS-QC-008].

References:
    [REF-W3C-PROV-2013]. Equation [EQ-MEAS-QC-008].

"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method

__all__ = [
    "JsonNumberText",
    "ResourceLimitError",
    "ResourceLimits",
    "load_json_limited",
    "load_jsonl_limited",
    "read_csv_rows_limited",
    "read_text_limited",
]

_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|[\[\]{}]', re.DOTALL)


class JsonNumberText(str):
    """The literal text of a JSON number, kept apart from a JSON string.

    :func:`load_json_limited` returns these instead of ``int`` and ``float``
    when asked to keep number text, so a reader can parse the literal itself
    (with its own range rules) and still tell a number from a string.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """

    __slots__ = ()


class ResourceLimitError(ValueError):
    """A file exceeded a declared resource limit.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """


@dataclass(frozen=True)
class ResourceLimits:
    """Upper bounds applied when reading an untrusted file.

    Attributes:
        max_bytes: Largest accepted input in bytes.
        max_rows: Largest number of rows (CSV lines including the header,
            JSONL lines, or the length of any JSON array).
        max_columns: Largest number of columns (CSV cells per row, or keys
            of any JSON object).
        max_field_length: Largest length of a field in characters (any CSV
            cell, JSON string or JSON key). The CSV module itself refuses
            fields above 131072 characters whatever this value is.
        max_depth: Deepest accepted nesting of JSON arrays and objects.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """

    max_bytes: int = 16_000_000
    max_rows: int = 200_000
    max_columns: int = 1_000
    max_field_length: int = 100_000
    max_depth: int = 32

    @_equation("EQ-MEAS-QC-008")
    def __post_init__(self) -> None:
        """Require every limit to be a positive integer.

        References:
            [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

        """
        for name in (
            "max_bytes",
            "max_rows",
            "max_columns",
            "max_field_length",
            "max_depth",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@_equation("EQ-MEAS-QC-008")
@_scientific_method(
    "uncertis.read_text_limited", operation="measurement.data.limited_text_read"
)
def read_text_limited(
    source: str | bytes | Path | BinaryIO, limits: ResourceLimits
) -> str:
    """Read UTF-8 text from a path, a binary stream, bytes or text.

    A path is measured with ``stat`` before it is opened, and a stream is
    read at most ``max_bytes + 1`` bytes, so an oversized file is never read
    to the end.

    Args:
        source: Path, binary file object, bytes, or the text itself.
        limits: The limits; only ``max_bytes`` is used here.

    Returns:
        The decoded text.

    Raises:
        ResourceLimitError: If the input exceeds ``max_bytes``.
        ValueError: If the bytes are not valid UTF-8.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    cap = limits.max_bytes
    raw: bytes
    if isinstance(source, Path):
        size = source.stat().st_size
        if size > cap:
            raise ResourceLimitError(f"file has {size} bytes, limit is {cap}")
        with source.open("rb") as handle:
            raw = handle.read(cap + 1)
    elif isinstance(source, str):
        if len(source) > cap:
            raise ResourceLimitError(f"text has over {cap} characters, limit is {cap}")
        raw = source.encode("utf-8")
    elif isinstance(source, bytes):
        raw = source
    else:
        raw = source.read(cap + 1)
    if len(raw) > cap:
        raise ResourceLimitError(f"input exceeds {cap} bytes")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"input is not valid UTF-8: {error}") from None


@_equation("EQ-MEAS-QC-008")
@_scientific_method(
    "uncertis.read_csv_rows_limited", operation="measurement.data.limited_csv_parse"
)
def read_csv_rows_limited(
    source: str | bytes | Path | BinaryIO,
    limits: ResourceLimits,
    *,
    delimiter: str = ",",
) -> list[list[str]]:
    """Parse CSV into rows of text cells under the limits.

    Args:
        source: Path, binary stream, bytes or CSV text.
        limits: Resource limits.
        delimiter: One-character field delimiter; a comma by default.

    Returns:
        Every row, header included, as a list of strings.

    Raises:
        ResourceLimitError: If bytes, rows, columns or a field exceed their
            limit; the parser stops at the first violation.
        ValueError: If the CSV is malformed or not UTF-8.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    text = read_text_limited(source, limits)
    rows: list[list[str]] = []
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    try:
        for row in reader:
            if len(rows) >= limits.max_rows:
                raise ResourceLimitError(f"more than {limits.max_rows} rows")
            if len(row) > limits.max_columns:
                raise ResourceLimitError(
                    f"line {reader.line_num}: {len(row)} columns, "
                    f"limit is {limits.max_columns}"
                )
            for cell in row:
                if len(cell) > limits.max_field_length:
                    raise ResourceLimitError(
                        f"line {reader.line_num}: a field of {len(cell)} "
                        f"characters, limit is {limits.max_field_length}"
                    )
            rows.append(row)
    except csv.Error as error:
        if "field larger than field limit" in str(error):
            raise ResourceLimitError(f"line {reader.line_num}: {error}") from None
        raise ValueError(f"line {reader.line_num}: malformed CSV: {error}") from None
    return rows


@_equation("EQ-MEAS-QC-008")
def _check_depth(text: str, limits: ResourceLimits) -> None:
    """Refuse JSON text nested deeper than ``max_depth`` before parsing.

    Args:
        text: JSON text.
        limits: Resource limits.

    Raises:
        ResourceLimitError: If brackets nest deeper than the limit.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    depth = 0
    for token in _TOKEN.finditer(text):
        char = token.group()
        if char in "[{":
            depth += 1
            if depth > limits.max_depth:
                raise ResourceLimitError(f"nesting deeper than {limits.max_depth}")
        elif char in "]}":
            depth -= 1


@_equation("EQ-MEAS-QC-008")
def _walk(value: Any, limits: ResourceLimits) -> None:
    """Check sizes of every container and string in a parsed JSON value.

    Args:
        value: Parsed JSON value.
        limits: Resource limits.

    Raises:
        ResourceLimitError: If an array, object or string is too large.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            if len(item) > limits.max_field_length:
                raise ResourceLimitError(
                    f"a string of {len(item)} characters, "
                    f"limit is {limits.max_field_length}"
                )
        elif isinstance(item, list):
            if len(item) > limits.max_rows:
                raise ResourceLimitError(
                    f"an array of {len(item)} items, limit is {limits.max_rows}"
                )
            stack.extend(item)
        elif isinstance(item, dict):
            if len(item) > limits.max_columns:
                raise ResourceLimitError(
                    f"an object with {len(item)} keys, limit is {limits.max_columns}"
                )
            for key, child in item.items():
                if len(key) > limits.max_field_length:
                    raise ResourceLimitError("an object key exceeds the field limit")
                stack.append(child)


@_equation("EQ-MEAS-QC-008")
def _no_constant(name: str) -> Any:
    """Refuse the non-JSON constants ``NaN`` and ``Infinity``.

    Args:
        name: The constant as written.

    Raises:
        ValueError: Always.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    raise ValueError(f"non-finite JSON constant {name!r} is not accepted")


@_equation("EQ-MEAS-QC-008")
def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build an object, refusing repeated keys.

    Args:
        pairs: Key-value pairs in file order.

    Returns:
        The object.

    Raises:
        ValueError: If a key repeats.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"repeated JSON key {key!r}")
        result[key] = value
    return result


@_equation("EQ-MEAS-QC-008")
@_scientific_method(
    "uncertis.load_json_limited", operation="measurement.data.limited_json_parse"
)
def load_json_limited(
    source: str | bytes | Path | BinaryIO,
    limits: ResourceLimits,
    *,
    numbers_as_text: bool = False,
) -> Any:
    """Parse JSON under the limits, as plain data only.

    Args:
        source: Path, binary stream, bytes or JSON text.
        limits: Resource limits.
        numbers_as_text: If true, every number is returned as a
            :class:`JsonNumberText` holding its literal text, so nothing is
            rounded, overflowed or limited by the digit limit of ``int``
            during parsing. The default returns ``int`` and ``float``.

    Returns:
        The parsed value.

    Raises:
        ResourceLimitError: If a limit is exceeded; depth is tested before
            the parser runs, so deep nesting never reaches the recursion
            limit of the interpreter.
        ValueError: If the text is malformed, has a repeated key or a
            ``NaN`` or ``Infinity`` constant.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    text = read_text_limited(source, limits)
    _check_depth(text, limits)
    try:
        if numbers_as_text:
            value = json.loads(
                text,
                parse_float=JsonNumberText,
                parse_int=JsonNumberText,
                parse_constant=_no_constant,
                object_pairs_hook=_no_duplicates,
            )
        else:
            value = json.loads(
                text, parse_constant=_no_constant, object_pairs_hook=_no_duplicates
            )
    except RecursionError:
        raise ResourceLimitError("nesting exceeds the interpreter limit") from None
    _walk(value, limits)
    return value


_LINE_END = re.compile("\r\n|[\n\r\x0b\x0c\x1c\x1d\x1e]")
"""Line ends of a JSON Lines text: the separators of ``str.splitlines`` that
JSON forbids unescaped inside a string (the C0 controls), without U+0085,
U+2028 and U+2029, which are legal there."""


@_equation("EQ-MEAS-QC-008")
def _lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield the numbered non-blank lines of a text.

    A line ends at a line feed, a carriage return with or without a line
    feed, a vertical tab, a form feed or U+001C to U+001E. None of these may
    stand unescaped inside a JSON string, so splitting on them never breaks a
    valid line. U+0085, U+2028 and U+2029, which ``str.splitlines`` also
    treats as line ends, are legal inside a JSON string and do not split.

    Args:
        text: Multi-line text.

    Yields:
        ``(line number, line)`` pairs, numbering from 1.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    for number, line in enumerate(_LINE_END.split(text), start=1):
        if line.strip():
            yield number, line


@_equation("EQ-MEAS-QC-008")
@_scientific_method(
    "uncertis.load_jsonl_limited", operation="measurement.data.limited_jsonl_parse"
)
def load_jsonl_limited(
    source: str | bytes | Path | BinaryIO, limits: ResourceLimits
) -> list[Any]:
    """Parse JSON Lines under the limits, one value per non-blank line.

    Args:
        source: Path, binary stream, bytes or JSONL text.
        limits: Resource limits; every line is also a JSON document.

    Returns:
        The parsed values in file order.

    Raises:
        ResourceLimitError: If a limit is exceeded.
        ValueError: If a line is malformed.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    text = read_text_limited(source, limits)
    values: list[Any] = []
    for number, line in _lines(text):
        if len(values) >= limits.max_rows:
            raise ResourceLimitError(f"more than {limits.max_rows} lines")
        try:
            values.append(load_json_limited(line, limits))
        except ResourceLimitError as error:
            raise ResourceLimitError(f"line {number}: {error}") from None
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from None
    return values
